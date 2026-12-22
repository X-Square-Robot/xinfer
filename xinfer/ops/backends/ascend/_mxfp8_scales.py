"""CANN MX scale wrapper (``_AscendMxScale``) and cached ``[K, N]`` weight adapters.

Quantizers return ``(float8_e4m3fn[M, K], _AscendMxScale)`` so external callers and
tests observe the standard 1-D ``SWIZZLE_32_4_4`` uint8 tensor contract of
``xinfer.ops.layout.mxfp8`` (materialized lazily on first ``__torch_dispatch__``),
while internal Ascend ``mxfp8_*`` GEMM consumers read raw CANN ``[M, ceil(K / 64), 2]``
E8M0 scales zero-copy via ``scales._raw`` until the public representation becomes visible.
"""

from __future__ import annotations

import weakref

import torch
import torch.nn.functional as F

from xinfer.ops.backends.ascend import _native
from xinfer.ops.layout.mxfp8 import BLOCK, scale_elements


def _pack_swizzle(mx_scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Pack CANN ``[M, ceil(K / 64), 2]`` uint8 E8M0 scales into ``SWIZZLE_32_4_4``."""
    blocks = k // BLOCK
    padded_rows = (rows + 127) // 128 * 128
    padded_blocks = (blocks + 3) // 4 * 4
    mx_2d = mx_scale.view(rows, mx_scale.shape[1] * 2)[:, :blocks]
    pad_r, pad_b = padded_rows - rows, padded_blocks - blocks
    if pad_r or pad_b:
        mx_2d = F.pad(mx_2d, (0, pad_b, 0, pad_r))
    return (
        mx_2d.view(padded_rows // 128, 4, 32, padded_blocks // 4, 4)
        .permute(0, 3, 2, 1, 4)
        .contiguous()
        .reshape(-1)
    )


class _AscendMxScale(torch.Tensor):
    """Zero-allocation 1-D ``SWIZZLE_32_4_4`` view over raw CANN ``[M, ceil(K / 64), 2]`` scales."""

    @staticmethod
    def __new__(cls, raw: torch.Tensor, rows: int, k: int):
        return torch.Tensor._make_wrapper_subclass(
            cls,
            (scale_elements(rows, k),),
            dtype=torch.uint8,
            device=raw.device,
            requires_grad=False,
        )

    def __init__(self, raw: torch.Tensor, rows: int, k: int):
        self._raw = raw
        self._rows = rows
        self._k = k
        self._packed: torch.Tensor | None = None

    def materialize(self) -> torch.Tensor:
        if self._packed is None:
            self._packed = _pack_swizzle(self._raw, self._rows, self._k)
        return self._packed

    __torch_function__ = torch._C._disabled_torch_function_impl

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        def unwrap(val):
            if isinstance(val, _AscendMxScale):
                return val.materialize()
            if isinstance(val, (tuple, list)):
                return type(val)(unwrap(item) for item in val)
            return val

        return func(
            *unwrap(args),
            **({} if kwargs is None else {key: unwrap(val) for key, val in kwargs.items()}),
        )


def _wrap_scale(mx_scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    return _AscendMxScale(mx_scale, rows, k)


def _unpack_swizzle(scales: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Unpack ``SWIZZLE_32_4_4`` uint8 scales into CANN ``[M, ceil(K / 64), 2]`` uint8."""
    if isinstance(scales, _AscendMxScale):
        if scales._packed is None and scales._rows == rows and scales._k == k:
            return scales._raw
        # Once exposed, the packed tensor or any of its views may have been written in place.
        scales = scales.materialize()
    blocks = k // BLOCK
    padded_rows = (rows + 127) // 128 * 128
    padded_blocks = (blocks + 3) // 4 * 4
    need = padded_rows * padded_blocks
    mx_2d = (
        scales[:need]
        .view(padded_rows // 128, padded_blocks // 4, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(padded_rows, padded_blocks)[:rows, :blocks]
    )
    if blocks % 2:
        mx_2d = F.pad(mx_2d, (0, 1))
    return mx_2d.contiguous().view(rows, (blocks + 1) // 2, 2)


def _prepare_weight(w_q: torch.Tensor, w_scales: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cache the transposed values and their private CANN scales under their respective owners."""
    x2 = w_q.t()
    if not x2.is_contiguous():
        x2 = _native.derived("mxfp8_kn_weight", w_q, x2.contiguous)
    raw = _unpack_swizzle(w_scales, *w_q.shape)
    scale = raw.transpose(0, 1)
    if isinstance(w_scales, _AscendMxScale) and raw is w_scales._raw and not scale.is_contiguous():
        scale = _native.derived("mxfp8_kn_scale", raw, scale.contiguous)
    return x2, scale.contiguous()


def _dequantize(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Expand E8M0 scales in their native layout without materializing the public swizzle."""
    rows, k = q.shape
    e = _unpack_swizzle(scales, rows, k).reshape(rows, -1)[:, :k // BLOCK].int()
    factors = torch.ldexp(torch.ones_like(e, dtype=torch.float32), e - 127)
    return (q.float().reshape(rows, -1, BLOCK) * factors[..., None]).reshape(rows, k)


def _fp32_weight(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Reuse a dequantized weight only while both the values and private scale owner match."""
    if isinstance(scales, _AscendMxScale) and scales._packed is None:
        owner, weight = _native.derived("mxfp8_fp32", q, lambda: (weakref.ref(scales), _dequantize(q, scales)))
        if owner() is scales:
            return weight
    return _dequantize(q, scales)


def _prepare_bias(bias: torch.Tensor | None) -> torch.Tensor | None:
    """``aclnnQuantMatmulV5`` MX mode requires an FP32 bias; cache per persistent bias."""
    if bias is None:
        return None
    if bias.dtype == torch.float32:
        return bias.contiguous()
    try:
        return _native.derived("mxfp8_bias_f32", bias, lambda: bias.float().contiguous())
    except RuntimeError:
        return bias.float().contiguous()
