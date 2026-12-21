"""TorchNPU MXFP8 operator implementations for ``ascend.gemm`` and ``ascend.norm``.

Mirrors ``cuda.gemm`` and ``cuda.norm`` MXFP8 operators over CANN MX primitives, while
``ascend._mxfp8_scales`` adapts raw ``[M, ceil(K / 64), 2]`` E8M0 scales zero-copy between
internal operators and lazily materializes ``SWIZZLE_32_4_4`` for external callers.
"""

from __future__ import annotations

import torch

from xinfer.ops.backends.ascend._mxfp8_scales import (
    _AscendMxScale,
    _pack_swizzle,
    _prepare_bias,
    _prepare_weight,
    _unpack_swizzle,
    _wrap_scale,
    _zc_factor,
)
from xinfer.ops.backends.ascend._rotary import has_npu_rotary, npu_packed_qkv_rope
from xinfer.ops.backends.ascend._support import PLATFORMS, PRIORITY
from xinfer.ops.layout.mxfp8 import BLOCK
from xinfer.ops.reference.gemm import ACTIVATIONS, rope_qk_heads

__all__ = ["MXFP8", "_AscendMxScale", "_pack_swizzle", "_unpack_swizzle"]

try:
    import torch_npu
except ImportError:  # CPU-only installs import this module without registering
    torch_npu = None

_E4M3_DTYPE = getattr(torch_npu, "float8_e4m3fn", None) if torch_npu is not None else None
_E8M0_DTYPE = getattr(torch_npu, "float8_e8m0fnu", None) if torch_npu is not None else None
HAS_MXFP8 = (
    torch_npu is not None
    and _E4M3_DTYPE is not None
    and _E8M0_DTYPE is not None
    and hasattr(torch, "float8_e4m3fn")
    and all(
        callable(getattr(torch_npu, name, None))
        for name in (
            "npu_dynamic_mx_quant",
            "npu_rms_norm_dynamic_mx_quant",
            "npu_add_rms_norm_dynamic_mx_quant",
            "npu_swiglu_mx_quant",
            "npu_quant_matmul",
        )
    )
)

MXFP8 = dict(
    priority=PRIORITY,
    platforms=PLATFORMS or ("ascend950dt9582",),
    requires=torch_npu if HAS_MXFP8 else None,
    version=f"torch_npu {torch_npu.__version__}" if HAS_MXFP8 else None,
)


def _mx_matmul(
    a_q: torch.Tensor,
    a_mx: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    x2, x2_scale = _prepare_weight(w_q, w_scales)
    return torch_npu.npu_quant_matmul(
        a_q.contiguous(),
        x2,
        x2_scale,
        pertoken_scale=a_mx,
        bias=_prepare_bias(bias),
        output_dtype=torch.bfloat16,
        pertoken_scale_dtype=_E8M0_DTYPE,
        scale_dtype=_E8M0_DTYPE,
        group_sizes=[1, 1, BLOCK],
    )


def quantize(x: torch.Tensor, *, share_scale_128: bool = True):
    if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] % BLOCK:
        raise ValueError("mxfp8_quantize: needs 2-D BF16 rows of a multiple of 32 columns")
    q, mx_scale = torch_npu.npu_dynamic_mx_quant(
        x.contiguous(),
        axis=-1,
        round_mode="rint",
        dst_type=_E4M3_DTYPE,
        block_size=BLOCK,
        scale_alg=0,
    )
    return q, _wrap_scale(mx_scale, x.shape[0], x.shape[1])


def rmsnorm_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    residual: torch.Tensor | None = None,
    zero_centered: bool = False,
):
    k = x.shape[-1]
    if x.dtype != torch.bfloat16 or k % BLOCK:
        raise ValueError("rmsnorm: quantize needs BF16 rows of a multiple of 32 columns")
    gamma = _zc_factor(weight) if zero_centered else weight.contiguous()
    if residual is None:
        x2 = x.reshape(-1, k).contiguous()
        q, mx_scale, _ = torch_npu.npu_rms_norm_dynamic_mx_quant(
            x2, gamma, epsilon=float(eps), scale_alg=0, round_mode="rint", dst_type=_E4M3_DTYPE
        )
        return q, _wrap_scale(mx_scale, x2.shape[0], k)
    if residual.shape != x.shape:
        raise ValueError(f"add_rmsnorm: residual {tuple(residual.shape)} does not match x {tuple(x.shape)}")
    q, x_out, mx_scale, _ = torch_npu.npu_add_rms_norm_dynamic_mx_quant(
        x.contiguous(),
        residual.contiguous(),
        gamma,
        epsilon=float(eps),
        scale_alg=0,
        round_mode="rint",
        dst_type=_E4M3_DTYPE,
    )
    q2 = q.reshape(-1, k)
    mx2 = mx_scale.reshape(q2.shape[0], mx_scale.shape[-2], mx_scale.shape[-1])
    return x_out, (q2, _wrap_scale(mx2, q2.shape[0], k))


def layer_norm_quantize(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, layernorm_fn):
    k = x.shape[-1]
    if x.dtype != torch.bfloat16 or k % BLOCK:
        raise ValueError("layernorm: quantize needs BF16 rows of a multiple of 32 columns")
    return quantize(layernorm_fn(x, weight, bias, float(eps)).reshape(-1, k))


def gemm_epilogue(x, weight, bias=None, *, activation=None, residual=None, row_mask=None, out_quant=False):
    if residual is not None and out_quant:
        raise ValueError("mxfp8_gemm_epilogue: residual and out_quant are mutually exclusive")
    a_q, a_scales = x
    w_q, w_scales = weight
    if row_mask is not None:
        a_q = a_q.view(torch.int8).masked_fill((row_mask == 0)[:, None], 0).view(torch.float8_e4m3fn)
    y = _mx_matmul(a_q, _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1]), w_q, w_scales, bias)
    if activation is not None:
        y = ACTIVATIONS[activation](y)
    if out_quant:
        return quantize(y)
    return y if residual is None else y + residual


def gemm_glu_quantize(x, weight, bias=None):
    a_q, a_scales = x
    w_q, w_scales = weight
    gu = _mx_matmul(a_q, _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1]), w_q, w_scales, bias)
    q, mx_scale = torch_npu.npu_swiglu_mx_quant(
        gu.contiguous(),
        activate_dim=-1,
        activate_left=True,
        swiglu_mode=0,
        dst_type=_E4M3_DTYPE,
        round_mode="rint",
        scale_alg=0,
    )
    return q, _wrap_scale(mx_scale, gu.shape[0], gu.shape[1] // 2)


def qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim):
    a_q, a_scales = x
    w_q, w_scales = weight
    y = _mx_matmul(a_q, _unpack_swizzle(a_scales, a_q.shape[0], a_q.shape[1]), w_q, w_scales, bias)
    if has_npu_rotary():
        return npu_packed_qkv_rope(y, cos, sin, num_heads, head_dim)
    return rope_qk_heads(y.float(), cos, sin, num_heads, head_dim).to(torch.bfloat16)
