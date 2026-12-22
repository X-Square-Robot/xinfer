"""TorchNPU MXFP8 operator implementations for ``ascend.gemm`` and ``ascend.norm``.

CANN MX matmul produces BF16. Epilogues that consume the FP32 accumulator use an
FP32 projection. Internal operators pass the native E8M0 scales without swizzling.
"""

from __future__ import annotations

import torch

from xinfer.ops.backends.ascend._mxfp8_scales import (
    _AscendMxScale,
    _dequantize,
    _fp32_weight,
    _pack_swizzle,
    _prepare_bias,
    _prepare_weight,
    _unpack_swizzle,
    _wrap_scale,
)
from xinfer.ops.backends.ascend._rotary import has_npu_rotary, npu_packed_qkv_rope
from xinfer.ops.backends.ascend._support import PLATFORMS, PRIORITY
from xinfer.ops.layout.mxfp8 import BLOCK, SHARED_BLOCK
from xinfer.ops.reference import mxfp8 as reference
from xinfer.ops.reference.gemm import ACTIVATIONS, rope_qk_heads
from xinfer.ops.reference.norm import zero_centered_rms_norm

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
        for name in ("npu_dynamic_mx_quant", "npu_quant_matmul")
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


def _shared_quantize(x: torch.Tensor):
    """Compute one scale per 128 columns before rounding and repeat it in the four CANN slots."""
    rows, k = x.shape
    if k % SHARED_BLOCK:
        # The final partial group also defines the padding bytes in the public layout.
        return reference.quantize_values(x)
    groups = x.float().reshape(rows, k // SHARED_BLOCK, SHARED_BLOCK)
    e = reference.e8m0_ceil(groups.abs().amax(-1))
    inverse = torch.ldexp(torch.ones_like(e, dtype=torch.float32), 127 - e)
    q = (groups * inverse[..., None]).clamp(-reference.E4M3_MAX, reference.E4M3_MAX)
    scales = e.to(torch.uint8).repeat_interleave(SHARED_BLOCK // BLOCK, dim=1)
    return q.reshape(rows, k).to(torch.float8_e4m3fn).contiguous(), _wrap_scale(scales.view(rows, -1, 2), rows, k)


def quantize(x: torch.Tensor, *, share_scale_128: bool = True):
    if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] % BLOCK:
        raise ValueError("mxfp8_quantize: needs 2-D BF16 rows of a multiple of 32 columns")
    if share_scale_128:
        return _shared_quantize(x)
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
):
    k = x.shape[-1]
    if x.dtype != torch.bfloat16 or k % BLOCK:
        raise ValueError("rmsnorm: quantize needs BF16 rows of a multiple of 32 columns")
    if residual is not None:
        if residual.shape != x.shape:
            raise ValueError(f"add_rmsnorm: residual {tuple(residual.shape)} does not match x {tuple(x.shape)}")
        x = x.float() + residual.float()
    # Normalize the FP32 sum before rounding the residual and the normalized stream independently.
    normed = zero_centered_rms_norm(x.reshape(-1, k), weight, eps).to(torch.bfloat16)
    pair = quantize(normed)
    return pair if residual is None else (x.to(torch.bfloat16), pair)


def layer_norm_quantize(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float, layernorm_fn):
    k = x.shape[-1]
    if x.dtype != torch.bfloat16 or k % BLOCK:
        raise ValueError("layernorm: quantize needs BF16 rows of a multiple of 32 columns")
    return quantize(layernorm_fn(x, weight, bias, float(eps)).reshape(-1, k))


def _fp32_projection(x, weight, bias=None, row_mask=None):
    a = _dequantize(*x)
    if row_mask is not None:
        a = a * row_mask.float()[:, None]
    y = a @ _fp32_weight(*weight).t()
    return y if bias is None else y + bias.float()


def gemm_epilogue(x, weight, bias=None, *, activation=None, residual=None, row_mask=None, out_quant=False):
    if residual is not None and out_quant:
        raise ValueError("mxfp8_gemm_epilogue: residual and out_quant are mutually exclusive")
    if activation is not None or out_quant:
        y = _fp32_projection(x, weight, bias, row_mask)
        if activation is not None:
            y = ACTIVATIONS[activation](y)
        if out_quant:
            return _shared_quantize(y)
        y = y.to(torch.bfloat16)
    else:
        a_q, a_scales = x
        if row_mask is not None:
            a_q = a_q.view(torch.int8).masked_fill((row_mask == 0)[:, None], 0).view(torch.float8_e4m3fn)
        y = _mx_matmul(a_q, _unpack_swizzle(a_scales, *a_q.shape), *weight, bias)
    return y if residual is None else y + residual


def gemm_glu_quantize(x, weight):
    gate, up = _fp32_projection(x, weight).chunk(2, dim=1)
    return _shared_quantize(torch.nn.functional.silu(gate) * up)


def qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim):
    y = _fp32_projection(x, weight, bias)
    if has_npu_rotary():
        return npu_packed_qkv_rope(y, cos, sin, num_heads, head_dim).to(torch.bfloat16)
    return rope_qk_heads(y, cos, sin, num_heads, head_dim).to(torch.bfloat16)
