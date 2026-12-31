"""Ascend MXFP8 operator backend registration."""

from __future__ import annotations

from xinfer.ops.backends.ascend.bf16.norm import layer_norm_cast
from xinfer.ops.backends.ascend.mxfp8 import ops as _mxfp8, qkv_rope as _qkv_rope
from xinfer.ops.registry import register as _register


@_register("mxfp8_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_quantize(x, *, share_scale_128=True):
    return _mxfp8.quantize(x, share_scale_128=share_scale_128)


@_register("mxfp8_gemm_epilogue", backend="ascend", deterministic=False, **_mxfp8.MXFP8)
def mxfp8_gemm_epilogue(x, weight, bias=None, *, activation=None, residual=None, row_mask=None, out_quant=False):
    return _mxfp8.gemm_epilogue(
        x, weight, bias, activation=activation, residual=residual, row_mask=row_mask, out_quant=out_quant
    )


@_register("mxfp8_gemm_glu_quantize", backend="ascend", deterministic=False, **_mxfp8.MXFP8)
def mxfp8_gemm_glu_quantize(x, weight):
    return _mxfp8.gemm_glu_quantize(x, weight)


@_register("mxfp8_silu_mul_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_silu_mul_quantize(gate_up, *, share_scale_128=True):
    return _mxfp8.silu_mul_quantize(gate_up, share_scale_128=share_scale_128)


@_register("mxfp8_qkv_rope_epilogue", backend="ascend", deterministic=False, **_mxfp8.MXFP8)
def mxfp8_qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim):
    return _mxfp8.qkv_rope_epilogue(x, weight, bias, cos, sin, num_heads, head_dim)


@_register("mxfp8_qkv_rope_split", backend="ascend", deterministic=False, **_mxfp8.MXFP8)
def mxfp8_qkv_rope_split(x, weight, bias, cos, sin, num_heads, head_dim):
    return _qkv_rope.qkv_rope_split(x, weight, bias, cos, sin, num_heads, head_dim)


@_register("mxfp8_qkv_rope_kvcache", backend="ascend", deterministic=False, **_mxfp8.MXFP8)
def mxfp8_qkv_rope_kvcache(
    x, weight, bias, cos, sin, k_cache, v_cache, num_heads, kv_heads, head_dim, *, start=0, q_bnsd=True
):
    return _qkv_rope.kvcache_bias_rope(
        x, weight, bias, cos, sin, k_cache, v_cache, num_heads, kv_heads, head_dim, start=start, q_bnsd=q_bnsd
    )


@_register("mxfp8_rmsnorm_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_rmsnorm_quantize(x, weight, eps, *, share_scale_128=True):
    return _mxfp8.rmsnorm_quantize(x, weight, eps, zero_centered=False, share_scale_128=share_scale_128)


@_register("mxfp8_layer_norm_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_layer_norm_quantize(x, weight, bias, eps):
    return _mxfp8.layer_norm_quantize(x, weight, bias, eps, layer_norm_cast)


mxfp8_layer_norm_quantize.add_quant = lambda x, residual, weight, bias, eps: _mxfp8.layer_norm_quantize(
    x, weight, bias, eps, layer_norm_cast, residual=residual
)


@_register("mxfp8_zero_centered_rms_norm_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_zero_centered_rms_norm_quantize(x, weight, eps):
    return _mxfp8.rmsnorm_quantize(x, weight, eps, zero_centered=True)


@_register("mxfp8_add_zero_centered_rms_norm_quantize", backend="ascend", **_mxfp8.MXFP8)
def mxfp8_add_zero_centered_rms_norm_quantize(x, residual, weight, eps):
    return _mxfp8.rmsnorm_quantize(x, weight, eps, residual=residual, zero_centered=True)


mxfp8_rmsnorm_quantize.add_quant = lambda x, residual, weight, eps, *, share_scale_128=True: _mxfp8.rmsnorm_quantize(
    x, weight, eps, residual=residual, zero_centered=False, share_scale_128=share_scale_128
)
