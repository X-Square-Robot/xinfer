"""Pure-PyTorch silicon-exact HiFloat8 (HiF8) reference operators.

Ascend 950DT stores HiFloat8 values as ``uint8`` bytes (CANN ``ACL_HIFLOAT8`` / ``torch_npu.hifloat8``).
Magnitude values follow the 256-entry hardware LUT (with ``0x6e = 32768.0`` max finite, ``0x6f = inf``,
``0x80 = NaN``, and ``0x81..0xff = -lut[0x01..0x7f]``), and quantization uses round-half-away-from-zero.

Scaling follows the calibrated per-tensor static contract:
- ``per_tensor=True`` (or a 1-element static ``scale``): single FP32 scalar ``scale[1] = amax / 16.0``,
  keeping quantized magnitudes inside HiFloat8's 3-bit mantissa range ``[0.0625, 16.0]``.
- ``per_tensor=False`` with ``scale=None``: reference per-row ``float32[...] = amax_row / 16.0``.

NaN inputs are ignored when computing dynamic amax (all-zero / all-NaN gives ``scale_out=0.0``) and are
encoded to ``0x80`` (LUT ``NaN``); ``±Inf`` saturates to ``0x6e``/``0xee``.
"""

from __future__ import annotations

import math

import torch

from xinfer.ops.layout.mxfp8 import rope_table_cos_sin
from xinfer.ops.reference.attn import gate_output
from xinfer.ops.reference.rope import rope_full
from xinfer.ops.reference.gemm import ACTIVATIONS, qkv_rope_epilogue as bf16_qkv_rope_epilogue
from xinfer.ops.reference.norm import (
    add_rms_norm,
    gated_residual_modulated_rms_norm,
    identity_layer_norms_,
    layer_norm_cast,
    modulated_rms_norm,
    rms_norm,
    zero_centered_rms_norm,
)

HIFLOAT8_MAX = 32768.0
HIFLOAT8_DYN_MAX = 16.0

# Exact positive 128-entry hardware LUT decoded from CANN ``npu_quant_matmul`` on Ascend 950DT.
EXACT_POS_LUT: tuple[float, ...] = (
    0.0, 2.384185791015625e-07, 4.76837158203125e-07, 9.5367431640625e-07,
    1.9073486328125e-06, 3.814697265625e-06, 7.62939453125e-06, 1.52587890625e-05,
    1.0, 1.125, 1.25, 1.375, 1.5, 1.625, 1.75, 1.875,
    2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75,
    0.5, 0.5625, 0.625, 0.6875, 0.75, 0.8125, 0.875, 0.9375,
    4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5,
    8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
    0.25, 0.28125, 0.3125, 0.34375, 0.375, 0.40625, 0.4375, 0.46875,
    0.125, 0.140625, 0.15625, 0.171875, 0.1875, 0.203125, 0.21875, 0.234375,
    16.0, 20.0, 24.0, 28.0, 32.0, 40.0, 48.0, 56.0,
    64.0, 80.0, 96.0, 112.0, 128.0, 160.0, 192.0, 224.0,
    0.0625, 0.078125, 0.09375, 0.109375, 0.03125, 0.0390625, 0.046875, 0.0546875,
    0.015625, 0.01953125, 0.0234375, 0.02734375, 0.0078125, 0.009765625, 0.01171875, 0.013671875,
    256.0, 384.0, 512.0, 768.0, 1024.0, 1536.0, 2048.0, 3072.0,
    4096.0, 6144.0, 8192.0, 12288.0, 16384.0, 24576.0, 32768.0, float("inf"),
    0.00390625, 0.005859375, 0.001953125, 0.0029296875, 0.0009765625, 0.00146484375, 0.00048828125, 0.000732421875,
    0.000244140625, 0.0003662109375, 0.0001220703125, 0.00018310546875, 6.103515625e-05, 9.1552734375e-05,
    3.0517578125e-05, 4.57763671875e-05,
)

_FINITE_POS = sorted([(v, b) for b, v in enumerate(EXACT_POS_LUT) if math.isfinite(v)], key=lambda item: item[0])
_CPU_SORTED_VALS = torch.tensor([v for v, _ in _FINITE_POS], dtype=torch.float32)
_CPU_SORTED_BYTES = torch.tensor([b for _, b in _FINITE_POS], dtype=torch.uint8)
_CPU_MIDPOINTS = 0.5 * (_CPU_SORTED_VALS[:-1] + _CPU_SORTED_VALS[1:])
_CPU_FULL_LUT = torch.tensor(
    list(EXACT_POS_LUT) + [float("nan")] + [-v for v in EXACT_POS_LUT[1:]],
    dtype=torch.float32,
)
_DEVICE_TABLES: dict[tuple[str, int | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (device.type, device.index)
    entry = _DEVICE_TABLES.get(key)
    if entry is None:
        if device.type == "cpu":
            entry = (_CPU_MIDPOINTS, _CPU_SORTED_BYTES, _CPU_FULL_LUT)
        else:
            entry = (_CPU_MIDPOINTS.to(device), _CPU_SORTED_BYTES.to(device), _CPU_FULL_LUT.to(device))
        _DEVICE_TABLES[key] = entry
    return entry


def _resolve_scale(
    x32: torch.Tensor,
    scale: torch.Tensor | float | None,
    *,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(broadcast_scale, scale_out)`` in FP32.

    For ``per_tensor=True`` or a 1-element ``scale``, ``scale_out`` has shape ``(1,)``.
    Otherwise ``scale_out`` has shape ``x32.shape[:-1]``.
    """
    lead_shape = x32.shape[:-1]
    if scale is None:
        abs_x = torch.where(torch.isnan(x32), torch.zeros_like(x32), x32.abs())
        if per_tensor:
            scale_out = (abs_x.amax() / HIFLOAT8_DYN_MAX).reshape(1)
            safe = torch.where(scale_out > 0, scale_out, torch.ones_like(scale_out))
            return safe.view(*([1] * x32.ndim)), scale_out
        scale_out = abs_x.amax(dim=-1) / HIFLOAT8_DYN_MAX
        safe = torch.where(scale_out > 0, scale_out, torch.ones_like(scale_out))
        return safe[..., None], scale_out
    if isinstance(scale, torch.Tensor):
        s32 = scale.to(device=x32.device, dtype=torch.float32)
    else:
        s32 = torch.tensor([float(scale)], device=x32.device, dtype=torch.float32)
    if s32.numel() == 1:
        scale_out = s32.reshape(1).contiguous()
        safe = torch.where(scale_out > 0, scale_out, torch.ones_like(scale_out))
        return safe.view(*([1] * x32.ndim)), scale_out
    if per_tensor:
        raise ValueError(f"hifloat8 per_tensor=True expects a scalar scale, got shape {tuple(s32.shape)}")
    if s32.shape == lead_shape:
        scale_out = s32.contiguous()
    elif s32.ndim == 1 and x32.ndim >= 2 and s32.shape[0] == x32.reshape(-1, x32.shape[-1]).shape[0]:
        scale_out = s32.reshape(lead_shape).contiguous()
    else:
        raise ValueError(f"hifloat8 scale shape {tuple(s32.shape)} incompatible with input {tuple(x32.shape)}")
    safe = torch.where(scale_out > 0, scale_out, torch.ones_like(scale_out))
    return safe[..., None], scale_out


def _encode_scaled(scaled: torch.Tensor, midpoints: torch.Tensor, sorted_bytes: torch.Tensor) -> torch.Tensor:
    is_nan = torch.isnan(scaled)
    safe = torch.where(is_nan, torch.zeros_like(scaled), scaled)
    abs_clamped = safe.abs().clamp(max=HIFLOAT8_MAX).contiguous()
    idx = torch.bucketize(abs_clamped, midpoints, right=True)
    pos_b = sorted_bytes[idx]
    q = torch.where((safe < 0) & (pos_b != 0), pos_b | 0x80, pos_b)
    return torch.where(is_nan, torch.full_like(q, 0x80), q)


def quantize_values(
    x32: torch.Tensor,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize an FP32 ``[..., K]`` tensor to HiFloat8 ``(uint8[..., K], float32[... or 1])``."""
    if x32.ndim < 2:
        raise ValueError("hifloat8 quantize expects at least a 2D tensor")
    midpoints, sorted_bytes, _ = _tables(x32.device)
    bcast_scale, scale_out = _resolve_scale(x32, scale, per_tensor=per_tensor)
    positive = (
        (scale_out.reshape(1) > 0).view(*([1] * x32.ndim))
        if scale_out.numel() == 1
        else (scale_out[..., None] > 0)
    )
    scaled = torch.where(positive, x32 / bcast_scale, torch.zeros_like(x32))
    q = _encode_scaled(scaled, midpoints, sorted_bytes)
    q = torch.where(torch.isnan(x32), torch.full_like(q, 0x80), q)
    return q.contiguous(), scale_out


def quantize(
    x: torch.Tensor,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 quantization: ``(uint8[..., K], float32[... or 1])``."""
    if x.ndim < 2:
        raise ValueError("hifloat8 quantize expects at least a 2D tensor")
    return quantize_values(x.to(torch.float32), scale=scale, per_tensor=per_tensor)


def quantize_weight(
    weight: torch.Tensor,
    *,
    mode: str = "mse",
    steps: int = 31,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-tensor HiFloat8 weight quantization ``[N, K] -> (uint8[N, K], float32[1])``."""
    if weight.ndim != 2:
        raise ValueError(f"hifloat8 weight quantize expects 2D [N, K], got {tuple(weight.shape)}")
    if mode == "amax":
        return quantize(weight, per_tensor=True)
    if mode != "mse":
        raise ValueError(f"unknown hifloat8 weight scale mode {mode!r}; expected 'amax' or 'mse'")
    if steps < 1:
        raise ValueError(f"hifloat8 mse weight quantization requires steps >= 1, got {steps}")

    w32 = weight.to(torch.float32)
    _, _, full_lut = _tables(w32.device)
    alphas = torch.linspace(0.40, 1.00, steps, device=w32.device, dtype=torch.float32)

    t_amax = w32.abs().amax()
    s_cands = (t_amax * alphas) / HIFLOAT8_DYN_MAX
    best_err = None
    best_s = s_cands[-1:]
    best_q = None
    for idx in range(steps):
        s_val = s_cands[idx : idx + 1]
        q_cand, _ = quantize_values(w32, scale=s_val, per_tensor=True)
        err = (full_lut[q_cand.to(torch.int64)] * s_val - w32).square().sum()
        if best_err is None or err < best_err:
            best_err = err
            best_s = s_val.clone()
            best_q = q_cand
    return best_q, best_s


def dequantize(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """HiFloat8 ``uint8 [..., K]`` + FP32 scales ``[1]`` or ``[...]`` -> FP32 ``[..., K]``."""
    if torch.is_tensor(scales) and scales.dtype == torch.int64:
        raise ValueError("hifloat8 scales must be numeric FP32 values, not packed CANN int64 qparam")
    _, _, full_lut = _tables(q.device)
    vals = full_lut[q.to(torch.int64)]
    s32 = scales.to(device=q.device, dtype=torch.float32)
    if s32.numel() == 1:
        return vals * s32.reshape(1)
    if s32.shape == q.shape[:-1]:
        return vals * s32[..., None]
    return vals * s32.reshape(q.shape[:-1])[..., None]


def gemm(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``dequant(a) @ dequant(w).T (+ bias)`` in FP32, rounded to BF16: ``[M, N]``."""
    out = dequantize(a_q, a_scales) @ dequantize(w_q, w_scales).T
    if bias is not None:
        out = out + bias.to(torch.float32)
    return out.to(torch.bfloat16)


def layer_norm_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of the BF16 LayerNorm (``layer_norm_cast``): ``(uint8[M, K], float32[...])``."""
    y = layer_norm_cast(x, weight, bias, eps)
    return quantize(y.reshape(-1, x.shape[-1]), scale=scale, per_tensor=per_tensor)


def rms_norm_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of the BF16 RMSNorm (``rms_norm``): ``(uint8[M, K], float32[...])``."""
    y = rms_norm(x.reshape(-1, x.shape[-1]), weight, eps)
    return quantize(y, scale=scale, per_tensor=per_tensor)


def add_rms_norm_quantize(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
):
    """``s = residual + x`` in FP32; the RMSNorm of ``s``, quantized: ``(s_out, (q[M, K], scales))``."""
    s, normed = add_rms_norm(x, residual, weight, eps)
    return s, quantize(normed.reshape(-1, x.shape[-1]), scale=scale, per_tensor=per_tensor)


def zero_centered_rms_norm_quantize(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of the BF16 zero-centered RMSNorm: ``(uint8[M, K], float32[...])``."""
    y = zero_centered_rms_norm(x.reshape(-1, x.shape[-1]), weight, eps)
    return quantize(y, scale=scale, per_tensor=per_tensor)


def add_zero_centered_rms_norm_quantize(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
):
    """``s = residual + x`` in FP32; zero-centered RMSNorm of ``s``, quantized: ``(s_out, (q[M, K], scales))``."""
    s = residual.float() + x.float()
    normed = zero_centered_rms_norm(s.reshape(-1, x.shape[-1]), weight, eps).to(x.dtype)
    return s.to(x.dtype), quantize(normed, scale=scale, per_tensor=per_tensor)


def _silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (gate / (1.0 + torch.exp(-gate))) * up


def silu_mul_quantize(
    gate_up: torch.Tensor,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of ``silu(gate) * up`` computed in FP32 from BF16 ``[M, 2K] = [gate | up]``."""
    if gate_up.ndim != 2 or gate_up.shape[1] % 2:
        raise ValueError("hifloat8 silu_mul_quantize expects a 2D [M, 2K] tensor")
    g, u = gate_up.to(torch.float32).chunk(2, dim=1)
    return quantize_values(_silu_mul(g, u), scale=scale, per_tensor=per_tensor)


def gemm_epilogue(
    x,
    weight,
    bias: torch.Tensor | None = None,
    *,
    activation: str | None = None,
    residual: torch.Tensor | None = None,
    row_mask: torch.Tensor | None = None,
    out_quant: bool = False,
    out_scale: torch.Tensor | float | None = None,
    out_per_tensor: bool = False,
):
    """HiFloat8 ``x @ weight.T`` with optional bias, row mask, activation, residual, or quantized output."""
    a = dequantize(*x)
    lead = tuple(a.shape[:-1])
    m, n = a.numel() // a.shape[-1], weight[0].numel() // weight[0].shape[-1]
    if row_mask is not None:
        if row_mask.numel() != m or tuple(row_mask.shape) not in ((m,), lead):
            raise ValueError(f"row_mask shape {tuple(row_mask.shape)} incompatible with rows {m} (lead {lead})")
        a = a * row_mask.to(device=a.device, dtype=torch.float32).reshape(*lead, 1)
    y = a @ dequantize(*weight).T
    if bias is not None:
        y = y + bias.to(torch.float32)
    if activation is not None:
        y = ACTIVATIONS[activation](y)
    if out_quant:
        return quantize_values(y, scale=out_scale, per_tensor=out_per_tensor)
    if residual is None:
        return y.to(torch.bfloat16)
    if tuple(residual.shape) not in ((m, n), lead + (n,)) or residual.numel() != m * n:
        raise ValueError(f"residual shape {tuple(residual.shape)} incompatible with output lead {lead}, N {n}")
    return (y.to(torch.bfloat16).float() + residual.to(device=y.device, dtype=torch.float32).reshape(*lead, n)).to(
        torch.bfloat16
    )


def gemm_glu_quantize(
    x,
    weight,
    *,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HiFloat8 of ``silu(x @ W_gate.T) * (x @ W_up.T)`` computed in FP32."""
    y = dequantize(*x) @ dequantize(*weight).T
    n = y.shape[1] // 2
    return quantize_values(_silu_mul(y[:, :n], y[:, n:]), scale=scale, per_tensor=per_tensor)


def qkv_rope_epilogue(
    x,
    weight,
    bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """HiFloat8 ``[Q | K | V] = x @ W.T + bias`` with rotate-half RoPE on Q and K heads."""
    return bf16_qkv_rope_epilogue(dequantize(*x), dequantize(*weight), bias, cos, sin, num_heads,
                                  head_dim).to(torch.bfloat16)


def qkv_rope_split(
    x,
    weight,
    bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``qkv_rope_epilogue`` as three ``[M, H, D]`` tensors, with no prescribed storage strides."""
    return qkv_rope_split_from(qkv_rope_epilogue, x, weight, bias, cos, sin, num_heads, head_dim)


def qkv_rope_split_from(
    project,
    x,
    weight,
    bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    num_heads: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bind a packed rotary projection and return its three attention views."""
    rows = x[0].shape[0]
    out = project(x, weight, bias, cos, sin, num_heads, head_dim)
    return out.view(rows, 3, num_heads, head_dim).unbind(1)


def qkv_rope_kvcache(
    x,
    weight,
    bias: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    num_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    start: int = 0,
    q_bnsd: bool = True,
):
    """HiF8 QKV projection with optional FP32 bias, FP32 half-split RoPE, and BF16 KV-cache write."""
    y = gemm(x[0], x[1], weight[0], weight[1], None)
    if bias is not None:
        y = y.float() + bias.to(device=y.device, dtype=torch.float32)
    rows = y.shape[0]
    q_dim, kv_dim = int(num_heads) * int(head_dim), int(kv_heads) * int(head_dim)
    q_raw, k_raw, v_raw = y.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_h = q_raw.view(rows, int(num_heads), int(head_dim)).float()
    k_h = k_raw.view(rows, int(kv_heads), int(head_dim)).float()
    v_h = v_raw.view(rows, int(kv_heads), int(head_dim)).to(torch.bfloat16)
    rot_half = int(cos.shape[-1])
    if rot_half > 0:
        c = cos.reshape(-1, rot_half)[:rows].to(device=y.device, dtype=torch.float32)[:, None, :]
        s = sin.reshape(-1, rot_half)[:rows].to(device=y.device, dtype=torch.float32)[:, None, :]
        r = 2 * rot_half
        q_rot = torch.cat((q_h[..., :rot_half] * c - q_h[..., rot_half:r] * s,
                           q_h[..., rot_half:r] * c + q_h[..., :rot_half] * s, q_h[..., r:]), dim=-1)
        k_rot = torch.cat((k_h[..., :rot_half] * c - k_h[..., rot_half:r] * s,
                           k_h[..., rot_half:r] * c + k_h[..., :rot_half] * s, k_h[..., r:]), dim=-1)
        q_bf, k_bf = q_rot.to(torch.bfloat16), k_rot.to(torch.bfloat16)
    else:
        q_bf, k_bf = q_h.to(torch.bfloat16), k_h.to(torch.bfloat16)
    start_int = int(start)
    k_cache[:, start_int : start_int + rows, :].copy_(k_bf.transpose(0, 1))
    v_cache[:, start_int : start_int + rows, :].copy_(v_h.transpose(0, 1))
    if q_bnsd:
        q_view = q_bf.transpose(0, 1).contiguous().transpose(0, 1)[None]
        return q_view, k_cache.transpose(0, 1)[None], v_cache.transpose(0, 1)[None]
    return q_bf[None].contiguous()


def qkv_norm_rope_kvcache(
    x,
    weight,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    start: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    *,
    emit_q_gate: bool = True,
    q_gate_interleaved: bool = False,
):
    """HiF8 QKV GEMM + zero-centered Q/K RMSNorm + partial RoPE + BF16 KV-cache write (no attention).

    ``x`` and ``weight`` are HiF8 ``(uint8, scale)`` pairs. Writes ``[start, start + M)`` of ``k_cache``
    and ``v_cache`` (``[KV, rows, D]`` BF16) and returns ``(q[1, H, M, D], gate[M, G])`` (or ``(None, None)``
    when ``emit_q_gate`` is False).
    """
    packed = gemm(x[0], x[1], weight[0], weight[1], None)
    m = packed.shape[0]
    rot_half = int(rotary_dim) // 2
    start_int = int(start)
    q_dim, kv_dim = num_heads * head_dim, num_kv_heads * head_dim
    if q_gate_interleaved:
        qg_raw, k_raw, v_raw = packed.split((2 * q_dim, kv_dim, kv_dim), dim=-1)
        qg = qg_raw.view(m, num_heads, 2, head_dim)
        q_raw, gate_rows = qg[:, :, 0, :].reshape(m, q_dim), qg[:, :, 1, :].reshape(m, q_dim).contiguous()
    else:
        q_raw, k_raw, v_raw, gate_rows = packed.split((q_dim, kv_dim, kv_dim, q_dim), dim=-1)
    q_normed = zero_centered_rms_norm(q_raw.reshape(-1, head_dim).contiguous(), q_norm, eps)
    k_normed = zero_centered_rms_norm(k_raw.reshape(-1, head_dim).contiguous(), k_norm, eps)
    if rot_half <= 0:
        q_rot, k_rot = q_normed.view(1, m, num_heads, head_dim), k_normed.view(1, m, num_kv_heads, head_dim)
    else:
        c_rows = cos.reshape(-1, cos.shape[-1])[:m, :rot_half].float().reshape(1, m, -1).contiguous()
        s_rows = sin.reshape(-1, sin.shape[-1])[:m, :rot_half].float().reshape(1, m, -1).contiguous()
        q_rot, k_rot = rope_full(
            q_normed.view(1, m, num_heads, head_dim),
            k_normed.view(1, m, num_kv_heads, head_dim),
            c_rows,
            s_rows,
            int(rotary_dim),
        )
    k_cache[:, start_int : start_int + m].copy_(k_rot[0].transpose(0, 1))
    v_cache[:, start_int : start_int + m].copy_(v_raw.view(m, num_kv_heads, head_dim).transpose(0, 1))
    return (q_rot[0].transpose(0, 1).contiguous(), gate_rows) if emit_q_gate else (None, None)


def quant_prompt_kv(prompt_kv: torch.Tensor, extra_rows: int):
    """Reference prompt-KV HiFloat8 pre-quantization into ``(cache_hf8, kv_scales, scales_5)``."""
    if prompt_kv.ndim != 6 or prompt_kv.shape[1] != 2 or int(extra_rows) < 0:
        return None
    n_slots, _, _, kv_h, p, d = prompt_kv.shape
    cap = p + int(extra_rows)
    cache_hf8 = torch.zeros((n_slots, 2, 1, kv_h, cap, d), dtype=torch.uint8, device=prompt_kv.device)
    kv_scales_all = torch.empty((n_slots, 2), dtype=torch.float32, device=prompt_kv.device)
    scales_5_all = torch.empty((n_slots, 5), dtype=torch.float32, device=prompt_kv.device)
    p_s = float(1.0 / HIFLOAT8_DYN_MAX)
    for idx in range(n_slots):
        k_q, k_s = quantize(prompt_kv[idx, 0].reshape(-1, d), per_tensor=True)
        v_q, v_s = quantize(prompt_kv[idx, 1].reshape(-1, d), per_tensor=True)
        cache_hf8[idx, 0, 0, :, :p].copy_(k_q.view(kv_h, p, d))
        cache_hf8[idx, 1, 0, :, :p].copy_(v_q.view(kv_h, p, d))
        ks = float(k_s.reshape(-1)[0])
        vs = float(v_s.reshape(-1)[0])
        kv_scales_all[idx, 0] = ks
        kv_scales_all[idx, 1] = vs
        scales_5_all[idx] = torch.tensor(
            [1.0, ks, vs, p_s, 0.0], device=prompt_kv.device, dtype=torch.float32
        )
    return cache_hf8, kv_scales_all, scales_5_all


def qkv_norm_rope_kvcache_hf8(
    x,
    weight,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    keys_hf8: torch.Tensor,
    vals_hf8: torch.Tensor,
    kv_scales: torch.Tensor,
    start: int,
    num_heads: int,
    kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
):
    """Reference HiF8 Q/K/V epilogue appending quantized K/V into HiF8 caches and emitting per-row Q."""
    m = x[0].numel() // x[0].shape[-1]
    rot_half = int(rotary_dim) // 2
    start_int = int(start)
    q_dim, kv_dim = num_heads * head_dim, kv_heads * head_dim
    packed = gemm(x[0], x[1], weight[0], weight[1], None)
    q_raw, k_raw, v_raw, gate_rows = packed.split((q_dim, kv_dim, kv_dim, q_dim), dim=-1)
    q_normed = zero_centered_rms_norm(q_raw.reshape(-1, head_dim).contiguous(), q_norm, eps)
    k_normed = zero_centered_rms_norm(k_raw.reshape(-1, head_dim).contiguous(), k_norm, eps)
    c_rows = cos.reshape(-1, cos.shape[-1])[:m, :rot_half].float().reshape(1, m, -1).contiguous()
    s_rows = sin.reshape(-1, sin.shape[-1])[:m, :rot_half].float().reshape(1, m, -1).contiguous()
    q_rot, k_rot = rope_full(
        q_normed.view(1, m, num_heads, head_dim),
        k_normed.view(1, m, kv_heads, head_dim),
        c_rows,
        s_rows,
        int(rotary_dim),
    )
    k_plane = k_rot[0].transpose(0, 1).contiguous()
    v_plane = v_raw.view(m, kv_heads, head_dim).transpose(0, 1).contiguous()
    k_q, _ = quantize(k_plane.reshape(-1, head_dim), scale=kv_scales[0], per_tensor=True)
    v_q, _ = quantize(v_plane.reshape(-1, head_dim), scale=kv_scales[-1], per_tensor=True)
    keys_hf8[:, start_int : start_int + m].copy_(k_q.view(kv_heads, m, head_dim))
    vals_hf8[:, start_int : start_int + m].copy_(v_q.view(kv_heads, m, head_dim))
    q_q, q_row_s = quantize(q_rot[0].reshape(m, num_heads * head_dim), per_tensor=False)
    q_bnsd_hf8 = q_q.view(m, num_heads, head_dim).transpose(0, 1).contiguous()
    return q_bnsd_hf8, q_row_s.float().reshape(m), gate_rows


def gemm_rope(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None,
    table: torch.Tensor,
    q_dim: int,
    k_dim: int,
    head_dim: int,
) -> torch.Tensor:
    """HiFloat8 QKV GEMM with bias and RoPE applied to FP32 accumulator (``rope_pair_permutation`` weights)."""
    acc = dequantize(a_q, a_scales) @ dequantize(w_q, w_scales).T
    if bias is not None:
        acc = acc + bias.to(torch.float32)
    m = acc.shape[0]
    rot, half = q_dim + k_dim, head_dim // 2
    cos, sin = rope_table_cos_sin(table)
    c, s = cos[:, None, :], sin[:, None, :]
    pairs = acc[:, :rot].reshape(m, rot // head_dim, half, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    roped = torch.cat((a * c - b * s, b * c + a * s), dim=-1).reshape(m, rot)
    return torch.cat((roped, acc[:, rot:]), dim=1).to(torch.bfloat16)


def gemm_silu_mul(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """HiFloat8 Gate/up GEMM (``gate_up_interleave`` weights) -> ``silu(gate) * up`` ``[M, N/2]`` BF16."""
    acc = dequantize(a_q, a_scales) @ dequantize(w_q, w_scales).T
    if bias is not None:
        acc = acc + bias.to(torch.float32)
    return _silu_mul(acc[:, 0::2], acc[:, 1::2]).to(torch.bfloat16)


def gemm_residual(
    a_q: torch.Tensor,
    a_scales: torch.Tensor,
    w_q: torch.Tensor,
    w_scales: torch.Tensor,
    residual: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``a @ w.T (+ bias) + residual`` in FP32, rounded once to BF16."""
    acc = dequantize(a_q, a_scales) @ dequantize(w_q, w_scales).T
    if bias is not None:
        acc = acc + bias.to(torch.float32)
    return (acc + residual.to(torch.float32)).to(torch.bfloat16)


# ------------------------------------------------------------------ HiFloat8 Attention & GDN


def _visible_kv_mask(
    q: torch.Tensor, k_len: int, mask: torch.Tensor | None, causal: bool
) -> torch.Tensor | None:
    if mask is None and not causal:
        return None
    vis = None
    if mask is not None:
        vis = mask if mask.dtype == torch.bool else (mask > float("-inf"))
        if vis.device != q.device:
            vis = vis.to(device=q.device)
    if causal:
        keep = torch.ones((q.shape[-2], k_len), dtype=torch.bool, device=q.device).tril()
        vis = keep if vis is None else (vis & keep)
    return vis if vis.ndim == 1 else vis.any(dim=-2)


def _masked_per_tensor_scale(x: torch.Tensor, vis_kv: torch.Tensor) -> torch.Tensor:
    x32 = x.to(torch.float32)
    vis = vis_kv.unsqueeze(-1).expand_as(x32)
    abs_vis = torch.where(vis & ~torch.isnan(x32), x32.abs(), torch.zeros_like(x32))
    return (abs_vis.amax() / HIFLOAT8_DYN_MAX).reshape(1)


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float | None = None,
    mask: torch.Tensor | None = None,
    causal: bool = False,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
    quantize_probs: bool = True,
) -> torch.Tensor:
    """HiFloat8 scaled dot-product attention on ``[B, H, L, D]`` tensors."""
    if k.shape[1] != q.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    vis_kv = _visible_kv_mask(q, k.shape[2], mask, causal)
    if k_scale is None and vis_kv is not None:
        k_scale = _masked_per_tensor_scale(k, vis_kv)
    if v_scale is None and vis_kv is not None:
        v_scale = _masked_per_tensor_scale(v, vis_kv)
    q_hat = dequantize(*quantize(q, scale=q_scale, per_tensor=True))
    k_hat = dequantize(*quantize(k, scale=k_scale, per_tensor=True))
    v_hat = dequantize(*quantize(v, scale=v_scale, per_tensor=True))
    if vis_kv is not None:
        k_hat = torch.where(vis_kv.unsqueeze(-1), k_hat, torch.zeros_like(k_hat))
        v_hat = torch.where(vis_kv.unsqueeze(-1), v_hat, torch.zeros_like(v_hat))
    inv_sqrt_d = q.shape[-1] ** -0.5 if scale is None else scale
    scores = (q_hat @ k_hat.transpose(-1, -2)) * inv_sqrt_d
    if mask is not None:
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, float("-inf"))
        else:
            scores = scores + mask.float()
    if causal:
        keep = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~keep, float("-inf"))
    if mask is None and not causal:
        probs = scores.softmax(-1)
        if quantize_probs:
            ps = 1.0 / HIFLOAT8_DYN_MAX if p_scale is None else p_scale
            probs = dequantize(*quantize_values(probs, scale=ps, per_tensor=True))
        return (probs @ v_hat).to(q.dtype)
    empty = (scores == float("-inf")).all(dim=-1, keepdim=True)
    probs = scores.masked_fill(empty, 0).softmax(-1)
    if quantize_probs:
        ps = 1.0 / HIFLOAT8_DYN_MAX if p_scale is None else p_scale
        probs = dequantize(*quantize_values(probs, scale=ps, per_tensor=True))
    return (probs @ v_hat).masked_fill(empty, 0).to(q.dtype)


def gated_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    *,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 causal attention on packed ``[T, H, D]`` tensors multiplied by ``sigmoid(gate)``."""
    t = q.shape[0]
    o = attention(
        q.transpose(0, 1)[None],
        k.transpose(0, 1)[None],
        v.transpose(0, 1)[None],
        scale=scale,
        causal=True,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        p_scale=p_scale,
    )
    return gate_output(o[0].transpose(0, 1).reshape(t, -1), gate)


def prefix_kvcache_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefix_len: torch.Tensor,
    new_pos: int,
    *,
    flash_mask: torch.Tensor | None = None,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 attention of ``M`` new tokens over cached prefix + own keys."""
    b, m = q.shape[:2]
    rows = torch.arange(k_cache.shape[1], device=q.device)
    keep = (rows[None] < prefix_len.reshape(-1, 1)) | ((rows >= new_pos) & (rows < new_pos + m))[None]
    keep = keep[:, None, :].expand(b, m, -1)
    if flash_mask is not None:
        t = torch.arange(m, device=q.device)[None, :, None]
        keep = keep & (t < flash_mask[:, 0, None, :, 0]) & (t >= flash_mask[:, 0, None, :, 1])
    o = attention(
        q.transpose(1, 2),
        k_cache.transpose(1, 2),
        v_cache.transpose(1, 2),
        scale=scale,
        mask=keep[:, None],
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        p_scale=p_scale,
    )
    return o.transpose(1, 2).reshape(b, m, -1)


def gated_kvcache_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    prefix_len: torch.Tensor,
    new_pos: int,
    gate: torch.Tensor,
    *,
    flash_mask: torch.Tensor | None = None,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """HiFloat8 ``prefix_kvcache_attention`` multiplied by ``sigmoid(gate)``."""
    o = prefix_kvcache_attention(
        q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, scale=scale,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return gate_output(o, gate)


def quant_prefill_kv(prompt_kv_slot: torch.Tensor):
    """Reference single-slot prompt-KV quantization -> ``(k_q, k_s, v_q, v_s)``."""
    kv_h, p, d = prompt_kv_slot.shape[-3:]
    k_q, k_s = quantize(prompt_kv_slot[0].reshape(-1, d), per_tensor=True)
    v_q, v_s = quantize(prompt_kv_slot[1].reshape(-1, d), per_tensor=True)
    return k_q.view(kv_h, p, d), k_s.reshape(1), v_q.view(kv_h, p, d), v_s.reshape(1)


def qkv_norm_rope_prefill_hf8(
    x,
    weight,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_bnsd: torch.Tensor,
    v_bnsd: torch.Tensor,
    num_heads: int,
    kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
):
    """Reference fused HiF8 prefill QKV epilogue emitting per-row HiF8 Q and writing BF16 KV cache."""
    q_bnsd, gate_out = qkv_norm_rope_kvcache(
        x, weight, q_norm, k_norm, cos, sin, k_bnsd, v_bnsd, 0, num_heads, kv_heads,
        head_dim, rotary_dim, eps, emit_q_gate=True, q_gate_interleaved=True,
    )
    m = q_bnsd.shape[1]
    q_q, q_row_s = quantize(q_bnsd.transpose(0, 1).reshape(m, num_heads * head_dim), per_tensor=False)
    q_bnsd_hf8 = q_q.view(m, num_heads, head_dim).transpose(0, 1).contiguous()
    return q_bnsd_hf8, q_row_s.float().reshape(m), gate_out


def cube_prefill_causal(
    q_bnsd_hf8: torch.Tensor,
    q_row_scales: torch.Tensor | None,
    k_bnsd_hf8: torch.Tensor,
    k_scale: torch.Tensor,
    v_bnsd_hf8: torch.Tensor,
    v_scale: torch.Tensor,
    gate_thd: torch.Tensor,
    *,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Reference HiF8 Cube causal prefill attention contract (independently profiled operator)."""
    h, s, d = q_bnsd_hf8.shape
    kv = k_bnsd_hf8.shape[0]
    dev = q_bnsd_hf8.device
    if q_row_scales is not None:
        q_s = q_row_scales.float().reshape(s, 1)
    else:
        q_s = torch.as_tensor(1.0 if q_scale is None else q_scale, dtype=torch.float32, device=dev).reshape(1)
    k_s = torch.as_tensor(1.0 if k_scale is None else k_scale, dtype=torch.float32, device=dev).reshape(1)
    v_s = torch.as_tensor(1.0 if v_scale is None else v_scale, dtype=torch.float32, device=dev).reshape(1)
    qf = dequantize(q_bnsd_hf8.permute(1, 0, 2).reshape(s, -1), q_s).view(s, h, d)
    kf = dequantize(k_bnsd_hf8.permute(1, 0, 2).reshape(s, -1), k_s).view(s, kv, d)
    vf = dequantize(v_bnsd_hf8.permute(1, 0, 2).reshape(s, -1), v_s).view(s, kv, d)
    groups = h // kv
    kf = kf.repeat_interleave(groups, dim=1)
    vf = vf.repeat_interleave(groups, dim=1)
    keep = torch.ones(s, s, dtype=torch.bool, device=q_bnsd_hf8.device).tril()
    scores = (qf.transpose(0, 1).float() @ kf.permute(1, 2, 0).float()) * (
        d ** -0.5 if scale is None else float(scale)
    )
    scores = scores.masked_fill(~keep, float("-inf"))
    probs = scores.softmax(-1)
    out = (probs @ vf.transpose(0, 1).float()).transpose(0, 1).reshape(s, h * d).to(gate_thd.dtype)
    return gate_output(out, gate_thd.reshape(s, -1))


def cube_action_splitkv(
    q_bnsd_hf8: torch.Tensor,
    q_row_scales: torch.Tensor | None,
    k_cache_hf8: torch.Tensor,
    v_cache_hf8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    gate_thd: torch.Tensor,
    *,
    seq_len: int,
    flash_mask: torch.Tensor | None = None,
    scale: float | None = None,
    q_scale: torch.Tensor | float | None = None,
    p_scale: torch.Tensor | float | None = None,
    scales_5: torch.Tensor | None = None,
    emit_hf8: bool = False,
    out_scale: torch.Tensor | float | None = None,
):
    """Reference HiF8 Cube action split-KV attention contract (independently profiled operator)."""
    q4 = q_bnsd_hf8.unsqueeze(0) if q_bnsd_hf8.ndim == 3 else q_bnsd_hf8
    k4 = k_cache_hf8.unsqueeze(0) if k_cache_hf8.ndim == 3 else k_cache_hf8
    v4 = v_cache_hf8.unsqueeze(0) if v_cache_hf8.ndim == 3 else v_cache_hf8
    b, h, m, d = q4.shape
    kv_h = k4.shape[1]
    l_val = int(seq_len)
    q_flat = q4.permute(0, 2, 1, 3).reshape(b * m, -1)
    if q_row_scales is not None:
        q_s = q_row_scales.float().reshape(b * m, 1)
    elif q_scale is not None:
        q_s = (
            q_scale
            if torch.is_tensor(q_scale)
            else torch.tensor([float(q_scale)], dtype=torch.float32, device=q4.device)
        )
    elif scales_5 is not None:
        q_s = scales_5.reshape(-1)[0:1]
    else:
        q_s = torch.ones((1,), dtype=torch.float32, device=q4.device)
    k_s = k_scale if torch.is_tensor(k_scale) else torch.tensor([float(k_scale)], dtype=torch.float32, device=q4.device)
    v_s = v_scale if torch.is_tensor(v_scale) else torch.tensor([float(v_scale)], dtype=torch.float32, device=q4.device)
    qf = dequantize(q_flat, q_s).view(b, m, h, d).transpose(1, 2)
    kf = dequantize(k4[:, :, :l_val].reshape(b, -1), k_s).view(b, kv_h, l_val, d)
    vf = dequantize(v4[:, :, :l_val].reshape(b, -1), v_s).view(b, kv_h, l_val, d)
    groups = h // kv_h
    kf = kf.repeat_interleave(groups, dim=1)
    vf = vf.repeat_interleave(groups, dim=1)
    scores = (qf.float() @ kf.transpose(-1, -2).float()) * (d ** -0.5 if scale is None else float(scale))
    if flash_mask is not None:
        fm = flash_mask.reshape(b, l_val, 2)
        r_idx = torch.arange(m, device=q4.device)[None, :, None]
        keep = (r_idx < fm[:, None, :, 0]) & (r_idx >= fm[:, None, :, 1])
        scores = scores.masked_fill(~keep.unsqueeze(1), float("-inf"))
    empty = (scores == float("-inf")).all(dim=-1, keepdim=True)
    probs = scores.masked_fill(empty, 0.0).softmax(dim=-1)
    ctx = (probs @ vf.float()).masked_fill(empty, 0.0)
    out = ctx.permute(0, 2, 1, 3).reshape(b * m, -1).to(gate_thd.dtype)
    out = gate_output(out, gate_thd.reshape(b * m, -1))
    if emit_hf8:
        if out_scale is None:
            oq, os_out = quantize(out, per_tensor=False)
            return oq, os_out.float().reshape(b * m)
        oq, os_out = quantize(out, scale=out_scale, per_tensor=True)
        return oq, os_out.reshape(1)
    return out


def modulated_rms_norm_quantize(
    x: torch.Tensor,
    modulation: torch.Tensor,
    eps: float,
    *,
    pinned_modulation: torch.Tensor | None = None,
    pinned_rows: torch.Tensor | None = None,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """Fused ``modulated_rms_norm`` + HiFloat8 quantization -> ``((q[B*L, K], scales), gate)``."""
    normed, gate = modulated_rms_norm(
        x, modulation, eps, pinned_modulation=pinned_modulation, pinned_rows=pinned_rows
    )
    q_pair = quantize(normed.reshape(-1, normed.shape[-1]), scale=scale, per_tensor=per_tensor)
    return q_pair, gate


def gated_residual_modulated_rms_norm_quantize(
    residual: torch.Tensor,
    branch: torch.Tensor,
    branch_gate: torch.Tensor,
    modulation: torch.Tensor,
    eps: float,
    *,
    pinned_modulation: torch.Tensor | None = None,
    pinned_rows: torch.Tensor | None = None,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Fused ``gated_residual_modulated_rms_norm`` + HiFloat8 quantization -> ``((q[B*L, K], scales), gate, s)``."""
    normed, gate, s = gated_residual_modulated_rms_norm(
        residual, branch, branch_gate, modulation, eps,
        pinned_modulation=pinned_modulation, pinned_rows=pinned_rows,
    )
    q_pair = quantize(normed.reshape(-1, normed.shape[-1]), scale=scale, per_tensor=per_tensor)
    return q_pair, gate, s


def identity_layer_norms_quantize(
    residual: torch.Tensor,
    branch: torch.Tensor,
    branch_gate: torch.Tensor,
    input_modulation: torch.Tensor,
    post_modulation: torch.Tensor,
    eps: float,
    *,
    pinned_input_modulation: torch.Tensor | None = None,
    pinned_post_modulation: torch.Tensor | None = None,
    pinned_rows: torch.Tensor | None = None,
    scale: torch.Tensor | float | None = None,
    per_tensor: bool = False,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Fused ``identity_layer_norms_`` + HiFloat8 quantization -> ``(gate, (q[B*L, K], scales))``."""
    gate = identity_layer_norms_(
        residual, branch, branch_gate, input_modulation, post_modulation, eps,
        pinned_input_modulation=pinned_input_modulation,
        pinned_post_modulation=pinned_post_modulation,
        pinned_rows=pinned_rows,
    )
    q_pair = quantize(branch.reshape(-1, branch.shape[-1]), scale=scale, per_tensor=per_tensor)
    return gate, q_pair


def identity_mlp_chain(
    h: torch.Tensor,
    branch: torch.Tensor | None,
    gate: torch.Tensor | None,
    gate_up_weights,
    down_weights,
    gate_up_act_scales,
    down_act_scales,
    modulations,
    eps: float,
    *,
    pinned_modulations=None,
    pinned_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run a sequence of static HiFloat8 Identity-Mixer + SwiGLU MLP Action layers."""
    if branch is not None:
        h = h.clone()
        branch = branch.clone()
    for k in range(len(gate_up_weights)):
        m_in = modulations[2 * k]
        m_post = modulations[2 * k + 1]
        if pinned_rows is not None and pinned_modulations is not None:
            pm_in = pinned_modulations[2 * k]
            pm_post = pinned_modulations[2 * k + 1]
        else:
            pm_in = pm_post = None
        if k == 0 and branch is None:
            normed0, gate0 = modulated_rms_norm(
                h, m_in, eps, pinned_modulation=pm_in, pinned_rows=pinned_rows
            )
            nq, gate, h = gated_residual_modulated_rms_norm_quantize(
                h, normed0, gate0, m_post, eps,
                pinned_modulation=pm_post, pinned_rows=pinned_rows,
                scale=gate_up_act_scales[k], per_tensor=True,
            )
        else:
            gate, nq = identity_layer_norms_quantize(
                h, branch, gate, m_in, m_post, eps,
                pinned_input_modulation=pm_in, pinned_post_modulation=pm_post, pinned_rows=pinned_rows,
                scale=gate_up_act_scales[k], per_tensor=True,
            )
        hid_q = gemm_glu_quantize(nq, gate_up_weights[k], scale=down_act_scales[k], per_tensor=True)
        branch = gemm_epilogue(hid_q, down_weights[k]).reshape(h.shape)
    return h, branch, gate


def post_attn_mlp_norm(
    attn_in,
    residual: torch.Tensor,
    o_weight,
    post_norm: torch.Tensor,
    gate_up_weight,
    down_weight,
    next_norm: torch.Tensor,
    eps: float,
    *,
    gate_up_act_scale,
    down_act_scale,
    o_act_scale=None,
    next_act_scale=None,
) -> tuple[torch.Tensor, torch.Tensor | None, tuple[torch.Tensor, torch.Tensor] | None]:
    """Fused static HiFloat8 ``o_proj -> add_rms_norm_quantize -> SwiGLU MLP -> add_rms_norm(_quantize)``."""
    attn_q = quantize(attn_in, scale=o_act_scale, per_tensor=True) if o_act_scale is not None else attn_in
    o_out = gemm_epilogue(attn_q, o_weight).reshape(residual.shape)
    h, mid_q = add_rms_norm_quantize(
        o_out, residual, post_norm, eps, scale=gate_up_act_scale, per_tensor=True
    )
    hid_q = gemm_glu_quantize(mid_q, gate_up_weight, scale=down_act_scale, per_tensor=True)
    d_out = gemm_epilogue(hid_q, down_weight).reshape(h.shape)
    if next_act_scale is not None:
        h_out, next_q = add_rms_norm_quantize(
            d_out, h, next_norm, eps, scale=next_act_scale, per_tensor=True
        )
        return h_out, None, next_q
    h_out, normed_bf16 = add_rms_norm(d_out, h, next_norm, eps)
    return h_out, normed_bf16, None


def gated_post_attn_mlp(
    attn_in,
    residual: torch.Tensor,
    branch_gate: torch.Tensor,
    o_weight,
    post_mod: torch.Tensor,
    gate_up_weight,
    down_weight,
    eps: float,
    *,
    gate_up_act_scale,
    down_act_scale,
    o_act_scale=None,
    pinned_post_mod: torch.Tensor | None = None,
    pinned_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused static HiFloat8 ``o_proj -> gated_residual_modulated_rms_norm_quantize -> SwiGLU MLP``."""
    attn_q = quantize(attn_in, scale=o_act_scale, per_tensor=True) if o_act_scale is not None else attn_in
    mixed = gemm_epilogue(attn_q, o_weight).reshape(residual.shape)
    mid_q, post_gate, h_out = gated_residual_modulated_rms_norm_quantize(
        residual, mixed, branch_gate, post_mod, eps,
        pinned_modulation=pinned_post_mod, pinned_rows=pinned_rows,
        scale=gate_up_act_scale, per_tensor=True,
    )
    hid_q = gemm_glu_quantize(mid_q, gate_up_weight, scale=down_act_scale, per_tensor=True)
    branch_out = gemm_epilogue(hid_q, down_weight).reshape(residual.shape)
    return h_out, branch_out, post_gate
