"""Vision & Prefill coupled dataflow operators for Ascend 950DT (``ascend:dataflow``)."""

from __future__ import annotations

import math
import struct
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _aot, _capture, _native
from xinfer.ops.backends.ascend.bf16 import (
    attn as bf16_attn,
    gemm as bf16_gemm,
    gdn_gated_rms_norm as bf16_gdn_grn,
    norm as bf16_norm,
    rope as bf16_rope,
)
from xinfer.ops.backends.ascend.dataflow import DATAFLOW_NATIVE, DATAFLOW_PRIORITY
from xinfer.ops.registry import register

_WARMUP_LOCK = Lock()

_VISION_PREFILL_KERNELS = (
    "dataflow_vision_gemm_epilogue",
    "dataflow_vision_layernorm_cast",
    "dataflow_vision_res_layernorm",
    "dataflow_prefill_gemm_swiglu",
    "dataflow_prefill_gdn_prestate",
    "dataflow_prefill_qkv_norm_split",
    "dataflow_prefill_rope_d64_bhsd",
    "dataflow_prefill_attn_gate",
)


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _device_index(device: torch.device) -> int:
    if device.index is None and device.type == "npu":
        return int(torch.npu.current_device())
    return 0 if device.index is None else int(device.index)


def _has_kernel(name: str) -> bool:
    if not _native.enabled():
        return False
    lib = _native.core_library()
    tvm_lib = _native.lib
    has_c = lib is not None and _native.has_symbol(lib, f"xinfer_aot_{name}_call")
    has_ffi = tvm_lib is not None and hasattr(tvm_lib, name)
    return has_c or has_ffi


def _has_vision_prefill_kernels() -> bool:
    return all(_has_kernel(name) for name in _VISION_PREFILL_KERNELS)


def _ensure_warmed(device: torch.device) -> None:
    if device.type != "npu":
        return
    idx = _device_index(device)
    key = f"dataflow:vision_prefill:{idx}"
    if _native.warmup(key):
        return
    if _capture.stream_capturing(device):
        raise RuntimeError("dataflow vision_prefill kernels must be warmed eagerly before NPU graph capture")
    with _WARMUP_LOCK:
        if _native.warmup(key):
            return
        with torch.npu.device(device):
            eps_b = _bits(1e-6)
            inv64_b = _bits(1.0 / 64.0)
            inv256_b = _bits(1.0 / 256.0)

            vx = torch.zeros((16, 64), dtype=torch.bfloat16, device=device)
            vw = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)
            vb = torch.zeros((64,), dtype=torch.bfloat16, device=device)
            vo = torch.empty((16, 64), dtype=torch.bfloat16, device=device)
            _aot.launch("dataflow_vision_gemm_epilogue", (vo, vx, vw, vb, vo), (16, 64, 64, 1, 1, 0, 0))

            lx = torch.zeros((1, 64), dtype=torch.bfloat16, device=device)
            lo = torch.empty((1, 64), dtype=torch.bfloat16, device=device)
            _aot.launch("dataflow_vision_layernorm_cast", (lo, lx, vb, vb), (eps_b, inv64_b, 1, 64, 0, 0))
            _aot.launch(
                "dataflow_vision_res_layernorm",
                (lo, lo, lx, lx, vb, vb, vb),
                (eps_b, inv64_b, 1, 64, 0, 0, 0, 0),
            )

            gw = torch.zeros((128, 64), dtype=torch.bfloat16, device=device)
            _aot.launch("dataflow_prefill_gemm_swiglu", (vo, vx, gw, vb), (16, 64, 64, 0, 0))

            gqkv = torch.zeros((1, 6144), dtype=torch.bfloat16, device=device)
            gzba = torch.zeros((1, 2080), dtype=torch.bfloat16, device=device)
            gtaps = torch.zeros((4, 6144), dtype=torch.bfloat16, device=device)
            gf32 = torch.zeros((16,), dtype=torch.float32, device=device)
            gq = torch.empty((1, 16, 128), dtype=torch.bfloat16, device=device)
            gk = torch.empty((1, 16, 128), dtype=torch.bfloat16, device=device)
            gv = torch.empty((1, 16, 128), dtype=torch.bfloat16, device=device)
            gbeta = torch.empty((1, 16), dtype=torch.bfloat16, device=device)
            gg = torch.empty((1, 16), dtype=torch.float32, device=device)
            _aot.launch(
                "dataflow_prefill_gdn_prestate",
                (gq, gk, gv, gbeta, gg, gqkv, gzba, gtaps, gf32, gf32),
                (1, 16, 16, 128, 128, 6144, 2080),
            )

            packed = torch.zeros((1, 5120), dtype=torch.bfloat16, device=device)
            qkn = torch.zeros((256,), dtype=torch.bfloat16, device=device)
            pq = torch.empty((8, 1, 256), dtype=torch.bfloat16, device=device)
            pk = torch.empty((2, 1, 256), dtype=torch.bfloat16, device=device)
            pv = torch.empty((2, 1, 256), dtype=torch.bfloat16, device=device)
            pgate = torch.empty((1, 2048), dtype=torch.bfloat16, device=device)
            _aot.launch(
                "dataflow_prefill_qkv_norm_split",
                (pq, pk, pv, pgate, packed, qkn, qkn),
                (eps_b, inv256_b, 1, 0, 0),
            )

            pcs = torch.zeros((1, 1, 32), dtype=torch.float32, device=device)
            _aot.launch(
                "dataflow_prefill_rope_d64_bhsd",
                (pq, pk, pq, pk, pcs, pcs),
                (1, 1, 8, 2, 32),
            )

            ao = torch.empty((1, 2048), dtype=torch.bfloat16, device=device)
            _aot.launch(
                "dataflow_prefill_attn_gate",
                (ao, pgate, pgate),
                (1, 8, 256, 0),
            )
            torch.npu.synchronize(device)
        _native.mark_warm(key)


def _norm_weight_ok(t: torch.Tensor, device: torch.device, cols: int) -> bool:
    return (
        t is not None
        and t.device == device
        and t.dtype in (torch.bfloat16, torch.float32)
        and tuple(t.shape) == (cols,)
        and t.is_contiguous()
    )


def _gemm_epilogue_ok(x, weight, bias, activation, residual, residual_gate, row_class, row_scale) -> bool:
    if (
        not _has_kernel("dataflow_vision_gemm_epilogue")
        or x.device.type != "npu"
        or weight.device != x.device
        or x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.shape[1] != weight.shape[1]
    ):
        return False
    if residual_gate is not None or row_class is not None or row_scale is not None:
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if m < 16 or k < 64 or n < 64 or (k % 64) != 0 or (n % 64) != 0:
        return False
    if bias is not None and (
        bias.device != x.device
        or bias.dtype not in (torch.bfloat16, torch.float32)
        or tuple(bias.shape) != (n,)
        or not bias.is_contiguous()
    ):
        return False
    if activation in ("gelu_tanh", "gelu", None) and residual is None:
        return True
    if (
        activation is None
        and residual is not None
        and residual.device == x.device
        and residual.dtype == torch.bfloat16
        and tuple(residual.shape) == (m, n)
        and residual.is_contiguous()
    ):
        return True
    return False


@register(
    "gemm_epilogue",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
)
def gemm_epilogue(
    x,
    weight,
    bias=None,
    *,
    activation=None,
    residual=None,
    residual_gate=None,
    row_class=None,
    row_scale=None,
):
    if not _gemm_epilogue_ok(x, weight, bias, activation, residual, residual_gate, row_class, row_scale):
        return bf16_gemm.gemm_epilogue(
            x,
            weight,
            bias,
            activation=activation,
            residual=residual,
            residual_gate=residual_gate,
            row_class=row_class,
            row_scale=row_scale,
        )
    _ensure_warmed(x.device)
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    act_mode = 1 if activation == "gelu_tanh" else (2 if activation == "gelu" else 0)
    has_bias = int(bias is not None)
    has_residual = int(residual is not None)
    bias_is_f32 = int(bias.dtype == torch.float32) if has_bias else 0
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    bias_arg = bias if has_bias else x
    res_arg = residual if has_residual else out
    if not _aot.launch(
        "dataflow_vision_gemm_epilogue",
        (out, x, weight, bias_arg, res_arg),
        (m, n, k, act_mode, has_bias, has_residual, bias_is_f32),
    ):
        return bf16_gemm.gemm_epilogue(
            x,
            weight,
            bias,
            activation=activation,
            residual=residual,
            residual_gate=residual_gate,
            row_class=row_class,
            row_scale=row_scale,
        )
    return out


def _layer_norm_ok(x, weight, bias, eps) -> bool:
    if (
        not _has_kernel("dataflow_vision_layernorm_cast")
        or x.device.type != "npu"
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.ndim not in (2, 3)
    ):
        return False
    cols = int(x.shape[-1])
    rows = int(x.numel() // cols) if cols > 0 else 0
    if rows < 1 or not (64 <= cols <= 4096) or (cols % 64) != 0:
        return False
    if not (_norm_weight_ok(weight, x.device, cols) and _norm_weight_ok(bias, x.device, cols)):
        return False
    return math.isfinite(float(eps)) and 0.0 < float(eps) <= torch.finfo(torch.float32).max


@register(
    "layer_norm_cast",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
)
def layer_norm_cast(x, weight, bias, eps):
    if not _layer_norm_ok(x, weight, bias, eps):
        return bf16_norm.layer_norm_cast(x, weight, bias, eps)
    _ensure_warmed(x.device)
    cols = int(x.shape[-1])
    rows = int(x.numel() // cols)
    out = torch.empty_like(x)
    if not _aot.launch(
        "dataflow_vision_layernorm_cast",
        (out, x, weight, bias),
        (
            _bits(eps),
            _bits(1.0 / cols),
            rows,
            cols,
            int(weight.dtype == torch.float32),
            int(bias.dtype == torch.float32),
        ),
    ):
        return bf16_norm.layer_norm_cast(x, weight, bias, eps)
    return out


@register(
    "add_layer_norm_cast",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
)
def add_layer_norm_cast(x, residual, weight, bias, eps, *, proj_bias=None):
    """Fused ``sum = bf16(x + residual (+ proj_bias))``, ``norm = layer_norm_cast(sum, weight, bias, eps)``."""
    cols = int(x.shape[-1])
    rows = int(x.numel() // cols) if cols > 0 else 0
    has_pb = int(proj_bias is not None)
    if not (
        _has_kernel("dataflow_vision_res_layernorm")
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and residual.device == x.device
        and residual.dtype == torch.bfloat16
        and residual.shape == x.shape
        and residual.is_contiguous()
        and rows >= 1
        and 64 <= cols <= 4096
        and (cols % 64) == 0
        and _norm_weight_ok(weight, x.device, cols)
        and _norm_weight_ok(bias, x.device, cols)
        and (not has_pb or _norm_weight_ok(proj_bias, x.device, cols))
        and math.isfinite(float(eps))
        and 0.0 < float(eps) <= torch.finfo(torch.float32).max
    ):
        return bf16_norm.add_layer_norm_cast(x, residual, weight, bias, eps, proj_bias=proj_bias)
    _ensure_warmed(x.device)
    res_out = torch.empty_like(x)
    norm_out = torch.empty_like(x)
    pb_arg = proj_bias if has_pb else weight
    pb_f32 = int(proj_bias.dtype == torch.float32) if has_pb else 0
    if not _aot.launch(
        "dataflow_vision_res_layernorm",
        (norm_out, res_out, x, residual, pb_arg, weight, bias),
        (
            _bits(eps),
            _bits(1.0 / cols),
            rows,
            cols,
            has_pb,
            pb_f32,
            int(weight.dtype == torch.float32),
            int(bias.dtype == torch.float32),
        ),
    ):
        return bf16_norm.add_layer_norm_cast(x, residual, weight, bias, eps, proj_bias=proj_bias)
    return res_out, norm_out


def _gemm_glu_ok(x, weight, bias, modulation, row_class) -> bool:
    if (
        not _has_kernel("dataflow_prefill_gemm_swiglu")
        or modulation is not None
        or row_class is not None
        or x.device.type != "npu"
        or weight.device != x.device
        or x.ndim != 2
        or weight.ndim != 2
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.shape[1] != weight.shape[1]
    ):
        return False
    m, k = int(x.shape[0]), int(x.shape[1])
    n2 = int(weight.shape[0])
    if m < 32 or k < 64 or (k % 64) != 0 or (n2 % 128) != 0:
        return False
    if bias is not None and (
        bias.device != x.device
        or bias.dtype not in (torch.bfloat16, torch.float32)
        or tuple(bias.shape) != (n2,)
        or not bias.is_contiguous()
    ):
        return False
    return True


@register(
    "gemm_glu_epilogue",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
)
def gemm_glu_epilogue(x, weight, *, bias=None, modulation=None, row_class=None, eps=1e-6):
    if not _gemm_glu_ok(x, weight, bias, modulation, row_class):
        return bf16_gemm.gemm_glu_epilogue(
            x, weight, bias=bias, modulation=modulation, row_class=row_class, eps=eps
        )
    _ensure_warmed(x.device)
    m, k = int(x.shape[0]), int(x.shape[1])
    n_half = int(weight.shape[0]) // 2
    has_bias = int(bias is not None)
    bias_is_f32 = int(bias.dtype == torch.float32) if has_bias else 0
    bias_arg = bias if has_bias else x
    out = torch.empty((m, n_half), dtype=torch.bfloat16, device=x.device)
    if not _aot.launch(
        "dataflow_prefill_gemm_swiglu",
        (out, x, weight, bias_arg),
        (m, n_half, k, has_bias, bias_is_f32),
    ):
        return bf16_gemm.gemm_glu_epilogue(
            x, weight, bias=bias, modulation=modulation, row_class=row_class, eps=eps
        )
    return out


def _gdn_prestate_ok(
    qkv, zba, conv_weight, A_log, dt_bias, norm_weight,
    num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps,
) -> bool:
    if (
        not _has_kernel("dataflow_prefill_gdn_prestate")
        or bf16_attn._gated_delta_net is None
        or qkv.device.type != "npu"
        or qkv.ndim != 3
        or qkv.shape[0] != 1
        or qkv.shape[1] < 1
        or qkv.dtype != torch.bfloat16
        or qkv.stride(-1) != 1
        or zba.device != qkv.device
        or zba.ndim != 3
        or zba.shape[0] != 1
        or zba.shape[1] != qkv.shape[1]
        or zba.dtype != torch.bfloat16
        or zba.stride(-1) != 1
    ):
        return False
    if (zba.stride(-2) * zba.element_size()) % 32 != 0 or (qkv.stride(-2) * qkv.element_size()) % 32 != 0:
        return False
    hk, hv, dk, dv = int(num_k_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
    if hk < 4 or (hk % 4) != 0 or hv not in (16, 32) or (dk, dv) != (128, 128):
        return False
    conv_cols = 2 * hk * dk + hv * dv
    if qkv.shape[2] != conv_cols or zba.shape[2] != hv * (dv + 2):
        return False
    if (
        conv_weight.device != qkv.device
        or conv_weight.dtype != torch.bfloat16
        or tuple(conv_weight.shape) != (conv_cols, 4)
        or not conv_weight.is_contiguous()
        or A_log.device != qkv.device
        or tuple(A_log.shape) != (hv,)
        or A_log.dtype not in (torch.bfloat16, torch.float32)
        or dt_bias.device != qkv.device
        or tuple(dt_bias.shape) != (hv,)
        or dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or norm_weight.device != qkv.device
        or tuple(norm_weight.shape) != (dv,)
        or norm_weight.dtype != torch.bfloat16
        or not norm_weight.is_contiguous()
    ):
        return False
    return math.isfinite(float(eps)) and 0.0 < float(eps) <= torch.finfo(torch.float32).max


@register(
    "gated_delta_net",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
)
def gated_delta_net(
    qkv, zba, conv_weight, A_log, dt_bias, norm_weight,
    num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps,
):
    if not _gdn_prestate_ok(
        qkv, zba, conv_weight, A_log, dt_bias, norm_weight,
        num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps,
    ):
        return bf16_attn.gated_delta_net(
            qkv, zba, conv_weight, A_log, dt_bias, norm_weight,
            num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps,
        )
    dev = qkv.device
    _ensure_warmed(dev)
    tokens = int(qkv.shape[1])
    hk, hv, dk, dv = int(num_k_heads), int(num_v_heads), int(head_k_dim), int(head_v_dim)
    conv_taps = _native.derived(
        "dataflow_gdn_conv_taps", conv_weight, lambda: conv_weight.detach().t().contiguous()
    )
    dt_f32 = (
        dt_bias
        if dt_bias.dtype == torch.float32 and dt_bias.is_contiguous()
        else _native.derived("gdn_dt_f32", dt_bias, lambda: dt_bias.float().contiguous())
    )
    premul_f32 = _native.derived("gdn_premul_exp", A_log, lambda: (-A_log.float().exp()).contiguous())

    q = torch.empty((tokens, hk, dk), dtype=torch.bfloat16, device=dev)
    k = torch.empty((tokens, hk, dk), dtype=torch.bfloat16, device=dev)
    v = torch.empty((tokens, hv, dv), dtype=torch.bfloat16, device=dev)
    beta = torch.empty((tokens, hv), dtype=torch.bfloat16, device=dev)
    g = torch.empty((tokens, hv), dtype=torch.float32, device=dev)

    if not _aot.launch(
        "dataflow_prefill_gdn_prestate",
        (q, k, v, beta, g, qkv, zba, conv_taps, dt_f32, premul_f32),
        (tokens, hk, hv, dk, dv, int(qkv.stride(-2)), int(zba.stride(-2))),
    ):
        return bf16_attn.gated_delta_net(
            qkv, zba, conv_weight, A_log, dt_bias, norm_weight,
            num_k_heads, num_v_heads, head_k_dim, head_v_dim, eps,
        )

    out = bf16_attn._gated_delta_net._launch_chunk_recurrence(q, k, v, beta, g, tokens, hk, hv, dk, dv)
    tail = bf16_gdn_grn.gated_rms_norm(out, zba, norm_weight, tokens, hv, dv, float(eps))
    if tail is not None:
        return tail
    z = zba[..., : hv * dv]
    gate = z.view(tokens, hv, dv).float()
    torch.nn.functional.silu(gate, inplace=True)
    raw = out.reshape(-1, dv).float()
    normed = (norm_weight * (raw * torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + float(eps))).to(torch.bfloat16))
    return (normed * gate.reshape(-1, dv)).to(torch.bfloat16).reshape(1, tokens, hv * dv)


def _qkv_norm_split_ok(packed, q_weight, k_weight, num_heads, num_kv_heads, head_dim, eps) -> bool:
    if (
        not _has_kernel("dataflow_prefill_qkv_norm_split")
        or packed.device.type != "npu"
        or packed.ndim != 3
        or packed.shape[0] != 1
        or packed.shape[1] < 1
        or packed.shape[2] != 5120
        or packed.dtype != torch.bfloat16
        or not packed.is_contiguous()
        or int(num_heads) != 8
        or int(num_kv_heads) != 2
        or int(head_dim) != 256
    ):
        return False
    if not (_norm_weight_ok(q_weight, packed.device, 256) and _norm_weight_ok(k_weight, packed.device, 256)):
        return False
    return math.isfinite(float(eps)) and 0.0 < float(eps) <= torch.finfo(torch.float32).max


@register(
    "qkv_norm_split",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
)
def qkv_norm_split(packed, q_weight, k_weight, num_heads, num_kv_heads, head_dim, eps):
    if not _qkv_norm_split_ok(packed, q_weight, k_weight, num_heads, num_kv_heads, head_dim, eps):
        return bf16_gemm.qkv_norm_split(packed, q_weight, k_weight, num_heads, num_kv_heads, head_dim, eps)
    dev = packed.device
    _ensure_warmed(dev)
    rows = int(packed.shape[1])
    q_bhsd = torch.empty((1, 8, rows, 256), dtype=torch.bfloat16, device=dev)
    k_bhsd = torch.empty((1, 2, rows, 256), dtype=torch.bfloat16, device=dev)
    v_bhsd = torch.empty((1, 2, rows, 256), dtype=torch.bfloat16, device=dev)
    gate = torch.empty((1, rows, 2048), dtype=torch.bfloat16, device=dev)
    if not _aot.launch(
        "dataflow_prefill_qkv_norm_split",
        (q_bhsd, k_bhsd, v_bhsd, gate, packed, q_weight, k_weight),
        (
            _bits(eps),
            _bits(1.0 / 256.0),
            rows,
            int(q_weight.dtype == torch.float32),
            int(k_weight.dtype == torch.float32),
        ),
    ):
        return bf16_gemm.qkv_norm_split(packed, q_weight, k_weight, num_heads, num_kv_heads, head_dim, eps)
    return q_bhsd.transpose(1, 2), k_bhsd.transpose(1, 2), v_bhsd.transpose(1, 2), gate


def _rope_full_ok(q, k, cos, sin, rotary_dim) -> bool:
    if (
        not _has_kernel("dataflow_prefill_rope_d64_bhsd")
        or q.device.type != "npu"
        or q.ndim != 4
        or k.ndim != 4
        or int(rotary_dim) != 64
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or k.device != q.device
        or cos.device != q.device
        or sin.device != q.device
        or cos.dtype != torch.float32
        or sin.dtype != torch.float32
        or not cos.is_contiguous()
        or not sin.is_contiguous()
    ):
        return False
    b, rows, nh, hd = q.shape
    if b < 1 or rows < 1 or nh != 8 or hd != 256 or tuple(k.shape) != (b, rows, 2, 256):
        return False
    if not (q.transpose(1, 2).is_contiguous() and k.transpose(1, 2).is_contiguous()):
        return False
    if cos.shape != sin.shape or cos.dim() != 3 or cos.shape[2] != 32 or cos.shape[1] != rows:
        return False
    return cos.shape[0] in (1, b)


@register(
    "rope_full",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
)
def rope_full(q, k, cos, sin, rotary_dim):
    if not _rope_full_ok(q, k, cos, sin, rotary_dim):
        return bf16_rope.rope_full(q, k, cos, sin, rotary_dim)
    _ensure_warmed(q.device)
    qb = q.transpose(1, 2)
    kb = k.transpose(1, 2)
    qo = torch.empty_like(qb)
    ko = torch.empty_like(kb)
    b, rows = int(q.shape[0]), int(q.shape[1])
    cos_stride_b = 0 if (cos.shape[0] == 1 and b > 1) else rows * 32
    if not _aot.launch(
        "dataflow_prefill_rope_d64_bhsd",
        (qo, ko, qb, kb, cos, sin),
        (b, rows, 8, 2, cos_stride_b),
    ):
        return bf16_rope.rope_full(q, k, cos, sin, rotary_dim)
    return qo.transpose(1, 2), ko.transpose(1, 2)


def _gated_causal_ok(q, k, v, gate, scale) -> bool:
    if (
        not _has_kernel("dataflow_prefill_attn_gate")
        or bf16_attn.attention is None
        or q.device.type != "npu"
        or q.ndim != 3
        or k.ndim != 3
        or v.ndim != 3
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or k.device != q.device
        or v.device != q.device
        or q.shape[0] < 1
        or q.shape[1] != 8
        or q.shape[2] != 256
        or tuple(k.shape) != (q.shape[0], 2, 256)
        or tuple(v.shape) != tuple(k.shape)
        or gate.device != q.device
        or gate.dtype != torch.bfloat16
        or tuple(gate.shape) != (q.shape[0], 2048)
        or not gate.is_contiguous()
    ):
        return False
    if not (
        q.transpose(0, 1).is_contiguous()
        and k.transpose(0, 1).is_contiguous()
        and v.transpose(0, 1).is_contiguous()
    ):
        return False
    return scale is None or (math.isfinite(float(scale)) and float(scale) > 0.0)


@register(
    "gated_causal_attention",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
)
def gated_causal_attention(q, k, v, gate, *, scale=None):
    if not _gated_causal_ok(q, k, v, gate, scale):
        return bf16_attn.gated_causal_attention(q, k, v, gate, scale=scale)
    _ensure_warmed(q.device)
    rows = int(q.shape[0])
    out = bf16_attn._gqa_causal_bnsd(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), scale)
    if out.is_contiguous():
        attn_buf = out[0]
        is_bnsd = 0
    elif out.transpose(1, 2).is_contiguous():
        attn_buf = out[0].transpose(0, 1)
        is_bnsd = 1
    else:
        return out[0].flatten(1) * torch.sigmoid(gate)
    res = torch.empty((rows, 2048), dtype=torch.bfloat16, device=q.device)
    if not _aot.launch("dataflow_prefill_attn_gate", (res, attn_buf, gate), (rows, 8, 256, is_bnsd)):
        return out[0].flatten(1) * torch.sigmoid(gate)
    return res
