"""Action super-kernels for Ascend 950DT (``ascend:dataflow``).

Provides:
- ``identity_mlp_chain`` (3-layer coupled ``__mix__(1, 2)`` Identity-Mixer pipeline with
  Layer-0 asymmetry & L2 cache victim scoping, delegating remainders cleanly).
- ``post_attn_mlp_norm`` and ``gated_post_attn_mlp`` (coupled ``__mix__(1, 2)`` Action blocks
  and Prefill ``gemm_add_rms_norm`` + ``prefill_gemm_swiglu`` routing).
- ``qkv_norm_rope_kvcache`` & ``qkv_rope_kvcache`` (single-wave 20-block coupled QKV+RoPE+KVCache).
- ``gated_kvcache_attention`` (wave-balanced ``KEY_TILE=64`` split-K scan + 64-AIV reduce
  for ``d=256``; ``prefix_kvcache_attention`` for ``d=128`` stays on 1-wave
  ``KEY_TILE=128`` ``ascend:kernels``).
- ``flow_velocity_euler`` (wave-balanced 64-AIV vectorized FP32 Euler readout head).
"""

from __future__ import annotations

import math
import struct
from numbers import Integral, Real
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _aot, _capture, _native
from xinfer.ops.backends.ascend.bf16 import attn as bf16_attn
from xinfer.ops.backends.ascend.bf16 import flow as bf16_flow
from xinfer.ops.backends.ascend.bf16 import gemm as bf16_gemm
from xinfer.ops.backends.ascend.dataflow import DATAFLOW_NATIVE, DATAFLOW_PRIORITY, vision_prefill
from xinfer.ops.registry import register

_WARMUP_LOCK = Lock()
_ACTION_KERNELS = (
    "dataflow_identity_mlp_chain",
    "dataflow_post_attn_mlp_norm",
    "dataflow_gated_post_attn_mlp",
    "dataflow_action_qkv_norm_rope_kvcache",
    "dataflow_action_attn_scan64_d256",
    "dataflow_action_attn_reduce_d256",
    "dataflow_action_euler_head",
    "dataflow_action_qkv_rope_kvcache",
)


def _bits(value: float) -> int:
    return struct.unpack("<q", struct.pack("<f", float(value)) + bytes(4))[0]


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


def _has_action_kernels() -> bool:
    return all(_has_kernel(name) for name in _ACTION_KERNELS)


def _ensure_warmed(device: torch.device) -> None:
    if device.type != "npu":
        return
    idx = _device_index(device)
    key = f"dataflow:action_mlp:{idx}"
    if _native.warmup(key):
        return
    if _capture.stream_capturing(device):
        raise RuntimeError("dataflow action_mlp kernels must be warmed eagerly before NPU graph capture")
    with _WARMUP_LOCK:
        if _native.warmup(key):
            return
        with torch.npu.device(device):
            h_w = torch.zeros((16, 1024), dtype=torch.bfloat16, device=device)
            br_w = torch.zeros((16, 1024), dtype=torch.bfloat16, device=device)
            g_w = torch.zeros((16, 1024), dtype=torch.bfloat16, device=device)
            hid_w = torch.zeros((16, 2048), dtype=torch.bfloat16, device=device)
            gu_w = torch.zeros((4096, 1024), dtype=torch.bfloat16, device=device)
            dn_w = torch.zeros((1024, 2048), dtype=torch.bfloat16, device=device)
            mod_w = torch.zeros((3072,), dtype=torch.float32, device=device)
            pr_w = torch.zeros((1,), dtype=torch.int32, device=device)
            if _has_kernel("dataflow_identity_mlp_chain"):
                _aot.launch(
                    "dataflow_identity_mlp_chain",
                    (
                        h_w, br_w, g_w, br_w, hid_w,
                        gu_w, dn_w, gu_w, dn_w, gu_w, dn_w,
                        mod_w, mod_w, mod_w, mod_w, mod_w, mod_w,
                        mod_w, mod_w, mod_w, mod_w, mod_w, mod_w,
                        pr_w,
                    ),
                    (_bits(1e-6), _bits(1.0 / 1024.0), 1, 0),
                )
            if _has_kernel("dataflow_post_attn_mlp_norm"):
                nw_w = torch.zeros((1024,), dtype=torch.float32, device=device)
                o_nk = torch.zeros((1024, 2048), dtype=torch.bfloat16, device=device)
                _aot.launch(
                    "dataflow_post_attn_mlp_norm",
                    (h_w, br_w, g_w, br_w, hid_w, hid_w, h_w, o_nk, nw_w, gu_w, dn_w, nw_w),
                    (_bits(1e-6), _bits(1.0 / 1024.0)),
                )
            if _has_kernel("dataflow_gated_post_attn_mlp"):
                o_nk = torch.zeros((1024, 2048), dtype=torch.bfloat16, device=device)
                _aot.launch(
                    "dataflow_gated_post_attn_mlp",
                    (h_w, br_w, g_w, g_w, br_w, hid_w, hid_w, h_w, g_w, o_nk, mod_w, mod_w, pr_w, gu_w, dn_w),
                    (_bits(1e-6), _bits(1.0 / 1024.0), 0, 0),
                )

            q_bnsd = torch.empty((1, 8, 16, 256), dtype=torch.bfloat16, device=device)
            gate_2k = torch.empty((1, 16, 2048), dtype=torch.bfloat16, device=device)
            kv_w = torch.zeros((2, 64, 256), dtype=torch.bfloat16, device=device)
            qkv_w = torch.zeros((5120, 1024), dtype=torch.bfloat16, device=device)
            gam_w = torch.zeros((256,), dtype=torch.float32, device=device)
            cs_w = torch.zeros((16, 32), dtype=torch.float32, device=device)
            if _has_kernel("dataflow_action_qkv_norm_rope_kvcache"):
                _aot.launch(
                    "dataflow_action_qkv_norm_rope_kvcache",
                    (q_bnsd, gate_2k, kv_w, kv_w, h_w, qkv_w, gam_w, gam_w, cs_w, cs_w),
                    (_bits(1e-6), 64, 0),
                )

            o_part = torch.empty((8, 1, 16, 256), dtype=torch.float32, device=device)
            ml_part = torch.empty((8, 1, 2, 16), dtype=torch.float32, device=device)
            if _has_kernel("dataflow_action_attn_scan64_d256"):
                _aot.launch(
                    "dataflow_action_attn_scan64_d256",
                    (o_part, ml_part, q_bnsd, kv_w, kv_w, pr_w, pr_w),
                    (1, 16, 64, 1, -1, 1, 0, 1, 0, _bits(256.0**-0.5)),
                )
            if _has_kernel("dataflow_action_attn_reduce_d256"):
                _aot.launch(
                    "dataflow_action_attn_reduce_d256",
                    (gate_2k, o_part, ml_part, gate_2k),
                    (1, 16, 1, 1, 16 * 2048, 2048),
                )

            if _has_kernel("dataflow_action_qkv_rope_kvcache"):
                q_thd128 = torch.empty((16, 2048), dtype=torch.bfloat16, device=device)
                kv_d128 = torch.zeros((2, 64, 128), dtype=torch.bfloat16, device=device)
                qkv_2560 = torch.zeros((2560, 1024), dtype=torch.bfloat16, device=device)
                b_2560 = torch.zeros((2560,), dtype=torch.bfloat16, device=device)
                cs_64 = torch.zeros((16, 64), dtype=torch.float32, device=device)
                _aot.launch(
                    "dataflow_action_qkv_rope_kvcache",
                    (q_thd128, kv_d128, kv_d128, h_w, qkv_2560, b_2560, cs_64, cs_64),
                    (64, 0, 1, 0),
                )

            xf_w = torch.zeros((1, 16, 26), dtype=torch.float32, device=device)
            wf_w = torch.zeros((26, 1024), dtype=torch.float32, device=device)
            pi64_w = torch.zeros((1,), dtype=torch.int64, device=device)
            if _has_kernel("dataflow_action_euler_head"):
                _aot.launch(
                    "dataflow_action_euler_head",
                    (xf_w, xf_w, h_w, wf_w, xf_w, xf_w, pr_w, pi64_w, xf_w),
                    (1, 16, 26, 1024, _bits(0.1), 0, 0, 0, 0),
                )
            torch.npu.synchronize(device)
        _native.mark_warm(key)


def _pack_gateup(weight: torch.Tensor) -> torch.Tensor:
    def make():
        half = weight.shape[0] // 2
        interleaved = weight.new_empty(weight.shape)
        interleaved[0::2] = weight[:half]
        interleaved[1::2] = weight[half:]
        return interleaved.contiguous()

    return _native.derived("action-gemm-m16 gateup", weight, make)


def _pack_nk(weight: torch.Tensor, transposed: bool) -> torch.Tensor:
    if not transposed:
        return weight if weight.is_contiguous() else _native.derived("dataflow_nk", weight, weight.contiguous)
    if weight.t().is_contiguous():
        return weight.t()
    return _native.derived("dataflow_nk", weight, lambda: weight.t().contiguous())


def _pack_norm_f32(weight: torch.Tensor) -> torch.Tensor:
    if weight.dtype == torch.float32 and weight.is_contiguous():
        return weight
    return _native.derived("dataflow qkv_norm_f32", weight, lambda: weight.float().contiguous())


def _post_attn_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_bytes = _native.Carver.size(16 * 1024 * 2, 16 * 1024 * 2, 16 * 2048 * 2)
    stream = torch.npu.current_stream(device).npu_stream
    key = ("dataflow_post_attn_ws", device.index, stream)
    buf = _native._scratch.get(key)
    if (buf is not None and buf.numel() >= n_bytes) or not _native.capturing(device):
        carver = _native.Carver(_native.scratch("dataflow_post_attn_ws", n_bytes, device))
        return (
            carver.tensor((16, 1024), torch.bfloat16),
            carver.tensor((16, 1024), torch.bfloat16),
            carver.tensor((16, 2048), torch.bfloat16),
        )
    return (
        torch.empty((16, 1024), dtype=torch.bfloat16, device=device),
        torch.empty((16, 1024), dtype=torch.bfloat16, device=device),
        torch.empty((16, 2048), dtype=torch.bfloat16, device=device),
    )


def _identity_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    n_bytes = _native.Carver.size(16 * 1024 * 2, 16 * 2048 * 2)
    stream = torch.npu.current_stream(device).npu_stream
    key = ("dataflow_identity_ws", device.index, stream)
    buf = _native._scratch.get(key)
    if (buf is not None and buf.numel() >= n_bytes) or not _native.capturing(device):
        carver = _native.Carver(_native.scratch("dataflow_identity_ws", n_bytes, device))
        return carver.tensor((16, 1024), torch.bfloat16), carver.tensor((16, 2048), torch.bfloat16)
    return (
        torch.empty((16, 1024), dtype=torch.bfloat16, device=device),
        torch.empty((16, 2048), dtype=torch.bfloat16, device=device),
    )


def _attn_scratch(
    b: int, n_chunks: int, m_pad: int, heads: int, d: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    o_elems = b * heads * n_chunks * m_pad * d
    ml_elems = b * heads * n_chunks * 2 * m_pad
    n_bytes = _native.Carver.size(o_elems * 4, ml_elems * 4)
    stream = torch.npu.current_stream(device).npu_stream
    key = ("dataflow_attn_ws", device.index, stream)
    buf = _native._scratch.get(key)
    if (buf is not None and buf.numel() >= n_bytes) or not _native.capturing(device):
        raw = _native.scratch("dataflow_attn_ws", n_bytes, device)
        carver = _native.Carver(raw)
        return (
            carver.tensor((b, heads, n_chunks, m_pad, d), torch.float32),
            carver.tensor((b, heads, n_chunks, 2, m_pad), torch.float32),
        )
    return (
        torch.empty((b, heads, n_chunks, m_pad, d), dtype=torch.float32, device=device),
        torch.empty((b, heads, n_chunks, 2, m_pad), dtype=torch.float32, device=device),
    )


def _identity_chain_ok(
    h: torch.Tensor,
    branch: torch.Tensor | None,
    gate: torch.Tensor | None,
    gate_up_weights,
    down_weights,
    modulations,
    eps: float,
    pinned_modulations,
    pinned_rows: torch.Tensor | None,
    down_transposed: bool,
) -> bool:
    n_layers = len(gate_up_weights)
    if (
        not down_transposed
        or n_layers < 3
        or len(down_weights) != n_layers
        or len(modulations) != 2 * n_layers
        or not _has_kernel("dataflow_identity_mlp_chain")
        or h.device.type != "npu"
        or h.dtype != torch.bfloat16
        or tuple(h.shape) != (1, 16, 1024)
        or not h.is_contiguous()
        or not math.isfinite(float(eps))
        or not (0.0 < float(eps) <= torch.finfo(torch.float32).max)
        or not all(
            w.device == h.device and w.dtype == torch.bfloat16 and tuple(w.shape) == (4096, 1024) and w.is_contiguous()
            for w in gate_up_weights
        )
        or not all(
            w.device == h.device and w.dtype == torch.bfloat16 and tuple(w.shape) == (2048, 1024) and w.is_contiguous()
            for w in down_weights
        )
        or not all(
            m.device == h.device and m.dtype == torch.float32 and tuple(m.shape) == (1, 3072) and m.is_contiguous()
            for m in modulations
        )
    ):
        return False
    has_pinned = pinned_rows is not None
    if branch is not None:
        valid_gate = ((1, 16, 1024),) if has_pinned else ((1, 1, 1024),)
        if not (
            branch.device == h.device
            and branch.dtype == torch.bfloat16
            and tuple(branch.shape) == (1, 16, 1024)
            and branch.is_contiguous()
            and gate is not None
            and gate.device == h.device
            and gate.dtype == torch.bfloat16
            and tuple(gate.shape) in valid_gate
            and gate.is_contiguous()
        ):
            return False
    if has_pinned:
        if not (
            pinned_modulations is not None
            and len(pinned_modulations) == 2 * n_layers
            and pinned_rows.device == h.device
            and pinned_rows.dtype == torch.int32
            and tuple(pinned_rows.shape) == (1,)
            and pinned_rows.is_contiguous()
            and all(
                m.device == h.device and m.dtype == torch.float32 and tuple(m.shape) == (1, 3072) and m.is_contiguous()
                for m in pinned_modulations
            )
        ):
            return False
    return True


@register(
    "identity_mlp_chain",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=True,
)
def identity_mlp_chain(
    h,
    branch,
    gate,
    gate_up_weights,
    down_weights,
    modulations,
    eps,
    *,
    pinned_modulations=None,
    pinned_rows=None,
    down_transposed=True,
):
    """Run consecutive Action Identity-Mixer layers using 3-layer coupled ``__mix__(1, 2)`` launches."""
    if not _identity_chain_ok(
        h, branch, gate, gate_up_weights, down_weights, modulations, eps,
        pinned_modulations, pinned_rows, down_transposed,
    ):
        return bf16_gemm.identity_mlp_chain(
            h, branch, gate, gate_up_weights, down_weights, modulations, eps,
            pinned_modulations=pinned_modulations, pinned_rows=pinned_rows, down_transposed=down_transposed,
        )

    _ensure_warmed(h.device)
    h = h.clone()
    if branch is not None:
        branch = branch.clone()
        gate = gate.clone()
    n_layers = len(gate_up_weights)
    has_pinned = int(pinned_rows is not None)
    normed_ws, hidden_ws = _identity_scratch(h.device)
    chunks = n_layers // 3
    for chunk_idx in range(chunks):
        base = 3 * chunk_idx
        has_init = int(branch is not None)
        if not has_init:
            branch = torch.empty_like(h)
            gate = torch.empty((1, 16 if has_pinned else 1, 1024), dtype=torch.bfloat16, device=h.device)
        gu0, gu1, gu2 = (_pack_gateup(gate_up_weights[base + k]) for k in range(3))
        dn0, dn1, dn2 = (_pack_nk(down_weights[base + k], down_transposed) for k in range(3))
        mods_c = modulations[2 * base : 2 * base + 6]
        pmods_c = pinned_modulations[2 * base : 2 * base + 6] if has_pinned else mods_c
        prows = pinned_rows if has_pinned else h
        launched = _aot.launch(
            "dataflow_identity_mlp_chain",
            (
                h, branch, gate, normed_ws, hidden_ws,
                gu0, dn0, gu1, dn1, gu2, dn2,
                mods_c[0], mods_c[1], mods_c[2], mods_c[3], mods_c[4], mods_c[5],
                pmods_c[0], pmods_c[1], pmods_c[2], pmods_c[3], pmods_c[4], pmods_c[5],
                prows,
            ),
            (_bits(eps), _bits(1.0 / 1024.0), has_init, has_pinned),
        )
        if not launched:
            return bf16_gemm.identity_mlp_chain(
                h, branch if has_init else None, gate if has_init else None,
                gate_up_weights[base:], down_weights[base:], modulations[2 * base:], eps,
                pinned_modulations=(pinned_modulations[2 * base:] if pinned_modulations is not None else None),
                pinned_rows=pinned_rows, down_transposed=down_transposed,
            )

    rem_start = chunks * 3
    if rem_start < n_layers:
        return bf16_gemm.identity_mlp_chain(
            h, branch, gate,
            gate_up_weights[rem_start:], down_weights[rem_start:], modulations[2 * rem_start:], eps,
            pinned_modulations=(pinned_modulations[2 * rem_start:] if pinned_modulations is not None else None),
            pinned_rows=pinned_rows, down_transposed=down_transposed,
        )
    return h, branch, gate


def _post_attn_action_ok(
    attn_out, residual, o_weight, post_norm, gate_up, down_weight, next_norm, eps, o_transposed, down_transposed,
) -> bool:
    if (
        not _has_kernel("dataflow_post_attn_mlp_norm")
        or residual.device.type != "npu"
        or residual.dtype != torch.bfloat16
        or tuple(residual.shape) not in ((1, 16, 1024), (16, 1024))
        or not residual.is_contiguous()
        or attn_out.device != residual.device
        or attn_out.dtype != torch.bfloat16
        or tuple(attn_out.shape) not in ((1, 16, 2048), (16, 2048))
        or not attn_out.is_contiguous()
        or not math.isfinite(float(eps))
        or not (0.0 < float(eps) <= torch.finfo(torch.float32).max)
    ):
        return False
    o_exp = (2048, 1024) if o_transposed else (1024, 2048)
    d_exp = (2048, 1024) if down_transposed else (1024, 2048)
    return (
        o_weight.device == residual.device
        and o_weight.dtype == torch.bfloat16
        and tuple(o_weight.shape) == o_exp
        and o_weight.is_contiguous()
        and gate_up.device == residual.device
        and gate_up.dtype == torch.bfloat16
        and tuple(gate_up.shape) == (4096, 1024)
        and gate_up.is_contiguous()
        and down_weight.device == residual.device
        and down_weight.dtype == torch.bfloat16
        and tuple(down_weight.shape) == d_exp
        and down_weight.is_contiguous()
        and post_norm.device == residual.device
        and post_norm.dtype in (torch.float32, torch.bfloat16)
        and tuple(post_norm.shape) == (1024,)
        and post_norm.is_contiguous()
        and next_norm.device == residual.device
        and next_norm.dtype in (torch.float32, torch.bfloat16)
        and tuple(next_norm.shape) == (1024,)
        and next_norm.is_contiguous()
    )


def _post_attn_prefill_ok(
    attn_out, residual, o_weight, post_norm, gate_up, down_weight, next_norm, eps, o_transposed, down_transposed,
) -> bool:
    if (
        not _has_kernel("dataflow_vision_gemm_epilogue")
        or not _has_kernel("dataflow_prefill_gemm_swiglu")
        or residual.device.type != "npu"
        or residual.dtype != torch.bfloat16
        or attn_out.dtype != torch.bfloat16
        or attn_out.device != residual.device
        or residual.ndim not in (2, 3)
        or attn_out.shape[:-1] != residual.shape[:-1]
        or not residual.is_contiguous()
        or not attn_out.is_contiguous()
    ):
        return False
    rows = int(residual.numel() // residual.shape[-1])
    k_dim = int(residual.shape[-1])
    hd_dim = int(attn_out.shape[-1])
    if rows < 32 or k_dim < 64 or (k_dim % 64) != 0 or hd_dim < 64 or (hd_dim % 64) != 0:
        return False
    o_exp = (hd_dim, k_dim) if o_transposed else (k_dim, hd_dim)
    if (
        o_weight.device != residual.device
        or o_weight.dtype != torch.bfloat16
        or tuple(o_weight.shape) != o_exp
        or not o_weight.is_contiguous()
        or gate_up.device != residual.device
        or gate_up.dtype != torch.bfloat16
        or gate_up.ndim != 2
        or gate_up.shape[1] != k_dim
        or (gate_up.shape[0] % 128) != 0
        or not gate_up.is_contiguous()
    ):
        return False
    n_half = int(gate_up.shape[0]) // 2
    d_exp = (n_half, k_dim) if down_transposed else (k_dim, n_half)
    return (
        down_weight.device == residual.device
        and down_weight.dtype == torch.bfloat16
        and tuple(down_weight.shape) == d_exp
        and down_weight.is_contiguous()
        and post_norm.device == residual.device
        and post_norm.dtype in (torch.float32, torch.bfloat16)
        and tuple(post_norm.shape) == (k_dim,)
        and post_norm.is_contiguous()
        and next_norm.device == residual.device
        and next_norm.dtype in (torch.float32, torch.bfloat16)
        and tuple(next_norm.shape) == (k_dim,)
        and next_norm.is_contiguous()
        and math.isfinite(float(eps))
        and float(eps) > 0.0
    )


@register(
    "post_attn_mlp_norm",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=False,
)
def post_attn_mlp_norm(
    attn_out, residual, o_weight, post_norm, gate_up, down_weight, next_norm, eps, *,
    o_transposed=False, down_transposed=False,
):
    if _post_attn_action_ok(
        attn_out, residual, o_weight, post_norm, gate_up, down_weight, next_norm, eps, o_transposed, down_transposed,
    ):
        _ensure_warmed(residual.device)
        o_nk = _pack_nk(o_weight, o_transposed)
        gu_packed = _pack_gateup(gate_up)
        dn_nk = _pack_nk(down_weight, down_transposed)
        post_f32 = _pack_norm_f32(post_norm)
        next_f32 = _pack_norm_f32(next_norm)
        proj_ws, mid_ws, hid_ws = _post_attn_scratch(residual.device)
        h_out = torch.empty_like(residual)
        normed_next = torch.empty_like(residual)
        if _aot.launch(
            "dataflow_post_attn_mlp_norm",
            (
                h_out.reshape(16, 1024),
                normed_next.reshape(16, 1024),
                proj_ws,
                mid_ws,
                hid_ws,
                attn_out.reshape(16, 2048),
                residual.reshape(16, 1024),
                o_nk,
                post_f32,
                gu_packed,
                dn_nk,
                next_f32,
            ),
            (_bits(eps), _bits(1.0 / 1024.0)),
        ):
            return h_out, normed_next
    if _post_attn_prefill_ok(
        attn_out, residual, o_weight, post_norm, gate_up, down_weight, next_norm, eps, o_transposed, down_transposed,
    ):
        o_nk = _pack_nk(o_weight, o_transposed)
        dn_nk = _pack_nk(down_weight, down_transposed)
        h_out, mid = bf16_gemm.gemm_add_rms_norm(attn_out, o_nk, residual, post_norm, eps)
        hid = vision_prefill.gemm_glu_epilogue(mid.reshape(-1, residual.shape[-1]), gate_up)
        return bf16_gemm.gemm_add_rms_norm(hid, dn_nk, h_out, next_norm, eps)
    return bf16_gemm.post_attn_mlp_norm(
        attn_out, residual, o_weight, post_norm, gate_up, down_weight, next_norm, eps,
        o_transposed=o_transposed, down_transposed=down_transposed,
    )


def _gated_post_attn_ok(
    attn_out, residual, branch_gate, o_weight, post_mod, gate_up, down_weight, eps,
    pinned_post_mod, pinned_rows, o_transposed, down_transposed,
) -> bool:
    if (
        not _has_kernel("dataflow_gated_post_attn_mlp")
        or residual.device.type != "npu"
        or residual.dtype != torch.bfloat16
        or tuple(residual.shape) != (1, 16, 1024)
        or not residual.is_contiguous()
        or attn_out.device != residual.device
        or attn_out.dtype != torch.bfloat16
        or tuple(attn_out.shape) not in ((1, 16, 2048), (16, 2048))
        or not attn_out.is_contiguous()
        or branch_gate.device != residual.device
        or branch_gate.dtype != torch.bfloat16
        or tuple(branch_gate.shape) not in ((1, 1, 1024), (1, 16, 1024))
        or not branch_gate.is_contiguous()
        or not math.isfinite(float(eps))
        or not (0.0 < float(eps) <= torch.finfo(torch.float32).max)
    ):
        return False
    o_exp = (2048, 1024) if o_transposed else (1024, 2048)
    d_exp = (2048, 1024) if down_transposed else (1024, 2048)
    if not (
        o_weight.device == residual.device
        and o_weight.dtype == torch.bfloat16
        and tuple(o_weight.shape) == o_exp
        and o_weight.is_contiguous()
        and gate_up.device == residual.device
        and gate_up.dtype == torch.bfloat16
        and tuple(gate_up.shape) == (4096, 1024)
        and gate_up.is_contiguous()
        and down_weight.device == residual.device
        and down_weight.dtype == torch.bfloat16
        and tuple(down_weight.shape) == d_exp
        and down_weight.is_contiguous()
        and post_mod.device == residual.device
        and post_mod.dtype == torch.float32
        and tuple(post_mod.shape) == (1, 3072)
        and post_mod.is_contiguous()
    ):
        return False
    if pinned_rows is not None:
        return (
            pinned_post_mod is not None
            and pinned_post_mod.device == residual.device
            and pinned_post_mod.dtype == torch.float32
            and tuple(pinned_post_mod.shape) == (1, 3072)
            and pinned_post_mod.is_contiguous()
            and pinned_rows.device == residual.device
            and pinned_rows.dtype == torch.int32
            and tuple(pinned_rows.shape) == (1,)
            and pinned_rows.is_contiguous()
        )
    return True


@register(
    "gated_post_attn_mlp",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=False,
)
def gated_post_attn_mlp(
    attn_out, residual, branch_gate, o_weight, post_mod, gate_up, down_weight, eps, *,
    pinned_post_mod=None, pinned_rows=None, o_transposed=True, down_transposed=True,
):
    if not _gated_post_attn_ok(
        attn_out, residual, branch_gate, o_weight, post_mod, gate_up, down_weight, eps,
        pinned_post_mod, pinned_rows, o_transposed, down_transposed,
    ):
        return bf16_gemm.gated_post_attn_mlp(
            attn_out, residual, branch_gate, o_weight, post_mod, gate_up, down_weight, eps,
            pinned_post_mod=pinned_post_mod, pinned_rows=pinned_rows,
            o_transposed=o_transposed, down_transposed=down_transposed,
        )
    _ensure_warmed(residual.device)
    has_pinned = int(pinned_rows is not None)
    bg_bcast = int(branch_gate.shape[1] == 1)
    o_nk = _pack_nk(o_weight, o_transposed)
    gu_packed = _pack_gateup(gate_up)
    dn_nk = _pack_nk(down_weight, down_transposed)
    proj_ws, mid_ws, hid_ws = _post_attn_scratch(residual.device)
    h_out = torch.empty_like(residual)
    br_out = torch.empty_like(residual)
    gate_out = torch.empty((1, 16 if has_pinned else 1, 1024), dtype=torch.bfloat16, device=residual.device)
    pmod_arg = pinned_post_mod if has_pinned else post_mod
    prows_arg = pinned_rows if has_pinned else residual
    if _aot.launch(
        "dataflow_gated_post_attn_mlp",
        (
            h_out.reshape(16, 1024),
            br_out.reshape(16, 1024),
            gate_out,
            proj_ws,
            mid_ws,
            hid_ws,
            attn_out.reshape(16, 2048),
            residual.reshape(16, 1024),
            branch_gate,
            o_nk,
            post_mod,
            pmod_arg,
            prows_arg,
            gu_packed,
            dn_nk,
        ),
        (_bits(eps), _bits(1.0 / 1024.0), bg_bcast, has_pinned),
    ):
        return h_out, br_out, gate_out
    return bf16_gemm.gated_post_attn_mlp(
        attn_out, residual, branch_gate, o_weight, post_mod, gate_up, down_weight, eps,
        pinned_post_mod=pinned_post_mod, pinned_rows=pinned_rows,
        o_transposed=o_transposed, down_transposed=down_transposed,
    )


@register(
    "qkv_norm_rope_kvcache",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=False,
)
def qkv_norm_rope_kvcache(
    x, weight, q_weight, k_weight, cos, sin, k_cache, v_cache, start,
    num_heads, num_kv_heads, head_dim, eps,
):
    if not (
        _has_kernel("dataflow_action_qkv_norm_rope_kvcache")
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and tuple(x.shape) == (16, 1024)
        and x.is_contiguous()
        and weight.device == x.device
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (5120, 1024)
        and weight.is_contiguous()
        and num_heads == 8
        and num_kv_heads == 2
        and head_dim == 256
        and q_weight is not None
        and k_weight is not None
        and q_weight.device == x.device
        and k_weight.device == x.device
        and q_weight.dtype in (torch.float32, torch.bfloat16)
        and k_weight.dtype in (torch.float32, torch.bfloat16)
        and tuple(q_weight.shape) == (256,)
        and tuple(k_weight.shape) == (256,)
        and q_weight.is_contiguous()
        and k_weight.is_contiguous()
        and cos.device == x.device
        and sin.device == x.device
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and tuple(cos.shape) == (16, 32)
        and tuple(sin.shape) == (16, 32)
        and cos.is_contiguous()
        and sin.is_contiguous()
        and k_cache.device == x.device
        and v_cache.device == x.device
        and k_cache.dtype == torch.bfloat16
        and v_cache.dtype == torch.bfloat16
        and k_cache.ndim == 3
        and v_cache.shape == k_cache.shape
        and k_cache.shape[0] == 2
        and k_cache.shape[2] == 256
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and isinstance(start, Integral)
        and not isinstance(start, bool)
        and 0 <= int(start) <= int(k_cache.shape[1]) - 16
        and math.isfinite(float(eps))
        and float(eps) > 0.0
    ):
        return bf16_gemm.qkv_norm_rope_kvcache(
            x, weight, q_weight, k_weight, cos, sin, k_cache, v_cache, start,
            num_heads, num_kv_heads, head_dim, eps,
        )

    _ensure_warmed(x.device)
    qw_f32 = _pack_norm_f32(q_weight)
    kw_f32 = _pack_norm_f32(k_weight)
    q_bnsd = torch.empty((1, 8, 16, 256), dtype=torch.bfloat16, device=x.device)
    gate = torch.empty((1, 16, 2048), dtype=torch.bfloat16, device=x.device)
    cap = int(k_cache.shape[1])
    if not _aot.launch(
        "dataflow_action_qkv_norm_rope_kvcache",
        (q_bnsd, gate, k_cache, v_cache, x, weight, qw_f32, kw_f32, cos, sin),
        (_bits(eps), cap, int(start)),
    ):
        return bf16_gemm.qkv_norm_rope_kvcache(
            x, weight, q_weight, k_weight, cos, sin, k_cache, v_cache, start,
            num_heads, num_kv_heads, head_dim, eps,
        )
    return q_bnsd, gate


@register(
    "qkv_rope_kvcache",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=False,
)
def qkv_rope_kvcache(x, weight, bias, cos, sin, k_cache, v_cache, start, num_heads, num_kv_heads, head_dim):
    if not (
        _has_kernel("dataflow_action_qkv_rope_kvcache")
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and tuple(x.shape) == (16, 1024)
        and x.is_contiguous()
        and weight.device == x.device
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (2560, 1024)
        and weight.is_contiguous()
        and num_heads == 16
        and num_kv_heads == 2
        and head_dim == 128
        and (
            bias is None
            or (
                bias.device == x.device
                and bias.dtype in (torch.float32, torch.bfloat16)
                and tuple(bias.shape) == (2560,)
                and bias.is_contiguous()
            )
        )
        and cos.device == x.device
        and sin.device == x.device
        and cos.dtype == torch.float32
        and sin.dtype == torch.float32
        and tuple(cos.shape) == (16, 64)
        and tuple(sin.shape) == (16, 64)
        and cos.is_contiguous()
        and sin.is_contiguous()
        and k_cache.device == x.device
        and v_cache.device == x.device
        and k_cache.dtype == torch.bfloat16
        and v_cache.dtype == torch.bfloat16
        and k_cache.ndim == 3
        and v_cache.shape == k_cache.shape
        and k_cache.shape[0] == 2
        and k_cache.shape[2] == 128
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and isinstance(start, Integral)
        and not isinstance(start, bool)
        and 0 <= int(start) <= int(k_cache.shape[1]) - 16
    ):
        return bf16_gemm.qkv_rope_kvcache(
            x, weight, bias, cos, sin, k_cache, v_cache, start,
            num_heads, num_kv_heads, head_dim,
        )

    _ensure_warmed(x.device)
    has_bias = int(bias is not None)
    bias_is_f32 = int(bias.dtype == torch.float32) if has_bias else 0
    bias_arg = bias if has_bias else x
    q_thd = torch.empty((16, 2048), dtype=torch.bfloat16, device=x.device)
    cap = int(k_cache.shape[1])
    if not _aot.launch(
        "dataflow_action_qkv_rope_kvcache",
        (q_thd, k_cache, v_cache, x, weight, bias_arg, cos, sin),
        (cap, int(start), has_bias, bias_is_f32),
    ):
        return bf16_gemm.qkv_rope_kvcache(
            x, weight, bias, cos, sin, k_cache, v_cache, start,
            num_heads, num_kv_heads, head_dim,
        )
    return q_thd


def _attn_envelope_ok(q, k_cache, v_cache, prefix_len, new_pos, gate, flash_mask, scale) -> bool:
    if (
        not (_has_kernel("dataflow_action_attn_scan64_d256") and _has_kernel("dataflow_action_attn_reduce_d256"))
        or q.device.type != "npu"
        or q.ndim != 4
        or k_cache.ndim != 4
        or v_cache.shape != k_cache.shape
        or any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k_cache, v_cache, gate))
    ):
        return False
    b, m, heads, d = q.shape
    cache_rows, kv_heads = int(k_cache.shape[1]), int(k_cache.shape[2])
    if not (1 <= b <= 8 and 1 <= m <= 32 and (heads, kv_heads, d) == (8, 2, 256) and cache_rows >= 1):
        return False
    if k_cache.shape[0] != b or k_cache.shape[3] != d:
        return False
    if not (q.is_contiguous() or q.transpose(1, 2).is_contiguous()):
        return False
    if not (k_cache.transpose(1, 2).is_contiguous() and v_cache.transpose(1, 2).is_contiguous()):
        return False
    if (
        prefix_len.dtype != torch.int32
        or prefix_len.device != q.device
        or tuple(prefix_len.shape) != (b,)
        or not prefix_len.is_contiguous()
    ):
        return False
    if new_pos is not None and (
        not isinstance(new_pos, Integral) or isinstance(new_pos, bool) or not 0 <= int(new_pos) <= cache_rows - m
    ):
        return False
    if scale is not None and (
        not isinstance(scale, Real)
        or isinstance(scale, bool)
        or not math.isfinite(float(scale))
        or float(scale) <= 0.0
    ):
        return False
    if tuple(gate.shape) != (b, m, heads * d) or not gate.is_contiguous():
        return False
    if flash_mask is not None and (
        flash_mask.dtype != torch.int32
        or flash_mask.device != q.device
        or tuple(flash_mask.shape) not in ((b, 1, cache_rows, 2), (b, kv_heads, cache_rows, 2))
        or not flash_mask.is_contiguous()
    ):
        return False
    n_chunks = (cache_rows + 63) // 64
    return n_chunks <= 64


@register(
    "gated_kvcache_attention",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=True,
)
def gated_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, gate, *, flash_mask=None, scale=None):
    if not _attn_envelope_ok(q, k_cache, v_cache, prefix_len, new_pos, gate, flash_mask, scale):
        return bf16_attn.gated_kvcache_attention(
            q, k_cache, v_cache, prefix_len, new_pos, gate, flash_mask=flash_mask, scale=scale,
        )
    _ensure_warmed(q.device)
    b, m, heads, d = q.shape
    cache_rows = int(k_cache.shape[1])
    m_tiles = (m + 15) // 16
    m_pad = m_tiles * 16
    n_chunks = (cache_rows + 63) // 64
    q_hm = q.transpose(1, 2)
    if q_hm.is_contiguous():
        q_in = q_hm
        q_is_bnsd = 1
    else:
        q_in = q
        q_is_bnsd = 0
    k_bnsd = k_cache.transpose(1, 2)
    v_bnsd = v_cache.transpose(1, 2)
    has_mask = int(flash_mask is not None)
    if has_mask:
        fm_h_stride = 0 if flash_mask.shape[1] == 1 else cache_rows
        fm_b_stride = int(flash_mask.shape[1]) * cache_rows
        fm_tensor = flash_mask
    else:
        fm_h_stride = 0
        fm_b_stride = 1
        fm_tensor = prefix_len
    softmax_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    npos = -1 if new_pos is None else int(new_pos)
    o_part, ml_part = _attn_scratch(b, n_chunks, m_pad, heads, d, q.device)
    out = torch.empty((b, m, heads * d), dtype=torch.bfloat16, device=q.device)
    ok_scan = _aot.launch(
        "dataflow_action_attn_scan64_d256",
        (o_part, ml_part, q_in, k_bnsd, v_bnsd, fm_tensor, prefix_len),
        (b, m, cache_rows, n_chunks, npos, q_is_bnsd, has_mask, fm_b_stride, fm_h_stride, _bits(softmax_scale)),
    )
    ok_red = ok_scan and _aot.launch(
        "dataflow_action_attn_reduce_d256",
        (out, o_part, ml_part, gate),
        (b, m, n_chunks, 1, m * heads * d, heads * d),
    )
    if not ok_red:
        return bf16_attn.gated_kvcache_attention(
            q, k_cache, v_cache, prefix_len, new_pos, gate, flash_mask=flash_mask, scale=scale,
        )
    return out


def _euler_envelope_ok(x, h, weight, dt, dof_mask, padding_velocity, pinned, pinned_values) -> bool:
    if (
        not _has_kernel("dataflow_action_euler_head")
        or x.device.type != "npu"
        or x.dtype != torch.float32
        or x.ndim != 3
        or not x.is_contiguous()
    ):
        return False
    b, m, actions = x.shape
    if not (1 <= b <= 16 and 1 <= m <= 64 and 1 <= actions <= 64):
        return False
    if (
        h.device != x.device
        or h.dtype != torch.bfloat16
        or h.ndim != 3
        or not h.is_contiguous()
        or h.shape[0] != b
        or h.shape[1] != m
        or not (64 <= h.shape[2] <= 4096 and h.shape[2] % 64 == 0)
    ):
        return False
    k_cols = int(h.shape[2])
    if (
        weight.device != x.device
        or weight.dtype != torch.float32
        or tuple(weight.shape) != (actions, k_cols)
        or not weight.is_contiguous()
    ):
        return False
    if not math.isfinite(float(dt)):
        return False
    if dof_mask is not None:
        if (
            padding_velocity is None
            or dof_mask.device != x.device
            or dof_mask.dtype != torch.float32
            or tuple(dof_mask.shape) != (b, m, actions)
            or not dof_mask.is_contiguous()
            or padding_velocity.device != x.device
            or padding_velocity.dtype != torch.float32
            or tuple(padding_velocity.shape) != (b, m, actions)
            or not padding_velocity.is_contiguous()
        ):
            return False
    if pinned is not None:
        if (
            pinned.device != x.device
            or pinned.dtype not in (torch.int32, torch.int64)
            or tuple(pinned.shape) != (b,)
            or not pinned.is_contiguous()
        ):
            return False
    if pinned_values is not None:
        if (
            pinned is None
            or pinned_values.device != x.device
            or pinned_values.dtype != torch.float32
            or tuple(pinned_values.shape) != (b, m, actions)
            or not pinned_values.is_contiguous()
        ):
            return False
    total_rows = b * m
    splits = 4 if (total_rows * 4 <= 64 and actions >= 4) else (2 if (total_rows * 2 <= 64 and actions >= 2) else 1)
    a_per = (actions + splits - 1) // splits
    shm = (
        256
        + ((k_cols * 2 + 255) & ~255)
        + ((k_cols * 4 + 255) & ~255)
        + 6 * 256
        + ((a_per * k_cols * 4 + 255) & ~255)
        + 256
    )
    return shm <= 250000


@register(
    "flow_velocity_euler",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=True,
)
def flow_velocity_euler(x, h, weight, dt, dof_mask=None, padding_velocity=None, pinned=None, pinned_values=None):
    if not _euler_envelope_ok(x, h, weight, dt, dof_mask, padding_velocity, pinned, pinned_values):
        return bf16_flow.flow_velocity_euler(
            x, h, weight, dt,
            dof_mask=dof_mask, padding_velocity=padding_velocity, pinned=pinned, pinned_values=pinned_values,
        )
    _ensure_warmed(x.device)
    b, m, actions = x.shape
    k_cols = int(h.shape[2])
    out = torch.empty_like(x)
    has_dof = int(dof_mask is not None)
    has_pin = int(pinned is not None)
    pin_is_i64 = int(has_pin and pinned.dtype == torch.int64)
    has_pinv = int(pinned_values is not None)
    dummy_i32 = pinned if (has_pin and not pin_is_i64) else out
    dummy_i64 = pinned if (has_pin and pin_is_i64) else out
    ok = _aot.launch(
        "dataflow_action_euler_head",
        (
            out,
            x,
            h,
            weight,
            dof_mask if has_dof else out,
            padding_velocity if has_dof else out,
            dummy_i32,
            dummy_i64,
            pinned_values if has_pinv else out,
        ),
        (b, m, actions, k_cols, _bits(dt), has_dof, has_pin, pin_is_i64, has_pinv),
    )
    if not ok:
        return bf16_flow.flow_velocity_euler(
            x, h, weight, dt,
            dof_mask=dof_mask, padding_velocity=padding_velocity, pinned=pinned, pinned_values=pinned_values,
        )
    return out
