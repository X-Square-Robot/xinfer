"""Coupled ``__mix__(1, 2)`` HiFloat8 Action super-kernels for Ascend 950DT (``ascend:dataflow``).

Provides:
- ``hifloat8_identity_mlp_chain``: 3-layer coupled Identity-Mixer chain (``M=16, K=1024, I=2048``)
  with Layer-0 ``branch is None`` init in UB, ``L0C->UB SwiGLU + asc_float2hif8_rna_sat``,
  and ``NORMAL_FIRST_VICTIM`` L2 cache scoping on streamed weights.
- ``hifloat8_post_attn_mlp_norm``: coupled ``o_proj -> add_rms_norm_quant -> gate_up ->
  L0C->UB SwiGLU + asc_float2hif8_rna_sat -> down -> add_rms_norm(_quant)`` for ``WALL-OSS-0.5``
  36L Action (accepting BF16 FIA attention output via ``o_act_scale``).
- ``hifloat8_gated_post_attn_mlp``: coupled ``o_proj -> gated_residual_modulated_rms_norm_quant ->
  gate_up -> L0C->UB SwiGLU + asc_float2hif8_rna_sat -> down`` for ``WALL-OSS-1.0-Nano`` 6L Action
  (accepting HiF8 Cube Attention ``(q, s)`` or BF16 fallback via ``o_act_scale``).
"""

from __future__ import annotations

import math
import struct
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _aot, _capture, _native
from xinfer.ops.backends.ascend.dataflow import DATAFLOW_NATIVE, DATAFLOW_PRIORITY
from xinfer.ops.backends.ascend.hif8 import matmul as _mm
from xinfer.ops.backends.ascend.hif8 import ops as hif8_ops
from xinfer.ops.registry import register

_WARMUP_LOCK = Lock()
_HF8_DATAFLOW_REQUIRES = DATAFLOW_NATIVE["requires"] if hif8_ops._HAS_HF8 else None
_F32_MAX = torch.finfo(torch.float32).max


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


def _pack_raw_weight(w_q: torch.Tensor) -> torch.Tensor:
    if w_q.is_contiguous():
        return w_q
    return _native.derived("hifloat8_nk_raw", w_q, lambda: w_q.contiguous())


def _scratch_tensors(name: str, specs: tuple[tuple[tuple[int, ...], torch.dtype], ...], device: torch.device):
    sizes = [int(math.prod(shape)) * torch.empty((), dtype=dtype).element_size() for shape, dtype in specs]
    n_bytes = _native.Carver.size(*sizes)
    stream = torch.npu.current_stream(device).npu_stream
    key = (name, device.index, stream)
    buf = _native._scratch.get(key)
    if (buf is not None and buf.numel() >= n_bytes) or not _native.capturing(device):
        carver = _native.Carver(_native.scratch(name, n_bytes, device))
        return tuple(carver.tensor(shape, dtype) for shape, dtype in specs)
    return tuple(torch.empty(shape, dtype=dtype, device=device) for shape, dtype in specs)


def _identity_scratch(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    return _scratch_tensors(
        "dataflow_hf8_identity_ws",
        (((16, 1024), torch.uint8), ((16, 2048), torch.uint8)),
        device,
    )


def _post_attn_scratch(device: torch.device):
    return _scratch_tensors(
        "dataflow_hf8_post_attn_ws",
        (
            ((16, 2048), torch.uint8),
            ((16, 1024), torch.bfloat16),
            ((16, 1024), torch.uint8),
            ((16, 2048), torch.uint8),
            ((16, 1024), torch.bfloat16),
        ),
        device,
    )


def _gated_post_attn_scratch(device: torch.device):
    return _scratch_tensors(
        "dataflow_hf8_gated_post_attn_ws",
        (
            ((16, 2048), torch.uint8),
            ((16, 1024), torch.bfloat16),
            ((16, 1024), torch.uint8),
            ((16, 2048), torch.uint8),
        ),
        device,
    )


def _ensure_warmed(device: torch.device) -> None:
    if device.type != "npu":
        return
    idx = _device_index(device)
    key = f"dataflow:hif8_blocks:{idx}"
    if _native.warmup(key):
        return
    if _capture.stream_capturing(device):
        raise RuntimeError("dataflow hif8_blocks kernels must be warmed eagerly before NPU graph capture")
    with _WARMUP_LOCK:
        if _native.warmup(key):
            return
        with torch.npu.device(device):
            bf_1k = torch.zeros((1, 16, 1024), dtype=torch.bfloat16, device=device)
            bf_2k = torch.zeros((16, 2048), dtype=torch.bfloat16, device=device)
            q_1k = torch.zeros((16, 1024), dtype=torch.uint8, device=device)
            q_2k = torch.zeros((16, 2048), dtype=torch.uint8, device=device)
            gu_w = torch.zeros((4096, 1024), dtype=torch.uint8, device=device)
            dn_w = torch.zeros((1024, 2048), dtype=torch.uint8, device=device)
            s1 = torch.ones((1,), dtype=torch.float32, device=device)
            norm_f32 = torch.ones((1024,), dtype=torch.float32, device=device)
            mod_f32 = torch.zeros((1, 3072), dtype=torch.float32, device=device)
            pr_i32 = torch.zeros((1,), dtype=torch.int32, device=device)

            if _has_kernel("hf8_identity_mlp_chain"):
                _aot.launch(
                    "hf8_identity_mlp_chain",
                    (
                        bf_1k, bf_1k, bf_1k, q_1k, q_2k,
                        gu_w, s1, dn_w, s1, gu_w, s1, dn_w, s1, gu_w, s1, dn_w, s1,
                        s1, s1, s1, s1, s1, s1,
                        mod_f32, mod_f32, mod_f32, mod_f32, mod_f32, mod_f32,
                        mod_f32, mod_f32, mod_f32, mod_f32, mod_f32, mod_f32,
                        pr_i32,
                    ),
                    (_bits(1e-6), _bits(1.0 / 1024.0), 1, 0),
                )

            if _has_kernel("hf8_post_attn_mlp_norm"):
                _aot.launch(
                    "hf8_post_attn_mlp_norm",
                    (
                        bf_1k, bf_1k, q_1k,
                        q_2k, bf_1k, q_1k, q_2k, bf_1k,
                        bf_2k, q_2k, s1, bf_1k,
                        dn_w, s1, norm_f32,
                        gu_w, s1, s1,
                        dn_w, s1, s1,
                        norm_f32, s1,
                    ),
                    (_bits(1e-6), _bits(1.0 / 1024.0), 1, 1),
                )

            if _has_kernel("hf8_gated_post_attn_mlp"):
                _aot.launch(
                    "hf8_gated_post_attn_mlp",
                    (
                        bf_1k, bf_1k, bf_1k,
                        q_2k, bf_1k, q_1k, q_2k,
                        bf_2k, q_2k, s1, bf_1k, bf_1k,
                        dn_w, s1, mod_f32,
                        gu_w, s1, s1,
                        dn_w, s1, s1,
                        mod_f32, pr_i32,
                    ),
                    (_bits(1e-6), _bits(1.0 / 1024.0), 0, 0, 0),
                )
            torch.npu.synchronize(device)
        _native.mark_warm(key)


def _valid_eps(eps) -> bool:
    return (
        isinstance(eps, (int, float))
        and not isinstance(eps, bool)
        and math.isfinite(float(eps))
        and 0.0 < float(eps) <= _F32_MAX
    )


def _weight_pair_ok(pair, expected_shape: tuple[int, int], device: torch.device) -> bool:
    if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
        return False
    w_q, w_s = pair
    return (
        torch.is_tensor(w_q)
        and torch.is_tensor(w_s)
        and w_q.device == device
        and w_s.device == device
        and w_q.dtype == torch.uint8
        and tuple(w_q.shape) == expected_shape
        and w_s.numel() == 1
    )


def _scalar_scale_ok(scale, device: torch.device) -> bool:
    if torch.is_tensor(scale):
        return scale.device == device and scale.numel() == 1
    return isinstance(scale, (int, float)) and not isinstance(scale, bool) and math.isfinite(float(scale))


def _identity_chain_ok(
    h, branch, gate, gate_up_weights, down_weights, gate_up_act_scales, down_act_scales,
    modulations, eps, pinned_modulations, pinned_rows,
) -> bool:
    n_layers = len(gate_up_weights)
    if (
        not _has_kernel("hf8_identity_mlp_chain")
        or n_layers < 3
        or len(down_weights) != n_layers
        or len(gate_up_act_scales) != n_layers
        or len(down_act_scales) != n_layers
        or len(modulations) != 2 * n_layers
        or not torch.is_tensor(h)
        or h.device.type != "npu"
        or h.dtype != torch.bfloat16
        or tuple(h.shape) != (1, 16, 1024)
        or not h.is_contiguous()
        or not _valid_eps(eps)
    ):
        return False
    dev = h.device
    if not all(_weight_pair_ok(w, (4096, 1024), dev) for w in gate_up_weights):
        return False
    if not all(_weight_pair_ok(w, (1024, 2048), dev) for w in down_weights):
        return False
    if not all(_scalar_scale_ok(s, dev) for s in gate_up_act_scales):
        return False
    if not all(_scalar_scale_ok(s, dev) for s in down_act_scales):
        return False
    if not all(
        torch.is_tensor(m) and m.device == dev and m.dtype == torch.float32
        and tuple(m.shape) == (1, 3072) and m.is_contiguous()
        for m in modulations
    ):
        return False
    has_pinned = pinned_rows is not None
    if (branch is None) != (gate is None):
        return False
    if branch is not None:
        valid_gate = ((1, 16, 1024),) if has_pinned else ((1, 1, 1024),)
        if not (
            torch.is_tensor(branch)
            and branch.device == dev
            and branch.dtype == torch.bfloat16
            and tuple(branch.shape) == (1, 16, 1024)
            and branch.is_contiguous()
            and torch.is_tensor(gate)
            and gate.device == dev
            and gate.dtype == torch.bfloat16
            and tuple(gate.shape) in valid_gate
            and gate.is_contiguous()
        ):
            return False
    if has_pinned:
        if not (
            pinned_modulations is not None
            and len(pinned_modulations) == 2 * n_layers
            and torch.is_tensor(pinned_rows)
            and pinned_rows.device == dev
            and pinned_rows.dtype == torch.int32
            and tuple(pinned_rows.shape) == (1,)
            and pinned_rows.is_contiguous()
            and all(
                torch.is_tensor(m) and m.device == dev and m.dtype == torch.float32
                and tuple(m.shape) == (1, 3072) and m.is_contiguous()
                for m in pinned_modulations
            )
        ):
            return False
    return True


def _attn_input_ok(attn_in, o_act_scale, device: torch.device) -> bool:
    if o_act_scale is not None:
        return (
            _scalar_scale_ok(o_act_scale, device)
            and torch.is_tensor(attn_in)
            and attn_in.device == device
            and attn_in.dtype == torch.bfloat16
            and tuple(attn_in.shape) == (16, 2048)
            and attn_in.is_contiguous()
        )
    if not (isinstance(attn_in, (tuple, list)) and len(attn_in) == 2):
        return False
    q, s = attn_in
    return (
        torch.is_tensor(q)
        and torch.is_tensor(s)
        and q.device == device
        and q.dtype == torch.uint8
        and tuple(q.shape) == (16, 2048)
        and q.is_contiguous()
        and s.device == device
        and s.numel() == 1
    )


def _post_attn_ok(
    attn_in, residual, o_weight, post_norm, gate_up_weight, down_weight, next_norm, eps,
    gate_up_act_scale, down_act_scale, o_act_scale, next_act_scale,
) -> bool:
    if (
        not _has_kernel("hf8_post_attn_mlp_norm")
        or not torch.is_tensor(residual)
        or residual.device.type != "npu"
        or residual.dtype != torch.bfloat16
        or tuple(residual.shape) != (1, 16, 1024)
        or not residual.is_contiguous()
        or not _valid_eps(eps)
    ):
        return False
    dev = residual.device
    if not _attn_input_ok(attn_in, o_act_scale, dev):
        return False
    if not (
        _weight_pair_ok(o_weight, (1024, 2048), dev)
        and _weight_pair_ok(gate_up_weight, (4096, 1024), dev)
        and _weight_pair_ok(down_weight, (1024, 2048), dev)
    ):
        return False
    for norm_w in (post_norm, next_norm):
        if not (
            torch.is_tensor(norm_w)
            and norm_w.device == dev
            and norm_w.dtype in (torch.float32, torch.bfloat16)
            and tuple(norm_w.shape) == (1024,)
        ):
            return False
    if not (_scalar_scale_ok(gate_up_act_scale, dev) and _scalar_scale_ok(down_act_scale, dev)):
        return False
    if next_act_scale is not None and not _scalar_scale_ok(next_act_scale, dev):
        return False
    return True


def _gated_post_attn_ok(
    attn_in, residual, branch_gate, o_weight, post_mod, gate_up_weight, down_weight, eps,
    gate_up_act_scale, down_act_scale, o_act_scale, pinned_post_mod, pinned_rows,
) -> bool:
    if (
        not _has_kernel("hf8_gated_post_attn_mlp")
        or not torch.is_tensor(residual)
        or residual.device.type != "npu"
        or residual.dtype != torch.bfloat16
        or tuple(residual.shape) != (1, 16, 1024)
        or not residual.is_contiguous()
        or not _valid_eps(eps)
    ):
        return False
    dev = residual.device
    if not _attn_input_ok(attn_in, o_act_scale, dev):
        return False
    if not (
        torch.is_tensor(branch_gate)
        and branch_gate.device == dev
        and branch_gate.dtype == torch.bfloat16
        and tuple(branch_gate.shape) in ((1, 1, 1024), (1, 16, 1024))
        and branch_gate.is_contiguous()
        and torch.is_tensor(post_mod)
        and post_mod.device == dev
        and post_mod.dtype == torch.float32
        and tuple(post_mod.shape) == (1, 3072)
        and post_mod.is_contiguous()
    ):
        return False
    if not (
        _weight_pair_ok(o_weight, (1024, 2048), dev)
        and _weight_pair_ok(gate_up_weight, (4096, 1024), dev)
        and _weight_pair_ok(down_weight, (1024, 2048), dev)
    ):
        return False
    if not (_scalar_scale_ok(gate_up_act_scale, dev) and _scalar_scale_ok(down_act_scale, dev)):
        return False
    if (pinned_post_mod is None) != (pinned_rows is None):
        return False
    if pinned_rows is not None:
        if not (
            torch.is_tensor(pinned_post_mod)
            and pinned_post_mod.device == dev
            and pinned_post_mod.dtype == torch.float32
            and tuple(pinned_post_mod.shape) == (1, 3072)
            and pinned_post_mod.is_contiguous()
            and torch.is_tensor(pinned_rows)
            and pinned_rows.device == dev
            and pinned_rows.dtype == torch.int32
            and tuple(pinned_rows.shape) == (1,)
            and pinned_rows.is_contiguous()
        ):
            return False
    return True


@register(
    "hifloat8_identity_mlp_chain",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=_HF8_DATAFLOW_REQUIRES,
    version=DATAFLOW_NATIVE["version"],
    deterministic=False,
)
def hifloat8_identity_mlp_chain(
    h, branch, gate, gate_up_weights, down_weights, gate_up_act_scales, down_act_scales,
    modulations, eps, *, pinned_modulations=None, pinned_rows=None,
):
    """Run consecutive HiF8 Identity-Mixer layers via 3-layer coupled ``__mix__(1, 2)`` launches."""
    if not _identity_chain_ok(
        h, branch, gate, gate_up_weights, down_weights, gate_up_act_scales, down_act_scales,
        modulations, eps, pinned_modulations, pinned_rows,
    ):
        return hif8_ops.hifloat8_identity_mlp_chain(
            h, branch, gate, gate_up_weights, down_weights, gate_up_act_scales, down_act_scales,
            modulations, eps, pinned_modulations=pinned_modulations, pinned_rows=pinned_rows,
        )

    dev = h.device
    _ensure_warmed(dev)
    h = h.clone()
    if branch is not None:
        branch = branch.clone()
        gate = gate.clone()
    n_layers = len(gate_up_weights)
    has_pinned = int(pinned_rows is not None)
    normed_q_ws, hidden_q_ws = _identity_scratch(dev)
    chunks = n_layers // 3
    eps_bits, inv_d_bits = _bits(eps), _bits(1.0 / 1024.0)

    for chunk_idx in range(chunks):
        base = 3 * chunk_idx
        has_init = int(branch is not None)
        if not has_init:
            branch = torch.empty_like(h)
            gate = torch.empty((1, 16 if has_pinned else 1, 1024), dtype=torch.bfloat16, device=dev)

        gu_q = tuple(_pack_raw_weight(gate_up_weights[base + k][0]) for k in range(3))
        gu_ws = tuple(_mm.prepare_scale(gate_up_weights[base + k][1], dev) for k in range(3))
        dn_q = tuple(_pack_raw_weight(down_weights[base + k][0]) for k in range(3))
        dn_ws = tuple(_mm.prepare_scale(down_weights[base + k][1], dev) for k in range(3))
        gu_as = tuple(_mm.prepare_scale(gate_up_act_scales[base + k], dev) for k in range(3))
        dn_as = tuple(_mm.prepare_scale(down_act_scales[base + k], dev) for k in range(3))
        mods_c = modulations[2 * base : 2 * base + 6]
        pmods_c = pinned_modulations[2 * base : 2 * base + 6] if has_pinned else mods_c
        prows = pinned_rows if has_pinned else h

        launched = _aot.launch(
            "hf8_identity_mlp_chain",
            (
                h, branch, gate, normed_q_ws, hidden_q_ws,
                gu_q[0], gu_ws[0], dn_q[0], dn_ws[0],
                gu_q[1], gu_ws[1], dn_q[1], dn_ws[1],
                gu_q[2], gu_ws[2], dn_q[2], dn_ws[2],
                gu_as[0], gu_as[1], gu_as[2],
                dn_as[0], dn_as[1], dn_as[2],
                mods_c[0], mods_c[1], mods_c[2], mods_c[3], mods_c[4], mods_c[5],
                pmods_c[0], pmods_c[1], pmods_c[2], pmods_c[3], pmods_c[4], pmods_c[5],
                prows,
            ),
            (eps_bits, inv_d_bits, has_init, has_pinned),
        )
        if not launched:
            return hif8_ops.hifloat8_identity_mlp_chain(
                h, branch if has_init else None, gate if has_init else None,
                gate_up_weights[base:], down_weights[base:],
                gate_up_act_scales[base:], down_act_scales[base:],
                modulations[2 * base:], eps,
                pinned_modulations=(pinned_modulations[2 * base:] if pinned_modulations is not None else None),
                pinned_rows=pinned_rows,
            )

    rem_start = chunks * 3
    if rem_start < n_layers:
        return hif8_ops.hifloat8_identity_mlp_chain(
            h, branch, gate,
            gate_up_weights[rem_start:], down_weights[rem_start:],
            gate_up_act_scales[rem_start:], down_act_scales[rem_start:],
            modulations[2 * rem_start:], eps,
            pinned_modulations=(pinned_modulations[2 * rem_start:] if pinned_modulations is not None else None),
            pinned_rows=pinned_rows,
        )
    return h, branch, gate


@register(
    "hifloat8_post_attn_mlp_norm",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=_HF8_DATAFLOW_REQUIRES,
    version=DATAFLOW_NATIVE["version"],
    deterministic=False,
)
def hifloat8_post_attn_mlp_norm(
    attn_in, residual, o_weight, post_norm, gate_up_weight, down_weight, next_norm, eps, *,
    gate_up_act_scale, down_act_scale, o_act_scale=None, next_act_scale=None,
):
    """Fused static HiF8 ``o_proj -> add_rms_norm_quant -> SwiGLU MLP -> add_rms_norm(_quant)``."""
    if not _post_attn_ok(
        attn_in, residual, o_weight, post_norm, gate_up_weight, down_weight, next_norm, eps,
        gate_up_act_scale, down_act_scale, o_act_scale, next_act_scale,
    ):
        return hif8_ops.hifloat8_post_attn_mlp_norm(
            attn_in, residual, o_weight, post_norm, gate_up_weight, down_weight, next_norm, eps,
            gate_up_act_scale=gate_up_act_scale, down_act_scale=down_act_scale,
            o_act_scale=o_act_scale, next_act_scale=next_act_scale,
        )

    dev = residual.device
    _ensure_warmed(dev)
    attn_q_ws, o_ws, mid_q_ws, hid_q_ws, d_out_ws = _post_attn_scratch(dev)

    has_o_act_scale = int(o_act_scale is not None)
    emit_next_q = int(next_act_scale is not None)
    h_out = torch.empty_like(residual)
    if emit_next_q:
        next_q = torch.empty((16, 1024), dtype=torch.uint8, device=dev)
        normed_bf16 = o_ws
        next_s = _mm.prepare_scale(next_act_scale, dev)
        next_as_arg = next_s
    else:
        next_q = mid_q_ws
        normed_bf16 = torch.empty_like(residual)
        next_s = None
        next_as_arg = _mm.prepare_scale(down_act_scale, dev)

    if has_o_act_scale:
        attn_bf16_arg = attn_in
        attn_q_arg = attn_q_ws
        attn_s_arg = _mm.prepare_scale(o_act_scale, dev)
    else:
        attn_bf16_arg = o_ws
        attn_q_arg = attn_in[0]
        attn_s_arg = _mm.prepare_scale(attn_in[1], dev)

    o_q, o_ws_s = _pack_raw_weight(o_weight[0]), _mm.prepare_scale(o_weight[1], dev)
    gu_q, gu_ws_s = _pack_raw_weight(gate_up_weight[0]), _mm.prepare_scale(gate_up_weight[1], dev)
    dn_q, dn_ws_s = _pack_raw_weight(down_weight[0]), _mm.prepare_scale(down_weight[1], dev)
    gu_as = _mm.prepare_scale(gate_up_act_scale, dev)
    dn_as = _mm.prepare_scale(down_act_scale, dev)
    post_g = _mm.prepare_gamma(post_norm, zero_centered=False)
    next_g = _mm.prepare_gamma(next_norm, zero_centered=False)

    launched = _aot.launch(
        "hf8_post_attn_mlp_norm",
        (
            h_out, normed_bf16, next_q,
            attn_q_ws, o_ws, mid_q_ws, hid_q_ws, d_out_ws,
            attn_bf16_arg, attn_q_arg, attn_s_arg, residual,
            o_q, o_ws_s, post_g,
            gu_q, gu_ws_s, gu_as,
            dn_q, dn_ws_s, dn_as,
            next_g, next_as_arg,
        ),
        (_bits(eps), _bits(1.0 / 1024.0), has_o_act_scale, emit_next_q),
    )
    if not launched:
        return hif8_ops.hifloat8_post_attn_mlp_norm(
            attn_in, residual, o_weight, post_norm, gate_up_weight, down_weight, next_norm, eps,
            gate_up_act_scale=gate_up_act_scale, down_act_scale=down_act_scale,
            o_act_scale=o_act_scale, next_act_scale=next_act_scale,
        )
    if emit_next_q:
        return h_out, None, (next_q, next_s)
    return h_out, normed_bf16, None


@register(
    "hifloat8_gated_post_attn_mlp",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=_HF8_DATAFLOW_REQUIRES,
    version=DATAFLOW_NATIVE["version"],
    deterministic=False,
)
def hifloat8_gated_post_attn_mlp(
    attn_in, residual, branch_gate, o_weight, post_mod, gate_up_weight, down_weight, eps, *,
    gate_up_act_scale, down_act_scale, o_act_scale=None, pinned_post_mod=None, pinned_rows=None,
):
    """Fused static HiF8 ``o_proj -> gated_residual_modulated_rms_norm_quant -> SwiGLU MLP``."""
    if not _gated_post_attn_ok(
        attn_in, residual, branch_gate, o_weight, post_mod, gate_up_weight, down_weight, eps,
        gate_up_act_scale, down_act_scale, o_act_scale, pinned_post_mod, pinned_rows,
    ):
        return hif8_ops.hifloat8_gated_post_attn_mlp(
            attn_in, residual, branch_gate, o_weight, post_mod, gate_up_weight, down_weight, eps,
            gate_up_act_scale=gate_up_act_scale, down_act_scale=down_act_scale,
            o_act_scale=o_act_scale, pinned_post_mod=pinned_post_mod, pinned_rows=pinned_rows,
        )

    dev = residual.device
    _ensure_warmed(dev)
    attn_q_ws, o_ws, mid_q_ws, hid_q_ws = _gated_post_attn_scratch(dev)

    has_o_act_scale = int(o_act_scale is not None)
    has_pinned = int(pinned_rows is not None)
    bg_bcast = int(branch_gate.shape[1] == 1)
    h_out = torch.empty_like(residual)
    branch_out = torch.empty_like(residual)
    post_gate = torch.empty((1, 16 if has_pinned else 1, 1024), dtype=torch.bfloat16, device=dev)

    if has_o_act_scale:
        attn_bf16_arg = attn_in
        attn_q_arg = attn_q_ws
        attn_s_arg = _mm.prepare_scale(o_act_scale, dev)
    else:
        attn_bf16_arg = o_ws
        attn_q_arg = attn_in[0]
        attn_s_arg = _mm.prepare_scale(attn_in[1], dev)

    o_q, o_ws_s = _pack_raw_weight(o_weight[0]), _mm.prepare_scale(o_weight[1], dev)
    gu_q, gu_ws_s = _pack_raw_weight(gate_up_weight[0]), _mm.prepare_scale(gate_up_weight[1], dev)
    dn_q, dn_ws_s = _pack_raw_weight(down_weight[0]), _mm.prepare_scale(down_weight[1], dev)
    gu_as = _mm.prepare_scale(gate_up_act_scale, dev)
    dn_as = _mm.prepare_scale(down_act_scale, dev)
    pmod_arg = pinned_post_mod if has_pinned else post_mod
    prows_arg = pinned_rows if has_pinned else residual

    launched = _aot.launch(
        "hf8_gated_post_attn_mlp",
        (
            h_out, branch_out, post_gate,
            attn_q_ws, o_ws, mid_q_ws, hid_q_ws,
            attn_bf16_arg, attn_q_arg, attn_s_arg, residual, branch_gate,
            o_q, o_ws_s, post_mod,
            gu_q, gu_ws_s, gu_as,
            dn_q, dn_ws_s, dn_as,
            pmod_arg, prows_arg,
        ),
        (_bits(eps), _bits(1.0 / 1024.0), bg_bcast, has_pinned, has_o_act_scale),
    )
    if not launched:
        return hif8_ops.hifloat8_gated_post_attn_mlp(
            attn_in, residual, branch_gate, o_weight, post_mod, gate_up_weight, down_weight, eps,
            gate_up_act_scale=gate_up_act_scale, down_act_scale=down_act_scale,
            o_act_scale=o_act_scale, pinned_post_mod=pinned_post_mod, pinned_rows=pinned_rows,
        )
    return h_out, branch_out, post_gate
