"""Vectorized Action AdaRMSNorm & step preamble kernels for Ascend 950DT (``ascend:dataflow``)."""

from __future__ import annotations

import math
import struct
from threading import Lock

import torch

from xinfer.ops.backends.ascend import _aot, _capture, _native
from xinfer.ops.backends.ascend.bf16 import flow as bf16_flow
from xinfer.ops.backends.ascend.bf16 import norm as bf16_norm
from xinfer.ops.backends.ascend.dataflow import DATAFLOW_NATIVE, DATAFLOW_PRIORITY
from xinfer.ops.registry import register

_WARMUP_LOCK = Lock()
_MAX_BATCH = 64
_MIN_COLS = 64
_MAX_COLS = 4096
_NORM_KERNELS = (
    "dataflow_adarms_single",
    "dataflow_adarms_gated",
    "dataflow_adarms_double",
    "dataflow_action_preamble",
)


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(value)))[0]


def _device_index(device: torch.device) -> int:
    if device.index is None and device.type == "npu":
        return int(torch.npu.current_device())
    return 0 if device.index is None else int(device.index)


def _has_norm_kernels() -> bool:
    if not _native.enabled():
        return False
    lib = _native.core_library()
    tvm_lib = _native.lib
    for name in _NORM_KERNELS:
        has_c = lib is not None and _native.has_symbol(lib, f"xinfer_aot_{name}_call")
        has_ffi = tvm_lib is not None and hasattr(tvm_lib, name)
        if not (has_c or has_ffi):
            return False
    return True


def _ensure_warmed(device: torch.device) -> None:
    if device.type != "npu":
        return
    idx = _device_index(device)
    key = f"dataflow:norm:{idx}"
    if _native.warmup(key):
        return
    if _capture.stream_capturing(device):
        raise RuntimeError("dataflow norm kernels must be warmed eagerly before NPU graph capture")
    with _WARMUP_LOCK:
        if _native.warmup(key):
            return
        with torch.npu.device(device):
            x = torch.zeros((1, 1, _MIN_COLS), dtype=torch.bfloat16, device=device)
            mod = torch.zeros((1, 3 * _MIN_COLS), dtype=torch.float32, device=device)
            gate = torch.empty((1, 1, _MIN_COLS), dtype=torch.bfloat16, device=device)
            res = torch.zeros((1, 1, _MIN_COLS), dtype=torch.bfloat16, device=device)
            prows = torch.zeros((1,), dtype=torch.int32, device=device)
            eps_b = _bits(1e-6)
            inv_b = _bits(1.0 / _MIN_COLS)
            _aot.launch("dataflow_adarms_single", (x, gate, x, mod, mod, prows), (eps_b, inv_b, 1, 1, _MIN_COLS, 0))
            _aot.launch(
                "dataflow_adarms_gated",
                (x, gate, res, res, x, gate, mod, mod, prows),
                (eps_b, inv_b, 1, 1, _MIN_COLS, 1, 0),
            )
            _aot.launch(
                "dataflow_adarms_double",
                (res, x, gate, gate, mod, mod, mod, mod, prows),
                (eps_b, inv_b, 1, 1, _MIN_COLS, 1, 0),
            )
            pos = torch.zeros((3, 1, 1), dtype=torch.int64, device=device)
            invf = torch.ones((1,), dtype=torch.float32, device=device)
            cs = torch.empty((1, 1), dtype=torch.float32, device=device)
            si = torch.empty((1, 1), dtype=torch.float32, device=device)
            _aot.launch(
                "dataflow_action_preamble",
                (cs, si, prows, prows, cs, cs, pos, invf, pos, cs, cs, cs),
                (1, 1, 0, 0, 0, 1, 0, 0, 0),
            )
            torch.npu.synchronize(device)
        _native.mark_warm(key)


def _common_ok(x: torch.Tensor, modulation: torch.Tensor, eps: float) -> bool:
    if (
        x.device.type != "npu"
        or x.ndim != 3
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
    ):
        return False
    b, l_len, d = x.shape
    if not (1 <= b <= _MAX_BATCH and l_len >= 1 and _MIN_COLS <= d <= _MAX_COLS and d % 64 == 0):
        return False
    if (
        modulation.device != x.device
        or modulation.dtype != torch.float32
        or tuple(modulation.shape) != (b, 3 * d)
        or not modulation.is_contiguous()
    ):
        return False
    return math.isfinite(float(eps)) and 0.0 < float(eps) <= torch.finfo(torch.float32).max


def _pinned_ok(
    device: torch.device, b: int, d: int, pinned_mod: torch.Tensor | None, pinned_rows: torch.Tensor | None
) -> bool:
    if pinned_mod is None and pinned_rows is None:
        return True
    if pinned_mod is None or pinned_rows is None:
        return False
    return (
        pinned_mod.device == device
        and pinned_mod.dtype == torch.float32
        and tuple(pinned_mod.shape) == (b, 3 * d)
        and pinned_mod.is_contiguous()
        and pinned_rows.device == device
        and pinned_rows.dtype == torch.int32
        and tuple(pinned_rows.shape) == (b,)
        and pinned_rows.is_contiguous()
    )


def _gate_ok(gate: torch.Tensor, x: torch.Tensor, pinned: bool) -> bool:
    b, l_len, d = x.shape
    valid_shapes = ((b, l_len, d),) if pinned else ((b, 1, d), (b, l_len, d))
    return (
        gate.device == x.device
        and gate.dtype == torch.bfloat16
        and tuple(gate.shape) in valid_shapes
        and gate.is_contiguous()
    )


@register(
    "modulated_rms_norm",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=True,
)
def modulated_rms_norm(x, modulation, eps, pinned_modulation=None, pinned_rows=None):
    if not (
        _has_norm_kernels()
        and _common_ok(x, modulation, eps)
        and _pinned_ok(x.device, x.shape[0], x.shape[2], pinned_modulation, pinned_rows)
    ):
        return bf16_norm.modulated_rms_norm(
            x, modulation, eps, pinned_modulation=pinned_modulation, pinned_rows=pinned_rows
        )
    _ensure_warmed(x.device)
    b, l_len, d = x.shape
    has_pinned = int(pinned_rows is not None)
    out = torch.empty_like(x)
    gate = torch.empty((b, l_len if has_pinned else 1, d), dtype=torch.bfloat16, device=x.device)
    pmod = pinned_modulation if has_pinned else modulation
    prows = pinned_rows if has_pinned else out
    if not _aot.launch(
        "dataflow_adarms_single",
        (out, gate, x, modulation, pmod, prows),
        (_bits(eps), _bits(1.0 / d), b, l_len, d, has_pinned),
    ):
        return bf16_norm.modulated_rms_norm(
            x, modulation, eps, pinned_modulation=pinned_modulation, pinned_rows=pinned_rows
        )
    return out, gate


@register(
    "gated_residual_modulated_rms_norm",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=True,
)
def gated_residual_modulated_rms_norm(
    residual, branch, branch_gate, modulation, eps, pinned_modulation=None, pinned_rows=None
):
    has_pinned = int(pinned_rows is not None)
    if not (
        _has_norm_kernels()
        and _common_ok(residual, modulation, eps)
        and _pinned_ok(residual.device, residual.shape[0], residual.shape[2], pinned_modulation, pinned_rows)
        and branch.device == residual.device
        and branch.dtype == torch.bfloat16
        and branch.shape == residual.shape
        and branch.is_contiguous()
        and _gate_ok(branch_gate, residual, bool(has_pinned))
    ):
        return bf16_norm.gated_residual_modulated_rms_norm(
            residual, branch, branch_gate, modulation, eps,
            pinned_modulation=pinned_modulation, pinned_rows=pinned_rows,
        )
    _ensure_warmed(residual.device)
    b, l_len, d = residual.shape
    out = torch.empty_like(residual)
    res_out = torch.empty_like(residual)
    gate = torch.empty((b, l_len if has_pinned else 1, d), dtype=torch.bfloat16, device=residual.device)
    bg_bcast = int(branch_gate.shape[1] == 1)
    pmod = pinned_modulation if has_pinned else modulation
    prows = pinned_rows if has_pinned else out
    if not _aot.launch(
        "dataflow_adarms_gated",
        (out, gate, res_out, residual, branch, branch_gate, modulation, pmod, prows),
        (_bits(eps), _bits(1.0 / d), b, l_len, d, bg_bcast, has_pinned),
    ):
        return bf16_norm.gated_residual_modulated_rms_norm(
            residual, branch, branch_gate, modulation, eps,
            pinned_modulation=pinned_modulation, pinned_rows=pinned_rows,
        )
    return out, gate, res_out


@register(
    "identity_layer_norms_",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=True,
)
def identity_layer_norms_(
    residual, branch, branch_gate, input_modulation, post_modulation, eps,
    pinned_input_modulation=None, pinned_post_modulation=None, pinned_rows=None,
):
    has_pinned = int(pinned_rows is not None)
    if not (
        _has_norm_kernels()
        and _common_ok(residual, input_modulation, eps)
        and _common_ok(residual, post_modulation, eps)
        and _pinned_ok(residual.device, residual.shape[0], residual.shape[2], pinned_input_modulation, pinned_rows)
        and _pinned_ok(residual.device, residual.shape[0], residual.shape[2], pinned_post_modulation, pinned_rows)
        and branch.device == residual.device
        and branch.dtype == torch.bfloat16
        and branch.shape == residual.shape
        and branch.is_contiguous()
        and _gate_ok(branch_gate, residual, bool(has_pinned))
    ):
        return bf16_norm.identity_layer_norms_(
            residual, branch, branch_gate, input_modulation, post_modulation, eps,
            pinned_input_modulation=pinned_input_modulation,
            pinned_post_modulation=pinned_post_modulation,
            pinned_rows=pinned_rows,
        )
    _ensure_warmed(residual.device)
    b, l_len, d = residual.shape
    gate = torch.empty((b, l_len if has_pinned else 1, d), dtype=torch.bfloat16, device=residual.device)
    pg_bcast = int(branch_gate.shape[1] == 1)
    pm1 = pinned_input_modulation if has_pinned else input_modulation
    pm2 = pinned_post_modulation if has_pinned else post_modulation
    prows = pinned_rows if has_pinned else gate
    if not _aot.launch(
        "dataflow_adarms_double",
        (residual, branch, gate, branch_gate, input_modulation, post_modulation, pm1, pm2, prows),
        (_bits(eps), _bits(1.0 / d), b, l_len, d, pg_bcast, has_pinned),
    ):
        return bf16_norm.identity_layer_norms_(
            residual, branch, branch_gate, input_modulation, post_modulation, eps,
            pinned_input_modulation=pinned_input_modulation,
            pinned_post_modulation=pinned_post_modulation,
            pinned_rows=pinned_rows,
        )
    return gate


def _preamble_scratch(
    device: torch.device,
    rows: int,
    half: int,
    action_dim: int,
    *,
    has_pinned: bool,
    has_z: bool,
    has_padding: bool,
):
    sizes = [rows * half * 4, rows * half * 4, 4]
    if has_pinned:
        sizes.append(4)
    if has_z:
        sizes.append(rows * action_dim * 4)
    if has_padding:
        sizes.append(rows * action_dim * 4)
    nbytes = _native.Carver.size(*sizes)
    stream = torch.npu.current_stream(device).npu_stream
    key = ("dataflow_preamble", device.index, stream)
    buf = _native._scratch.get(key)
    if (buf is not None and buf.numel() >= nbytes) or not _native.capturing(device):
        carver = _native.Carver(_native.scratch("dataflow_preamble", nbytes, device))
        return (
            carver.tensor((rows, half), torch.float32),
            carver.tensor((rows, half), torch.float32),
            carver.tensor((1,), torch.int32) if has_pinned else None,
            carver.tensor((1,), torch.int32),
            carver.tensor((1, rows, action_dim), torch.float32) if has_z else None,
            carver.tensor((1, rows, action_dim), torch.float32) if has_padding else None,
        )
    return (
        torch.empty((rows, half), dtype=torch.float32, device=device),
        torch.empty((rows, half), dtype=torch.float32, device=device),
        torch.empty((1,), dtype=torch.int32, device=device) if has_pinned else None,
        torch.empty((1,), dtype=torch.int32, device=device),
        torch.empty((1, rows, action_dim), dtype=torch.float32, device=device) if has_z else None,
        torch.empty((1, rows, action_dim), dtype=torch.float32, device=device) if has_padding else None,
    )


def _preamble_ok(
    positions: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section,
    inference_delay: torch.Tensor | None,
    noise: torch.Tensor | None,
    prefix: torch.Tensor | None,
    padding_action: torch.Tensor | None,
) -> bool:
    if (
        not _has_norm_kernels()
        or positions.device.type != "npu"
        or positions.ndim != 3
        or positions.shape[0] != 3
        or positions.shape[1] != 1
        or positions.dtype != torch.int64
        or not positions.is_contiguous()
        or inv_freq.device != positions.device
        or inv_freq.ndim != 1
        or inv_freq.dtype != torch.float32
        or len(mrope_section) < 3
    ):
        return False
    dev = positions.device
    rows = int(positions.shape[2])
    if inference_delay is not None and (
        inference_delay.device != dev
        or inference_delay.dtype != torch.int64
        or inference_delay.numel() != 1
        or not inference_delay.is_contiguous()
    ):
        return False
    if noise is not None and (
        noise.device != dev or noise.ndim != 3 or noise.shape[0] != 1 or noise.shape[1] != rows
    ):
        return False
    if prefix is not None and (
        noise is None or prefix.device != dev or prefix.shape != noise.shape
    ):
        return False
    if padding_action is not None and (
        noise is None or padding_action.device != dev or padding_action.shape != noise.shape
    ):
        return False
    return True


@register(
    "action_step_preamble",
    backend="ascend",
    priority=DATAFLOW_PRIORITY,
    platforms=DATAFLOW_NATIVE["platforms"],
    requires=DATAFLOW_NATIVE["requires"],
    version=DATAFLOW_NATIVE["version"],
    deterministic=True,
)
def action_step_preamble(
    positions,
    inv_freq,
    mrope_section,
    prefix_p,
    *,
    inference_delay=None,
    noise=None,
    prefix=None,
    padding_action=None,
):
    if not _preamble_ok(positions, inv_freq, mrope_section, inference_delay, noise, prefix, padding_action):
        return bf16_flow.action_step_preamble(
            positions, inv_freq, mrope_section, prefix_p,
            inference_delay=inference_delay, noise=noise, prefix=prefix, padding_action=padding_action,
        )
    dev = positions.device
    _ensure_warmed(dev)
    if not inv_freq.is_contiguous():
        inv_freq = inv_freq.contiguous()
    rows = int(positions.shape[2])
    half = int(inv_freq.shape[0])
    has_pinned = inference_delay is not None
    has_z = noise is not None and prefix is not None
    has_padding = padding_action is not None and noise is not None
    action_dim = int(noise.shape[-1]) if noise is not None else 0
    if has_z:
        noise = noise.to(torch.float32).contiguous()
        prefix = prefix.to(torch.float32).contiguous()
    if has_padding:
        noise = noise.to(torch.float32).contiguous()
        padding_action = padding_action.to(torch.float32).contiguous()

    cos_out, sin_out, pinned_rows_out, prefix_len_out, z_out, padding_out = _preamble_scratch(
        dev, rows, half, action_dim, has_pinned=has_pinned, has_z=has_z, has_padding=has_padding,
    )
    dummy_f32 = cos_out
    dummy_i64 = positions
    ok = _aot.launch(
        "dataflow_action_preamble",
        (
            cos_out,
            sin_out,
            pinned_rows_out if has_pinned else prefix_len_out,
            prefix_len_out,
            z_out if has_z else dummy_f32,
            padding_out if has_padding else dummy_f32,
            positions,
            inv_freq,
            inference_delay if has_pinned else dummy_i64,
            noise if (has_z or has_padding) else dummy_f32,
            prefix if has_z else dummy_f32,
            padding_action if has_padding else dummy_f32,
        ),
        (
            rows,
            half,
            int(mrope_section[1]),
            int(mrope_section[2]),
            int(prefix_p),
            action_dim,
            int(has_pinned),
            int(has_z),
            int(has_padding),
        ),
    )
    if not ok:
        return bf16_flow.action_step_preamble(
            positions, inv_freq, mrope_section, prefix_p,
            inference_delay=inference_delay, noise=noise, prefix=prefix, padding_action=padding_action,
        )
    return cos_out, sin_out, pinned_rows_out, prefix_len_out, z_out, padding_out
