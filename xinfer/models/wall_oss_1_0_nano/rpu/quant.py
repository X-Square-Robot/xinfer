# Copyright 2026 X-Square Robot
# SPDX-License-Identifier: Apache-2.0
# Portions adapted from RhinoForge, Copyright 2026 HUIXI-AI, Apache-2.0.
# See NOTICE.
"""RPU W8 precision profiles, MXINT8 weight packing, and FP8 W8A8 references.

Implements:
- Precision preset resolution (``fp16``, ``action_mxint8``, ``w8`` with
  ``rpu_c3`` alias) and per-layer Action MXINT8 LocalSPM residency budgeting.
- Bit-exact CPU OCP MXINT8 quantization and TP8 DDR / LocalSPM shard packing
  matching the RPU MXINT8 device kernels.
- Bit-exact CPU OCP FP8 E4M3FN quantization and 32B-paired DDR layout
  reference matching the RPU FP8 W8A8 kernels (including the silicon
  ``|x| >= 480`` NaN cliff and IEEE ``+0.0`` canonicalization).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from numbers import Integral

import numpy as np
import torch

from .config import FULL_ATTENTION_LAYERS

ACTION_NUM_LAYERS = 24
ACTION_SPM_IDENTITY_BYTES = 3 * (256 + 8) * 1024  # 811,008 B (gate + up + down)
ACTION_SPM_FULL_BYTES = 8 * (256 + 8) * 1024  # 2,162,688 B (+ qkvg + o)
ACTION_SPM_CEILING_BYTES = 6 * 1024 * 1024

MXINT8_BLOCK = 32
MXINT8_SCALE_BIAS = 133  # E8M0 bias (127) + INT8 emax (6)
MXINT8_MIN_EXP = -30

FP8_SAFE_MAX = 440.0
FP8_CLAMP_MAX = 448.0
FP8_NAN_CLIFF = 480.0
FP8_ACT_SCALE_FACTOR = 16.0 / 440.0
FP8_WEIGHT_SCALE_FACTOR = 256.0 / 440.0
FP8_VMAT_SCALE_ALLCH = 1.0 / 4096.0
FP8_POS_NAN = 0x7F
FP8_NEG_NAN = 0xFF

SUPPORTED_QUANTIZATIONS = ("fp16", "action_mxint8", "w8", "rpu_c3")


@dataclass(frozen=True)
class RpuPrecision:
    """Resolved per-stage RPU precision configuration."""

    preset: str
    vision: str
    lang: str
    action: str
    action_spm_layers: tuple[int, ...] = ()

    @property
    def vision_fp8(self) -> bool:
        return self.vision == "fp8_w8a8"

    @property
    def lang_fp8(self) -> bool:
        return self.lang == "fp8_w8a8"

    @property
    def action_mxint8(self) -> bool:
        return self.action == "mxint8"


def action_spm_weight_bytes(layers: tuple[int, ...] | list[int]) -> int:
    """Per-core SPM bytes needed to stage the given MXINT8 Action layers."""
    total = 0
    for idx in layers:
        total += ACTION_SPM_FULL_BYTES if idx in FULL_ATTENTION_LAYERS else ACTION_SPM_IDENTITY_BYTES
    return total


def normalize_action_spm_layers(value, *, action_precision: str, default: tuple[int, ...]) -> tuple[int, ...]:
    """Validate and normalize Action MXINT8 LocalSPM weight residency layers."""
    if value is None:
        layers = default
    elif isinstance(value, bool):
        layers = (0,) if value else ()
    elif isinstance(value, (list, tuple)):
        if any(isinstance(item, bool) or not isinstance(item, Integral) for item in value):
            raise ValueError("action_spm_layers entries must be integers")
        layers = tuple(sorted({int(item) for item in value}))
    else:
        raise ValueError("action_spm_layers must be None, bool, or a sequence of layer indices")
    if not layers:
        return ()
    if action_precision != "mxint8":
        raise ValueError("action_spm_layers requires MXINT8 Action precision")
    if layers[0] < 0 or layers[-1] >= ACTION_NUM_LAYERS:
        raise ValueError(f"action_spm_layers indices must be in 0..{ACTION_NUM_LAYERS - 1}")
    if action_spm_weight_bytes(layers) > ACTION_SPM_CEILING_BYTES:
        raise ValueError(
            f"action_spm_layers={layers} requires {action_spm_weight_bytes(layers)} B/core, "
            f"exceeding the {ACTION_SPM_CEILING_BYTES} B staging ceiling"
        )
    return layers


def resolve_rpu_precision(quantization: str = "fp16", *, action_spm_layers=None) -> RpuPrecision:
    """Resolve an RPU quantization preset into explicit per-stage precision settings."""
    if not isinstance(quantization, str) or quantization not in SUPPORTED_QUANTIZATIONS:
        raise ValueError(
            f"WALL-OSS-1.0-Nano RPU quantization must be one of {SUPPORTED_QUANTIZATIONS}, "
            f"got {quantization!r}"
        )
    if quantization == "fp16":
        layers = normalize_action_spm_layers(action_spm_layers, action_precision="fp16", default=())
        return RpuPrecision("fp16", "fp16", "fp16", "fp16", layers)
    if quantization == "action_mxint8":
        layers = normalize_action_spm_layers(action_spm_layers, action_precision="mxint8", default=())
        return RpuPrecision("action_mxint8", "fp16", "fp16", "mxint8", layers)
    # Full 8-bit preset ("w8", alias "rpu_c3"): Vision FP8 W8A8 + Lang FP8 W8A8 + Action MXINT8 + Action SPM L0.
    layers = normalize_action_spm_layers(action_spm_layers, action_precision="mxint8", default=(0,))
    return RpuPrecision("w8", "fp8_w8a8", "fp8_w8a8", "mxint8", layers)


# ── OCP MXINT8 quantization & TP8 DDR / SPM packing ──────────────────────────


def _mxint8_quantize_blocks(array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize FP16 array [..., K] (K % 32 == 0) into (int8-as-uint8, e8m0 uint8).

    Bit-exact mirror of the RPU MXINT8 reference:
    - ``amax = max |x|`` in FP16
    - ``e = ceil(log2(amax / 127))`` in ``[-30, 10]`` (``-30`` for all-zero blocks)
    - ``q = rne(FP16(x * 2^-e))`` in ``[-127, 127]``, stored as two's-complement uint8
    - ``e8m0 = e + 133``
    """
    arr = np.ascontiguousarray(array, dtype=np.float16)
    if arr.shape[-1] % MXINT8_BLOCK != 0:
        raise ValueError(f"MXINT8 requires last dim divisible by {MXINT8_BLOCK}, got {arr.shape}")
    bits = arr.view(np.uint16)
    mag = bits & np.uint16(0x7FFF)
    if np.any(mag >= np.uint16(0x7C00)):
        raise ValueError("MXINT8 quantization requires finite FP16 inputs")

    lead = arr.shape[:-1]
    kb = arr.shape[-1] // MXINT8_BLOCK
    mag_blocks = mag.reshape(*lead, kb, MXINT8_BLOCK)
    amax = mag_blocks.max(axis=-1)  # uint16

    exp_field = (amax >> np.uint16(10)).astype(np.int32)
    frac_field = (amax & np.uint16(0x3FF)).astype(np.int32)
    nonzero = amax != 0
    subnormal = nonzero & (exp_field == 0)

    # Normal FP16: exponent = exp_field - 15, fraction = frac_field.
    f = exp_field - 15
    frac = frac_field.copy()
    if np.any(subnormal):
        sub_vals = amax[subnormal].astype(np.int32)
        msb = np.floor(np.log2(sub_vals)).astype(np.int32)
        f[subnormal] = msb - 24
        frac[subnormal] = (sub_vals << (10 - msb)) & 0x3FF

    exp = np.where(nonzero, f - 6 + (frac > 0x3F0).astype(np.int32), MXINT8_MIN_EXP)
    e8m0 = (exp + MXINT8_SCALE_BIAS).astype(np.uint8)

    # Scale x * 2^-e in FP32, round to FP16, then round-to-nearest-even to int8.
    x_blocks = arr.astype(np.float32).reshape(*lead, kb, MXINT8_BLOCK)
    scaled = np.ldexp(x_blocks, -exp[..., None]).astype(np.float16).astype(np.float32)
    q_int8 = np.rint(scaled).astype(np.int8)
    q_u8 = q_int8.view(np.uint8).reshape(*lead, kb * MXINT8_BLOCK)
    return np.ascontiguousarray(q_u8), np.ascontiguousarray(e8m0)


def pack_mxint8_col_ddr(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack TP8 column-sharded FP16 ``[8, N_local, K]`` or ``[P, 8, N_local, K]`` into MXINT8 DDR."""
    arr = np.ascontiguousarray(weight, dtype=np.float16)
    if arr.ndim == 4:
        planes = [pack_mxint8_col_ddr(arr[p]) for p in range(arr.shape[0])]
        tiles = np.ascontiguousarray(np.stack([t for t, _ in planes], axis=0))
        scales = np.ascontiguousarray(np.stack([s for _, s in planes], axis=0))
        return tiles, scales
    if arr.ndim != 3 or arr.shape[0] != 8 or arr.shape[1] % 16 != 0 or arr.shape[2] % 32 != 0:
        raise ValueError(f"MXINT8 col weight requires [8, N_local%16==0, K%32==0], got {arr.shape}")
    _, n_local, k = arr.shape
    nb, kb = n_local // 16, k // 32
    q, e8m0 = _mxint8_quantize_blocks(arr)
    tiles = np.ascontiguousarray(
        q.reshape(8, nb, 16, kb, 32).transpose(1, 3, 0, 2, 4)
    ).reshape(8, n_local, k)
    scales = np.ascontiguousarray(
        e8m0.reshape(8, nb, 16, kb).transpose(1, 0, 2, 3)
    ).reshape(8, n_local, kb)
    return tiles, scales


def pack_mxint8_col_spm(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack TP8 column-sharded FP16 ``[8, N_local, K]`` or ``[P, 8, N_local, K]`` into per-core SPM shards.

    Returns ``[8, *local_shape]`` contiguous uint8 arrays ready for per-core SPM upload.
    """
    arr = np.ascontiguousarray(weight, dtype=np.float16)
    if arr.ndim == 4:
        planes = [pack_mxint8_col_spm(arr[p]) for p in range(arr.shape[0])]
        tiles = np.ascontiguousarray(np.stack([t for t, _ in planes], axis=1))
        scales = np.ascontiguousarray(np.stack([s for _, s in planes], axis=1))
        return tiles, scales
    if arr.ndim != 3 or arr.shape[0] != 8 or arr.shape[1] % 16 != 0 or arr.shape[2] % 32 != 0:
        raise ValueError(f"MXINT8 col SPM weight requires [8, N_local%16==0, K%32==0], got {arr.shape}")
    _, n_local, k = arr.shape
    nb, kb = n_local // 16, k // 32
    q, e8m0 = _mxint8_quantize_blocks(arr)
    tiles = np.ascontiguousarray(
        q.reshape(8, nb, 16, kb, 32).transpose(0, 1, 3, 2, 4)
    ).reshape(8, n_local, k)
    scales = np.ascontiguousarray(e8m0.reshape(8, nb, 16, kb)).reshape(8, n_local, kb)
    return tiles, scales


def pack_mxint8_row_ddr(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack TP8 row-sharded FP16 ``[8, N, K_local]`` into MXINT8 DDR tiles and E8M0 scales."""
    arr = np.ascontiguousarray(weight, dtype=np.float16)
    if arr.ndim != 3 or arr.shape[0] != 8 or arr.shape[1] % 32 != 0 or arr.shape[2] % 32 != 0:
        raise ValueError(f"MXINT8 row weight requires [8, N%32==0, K_local%32==0], got {arr.shape}")
    _, n, k_local = arr.shape
    nb, npair, kb = n // 16, n // 32, k_local // 32
    q, e8m0 = _mxint8_quantize_blocks(arr)
    tiles = np.ascontiguousarray(
        q.reshape(8, nb, 16, kb, 32).transpose(1, 3, 0, 2, 4)
    ).reshape(8, n, k_local)
    scales = np.ascontiguousarray(
        e8m0.reshape(8, npair, 2, 16, kb).transpose(1, 0, 3, 2, 4)
    ).reshape(8, n, kb)
    return tiles, scales


def pack_mxint8_row_spm(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack TP8 row-sharded FP16 ``[8, N, K_local]`` into per-core SPM shards ``[8, N, K_local]``."""
    arr = np.ascontiguousarray(weight, dtype=np.float16)
    if arr.ndim != 3 or arr.shape[0] != 8 or arr.shape[1] % 32 != 0 or arr.shape[2] % 32 != 0:
        raise ValueError(f"MXINT8 row SPM weight requires [8, N%32==0, K_local%32==0], got {arr.shape}")
    _, n, k_local = arr.shape
    nb, npair, kb = n // 16, n // 32, k_local // 32
    q, e8m0 = _mxint8_quantize_blocks(arr)
    tiles = np.ascontiguousarray(
        q.reshape(8, nb, 16, kb, 32).transpose(0, 1, 3, 2, 4)
    ).reshape(8, n, k_local)
    scales = np.ascontiguousarray(
        e8m0.reshape(8, npair, 2, 16, kb).transpose(0, 1, 3, 2, 4)
    ).reshape(8, n, kb)
    return tiles, scales


# ── OCP FP8 E4M3FN W8A8 CPU reference & verification ─────────────────────────


@lru_cache(maxsize=1)
def _fp8_decode_table() -> torch.Tensor:
    vals = torch.empty(256, dtype=torch.float32)
    for b in range(256):
        sign = (b >> 7) & 1
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 0xF and mant == 0x7:
            vals[b] = float("nan")
            continue
        if exp == 0:
            v = float(mant) * (2.0**-9)
        else:
            v = (1.0 + float(mant) / 8.0) * (2.0 ** (exp - 7))
        vals[b] = -v if sign else v
    return vals


@lru_cache(maxsize=1)
def _rpu_hw_f16_to_fp8_mag_lut() -> torch.Tensor:
    codes = torch.arange(0, 0x7F, dtype=torch.int64)
    exp = (codes >> 3) & 0xF
    mant = codes & 0x7
    decode = torch.where(
        exp == 0,
        mant.to(torch.float32) * (2.0**-9),
        (1.0 + mant.to(torch.float32) / 8.0) * torch.pow(2.0, (exp - 7).to(torch.float32)),
    )
    mags = torch.arange(0, 32768, dtype=torch.int32).to(torch.uint16).view(torch.float16).to(torch.float32)
    pos = torch.searchsorted(decode, mags, right=False)
    hi_idx = pos.clamp(max=0x7E)
    lo_idx = (hi_idx - 1).clamp(min=0)
    lo_val = decode[lo_idx]
    hi_val = decode[hi_idx]
    diff_lo = mags - lo_val
    diff_hi = hi_val - mags
    pick_hi = (diff_hi < diff_lo) | ((diff_hi == diff_lo) & ((hi_idx & 1) == 0))
    chosen = torch.where(pick_hi, hi_idx, lo_idx).to(torch.uint8)
    nan_cliff = torch.isnan(mags) | torch.isinf(mags) | (mags >= FP8_NAN_CLIFF)
    return torch.where(nan_cliff, torch.full_like(chosen, FP8_POS_NAN), chosen)


def fp8_e4m3fn_to_float(codes: torch.Tensor) -> torch.Tensor:
    return _fp8_decode_table()[codes.to(torch.int64)]


def rpu_hw_half_to_fp8_e4m3fn(x: torch.Tensor) -> torch.Tensor:
    h = x.to(device="cpu", dtype=torch.float16).contiguous()
    bits = h.view(torch.uint16).to(torch.int32)
    sign = ((bits >> 15) & 1).to(torch.uint8) << 7
    mag = bits & 0x7FFF
    code_mag = _rpu_hw_f16_to_fp8_mag_lut()[mag]
    return (sign | code_mag).to(torch.uint8)


def _quantize_fp8_rows_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = x.to(device="cpu", dtype=torch.float16).contiguous()
    amax_h = h.abs().amax(dim=-1)
    nonzero = amax_h > 0
    amax_bits = amax_h.view(torch.uint16).to(torch.int32)
    exp_field = (amax_bits >> 10) & 0x1F
    e = torch.where(exp_field > 0, exp_field - 15, torch.full_like(exp_field, -15))
    shift = 8 - e
    s1 = shift.clamp(-14, 15)
    s2 = (shift - s1).clamp(-14, 15)
    p1_h = ((s1 + 15) << 10).to(torch.uint16).view(torch.float16)
    p2_h = ((s2 + 15) << 10).to(torch.uint16).view(torch.float16)
    p1_h = torch.where(nonzero, p1_h, torch.ones_like(p1_h))
    p2_h = torch.where(nonzero, p2_h, torch.ones_like(p2_h))

    t_norm = (
        (amax_h.to(torch.float32) * p2_h.to(torch.float32)).to(torch.float16).to(torch.float32)
        * p1_h.to(torch.float32)
    ).to(torch.float16).to(torch.float32)
    norm_val = torch.clamp(t_norm, min=1.0)
    rec_h = (1.0 / norm_val).to(torch.float16)
    inv_m_h = (rec_h.to(torch.float32) * FP8_SAFE_MAX).to(torch.float16)
    inv_m_h = torch.where(nonzero, inv_m_h, torch.zeros_like(inv_m_h))

    y = (h.to(torch.float32) * p2_h[:, None].to(torch.float32)).to(torch.float16)
    y = (y.to(torch.float32) * p1_h[:, None].to(torch.float32)).to(torch.float16)
    y = (y.to(torch.float32) * inv_m_h[:, None].to(torch.float32)).to(torch.float16)
    y = y.clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
    # RPU VALU add(..., +0.0) canonicalizes -0.0 -> +0.0 (IEEE 754).
    y = torch.where(y == 0, torch.zeros_like(y), y)
    q = rpu_hw_half_to_fp8_e4m3fn(y)

    act_factor_h = torch.tensor(FP8_ACT_SCALE_FACTOR, dtype=torch.float16).to(torch.float32)
    wt_factor_h = torch.tensor(FP8_WEIGHT_SCALE_FACTOR, dtype=torch.float16).to(torch.float32)
    act_scale_h = (amax_h.to(torch.float32) * act_factor_h).to(torch.float16)
    wt_scale_h = (amax_h.to(torch.float32) * wt_factor_h).to(torch.float16)
    return q, act_scale_h, wt_scale_h


def quantize_fp8_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[M, K]`` FP16 activations -> ``(q [M, K] uint8, a_scale [M, 16] float16)``."""
    q, act_scale_h, _ = _quantize_fp8_rows_impl(x)
    a_scale = act_scale_h[:, None].expand(x.size(0), 16).contiguous()
    return q, a_scale


def pack_fp8_col_weight_ddr(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize TP8 column-sharded ``[8, N_local, K]`` FP16 into 32B-paired FP8 DDR + FP16 scale."""
    arr = torch.from_numpy(np.ascontiguousarray(weight, dtype=np.float16))
    if arr.ndim != 3 or arr.shape[0] != 8 or arr.shape[1] % 16 != 0 or arr.shape[2] % 32 != 0:
        raise ValueError(f"FP8 col weight requires [8, N_local%16==0, K%32==0], got {tuple(arr.shape)}")
    _, n_local, k = arr.shape
    nj, kc = n_local // 16, k // 32
    q, _, sw = _quantize_fp8_rows_impl(arr.reshape(8 * n_local, k))
    q_ddr = q.view(8, nj, 16, kc, 32).permute(1, 3, 0, 2, 4).contiguous().reshape(8, n_local, k).numpy()
    ws_ddr = (
        sw.view(8, nj, 16)
        .permute(1, 0, 2)
        .unsqueeze(2)
        .expand(nj, 8, 16, 16)
        .contiguous()
        .numpy()
    )
    return np.ascontiguousarray(q_ddr), np.ascontiguousarray(ws_ddr)


def pack_fp8_row_weight_ddr(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize TP8 row-sharded ``[8, N, K_local]`` FP16 into 32B-paired FP8 DDR + FP16 scale."""
    arr = torch.from_numpy(np.ascontiguousarray(weight, dtype=np.float16))
    if arr.ndim != 3 or arr.shape[0] != 8 or arr.shape[1] % 16 != 0 or arr.shape[2] % 32 != 0:
        raise ValueError(f"FP8 row weight requires [8, N%16==0, K_local%32==0], got {tuple(arr.shape)}")
    _, n, k_local = arr.shape
    nblocks, kc = n // 16, k_local // 32
    # Quantize each (core, row) K_local slice independently.
    q, _, sw = _quantize_fp8_rows_impl(arr.reshape(8 * n, k_local))
    q_ddr = (
        q.view(8, nblocks, 16, kc, 32)
        .permute(1, 3, 0, 2, 4)
        .contiguous()
        .reshape(8, n, k_local)
        .numpy()
    )
    ws_ddr = (
        sw.view(8, nblocks, 16)
        .permute(1, 0, 2)
        .unsqueeze(2)
        .expand(nblocks, 8, 16, 16)
        .contiguous()
        .numpy()
    )
    return np.ascontiguousarray(q_ddr), np.ascontiguousarray(ws_ddr)


def verify_fp8_weight_pair(
    got_q: np.ndarray,
    got_ws: np.ndarray,
    ref_q: np.ndarray,
    ref_ws: np.ndarray,
    *,
    label: str = "weight",
) -> None:
    """Verify device-quantized FP8 weights against CPU reference.

    Enforces 100% bit-exactness on all FP8 weight bytes and all normal FP16
    scale entries; allows <= 1 ULP only on FP16 subnormal scale ties (< 0x0400).
    """
    if got_q.shape != ref_q.shape or not np.array_equal(got_q, ref_q):
        bad = int(np.count_nonzero(got_q != ref_q)) if got_q.shape == ref_q.shape else -1
        raise RuntimeError(f"{label} FP8 weight bytes differ from CPU reference ({bad} mismatches)")
    if got_ws.shape != ref_ws.shape:
        raise RuntimeError(f"{label} FP8 weight scale shape mismatch: {got_ws.shape} vs {ref_ws.shape}")
    g = np.ascontiguousarray(got_ws, dtype=np.float16).view(np.uint16).reshape(-1)
    r = np.ascontiguousarray(ref_ws, dtype=np.float16).view(np.uint16).reshape(-1)
    diff_mask = g != r
    if np.any(diff_mask):
        gd = g[diff_mask].astype(np.int32)
        rd = r[diff_mask].astype(np.int32)
        # Normal FP16 values (>= 0x0400) must match bit-for-bit; subnormals allow <= 1 ULP.
        if np.any((gd >= 0x0400) | (rd >= 0x0400) | (np.abs(gd - rd) > 1)):
            bad = int(np.count_nonzero((gd >= 0x0400) | (rd >= 0x0400) | (np.abs(gd - rd) > 1)))
            raise RuntimeError(
                f"{label} FP8 weight scales differ from CPU reference ({bad} normal/multi-ULP mismatches)"
            )
