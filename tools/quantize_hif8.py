"""Calibrate and export Calibrated Per-Tensor Static HiF8 VLA checkpoints for Ascend 950DT.

Delegates hardware HiFloat8 encoding to CANN ``torch_npu.npu_quantize`` (with silicon-exact
``xinfer.ops.reference.hifloat8`` fallback on CPU) and reuses XInfer's model weight mappings.
See Ascend CANN's official quantization toolkit (msModelSlim / cann/ops-nn) for general LLM
PTQ tooling; this lightweight exporter emits XInfer's schema-v1 ``quantization_config.json``
plus calibrated per-tensor ``weight_q``/``weight_scale``/``act_scale`` safetensors using joint
shared-scale calibration for runtime-fused projections (QKV / GDN ``qkv_z``) and upstream-protected,
closed-loop full-MLP SwiGLU ``(up_proj / s, down_proj * s)`` outlier balancing.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from dataclasses import dataclass, field
from itertools import zip_longest
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from xinfer import ops  # noqa: E402
from xinfer.engine.executor import run_stage  # noqa: E402
from xinfer.frontend.protocol import read_requests  # noqa: E402
from xinfer.loader import SafetensorsCheckpoint  # noqa: E402
from xinfer.models.layers.basic import Linear  # noqa: E402
from xinfer.models.layers.quantization.config import QUANT_CONFIG_FILE  # noqa: E402
from xinfer.models.registry import get_model_class  # noqa: E402
from xinfer.models.wall_oss_0_5.model import weight_mapping as wall05_weight_mapping  # noqa: E402
from xinfer.models.wall_oss_1_0_nano.model import weight_mapping as nano_weight_mapping  # noqa: E402
from xinfer.ops.reference import hifloat8 as hf8_ref  # noqa: E402
from xinfer.platforms import resolve_platform  # noqa: E402

try:
    import torch_npu
except ImportError:
    torch_npu = None

MIN_SCALE = 1e-12


def _quantize_tensor(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Encode ``x`` into HiFloat8 ``uint8`` via CANN ``torch_npu.npu_quantize`` on NPU or CPU LUT."""
    if x.device.type == "npu" and torch_npu is not None and callable(getattr(torch_npu, "npu_quantize", None)):
        if scale.numel() != 1:
            raise ValueError(f"hifloat8 per_tensor=True expects a scalar scale, got shape {tuple(scale.shape)}")
        s32 = scale.to(device=x.device, dtype=torch.float32).reshape(1)
        pos = s32 > 0
        x_in = x if x.dtype in (torch.float32, torch.bfloat16, torch.float16) else x.to(torch.float32)
        q = torch_npu.npu_quantize(
            x_in, torch.where(pos, s32, torch.ones_like(s32)), None, torch_npu.hifloat8, -1, True
        ).view(torch.uint8)
        q = torch.where(pos, q, torch.zeros_like(q))
        return torch.where(torch.isnan(x_in), torch.full_like(q, 0x80), q)
    return hf8_ref.quantize_values(x.to(torch.float32), scale=scale, per_tensor=True)[0]


def _sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    r, a = ref.detach().to(torch.float64), approx.detach().to(torch.float64)
    sig, err = float((r * r).sum().item()), float(((r - a) * (r - a)).sum().item())
    return 100.0 if err <= 1e-30 else 10.0 * math.log10(max(sig, 1e-30) / err)


def _output_rel_loss(y_ref: torch.Tensor, y_hat: torch.Tensor) -> float:
    """Balanced global + per-token relative output MSE (prevents 1 sink token from starving bulk tokens)."""
    dy2 = (y_ref - y_hat).square().sum(dim=-1)
    row_e = y_ref.square().sum(dim=-1).clamp_min(1e-12)
    glob = float(dy2.sum().item()) / max(float(row_e.sum().item()), 1e-12)
    return 0.5 * glob + 0.5 * float((dy2 / row_e).mean().item())


@dataclass
class LayerStats:
    """Streaming activation amax, per-channel amax, and bounded peak+stratified sample reservoir."""

    max_tokens: int = 2048
    act_amax: float = 0.0
    act_chan_amax: torch.Tensor | None = None
    samples: list[torch.Tensor] = field(default_factory=list)
    sampled_tokens: int = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        flat = x.detach().reshape(-1, x.shape[-1])
        if flat.numel() == 0:
            return
        flat32 = flat.to(torch.float32)
        ch = flat32.abs().amax(dim=0).cpu()
        self.act_chan_amax = ch if self.act_chan_amax is None else torch.maximum(self.act_chan_amax, ch)
        self.act_amax = max(self.act_amax, float(ch.amax().item()))
        rem = self.max_tokens - self.sampled_tokens
        if rem <= 0:
            return
        m = int(flat32.shape[0])
        take = min(m, min(rem, 128))
        if m <= take:
            picked = flat.cpu()
        else:
            n_top = min(max(1, take // 8), m)
            top_idx = torch.topk(flat32.abs().amax(dim=-1), n_top).indices
            lin_idx = torch.linspace(0, m - 1, take - n_top, device=flat.device).long()
            picked = flat.index_select(0, torch.unique(torch.cat((top_idx, lin_idx)))[:take]).cpu()
        self.samples.append(picked)
        self.sampled_tokens += int(picked.shape[0])

    def stacked(self) -> torch.Tensor | None:
        return torch.cat(self.samples, dim=0) if self.samples else None


@torch.no_grad()
def _solve_output_mse_act_scale(
    samples: torch.Tensor,
    w32: torch.Tensor,
    w_deq: torch.Tensor,
    act_amax: float,
    *,
    y_ref: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    steps: int = 24,
) -> torch.Tensor:
    """Select static per-tensor ``act_scale`` minimizing balanced output MSE inside HiFloat8's tapered headroom."""
    s_min = max(act_amax / 128.0, MIN_SCALE)
    s_amax16 = max(act_amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE)
    s_max = max(act_amax / 8.0, s_amax16)
    flat_abs = samples.abs().reshape(-1)
    if flat_abs.numel() > 1_000_000:
        flat_abs = flat_abs[:: max(1, flat_abs.numel() // 1_000_000)]
    q99 = float(torch.quantile(flat_abs, 0.99).item()) if flat_abs.numel() > 0 else 0.0
    s_lo = max(s_min, min(s_amax16, (q99 / hf8_ref.HIFLOAT8_DYN_MAX) * 0.25 if q99 > 0.0 else s_min))
    cands = (
        [s_amax16]
        if s_max <= s_lo * 1.01
        else sorted(set(torch.exp(torch.linspace(math.log(s_lo), math.log(s_max), steps)).tolist() + [s_amax16]))
    )
    target_y = (samples @ w32.t()) if y_ref is None else y_ref
    if y_ref is None and bias is not None:
        target_y = target_y + bias
    w_deq_t = w_deq.t()
    best_err, best_s = None, s_amax16
    for sv in cands:
        st = torch.tensor([sv], dtype=torch.float32, device=samples.device)
        a_deq = hf8_ref.dequantize(_quantize_tensor(samples, st), st)
        y_hat = a_deq @ w_deq_t
        if bias is not None:
            y_hat = y_hat + bias
        err = _output_rel_loss(target_y, y_hat)
        if best_err is None or err < best_err:
            best_err, best_s = err, sv
    return torch.tensor([best_s], dtype=torch.float32, device=samples.device)


@torch.no_grad()
def solve_layer(
    w: torch.Tensor,
    samples: torch.Tensor | None,
    act_amax: float,
    *,
    y_ref: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Solve calibrated per-tensor static HiF8 ``(weight_q, weight_scale, act_scale)`` for one linear layer."""
    w32 = w.detach().to(torch.float32)
    bias32 = None if bias is None else bias.detach().to(device=w32.device, dtype=torch.float32)
    w_q, w_scale = hf8_ref.quantize_weight(w32, mode="mse")
    w_deq = hf8_ref.dequantize(w_q, w_scale)
    a_val = max(act_amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE) if act_amax > 0 else 1.0
    a_scale = torch.tensor([a_val], dtype=torch.float32, device=w32.device)
    a_deq = None
    if samples is not None and samples.numel() > 0 and act_amax > 0.0:
        x32 = samples.to(device=w32.device, dtype=torch.float32)
        a_scale = _solve_output_mse_act_scale(x32, w32, w_deq, act_amax, y_ref=y_ref, bias=bias32)
        a_deq = hf8_ref.dequantize(_quantize_tensor(x32, a_scale), a_scale)
    return {
        "weight_q": w_q,
        "weight_scale": w_scale,
        "act_scale": a_scale,
        "w_deq": w_deq,
        "a_deq": a_deq,
        "weight_sqnr_db": _sqnr_db(w32, w_deq),
    }


@torch.no_grad()
def solve_fused_group(
    weights: list[torch.Tensor], samples: torch.Tensor | None, act_amax: float
) -> list[dict[str, Any]]:
    """Calibrate one shared ``weight_scale`` and ``act_scale`` across projections fused into one runtime GEMM."""
    if not weights:
        raise ValueError("solve_fused_group requires at least one weight tensor")
    w_list = [w.detach().to(torch.float32) for w in weights]
    if any(w.ndim != 2 for w in w_list) or len({int(w.shape[1]) for w in w_list}) != 1:
        shapes = [tuple(w.shape) for w in w_list]
        raise ValueError(f"solve_fused_group expects 2D weights with matching in_features, got {shapes}")
    sizes = [int(w.shape[0]) for w in w_list]
    w_cat = torch.cat(w_list, dim=0)
    w_cat_q, w_scale = hf8_ref.quantize_weight(w_cat, mode="mse")
    w_cat_deq = hf8_ref.dequantize(w_cat_q, w_scale)
    a_val = max(act_amax / hf8_ref.HIFLOAT8_DYN_MAX, MIN_SCALE) if act_amax > 0 else 1.0
    a_scale = torch.tensor([a_val], dtype=torch.float32, device=w_cat.device)
    a_deq = None
    if samples is not None and samples.numel() > 0 and act_amax > 0.0:
        x32 = samples.to(device=w_cat.device, dtype=torch.float32)
        a_scale = _solve_output_mse_act_scale(x32, w_cat, w_cat_deq, act_amax)
        a_deq = hf8_ref.dequantize(_quantize_tensor(x32, a_scale), a_scale)
    return [
        {
            "weight_q": q_s.contiguous(),
            "weight_scale": w_scale.clone(),
            "act_scale": a_scale.clone(),
            "w_deq": d_s,
            "a_deq": a_deq,
            "weight_sqnr_db": _sqnr_db(w_s, d_s),
        }
        for w_s, q_s, d_s in zip(w_list, w_cat_q.split(sizes, dim=0), w_cat_deq.split(sizes, dim=0))
    ]


@torch.no_grad()
def compute_swiglu_balance_scales(
    down_w: torch.Tensor,
    act_chan_amax: torch.Tensor,
    *,
    up_w: torch.Tensor | None = None,
    gate_w_scale: float | None = None,
    crest_threshold: float = 16.0,
    max_w_growth: float = 1.25,
    damping: float = 0.75,
) -> torch.Tensor | None:
    """Compute upstream- and downstream-bounded channel scales ``s >= 1`` for SwiGLU ``(up / s, down * s)``."""
    ch = act_chan_amax.detach().to(device=down_w.device, dtype=torch.float32)
    nz = ch[ch > 0.0]
    if nz.numel() < 16:
        return None
    a_max, a_med = float(ch.amax().item()), float(nz.median().item())
    if a_max / max(a_med, MIN_SCALE) <= crest_threshold:
        return None
    a_target = max(float(torch.quantile(nz, 0.95).item()) * 1.5, a_med * 4.0, MIN_SCALE)
    w_abs = down_w.detach().to(torch.float32).abs()
    w_peak = max(float(w_abs.amax().item()), MIN_SCALE)
    s_cap = ((max_w_growth * w_peak) / w_abs.amax(dim=0).clamp_min(MIN_SCALE)).clamp(1.0, 32.0)
    if up_w is not None and gate_w_scale is not None and gate_w_scale > 0.0:
        up_rms = up_w.detach().to(device=down_w.device, dtype=torch.float32).square().mean(dim=1).sqrt()
        s_up_cap = (up_rms / max(0.25 * gate_w_scale, MIN_SCALE)).clamp(1.0, 32.0)
        s_cap = torch.minimum(s_cap, s_up_cap)
    s = torch.where(ch > 0.0, torch.minimum((ch / a_target).clamp_min(1.0).pow(damping), s_cap), torch.ones_like(ch))
    return s if float(s.max().item()) > 1.05 else None


@torch.no_grad()
def _quantized_swiglu_hidden(
    x_mlp: torch.Tensor,
    gu_q: dict[str, Any],
    gu_bias: torch.Tensor | None,
    inter: int,
) -> torch.Tensor:
    """Simulate quantized ``gate_up`` GEMM (BF16 output) followed by FP32 ``SiLU(gate) * up``."""
    x_deq = (
        gu_q["a_deq"]
        if gu_q["a_deq"] is not None
        else hf8_ref.dequantize(_quantize_tensor(x_mlp, gu_q["act_scale"]), gu_q["act_scale"])
    )
    gu_hat = x_deq @ gu_q["w_deq"].t()
    if gu_bias is not None:
        gu_hat = gu_hat + gu_bias
    gu_bf = gu_hat.to(torch.bfloat16).to(torch.float32)
    return torch.nn.functional.silu(gu_bf[:, :inter]) * gu_bf[:, inter:]


def _strip_solved(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k not in ("a_deq", "w_deq")}


@torch.no_grad()
def apply_swiglu_balancing(
    modules: dict[str, torch.nn.Module],
    stats: dict[str, LayerStats],
    *,
    crest_threshold: float = 16.0,
    solved_out: dict[str, dict[str, Any]] | None = None,
) -> dict[str, tuple[torch.Tensor, str, torch.Tensor]]:
    """Optimize upstream-protected ``(up_proj / s, down_proj * s)`` SwiGLU balancing on closed-loop full-MLP MSE."""
    overrides: dict[str, tuple[torch.Tensor, str, torch.Tensor]] = {}
    for dn_name, dn_mod in modules.items():
        if not dn_name.endswith(".mlp.down"):
            continue
        gu_name = f"{dn_name[:-5]}.gate_up"
        gu_mod, st = modules.get(gu_name), stats.get(dn_name)
        if gu_mod is None or st is None or st.act_chan_amax is None:
            continue
        inter = dn_mod.weight.shape[1]
        if gu_mod.weight.shape[0] != 2 * inter:
            continue
        w_orig, raw_s = dn_mod.weight.data.detach().to(torch.float32), st.stacked()
        if raw_s is None or raw_s.numel() == 0 or st.act_amax <= 0.0:
            continue

        gu_st = stats.get(gu_name)
        gu_raw = gu_st.stacked() if gu_st is not None else None
        if gu_raw is None or gu_raw.numel() == 0 or gu_st is None or gu_st.act_amax <= 0.0:
            continue

        dev = w_orig.device
        ch = st.act_chan_amax.detach().to(device=dev, dtype=torch.float32)
        nz = ch[ch > 0.0]
        if nz.numel() < 16 or float(ch.amax().item()) / max(float(nz.median().item()), MIN_SCALE) <= crest_threshold:
            continue

        x_mlp = gu_raw.to(device=dev, dtype=torch.float32)
        gu_w0 = gu_mod.weight.data.detach().to(device=dev, dtype=torch.float32)
        gu_b0 = (
            gu_mod.bias.data.detach().to(device=dev, dtype=torch.float32)
            if getattr(gu_mod, "bias", None) is not None
            else None
        )
        dn_b0 = (
            dn_mod.bias.data.detach().to(device=dev, dtype=torch.float32)
            if getattr(dn_mod, "bias", None) is not None
            else None
        )
        gu_ref = x_mlp @ gu_w0.t()
        if gu_b0 is not None:
            gu_ref = gu_ref + gu_b0
        gu_ref_bf = gu_ref.to(torch.bfloat16).to(torch.float32)
        h_ref = (
            torch.nn.functional.silu(gu_ref_bf[:, :inter]) * gu_ref_bf[:, inter:]
        ).to(torch.bfloat16).to(torch.float32)
        y_mlp_ref = h_ref @ w_orig.t()
        if dn_b0 is not None:
            y_mlp_ref = y_mlp_ref + dn_b0

        base_gu_q = solve_layer(gu_mod.weight.data, x_mlp, gu_st.act_amax, bias=gu_b0)
        h_hat_base = _quantized_swiglu_hidden(x_mlp, base_gu_q, gu_b0, inter)
        base_eff_amax = max(st.act_amax, float(h_hat_base.abs().amax().item()))
        base_dn_q = solve_layer(dn_mod.weight.data, h_hat_base, base_eff_amax, y_ref=y_mlp_ref, bias=dn_b0)
        base_mlp_out = base_dn_q["a_deq"] @ base_dn_q["w_deq"].t()
        if dn_b0 is not None:
            base_mlp_out = base_mlp_out + dn_b0
        best_mlp_loss = _output_rel_loss(y_mlp_ref, base_mlp_out) * 0.99

        best_s = None
        best_gu_w: torch.Tensor | None = None
        best_dn_w: torch.Tensor | None = None
        best_gu_q: dict[str, Any] = base_gu_q
        best_dn_q: dict[str, Any] = base_dn_q
        best_h_hat: torch.Tensor = h_hat_base

        gate_w_scale = float(hf8_ref.quantize_weight(gu_w0[:inter], mode="mse")[1].item())
        tried: list[torch.Tensor] = []
        for damping, mwg in ((0.50, 1.10), (0.50, 1.50), (0.75, 1.10), (0.75, 1.50), (0.75, 2.20)):
            s_cand = compute_swiglu_balance_scales(
                dn_mod.weight.data,
                st.act_chan_amax,
                up_w=gu_w0[inter:],
                gate_w_scale=gate_w_scale,
                crest_threshold=crest_threshold,
                max_w_growth=mwg,
                damping=damping,
            )
            if s_cand is None or any(torch.allclose(s_cand, prev, rtol=1e-3, atol=1e-3) for prev in tried):
                continue
            tried.append(s_cand)

            gu_w_cand = gu_w0.clone()
            gu_w_cand[inter:] = gu_w_cand[inter:] / s_cand[:, None]
            gu_w_typed = gu_w_cand.to(gu_mod.weight.dtype)
            dn_w_typed = (w_orig * s_cand[None, :]).to(dn_mod.weight.dtype)
            gu_b_cand = None
            if gu_b0 is not None:
                gu_b_cand = gu_b0.clone()
                gu_b_cand[inter:] = gu_b_cand[inter:] / s_cand

            cand_gu_q = solve_layer(gu_w_typed, x_mlp, gu_st.act_amax, bias=gu_b_cand)
            if cand_gu_q["weight_sqnr_db"] < 30.8:
                continue
            h_hat_cand = _quantized_swiglu_hidden(x_mlp, cand_gu_q, gu_b_cand, inter)
            cand_eff_amax = max(float((ch / s_cand).amax().item()), float(h_hat_cand.abs().amax().item()))
            cand_dn_q = solve_layer(dn_w_typed, h_hat_cand, cand_eff_amax, y_ref=y_mlp_ref, bias=dn_b0)
            if cand_dn_q["weight_sqnr_db"] < 30.8:
                continue
            cand_mlp_out = cand_dn_q["a_deq"] @ cand_dn_q["w_deq"].t()
            if dn_b0 is not None:
                cand_mlp_out = cand_mlp_out + dn_b0
            cand_mlp_loss = _output_rel_loss(y_mlp_ref, cand_mlp_out)
            if cand_mlp_loss < best_mlp_loss:
                best_mlp_loss = cand_mlp_loss
                best_s = s_cand
                best_gu_w, best_dn_w = gu_w_typed, dn_w_typed
                best_gu_q, best_dn_q, best_h_hat = cand_gu_q, cand_dn_q, h_hat_cand

        if best_s is None or best_gu_w is None or best_dn_w is None:
            continue

        s_cpu = best_s.cpu()
        h_ch_cpu = best_h_hat.detach().abs().amax(dim=0).cpu()
        st.act_chan_amax = torch.maximum(st.act_chan_amax / s_cpu, h_ch_cpu)
        st.act_amax = float(st.act_chan_amax.amax().item())
        st.samples = [best_h_hat.detach().cpu()]
        st.sampled_tokens = int(best_h_hat.shape[0])
        overrides[gu_name] = (best_gu_w, "gate_up", best_s)
        overrides[dn_name] = (best_dn_w, "down", best_s)
        if solved_out is not None:
            solved_out[gu_name] = _strip_solved(best_gu_q)
            solved_out[dn_name] = _strip_solved(best_dn_q)
    return overrides


def _load_requests(paths: list[Path], max_requests: int) -> list[dict[str, Any]]:
    msgpacks: list[Path] = []
    for p in paths:
        if p.is_file():
            msgpacks.append(p)
        elif p.is_dir():
            flow, rtc = sorted((p / "flow").glob("*.msgpack")), sorted((p / "rtc").glob("*.msgpack"))
            if flow and rtc:
                msgpacks.extend(m for pair in zip_longest(flow, rtc) for m in pair if m is not None)
            else:
                msgpacks.extend(sorted(p.rglob("*.msgpack")))
        else:
            raise FileNotFoundError(f"calibration path not found: {p}")
    reqs: list[dict[str, Any]] = []
    for mp in msgpacks:
        for req in read_requests(mp):
            reqs.append(req)
            if len(reqs) >= max_requests:
                return reqs
    if not reqs:
        raise ValueError(f"no calibration requests found in {paths!r}")
    return reqs


def _collect_targets(model, model_name: str) -> tuple[dict[str, Linear], dict[str, str]]:
    raw_map = wall05_weight_mapping(model) if model_name == "wall-oss-0.5" else nano_weight_mapping(model)
    modules, ckpt_keys = {}, {}
    for name, mod in model.named_modules():
        if not isinstance(mod, Linear):
            continue
        if name == "vision.patch_embed" or name.startswith(("action_head.", "flow_head.")):
            continue
        if name.endswith((".dense", ".in_a", ".in_b")):
            continue
        src = raw_map.get(f"{name}.weight")
        if src is not None and len(src.keys) == 1:
            modules[name], ckpt_keys[name] = mod, src.keys[0]
    return modules, ckpt_keys


def _collect_fused_groups(model, model_name: str, ckpt_keys: dict[str, str]) -> list[tuple[str, ...]]:
    """Return sibling ``module_name`` tuples fused into a single HiF8 GEMM in ``numerics='optimized'``."""
    if model_name != "wall-oss-1.0-nano":
        return []
    from xinfer.models.wallx.optimized import vision_prompt_weight_mapping

    key_to_mod = {k: name for name, k in ckpt_keys.items()}
    m = model.config.model
    prompt_layers = max((i + 1 for i, t in enumerate(m.layer_types) if t == "full_attention"), default=0)
    fused_sources = [
        src.keys
        for src in vision_prompt_weight_mapping(
            m.vision.depth, m.layer_types, prompt_layers, split_gdn_qkv_z=True
        ).values()
        if len(src.keys) > 1
    ]
    for i, kind in enumerate(m.layer_types):
        if kind == "full_attention":
            attn = f"model.language_model.layers.{i}.self_attn"
            fused_sources.append((
                f"{attn}.q_proj_action.weight",
                f"{attn}.k_proj_action.weight",
                f"{attn}.v_proj_action.weight",
            ))
    groups: list[tuple[str, ...]] = []
    seen: set[str] = set()
    for keys in fused_sources:
        if all(k in key_to_mod and key_to_mod[k] not in seen for k in keys):
            mod_names = tuple(key_to_mod[k] for k in keys)
            groups.append(mod_names)
            seen.update(mod_names)
    return groups


def _validate_output_dir(checkpoint: Path, output_dir: Path) -> None:
    if output_dir.resolve() == checkpoint.resolve():
        raise ValueError(f"output directory must differ from source checkpoint: {output_dir}")
    if output_dir.exists():
        if not output_dir.is_dir():
            raise ValueError(f"output path exists and is not a directory: {output_dir}")
        conflicts: list[str] = []
        if (output_dir / "model.safetensors.index.json").exists():
            conflicts.append("model.safetensors.index.json")
        if (output_dir / QUANT_CONFIG_FILE).exists():
            conflicts.append(QUANT_CONFIG_FILE)
        conflicts.extend(sorted(p.name for p in output_dir.glob("*.safetensors")))
        if conflicts:
            raise FileExistsError(
                f"output directory {output_dir} contains conflicting checkpoint files: {', '.join(conflicts)}; "
                "export to a clean directory"
            )


def calibrate_and_export(
    *, model_name: str, checkpoint: Path, output_dir: Path, requests: list[dict[str, Any]],
    device_str: str, quantize_attention: bool, max_tokens: int = 2048,
) -> dict[str, Any]:
    """Run reference activation calibration, joint fused-group scaling, closed-loop SwiGLU balancing, and export."""
    _validate_output_dir(checkpoint, output_dir)
    plat = resolve_platform(device_str)
    device = torch.device(plat.device)
    table = ops.registry.build_table(plat, reference_only=True)
    with ops.use_ops(table):
        model = get_model_class(model_name).from_checkpoint(
            checkpoint, device=plat.device, ops=table, numerics="reference", processing={"noise_seed": 20261116}
        )
    input_proc = model.input_processor()
    modules, ckpt_keys = _collect_targets(model, model_name)
    stats = {name: LayerStats(max_tokens=max_tokens) for name in modules}
    patched: list[tuple[Any, Any]] = []
    for name, mod in modules.items():
        orig_apply = mod.quant.apply

        def _wrapped(layer, x, _orig=orig_apply, _st=stats[name]):
            _st.update(x)
            return _orig(layer, x)

        mod.quant.apply = _wrapped
        patched.append((mod.quant, orig_apply))
    try:
        # run_stage runs each stage callable under torch.inference_mode(), which is compatible with the
        # LayerStats hooks: stats are detached/copied to CPU there and consumed via cat / no_grad math below.
        with torch.no_grad():
            for req in requests:
                cur_in = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in input_proc(req).tensors.items()}
                for stage in ("vision", "prefill", "action"):
                    stage_out = run_stage(model, stage, cur_in, plat.device)
                    cur_in = {**cur_in, **stage_out}
    finally:
        for qm, orig in patched:
            qm.apply = orig
        if hasattr(input_proc, "close"):
            input_proc.close()

    pre_solved: dict[str, dict[str, Any]] = {}
    overrides = apply_swiglu_balancing(modules, stats, solved_out=pre_solved)
    solved, bias_rescales = {}, {}
    grouped_mods: set[str] = set()
    for mod_group in _collect_fused_groups(model, model_name, ckpt_keys):
        ws = [overrides[n][0] if n in overrides else modules[n].weight.data for n in mod_group]
        act_amax = max(stats[n].act_amax for n in mod_group)
        for n, entry in zip(mod_group, solve_fused_group(ws, stats[mod_group[0]].stacked(), act_amax)):
            solved[ckpt_keys[n]] = _strip_solved(entry)
            grouped_mods.add(n)
    for name, mod in modules.items():
        key = ckpt_keys[name]
        if name not in grouped_mods:
            if name in pre_solved:
                solved[key] = pre_solved[name]
            else:
                w_t = overrides[name][0] if name in overrides else mod.weight.data
                raw_bias = getattr(mod, "bias", None)
                eff_bias = (
                    raw_bias.data.detach().to(device=w_t.device, dtype=torch.float32)
                    if raw_bias is not None
                    else None
                )
                if eff_bias is not None and name in overrides and overrides[name][1] == "gate_up":
                    s_vec = overrides[name][2].to(device=w_t.device, dtype=torch.float32)
                    half = eff_bias.shape[0] // 2
                    eff_bias = eff_bias.clone()
                    eff_bias[half:] = eff_bias[half:] / s_vec[:half]
                solved[key] = _strip_solved(
                    solve_layer(w_t, stats[name].stacked(), stats[name].act_amax, bias=eff_bias)
                )
        if name in overrides and overrides[name][1] == "gate_up" and key.endswith(".weight"):
            bias_rescales[f"{key[:-7]}.bias"] = overrides[name][2].cpu()

    output_dir.mkdir(parents=True, exist_ok=True)
    for item in checkpoint.iterdir():
        if item.name.endswith(".safetensors") or item.name in ("model.safetensors.index.json", QUANT_CONFIG_FILE):
            continue
        dst = output_dir / item.name
        if item.is_file():
            shutil.copy2(item, dst)
        elif item.is_dir() and item.name in ("assets", "training_contract"):
            shutil.copytree(item, dst, dirs_exist_ok=True)

    groups = (
        {"vision.blocks": "hif8", "vision.merger": "hif8", "prefill": "hif8", "action": "hif8"}
        if model_name == "wall-oss-0.5"
        else {"vision": "hif8", "prefill": "hif8", "action": "hif8"}
    )
    q_cfg = {
        "schema_version": 1,
        "quant_method": "hif8",
        "strategy": "calibrated_per_tensor_static",
        "quantize_attention": bool(quantize_attention),
        "groups": groups,
        "quantized_keys": sorted(solved),
    }
    (output_dir / QUANT_CONFIG_FILE).write_text(json.dumps(q_cfg, indent=2) + "\n", encoding="utf-8")

    src_ckpt = SafetensorsCheckpoint(checkpoint)
    tensors_out: dict[str, torch.Tensor] = {}
    try:
        for key in src_ckpt.keys():
            if key in solved:
                e = solved[key]
                tensors_out[f"{key}.weight_q"] = e["weight_q"].detach().cpu().contiguous()
                tensors_out[f"{key}.weight_scale"] = e["weight_scale"].detach().cpu().contiguous()
                tensors_out[f"{key}.act_scale"] = e["act_scale"].detach().cpu().contiguous()
            elif key in bias_rescales:
                raw_b, s_cpu = src_ckpt.get(key), bias_rescales[key]
                half = raw_b.shape[0] // 2
                b32 = raw_b.to(torch.float32).clone()
                b32[half:] = b32[half:] / s_cpu[:half].to(torch.float32)
                tensors_out[key] = b32.to(raw_b.dtype).contiguous()
            else:
                tensors_out[key] = src_ckpt.get(key)
    finally:
        src_ckpt._handles.clear()
    save_file(tensors_out, str(output_dir / "model.safetensors"))
    reopened = SafetensorsCheckpoint(output_dir)
    try:
        if reopened._files is not None:
            raise RuntimeError(f"exported checkpoint {output_dir} unexpectedly resolved as sharded")
        if set(reopened.keys()) != set(tensors_out):
            raise RuntimeError(f"exported checkpoint {output_dir} keys do not match written tensors")
        for k in q_cfg["quantized_keys"]:
            for suffix in ("weight_q", "weight_scale", "act_scale"):
                if f"{k}.{suffix}" not in reopened:
                    raise RuntimeError(f"exported checkpoint {output_dir} missing expected tensor {k}.{suffix}")
    finally:
        reopened._handles.clear()
    return {"model": model_name, "num_quantized_layers": len(solved), "num_swiglu_rescaled": len(overrides) // 2,
            "quantization_config": q_cfg}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export a Calibrated Per-Tensor Static HiF8 VLA checkpoint.")
    parser.add_argument("--model", required=True, choices=["wall-oss-0.5", "wall-oss-1.0-nano"])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requests", nargs="+", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--quantize-attention", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)
    q_attn = (args.model == "wall-oss-1.0-nano") if args.quantize_attention is None else bool(args.quantize_attention)
    summary = calibrate_and_export(
        model_name=args.model, checkpoint=args.checkpoint, output_dir=args.output,
        requests=_load_requests(args.requests, args.num_samples), device_str=args.device, quantize_attention=q_attn,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
