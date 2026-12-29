"""Unit tests for the minimal Calibrated Per-Tensor Static HiFP8 checkpoint exporter."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "quantize_hifp8.py"
_SPEC = importlib.util.spec_from_file_location("quantize_hifp8", _TOOL)
quantize_hifp8 = importlib.util.module_from_spec(_SPEC)
sys.modules["quantize_hifp8"] = quantize_hifp8
_SPEC.loader.exec_module(quantize_hifp8)

LayerStats = quantize_hifp8.LayerStats
apply_swiglu_balancing = quantize_hifp8.apply_swiglu_balancing
solve_fused_group = quantize_hifp8.solve_fused_group
solve_layer = quantize_hifp8.solve_layer


def test_swiglu_algebraic_balancing_preserves_exact_output_and_reduces_crest():
    torch.manual_seed(0)
    inter, hidden = 64, 32
    gate_up = torch.nn.Linear(hidden, 2 * inter, bias=False)
    down = torch.nn.Linear(inter, hidden, bias=False)
    gate_up.weight.data = torch.randn(2 * inter, hidden, dtype=torch.bfloat16) * 0.1
    down.weight.data = torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.1

    # Inject a realistic outlier channel into up_proj so down_proj input has a >30x crest.
    gate_up.weight.data[inter + 3] *= 40.0
    x_in = torch.randn(128, hidden, dtype=torch.bfloat16)
    gu_out = x_in @ gate_up.weight.data.t()
    act_in = torch.nn.functional.silu(gu_out[:, :inter].float()) * gu_out[:, inter:].float()
    y_before = act_in @ down.weight.data.float().t()

    st = LayerStats(max_tokens=256)
    st.update(act_in.to(torch.bfloat16))
    crest_before = float(st.act_chan_amax.amax() / st.act_chan_amax.median())
    assert crest_before > 16.0

    modules = {"layer.mlp.gate_up": gate_up, "layer.mlp.down": down}
    overrides = apply_swiglu_balancing(modules, {"layer.mlp.down": st}, crest_threshold=16.0)
    assert "layer.mlp.gate_up" in overrides and "layer.mlp.down" in overrides

    gu_bal, role_gu, s = overrides["layer.mlp.gate_up"]
    dn_bal, role_dn, _ = overrides["layer.mlp.down"]
    assert role_gu == "gate_up" and role_dn == "down" and float(s.max()) > 1.05

    gu_out_after = x_in @ gu_bal.t()
    act_after = torch.nn.functional.silu(gu_out_after[:, :inter].float()) * gu_out_after[:, inter:].float()
    y_after = act_after @ dn_bal.float().t()
    rel_diff = float((y_before - y_after).norm() / y_before.norm())
    assert rel_diff < 0.02

    crest_after = float(st.act_chan_amax.amax() / st.act_chan_amax.median())
    assert crest_after < crest_before

    solved = solve_layer(dn_bal, st.stacked(), st.act_amax)
    assert solved["weight_q"].dtype == torch.uint8
    assert solved["weight_scale"].shape == (1,) and solved["act_scale"].shape == (1,)
    assert solved["weight_sqnr_db"] >= 30.8


def test_solve_fused_group_shares_scale_and_matches_single_pass_qkv_layout():
    from xinfer.models.wallx.optimized import q_k_v_gate
    from xinfer.ops.reference import hifloat8 as hf8_ref

    torch.manual_seed(17)
    heads, kv_heads, head_dim, hidden = 4, 2, 4, 32
    w_qg = torch.randn(2 * heads * head_dim, hidden, dtype=torch.bfloat16) * 0.22
    w_k = torch.randn(kv_heads * head_dim, hidden, dtype=torch.bfloat16) * 1.15
    w_v = torch.randn(kv_heads * head_dim, hidden, dtype=torch.bfloat16) * 0.09
    x = torch.randn(64, hidden, dtype=torch.bfloat16)
    st = LayerStats(max_tokens=128)
    st.update(x)

    entries = solve_fused_group([w_qg, w_k, w_v], st.stacked(), st.act_amax)
    assert len(entries) == 3
    assert torch.equal(entries[0]["weight_scale"], entries[1]["weight_scale"])
    assert torch.equal(entries[0]["weight_scale"], entries[2]["weight_scale"])
    assert torch.equal(entries[0]["act_scale"], entries[1]["act_scale"])
    assert torch.equal(entries[0]["act_scale"], entries[2]["act_scale"])

    # Direct uint8 permutation equals single-pass quantization of the combined layout at the shared scale.
    reordered_u8 = q_k_v_gate(entries[0]["weight_q"], entries[1]["weight_q"], entries[2]["weight_q"], heads)
    combined_fp32 = q_k_v_gate(w_qg.float(), w_k.float(), w_v.float(), heads)
    direct_u8, _ = hf8_ref.quantize_values(combined_fp32, scale=entries[0]["weight_scale"], per_tensor=True)
    assert torch.equal(reordered_u8, direct_u8)
