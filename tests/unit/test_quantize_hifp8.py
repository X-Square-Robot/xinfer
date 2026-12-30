"""Unit tests for the minimal Calibrated Per-Tensor Static HiFP8 checkpoint exporter."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_TOOL = Path(__file__).resolve().parents[2] / "tools" / "quantize_hifp8.py"
_SPEC = importlib.util.spec_from_file_location("quantize_hifp8", _TOOL)
quantize_hifp8 = importlib.util.module_from_spec(_SPEC)
sys.modules["quantize_hifp8"] = quantize_hifp8
_SPEC.loader.exec_module(quantize_hifp8)

LayerStats = quantize_hifp8.LayerStats
apply_swiglu_balancing = quantize_hifp8.apply_swiglu_balancing
compute_swiglu_balance_scales = quantize_hifp8.compute_swiglu_balance_scales
solve_fused_group = quantize_hifp8.solve_fused_group
solve_layer = quantize_hifp8.solve_layer


def test_swiglu_algebraic_balancing_preserves_exact_output_and_reduces_crest():
    torch.manual_seed(0)
    inter, hidden = 64, 32
    gate_up = torch.nn.Linear(hidden, 2 * inter, bias=False)
    down = torch.nn.Linear(inter, hidden, bias=False)
    gate_up.weight.data = torch.randn(2 * inter, hidden, dtype=torch.bfloat16) * 0.1
    down.weight.data = torch.randn(hidden, inter, dtype=torch.bfloat16) * 0.1

    # Inject a realistic outlier channel into up_proj (with inverse down_proj scale) for a >30x crest.
    gate_up.weight.data[inter + 3] *= 40.0
    down.weight.data[:, 3] /= 4.0
    x_in = torch.randn(128, hidden, dtype=torch.bfloat16)
    gu_out = x_in @ gate_up.weight.data.t()
    act_in = torch.nn.functional.silu(gu_out[:, :inter].float()) * gu_out[:, inter:].float()
    y_before = act_in @ down.weight.data.float().t()

    st_gu = LayerStats(max_tokens=256)
    st_gu.update(x_in)
    st = LayerStats(max_tokens=256)
    st.update(act_in.to(torch.bfloat16))
    crest_before = float(st.act_chan_amax.amax() / st.act_chan_amax.median())
    assert crest_before > 16.0

    modules = {"layer.mlp.gate_up": gate_up, "layer.mlp.down": down}
    overrides = apply_swiglu_balancing(
        modules, {"layer.mlp.gate_up": st_gu, "layer.mlp.down": st}, crest_threshold=16.0
    )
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


def test_swiglu_balancing_rejects_gate_outlier_when_full_quantized_mlp_worsens():
    """When a 40x outlier sits on gate_proj (row 3) rather than up_proj, shrinking up_proj under gate_up's
    shared per-tensor weight_scale degrades full quantized MLP loss and must be rejected without mutating stats.
    """
    inter, hidden = 64, 32
    g_idx = torch.arange((2 * inter) * hidden, dtype=torch.float32).reshape(2 * inter, hidden)
    d_idx = torch.arange(hidden * inter, dtype=torch.float32).reshape(hidden, inter)
    x_idx = torch.arange(128 * hidden, dtype=torch.float32).reshape(128, hidden)

    gate_up = torch.nn.Linear(hidden, 2 * inter, bias=False)
    down = torch.nn.Linear(inter, hidden, bias=False)
    gate_up.weight.data = (((g_idx * 17 + 5) % 31 - 15) / 150.0).to(torch.bfloat16)
    down.weight.data = (((d_idx * 13 + 7) % 29 - 14) / 140.0).to(torch.bfloat16)
    gate_up.weight.data[3] *= 40.0
    down.weight.data[:, 0] *= 5.0

    x_in = (((x_idx * 19 + 3) % 23 - 11) / 11.0).to(torch.bfloat16)
    x_in[:32] = gate_up.weight.data[3].sign().to(torch.bfloat16)
    gu_out = x_in @ gate_up.weight.data.t()
    act_in = torch.nn.functional.silu(gu_out[:, :inter].float()) * gu_out[:, inter:].float()

    st_gu = LayerStats(max_tokens=256)
    st_gu.update(x_in)
    st_dn = LayerStats(max_tokens=256)
    st_dn.update(act_in.to(torch.bfloat16))
    assert float(st_dn.act_chan_amax.amax() / st_dn.act_chan_amax.median()) > 16.0
    amax_before = st_dn.act_amax
    samples_before = st_dn.stacked().clone()

    # Missing gate_up stats skips safely without mutating down stats.
    assert apply_swiglu_balancing(
        {"layer.mlp.gate_up": gate_up, "layer.mlp.down": down}, {"layer.mlp.down": st_dn}, crest_threshold=16.0
    ) == {}

    # With gate_up stats present, the full quantized MLP loss check catches the degradation and rejects the balance.
    overrides = apply_swiglu_balancing(
        {"layer.mlp.gate_up": gate_up, "layer.mlp.down": down},
        {"layer.mlp.gate_up": st_gu, "layer.mlp.down": st_dn},
        crest_threshold=16.0,
    )
    assert overrides == {}
    assert st_dn.act_amax == amax_before
    assert torch.equal(st_dn.stacked(), samples_before)


def test_swiglu_upstream_mantissa_cap_protects_weak_up_proj_rows():
    """Channels whose up_proj row RMS is near gate_up's 3-bit mantissa floor are capped while strong rows balance."""
    inter, hidden = 64, 32
    down_w = torch.full((hidden, inter), 0.05, dtype=torch.bfloat16)
    down_w[:, [2, 5]] = 0.01
    ch_amax = torch.ones(inter, dtype=torch.float32)
    ch_amax[2] = 60.0
    ch_amax[5] = 60.0

    gate_w_scale = 0.40  # 3-bit mantissa floor protector = 0.25 * 0.40 = 0.10
    up_w = torch.full((inter, hidden), 0.30, dtype=torch.bfloat16)
    up_w[2] = 0.04  # RMS 0.04 < 0.10 -> s_up_cap = 1.0
    up_w[5] = 1.20  # RMS 1.20 -> s_up_cap = 12.0

    s_uncapped = compute_swiglu_balance_scales(down_w, ch_amax, crest_threshold=16.0, max_w_growth=2.2)
    assert s_uncapped is not None and float(s_uncapped[2]) > 2.0 and float(s_uncapped[5]) > 2.0

    s_capped = compute_swiglu_balance_scales(
        down_w, ch_amax, up_w=up_w, gate_w_scale=gate_w_scale, crest_threshold=16.0, max_w_growth=2.2
    )
    assert s_capped is not None
    assert float(s_capped[2]) == 1.0
    assert float(s_capped[5]) > 2.0


def test_swiglu_closed_loop_calibrates_down_on_quantized_hidden_and_improves_biased_mlp():
    """Closed-loop inner search calibrates down_proj on quantized gate_up SwiGLU activations and cuts full-MLP MSE."""
    from xinfer.ops.reference import hifloat8 as hf8_ref

    torch.manual_seed(7)
    inter, hidden = 64, 32
    gate_up = torch.nn.Linear(hidden, 2 * inter, bias=True)
    down = torch.nn.Linear(inter, hidden, bias=True)
    gate_up.weight.data = (torch.randn(2 * inter, hidden) * 0.12).to(torch.bfloat16)
    gate_up.bias.data = (torch.randn(2 * inter) * 0.03).to(torch.bfloat16)
    down.weight.data = (torch.randn(hidden, inter) * 0.12).to(torch.bfloat16)
    down.bias.data = (torch.randn(hidden) * 0.02).to(torch.bfloat16)

    gate_up.weight.data[inter + 4] *= 36.0
    gate_up.bias.data[inter + 4] *= 36.0
    down.weight.data[:, 4] /= 4.0

    x_in = torch.randn(128, hidden, dtype=torch.bfloat16)
    gu_ref = (x_in.float() @ gate_up.weight.data.float().t() + gate_up.bias.data.float()).to(torch.bfloat16).float()
    h_ref = (torch.nn.functional.silu(gu_ref[:, :inter]) * gu_ref[:, inter:]).to(torch.bfloat16).float()
    y_mlp_ref = h_ref @ down.weight.data.float().t() + down.bias.data.float()

    st_gu = LayerStats(max_tokens=256)
    st_gu.update(x_in)
    st_dn = LayerStats(max_tokens=256)
    st_dn.update(h_ref.to(torch.bfloat16))

    # Baseline unbalanced quantized full-MLP loss
    base_gu = solve_layer(gate_up.weight.data, x_in.float(), st_gu.act_amax, bias=gate_up.bias.data.float())
    base_dn = solve_layer(down.weight.data, h_ref, st_dn.act_amax)
    h_base_q = quantize_hifp8._quantized_swiglu_hidden(x_in.float(), base_gu, gate_up.bias.data.float(), inter)
    h_base_deq = hf8_ref.dequantize(
        quantize_hifp8._quantize_tensor(h_base_q, base_dn["act_scale"]), base_dn["act_scale"]
    )
    y_base_hat = h_base_deq @ base_dn["w_deq"].t() + down.bias.data.float()
    loss_unbalanced = quantize_hifp8._output_rel_loss(y_mlp_ref, y_base_hat)

    pre_solved = {}
    overrides = apply_swiglu_balancing(
        {"layer.mlp.gate_up": gate_up, "layer.mlp.down": down},
        {"layer.mlp.gate_up": st_gu, "layer.mlp.down": st_dn},
        crest_threshold=16.0,
        solved_out=pre_solved,
    )
    assert "layer.mlp.gate_up" in overrides and "layer.mlp.down" in overrides
    assert "layer.mlp.gate_up" in pre_solved and "layer.mlp.down" in pre_solved

    s = overrides["layer.mlp.gate_up"][2]
    naive_scaled = (h_ref / s[None, :]).to(torch.bfloat16)
    assert not torch.equal(st_dn.stacked(), naive_scaled)

    gu_e, dn_e = pre_solved["layer.mlp.gate_up"], pre_solved["layer.mlp.down"]
    gu_w_deq = hf8_ref.dequantize(gu_e["weight_q"], gu_e["weight_scale"])
    dn_w_deq = hf8_ref.dequantize(dn_e["weight_q"], dn_e["weight_scale"])
    x_deq = hf8_ref.dequantize(quantize_hifp8._quantize_tensor(x_in.float(), gu_e["act_scale"]), gu_e["act_scale"])
    gu_b_bal = gate_up.bias.data.float().clone()
    gu_b_bal[inter:] /= s
    gu_hat = (x_deq @ gu_w_deq.t() + gu_b_bal).to(torch.bfloat16).float()
    h_hat = torch.nn.functional.silu(gu_hat[:, :inter]) * gu_hat[:, inter:]
    h_deq = hf8_ref.dequantize(quantize_hifp8._quantize_tensor(h_hat, dn_e["act_scale"]), dn_e["act_scale"])
    y_bal_hat = h_deq @ dn_w_deq.t() + down.bias.data.float()
    loss_balanced = quantize_hifp8._output_rel_loss(y_mlp_ref, y_bal_hat)
    assert loss_balanced < loss_unbalanced * 0.99


def test_quantize_hifp8_empty_and_boundary_inputs():
    """Empty stats, zero activation amax, and mismatched SwiGLU/fused dimensions return safe scales or raise cleanly."""
    st_empty = LayerStats(max_tokens=64)
    st_empty.update(torch.empty(0, 16))
    assert st_empty.stacked() is None and st_empty.act_amax == 0.0

    w1 = torch.zeros(8, 16, dtype=torch.bfloat16)
    w2 = torch.randn(8, 16, dtype=torch.bfloat16) * 0.1
    fg = solve_fused_group([w1, w2], None, 0.0)
    assert len(fg) == 2
    assert torch.isfinite(fg[0]["weight_scale"]).all() and float(fg[0]["act_scale"].item()) == 1.0

    with pytest.raises(ValueError, match="at least one weight"):
        solve_fused_group([], None, 0.0)
    with pytest.raises(ValueError, match="matching in_features"):
        solve_fused_group([torch.zeros(8, 16), torch.zeros(8, 32)], None, 0.0)

    # Dimensionally valid SwiGLU pair with all-zero activations (act_amax == 0.0) must not crash on None a_deq.
    gu_valid = torch.nn.Linear(16, 32, bias=False)
    dn_valid = torch.nn.Linear(16, 16, bias=False)
    st_dn_zero = LayerStats(max_tokens=64)
    st_dn_zero.update(torch.zeros(8, 16, dtype=torch.bfloat16))
    assert apply_swiglu_balancing({"m.mlp.gate_up": gu_valid, "m.mlp.down": dn_valid}, {"m.mlp.down": st_dn_zero}) == {}
    st_gu_zero = LayerStats(max_tokens=64)
    st_gu_zero.update(torch.zeros(8, 16, dtype=torch.bfloat16))
    assert (
        apply_swiglu_balancing(
            {"m.mlp.gate_up": gu_valid, "m.mlp.down": dn_valid},
            {"m.mlp.gate_up": st_gu_zero, "m.mlp.down": st_dn_zero},
        )
        == {}
    )

    # Mismatched SwiGLU intermediate dimensions are safely skipped even with high-crest activations.
    gu_bad = torch.nn.Linear(16, 24, bias=False)
    st_gu_spike = LayerStats(max_tokens=64)
    st_dn_spike = LayerStats(max_tokens=64)
    x_spike = torch.ones(8, 16, dtype=torch.bfloat16)
    x_spike[:, 0] = 64.0
    st_gu_spike.update(x_spike)
    st_dn_spike.update(x_spike)
    assert (
        apply_swiglu_balancing(
            {"m.mlp.gate_up": gu_bad, "m.mlp.down": dn_valid},
            {"m.mlp.gate_up": st_gu_spike, "m.mlp.down": st_dn_spike},
        )
        == {}
    )


def test_quantize_tensor_npu_branch_skips_bf16_cast_on_fp32_swiglu(monkeypatch):
    """NPU _quantize_tensor passes FP32 SwiGLU hidden states to torch_npu.npu_quantize without BF16 rounding."""
    from xinfer.ops.reference import hifloat8 as hf8_ref

    class _FakeNPUDevice:
        type = "npu"

    class _FakeNPUTensor(torch.Tensor):
        @property
        def device(self):  # type: ignore[override]
            return _FakeNPUDevice()

        def to(self, *args, **kwargs):  # type: ignore[override]
            kwargs = dict(kwargs)
            if isinstance(kwargs.get("device"), _FakeNPUDevice):
                kwargs["device"] = "cpu"
            out = super().to(*args, **kwargs)
            return torch.Tensor._make_subclass(_FakeNPUTensor, out, False)

    seen_calls: list[tuple[torch.dtype, torch.dtype, float, object, int, bool]] = []

    class _StubTorchNPU:
        hifloat8 = "stub_hifloat8_dtype"

        @staticmethod
        def npu_quantize(x_in, safe_s, zp, dst_dtype, axis, div_mode):
            assert zp is None
            raw_x = torch.Tensor._make_subclass(torch.Tensor, x_in, False)
            raw_s = torch.Tensor._make_subclass(torch.Tensor, safe_s, False)
            assert raw_s.ndim == 1, f"aclnnQuantize requires 1-D scale, got shape {tuple(raw_s.shape)}"
            seen_calls.append((raw_x.dtype, raw_s.dtype, float(raw_s.item()), dst_dtype, axis, div_mode))
            x_clean = torch.where(torch.isnan(raw_x), torch.zeros_like(raw_x), raw_x)
            q_u8, _ = hf8_ref.quantize_values(x_clean.to(torch.float32), scale=raw_s, per_tensor=True)
            return q_u8

    monkeypatch.setattr(quantize_hifp8, "torch_npu", _StubTorchNPU)

    torch.manual_seed(0)
    inter = 256
    gu_bf16 = (torch.randn(64, 2 * inter, dtype=torch.float32) * 3.0).to(torch.bfloat16)
    gu_bf16[:, 3] *= 6.0
    gu_bf16[:, inter + 3] *= 8.0
    h32 = torch.nn.functional.silu(gu_bf16[:, :inter].float()) * gu_bf16[:, inter:].float()
    scale_cpu = torch.tensor([4.74054], dtype=torch.float32)

    q_fused_ref, _ = hf8_ref.silu_mul_quantize(gu_bf16, scale=scale_cpu, per_tensor=True)
    q_extra_bf16, _ = hf8_ref.quantize_values(h32.to(torch.bfloat16).float(), scale=scale_cpu, per_tensor=True)
    assert not torch.equal(q_extra_bf16, q_fused_ref)

    h_npu = torch.Tensor._make_subclass(_FakeNPUTensor, h32, False)
    s_npu = torch.Tensor._make_subclass(_FakeNPUTensor, scale_cpu, False)
    q_npu = quantize_hifp8._quantize_tensor(h_npu, s_npu)
    assert seen_calls[-1] == (torch.float32, torch.float32, float(scale_cpu.item()), "stub_hifloat8_dtype", -1, True)
    assert torch.equal(torch.Tensor._make_subclass(torch.Tensor, q_npu, False), q_fused_ref)

    # Supported dtypes (bf16, fp16) pass through natively; unsupported dtypes (fp64) cast to fp32; scale<=0 -> 1.0.
    for dt, expected_dt in (
        (torch.bfloat16, torch.bfloat16),
        (torch.float16, torch.float16),
        (torch.float64, torch.float32),
    ):
        x_dt = torch.Tensor._make_subclass(_FakeNPUTensor, h32[:4, :16].to(dt), False)
        quantize_hifp8._quantize_tensor(x_dt, s_npu)
        assert seen_calls[-1][0] == expected_dt

    # 0-D scalar scale reshapes to 1-D; non-scalar scale raises; scale<=0 zeroes finite outputs; NaN encodes to 0x80.
    s_0d = torch.Tensor._make_subclass(_FakeNPUTensor, torch.tensor(4.74054, dtype=torch.float32), False)
    q_0d = quantize_hifp8._quantize_tensor(h_npu[:4, :16], s_0d)
    assert torch.equal(torch.Tensor._make_subclass(torch.Tensor, q_0d, False), q_fused_ref[:4, :16])

    s_bad = torch.Tensor._make_subclass(_FakeNPUTensor, torch.tensor([1.0, 2.0], dtype=torch.float32), False)
    with pytest.raises(ValueError, match="scalar scale"):
        quantize_hifp8._quantize_tensor(h_npu[:4, :16], s_bad)

    special_cpu = torch.tensor([[0.0, -0.0, 2.5, -3.5, float("inf"), float("-inf"), float("nan")]], dtype=torch.float32)
    special_npu = torch.Tensor._make_subclass(_FakeNPUTensor, special_cpu, False)
    q_sp = quantize_hifp8._quantize_tensor(special_npu, s_npu)
    assert torch.equal(
        torch.Tensor._make_subclass(torch.Tensor, q_sp, False),
        quantize_hifp8._quantize_tensor(special_cpu, scale_cpu),
    )

    for bad_s in (0.0, -2.0):
        s_nonpos_cpu = torch.tensor([bad_s], dtype=torch.float32)
        s_nonpos = torch.Tensor._make_subclass(_FakeNPUTensor, s_nonpos_cpu, False)
        q_nonpos = quantize_hifp8._quantize_tensor(special_npu, s_nonpos)
        assert seen_calls[-1][2] == 1.0
        assert torch.equal(
            torch.Tensor._make_subclass(torch.Tensor, q_nonpos, False),
            quantize_hifp8._quantize_tensor(special_cpu, s_nonpos_cpu),
        )

    # Standalone apply_swiglu_balancing preserves FP32 SwiGLU hidden samples (not down-cast to BF16).
    gu_mod = torch.nn.Linear(16, 64, bias=False)
    dn_mod = torch.nn.Linear(32, 16, bias=False)
    gu_mod.weight.data = (torch.randn(64, 16) * 0.1).to(torch.bfloat16)
    dn_mod.weight.data = (torch.randn(16, 32) * 0.1).to(torch.bfloat16)
    gu_mod.weight.data[32 + 2] *= 40.0
    dn_mod.weight.data[:, 2] /= 4.0
    x_mlp = torch.randn(32, 16, dtype=torch.bfloat16)
    gu_out = x_mlp @ gu_mod.weight.data.t()
    h_init = torch.nn.functional.silu(gu_out[:, :32].float()) * gu_out[:, 32:].float()
    st_gu = LayerStats(max_tokens=64)
    st_gu.update(x_mlp)
    st_dn = LayerStats(max_tokens=64)
    st_dn.update(h_init.to(torch.bfloat16))
    ovs = apply_swiglu_balancing(
        {"m.mlp.gate_up": gu_mod, "m.mlp.down": dn_mod}, {"m.mlp.gate_up": st_gu, "m.mlp.down": st_dn}
    )
    assert "m.mlp.down" in ovs and st_dn.stacked().dtype == torch.float32


def test_calibrate_and_export_runs_all_three_stages_via_run_stage(monkeypatch, tmp_path):
    """calibrate_and_export routes vision/prefill/action through run_stage with inference_mode hooks active."""
    from safetensors.torch import save_file

    from xinfer import ops
    from xinfer.engine import executor as engine_executor
    from xinfer.loader import SafetensorsCheckpoint
    from xinfer.models.interface import PreparedRequest
    from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano, weight_mapping
    from xinfer.platforms import resolve_platform

    repo_root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo_root / "tests" / "models"))
    from test_wall_oss_1_0_nano_tiny import _inputs
    from wall_oss_1_0_nano_checkpoint import write_checkpoint

    src = tmp_path / "bf16"
    src.mkdir()
    write_checkpoint(src)
    torch.manual_seed(0)
    table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(table):
        shell = WallOSS10Nano(WallOSS10NanoConfig.load(src), embedding_rows=300, numerics="reference")
    named = dict(shell.named_parameters())
    tensors = {}
    for target, source in weight_mapping(shell).items():
        shape = named[target].shape
        for name in source.keys:
            tensors.setdefault(name, torch.randn(shape) * 0.02)
    save_file(tensors, str(src / "model.safetensors"))
    with ops.use_ops(table):
        ref_model = WallOSS10Nano.from_checkpoint(src, device="cpu", numerics="reference")
    reqs = [_inputs(ref_model, seed=3), _inputs(ref_model, seed=5)]
    monkeypatch.setattr(WallOSS10Nano, "input_processor", lambda self: lambda req: PreparedRequest(req))

    real_run_stage = engine_executor.run_stage
    stages_seen = []

    def spy_run_stage(model, stage, inputs, device, batch_size=1):
        stages_seen.append((stage, "image_embeds" in inputs, "prompt_kv" in inputs, batch_size))
        return real_run_stage(model, stage, inputs, device, batch_size)

    orig_update = LayerStats.update
    update_inference_modes = []

    def spy_update(self, x):
        update_inference_modes.append(torch.is_inference_mode_enabled())
        return orig_update(self, x)

    monkeypatch.setattr(quantize_hifp8, "run_stage", spy_run_stage)
    monkeypatch.setattr(LayerStats, "update", spy_update)

    out_dir = tmp_path / "out"
    summary = quantize_hifp8.calibrate_and_export(
        model_name="wall-oss-1.0-nano", checkpoint=src, output_dir=out_dir,
        requests=reqs, device_str="cpu", quantize_attention=True,
    )
    assert stages_seen == [
        ("vision", False, False, 1), ("prefill", True, False, 1), ("action", True, True, 1),
        ("vision", False, False, 1), ("prefill", True, False, 1), ("action", True, True, 1),
    ]
    assert update_inference_modes and all(update_inference_modes)

    exported = SafetensorsCheckpoint(out_dir)
    qkeys = summary["quantization_config"]["quantized_keys"]
    act_scales = [float(exported.get(f"{k}.act_scale").item()) for k in qkeys]
    assert all(v > 0.0 for v in act_scales) and any(abs(v - 1.0) > 1e-6 for v in act_scales)



