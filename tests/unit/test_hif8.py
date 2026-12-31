"""Unit tests for Calibrated Per-Tensor Static HiF8 reference ops, quantization config, and fusable forms."""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from xinfer import ops
from xinfer.models.layers.basic import GatedLinear, Linear, QKVLinear, RMSNorm
from xinfer.models.layers.quantization import (
    QuantConfig,
    make_method,
    process_weights,
    quant_config,
    use_quant,
)
from xinfer.models.layers.quantization.config import load_quantization_config
from xinfer.models.layers.quantization.hif8 import (
    HiF8,
    normalize_hif8_config,
    resolve_prequantized_config,
)
from xinfer.models.layers.rotary import MRope
from xinfer.ops.reference import hifloat8 as ref
from xinfer.platforms import resolve_platform


def _cpu_ops():
    return ops.registry.build_table(resolve_platform("cpu"))


def test_hif8_lut_and_nan_inf_contracts():
    assert len(ref.EXACT_POS_LUT) == 128
    assert ref.EXACT_POS_LUT[0] == 0.0
    assert ref.EXACT_POS_LUT[0x6E] == ref.HIFLOAT8_MAX == 32768.0

    x = torch.tensor([[0.0, 1.0, -1.0, float("nan"), float("inf"), float("-inf")]], dtype=torch.bfloat16)
    q, s = ref.quantize(x, scale=1.0, per_tensor=True)
    assert q.dtype == torch.uint8 and s.shape == (1,)
    assert int(q[0, 3]) == 0x80  # NaN -> 0x80
    assert int(q[0, 4]) == 0x6E  # +Inf saturates to max finite
    assert int(q[0, 5]) == 0xEE  # -Inf saturates to -max finite

    # All-NaN dynamic amax yields scale 0 and 0x80 codes.
    all_nan = torch.full((4, 8), float("nan"), dtype=torch.bfloat16)
    qn, sn = ref.quantize(all_nan, per_tensor=True)
    assert float(sn.item()) == 0.0 and (qn == 0x80).all()


def test_hif8_weight_mse_and_fused_reference_parity():
    torch.manual_seed(7)
    w = torch.randn(32, 64, dtype=torch.bfloat16) * 0.25
    x = torch.randn(8, 64, dtype=torch.bfloat16) * 0.5
    s_a = torch.tensor([float(x.abs().amax() / ref.HIFLOAT8_DYN_MAX)], dtype=torch.float32)

    wq, ws = ref.quantize_weight(w, mode="mse")
    assert wq.dtype == torch.uint8 and ws.shape == (1,)
    aq, asc = ref.quantize(x, scale=s_a, per_tensor=True)
    y_gemm = ref.gemm(aq, asc, wq, ws)
    y_ref = (x.float() @ w.float().t()).to(torch.bfloat16)
    rel_err = float((y_gemm.float() - y_ref.float()).norm() / y_ref.float().norm())
    assert rel_err < 0.06

    # Fused RMSNorm + quantize matches unfused reference.
    gamma = torch.ones(64, dtype=torch.bfloat16)
    q_fused, _ = ref.rms_norm_quantize(x, gamma, 1e-6, scale=s_a, per_tensor=True)
    q_plain, _ = ref.quantize(ops.reference.rms_norm(x, gamma, 1e-6), scale=s_a, per_tensor=True)
    assert torch.equal(q_fused, q_plain)


def test_hif8_config_canonical_and_legacy_alias(tmp_path):
    presets = {
        "bf16": QuantConfig(),
        "hif8": QuantConfig(groups={"vision": "hif8", "prefill": "hif8", "action": "hif8"},
                             options={"hif8": {"quantize_attention": True}}),
    }
    assert quant_config("hif8", presets) == presets["hif8"]
    assert quant_config("hifloat8", presets) == presets["hif8"]

    normed = normalize_hif8_config(
        QuantConfig(groups={"vision": "hifloat8"}, options={"hifloat8": {"allow_cpu": True}})
    )
    assert normed.groups == {"vision": "hif8"}
    assert normed.options == {"hif8": {"allow_cpu": True}}

    # Pre-quantized config accepts both canonical "hif8" and legacy "hifloat8" JSON files.
    for method_name in ("hif8", "hifloat8"):
        cfg_dir = tmp_path / method_name
        cfg_dir.mkdir()
        (cfg_dir / "quantization_config.json").write_text(json.dumps({
            "schema_version": 1,
            "quant_method": method_name,
            "quantize_attention": True,
            "groups": {"vision": method_name, "prefill": method_name, "action": method_name},
        }), encoding="utf-8")
        loaded = load_quantization_config(cfg_dir)
        assert loaded is not None and loaded["quant_method"] == "hif8"
        resolved = resolve_prequantized_config(cfg_dir, loaded, "hif8", presets, ("vision", "prefill", "action"))
        assert resolved.groups == {"vision": "hif8", "prefill": "hif8", "action": "hif8"}
        assert resolved.options["hif8"]["quantize_attention"] is True

    # Unknown / stripped experimental options are rejected cleanly.
    with pytest.raises(ValueError, match="unsupported hif8 quantization options"):
        resolve_prequantized_config(
            tmp_path,
            {"schema_version": 1, "quant_method": "hif8", "groups": {"vision": "hif8"}},
            {"options": {"hif8": {"unknown_experimental_opt": True}}},
            presets,
            ("vision",),
        )


def _init_bf16(mod: torch.nn.Module) -> torch.nn.Module:
    mod.to_empty(device="cpu")
    with torch.no_grad():
        for name, p in mod.named_parameters():
            p.copy_(torch.ones_like(p) if name.endswith("weight") and p.ndim == 1 else torch.randn_like(p) * 0.2)
    return mod.to(torch.bfloat16)


def test_hif8_linear_fusable_forms_cpu():
    torch.manual_seed(11)
    table = _cpu_ops()
    s = torch.tensor([0.1], dtype=torch.float32)
    qcfg = QuantConfig(default="hif8", options={"hif8": {"allow_cpu": True, "act_scales": {"": s}}})
    with ops.use_ops(table), use_quant(qcfg):
        method = make_method("hif8", qcfg)
        assert isinstance(method, HiF8) and method.name == "hif8"

        lin = _init_bf16(Linear(64, 32, bias=True))
        lin.register_buffer("act_scale", s)
        norm = _init_bf16(RMSNorm(64, 1e-6))
        gated = _init_bf16(GatedLinear(64, 32, bias=False))
        gated.register_buffer("act_scale", s)
        qkv = _init_bf16(QKVLinear(64, 2, 1, 16, bias=True))
        qkv.register_buffer("act_scale", s)
        m = torch.nn.ModuleDict({"lin": lin, "gated": gated, "qkv": qkv})
        counts = process_weights(m)
        assert counts == {"hif8": 3}

        x = torch.randn(4, 64, dtype=torch.bfloat16) * 0.5
        res = torch.randn(4, 32, dtype=torch.bfloat16) * 0.5
        y_fused = lin(x, norm=norm, residual=res)
        y_gated = gated(x, norm=norm)
        angles = torch.rand(3, 1, 4, 8) * 30
        emb = torch.cat((angles, angles), -1)
        rope = MRope([2, 3, 3]).tables(emb.cos(), emb.sin(), torch.bfloat16)
        q, k, v = qkv(x[None], rope, norm=norm)
        assert y_fused.shape == (4, 32) and torch.isfinite(y_fused).all()
        assert y_gated.shape == (4, 32) and torch.isfinite(y_gated).all()
        assert q.shape == (1, 4, 2, 16) and k.shape == (1, 4, 1, 16) and v.shape == (1, 4, 1, 16)


def test_hif8_rejects_missing_act_scale_and_non_npu():
    table = _cpu_ops()
    with ops.use_ops(table), use_quant(QuantConfig(default="hif8", options={"hif8": {"allow_cpu": True}})):
        lin = _init_bf16(Linear(32, 16))
        process_weights(lin)
        with pytest.raises(ValueError, match="act_scale"):
            lin(torch.randn(2, 32, dtype=torch.bfloat16))

    with ops.use_ops(table), use_quant(QuantConfig(default="hif8")):
        lin = _init_bf16(Linear(32, 16))
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            process_weights(lin)


def test_hif8_prequantized_loader_per_tensor(tmp_path):
    from xinfer.loader import SafetensorsCheckpoint, Source, load_mapped
    from xinfer.loader.hif8 import prepare_prequantized_targets

    w = torch.randn(16, 32, dtype=torch.bfloat16)
    wq, ws = ref.quantize_weight(w, mode="mse")
    save_file({"w.weight.weight_q": wq, "w.weight.weight_scale": ws, "w.weight.act_scale": torch.tensor([0.2])},
              str(tmp_path / "model.safetensors"))

    table = _cpu_ops()
    with ops.use_ops(table), use_quant(QuantConfig(default="hif8", options={"hif8": {"allow_cpu": True}})):
        lin = Linear(32, 16, bias=False).to("meta")
        ckpt = SafetensorsCheckpoint(tmp_path)
        mapping = prepare_prequantized_targets(
            lin, {"weight": Source.one("w.weight", torch.bfloat16)}, ckpt, {"quant_method": "hif8"}
        )
        load_mapped(lin, mapping, ckpt, device="cpu")
        process_weights(lin)
        out = lin(torch.randn(3, 32, dtype=torch.bfloat16))
        assert out.shape == (3, 16) and torch.isfinite(out).all()


def test_hif8_prequantized_loader_is_model_agnostic(tmp_path):
    """Loader executes generic Source.combine and quantized_targets with no model config/name coupling or aliases."""
    from xinfer.loader import SafetensorsCheckpoint, Source, load_mapped
    from xinfer.loader.hif8 import prepare_prequantized_targets

    torch.manual_seed(19)
    w0 = torch.randn(4, 8, dtype=torch.bfloat16) * 0.3
    w1 = torch.randn(4, 8, dtype=torch.bfloat16) * 0.9
    w_pad = torch.randn(6, 8, dtype=torch.bfloat16) * 0.4
    w_bf16 = torch.randn(4, 8, dtype=torch.bfloat16) * 0.5
    q0, s0 = ref.quantize_weight(w0, mode="mse")
    q1, s1 = ref.quantize_weight(w1, mode="mse")
    qp, sp = ref.quantize_weight(w_pad, mode="mse")
    qb, sb = ref.quantize_weight(w_bf16, mode="mse")
    save_file(
        {
            "a.w0.weight_q": q0, "a.w0.weight_scale": s0, "a.w0.act_scale": torch.tensor([0.2]),
            "a.w1.weight_q": q1, "a.w1.weight_scale": s1, "a.w1.act_scale": torch.tensor([0.5]),
            "p.w.weight_q": qp, "p.w.weight_scale": sp,
            "b.w.weight_q": qb, "b.w.weight_scale": sb, "b.w.act_scale": torch.tensor([0.3]),
        },
        str(tmp_path / "model.safetensors"),
    )
    ckpt = SafetensorsCheckpoint(tmp_path)

    # Custom interleave combine on a config-free plain nn.Module with arbitrary parameter names.
    def interleave_rows(ws: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack((ws[0], ws[1]), dim=1).reshape(-1, ws[0].shape[-1]).contiguous()

    def pad_rows(ws: list[torch.Tensor]) -> torch.Tensor:
        out = ws[0].new_zeros((8, ws[0].shape[1]))
        out[: ws[0].shape[0]] = ws[0]
        return out

    class ToyShell(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fused = torch.nn.Parameter(torch.empty((8, 8), device="meta"), requires_grad=False)
            self.padded = torch.nn.Parameter(torch.empty((8, 8), device="meta"), requires_grad=False)
            self.keep_fp = torch.nn.Parameter(torch.empty((4, 8), device="meta"), requires_grad=False)

    raw_mapping = {
        "fused": Source(("a.w0", "a.w1"), torch.bfloat16, combine=interleave_rows),
        "padded": Source(("p.w",), torch.bfloat16, combine=pad_rows),
        "keep_fp": Source(("b.w",), torch.bfloat16, combine=lambda ws: ws[0].flip(0).contiguous()),
    }

    # Un-normalized legacy alias or malformed quant_method is rejected cleanly by the loader.
    for bad_method in ("hifloat8", ["hif8"], None):
        with pytest.raises(ValueError, match="unsupported pre-quantized format"):
            prepare_prequantized_targets(ToyShell(), raw_mapping, ckpt, {"quant_method": bad_method})

    assert load_quantization_config(tmp_path, {"quant_method": ["hif8"]}) == {"quant_method": ["hif8"]}
    with pytest.raises(ValueError, match="unsupported checkpoint quantization_config"):
        resolve_prequantized_config(tmp_path, {"quant_method": ["hif8"]}, None, {"bf16": QuantConfig()}, ())

    norm_cfg = load_quantization_config(tmp_path, {"quant_method": "hifloat8", "groups": {"stage": "hifloat8"}})
    assert norm_cfg == {"quant_method": "hif8", "groups": {"stage": "hif8"}}

    with pytest.raises(KeyError, match="quantized_targets"):
        prepare_prequantized_targets(ToyShell(), raw_mapping, ckpt, norm_cfg, quantized_targets={"unknown_param"})

    # Multi-key Source without explicit Source.combine is rejected (loader never invents torch.cat).
    multi_no_combine = ToyShell()
    with pytest.raises(ValueError, match="Source.combine"):
        prepare_prequantized_targets(
            multi_no_combine,
            {"fused": Source(("a.w0", "a.w1"), torch.bfloat16, combine=None)},
            ckpt,
            norm_cfg,
        )
    assert "fused" in multi_no_combine._parameters  # module not half-mutated on validation error

    assert prepare_prequantized_targets(torch.nn.Module(), {}, ckpt, norm_cfg) == {}

    shell = ToyShell()
    mapped = prepare_prequantized_targets(
        shell, raw_mapping, ckpt, norm_cfg, quantized_targets={"fused", "padded"}
    )
    report = load_mapped(shell, mapped, ckpt, device="cpu")
    assert report.unused_keys == ()

    expected_scale = torch.maximum(s0, s1)
    expected_fused = ref.quantize_values(
        interleave_rows([ref.dequantize(q0, s0), ref.dequantize(q1, s1)]),
        scale=expected_scale,
        per_tensor=True,
    )[0]
    assert torch.equal(shell.fused_q, expected_fused)
    assert torch.equal(shell.fused_scales, expected_scale)
    assert torch.equal(shell.fused_act_scale, torch.tensor([0.5]))
    assert shell.padded_q.shape == (8, 8) and (shell.padded_q[6:] == 0).all()
    assert torch.equal(shell.padded_q[:6], qp)
    assert shell.keep_fp.dtype == torch.bfloat16
    assert torch.equal(shell.keep_fp, ref.dequantize(qb, sb).flip(0).to(torch.bfloat16))

    # Modules without Linear.quant (e.g. torch.nn.Linear or custom modules with string .quant) work identically,
    # and 1D combined targets + identity single-key Source.combine round-trip cleanly.
    class CustomStringQuantLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.quant = "hif8"
            self.weight = torch.nn.Parameter(torch.empty((4, 8), device="meta"), requires_grad=False)
            self.flat = torch.nn.Parameter(torch.empty((32,), device="meta"), requires_grad=False)

    for layer_cls in (lambda: torch.nn.Linear(8, 4, bias=False).to("meta"), CustomStringQuantLayer):
        mod = layer_cls()
        m_map = {"weight": Source(("b.w",), torch.bfloat16, combine=lambda ws: ws[0])}
        if hasattr(mod, "flat"):
            m_map["flat"] = Source(("a.w0",), torch.bfloat16, combine=lambda ws: ws[0].reshape(-1))
        rewritten = prepare_prequantized_targets(mod, m_map, ckpt, norm_cfg)
        load_mapped(mod, rewritten, ckpt, device="cpu")
        assert torch.equal(mod.weight_q, qb)
        assert torch.equal(mod.weight_scales, sb)
        assert torch.equal(mod.act_scale, torch.tensor([0.3]))
        if hasattr(mod, "flat_q"):
            assert torch.equal(mod.flat_q, q0.reshape(-1))

    # Missing weight_scale or missing sibling weight_q slice raises explicit KeyError without mutating module.
    missing_scale_dir = tmp_path / "missing_scale"
    missing_scale_dir.mkdir()
    save_file({"x.weight_q": q0}, str(missing_scale_dir / "model.safetensors"))
    ms_shell = torch.nn.Module()
    ms_shell.register_parameter("w", torch.nn.Parameter(torch.empty((4, 8), device="meta"), requires_grad=False))
    with pytest.raises(KeyError, match="weight scales"):
        prepare_prequantized_targets(
            ms_shell, {"w": Source.one("x", torch.bfloat16)}, SafetensorsCheckpoint(missing_scale_dir), norm_cfg
        )
    assert "w" in ms_shell._parameters

    partial_slice_dir = tmp_path / "partial_slice"
    partial_slice_dir.mkdir()
    save_file({"x0.weight_q": q0, "x0.weight_scale": s0, "x1": w1}, str(partial_slice_dir / "model.safetensors"))
    ps_shell = torch.nn.Module()
    ps_shell.register_parameter("w", torch.nn.Parameter(torch.empty((8, 8), device="meta"), requires_grad=False))
    with pytest.raises(KeyError, match="pre-quantized slices"):
        prepare_prequantized_targets(
            ps_shell,
            {"w": Source(("x0", "x1"), torch.bfloat16, combine=interleave_rows)},
            SafetensorsCheckpoint(partial_slice_dir),
            norm_cfg,
        )

    # Non-scalar weight scale is rejected.
    bad_dir = tmp_path / "bad_scale"
    bad_dir.mkdir()
    save_file({"x.weight_q": q0, "x.weight_scale": torch.ones(4)}, str(bad_dir / "model.safetensors"))
    bad_shell = torch.nn.Module()
    bad_shell.register_parameter("w", torch.nn.Parameter(torch.empty((4, 8), device="meta"), requires_grad=False))
    with pytest.raises(ValueError, match="scalar"):
        prepare_prequantized_targets(
            bad_shell, {"w": Source.one("x", torch.bfloat16)}, SafetensorsCheckpoint(bad_dir), norm_cfg
        )


def test_hif8_prequantized_loader_shared_scale_reorders_without_requantizing(tmp_path, monkeypatch):
    """Shared-scale Q/K/V slices reorder encoded uint8 rows directly without a second quantization rounding."""
    from xinfer.loader import SafetensorsCheckpoint, Source, load_mapped
    from xinfer.loader.hif8 import prepare_prequantized_targets
    from xinfer.models.wallx.optimized import q_k_v_gate

    torch.manual_seed(29)
    heads, kv_heads, head_dim, hidden = 4, 2, 4, 8
    w_qg = torch.randn(2 * heads * head_dim, hidden, dtype=torch.bfloat16) * 0.25
    w_k = torch.randn(kv_heads * head_dim, hidden, dtype=torch.bfloat16) * 0.90
    w_v = torch.randn(kv_heads * head_dim, hidden, dtype=torch.bfloat16) * 0.10
    w_cat = torch.cat((w_qg, w_k, w_v), dim=0)
    q_cat, s_shared = ref.quantize_weight(w_cat, mode="mse")
    q_qg, q_k, q_v = q_cat.split((w_qg.shape[0], w_k.shape[0], w_v.shape[0]), dim=0)
    a_shared = torch.tensor([0.15], dtype=torch.float32)

    save_file(
        {
            "q.weight_q": q_qg.contiguous(), "q.weight_scale": s_shared.clone(), "q.act_scale": a_shared.clone(),
            "k.weight_q": q_k.contiguous(), "k.weight_scale": s_shared.clone(), "k.act_scale": a_shared.clone(),
            "v.weight_q": q_v.contiguous(), "v.weight_scale": s_shared.clone(), "v.act_scale": a_shared.clone(),
        },
        str(tmp_path / "model.safetensors"),
    )
    ckpt = SafetensorsCheckpoint(tmp_path)

    shell = torch.nn.Module()
    shell.register_parameter(
        "qkv", torch.nn.Parameter(torch.empty((w_cat.shape[0], hidden), device="meta"), requires_grad=False)
    )
    mapping = prepare_prequantized_targets(
        shell,
        {"qkv": Source(("q", "k", "v"), torch.bfloat16, combine=lambda ws: q_k_v_gate(*ws, heads))},
        ckpt,
        {"quant_method": "hif8"},
    )

    def _forbid_lut(*args, **kwargs):
        raise AssertionError("shared-scale layout permutation must not dequantize or requantize")

    monkeypatch.setattr(ref, "dequantize", _forbid_lut)
    monkeypatch.setattr(ref, "quantize_values", _forbid_lut)
    report = load_mapped(shell, mapping, ckpt, device="cpu")
    assert report.unused_keys == ()
    assert torch.equal(shell.qkv_q, q_k_v_gate(q_qg, q_k, q_v, heads))
    assert torch.equal(shell.qkv_scales, s_shared)
    assert torch.equal(shell.qkv_act_scale, a_shared)


def test_hif8_partial_fused_act_scale_rejected_and_overridable(tmp_path):
    """Partial fused act_scale rejects cleanly before mutating module, unless act_scales overrides it."""
    from xinfer.loader import SafetensorsCheckpoint, Source, load_mapped
    from xinfer.loader.hif8 import prepare_prequantized_targets, resolve_act_scale_override

    torch.manual_seed(31)
    w0 = torch.randn(4, 8, dtype=torch.bfloat16) * 0.3
    w1 = torch.randn(4, 8, dtype=torch.bfloat16) * 0.5
    q0, s0 = ref.quantize_weight(w0, mode="mse")
    q1, s1 = ref.quantize_weight(w1, mode="mse")
    ckpt_dir = tmp_path / "partial_act"
    ckpt_dir.mkdir()
    save_file(
        {
            "a.w0.weight_q": q0, "a.w0.weight_scale": s0, "a.w0.act_scale": torch.tensor([0.2]),
            "a.w1.weight_q": q1, "a.w1.weight_scale": s1,
        },
        str(ckpt_dir / "model.safetensors"),
    )
    ckpt = SafetensorsCheckpoint(ckpt_dir)

    class FusedShell(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fused = torch.nn.Parameter(torch.empty((8, 8), device="meta"), requires_grad=False)

    raw_mapping = {"fused": Source(("a.w0", "a.w1"), torch.bfloat16, combine=lambda ws: torch.cat(ws, dim=0))}
    shell = FusedShell()
    with pytest.raises(KeyError, match=r"a\.w1\.act_scale"):
        prepare_prequantized_targets(shell, raw_mapping, ckpt, {"quant_method": "hif8"})
    assert "fused" in shell._parameters
    assert not hasattr(shell, "fused_q")
    assert not hasattr(shell, "fused_act_scale")

    # Explicit override for the missing slice allows loading and takes amax across present + override.
    ok_shell = FusedShell()
    mapped = prepare_prequantized_targets(
        ok_shell,
        raw_mapping,
        ckpt,
        {"quant_method": "hif8"},
        act_scales={"a.w1.act_scale": 0.6},
    )
    load_mapped(ok_shell, mapped, ckpt, device="cpu")
    assert torch.equal(ok_shell.fused_act_scale, torch.tensor([0.6]))

    with pytest.raises(ValueError, match="scalar act_scale"):
        resolve_act_scale_override(
            {"a.w1.act_scale": torch.ones(2)},
            target_name="fused",
            owner_name="",
            a_attr="fused_act_scale",
            ckpt_key="a.w1",
        )
