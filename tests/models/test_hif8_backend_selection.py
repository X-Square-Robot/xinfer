"""CPU unit and test-double regressions for OpTable dispatch vs side-channel attributes."""

from __future__ import annotations

import json
from functools import wraps
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from xinfer import ops
from xinfer.models.interface import StageBatch
from xinfer.models.layers.quantization import QuantConfig
from xinfer.models.wall_oss_0_5.model import WallOSS05, vision_config
from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano, weight_mapping
from xinfer.models.wall_oss_1_0_nano.optimized import OPTIMIZED_STAGE_OPS
from xinfer.models.wallx.optimized import PREFILL_STAGE_OPS
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.ops.registry import OpTable
from xinfer.platforms import resolve_platform

from hif8_checkpoint import write_prequantized_hif8_checkpoint
from test_wall_oss_0_5_tiny import _write_tiny_ckpt
from test_wall_oss_1_0_nano_tiny import ROWS, _inputs
from wall_oss_1_0_nano_checkpoint import write_checkpoint

LAYER_TYPES = ["full_attention", "linear_attention", "full_attention"]
NANO_EXCLUDES = (
    "embed_tokens", "pos_embed", "patch_embed", "layernorm_action", "norm_action",
    "action_processor.", "action_preprocessor.", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "dense",
)
OSS05_EXCLUDES = ("model.embed_tokens.weight", "visual.patch_embed.proj.weight", "action_preprocessor.")


def _nano_ckpts(base: Path) -> tuple[Path, Path]:
    src = base / "bf16"
    src.mkdir(parents=True, exist_ok=True)
    write_checkpoint(src)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg["text_config"]["layer_types"] = list(LAYER_TYPES)
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.manual_seed(0)
    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        shell = WallOSS10Nano(WallOSS10Nano.config_class.load(src), embedding_rows=ROWS, numerics="reference")
    save_file({n: torch.randn(dict(shell.named_parameters())[t].shape) * 0.02
               for t, s in weight_mapping(shell).items() for n in s.keys}, str(src / "model.safetensors"))
    hf8 = write_prequantized_hif8_checkpoint(
        src, base / "hf8", groups={"vision": "hif8", "prefill": "hif8", "action": "hif8"},
        quantize_attention=True, exclude_substrings=NANO_EXCLUDES,
    )
    return src, hf8


@pytest.fixture(scope="module")
def nano_checkpoints(tmp_path_factory):
    return _nano_ckpts(tmp_path_factory.mktemp("nano-backend-sel"))


@pytest.fixture(scope="module")
def oss05_checkpoints(tmp_path_factory):
    base = tmp_path_factory.mktemp("oss05-backend-sel")
    src = base / "bf16"
    src.mkdir()
    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        _write_tiny_ckpt(src, seed=0)
    hf8 = write_prequantized_hif8_checkpoint(
        src, base / "hf8",
        groups={"vision.blocks": "hif8", "vision.merger": "hif8", "prefill": "hif8", "action": "hif8"},
        quantize_attention=False, exclude_substrings=OSS05_EXCLUDES,
    )
    return src, hf8


def _run_stage(model, stage, inputs):
    with torch.no_grad():
        specs = model.stage_outputs(stage, StageBatch(stage, 1, inputs, {}))
        out = {n: torch.empty(s.shape, dtype=s.dtype) for n, s in specs.items()}
        getattr(model, model.stage_graph[stage].method)(StageBatch(stage, 1, inputs, out))
    return out


def test_bf16_prefill_and_action_run_with_declared_stage_ops_only(nano_checkpoints):
    src, _ = nano_checkpoints
    full = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(full):
        model = WallOSS10Nano.from_checkpoint(src, device="cpu", numerics="optimized")
    inp = _inputs(model)
    full_in = {**inp, **_run_stage(model, "vision", inp)}
    pre_full = _run_stage(model, "prefill", full_in)
    act_full = _run_stage(model, "action", {**full_in, **pre_full})

    pre_only = OpTable("cpu", {n: full.selection(n) for n in PREFILL_STAGE_OPS})
    act_only = OpTable("cpu", {n: full.selection(n) for n in OPTIMIZED_STAGE_OPS["action"]})
    assert not any(n.startswith("hifloat8_") for n in (*pre_only._selections, *act_only._selections))
    model.prefill_stack.ops, model.action.ops = pre_only, act_only
    pre_sub = _run_stage(model, "prefill", full_in)
    act_sub = _run_stage(model, "action", {**full_in, **pre_sub})
    torch.testing.assert_close(pre_sub["prompt_kv"], pre_full["prompt_kv"])
    torch.testing.assert_close(act_sub["predict_action_norm"], act_full["predict_action_norm"])


def _qkv_double_registry():
    reg = ops.OpRegistry()
    for name in ops.registry.names():
        reg.define(ops.registry.spec(name))
    calls, legacy = {"qkv_kv": 0}, {"cube": 0}

    @wraps(ref_hf8.qkv_rope_epilogue)
    def qkv_ep(*a, **kw):
        return ref_hf8.qkv_rope_epilogue(*a, **kw)

    for attr in ("can_run_prefill_cube", "prefill_norm_rope_hf8", "cube_prefill_causal",
                 "can_run_action_cube", "quant_prompt_kv", "qkv_norm_rope_kvcache_hf8", "cube_action_splitkv"):
        setattr(qkv_ep, attr, lambda *a, **kw: legacy.__setitem__("cube", legacy["cube"] + 1))

    @wraps(ref_hf8.qkv_norm_rope_kvcache)
    def qkv_kv(*a, **kw):
        calls["qkv_kv"] += 1
        return ref_hf8.qkv_norm_rope_kvcache(*a, **kw)

    tol = ops.Contract(numerics="tolerance")
    reg.add("hifloat8_qkv_norm_rope_kvcache", qkv_kv, backend="test-qkv", platforms=("cpu",), contract=tol, priority=50)
    reg.add("hifloat8_qkv_rope_epilogue", qkv_ep, backend="test-qkv", platforms=("cpu",), contract=tol, priority=50)
    reg.add("hifloat8_gemm_epilogue", wraps(ref_hf8.gemm_epilogue)(ref_hf8.gemm_epilogue),
            backend="test-qkv", platforms=("cpu",), contract=tol, priority=50)
    return reg, calls, legacy


def test_hif8_prefill_and_action_pin_reference_attention_with_accelerated_qkv(nano_checkpoints):
    _, hf8 = nano_checkpoints
    reg, qkv_calls, legacy = _qkv_double_registry()
    table = reg.build_table(resolve_platform("cpu"), backends={
        "hifloat8_gated_causal_attention": "reference",
        "hifloat8_gated_kvcache_attention": "reference",
    })
    recorded = []
    with ops.use_ops(table.wrapped(lambda impl: lambda *a, **kw: (recorded.append((impl.op, impl.backend)),
                                                                  impl.function(*a, **kw))[1])):
        model = WallOSS10Nano.from_checkpoint(
            hf8, device="cpu", numerics="optimized",
            quantization={"options": {"hif8": {"allow_cpu": True, "quantize_attention": True}}},
        )
    inp = _inputs(model)
    vis = _run_stage(model, "vision", inp)
    recorded.clear()
    qkv_calls["qkv_kv"] = 0
    pre = _run_stage(model, "prefill", {**inp, **vis})
    assert recorded.count(("hifloat8_gated_causal_attention", "reference")) == 1
    assert qkv_calls["qkv_kv"] == len(model.config.model.full_attention_layers)
    recorded.clear()
    qkv_calls["qkv_kv"] = 0
    act = _run_stage(model, "action", {**inp, **pre})
    expected = model.config.num_steps * len(model.config.model.full_attention_layers)
    assert recorded.count(("hifloat8_gated_kvcache_attention", "reference")) == expected
    assert qkv_calls["qkv_kv"] == expected and torch.isfinite(act["predict_action_norm"]).all()
    assert legacy["cube"] == 0


def test_op_table_wrapped_preserves_independent_cube_names_without_attribute_discovery():
    cpu = ops.registry.build_table(resolve_platform("cpu"), reference_only=True)
    ep_impl = cpu.selection("hifloat8_qkv_rope_epilogue")

    def ep_fn(*a, **kw):
        return "ep"

    ep_fn.cube_prefill_causal = lambda *a, **kw: "side"
    sels = dict(cpu._selections)
    sels["hifloat8_qkv_rope_epilogue"] = type(ep_impl)(
        op=ep_impl.op, backend=ep_impl.backend, function=ep_fn, platforms=ep_impl.platforms,
        contract=ep_impl.contract, priority=ep_impl.priority, library=ep_impl.library,
    )
    seen = []
    wrapped = OpTable("cpu", sels).wrapped(lambda impl: lambda *a, **kw: (seen.append(impl.op),
                                                                          impl.function(*a, **kw))[1])
    assert not hasattr(wrapped.hifloat8_qkv_rope_epilogue, "cube_prefill_causal")
    wrapped.hifloat8_qkv_rope_epilogue()
    assert seen == ["hifloat8_qkv_rope_epilogue"]
    independent = (
        "hifloat8_cube_prefill_causal", "hifloat8_cube_action_splitkv",
        "hifloat8_qkv_norm_rope_prefill_hf8", "hifloat8_qkv_norm_rope_kvcache_hf8",
        "hifloat8_quant_prompt_kv", "hifloat8_quant_prefill_kv",
    )
    for name in independent:
        assert getattr(wrapped, name) is not None and name in wrapped._selections


@pytest.mark.parametrize("fmt", ["mxfp8", "hif8"])
def test_oss05_vision_split_selection_and_packed_fallback(oss05_checkpoints, fmt):
    from xinfer.models.layers.vision.qwen2_5_vit import vision_layout
    from xinfer.ops.backends.ascend.mxfp8 import mxfp8_qkv_rope_epilogue as asc_mx_ep

    assert not hasattr(asc_mx_ep, "split")
    src, hf8 = oss05_checkpoints
    split_op, epi_op = (f"{'mxfp8' if fmt == 'mxfp8' else 'hifloat8'}_qkv_rope_split",
                        f"{'mxfp8' if fmt == 'mxfp8' else 'hifloat8'}_qkv_rope_epilogue")
    quant_arg = (QuantConfig(groups={"vision.blocks": "mxfp8"}) if fmt == "mxfp8"
                 else {"options": {"hif8": {"allow_cpu": True}}})
    ckpt = src if fmt == "mxfp8" else hf8

    reg = ops.OpRegistry()
    for name in ops.registry.names():
        reg.define(ops.registry.spec(name))
    counts = {"split": 0, "epi": 0}
    split_ref, epi_ref = reg.spec(split_op).reference, reg.spec(epi_op).reference
    reg.add(split_op, wraps(split_ref)(lambda *a, **kw: (counts.__setitem__("split", counts["split"] + 1),
                                                         split_ref(*a, **kw))[1]),
            backend="test-split", platforms=("cpu",), contract=ops.Contract(numerics="bitwise"))
    reg.add(epi_op, wraps(epi_ref)(lambda *a, **kw: (counts.__setitem__("epi", counts["epi"] + 1),
                                                     epi_ref(*a, **kw))[1]),
            backend="test-epi", platforms=("cpu",), contract=ops.Contract(numerics="bitwise"))

    def run_vis(table):
        with ops.use_ops(table):
            m = WallOSS05.from_checkpoint(ckpt, device="cpu", processing={"prompt_bucket": 0}, quantization=quant_arg)
        layout = vision_layout([(1, 4, 4)], vision_config(m.config))
        with torch.no_grad():
            return m, m.vision(torch.randn(16, m.vision.config.in_features), layout)

    m_sel, out_sel = run_vis(reg.build_table(resolve_platform("cpu"), backends={split_op: "test-split"}))
    assert torch.isfinite(out_sel).all() and counts == {"split": 2, "epi": 0}
    assert split_op in m_sel.capabilities().stage_ops["vision"]

    counts.update(split=0, epi=0)
    fb_table = reg.build_table(resolve_platform("cpu"), backends={epi_op: "test-epi"})
    assert fb_table.selection(split_op).backend == "test-epi"
    _, out_fb = run_vis(fb_table)
    assert torch.isfinite(out_fb).all() and counts == {"split": 0, "epi": 2}


def test_reference_cube_prefill_causal_nonsquare():
    torch.manual_seed(7)
    h, kv, s, d = 8, 2, 5, 16
    q_src = torch.randn(s, h, d, dtype=torch.bfloat16)
    k_src = torch.randn(s, kv, d, dtype=torch.bfloat16)
    v_src = torch.randn(s, kv, d, dtype=torch.bfloat16)
    gate = torch.randn(s, h * d, dtype=torch.bfloat16)
    qq, qs = ref_hf8.quantize(q_src.reshape(s, h * d), per_tensor=False)
    kq, ks = ref_hf8.quantize(k_src.reshape(s, kv * d), per_tensor=True)
    vq, vs = ref_hf8.quantize(v_src.reshape(s, kv * d), per_tensor=True)
    q_bnsd = qq.view(s, h, d).transpose(0, 1).contiguous()
    k_bnsd = kq.view(s, kv, d).transpose(0, 1).contiguous()
    v_bnsd = vq.view(s, kv, d).transpose(0, 1).contiguous()
    out = ref_hf8.cube_prefill_causal(q_bnsd, qs, k_bnsd, ks, v_bnsd, vs, gate)
    qf = ref_hf8.dequantize(qq, qs).view(s, h, d).transpose(0, 1).float()
    kf = ref_hf8.dequantize(kq, ks).view(s, kv, d).repeat_interleave(h // kv, dim=1).transpose(0, 1).float()
    vf = ref_hf8.dequantize(vq, vs).view(s, kv, d).repeat_interleave(h // kv, dim=1).transpose(0, 1).float()
    scores = (qf @ kf.transpose(-1, -2)) * (d ** -0.5)
    scores = scores.masked_fill(~torch.ones(s, s, dtype=torch.bool).tril(), float("-inf"))
    expected = ((scores.softmax(-1) @ vf).transpose(0, 1).reshape(s, h * d).to(gate.dtype) * torch.sigmoid(gate))
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)
    t_one, t_tenth = torch.tensor([1.0]), torch.tensor([0.1])
    out_q_none = ref_hf8.cube_prefill_causal(q_bnsd, None, k_bnsd, float(ks), v_bnsd, float(vs), gate, q_scale=None)
    assert torch.equal(
        out_q_none, ref_hf8.cube_prefill_causal(q_bnsd, None, k_bnsd, ks, v_bnsd, vs, gate, q_scale=t_one)
    )
    out_q_flt = ref_hf8.cube_prefill_causal(q_bnsd, None, k_bnsd, float(ks), v_bnsd, float(vs), gate, q_scale=0.1)
    assert torch.equal(
        out_q_flt, ref_hf8.cube_prefill_causal(q_bnsd, None, k_bnsd, ks, v_bnsd, vs, gate, q_scale=t_tenth)
    )


def test_reference_cube_action_splitkv_nonsquare_mask_and_emit_hf8():
    torch.manual_seed(11)
    b, h, kv, l_cap, l_val, m, d = 1, 8, 2, 12, 7, 3, 16
    q_src = torch.randn(m, h, d, dtype=torch.bfloat16)
    k_src = torch.randn(l_cap, kv, d, dtype=torch.bfloat16)
    v_src = torch.randn(l_cap, kv, d, dtype=torch.bfloat16)
    gate = torch.randn(b * m, h * d, dtype=torch.bfloat16)
    qq, qs = ref_hf8.quantize(q_src.reshape(m, h * d), per_tensor=False)
    kq, ks = ref_hf8.quantize(k_src.reshape(l_cap, kv * d), per_tensor=True)
    vq, vs = ref_hf8.quantize(v_src.reshape(l_cap, kv * d), per_tensor=True)
    q_bnsd = qq.view(m, h, d).transpose(0, 1).unsqueeze(0).contiguous()
    k_cache = kq.view(l_cap, kv, d).transpose(0, 1).unsqueeze(0).contiguous()
    v_cache = vq.view(l_cap, kv, d).transpose(0, 1).unsqueeze(0).contiguous()
    # Row 0 sees cols [0..4], row 1 sees cols [0..6], row 2 sees no cols (empty -> 0).
    fm = torch.stack([
        torch.tensor([2, 2, 2, 2, 2, 2, 2], dtype=torch.int32),
        torch.tensor([0, 0, 0, 0, 0, 1, 1], dtype=torch.int32),
    ], dim=-1).unsqueeze(0)
    out = ref_hf8.cube_action_splitkv(q_bnsd, qs, k_cache, v_cache, ks, vs, gate, seq_len=l_val, flash_mask=fm)
    assert out.shape == (b * m, h * d) and torch.equal(out[2], torch.zeros_like(out[2]))

    qf = ref_hf8.dequantize(qq, qs).view(m, h, d).transpose(0, 1).float()
    kf = ref_hf8.dequantize(kq[:l_val], ks).view(l_val, kv, d).repeat_interleave(h // kv, dim=1).transpose(0, 1).float()
    vf = ref_hf8.dequantize(vq[:l_val], vs).view(l_val, kv, d).repeat_interleave(h // kv, dim=1).transpose(0, 1).float()
    r_idx = torch.arange(m)[:, None]
    keep = (r_idx < fm[0, :, 0][None, :]) & (r_idx >= fm[0, :, 1][None, :])
    scores = (qf @ kf.transpose(-1, -2)) * (d ** -0.5)
    scores = scores.masked_fill(~keep.unsqueeze(0), float("-inf"))
    empty = (scores == float("-inf")).all(dim=-1, keepdim=True)
    ctx = (scores.masked_fill(empty, 0.0).softmax(-1) @ vf).masked_fill(empty, 0.0)
    expected = ctx.transpose(0, 1).reshape(b * m, h * d).to(gate.dtype) * torch.sigmoid(gate)
    torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)

    oq_row, os_row = ref_hf8.cube_action_splitkv(
        q_bnsd, qs, k_cache, v_cache, ks, vs, gate, seq_len=l_val, flash_mask=fm, emit_hf8=True, out_scale=None
    )
    assert oq_row.shape == (b * m, h * d) and oq_row.dtype == torch.uint8 and os_row.shape == (b * m,)
    fixed_s = torch.tensor([0.25], dtype=torch.float32)
    oq_pt, os_pt = ref_hf8.cube_action_splitkv(
        q_bnsd, qs, k_cache, v_cache, ks, vs, gate, seq_len=l_val, flash_mask=fm, emit_hf8=True, out_scale=fixed_s
    )
    assert oq_pt.shape == (b * m, h * d) and os_pt.shape == (1,) and torch.equal(os_pt, fixed_s)


def test_quant_prompt_kv_scales_5_layout_and_round_trip():
    torch.manual_seed(13)
    n_slots, kv_h, p_len, d = 2, 2, 3, 16
    prompt_kv = torch.randn((n_slots, 2, 1, kv_h, p_len, d), dtype=torch.bfloat16) * 0.25
    prompt_kv[0, 0, 0, 0, 0, 0] = 1.0
    prompt_kv[0, 1, 0, 0, 0, 0] = 2.0
    cache_hf8, kv_scales, scales_5 = ref_hf8.quant_prompt_kv(prompt_kv, extra_rows=2)
    assert scales_5.shape == (n_slots, 5)
    p_s = 1.0 / ref_hf8.HIFLOAT8_DYN_MAX
    for idx in range(n_slots):
        expected_s5 = torch.tensor(
            [1.0, float(kv_scales[idx, 0]), float(kv_scales[idx, 1]), p_s, 0.0],
            dtype=torch.float32,
        )
        torch.testing.assert_close(scales_5[idx], expected_s5, rtol=0.0, atol=0.0)
    assert float(kv_scales[0, 0]) != 1.0

    h, m = 8, 2
    q_src = torch.randn((m, h, d), dtype=torch.bfloat16)
    qq, _ = ref_hf8.quantize(q_src.reshape(m, h * d), scale=1.0, per_tensor=True)
    q_bnsd = qq.view(m, h, d).transpose(0, 1).unsqueeze(0).contiguous()
    gate = torch.randn((m, h * d), dtype=torch.bfloat16)
    out_s5 = ref_hf8.cube_action_splitkv(
        q_bnsd, None, cache_hf8[0, 0, 0], cache_hf8[0, 1, 0],
        kv_scales[0, 0], kv_scales[0, 1], gate, seq_len=p_len, scales_5=scales_5[0],
    )
    out_q1 = ref_hf8.cube_action_splitkv(
        q_bnsd, None, cache_hf8[0, 0, 0], cache_hf8[0, 1, 0],
        kv_scales[0, 0], kv_scales[0, 1], gate, seq_len=p_len, q_scale=1.0,
    )
    assert torch.equal(out_s5, out_q1)


def test_cube_action_splitkv_out_scale_float_normalization(monkeypatch):
    import struct
    from xinfer.ops.backends.ascend import _aot as asc_aot, _native
    from xinfer.ops.backends.ascend.hif8 import matmul as hif8_mm, ops as hif8_ops

    torch.manual_seed(17)
    b, h, kv, l_cap, l_val, sq, d = 1, 8, 2, 8, 4, 2, 256
    q_src = torch.randn((sq, h, d), dtype=torch.bfloat16)
    k_src = torch.randn((l_cap, kv, d), dtype=torch.bfloat16)
    v_src = torch.randn((l_cap, kv, d), dtype=torch.bfloat16)
    gate = torch.randn((b * sq, h * d), dtype=torch.bfloat16)
    qq, qs = ref_hf8.quantize(q_src.reshape(sq, h * d), per_tensor=False)
    kq, ks = ref_hf8.quantize(k_src.reshape(l_cap, kv * d), per_tensor=True)
    vq, vs = ref_hf8.quantize(v_src.reshape(l_cap, kv * d), per_tensor=True)
    q_bnsd = qq.view(sq, h, d).transpose(0, 1).unsqueeze(0).contiguous()
    k_cache = kq.view(l_cap, kv, d).transpose(0, 1).unsqueeze(0).contiguous()
    v_cache = vq.view(l_cap, kv, d).transpose(0, 1).unsqueeze(0).contiguous()

    recorded_inv_bits = []

    def fake_launch(name, args, scalars):
        if name == "hf8_cube_gated_kvcache_action_scan64_d256":
            return True
        if name == "hf8_action_splitkv_reduce_gate_d256":
            _, out_hf8, out_scales, _, _, _ = args
            inv_bits = int(scalars[3])
            recorded_inv_bits.append(inv_bits)
            os_arg = None if inv_bits == 0 else (1.0 / struct.unpack("<f", struct.pack("<I", inv_bits))[0])
            ref_oq, ref_os = ref_hf8.cube_action_splitkv(
                q_bnsd, qs, k_cache, v_cache, ks, vs, gate, seq_len=l_val, emit_hf8=True, out_scale=os_arg,
            )
            out_hf8.copy_(ref_oq)
            if inv_bits == 0:
                out_scales.copy_(ref_os)
            return True
        return False

    monkeypatch.setattr(_native, "capturing", lambda dev: False)
    monkeypatch.setattr(asc_aot, "launch", fake_launch)

    ref_oq, ref_os = ref_hf8.cube_action_splitkv(
        q_bnsd, qs, k_cache, v_cache, ks, vs, gate, seq_len=l_val, emit_hf8=True, out_scale=0.25,
    )
    results = []
    for out_scale_arg in (0.25, torch.tensor(0.25), torch.tensor([0.25])):
        oq, os_out = hif8_ops.hifloat8_cube_action_splitkv(
            q_bnsd, qs, k_cache, v_cache, ks, vs, gate, seq_len=l_val, emit_hf8=True, out_scale=out_scale_arg,
        )
        assert oq.shape == (b * sq, h * d) and oq.dtype == torch.uint8
        assert os_out.shape == (1,) and os_out.dtype == torch.float32
        assert torch.equal(oq, ref_oq) and torch.equal(os_out, ref_os)
        results.append((oq, os_out))

    assert recorded_inv_bits == [hif8_mm.float_bits(4.0)] * 3
    for oq, os_out in results[1:]:
        assert torch.equal(oq, results[0][0]) and torch.equal(os_out, results[0][1])

    oq_dyn, os_dyn = hif8_ops.hifloat8_cube_action_splitkv(
        q_bnsd, qs, k_cache, v_cache, ks, vs, gate, seq_len=l_val, emit_hf8=True, out_scale=None,
    )
    assert recorded_inv_bits[-1] == 0 and os_dyn.shape == (b * sq,)
    ref_oq_dyn, ref_os_dyn = ref_hf8.cube_action_splitkv(
        q_bnsd, qs, k_cache, v_cache, ks, vs, gate, seq_len=l_val, emit_hf8=True, out_scale=None,
    )
    assert torch.equal(oq_dyn, ref_oq_dyn) and torch.equal(os_dyn, ref_os_dyn)


def test_masked_kv_excluded_from_scale_estimation(monkeypatch):
    from types import SimpleNamespace
    from xinfer.ops.backends.ascend import _native
    from xinfer.ops.backends.ascend.hif8 import attn as hif8_attn, ops as hif8_ops

    # 1. Exact reviewer repro for prefix_kvcache_attention with padding gap.
    q = torch.zeros((1, 1, 2, 4), dtype=torch.bfloat16)
    k = torch.zeros((1, 3, 2, 4), dtype=torch.bfloat16)
    prefix_len = torch.tensor([1], dtype=torch.int32)
    for pad in (0.0, 3.0, 100.0, float("nan"), float("inf")):
        v = torch.ones((1, 3, 2, 4), dtype=torch.bfloat16)
        v[:, 1] = pad
        out = ref_hf8.prefix_kvcache_attention(q, k, v, prefix_len, new_pos=2)
        assert torch.equal(out, torch.ones_like(out))

    # 2. reference.attention with boolean mask, additive -inf mask, non-square causal, and explicit scales.
    torch.manual_seed(23)
    q_ref = torch.randn((1, 4, 2, 8), dtype=torch.bfloat16)
    k_base = torch.randn((1, 2, 5, 8), dtype=torch.bfloat16)
    v_base = torch.randn((1, 2, 5, 8), dtype=torch.bfloat16)

    bool_mask = torch.tensor([[[[True, True, False, True, False], [True, False, False, True, False]]]])
    add_mask = torch.where(bool_mask, 0.0, float("-inf"))
    base_bool = ref_hf8.attention(q_ref, k_base, v_base, mask=bool_mask)
    base_add = ref_hf8.attention(q_ref, k_base, v_base, mask=add_mask)
    base_causal = ref_hf8.attention(q_ref, k_base, v_base, causal=True)
    base_explicit = ref_hf8.attention(q_ref, k_base, v_base, mask=bool_mask, k_scale=2.0, v_scale=2.0)
    assert not torch.equal(base_explicit, base_bool)

    for bad in (0.0, 50.0, float("nan"), float("inf")):
        k_mut = k_base.clone()
        v_mut = v_base.clone()
        k_mut[:, :, [2, 4]] = bad
        v_mut[:, :, [2, 4]] = bad
        assert torch.equal(ref_hf8.attention(q_ref, k_mut, v_mut, mask=bool_mask), base_bool)
        assert torch.equal(ref_hf8.attention(q_ref, k_mut, v_mut, mask=add_mask), base_add)
        assert torch.equal(
            ref_hf8.attention(q_ref, k_mut, v_mut, mask=bool_mask, k_scale=2.0, v_scale=2.0), base_explicit
        )

        k_causal = k_base.clone()
        v_causal = v_base.clone()
        k_causal[:, :, 2:] = bad
        v_causal[:, :, 2:] = bad
        assert torch.equal(ref_hf8.attention(q_ref, k_causal, v_causal, causal=True), base_causal)

    # 3. ascend/hif8/attn.py (_hifloat8_attention and Cube hifloat8_gated_kvcache_attention).
    def fake_qmm(x1, x2, scale, **kw):
        f1 = ref_hf8.dequantize(x1, torch.ones((1,), dtype=torch.float32))
        f2 = ref_hf8.dequantize(x2, torch.ones((1,), dtype=torch.float32))
        return ((f1 @ f2) * scale.float().reshape(1)).to(torch.bfloat16)

    monkeypatch.setattr(hif8_ops, "torch_npu", SimpleNamespace(hifloat8=object(), npu_quant_matmul=fake_qmm))
    monkeypatch.setattr(hif8_ops, "hifloat8_quantize", lambda t, scale=None, per_tensor=True: ref_hf8.quantize(
        t, scale=scale, per_tensor=per_tensor
    ))

    attn_base = hif8_attn._hifloat8_attention(q_ref, k_base, v_base, mask=bool_mask)
    for bad in (0.0, 50.0, float("nan"), float("inf")):
        k_mut = k_base.clone()
        v_mut = v_base.clone()
        k_mut[:, :, [2, 4]] = bad
        v_mut[:, :, [2, 4]] = bad
        assert torch.equal(hif8_attn._hifloat8_attention(q_ref, k_mut, v_mut, mask=bool_mask), attn_base)

    # Cube path of hifloat8_gated_kvcache_attention with gap + flash_mask hiding col 0.
    monkeypatch.setattr(_native, "enabled", lambda: True)
    monkeypatch.setattr(hif8_ops, "_has_aot_kernels", lambda names: True)
    captured_cube = []

    def fake_splitkv(
        q_q, q_rs, k_q, v_q, k_s, v_s, gate, *, seq_len, flash_mask=None, scale=None, q_scale=None,
        p_scale=None, emit_hf8=False,
    ):
        captured_cube.append((k_q.clone(), v_q.clone(), k_s.clone(), v_s.clone()))
        return ref_hf8.cube_action_splitkv(
            q_q, q_rs, k_q, v_q, k_s, v_s, gate,
            seq_len=seq_len, flash_mask=flash_mask, scale=scale, q_scale=q_scale, p_scale=p_scale, emit_hf8=emit_hf8,
        )

    monkeypatch.setattr(hif8_ops, "hifloat8_cube_action_splitkv", fake_splitkv)

    sq = 2
    qc = torch.randn((1, sq, 8, 256), dtype=torch.bfloat16)
    gate_c = torch.randn((1, sq, 2048), dtype=torch.bfloat16)
    fm = torch.tensor([[[[0, 0], [sq, 0], [sq, 0], [sq, 0], [sq, 0]]]], dtype=torch.int32)
    kc_base = torch.randn((1, 6, 2, 256), dtype=torch.bfloat16)
    vc_base = torch.randn((1, 6, 2, 256), dtype=torch.bfloat16)
    pl = torch.tensor([2], dtype=torch.int32)  # col 0 hidden by flash_mask; col 2 is gap (new_pos=3)

    cube_base = hif8_attn.hifloat8_gated_kvcache_attention.__wrapped__(
        qc, kc_base, vc_base, pl, 3, gate_c, flash_mask=fm,
    )
    base_cap = captured_cube[-1]
    for bad in (0.0, 100.0, float("nan"), float("inf")):
        kc_mut = kc_base.clone()
        vc_mut = vc_base.clone()
        kc_mut[:, [0, 2]] = bad
        vc_mut[:, [0, 2]] = bad
        out_mut = hif8_attn.hifloat8_gated_kvcache_attention.__wrapped__(
            qc, kc_mut, vc_mut, pl, 3, gate_c, flash_mask=fm,
        )
        assert torch.equal(out_mut, cube_base)
        for t_cur, t_ref in zip(captured_cube[-1], base_cap):
            assert torch.equal(t_cur, t_ref)


def test_adarms_quant_fallback_without_xc_adarms(monkeypatch):
    from xinfer.ops.backends.ascend import _native
    from xinfer.ops.backends.ascend.bf16 import norm as ascend_norm
    from xinfer.ops.backends.ascend.hif8 import ops as hif8_ops

    monkeypatch.setattr(_native, "enabled", lambda: False)
    monkeypatch.setattr(ascend_norm, "_adarms", None)
    monkeypatch.setattr(ascend_norm, "_double_adarmsnorm", None)
    monkeypatch.setattr(hif8_ops, "torch_npu", None)
    monkeypatch.setattr(hif8_ops, "hifloat8_quantize", hif8_ops.hifloat8_quantize.__wrapped__)

    torch.manual_seed(31)
    b, seq_l, d = 1, 16, 1024
    x = torch.randn((b, seq_l, d), dtype=torch.bfloat16)
    res = torch.randn((b, seq_l, d), dtype=torch.bfloat16)
    branch = torch.randn((b, seq_l, d), dtype=torch.bfloat16)
    branch_gate = torch.randn((b, 1, d), dtype=torch.bfloat16)
    mod1 = torch.randn((b, 3 * d), dtype=torch.float32)
    mod2 = torch.randn((b, 3 * d), dtype=torch.float32)
    eps = 1e-6
    scale = torch.tensor([0.25], dtype=torch.float32)

    q1, g1 = hif8_ops.hifloat8_modulated_rms_norm_quantize.__wrapped__(x, mod1, eps, scale=scale)
    ref_q1, ref_g1 = ref_hf8.modulated_rms_norm_quantize(x, mod1, eps, scale=scale, per_tensor=True)
    assert torch.equal(q1[0], ref_q1[0]) and torch.equal(q1[1], ref_q1[1]) and torch.equal(g1, ref_g1)

    q2, g2, s2 = hif8_ops.hifloat8_gated_residual_modulated_rms_norm_quantize.__wrapped__(
        res, branch, branch_gate, mod1, eps, scale=scale,
    )
    ref_q2, ref_g2, ref_s2 = ref_hf8.gated_residual_modulated_rms_norm_quantize(
        res, branch, branch_gate, mod1, eps, scale=scale, per_tensor=True,
    )
    assert torch.equal(q2[0], ref_q2[0]) and torch.equal(q2[1], ref_q2[1])
    assert torch.equal(g2, ref_g2) and torch.equal(s2, ref_s2)

    res_a, br_a = res.clone(), branch.clone()
    res_b, br_b = res.clone(), branch.clone()
    g3, q3 = hif8_ops.hifloat8_identity_layer_norms_quantize.__wrapped__(
        res_a, br_a, branch_gate, mod1, mod2, eps, scale=scale,
    )
    ref_g3, ref_q3 = ref_hf8.identity_layer_norms_quantize(
        res_b, br_b, branch_gate, mod1, mod2, eps, scale=scale, per_tensor=True,
    )
    assert torch.equal(g3, ref_g3) and torch.equal(q3[0], ref_q3[0]) and torch.equal(q3[1], ref_q3[1])
    assert torch.equal(res_a, res_b) and torch.equal(br_a, br_b)


def test_gdn_quant_out_fallback_reshapes_to_tokens_by_c(monkeypatch):
    from types import SimpleNamespace
    import torch.nn.functional as F
    from xinfer.ops.backends.ascend import _aot as asc_aot, _native
    from xinfer.ops.backends.ascend.bf16 import attn as asc_bf16_attn
    from xinfer.ops.backends.ascend.hif8 import matmul as hif8_mm

    torch.manual_seed(43)
    tokens, hk, hv, dk, dv = 4, 16, 16, 128, 128
    c = hv * dv
    qkv = torch.randn((1, tokens, 2 * hk * dk + c), dtype=torch.bfloat16)
    zba = torch.randn((1, tokens, hv * (dv + 2)), dtype=torch.bfloat16)
    conv_weight = torch.randn((2 * hk * dk + c, 4), dtype=torch.bfloat16)
    A_log = torch.randn((hv,), dtype=torch.float32)
    dt_bias = torch.randn((hv,), dtype=torch.float32)
    norm_weight = torch.randn((dv,), dtype=torch.bfloat16)
    eps = 1e-6

    core_out = torch.randn((tokens, hv, dv), dtype=torch.bfloat16)
    core_z = torch.randn((1, tokens, c), dtype=torch.bfloat16)

    monkeypatch.setattr(_native, "enabled", lambda: True)
    monkeypatch.setattr(_native, "capturing", lambda dev: False)
    monkeypatch.setattr(hif8_mm, "_cann_gdn_supported", lambda *a, **kw: True)
    monkeypatch.setattr(
        asc_bf16_attn,
        "_gated_delta_net",
        SimpleNamespace(_run_chunk_core=lambda *a, **kw: (core_out, core_z, tokens, hv, dv)),
        raising=False,
    )
    monkeypatch.setattr(asc_aot, "launch", lambda *a, **kw: False)

    dummy_ops = SimpleNamespace(
        hifloat8_quantize=lambda t, scale=None, per_tensor=True: ref_hf8.quantize(
            t, scale=scale, per_tensor=per_tensor
        )
    )
    scale = torch.tensor([0.25], dtype=torch.float32)
    q_out, s_out = hif8_mm.gdn_quant_out(
        dummy_ops, qkv, zba, conv_weight, A_log, dt_bias, norm_weight, hk, hv, dk, dv, eps, scale=scale,
    )
    assert q_out.shape == (tokens, c) and q_out.dtype == torch.uint8
    assert s_out.shape == (1,) and float(s_out.item()) == 0.25

    gate = F.silu(core_z.view(tokens, hv, dv).float())
    raw = core_out.reshape(-1, dv).float()
    normed = raw * torch.rsqrt(raw.pow(2).mean(dim=-1, keepdim=True) + eps)
    expected_in = (norm_weight * normed.to(qkv.dtype) * gate.reshape(-1, dv)).to(qkv.dtype).reshape(tokens, c)
    exp_q, exp_s = ref_hf8.quantize(expected_in, scale=scale, per_tensor=True)
    assert torch.equal(q_out, exp_q) and torch.equal(s_out, exp_s)
