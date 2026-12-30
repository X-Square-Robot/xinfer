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

from hifp8_checkpoint import write_prequantized_hifp8_checkpoint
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
    hf8 = write_prequantized_hifp8_checkpoint(
        src, base / "hf8", groups={"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"},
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
    hf8 = write_prequantized_hifp8_checkpoint(
        src, base / "hf8",
        groups={"vision.blocks": "hifp8", "vision.merger": "hifp8", "prefill": "hifp8", "action": "hifp8"},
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


def test_hifp8_prefill_and_action_pin_reference_attention_with_accelerated_qkv(nano_checkpoints):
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
            quantization={"options": {"hifp8": {"allow_cpu": True, "quantize_attention": True}}},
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


@pytest.mark.parametrize("fmt", ["mxfp8", "hifp8"])
def test_oss05_vision_split_selection_and_packed_fallback(oss05_checkpoints, fmt):
    from xinfer.models.layers.vision.qwen2_5_vit import vision_layout
    from xinfer.ops.backends.ascend.mxfp8 import mxfp8_qkv_rope_epilogue as asc_mx_ep

    assert not hasattr(asc_mx_ep, "split")
    src, hf8 = oss05_checkpoints
    split_op, epi_op = (f"{'mxfp8' if fmt == 'mxfp8' else 'hifloat8'}_qkv_rope_split",
                        f"{'mxfp8' if fmt == 'mxfp8' else 'hifloat8'}_qkv_rope_epilogue")
    quant_arg = (QuantConfig(groups={"vision.blocks": "mxfp8"}) if fmt == "mxfp8"
                 else {"options": {"hifp8": {"allow_cpu": True}}})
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
