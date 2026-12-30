"""Ascend 950DT NPU regressions for OpTable dispatch of HiFP8 attention and 0.5 QKV split."""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml
from safetensors.torch import save_file

from xinfer import ops
from xinfer.models.interface import StageBatch
from xinfer.models.layers.vision.qwen2_5_vit import vision_layout
from xinfer.models.wall_oss_0_5.config import WallOSS05Config
from xinfer.models.wall_oss_0_5.model import WallOSS05, vision_config, weight_mapping as oss05_weight_mapping
from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano, weight_mapping as nano_weight_mapping
from xinfer.models.wall_oss_1_0_nano.optimized import OPTIMIZED_STAGE_OPS
from xinfer.models.wallx.optimized import PREFILL_STAGE_OPS
from xinfer.ops.backends.ascend import _aot
from xinfer.platforms import resolve_platform

torch_npu = pytest.importorskip("torch_npu")
if not (hasattr(torch, "npu") and torch.npu.is_available()):
    pytest.skip("Ascend NPU required", allow_module_level=True)

_MODELS_DIR = str(Path(__file__).resolve().parents[2] / "models")
if _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)

from hifp8_checkpoint import write_prequantized_hifp8_checkpoint  # noqa: E402
from test_wall_oss_0_5_tiny import AGENT as OSS05_AGENT, DOF as OSS05_DOF  # noqa: E402
from test_wall_oss_1_0_nano_tiny import ROWS, _inputs  # noqa: E402
from wall_oss_1_0_nano_checkpoint import D as D_ACT, H as H_ACT, write_checkpoint  # noqa: E402

DEVICE = "npu:0"
LAYER_TYPES = ["full_attention", "linear_attention", "full_attention"]
NANO_EXCLUDES = (
    "embed_tokens", "pos_embed", "patch_embed", "layernorm_action", "norm_action",
    "action_processor.", "action_preprocessor.", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "dense",
)
OSS05_EXCLUDES = ("model.embed_tokens.weight", "visual.patch_embed.proj.weight", "action_preprocessor.")


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


@contextmanager
def _spy_aot():
    launches, orig = [], _aot.launch

    def spy(name, *a, **kw):
        launches.append(name)
        return orig(name, *a, **kw)

    with patch.object(_aot, "launch", spy):
        yield launches


def _nano_ckpts(base: Path, *, heads: int, kv: int, head_dim: int, hidden: int) -> tuple[Path, Path]:
    src = base / "bf16"
    src.mkdir(parents=True, exist_ok=True)
    write_checkpoint(src)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    rot_half = (head_dim // 4) // 2
    cfg["text_config"].update(
        hidden_size=hidden, intermediate_size=max(128, hidden // 2),
        num_attention_heads=heads, num_key_value_heads=kv, head_dim=head_dim, layer_types=list(LAYER_TYPES),
    )
    cfg["text_config"]["rope_parameters"]["mrope_section"] = [rot_half // 2, rot_half - rot_half // 2, 0]
    cfg["vision_config"]["out_hidden_size"] = hidden
    cfg["vla_config"].update(dim_inputs=[hidden, 64], action_hidden_size=64,
                             adarms_cond_dim=64, action_mlp_intermediate_size=128)
    (src / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    torch.manual_seed(0)
    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        shell = WallOSS10Nano(WallOSS10Nano.config_class.load(src), embedding_rows=ROWS, numerics="reference")
    save_file({n: torch.randn(dict(shell.named_parameters())[t].shape) * 0.02
               for t, s in nano_weight_mapping(shell).items() for n in s.keys}, str(src / "model.safetensors"))
    hf8 = write_prequantized_hifp8_checkpoint(
        src, base / "hf8", groups={"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"},
        quantize_attention=True, exclude_substrings=NANO_EXCLUDES,
    )
    return src, hf8


@pytest.fixture(scope="module")
def nano_cube_dirs(tmp_path_factory):
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return _nano_ckpts(tmp_path_factory.mktemp("nano-cube-npu"), heads=8, kv=2, head_dim=256, hidden=256)


def _run_nano(model):
    inp = {k: (v.to(DEVICE) if torch.is_tensor(v) else v) for k, v in _inputs(model).items()}
    for stage in ("vision", "prefill", "action"):
        with torch.no_grad():
            specs = model.stage_outputs(stage, StageBatch(stage, 1, inp, {}))
            out = {n: torch.empty(s.shape, dtype=s.dtype, device=DEVICE) for n, s in specs.items()}
            getattr(model, model.stage_graph[stage].method)(StageBatch(stage, 1, inp, out))
        inp.update(out)
    return inp


def test_bf16_prefill_and_action_with_declared_stage_ops_only_npu(nano_cube_dirs):
    src, _ = nano_cube_dirs
    full = ops.registry.build_table(resolve_platform(DEVICE))
    with ops.use_ops(full):
        model = WallOSS10Nano.from_checkpoint(src, device=DEVICE, numerics="optimized")
    full_out = _run_nano(model)
    model.prefill_stack.ops = ops.OpTable(DEVICE, {n: full.selection(n) for n in PREFILL_STAGE_OPS})
    model.action.ops = ops.OpTable(DEVICE, {n: full.selection(n) for n in OPTIMIZED_STAGE_OPS["action"]})
    sub_out = _run_nano(model)
    torch.testing.assert_close(sub_out["prompt_kv"], full_out["prompt_kv"])
    torch.testing.assert_close(sub_out["predict_action_norm"], full_out["predict_action_norm"])


def test_hifp8_cube_attention_and_reference_pin_npu(nano_cube_dirs):
    _, hf8 = nano_cube_dirs
    plat = resolve_platform(DEVICE)
    table = ops.registry.build_table(plat)
    rec = []
    wrap = lambda i: lambda *a, **kw: (rec.append((i.op, i.backend)), i.function(*a, **kw))[1]  # noqa: E731
    with _spy_aot() as launches, ops.use_ops(table.wrapped(wrap)):
        m_def = WallOSS10Nano.from_checkpoint(hf8, device=DEVICE, quantization="hifp8")
        out_def = _run_nano(m_def)
    steps, full_layers = m_def.config.num_steps, len(m_def.config.model.full_attention_layers)
    assert launches.count("hf8_cube_causal_prefill_d256") == 1
    assert launches.count("hf8_cube_gated_kvcache_action_scan64_d256") == steps * full_layers
    assert launches.count("hf8_action_splitkv_reduce_gate_d256") == steps * full_layers
    assert rec.count(("hifloat8_qkv_norm_rope_prefill_hf8", "ascend")) == full_layers
    assert rec.count(("hifloat8_cube_prefill_causal", "ascend")) == 1
    assert rec.count(("hifloat8_qkv_norm_rope_kvcache_hf8", "ascend")) == steps * full_layers
    assert rec.count(("hifloat8_cube_action_splitkv", "ascend")) == steps * full_layers
    assert all(op != "hifloat8_qkv_rope_epilogue" for op, _ in rec)
    assert torch.isfinite(out_def["predict_action_norm"]).all()

    pin = ops.registry.build_table(plat, backends={
        "hifloat8_gated_causal_attention": "reference", "hifloat8_gated_kvcache_attention": "reference",
    })
    rec.clear()
    with _spy_aot() as pin_launches, ops.use_ops(pin.wrapped(wrap)):
        out_pin = _run_nano(WallOSS10Nano.from_checkpoint(hf8, device=DEVICE, quantization="hifp8"))
    assert not any(n.startswith("hf8_cube_") or n == "hf8_action_splitkv_reduce_gate_d256" for n in pin_launches)
    assert rec.count(("hifloat8_gated_causal_attention", "reference")) == 1
    assert rec.count(("hifloat8_gated_kvcache_attention", "reference")) == steps * full_layers
    assert rec.count(("hifloat8_qkv_norm_rope_kvcache", "ascend")) == (1 + steps) * full_layers
    assert _rel_l2(out_pin["predict_action_norm"].cpu(), out_def["predict_action_norm"].cpu()) < 0.08


def test_hifp8_non_256_head_dim_skips_cube_prefill_npu(tmp_path):
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    _, hf8 = _nano_ckpts(tmp_path, heads=4, kv=2, head_dim=64, hidden=256)
    table = ops.registry.build_table(resolve_platform(DEVICE))
    rec = []
    wrap = lambda i: lambda *a, **kw: (rec.append((i.op, i.backend)), i.function(*a, **kw))[1]  # noqa: E731
    with _spy_aot() as launches, ops.use_ops(table.wrapped(wrap)):
        m = WallOSS10Nano.from_checkpoint(hf8, device=DEVICE, quantization="hifp8")
        out = _run_nano(m)
    assert not any(n.startswith("hf8_cube_") for n in launches)
    assert all(op not in ("hifloat8_cube_prefill_causal", "hifloat8_qkv_norm_rope_prefill_hf8") for op, _ in rec)
    assert rec.count(("hifloat8_qkv_norm_rope_kvcache", "ascend")) >= len(m.config.model.full_attention_layers)
    assert rec.count(("hifloat8_gated_causal_attention", "ascend")) == 1
    assert torch.isfinite(out["prompt_kv"]).all() and torch.isfinite(out["predict_action_norm"]).all()


def _oss05_src(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cj = {
        "model_type": "qwen2_5_vl", "num_experts": 2, "attention_moe": True, "mlp_moe": True, "norm_moe": True,
        "hidden_act": "silu", "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
        "rope_scaling": {"type": "mrope", "mrope_section": [8, 12, 12]}, "vocab_size": ROWS,
        "image_token_id": 250, "vision_start_token_id": 251, "vision_end_token_id": 252,
        "experts": [{"hidden_size": 256, "intermediate_size": 512}, {"hidden_size": 256, "intermediate_size": 256}],
        "vision_config": {"depth": 2, "hidden_size": 256, "intermediate_size": 512, "num_heads": 4,
                          "in_chans": 3, "patch_size": 14, "temporal_patch_size": 2, "spatial_merge_size": 2,
                          "window_size": 112, "out_hidden_size": 256, "fullatt_block_indexes": [1],
                          "hidden_act": "silu"},
    }
    cy = {"model_type": "qwen2_5", "dof_config": OSS05_DOF, "agent_pos_config": OSS05_AGENT,
          "use_state_string_representation": True, "use_per_token_tau": True, "rtc_rope_gap": 10,
          "rtc_train": {"max_delay": 8}, "data": {"action_horizon_flow": H_ACT, "resolution": {}}}
    (root / "config.json").write_text(json.dumps(cj))
    (root / "config.yml").write_text(yaml.safe_dump(cy))
    torch.manual_seed(0)
    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        shell = WallOSS05(WallOSS05Config.load(root), root, embedding_rows=ROWS, numerics="reference")
    targets = dict(shell.named_parameters())
    tensors = {}
    for n, s in oss05_weight_mapping(shell).items():
        k = s.keys[0]
        shape = (targets[n].shape[0], 3, 2, 14, 14) if "patch_embed" in k else tuple(targets[n].shape)
        tensors[k] = torch.randn(shape) * 0.05
    tensors["model.embed_tokens.weight"] = torch.randn(ROWS, 256) * 0.05
    save_file(tensors, str(root / "model.safetensors"))
    torch.save({"min.ex_normal": torch.randn(H_ACT, D_ACT), "delta.ex_normal": torch.rand(H_ACT, D_ACT) + 0.5},
               root / "normalizer_action.pth")
    return root


@pytest.mark.parametrize("fmt", ["mxfp8", "hifp8"])
def test_oss05_vision_split_dispatch_npu(tmp_path, fmt):
    src = _oss05_src(tmp_path / "bf16")
    ckpt = src if fmt == "mxfp8" else write_prequantized_hifp8_checkpoint(
        src, tmp_path / "hf8",
        groups={"vision.blocks": "hifp8", "vision.merger": "hifp8", "prefill": "hifp8", "action": "hifp8"},
        quantize_attention=False, exclude_substrings=OSS05_EXCLUDES,
    )
    split_op = "mxfp8_qkv_rope_split" if fmt == "mxfp8" else "hifloat8_qkv_rope_split"
    epi_op = "mxfp8_qkv_rope_epilogue" if fmt == "mxfp8" else "hifloat8_qkv_rope_epilogue"
    full = ops.registry.build_table(resolve_platform(DEVICE))
    assert not hasattr(full.selection(epi_op).function, "split")

    rec = []
    with ops.use_ops(full.wrapped(lambda i: lambda *a, **kw: (rec.append(i.op), i.function(*a, **kw))[1])):
        m = WallOSS05.from_checkpoint(ckpt, device=DEVICE, processing={"prompt_bucket": 0}, quantization=fmt)
    lay = {k: (v.to(DEVICE) if torch.is_tensor(v) else v)
           for k, v in vision_layout([(1, 4, 4)], vision_config(m.config)).items()}
    pv = torch.randn(16, m.vision.config.in_features, device=DEVICE)
    with torch.no_grad():
        out_def = m.vision(pv, lay)
    assert rec.count(split_op) == 2 and rec.count(epi_op) == 0
    assert split_op in m.capabilities().stage_ops["vision"]

    sel, calls = dict(full._selections), [0]
    orig_split = sel[split_op]
    sel[split_op] = replace(orig_split, function=wraps(orig_split.function)(
        lambda *a, **kw: (calls.__setitem__(0, calls[0] + 1), orig_split.function(*a, **kw))[1]
    ))
    with ops.use_ops(ops.OpTable(full.platform_name, sel)):
        m_spy = WallOSS05.from_checkpoint(ckpt, device=DEVICE, processing={"prompt_bucket": 0}, quantization=fmt)
    with torch.no_grad():
        out_spy = m_spy.vision(pv, lay)
    assert calls[0] == 2 and torch.allclose(out_spy.float(), out_def.float(), rtol=1e-3, atol=1e-3)
