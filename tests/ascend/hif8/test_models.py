"""Ascend 950DT tiny end-to-end model parity tests for Calibrated Per-Tensor Static HiF8."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from xinfer import ops
from xinfer.loader import SafetensorsCheckpoint
from xinfer.models.interface import StageBatch
from xinfer.models.wall_oss_0_5.model import WallOSS05
from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano
from xinfer.platforms import resolve_platform

torch_npu = pytest.importorskip("torch_npu")
if not (hasattr(torch, "npu") and torch.npu.is_available()):
    pytest.skip("Ascend NPU required", allow_module_level=True)

_MODELS_TEST_DIR = str(Path(__file__).resolve().parents[2] / "models")
if _MODELS_TEST_DIR not in sys.path:
    sys.path.insert(0, _MODELS_TEST_DIR)

from hif8_checkpoint import write_prequantized_hif8_checkpoint  # noqa: E402


def test_tiny_wall_oss_1_0_nano_hif8_npu_eager_vs_graph(tmp_path):
    from test_wall_oss_1_0_nano_tiny import ROWS, _inputs
    from wall_oss_1_0_nano_checkpoint import write_checkpoint
    from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.model import weight_mapping

    src = tmp_path / "bf16_nano"
    src.mkdir()
    write_checkpoint(src)
    torch.manual_seed(0)
    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(cpu_table):
        shell = WallOSS10Nano(WallOSS10NanoConfig.load(src), embedding_rows=ROWS, numerics="reference")
    tensors = {}
    for target, source in weight_mapping(shell).items():
        shape = dict(shell.named_parameters())[target].shape
        for name in source.keys:
            tensors.setdefault(name, torch.randn(shape) * 0.02)
    save_file(tensors, str(src / "model.safetensors"))

    dst = write_prequantized_hif8_checkpoint(
        src, tmp_path / "hif8_nano",
        groups={"vision": "hif8", "prefill": "hif8", "action": "hif8"},
        quantize_attention=True,
        exclude_substrings=(
            "embed_tokens", "pos_embed", "patch_embed", "layernorm_action", "norm_action",
            "action_processor.", "action_preprocessor.", "linear_attn.in_proj_b", "linear_attn.in_proj_a",
        ),
    )
    table = ops.registry.build_table(resolve_platform("npu:0"))
    with ops.use_ops(table):
        m = WallOSS10Nano.from_checkpoint(dst, device="npu:0", quantization="hif8")
    assert m.quantization == "hif8"

    inp_cpu = _inputs(m)
    inp = {k: (v.to("npu:0") if torch.is_tensor(v) else v) for k, v in inp_cpu.items()}

    def run_all():
        vis_out = {k: torch.empty(s.shape, dtype=s.dtype, device="npu:0")
                   for k, s in m.stage_outputs("vision", StageBatch("vision", 1, inp, {})).items()}
        m.encode_images(StageBatch("vision", 1, inp, vis_out))
        pre_in = {**inp, **vis_out}
        pre_out = {k: torch.empty(s.shape, dtype=s.dtype, device="npu:0")
                   for k, s in m.stage_outputs("prefill", StageBatch("prefill", 1, pre_in, {})).items()}
        m.prefill(StageBatch("prefill", 1, pre_in, pre_out))
        act_in = {**inp, **pre_out}
        act_out = {k: torch.empty(s.shape, dtype=s.dtype, device="npu:0")
                   for k, s in m.stage_outputs("action", StageBatch("action", 1, act_in, {})).items()}
        m.denoise(StageBatch("action", 1, act_in, act_out))
        return act_out["predict_action_norm"]

    s = torch.npu.Stream()
    with torch.no_grad(), ops.use_ops(table):
        with torch.npu.stream(s):
            y_eager = run_all().clone()
        s.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=s):
            y_graph = run_all()
        with torch.npu.stream(s):
            g.replay()
        s.synchronize()
    assert torch.isfinite(y_eager).all()
    assert torch.equal(y_graph, y_eager)


def test_tiny_wall_oss_0_5_hif8_npu_forward(tmp_path):
    from test_wall_oss_0_5_tiny import D, H, ROWS, _config
    from xinfer.models.wall_oss_0_5.config import WallOSS05Config
    from xinfer.models.wall_oss_0_5.model import weight_mapping

    src = tmp_path / "bf16_05"
    src.mkdir()
    _config(src)
    torch.manual_seed(0)
    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(cpu_table):
        shell = WallOSS05(WallOSS05Config.load(src), src, embedding_rows=ROWS, numerics="reference")
    targets = dict(shell.named_parameters())
    tensors = {}
    for name, source in weight_mapping(shell).items():
        shape = tuple(targets[name].shape)
        if source.keys[0] == "visual.patch_embed.proj.weight":
            shape = (shape[0], 3, 2, 14, 14)
        tensors[source.keys[0]] = torch.randn(shape) * 0.2
    tensors["model.embed_tokens.weight"] = torch.randn(ROWS, 64) * 0.2
    save_file(tensors, str(src / "model.safetensors"))
    torch.save({"min.ex_normal": torch.randn(H, D), "delta.ex_normal": torch.rand(H, D) + 0.5},
               src / "normalizer_action.pth")

    dst = write_prequantized_hif8_checkpoint(
        src, tmp_path / "hif8_05",
        groups={"vision.blocks": "hif8", "vision.merger": "hif8", "prefill": "hif8", "action": "hif8"},
        quantize_attention=False,
        exclude_substrings=(
            "embed_tokens", "pos_embed", "patch_embed", "layernorm_action", "norm_action",
            "action_processor.", "action_preprocessor.", "linear_attn.in_proj_b", "linear_attn.in_proj_a",
        ),
    )
    table = ops.registry.build_table(resolve_platform("npu:0"))
    with ops.use_ops(table):
        m = WallOSS05.from_checkpoint(dst, device="npu:0", quantization="hif8", processing={"prompt_bucket": 0})
    assert m.quantization == "hif8"
    assert m.vision._blocks_quant.fmt == "hif8"
    assert m.prefill_stack._quant.fmt == "hif8"
    assert m.action._quant.fmt == "hif8"


def _write_tiny_nano_tokenizer(root: Path) -> None:
    """Write a tiny WordLevel tokenizer.json whose added-token IDs match the Wall-X training IDs."""
    from tokenizers import Tokenizer, models, pre_tokenizers

    from xinfer.models.wall_oss_1_0_nano.config import PROPRI_TOKEN_ID

    vocab = {"<unk>": 0}
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:.,- ":
        if ch not in vocab:
            vocab[ch] = len(vocab)
    special = ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>", "<|im_start|>", "<|im_end|>")
    for s in special:
        if s not in vocab:
            vocab[s] = len(vocab)
    while len(vocab) < PROPRI_TOKEN_ID:
        vocab[f"f{len(vocab)}"] = len(vocab)
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(list(special))
    (root / "tokenizer.json").write_text(tok.to_str(), encoding="utf-8")
    (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    cj_path = root / "config.json"
    cj = json.loads(cj_path.read_text(encoding="utf-8"))
    cj["image_token_id"] = tok.token_to_id("<|image_pad|>")
    cj["vision_start_token_id"] = tok.token_to_id("<|vision_start|>")
    cj["vision_end_token_id"] = tok.token_to_id("<|vision_end|>")
    cj_path.write_text(json.dumps(cj), encoding="utf-8")


def _nano_wire_observation(seed: int, *, horizon: int, dim: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "views": {
            "camera_front": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
            "camera_left": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
            "camera_right": rng.integers(0, 256, (64, 64, 3), dtype=np.uint8),
        },
        "instruction": f"pick up the cup {seed}",
        "state": {
            "follow_left_position": [0.1, 0.2, 0.3],
            "follow_left_rotation": [0.0, 0.1, 0.0],
            "follow_left_gripper": [0.5],
            "follow_right_position": [0.2, 0.1, 0.3],
            "follow_right_rotation": [0.0, 0.0, 0.1],
            "follow_right_gripper": [0.4],
        },
        "init_noise": rng.standard_normal((horizon, dim)).astype(np.float32),
    }


def _count_non_placeholder_scales(values: list[float], placeholder: float = 0.1) -> int:
    return sum(not np.isclose(v, placeholder, rtol=1e-6, atol=1e-7) for v in values)


def test_real_exporter_prequantized_checkpoint_end_to_end(tmp_path, monkeypatch):
    """Export via tools/quantize_hif8.py main and load through WallOSS10Nano.from_checkpoint on NPU."""
    from wall_oss_1_0_nano_checkpoint import write_checkpoint
    from xinfer.engine.executor import run_stage
    from xinfer.frontend.protocol import packb
    from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.model import weight_mapping
    from xinfer.models.wallx.optimized import q_k_v_gate

    src = tmp_path / "bf16_nano_real"
    src.mkdir()
    write_checkpoint(src)
    _write_tiny_nano_tokenizer(src)
    cfg = WallOSS10NanoConfig.load(src)

    torch.manual_seed(0)
    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(cpu_table):
        shell = WallOSS10Nano(cfg, embedding_rows=1024, numerics="reference")
    named_params = dict(shell.named_parameters())
    tensors = {}
    for target, source in weight_mapping(shell).items():
        shape = named_params[target].shape
        for name in source.keys:
            tensors.setdefault(name, torch.randn(shape) * 0.02)
    save_file(tensors, str(src / "model.safetensors"))

    tool_path = Path(__file__).resolve().parents[3] / "tools" / "quantize_hif8.py"
    spec = importlib.util.spec_from_file_location("quantize_hif8_e2e_test", tool_path)
    assert spec is not None and spec.loader is not None
    qtool = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, qtool)
    spec.loader.exec_module(qtool)

    calib_path = tmp_path / "calib.msgpack"
    calib_obs = [_nano_wire_observation(s, horizon=cfg.action_horizon, dim=cfg.action_dim) for s in (101, 202, 303)]
    calib_path.write_bytes(packb(calib_obs))

    out_dir = tmp_path / "exported_hif8"
    rc = qtool.main([
        "--model", "wall-oss-1.0-nano", "--checkpoint", str(src), "--output", str(out_dir),
        "--requests", str(calib_path), "--num-samples", "3", "--device", "npu:0",
    ])
    assert rc == 0

    qcfg = json.loads((out_dir / "quantization_config.json").read_text(encoding="utf-8"))
    assert qcfg["schema_version"] == 1 and qcfg["quant_method"] == "hif8"
    assert qcfg["strategy"] == "calibrated_per_tensor_static" and qcfg["quantize_attention"] is True
    qkeys = qcfg["quantized_keys"]
    assert qkeys

    exported = SafetensorsCheckpoint(out_dir)
    exp_keys = set(exported.keys())
    act_values = [float(exported.get(f"{k}.act_scale").item()) for k in qkeys]
    assert all(np.isfinite(act_values)) and all(v > 0.0 for v in act_values)
    # Real calibrated scales come from activation statistics, not the synthetic fixtures' fixed 0.1 scale.
    assert _count_non_placeholder_scales(act_values) >= max(1, len(act_values) // 2)
    all_placeholders = [float(torch.tensor([0.1], dtype=torch.float32).item())] * len(act_values)
    assert _count_non_placeholder_scales(all_placeholders) == 0

    table = ops.registry.build_table(resolve_platform("npu:0"))
    with ops.use_ops(table):
        m = WallOSS10Nano.from_checkpoint(out_dir, device="npu:0", quantization="hif8")
    assert m.quantization == "hif8"
    assert m.load_report.unused_keys == ()
    assert m.prefill_stack.quant == "hif8" and m.action.quant == "hif8"

    # Joint shared weight_scale / act_scale for runtime-fused GDN qkv_z, prefill QKV, and action QKV groups.
    lm = "model.language_model.layers"
    full_idx = [i for i, kind in enumerate(cfg.model.layer_types) if kind == "full_attention"]
    lin_idx = [i for i, kind in enumerate(cfg.model.layer_types) if kind == "linear_attention"]
    assert full_idx and lin_idx

    for i in lin_idx:
        k_qkv, k_z = f"{lm}.{i}.linear_attn.in_proj_qkv.weight", f"{lm}.{i}.linear_attn.in_proj_z.weight"
        assert k_qkv in qkeys and k_z in qkeys
        ws_qkv, ws_z = exported.get(f"{k_qkv}.weight_scale"), exported.get(f"{k_z}.weight_scale")
        as_qkv, as_z = exported.get(f"{k_qkv}.act_scale"), exported.get(f"{k_z}.act_scale")
        assert torch.equal(ws_qkv, ws_z) and torch.equal(as_qkv, as_z)
        layer = m.prefill_stack.layers[i]
        expected_q = torch.cat(
            [exported.get(f"{k_qkv}.weight_q"), exported.get(f"{k_z}.weight_q")], dim=0
        ).to(layer.qkv_z_q.device)
        assert torch.equal(layer.qkv_z_q, expected_q)
        assert torch.equal(layer.qkv_z_scales.cpu(), ws_qkv)
        assert torch.equal(layer.qkv_z_act_scale.cpu(), as_qkv)

    heads = cfg.model.num_attention_heads
    for i in full_idx:
        attn = f"{lm}.{i}.self_attn"
        pre_keys = [f"{attn}.{p}.weight" for p in ("q_proj", "k_proj", "v_proj")]
        assert all(k in qkeys for k in pre_keys)
        wss = [exported.get(f"{k}.weight_scale") for k in pre_keys]
        ass = [exported.get(f"{k}.act_scale") for k in pre_keys]
        assert torch.equal(wss[0], wss[1]) and torch.equal(wss[0], wss[2])
        assert torch.equal(ass[0], ass[1]) and torch.equal(ass[0], ass[2])
        pl = m.prefill_stack.layers[i]
        expected_pre_q = torch.cat(
            [exported.get(f"{k}.weight_q") for k in pre_keys], dim=0
        ).to(pl.qkv_q.device)
        assert torch.equal(pl.qkv_q, expected_pre_q)
        assert torch.equal(pl.qkv_scales.cpu(), wss[0])
        assert torch.equal(pl.qkv_act_scale.cpu(), ass[0])

        act_keys = [f"{attn}.{p}.weight" for p in ("q_proj_action", "k_proj_action", "v_proj_action")]
        assert all(k in qkeys for k in act_keys)
        aws = [exported.get(f"{k}.weight_scale") for k in act_keys]
        aas = [exported.get(f"{k}.act_scale") for k in act_keys]
        assert torch.equal(aws[0], aws[1]) and torch.equal(aws[0], aws[2])
        assert torch.equal(aas[0], aas[1]) and torch.equal(aas[0], aas[2])
        al = m.action.layers[i]
        wq, wk, wv = (exported.get(f"{k}.weight_q") for k in act_keys)
        expected_act_q = q_k_v_gate(wq, wk, wv, heads).to(al.qkv_q.device)
        assert torch.equal(al.qkv_q, expected_act_q)
        assert torch.equal(al.qkv_scales.cpu(), aws[0])
        assert torch.equal(al.qkv_act_scale.cpu(), aas[0])

    # Non-target exclusions (flow_head, embed_tokens, GDN in_proj_a/b, vision patch_embed) stay unquantized.
    w1_src = "model.action_processor.w1.weight"
    assert w1_src not in qkeys and f"{w1_src}.weight_q" not in exp_keys and w1_src in exp_keys
    assert torch.equal(exported.get(w1_src), tensors[w1_src])
    assert hasattr(m.flow_head.w1, "weight") and not hasattr(m.flow_head.w1, "weight_q")
    assert torch.equal(m.flow_head.w1.weight.detach().cpu(), tensors[w1_src].to(m.flow_head.w1.weight.dtype))
    for excluded in (
        "model.language_model.embed_tokens.weight",
        "model.visual.patch_embed.proj.weight",
        f"{lm}.0.linear_attn.in_proj_a.weight",
        f"{lm}.0.linear_attn.in_proj_b.weight",
    ):
        assert excluded not in qkeys and f"{excluded}.weight_q" not in exp_keys and excluded in exp_keys

    obs_eval = _nano_wire_observation(999, horizon=cfg.action_horizon, dim=cfg.action_dim)
    proc = m.input_processor()
    try:
        pr = proc(obs_eval)
    finally:
        if hasattr(proc, "close"):
            proc.close()
    dev_in = {k: (v.to("npu:0") if torch.is_tensor(v) else v) for k, v in pr.tensors.items()}
    with torch.no_grad(), ops.use_ops(table):
        cur = dev_in
        for stage in ("vision", "prefill", "action"):
            cur = {**cur, **run_stage(m, stage, cur, "npu:0")}
    y = cur["predict_action_norm"]
    assert y.shape == (1, cfg.action_horizon, cfg.action_dim) and torch.isfinite(y).all()
    assert float(y.norm()) > 0.0

    # Prequantized config auto-detection (quantization omitted) and legacy alias resolution.
    with ops.use_ops(table):
        m_auto = WallOSS10Nano.from_checkpoint(out_dir, device="npu:0")
        m_alias = WallOSS10Nano.from_checkpoint(out_dir, device="npu:0", quantization="hifloat8")
    assert m_auto.quantization == "hif8" and m_auto.load_report.unused_keys == ()
    assert m_alias.quantization == "hif8"
