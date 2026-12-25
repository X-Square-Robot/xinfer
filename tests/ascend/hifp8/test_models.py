"""Ascend 950DT tiny end-to-end model parity tests for Calibrated Per-Tensor Static HiFP8."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from xinfer import ops
from xinfer.loader import SafetensorsCheckpoint
from xinfer.models.interface import StageBatch
from xinfer.models.wall_oss_0_5.model import WallOSS05
from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.platforms import resolve_platform

torch_npu = pytest.importorskip("torch_npu")
if not (hasattr(torch, "npu") and torch.npu.is_available()):
    pytest.skip("Ascend NPU required", allow_module_level=True)

_MODELS_TEST_DIR = str(Path(__file__).resolve().parents[2] / "models")
if _MODELS_TEST_DIR not in sys.path:
    sys.path.insert(0, _MODELS_TEST_DIR)


def _export_tiny_hifp8(src_dir: Path, dst_dir: Path, *, groups: dict[str, str], quantize_attention: bool) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if p.is_file() and p.name != "model.safetensors":
            (dst_dir / p.name).write_bytes(p.read_bytes())
    raw = SafetensorsCheckpoint(src_dir)
    tensors, quantized_keys = {}, []
    for k in raw.keys():
        t = raw.get(k)
        skip = (
            t.ndim != 2 or not k.endswith(".weight")
            or "embed_tokens" in k or "pos_embed" in k or "patch_embed" in k
            or "layernorm_action" in k or "norm_action" in k
            or "action_processor." in k or "action_preprocessor." in k
            or "linear_attn.in_proj_b" in k or "linear_attn.in_proj_a" in k
        )
        if not skip:
            q, s = ref_hf8.quantize_weight(t.to(torch.bfloat16), mode="mse")
            tensors[f"{k}.weight_q"] = q
            tensors[f"{k}.weight_scale"] = s
            tensors[f"{k}.act_scale"] = torch.tensor([0.1], dtype=torch.float32)
            quantized_keys.append(k)
        else:
            tensors[k] = t
    save_file(tensors, str(dst_dir / "model.safetensors"))
    qcfg = {
        "schema_version": 1,
        "quant_method": "hifp8",
        "strategy": "calibrated_per_tensor_static",
        "quantize_attention": quantize_attention,
        "groups": groups,
        "quantized_keys": quantized_keys,
    }
    (dst_dir / "quantization_config.json").write_text(json.dumps(qcfg), encoding="utf-8")
    return dst_dir


def test_tiny_wall_oss_1_0_nano_hifp8_npu_eager_vs_graph(tmp_path):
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

    dst = _export_tiny_hifp8(
        src, tmp_path / "hifp8_nano",
        groups={"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"},
        quantize_attention=True,
    )
    table = ops.registry.build_table(resolve_platform("npu:0"))
    with ops.use_ops(table):
        m = WallOSS10Nano.from_checkpoint(dst, device="npu:0", quantization="hifp8")
    assert m.quantization == "hifp8"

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


def test_tiny_wall_oss_0_5_hifp8_npu_forward(tmp_path):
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

    dst = _export_tiny_hifp8(
        src, tmp_path / "hifp8_05",
        groups={"vision.blocks": "hifp8", "vision.merger": "hifp8", "prefill": "hifp8", "action": "hifp8"},
        quantize_attention=False,
    )
    table = ops.registry.build_table(resolve_platform("npu:0"))
    with ops.use_ops(table):
        m = WallOSS05.from_checkpoint(dst, device="npu:0", quantization="hifp8", processing={"prompt_bucket": 0})
    assert m.quantization == "hifp8"
    assert m.vision._blocks_quant.fmt == "hifp8"
    assert m.prefill_stack._quant.fmt == "hifp8"
    assert m.action._quant.fmt == "hifp8"
