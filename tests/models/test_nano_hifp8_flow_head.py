"""Flow-head loading contract for WALL-OSS-1.0-Nano HiFP8 (CPU, no calibrate_and_export)."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from xinfer import ops
from xinfer.loader import SafetensorsCheckpoint, Source, load_mapped
from xinfer.loader.hifp8 import prepare_prequantized_targets
from xinfer.models.layers.basic import Linear
from xinfer.models.wall_oss_1_0_nano.model import FlowHead, WallOSS10Nano, weight_mapping
from xinfer.models.wall_oss_1_0_nano.optimized import OptimizedAction
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.platforms import resolve_platform

from hifp8_checkpoint import write_prequantized_hifp8_checkpoint
from test_wall_oss_1_0_nano_tiny import ROWS, _inputs, _sample
from wall_oss_1_0_nano_checkpoint import D, H, write_checkpoint

FLOW_LINEARS = ("w1", "time_mlp_in", "time_mlp_out", "action_proj_back")
EXCLUDES = (
    "embed_tokens", "pos_embed", "patch_embed", "layernorm_action", "norm_action",
    "action_processor.", "action_preprocessor.", "flow_head.", "action_head.",
    "linear_attn.in_proj_a", "linear_attn.in_proj_b", "dense",
)


@pytest.fixture(scope="module")
def nano_hifp8_ckpt(tmp_path_factory):
    base = tmp_path_factory.mktemp("nano-flow-head")
    src = base / "bf16"
    src.mkdir()
    write_checkpoint(src)
    torch.manual_seed(0)
    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        shell = WallOSS10Nano(WallOSS10Nano.config_class.load(src), embedding_rows=ROWS, numerics="reference")
    tensors = {}
    for target, source in weight_mapping(shell).items():
        shape = dict(shell.named_parameters())[target].shape
        for name in source.keys:
            tensors.setdefault(name, torch.randn(shape) * 0.02)
    save_file(tensors, str(src / "model.safetensors"))
    return write_prequantized_hifp8_checkpoint(
        src,
        base / "hifp8",
        groups={"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"},
        quantize_attention=True,
        exclude_substrings=EXCLUDES,
    )


def test_loader_restores_fp_flow_head_even_when_only_weight_q_in_file(tmp_path):
    w = torch.randn(16, 16, dtype=torch.bfloat16) * 0.05
    q, s = ref_hf8.quantize_weight(w, mode="mse")
    save_file({"head.w1.weight.weight_q": q, "head.w1.weight.weight_scale": s}, str(tmp_path / "model.safetensors"))
    ckpt = SafetensorsCheckpoint(tmp_path)

    shell = FlowHead.__new__(FlowHead)
    nn.Module.__init__(shell)
    shell.w1 = Linear.__new__(Linear)
    nn.Module.__init__(shell.w1)
    shell.w1._parameters["weight"] = nn.Parameter(torch.empty(16, 16, device="meta"), requires_grad=False)
    shell.w1.register_parameter("bias", None)

    mapping = {"w1.weight": Source.one("head.w1.weight", torch.float32)}
    rewritten = prepare_prequantized_targets(shell, mapping, ckpt, {"quant_method": "hifp8"}, quantized_targets=set())
    load_mapped(shell, rewritten, ckpt, device="cpu")
    assert shell.w1.weight.dtype == torch.float32 and not hasattr(shell.w1, "weight_q")
    assert torch.allclose(shell.w1.weight, ref_hf8.dequantize(q, s).float(), atol=1e-6)


def test_nano_hifp8_flow_head_targets_prepare_and_forward(nano_hifp8_ckpt):
    table = ops.registry.build_table(resolve_platform("cpu"))
    prepare_deq_calls = []
    orig_prepare, orig_deq = OptimizedAction.prepare, ref_hf8.dequantize
    active = {"in_prepare": False}

    def track_deq(q_t, s_t):
        if active["in_prepare"]:
            prepare_deq_calls.append(tuple(q_t.shape))
        return orig_deq(q_t, s_t)

    def wrap_prepare(self):
        active["in_prepare"] = True
        try:
            return orig_prepare(self)
        finally:
            active["in_prepare"] = False

    with ops.use_ops(table), patch.object(ref_hf8, "dequantize", track_deq), patch.object(
        OptimizedAction, "prepare", wrap_prepare
    ):
        model = WallOSS10Nano.from_checkpoint(
            nano_hifp8_ckpt, device="cpu", numerics="optimized",
            quantization={"options": {"hifp8": {"allow_cpu": True}}},
        )
    assert prepare_deq_calls == []
    assert not any(t.startswith("flow_head.") for t in model.action.hifp8_targets())
    for name in FLOW_LINEARS:
        lin = model.flow_head.get_submodule(name)
        assert isinstance(lin.weight, nn.Parameter) and lin.weight.dtype == torch.float32
        assert lin.quant.name == "bf16" and not hasattr(lin, "weight_q")
    out = _sample(model, _inputs(model))
    assert out.shape == (1, H, D) and torch.isfinite(out).all()


def test_prepare_raises_attribute_error_when_flow_head_weight_stripped(nano_hifp8_ckpt):
    table = ops.registry.build_table(resolve_platform("cpu"))
    cfg = WallOSS10Nano.config_class.load(nano_hifp8_ckpt)
    with ops.use_ops(table):
        head = FlowHead(cfg.action_dim, cfg.model.action_hidden_size)
        action = OptimizedAction(cfg, head)
    for p in action.projections:
        p.weight = nn.Parameter(torch.zeros_like(p.weight, dtype=torch.float32), requires_grad=False)
        p.bias = nn.Parameter(torch.zeros_like(p.bias, dtype=torch.float32), requires_grad=False)
    del head.w1._parameters["weight"]
    head.w1.register_buffer("weight_q", torch.zeros((32, 2 * D), dtype=torch.uint8), persistent=False)
    head.w1.register_buffer("weight_scales", torch.ones(1, dtype=torch.float32), persistent=False)
    with ops.use_ops(table), pytest.raises(AttributeError):
        action.prepare()
