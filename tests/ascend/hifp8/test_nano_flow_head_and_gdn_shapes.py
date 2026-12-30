"""Ascend 950DT hardware tests for Nano HiFP8 flow-head loading and GDN epilogue shapes."""

from __future__ import annotations

import struct
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from xinfer import ops
from xinfer.models.interface import StageBatch
from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano, weight_mapping
from xinfer.ops.backends.ascend import _aot
from xinfer.ops.backends.ascend.bf16 import attn as asc_attn
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.platforms import resolve_platform

torch_npu = pytest.importorskip("torch_npu")
if not (hasattr(torch, "npu") and torch.npu.is_available()):
    pytest.skip("Ascend NPU required", allow_module_level=True)

_MODELS_DIR = str(Path(__file__).resolve().parents[2] / "models")
if _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)

from hifp8_checkpoint import write_prequantized_hifp8_checkpoint  # noqa: E402
from test_wall_oss_1_0_nano_tiny import ROWS, _inputs  # noqa: E402
from wall_oss_1_0_nano_checkpoint import D, H, write_checkpoint  # noqa: E402

NPU = "npu:0"
EXCLUDES = (
    "embed_tokens", "pos_embed", "patch_embed", "layernorm_action", "norm_action",
    "action_processor.", "action_preprocessor.", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "dense",
)


@contextmanager
def _spy_gdn_launch():
    calls, orig = [], hf8_mm._aot.launch

    def spy(name, tensors, scalars):
        if name == "hf8_gdr_gate_rmsnorm_quant":
            calls.append(tuple(scalars))
        return orig(name, tensors, scalars)

    with patch.object(hf8_mm._aot, "launch", spy):
        yield calls


def _gdn_inputs(tokens: int, hv: int, dv: int, seed: int = 0):
    torch.manual_seed(seed)
    c = 2 * 16 * 128 + hv * dv
    return (
        torch.randn(1, tokens, c, dtype=torch.bfloat16, device=NPU) * 0.25,
        (torch.randn(1, tokens, hv * dv, dtype=torch.bfloat16, device=NPU) * 0.25,
         torch.randn(1, tokens, 2 * hv, dtype=torch.bfloat16, device=NPU) * 0.1),
        torch.randn(c, 4, dtype=torch.bfloat16, device=NPU) * 0.05,
        torch.randn(hv, dtype=torch.float32, device=NPU).abs() * 0.2 + 0.5,
        torch.randn(hv, dtype=torch.float32, device=NPU) * 0.1,
        torch.randn(dv, dtype=torch.bfloat16, device=NPU) * 0.1 + 1.0,
    )


@pytest.mark.parametrize(("hv", "tokens", "emit_q"), [(16, 16, True), (16, 67, False), (32, 32, True), (32, 65, False)])
def test_gdn_quant_out_supported_shapes_parity_npu(hv, tokens, emit_q):
    table = ops.registry.build_table(resolve_platform(NPU))
    qkv, zba, cw, alog, dtb, nw = _gdn_inputs(tokens, hv, 128, seed=100 + hv + tokens)
    scale = torch.tensor([0.05], dtype=torch.float32, device=NPU) if emit_q else None
    with ops.use_ops(table), _spy_gdn_launch() as calls:
        oq, os_out = hf8_mm.gdn_quant_out(
            table, qkv, zba, cw, alog, dtb, nw, 16, hv, 128, 128, 1e-5, scale=scale, per_tensor=True
        )
        y_bf = asc_attn._gated_delta_net(qkv, zba, cw, alog, dtb, nw, 16, hv, 128, 128, 1e-5)
    torch.npu.synchronize()
    assert len(calls) == 1 and calls[0][-5:] == (tokens, hv, 128, hv * 128, int(emit_q))
    dq, y_cpu = ref_hf8.dequantize(oq.cpu(), os_out.cpu()).float(), y_bf.view(tokens, -1).float().cpu()
    assert float((dq - y_cpu).norm() / y_cpu.norm()) < 0.06
    assert float(F.cosine_similarity(dq.reshape(1, -1), y_cpu.reshape(1, -1)).item()) > 0.995


@pytest.mark.parametrize("dv", [64, 256])
def test_gdn_quant_out_unsupported_dv_falls_back_npu(dv):
    table = ops.registry.build_table(resolve_platform(NPU))
    qkv, zba, cw, alog, dtb, nw = _gdn_inputs(16, 16, dv, seed=dv)
    with ops.use_ops(table), _spy_gdn_launch() as epi_calls:
        oq, os_out = hf8_mm.gdn_quant_out(
            table, qkv, zba, cw, alog, dtb, nw, 16, 16, 128, dv, 1e-5,
            scale=torch.tensor([0.05], dtype=torch.float32, device=NPU), per_tensor=True,
        )
    torch.npu.synchronize()
    assert epi_calls == [] and oq.shape == (16, 16 * dv)
    assert torch.isfinite(ref_hf8.dequantize(oq.cpu(), os_out.cpu()).float()).all()


@pytest.mark.parametrize(("tokens", "hv", "emit_q", "z_pad"), [(16, 16, 1, 64), (37, 32, 0, 128), (17, 32, 1, 64)])
def test_gdn_epilogue_aot_z_stride_parity_npu(tokens, hv, emit_q, z_pad):
    torch.manual_seed(2000 + tokens + hv + z_pad)
    dv, c_dim, eps = 128, hv * 128, 1e-5
    fb = lambda v: struct.unpack("<I", struct.pack("<f", float(v)))[0]  # noqa: E731
    x = torch.randn(tokens, c_dim, dtype=torch.bfloat16, device=NPU) * 1.5
    z = torch.randn(tokens, c_dim + z_pad, dtype=torch.bfloat16, device=NPU) * 1.5
    w = (torch.randn(dv, dtype=torch.float32, device=NPU) * 0.5 + 1.0).contiguous()
    s_sc = torch.tensor([1.0], dtype=torch.float32, device=NPU)
    q_out = torch.zeros(tokens, c_dim, dtype=torch.uint8, device=NPU)
    bf_out = torch.zeros(tokens, c_dim, dtype=torch.bfloat16, device=NPU)
    assert _aot.launch("hf8_gdr_gate_rmsnorm_quant", (q_out, bf_out, x, z, w, s_sc),
                       (fb(eps), fb(1.0 / dv), tokens, hv, dv, c_dim + z_pad, emit_q))
    torch.npu.synchronize()
    xf, zf = x.view(tokens, hv, dv).float(), z[:, :c_dim].view(tokens, hv, dv).float()
    y_ref = (F.silu(zf) * (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps) * w)).reshape(
        tokens, c_dim
    ).cpu()
    if emit_q == 0:
        assert float((bf_out.float().cpu() - y_ref).norm() / y_ref.norm()) < 0.005
    else:
        dq = ref_hf8.dequantize(q_out.cpu(), s_sc.cpu()).float()
        q_ref, _ = ref_hf8.quantize(y_ref.to(torch.bfloat16), scale=s_sc.cpu(), per_tensor=True)
        assert float((dq - ref_hf8.dequantize(q_ref.cpu(), s_sc.cpu()).float()).norm() / y_ref.norm()) < 0.06


def test_nano_hifp8_npu_flow_head_fp32_prepare_and_forward(tmp_path):
    src, dst = tmp_path / "bf16", tmp_path / "hf8"
    src.mkdir()
    write_checkpoint(src)
    torch.manual_seed(0)
    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        shell = WallOSS10Nano(WallOSS10Nano.config_class.load(src), embedding_rows=ROWS, numerics="reference")
    save_file({n: torch.randn(dict(shell.named_parameters())[t].shape) * 0.02
               for t, s in weight_mapping(shell).items() for n in s.keys}, str(src / "model.safetensors"))
    write_prequantized_hifp8_checkpoint(
        src, dst, groups={"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"},
        quantize_attention=True, exclude_substrings=EXCLUDES,
    )
    table = ops.registry.build_table(resolve_platform(NPU))
    with ops.use_ops(table):
        m = WallOSS10Nano.from_checkpoint(dst, device=NPU, numerics="optimized", quantization="hifp8")
    for name in ("w1", "time_mlp_in", "time_mlp_out", "action_proj_back"):
        lin = m.flow_head.get_submodule(name)
        assert lin.weight.dtype == torch.float32 and lin.weight.device.type == "npu"
        assert lin.quant.name == "bf16" and not hasattr(lin, "weight_q")
    inp = {k: (v.to(NPU) if torch.is_tensor(v) else v) for k, v in _inputs(m).items()}
    with torch.no_grad(), ops.use_ops(table):
        for stage in ("vision", "prefill", "action"):
            specs = m.stage_outputs(stage, StageBatch(stage, 1, inp, {}))
            out = {k: torch.empty(s.shape, dtype=s.dtype, device=NPU) for k, s in specs.items()}
            getattr(m, m.stage_graph[stage].method)(StageBatch(stage, 1, inp, out))
            inp.update(out)
    torch.npu.synchronize()
    assert inp["predict_action_norm"].shape == (1, H, D) and torch.isfinite(inp["predict_action_norm"]).all()
