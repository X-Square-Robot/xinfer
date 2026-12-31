"""Unit tests for the unified StageQuant dispatch adapter in xinfer/models/layers/quantization/stage.py."""

from __future__ import annotations

import pytest
import torch

from xinfer import ops
from xinfer.models.layers import StageQuant, stage_quant_for
from xinfer.models.layers.basic import ParamGroup
from xinfer.models.layers.quantization import QuantConfig, make_method
from xinfer.platforms import resolve_platform


def test_stage_quant_positional_compat_and_zero_centered_flag():
    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(cpu_table):
        sq_05 = StageQuant(cpu_table, make_method("hif8", QuantConfig(options={"hif8": {"allow_cpu": True}})))
        sq_wx = StageQuant.from_quant("hif8", ops=cpu_table, hf8_opts={"allow_cpu": True}, zero_centered_norm=True)

    assert sq_05.fmt == "hif8" and sq_05.op_prefix == "hifloat8" and sq_05.zero_centered_norm is False
    assert sq_wx.fmt == "hif8" and sq_wx.op_prefix == "hifloat8" and sq_wx.zero_centered_norm is True

    pg = ParamGroup(w=(8, 8))
    pg.register_buffer("act_scale", torch.tensor([0.2]))
    pg.register_buffer("qkv_zba_act_scale", torch.tensor([0.3]))
    assert sq_05.scale_kw(pg, "weight")["scale"].item() == pytest.approx(0.2)
    assert sq_wx.scale_kw(pg, "qkv_z")["scale"].item() == pytest.approx(0.3)

    x = torch.randn(2, 8, dtype=torch.bfloat16)
    res = torch.randn(2, 8, dtype=torch.bfloat16)
    w = torch.randn(8)
    sum_05, (q_05, _) = sq_05.add_rms_norm_quantize(x, res, w, 1e-6, group=pg, scale_attr="weight")
    sum_wx, (q_wx, _) = sq_wx.add_rms_norm_quantize(x, res, w, 1e-6, group=pg, scale_attr="weight")
    assert torch.equal(sum_05, sum_wx)
    assert not torch.equal(q_05, q_wx)


def test_stage_quant_for_resolves_bf16_none_mxfp8_and_nvfp4_mse():
    from xinfer.observability.op_cost import op_cost

    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(cpu_table):
        assert stage_quant_for(None, "prefill", ops=cpu_table) is None
        assert stage_quant_for(QuantConfig(), "prefill", ops=cpu_table) is None
        mx = stage_quant_for(QuantConfig(groups={"prefill": "mxfp8"}), "prefill", 64, 64, ops=cpu_table)
        nv_mse = stage_quant_for(QuantConfig(groups={"prefill": "nvfp4_mse"}), "prefill", 64, 64, ops=cpu_table)
        nv_q = StageQuant.from_quant("nvfp4_mse", ops=cpu_table)
    assert mx is not None and mx.fmt == "mxfp8" and mx.op_prefix == "mxfp8" and mx.scale_kw(None, None) == {}
    assert nv_mse is not None and nv_mse.quant == "nvfp4_mse" and nv_mse.fmt == "nvfp4" and nv_mse.op_prefix == "nvfp4"
    assert nv_q.quant == "nvfp4_mse" and nv_q.fmt == "nvfp4" and nv_q.op_prefix == "nvfp4"
    assert nv_mse.op("gemm_epilogue") is nv_q.op("gemm_epilogue")

    # 2D and 3D residual shapes produce identical gate_bytes (1 * K * 2) when pinned_rows=None
    attn = torch.empty((16, 64), dtype=torch.bfloat16, device="meta")
    res_3d = torch.empty((1, 16, 32), dtype=torch.bfloat16, device="meta")
    res_2d = torch.empty((16, 32), dtype=torch.bfloat16, device="meta")
    bg = torch.empty((1, 1, 32), dtype=torch.bfloat16, device="meta")
    ow = torch.empty((64, 32), dtype=torch.bfloat16, device="meta")
    mod = torch.empty((1, 96), dtype=torch.float32, device="meta")
    gu = torch.empty((128, 32), dtype=torch.bfloat16, device="meta")
    dn = torch.empty((64, 32), dtype=torch.bfloat16, device="meta")
    c_3d = op_cost("gated_post_attn_mlp", (attn, res_3d, bg, ow, mod, gu, dn, 1e-6), {}, None)
    c_2d = op_cost("gated_post_attn_mlp", (attn, res_2d, bg, ow, mod, gu, dn, 1e-6), {}, None)
    assert c_2d == c_3d
