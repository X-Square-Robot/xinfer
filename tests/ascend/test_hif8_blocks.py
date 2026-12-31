"""Ascend 950DT HiF8 dataflow super-kernel parity, fallback, and NPUGraph determinism tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from xinfer import ops
from xinfer.ops.reference import hifloat8 as ref_hf8
from xinfer.platforms import resolve_platform

torch_npu = pytest.importorskip("torch_npu")
if not (hasattr(torch, "npu") and torch.npu.is_available()):
    pytest.skip("Ascend NPU required", allow_module_level=True)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _mean_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean().item())


def _quant_weight(n: int, k: int, *, scale: float = 0.015) -> tuple[torch.Tensor, torch.Tensor]:
    w = (torch.randn(n, k, dtype=torch.bfloat16) * scale).to("npu:0")
    q, s = ref_hf8.quantize_weight(w, mode="amax")
    return q.contiguous(), s.contiguous()


def _tables():
    plat = resolve_platform("npu:0")
    df_table = ops.registry.build_table(plat)
    kern_table = ops.registry.build_table(
        plat,
        backends={
            "hifloat8_identity_mlp_chain": "ascend:torch_npu",
            "hifloat8_post_attn_mlp_norm": "ascend:torch_npu",
            "hifloat8_gated_post_attn_mlp": "ascend:torch_npu",
        },
    )
    return df_table, kern_table


def test_hif8_blocks_priority_and_override():
    plat = resolve_platform("npu:0")
    df_table, kern_table = _tables()
    ref_table = ops.registry.build_table(
        plat,
        backends={
            "hifloat8_identity_mlp_chain": "reference",
            "hifloat8_post_attn_mlp_norm": "reference",
            "hifloat8_gated_post_attn_mlp": "reference",
        },
    )
    for op_name in (
        "hifloat8_identity_mlp_chain",
        "hifloat8_post_attn_mlp_norm",
        "hifloat8_gated_post_attn_mlp",
    ):
        assert df_table.selection(op_name).name == "ascend:dataflow"
        assert df_table.selection(op_name).priority == 15
        assert kern_table.selection(op_name).name == "ascend:torch_npu"
        assert kern_table.selection(op_name).priority == 10
        assert ref_table.selection(op_name).backend == "reference"


@pytest.mark.parametrize("with_pinned", [False, True])
def test_hifloat8_identity_mlp_chain_parity_and_graph(with_pinned: bool):
    torch.manual_seed(42)
    df_table, kern_table = _tables()
    h0 = (torch.randn(1, 16, 1024, dtype=torch.bfloat16) * 0.5).to("npu:0")
    gus = tuple(_quant_weight(4096, 1024, scale=0.015) for _ in range(4))
    dns = tuple(_quant_weight(1024, 2048, scale=0.015) for _ in range(4))
    gu_s = tuple(torch.tensor([0.05], dtype=torch.float32, device="npu:0") for _ in range(4))
    dn_s = tuple(torch.tensor([0.05], dtype=torch.float32, device="npu:0") for _ in range(4))
    mods = tuple((torch.randn(1, 3072, dtype=torch.float32) * 0.1).to("npu:0") for _ in range(8))
    pmods = (
        tuple((torch.randn(1, 3072, dtype=torch.float32) * 0.1).to("npu:0") for _ in range(8))
        if with_pinned
        else None
    )
    prows = torch.tensor([3], dtype=torch.int32, device="npu:0") if with_pinned else None

    # 3-layer chunk (branch=None initial) + 1-layer remainder (4 layers total)
    with ops.use_ops(kern_table) as k_ops:
        h_ref, br_ref, g_ref = k_ops.hifloat8_identity_mlp_chain(
            h0.clone(), None, None, gus, dns, gu_s, dn_s, mods, 1e-6,
            pinned_modulations=pmods, pinned_rows=prows,
        )
    with ops.use_ops(df_table) as df_ops:
        h_df, br_df, g_df = df_ops.hifloat8_identity_mlp_chain(
            h0.clone(), None, None, gus, dns, gu_s, dn_s, mods, 1e-6,
            pinned_modulations=pmods, pinned_rows=prows,
        )

    assert _cosine(h_df, h_ref) >= 0.999
    assert _cosine(br_df, br_ref) >= 0.999
    assert _mean_abs(h_df, h_ref) <= 0.01
    assert _mean_abs(br_df, br_ref) <= 0.01
    assert torch.equal(g_df, g_ref)

    # Subsequent 3-layer chunk (branch != None) + NPUGraph determinism
    br_init = (torch.randn(1, 16, 1024, dtype=torch.bfloat16) * 0.3).to("npu:0")
    g_init = torch.randn(1, 16 if with_pinned else 1, 1024, dtype=torch.bfloat16, device="npu:0") * 0.2
    with ops.use_ops(kern_table) as k_ops:
        h_ref2, br_ref2, g_ref2 = k_ops.hifloat8_identity_mlp_chain(
            h0.clone(), br_init.clone(), g_init.clone(), gus[:3], dns[:3], gu_s[:3], dn_s[:3], mods[:6], 1e-6,
            pinned_modulations=(pmods[:6] if pmods is not None else None), pinned_rows=prows,
        )

    stream = torch.npu.Stream()
    with torch.no_grad(), ops.use_ops(df_table) as df_ops:
        with torch.npu.stream(stream):
            h_eager, br_eager, g_eager = df_ops.hifloat8_identity_mlp_chain(
                h0.clone(), br_init.clone(), g_init.clone(), gus[:3], dns[:3], gu_s[:3], dn_s[:3], mods[:6], 1e-6,
                pinned_modulations=(pmods[:6] if pmods is not None else None), pinned_rows=prows,
            )
        stream.synchronize()
        assert _cosine(h_eager, h_ref2) >= 0.999
        assert _cosine(br_eager, br_ref2) >= 0.999
        assert torch.equal(g_eager, g_ref2)

        h_in = h0.clone()
        br_in = br_init.clone()
        g_in = g_init.clone()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            h_g, br_g, g_g = df_ops.hifloat8_identity_mlp_chain(
                h_in, br_in, g_in, gus[:3], dns[:3], gu_s[:3], dn_s[:3], mods[:6], 1e-6,
                pinned_modulations=(pmods[:6] if pmods is not None else None), pinned_rows=prows,
            )
        h_in.copy_(h0)
        br_in.copy_(br_init)
        g_in.copy_(g_init)
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.equal(h_g, h_eager)
        assert torch.equal(br_g, br_eager)
        assert torch.equal(g_g, g_eager)


@pytest.mark.parametrize("emit_next_q", [True, False])
@pytest.mark.parametrize("use_o_scale", [True, False])
def test_hifloat8_post_attn_mlp_norm_parity_and_graph(emit_next_q: bool, use_o_scale: bool):
    torch.manual_seed(7)
    df_table, kern_table = _tables()
    residual = (torch.randn(1, 16, 1024, dtype=torch.bfloat16) * 0.4).to("npu:0")
    o_w = _quant_weight(1024, 2048, scale=0.015)
    gu_w = _quant_weight(4096, 1024, scale=0.015)
    dn_w = _quant_weight(1024, 2048, scale=0.015)
    post_norm = (torch.randn(1024, dtype=torch.float32) * 0.5 + 1.0).to("npu:0")
    next_norm = (torch.randn(1024, dtype=torch.float32) * 0.5 + 1.0).to("npu:0")
    o_s = torch.tensor([0.05], dtype=torch.float32, device="npu:0") if use_o_scale else None
    gu_s = torch.tensor([0.05], dtype=torch.float32, device="npu:0")
    dn_s = torch.tensor([0.05], dtype=torch.float32, device="npu:0")
    nx_s = torch.tensor([0.05], dtype=torch.float32, device="npu:0") if emit_next_q else None

    attn_bf16 = (torch.randn(16, 2048, dtype=torch.bfloat16) * 0.5).to("npu:0")
    if use_o_scale:
        attn_in = attn_bf16
    else:
        with ops.use_ops(kern_table) as k_ops:
            attn_in = k_ops.hifloat8_quantize(attn_bf16, scale=torch.tensor([0.05], device="npu:0"), per_tensor=True)

    with ops.use_ops(kern_table) as k_ops:
        h_ref, bf_ref, q_ref = k_ops.hifloat8_post_attn_mlp_norm(
            attn_in, residual, o_w, post_norm, gu_w, dn_w, next_norm, 1e-6,
            gate_up_act_scale=gu_s, down_act_scale=dn_s, o_act_scale=o_s, next_act_scale=nx_s,
        )

    stream = torch.npu.Stream()
    with torch.no_grad(), ops.use_ops(df_table) as df_ops:
        with torch.npu.stream(stream):
            h_eager, bf_eager, q_eager = df_ops.hifloat8_post_attn_mlp_norm(
                attn_in, residual, o_w, post_norm, gu_w, dn_w, next_norm, 1e-6,
                gate_up_act_scale=gu_s, down_act_scale=dn_s, o_act_scale=o_s, next_act_scale=nx_s,
            )
        stream.synchronize()
        assert _cosine(h_eager, h_ref) >= 0.999
        assert _mean_abs(h_eager, h_ref) <= 0.01
        if emit_next_q:
            assert bf_eager is None and q_eager is not None
            dq_eager = ref_hf8.dequantize(*q_eager)
            dq_ref = ref_hf8.dequantize(*q_ref)
            assert _cosine(dq_eager, dq_ref) >= 0.999
            assert _mean_abs(dq_eager, dq_ref) <= 0.01
        else:
            assert q_eager is None and bf_eager is not None
            assert _cosine(bf_eager, bf_ref) >= 0.999
            assert _mean_abs(bf_eager, bf_ref) <= 0.01

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            h_g, bf_g, q_g = df_ops.hifloat8_post_attn_mlp_norm(
                attn_in, residual, o_w, post_norm, gu_w, dn_w, next_norm, 1e-6,
                gate_up_act_scale=gu_s, down_act_scale=dn_s, o_act_scale=o_s, next_act_scale=nx_s,
            )
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.equal(h_g, h_eager)
        if emit_next_q:
            assert torch.equal(q_g[0], q_eager[0])
        else:
            assert torch.equal(bf_g, bf_eager)


@pytest.mark.parametrize("with_pinned", [False, True])
@pytest.mark.parametrize("use_o_scale", [False, True])
def test_hifloat8_gated_post_attn_mlp_parity_and_graph(with_pinned: bool, use_o_scale: bool):
    torch.manual_seed(13)
    df_table, kern_table = _tables()
    residual = (torch.randn(1, 16, 1024, dtype=torch.bfloat16) * 0.4).to("npu:0")
    branch_gate = (torch.randn(1, 16 if with_pinned else 1, 1024, dtype=torch.bfloat16) * 0.3).to("npu:0")
    o_w = _quant_weight(1024, 2048, scale=0.015)
    gu_w = _quant_weight(4096, 1024, scale=0.015)
    dn_w = _quant_weight(1024, 2048, scale=0.015)
    post_mod = (torch.randn(1, 3072, dtype=torch.float32) * 0.1).to("npu:0")
    p_mod = (torch.randn(1, 3072, dtype=torch.float32) * 0.1).to("npu:0") if with_pinned else None
    p_rows = torch.tensor([5], dtype=torch.int32, device="npu:0") if with_pinned else None
    o_s = torch.tensor([0.05], dtype=torch.float32, device="npu:0") if use_o_scale else None
    gu_s = torch.tensor([0.05], dtype=torch.float32, device="npu:0")
    dn_s = torch.tensor([0.05], dtype=torch.float32, device="npu:0")

    attn_bf16 = (torch.randn(16, 2048, dtype=torch.bfloat16) * 0.5).to("npu:0")
    if use_o_scale:
        attn_in = attn_bf16
    else:
        with ops.use_ops(kern_table) as k_ops:
            attn_in = k_ops.hifloat8_quantize(attn_bf16, scale=torch.tensor([0.05], device="npu:0"), per_tensor=True)

    with ops.use_ops(kern_table) as k_ops:
        h_ref, br_ref, pg_ref = k_ops.hifloat8_gated_post_attn_mlp(
            attn_in, residual, branch_gate, o_w, post_mod, gu_w, dn_w, 1e-6,
            gate_up_act_scale=gu_s, down_act_scale=dn_s, o_act_scale=o_s,
            pinned_post_mod=p_mod, pinned_rows=p_rows,
        )

    stream = torch.npu.Stream()
    with torch.no_grad(), ops.use_ops(df_table) as df_ops:
        with torch.npu.stream(stream):
            h_eager, br_eager, pg_eager = df_ops.hifloat8_gated_post_attn_mlp(
                attn_in, residual, branch_gate, o_w, post_mod, gu_w, dn_w, 1e-6,
                gate_up_act_scale=gu_s, down_act_scale=dn_s, o_act_scale=o_s,
                pinned_post_mod=p_mod, pinned_rows=p_rows,
            )
        stream.synchronize()
        assert _cosine(h_eager, h_ref) >= 0.999
        assert _cosine(br_eager, br_ref) >= 0.999
        assert _mean_abs(h_eager, h_ref) <= 0.01
        assert _mean_abs(br_eager, br_ref) <= 0.01
        assert torch.equal(pg_eager, pg_ref)

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            h_g, br_g, pg_g = df_ops.hifloat8_gated_post_attn_mlp(
                attn_in, residual, branch_gate, o_w, post_mod, gu_w, dn_w, 1e-6,
                gate_up_act_scale=gu_s, down_act_scale=dn_s, o_act_scale=o_s,
                pinned_post_mod=p_mod, pinned_rows=p_rows,
            )
        with torch.npu.stream(stream):
            graph.replay()
        stream.synchronize()
        assert torch.equal(h_g, h_eager)
        assert torch.equal(br_g, br_eager)
        assert torch.equal(pg_g, pg_eager)


def test_hif8_blocks_shape_fallback():
    torch.manual_seed(99)
    df_table, kern_table = _tables()
    # Non-16 M=8 fallback for all 3 blocks
    h = (torch.randn(1, 8, 1024, dtype=torch.bfloat16) * 0.4).to("npu:0")
    gus = (_quant_weight(4096, 1024, scale=0.03),)
    dns = (_quant_weight(1024, 2048, scale=0.03),)
    s1 = torch.tensor([0.1], dtype=torch.float32, device="npu:0")
    mods = tuple((torch.randn(1, 3072, dtype=torch.float32) * 0.1).to("npu:0") for _ in range(2))
    with ops.use_ops(kern_table) as k_ops:
        hr, brr, gr = k_ops.hifloat8_identity_mlp_chain(h.clone(), None, None, gus, dns, (s1,), (s1,), mods, 1e-6)
    with ops.use_ops(df_table) as df_ops:
        hd, brd, gd = df_ops.hifloat8_identity_mlp_chain(h.clone(), None, None, gus, dns, (s1,), (s1,), mods, 1e-6)
    assert torch.equal(hd, hr) and torch.equal(brd, brr) and torch.equal(gd, gr)

    # Batch B=2 fallback on post_attn_mlp_norm
    res2 = (torch.randn(2, 8, 1024, dtype=torch.bfloat16) * 0.4).to("npu:0")
    attn2 = (torch.randn(16, 2048, dtype=torch.bfloat16) * 0.4).to("npu:0")
    o_w = _quant_weight(1024, 2048, scale=0.03)
    norm_w = torch.ones(1024, dtype=torch.float32, device="npu:0")
    with ops.use_ops(kern_table) as k_ops:
        h2r, b2r, _ = k_ops.hifloat8_post_attn_mlp_norm(
            attn2, res2, o_w, norm_w, gus[0], dns[0], norm_w, 1e-6,
            gate_up_act_scale=s1, down_act_scale=s1, o_act_scale=s1,
        )
    with ops.use_ops(df_table) as df_ops:
        h2d, b2d, _ = df_ops.hifloat8_post_attn_mlp_norm(
            attn2, res2, o_w, norm_w, gus[0], dns[0], norm_w, 1e-6,
            gate_up_act_scale=s1, down_act_scale=s1, o_act_scale=s1,
        )
    assert torch.equal(h2d, h2r) and torch.equal(b2d, b2r)


@pytest.mark.parametrize("rows,cols", [(128, 1024), (192, 1280), (256, 2048)])
def test_hif8_vit_prefill_vector_kernels_parity(rows: int, cols: int):
    torch.manual_seed(21)
    df_table, _ = _tables()
    x = (torch.randn(rows, cols, dtype=torch.bfloat16) * 0.5).to("npu:0")
    res = (torch.randn(rows, cols, dtype=torch.bfloat16) * 0.5).to("npu:0")
    w = (torch.randn(cols, dtype=torch.float32) * 0.2 + 1.0).to("npu:0")
    b = (torch.randn(cols, dtype=torch.float32) * 0.1).to("npu:0")
    s = torch.tensor([0.1], dtype=torch.float32, device="npu:0")

    with ops.use_ops(df_table) as df_ops:
        sum_rms, (q_rms, _) = df_ops.hifloat8_add_rms_norm_quantize(x, res, w, 1e-6, scale=s, per_tensor=True)
        q_rms_noadd, _ = df_ops.hifloat8_rms_norm_quantize(x, w, 1e-6, scale=s, per_tensor=True)
        q_ln, _ = df_ops.hifloat8_layer_norm_quantize(x, w, b, 1e-6, scale=s, per_tensor=True)
        gu = torch.cat([x, res], dim=-1)
        q_glu, _ = df_ops.hifloat8_silu_mul_quantize(gu, scale=s, per_tensor=True)

    sum_ref, (qr_ref, _) = ref_hf8.add_rms_norm_quantize(x, res, w, 1e-6, scale=s, per_tensor=True)
    qn_ref, _ = ref_hf8.rms_norm_quantize(x, w, 1e-6, scale=s, per_tensor=True)
    qln_ref, _ = ref_hf8.layer_norm_quantize(x, w, b, 1e-6, scale=s, per_tensor=True)
    qglu_ref, _ = ref_hf8.silu_mul_quantize(gu, scale=s, per_tensor=True)

    assert torch.equal(sum_rms, sum_ref)
    assert _cosine(ref_hf8.dequantize(q_rms, s), ref_hf8.dequantize(qr_ref, s)) >= 0.9999
    assert _cosine(ref_hf8.dequantize(q_rms_noadd, s), ref_hf8.dequantize(qn_ref, s)) >= 0.9999
    assert _cosine(ref_hf8.dequantize(q_ln, s), ref_hf8.dequantize(qln_ref, s)) >= 0.9999
    assert _cosine(ref_hf8.dequantize(q_glu, s), ref_hf8.dequantize(qglu_ref, s)) >= 0.9999
