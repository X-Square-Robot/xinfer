"""Ascend 950DT hardware contract & parity tests for the 21 Calibrated Per-Tensor Static HiFP8 kernels."""

from __future__ import annotations

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend import _aot
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm
from xinfer.ops.backends.ascend.hifp8 import ops as hf8_ops
from xinfer.ops.reference import hifloat8 as ref
from xinfer.platforms import resolve_platform

torch_npu = pytest.importorskip("torch_npu")
if not (hasattr(torch, "npu") and torch.npu.is_available()):
    pytest.skip("Ascend NPU required", allow_module_level=True)


def _npu_table():
    return ops.registry.build_table(resolve_platform("npu:0"))


def test_static_quant_and_nan_contract():
    table = _npu_table()
    torch.manual_seed(0)
    x = torch.randn(32, 256, dtype=torch.bfloat16, device="npu") * 2.0
    x[0, 5] = float("nan")
    s = torch.tensor([0.25], dtype=torch.float32, device="npu")
    q_npu, s_npu = table.hifloat8_quantize(x, scale=s, per_tensor=True)
    q_ref, _ = ref.quantize(x.cpu(), scale=s.cpu(), per_tensor=True)
    assert int(q_npu[0, 5].item()) == 0x80
    assert torch.equal(q_npu.cpu(), q_ref)
    assert torch.equal(s_npu.cpu(), s.cpu())


def _assert_hf8_parity(q_npu: torch.Tensor, q_ref: torch.Tensor, s: torch.Tensor) -> None:
    a = ref.dequantize(q_npu.cpu(), s.cpu()).float()
    b = ref.dequantize(q_ref.cpu(), s.cpu()).float()
    assert float((a - b).abs().mean()) < 5e-3
    cos = float(torch.nn.functional.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item())
    assert cos > 0.9995


def test_fused_norms_activations_and_adarms_parity():
    table = _npu_table()
    torch.manual_seed(1)
    s = torch.tensor([0.2], dtype=torch.float32, device="npu")

    # RMSNorm & Add+RMSNorm + static quant
    x = torch.randn(16, 256, dtype=torch.bfloat16, device="npu")
    res = torch.randn_like(x)
    w = torch.randn(256, dtype=torch.float32, device="npu") * 0.1 + 1.0
    q_r, _ = table.hifloat8_rms_norm_quantize(x, w, 1e-6, scale=s, per_tensor=True)
    q_r_ref, _ = ref.rms_norm_quantize(x.cpu(), w.cpu(), 1e-6, scale=s.cpu(), per_tensor=True)
    _assert_hf8_parity(q_r, q_r_ref, s)

    sum_npu, (q_ar, _) = table.hifloat8_add_rms_norm_quantize(x, res, w, 1e-6, scale=s, per_tensor=True)
    sum_ref, (q_ar_ref, _) = ref.add_rms_norm_quantize(
        x.cpu(), res.cpu(), w.cpu(), 1e-6, scale=s.cpu(), per_tensor=True
    )
    assert torch.allclose(sum_npu.cpu().float(), sum_ref.float(), atol=2e-2, rtol=2e-2)
    _assert_hf8_parity(q_ar, q_ar_ref, s)

    # LayerNorm + static quant
    b = torch.randn(256, dtype=torch.bfloat16, device="npu") * 0.1
    q_ln, _ = table.hifloat8_layer_norm_quantize(x, w.to(torch.bfloat16), b, 1e-6, scale=s, per_tensor=True)
    q_ln_ref, _ = ref.layer_norm_quantize(
        x.cpu(), w.to(torch.bfloat16).cpu(), b.cpu(), 1e-6, scale=s.cpu(), per_tensor=True
    )
    _assert_hf8_parity(q_ln, q_ln_ref, s)

    # SwiGLU + static quant
    gu = torch.randn(16, 512, dtype=torch.bfloat16, device="npu")
    q_sw, _ = table.hifloat8_silu_mul_quantize(gu, scale=s, per_tensor=True)
    q_sw_ref, _ = ref.silu_mul_quantize(gu.cpu(), scale=s.cpu(), per_tensor=True)
    _assert_hf8_parity(q_sw, q_sw_ref, s)

    # AdaRMSNorm + GatedResidualAdaRMSNorm + DoubleAdaRMSNorm
    x3 = torch.randn(1, 16, 256, dtype=torch.bfloat16, device="npu")
    br3 = torch.randn_like(x3)
    bg3 = torch.randn(1, 1, 256, dtype=torch.bfloat16, device="npu") * 0.2
    mod1 = torch.randn(1, 768, dtype=torch.float32, device="npu") * 0.2
    mod2 = torch.randn(1, 768, dtype=torch.float32, device="npu") * 0.2
    (qa, _), g_npu = table.hifloat8_modulated_rms_norm_quantize(x3, mod1, 1e-6, scale=s, per_tensor=True)
    (qa_ref, _), g_ref = ref.modulated_rms_norm_quantize(x3.cpu(), mod1.cpu(), 1e-6, scale=s.cpu(), per_tensor=True)
    assert torch.allclose(g_npu.cpu().float(), g_ref.float(), atol=2e-2, rtol=2e-2)
    _assert_hf8_parity(qa, qa_ref, s)

    (qgr, _), g2, r2 = table.hifloat8_gated_residual_modulated_rms_norm_quantize(
        x3, br3, bg3, mod1, 1e-6, scale=s, per_tensor=True
    )
    (qgr_ref, _), g2_ref, r2_ref = ref.gated_residual_modulated_rms_norm_quantize(
        x3.cpu(), br3.cpu(), bg3.cpu(), mod1.cpu(), 1e-6, scale=s.cpu(), per_tensor=True
    )
    assert torch.allclose(r2.cpu().float(), r2_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(g2.cpu().float(), g2_ref.float(), atol=2e-2, rtol=2e-2)
    _assert_hf8_parity(qgr, qgr_ref, s)

    x_in, br_in = x3.clone(), br3.clone()
    g_id, (qid, _) = table.hifloat8_identity_layer_norms_quantize(
        x_in, br_in, bg3, mod1, mod2, 1e-6, scale=s, per_tensor=True
    )
    x_ref, br_ref = x3.cpu().clone(), br3.cpu().clone()
    g_id_ref, (qid_ref, _) = ref.identity_layer_norms_quantize(
        x_ref, br_ref, bg3.cpu(), mod1.cpu(), mod2.cpu(), 1e-6, scale=s.cpu(), per_tensor=True
    )
    assert torch.allclose(g_id.cpu().float(), g_id_ref.float(), atol=2e-2, rtol=2e-2)
    _assert_hf8_parity(qid, qid_ref, s)


def test_gemm_smallm_and_static_mm_cache_graph_capture_no_extra_qparam(monkeypatch):
    """Verify small-M Cube GEMM, copy_() cache invalidation, and zero qparam launches on warmed NPUGraph capture."""
    table = _npu_table()
    torch.manual_seed(2)
    # Large-M path via npu_quant_matmul with bias
    a = torch.randn(128, 256, dtype=torch.bfloat16, device="npu")
    w = torch.randn(256, 256, dtype=torch.bfloat16, device="npu") * 0.2
    bias = torch.randn(256, dtype=torch.bfloat16, device="npu") * 0.1
    sa = torch.tensor([0.2], dtype=torch.float32, device="npu")
    aq, _ = table.hifloat8_quantize(a, scale=sa, per_tensor=True)
    wq, ws = table.hifloat8_quantize(w, per_tensor=True)

    # Eager warmup populates _STATIC_MM_CACHE
    y_eager = table.hifloat8_gemm(aq, sa, wq, ws, bias)
    y_ref = ref.gemm(aq.cpu(), sa.cpu(), wq.cpu(), ws.cpu(), bias.cpu())
    assert torch.allclose(y_eager.cpu().float(), y_ref.float(), atol=5e-2, rtol=5e-2)
    assert hf8_mm._static_mm_cache_hit(wq, ws, sa, bias)

    # Warmed NPUGraph capture must hit _STATIC_MM_CACHE and launch 0 hf8_scale_to_qparam* kernels.
    qparam_launches = []
    orig_launch = _aot.launch

    def spy_launch(name, tensors, scalars):
        if "scale_to_qparam" in name:
            qparam_launches.append(name)
        return orig_launch(name, tensors, scalars)

    monkeypatch.setattr(_aot, "launch", spy_launch)
    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        y_graph = table.hifloat8_gemm(aq, sa, wq, ws, bias)
    g.replay()
    torch.npu.synchronize()
    assert qparam_launches == [], f"unexpected qparam launches during warmed graph capture: {qparam_launches}"
    assert torch.equal(y_graph, y_eager)

    # In-place copy_() on scale invalidates _STATIC_MM_CACHE immediately.
    sa.copy_(torch.tensor([0.4], dtype=torch.float32, device="npu"))
    assert not hf8_mm._static_mm_cache_hit(wq, ws, sa, bias)
    y_scaled = table.hifloat8_gemm(aq, sa, wq, ws, bias)
    y_scaled_ref = ref.gemm(aq.cpu(), sa.cpu(), wq.cpu(), ws.cpu(), bias.cpu())
    assert torch.allclose(y_scaled.cpu().float(), y_scaled_ref.float(), atol=8e-2, rtol=8e-2)

    # Small-M pure-Cube GEMM (M=16, no bias)
    a16 = torch.randn(16, 256, dtype=torch.bfloat16, device="npu")
    aq16, _ = table.hifloat8_quantize(a16, scale=sa, per_tensor=True)
    y16 = table.hifloat8_gemm(aq16, sa, wq, ws, None)
    y16_ref = ref.gemm(aq16.cpu(), sa.cpu(), wq.cpu(), ws.cpu(), None)
    assert torch.allclose(y16.cpu().float(), y16_ref.float(), atol=8e-2, rtol=8e-2)


def test_prefill_quant_kv_and_cube_attention_parity():
    """Verify single-launch quant_prefill_kv + Cube Prefill Causal and Action Split-KV Attention."""
    table = _npu_table()
    ep = table.hifloat8_qkv_rope_epilogue
    assert hf8_ops._can_run_prefill_cube(8, 2, 256, 64)

    torch.manual_seed(3)
    p, rows = 128, 16
    prompt_kv = torch.randn(1, 2, 1, 2, p, 256, dtype=torch.bfloat16, device="npu") * 0.5
    assert hf8_ops._can_run_action_cube(prompt_kv, rows, 8, 2, 256, 64)

    k_q, k_s, v_q, v_s = hf8_ops.hifloat8_quant_prefill_kv(prompt_kv[0])
    assert k_q.shape == (2, p, 256) and v_q.shape == (2, p, 256)
    assert k_s.shape == (1,) and v_s.shape == (1,)

    q_bf16 = torch.randn(8, p, 256, dtype=torch.bfloat16, device="npu") * 0.5
    q_q, q_s = table.hifloat8_quantize(q_bf16, per_tensor=True)
    gate = torch.randn(p, 2048, dtype=torch.bfloat16, device="npu") * 0.5
    o_cube = hf8_ops.hifloat8_cube_prefill_causal(q_q, None, k_q, k_s, v_q, v_s, gate, q_scale=q_s, scale=256 ** -0.5)
    o_ref = ref.gated_causal_attention(
        q_bf16.transpose(0, 1).cpu(), prompt_kv[0, 0, 0].transpose(0, 1).cpu(),
        prompt_kv[0, 1, 0].transpose(0, 1).cpu(), gate.cpu(), scale=256 ** -0.5,
    )
    rel = float((o_cube.cpu().float() - o_ref.float()).norm() / o_ref.float().norm())
    assert rel < 0.08

    # Action split-KV path with emit_hf8=True: populate action K/V rows and verify numerical parity.
    cache_hf8, kv_scales, _ = hf8_ops.hifloat8_quant_prompt_kv(prompt_kv, rows)
    k_s_act, v_s_act = kv_scales[0, 0:1], kv_scales[0, 1:2]
    k_act = torch.randn(2, rows, 256, dtype=torch.bfloat16, device="npu") * 0.5
    v_act = torch.randn(2, rows, 256, dtype=torch.bfloat16, device="npu") * 0.5
    cache_hf8[0, 0, 0, :, p : p + rows] = table.hifloat8_quantize(k_act, scale=k_s_act, per_tensor=True)[0]
    cache_hf8[0, 1, 0, :, p : p + rows] = table.hifloat8_quantize(v_act, scale=v_s_act, per_tensor=True)[0]

    q_act = torch.randn(8, rows, 256, dtype=torch.bfloat16, device="npu") * 0.5
    qa_q, qa_s = table.hifloat8_quantize(q_act, per_tensor=True)
    gate_act = torch.randn(rows, 2048, dtype=torch.bfloat16, device="npu") * 0.5

    k_full_cpu = torch.cat((prompt_kv[0, 0, 0], k_act), dim=1).transpose(0, 1).unsqueeze(0).cpu()
    v_full_cpu = torch.cat((prompt_kv[0, 1, 0], v_act), dim=1).transpose(0, 1).unsqueeze(0).cpu()
    o_act_ref = ref.gated_kvcache_attention(
        q_act.transpose(0, 1).unsqueeze(0).cpu(),
        k_full_cpu,
        v_full_cpu,
        torch.tensor([p], dtype=torch.int32),
        p,
        gate_act.unsqueeze(0).cpu(),
        scale=256 ** -0.5,
        q_scale=qa_s.cpu(),
        k_scale=k_s_act.cpu(),
        v_scale=v_s_act.cpu(),
    ).reshape(rows, 2048)

    out_s = torch.tensor(
        [max(float(o_act_ref.float().abs().amax().item()) / ref.HIFLOAT8_DYN_MAX, 1e-6)],
        dtype=torch.float32,
        device="npu",
    )
    oq, os_out = hf8_ops.hifloat8_cube_action_splitkv(
        qa_q, None, cache_hf8[0, 0], cache_hf8[0, 1], k_s_act, v_s_act, gate_act,
        seq_len=p + rows, scale=256 ** -0.5, q_scale=qa_s, emit_hf8=True, out_scale=out_s,
    )
    assert oq.shape == (rows, 2048) and oq.dtype == torch.uint8 and os_out.shape == (1,)
    o_act = ref.dequantize(oq.cpu(), os_out.cpu())
    rel_act = float((o_act.float() - o_act_ref.float()).norm() / o_act_ref.float().norm())
    assert rel_act < 0.08, f"action split-KV emit_hf8 relative L2 error too high: {rel_act:.4f}"

    # Verify split-KV reduction beyond 16 chunks (n_chunks = 25, seq_len = 1552 <= 4096) and shared QKV bias+RoPE.
    p_long = 1536
    prompt_long = torch.randn(1, 2, 1, 2, p_long, 256, dtype=torch.bfloat16, device="npu") * 0.5
    assert hf8_ops._can_run_action_cube(prompt_long, rows, 8, 2, 256, 64)
    cache_long, kv_s_long, _ = hf8_ops.hifloat8_quant_prompt_kv(prompt_long, rows)
    ks_l, vs_l = kv_s_long[0, 0:1], kv_s_long[0, 1:2]
    cache_long[0, 0, 0, :, p_long : p_long + rows] = table.hifloat8_quantize(k_act, scale=ks_l, per_tensor=True)[0]
    cache_long[0, 1, 0, :, p_long : p_long + rows] = table.hifloat8_quantize(v_act, scale=vs_l, per_tensor=True)[0]
    o_long_npu = hf8_ops.hifloat8_cube_action_splitkv(
        qa_q, None, cache_long[0, 0], cache_long[0, 1], ks_l, vs_l, gate_act,
        seq_len=p_long + rows, scale=256 ** -0.5, q_scale=qa_s, emit_hf8=False,
    )
    k_long_cpu = torch.cat((prompt_long[0, 0, 0], k_act), dim=1).transpose(0, 1).unsqueeze(0).cpu()
    v_long_cpu = torch.cat((prompt_long[0, 1, 0], v_act), dim=1).transpose(0, 1).unsqueeze(0).cpu()
    o_long_ref = ref.gated_kvcache_attention(
        q_act.transpose(0, 1).unsqueeze(0).cpu(), k_long_cpu, v_long_cpu,
        torch.tensor([p_long], dtype=torch.int32), p_long, gate_act.unsqueeze(0).cpu(),
        scale=256 ** -0.5, q_scale=qa_s.cpu(), k_scale=ks_l.cpu(), v_scale=vs_l.cpu(),
    ).reshape(rows, 2048)
    rel_long = float((o_long_npu.cpu().float() - o_long_ref.float()).norm() / o_long_ref.float().norm())
    assert rel_long < 0.08, f"long-context (n_chunks=25) action split-KV relative L2 error too high: {rel_long:.4f}"

    # Boundary chunk counts n_chunks=1 (seq_len=64) and n_chunks=64 (seq_len=4096, max 179 KB UB)
    # with non-multiple-of-8 Sq=10 (sq_stride=16 != 10), per-row Q scales, FlashMask, and dynamic out_scales.
    sq_unaligned = 10
    for seq_b in (64, 4096):
        q_ubf = torch.randn(1, 8, sq_unaligned, 256, dtype=torch.bfloat16, device="npu") * 0.4
        k_ubf = torch.randn(1, 2, seq_b, 256, dtype=torch.bfloat16, device="npu") * 0.4
        v_ubf = torch.randn(1, 2, seq_b, 256, dtype=torch.bfloat16, device="npu") * 0.4
        gate_u = torch.randn(sq_unaligned, 2048, dtype=torch.bfloat16, device="npu") * 0.5
        q_rs_u = (q_ubf.permute(0, 2, 1, 3).reshape(sq_unaligned, 2048).float().abs().amax(dim=-1)
                  / ref.HIFLOAT8_DYN_MAX).clamp_min(1e-5)
        q_uq = torch.stack([
            table.hifloat8_quantize(q_ubf[0, :, r, :], scale=q_rs_u[r : r + 1], per_tensor=True)[0]
            for r in range(sq_unaligned)
        ], dim=1).unsqueeze(0)
        k_uq, k_us = table.hifloat8_quantize(k_ubf, per_tensor=True)
        v_uq, v_us = table.hifloat8_quantize(v_ubf, per_tensor=True)
        fm_u = torch.zeros((1, seq_b, 2), dtype=torch.int32, device="npu")
        fm_u[:, :, 0] = sq_unaligned
        if seq_b >= 128:
            fm_u[:, 64:128, 0] = 0
        fm_u[:, -3:, 1] = 2

        oq_u, os_u = hf8_ops.hifloat8_cube_action_splitkv(
            q_uq, q_rs_u, k_uq, v_uq, k_us, v_us, gate_u,
            seq_len=seq_b, flash_mask=fm_u, scale=256 ** -0.5, emit_hf8=True, out_scale=None,
        )
        assert oq_u.shape == (sq_unaligned, 2048) and os_u.shape == (sq_unaligned,)
        o_u_deq = torch.stack([ref.dequantize(oq_u[r].cpu(), os_u[r : r + 1].cpu()) for r in range(sq_unaligned)])
        q_u_deq = torch.stack([
            ref.dequantize(q_uq[0, :, r, :].cpu(), q_rs_u[r : r + 1].cpu()) for r in range(sq_unaligned)
        ], dim=1).unsqueeze(0)
        k_u_deq = ref.dequantize(k_uq.cpu(), k_us.cpu()).repeat_interleave(4, dim=1)
        v_u_deq = ref.dequantize(v_uq.cpu(), v_us.cpu()).repeat_interleave(4, dim=1)
        sc_u = torch.matmul(q_u_deq, k_u_deq.transpose(-1, -2)) * (256 ** -0.5)
        r_idx = torch.arange(sq_unaligned)[None, :, None]
        fm_c = fm_u.cpu()
        vis_u = (r_idx < fm_c[:, None, :, 0]) & (r_idx >= fm_c[:, None, :, 1])
        sc_u = sc_u.masked_fill(~vis_u[:, None, :, :], float("-inf"))
        emp_u = (sc_u == float("-inf")).all(dim=-1, keepdim=True)
        pr_u = sc_u.masked_fill(emp_u, 0.0).softmax(dim=-1)
        o_u_ref = (torch.matmul(pr_u, v_u_deq).masked_fill(emp_u, 0.0)
                   .permute(0, 2, 1, 3).reshape(sq_unaligned, 2048) * torch.sigmoid(gate_u.cpu().float()))
        rel_u = float((o_u_deq - o_u_ref).norm() / o_u_ref.norm())
        assert rel_u < 0.06, f"boundary split-KV seq_len={seq_b} Sq=10 error too high: {rel_u:.4f}"

    # Verify deduplicated QKV + FP32 bias + RoPE + KV-cache write (mx_qkv_bias_rope_kvcache shared path).
    from xinfer.ops.backends.ascend.mxfp8.qkv_rope import fuse_qkv_bias_rope_kvcache

    for m_qkv in (16, 128):
        x_in = torch.randn(m_qkv, 256, dtype=torch.bfloat16, device="npu") * 0.5
        w_in = torch.randn(2560, 256, dtype=torch.bfloat16, device="npu") * 0.1
        b_in = torch.randn(2560, dtype=torch.bfloat16, device="npu") * 0.2
        xq, xs = table.hifloat8_quantize(x_in, per_tensor=True)
        wq, ws = table.hifloat8_quantize(w_in, per_tensor=True)
        angles = torch.randn(m_qkv, 64, dtype=torch.float32, device="npu")
        cos_t, sin_t = angles.cos(), angles.sin()
        kc_f = torch.zeros(2, m_qkv + 8, 128, dtype=torch.bfloat16, device="npu")
        vc_f = torch.zeros_like(kc_f)
        qf, _, _ = ep.kvcache_bias_rope(
            (xq, xs), (wq, ws), b_in, cos_t, sin_t, kc_f, vc_f, 16, 2, 128, start=4, q_bnsd=True
        )
        kc_r = torch.zeros_like(kc_f, device="cpu")
        vc_r = torch.zeros_like(vc_f, device="cpu")
        monkey_y = ref.gemm(xq.cpu(), xs.cpu(), wq.cpu(), ws.cpu(), None).to(torch.bfloat16)
        qr, _, _ = fuse_qkv_bias_rope_kvcache(
            monkey_y, b_in.cpu(), cos_t.cpu(), sin_t.cpu(), kc_r, vc_r, 16, 2, 128, start=4, q_bnsd=True
        )
        sl = slice(4, 4 + m_qkv)
        assert torch.allclose(qf.cpu().float(), qr.float(), atol=5e-2, rtol=5e-2)
        assert torch.allclose(kc_f[:, sl].cpu().float(), kc_r[:, sl].float(), atol=5e-2, rtol=5e-2)
        assert torch.allclose(vc_f[:, sl].cpu().float(), vc_r[:, sl].float(), atol=5e-2, rtol=5e-2)

    y8 = torch.randn(8, 12 * 128, dtype=torch.bfloat16, device="npu")
    kc8 = torch.zeros(2, 16, 128, dtype=torch.bfloat16, device="npu")
    vc8 = torch.zeros_like(kc8)
    with pytest.raises(ValueError, match="matching last dim"):
        fuse_qkv_bias_rope_kvcache(
            y8, None, torch.ones(8, 64, device="npu"), torch.ones(16, 32, device="npu"), kc8, vc8, 8, 2, 128
        )
    with pytest.raises(ValueError, match=">=1-D"):
        fuse_qkv_bias_rope_kvcache(
            y8, None, torch.tensor(1.0, device="npu"), torch.tensor(0.0, device="npu"), kc8, vc8, 8, 2, 128
        )


def test_swiglu_calibration_matches_hf8_swiglu_static_quant_kernel():
    """Verify FP32 SwiGLU calibration matches fused hf8_swiglu_static_quant and CPU solve_layer bitwise on NPU."""
    import importlib.util
    import sys
    from pathlib import Path

    tool_path = Path(__file__).resolve().parents[3] / "tools" / "quantize_hifp8.py"
    spec = importlib.util.spec_from_file_location("quantize_hifp8_ascend_test", tool_path)
    quantize_hifp8 = importlib.util.module_from_spec(spec)
    sys.modules["quantize_hifp8_ascend_test"] = quantize_hifp8
    spec.loader.exec_module(quantize_hifp8)

    table = _npu_table()
    torch.manual_seed(0)
    rows, inter, out_dim = 64, 256, 128
    gu_bf16 = (torch.randn(rows, 2 * inter, dtype=torch.float32, device="npu") * 3.0).to(torch.bfloat16)
    gu_bf16[:, 3] *= 6.0
    gu_bf16[:, inter + 3] *= 8.0
    scale = torch.tensor([4.74054], dtype=torch.float32, device="npu")

    q_aot = torch.empty((rows, inter), dtype=torch.uint8, device="npu")
    assert _aot.launch("hf8_swiglu_static_quant", (q_aot, gu_bf16.contiguous(), scale), (rows, inter))
    q_kernel, s_kernel = table.hifloat8_silu_mul_quantize(gu_bf16, scale=scale, per_tensor=True)
    assert torch.equal(q_kernel, q_aot) and torch.equal(s_kernel, scale)

    h32 = torch.nn.functional.silu(gu_bf16[:, :inter].float()) * gu_bf16[:, inter:].float()
    q_calib = quantize_hifp8._quantize_tensor(h32, scale)
    assert torch.equal(q_calib, q_kernel)

    q_extra_bf16 = quantize_hifp8._quantize_tensor(h32.to(torch.bfloat16), scale)
    assert not torch.equal(q_extra_bf16, q_kernel)

    w_dn = (torch.randn(out_dim, inter, dtype=torch.float32, device="npu") * 0.1).to(torch.bfloat16)
    act_amax = float(h32.abs().amax().item())
    solved_npu = quantize_hifp8.solve_layer(w_dn, h32, act_amax)
    solved_cpu = quantize_hifp8.solve_layer(w_dn.cpu(), h32.cpu(), act_amax)
    assert torch.equal(solved_npu["act_scale"].cpu(), solved_cpu["act_scale"])
    assert torch.equal(solved_npu["weight_scale"].cpu(), solved_cpu["weight_scale"])
    assert torch.equal(solved_npu["weight_q"].cpu(), solved_cpu["weight_q"])

    # Edge contracts: 0-D scalar scale, non-contiguous FP32 slice, scale <= 0, and IEEE special values (NaN -> 0x80).
    s_0d = torch.tensor(4.74054, dtype=torch.float32, device="npu")
    assert torch.equal(quantize_hifp8._quantize_tensor(h32[:, :128], s_0d), q_kernel[:, :128])
    special = torch.tensor(
        [[0.0, -0.0, 1e-9, -1e-9, float("inf"), float("-inf"), float("nan"), 4.74054 * 32768.0]],
        dtype=torch.float32,
        device="npu",
    )
    assert torch.equal(
        quantize_hifp8._quantize_tensor(special, scale).cpu(),
        quantize_hifp8._quantize_tensor(special.cpu(), scale.cpu()),
    )
    for bad_s in (0.0, -1.0):
        sb = torch.tensor([bad_s], dtype=torch.float32, device="npu")
        assert torch.equal(
            quantize_hifp8._quantize_tensor(special, sb).cpu(),
            quantize_hifp8._quantize_tensor(special.cpu(), sb.cpu()),
        )

