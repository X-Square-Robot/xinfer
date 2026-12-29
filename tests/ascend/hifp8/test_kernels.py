"""Ascend 950DT hardware contract & parity tests for the 23 Calibrated Per-Tensor Static HiFP8 kernels."""

from __future__ import annotations

import pytest
import torch

from xinfer import ops
from xinfer.ops.backends.ascend import _aot
from xinfer.ops.backends.ascend.hifp8 import matmul as hf8_mm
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
    assert ep.can_run_prefill_cube(8, 2, 256, 64)

    torch.manual_seed(3)
    p, rows = 128, 16
    prompt_kv = torch.randn(1, 2, 1, 2, p, 256, dtype=torch.bfloat16, device="npu") * 0.5
    assert ep.can_run_action_cube(prompt_kv, rows, 8, 2, 256, 64)

    k_q, k_s, v_q, v_s = ep.quant_prefill_kv(prompt_kv[0])
    assert k_q.shape == (2, p, 256) and v_q.shape == (2, p, 256)
    assert k_s.shape == (1,) and v_s.shape == (1,)

    q_bf16 = torch.randn(8, p, 256, dtype=torch.bfloat16, device="npu") * 0.5
    q_q, q_s = table.hifloat8_quantize(q_bf16, per_tensor=True)
    gate = torch.randn(p, 2048, dtype=torch.bfloat16, device="npu") * 0.5
    o_cube = ep.cube_prefill_causal(q_q, None, k_q, k_s, v_q, v_s, gate, q_scale=q_s, scale=256 ** -0.5)
    o_ref = ref.gated_causal_attention(
        q_bf16.transpose(0, 1).cpu(), prompt_kv[0, 0, 0].transpose(0, 1).cpu(),
        prompt_kv[0, 1, 0].transpose(0, 1).cpu(), gate.cpu(), scale=256 ** -0.5,
    )
    rel = float((o_cube.cpu().float() - o_ref.float()).norm() / o_ref.float().norm())
    assert rel < 0.08

    # Action split-KV path with emit_hf8=True: populate action K/V rows and verify numerical parity.
    cache_hf8, kv_scales, _ = ep.quant_prompt_kv(prompt_kv, rows)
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
    oq, os_out = ep.cube_action_splitkv(
        qa_q, None, cache_hf8[0, 0], cache_hf8[0, 1], k_s_act, v_s_act, gate_act,
        seq_len=p + rows, scale=256 ** -0.5, q_scale=qa_s, emit_hf8=True, out_scale=out_s,
    )
    assert oq.shape == (rows, 2048) and oq.dtype == torch.uint8 and os_out.shape == (1,)
    o_act = ref.dequantize(oq.cpu(), os_out.cpu())
    rel_act = float((o_act.float() - o_act_ref.float()).norm() / o_act_ref.float().norm())
    assert rel_act < 0.08, f"action split-KV emit_hf8 relative L2 error too high: {rel_act:.4f}"
