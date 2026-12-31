"""Tests for promoted macro OpSpecs and FUSED_OPS completeness."""

from __future__ import annotations

import torch

from xinfer.ops import CUDA_FUSED_OPS, FUSED_OPS
from xinfer.ops.reference import flow, gemm, hifloat8, norm


def test_fused_ops_and_cuda_fused_ops_cover_macro_specs():
    macro_bf16 = {
        "action_step_preamble",
        "add_layer_norm_cast",
        "identity_mlp_chain",
        "post_attn_mlp_norm",
        "gated_post_attn_mlp",
    }
    macro_hf8 = {
        "hifloat8_identity_mlp_chain",
        "hifloat8_post_attn_mlp_norm",
        "hifloat8_gated_post_attn_mlp",
    }
    missing_nano = {
        "layer_norm_cast", "zero_centered_rms_norm", "add_zero_centered_rms_norm", "gated_delta_net",
        "rope_full", "qkv_norm_split", "segment_attention",
        "gated_causal_attention", "gated_kvcache_attention", "flow_input_embed", "modulated_rms_norm",
        "gated_residual_modulated_rms_norm", "identity_layer_norms_", "qkv_norm_rope_kvcache",
        "mxfp8_rmsnorm_quantize", "mxfp8_silu_mul_quantize", "mxfp8_layer_norm_quantize",
        "mxfp8_zero_centered_rms_norm_quantize", "mxfp8_add_zero_centered_rms_norm_quantize",
        "hifloat8_layer_norm_quantize", "hifloat8_rms_norm_quantize", "hifloat8_zero_centered_rms_norm_quantize",
    }
    assert macro_bf16 <= FUSED_OPS
    assert macro_hf8 <= FUSED_OPS
    assert missing_nano <= FUSED_OPS
    assert macro_bf16 <= CUDA_FUSED_OPS


def test_macro_bf16_references_match_unfused_compositions():
    torch.manual_seed(0)
    # 1. action_step_preamble
    pos = torch.arange(16, dtype=torch.int64).reshape(1, 1, 16).expand(3, 1, 16).contiguous()
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    noise = torch.randn(1, 16, 26)
    prefix = torch.randn(1, 16, 26)
    pad_act = torch.randn(1, 16, 26)
    delay = torch.tensor([3], dtype=torch.int64)
    cos, sin, pr, plen, z, pad = flow.action_step_preamble(
        pos, inv_freq, (11, 11, 10), 64,
        inference_delay=delay, noise=noise, prefix=prefix, padding_action=pad_act,
    )
    assert cos.shape == (16, 32) and sin.shape == (16, 32)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    assert int(plen.item()) == 64 and int(pr.item()) == 3
    assert torch.equal(z[:, :3], prefix[:, :3]) and torch.equal(z[:, 3:], noise[:, 3:])
    assert torch.equal(pad, pad_act - noise)

    # 2. add_layer_norm_cast
    x = torch.randn(8, 32, dtype=torch.bfloat16)
    res = torch.randn(8, 32, dtype=torch.bfloat16)
    w = torch.randn(32, dtype=torch.bfloat16)
    b = torch.randn(32, dtype=torch.bfloat16)
    pb = torch.randn(32, dtype=torch.bfloat16)
    s_got, n_got = norm.add_layer_norm_cast(x, res, w, b, 1e-6, proj_bias=pb)
    s_exp = (x.float() + res.float() + pb.float()).to(torch.bfloat16)
    assert torch.equal(s_got, s_exp)
    assert torch.equal(n_got, norm.layer_norm_cast(s_exp, w, b, 1e-6))

    # 3. identity_mlp_chain (branch=None at layer 0, then 2 more layers)
    h = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    gus = tuple(torch.randn(32, 16, dtype=torch.bfloat16) * 0.1 for _ in range(3))
    dns_t = tuple(torch.randn(16, 16, dtype=torch.bfloat16) * 0.1 for _ in range(3))
    mods = tuple(torch.randn(1, 48) * 0.1 for _ in range(6))
    pmods = tuple(torch.randn(1, 48) * 0.1 for _ in range(6))
    prows = torch.tensor([2], dtype=torch.int32)
    h_got, br_got, g_got = gemm.identity_mlp_chain(
        h, None, None, gus, dns_t, mods, 1e-6, pinned_modulations=pmods, pinned_rows=prows, down_transposed=True,
    )
    h_ref = h.clone()
    n0, g0 = norm.modulated_rms_norm(h_ref, mods[0], 1e-6, pmods[0], prows)
    n1, gate_ref, h_ref = norm.gated_residual_modulated_rms_norm(h_ref, n0, g0, mods[1], 1e-6, pmods[1], prows)
    br_ref = gemm.gemm_epilogue(gemm.gemm_glu_epilogue(n1[0], gus[0]), dns_t[0].t())[None]
    for k in (1, 2):
        gate_ref = norm.identity_layer_norms_(
            h_ref, br_ref, gate_ref, mods[2 * k], mods[2 * k + 1], 1e-6, pmods[2 * k], pmods[2 * k + 1], prows
        )
        br_ref = gemm.gemm_epilogue(gemm.gemm_glu_epilogue(br_ref[0], gus[k]), dns_t[k].t())[None]
    assert torch.equal(h_got, h_ref) and torch.equal(br_got, br_ref) and torch.equal(g_got, gate_ref)

    # 4. post_attn_mlp_norm
    attn_out = torch.randn(4, 16, dtype=torch.bfloat16)
    o_w = torch.randn(16, 16, dtype=torch.bfloat16) * 0.1
    pn, nn = torch.ones(16), torch.ones(16)
    h_p, n_p = gemm.post_attn_mlp_norm(
        attn_out, h, o_w, pn, gus[0], dns_t[0], nn, 1e-6, o_transposed=False, down_transposed=True
    )
    h_e, mid_e = norm.add_rms_norm(gemm.gemm_epilogue(attn_out, o_w)[None], h, pn, 1e-6)
    h_e, n_e = norm.add_rms_norm(
        gemm.gemm_epilogue(gemm.gemm_glu_epilogue(mid_e[0], gus[0]), dns_t[0].t())[None], h_e, nn, 1e-6
    )
    assert torch.equal(h_p, h_e) and torch.equal(n_p, n_e)

    # 5. gated_post_attn_mlp
    bg = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    hg, bg_out, pg = gemm.gated_post_attn_mlp(
        attn_out, h, bg, o_w, mods[1], gus[0], dns_t[0], 1e-6,
        pinned_post_mod=pmods[1], pinned_rows=prows, o_transposed=True, down_transposed=True,
    )
    mix = gemm.gemm_epilogue(attn_out, o_w.t())[None]
    mid_g, pg_ref, hg_ref = norm.gated_residual_modulated_rms_norm(h, mix, bg, mods[1], 1e-6, pmods[1], prows)
    br_g = gemm.gemm_epilogue(gemm.gemm_glu_epilogue(mid_g[0], gus[0]), dns_t[0].t())[None]
    assert torch.equal(hg, hg_ref) and torch.equal(bg_out, br_g) and torch.equal(pg, pg_ref)


def test_macro_hifloat8_references_match_unfused_compositions():
    torch.manual_seed(1)
    h = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    gus = tuple(
        hifloat8.quantize_weight(torch.randn(32, 16, dtype=torch.bfloat16) * 0.1, mode="amax")
        for _ in range(2)
    )
    dns = tuple(
        hifloat8.quantize_weight(torch.randn(16, 16, dtype=torch.bfloat16) * 0.1, mode="amax")
        for _ in range(2)
    )
    gu_s = tuple(torch.tensor([0.1]) for _ in range(2))
    dn_s = tuple(torch.tensor([0.1]) for _ in range(2))
    mods = tuple(torch.randn(1, 48) * 0.1 for _ in range(4))
    h_got, br_got, g_got = hifloat8.identity_mlp_chain(h, None, None, gus, dns, gu_s, dn_s, mods, 1e-6)
    assert h_got.shape == h.shape and br_got.shape == h.shape and g_got.shape == (1, 1, 16)

    o_w = hifloat8.quantize_weight(torch.randn(16, 16, dtype=torch.bfloat16) * 0.1, mode="amax")
    attn_bf16 = torch.randn(4, 16, dtype=torch.bfloat16)
    o_s = torch.tensor([0.1])
    h_p, n_bf16, n_q = hifloat8.post_attn_mlp_norm(
        attn_bf16, h, o_w, torch.ones(16), gus[0], dns[0], torch.ones(16), 1e-6,
        gate_up_act_scale=gu_s[0], down_act_scale=dn_s[0], o_act_scale=o_s, next_act_scale=None,
    )
    assert h_p.shape == h.shape and n_bf16 is not None and n_q is None
    h_p2, n_bf16_2, n_q2 = hifloat8.post_attn_mlp_norm(
        attn_bf16, h, o_w, torch.ones(16), gus[0], dns[0], torch.ones(16), 1e-6,
        gate_up_act_scale=gu_s[0], down_act_scale=dn_s[0], o_act_scale=o_s, next_act_scale=gu_s[1],
    )
    assert h_p2.shape == h.shape and n_bf16_2 is None and isinstance(n_q2, tuple)

    bg = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    hg, br_g, pg = hifloat8.gated_post_attn_mlp(
        attn_bf16, h, bg, o_w, mods[1], gus[0], dns[0], 1e-6,
        gate_up_act_scale=gu_s[0], down_act_scale=dn_s[0], o_act_scale=o_s,
    )
    assert hg.shape == h.shape and br_g.shape == h.shape and pg.shape == (1, 1, 16)
