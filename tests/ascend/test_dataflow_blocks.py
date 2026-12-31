"""Ascend 950DT BF16 & MXFP8 dataflow kernel parity, fallback, and NPUGraph determinism tests."""

from __future__ import annotations

from pathlib import Path
import re

import pytest
import torch
import torch.nn.functional as F

from xinfer import ops
from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend.bf16 import attn as bf16_attn
from xinfer.ops.backends.ascend.bf16 import gemm as bf16_gemm
from xinfer.ops.backends.ascend.mxfp8 import ops as mx_ops
from xinfer.ops.reference import mxfp8 as ref_mx
from xinfer.ops.reference import norm as ref_norm
from xinfer.platforms import resolve_platform


def _has_npu() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


npu_required = pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item())


def _mean_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().mean().item())


def _tables():
    plat = resolve_platform("npu:0")
    return ops.registry.build_table(plat), ops.registry.build_table(
        plat,
        backends={
            "identity_mlp_chain": "ascend:kernels",
            "post_attn_mlp_norm": "ascend:kernels",
            "gated_post_attn_mlp": "ascend:kernels",
            "qkv_rope_kvcache": "ascend:kernels",
            "gemm_epilogue": "ascend:kernels",
            "gemm_glu_epilogue": "ascend:kernels",
        },
    )


def test_dataflow_domain_naming_purge():
    banned = re.compile(r"\b(?:m[1-4]|phase[12]|track[0-9]+|action_identity_block3)\b")
    for root in (
        _REPO_ROOT / "xinfer" / "ops" / "backends" / "ascend" / "src" / "dataflow",
        _REPO_ROOT / "xinfer" / "ops" / "backends" / "ascend" / "dataflow",
    ):
        for path in root.rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            assert not banned.search(path.name), f"banned milestone filename: {path}"
            text = path.read_text(encoding="utf-8", errors="ignore")
            m = banned.search(text)
            assert m is None, f"banned milestone identifier {m.group(0)!r} in {path}"


@npu_required
def test_dataflow_compiled_symbols_and_priority():
    assert _native.enabled(), "xinfer_kernels_ascend.so must be loaded on Ascend NPU"
    lib = _native.core_library()
    tvm_lib = _native.lib
    expected_kernels = (
        "dataflow_adarms_single",
        "dataflow_adarms_gated",
        "dataflow_adarms_double",
        "dataflow_action_preamble",
        "dataflow_identity_mlp_chain",
        "dataflow_post_attn_mlp_norm",
        "dataflow_gated_post_attn_mlp",
        "dataflow_action_qkv_norm_rope_kvcache",
        "dataflow_action_attn_scan64_d256",
        "dataflow_action_attn_reduce_d256",
        "dataflow_action_euler_head",
        "dataflow_action_qkv_rope_kvcache",
        "dataflow_action_attn_scan64_d128",
        "dataflow_action_attn_reduce_d128",
        "dataflow_vision_gemm_epilogue",
        "dataflow_vision_layernorm_cast",
        "dataflow_vision_res_layernorm",
        "dataflow_prefill_gemm_swiglu",
        "dataflow_prefill_gdn_prestate",
        "dataflow_prefill_qkv_norm_split",
        "dataflow_prefill_rope_d64_bhsd",
        "dataflow_prefill_attn_gate",
    )
    for name in expected_kernels:
        has_c = lib is not None and _native.has_symbol(lib, f"xinfer_aot_{name}_call")
        has_ffi = tvm_lib is not None and hasattr(tvm_lib, name)
        assert has_c or has_ffi, f"missing compiled symbol for {name}"

    table, kern_table = _tables()
    for op_name in (
        "identity_mlp_chain",
        "post_attn_mlp_norm",
        "gated_post_attn_mlp",
        "qkv_rope_kvcache",
        "gemm_epilogue",
        "gemm_glu_epilogue",
    ):
        assert table.selection(op_name).name == "ascend:dataflow"
        assert table.selection(op_name).priority == 15
        assert kern_table.selection(op_name).name == "ascend:kernels"
        assert kern_table.selection(op_name).priority == 10
    # D=128 prefix_kvcache_attention stays on 1-wave KEY_TILE=128 ascend:kernels.
    assert table.selection("prefix_kvcache_attention").name == "ascend:kernels"
    assert table.selection("prefix_kvcache_attention").priority == 10


@npu_required
def test_05_action_post_attn_mlp_norm_parity_and_graph():
    torch.manual_seed(0)
    dev = torch.device("npu:0")
    df_table, _ = _tables()
    attn_out = (torch.randn(1, 16, 2048, dtype=torch.bfloat16) * 0.25).to(dev)
    residual = (torch.randn(1, 16, 1024, dtype=torch.bfloat16) * 0.25).to(dev)
    o_t = (torch.randn(2048, 1024, dtype=torch.bfloat16) * 0.05).to(dev)
    post_norm = (torch.randn(1024, dtype=torch.float32) * 0.1 + 1.0).to(dev)
    gate_up = (torch.randn(4096, 1024, dtype=torch.bfloat16) * 0.05).to(dev)
    down_t = (torch.randn(2048, 1024, dtype=torch.bfloat16) * 0.05).to(dev)
    next_norm = (torch.randn(1024, dtype=torch.float32) * 0.1 + 1.0).to(dev)
    eps = 1e-6

    ref_h, ref_norm = bf16_gemm.post_attn_mlp_norm(
        attn_out, residual, o_t, post_norm, gate_up, down_t, next_norm, eps,
        o_transposed=True, down_transposed=True,
    )
    with ops.use_ops(df_table) as df_ops:
        h_df, norm_df = df_ops.post_attn_mlp_norm(
            attn_out, residual, o_t, post_norm, gate_up, down_t, next_norm, eps,
            o_transposed=True, down_transposed=True,
        )
        torch.npu.synchronize(dev)
        assert _cosine(h_df, ref_h) >= 0.999
        assert _mean_abs(h_df, ref_h) <= 0.01
        assert _cosine(norm_df, ref_norm) >= 0.999
        assert _mean_abs(norm_df, ref_norm) <= 0.01

        stream = torch.npu.Stream(device=dev)
        with torch.npu.stream(stream):
            df_ops.post_attn_mlp_norm(
                attn_out, residual, o_t, post_norm, gate_up, down_t, next_norm, eps,
                o_transposed=True, down_transposed=True,
            )
        stream.synchronize()
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=stream):
            g_h, g_norm = df_ops.post_attn_mlp_norm(
                attn_out, residual, o_t, post_norm, gate_up, down_t, next_norm, eps,
                o_transposed=True, down_transposed=True,
            )
        g.replay()
        torch.npu.synchronize(dev)
        assert torch.equal(g_h, h_df)
        assert torch.equal(g_norm, norm_df)


@npu_required
def test_05_action_qkv_rope_and_prefix_attention_parity():
    torch.manual_seed(1)
    dev = torch.device("npu:0")
    df_table, _ = _tables()
    cap, p, horizon, heads, kv_heads, d = 512, 448, 16, 16, 2, 128
    x = (torch.randn(horizon, 1024, dtype=torch.bfloat16) * 0.25).to(dev)
    w_qkv = (torch.randn(2560, 1024, dtype=torch.bfloat16) * 0.05).to(dev)
    bias = (torch.randn(2560, dtype=torch.bfloat16) * 0.05).to(dev)
    angles = torch.randn(horizon, d // 2, dtype=torch.float32)
    cos = angles.cos().to(dev)
    sin = angles.sin().to(dev)

    k_base = (torch.randn(1, kv_heads, cap, d, dtype=torch.bfloat16) * 0.1).to(dev)
    v_base = (torch.randn(1, kv_heads, cap, d, dtype=torch.bfloat16) * 0.1).to(dev)
    k_ref = k_base.clone()
    v_ref = v_base.clone()
    k_df = k_base.clone()
    v_df = v_base.clone()

    q_ref = bf16_gemm.qkv_rope_kvcache(x, w_qkv, bias, cos, sin, k_ref[0], v_ref[0], p, heads, kv_heads, d)
    with ops.use_ops(df_table) as df_ops:
        q_df = df_ops.qkv_rope_kvcache(x, w_qkv, bias, cos, sin, k_df[0], v_df[0], p, heads, kv_heads, d)
        torch.npu.synchronize(dev)
        assert _cosine(q_df, q_ref) >= 0.999
        assert _mean_abs(q_df, q_ref) <= 0.01
        assert _cosine(k_df[:, :, p : p + horizon, :], k_ref[:, :, p : p + horizon, :]) >= 0.999
        assert _cosine(v_df[:, :, p : p + horizon, :], v_ref[:, :, p : p + horizon, :]) >= 0.999

        prefix_len = torch.tensor([p], dtype=torch.int32, device=dev)
        o_ref = bf16_attn.prefix_kvcache_attention(
            q_ref.view(1, horizon, heads, d), k_ref.transpose(1, 2), v_ref.transpose(1, 2), prefix_len, p,
        )
        o_df = df_ops.prefix_kvcache_attention(
            q_df.view(1, horizon, heads, d), k_df.transpose(1, 2), v_df.transpose(1, 2), prefix_len, p,
        )
        torch.npu.synchronize(dev)
        assert tuple(o_df.shape) == (1, horizon, heads * d)
        assert _cosine(o_df, o_ref) >= 0.999
        assert _mean_abs(o_df, o_ref) <= 0.01


@npu_required
@pytest.mark.parametrize("with_pinned", [False, True])
def test_nano_action_blocks_parity_and_graph(with_pinned: bool):
    torch.manual_seed(2)
    dev = torch.device("npu:0")
    df_table, _ = _tables()
    eps = 1e-6
    h = (torch.randn(1, 16, 1024, dtype=torch.bfloat16) * 0.25).to(dev)
    attn_out = (torch.randn(1, 16, 2048, dtype=torch.bfloat16) * 0.25).to(dev)
    gate_rows = 16 if with_pinned else 1
    br_gate = (torch.randn(1, gate_rows, 1024, dtype=torch.bfloat16) * 0.2 + 0.5).to(dev)
    o_t = (torch.randn(2048, 1024, dtype=torch.bfloat16) * 0.05).to(dev)
    gu = (torch.randn(4096, 1024, dtype=torch.bfloat16) * 0.05).to(dev)
    dn_t = (torch.randn(2048, 1024, dtype=torch.bfloat16) * 0.05).to(dev)
    post_mod = (torch.randn(1, 3072, dtype=torch.float32) * 0.1).to(dev)
    ppost_mod = (torch.randn(1, 3072, dtype=torch.float32) * 0.1).to(dev) if with_pinned else None
    prows = torch.tensor([4], dtype=torch.int32, device=dev) if with_pinned else None

    ref_h, ref_br, ref_g = bf16_gemm.gated_post_attn_mlp(
        attn_out, h, br_gate, o_t, post_mod, gu, dn_t, eps,
        pinned_post_mod=ppost_mod, pinned_rows=prows, o_transposed=True, down_transposed=True,
    )
    with ops.use_ops(df_table) as df_ops:
        df_h, df_br, df_g = df_ops.gated_post_attn_mlp(
            attn_out, h, br_gate, o_t, post_mod, gu, dn_t, eps,
            pinned_post_mod=ppost_mod, pinned_rows=prows, o_transposed=True, down_transposed=True,
        )
        torch.npu.synchronize(dev)
        assert _cosine(df_h, ref_h) >= 0.999
        assert _cosine(df_br, ref_br) >= 0.999
        assert _cosine(df_g, ref_g) >= 0.999

        gu_list = [(torch.randn(4096, 1024, dtype=torch.bfloat16) * 0.05).to(dev) for _ in range(3)]
        dn_list = [(torch.randn(2048, 1024, dtype=torch.bfloat16) * 0.05).to(dev) for _ in range(3)]
        mods = [(torch.randn(1, 3072, dtype=torch.float32) * 0.1).to(dev) for _ in range(6)]
        pmods = [(torch.randn(1, 3072, dtype=torch.float32) * 0.1).to(dev) for _ in range(6)] if with_pinned else None
        h_ref = h.clone()
        br_ref = h.clone()
        g_ref = br_gate.clone()
        h_ref, br_ref, g_ref = bf16_gemm.identity_mlp_chain(
            h_ref, br_ref, g_ref, gu_list, dn_list, mods, eps,
            pinned_modulations=pmods, pinned_rows=prows, down_transposed=True,
        )
        h_df = h.clone()
        br_df = h.clone()
        g_df = br_gate.clone()
        h_df, br_df, g_df = df_ops.identity_mlp_chain(
            h_df, br_df, g_df, gu_list, dn_list, mods, eps,
            pinned_modulations=pmods, pinned_rows=prows, down_transposed=True,
        )
        torch.npu.synchronize(dev)
        assert _cosine(h_df, h_ref) >= 0.999
        assert _cosine(br_df, br_ref) >= 0.999
        assert _cosine(g_df, g_ref) >= 0.999


@npu_required
def test_05_vit_and_prefill_bf16_blocks_and_fallback():
    torch.manual_seed(3)
    dev = torch.device("npu:0")
    df_table, _ = _tables()
    x_vit = (torch.randn(1024, 1280, dtype=torch.bfloat16) * 0.2).to(dev)
    gu_vit = (torch.randn(6912, 1280, dtype=torch.bfloat16) * 0.04).to(dev)
    b_vit = (torch.randn(6912, dtype=torch.bfloat16) * 0.05).to(dev)
    with ops.use_ops(df_table) as df_ops:
        out_df = df_ops.gemm_glu_epilogue(x_vit, gu_vit, bias=b_vit)
        out_ref = bf16_gemm.gemm_glu_epilogue(x_vit, gu_vit, bias=b_vit)
        torch.npu.synchronize(dev)
        assert _cosine(out_df, out_ref) >= 0.999
        assert _mean_abs(out_df, out_ref) <= 0.01

        dn_vit = (torch.randn(1280, 3456, dtype=torch.bfloat16) * 0.04).to(dev)
        res_vit = (torch.randn(1024, 1280, dtype=torch.bfloat16) * 0.2).to(dev)
        sum_df = df_ops.gemm_epilogue(out_df, dn_vit, residual=res_vit)
        sum_ref = bf16_gemm.gemm_epilogue(out_df, dn_vit, residual=res_vit)
        torch.npu.synchronize(dev)
        assert _cosine(sum_df, sum_ref) >= 0.999
        assert _mean_abs(sum_df, sum_ref) <= 0.01

        # Out-of-envelope M=8 cleanly delegates to ascend:kernels without raising.
        small_x = x_vit[:8].contiguous()
        small_out = df_ops.gemm_epilogue(small_x, gu_vit[:128], b_vit[:128], activation="gelu_tanh")
        assert tuple(small_out.shape) == (8, 128)


@npu_required
def test_mxfp8_batched_fusions_parity():
    torch.manual_seed(4)
    dev = torch.device("npu:0")
    df_table, _ = _tables()

    with ops.use_ops(df_table) as df_ops:
        # 1. silu_mul_quantize on 0.5 Prefill shape (448 x 22016)
        gu = (torch.randn(448, 22016, dtype=torch.bfloat16) * 0.3).to(dev)
        q_df, s_df = df_ops.mxfp8_silu_mul_quantize(gu, share_scale_128=True)
        ref_sw = F.silu(gu[:, :11008].float()) * gu[:, 11008:].float()
        deq_df = ref_mx.dequantize(q_df.cpu(), s_df.cpu())
        assert _cosine(deq_df, ref_sw.cpu()) >= 0.99

        # 2. rms_norm_quantize residual fusion on 0.5 Prefill shape (448 x 2048)
        x_p = (torch.randn(448, 2048, dtype=torch.bfloat16) * 0.25).to(dev)
        r_p = (torch.randn(448, 2048, dtype=torch.bfloat16) * 0.25).to(dev)
        w_p = (torch.randn(2048, dtype=torch.float32) * 0.1 + 1.0).to(dev)
        sum_df, (q_rms, s_rms) = df_ops.mxfp8_rmsnorm_quantize.add_quant(x_p, r_p, w_p, 1e-6, share_scale_128=True)
        ref_sum = (x_p.float() + r_p.float()).to(torch.bfloat16)
        expected_norm = ref_norm.rms_norm(ref_sum, w_p, 1e-6).to(torch.bfloat16)
        assert _cosine(sum_df, ref_sum) >= 0.999
        assert _cosine(ref_mx.dequantize(q_rms.cpu(), s_rms.cpu()), expected_norm.cpu()) >= 0.99

        # 3. layernorm_quantize residual fusion on Nano ViT shape (1088 x 1024)
        x_v = (torch.randn(1088, 1024, dtype=torch.bfloat16) * 0.25).to(dev)
        r_v = (torch.randn(1088, 1024, dtype=torch.bfloat16) * 0.25).to(dev)
        gw = (torch.randn(1024, dtype=torch.float32) * 0.1 + 1.0).to(dev)
        bw = (torch.randn(1024, dtype=torch.float32) * 0.1).to(dev)
        sum_ln, (q_ln, s_ln) = df_ops.mxfp8_layer_norm_quantize.add_quant(x_v, r_v, gw, bw, 1e-6)
        ref_sum_v = (x_v.float() + r_v.float()).to(torch.bfloat16)
        ref_ln = F.layer_norm(ref_sum_v.float(), (1024,), gw.float(), bw.float(), 1e-6)
        assert _cosine(sum_ln, ref_sum_v) >= 0.999
        assert _cosine(ref_mx.dequantize(q_ln.cpu(), s_ln.cpu()), ref_ln.cpu()) >= 0.99

        # 4. gelu_tanh_quantize on Nano ViT shape (1088 x 4096)
        y_gelu = (torch.randn(1088, 4096, dtype=torch.float32) * 0.5).to(dev)
        q_ge, s_ge = mx_ops._gelu_tanh_quantize(y_gelu)
        ref_ge = F.gelu(y_gelu, approximate="tanh")
        assert _cosine(ref_mx.dequantize(q_ge.cpu(), s_ge.cpu()), ref_ge.cpu()) >= 0.99
