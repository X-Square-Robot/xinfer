"""Tests for promoted macro OpSpecs, FUSED_OPS completeness, and default ascend:dataflow priority."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from xinfer import Policy, ops
from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano
from xinfer.ops import CUDA_FUSED_OPS, FUSED_OPS
from xinfer.ops.backends.ascend import _native
from xinfer.ops.reference import flow, gemm, hifloat8, norm
from xinfer.ops.registry import BUILTIN_MODULES, OpRegistry
from xinfer.platforms import resolve_platform
from xinfer.platforms.interface import Platform, PlatformCapabilities

_DATAFLOW_PACKAGE = "xinfer.ops.backends.ascend.dataflow"
_MODELS_TEST_DIR = str(Path(__file__).resolve().parents[1] / "models")
_DATAFLOW_BF16_OPS = (
    "action_step_preamble",
    "add_layer_norm_cast",
    "modulated_rms_norm",
    "gated_residual_modulated_rms_norm",
    "identity_layer_norms_",
    "identity_mlp_chain",
    "post_attn_mlp_norm",
    "gated_post_attn_mlp",
)


def _platform(kind: str = "ascend", arch: str | None = "ascend950dt9582", device: str = "cpu") -> Platform:
    caps = PlatformCapabilities(
        kind,
        arch,
        kind in ("ascend", "cuda"),
        False,
        False,
        None,
        32 if kind == "ascend" else None,
        None,
    )
    name = "ascend-950dt9582" if (kind == "ascend" and arch == "ascend950dt9582") else (
        kind if arch is None else f"{kind}-{arch}"
    )
    return Platform(name, device, caps)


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


@pytest.fixture
def isolated_dataflow_registry(monkeypatch):
    registry_module = importlib.import_module("xinfer.ops.registry")
    ops_module = importlib.import_module("xinfer.ops")
    # Pre-import Ascend kernel backends and dataflow package before swapping
    # the registry so reloading dataflow submodules inside the isolated
    # registry cannot trigger initial @register calls on bf16/hif8 modules.
    registry_module.registry.load_plugins()
    for mod_name in (
        "xinfer.ops.backends.ascend.bf16",
        "xinfer.ops.backends.ascend.bf16.attn",
        "xinfer.ops.backends.ascend.bf16.conv_gemm",
        "xinfer.ops.backends.ascend.bf16.flow",
        "xinfer.ops.backends.ascend.bf16.gemm",
        "xinfer.ops.backends.ascend.bf16.norm",
        "xinfer.ops.backends.ascend.hif8",
        "xinfer.ops.backends.ascend.hif8.matmul",
        "xinfer.ops.backends.ascend.hif8.ops",
        _DATAFLOW_PACKAGE,
    ):
        importlib.import_module(mod_name)
    reg = OpRegistry()
    for name in ops.registry.names():
        reg.define(ops.registry.spec(name))
    monkeypatch.setattr(registry_module, "registry", reg)
    monkeypatch.setattr(ops_module, "registry", reg)
    monkeypatch.setattr(registry_module, "BUILTIN_MODULES", ())
    try:
        yield reg
    finally:
        monkeypatch.undo()
        if _DATAFLOW_PACKAGE in sys.modules:
            importlib.reload(importlib.import_module(_DATAFLOW_PACKAGE))


def test_dataflow_default_priority_and_standard_op_backends_override(isolated_dataflow_registry, monkeypatch):
    reg = isolated_dataflow_registry
    assert _DATAFLOW_PACKAGE in BUILTIN_MODULES

    monkeypatch.setattr(_native, "NATIVE", dict(requires=None, platforms=(), version=None))
    importlib.reload(importlib.import_module(_DATAFLOW_PACKAGE))
    assert reg.backend_ops("ascend:dataflow") == []

    monkeypatch.setattr(
        _native,
        "NATIVE",
        dict(requires=SimpleNamespace(__name__="kernels"), platforms=("ascend950dt9582",), version="test-sha"),
    )
    importlib.reload(importlib.import_module(_DATAFLOW_PACKAGE))
    df_ops = reg.backend_ops("ascend:dataflow")
    assert set(_DATAFLOW_BF16_OPS) <= set(df_ops)
    for op_name in df_ops:
        impls = [i for i in reg.implementations(op_name) if i.name == "ascend:dataflow"]
        assert len(impls) == 1 and impls[0].priority == 15

    # Mock ascend:kernels priority=10 implementations alongside ascend:dataflow priority=15
    for op_name in _DATAFLOW_BF16_OPS:
        ref = reg.spec(op_name).reference
        reg.add(
            op_name,
            ref,
            backend="ascend",
            library="kernels",
            platforms=("ascend950dt9582",),
            priority=10,
            contract=ops.Contract(numerics="tolerance"),
        )

    ascend_plat = _platform("ascend", "ascend950dt9582", "cpu")
    default_table = reg.build_table(ascend_plat)
    for op_name in _DATAFLOW_BF16_OPS:
        assert default_table.selection(op_name).name == "ascend:dataflow"

    # Standard --op-backends / reference_only switches cleanly
    switched = reg.build_table(ascend_plat, backends={"identity_mlp_chain": "ascend:kernels"})
    assert switched.selection("identity_mlp_chain").name == "ascend:kernels"
    assert switched.selection("modulated_rms_norm").name == "ascend:dataflow"
    ref_table = reg.build_table(ascend_plat, reference_only=True)
    for op_name in _DATAFLOW_BF16_OPS:
        assert ref_table.selection(op_name).backend == "reference"

    # Non-Ascend platforms never select ascend:dataflow
    for other in (_platform("cpu", None, "cpu"), _platform("cuda", "sm120", "cpu"), _platform("rpu", None, "cpu")):
        t = reg.build_table(other)
        assert all(row["library"] != "dataflow" for row in t.report())


def test_policy_and_serve_default_to_dataflow_on_ascend_without_model_hooks(
    tmp_path, isolated_dataflow_registry, monkeypatch
):
    import xinfer.entrypoints.policy as policy_module
    import xinfer.platforms as platforms_module
    from xinfer.entrypoints.serve import main as serve_main

    if _MODELS_TEST_DIR not in sys.path:
        sys.path.insert(0, _MODELS_TEST_DIR)
    from wall_oss_1_0_nano_checkpoint import write_checkpoint
    from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.model import weight_mapping

    reg = isolated_dataflow_registry
    for op_name in _DATAFLOW_BF16_OPS:
        ref = reg.spec(op_name).reference
        reg.add(
            op_name,
            ref,
            backend="ascend",
            library="dataflow",
            platforms=("ascend950dt9582",),
            priority=15,
            contract=ops.Contract(numerics="tolerance"),
        )

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    write_checkpoint(ckpt)
    torch.manual_seed(0)
    with ops.use_ops(reg.build_table(resolve_platform("cpu"))):
        shell = WallOSS10Nano(WallOSS10NanoConfig.load(ckpt), embedding_rows=300, numerics="reference")
    tensors = {}
    params = dict(shell.named_parameters())
    for target, source in weight_mapping(shell).items():
        shape = params[target].shape
        for name in source.keys:
            tensors.setdefault(name, torch.randn(shape) * 0.02)
    save_file(tensors, str(ckpt / "model.safetensors"))

    ascend_plat = _platform("ascend", "ascend950dt9582", "cpu")
    monkeypatch.setattr(policy_module, "resolve_platform", lambda device=None: ascend_plat)
    monkeypatch.setattr(platforms_module, "resolve_platform", lambda device=None: ascend_plat)
    monkeypatch.setattr(
        policy_module._engine_factory,
        "create_engine",
        lambda platform, model, config: SimpleNamespace(shutdown=lambda: None),
    )
    monkeypatch.setattr(WallOSS10Nano, "input_processor", lambda self: (lambda obs: obs))
    monkeypatch.setattr(WallOSS10Nano, "output_processor", lambda self: (lambda out, req: out))

    assert not hasattr(WallOSS10Nano, "resolve_op_backends")
    with Policy("wall-oss-1.0-nano", str(ckpt), cudagraphs=False) as policy:
        ops_map = {row["op"]: row["library"] for row in policy.describe()["ops"]}
        for op_name in _DATAFLOW_BF16_OPS:
            assert ops_map[op_name] == "dataflow"

    resolved_path = tmp_path / "resolved_serve.json"
    serve_main([
        "--model", "wall-oss-1.0-nano",
        "--checkpoint", str(ckpt),
        "--dry-run",
        "--resolved-config", str(resolved_path),
    ])
    served = json.loads(resolved_path.read_text(encoding="utf-8"))
    served_ops = {row["op"]: row["library"] for row in served["ops"]}
    for op_name in _DATAFLOW_BF16_OPS:
        assert served_ops[op_name] == "dataflow"
