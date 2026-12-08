# Copyright 2026 X-Square Robot
# SPDX-License-Identifier: Apache-2.0
"""Unit and planner contract tests for WALL-OSS-1.0-Nano RPU W8 (P0/P1/P2/P3)."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xinfer.models.wall_oss_1_0_nano.rpu.action import ActionConditioning, flow_schedule
from xinfer.models.wall_oss_1_0_nano.rpu.config import FULL_ATTENTION_LAYERS, WallOSS10NanoRPUConfig
from xinfer.models.wall_oss_1_0_nano.rpu.denoise import DenoiseWeights, DenoiseWorkspace, PreparedDenoise
from xinfer.models.wall_oss_1_0_nano.rpu.model import WallOSS10NanoRPU
from xinfer.models.wall_oss_1_0_nano.rpu.prefill import PrefillPlan
from xinfer.models.wall_oss_1_0_nano.rpu.quant import (
    ACTION_SPM_FULL_BYTES,
    ACTION_SPM_IDENTITY_BYTES,
    FP8_NEG_NAN,
    FP8_POS_NAN,
    action_spm_weight_bytes,
    pack_fp8_col_weight_ddr,
    pack_fp8_row_weight_ddr,
    pack_mxint8_col_ddr,
    pack_mxint8_col_spm,
    pack_mxint8_row_ddr,
    pack_mxint8_row_spm,
    quantize_fp8_rows,
    resolve_rpu_precision,
    rpu_hw_half_to_fp8_e4m3fn,
    verify_fp8_weight_pair,
)
from xinfer.models.wall_oss_1_0_nano.rpu.vision import FP8_WORKSPACE_BYTES, VisionPlan
from xinfer.platforms.rpu import RpuExecutionContext

from wall_oss_1_0_nano_plan_helpers import PlanContext, catalog_call, text_fp8_weights, vision_fp8_weights


def _config():
    return WallOSS10NanoRPUConfig(raw_json={}, raw_yaml={})


# ── 1. Precision presets & quant.py CPU references ───────────────────────────


def test_resolve_rpu_precision_presets_and_validation():
    fp16 = resolve_rpu_precision("fp16")
    assert (fp16.preset, fp16.vision, fp16.lang, fp16.action, fp16.action_spm_layers) == (
        "fp16", "fp16", "fp16", "fp16", (),
    )
    p0 = resolve_rpu_precision("action_mxint8")
    assert (p0.preset, p0.vision, p0.lang, p0.action, p0.action_spm_layers) == (
        "action_mxint8", "fp16", "fp16", "mxint8", (),
    )
    w8 = resolve_rpu_precision("w8")
    assert (w8.preset, w8.vision, w8.lang, w8.action, w8.action_spm_layers) == (
        "w8", "fp8_w8a8", "fp8_w8a8", "mxint8", (0,),
    )
    alias = resolve_rpu_precision("rpu_c3")
    assert alias == w8
    assert resolve_rpu_precision("w8", action_spm_layers=False).action_spm_layers == ()
    assert resolve_rpu_precision("w8", action_spm_layers=[1, 0, 1]).action_spm_layers == (0, 1)
    assert action_spm_weight_bytes((0,)) == ACTION_SPM_IDENTITY_BYTES == 811008
    assert action_spm_weight_bytes((3,)) == ACTION_SPM_FULL_BYTES == 2162688

    with pytest.raises(ValueError, match="quantization must be one of"):
        resolve_rpu_precision("int4")
    with pytest.raises(ValueError, match="requires MXINT8"):
        resolve_rpu_precision("fp16", action_spm_layers=(0,))
    with pytest.raises(ValueError, match="indices must be in"):
        resolve_rpu_precision("w8", action_spm_layers=(24,))
    with pytest.raises(ValueError, match="staging ceiling"):
        resolve_rpu_precision("w8", action_spm_layers=tuple(range(12)))


def test_mxint8_ddr_and_spm_packing_contracts():
    rng = np.random.default_rng(7)
    col = rng.standard_normal((8, 256, 1024)).astype(np.float16)
    col[0, 0, :32] = 0.0  # all-zero block must map to min exponent
    t_ddr, s_ddr = pack_mxint8_col_ddr(col)
    t_spm, s_spm = pack_mxint8_col_spm(col)
    assert t_ddr.shape == (8, 256, 1024) and t_ddr.dtype == np.uint8
    assert s_ddr.shape == (8, 256, 32) and s_ddr.dtype == np.uint8
    assert t_spm.shape == (8, 256, 1024) and s_spm.shape == (8, 256, 32)
    assert int(s_spm[0, 0, 0]) == 133 - 30
    assert np.all(t_spm[0, 0, :32] == 0)

    qkv = rng.standard_normal((4, 8, 256, 1024)).astype(np.float16)
    qt_ddr, qs_ddr = pack_mxint8_col_ddr(qkv)
    qt_spm, qs_spm = pack_mxint8_col_spm(qkv)
    assert qt_ddr.shape == (4, 8, 256, 1024) and qs_ddr.shape == (4, 8, 256, 32)
    assert qt_spm.shape == (8, 4, 256, 1024) and qs_spm.shape == (8, 4, 256, 32)

    row = rng.standard_normal((8, 1024, 256)).astype(np.float16)
    rt_ddr, rs_ddr = pack_mxint8_row_ddr(row)
    rt_spm, rs_spm = pack_mxint8_row_spm(row)
    assert rt_ddr.shape == (8, 1024, 256) and rs_ddr.shape == (8, 1024, 8)
    assert rt_spm.shape == (8, 1024, 256) and rs_spm.shape == (8, 1024, 8)


def test_fp8_reference_nan_cliff_signed_zero_and_verifier():
    # Hardware |x| >= 480 NaN cliff
    edge = torch.tensor([448.0, 479.75, 480.0, -480.0, -0.0, 0.0], dtype=torch.float16)
    codes = rpu_hw_half_to_fp8_e4m3fn(edge).tolist()
    assert codes[0] == 0x7E and codes[1] == 0x7E
    assert codes[2] == FP8_POS_NAN and codes[3] == FP8_NEG_NAN
    assert codes[4] == 0x80 and codes[5] == 0x00

    # IEEE +0.0 canonicalization: negative zeros in input become 0x00 in quantized rows
    x = torch.full((16, 32), -0.0, dtype=torch.float16)
    x[:, 0] = 1.0
    q, sa = quantize_fp8_rows(x)
    assert q.shape == (16, 32) and q.dtype == torch.uint8
    assert sa.shape == (16, 16) and sa.dtype == torch.float16
    assert int((q[:, 1:] == 0).all()) == 1

    # 32B-paired DDR layout shapes & verifier normal/subnormal rules
    rng = np.random.default_rng(11)
    wc = rng.standard_normal((8, 384, 1024)).astype(np.float16)
    q_c, ws_c = pack_fp8_col_weight_ddr(wc)
    assert q_c.shape == (8, 384, 1024) and ws_c.shape == (24, 8, 16, 16)
    verify_fp8_weight_pair(q_c, ws_c, q_c, ws_c, label="col")

    wr = rng.standard_normal((8, 1024, 128)).astype(np.float16)
    q_r, ws_r = pack_fp8_row_weight_ddr(wr)
    assert q_r.shape == (8, 1024, 128) and ws_r.shape == (64, 8, 16, 16)
    verify_fp8_weight_pair(q_r, ws_r, q_r, ws_r, label="row")

    # Subnormal <= 1 ULP is tolerated; normal 1-ULP difference is rejected
    sub_ref = np.array([0x0004], dtype=np.uint16).view(np.float16)
    sub_got = np.array([0x0005], dtype=np.uint16).view(np.float16)
    verify_fp8_weight_pair(q_r[:1, :1, :1], sub_got, q_r[:1, :1, :1], sub_ref, label="sub")

    norm_ref = np.array([0x3C00], dtype=np.uint16).view(np.float16)
    norm_got = np.array([0x3C01], dtype=np.uint16).view(np.float16)
    with pytest.raises(RuntimeError, match="scales differ"):
        verify_fp8_weight_pair(q_r[:1, :1, :1], norm_got, q_r[:1, :1, :1], norm_ref, label="norm")


# ── 2. VisionPlan FP8 W8A8 (P1 + P2) ─────────────────────────────────────────


@pytest.mark.parametrize("whole_stage", [False, True])
def test_vision_plan_fp8_w8a8_compact_spm_and_fusion(whole_stage):
    ctx = PlanContext()
    workspace = ctx.empty((6 * 1024 * 1024 // 2,), distribution="local")
    pos = np.zeros((2304, 1024), dtype=np.float16)
    plan = VisionPlan(
        ctx, _config(), vision_fp8_weights(ctx), pos,
        workspace=workspace, fused=True, fused_reduce_norm=True,
        whole_stage=whole_stage, precision="fp8_w8a8",
    )
    assert plan.workspace_bytes == FP8_WORKSPACE_BYTES <= 6 * 1024 * 1024
    assert plan.collective_count == 50
    names = Counter(op.name for op in plan.operations)
    assert names["vision_all_reduce_layernorm_fp8"] == 47
    assert names["vision_qkv_rope_fp8_w8a8"] == 24
    assert names["vision_o_fp8_w8a8"] == 24
    assert names["vision_up_gelu_fp8_w8a8"] == 24
    assert names["vision_down_fp8_w8a8"] == 24
    assert names["merger_fc1_gelu_fp8_w8a8"] == 1
    assert names["merger_fc2_fp8_w8a8"] == 1
    assert names["all_reduce_residual"] == 2  # layer 23 final + single-chunk merger
    assert names["all_gather_f16"] == 1
    assert len(plan.executions) == (1 if whole_stage else 3)


# ── 3. PrefillPlan FP8 W8A8 (P1 + P3) ────────────────────────────────────────


@pytest.mark.parametrize("whole_stage", [False, True])
def test_prefill_plan_fp8_w8a8_p3_fusions_and_zero_extra_spm(whole_stage):
    ctx = PlanContext()
    workspace = ctx.empty((6 * 1024 * 1024 // 2,), distribution="local")
    plan = PrefillPlan(
        ctx, _config(), text_fp8_weights(ctx), prefix_length=300,
        workspace=workspace, token_embedding=True, whole_stage=whole_stage,
        precision="fp8_w8a8",
    )
    assert plan.workspace_bytes == 3 * 320 * 2048 * 2 <= 6 * 1024 * 1024
    assert plan.collective_count == 48
    names = Counter(op.name for op in plan.operations)
    assert names["lang_all_reduce_rmsnorm_fp8"] == 47
    assert names["lang_silu_mul_fp8_k768"] == 24
    assert names["lang_gateup_fp8_w8a8"] == 24
    assert names["lang_down_fp8_w8a8"] == 24
    assert names["lang_o_fp8_w8a8"] == 24
    assert names["lang_qkv_fp8_w8a8"] == 6
    assert names["lang_qkv_zba_fp8_w8a8"] == 18
    assert names["all_reduce_residual"] == 1
    # Standalone fp8_quant_rows_f16: 1 (layer 0 input) + 24 (attention/GDN branch -> O) = 25
    assert names["fp8_quant_rows_f16"] == 25
    assert names["silu_mul_fp16"] == 0


# ── 4. Action MXINT8 DDR + SPM L0 & WallOSS10NanoRPU W8 lifecycle ────────────


class _FakeNativeTensor:
    def __init__(self, shape, *, dtype="float16", storage="spm", layout="row_major",
                 distribution="local", shard_axis=-1, state_kind="none", immutable=False):
        self.shape = tuple(shape)
        self.dtype = str(np.dtype(dtype))
        self.storage = storage
        self.layout = layout
        self.distribution = distribution
        self.shard_axis = shard_axis
        self.state_kind = state_kind
        self.immutable = immutable
        self.closed = False

    def copy_from(self, host):
        self._last = host.shape

    def reset(self):
        pass

    def invalidate(self):
        pass

    def close(self):
        self.closed = True


class _FakeNativeBackend:
    def __init__(self, *, allow_candidate=False, retained_segments=128, capabilities=None):
        self.allow_candidate = allow_candidate
        self.caps = {
            "vision_fp8_w8a8": True,
            "lang_fp8_w8a8": True,
            "action_mxint8": True,
            "action_mxint8_spm": True,
        }
        if capabilities:
            self.caps.update(capabilities)
        self.ops = []
        self.batches = []

    def supports_vision_fp8_w8a8(self):
        return self.caps["vision_fp8_w8a8"]

    def supports_lang_fp8_w8a8(self):
        return self.caps["lang_fp8_w8a8"]

    def supports_action_mxint8(self):
        return self.caps["action_mxint8"]

    def supports_action_mxint8_spm(self):
        return self.caps["action_mxint8_spm"]

    def empty(self, shape, **kw):
        return _FakeNativeTensor(shape, **kw)

    def prepare_weight(self, value, *, layout):
        return _FakeNativeTensor(
            value.shape, dtype=value.dtype, storage="ddr", layout=layout,
            distribution="shared", immutable=True,
        )

    def view(self, parent, shape, *, offset_bytes=0, dtype=None, distribution=None, shard_axis=-1):
        return _FakeNativeTensor(
            shape, dtype=parent.dtype if dtype is None else dtype, storage=parent.storage,
            layout=parent.layout, distribution=parent.distribution if distribution is None else distribution,
            shard_axis=shard_axis, immutable=parent.immutable,
        )

    def prepare(self, op, *, tensors, integers=None, scalars=None, **selectors):
        entry, resolved_tensors, resolved_ints = catalog_call(op, tensors, integers, selectors)
        rec = SimpleNamespace(
            entry=entry, kernel=entry, tensors=resolved_tensors, integers=resolved_ints,
            rebind=lambda **_: None, close=lambda: None,
        )
        self.ops.append(rec)
        return rec

    def batch(self, ops, **_):
        b = SimpleNamespace(
            ops=tuple(ops), execute=lambda **_: None, wait=lambda: None, close=lambda: None,
            bind=lambda *_: SimpleNamespace(execute=lambda **_: None, wait=lambda: None, close=lambda: None),
        )
        self.batches.append(b)
        return b

    def batch_fused(self, ops):
        return self.batch(ops)

    def describe(self):
        return {"spm_bytes_per_core": 0, "spm_budget_bytes_per_core": 7680 * 1024}

    def close(self):
        pass


def _make_action_mxint8_buffers(ctx, *, spm_layers=(0,)):
    spm_set = set(spm_layers)
    bufs = {
        "action.input": ctx.prepare_weight(np.zeros((1024, 64), np.float16), layout="nk16"),
        "action.output": ctx.prepare_weight(np.zeros((64, 1024), np.float16), layout="nk16"),
    }
    for layer in range(24):
        in_spm = layer in spm_set
        for name, shape, s_shape, par in (
            ("gate", (8, 256, 1024), (8, 256, 32), "col"),
            ("up", (8, 256, 1024), (8, 256, 32), "col"),
            ("down", (8, 1024, 256), (8, 1024, 8), "row"),
        ):
            if in_spm:
                bufs[f"action.{layer}.{name}"] = ctx.empty(
                    shape[1:], dtype="uint8", storage="spm", layout=f"spm_mxint8_{par}", distribution="local"
                )
                bufs[f"action.{layer}.{name}_scale"] = ctx.empty(
                    s_shape[1:], dtype="uint8", storage="spm", layout=f"spm_mxint8_{par}_scale", distribution="local"
                )
            else:
                bufs[f"action.{layer}.{name}"] = ctx.prepare_weight(
                    np.zeros(shape, np.uint8), layout=f"tp8_mxint8_{par}"
                )
                bufs[f"action.{layer}.{name}_scale"] = ctx.prepare_weight(
                    np.zeros(s_shape, np.uint8), layout=f"tp8_mxint8_{par}_scale"
                )
        if layer in FULL_ATTENTION_LAYERS:
            bufs[f"action.{layer}.qk_norm"] = ctx.prepare_weight(np.zeros((2, 256), np.float16), layout="row_major")
            for name, shape, s_shape, par in (
                ("qkv", (4, 8, 256, 1024), (4, 8, 256, 32), "col"),
                ("o", (8, 1024, 256), (8, 1024, 8), "row"),
            ):
                if in_spm:
                    local_shape = (4, 256, 1024) if name == "qkv" else shape[1:]
                    local_s = (4, 256, 32) if name == "qkv" else s_shape[1:]
                    bufs[f"action.{layer}.{name}"] = ctx.empty(
                        local_shape, dtype="uint8", storage="spm", layout=f"spm_mxint8_{par}", distribution="local"
                    )
                    bufs[f"action.{layer}.{name}_scale"] = ctx.empty(
                        local_s, dtype="uint8", storage="spm", layout=f"spm_mxint8_{par}_scale", distribution="local"
                    )
                else:
                    bufs[f"action.{layer}.{name}"] = ctx.prepare_weight(
                        np.zeros(shape, np.uint8), layout=f"tp8_mxint8_{par}"
                    )
                    bufs[f"action.{layer}.{name}_scale"] = ctx.prepare_weight(
                        np.zeros(s_shape, np.uint8), layout=f"tp8_mxint8_{par}_scale"
                    )
    return bufs


def test_prepared_denoise_mxint8_ddr_and_spm_l0():
    backend = _FakeNativeBackend(allow_candidate=True)
    with RpuExecutionContext(allow_candidate=True, backend_factory=lambda **_: backend) as ctx:
        bufs = _make_action_mxint8_buffers(ctx, spm_layers=(0,))
        weights = DenoiseWeights.from_buffers(ctx, bufs, precision="mxint8", spm_layers=(0,))
        schedule, dt = flow_schedule()
        cond = ActionConditioning(
            times=schedule.numpy(), delta_t=float(dt),
            modulation=np.zeros((8, 49, 3, 1024), np.float16),
        )
        caches = tuple(
            (ctx.empty((8, 784, 256), storage="ddr", layout="causal_k_cache",
                       distribution="shared", state_kind="cache"),
             ctx.empty((8, 784, 256), storage="ddr", layout="causal_v_cache",
                       distribution="shared", state_kind="cache"))
            for _ in range(6)
        )
        denoise = PreparedDenoise(
            ctx, weights, cond, caches, workspace=DenoiseWorkspace(ctx),
            whole_stage=True, precision="mxint8", spm_layers=(0,),
        )
        denoise._bucket(320)
        entries = Counter(op.entry for op in backend.ops)
        assert entries["action_gate_up_silu_mxint8_m16n256k1024_spm"] == 8  # layer 0 * 8 steps
        assert entries["action_gate_up_silu_mxint8_m16n256k1024"] == 23 * 8
        assert entries["action_down_allreduce_rmsnorm_mxint8_m16n1024k256_spm"] == 8
        assert entries["action_down_allreduce_rmsnorm_mxint8_m16n1024k256"] == 29 * 8
        assert entries["action_qkv_rope_mxint8_m16k1024"] == 6 * 8
        desc = denoise.describe()
        assert desc["precision"] == "mxint8" and desc["spm_layers"] == [0]
        denoise.close()


def test_wall_oss_1_0_nano_rpu_capability_gate_rejects_missing_w8_kernels(monkeypatch):
    manifest = SimpleNamespace(config=_config())
    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.model.preflight_checkpoint", lambda _: manifest)
    monkeypatch.setattr(WallOSS10NanoRPU, "build_processors",
                        classmethod(lambda cls, *a, **kw: (None, None, {})))
    model = WallOSS10NanoRPU.from_checkpoint("unused", device="rpu:0", quantization="rpu_c3", allow_candidate=True)
    assert model.quantization == "w8" and model.action_spm_layers == (0,)

    backend = _FakeNativeBackend(allow_candidate=True, capabilities={"vision_fp8_w8a8": False})
    with RpuExecutionContext(allow_candidate=True, backend_factory=lambda **_: backend) as ctx:
        with pytest.raises(RuntimeError, match="vision_fp8_w8a8"):
            model.prepare_rpu(ctx)


def test_wall_oss_1_0_nano_rpu_w8_weight_loading_and_reset(monkeypatch):
    from xinfer.models.wall_oss_1_0_nano.rpu.weights import PreparedWeight

    manifest = SimpleNamespace(config=_config())
    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.model.preflight_checkpoint", lambda _: manifest)
    monkeypatch.setattr(WallOSS10NanoRPU, "build_processors",
                        classmethod(lambda cls, *a, **kw: (None, None, {})))

    def _rec(name, shape, layout="tp8_nk16"):
        return PreparedWeight(name, np.zeros(shape, np.float16), (), layout, "shared")

    def _fake_records():
        recs = [
            _rec("text.embedding", (256277, 2048), "row_major"),
            _rec("text.final_norm", (2048,), "row_major"),
        ]
        for i in range(24):
            for n in ("input_layernorm", "post_attention_layernorm"):
                recs.append(_rec(f"text.{i}.{n}", (2048,), "row_major"))
            recs.append(_rec(f"text.{i}.gateup", (8, 1536, 2048)))
            recs.append(_rec(f"text.{i}.down", (8, 2048, 768)))
            if i in FULL_ATTENTION_LAYERS:
                recs.append(_rec(f"text.{i}.qkv", (8, 1024, 2048)))
                recs.append(_rec(f"text.{i}.o", (8, 2048, 256)))
                recs.append(_rec(f"text.{i}.q_norm", (256,), "row_major"))
                recs.append(_rec(f"text.{i}.k_norm", (256,), "row_major"))
            else:
                recs.append(_rec(f"text.{i}.qkv_zba", (8, 1056, 2048)))
                recs.append(_rec(f"text.{i}.gdn_out", (8, 2048, 256)))
                for p_name in ("q", "k", "v"):
                    recs.append(_rec(f"text.{i}.conv_{p_name}", (8, 4, 256), "row_major"))
                recs.append(_rec(f"text.{i}.neg_a", (8, 16), "row_major"))
                recs.append(_rec(f"text.{i}.dt", (8, 16), "row_major"))
                recs.append(_rec(f"text.{i}.gdn_norm", (128,), "row_major"))
        for i in range(24):
            recs.append(_rec(f"action.{i}.gate", (8, 256, 1024)))
            recs.append(_rec(f"action.{i}.up", (8, 256, 1024)))
            recs.append(_rec(f"action.{i}.down", (8, 1024, 256)))
            if i in FULL_ATTENTION_LAYERS:
                recs.append(_rec(f"action.{i}.qkv", (4, 8, 256, 1024)))
                recs.append(_rec(f"action.{i}.o", (8, 1024, 256)))
                recs.append(_rec(f"action.{i}.qk_norm", (2, 256), "row_major"))
        recs.append(_rec("action.input", (1024, 64), "nk16"))
        recs.append(_rec("action.output", (64, 1024), "nk16"))
        recs.append(_rec("vision.patch", (8, 128, 1536)))
        recs.append(_rec("vision.patch_bias", (8, 128), "row_major"))
        for i in range(24):
            for n, s in (("qkv", (8, 384, 1024)), ("o", (8, 1024, 128)),
                         ("up", (8, 512, 1024)), ("down", (8, 1024, 512))):
                recs.append(_rec(f"vision.{i}.{n}", s))
            for n, s in (("qkv_bias", (8, 384)), ("o_bias", (8, 1024)),
                         ("up_bias", (8, 512)), ("down_bias", (8, 1024))):
                recs.append(_rec(f"vision.{i}.{n}", s, "row_major"))
            for norm in ("norm1", "norm2"):
                for param in ("weight", "bias"):
                    recs.append(_rec(f"vision.{i}.{norm}.{param}", (1024,), "row_major"))
        recs.append(_rec("vision.merger.linear_fc1", (8, 512, 4096)))
        recs.append(_rec("vision.merger.linear_fc1_bias", (8, 512), "row_major"))
        recs.append(_rec("vision.merger.linear_fc2", (8, 2048, 512)))
        recs.append(_rec("vision.merger.linear_fc2_bias", (8, 2048), "row_major"))
        recs.append(_rec("vision.merger.norm.weight", (1024,), "row_major"))
        recs.append(_rec("vision.merger.norm.bias", (1024,), "row_major"))
        assert len(recs) == 654
        return recs

    class _FakePreparer:
        def __init__(self, _manifest):
            pass

        def host_tensors(self):
            return {"model.visual.pos_embed.weight": torch.zeros((2304, 1024), dtype=torch.float16)}

        def load_normalizers(self):
            return {"action_min": np.zeros((16, 26), np.float32), "action_delta": np.ones((16, 26), np.float32)}

        def release_host_tensors(self):
            pass

        def iter_prepared(self):
            return iter(_fake_records())

    schedule, dt = flow_schedule()
    cond = ActionConditioning(
        times=schedule.numpy(), delta_t=float(dt), modulation=np.zeros((8, 49, 3, 1024), np.float16)
    )
    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.weights.WeightPreparer", _FakePreparer)
    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.action.prepare_conditioning", lambda _: cond)

    model = WallOSS10NanoRPU.from_checkpoint(
        "unused", device="rpu:0", quantization="w8", allow_candidate=True,
        vision_whole_stage=True, prefill_whole_stage=True, action_whole_stage=True,
    )
    backend = _FakeNativeBackend(allow_candidate=True)
    with RpuExecutionContext(allow_candidate=True, backend_factory=lambda **_: backend) as ctx:
        model.prepare_rpu(ctx)
        # 654 source weights + 98 vision FP8 scales + 96 lang FP8 scales + 84 action MXINT8 scales = 932
        assert len(model.weights) == 932
        assert model.weights["action.0.gate"].storage == "spm"
        assert model.weights["action.0.gate"].layout == "spm_mxint8_col"
        assert model.weights["action.1.gate"].storage == "ddr"
        assert model.weights["action.1.gate"].layout == "tp8_mxint8_col"
        assert model.weights["vision.0.qkv"].layout == "tp8_fp8_col"
        assert model.weights["text.0.gateup"].layout == "tp8_fp8_col"
        quant_ops = [op.entry for op in backend.ops if op.entry.startswith("fp8_quant_")]
        # 98 vision + 96 lang = 194 on-device weight quantizer ops (+ vision runtime quant ops)
        weight_quant_ops = [e for e in quant_ops if "_weight_" in e]
        assert len(weight_quant_ops) == 194
        desc = model.describe_rpu()
        assert desc["quantization"] == "w8"
        assert desc["precision"] == {
            "vision": "fp8_w8a8", "lang": "fp8_w8a8", "action": "mxint8", "action_spm_layers": [0],
        }
        assert desc["action_spm_bytes_per_core"] == ACTION_SPM_IDENTITY_BYTES
        model.reset_rpu()
        assert model.stats["resets"] == 1
        assert model.weights["action.0.gate"].storage == "spm"
        model.close_rpu()
        assert len(model.weights) == 0
