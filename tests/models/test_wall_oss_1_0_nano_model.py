"""Model admission and resident stage integration, without device arithmetic."""

from types import SimpleNamespace
from collections import Counter

import numpy as np
import pytest
import torch

from xinfer.models.interface import PreparedRequest
from xinfer.models.wall_oss_1_0_nano.rpu.model import WallOSS10NanoRPU


@pytest.mark.parametrize("options,error", [
    ({"device": "cpu"}, "requires device"),
    ({"device": "rpu:0", "quantization": "bf16"}, "only FP16"),
    ({"device": "rpu:0"}, "allow_candidate"),
    ({"device": "rpu:0", "allow_candidate": True, "max_cached_signatures": 9}, "signatures"),
    ({"device": "rpu:0", "allow_candidate": True, "unknown": True}, "unsupported"),
    ({"device": "rpu:0", "allow_candidate": True, "prefill_collective_window": 16}, "window"),
    ({"device": "rpu:0", "allow_candidate": True, "prefill_collective_window": 0}, "window"),
    ({"device": "rpu:0", "allow_candidate": True, "prefill_collective_window": True}, "window"),
])
def test_unsupported_profile_rejects_before_checkpoint_reads(monkeypatch, options, error):
    def unexpected(*args, **kwargs):
        raise AssertionError("invalid execution profile reached checkpoint loading")

    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.model.preflight_checkpoint", unexpected)
    with pytest.raises(ValueError, match=error):
        WallOSS10NanoRPU.from_checkpoint("unused", **options)


def test_resident_stage_plan_orders_embedding_scatter_and_materializes_physical_actions():
    model = WallOSS10NanoRPU()
    context = object()
    model.context, model._prepared, model._invalid = context, True, False
    model.stats = Counter()
    events = []
    invalidated = []
    def state_owner():
        return SimpleNamespace(invalidate=lambda: invalidated.append(True))
    model.prefix_state = SimpleNamespace(recurrent=state_owner(), history=state_owner(), history_out=state_owner(),
                                         key_caches={i: state_owner() for i in range(6)},
                                         value_caches={i: state_owner() for i in range(6)})
    vision_executions, input_executions, text_executions, action_executions = (
        (object(), object()), (object(),), (object(),), (object(), object())
    )
    prefix = SimpleNamespace(input_executions=input_executions, executions=text_executions,
                             bind=lambda positions, input_ids: events.append("prefix_bind"))
    normalized = np.full((1, 16, 26), 0.25, np.float32)
    binding = SimpleNamespace(executions=action_executions, collect_normalized=lambda: normalized,
                              close=lambda: events.append("release"))
    model.vision = SimpleNamespace(executions=vision_executions, bind=lambda pixels: events.append("vision_bind"))
    model.action = SimpleNamespace(bind=lambda request: events.append("action_bind") or binding,
                                   destination_caches=[(state_owner(), state_owner()) for _ in range(6)])
    model._prefix_plan = lambda request: prefix
    model.normalizers = dict(action_min=np.full((16, 26), -2, np.float32),
                             action_delta=np.full((16, 26), 8, np.float32))
    prepared = PreparedRequest(dict(pixel_values=object(), position_ids=object(), input_ids=object()))
    plan = model.create_rpu_request(prepared, context)
    assert events == ["prefix_bind", "action_bind", "vision_bind"]
    assert len(invalidated) == 27
    assert plan.stages == {"vision": vision_executions,
                           "prefill": (*input_executions, *text_executions), "action": action_executions}
    first = plan.collect()["predict_action"]
    np.testing.assert_array_equal(first, np.full((1, 16, 26), 3, np.float32))
    normalized.fill(-1)
    np.testing.assert_array_equal(first, np.full((1, 16, 26), 3, np.float32))
    assert first.flags.owndata and first.dtype == np.float32
    plan.release()
    assert events[-1] == "release"
    plan.abort(RuntimeError("injected execution failure"))
    with pytest.raises(RuntimeError, match="recovered"):
        model.create_rpu_request(prepared, context)


def test_split_finish_failure_retains_release_owner_without_admitting_rebuild():
    model = WallOSS10NanoRPU()
    model.context = SimpleNamespace(_resources=[])
    model._base_resources = frozenset()
    model._prepared, model._invalid = True, False
    state = SimpleNamespace(invalidate=lambda: None)
    model.stats = Counter()
    model.prefix_state = SimpleNamespace(recurrent=state, history=state, history_out=state,
                                         key_caches={}, value_caches={})
    released, rebuilt = [], []
    binding = SimpleNamespace(close=lambda: released.append(True))
    model._prefix_plan = lambda prepared: SimpleNamespace(bind=lambda *args, **kwargs: None)
    model.action = SimpleNamespace(bind=lambda prepared: binding, destination_caches=[])
    def reject(pixels):
        raise ValueError("bad pixels")
    model.vision = SimpleNamespace(bind=reject)
    def rebuild():
        assert model._invalid
        with pytest.raises(RuntimeError, match="recovered"):
            model.begin_rpu_request(prepared, model.context)
        rebuilt.append(True)
        setattr(model, "_invalid", False)
    model._build_plans = rebuild
    model._close_resources = lambda resources: []
    prepared = PreparedRequest(dict(pixel_values=object(), position_ids=object(), input_ids=object()))
    binding = model.begin_rpu_request(prepared, model.context)
    with pytest.raises(ValueError, match="bad pixels"):
        model.finish_rpu_request(binding, prepared)
    assert model._invalid and not released
    model.rollback_rpu_request(RuntimeError("request was not admitted"))
    assert released == [True] and model._invalid and not rebuilt
    with pytest.raises(RuntimeError, match="recovered"):
        model.begin_rpu_request(prepared, model.context)
    model.reset_rpu()
    assert released == [True] and rebuilt == [True] and not model._invalid


def test_early_action_binding_failure_waits_for_reset_to_rebuild_owners():
    model = WallOSS10NanoRPU()
    retired, retained, rebuilt = object(), object(), []
    model.context = SimpleNamespace(_resources=[retired, retained])
    model._base_resources = frozenset((retained,))
    model._prepared, model._invalid = True, False
    state = SimpleNamespace(invalidate=lambda: None)
    model.stats = Counter()
    model.prefix_state = SimpleNamespace(recurrent=state, history=state, history_out=state,
                                         key_caches={}, value_caches={})
    closed = []
    model._close_resources = lambda resources: closed.extend(resources)
    model._prefix_plan = lambda prepared: SimpleNamespace(bind=lambda *args, **kwargs: None)
    def reject(prepared):
        raise ValueError("bad action")
    model.action = SimpleNamespace(bind=reject, destination_caches=[])
    model._build_plans = lambda: (rebuilt.append(True), setattr(model, "_invalid", False))
    prepared = PreparedRequest(dict(position_ids=object(), input_ids=object()))
    with pytest.raises(ValueError, match="bad action"):
        model.create_rpu_request(prepared, model.context)
    model.rollback_rpu_request(RuntimeError("bad action"))
    assert model._invalid and not closed and not rebuilt
    with pytest.raises(RuntimeError, match="recovered"):
        model.begin_rpu_request(prepared, model.context)
    model.reset_rpu()
    assert closed == [retired] and rebuilt == [True]
    assert not model._invalid and model.context._resources[-1] is retained


def test_failed_request_release_keeps_cleanup_retry_for_explicit_reset():
    model = WallOSS10NanoRPU()
    retired, retained = object(), object()
    model.context = SimpleNamespace(_resources=[retired, retained])
    model._base_resources = frozenset((retained,))
    model._invalid = True
    model.stats = Counter()
    closed, released, rebuilt = [], [], []

    def release():
        released.append(True)
        if len(released) < 3:
            raise RuntimeError("request release failed")

    model._request_release = release
    model._close_resources = lambda resources: closed.extend(resources)
    model._build_plans = lambda: (rebuilt.append(True), setattr(model, "_invalid", False))
    primary = ValueError("pixel upload failed")
    model.rollback_rpu_request(primary)
    assert released == [True] and not closed and not rebuilt
    assert model._invalid and model._request_release is release
    if hasattr(primary, "__notes__"):
        assert any("request release failed" in note for note in primary.__notes__)

    with pytest.raises(RuntimeError, match="request release failed"):
        model.reset_rpu()
    assert model._invalid and not closed and not rebuilt
    assert model._request_release is release
    model.reset_rpu()
    assert released == [True, True, True] and closed == [retired] and rebuilt == [True]
    assert not model._invalid and model._request_release is None


def test_device_dispatch_preserves_operator_table_and_device(monkeypatch):
    """The checkpoint loader forwards the operator table and options unchanged to the device-selected backend."""
    from xinfer.models.wallx.qwen35 import WallXQwen35
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano
    from xinfer.models.wall_oss_1_0_nano.rpu.model import WallOSS10NanoRPU

    calls = []
    monkeypatch.setattr(WallXQwen35, "from_checkpoint",
                        classmethod(lambda cls, path, **kwargs: calls.append(("gpu", path, kwargs))))
    monkeypatch.setattr(WallOSS10NanoRPU, "from_checkpoint",
                        classmethod(lambda cls, path, **kwargs: calls.append(("rpu", path, kwargs))))
    table = object()
    WallOSS10Nano.from_checkpoint("gpu-checkpoint", device="cuda:0", ops=table)
    WallOSS10Nano.from_checkpoint("rpu-checkpoint", device="rpu:0", ops=table)
    WallOSS10Nano.from_checkpoint("rpu-checkpoint", device="rpu:0", ops=table, quantization="fp16")
    assert calls == [
        ("gpu", "gpu-checkpoint", {"device": "cuda:0", "ops": table}),
        ("rpu", "rpu-checkpoint", {"device": "rpu:0", "ops": table}),
        ("rpu", "rpu-checkpoint", {"device": "rpu:0", "ops": table, "quantization": "fp16"}),
    ]


@pytest.mark.parametrize("device", ["rpu", "rpu:0"])
@pytest.mark.parametrize("extra_options", [{}, {"quantization": "fp16"}])
def test_public_nano_entrypoint_admits_rpu_fp16_profile(tmp_path, monkeypatch, device, extra_options):
    """Public WallOSS10Nano.from_checkpoint delegates RPU validation without reading quantization_config.json."""
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    # Even if the directory contains a non-JSON quantization_config.json, the RPU path must never read it.
    (tmp_path / "quantization_config.json").write_text("{not-valid-json", encoding="utf-8")
    manifest = SimpleNamespace(config=SimpleNamespace())
    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.model.preflight_checkpoint", lambda path: manifest)
    monkeypatch.setattr(WallOSS10NanoRPU, "build_processors",
                        classmethod(lambda cls, path, **kw: (object(), object(), None)))
    table = object()
    model = WallOSS10Nano.from_checkpoint(tmp_path, device=device, ops=table, allow_candidate=True, **extra_options)
    assert isinstance(model, WallOSS10NanoRPU)
    assert model.quantization == "fp16"
    assert model.ops is table


@pytest.mark.parametrize("device", ["rpu", "rpu:0"])
@pytest.mark.parametrize("bad_quant", [
    None,
    "bf16",
    "mxfp8",
    "nvfp4",
    "hifp8",
    "hifloat8",
    {"groups": {"vision": "hifp8", "prefill": "hifp8", "action": "hifp8"}},
    {"options": {"hifp8": {"allow_cpu": True}}},
])
def test_public_nano_entrypoint_delegates_rpu_quantization_rejection(tmp_path, monkeypatch, device, bad_quant):
    """Unsupported RPU precisions fail through WallOSS10NanoRPU's FP16 check before checkpoint reads."""
    from xinfer.models.layers.quantization import QuantConfig
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    (tmp_path / "quantization_config.json").write_text("{not-valid-json", encoding="utf-8")

    def unexpected(*args, **kwargs):
        raise AssertionError("invalid RPU quantization reached checkpoint loading")

    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.model.preflight_checkpoint", unexpected)
    for candidate in (bad_quant, QuantConfig(default="hifp8")) if bad_quant == "hifp8" else (bad_quant,):
        with pytest.raises(ValueError, match="WALL-OSS-1.0-Nano accepts only FP16"):
            WallOSS10Nano.from_checkpoint(tmp_path, device=device, quantization=candidate, allow_candidate=True)


@pytest.mark.parametrize("options,match", [
    ({"device": "rpu:1", "quantization": "fp16", "allow_candidate": True}, "requires device rpu:0"),
    ({"device": "rpu:0", "quantization": "fp16", "quantization_config": {"quant_method": "hifp8"},
      "allow_candidate": True}, "unsupported wall_oss_1_0_nano execution options"),
    ({"device": "rpu:0", "quantization": "fp16"}, "allow_candidate=True"),
])
def test_public_nano_entrypoint_delegates_rpu_device_and_option_validation(tmp_path, monkeypatch, options, match):
    """RPU device index and option whitelist checks remain owned by WallOSS10NanoRPU before checkpoint reads."""
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    (tmp_path / "quantization_config.json").write_text("{not-valid-json", encoding="utf-8")

    def unexpected(*args, **kwargs):
        raise AssertionError("invalid RPU options reached checkpoint loading")

    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.model.preflight_checkpoint", unexpected)
    with pytest.raises(ValueError, match=match):
        WallOSS10Nano.from_checkpoint(tmp_path, **options)


@pytest.mark.parametrize("device", ["rpu", "rpu:0"])
@pytest.mark.parametrize("extra_options", [{}, {"quantization": "fp16"}])
def test_policy_admits_wall_oss_1_0_nano_rpu_fp16(monkeypatch, device, extra_options):
    """Documented Policy(..., device='rpu'|'rpu:0', [quantization='fp16'], allow_candidate=True) succeeds."""
    from xinfer import Policy
    from xinfer.engine.rpu import RpuEngine
    from xinfer.entrypoints import _factory

    manifest = SimpleNamespace(config=SimpleNamespace())
    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.model.preflight_checkpoint", lambda path: manifest)
    monkeypatch.setattr(WallOSS10NanoRPU, "build_processors",
                        classmethod(lambda cls, path, **kw: (lambda obs: obs, lambda out, req: out, None)))
    monkeypatch.setattr(WallOSS10NanoRPU, "prepare_rpu", lambda self, ctx: None)
    closed = []
    monkeypatch.setattr(_factory, "_rpu_context",
                        lambda table, **kw: SimpleNamespace(close=lambda: closed.append(True)))
    with Policy("wall-oss-1.0-nano", "unused", device=device, allow_candidate=True, **extra_options) as policy:
        assert isinstance(policy.model, WallOSS10NanoRPU)
        assert isinstance(policy.engine, RpuEngine)
        assert policy.model.quantization == "fp16"
        assert policy.describe()["device"] == "rpu:0"
    assert closed == [True]


@pytest.mark.parametrize("bad_quant,match", [
    ("bf16", "WALL-OSS-1.0-Nano accepts only FP16"),
    ("mxfp8", "WALL-OSS-1.0-Nano accepts only FP16"),
    ("hifp8", "Ascend-exclusive|WALL-OSS-1.0-Nano accepts only FP16"),
])
def test_policy_rejects_unsupported_rpu_quantization(monkeypatch, bad_quant, match):
    """Policy rejects non-FP16 precisions on RPU without opening an RPU execution context."""
    from xinfer import Policy
    from xinfer.entrypoints import _factory

    def unexpected(*args, **kwargs):
        raise AssertionError("unsupported RPU precision reached RPU context or checkpoint loading")

    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.model.preflight_checkpoint", unexpected)
    monkeypatch.setattr(_factory, "_rpu_context", unexpected)
    with pytest.raises(ValueError, match=match):
        Policy("wall-oss-1.0-nano", "unused", device="rpu:0", quantization=bad_quant, allow_candidate=True)


def test_rpu_fp16_admission_never_imports_hifp8_modules():
    """RPU FP16 dispatch through WallOSS10Nano and Policy must not import HiFP8 quantization/loader modules."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    script = (
        "import sys\n"
        "from types import SimpleNamespace\n"
        "from xinfer import Policy\n"
        "from xinfer.entrypoints import _factory\n"
        "from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano\n"
        "from xinfer.models.wall_oss_1_0_nano.rpu import model as rpu_model\n"
        "from xinfer.models.wall_oss_1_0_nano.rpu.model import WallOSS10NanoRPU\n"
        "rpu_model.preflight_checkpoint = lambda path: SimpleNamespace(config=SimpleNamespace())\n"
        "WallOSS10NanoRPU.build_processors = classmethod(\n"
        "    lambda cls, path, **kw: (lambda obs: obs, lambda out, req: out, None)\n"
        ")\n"
        "WallOSS10NanoRPU.prepare_rpu = lambda self, ctx: None\n"
        "_factory._rpu_context = lambda table, **kw: SimpleNamespace(close=lambda: None)\n"
        "m = WallOSS10Nano.from_checkpoint('unused', device='rpu:0', quantization='fp16', allow_candidate=True)\n"
        "assert isinstance(m, WallOSS10NanoRPU) and m.quantization == 'fp16'\n"
        "with Policy('wall-oss-1.0-nano', 'unused', device='rpu:0', quantization='fp16', allow_candidate=True) as p:\n"
        "    assert p.model.quantization == 'fp16'\n"
        "assert 'xinfer.models.layers.quantization.hifp8' not in sys.modules\n"
        "assert 'xinfer.loader.hifp8' not in sys.modules\n"
    )
    env = dict(os.environ, PYTHONPATH=str(root))
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_image_scatter_signature_tracks_exact_canonical_runs():
    types = torch.zeros((1, 350), dtype=torch.int32)
    for begin, end in ((12, 89), (100, 170), (180, 250)):
        types[:, begin:end] = 1
    prepared = PreparedRequest(dict(mm_token_type_ids=types))
    assert WallOSS10NanoRPU._image_starts(prepared) == (12, 100, 180)
    types[:, 249] = 0
    with pytest.raises(ValueError, match="canonical image runs"):
        WallOSS10NanoRPU._image_starts(prepared)


def test_model_close_releases_weights_in_borrowed_context_without_closing_external_owners():
    class Owner:
        def __init__(self):
            self.closed = False
        def close(self):
            self.closed = True

    external, weight, workspace = Owner(), Owner(), Owner()
    model = WallOSS10NanoRPU()
    model.context = SimpleNamespace(_resources=[external, weight, workspace])
    model._initial_resources = frozenset((external,))
    model._base_resources = frozenset((external, weight, workspace))
    model._signatures, model.weights, model._prepared = {}, {"weight": weight}, True
    model.close_rpu()
    assert not external.closed and weight.closed and workspace.closed
    assert not model.weights and not model._prepared


def test_partial_preparation_can_close_before_packed_weight_base_is_published():
    class Owner:
        closed = False
        def close(self):
            self.closed = True

    partial = Owner()
    model = WallOSS10NanoRPU()
    model.context = SimpleNamespace(_resources=[partial])
    model._initial_resources = frozenset()
    model._signatures, model.weights = {}, {"partial": partial}
    model.close_rpu()
    assert partial.closed and not model.weights


@pytest.mark.parametrize("options,expected", [
    ({}, 1), *[({"prefill_collective_window": window}, window) for window in (2, 4, 8, 15)],
])
def test_prefill_window_options_are_retained_without_device_initialization(monkeypatch, options, expected):
    manifest = SimpleNamespace(config=SimpleNamespace())
    monkeypatch.setattr("xinfer.models.wall_oss_1_0_nano.rpu.model.preflight_checkpoint", lambda path: manifest)
    monkeypatch.setattr(WallOSS10NanoRPU, "build_processors",
                        classmethod(lambda cls, path, **kw: (object(), object(), None)))
    table = object()
    model = WallOSS10NanoRPU.from_checkpoint("unused", device="rpu:0", ops=table, allow_candidate=True, **options)
    assert model.prefill_collective_window == expected and model.context is None
    assert model.quantization == "fp16"
    assert model.ops is table
    assert not model._prepared and not model._attempted
