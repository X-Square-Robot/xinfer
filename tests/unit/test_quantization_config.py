"""Unit tests for public quantization config decoupling, lazy loading, and Ascend-only HiFP8 guards."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from xinfer import ops
from xinfer.models.layers import quantization as quant_pkg
from xinfer.models.layers.basic import Linear, ParamGroup
from xinfer.models.layers.quantization import QuantConfig, QuantMethod, make_method, process_weights, use_quant
from xinfer.models.layers.quantization.config import (
    QUANT_CONFIG_FILE,
    ResolvedQuantConfig,
    canonical_method_name,
    load_quantization_config,
    resolve_checkpoint_quant_config,
    resolve_quant_config,
    validate_quant_platform,
)
from xinfer.platforms import Platform, PlatformCapabilities, resolve_platform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _platform(device_type: str, device: str, name: str | None = None) -> Platform:
    return Platform(
        name=name or f"{device_type}-test",
        device=device,
        capabilities=PlatformCapabilities(
            device_type=device_type,
            arch="test",
            cudagraphs=False,
            stream_priorities=False,
            unified_memory=False,
            multiprocess_service=False,
            sm_count=16,
            total_memory_bytes=1 << 30,
        ),
    )


def test_non_hifp8_flows_never_import_or_execute_hifp8_module(tmp_path):
    """Importing entrypoints/models and resolving BF16/MXFP8/NVFP4 must never load hifp8 modules."""
    script = """
import sys
from pathlib import Path

from safetensors.torch import save_file
import torch

from xinfer import Policy, ops
from xinfer.entrypoints import serve
from xinfer.models.layers.quantization import QuantConfig
from xinfer.models.layers.quantization.config import (
    load_quantization_config,
    resolve_checkpoint_quant_config,
    resolve_quant_config,
    validate_quant_platform,
)
from xinfer.models.wall_oss_0_5.model import WallOSS05
from xinfer.models.wall_oss_0_5.optimized import resolve_quant_config as resolve_oss05_quant_config
from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano, weight_mapping
from xinfer.models.wallx.qwen35 import QUANT_PRESETS, WallXQwen35
from xinfer.platforms.cpu import cpu_platform
from wall_oss_1_0_nano_checkpoint import write_checkpoint

ckpt = Path(sys.argv[1])
assert load_quantization_config(ckpt) is None
assert load_quantization_config(None) is None

cpu = cpu_platform()
for q in (None, "bf16", "mxfp8", "nvfp4", {"groups": {"vision": "mxfp8", "prefill": "nvfp4_mse"}}):
    rq = resolve_quant_config(ckpt, q, QUANT_PRESETS)
    assert rq.prequant_cfg is None
    resolved, preq = resolve_checkpoint_quant_config(ckpt, q, QUANT_PRESETS)
    assert resolved == rq.config and preq is None
    validate_quant_platform(resolved, cpu)

table = ops.registry.build_table(cpu)
with ops.use_ops(table):
    resolve_oss05_quant_config(QuantConfig(groups={"prefill": "mxfp8"}), device="cpu", path=ckpt)
    nano_dir = ckpt / "nano_bf16"
    nano_dir.mkdir()
    write_checkpoint(nano_dir)
    shell = WallOSS10Nano(WallOSS10NanoConfig.load(nano_dir), embedding_rows=300, numerics="reference")
    tensors = {}
    for target, source in weight_mapping(shell).items():
        shape = dict(shell.named_parameters())[target].shape
        for name in source.keys:
            tensors.setdefault(name, torch.randn(shape) * 0.02)
    save_file(tensors, str(nano_dir / "model.safetensors"))
    for preset in (None, "mxfp8", "nvfp4"):
        m = WallOSS10Nano.from_checkpoint(nano_dir, device="cpu", quantization=preset)
        assert m.quantization == (preset or "bf16")

with Policy("echo_model:EchoModel", str(ckpt), device="cpu", cudagraphs=False) as policy:
    out = policy.infer({"x": [1.0, 2.0]})
    assert list(out["y"]) == [3.0, 5.0]

assert "xinfer.models.layers.quantization.hifp8" not in sys.modules
assert "xinfer.loader.hifp8" not in sys.modules
"""
    models_tests = ROOT / "tests" / "models"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(HERE), str(models_tests)]))
    proc = subprocess.run([sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_future_quant_method_reuses_public_config_without_cross_module_coupling(monkeypatch, tmp_path):
    """A new quantization module can plug into quantization/config.py with zero edits to config.py."""
    mod_name = "_synthetic_fp6_test"
    full_mod_name = f"xinfer.models.layers.quantization.{mod_name}"

    class SyntheticFP6(QuantMethod):
        name = "fp6"
        aliases = ("fp6_v0",)

        @classmethod
        def check_platform(cls, platform_or_device, *, options=None, numerics="optimized"):
            caps = getattr(platform_or_device, "capabilities", None)
            kind = caps.device_type if caps is not None else str(platform_or_device).split(":", 1)[0]
            if kind != "asic":
                raise ValueError(f"fp6 requires 'asic', got {kind!r}")

    synthetic_mod = types.ModuleType(full_mod_name)
    synthetic_mod.normalize_loaded_config = lambda cfg: {
        **cfg,
        "quant_method": "fp6" if cfg.get("quant_method") in ("fp6", "fp6_v0") else cfg.get("quant_method"),
        "normalized_hook": True,
    }
    synthetic_mod.normalize_quant_config = lambda q: QuantConfig(
        default="fp6" if q.default == "fp6_v0" else q.default,
        groups={k: ("fp6" if v == "fp6_v0" else v) for k, v in q.groups.items()},
        options=q.options,
    )
    synthetic_mod.resolve_prequantized_config = lambda path, preq, q, presets, default_groups: QuantConfig(
        groups={g: "fp6" for g in preq.get("groups", default_groups)}
    )

    monkeypatch.setitem(sys.modules, full_mod_name, synthetic_mod)
    monkeypatch.setattr(quant_pkg, mod_name, synthetic_mod, raising=False)
    monkeypatch.setitem(quant_pkg.base._MODULES, "fp6", mod_name)
    monkeypatch.setitem(quant_pkg.base._MODULES, "fp6_v0", mod_name)
    monkeypatch.setitem(quant_pkg.base.METHODS, "fp6", SyntheticFP6)
    monkeypatch.setitem(quant_pkg.base.METHODS, "fp6_v0", SyntheticFP6)

    (tmp_path / QUANT_CONFIG_FILE).write_text(
        json.dumps({"quant_method": "fp6_v0", "groups": ["vision", "prefill"]}),
        encoding="utf-8",
    )
    assert canonical_method_name("fp6_v0") == "fp6"
    loaded = load_quantization_config(tmp_path)
    assert loaded == {"quant_method": "fp6", "groups": ["vision", "prefill"], "normalized_hook": True}
    presets = {"bf16": QuantConfig(), "fp6": QuantConfig(groups={"vision": "fp6"})}
    resolved, preq = resolve_checkpoint_quant_config(tmp_path, None, presets, default_groups=("vision",))
    assert resolved.groups == {"vision": "fp6", "prefill": "fp6"} and preq == loaded
    via_preq = resolve_quant_config(
        None,
        None,
        presets,
        default_groups=("vision",),
        prequant_cfg={"quant_method": "fp6_v0", "groups": ["vision"]},
    )
    assert via_preq.prequant_cfg == {"quant_method": "fp6", "groups": ["vision"], "normalized_hook": True}

    validate_quant_platform(resolved, _platform("asic", "asic:0"))
    with pytest.raises(ValueError, match="fp6 requires 'asic'"):
        validate_quant_platform(resolved, _platform("cuda", "cuda:0"))

    from xinfer.models.wall_oss_0_5.model import WallOSS05
    from xinfer.models.wallx.qwen35 import WallXQwen35

    with pytest.raises(ValueError, match="fp6 requires 'asic'"):
        WallXQwen35.from_checkpoint(tmp_path, device="cuda:0")
    with pytest.raises(ValueError, match="fp6 requires 'asic'"):
        WallOSS05.from_checkpoint(tmp_path, device="cuda:0")


def test_load_quantization_config_boundary_and_error_cases(tmp_path):
    assert load_quantization_config(None) is None
    assert load_quantization_config(tmp_path) is None

    for bad_explicit in ("", tmp_path, tmp_path / "missing.json"):
        with pytest.raises(FileNotFoundError):
            load_quantization_config(tmp_path, bad_explicit)

    for bad_type in (123, [1, 2], True):
        with pytest.raises(TypeError, match="path or mapping"):
            load_quantization_config(tmp_path, bad_type)

    bad_json = tmp_path / "list_cfg.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping or JSON object"):
        load_quantization_config(tmp_path, bad_json)

    unknown_dir = tmp_path / "unknown"
    unknown_dir.mkdir()
    (unknown_dir / QUANT_CONFIG_FILE).write_text(json.dumps({"quant_method": "int3_experimental"}), encoding="utf-8")
    loaded = load_quantization_config(unknown_dir)
    assert loaded == {"quant_method": "int3_experimental"}
    with pytest.raises(ValueError, match="unsupported checkpoint quantization_config"):
        resolve_checkpoint_quant_config(unknown_dir, None, {"bf16": QuantConfig()})

    # Inline options["hifp8"]["quantization_config"] overrides directory quantization_config.json.
    override_dir = tmp_path / "override"
    override_dir.mkdir()
    (override_dir / QUANT_CONFIG_FILE).write_text(
        json.dumps({"schema_version": 1, "quant_method": "hifp8", "groups": {"vision": "hifp8"}}),
        encoding="utf-8",
    )
    inline = {
        "options": {
            "hifloat8": {
                "quantization_config": {
                    "schema_version": 1,
                    "quant_method": "hifloat8",
                    "groups": {"vision": "hifloat8", "action": "hifloat8"},
                    "quantize_attention": True,
                }
            }
        }
    }
    presets = {
        "bf16": QuantConfig(),
        "hifp8": QuantConfig(groups={"vision": "hifp8"}),
        "preset_inline": QuantConfig(
            options={
                "hifp8": {
                    "quantization_config": {
                        "schema_version": 1,
                        "quant_method": "hifloat8",
                        "groups": {"prefill": "hifloat8"},
                        "quantize_attention": True,
                    }
                }
            }
        ),
    }
    quant, preq = resolve_checkpoint_quant_config(override_dir, inline, presets)
    assert preq is not None and preq["quant_method"] == "hifp8"
    assert quant.groups == {"vision": "hifp8", "action": "hifp8"}
    assert quant.options["hifp8"]["quantize_attention"] is True

    preset_quant, preset_preq = resolve_checkpoint_quant_config(None, "preset_inline", presets)
    assert preset_preq is not None and preset_preq["quant_method"] == "hifp8"
    assert preset_quant.groups == {"prefill": "hifp8"}
    assert preset_quant.options["hifp8"]["quantize_attention"] is True


@pytest.mark.parametrize(
    "bad_target",
    [
        _platform("cuda", "cuda:0", "cuda-sm120"),
        _platform("rpu", "rpu:0", "rpu-tp8"),
        _platform("cpu", "cpu", "cpu"),
        _platform("rocm", "cuda:0", "rocm-gfx942"),
        "cuda",
        "cuda:0",
        "rpu",
        "rpu:0",
        "cpu",
        "mps",
    ],
)
@pytest.mark.parametrize(
    ("quant_arg", "preq_arg"),
    [
        ("hifp8", None),
        ("hifloat8", None),
        (QuantConfig(default="hifp8"), None),
        (QuantConfig(groups={"vision": "hifloat8"}), None),
        (QuantConfig(options={"hifp8": {"quantize_attention": True}}), None),
        ({"groups": {"prefill": "hifp8"}}, None),
        ({"options": {"hifloat8": {"quantize_attention": False}}}, None),
        (None, {"quant_method": "hifp8"}),
    ],
)
def test_hifp8_ascend_platform_check_blocks_all_non_ascend_platforms(bad_target, quant_arg, preq_arg):
    with pytest.raises(ValueError, match="Ascend-exclusive.*Ascend NPU"):
        validate_quant_platform(quant_arg, bad_target, prequant_cfg=preq_arg)


@pytest.mark.parametrize(
    "non_cpu_target",
    [
        _platform("cuda", "cuda:0", "cuda-sm120"),
        _platform("rpu", "rpu:0", "rpu-tp8"),
        _platform("rocm", "cuda:0", "rocm-gfx942"),
        "cuda:0",
        "rpu:0",
    ],
)
def test_allow_cpu_does_not_bypass_non_ascend_accelerator_rejection(non_cpu_target):
    q = QuantConfig(groups={"vision": "hifp8"}, options={"hifp8": {"allow_cpu": True}})
    with pytest.raises(ValueError, match="Ascend-exclusive.*Ascend NPU"):
        validate_quant_platform(q, non_cpu_target, numerics="reference")


def test_hifp8_ascend_platform_check_accepts_ascend_and_explicit_cpu_reference():
    ascend = _platform("ascend", "npu:0", "ascend-950dt9582")
    validate_quant_platform("hifp8", ascend)
    validate_quant_platform("hifloat8", "npu:0")
    validate_quant_platform(None, ascend, prequant_cfg={"quant_method": "hifp8"})
    validate_quant_platform(
        QuantConfig(groups={"vision": "hifp8"}, options={"hifp8": {"allow_cpu": True}}),
        _platform("cpu", "cpu", "cpu"),
    )
    validate_quant_platform("hifp8", "cpu", numerics="reference")


def test_policy_and_serve_fail_fast_on_hifp8_for_non_ascend_platforms(monkeypatch, tmp_path):
    """Policy and serve pass options through cleanly; Model.from_checkpoint rejects non-Ascend before weight loading."""
    import importlib
    import xinfer.loader as loader_pkg
    from xinfer.entrypoints import policy as policy_module
    from xinfer.entrypoints import serve as serve_module
    from xinfer.models.wall_oss_0_5 import model as oss05_model_module
    from xinfer.models.wallx import qwen35 as qwen35_module

    opened_safetensors = []

    def forbidden_safetensors(*args, **kwargs):
        opened_safetensors.append((args, kwargs))
        raise AssertionError("SafetensorsCheckpoint must not open after platform rejection")

    monkeypatch.setattr(loader_pkg, "SafetensorsCheckpoint", forbidden_safetensors)
    monkeypatch.setattr(qwen35_module, "SafetensorsCheckpoint", forbidden_safetensors)
    monkeypatch.setattr(oss05_model_module, "SafetensorsCheckpoint", forbidden_safetensors)

    preq_dir = tmp_path / "hifp8_ckpt"
    preq_dir.mkdir()
    (preq_dir / QUANT_CONFIG_FILE).write_text(
        json.dumps({"schema_version": 1, "quant_method": "hifp8"}),
        encoding="utf-8",
    )

    for model_id in ("wall-oss-1.0-nano", "wall-oss-0.5"):
        for target_plat in (
            _platform("cuda", "cuda:0", "cuda-sm120"),
            _platform("cpu", "cpu", "cpu"),
            _platform("rpu", "rpu:0", "rpu-tp8"),
        ):
            monkeypatch.setattr(policy_module, "resolve_platform", lambda device, p=target_plat: p)
            monkeypatch.setattr(policy_module.ops.registry, "load_plugins", lambda: None)
            monkeypatch.setattr(
                policy_module.ops.registry, "build_table", lambda *a, **kw: SimpleNamespace(report=lambda: ())
            )
            expected_err = (
                "Ascend-exclusive|Ascend NPU|accepts only FP16|allow_candidate=True|"
                "unsupported wall_oss_1_0_nano execution options"
                if model_id == "wall-oss-1.0-nano" and target_plat.capabilities.device_type == "rpu"
                else "Ascend-exclusive|Ascend NPU"
            )
            with pytest.raises(ValueError, match=expected_err):
                policy_module.Policy(model_id, str(tmp_path), quantization="hifp8")
            with pytest.raises(ValueError, match=expected_err):
                policy_module.Policy(model_id, str(tmp_path), quantization="hifloat8")
            with pytest.raises(ValueError, match=expected_err):
                policy_module.Policy(model_id, str(preq_dir))
            with pytest.raises(ValueError, match=expected_err):
                policy_module.Policy(model_id, str(tmp_path), quantization_config={"quant_method": "hifp8"})

    assert opened_safetensors == []

    # Policy passes model_options through unmutated (zero config parsing in Policy) and reads model.quantization.
    from xinfer.models.interface import Capabilities, Stage, StageGraph

    ascend_plat = _platform("ascend", "npu:0", "ascend-950dt9582")
    graph = StageGraph(Stage("step", "step"))
    stub_model = SimpleNamespace(
        stage_graph=graph,
        capabilities=lambda: Capabilities(batch_sizes={"step": (1,)}, num_steps=1),
        shape_buckets=lambda: {},
        io_schema=lambda: None,
        input_processor=lambda: None,
        output_processor=lambda: None,
        quantization="hifp8",
    )
    received_opts, tuned_quantizations = [], []

    def ascend_load(checkpoint, *, device, ops, **opts):
        received_opts.append((device, dict(opts)))
        return stub_model

    monkeypatch.setattr(policy_module, "resolve_platform", lambda device: ascend_plat)
    monkeypatch.setattr(policy_module, "get_model_class", lambda name: SimpleNamespace(from_checkpoint=ascend_load))
    monkeypatch.setattr(policy_module.ops, "warn_slow_fallbacks", lambda *a, **kw: None)
    monkeypatch.setattr(
        policy_module._engine_factory, "create_engine", lambda *a: SimpleNamespace(shutdown=lambda: None)
    )
    monkeypatch.setattr(
        importlib.import_module("xinfer.config.resolve"),
        "find_tuned",
        lambda model_name, arch, q: (tuned_quantizations.append(q), None)[1],
    )
    pol = policy_module.Policy("test", str(tmp_path), device="npu:0", quantization_config={"quant_method": "hifloat8"})
    try:
        assert received_opts == [("npu:0", {"quantization_config": {"quant_method": "hifloat8"}})]
        assert tuned_quantizations == ["hifp8"]
    finally:
        pol.close()

    # xinfer.entrypoints.serve also passes options through and rejects before loading weights on CPU / CUDA.
    for model_id in ("wall-oss-1.0-nano", "wall-oss-0.5"):
        with pytest.raises(ValueError, match="Ascend-exclusive|Ascend NPU"):
            serve_module.main([
                "--model", model_id, "--checkpoint", str(tmp_path),
                "--device", "cpu", "--model-options", '{"quantization": "hifp8"}', "--dry-run",
            ])
        with pytest.raises(ValueError, match="Ascend-exclusive|Ascend NPU"):
            serve_module.main([
                "--model", model_id, "--checkpoint", str(preq_dir),
                "--device", "cpu", "--dry-run",
            ])
    assert opened_safetensors == []


def test_hifp8_optable_and_prequantized_tensor_device_guards():
    from xinfer.models.wall_oss_0_5.optimized import _StageQuant, _resolve_quant_config
    from xinfer.models.wallx.qwen35 import WallXQwen35
    from xinfer.ops.registry import OpTable

    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    for bad_p in ("cuda-sm120", "rpu-tp8", "tpu-v5e", "gaudi-2", "asic-0"):
        bad_table = OpTable(bad_p, cpu_table._selections)
        with ops.use_ops(bad_table), pytest.raises(ValueError, match="Ascend-exclusive"):
            make_method("hifp8")

    # Non-mapping options must be rejected rather than silently ignored, and canonical option keys win over aliases.
    with ops.use_ops(cpu_table):
        for bad_opt in ("not-a-mapping", 123, ["bad"]):
            with pytest.raises(ValueError, match="unsupported mxfp8 quantization options"):
                make_method("mxfp8", QuantConfig(default="mxfp8", options={"mxfp8": bad_opt}))
            with pytest.raises(ValueError, match="unsupported hifp8 quantization options"):
                make_method("hifp8", QuantConfig(default="hifp8", options={"hifp8": bad_opt}))
            with pytest.raises(ValueError, match="unsupported hifp8 quantization options"):
                validate_quant_platform(
                    QuantConfig(default="hifp8", options={"hifp8": bad_opt}),
                    _platform("ascend", "npu:0", "ascend-950dt9582"),
                )

        dual_opts = QuantConfig(
            default="hifloat8",
            options={"hifloat8": {"allow_cpu": False}, "hifp8": {"allow_cpu": True}},
        )
        assert make_method("hifloat8", dual_opts).allow_cpu is True
        validate_quant_platform(dual_opts, _platform("cpu", "cpu", "cpu"))

    # Model resolvers run platform validation before model-group errors (even for default='hifp8' or mixed groups).
    for bad_q in (
        QuantConfig(default="hifp8"),
        {"groups": {"vision": "mxfp8", "action": "hifp8"}},
    ):
        with pytest.raises(ValueError, match="Ascend-exclusive"):
            WallXQwen35.from_checkpoint("unused", device="cuda:0", quantization=bad_q)
        with pytest.raises(ValueError, match="Ascend-exclusive"):
            _resolve_quant_config(bad_q, device="cuda:0")

    # Pre-quantized Linear, ParamGroup, and WALL-OSS-0.5 _StageQuant on CPU without allow_cpu=True must reject.
    with ops.use_ops(cpu_table), use_quant(QuantConfig(default="hifp8")):
        lin = Linear(32, 16, bias=False).to("meta")
        del lin._parameters["weight"]
        lin.register_buffer("weight_q", torch.zeros((16, 32), dtype=torch.uint8))
        lin.register_buffer("weight_scales", torch.ones((1,), dtype=torch.float32))
        lin.register_buffer("act_scale", torch.ones((1,), dtype=torch.float32))
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            process_weights(lin)
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            lin(torch.randn(2, 32, dtype=torch.bfloat16))

        hf8 = make_method("hifp8")
        x = torch.randn(2, 32, dtype=torch.bfloat16)
        gu = torch.randn(2, 64, dtype=torch.bfloat16)
        g = torch.ones(32, dtype=torch.bfloat16)
        s = torch.tensor([0.1], dtype=torch.float32)
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            hf8.quantize_activation(x, scale=s)
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            hf8.rmsnorm_quantize(x, g, 1e-6, scale=s)
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            hf8.add_rmsnorm_quantize(x, x, g, 1e-6, scale=s)
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            hf8.layernorm_quantize(x, g, g, 1e-6, scale=s)
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            hf8.silu_mul_quantize(gu, scale=s)

        sq_pg = ParamGroup()
        sq_pg.register_buffer("w_q", torch.zeros((16, 32), dtype=torch.uint8))
        sq_pg.register_buffer("w_scales", torch.ones((1,), dtype=torch.float32))
        sq_pg.register_buffer("w_act_scale", s)
        sq = _StageQuant(cpu_table, hf8)
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            sq.quantize_weight(sq_pg, "w")
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            sq.add_rms_norm_quantize(x, x, g, 1e-6, group=sq_pg, scale_attr="w")
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            sq.silu_mul_quantize(gu, group=sq_pg, scale_attr="w")

    pg = ParamGroup()
    pg.register_buffer("w_q", torch.zeros((16, 32), dtype=torch.uint8))
    pg.register_buffer("w_scales", torch.ones((1,), dtype=torch.float32))
    with pytest.raises(RuntimeError, match="Ascend-exclusive"):
        pg.quantize("hifp8", cpu_table, "w", allow_cpu=False)


def test_wall05_inline_quantization_config_overrides_directory_metadata(tmp_path):
    from xinfer.models.wall_oss_0_5.optimized import _resolve_quant_config

    (tmp_path / QUANT_CONFIG_FILE).write_text(
        json.dumps({"schema_version": 1, "quant_method": "hifp8", "groups": {"vision.blocks": "hifp8"}}),
        encoding="utf-8",
    )
    inline_override = {
        "options": {
            "hifp8": {
                "allow_cpu": True,
                "quantization_config": {
                    "schema_version": 1,
                    "quant_method": "hifloat8",
                    "groups": {"vision.blocks": "hifloat8", "action": "hifloat8"},
                    "quantize_attention": True,
                },
            }
        }
    }
    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    with ops.use_ops(cpu_table):
        quant, resolved_prequant = _resolve_quant_config(inline_override, device="cpu", path=tmp_path)
    assert resolved_prequant is not None and resolved_prequant["quant_method"] == "hifp8"
    assert resolved_prequant["groups"] == {"vision.blocks": "hifloat8", "action": "hifloat8"}
    assert quant.groups == {"vision.blocks": "hifp8", "action": "hifp8"}
    assert quant.options["hifp8"]["quantize_attention"] is True


def _build_tiny_prequantized_nano_and_oss05(root: Path) -> tuple[Path, Path, Path, Path]:
    """Build tiny BF16 and pre-quantized HiFP8 checkpoints for both WALL-OSS-1.0-Nano and WALL-OSS-0.5."""
    from safetensors.torch import load_file, save_file

    models_tests = str(ROOT / "tests" / "models")
    if models_tests not in sys.path:
        sys.path.insert(0, models_tests)
    from test_wall_oss_0_5_tiny import _write_tiny_ckpt
    from wall_oss_1_0_nano_checkpoint import write_checkpoint
    from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano, weight_mapping as nano_weight_mapping
    from xinfer.ops.reference import hifloat8 as hf8_ref

    cpu_table = ops.registry.build_table(resolve_platform("cpu"))

    nano_bf16 = root / "nano_bf16"
    nano_bf16.mkdir()
    write_checkpoint(nano_bf16)
    with ops.use_ops(cpu_table):
        nano_shell = WallOSS10Nano(WallOSS10NanoConfig.load(nano_bf16), embedding_rows=300, numerics="reference")
    nano_raw = {}
    for target, source in nano_weight_mapping(nano_shell).items():
        shape = dict(nano_shell.named_parameters())[target].shape
        for name in source.keys:
            nano_raw.setdefault(name, torch.randn(shape) * 0.02)
    save_file(nano_raw, str(nano_bf16 / "model.safetensors"))

    nano_hf8 = root / "nano_hf8"
    nano_hf8.mkdir()
    for p in nano_bf16.iterdir():
        if p.is_file() and p.name != "model.safetensors":
            (nano_hf8 / p.name).write_bytes(p.read_bytes())
    nano_q = {}
    for k, t in nano_raw.items():
        skip = (
            t.ndim != 2
            or not k.endswith(".weight")
            or "embed_tokens" in k
            or "pos_embed" in k
            or "patch_embed" in k
            or "layernorm_action" in k
            or "norm_action" in k
            or "action_processor." in k
            or "linear_attn.in_proj_b" in k
            or "linear_attn.in_proj_a" in k
        )
        if not skip:
            q, s = hf8_ref.quantize_weight(t.to(torch.bfloat16), mode="mse")
            nano_q[f"{k}.weight_q"] = q
            nano_q[f"{k}.weight_scale"] = s
            nano_q[f"{k}.act_scale"] = torch.tensor([0.1], dtype=torch.float32)
        else:
            nano_q[k] = t
    save_file(nano_q, str(nano_hf8 / "model.safetensors"))
    (nano_hf8 / QUANT_CONFIG_FILE).write_text(
        json.dumps({
            "schema_version": 1,
            "quant_method": "hifloat8",
            "quantize_attention": True,
            "groups": {"vision": "hifloat8", "prefill": "hifp8", "action": "hifp8"},
        }),
        encoding="utf-8",
    )

    oss05_bf16 = root / "oss05_bf16"
    oss05_bf16.mkdir()
    with ops.use_ops(cpu_table):
        _write_tiny_ckpt(oss05_bf16, seed=0)
    oss05_raw = load_file(str(oss05_bf16 / "model.safetensors"))
    oss05_hf8 = root / "oss05_hf8"
    oss05_hf8.mkdir()
    for p in oss05_bf16.iterdir():
        if p.is_file() and p.name != "model.safetensors":
            (oss05_hf8 / p.name).write_bytes(p.read_bytes())
    oss05_q = {}
    for k, t in oss05_raw.items():
        if (
            k.endswith(".weight")
            and t.ndim == 2
            and k not in ("model.embed_tokens.weight", "visual.patch_embed.proj.weight")
            and not k.startswith("action_preprocessor.")
        ):
            q, s = hf8_ref.quantize_weight(t.to(torch.bfloat16), mode="mse")
            oss05_q[f"{k}.weight_q"] = q
            oss05_q[f"{k}.weight_scale"] = s
            oss05_q[f"{k}.act_scale"] = torch.tensor([0.1], dtype=torch.float32)
        else:
            oss05_q[k] = t
    save_file(oss05_q, str(oss05_hf8 / "model.safetensors"))
    (oss05_hf8 / QUANT_CONFIG_FILE).write_text(
        json.dumps({
            "schema_version": 1,
            "quant_method": "hifp8",
            "quantize_attention": False,
            "groups": {
                "vision.blocks": "hifp8",
                "vision.merger": "hifp8",
                "prefill": "hifp8",
                "action": "hifp8",
            },
        }),
        encoding="utf-8",
    )
    return nano_bf16, nano_hf8, oss05_bf16, oss05_hf8


def test_single_read_centralized_quant_config_across_models_policy_and_serve(monkeypatch, tmp_path):
    """Quantization config file is read at most once across Policy, serve, and Model.from_checkpoint."""
    import importlib
    from xinfer import Policy
    from xinfer.entrypoints import serve as serve_module
    from xinfer.models.layers.quantization import config as qcfg_mod
    from xinfer.models.wall_oss_0_5.model import WallOSS05
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano

    nano_bf16, nano_hf8, oss05_bf16, oss05_hf8 = _build_tiny_prequantized_nano_and_oss05(tmp_path)

    ext_nano_cfg = tmp_path / "external_nano_quant.json"
    ext_nano_cfg.write_text((nano_hf8 / QUANT_CONFIG_FILE).read_text(encoding="utf-8"), encoding="utf-8")
    ext_oss05_cfg = tmp_path / "external_oss05_quant.json"
    ext_oss05_cfg.write_text((oss05_hf8 / QUANT_CONFIG_FILE).read_text(encoding="utf-8"), encoding="utf-8")

    real_load = qcfg_mod.load_quantization_config
    real_read_text = Path.read_text
    load_calls: list[tuple[object, object]] = []
    json_reads: list[str] = []

    def spy_load(checkpoint_dir, explicit=None):
        load_calls.append((checkpoint_dir, explicit))
        return real_load(checkpoint_dir, explicit)

    def spy_read_text(self: Path, *args, **kwargs):
        if self.name in (QUANT_CONFIG_FILE, ext_nano_cfg.name, ext_oss05_cfg.name):
            json_reads.append(self.name)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(qcfg_mod, "load_quantization_config", spy_load)
    monkeypatch.setattr(Path, "read_text", spy_read_text)

    cpu_table = ops.registry.build_table(resolve_platform("cpu"))

    # 1. WALL-OSS-0.5: auto-discovered, top-level quantization_config, and inline options
    for call_kwargs, expected_file in (
        ({"quantization": {"options": {"hifp8": {"allow_cpu": True}}}}, QUANT_CONFIG_FILE),
        (
            {"quantization": {"options": {"hifp8": {"allow_cpu": True}}}, "quantization_config": str(ext_oss05_cfg)},
            ext_oss05_cfg.name,
        ),
        (
            {
                "quantization": {
                    "options": {"hifp8": {"allow_cpu": True, "quantization_config": str(ext_oss05_cfg)}}
                }
            },
            ext_oss05_cfg.name,
        ),
    ):
        load_calls.clear()
        json_reads.clear()
        with ops.use_ops(cpu_table):
            m05 = WallOSS05.from_checkpoint(
                oss05_hf8, device="cpu", processing={"prompt_bucket": 0}, **call_kwargs
            )
        assert len(load_calls) == 1, f"expected 1 load_quantization_config call, got {load_calls}"
        assert json_reads == [expected_file]
        assert m05.quantization == "hifp8"

    # 2. WALL-OSS-1.0-Nano: auto-discovered, top-level quantization_config, and inline options
    for call_kwargs, expected_file in (
        ({"quantization": {"options": {"hifp8": {"allow_cpu": True}}}}, QUANT_CONFIG_FILE),
        ({"numerics": "reference", "quantization_config": str(ext_nano_cfg)}, ext_nano_cfg.name),
        (
            {
                "quantization": {
                    "options": {"hifp8": {"allow_cpu": True, "quantization_config": str(ext_nano_cfg)}}
                }
            },
            ext_nano_cfg.name,
        ),
    ):
        load_calls.clear()
        json_reads.clear()
        with ops.use_ops(cpu_table):
            mn = WallOSS10Nano.from_checkpoint(nano_hf8, device="cpu", **call_kwargs)
        assert len(load_calls) == 1, f"expected 1 load_quantization_config call, got {load_calls}"
        assert json_reads == [expected_file]
        assert mn.quantization == "hifp8"

    # 3. Policy end-to-end startup with quantization_config and omitted quantization:
    #    reads JSON exactly once (inside Model.from_checkpoint) and propagates model.quantization="hifp8" to resolve().
    tuned_seen: list[str | None] = []
    monkeypatch.setattr(
        importlib.import_module("xinfer.config.resolve"),
        "find_tuned",
        lambda model_name, arch, q: (tuned_seen.append(q), None)[1],
    )
    monkeypatch.setattr(
        WallOSS10Nano,
        "build_processors",
        classmethod(lambda cls, checkpoint, **opts: (lambda obs: obs, lambda out, req: out, {})),
    )

    load_calls.clear()
    json_reads.clear()
    tuned_seen.clear()
    with Policy(
        "wall-oss-1.0-nano",
        str(nano_hf8),
        device="cpu",
        cudagraphs=False,
        numerics="reference",
        quantization_config=str(ext_nano_cfg),
    ) as pol:
        assert pol.model.quantization == "hifp8"
    assert len(load_calls) == 1
    assert json_reads == [ext_nano_cfg.name]
    assert tuned_seen == ["hifp8"]

    # 4. serve.main --dry-run end-to-end startup with quantization_config and omitted quantization:
    #    reads JSON exactly once and resolves model.quantization="hifp8".
    load_calls.clear()
    json_reads.clear()
    tuned_seen.clear()
    resolved_out = tmp_path / "serve_resolved.json"
    serve_module.main([
        "--model", "wall-oss-1.0-nano",
        "--checkpoint", str(nano_hf8),
        "--device", "cpu",
        "--model-options", json.dumps({"numerics": "reference", "quantization_config": str(ext_nano_cfg)}),
        "--resolved-config", str(resolved_out),
        "--dry-run",
    ])
    assert len(load_calls) == 1
    assert json_reads == [ext_nano_cfg.name]
    assert tuned_seen == ["hifp8"]
    assert serve_module._model_info(
        SimpleNamespace(model="wall-oss-1.0-nano"), pol.model, resolve_platform("cpu"), pol.model.quantization
    )["quantization"] == "hifp8"

    # 5. Plain BF16 checkpoint without quantization_config.json opens 0 quantization JSON files.
    load_calls.clear()
    json_reads.clear()
    with ops.use_ops(cpu_table):
        m_bf16_05 = WallOSS05.from_checkpoint(oss05_bf16, device="cpu", processing={"prompt_bucket": 0})
        m_bf16_nano = WallOSS10Nano.from_checkpoint(nano_bf16, device="cpu")
    assert len(load_calls) == 2 and json_reads == []
    assert m_bf16_05.quantization == "bf16"
    assert m_bf16_nano.quantization == "bf16"


def test_resolve_quant_config_effective_quantization_and_conflict_matrix(tmp_path):
    """Unified resolve_quant_config handles presets, aliases, custom configs, and conflict errors consistently."""
    from xinfer.entrypoints.serve import _model_info
    from xinfer.models.wall_oss_0_5.optimized import QUANT_PRESETS as OSS05_PRESETS, resolve_model_quant_config
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano
    from xinfer.models.wallx.qwen35 import QUANT_GROUPS_ALL, QUANT_PRESETS

    # Effective quantization across None, preset names, legacy aliases, preset-equivalent QuantConfig, and custom dict.
    r_none = resolve_quant_config(tmp_path, None, QUANT_PRESETS)
    assert isinstance(r_none, ResolvedQuantConfig)
    assert r_none.quantization == "bf16" and r_none.prequant_cfg is None

    r_empty = resolve_quant_config(tmp_path, {}, QUANT_PRESETS)
    assert r_empty.quantization == "bf16"

    r_alias = resolve_quant_config(tmp_path, "hifloat8", QUANT_PRESETS)
    assert r_alias.quantization == "hifp8" and r_alias.config == QUANT_PRESETS["hifp8"]

    r_preset_qc = resolve_quant_config(
        tmp_path, QuantConfig(groups={"vision": "mxfp8", "prefill": "mxfp8"}), QUANT_PRESETS
    )
    assert r_preset_qc.quantization == "mxfp8"

    # Redundant inherited "bf16" group overrides still match the canonical preset; non-empty options on an
    # all-BF16 QuantConfig remain custom rather than collapsing to plain "bf16".
    r_redundant_bf16 = resolve_quant_config(
        tmp_path,
        {"groups": {"vision.blocks": "mxfp8", "vision.merger": "mxfp8", "prefill": "mxfp8", "action": "bf16"}},
        OSS05_PRESETS,
    )
    assert r_redundant_bf16.quantization == "mxfp8"
    for bf16_with_opts in (
        QuantConfig(groups={}, options={"mxfp8": {}}),
        QuantConfig(groups={"vision": "bf16"}, options={"mxfp8": {}}),
    ):
        r_bf16_opts = resolve_quant_config(tmp_path, bf16_with_opts, QUANT_PRESETS)
        assert isinstance(r_bf16_opts.quantization, QuantConfig)

    r_custom = resolve_quant_config(tmp_path, {"groups": {"prefill": "mxfp8"}}, QUANT_PRESETS)
    assert isinstance(r_custom.quantization, QuantConfig)
    assert not isinstance(r_custom.quantization, str)
    info = _model_info(
        SimpleNamespace(model="wall-oss-1.0-nano"),
        SimpleNamespace(numerics="optimized"),
        resolve_platform("cpu"),
        r_custom.quantization,
    )
    assert info["quantization"] == "custom"

    # Boundary type & unknown preset errors.
    for bad_type in (123, ["hifp8"], 3.14):
        with pytest.raises(TypeError, match="quantization must be"):
            resolve_quant_config(tmp_path, bad_type, QUANT_PRESETS)
    with pytest.raises(ValueError, match="unknown quantization preset"):
        resolve_quant_config(tmp_path, "int2_unknown", QUANT_PRESETS)

    # Conflicting top-level quantization_config vs inline options["hifp8"]["quantization_config"],
    # and conflicting inline quantization_config across alias keys in options.
    with pytest.raises(ValueError, match="conflicting quantization_config"):
        resolve_quant_config(
            tmp_path,
            {"options": {"hifp8": {"quantization_config": {"quant_method": "hifp8", "groups": ["vision"]}}}},
            QUANT_PRESETS,
            quantization_config={"quant_method": "hifp8", "groups": ["prefill"]},
        )
    with pytest.raises(ValueError, match="conflicting quantization_config"):
        resolve_quant_config(
            tmp_path,
            {
                "options": {
                    "hifloat8": {"quantization_config": {"quant_method": "hifp8", "groups": ["vision"]}},
                    "hifp8": {"quantization_config": {"quant_method": "hifp8", "groups": ["prefill"]}},
                }
            },
            QUANT_PRESETS,
        )

    # Empty-group pre-quantized HiFP8 metadata is still recognized as HiFP8 (not misclassified as MXFP8).
    r_empty_hf8 = resolve_model_quant_config(
        None,
        device="npu:0",
        quantization_config={"schema_version": 1, "quant_method": "hifp8", "groups": {}},
    )
    assert r_empty_hf8.quantization == "hifp8" and r_empty_hf8.config.groups == {}

    # Pre-quantized checkpoint conflicts with incompatible user quantization arguments.
    preq_dir = tmp_path / "preq"
    preq_dir.mkdir()
    (preq_dir / QUANT_CONFIG_FILE).write_text(
        json.dumps({"schema_version": 1, "quant_method": "hifp8", "groups": ["vision", "prefill"]}),
        encoding="utf-8",
    )
    for conflicting in (
        "bf16",
        "mxfp8",
        "nvfp4",
        {"default": "mxfp8"},
        {"groups": {"vision": "bf16"}},
        {"groups": {"action": "mxfp8"}},
    ):
        with pytest.raises(ValueError, match="incompatible"):
            resolve_quant_config(preq_dir, conflicting, QUANT_PRESETS, default_groups=QUANT_GROUPS_ALL)

    # RPU dispatch preserves WallOSS10NanoRPU's execution-option whitelist and FP16 error message.
    with pytest.raises(ValueError, match="unsupported wall_oss_1_0_nano execution options"):
        WallOSS10Nano.from_checkpoint(
            tmp_path, device="rpu:0", quantization="fp16", quantization_config=None, allow_candidate=True
        )
    with pytest.raises(ValueError, match="WALL-OSS-1.0-Nano accepts only FP16"):
        WallOSS10Nano.from_checkpoint(tmp_path, device="rpu:0", quantization="int8", allow_candidate=True)
