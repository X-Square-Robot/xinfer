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
    canonical_method_name,
    load_quantization_config,
    resolve_checkpoint_quant_config,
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
    validate_quant_platform,
)
from xinfer.models.wall_oss_0_5.model import WallOSS05
from xinfer.models.wall_oss_0_5.optimized import resolve_quant_config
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
    resolved, preq = resolve_checkpoint_quant_config(ckpt, q, QUANT_PRESETS)
    assert preq is None
    validate_quant_platform(resolved, cpu)

table = ops.registry.build_table(cpu)
with ops.use_ops(table):
    resolve_quant_config(QuantConfig(groups={"prefill": "mxfp8"}), device="cpu", path=ckpt)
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
        WallOSS10Nano.from_checkpoint(nano_dir, device="cpu", quantization=preset)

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
    assert loaded == {"quant_method": "fp6", "groups": ["vision", "prefill"]}
    presets = {"bf16": QuantConfig(), "fp6": QuantConfig(groups={"vision": "fp6"})}
    resolved, preq = resolve_checkpoint_quant_config(tmp_path, None, presets, default_groups=("vision",))
    assert resolved.groups == {"vision": "fp6", "prefill": "fp6"} and preq == loaded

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
    from xinfer.entrypoints import policy as policy_module
    from xinfer.entrypoints import serve as serve_module

    called = []

    def forbidden_load(*args, **kwargs):
        called.append((args, kwargs))
        raise AssertionError("from_checkpoint must not run after platform rejection")

    monkeypatch.setattr(policy_module, "get_model_class", lambda name: SimpleNamespace(from_checkpoint=forbidden_load))

    preq_dir = tmp_path / "hifp8_ckpt"
    preq_dir.mkdir()
    (preq_dir / QUANT_CONFIG_FILE).write_text(
        json.dumps({"schema_version": 1, "quant_method": "hifp8"}),
        encoding="utf-8",
    )

    for target_plat in (_platform("cuda", "cuda:0", "cuda-sm120"), _platform("cpu", "cpu", "cpu")):
        monkeypatch.setattr(policy_module, "resolve_platform", lambda device, p=target_plat: p)
        with pytest.raises(ValueError, match="Ascend-exclusive"):
            policy_module.Policy("test", str(tmp_path), quantization="hifp8")
        with pytest.raises(ValueError, match="Ascend-exclusive"):
            policy_module.Policy("test", str(tmp_path), quantization="hifloat8")
        with pytest.raises(ValueError, match="Ascend-exclusive"):
            policy_module.Policy("test", str(preq_dir))
        with pytest.raises(ValueError, match="Ascend-exclusive"):
            policy_module.Policy("test", str(tmp_path), quantization_config={"quant_method": "hifp8"})

    assert called == []

    # Positive Ascend platform check: Policy accepts HiFP8 on Ascend and canonicalizes quant_method.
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
    received_opts = []

    def ascend_load(checkpoint, *, device, ops, **opts):
        received_opts.append((device, opts))
        return stub_model

    monkeypatch.setattr(policy_module, "resolve_platform", lambda device: ascend_plat)
    monkeypatch.setattr(policy_module, "get_model_class", lambda name: SimpleNamespace(from_checkpoint=ascend_load))
    monkeypatch.setattr(policy_module.ops.registry, "load_plugins", lambda: None)
    monkeypatch.setattr(policy_module.ops.registry, "build_table", lambda *a, **kw: SimpleNamespace(report=lambda: ()))
    monkeypatch.setattr(policy_module.ops, "warn_slow_fallbacks", lambda *a, **kw: None)
    monkeypatch.setattr(
        policy_module._engine_factory, "create_engine", lambda *a: SimpleNamespace(shutdown=lambda: None)
    )
    pol = policy_module.Policy("test", str(tmp_path), device="npu:0", quantization_config={"quant_method": "hifloat8"})
    try:
        assert received_opts == [
            ("npu:0", {"quantization_config": {"quant_method": "hifloat8"}, "quantization": "hifp8"})
        ]
    finally:
        pol.close()

    # xinfer.entrypoints.serve also rejects before loading weights on CPU / CUDA.
    with pytest.raises(ValueError, match="Ascend-exclusive"):
        serve_module.main([
            "--model", "wall-oss-1.0-nano", "--checkpoint", str(tmp_path),
            "--device", "cpu", "--model-options", '{"quantization": "hifp8"}', "--dry-run",
        ])
    with pytest.raises(ValueError, match="Ascend-exclusive"):
        serve_module.main([
            "--model", "wall-oss-1.0-nano", "--checkpoint", str(preq_dir),
            "--device", "cpu", "--dry-run",
        ])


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
