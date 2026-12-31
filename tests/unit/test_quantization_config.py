"""Unit tests for public quantization config decoupling, lazy loading, and Ascend-only HiF8 guards."""

from __future__ import annotations

import importlib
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


def test_non_hif8_flows_never_import_or_execute_hif8_module(tmp_path):
    """Importing entrypoints/models and resolving BF16/MXFP8/NVFP4/RPU-FP16 must never load hif8 modules."""
    script = """
import sys
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import save_file
import torch

from xinfer import Policy, ops
from xinfer.entrypoints import _factory, serve
from xinfer.models.layers.quantization import QuantConfig
from xinfer.models.layers.quantization.config import (
    load_quantization_config,
    resolve_quant_config,
    validate_quant_platform,
)
from xinfer.models.wall_oss_0_5.optimized import resolve_model_quant_config
from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano, weight_mapping
from xinfer.models.wall_oss_1_0_nano.rpu import model as rpu_model
from xinfer.models.wall_oss_1_0_nano.rpu.model import WallOSS10NanoRPU
from xinfer.models.wallx.qwen35 import QUANT_PRESETS
from xinfer.platforms.cpu import cpu_platform
from wall_oss_1_0_nano_checkpoint import write_checkpoint

ckpt = Path(sys.argv[1])
assert load_quantization_config(ckpt) is None and load_quantization_config(None) is None

cpu = cpu_platform()
for q in (None, "bf16", "mxfp8", "nvfp4", {"groups": {"vision": "mxfp8", "prefill": "nvfp4_mse"}}):
    rq = resolve_quant_config(ckpt, q, QUANT_PRESETS)
    assert rq.prequant_cfg is None
    validate_quant_platform(rq.config, cpu)

table = ops.registry.build_table(cpu)
with ops.use_ops(table):
    resolve_model_quant_config(QuantConfig(groups={"prefill": "mxfp8"}), device="cpu", path=ckpt)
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

rpu_model.preflight_checkpoint = lambda path: SimpleNamespace(config=SimpleNamespace())
WallOSS10NanoRPU.build_processors = classmethod(lambda cls, path, **kw: (lambda o: o, lambda out, r: out, None))
WallOSS10NanoRPU.prepare_rpu = lambda self, ctx: None
_factory._rpu_context = lambda table, **kw: SimpleNamespace(close=lambda: None)
m_rpu = WallOSS10Nano.from_checkpoint("unused", device="rpu:0", quantization="fp16", allow_candidate=True)
assert isinstance(m_rpu, WallOSS10NanoRPU) and m_rpu.quantization == "fp16"

with Policy("echo_model:EchoModel", str(ckpt), device="cpu", cudagraphs=False) as policy:
    assert list(policy.infer({"x": [1.0, 2.0]})["y"]) == [3.0, 5.0]

assert "xinfer.models.layers.quantization.hif8" not in sys.modules
assert "xinfer.loader.hif8" not in sys.modules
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
    rq = resolve_quant_config(tmp_path, None, presets, default_groups=("vision",))
    assert rq.config.groups == {"vision": "fp6", "prefill": "fp6"} and rq.prequant_cfg == loaded
    via_explicit = resolve_quant_config(
        None, None, presets, default_groups=("vision",),
        quantization_config={"quant_method": "fp6_v0", "groups": ["vision"]},
    )
    assert via_explicit.prequant_cfg == {"quant_method": "fp6", "groups": ["vision"], "normalized_hook": True}

    validate_quant_platform(rq.config, _platform("asic", "asic:0"))
    with pytest.raises(ValueError, match="fp6 requires 'asic'"):
        validate_quant_platform(rq.config, _platform("cuda", "cuda:0"))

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
    assert load_quantization_config(unknown_dir) == {"quant_method": "int3_experimental"}
    with pytest.raises(ValueError, match="unsupported checkpoint quantization_config"):
        resolve_quant_config(unknown_dir, None, {"bf16": QuantConfig()})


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
        ("hif8", None),
        ("hifloat8", None),
        (QuantConfig(default="hif8"), None),
        (QuantConfig(groups={"vision": "hifloat8"}), None),
        (QuantConfig(options={"hif8": {"quantize_attention": True}}), None),
        ({"groups": {"prefill": "hif8"}}, None),
        ({"options": {"hifloat8": {"quantize_attention": False}}}, None),
        (None, {"quant_method": "hif8"}),
    ],
)
def test_hif8_ascend_platform_check_blocks_all_non_ascend_platforms(bad_target, quant_arg, preq_arg):
    with pytest.raises(ValueError, match="Ascend-exclusive.*Ascend NPU"):
        validate_quant_platform(quant_arg, bad_target, prequant_cfg=preq_arg)


def test_hif8_ascend_platform_check_allow_cpu_and_ascend():
    for non_cpu in (_platform("cuda", "cuda:0"), _platform("rpu", "rpu:0"), "cuda:0", "rpu:0"):
        q = QuantConfig(groups={"vision": "hif8"}, options={"hif8": {"allow_cpu": True}})
        with pytest.raises(ValueError, match="Ascend-exclusive.*Ascend NPU"):
            validate_quant_platform(q, non_cpu, numerics="reference")

    ascend = _platform("ascend", "npu:0", "ascend-950dt9582")
    validate_quant_platform("hif8", ascend)
    validate_quant_platform("hifloat8", "npu:0")
    validate_quant_platform(None, ascend, prequant_cfg={"quant_method": "hif8"})
    validate_quant_platform(
        QuantConfig(groups={"vision": "hif8"}, options={"hif8": {"allow_cpu": True}}),
        _platform("cpu", "cpu", "cpu"),
    )
    validate_quant_platform("hif8", "cpu", numerics="reference")


def test_policy_and_serve_fail_fast_on_hif8_for_non_ascend_platforms(monkeypatch, tmp_path):
    """Policy and serve pass options through cleanly; Model.from_checkpoint rejects non-Ascend before weight loading."""
    import xinfer.loader as loader_pkg
    from xinfer.entrypoints import policy as policy_module
    from xinfer.entrypoints import serve as serve_module
    from xinfer.models.interface import Capabilities, Stage, StageGraph
    from xinfer.models.wall_oss_0_5 import model as oss05_model_module
    from xinfer.models.wallx import qwen35 as qwen35_module

    def forbidden_safetensors(*args, **kwargs):
        raise AssertionError("SafetensorsCheckpoint must not open after platform rejection")

    for mod in (loader_pkg, qwen35_module, oss05_model_module):
        monkeypatch.setattr(mod, "SafetensorsCheckpoint", forbidden_safetensors)

    preq_dir = tmp_path / "hif8_ckpt"
    preq_dir.mkdir()
    (preq_dir / QUANT_CONFIG_FILE).write_text(
        json.dumps({"schema_version": 1, "quant_method": "hif8"}), encoding="utf-8"
    )

    for model_id in ("wall-oss-1.0-nano", "wall-oss-0.5"):
        for target_plat in (_platform("cuda", "cuda:0"), _platform("cpu", "cpu"), _platform("rpu", "rpu:0")):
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
            for kwargs in (
                {"quantization": "hif8"},
                {"quantization": "hifloat8"},
                {"quantization_config": {"quant_method": "hif8"}},
            ):
                with pytest.raises(ValueError, match=expected_err):
                    policy_module.Policy(model_id, str(tmp_path), **kwargs)
            with pytest.raises(ValueError, match=expected_err):
                policy_module.Policy(model_id, str(preq_dir))

    ascend_plat = _platform("ascend", "npu:0", "ascend-950dt9582")
    stub_model = SimpleNamespace(
        stage_graph=StageGraph(Stage("step", "step")),
        capabilities=lambda: Capabilities(batch_sizes={"step": (1,)}, num_steps=1),
        shape_buckets=lambda: {}, io_schema=lambda: None, input_processor=lambda: None, output_processor=lambda: None,
        quantization="hif8",
    )
    received_opts, tuned_quantizations = [], []

    monkeypatch.setattr(policy_module, "resolve_platform", lambda device: ascend_plat)
    monkeypatch.setattr(
        policy_module, "get_model_class",
        lambda name: SimpleNamespace(
            from_checkpoint=lambda ckpt, *, device, ops, **opts: (
                received_opts.append((device, dict(opts))), stub_model
            )[1]
        ),
    )
    monkeypatch.setattr(policy_module.ops, "warn_slow_fallbacks", lambda *a, **kw: None)
    monkeypatch.setattr(
        policy_module._engine_factory, "create_engine", lambda *a: SimpleNamespace(shutdown=lambda: None)
    )
    monkeypatch.setattr(
        importlib.import_module("xinfer.config.resolve"),
        "find_tuned", lambda model_name, arch, q: (tuned_quantizations.append(q), None)[1],
    )
    with policy_module.Policy("test", str(tmp_path), device="npu:0", quantization_config={"quant_method": "hifloat8"}):
        assert received_opts == [("npu:0", {"quantization_config": {"quant_method": "hifloat8"}})]
        assert tuned_quantizations == ["hif8"]

    for model_id in ("wall-oss-1.0-nano", "wall-oss-0.5"):
        with pytest.raises(ValueError, match="Ascend-exclusive|Ascend NPU"):
            serve_module.main([
                "--model", model_id, "--checkpoint", str(tmp_path),
                "--device", "cpu", "--model-options", '{"quantization": "hif8"}', "--dry-run",
            ])
        with pytest.raises(ValueError, match="Ascend-exclusive|Ascend NPU"):
            serve_module.main(["--model", model_id, "--checkpoint", str(preq_dir), "--device", "cpu", "--dry-run"])


def test_hif8_optable_and_prequantized_tensor_device_guards():
    from xinfer.models.wall_oss_0_5.optimized import _StageQuant, resolve_model_quant_config
    from xinfer.models.wallx.qwen35 import WallXQwen35
    from xinfer.ops.registry import OpTable

    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    for bad_p in ("cuda-sm120", "rpu-tp8", "tpu-v5e", "gaudi-2", "asic-0"):
        with ops.use_ops(OpTable(bad_p, cpu_table._selections)), pytest.raises(ValueError, match="Ascend-exclusive"):
            make_method("hif8")

    with ops.use_ops(cpu_table):
        for bad_opt in ("not-a-mapping", 123, ["bad"]):
            with pytest.raises(ValueError, match="unsupported mxfp8 quantization options"):
                make_method("mxfp8", QuantConfig(default="mxfp8", options={"mxfp8": bad_opt}))
            with pytest.raises(ValueError, match="unsupported hif8 quantization options"):
                make_method("hif8", QuantConfig(default="hif8", options={"hif8": bad_opt}))
            with pytest.raises(ValueError, match="unsupported hif8 quantization options"):
                validate_quant_platform(
                    QuantConfig(default="hif8", options={"hif8": bad_opt}),
                    _platform("ascend", "npu:0", "ascend-950dt9582"),
                )

        dual_opts = QuantConfig(
            default="hifloat8", options={"hifloat8": {"allow_cpu": False}, "hif8": {"allow_cpu": True}},
        )
        assert make_method("hifloat8", dual_opts).allow_cpu is True
        validate_quant_platform(dual_opts, _platform("cpu", "cpu", "cpu"))

    for bad_q in (QuantConfig(default="hif8"), {"groups": {"vision": "mxfp8", "action": "hif8"}}):
        with pytest.raises(ValueError, match="Ascend-exclusive"):
            WallXQwen35.from_checkpoint("unused", device="cuda:0", quantization=bad_q)
        with pytest.raises(ValueError, match="Ascend-exclusive"):
            resolve_model_quant_config(bad_q, device="cuda:0")

    with ops.use_ops(cpu_table), use_quant(QuantConfig(default="hif8")):
        lin = Linear(32, 16, bias=False).to("meta")
        del lin._parameters["weight"]
        lin.register_buffer("weight_q", torch.zeros((16, 32), dtype=torch.uint8))
        lin.register_buffer("weight_scales", torch.ones((1,), dtype=torch.float32))
        lin.register_buffer("act_scale", torch.ones((1,), dtype=torch.float32))
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            process_weights(lin)

        sq_pg = ParamGroup()
        sq_pg.register_buffer("w_q", torch.zeros((16, 32), dtype=torch.uint8))
        sq_pg.register_buffer("w_scales", torch.ones((1,), dtype=torch.float32))
        sq = _StageQuant(cpu_table, make_method("hif8"))
        with pytest.raises(RuntimeError, match="Ascend-exclusive"):
            sq.quantize_weight(sq_pg, "w")

    pg = ParamGroup()
    pg.register_buffer("w_q", torch.zeros((16, 32), dtype=torch.uint8))
    pg.register_buffer("w_scales", torch.ones((1,), dtype=torch.float32))
    with pytest.raises(RuntimeError, match="Ascend-exclusive"):
        pg.quantize("hif8", cpu_table, "w", allow_cpu=False)


def test_single_read_centralized_quant_config_across_models_policy_and_serve(monkeypatch, tmp_path):
    """Quantization config file is read at most once across Policy, serve, and Model.from_checkpoint."""
    from safetensors.torch import save_file
    from xinfer import Policy
    from xinfer.entrypoints import serve as serve_module
    from xinfer.loader import SafetensorsCheckpoint
    from xinfer.models.layers.quantization import config as qcfg_mod
    from xinfer.models.wall_oss_0_5.model import WallOSS05
    from xinfer.models.wall_oss_1_0_nano.config import WallOSS10NanoConfig
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano, weight_mapping as nano_weight_mapping

    monkeypatch.syspath_prepend(str(ROOT / "tests" / "models"))
    from test_wall_oss_0_5_tiny import _write_tiny_ckpt
    from wall_oss_1_0_nano_checkpoint import write_checkpoint

    def _export_tiny_hif8(src_dir: Path, dst_dir: Path, *, groups: dict[str, str], quantize_attention: bool) -> Path:
        dst_dir.mkdir(parents=True, exist_ok=True)
        for p in src_dir.iterdir():
            if p.is_file() and p.name != "model.safetensors":
                (dst_dir / p.name).write_bytes(p.read_bytes())
        raw = SafetensorsCheckpoint(src_dir)
        tensors, quantized_keys = {}, []
        for k in raw.keys():
            t = raw.get(k)
            skip = (
                t.ndim != 2 or not k.endswith(".weight")
                or any(s in k for s in (
                    "embed_tokens", "pos_embed", "patch_embed", "layernorm_action", "norm_action",
                    "action_processor.", "action_preprocessor.", "linear_attn.in_proj_b", "linear_attn.in_proj_a",
                ))
            )
            if not skip:
                tensors[f"{k}.weight_q"] = torch.zeros(t.shape, dtype=torch.uint8)
                tensors[f"{k}.weight_scale"] = torch.ones((1,), dtype=torch.float32)
                tensors[f"{k}.act_scale"] = torch.full((1,), 0.1, dtype=torch.float32)
                quantized_keys.append(k)
            else:
                tensors[k] = t
        save_file(tensors, str(dst_dir / "model.safetensors"))
        (dst_dir / QUANT_CONFIG_FILE).write_text(json.dumps({
            "schema_version": 1, "quant_method": "hif8", "strategy": "calibrated_per_tensor_static",
            "quantize_attention": quantize_attention, "groups": groups, "quantized_keys": quantized_keys,
        }), encoding="utf-8")
        return dst_dir

    cpu_table = ops.registry.build_table(resolve_platform("cpu"))
    nano_bf16, oss05_bf16 = tmp_path / "nano_bf16", tmp_path / "oss05_bf16"
    nano_bf16.mkdir()
    oss05_bf16.mkdir()
    write_checkpoint(nano_bf16)
    with ops.use_ops(cpu_table):
        nano_shell = WallOSS10Nano(WallOSS10NanoConfig.load(nano_bf16), embedding_rows=300, numerics="reference")
        _write_tiny_ckpt(oss05_bf16, seed=0)
    nano_raw = {}
    for target, source in nano_weight_mapping(nano_shell).items():
        shape = dict(nano_shell.named_parameters())[target].shape
        for name in source.keys:
            nano_raw.setdefault(name, torch.randn(shape) * 0.02)
    save_file(nano_raw, str(nano_bf16 / "model.safetensors"))

    nano_hf8 = _export_tiny_hif8(
        nano_bf16, tmp_path / "nano_hf8",
        groups={"vision": "hifloat8", "prefill": "hif8", "action": "hif8"}, quantize_attention=True,
    )
    oss05_hf8 = _export_tiny_hif8(
        oss05_bf16, tmp_path / "oss05_hf8",
        groups={"vision.blocks": "hif8", "vision.merger": "hif8", "prefill": "hif8", "action": "hif8"},
        quantize_attention=False,
    )
    ext_nano_cfg = tmp_path / "external_nano_quant.json"
    ext_nano_cfg.write_text((nano_hf8 / QUANT_CONFIG_FILE).read_text(encoding="utf-8"), encoding="utf-8")
    ext_oss05_cfg = tmp_path / "external_oss05_quant.json"
    ext_oss05_cfg.write_text((oss05_hf8 / QUANT_CONFIG_FILE).read_text(encoding="utf-8"), encoding="utf-8")

    real_load, real_read_text = qcfg_mod.load_quantization_config, Path.read_text
    load_calls, json_reads = [], []

    monkeypatch.setattr(
        qcfg_mod, "load_quantization_config",
        lambda ckpt_dir, explicit=None: (load_calls.append((ckpt_dir, explicit)), real_load(ckpt_dir, explicit))[1],
    )
    tracked_names = (QUANT_CONFIG_FILE, ext_nano_cfg.name, ext_oss05_cfg.name)
    monkeypatch.setattr(
        Path, "read_text",
        lambda self, *a, **kw: (
            json_reads.append(self.name) if self.name in tracked_names else None,
            real_read_text(self, *a, **kw),
        )[1],
    )

    allow_cpu_q = {"options": {"hif8": {"allow_cpu": True}}}
    for call_kwargs, expected_file in (
        ({"quantization": allow_cpu_q}, QUANT_CONFIG_FILE),
        ({"quantization": allow_cpu_q, "quantization_config": str(ext_oss05_cfg)}, ext_oss05_cfg.name),
    ):
        load_calls.clear()
        json_reads.clear()
        with ops.use_ops(cpu_table):
            m05 = WallOSS05.from_checkpoint(oss05_hf8, device="cpu", processing={"prompt_bucket": 0}, **call_kwargs)
        assert len(load_calls) == 1 and json_reads == [expected_file] and m05.quantization == "hif8"

    for call_kwargs, expected_file in (
        ({"quantization": allow_cpu_q}, QUANT_CONFIG_FILE),
        ({"numerics": "reference", "quantization_config": str(ext_nano_cfg)}, ext_nano_cfg.name),
    ):
        load_calls.clear()
        json_reads.clear()
        with ops.use_ops(cpu_table):
            mn = WallOSS10Nano.from_checkpoint(nano_hf8, device="cpu", **call_kwargs)
        assert len(load_calls) == 1 and json_reads == [expected_file] and mn.quantization == "hif8"

    tuned_seen: list[str | None] = []
    monkeypatch.setattr(
        importlib.import_module("xinfer.config.resolve"), "find_tuned",
        lambda model_name, arch, q: (tuned_seen.append(q), None)[1],
    )
    monkeypatch.setattr(
        WallOSS10Nano, "build_processors",
        classmethod(lambda cls, checkpoint, **opts: (lambda obs: obs, lambda out, req: out, {})),
    )

    load_calls.clear()
    json_reads.clear()
    with Policy(
        "wall-oss-1.0-nano", str(nano_hf8), device="cpu", cudagraphs=False,
        numerics="reference", quantization_config=str(ext_nano_cfg),
    ) as pol:
        assert pol.model.quantization == "hif8"
    assert len(load_calls) == 1 and json_reads == [ext_nano_cfg.name] and tuned_seen == ["hif8"]

    load_calls.clear()
    json_reads.clear()
    tuned_seen.clear()
    serve_module.main([
        "--model", "wall-oss-1.0-nano", "--checkpoint", str(nano_hf8), "--device", "cpu",
        "--model-options", json.dumps({"numerics": "reference", "quantization_config": str(ext_nano_cfg)}),
        "--resolved-config", str(tmp_path / "serve_resolved.json"), "--dry-run",
    ])
    assert len(load_calls) == 1 and json_reads == [ext_nano_cfg.name] and tuned_seen == ["hif8"]

    load_calls.clear()
    json_reads.clear()
    with ops.use_ops(cpu_table):
        m_bf16 = WallOSS05.from_checkpoint(oss05_bf16, device="cpu", processing={"prompt_bucket": 0})
        assert m_bf16.quantization == "bf16"
        assert WallOSS10Nano.from_checkpoint(nano_bf16, device="cpu").quantization == "bf16"
    assert len(load_calls) == 2 and json_reads == []


def test_resolve_quant_config_effective_quantization_and_conflict_matrix(tmp_path):
    """Unified resolve_quant_config handles presets, aliases, custom configs, and conflict errors consistently."""
    from xinfer.entrypoints.serve import _model_info
    from xinfer.models.wall_oss_0_5.optimized import QUANT_PRESETS as OSS05_PRESETS, resolve_model_quant_config
    from xinfer.models.wall_oss_1_0_nano.model import WallOSS10Nano
    from xinfer.models.wallx.qwen35 import QUANT_GROUPS_ALL, QUANT_PRESETS

    r_none = resolve_quant_config(tmp_path, None, QUANT_PRESETS)
    assert isinstance(r_none, ResolvedQuantConfig) and r_none.quantization == "bf16" and r_none.prequant_cfg is None
    assert resolve_quant_config(tmp_path, {}, QUANT_PRESETS).quantization == "bf16"

    r_alias = resolve_quant_config(tmp_path, "hifloat8", QUANT_PRESETS)
    assert r_alias.quantization == "hif8" and r_alias.config == QUANT_PRESETS["hif8"]
    assert resolve_quant_config(
        tmp_path, QuantConfig(groups={"vision": "mxfp8", "prefill": "mxfp8"}), QUANT_PRESETS
    ).quantization == "mxfp8"
    assert resolve_quant_config(
        tmp_path,
        {"groups": {"vision.blocks": "mxfp8", "vision.merger": "mxfp8", "prefill": "mxfp8", "action": "bf16"}},
        OSS05_PRESETS,
    ).quantization == "mxfp8"

    for bf16_with_opts in (
        QuantConfig(groups={}, options={"mxfp8": {}}),
        QuantConfig(groups={"vision": "bf16"}, options={"mxfp8": {}}),
    ):
        assert isinstance(resolve_quant_config(tmp_path, bf16_with_opts, QUANT_PRESETS).quantization, QuantConfig)

    r_custom = resolve_quant_config(tmp_path, {"groups": {"prefill": "mxfp8"}}, QUANT_PRESETS)
    assert isinstance(r_custom.quantization, QuantConfig)
    assert _model_info(
        SimpleNamespace(model="wall-oss-1.0-nano"), SimpleNamespace(numerics="optimized"),
        resolve_platform("cpu"), r_custom.quantization,
    )["quantization"] == "custom"

    for bad_type in (123, ["hif8"], 3.14):
        with pytest.raises(TypeError, match="quantization must be"):
            resolve_quant_config(tmp_path, bad_type, QUANT_PRESETS)
    with pytest.raises(ValueError, match="unknown quantization preset"):
        resolve_quant_config(tmp_path, "int2_unknown", QUANT_PRESETS)

    r_empty_hf8 = resolve_model_quant_config(
        None, device="npu:0", quantization_config={"schema_version": 1, "quant_method": "hif8", "groups": {}},
    )
    assert r_empty_hf8.quantization == "hif8" and r_empty_hf8.config.groups == {}

    preq_dir = tmp_path / "preq"
    preq_dir.mkdir()
    (preq_dir / QUANT_CONFIG_FILE).write_text(
        json.dumps({"schema_version": 1, "quant_method": "hif8", "groups": ["vision", "prefill"]}), encoding="utf-8"
    )
    for conflicting in ("bf16", "mxfp8", "nvfp4", {"default": "mxfp8"}, {"groups": {"vision": "bf16"}},
                        {"groups": {"action": "mxfp8"}}):
        with pytest.raises(ValueError, match="incompatible"):
            resolve_quant_config(preq_dir, conflicting, QUANT_PRESETS, default_groups=QUANT_GROUPS_ALL)

    with pytest.raises(ValueError, match="unsupported wall_oss_1_0_nano execution options"):
        WallOSS10Nano.from_checkpoint(
            tmp_path, device="rpu:0", quantization="fp16", quantization_config=None, allow_candidate=True
        )
    with pytest.raises(ValueError, match="WALL-OSS-1.0-Nano accepts only FP16"):
        WallOSS10Nano.from_checkpoint(tmp_path, device="rpu:0", quantization="int8", allow_candidate=True)


def test_legacy_hifp8_is_rejected(tmp_path):
    """Only 'hif8' (canonical) and 'hifloat8' (alias) are accepted; 'hifp8' is rejected everywhere."""
    from xinfer.models.wall_oss_0_5.optimized import QUANT_PRESETS as OSS05_PRESETS
    from xinfer.models.wallx.qwen35 import QUANT_PRESETS as NANO_PRESETS

    for presets in (OSS05_PRESETS, NANO_PRESETS):
        assert resolve_quant_config(tmp_path, "hif8", presets).quantization == "hif8"
        assert resolve_quant_config(tmp_path, "hifloat8", presets).quantization == "hif8"
        with pytest.raises(ValueError, match="unknown quantization preset 'hifp8'"):
            resolve_quant_config(tmp_path, "hifp8", presets)
        with pytest.raises(ValueError, match="unsupported checkpoint quantization_config"):
            resolve_quant_config(
                tmp_path,
                None,
                presets,
                quantization_config={"schema_version": 1, "quant_method": "hifp8", "groups": {}},
            )

    with pytest.raises(KeyError, match="unknown quantization method 'hifp8'"):
        make_method("hifp8")

