"""Ascend bf16/mxfp8 BUILTIN_MODULES registration and WALL-OSS-0.5 prequantized targets."""

from __future__ import annotations

import importlib
import inspect
import json
import sys
from pathlib import Path

import pytest

from xinfer import ops
from xinfer.models.wall_oss_0_5.model import WallOSS05
from xinfer.platforms import resolve_platform

_MODELS_DIR = str(Path(__file__).resolve().parents[1] / "models")
if _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)

from hif8_checkpoint import write_prequantized_hif8_checkpoint  # noqa: E402
from test_wall_oss_0_5_tiny import _write_tiny_ckpt  # noqa: E402

BF16_MODULES = tuple(
    f"xinfer.ops.backends.ascend.bf16.{name}" for name in ("_torch_attn", "norm", "gemm", "attn", "rope", "flow")
)
MXFP8_OPS = (
    "mxfp8_quantize",
    "mxfp8_gemm_epilogue",
    "mxfp8_gemm_glu_quantize",
    "mxfp8_silu_mul_quantize",
    "mxfp8_qkv_rope_epilogue",
    "mxfp8_qkv_rope_split",
    "mxfp8_qkv_rope_kvcache",
    "mxfp8_rmsnorm_quantize",
    "mxfp8_layer_norm_quantize",
    "mxfp8_zero_centered_rms_norm_quantize",
    "mxfp8_add_zero_centered_rms_norm_quantize",
)
BF16_OPS = ("rms_norm", "add_rms_norm", "gemm_epilogue", "rope_full", "causal_attention", "flow_velocity_euler")


def test_ascend_bf16_and_mxfp8_registration_uses_builtin_modules():
    reg_mod = importlib.import_module("xinfer.ops.registry")
    bf16_pkg = importlib.import_module("xinfer.ops.backends.ascend.bf16")
    mxfp8_pkg = importlib.import_module("xinfer.ops.backends.ascend.mxfp8")
    mxfp8_ops_mod = importlib.import_module("xinfer.ops.backends.ascend.mxfp8.ops")

    assert not hasattr(bf16_pkg, "register")
    assert not hasattr(mxfp8_pkg, "register")
    assert "importlib" not in vars(mxfp8_pkg)
    assert "importlib" not in inspect.getsource(mxfp8_pkg)

    for module_name in (*BF16_MODULES, "xinfer.ops.backends.ascend.mxfp8"):
        assert module_name in reg_mod.BUILTIN_MODULES

    ops.registry.load_plugins()
    table = ops.registry.build_table(resolve_platform("cpu"))
    for name in (*MXFP8_OPS, *BF16_OPS):
        assert callable(getattr(table, name))
    for name in MXFP8_OPS:
        assert callable(getattr(mxfp8_pkg, name))
        if mxfp8_ops_mod.HAS_MXFP8:
            assert any(impl.backend == "ascend" for impl in ops.registry.implementations(name))


@pytest.fixture(scope="module")
def prequantized_05_dir(tmp_path_factory):
    base = tmp_path_factory.mktemp("oss05-targets")
    src = base / "bf16"
    src.mkdir()
    with ops.use_ops(ops.registry.build_table(resolve_platform("cpu"))):
        _write_tiny_ckpt(src, seed=0)
    return src, write_prequantized_hif8_checkpoint(
        src,
        base / "hif8",
        groups={"vision.blocks": "hif8", "vision.merger": "hif8", "prefill": "hif8", "action": "hif8"},
        quantize_attention=False,
        exclude_substrings=("model.embed_tokens.weight", "visual.patch_embed.proj.weight", "action_preprocessor."),
    )


def test_wall05_prequantized_targets_and_reference_rejection(prequantized_05_dir, monkeypatch):
    import xinfer.loader.hif8 as loader_hf8

    src, hf8_dir = prequantized_05_dir
    seen = []
    real_prep = loader_hf8.prepare_prequantized_targets

    def spy_prep(module, mapping, checkpoint, quant_cfg, *, quantized_targets=None):
        seen.append(set(quantized_targets or ()))
        return real_prep(module, mapping, checkpoint, quant_cfg, quantized_targets=quantized_targets)

    monkeypatch.setattr(loader_hf8, "prepare_prequantized_targets", spy_prep)
    table = ops.registry.build_table(resolve_platform("cpu"))
    opts = {"options": {"hif8": {"allow_cpu": True}}}

    with ops.use_ops(table), pytest.raises(ValueError, match=r"requires numerics='optimized'"):
        WallOSS05.from_checkpoint(hf8_dir, device="cpu", numerics="reference",
                                  processing={"prompt_bucket": 0}, quantization=opts)
    assert seen == []

    with ops.use_ops(table):
        model = WallOSS05.from_checkpoint(hf8_dir, device="cpu", numerics="optimized",
                                          processing={"prompt_bucket": 0}, quantization=opts)
    expected = model.vision.hif8_targets() | model.prefill_stack.hif8_targets() | model.action.hif8_targets()
    assert model.quantization == "hif8" and model.load_report.unused_keys == ()
    assert seen == [expected] and len(expected) == 26
    assert (model.vision._blocks_quant.method.name, model.vision._merger_quant.method.name) == ("hif8", "hif8")
    assert (model.prefill_stack._quant.method.name, model.action._quant.method.name) == ("hif8", "hif8")
    assert json.loads((hf8_dir / "quantization_config.json").read_text())["quant_method"] == "hif8"
    assert (src / "model.safetensors").exists()
