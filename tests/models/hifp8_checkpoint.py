"""Synthetic prequantized static HiFP8 checkpoint writer shared by CPU and Ascend model tests.

Writes per-tensor HiFP8 ``weight_q``/``weight_scale`` and a fixed placeholder ``act_scale`` (default ``0.1``)
for fast structural/config tests without running calibration. Model-specific quantization exclusions are
passed explicitly by each caller. For calibrated scales from real activation statistics (including shared
scales for runtime-fused projections), use ``tools/quantize_hifp8.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from xinfer.loader import SafetensorsCheckpoint
from xinfer.models.layers.quantization.config import QUANT_CONFIG_FILE
from xinfer.ops.reference import hifloat8 as ref_hf8


def write_prequantized_hifp8_checkpoint(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    groups: dict[str, str],
    quantize_attention: bool,
    exclude_substrings: tuple[str, ...] = (),
    act_scale: float = 0.1,
    include_quantized_keys: bool = True,
) -> Path:
    """Write a prequantized schema-v1 HiFP8 checkpoint derived from the BF16/FP32 checkpoint in ``src_dir``.

    Args:
        src_dir: Source checkpoint directory; every non-``model.safetensors`` regular file is copied to ``dst_dir``.
        dst_dir: Destination directory (created if missing).
        groups: ``quantization_config.json`` ``groups`` mapping.
        quantize_attention: ``quantize_attention`` flag written to ``quantization_config.json``.
        exclude_substrings: Key substrings excluded from quantization (kept as original ``.weight`` tensors),
            in addition to non-``.weight`` keys and tensors that are not 2D. Model-specific exclusions belong
            at the call site, not inside this shared writer.
        act_scale: Fixed placeholder per-tensor activation scale written to each quantized tensor.
        include_quantized_keys: Whether to record ``quantized_keys`` in ``quantization_config.json``.

    Returns:
        ``dst_dir`` as a ``Path``.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for p in src_dir.iterdir():
        if p.is_file() and p.name != "model.safetensors":
            (dst_dir / p.name).write_bytes(p.read_bytes())

    raw = SafetensorsCheckpoint(src_dir)
    tensors: dict[str, torch.Tensor] = {}
    quantized_keys: list[str] = []
    for k in raw.keys():
        t = raw.get(k)
        skip = (
            t.ndim != 2
            or not k.endswith(".weight")
            or any(s in k for s in exclude_substrings)
        )
        if skip:
            tensors[k] = t
            continue
        q, s = ref_hf8.quantize_weight(t.to(torch.bfloat16), mode="mse")
        tensors[f"{k}.weight_q"] = q
        tensors[f"{k}.weight_scale"] = s
        tensors[f"{k}.act_scale"] = torch.tensor([act_scale], dtype=torch.float32)
        quantized_keys.append(k)

    save_file(tensors, str(dst_dir / "model.safetensors"))
    qcfg: dict = {
        "schema_version": 1,
        "quant_method": "hifp8",
        "strategy": "calibrated_per_tensor_static",
        "quantize_attention": bool(quantize_attention),
        "groups": dict(groups),
    }
    if include_quantized_keys:
        qcfg["quantized_keys"] = quantized_keys
    (dst_dir / QUANT_CONFIG_FILE).write_text(json.dumps(qcfg), encoding="utf-8")
    return dst_dir
