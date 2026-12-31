"""Quantization methods for linear layers (docs/design.md §12).

A ``QuantConfig`` maps module groups (dot-separated names the model assigns
to its linear layers, e.g. ``"vision.blocks"`` or ``"prefill"``) to methods.
Layers pick their method while they are constructed under ``use_quant``;
after the checkpoint is loaded, ``process_weights(model)`` converts each
layer's weights once (before they are shared or captured).
"""

from xinfer.models.layers.quantization.base import (
    METHODS,
    GatedLayout,
    QKVLayout,
    QuantConfig,
    QuantMethod,
    Unquantized,
    active_quant,
    make_method,
    process_weights,
    quant_config,
    use_quant,
)
from xinfer.models.layers.quantization.config import (
    QUANT_CONFIG_FILE,
    ResolvedQuantConfig,
    canonical_method_name,
    load_quantization_config,
    normalize_quant_config,
    resolve_quant_config,
    validate_method_options,
    validate_quant_platform,
)
from xinfer.models.layers.quantization.stage import QUANT_METHODS, StageQuant, stage_quant_for

__all__ = [
    "METHODS",
    "QUANT_CONFIG_FILE",
    "QUANT_METHODS",
    "GatedLayout",
    "QKVLayout",
    "QuantConfig",
    "QuantMethod",
    "ResolvedQuantConfig",
    "StageQuant",
    "Unquantized",
    "active_quant",
    "canonical_method_name",
    "load_quantization_config",
    "make_method",
    "normalize_quant_config",
    "process_weights",
    "quant_config",
    "resolve_quant_config",
    "stage_quant_for",
    "use_quant",
    "validate_method_options",
    "validate_quant_platform",
]
