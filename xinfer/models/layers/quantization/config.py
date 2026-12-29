"""Common checkpoint quantization configuration loading, dispatch, and platform validation.

Concrete quantization methods live in their own modules (``mxfp8.py``, ``nvfp4.py``,
``hifp8.py``, ...) registered in ``base._MODULES`` and are imported strictly on demand when a
checkpoint or user configuration selects them.
"""

from __future__ import annotations

import importlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from xinfer.models.layers.quantization.base import METHODS, _MODULES, QuantConfig, QuantMethod, quant_config

QUANT_CONFIG_FILE = "quantization_config.json"


def _load_method_module(method: str):
    """Import and return the concrete quantization module for ``method``, or None if unknown."""
    mod_name = _MODULES.get(method)
    if mod_name is None:
        return None
    return importlib.import_module(f"xinfer.models.layers.quantization.{mod_name}")


def _resolve_method_class(method: str) -> type[QuantMethod] | None:
    """Return the ``QuantMethod`` subclass registered for ``method``, loading its module on demand."""
    if method not in METHODS and method in _MODULES:
        _load_method_module(method)
    return METHODS.get(method)


def canonical_method_name(method: str) -> str:
    """Return the canonical ``QuantMethod.name`` for ``method``, resolving aliases on demand."""
    method_cls = _resolve_method_class(method)
    return method_cls.name if method_cls is not None else method


def _normalize_loaded_mapping(raw: Any) -> dict[str, Any]:
    """Validate a loaded ``quantization_config`` mapping and delegate to the method's normalizer."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"quantization_config must be a mapping or JSON object, got {type(raw).__name__}")
    cfg = dict(raw)
    method = cfg.get("quant_method")
    if isinstance(method, str):
        mod = _load_method_module(method)
        normalize = getattr(mod, "normalize_loaded_config", None) if mod is not None else None
        if callable(normalize):
            cfg = normalize(cfg)
        elif method in METHODS:
            cfg["quant_method"] = METHODS[method].name
    return cfg


def load_quantization_config(
    checkpoint_dir: str | Path | None,
    explicit: Any = None,
) -> dict[str, Any] | None:
    """Load ``quantization_config.json`` from ``checkpoint_dir`` (or an explicit path or mapping).

    Returns ``None`` when ``explicit`` is ``None`` and ``checkpoint_dir`` contains no
    ``quantization_config.json``, without importing any concrete quantization method module.
    """
    if explicit is not None:
        if isinstance(explicit, Mapping):
            raw = dict(explicit)
        elif isinstance(explicit, (str, os.PathLike)):
            explicit_str = os.fspath(explicit)
            explicit_path = Path(explicit_str)
            if not explicit_str or not explicit_path.is_file():
                raise FileNotFoundError(f"quantization_config file not found: {explicit!r}")
            raw = json.loads(explicit_path.read_text(encoding="utf-8"))
        else:
            raise TypeError(f"quantization_config must be a path or mapping, got {type(explicit).__name__}")
    else:
        if checkpoint_dir is None:
            return None
        cfg_path = Path(checkpoint_dir) / QUANT_CONFIG_FILE
        if not cfg_path.is_file():
            return None
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return _normalize_loaded_mapping(raw)


def normalize_quant_config(quant: QuantConfig) -> QuantConfig:
    """Normalize method/option aliases in ``quant`` by delegating only to referenced method modules."""
    referenced = (quant.default, *quant.groups.values(), *quant.options.keys())
    seen_modules: set[str] = set()
    for name in referenced:
        mod_name = _MODULES.get(name)
        if mod_name is None or mod_name in seen_modules:
            continue
        seen_modules.add(mod_name)
        mod = importlib.import_module(f"xinfer.models.layers.quantization.{mod_name}")
        normalize = getattr(mod, "normalize_quant_config", None)
        if callable(normalize):
            quant = normalize(quant)
    return quant


def validate_method_options(method: str, options: Any) -> dict[str, Any]:
    """Validate ``options`` using ``method``'s ``QuantMethod.validate_options`` contract."""
    method_cls = _resolve_method_class(method)
    if method_cls is None:
        raise ValueError(f"unknown quantization method {method!r}")
    return method_cls.validate_options(options)


def _inline_quantization_config(quantization: Any) -> Any:
    """Extract a unique inline ``options[<method>]["quantization_config"]`` override if present."""
    opts = None
    if isinstance(quantization, QuantConfig):
        opts = quantization.options
    elif isinstance(quantization, Mapping):
        raw_opts = quantization.get("options")
        if isinstance(raw_opts, Mapping):
            opts = raw_opts
    if not isinstance(opts, Mapping):
        return None
    found: Any = None
    has_found = False
    for method_opts in opts.values():
        if isinstance(method_opts, Mapping) and method_opts.get("quantization_config") is not None:
            candidate = method_opts["quantization_config"]
            if has_found and candidate != found:
                raise ValueError(
                    "conflicting quantization_config specified across quantization options"
                )
            found = candidate
            has_found = True
    return found


def _extract_raw_options(quant_or_method: Any) -> Mapping[str, Any]:
    if isinstance(quant_or_method, QuantConfig):
        return quant_or_method.options
    if isinstance(quant_or_method, Mapping):
        raw_opts = quant_or_method.get("options")
        if isinstance(raw_opts, Mapping):
            return raw_opts
    return {}


def validate_quant_platform(
    quant_or_method: Any,
    platform_or_device: Any,
    *,
    prequant_cfg: Mapping[str, Any] | None = None,
    numerics: str = "optimized",
) -> None:
    """Verify that every quantization method requested by ``quant_or_method`` / ``prequant_cfg``
    is supported on ``platform_or_device``.

    Only modules for methods actually referenced are imported, so unreferenced methods remain
    unloaded. Unknown model-specific preset strings (such as ``"fp16"`` or ``"auto"``) are left
    to the model's own preset resolver.
    """
    methods: list[str] = []
    if prequant_cfg is not None and isinstance(prequant_cfg.get("quant_method"), str):
        methods.append(prequant_cfg["quant_method"])
    if isinstance(quant_or_method, str):
        methods.append(quant_or_method)
    elif isinstance(quant_or_method, QuantConfig):
        methods.append(quant_or_method.default)
        methods.extend(quant_or_method.groups.values())
    elif isinstance(quant_or_method, Mapping):
        default = quant_or_method.get("default")
        if isinstance(default, str):
            methods.append(default)
        groups = quant_or_method.get("groups")
        if isinstance(groups, Mapping):
            methods.extend(v for v in groups.values() if isinstance(v, str))

    raw_opts = _extract_raw_options(quant_or_method)
    if raw_opts:
        methods.extend(k for k in raw_opts if isinstance(k, str))
        if prequant_cfg is None:
            inline_cfg = _inline_quantization_config(quant_or_method)
            if inline_cfg is not None:
                loaded_inline = load_quantization_config(None, inline_cfg)
                if loaded_inline is not None and isinstance(loaded_inline.get("quant_method"), str):
                    methods.append(loaded_inline["quant_method"])

    checked: set[type[QuantMethod]] = set()
    for name in methods:
        if name == "bf16":
            continue
        method_cls = _resolve_method_class(name)
        if method_cls is None or method_cls in checked:
            continue
        checked.add(method_cls)
        merged_opts: dict[str, Any] = {}
        for key in dict.fromkeys((*method_cls.aliases, name, method_cls.name)):
            if key not in raw_opts or raw_opts[key] is None:
                continue
            candidate = raw_opts[key]
            if not isinstance(candidate, Mapping):
                raise ValueError(f"unsupported {method_cls.name} quantization options {candidate!r}")
            merged_opts.update(candidate)
        method_cls.check_platform(platform_or_device, options=merged_opts, numerics=numerics)


@dataclass(frozen=True)
class ResolvedQuantConfig:
    """Resolved quantization configuration and metadata for one ``from_checkpoint`` load.

    Attributes:
        config: Normalized, conflict-checked ``QuantConfig`` for model construction.
        quantization: Effective quantization exposed on ``model.quantization``:
            canonical preset or method name ``str`` (e.g. ``"bf16"``, ``"mxfp8"``,
            ``"nvfp4"``, ``"hifp8"``), or ``config`` for custom partial-group configs.
        prequant_cfg: Loaded checkpoint ``quantization_config`` mapping when the
            checkpoint is pre-quantized, else ``None``.
    """

    config: QuantConfig
    quantization: str | QuantConfig
    prequant_cfg: dict[str, Any] | None = None


def _minimal_groups(quant: QuantConfig) -> dict[str, str]:
    """Return ``quant.groups`` without redundant entries matching their inherited parent/default."""
    out: dict[str, str] = {}
    for group, method in quant.groups.items():
        parent = group.rpartition(".")[0] or None
        if quant.method_for(parent) != method:
            out[group] = method
    return out


def _effective_quantization(
    quant: QuantConfig,
    quantization: Any,
    presets: Mapping[str, QuantConfig],
    prequant_cfg: Mapping[str, Any] | None,
) -> str | QuantConfig:
    """Determine the canonical ``model.quantization`` value for a resolved ``QuantConfig``."""
    if isinstance(quantization, str):
        return quantization if quantization in presets else canonical_method_name(quantization)
    if prequant_cfg is not None and isinstance(prequant_cfg.get("quant_method"), str):
        return prequant_cfg["quant_method"]
    minimal_groups = _minimal_groups(quant)
    if quant.default == "bf16" and not minimal_groups:
        return "bf16" if not quant.options else quant
    for preset_name, preset_cfg in presets.items():
        preset_minimal = _minimal_groups(preset_cfg)
        if preset_cfg.default == "bf16" and not preset_minimal and not preset_cfg.options:
            continue
        if quant.default == preset_cfg.default and minimal_groups == preset_minimal:
            return preset_name
    return quant


def resolve_quant_config(
    path: str | Path | None,
    quantization: Any,
    presets: Mapping[str, QuantConfig],
    *,
    default_groups: tuple[str, ...] = (),
    quantization_config: Any = None,
    prequant_cfg: Mapping[str, Any] | None = None,
) -> ResolvedQuantConfig:
    """Unified model-layer quantization configuration resolver.

    1. Reads checkpoint quantization metadata at most once (explicit ``quantization_config``,
       inline ``options[<method>]["quantization_config"]``, or ``path / quantization_config.json``).
    2. Resolves ``QuantConfig`` against ``presets`` (or the method's pre-quantized resolver)
       and checks for conflicts between checkpoint metadata and user ``quantization``.
    3. Computes the canonical effective quantization value for ``model.quantization``.

    When no pre-quantized metadata is present, resolves ``quantization`` without importing
    unreferenced quantization method modules.
    """
    user_quantization = quantization
    inline_explicit = _inline_quantization_config(quantization)
    if quantization_config is not None and inline_explicit is not None and quantization_config != inline_explicit:
        raise ValueError(
            "conflicting quantization_config specified both at top level and in quantization options"
        )
    if prequant_cfg is not None and quantization_config is None and inline_explicit is None:
        loaded_cfg: dict[str, Any] | None = _normalize_loaded_mapping(prequant_cfg)
    else:
        explicit = quantization_config if quantization_config is not None else inline_explicit
        loaded_cfg = load_quantization_config(path, explicit)

    if loaded_cfg is None:
        quant = normalize_quant_config(quant_config(quantization, presets))
        preset_inline = _inline_quantization_config(quant) if quantization_config is None else None
        if preset_inline is None:
            effective = _effective_quantization(quant, user_quantization, presets, None)
            return ResolvedQuantConfig(config=quant, quantization=effective, prequant_cfg=None)
        loaded_cfg = load_quantization_config(path, preset_inline)
        quantization = quant

    method = loaded_cfg.get("quant_method")
    mod = _load_method_module(method) if isinstance(method, str) else None
    resolver = getattr(mod, "resolve_prequantized_config", None) if mod is not None else None
    if not callable(resolver):
        raise ValueError(f"unsupported checkpoint quantization_config {loaded_cfg!r}")
    quant = resolver(path, loaded_cfg, quantization, presets, default_groups)
    effective = _effective_quantization(quant, user_quantization, presets, loaded_cfg)
    return ResolvedQuantConfig(config=quant, quantization=effective, prequant_cfg=loaded_cfg)


def resolve_checkpoint_quant_config(
    path: str | Path | None,
    quantization: Any,
    presets: Mapping[str, QuantConfig],
    *,
    default_groups: tuple[str, ...] = (),
    quantization_config: Any = None,
    prequant_cfg: Mapping[str, Any] | None = None,
) -> tuple[QuantConfig, dict[str, Any] | None]:
    """Resolve ``quantization`` and optional pre-quantized checkpoint metadata into ``(QuantConfig, prequant_cfg)``."""
    resolved = resolve_quant_config(
        path,
        quantization,
        presets,
        default_groups=default_groups,
        quantization_config=quantization_config,
        prequant_cfg=prequant_cfg,
    )
    return resolved.config, resolved.prequant_cfg


__all__ = [
    "QUANT_CONFIG_FILE",
    "ResolvedQuantConfig",
    "canonical_method_name",
    "load_quantization_config",
    "normalize_quant_config",
    "resolve_checkpoint_quant_config",
    "resolve_quant_config",
    "validate_method_options",
    "validate_quant_platform",
]
