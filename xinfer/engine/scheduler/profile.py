"""Pure measured JSON execution profiles for (model, architecture, quantization).

Execution profiles store strictly measured hardware/model/precision characterization data
(per-stage batch timing quantiles and pairwise interference matrix) in JSON format under
``xinfer/profiles/scheduler/<model>/<arch>-<quantization>.json``.

They intentionally contain zero policy hyperparameters, zero ablation switches, and zero
platform mechanism overrides, keeping measurement data cleanly separated from scheduling
algorithms and runtime mechanisms.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

PROFILE_SCHEMA_VERSION = 2
PROFILE_ROOT = Path(__file__).resolve().parents[2] / "profiles" / "scheduler"

_ALLOWED_TOP_KEYS = frozenset({"schema_version", "target", "measured", "stages", "interference_matrix"})
_REQUIRED_TOP_KEYS = ("schema_version", "target", "measured", "stages", "interference_matrix")
_ALLOWED_TARGET_KEYS = frozenset({
    "model", "arch", "device_type", "quantization", "device_name", "compute_units", "hw_stream_priorities",
})
_ALLOWED_MEASURED_KEYS = frozenset({"method", "commit", "date", "timestamp_utc", "iters", "evidence"})
_ALLOWED_TIMING_KEYS = frozenset({"p50", "p95", "p99", "mean", "cv"})
_ALLOWED_INTERFERENCE_KEYS = frozenset({"p50", "p95", "p99", "alpha"})
_QUANT_ALIASES = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
    "mxfp8": "mxfp8",
    "nvfp4": "nvfp4",
    "nvfp4_mse": "nvfp4",
    "hifp8": "hifp8",
    "hifloat8": "hifp8",
    "hif8": "hifp8",
}


def _pos_finite(name: str, value: float, *, allow_zero: bool = False) -> float:
    val = float(value)
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        raise ValueError(f"{name} must be finite and {'>= 0' if allow_zero else '> 0'}, got {value!r}")
    return val


def canonical_model_slug(model_name: str) -> str:
    """Normalize a model identifier into a directory-safe lowercase hyphenated slug."""
    raw = str(model_name or "unknown").strip()
    if ":" in raw:
        raw = raw.rsplit(":", 1)[-1]
    return raw.casefold().replace("_", "-")


def normalize_quant_label(quantization: Any) -> str:
    """Normalize a quantization string, ``QuantConfig``, or group mapping into a canonical family label."""
    if quantization is None:
        return "bf16"
    # Support QuantConfig-like objects without importing xinfer.models.layers (layering boundary).
    if not isinstance(quantization, (str, Mapping)) and hasattr(quantization, "groups"):
        groups = getattr(quantization, "groups", None) or {}
        default = getattr(quantization, "default", "bf16")
        if groups:
            return normalize_quant_label(groups)
        quantization = default
    if isinstance(quantization, Mapping):
        if "groups" in quantization and isinstance(quantization["groups"], Mapping):
            quantization = quantization["groups"]
        vals = {
            _QUANT_ALIASES.get(str(v).strip().lower(), str(v).strip().lower())
            for v in quantization.values()
            if v is not None and str(v).strip().lower() not in ("", "bf16", "bfloat16")
        }
        if not vals:
            return "bf16"
        return next(iter(vals)) if len(vals) == 1 else "-".join(sorted(vals))
    raw = str(quantization).strip().lower()
    if not raw:
        return "bf16"
    if raw in _QUANT_ALIASES:
        return _QUANT_ALIASES[raw]
    if raw.startswith("nvfp4"):
        return "nvfp4"
    if raw.startswith("mxfp8"):
        return "mxfp8"
    if raw.startswith(("hifp8", "hifloat8", "hif8")):
        return "hifp8"
    return raw


@dataclass(frozen=True, slots=True)
class TargetMetadata:
    """Hardware, model, and precision identity of a measured execution profile."""

    model: str = "unknown"
    arch: str = "unknown"
    device_type: str = "unknown"
    quantization: str = "bf16"
    device_name: str = ""
    compute_units: int = 0
    hw_stream_priorities: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", str(self.model))
        object.__setattr__(self, "arch", str(self.arch))
        object.__setattr__(self, "device_type", str(self.device_type))
        object.__setattr__(self, "quantization", normalize_quant_label(self.quantization))
        object.__setattr__(self, "device_name", str(self.device_name))
        object.__setattr__(self, "compute_units", max(0, int(self.compute_units)))
        object.__setattr__(self, "hw_stream_priorities", bool(self.hw_stream_priorities))


@dataclass(frozen=True, slots=True)
class MeasuredProvenance:
    """Reproducibility provenance for a measured execution profile."""

    method: str = "benchmarks/rt_calibrate.py"
    commit: str = "unknown"
    date: str = ""
    timestamp_utc: str = ""
    iters: int = 0
    evidence: str = ""


@dataclass(frozen=True, slots=True)
class StageTimingStats:
    """Isolated latency quantiles (milliseconds) for one stage at one batch size."""

    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    cv: float = 0.0

    def __post_init__(self) -> None:
        p50 = _pos_finite("p50_ms", self.p50_ms)
        p95 = _pos_finite("p95_ms", self.p95_ms)
        p99 = _pos_finite("p99_ms", self.p99_ms)
        _pos_finite("mean_ms", self.mean_ms)
        _pos_finite("cv", self.cv, allow_zero=True)
        if p95 + 1e-3 < p50 or p99 + 1e-3 < p95 or p99 + 1e-3 < p50:
            raise ValueError(f"invalid quantile ordering: p50={p50}, p95={p95}, p99={p99}")


@dataclass(frozen=True, slots=True)
class InterferenceEntry:
    """Measured foreground stage duration and slowdown factor ``alpha`` under a concurrent partner."""

    p50_ms: float
    p95_ms: float
    p99_ms: float
    alpha: float

    def __post_init__(self) -> None:
        p50 = _pos_finite("interference.p50_ms", self.p50_ms)
        p95 = _pos_finite("interference.p95_ms", self.p95_ms)
        p99 = _pos_finite("interference.p99_ms", self.p99_ms)
        _pos_finite("interference.alpha", self.alpha)
        if p95 + 1e-3 < p50 or p99 + 1e-3 < p95 or p99 + 1e-3 < p50:
            raise ValueError(f"invalid interference quantile ordering: p50={p50}, p95={p95}, p99={p99}")


@dataclass(frozen=True)
class ExecutionProfile:
    """Pure measured hardware execution profile for one ``(model, arch, quantization)`` tuple."""

    target: TargetMetadata = field(default_factory=TargetMetadata)
    measured: MeasuredProvenance = field(default_factory=MeasuredProvenance)
    stages: dict[str, dict[int, StageTimingStats]] = field(default_factory=dict)
    interference_matrix: dict[tuple[str, str], InterferenceEntry] = field(default_factory=dict)
    schema_version: int = PROFILE_SCHEMA_VERSION
    source_path: str | None = None

    @property
    def name(self) -> str:
        return f"{canonical_model_slug(self.target.model)}/{self.target.arch}-{self.target.quantization}"

    @property
    def source(self) -> str:
        commit = self.measured.commit or "?"
        return f"profile:{self.name}@{commit}"

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, source: str = "<dict>") -> ExecutionProfile:
        if not isinstance(raw, Mapping):
            raise ValueError(f"{source}: execution profile must be a JSON object")
        missing = [k for k in _REQUIRED_TOP_KEYS if k not in raw]
        if missing:
            raise ValueError(f"{source}: execution profile missing required key(s) {missing}")
        extra = sorted(set(raw) - _ALLOWED_TOP_KEYS)
        if extra:
            raise ValueError(
                f"{source}: execution profile has unsupported key(s) {extra}; "
                "profiles must contain pure measured data only (no policy or mechanism settings)"
            )
        if type(raw["schema_version"]) is not int or raw["schema_version"] != PROFILE_SCHEMA_VERSION:
            raise ValueError(
                f"{source}: expected schema_version={PROFILE_SCHEMA_VERSION}, got {raw['schema_version']!r}"
            )
        target_raw, meas_raw = raw["target"], raw["measured"]
        stages_raw, interf_raw = raw["stages"], raw["interference_matrix"]
        if not all(isinstance(x, Mapping) for x in (target_raw, meas_raw, stages_raw, interf_raw)):
            raise ValueError(f"{source}: target, measured, stages, and interference_matrix must be JSON objects")
        extra_target = sorted(set(target_raw) - _ALLOWED_TARGET_KEYS)
        if extra_target:
            raise ValueError(f"{source}: target has unsupported key(s) {extra_target}")
        extra_meas = sorted(set(meas_raw) - _ALLOWED_MEASURED_KEYS)
        if extra_meas:
            raise ValueError(f"{source}: measured has unsupported key(s) {extra_meas}")

        target = TargetMetadata(
            model=str(target_raw.get("model", "unknown")),
            arch=str(target_raw.get("arch", "unknown")),
            device_type=str(target_raw.get("device_type", "unknown")),
            quantization=str(target_raw.get("quantization", "bf16")),
            device_name=str(target_raw.get("device_name", "")),
            compute_units=int(target_raw.get("compute_units", 0)),
            hw_stream_priorities=bool(target_raw.get("hw_stream_priorities", False)),
        )
        measured = MeasuredProvenance(
            method=str(meas_raw.get("method", "benchmarks/rt_calibrate.py")),
            commit=str(meas_raw.get("commit", "unknown")),
            date=str(meas_raw.get("date", "")),
            timestamp_utc=str(meas_raw.get("timestamp_utc", "")),
            iters=int(meas_raw.get("iters", 0)),
            evidence=str(meas_raw.get("evidence", "")),
        )
        stages: dict[str, dict[int, StageTimingStats]] = {}
        for stage_name, stage_obj in stages_raw.items():
            if not isinstance(stage_obj, Mapping):
                raise ValueError(f"{source}: stage {stage_name!r} entry must be an object")
            extra_stage = sorted(set(stage_obj) - {"timings_ms"})
            if extra_stage:
                raise ValueError(
                    f"{source}: stage {stage_name!r} has unknown key(s) {extra_stage}; expected only 'timings_ms'"
                )
            raw_timings = stage_obj.get("timings_ms")
            if not isinstance(raw_timings, Mapping):
                raise ValueError(f"{source}: stage {stage_name!r} requires a 'timings_ms' mapping")
            timings: dict[int, StageTimingStats] = {}
            for b_key, t in raw_timings.items():
                if isinstance(b_key, bool):
                    raise ValueError(f"{source}: invalid batch size {b_key!r}")
                b_int = int(b_key)
                if b_int < 1:
                    raise ValueError(f"{source}: batch size must be >= 1, got {b_int!r}")
                if not isinstance(t, Mapping):
                    raise ValueError(f"{source}: timing entry for {stage_name}:B{b_int} must be an object")
                extra_t = sorted(set(t) - _ALLOWED_TIMING_KEYS)
                if extra_t:
                    raise ValueError(f"{source}: timing entry {stage_name}:B{b_int} has unsupported key(s) {extra_t}")
                timings[b_int] = StageTimingStats(
                    p50_ms=float(t["p50"]),
                    p95_ms=float(t.get("p95", t["p99"])),
                    p99_ms=float(t["p99"]),
                    mean_ms=float(t.get("mean", t["p50"])),
                    cv=float(t.get("cv", 0.0)),
                )
            stages[str(stage_name)] = timings

        interference: dict[tuple[str, str], InterferenceEntry] = {}
        for pair_key, v in interf_raw.items():
            parts = str(pair_key).split("||")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise ValueError(f"{source}: interference key must be 'u||v', got {pair_key!r}")
            if not isinstance(v, Mapping):
                raise ValueError(f"{source}: interference entry {pair_key!r} must be an object")
            extra_iv = sorted(set(v) - _ALLOWED_INTERFERENCE_KEYS)
            if extra_iv:
                raise ValueError(f"{source}: interference entry {pair_key!r} has unsupported key(s) {extra_iv}")
            interference[(parts[0], parts[1])] = InterferenceEntry(
                p50_ms=float(v["p50"]),
                p95_ms=float(v.get("p95", v["p99"])),
                p99_ms=float(v["p99"]),
                alpha=float(v["alpha"]),
            )
        return cls(
            target=target,
            measured=measured,
            stages=stages,
            interference_matrix=interference,
            schema_version=PROFILE_SCHEMA_VERSION,
            source_path=source if source != "<dict>" else None,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "target": {
                "model": self.target.model,
                "arch": self.target.arch,
                "device_type": self.target.device_type,
                "quantization": self.target.quantization,
                "device_name": self.target.device_name,
                "compute_units": int(self.target.compute_units),
                "hw_stream_priorities": bool(self.target.hw_stream_priorities),
            },
            "measured": {
                "method": self.measured.method,
                "commit": self.measured.commit,
                "date": self.measured.date,
                "timestamp_utc": self.measured.timestamp_utc,
                "iters": int(self.measured.iters),
                "evidence": self.measured.evidence,
            },
            "stages": {
                stage: {
                    "timings_ms": {
                        str(b): {
                            "p50": round(t.p50_ms, 4),
                            "p95": round(t.p95_ms, 4),
                            "p99": round(t.p99_ms, 4),
                            "mean": round(t.mean_ms, 4),
                            "cv": round(t.cv, 5),
                        }
                        for b, t in sorted(timings.items())
                    }
                }
                for stage, timings in self.stages.items()
            },
            "interference_matrix": {
                f"{u}||{v}": {
                    "p50": round(e.p50_ms, 4),
                    "p95": round(e.p95_ms, 4),
                    "p99": round(e.p99_ms, 4),
                    "alpha": round(e.alpha, 4),
                }
                for (u, v), e in self.interference_matrix.items()
            },
        }


def load_profile(path: str | Path) -> ExecutionProfile:
    """Load and strictly validate one Schema v2 JSON execution profile."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    return ExecutionProfile.from_dict(raw, source=str(p))


def save_profile(profile: ExecutionProfile, path: str | Path) -> Path:
    """Write an ``ExecutionProfile`` as canonical, UTF-8 LF-only JSON."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(profile.to_dict(), indent=2, ensure_ascii=False) + "\n"
    p.write_bytes(text.encode("utf-8"))
    return p


def find_profile(
    model_name: str,
    arch: str | None,
    quantization: Any = "bf16",
    *,
    root: Path = PROFILE_ROOT,
) -> Path | None:
    """Locate the exact bundled JSON profile ``<root>/<model>/<arch>-<quant>.json``.

    Returns ``None`` when ``arch`` is empty/unknown or no exact profile exists for
    ``(model_name, arch, quantization)``. Never silently falls back to a mismatched precision.
    """
    if not arch or str(arch).strip().lower() in ("", "unknown", "none"):
        return None
    arch_s = str(arch).strip().lower()
    quant = normalize_quant_label(quantization)
    fname = f"{arch_s}-{quant}.json"
    slug = canonical_model_slug(model_name)
    candidates = [slug]
    raw = str(model_name).strip()
    if raw and raw not in candidates:
        candidates.append(raw)
    for dirname in candidates:
        cand = root / dirname / fname
        if cand.is_file():
            return cand
    return None
