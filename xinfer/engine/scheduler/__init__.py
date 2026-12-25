"""Unified scheduler package: pure JSON execution profiles, TaskDAG, DispatchKernel, FIFO & DAG-RTOS policies."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .dag import GraphRegime, TaskDAG
from .fifo import FifoPolicy
from .forecaster import ForecastedArrival, PhaseArrivalForecaster
from .kernel import (
    ActiveLedger,
    ActiveLedgerEntry,
    DispatchKernel,
    IngressQueue,
    VertexRunQueue,
    WakeupMultiplexer,
)
from .profile import (
    PROFILE_ROOT,
    PROFILE_SCHEMA_VERSION,
    ExecutionProfile,
    InterferenceEntry,
    MeasuredProvenance,
    StageTimingStats,
    TargetMetadata,
    canonical_model_slug,
    find_profile,
    load_profile,
    normalize_quant_label,
    save_profile,
)
from .realtime import RealtimeDAGPolicy, RealtimePolicyConfig
from .trace import ScheduleTrace, TraceRecord
from .types import ActiveDispatch, DispatchCommand, DispatchState, RequestMeta, SchedulerPolicy

SCHEDULER_KINDS = ("fifo", "realtime")


def create_scheduler(
    kind: str,
    *,
    stage_graph: Any = None,
    model_name: str = "unknown",
    quantization: Any = "bf16",
    arch: str | None = None,
    profile_path: str | Path | None = None,
    profile: ExecutionProfile | None = None,
    default_budget_ms: float | None = None,
    overrides: Mapping[str, Any] | None = None,
    hw_stream_priorities: bool = True,
) -> tuple[FifoPolicy | RealtimeDAGPolicy, TaskDAG, ExecutionProfile | None]:
    """Instantiate a unified ``SchedulerPolicy`` (``fifo`` or ``realtime``), its ``TaskDAG``, and loaded profile."""
    mode = str(kind).strip().lower()
    if mode not in SCHEDULER_KINDS:
        raise ValueError(f"unknown scheduler {kind!r}; expected one of {SCHEDULER_KINDS}")

    loaded_profile = profile
    if loaded_profile is None and mode == "realtime":
        path = (
            Path(profile_path)
            if profile_path is not None
            else find_profile(model_name, arch, quantization)
        )
        if path is not None and path.is_file():
            loaded_profile = load_profile(path)
        elif profile_path is not None:
            raise FileNotFoundError(f"scheduler execution profile not found: {profile_path}")

    if mode == "fifo":
        dag = TaskDAG(stage_graph, loaded_profile)
        budget = 150.0 if default_budget_ms is None else float(default_budget_ms)
        return FifoPolicy(dag, default_budget_ms=budget), dag, loaded_profile

    ov: dict[str, Any] = dict(overrides) if overrides else {}
    if default_budget_ms is not None and "default_budget_ms" not in ov:
        ov["default_budget_ms"] = float(default_budget_ms)
    pol_cfg = RealtimePolicyConfig.from_mapping(None, ov)
    dag = TaskDAG(stage_graph, loaded_profile, ewma_alpha=pol_cfg.ewma_alpha)
    policy = RealtimeDAGPolicy(dag, pol_cfg, hw_stream_priorities=hw_stream_priorities)
    return policy, dag, loaded_profile


__all__ = [
    "ActiveDispatch",
    "ActiveLedger",
    "ActiveLedgerEntry",
    "DispatchCommand",
    "DispatchKernel",
    "DispatchState",
    "ExecutionProfile",
    "FifoPolicy",
    "ForecastedArrival",
    "GraphRegime",
    "IngressQueue",
    "InterferenceEntry",
    "MeasuredProvenance",
    "PROFILE_ROOT",
    "PROFILE_SCHEMA_VERSION",
    "PhaseArrivalForecaster",
    "RealtimeDAGPolicy",
    "RealtimePolicyConfig",
    "RequestMeta",
    "SCHEDULER_KINDS",
    "ScheduleTrace",
    "SchedulerPolicy",
    "StageTimingStats",
    "TargetMetadata",
    "TaskDAG",
    "TraceRecord",
    "VertexRunQueue",
    "WakeupMultiplexer",
    "canonical_model_slug",
    "create_scheduler",
    "find_profile",
    "load_profile",
    "normalize_quant_label",
    "save_profile",
]
