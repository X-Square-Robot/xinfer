"""Core scheduler data contracts shared across mechanism, policies, and measurement."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class RequestMeta:
    """Per-request timing and deadline metadata tracked by the dispatch kernel."""

    request_id: int
    robot: str | None
    arrival_s: float
    budget_ms: float
    deadline_s: float
    explicit_budget: bool = False
    admitted_s: float | None = None
    ready_s: float | None = None
    priority_class: str = "normal"  # "urgent" | "normal" | "slack"
    completed_stages: tuple[str, ...] = ()
    last_stage_done_s: float | None = None
    first_seen_waiting_at: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ActiveDispatch:
    """Snapshot of one in-flight non-preemptive device dispatch."""

    stream_id: str
    stage: str
    lane_index: int
    start_s: float
    expected_end_s: float
    batch_size: int
    request_ids: tuple[int, ...] = ()
    min_deadline_s: float = float("inf")
    priority_class: str = "normal"


@dataclass(frozen=True, slots=True)
class DispatchCommand:
    """Scheduling decision: submit ``stage`` for ``requests`` on ``lane_index``."""

    stage: str
    requests: tuple[Any, ...]
    lane_index: int = 0
    stream_id: str = ""
    expected_duration_ms: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.stream_id:
            object.__setattr__(self, "stream_id", f"{self.stage}_{self.lane_index}")


@dataclass(slots=True)
class DispatchState:
    """Zero-copy view of runtime queues, lanes, and active ledger passed to a policy."""

    now_s: float
    ready_by_stage: Mapping[str, list[Any]]
    waiting_dep_by_stage: Mapping[str, Sequence[Any]]
    free_lane_fn: Callable[[str], int | None]
    batch_key_fn: Callable[[str, Any], Any]
    requests_by_id: Mapping[int, RequestMeta]
    allowed_batch_sizes: Mapping[str, tuple[int, ...]]
    lane_capacity_by_stage: Mapping[str, int]
    waiting_count: int = 0
    device_inflight: int = 0
    ledger: Any = None


class SchedulerPolicy(Protocol):
    """Unified scheduling policy interface implemented by FIFO and DAG-RTOS policies."""

    name: str
    uses_priority_ingress: bool
    uses_active_ledger: bool
    uses_gc_freeze: bool
    chain_on_dispatch: bool

    def stage_priority_tier(self, stage: str) -> str: ...
    def classify_budget(self, budget_ms: float) -> str: ...
    def record_arrival(self, meta: RequestMeta, now_s: float) -> None: ...
    def record_disconnect(self, robot: str | None) -> None: ...
    def record_completion(self, meta: RequestMeta, now_s: float) -> None: ...
    def record_stage_observation(self, stage: str, batch_size: int, duration_ms: float) -> None: ...

    def allow_same_stream_chaining(
        self, *, active_count: int, waiting_count: int, active_ledger_nonempty: bool
    ) -> bool: ...

    def select_admission_index(self, waiting: Sequence[Any], *, now_s: float) -> int: ...
    def decide_dispatch(self, state: DispatchState) -> DispatchCommand | None: ...
    def next_wakeup_hint_s(self, now_s: float) -> float | None: ...
