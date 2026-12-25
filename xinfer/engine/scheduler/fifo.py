"""Stage-, model-, and architecture-agnostic FIFO scheduling policy.

Implements the unified ``SchedulerPolicy`` interface over ``TaskDAG`` and ``DispatchKernel``:
reverse-topological (downstream-first) zero-wait batching, O(1) FIFO admission, and zero
active-ledger or timing-event overhead. Works identically across all architectures, models,
and quantization precisions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .dag import TaskDAG
from .types import DispatchCommand, DispatchState, RequestMeta


class FifoPolicy:
    """First-class FIFO policy implementing ``SchedulerPolicy`` over arbitrary ``StageGraph`` DAGs."""

    name: str = "fifo"
    uses_priority_ingress: bool = False
    uses_active_ledger: bool = False
    uses_gc_freeze: bool = False
    chain_on_dispatch: bool = True

    def __init__(self, dag: TaskDAG, *, default_budget_ms: float = 150.0) -> None:
        self.dag = dag
        self.default_budget_ms = float(default_budget_ms)
        self._reverse_order: tuple[str, ...] = tuple(reversed(dag.vertices))

    def stage_priority_tier(self, stage: str) -> str:
        return self.dag.priority_tier(stage)

    def classify_budget(self, budget_ms: float) -> str:
        return "normal"

    def record_arrival(self, meta: RequestMeta, now_s: float) -> None:
        return None

    def record_disconnect(self, robot: str | None) -> None:
        return None

    def record_completion(self, meta: RequestMeta, now_s: float) -> None:
        return None

    def record_stage_observation(self, stage: str, batch_size: int, duration_ms: float) -> None:
        return None

    def allow_same_stream_chaining(
        self, *, active_count: int, waiting_count: int, active_ledger_nonempty: bool
    ) -> bool:
        return True

    def select_admission_index(self, waiting: Sequence[Any], *, now_s: float) -> int:
        return 0

    def next_wakeup_hint_s(self, now_s: float) -> float | None:
        return None

    def decide_dispatch(self, state: DispatchState) -> DispatchCommand | None:
        """Select the next zero-wait FIFO batch, draining downstream stages first."""
        ready_map = state.ready_by_stage
        free_lane = state.free_lane_fn
        batch_key = state.batch_key_fn
        allowed_map = state.allowed_batch_sizes

        for stage in self._reverse_order:
            q = ready_map.get(stage)
            if not q:
                continue
            lane_idx = free_lane(stage)
            if lane_idx is None:
                continue
            head = q[0]
            allowed = allowed_map.get(stage, (1,))
            max_b = allowed[-1]
            if max_b <= 1 or len(q) == 1:
                return DispatchCommand(
                    stage=stage, requests=(head,), lane_index=lane_idx, reason="fifo:b1",
                )
            head_key = batch_key(stage, head)
            if head_key is None:
                return DispatchCommand(
                    stage=stage, requests=(head,), lane_index=lane_idx, reason="fifo:b1_learn",
                )
            members = [head]
            for req in q[1:]:
                if len(members) == max_b:
                    break
                fut = getattr(req, "future", None)
                if fut is not None and fut.cancelled():
                    continue
                if batch_key(stage, req) == head_key:
                    members.append(req)
            if len(members) > 1:
                chosen_b = 1
                n_mem = len(members)
                for b in allowed:
                    if b <= n_mem:
                        chosen_b = b
                    else:
                        break
                if chosen_b < n_mem:
                    del members[chosen_b:]
            return DispatchCommand(
                stage=stage,
                requests=tuple(members),
                lane_index=lane_idx,
                reason=f"fifo:b{len(members)}",
            )
        return None
