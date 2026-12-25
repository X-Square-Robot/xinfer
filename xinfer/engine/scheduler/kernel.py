"""Policy-agnostic RTOS/FIFO dispatch kernel: IngressQueue, VertexRunQueue, ActiveLedger, WakeupMultiplexer.

This module implements pure execution mechanism shared identically by both ``fifo`` and ``realtime``
policies. It contains zero policy heuristics and zero hardcoded stage, model, or hardware names.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import heapq
import threading
from typing import Any

from .dag import TaskDAG
from .types import ActiveDispatch, RequestMeta


def _events_ready(ev: Any) -> bool:
    if ev is None:
        return True
    if isinstance(ev, (tuple, list)):
        return all(e is None or bool(e.query()) for e in ev)
    return bool(ev.query())


class IngressQueue:
    """Thread-safe ingress queue for Stage-0 device image decoding with opportunistic batch pop.

    Operates as an EDF min-heap when ``prioritized=True`` (realtime mode) or a strict FIFO deque
    when ``prioritized=False`` (fifo mode), sharing one mechanism across both policies.
    """

    def __init__(self, *, prioritized: bool = True) -> None:
        self.prioritized = bool(prioritized)
        self._cv = threading.Condition()
        self._heap: list[tuple[float, int, Any]] = []
        self._fifo: deque[Any] = deque()
        self._stopped = False

    def push(self, priority_key: float, req_id: int, request: Any) -> None:
        with self._cv:
            if self.prioritized:
                heapq.heappush(self._heap, (float(priority_key), int(req_id), request))
            else:
                self._fifo.append(request)
            self._cv.notify()

    def pop_batch(self, max_batch: int) -> list[Any] | None:
        limit = max(1, int(max_batch))
        with self._cv:
            if self.prioritized:
                while not self._heap and not self._stopped:
                    self._cv.wait()
                if not self._heap and self._stopped:
                    return None
                batch = []
                while self._heap and len(batch) < limit:
                    batch.append(heapq.heappop(self._heap)[2])
                return batch
            while not self._fifo and not self._stopped:
                self._cv.wait()
            if not self._fifo and self._stopped:
                return None
            batch = []
            while self._fifo and len(batch) < limit:
                batch.append(self._fifo.popleft())
            return batch

    def close(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()


class VertexRunQueue:
    """Per-vertex dependency-wait and ready queues driven by non-blocking device events."""

    def __init__(self, vertices: Iterable[str]) -> None:
        verts = tuple(vertices)
        self.dep_waiting: dict[str, deque[Any]] = {v: deque() for v in verts}
        self.ready: dict[str, list[Any]] = {v: [] for v in verts}
        self._waiting_count = 0
        self._ready_count = 0

    @staticmethod
    def are_predecessors_complete(req: Any, deps: tuple[str, ...]) -> bool:
        if not deps:
            return True
        evs = getattr(req, "events", None)
        if not evs:
            return True
        for d in deps:
            ev = evs.get(d)
            if ev is not None and not ev.query():
                return False
        return True

    @staticmethod
    def are_predecessors_dispatched(req: Any, deps: tuple[str, ...]) -> bool:
        if not deps:
            return True
        dispatched = getattr(req, "dispatched", ())
        for d in deps:
            if d not in dispatched:
                return False
        return True

    def enqueue_sources(self, req: Any, dag: TaskDAG) -> None:
        for v in dag.sources:
            self.dep_waiting[v].append(req)
            self._waiting_count += 1

    def enqueue_dependents(self, batch: Iterable[Any], vertex: str, dag: TaskDAG) -> None:
        children = dag.out_edges(vertex)
        if not children:
            return
        for req in batch:
            dispatched = getattr(req, "dispatched", ())
            for w in children:
                deps = dag.in_edges(w)
                if all(d in dispatched for d in deps):
                    self.dep_waiting[w].append(req)
                    self._waiting_count += 1

    def promote_ready(
        self,
        now_s: float,
        dag: TaskDAG,
        active_metas: Mapping[int, RequestMeta],
        *,
        chain_on_dispatch: bool,
        allow_chain_init: bool,
        on_cancel_fn: Callable[[Any], None] | None = None,
    ) -> bool:
        if self._waiting_count == 0:
            return False
        progressed = False
        for v in dag.vertices:
            wqueue = self.dep_waiting[v]
            if not wqueue:
                continue
            deps = dag.in_edges(v)
            ready_q = self.ready[v]
            kept: deque[Any] = deque()
            while wqueue:
                req = wqueue.popleft()
                self._waiting_count -= 1
                fut = getattr(req, "future", None)
                if fut is not None and fut.cancelled():
                    if on_cancel_fn is not None:
                        on_cancel_fn(req)
                    progressed = True
                    continue
                if not deps:
                    ev = getattr(req, "inputs_ready", None)
                    ok = True if allow_chain_init else _events_ready(ev)
                elif chain_on_dispatch:
                    ok = self.are_predecessors_dispatched(req, deps)
                else:
                    ok = self.are_predecessors_complete(req, deps)
                if ok:
                    ready_q.append(req)
                    self._ready_count += 1
                    meta = active_metas.get(req.id)
                    if meta is not None and v not in meta.first_seen_waiting_at:
                        meta.first_seen_waiting_at[v] = now_s
                    progressed = True
                else:
                    kept.append(req)
                    self._waiting_count += 1
            self.dep_waiting[v] = kept
        return progressed

    def remove_ready(self, vertex: str, requests: Iterable[Any]) -> None:
        q = self.ready[vertex]
        for req in requests:
            try:
                q.remove(req)
                self._ready_count -= 1
            except ValueError:
                pass

    def prepend_ready(self, vertex: str, requests: list[Any]) -> None:
        if requests:
            self.ready[vertex] = requests + self.ready[vertex]
            self._ready_count += len(requests)

    def clear_all(self) -> list[Any]:
        """Drain and return every request across all dependency-wait and ready queues."""
        pending: list[Any] = []
        for q in self.dep_waiting.values():
            if q:
                pending.extend(q)
                q.clear()
        for q in self.ready.values():
            if q:
                pending.extend(q)
                q.clear()
        self._waiting_count = 0
        self._ready_count = 0
        return pending

    def has_ready(self) -> bool:
        return self._ready_count > 0

    def has_pending(self) -> bool:
        return self._ready_count > 0 or self._waiting_count > 0


@dataclass(slots=True)
class ActiveLedgerEntry:
    """Mutable hot-path state for one active non-preemptive device dispatch."""

    stream_id: str
    stage: str
    lane_index: int
    start_s: float
    expected_end_s: float
    batch_size: int
    request_ids: tuple[int, ...] = ()
    min_deadline_s: float = float("inf")
    priority_class: str = "normal"
    lane: Any = None
    batch: list[Any] | None = None
    began_ev: Any = None
    ended_ev: Any = None
    captures_before: int = 0
    was_concurrent: bool = False
    progress: float = 0.0
    last_updated_s: float = 0.0

    def snapshot(self) -> ActiveDispatch:
        return ActiveDispatch(
            stream_id=self.stream_id,
            stage=self.stage,
            lane_index=self.lane_index,
            start_s=self.start_s,
            expected_end_s=self.expected_end_s,
            batch_size=self.batch_size,
            request_ids=self.request_ids,
            min_deadline_s=self.min_deadline_s,
            priority_class=self.priority_class,
        )


class ActiveLedger:
    """Tracks in-flight device dispatches and continuous-progress interference without per-tick allocations."""

    def __init__(self) -> None:
        self.entries: dict[str, ActiveLedgerEntry] = {}
        self._dirty = False
        self._last_clock_s = -1.0

    def __bool__(self) -> bool:
        return bool(self.entries)

    def __len__(self) -> int:
        return len(self.entries)

    def active_dispatches(self) -> dict[str, ActiveDispatch]:
        return {k: e.snapshot() for k, e in self.entries.items()}

    def min_expected_end_s(self) -> float | None:
        if not self.entries:
            return None
        return min(e.expected_end_s for e in self.entries.values())

    def _partners_for(self, key: str) -> tuple[str, ...]:
        if len(self.entries) <= 1:
            return ()
        return tuple(e.stage for k, e in self.entries.items() if k != key)

    def advance_clock(self, now_s: float, dag: TaskDAG) -> None:
        entries = self.entries
        if not entries:
            return
        dirty = self._dirty
        if not dirty and (now_s - self._last_clock_s) < 0.00005:
            return
        n_ent = len(entries)
        if n_ent == 1:
            e = next(iter(entries.values()))
            dt_ms = (now_s - e.last_updated_s) * 1000.0
            if dt_ms >= 0.05 or dirty:
                eff_ms = dag.duration_ms(e.stage, e.batch_size, quantile="p50")
                if eff_ms < 0.05:
                    eff_ms = 0.05
                if dt_ms > 0.0:
                    prog = e.progress + dt_ms / eff_ms
                    e.progress = 1.0 if prog >= 1.0 else prog
                    e.last_updated_s = now_s
                rem_s = ((1.0 - e.progress) * eff_ms) / 1000.0
                base_s = now_s if now_s >= e.start_s else e.start_s
                e.expected_end_s = base_s + (rem_s if rem_s > 0.0 else 0.0)
        elif n_ent == 2:
            it = iter(entries.values())
            e0, e1 = next(it), next(it)
            for e, partner in ((e0, (e1.stage,)), (e1, (e0.stage,))):
                dt_ms = (now_s - e.last_updated_s) * 1000.0
                if dt_ms < 0.05 and not dirty:
                    continue
                eff_ms = dag.concurrent_duration_ms(e.stage, e.batch_size, partner, quantile="p50")
                if eff_ms < 0.05:
                    eff_ms = 0.05
                if dt_ms > 0.0:
                    prog = e.progress + dt_ms / eff_ms
                    e.progress = 1.0 if prog >= 1.0 else prog
                    e.last_updated_s = now_s
                rem_s = ((1.0 - e.progress) * eff_ms) / 1000.0
                base_s = now_s if now_s >= e.start_s else e.start_s
                e.expected_end_s = base_s + (rem_s if rem_s > 0.0 else 0.0)
        else:
            for key, e in entries.items():
                dt_ms = (now_s - e.last_updated_s) * 1000.0
                if dt_ms < 0.05 and not dirty:
                    continue
                partners = self._partners_for(key)
                eff_ms = dag.concurrent_duration_ms(e.stage, e.batch_size, partners, quantile="p50")
                if eff_ms < 0.05:
                    eff_ms = 0.05
                if dt_ms > 0.0:
                    prog = e.progress + dt_ms / eff_ms
                    e.progress = 1.0 if prog >= 1.0 else prog
                    e.last_updated_s = now_s
                rem_s = ((1.0 - e.progress) * eff_ms) / 1000.0
                base_s = now_s if now_s >= e.start_s else e.start_s
                e.expected_end_s = base_s + (rem_s if rem_s > 0.0 else 0.0)
        self._dirty = False
        self._last_clock_s = now_s

    def register_dispatch(
        self,
        *,
        now_s: float,
        dag: TaskDAG,
        dispatch: ActiveDispatch,
        lane: Any = None,
        batch: list[Any] | None = None,
        began_ev: Any = None,
        ended_ev: Any = None,
        captures_before: int = 0,
    ) -> ActiveLedgerEntry:
        self.advance_clock(now_s, dag)
        was_conc = bool(self.entries)
        if was_conc:
            for e in self.entries.values():
                e.was_concurrent = True
        entry = ActiveLedgerEntry(
            stream_id=dispatch.stream_id,
            stage=dispatch.stage,
            lane_index=dispatch.lane_index,
            start_s=dispatch.start_s,
            expected_end_s=dispatch.expected_end_s,
            batch_size=dispatch.batch_size,
            request_ids=dispatch.request_ids,
            min_deadline_s=dispatch.min_deadline_s,
            priority_class=dispatch.priority_class,
            lane=lane,
            batch=batch,
            began_ev=began_ev,
            ended_ev=ended_ev,
            captures_before=captures_before,
            was_concurrent=was_conc,
            progress=0.0,
            last_updated_s=now_s if now_s >= dispatch.start_s else dispatch.start_s,
        )
        self.entries[dispatch.stream_id] = entry
        self._dirty = True
        self.advance_clock(now_s, dag)
        return entry

    def pop_completed(self, now_s: float, dag: TaskDAG) -> list[ActiveLedgerEntry]:
        if not self.entries:
            return []
        done = [k for k, e in self.entries.items() if e.lane is None or e.lane.event is None or e.lane.event.query()]
        if not done:
            return []
        self.advance_clock(now_s, dag)
        finished = [self.entries.pop(k) for k in done]
        self._dirty = True
        self.advance_clock(now_s, dag)
        return finished

    def check_shared_slack_admission(
        self,
        cand_stage: str,
        now_s: float,
        dag: TaskDAG,
        *,
        cand_deadline_s: float = float("inf"),
        cand_priority_class: str = "normal",
        saturated: bool = False,
        drain_band_ms: float = 20.0,
        safety_eps_ms: float = 0.5,
    ) -> bool:
        """Shared-Slack RTA gate protecting high-priority streams without starving saturation pipelines."""
        if not self.entries:
            return True
        self.advance_clock(now_s, dag)
        drain_s = drain_band_ms / 1000.0
        for key, e in self.entries.items():
            h_stage = e.stage
            if not dag.is_high_priority(h_stage) or h_stage == cand_stage:
                continue
            if cand_deadline_s + drain_s < e.min_deadline_s:
                continue
            if saturated and cand_priority_class == e.priority_class:
                continue
            mixed_protect = e.priority_class == "urgent" and cand_priority_class != "urgent"
            if not mixed_protect and (saturated or e.min_deadline_s + drain_s >= cand_deadline_s):
                continue
            partners = self._partners_for(key)
            eff_b = dag.concurrent_duration_ms(h_stage, e.batch_size, partners, quantile="p50")
            eff_a = dag.concurrent_duration_ms(h_stage, e.batch_size, (*partners, cand_stage), quantile="p50")
            rem_b = max(0.0, (1.0 - e.progress) * eff_b)
            induced_ms = max(0.0, (1.0 - e.progress) * eff_a - rem_b)
            if induced_ms <= 0.15:
                continue
            slack_ms = (dag.sub_deadline_s(e.min_deadline_s, h_stage) - now_s) * 1000.0 - rem_b
            if slack_ms > safety_eps_ms and induced_ms > (slack_ms - safety_eps_ms):
                return False
        return True


class WakeupMultiplexer:
    """Computes engine sleep intervals from active device work and policy hold timers without GIL spin-storms."""

    _MIN_SLEEP_S: float = 0.0002

    def compute_timeout_s(
        self,
        now_s: float,
        default_poll_s: float,
        ledger: ActiveLedger,
        policy_wake_s: float | None,
        *,
        has_admitted: bool = False,
        has_pending: bool = False,
        has_waiting: bool = False,
        max_sleep_s: float | None = None,
    ) -> float:
        floor = self._MIN_SLEEP_S
        base_poll = float(default_poll_s)
        cap = max(base_poll, float(max_sleep_s)) if max_sleep_s is not None else base_poll
        if max_sleep_s is not None and not ledger.entries and not has_pending and not has_waiting:
            timeout = cap
        elif max_sleep_s is not None and ledger.entries:
            end_s = ledger.min_expected_end_s()
            if end_s is not None:
                # Wake ~0.35 ms before predicted device completion to avoid 5 kHz GIL polling.
                dt = end_s - now_s
                target = dt - 0.00035 if dt > 0.00055 else dt
                timeout = min(cap, floor if target < floor else target)
            else:
                timeout = base_poll
        else:
            timeout = base_poll
            if ledger.entries:
                end_s = ledger.min_expected_end_s()
                if end_s is not None:
                    dt = end_s - now_s
                    timeout = min(timeout, floor if dt < floor else dt)
                elif has_pending:
                    timeout = min(timeout, floor)
        if policy_wake_s is not None:
            dt = policy_wake_s - now_s
            timeout = min(timeout, floor if dt < floor else dt)
        return timeout


class DispatchKernel:
    """Policy-agnostic runtime kernel owning ingress queue, stage run-queues, ledger, and wakeups."""

    def __init__(self, dag: TaskDAG, *, prioritized_ingress: bool = True) -> None:
        self.dag = dag
        self.ingress = IngressQueue(prioritized=prioritized_ingress)
        self.runq = VertexRunQueue(dag.vertices)
        self.ledger = ActiveLedger()
        self.wakeup = WakeupMultiplexer()
        self.active_metas: dict[int, RequestMeta] = {}
        self.pending_completions: deque[tuple[int, float, float]] = deque()
        self.last_stream_events: dict[str, Any] = {}

    def is_drained(self) -> bool:
        return not self.runq.has_pending() and not self.ledger
