"""Engine core: unified admission, DAG dispatch kernel, lanes, batching, and completion.

One ``Engine`` serves one device with all stages in the same process
(docs/design.md §6–§9). Three threads:

- the **engine thread** owns admission (up to ``max_running_requests``), the policy-agnostic
  ``DispatchKernel`` (per-vertex dependency-wait and ready queues, active ledger, wakeups),
  batch formation, and every stage's device submission (uploads, graph replays, events);
- the **completer** waits for final events and resolves the callers' futures;
- the **device-image thread** decodes and resizes the ``DeviceImage`` inputs of admitted requests
  in batches on its own stream, fed by ``IngressQueue`` (FIFO deque or EDF min-heap).

Both ``fifo`` and ``realtime`` schedulers execute through this single unified dispatch mechanism;
only the plugged-in ``SchedulerPolicy`` (``FifoPolicy`` or ``RealtimeDAGPolicy``) differs.
"""

from __future__ import annotations

import contextlib
import gc
import itertools
import logging
import math
from pathlib import Path
import queue
import threading
import time
from collections import Counter, deque
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import torch

from xinfer.engine import batching
from xinfer.engine.cudagraph import (
    CUDAGraphConfig,
    LaneCUDAGraphs,
    _ReadTracker,
    capture_batch_sizes,
    warmup_requests,
)
from xinfer.engine.device_images import DeviceImageDecoder
from xinfer.engine.executor import Lane, _to_device, allocate_outputs
from xinfer.engine.scheduler import (
    ActiveDispatch,
    DispatchCommand,
    DispatchKernel,
    DispatchState,
    ExecutionProfile,
    RequestMeta,
    ScheduleTrace,
    TraceRecord,
    create_scheduler,
)
from xinfer.engine.slots import PoolExhausted, SlotPool
from xinfer.models.interface import DeviceImage, PreparedRequest, StageBatch, VLAModel
from xinfer.observability.annotate import span
from xinfer.observability.stats import RequestStats, StageStats
from xinfer.platforms.devices import device_event_elapsed_ms, device_module_for
from xinfer.platforms.interface import Platform

logger = logging.getLogger(__name__)


class _CompletionFence:
    """Recorded device event(s), or an explicitly unknown completion that never releases storage."""

    __slots__ = ("engine", "event")

    def __init__(self, engine: Engine, event: Any = None) -> None:
        self.engine = engine
        self.event = event

    def query(self) -> bool:
        if self.event is None:
            return False
        try:
            if isinstance(self.event, (tuple, list)):
                events = [e for e in self.event if e is not None]
                return False if not events else all(e.query() for e in events)
            return bool(self.event.query())
        except Exception as exc:  # noqa: BLE001 - no evidence device work stopped reading
            self.event = None
            self.engine._fail_device(exc)
            return False


@dataclass(frozen=True)
class EngineConfig:
    """Engine settings (docs/engine.md, "Settings").

    Attributes:
        lanes: lanes (stream, plus a graph pool with CUDA graphs) per stage name; stages not listed get 1.
        max_batch: batch limit per stage name (default 1); capped by ``Capabilities.batch_sizes``.
        max_running_requests: admitted requests in flight (size of the engine's ``SlotPool``).
        max_queued_requests: submitted requests waiting for admission; beyond it ``submit`` fails with
            ``AdmitError("queue_full")``.
        per_robot_inflight: submitted and unfinished requests per robot id; beyond it ``submit`` fails with
            ``AdmitError("per_robot_limit")``. Requests without a robot id are not limited.
        cudagraphs: capture and replay CUDA graphs per lane with these settings; None runs stages eagerly.
        poll_interval_s: longest time the idle engine thread sleeps before polling the lanes' events again.
        stream_priorities: accelerator stream priority per stage (default 0), within the platform's range.
        scheduler: scheduling policy name (``"fifo"`` or ``"realtime"``).
        scheduler_profile: optional explicit path to a pure JSON ``ExecutionProfile`` or an already-loaded
            ``ExecutionProfile`` instance. When ``None`` in ``realtime`` mode, auto-resolved by
            ``(model_name, platform.capabilities.arch, quantization)`` with online EWMA fallback.
        default_budget_ms: fallback end-to-end response budget (ms) when a request omits one.
        schedule_trace_out: optional JSONL output path for ``ScheduleTrace`` records written at shutdown.
        scheduler_overrides: optional policy hyperparameter overrides (for ``RealtimePolicyConfig``).
        ingress_decode_threads: CPU worker threads for the platform ``DeviceImageDecoder``.
        ingress_decode_max_batch: maximum requests coalesced per ``DeviceImageDecoder.decode_batch`` call.
        model_name: optional canonical model identifier for bundled JSON execution profile lookup.
        quantization: optional canonical quantization label (e.g. ``"bf16"``, ``"mxfp8"``, ``"hifp8"``,
            ``"nvfp4"``) for bundled JSON execution profile lookup.
    """

    lanes: Mapping[str, int] = field(default_factory=dict)
    max_batch: Mapping[str, int] = field(default_factory=dict)
    max_running_requests: int = 8
    max_queued_requests: int = 256
    per_robot_inflight: int = 1
    cudagraphs: CUDAGraphConfig | None = None
    poll_interval_s: float = 0.0002
    stream_priorities: Mapping[str, int] = field(default_factory=dict)
    scheduler: str = "fifo"
    scheduler_profile: str | Path | ExecutionProfile | None = None
    default_budget_ms: float = 150.0
    schedule_trace_out: str | None = None
    scheduler_overrides: Mapping[str, Any] = field(default_factory=dict)
    ingress_decode_threads: int = 2
    ingress_decode_max_batch: int = 4
    model_name: str | None = None
    quantization: Any = None


class AdmitError(RuntimeError):
    """Raised (through the future) when a request is not admitted.

    ``submit`` sets it on the returned future instead of raising it.

    Attributes:
        code: the reason: ``"queue_full"`` (``max_queued_requests`` reached), ``"per_robot_limit"``
            (``per_robot_inflight`` reached for the robot) or ``"stopped"`` (the engine is shutting down).
    """

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


class _Request:
    """One submitted request and its per-stage state, managed by the engine and completion threads."""

    __slots__ = (
        "id",
        "robot",
        "prepared",
        "future",
        "handle",
        "inputs",
        "inputs_ready",
        "events",
        "outputs",
        "dispatched",
        "submitted_at",
        "admitted_at",
        "ready_at",
        "timing",
        "meta",
        "deadline_s",
        "finished",
    )

    def __init__(self, request_id: int, robot: Any, prepared: PreparedRequest, future: Future,
                 meta: RequestMeta | None = None) -> None:
        self.id = request_id
        self.robot = robot
        self.prepared = prepared
        self.future = future
        self.handle = None
        self.inputs: dict[str, Any] | None = None
        self.inputs_ready: Any = None
        self.events: dict[str, Any] = {}
        self.outputs: dict[str, dict] = {}
        self.dispatched: set[str] = set()
        self.submitted_at = time.perf_counter()
        self.admitted_at: float | None = None
        self.ready_at: float | None = None
        self.timing: dict[str, tuple] = {}
        self.meta = meta
        self.deadline_s = meta.deadline_s if meta is not None else float("inf")
        self.finished = False


def _timing_event(lane: Lane):
    """A timing device event recorded on ``lane``'s stream, or None on the CPU."""
    event = lane.make_event(enable_timing=True)
    if event is None:
        return None
    event.record(lane.stream)
    return event


class Engine:
    """Serves one model on one device via a unified FIFO / DAG-RTOS dispatch kernel.

    ``submit`` and ``run`` may be called from any thread; everything else on the request path runs on
    the engine, device-image, and completion threads.
    """

    def __init__(
        self,
        model: VLAModel,
        platform: Platform,
        config: EngineConfig | None = None,
        *,
        start: bool = True,
    ) -> None:
        if platform.capabilities.execution_model != "cuda-lanes":
            raise ValueError(
                "engine.core.Engine requires execution_model='cuda-lanes'; "
                f"got {platform.capabilities.execution_model!r} on {platform.name}"
            )
        self.model = model
        self.platform = platform
        self.config = config = config or EngineConfig()
        self._device_module = device_module_for(platform.device)
        self.stages = model.stage_graph
        self.order = [stage.name for stage in self.stages]
        self.final_stages = [stage for stage in self.order if not self.stages.consumers(stage)]
        self._final_set = frozenset(self.final_stages)
        self._fns = {stage.name: model.stage_fn(stage) for stage in self.stages}
        self._span_names = {stage: f"stage::{stage}" for stage in self.order}
        names = set(self.order)
        unknown_priorities = set(config.stream_priorities) - names
        if unknown_priorities:
            raise ValueError(f"unknown stage(s) in stream_priorities: {sorted(unknown_priorities)}")
        self._handoff_in: dict[str, list] = {stage: [] for stage in names}
        self._handoff_src: dict[str, dict[str, str]] = {stage: {} for stage in names}
        self._handed_off: dict[str, set[str]] = {stage: set() for stage in names}
        self._axes: dict[str, dict[str, int]] = {stage: {} for stage in names}
        for handoff in model.handoffs:
            if handoff.producer not in names or handoff.consumer not in names:
                raise ValueError(f"handoff {handoff.producer}->{handoff.consumer} names an unknown stage")
            if not self._reaches(handoff.producer, handoff.consumer):
                raise ValueError(f"handoff {handoff.producer}->{handoff.consumer} is not along a stage dependency")
            self._handoff_in[handoff.consumer].append(handoff)
            self._handed_off[handoff.producer].update(handoff.tensors)
            for tensor_name, spec in handoff.tensors.items():
                self._handoff_src[handoff.consumer][tensor_name] = handoff.producer
                self._axes[handoff.consumer][tensor_name] = spec.batch_axis
                self._axes[handoff.producer][tensor_name] = spec.batch_axis
        self._ragged = {stage: batching.ragged_inputs(model, stage) for stage in names}

        capabilities = model.capabilities()
        self._batch_sizes: dict[str, list[int]] = {}
        for stage in self.order:
            allowed = sorted(set(capabilities.batch_sizes.get(stage, (1,))) | {1})
            limit = config.max_batch.get(stage, 1)
            self._batch_sizes[stage] = [b for b in allowed if b <= limit]
        self._batch_sizes_tuple = MappingProxyType({s: tuple(bs) for s, bs in self._batch_sizes.items()})

        if config.cudagraphs is not None and not platform.capabilities.cudagraphs:
            raise RuntimeError(f"platform {platform.name} does not support graph capture")

        # Unified scheduler: both "fifo" and "realtime" share TaskDAG + DispatchKernel.
        eff_model_name = config.model_name or getattr(model, "name", None) or type(model).__name__
        eff_quant = config.quantization if config.quantization is not None else getattr(model, "quantization", "bf16")
        prof_obj = config.scheduler_profile if isinstance(config.scheduler_profile, ExecutionProfile) else None
        prof_path = None if prof_obj is not None else config.scheduler_profile
        self._policy, self._dag, self._profile = create_scheduler(
            config.scheduler,
            stage_graph=self.stages,
            model_name=eff_model_name,
            quantization=eff_quant,
            arch=platform.capabilities.arch,
            profile_path=prof_path,
            profile=prof_obj,
            default_budget_ms=config.default_budget_ms,
            overrides=config.scheduler_overrides,
            hw_stream_priorities=bool(platform.capabilities.stream_priorities),
        )
        self._kernel = DispatchKernel(self._dag, prioritized_ingress=self._policy.uses_priority_ingress)
        self._trace = ScheduleTrace(path=config.schedule_trace_out, enabled=bool(config.schedule_trace_out))
        self._track_ledger = bool(self._policy.uses_active_ledger or self._trace.enabled)
        if self._trace.enabled:
            self._trace.reset()
        self._trace_anchor_event: Any = None
        self._trace_anchor_host_s: float | None = None

        self._reads: dict[str, set[str]] = {}
        self._sorted_reads_cache: dict[str, tuple[int, tuple[str, ...]]] = {}
        self._key_errors: dict[int, BaseException] = {}
        self.lanes: dict[str, list[Lane]] = {}
        for stage in self.order:
            lanes = []
            stage_prio = (
                config.stream_priorities[stage]
                if stage in config.stream_priorities
                else platform.capabilities.lower_stage_priority(self._policy.stage_priority_tier(stage))
            )
            for i in range(config.lanes.get(stage, 1)):
                lane = Lane(stage, i, platform, priority=stage_prio)
                lane.event = None
                if config.cudagraphs is not None:
                    lane.cudagraphs = LaneCUDAGraphs(
                        model, lane.stream, platform.device, config.cudagraphs, self._reads
                    )
                lanes.append(lane)
            self.lanes[stage] = lanes
        self._lane_capacity_by_stage = MappingProxyType({s: len(self.lanes[s]) for s in self.order})
        if self._device_module is not None:
            for stage in self.final_stages:
                for lane in self.lanes[stage]:
                    lane.copy_stream = self._device_module.Stream(device=platform.device)
        self._upload = self._device_module.Stream(device=platform.device) if self._device_module else None

        self.slots = SlotPool(config.max_running_requests)
        self._waiting: deque[_Request] = deque()
        self._inflight: Counter = Counter()
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._completions: queue.Queue = queue.Queue()
        self._request_ids = itertools.count()
        self._stopping = False
        self._device_error: str | None = None
        self.stats = Counter()
        self.stats_sink = None
        self._admitted: dict[int, float] = {}
        self._engine_thread = threading.Thread(target=self._run_engine_loop, name="xinfer-engine", daemon=True)
        self._completer = threading.Thread(target=self._completion_loop, name="xinfer-completer", daemon=True)
        self._device_stream = (
            self._device_module.Stream(device=platform.device)
            if platform.is_cuda or platform.capabilities.device_images
            else None
        )
        self._decoder: DeviceImageDecoder | None = None
        self._device_ready: list = []
        self._device_inflight = 0
        self._device_thread = threading.Thread(
            target=self._device_images_loop, name="xinfer-device-images", daemon=True
        )
        if start:
            self.start()

    @property
    def scheduler_policy(self):
        """Active ``SchedulerPolicy`` instance (``FifoPolicy`` or ``RealtimeDAGPolicy``)."""
        return self._policy

    @property
    def scheduler_dag(self):
        """Weighted ``TaskDAG`` shared by the kernel and active policy."""
        return self._dag

    @property
    def scheduler_profile(self) -> ExecutionProfile | None:
        """Loaded pure JSON ``ExecutionProfile``, or ``None`` (FIFO / online EWMA mode)."""
        return self._profile

    @property
    def schedule_trace(self) -> ScheduleTrace:
        """Observability trace collector (active only when ``schedule_trace_out`` is set)."""
        return self._trace

    def start(self) -> None:
        """Start the engine, completion, and device-image threads (done by the constructor by default)."""
        self._engine_thread.start()
        self._completer.start()
        self._device_thread.start()

    # ------------------------------------------------------------- public
    def submit(
        self,
        prepared: PreparedRequest,
        robot: Any = None,
        *,
        arrival_s: float | None = None,
        budget_ms: float | None = None,
    ) -> Future:
        """Queue one request; the future resolves to its final outputs on the CPU.

        Thread-safe and non-blocking. Optional ``arrival_s`` (``time.perf_counter()`` timestamp) and
        ``budget_ms`` (end-to-end deadline budget in ms) are consumed by deadline-aware policies such
        as ``realtime`` and ignored by ``fifo``.
        """
        future: Future = Future()
        now_s = time.perf_counter()
        eff_arrival = now_s if arrival_s is None else float(arrival_s)
        explicit_budget = budget_ms is not None
        if isinstance(budget_ms, bool):
            raise ValueError(f"budget_ms must be finite and positive, got {budget_ms!r}")
        eff_budget = float(self.config.default_budget_ms if budget_ms is None else budget_ms)
        if not math.isfinite(eff_budget) or eff_budget <= 0.0:
            raise ValueError(f"budget_ms must be finite and positive, got {budget_ms!r}")
        with self._lock:
            if self._stopping:
                future.set_exception(AdmitError("stopped"))
            elif robot is not None and self._inflight[robot] >= self.config.per_robot_inflight:
                future.set_exception(AdmitError("per_robot_limit"))
            elif len(self._waiting) >= self.config.max_queued_requests:
                future.set_exception(AdmitError("queue_full"))
            else:
                req_id = next(self._request_ids)
                meta = RequestMeta(
                    request_id=req_id,
                    robot=None if robot is None else str(robot),
                    arrival_s=eff_arrival,
                    budget_ms=eff_budget,
                    deadline_s=eff_arrival + eff_budget / 1000.0,
                    explicit_budget=explicit_budget,
                    priority_class=self._policy.classify_budget(eff_budget),
                )
                self._policy.record_arrival(meta, now_s)
                if self._trace.enabled:
                    self._trace.record(
                        TraceRecord(
                            kind="arrive",
                            ts_s=eff_arrival,
                            request_id=req_id,
                            robot=meta.robot,
                            deadline_s=meta.deadline_s,
                            extra={"budget_ms": round(meta.budget_ms, 4)},
                        )
                    )
                self._inflight[robot] += 1
                self._waiting.append(_Request(req_id, robot, prepared, future, meta=meta))
                self._wake.notify()
        return future

    def disconnect_robot(self, robot: Any) -> None:
        """Notify the scheduler policy that a robot client disconnected."""
        if robot is None:
            return
        with self._lock:
            self._policy.record_disconnect(str(robot))

    def run(self, prepared: PreparedRequest, *, budget_ms: float | None = None) -> dict:
        """Submit one request and wait for it."""
        return self.submit(prepared, budget_ms=budget_ms).result()

    def warmup(self, requests) -> list[dict]:
        """Capture CUDA graphs of representative requests on every lane and allowed batch size."""
        started = time.perf_counter()
        graphs = self.config.cudagraphs is not None
        outputs, variants = [], 0
        for prepared in requests:
            results = [self.run(variant) for variant in warmup_requests(self.model, prepared)]
            outputs.append(results[0])
            variants += len(results)
        if graphs:
            capture_batch_sizes(self.lanes, self._batch_sizes, self._merge, device=self.platform.device)
        for lanes in self.lanes.values():
            for lane in lanes:
                if lane.cudagraphs is not None:
                    lane.cudagraphs.finish_warmup()
        if self._policy.uses_gc_freeze:
            gc.collect()
            gc.freeze()
        if self._trace.enabled:
            # Wait briefly for engine thread to drain warmup ledger/completion trace records before resetting.
            drain_deadline = time.perf_counter() + 1.0
            while time.perf_counter() < drain_deadline:
                with self._lock:
                    if self._kernel.is_drained() and not self._kernel.pending_completions:
                        break
                time.sleep(0.001)
            self._trace.reset()
            self._trace_anchor_event = None
            self._trace_anchor_host_s = None
        if graphs:
            stats = self.cudagraph_stats()
            logger.info(
                "warmup: %d request variants in %.1f s; graphs kept %s, captured in %.1f s; device memory "
                "reserved %.2f GiB",
                variants,
                time.perf_counter() - started,
                {stage: counters["graphs"] for stage, counters in stats.items()},
                sum(counters["capture_ms"] for counters in stats.values()) / 1000,
                self._device_module.memory_reserved(self.platform.device) / 2**30,
            )
        return outputs

    def cudagraph_stats(self) -> dict:
        """Per-stage CUDA graph counters, summed over the stage's lanes."""
        out = {}
        for stage, lanes in self.lanes.items():
            total = Counter()
            for lane in lanes:
                if lane.cudagraphs is not None:
                    total.update(lane.cudagraphs.stats)
                    total["graphs"] += lane.cudagraphs.graph_count()
            if total:
                out[stage] = dict(total)
        return out

    def request_counts(self) -> tuple[int, int]:
        """Requests waiting for admission, and admitted requests whose slots are not free yet."""
        return len(self._waiting), self.slots.in_use()

    def health(self, hang_timeout: float | None = None) -> str | None:
        """Why the engine can no longer serve, or None while healthy."""
        if self._device_error is not None:
            return self._device_error
        for thread in (self._engine_thread, self._completer, self._device_thread):
            if not thread.is_alive():
                return f"{thread.name} thread stopped"
        if self.platform.is_cuda:
            try:
                torch.cuda.default_stream(self.platform.device).query()
            except RuntimeError as exc:
                return f"device error: {exc}"
        oldest = min(self._admitted.values(), default=None)
        if hang_timeout and oldest is not None and time.perf_counter() - oldest > hang_timeout:
            return f"no progress: a request admitted {time.perf_counter() - oldest:.1f} s ago has not finished"
        return None

    def _fail_device(self, exc: BaseException) -> None:
        if self._device_error is None:
            self._device_error = f"device error: {exc}"

    def shutdown(self) -> None:
        """Stop all threads cleanly, flush trace if enabled, and release graphs and pools."""
        with self._lock:
            self._stopping = True
            self._wake.notify()
        if self._engine_thread.is_alive():
            self._engine_thread.join()
        if self._completer.is_alive():
            self._completions.put(None)
            self._completer.join()
        self._kernel.ingress.close()
        if self._device_thread.is_alive():
            self._device_thread.join()
        if self._track_ledger:
            self._drain_completions()
        if self._trace.enabled:
            try:
                self._trace.flush()
            except Exception:  # noqa: BLE001 - never fail shutdown on trace write
                logger.exception("failed to flush schedule trace to %s", self.config.schedule_trace_out)
        for lanes in self.lanes.values():
            for lane in lanes:
                lane.cudagraphs = None
        if self.platform.is_cuda:
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
        elif self.platform.is_npu:
            with self._device_module.device(self.platform.device):
                self._device_module.synchronize()
                self._device_module.empty_cache()

    # ------------------------------------------------------------- engine loop
    def _bind_device(self) -> None:
        if self.platform.is_npu:
            self._device_module.set_device(self.platform.device)

    def _init_trace_clock(self) -> None:
        if not self._trace.enabled or self._trace_anchor_event is not None or self._device_module is None:
            return
        try:
            stream = self._upload or self._device_module.current_stream(self.platform.device)
            ev = self._device_module.Event(enable_timing=True)
            ev.record(stream)
            ev.synchronize()
            self._trace_anchor_event = ev
            self._trace_anchor_host_s = time.perf_counter()
        except Exception:  # noqa: BLE001
            self._trace_anchor_event = None
            self._trace_anchor_host_s = None

    def _run_engine_loop(self) -> None:
        self._bind_device()
        if self._trace.enabled:
            self._init_trace_clock()
        while True:
            try:
                progressed = self._step()
            except Exception:  # noqa: BLE001 - keep serving; failing batch got its error
                logger.exception("engine step failed")
                progressed = True
            with self._lock:
                if (
                    self._stopping
                    and not self._waiting
                    and not self._device_inflight
                    and self._kernel.is_drained()
                ):
                    return
                if not progressed:
                    if self._policy.uses_active_ledger:
                        now_s = time.perf_counter()
                        timeout_s = self._kernel.wakeup.compute_timeout_s(
                            now_s,
                            self.config.poll_interval_s,
                            self._kernel.ledger,
                            self._policy.next_wakeup_hint_s(now_s),
                            has_admitted=bool(self._admitted),
                            has_pending=self._kernel.runq.has_pending(),
                            has_waiting=bool(self._waiting),
                            max_sleep_s=0.0015 if self._profile is not None else None,
                        )
                    else:
                        timeout_s = self.config.poll_interval_s
                    self._wake.wait(timeout=timeout_s)

    def _reclaim_active_ledger(self, now_s: float) -> bool:
        """Pop finished dispatches from ``ActiveLedger``, feed online EWMA, and emit trace events."""
        finished = self._kernel.ledger.pop_completed(now_s, self._dag)
        if not finished:
            return False
        for entry in finished:
            dur_ms: float | None = None
            if entry.began_ev is not None and entry.ended_ev is not None:
                dur_ms = device_event_elapsed_ms(entry.began_ev, entry.ended_ev)
            if dur_ms is None:
                dur_ms = (now_s - entry.start_s) * 1000.0
            # Only feed uncontended, capture-free observations into the solo EWMA model.
            captures_now = entry.lane.cudagraphs.stats["captures"] if (
                entry.lane is not None and entry.lane.cudagraphs is not None
            ) else 0
            if (
                self._policy.uses_active_ledger
                and not entry.was_concurrent
                and captures_now == entry.captures_before
                and dur_ms > 0.0
            ):
                self._policy.record_stage_observation(entry.stage, entry.batch_size, dur_ms)
            if entry.batch is not None:
                for req in entry.batch:
                    meta = self._kernel.active_metas.get(req.id)
                    if meta is not None:
                        meta.completed_stages = (*meta.completed_stages, entry.stage)
                        meta.last_stage_done_s = now_s
            if self._trace.enabled:
                extra: dict[str, Any] = {"request_ids": list(entry.request_ids)}
                if (
                    self._trace_anchor_event is not None
                    and self._trace_anchor_host_s is not None
                    and entry.began_ev is not None
                    and entry.ended_ev is not None
                ):
                    dev_start_ms = device_event_elapsed_ms(self._trace_anchor_event, entry.began_ev)
                    dev_end_ms = device_event_elapsed_ms(self._trace_anchor_event, entry.ended_ev)
                    if dev_start_ms is not None and dev_end_ms is not None:
                        extra["device_start_s"] = self._trace_anchor_host_s + dev_start_ms / 1000.0
                        extra["device_end_s"] = self._trace_anchor_host_s + dev_end_ms / 1000.0
                self._trace.record(
                    TraceRecord(
                        kind="gpu_end",
                        ts_s=now_s,
                        request_id=entry.request_ids[0] if entry.request_ids else -1,
                        stage=entry.stage,
                        batch_size=entry.batch_size,
                        partition_id=entry.stream_id,
                        lane_index=entry.lane_index,
                        gpu_duration_ms=round(dur_ms, 4),
                        extra=extra,
                    )
                )
        return True

    def _drain_completions(self) -> bool:
        pending = self._kernel.pending_completions
        if not pending:
            return False
        with self._lock:
            items = list(pending)
            pending.clear()
        for req_id, finish_s, e2e_ms in items:
            meta = self._kernel.active_metas.pop(req_id, None)
            if meta is not None:
                self._policy.record_completion(meta, finish_s)
                if self._trace.enabled:
                    self._trace.record(
                        TraceRecord(
                            kind="complete",
                            ts_s=finish_s,
                            request_id=req_id,
                            robot=meta.robot,
                            deadline_s=meta.deadline_s,
                            extra={"e2e_ms": round(e2e_ms, 4), "budget_ms": round(meta.budget_ms, 4)},
                        )
                    )
        return bool(items)

    def _purge_cancelled_ready(self) -> bool:
        """Drop cancelled requests waiting in any stage's ready queue before policy evaluation."""
        purged = False
        runq = self._kernel.runq
        if not runq.has_ready():
            return False
        for v in self._dag.vertices:
            q = runq.ready[v]
            if not q:
                continue
            cancelled = [r for r in q if r.future.cancelled()]
            if cancelled:
                runq.remove_ready(v, cancelled)
                for req in cancelled:
                    self._cancel_request(req)
                purged = True
        return purged

    def _step(self) -> bool:
        """One unified engine step driving both ``fifo`` and ``realtime`` policies."""
        progressed = False
        now_s = time.perf_counter()
        if self._trace.enabled and self._trace_anchor_event is None:
            self._init_trace_clock()
        if self._track_ledger:
            progressed = self._reclaim_active_ledger(now_s) or progressed
            progressed = self._drain_completions() or progressed
        progressed = self._admit_requests() or progressed
        progressed = self._queue_device_ready() or progressed

        allow_chain_init = self._policy.allow_same_stream_chaining(
            active_count=len(self._admitted),
            waiting_count=len(self._waiting),
            active_ledger_nonempty=bool(self._kernel.ledger),
        )
        progressed = self._kernel.runq.promote_ready(
            now_s,
            self._dag,
            self._kernel.active_metas,
            chain_on_dispatch=self._policy.chain_on_dispatch,
            allow_chain_init=allow_chain_init,
            on_cancel_fn=self._cancel_request,
        ) or progressed
        progressed = self._purge_cancelled_ready() or progressed

        while self._kernel.runq.has_ready():
            now_s = time.perf_counter()
            if self._track_ledger and self._kernel.ledger:
                self._reclaim_active_ledger(now_s)
            self._key_errors.clear()
            cmd = self._policy.decide_dispatch(
                DispatchState(
                    now_s=now_s,
                    ready_by_stage=self._kernel.runq.ready,
                    waiting_dep_by_stage=self._kernel.runq.dep_waiting,
                    free_lane_fn=self._free_lane_index,
                    batch_key_fn=self._safe_batch_key,
                    requests_by_id=self._kernel.active_metas,
                    allowed_batch_sizes=self._batch_sizes_tuple,
                    lane_capacity_by_stage=self._lane_capacity_by_stage,
                    waiting_count=len(self._waiting),
                    device_inflight=self._device_inflight,
                    ledger=self._kernel.ledger,
                )
            )
            if cmd is None:
                break
            self._dispatch_command(cmd, now_s)
            progressed = True
            if self._policy.uses_active_ledger and self._policy.chain_on_dispatch:
                self._kernel.runq.promote_ready(
                    now_s,
                    self._dag,
                    self._kernel.active_metas,
                    chain_on_dispatch=True,
                    allow_chain_init=allow_chain_init,
                    on_cancel_fn=self._cancel_request,
                )
                self._purge_cancelled_ready()
        return progressed

    def _dispatch_command(self, cmd: DispatchCommand, now_s: float) -> None:
        stage = cmd.stage
        batch = list(cmd.requests)
        self._kernel.runq.remove_ready(stage, batch)
        if len(batch) == 1:
            key_exc = self._key_errors.pop(batch[0].id, None)
            if key_exc is not None:
                self._fail_request(batch[0], key_exc)
                return
        lane = self.lanes[stage][cmd.lane_index]
        lane.event = None
        self._execute_stage_batch(stage, lane, batch, cmd_reason=cmd.reason, dispatch_now_s=now_s)

    def _admit_requests(self) -> bool:
        """Admit waiting requests selected by ``self._policy.select_admission_index`` while slots are free."""
        admitted = False
        while True:
            now_s = time.perf_counter()
            with self._lock:
                if not self._waiting:
                    return admitted
                idx = self._policy.select_admission_index(self._waiting, now_s=now_s)
                if idx < 0 or idx >= len(self._waiting):
                    idx = 0
                request = self._waiting[idx]
                if request.future.cancelled():
                    del self._waiting[idx]
                    self._finish_request(request, locked=True)
                    continue
                try:
                    request.handle = self.slots.allocate()
                except PoolExhausted:
                    return admitted
                del self._waiting[idx]
            request.admitted_at = time.perf_counter()
            self._admitted[request.id] = request.admitted_at
            if request.meta is not None:
                request.meta.admitted_s = request.admitted_at
                self._kernel.active_metas[request.id] = request.meta
            stream = self._upload
            stream_context = self._device_module.stream(stream) if stream is not None else contextlib.nullcontext()
            admitted = True
            try:
                with stream_context, span("admit", request=request.id, robot=request.robot):
                    request.inputs = {
                        name: _to_device(value, self.platform.device)
                        for name, value in request.prepared.tensors.items()
                    }
                    if stream is not None:
                        request.inputs_ready = self._device_module.Event(enable_timing=self.stats_sink is not None)
                        request.inputs_ready.record(stream)
            except Exception as exc:  # noqa: BLE001 - only this request fails
                self._fail_request(request, exc)
                continue
            if any(isinstance(value, DeviceImage) for value in request.inputs.values()):
                self._device_inflight += 1
                prio = request.meta.deadline_s if request.meta is not None else request.admitted_at
                self._kernel.ingress.push(prio, request.id, request)
            else:
                self._queue_for_first_stages(request)

    def _queue_for_first_stages(self, request: _Request) -> None:
        request.ready_at = time.perf_counter()
        if request.meta is not None:
            request.meta.ready_s = request.ready_at
            if self._trace.enabled:
                self._trace.record(
                    TraceRecord(
                        kind="ready",
                        ts_s=request.ready_at,
                        request_id=request.id,
                        robot=request.meta.robot,
                        deadline_s=request.meta.deadline_s,
                    )
                )
        self._kernel.runq.enqueue_sources(request, self._dag)

    def _make_decoder(self, max_num_cpu_threads: int) -> DeviceImageDecoder:
        try:
            return DeviceImageDecoder(self.platform.device, max_num_cpu_threads=max_num_cpu_threads)
        except TypeError:
            return DeviceImageDecoder(self.platform.device)

    def _device_images_loop(self) -> None:
        """Decode ``DeviceImage`` inputs on the dedicated stream, coalescing up to ``ingress_decode_max_batch``."""
        self._bind_device()
        stream = self._device_stream
        max_batch = max(1, int(self.config.ingress_decode_max_batch))
        dec_threads = max(1, int(self.config.ingress_decode_threads))
        while True:
            batch = self._kernel.ingress.pop_batch(max_batch)
            if batch is None:
                if self._decoder is not None:
                    try:
                        self._decoder.close()
                    except Exception:  # noqa: BLE001 - shutdown still joins this worker
                        logger.exception("could not release the device image decoder")
                    finally:
                        self._decoder = None
                return

            if len(batch) == 1:
                request = batch[0]
                inputs = error = event = None
                try:
                    if self._decoder is None:
                        self._decoder = self._make_decoder(dec_threads)
                    ctx = self._device_module.stream(stream) if stream is not None else contextlib.nullcontext()
                    with ctx, torch.inference_mode():
                        if stream is not None and request.inputs_ready is not None:
                            stream.wait_event(request.inputs_ready)
                        inputs = self._decoder(request.inputs)
                except Exception as exc:  # noqa: BLE001 - only this request fails
                    error = exc
                if stream is not None:
                    try:
                        event = self._device_module.Event(enable_timing=self.stats_sink is not None)
                        event.record(stream)
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("could not record the device images' completion")
                        event = None
                        if self.platform.is_npu and error is None:
                            error = exc
                with self._lock:
                    self._device_ready.append((request, inputs, event, error))
                    self._wake.notify()
                continue

            # Batched decode path (B >= 2)
            results: list[tuple[_Request, dict | None, Any, BaseException | None]] = []
            try:
                if self._decoder is None:
                    self._decoder = self._make_decoder(dec_threads)
                if not hasattr(self._decoder, "decode_batch"):
                    raise TypeError("decoder does not implement decode_batch")
                ctx = self._device_module.stream(stream) if stream is not None else contextlib.nullcontext()
                with ctx, torch.inference_mode():
                    if stream is not None:
                        for req in batch:
                            if req.inputs_ready is not None:
                                stream.wait_event(req.inputs_ready)
                    decoded_list = self._decoder.decode_batch([req.inputs for req in batch])
                event = None
                if stream is not None:
                    event = self._device_module.Event(enable_timing=self.stats_sink is not None)
                    event.record(stream)
                for req, dec_inputs in zip(batch, decoded_list):
                    results.append((req, dec_inputs, event, None))
            except Exception:  # noqa: BLE001 - fall back to per-request decode to isolate errors
                for req in batch:
                    inputs = error = event = None
                    try:
                        if self._decoder is None:
                            self._decoder = self._make_decoder(dec_threads)
                        ctx = self._device_module.stream(stream) if stream is not None else contextlib.nullcontext()
                        with ctx, torch.inference_mode():
                            if stream is not None and req.inputs_ready is not None:
                                stream.wait_event(req.inputs_ready)
                            inputs = self._decoder(req.inputs)
                    except Exception as exc:  # noqa: BLE001
                        error = exc
                    if stream is not None:
                        try:
                            event = self._device_module.Event(enable_timing=self.stats_sink is not None)
                            event.record(stream)
                        except Exception as exc:  # noqa: BLE001
                            logger.exception("could not record the device images' completion")
                            event = None
                            if self.platform.is_npu and error is None:
                                error = exc
                    results.append((req, inputs, event, error))
            with self._lock:
                self._device_ready.extend(results)
                self._wake.notify()

    def _queue_device_ready(self) -> bool:
        if not self._device_inflight:
            return False
        with self._lock:
            ready, self._device_ready = self._device_ready, []
        for request, inputs, event, error in ready:
            self._device_inflight -= 1
            if error is not None:
                self._fail_request(request, error, after=event)
                continue
            request.inputs, request.inputs_ready = inputs, event
            self._queue_for_first_stages(request)
        return bool(ready)

    def _free_lane_index(self, stage: str) -> int | None:
        """Return the index of the first free lane of ``stage``, or None if every lane is busy."""
        entries = self._kernel.ledger.entries if self._track_ledger else None
        for lane in self.lanes[stage]:
            if entries and f"{stage}_{lane.index}" in entries:
                continue
            if lane.event is None or lane.event.query():
                lane.event = None
                return lane.index
        return None

    def _batch_axis(self, stage: str, name: str) -> int:
        return self._axes[stage].get(name, self.model.batch_axes.get(name, 0))

    def _stage_inputs(self, stage: str, request: _Request) -> dict:
        view = dict(request.inputs)
        for handoff in self._handoff_in[stage]:
            for name in handoff.tensors:
                if name in view:
                    raise ValueError(f"handoff tensor {name!r} shadows a prepared input")
                view[name] = request.outputs[handoff.producer][name]
        return view

    def _sorted_reads_for(self, stage: str) -> tuple[str, ...] | None:
        reads = self._reads.get(stage)
        if reads is None:
            return None
        cached = self._sorted_reads_cache.get(stage)
        n = len(reads)
        if cached is not None and cached[0] == n:
            return cached[1]
        ordered = tuple(sorted(reads))
        self._sorted_reads_cache[stage] = (n, ordered)
        return ordered

    def _batch_key(self, stage: str, view: Mapping[str, Any]):
        """Compatibility key of one request at ``stage`` from a pre-built ``view`` dict."""
        ordered = self._sorted_reads_for(stage)
        if ordered is None:
            return None
        ragged_stage = self._ragged[stage]
        parts = []
        for name in ordered:
            if name not in view:
                parts.append((name, None))
                continue
            value = view[name]
            if torch.is_tensor(value):
                seq = ragged_stage.get(name, (None, None))[1]
                parts.append((name, batching.compat_shape(value, self._batch_axis(stage, name), seq), value.dtype))
            else:
                parts.append((name, repr(value)))
        return tuple(parts)

    def _batch_key_for_request(self, stage: str, request: _Request):
        """Allocation-lean compatibility key directly from ``request.inputs`` and handoff outputs."""
        if type(self)._batch_key is not _ORIG_BATCH_KEY:
            return self._batch_key(stage, self._stage_inputs(stage, request))
        ordered = self._sorted_reads_for(stage)
        if ordered is None:
            return None
        req_inputs = request.inputs
        if req_inputs is None:
            return None
        handoff_src = self._handoff_src[stage]
        ragged_stage = self._ragged[stage]
        parts = []
        for name in ordered:
            prod = handoff_src.get(name)
            if prod is not None:
                if name in req_inputs:
                    raise ValueError(f"handoff tensor {name!r} shadows a prepared input")
                prod_out = request.outputs.get(prod)
                if prod_out is None or name not in prod_out:
                    parts.append((name, None))
                    continue
                value = prod_out[name]
            elif name in req_inputs:
                value = req_inputs[name]
            else:
                parts.append((name, None))
                continue
            if torch.is_tensor(value):
                seq = ragged_stage.get(name, (None, None))[1]
                parts.append((name, batching.compat_shape(value, self._batch_axis(stage, name), seq), value.dtype))
            else:
                parts.append((name, repr(value)))
        return tuple(parts)

    def _safe_batch_key(self, stage: str, request: _Request):
        """Policy-facing key accessor: records head key errors and isolates malformed requests."""
        try:
            return self._batch_key_for_request(stage, request)
        except Exception as exc:  # noqa: BLE001 - fail head on dispatch; leave later candidates untouched
            ready_q = self._kernel.runq.ready.get(stage)
            if ready_q and ready_q[0] is request:
                self._key_errors[request.id] = exc
            return object()

    def _merge(self, stage: str, views: list[dict]) -> dict:
        axes = {name: self._batch_axis(stage, name) for name, value in views[0].items() if torch.is_tensor(value)}
        reads = self._reads.get(stage)
        merged = batching.merge(views, axes, self._ragged[stage], reads=reads)
        for name, (_, seq_axis) in self._ragged[stage].items():
            if len(views) > 1 and len({view[name].shape[seq_axis] for view in views if name in view}) > 1:
                self.stats[f"padded_dispatch_{stage}"] += 1
                break
        return merged

    def _execute_stage_batch(
        self,
        stage: str,
        lane: Lane,
        batch: list[_Request],
        *,
        cmd_reason: str = "",
        dispatch_now_s: float | None = None,
    ) -> None:
        batch_size = len(batch)
        final = stage in self._final_set
        uses_ledger = self._policy.uses_active_ledger
        track_ledger = self._track_ledger
        timed = (
            self.stats_sink is not None
            or self._trace.enabled
            or (uses_ledger and self._profile is None)
        )
        captures_before = lane.cudagraphs.stats["captures"] if lane.cudagraphs is not None else 0
        began = ended = None
        began_at = ended_at = 0.0
        try:
            with lane.use_stream(), torch.inference_mode(), span(
                self._span_names[stage],
                batch_size=batch_size,
                lane=lane.index,
                requests=",".join(str(request.id) for request in batch),
            ):
                with span("wait"):
                    for request in batch:
                        lane.wait(request.inputs_ready)
                        for dependency in self.stages[stage].depends_on:
                            lane.wait(request.events[dependency])
                if timed:
                    began = _timing_event(lane)
                    began_at = time.perf_counter()
                inputs = self._merge(stage, [self._stage_inputs(stage, r) for r in batch])
                if lane.cudagraphs is not None:
                    out = lane.cudagraphs.run(stage, batch_size, inputs)
                else:
                    tracked = _ReadTracker(inputs)
                    stage_batch = StageBatch(stage, batch_size, tracked)
                    stage_batch.out = allocate_outputs(self.model, stage, stage_batch, self.platform.device)
                    self._check_declared(stage, stage_batch.out)
                    self._fns[stage](stage_batch)
                    self._reads.setdefault(stage, set()).update(tracked.names)
                    out = stage_batch.out
                self._check_declared(stage, out)
                if timed:
                    ended = _timing_event(lane)
                    ended_at = time.perf_counter()
                if final:
                    hosts, event = self._copy_to_host(stage, lane, out, batch_size)
                else:
                    for i, request in enumerate(batch):
                        request.outputs[stage] = {
                            name: self._row(stage, name, out[name], i, batch_size).clone()
                            for name in self._handed_off[stage]
                        }
                    event = lane.record()
        except Exception as exc:  # noqa: BLE001
            after = None
            if lane.stream is not None:
                try:
                    if lane.copy_stream is not None:
                        lane.stream.wait_stream(lane.copy_stream)
                    after = lane.event = lane.record()
                except Exception:  # noqa: BLE001
                    logger.exception("could not record the failed dispatch's completion")
            for request in batch:
                self._fail_request(request, exc, after=after)
            raise

        lane.event = event
        self.stats[f"dispatch_{stage}_b{batch_size}"] += 1
        if self.stats_sink is not None:
            timing = (began_at, ended_at, batch_size) if ended is None else (began, ended, batch_size)
            for request in batch:
                request.timing[stage] = timing
        for request in batch:
            request.events[stage] = event
            request.dispatched.add(stage)

        if track_ledger:
            now_s = time.perf_counter() if dispatch_now_s is None else dispatch_now_s
            req_ids = tuple(r.id for r in batch)
            metas = self._kernel.active_metas
            min_dl = min(
                (metas[rid].deadline_s for rid in req_ids if rid in metas),
                default=float("inf"),
            )
            pcls = "urgent" if any(
                rid in metas and metas[rid].priority_class == "urgent" for rid in req_ids
            ) else "normal"
            est_ms = self._dag.duration_ms(stage, batch_size, quantile="p50")
            stream_id = f"{stage}_{lane.index}"
            ad = ActiveDispatch(
                stream_id=stream_id,
                stage=stage,
                lane_index=lane.index,
                start_s=now_s,
                expected_end_s=now_s + est_ms / 1000.0,
                batch_size=batch_size,
                request_ids=req_ids,
                min_deadline_s=min_dl,
                priority_class=pcls,
            )
            self._kernel.ledger.register_dispatch(
                now_s=now_s,
                dag=self._dag,
                dispatch=ad,
                lane=lane,
                batch=batch,
                began_ev=began,
                ended_ev=ended,
                captures_before=captures_before,
            )
            if self._trace.enabled:
                self._trace.record(
                    TraceRecord(
                        kind="dispatch",
                        ts_s=now_s,
                        request_id=req_ids[0] if req_ids else -1,
                        stage=stage,
                        batch_size=batch_size,
                        partition_id=stream_id,
                        lane_index=lane.index,
                        deadline_s=None if min_dl == float("inf") else min_dl,
                        expected_ms=round(est_ms, 4),
                        reason=cmd_reason,
                        extra={"request_ids": list(req_ids)},
                    )
                )

        if final:
            self._completions.put((event, batch, hosts))
            return
        self._kernel.runq.enqueue_dependents(batch, stage, self._dag)

    def _row(self, stage: str, name: str, tensor: torch.Tensor, i: int, batch_size: int) -> torch.Tensor:
        return tensor if batch_size == 1 else tensor.narrow(self._batch_axis(stage, name), i, 1)

    def _copy_to_host(self, stage: str, lane: Lane, out: Mapping[str, torch.Tensor], batch_size: int):
        if lane.copy_stream is None:
            return [self._to_host(stage, out, i, batch_size) for i in range(batch_size)], lane.record()
        ready = lane.record()
        with self._device_module.stream(lane.copy_stream):
            lane.copy_stream.wait_event(ready)
            for value in out.values():
                value.record_stream(lane.copy_stream)
            if batch_size > 1 and all(self._batch_axis(stage, name) == 0 for name in out):
                # Single pinned allocation + single async D2H copy per output tensor across the batch.
                hosts: list[dict[str, torch.Tensor]] = [{} for _ in range(batch_size)]
                for name, value in out.items():
                    hb = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                    hb.copy_(value, non_blocking=True)
                    for i in range(batch_size):
                        hosts[i][name] = hb.narrow(0, i, 1)
            else:
                hosts = [self._to_host(stage, out, i, batch_size) for i in range(batch_size)]
            event = self._device_module.Event()
            event.record(lane.copy_stream)
        return hosts, event

    def _to_host(self, stage: str, out: Mapping[str, torch.Tensor], i: int, batch_size: int) -> dict:
        host = {}
        for name, value in out.items():
            row = self._row(stage, name, value, i, batch_size)
            if self._device_module is not None:
                host_buffer = torch.empty(row.shape, dtype=row.dtype, pin_memory=True)
                host_buffer.copy_(row, non_blocking=True)
                host[name] = host_buffer
            else:
                host[name] = row.clone()
        return host

    def _check_declared(self, stage: str, outputs) -> None:
        missing = self._handed_off[stage] - set(outputs)
        if missing:
            raise ValueError(f"stage {stage!r} does not declare {sorted(missing)}")

    def _reaches(self, upstream: str, stage: str) -> bool:
        pending = list(self.stages[stage].depends_on)
        while pending:
            name = pending.pop()
            if name == upstream:
                return True
            pending.extend(self.stages[name].depends_on)
        return False

    # ----------------------------------------------------------- completer
    def _completion_loop(self) -> None:
        self._bind_device()
        while True:
            item = self._completions.get()
            if item is None:
                return
            event, batch, hosts = item
            try:
                if event is not None:
                    event.synchronize()
            except Exception as exc:  # noqa: BLE001
                for request in batch:
                    self._fail_request(request, exc)
                continue
            for request, host in zip(batch, hosts):
                self._finish_request(request)
                if not request.future.done():
                    request.future.set_result(host)
            sink = self.stats_sink
            if sink is not None:
                for request in batch:
                    stats = self._request_stats(request)
                    if stats is not None:
                        try:
                            sink(stats)
                        except Exception:  # noqa: BLE001
                            logger.exception("the stats sink failed")

    def _request_stats(self, request: _Request) -> RequestStats | None:
        if set(request.timing) != set(self.order):
            return None
        try:
            if request.inputs_ready is None:
                times = {
                    stage: (began - request.ready_at, ended - request.ready_at)
                    for stage, (began, ended, _) in request.timing.items()
                }
            else:
                since = request.inputs_ready.elapsed_time
                times = {
                    stage: (since(began) / 1000, since(ended) / 1000)
                    for stage, (began, ended, _) in request.timing.items()
                }
        except (RuntimeError, ValueError):
            return None
        stages = {}
        for stage, (began, ended) in times.items():
            ready = max((times[upstream][1] for upstream in self.stages[stage].depends_on), default=0.0)
            stages[stage] = StageStats(wait=began - ready, execution=ended - began, batch_size=request.timing[stage][2])
        return RequestStats(admission_wait=request.admitted_at - request.submitted_at, stages=stages)

    def _request_fence(self, request: _Request) -> _CompletionFence | None:
        events = []
        for source in (request.inputs_ready, *request.events.values()):
            if source is None:
                continue
            if isinstance(source, (tuple, list)):
                events.extend(ev for ev in source if ev is not None)
            else:
                events.append(source)
        if not events:
            return None
        return _CompletionFence(self, events[0] if len(events) == 1 else tuple(events))

    def _cancel_request(self, request: _Request) -> None:
        self._finish_request(request, after=self._request_fence(request))

    def _fail_request(self, request: _Request, exc: BaseException, *, after: Any = None) -> None:
        self._finish_request(request, after=after)
        if not request.future.done():
            request.future.set_exception(exc)

    def _finish_request(self, request: _Request, locked: bool = False, after: Any = None) -> None:
        if locked:
            if request.finished:
                return
            request.finished = True
            self._admitted.pop(request.id, None)
            handle = request.handle
            request.handle = None
        else:
            with self._lock:
                if request.finished:
                    return
                request.finished = True
                self._admitted.pop(request.id, None)
                handle = request.handle
                request.handle = None
        if after is not None and not isinstance(after, _CompletionFence):
            after = _CompletionFence(self, after)
        if handle is not None:
            if after is not None:
                self.slots.tensors(handle)["failed_dispatch"] = (
                    request.prepared,
                    request.inputs,
                    dict(request.outputs),
                )
            self.slots.release(handle, after=after)
        request.inputs = None
        request.outputs.clear()
        finish_s = time.perf_counter()
        e2e_start = request.meta.arrival_s if request.meta is not None else request.submitted_at
        e2e_ms = (finish_s - e2e_start) * 1000.0
        if locked:
            if self._track_ledger:
                self._kernel.pending_completions.append((request.id, finish_s, e2e_ms))
            else:
                self._kernel.active_metas.pop(request.id, None)
            self._inflight[request.robot] -= 1
            self._wake.notify()
        else:
            with self._lock:
                if self._track_ledger:
                    self._kernel.pending_completions.append((request.id, finish_s, e2e_ms))
                else:
                    self._kernel.active_metas.pop(request.id, None)
                self._inflight[request.robot] -= 1
                self._wake.notify()


_ORIG_BATCH_KEY = Engine._batch_key
