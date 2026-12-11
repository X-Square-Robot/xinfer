"""Engine core: admission, stage queues, lanes, batching and chained dispatch.

One ``Engine`` serves one device with all stages in the same process
(docs/design.md §6–§9). Three threads:

- the **engine thread** owns admission (up to ``max_running_requests``), the per-stage FIFO queues, batch
  formation and every stage's device submission (uploads, graph replays, events);
- the **completer** waits for final events and resolves the callers' futures;
- the **device-image thread** decodes and resizes the ``DeviceImage`` inputs of the admitted requests that have
  them, on its own stream, so the blocking JPEG decode call never blocks the engine thread.

Scheduling rules (§6.3):

1. *Zero-wait batching*: a dispatch takes the queued compatible requests that
   are already waiting, up to the stage's batch limit, never waiting for more.
2. *Chained dispatch*: a request enters a stage's queue as soon as its
   upstream stages are *dispatched*; its lane waits for them on the GPU. With
   free lanes a request therefore runs vision→prefill→action without host
   round trips; under load the queues fill and requests are pipelined and
   batched.
3. Results are returned when the final stage's event completes.

The same code serves one robot and a fleet; only the lane counts and batch
limits differ.
"""

from __future__ import annotations

import contextlib
import gc
import itertools
import logging
import os
import queue
import threading
import time
from collections import Counter, deque
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

import torch

from xinfer.engine import batching
from xinfer.engine.device_images import DeviceImageDecoder
from xinfer.engine.executor import Lane, _to_device, allocate_outputs
from xinfer.engine.cudagraph import CUDAGraphConfig, LaneCUDAGraphs, _ReadTracker, capture_batch_sizes, warmup_requests
from xinfer.engine.scheduler import (
    ActiveDispatch,
    DispatchKernel,
    RequestMeta,
    ScheduleTrace,
    TaskDAG,
    TraceRecord,
    build_scheduler,
)
from xinfer.engine.slots import PoolExhausted, SlotPool
from xinfer.models.interface import DeviceImage, PreparedRequest, StageBatch, VLAModel
from xinfer.observability.annotate import span
from xinfer.observability.stats import RequestStats, StageStats
from xinfer.platforms.devices import device_module_for
from xinfer.platforms.interface import Platform

logger = logging.getLogger(__name__)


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
    """

    lanes: Mapping[str, int] = field(default_factory=dict)  # per stage, default 1
    max_batch: Mapping[str, int] = field(default_factory=dict)  # per stage, default 1
    max_running_requests: int = 8  # admitted requests in flight
    max_queued_requests: int = 256  # submitted requests waiting for admission
    per_robot_inflight: int = 1  # submitted and unfinished requests per robot
    cudagraphs: CUDAGraphConfig | None = None
    poll_interval_s: float = 0.0002
    stream_priorities: Mapping[str, int] = field(default_factory=dict)
    scheduler: str = "fifo"
    scheduler_config: str | None = None
    scheduler_profile: str | None = None
    default_budget_ms: float = 150.0
    schedule_trace_out: str | None = None
    scheduler_overrides: Mapping[str, Any] | None = None
    model_name: str | None = None
    quantization: str = "bf16"


class AdmitError(RuntimeError):
    """Raised (through the future) when a request is not admitted.

    ``submit`` sets it on the returned future instead of raising it.

    Attributes:
        code: the reason: ``"queue_full"`` (``max_queued_requests`` reached), ``"per_robot_limit"``
            (``per_robot_inflight`` reached for the robot) or ``"stopped"`` (the engine is shutting down).
    """

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code  # "queue_full", "per_robot_limit", "stopped"


class _Request:
    """One submitted request and its per-stage state, managed by the engine and completion threads after admission.

    Attributes:
        id: sequence number assigned by ``submit``.
        robot: robot id given to ``submit``; None is not subject to the per-robot limit.
        prepared: the request's ``PreparedRequest`` (CPU tensors).
        future: resolves to the final-stage outputs on the CPU, or fails with the request's error.
        handle: the request's ``SlotHandle`` while admitted, else None.
        inputs: what the stages read: ``prepared.tensors`` with tensors copied to the device, each ``DeviceImage``
            replaced by its decoded view, and host values as given. Set at admission; for a request with
            ``DeviceImage`` values, the device-image thread replaces it once the views are decoded. None before
            admission and after the request finishes.
        inputs_ready: CUDA event that completes when ``inputs`` are on the device; a lane waits for it on the GPU
            before running any of the request's stages. Recorded after the copies at admission; for a request with
            ``DeviceImage`` values, replaced by one recorded after the decoding. None on the CPU.
        events: ``{stage: event}`` recorded on the lane after each dispatched stage (None on the CPU).
        outputs: ``{stage: {name: tensor}}``: request-owned copies of the request's row of every handed-off output
            of each dispatched non-final stage.
        dispatched: names of the stages already dispatched.
        submitted_at: ``time.perf_counter()`` at submission.
        admitted_at: ``time.perf_counter()`` at admission, or None.
        ready_at: ``time.perf_counter()`` when the request was queued for its first stages (its inputs ready).
        timing: ``{stage: (began, ended, batch size)}`` of the stage's dispatch, with a stats sink: timing events
            after the dispatch's waits and after the stage (host times on the CPU).
    """

    __slots__ = ("id", "robot", "prepared", "future", "handle", "inputs", "inputs_ready", "events", "outputs",
                 "dispatched", "submitted_at", "admitted_at", "ready_at", "timing",
                 "budget_ms", "deadline_s", "priority_class", "meta")

    def __init__(self, request_id, robot, prepared, future, *, budget_ms: float = 150.0,
                 deadline_s: float | None = None, priority_class: str = "normal", meta: RequestMeta | None = None):
        self.id, self.robot, self.prepared, self.future = request_id, robot, prepared, future
        self.handle = self.inputs = self.inputs_ready = None
        self.events: dict[str, Any] = {}
        self.outputs: dict[str, dict] = {}
        self.dispatched: set[str] = set()
        self.submitted_at = time.perf_counter()
        self.admitted_at = None
        self.ready_at = None
        self.timing: dict[str, tuple] = {}
        self.budget_ms = float(budget_ms)
        self.deadline_s = self.submitted_at + self.budget_ms / 1000.0 if deadline_s is None else float(deadline_s)
        self.priority_class = priority_class
        self.meta = meta


def _timing_event(lane):
    """A timing device event recorded on ``lane``'s stream, or None on the CPU."""
    event = lane.make_event(enable_timing=True)
    if event is None:
        return None
    event.record(lane.stream)
    return event


class Engine:
    """Serves one model on one device: admission, per-stage queues and lanes, batching and chained dispatch.

    See the module docstring and docs/engine.md for the threads and scheduling rules. ``submit`` and ``run`` may
    be called from any thread; everything else on the request path runs on the engine and completion threads.

    Attributes:
        model: the served ``VLAModel``.
        platform: the ``Platform`` the lanes run on.
        config: the ``EngineConfig`` in use.
        stages: the model's ``StageGraph``.
        order: stage names in topological order.
        final_stages: stages no other stage depends on; their outputs are a request's result.
        lanes: ``{stage: [Lane, ...]}`` with ``config.lanes`` lanes per stage (default 1).
        slots: admission ``SlotPool`` with ``config.max_running_requests`` slots.
        stats: ``Counter`` written by the engine thread: ``dispatch_<stage>_b<N>`` counts dispatches per batch size and
            ``padded_dispatch_<stage>`` batches whose ragged inputs had different lengths.
    """

    def __init__(self, model: VLAModel, platform: Platform, config: EngineConfig | None = None,
                 *, start: bool = True):
        """Validate the model's handoffs, derive the batch sizes, create the lanes and start the threads.

        Each stage's allowed batch sizes are its ``Capabilities.batch_sizes`` plus 1, up to its ``max_batch``.
        On an accelerator every lane gets its own stream and admission uploads use one separate stream.

        Args:
            model: the model to serve.
            platform: the platform to run on.
            config: engine settings; ``EngineConfig()`` when None.
            start: start the engine and completion threads now; with False, call ``start()`` later.

        Raises:
            ValueError: a handoff names an unknown stage, or its producer is not a direct or transitive dependency
                of its consumer.
            RuntimeError: ``config.cudagraphs`` is set but the platform does not support graph capture.
        """
        if platform.capabilities.execution_model != "cuda-lanes":
            raise ValueError("engine.core.Engine requires execution_model='cuda-lanes'; "
                             f"got {platform.capabilities.execution_model!r} on {platform.name}")
        self.model = model
        self.platform = platform
        self.config = config = config or EngineConfig()
        self._device_module = device_module_for(platform.device)
        self.stages = model.stage_graph
        self.order = [stage.name for stage in self.stages]
        self.final_stages = [stage for stage in self.order if not self.stages.consumers(stage)]
        self._fns = {stage.name: model.stage_fn(stage) for stage in self.stages}
        self._span_names = {stage: f"stage::{stage}" for stage in self.order}  # profilers' stage regions
        names = set(self.order)
        unknown_priorities = set(config.stream_priorities) - names
        if unknown_priorities:
            raise ValueError(f"unknown stage(s) in stream_priorities: {sorted(unknown_priorities)}")
        self._handoff_in: dict[str, list] = {stage: [] for stage in names}
        self._handed_off: dict[str, set[str]] = {stage: set() for stage in names}
        self._axes: dict[str, dict[str, int]] = {stage: {} for stage in names}  # stage -> tensor -> batch axis
        for handoff in model.handoffs:
            if handoff.producer not in names or handoff.consumer not in names:
                raise ValueError(f"handoff {handoff.producer}->{handoff.consumer} names an unknown stage")
            if not self._reaches(handoff.producer, handoff.consumer):
                raise ValueError(f"handoff {handoff.producer}->{handoff.consumer} is not along a stage dependency")
            self._handoff_in[handoff.consumer].append(handoff)
            self._handed_off[handoff.producer].update(handoff.tensors)
            for tensor_name, spec in handoff.tensors.items():
                self._axes[handoff.consumer][tensor_name] = spec.batch_axis
                self._axes[handoff.producer][tensor_name] = spec.batch_axis
        self._ragged = {stage: batching.ragged_inputs(model, stage) for stage in names}

        capabilities = model.capabilities()
        self._batch_sizes = {}
        for stage in self.order:
            allowed = sorted(set(capabilities.batch_sizes.get(stage, (1,))) | {1})
            limit = config.max_batch.get(stage, 1)
            self._batch_sizes[stage] = [b for b in allowed if b <= limit]

        if config.cudagraphs is not None and not platform.capabilities.cudagraphs:
            raise RuntimeError(f"platform {platform.name} does not support graph capture")
        self._reads: dict[str, set[str]] = {}
        self._is_realtime = str(config.scheduler).lower() != "fifo"
        model_label = config.model_name or getattr(model, "name", type(model).__name__).lower()
        cfg_path = config.scheduler_config if config.scheduler_config is not None else config.scheduler_profile
        self._scheduler, self._dag = build_scheduler(
            config.scheduler, stage_graph=self.stages, model_name=model_label, quantization=config.quantization,
            config_path=cfg_path, default_budget_ms=config.default_budget_ms, overrides=config.scheduler_overrides,
        )
        self._rt_kernel: DispatchKernel | None = None
        if self._is_realtime:
            self._dag = self._dag or TaskDAG(self.stages)
            self._dag.bind_stage_graph(self.stages)
            self._rt_kernel = DispatchKernel(self._dag)
        trace_path = config.schedule_trace_out or os.environ.get("XINFER_SCHEDULE_TRACE_OUT") or None
        self._trace = ScheduleTrace(trace_path, enabled=trace_path is not None)
        self._in_warmup = self._in_engine_loop = self._gc_frozen = False
        self._gpu_clock_anchor_ev: Any = None
        self._gpu_clock_anchor_s: float = 0.0
        prio_bounds = platform.capabilities.stream_priority_range or (0, 0)
        sched_cfg = getattr(self._scheduler, "config", None)
        rt_ser = bool(self._is_realtime and getattr(sched_cfg, "enable_serialization", True))

        self.lanes: dict[str, list[Lane]] = {}
        for stage in self.order:
            n_lanes = config.lanes.get(stage, 2 if rt_ser else 1)
            if stage in config.stream_priorities:
                stage_prio = config.stream_priorities[stage]
            elif self._is_realtime and self._dag is not None and platform.capabilities.stream_priorities:
                stage_prio = max(prio_bounds[0], min(prio_bounds[1], self._dag.stream_priority(stage)))
            else:
                stage_prio = 0
            lanes = []
            for i in range(n_lanes):
                lane = Lane(stage, i, platform, priority=stage_prio)
                lane.event = None
                if config.cudagraphs is not None:
                    lane.cudagraphs = LaneCUDAGraphs(model, lane.stream, platform.device, config.cudagraphs,
                                                     self._reads)
                lanes.append(lane)
            self.lanes[stage] = lanes
        if self._device_module is not None:
            for stage in self.final_stages:
                for lane in self.lanes[stage]:
                    lane.copy_stream = self._device_module.Stream(device=platform.device)
        self._upload = self._device_module.Stream(device=platform.device) if self._device_module else None

        self.slots = SlotPool(config.max_running_requests)
        self._queues = {stage: deque() for stage in self.order}
        self._waiting: deque[_Request] = deque()
        self._pending_arrivals: list[RequestMeta] = []
        self._pending_disconnects: list[tuple[str, float]] = []
        self._inflight: Counter = Counter()
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._completions: queue.Queue = queue.Queue()
        self._request_ids = itertools.count()
        self._stopping = False
        self.stats = Counter()
        # Called on the completer thread with each completed request's RequestStats (xinfer.observability.stats), or
        # None; xinfer-serve sets it after the warmup to record its metrics.
        self.stats_sink = None
        self._admitted: dict[int, float] = {}  # request id -> admission time, until the request finishes
        self._engine_thread = threading.Thread(target=self._run_engine_loop, name="xinfer-engine", daemon=True)
        self._completer = threading.Thread(target=self._completion_loop, name="xinfer-completer", daemon=True)
        # DeviceImage inputs are decoded off the engine thread: on one thread (the platform's decoder keeps state and
        # is called from that thread only) with its own stream and a decoder created on first use. Requests in it are
        # counted in _device_inflight (engine thread only) and come back through _device_ready.
        self._device_stream = (self._device_module.Stream(device=platform.device)
                               if platform.is_cuda or platform.capabilities.device_images else None)
        self._decoder = None
        self._device_requests: queue.Queue = queue.Queue()
        self._device_ready: list = []
        self._device_inflight = 0
        hw_dec = self._dag.hardware.ingress_decode if self._dag is not None else None
        self._rt_decode = bool(self._is_realtime and (hw_dec is None or hw_dec.enabled))
        self._device_thread = threading.Thread(target=self._device_images_loop, name="xinfer-device-images",
                                               daemon=True)
        if start:
            self.start()

    def start(self) -> None:
        """Start the engine, completion and device-image threads (done by the constructor by default).

        Call it once, and only for an engine built with `start=False`. Each thread binds the device it uses when
        it starts, so a worker created late still runs on the same device as the engine.
        """
        self._engine_thread.start()
        self._completer.start()
        self._device_thread.start()

    # ------------------------------------------------------------- public
    def submit(self, prepared: PreparedRequest, robot: Any = None, *,
               arrival_s: float | None = None, budget_ms: float | None = None) -> Future:
        """Queue one request; the future resolves to its final outputs on the CPU.

        Thread-safe and non-blocking. A rejected request is reported through the future, which then already holds
        an ``AdmitError``; nothing is raised. Cancelling the future drops the request at its next admission or
        dispatch step.

        Args:
            prepared: the request's CPU inputs; ``prepared.tensors`` is uploaded to the device at admission.
            robot: hashable robot id for the ``per_robot_inflight`` limit; None is not limited.

        Returns:
            A ``Future`` resolving to ``{name: tensor}`` with every output of the final stage for this request: the
            request's row along each output's batch axis, on the CPU (in pinned memory on CUDA). It fails with
            ``AdmitError`` (``"stopped"``, ``"per_robot_limit"`` or ``"queue_full"``) if the request is not
            accepted, or with the exception raised while dispatching it.
        """
        future: Future = Future()
        with self._lock:
            if self._stopping:
                future.set_exception(AdmitError("stopped"))
            elif robot is not None and self._inflight[robot] >= self.config.per_robot_inflight:
                future.set_exception(AdmitError("per_robot_limit"))
            elif len(self._waiting) >= self.config.max_queued_requests:
                future.set_exception(AdmitError("queue_full"))
            else:
                self._inflight[robot] += 1
                req_id = next(self._request_ids)
                now_s = time.perf_counter() if arrival_s is None else float(arrival_s)
                eff_budget = float(self.config.default_budget_ms) if budget_ms is None else max(1.0, float(budget_ms))
                dl_s = now_s + eff_budget / 1000.0
                p_cls = self._scheduler.classify_budget(eff_budget)
                meta = RequestMeta(req_id, None if robot is None else str(robot), now_s, eff_budget, dl_s,
                                   explicit_budget=budget_ms is not None, priority_class=p_cls)
                req = _Request(req_id, robot, prepared, future, budget_ms=eff_budget, deadline_s=dl_s,
                               priority_class=p_cls, meta=meta)
                self._waiting.append(req)
                if self._is_realtime:
                    self._pending_arrivals.append(meta)
                self._wake.notify()
        return future

    def disconnect_robot(self, robot: Any, *, disconnected_at: float | None = None) -> None:
        """Evict per-robot periodic forecaster state when a robot disconnects."""
        if not self._is_realtime or robot is None:
            return
        ts = time.perf_counter() if disconnected_at is None else float(disconnected_at)
        with self._lock:
            self._pending_disconnects.append((str(robot), ts))
            self._wake.notify()

    def run(self, prepared: PreparedRequest) -> dict:
        """Submit one request and wait for it.

        Blocks the calling thread. No robot id is passed, so the per-robot limit does not apply.

        Args:
            prepared: the request's CPU inputs.

        Returns:
            The request's final-stage outputs, as described in ``submit``.

        Raises:
            AdmitError: the request was not accepted (``"stopped"`` or ``"queue_full"``).
            Exception: whatever its stage dispatch raised.
        """
        return self.submit(prepared).result()

    def warmup(self, requests) -> list[dict]:
        """Capture the CUDA graphs of representative requests, at every shape bucket, on every lane and batch size.

        Each request is expanded using ``model.shape_buckets()`` and ``model.pad``, one variant per shape requests
        like it can take, so one request of each kind is enough. Each variant runs alone, at batch size 1 on the
        first lane of every stage; ``capture_batch_sizes`` then captures the same inputs on every lane at every
        allowed batch size. Call it before serving traffic: those captures run on the calling thread. Finishing
        the warmup calls ``finish_warmup()`` on every lane's graphs, so shapes not seen yet follow
        ``CUDAGraphConfig.on_miss_after_warmup``. Without CUDA graphs the variants just run. With them, the time,
        the graphs kept per stage, the capture time and the device memory reserved afterwards are logged.

        Args:
            requests: iterable of ``PreparedRequest``.

        Returns:
            Each request's final-stage outputs (see ``submit``), from its first variant, in order.

        Raises:
            Exception: whatever a warmup request raised (see ``run``); the warmup is then not finished.
        """
        started = time.perf_counter()
        graphs = self.config.cudagraphs is not None
        outputs, variants = [], 0
        self._in_warmup = True
        try:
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
            if graphs:
                stats = self.cudagraph_stats()
                logger.info("warmup: %d request variants in %.1f s; graphs kept %s, captured in %.1f s; device memory "
                            "reserved %.2f GiB", variants, time.perf_counter() - started,
                            {stage: counters["graphs"] for stage, counters in stats.items()},
                            sum(counters["capture_ms"] for counters in stats.values()) / 1000,
                            self._device_module.memory_reserved(self.platform.device) / 2 ** 30)
            sched_cfg = getattr(self._scheduler, "config", None)
            if self._is_realtime and getattr(sched_cfg, "enable_gc_freeze", True) and hasattr(gc, "freeze"):
                gc.collect()
                gc.freeze()
                self._gc_frozen = True
            is_cuda = self._device_module is not None and torch.device(self.platform.device).type == "cuda"
            if self._trace.enabled and is_cuda:
                self._device_module.synchronize(self.platform.device)
                anchor_s = self._upload or (self.lanes[self.order[0]][0].stream if self.order else None)
                if anchor_s is not None:
                    ev = self._device_module.Event(enable_timing=True)
                    ev.record(anchor_s)
                    ev.synchronize()
                    self._gpu_clock_anchor_ev, self._gpu_clock_anchor_s = ev, time.perf_counter()
            return outputs
        finally:
            self._in_warmup = False

    def cudagraph_stats(self) -> dict:
        """Per-stage CUDA graph counters, summed over the stage's lanes (read without locking: a snapshot).

        Returns:
            ``{stage: {"captures", "captures_after_warmup", "replays", "eager", "evictions", "capture_ms", "graphs"}}``,
            where ``graphs`` is the number of graphs currently kept (see ``LaneCUDAGraphs.stats``); empty without
            CUDA graphs.
        """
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
        """Why the engine can no longer serve, or None while it can: its engine, completion or device-image thread
        has stopped, the device reports a sticky error (after which every CUDA call fails), or, with
        ``hang_timeout``, an admitted request has not finished within that many seconds.

        Meant for a supervisor polling a started engine; after ``shutdown`` the threads are stopped too.
        """
        for thread in (self._engine_thread, self._completer, self._device_thread):
            if not thread.is_alive():
                return f"{thread.name} thread stopped"
        if self.platform.is_cuda:
            try:
                torch.cuda.default_stream(self.platform.device).query()  # does not wait; raises a sticky error
            except RuntimeError as exc:
                return f"device error: {exc}"
        oldest = min(self._admitted.values(), default=None)
        if hang_timeout and oldest is not None and time.perf_counter() - oldest > hang_timeout:
            return f"no progress: a request admitted {time.perf_counter() - oldest:.1f} s ago has not finished"
        return None

    def shutdown(self) -> None:
        """Stop the engine, completion and device-image threads, then release CUDA graphs and their pools.

        Call it before interpreter teardown: CUDA objects must not outlive the CUDA context.

        New submissions fail with ``AdmitError("stopped")``. The engine thread still admits and dispatches every request
        already accepted and the completer resolves them, so this blocks until they are finished. Then the lanes'
        graphs are dropped, the device is synchronized and unused cached device memory is released. The engine
        cannot be started again.
        """
        with self._lock:
            self._stopping = True
            self._wake.notify()
        if self._engine_thread.is_alive():
            self._engine_thread.join()
        if self._completer.is_alive():
            self._completions.put(None)
            self._completer.join()
        if self._device_thread.is_alive():
            if self._rt_decode and self._rt_kernel is not None:
                self._rt_kernel.ingress.close()
            else:
                self._device_requests.put(None)
            self._device_thread.join()
        if self._is_realtime:
            self._drain_rt_bookkeeping()
        if self._trace.enabled:
            self._trace.flush()
        for lanes in self.lanes.values():
            for lane in lanes:
                lane.cudagraphs = None
        if self._gc_frozen and hasattr(gc, "unfreeze"):
            gc.unfreeze()
            self._gc_frozen = False
        self._gpu_clock_anchor_ev = None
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
        """Bind this thread to the engine's device; a no-op where the runtime does not need it.

        TorchNPU keeps a current device per thread, so a worker that creates events or launches work has to set it
        itself. Called at the top of each worker, before it touches the device.
        """
        if self.platform.is_npu:
            self._device_module.set_device(self.platform.device)

    def _run_engine_loop(self) -> None:
        """Engine thread body: repeat ``_step`` until shutdown has drained the waiting, decoding and queued requests.

        An exception from ``_step`` is logged and the loop goes on (a failing dispatch has already failed its
        requests' futures). After a pass without progress the thread sleeps on ``_wake`` for up to
        ``poll_interval_s``, also while requests wait for a slot: ``submit`` and finishing requests (which releases
        their slots) wake it, and the timeout lets it poll the busy lanes' events.
        """
        self._bind_device()
        self._in_engine_loop = True
        try:
            with torch.inference_mode():
                while True:
                    try:
                        progressed = self._step_realtime() if self._is_realtime else self._step()
                    except Exception:  # noqa: BLE001 - keep serving; the failing batch got the error
                        logger.exception("engine step failed")
                        progressed = True
                    with self._lock:
                        drained_rt = self._rt_kernel is None or self._rt_kernel.is_drained()
                        if (self._stopping and not self._waiting and not self._device_inflight
                                and not any(self._queues.values()) and drained_rt):
                            return
                        if not progressed:
                            if self._is_realtime and self._rt_kernel is not None:
                                now_s = time.perf_counter()
                                wait_s = self._rt_kernel.wakeup.compute_timeout_s(
                                    now_s, self.config.poll_interval_s, self._rt_kernel.ledger,
                                    self._scheduler.next_wakeup_hint_s(now_s),
                                    has_admitted=bool(self._admitted), has_pending=self._rt_kernel.runq.has_pending(),
                                )
                            else:
                                wait_s = self.config.poll_interval_s
                            self._wake.wait(timeout=wait_s)
        finally:
            self._in_engine_loop = False

    def _drain_rt_bookkeeping(self) -> None:
        if self._rt_kernel is None:
            return
        with self._lock:
            arrivals, self._pending_arrivals = self._pending_arrivals, []
            disconnects, self._pending_disconnects = self._pending_disconnects, []
            completions = list(self._rt_kernel.pending_completions)
            self._rt_kernel.pending_completions.clear()
        for robot, _ in disconnects:
            self._scheduler.record_disconnect(robot)
        completed_ids = {cid for cid, _, _ in completions}
        for meta in arrivals:
            if not self._in_warmup:
                self._scheduler.record_arrival(meta, meta.arrival_s)
                if self._trace.enabled:
                    self._trace.record(TraceRecord("arrive", meta.arrival_s, meta.request_id, robot=meta.robot,
                                                   deadline_s=meta.deadline_s, reason=meta.priority_class,
                                                   extra={"budget_ms": meta.budget_ms}))
            if meta.request_id not in completed_ids:
                self._rt_kernel.active_metas[meta.request_id] = meta
        for req_id, finish_s, e2e_ms in completions:
            meta = self._rt_kernel.active_metas.pop(req_id, None)
            if meta is not None and not self._in_warmup:
                self._scheduler.record_completion(meta, finish_s)
                if self._trace.enabled:
                    self._trace.record(TraceRecord("complete", finish_s, req_id, robot=meta.robot,
                                                   gpu_duration_ms=e2e_ms, deadline_s=meta.deadline_s,
                                                   slack_ms=(meta.deadline_s - finish_s) * 1000.0))

    def _compatible_batch(self, stage: str, req_a: _Request, req_b: _Request) -> bool:
        if req_a.future.cancelled() or req_b.future.cancelled():
            return False
        try:
            key_a = self._batch_key(stage, self._stage_inputs(stage, req_a))
            return key_a is not None and self._batch_key(stage, self._stage_inputs(stage, req_b)) == key_a
        except Exception:  # noqa: BLE001
            return False

    def _step_realtime(self) -> bool:
        """RTOS dispatch step: reclaim completed dispatches, promote ready vertices, invoke policy."""
        assert self._rt_kernel is not None and self._dag is not None
        kernel, dag = self._rt_kernel, self._dag
        self._drain_rt_bookkeeping()
        progressed = self._admit_requests()
        progressed = self._queue_device_ready() or progressed

        now_s = time.perf_counter()
        is_cuda = self._device_module is not None and torch.device(self.platform.device).type == "cuda"
        for entry in kernel.ledger.pop_completed(now_s, dag):
            act, lane, batch = entry.dispatch, entry.lane, entry.batch or []
            if lane is not None and lane.event is not None:
                kernel.last_stream_events[act.stream_id] = lane.event
                lane.event = None
            began, ended = entry.began_ev, entry.ended_ev
            try:
                dur_ms = (
                    float(began.elapsed_time(ended)) if (is_cuda and began is not None and ended is not None)
                    else (float(ended) - float(began)) * 1000.0 if (began is not None and ended is not None)
                    else (now_s - act.start_s) * 1000.0
                )
            except (RuntimeError, ValueError):
                dur_ms = (now_s - act.start_s) * 1000.0
            caps_after = lane.cudagraphs.stats["captures_after_warmup"] if (lane and lane.cudagraphs) else 0
            if not self._in_warmup and caps_after == entry.captures_before and not entry.was_concurrent:
                self._scheduler.record_stage_observation(act.stage, act.batch_size, dur_ms)
            for req in batch:
                meta = kernel.active_metas.get(req.id)
                if meta is not None and act.stage not in meta.completed_stages:
                    meta.completed_stages = meta.completed_stages + (act.stage,)
                    meta.last_stage_done_s = now_s
            if self._trace.enabled and not self._in_warmup:
                end_ts_s, extra_gpu = now_s, {}
                if is_cuda and ended is not None and self._gpu_clock_anchor_ev is not None:
                    try:
                        delta_s = float(self._gpu_clock_anchor_ev.elapsed_time(ended)) / 1000.0
                        end_ts_s = self._gpu_clock_anchor_s + delta_s
                        extra_gpu = {"gpu_start_s": end_ts_s - dur_ms / 1000.0, "gpu_end_s": end_ts_s}
                    except (RuntimeError, ValueError):
                        end_ts_s = now_s
                for req in batch:
                    self._trace.record(TraceRecord("gpu_end", end_ts_s, req.id,
                                                   robot=None if req.robot is None else str(req.robot),
                                                   stage=act.stage, batch_size=act.batch_size,
                                                   partition_id=act.stream_id, lane_index=act.lane_index,
                                                   gpu_duration_ms=dur_ms, extra=extra_gpu))
            progressed = True

        chain_on_dispatch = bool(getattr(getattr(self._scheduler, "config", None), "enable_serialization", True))
        max_batch_map = {s: max(self._batch_sizes[s]) for s in self.order}
        lane_caps = {s: len(lanes) for s, lanes in self.lanes.items()}

        while True:
            now_s = time.perf_counter()
            active_map = kernel.ledger.active_dispatches()
            allow_chain_init = (
                self._scheduler.allow_same_stream_chaining(
                    active_count=len(kernel.active_metas), waiting_count=len(self._waiting),
                    active_dispatches=active_map,
                )
                and not active_map
            )
            if kernel.runq.promote_ready(
                now_s, dag, kernel.active_metas, chain_on_dispatch=chain_on_dispatch,
                allow_chain_init=allow_chain_init, on_cancel_fn=self._finish_request,
            ):
                progressed = True
            if not any(kernel.runq.ready.values()):
                break
            free_lanes = {}
            for st, lanes in self.lanes.items():
                free_lane = self._free_lane(st)
                free_lanes[st] = free_lane.index if free_lane is not None else None
            cmd = self._scheduler.decide_dispatch(
                now_s=now_s, ready_by_stage=kernel.runq.ready,
                waiting_dep_by_stage={k: list(v) for k, v in kernel.runq.dep_waiting.items()},
                active_dispatches=active_map, free_lanes=free_lanes, compatible_batch_fn=self._compatible_batch,
                max_batch_by_stage=max_batch_map, requests_by_id=kernel.active_metas, waiting_count=len(self._waiting),
                allowed_batch_sizes=self._batch_sizes, device_inflight=self._device_inflight,
                lane_capacity_by_stage=lane_caps, ledger=kernel.ledger,
            )
            if cmd is None:
                break
            batch = [r for r in cmd.requests if not r.future.cancelled()]
            kernel.runq.remove_ready(cmd.stage, cmd.requests)
            for r in cmd.requests:
                if r.future.cancelled():
                    self._finish_request(r)
            if not batch:
                progressed = True
                continue
            allowed = self._batch_sizes[cmd.stage]
            if len(batch) not in allowed:
                keep_b = max(b for b in allowed if b <= len(batch))
                kernel.runq.prepend_ready(cmd.stage, batch[keep_b:])
                batch = batch[:keep_b]
            lane = self.lanes[cmd.stage][cmd.lane_index]
            caps_before = lane.cudagraphs.stats["captures_after_warmup"] if lane.cudagraphs is not None else 0
            self._execute_stage_batch(cmd.stage, lane, batch)
            if lane.event is not None:
                kernel.last_stream_events[cmd.stream_id] = lane.event
            began_val, ended_val = batch[0].timing[cmd.stage][:2] if cmd.stage in batch[0].timing else (now_s, None)
            dur_ms = (cmd.expected_duration_ms if cmd.expected_duration_ms > 0.0
                      else dag.duration_ms(cmd.stage, len(batch), quantile="p50"))
            deps, bids = dag.in_edges(cmd.stage), {r.id for r in batch}
            dep_end_s = max([now_s] + [
                e.dispatch.expected_end_s for e in kernel.ledger.entries.values()
                if e.dispatch.stage in deps and any(rid in bids for rid in e.dispatch.request_ids)
            ])
            p_cls = "urgent" if any(r.priority_class == "urgent" for r in batch) else batch[0].priority_class
            act = ActiveDispatch(cmd.stream_id, cmd.stage, lane.index, dep_end_s, dep_end_s + dur_ms / 1000.0,
                                 len(batch), tuple(r.id for r in batch), min(r.deadline_s for r in batch), p_cls)
            kernel.ledger.register_dispatch(now_s=now_s, dag=dag, dispatch=act, lane=lane, batch=batch,
                                            began_ev=began_val, ended_ev=ended_val, captures_before=caps_before)
            if self._trace.enabled and not self._in_warmup:
                for r in batch:
                    self._trace.record(TraceRecord("dispatch", now_s, r.id,
                                                   robot=None if r.robot is None else str(r.robot),
                                                   stage=cmd.stage, batch_size=len(batch), partition_id=cmd.stream_id,
                                                   lane_index=lane.index, deadline_s=r.deadline_s,
                                                   slack_ms=(r.deadline_s - now_s) * 1000.0, expected_ms=dur_ms,
                                                   reason=cmd.reason))
            progressed = True
        return progressed

    def _step(self) -> bool:
        """One engine step: admit what fits, then submit stage batches from the last stage to the first.

        Serving downstream stages first drains the pipeline before upstream stages add work. Each stage keeps
        dispatching batches while it has queued requests and a free lane.

        Returns:
            True if a request was admitted or a batch was dispatched.
        """
        progressed = self._admit_requests()
        progressed = self._queue_device_ready() or progressed
        for stage in reversed(self.order):  # downstream first drains the pipeline
            stage_queue = self._queues[stage]
            while stage_queue:
                lane = self._free_lane(stage)
                if lane is None:
                    break
                batch = self._select_batch(stage)
                if batch:
                    self._execute_stage_batch(stage, lane, batch)
                    progressed = True
        return progressed

    def _admit_requests(self) -> bool:
        """Admit waiting requests in FIFO order while slots are free (engine thread).

        For each admitted request: allocate a slot, upload ``prepared.tensors`` to the device (with CUDA on the
        upload stream, CPU tensors pinned first; ``DeviceImage`` values stay as they are) and record
        ``request.inputs_ready`` (inside ``span("admit", request=<id>, robot=<robot>)``), then hand the request to the
        device-image thread if it has ``DeviceImage`` values, else append it to the queue of every stage without
        dependencies. A request whose upload raises fails with
        that exception. A cancelled request at the head is finished and dropped. Admission stops at the first request
        that gets no slot, so later requests never overtake it.

        Returns:
            True if at least one request was admitted (or failed at its upload).
        """
        admitted = False
        while True:
            with self._lock:
                if not self._waiting:
                    return admitted
                idx = (self._scheduler.select_admission_index(list(self._waiting), now_s=time.perf_counter())
                       if self._is_realtime else 0)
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
            if request.meta is not None:
                request.meta.admitted_s = request.admitted_at
                request.deadline_s = request.meta.deadline_s
                request.budget_ms = request.meta.budget_ms
                request.priority_class = request.meta.priority_class
            self._admitted[request.id] = request.admitted_at
            stream = self._upload
            stream_context = self._device_module.stream(stream) if stream is not None else contextlib.nullcontext()
            admitted = True
            try:
                with stream_context, span("admit", request=request.id, robot=request.robot):
                    request.inputs = {name: _to_device(value, self.platform.device)
                                      for name, value in request.prepared.tensors.items()}
                    if stream is not None:
                        request.inputs_ready = self._device_module.Event(enable_timing=self.stats_sink is not None)
                        request.inputs_ready.record(stream)
            except Exception as exc:  # noqa: BLE001 - only this request fails
                self._fail_request(request, exc)
                continue
            if any(isinstance(value, DeviceImage) for value in request.inputs.values()):
                self._device_inflight += 1
                if self._rt_decode and self._rt_kernel is not None:
                    self._rt_kernel.ingress.push(request.deadline_s, request.id, request)
                else:
                    self._device_requests.put(request)
            else:
                self._queue_for_first_stages(request)

    def _queue_for_first_stages(self, request: _Request) -> None:
        """Append ``request`` to the queue of every stage without dependencies (engine thread)."""
        request.ready_at = time.perf_counter()
        if request.meta is not None:
            request.meta.ready_s = request.ready_at
        if self._trace.enabled and not self._in_warmup:
            self._trace.record(TraceRecord("ready", request.ready_at, request.id,
                                           robot=None if request.robot is None else str(request.robot),
                                           deadline_s=request.deadline_s))
        if self._is_realtime and self._rt_kernel is not None and self._dag is not None:
            self._rt_kernel.runq.enqueue_sources(request, self._dag)
        else:
            for stage in self.order:
                if not self.stages[stage].depends_on:
                    self._queues[stage].append(request)

    def _device_images_loop(self) -> None:
        """Device-image thread body: turn each handed-over request's ``DeviceImage`` values into views, in admission
        order.

        The ``DeviceImageDecoder`` is created on first use. If initialization raises, the request fails and the next
        one tries again. The work runs on the thread's stream after the request's upload, and an event recorded
        after it becomes the request's ``inputs_ready`` event, which the lanes wait for on the device. The result,
        or the exception it raised, goes to ``_device_ready`` and the
        engine thread is woken. The views are held by the request until it finishes, after its final stage, so no
        stage reads freed memory. ``None`` closes the decoder on its owning thread and ends the loop.
        """
        self._bind_device()
        stream = self._device_stream
        dec_cfg = self._dag.hardware.ingress_decode if (self._rt_decode and self._dag is not None) else None
        max_batch = max(1, int(dec_cfg.max_batch_size)) if dec_cfg is not None else 1
        dec_threads = int(dec_cfg.worker_threads) if dec_cfg is not None else 2

        def _ensure_decoder() -> None:
            if self._decoder is None:
                try:
                    self._decoder = (
                        DeviceImageDecoder(self.platform.device, max_num_cpu_threads=dec_threads)
                        if dec_threads != 2 else DeviceImageDecoder(self.platform.device)
                    )
                except TypeError:
                    self._decoder = DeviceImageDecoder(self.platform.device)

        def _close_decoder() -> None:
            if self._decoder is not None:
                try:
                    self._decoder.close()
                except Exception:  # noqa: BLE001 - shutdown still joins this worker
                    logger.exception("could not release the device image decoder")
                finally:
                    self._decoder = None

        def _decode_one(req: _Request):
            inp = ev = err = None
            try:
                _ensure_decoder()
                ctx = self._device_module.stream(stream) if stream is not None else contextlib.nullcontext()
                with ctx, torch.inference_mode():
                    if stream is not None and req.inputs_ready is not None:
                        stream.wait_event(req.inputs_ready)
                    inp = self._decoder(req.inputs)
            except Exception as exc:  # noqa: BLE001 - only this request fails
                err = exc
            if stream is not None:
                try:
                    ev = self._device_module.Event(enable_timing=self.stats_sink is not None)
                    ev.record(stream)
                except Exception as exc:  # noqa: BLE001 - report a device error, keep the worker alive
                    logger.exception("could not record the device images' completion")
                    ev = None
                    if self.platform.is_npu and err is None:
                        err = exc
            return req, inp, ev, err

        while True:
            if self._rt_decode and self._rt_kernel is not None:
                batch_reqs = self._rt_kernel.ingress.pop_batch(max_batch)
                if batch_reqs is None:
                    _close_decoder()
                    return
            else:
                req = self._device_requests.get()
                if req is None:
                    _close_decoder()
                    return
                batch_reqs = [req]
            if len(batch_reqs) == 1:
                results = [_decode_one(batch_reqs[0])]
            else:
                try:
                    _ensure_decoder()
                    ctx = self._device_module.stream(stream) if stream is not None else contextlib.nullcontext()
                    with ctx, torch.inference_mode():
                        if stream is not None:
                            for r in batch_reqs:
                                if r.inputs_ready is not None:
                                    stream.wait_event(r.inputs_ready)
                        inputs_list = self._decoder.decode_batch([r.inputs for r in batch_reqs])
                    ev = err_ev = None
                    if stream is not None:
                        try:
                            ev = self._device_module.Event(enable_timing=self.stats_sink is not None)
                            ev.record(stream)
                        except Exception as exc:  # noqa: BLE001
                            logger.exception("could not record the device images' completion")
                            ev = None
                            if self.platform.is_npu:
                                err_ev = exc
                    results = [(r, inp, ev, err_ev) for r, inp in zip(batch_reqs, inputs_list)]
                except Exception:  # noqa: BLE001 - isolate bad request per item
                    results = [_decode_one(r) for r in batch_reqs]
            with self._lock:
                self._device_ready.extend(results)
                self._wake.notify()

    def _queue_device_ready(self) -> bool:
        """Queue the requests whose views are ready for their first stages; fail those whose decoding raised.

        Engine thread. A failed request's tensors are held until the device-image event, after its enqueued work.

        Returns:
            True if any request came back from the device-image thread.
        """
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

    def _free_lane(self, stage: str):
        """Return the first free lane of ``stage`` with its event cleared, or None if every lane is busy.

        A lane is free when it has no dispatch event or its event has completed (polled with ``query()``).
        """
        for lane in self.lanes[stage]:
            if lane.event is None or lane.event.query():
                lane.event = None
                return lane
        return None

    def _batch_axis(self, stage: str, name: str) -> int:
        """Batch axis of tensor ``name`` at ``stage``: handoff ``TensorSpec``, else ``model.batch_axes``, else 0."""
        return self._axes[stage].get(name, self.model.batch_axes.get(name, 0))

    def _stage_inputs(self, stage: str, request: _Request) -> dict:
        """One request's inputs at ``stage``: its device inputs plus the handoff tensors from its producers.

        Args:
            stage: stage name.
            request: an admitted request whose producer stages have been dispatched.

        Returns:
            A new dict: ``request.inputs`` plus, for every handoff into ``stage``, the producer's request-owned output
            tensors (``request.outputs[producer][name]``).

        Raises:
            ValueError: a handoff tensor has the same name as a prepared input.
        """
        view = dict(request.inputs)
        for handoff in self._handoff_in[stage]:
            for name in handoff.tensors:
                if name in view:
                    raise ValueError(f"handoff tensor {name!r} shadows a prepared input")
                view[name] = request.outputs[handoff.producer][name]
        return view

    def _batch_key(self, stage: str, view: Mapping[str, Any]):
        """Compatibility key of one request at ``stage``; requests are batched together only if their keys are equal.

        The key covers exactly the inputs the stage is known to read (learned on its first dispatch): for a tensor
        its shape without the batch axis (and without the sequence axis of a ragged handoff) and its dtype, for a
        host value its ``repr``, and absence for a name the request does not have.

        Args:
            stage: stage name.
            view: the request's inputs at ``stage`` (from ``_stage_inputs``).

        Returns:
            A hashable tuple ordered by input name, or None while the stage's reads are unknown (the request then
            runs alone).
        """
        reads = self._reads.get(stage)
        if reads is None:
            return None
        parts = []
        for name in sorted(reads):
            if name not in view:
                parts.append((name, None))
                continue
            value = view[name]
            if torch.is_tensor(value):
                seq = self._ragged[stage].get(name, (None, None))[1]
                parts.append((name, batching.compat_shape(value, self._batch_axis(stage, name), seq), value.dtype))
            else:
                parts.append((name, repr(value)))
        return tuple(parts)

    def _select_batch(self, stage: str) -> list[_Request]:
        """Select and remove the next batch of ``stage`` from its queue (zero-wait batching, engine thread).

        The queue head is always taken. If the stage can batch and its reads are known, the rest of the queue is
        scanned in order for non-cancelled requests with the head's ``_batch_key``, up to the stage's largest
        allowed batch size; the members are then cut to the largest allowed size that fits and removed from the
        queue. Incompatible requests keep their places, so compatible requests behind them can overtake them. If
        computing the head's key raises, the head fails with that exception; a request whose key raises is left in
        the queue as incompatible and fails when it becomes the head.

        Args:
            stage: stage name; its queue must not be empty.

        Returns:
            The batch's requests, head first; empty if the head was cancelled (it is finished and dropped) or failed.
        """
        stage_queue = self._queues[stage]
        head = stage_queue.popleft()
        if head.future.cancelled():
            self._finish_request(head)
            return []
        batch_sizes = self._batch_sizes[stage]
        if batch_sizes[-1] == 1 or not stage_queue:
            return [head]
        try:
            key = self._batch_key(stage, self._stage_inputs(stage, head))
        except Exception as exc:  # noqa: BLE001 - only this request fails
            self._fail_request(head, exc)
            return []
        if key is None:
            return [head]
        members = [head]
        for request in list(stage_queue):
            if len(members) == batch_sizes[-1]:
                break
            if request.future.cancelled():
                continue
            try:
                compatible = self._batch_key(stage, self._stage_inputs(stage, request)) == key
            except Exception:  # noqa: BLE001 - the request fails when it becomes the head
                compatible = False
            if compatible:
                members.append(request)
        batch_size = max(b for b in batch_sizes if b <= len(members))
        members = members[:batch_size]
        for request in members[1:]:
            stage_queue.remove(request)
        return members

    def _merge(self, stage: str, views: list[dict], *, reads: set[str] | None = None) -> dict:
        """Merge a batch's per-request inputs into the stage's ``StageBatch.inputs`` (``batching.merge``).

        Counts ``stats["padded_dispatch_<stage>"]`` when the batch's ragged inputs differ in length.

        Args:
            stage: stage name.
            views: per-request inputs from ``_stage_inputs``, in batch order.

        Returns:
            A mapping: a dict for one request, a lazily merged ``batching.MergedInputs`` for several. Ragged
            handoff tensors are left-padded and come with ``<name>_lengths`` (``int32 [B]``).
        """
        if reads is not None and len(views) > 1:
            axes = {name: self._batch_axis(stage, name)
                    for name in reads if name in views[0] and torch.is_tensor(views[0][name])}
        else:
            axes = {name: self._batch_axis(stage, name) for name, value in views[0].items() if torch.is_tensor(value)}
        merged = batching.merge(views, axes, self._ragged[stage], reads=reads)
        for name, (_, seq_axis) in self._ragged[stage].items():
            if len(views) > 1 and len({view[name].shape[seq_axis] for view in views if name in view}) > 1:
                self.stats[f"padded_dispatch_{stage}"] += 1
                break
        return merged

    def _execute_stage_batch(self, stage: str, lane: Lane, batch: list[_Request]) -> None:
        """Submit one batch of ``stage`` on ``lane`` and pass its results on (engine thread).

        On CUDA, work is submitted asynchronously; returning does not mean the stage has completed. The lane's
        stream waits for each request's input and upstream stage events, the inputs are merged, and the stage runs
        by graph replay (``lane.cudagraphs``) or eagerly into newly allocated outputs (the eager run also records
        which inputs the stage reads). Outputs may live in lane-owned buffers, so they are copied out before the
        lane's event is recorded: at the final stage each request's row goes to the host (``_copy_to_host``);
        otherwise each request's row of every handed-off output is cloned into ``request.outputs[stage]``.

        The dispatch runs inside ``span("stage::<stage>", batch_size=B, lane=i, requests="<id>,...")``, and the lane's
        waits for the inputs and upstream stages inside ``span("wait")`` (``xinfer.observability.annotate``): the
        shared no-op context unless a profiler sink is configured. The lane
        stays busy until the recorded event completes. A final batch goes to the completer; otherwise each request is
        appended to the queue of every consumer stage whose dependencies are all dispatched.

        Args:
            stage: stage name.
            lane: a free lane of ``stage``.
            batch: admitted requests from ``_select_batch``, in batch order.

        Raises:
            Exception: whatever the dispatch raised on the host; the batch's requests are failed with it
                (``_fail_request``) before it is re-raised. Work already enqueued, including part of the copy to
                the host, may still read the lane's outputs and the requests' tensors, so the lane and the slots are
                released after it completes.
        """
        batch_size = len(batch)
        final = stage in self.final_stages
        timed = self.stats_sink is not None or self._is_realtime or self._trace.enabled
        inf_ctx = contextlib.nullcontext() if torch.is_inference_mode_enabled() else torch.inference_mode()
        if lane.stream is not None and self._in_engine_loop:
            self._device_module.set_stream(lane.stream)
            lane_ctx = contextlib.nullcontext()
        else:
            lane_ctx = lane.use_stream()
        try:
            with lane_ctx, inf_ctx, span(
                    self._span_names[stage], batch_size=batch_size, lane=lane.index,
                    requests=",".join(str(request.id) for request in batch)):
                with span("wait"):
                    for request in batch:
                        lane.wait(request.inputs_ready)
                        for dependency in self.stages[stage].depends_on:
                            lane.wait(request.events[dependency])
                if timed:
                    began = _timing_event(lane)
                    began_at = time.perf_counter()
                stage_reads = (self._reads.get(stage)
                               if (lane.cudagraphs is not None and lane.cudagraphs.warmed_up) else None)
                inputs = self._merge(stage, [self._stage_inputs(stage, r) for r in batch], reads=stage_reads)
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
                else:  # copy out of the lane's buffers before its next dispatch
                    for i, request in enumerate(batch):
                        request.outputs[stage] = {name: self._row(stage, name, out[name], i, batch_size).clone()
                                              for name in self._handed_off[stage]}
                    event = lane.record()
        except Exception as exc:  # noqa: BLE001
            after = None
            if lane.stream is not None:
                try:
                    if lane.copy_stream is not None:
                        lane.stream.wait_stream(lane.copy_stream)
                    after = lane.event = lane.record()
                except Exception:  # noqa: BLE001 - the device is in an error state; nothing more runs on it
                    logger.exception("could not record the failed dispatch's completion")
            for request in batch:
                self._fail_request(request, exc, after=after)
            raise
        lane.event = event
        self.stats[f"dispatch_{stage}_b{batch_size}"] += 1
        if timed:
            timing = (began_at, ended_at, batch_size) if ended is None else (began, ended, batch_size)
            for request in batch:
                request.timing[stage] = timing
        for request in batch:
            request.events[stage] = event
            request.dispatched.add(stage)
        if not self._is_realtime and self._trace.enabled and not self._in_warmup:
            ts = time.perf_counter()
            for r in batch:
                self._trace.record(TraceRecord("dispatch", ts, r.id, robot=None if r.robot is None else str(r.robot),
                                               stage=stage, batch_size=batch_size, partition_id=f"{stage}_{lane.index}",
                                               lane_index=lane.index, deadline_s=r.deadline_s, reason="fifo"))
        if final:
            self._completions.put((event, batch, hosts))
            return
        if self._is_realtime and self._rt_kernel is not None and self._dag is not None:
            self._rt_kernel.runq.enqueue_dependents(batch, stage, self._dag)
        else:
            for consumer in self.stages.consumers(stage):
                deps = self.stages[consumer].depends_on
                for request in batch:
                    if all(d in request.dispatched for d in deps):
                        self._queues[consumer].append(request)

    def _row(self, stage, name, tensor, i, batch_size):
        """Request ``i``'s row of output ``name`` in a batch of ``batch_size``.

        At batch size 1 this is ``tensor`` itself, else a ``narrow`` view of length 1 along the batch axis of ``name``.
        """
        return tensor if batch_size == 1 else tensor.narrow(self._batch_axis(stage, name), i, 1)

    def _copy_to_host(self, stage, lane, out, batch_size):
        """Copy a final dispatch's rows to the host.

        On CUDA the copies run on the lane's ``copy_stream`` after the lane's work. A pinned buffer records an event
        on every stream it was used on when it is freed, which callers do on their own threads; recorded on a
        stream during a capture, that event would make the next pinned allocation fail.

        Args:
            stage: stage name.
            lane: the lane that ran the dispatch.
            out: the dispatch's outputs ``{name: tensor}``.
            batch_size: number of requests in the batch.

        Returns:
            ``(hosts, event)``: one ``{name: CPU tensor}`` per row, valid once ``event`` completes (None on the CPU).
        """
        if lane.copy_stream is None:
            return [self._to_host(stage, out, i, batch_size) for i in range(batch_size)], lane.record()
        ready = lane.record()
        fast_stream = self._in_engine_loop and lane.stream is not None
        if fast_stream:
            self._device_module.set_stream(lane.copy_stream)
            copy_ctx = contextlib.nullcontext()
        else:
            copy_ctx = self._device_module.stream(lane.copy_stream)
        try:
            with copy_ctx:
                lane.copy_stream.wait_event(ready)
                for value in out.values():  # eager outputs must outlive the copies
                    value.record_stream(lane.copy_stream)
                if (batch_size > 1 and "_to_host" not in self.__dict__ and type(self)._to_host is Engine._to_host
                        and all(self._batch_axis(stage, name) == 0 for name in out)):
                    hosts = [{} for _ in range(batch_size)]
                    for name, value in out.items():
                        hb = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                        hb.copy_(value, non_blocking=True)
                        for i in range(batch_size):
                            hosts[i][name] = hb.narrow(0, i, 1)
                else:
                    hosts = [self._to_host(stage, out, i, batch_size) for i in range(batch_size)]
                event = self._device_module.Event()
                event.record(lane.copy_stream)
        finally:
            if fast_stream:
                self._device_module.set_stream(lane.stream)
        return hosts, event

    def _to_host(self, stage, out, i, batch_size) -> dict:
        """Copy request ``i``'s row of every output to the host.

        On CUDA each row is copied asynchronously on the current stream into a new pinned buffer, which holds the
        data only after the event recorded next on that stream completes (the completer synchronizes it). On the
        CPU the rows are cloned.

        Args:
            stage: stage name (for the batch axes).
            out: the dispatch's outputs ``{name: tensor}``.
            i: row index in the batch.
            batch_size: number of requests in the batch.

        Returns:
            ``{name: CPU tensor}``.
        """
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
        """Check that ``outputs`` has every tensor ``stage`` hands off to later stages.

        Raises:
            ValueError: a handed-off tensor is missing.
        """
        missing = self._handed_off[stage] - set(outputs)
        if missing:
            raise ValueError(f"stage {stage!r} does not declare {sorted(missing)}")

    def _reaches(self, upstream: str, stage: str) -> bool:
        """Whether ``upstream`` is a direct or transitive dependency (``Stage.depends_on``) of ``stage``."""
        pending = list(self.stages[stage].depends_on)
        while pending:
            name = pending.pop()
            if name == upstream:
                return True
            pending.extend(self.stages[name].depends_on)
        return False

    # ----------------------------------------------------------- completer
    def _completion_loop(self) -> None:
        """Completer thread body: wait for final-stage batches and resolve their futures.

        Each item is ``(event, batch, hosts)`` from ``_execute_stage_batch``; this thread waits on the event until
        the final stage and its device-to-host copies have finished (there is no event on the CPU). Each request is
        finished (slot and per-robot count released) before its future gets its ``hosts`` entry, so a caller can
        submit the robot's next request as soon as it has the result. Futures already done (cancelled) are left
        alone. If waiting on the event raises, the batch's requests fail with that exception and the loop goes on.
        A ``None`` item, queued by ``shutdown``, ends the loop.
        """
        self._bind_device()
        while True:
            item = self._completions.get()
            if item is None:
                return
            event, batch, hosts = item
            try:
                if event is not None:
                    event.synchronize()
            except Exception as exc:  # noqa: BLE001 - fail this batch, keep completing the others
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
                        except Exception:  # noqa: BLE001 - statistics never stop the completer
                            logger.exception("the stats sink failed")

    def _request_stats(self, request: _Request) -> RequestStats | None:
        """A completed request's ``RequestStats`` (completer).

        A stage waits from the moment it can start (the request's inputs are ready on the device, or its upstream
        stages have finished) to the start of its dispatch, then executes; along the request the waits and execution
        times add up to its inputs being ready to its final stage finishing. The times come from timing events on
        the accelerator (all complete once the final stage is) and from host times on the CPU.

        Returns:
            The stats, or None if the input completion or any stage has no timing.
        """
        if set(request.timing) != set(self.order):
            return None
        try:
            if request.inputs_ready is None:  # CPU: host times
                times = {stage: (began - request.ready_at, ended - request.ready_at)
                         for stage, (began, ended, _) in request.timing.items()}
            else:
                since = request.inputs_ready.elapsed_time
                times = {stage: (since(began) / 1000, since(ended) / 1000)
                         for stage, (began, ended, _) in request.timing.items()}
        except (RuntimeError, ValueError):  # timing may be unavailable even for a timing-enabled event
            return None
        stages = {}
        for stage, (began, ended) in times.items():
            ready = max((times[upstream][1] for upstream in self.stages[stage].depends_on), default=0.0)
            stages[stage] = StageStats(wait=began - ready, execution=ended - began, batch_size=request.timing[stage][2])
        return RequestStats(admission_wait=request.admitted_at - request.submitted_at, stages=stages)

    def _fail_request(self, request: _Request, exc: BaseException, *, after: Any = None) -> None:
        """Finish ``request``, then fail its future with ``exc`` unless the future is already done.

        Finishing first releases the robot's in-flight count, so the robot can submit again from the future's
        callbacks, as after a result. With ``after``, the slot keeps the request's tensors until that event completes.
        """
        self._finish_request(request, after=after)
        if not request.future.done():
            request.future.set_exception(exc)

    def _finish_request(self, request: _Request, locked: bool = False, after: Any = None) -> None:
        """Release what a request holds once it completed, failed or was dropped (engine or completion thread).

        Releases its slot (if admitted), drops its references to its device inputs and stage outputs, decrements
        its robot's in-flight count and wakes the engine thread. The future is not touched.

        Args:
            request: the request.
            locked: True when the caller already holds ``self._lock``.
            after: event of a failed dispatch's enqueued work; the slot keeps the request's tensors until it completes.
        """
        self._admitted.pop(request.id, None)
        if request.handle is not None:
            if after is not None:
                self.slots.tensors(request.handle)["failed_dispatch"] = (request.inputs, dict(request.outputs))
            self.slots.release(request.handle, after=after)
            request.handle = None
        request.inputs = None
        request.outputs.clear()
        finish_s = time.perf_counter()
        e2e_start = request.meta.arrival_s if request.meta is not None else request.submitted_at
        e2e_ms = (finish_s - e2e_start) * 1000.0
        if locked:
            if self._is_realtime and self._rt_kernel is not None:
                self._rt_kernel.pending_completions.append((request.id, finish_s, e2e_ms))
            self._inflight[request.robot] -= 1
            self._wake.notify()
        else:
            with self._lock:
                if self._is_realtime and self._rt_kernel is not None:
                    self._rt_kernel.pending_completions.append((request.id, finish_s, e2e_ms))
                self._inflight[request.robot] -= 1
                self._wake.notify()
