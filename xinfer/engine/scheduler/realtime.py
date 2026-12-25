"""Hardware-, model-, stage-, and precision-agnostic DAG-RTOS scheduling policy.

Operates purely on the weighted task-interference DAG ``G = (V, E, C, I)`` derived from
``StageGraph`` + measured ``ExecutionProfile`` JSON (or online EWMA self-calibration).
All concurrency caps, superadditivity regimes, batch-vs-parallel dominance decisions, and
Pareto-optimal wave coalescing windows are derived mathematically from the measured profile,
requiring zero per-architecture or per-model profile overrides.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
import math
from typing import Any

from .dag import GraphRegime, TaskDAG
from .forecaster import PhaseArrivalForecaster
from .kernel import ActiveLedger, ActiveLedgerEntry, VertexRunQueue
from .types import DispatchCommand, DispatchState, RequestMeta


def _pos_finite(name: str, value: float, *, allow_zero: bool = False) -> float:
    val = float(value)
    if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
        raise ValueError(f"{name} must be finite and {'>= 0' if allow_zero else '> 0'}, got {value!r}")
    return val


@dataclass
class RealtimePolicyConfig:
    """Dimensionless DAG-RTOS algorithm parameters and ablation switches (decoupled from profiles)."""

    default_budget_ms: float = 150.0
    wire_headroom_ms: float = 2.5
    safety_margin_ms: float = 10.0
    drain_band_ms: float = 20.0
    urgent_budget_ms: float = 120.0
    slack_budget_ms: float = 220.0
    max_defer_ms: float = 22.0
    forecast_horizon_ms: float = 30.0
    lookahead_backlog_limit: int = 8
    critical_flush_slack_ms: float = 22.0
    min_batch_saving_ms: float = 0.35
    min_coalesce_margin_ms: float = 0.25
    coalesce_min_inflight: int = 2
    coalesce_window_max_ms: float = 3.5
    busy_coalesce_boost_ms: float = 1.0
    vertex_coalesce_ms: dict[str, float] = field(default_factory=dict)
    self_contention_alpha_cap: float = 1.90
    funnel_dominance_margin: float = 0.05
    multi_sink_alpha_cap: float = 1.50
    superadditive_margin: float = 0.02
    saturation_expand_inflight: int = 4
    sink_funnel_inflight: int | None = None
    max_active_upstream: int | None = None
    vertex_concurrency_caps: dict[str, int] = field(default_factory=dict)
    ewma_alpha: float = 0.25
    enable_gc_freeze: bool = True
    enable_auto_period_deadline: bool = True
    enable_blocking_guard: bool = True
    enable_wave_coalescing: bool = True
    enable_pareto_pairing: bool = True
    enable_shared_slack_rta: bool = True
    enable_serialization: bool = True
    enable_edf: bool = True
    enable_progress_drain: bool = True
    enable_batching: bool = True
    enable_n1_fastpath: bool = True

    def __post_init__(self) -> None:
        _pos_finite("default_budget_ms", self.default_budget_ms)
        for name in ("wire_headroom_ms", "safety_margin_ms", "drain_band_ms"):
            _pos_finite(name, getattr(self, name), allow_zero=True)
        if not 0.0 <= float(self.ewma_alpha) <= 1.0:
            raise ValueError(f"ewma_alpha must be in [0, 1], got {self.ewma_alpha!r}")

    @classmethod
    def from_mapping(
        cls,
        base: RealtimePolicyConfig | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> RealtimePolicyConfig:
        merged = asdict(base) if base is not None else asdict(cls())
        valid = {f.name for f in fields(cls)}
        for key, val in (overrides or {}).items():
            if key not in valid:
                raise ValueError(f"unknown scheduler policy parameter: {key!r}")
            if isinstance(val, Mapping) and isinstance(merged.get(key), dict):
                merged[key] = {**merged[key], **dict(val)}
            else:
                merged[key] = val
        return cls(**merged)


class RealtimeDAGPolicy:
    """First-class DAG-RTOS policy implementing ``SchedulerPolicy`` over ``TaskDAG``."""

    name: str = "realtime"
    uses_priority_ingress: bool = True
    uses_active_ledger: bool = True

    def __init__(
        self,
        dag: TaskDAG,
        config: RealtimePolicyConfig | None = None,
        *,
        forecaster: PhaseArrivalForecaster | None = None,
        hw_stream_priorities: bool = True,
    ) -> None:
        self.dag = dag
        self.config = config or RealtimePolicyConfig()
        self.forecaster = forecaster or PhaseArrivalForecaster()
        self.hw_stream_priorities = bool(hw_stream_priorities)
        self.uses_gc_freeze = bool(self.config.enable_gc_freeze)
        self.chain_on_dispatch = bool(self.config.enable_serialization)
        self._defer_started_at: dict[int, float] = {}
        self._vertex_hold_started: dict[tuple[str, int], float] = {}
        self._last_wakeup_hint_s: float | None = None

    def stage_priority_tier(self, stage: str) -> str:
        return self.dag.priority_tier(stage)

    def classify_budget(self, budget_ms: float) -> str:
        if budget_ms <= self.config.urgent_budget_ms:
            return "urgent"
        return "slack" if budget_ms >= self.config.slack_budget_ms else "normal"

    def record_arrival(self, meta: RequestMeta, now_s: float) -> None:
        self.forecaster.observe(meta.robot, meta.arrival_s, meta.budget_ms)
        if self.config.enable_auto_period_deadline and not meta.explicit_budget:
            locked_ms = self.forecaster.locked_period_ms(meta.robot)
            if locked_ms is not None:
                eff_ms = min(self.config.default_budget_ms, max(15.0, locked_ms - self.config.wire_headroom_ms))
                if eff_ms < meta.budget_ms - 1e-6:
                    meta.budget_ms = eff_ms
                    meta.deadline_s = meta.arrival_s + eff_ms / 1000.0
                    meta.priority_class = self.classify_budget(eff_ms)
                    self.forecaster.update_budget(meta.robot, eff_ms)

    def record_disconnect(self, robot: str | None) -> None:
        self.forecaster.remove_robot(robot)

    def record_completion(self, meta: RequestMeta, now_s: float) -> None:
        rid = meta.request_id
        self._defer_started_at.pop(rid, None)
        for v in self.dag.vertices:
            self._vertex_hold_started.pop((v, rid), None)

    def record_stage_observation(self, stage: str, batch_size: int, duration_ms: float) -> None:
        self.dag.observe(stage, batch_size, duration_ms)

    def allow_same_stream_chaining(
        self, *, active_count: int, waiting_count: int, active_ledger_nonempty: bool
    ) -> bool:
        return True

    def select_admission_index(self, waiting: Sequence[Any], *, now_s: float) -> int:
        if not self.config.enable_edf or len(waiting) <= 1:
            return 0
        best_i = 0
        best_r = waiting[0]
        best_key = (best_r.deadline_s, best_r.submitted_at, best_r.id)
        for i in range(1, len(waiting)):
            r = waiting[i]
            k = (r.deadline_s, r.submitted_at, r.id)
            if k < best_key:
                best_key = k
                best_i = i
        return best_i

    def _set_wakeup_hint(self, wake_s: float | None) -> None:
        if wake_s is not None and (self._last_wakeup_hint_s is None or wake_s < self._last_wakeup_hint_s):
            self._last_wakeup_hint_s = wake_s

    def next_wakeup_hint_s(self, now_s: float) -> float | None:
        hint = self._last_wakeup_hint_s
        return hint if (hint is not None and hint > now_s) else None

    def _select_feasible_batch(
        self,
        vertex: str,
        head_req: Any,
        head_meta: RequestMeta,
        ready_pool: list[Any],
        requests_by_id: Mapping[int, RequestMeta],
        batch_key_fn: Any,
        valid_sizes: tuple[int, ...],
        now_s: float,
        *,
        multi_lane_parallel: bool = False,
    ) -> list[Any]:
        cfg, dag = self.config, self.dag
        if (
            not cfg.enable_batching
            or valid_sizes[-1] <= 1
            or len(ready_pool) <= 1
            or not any(dag.batch_net_saving_ms(vertex, b) > cfg.min_batch_saving_ms for b in valid_sizes[1:])
        ):
            return [head_req]
        head_key = batch_key_fn(vertex, head_req)
        if head_key is None:
            return [head_req]
        c1_ms = dag.duration_ms(vertex, 1, quantile="p50")
        head_id = head_req.id
        partners: list[tuple[float, int, Any]] = []
        for r in ready_pool:
            rid = r.id
            if rid == head_id:
                continue
            rm = requests_by_id.get(rid)
            if rm is None:
                continue
            if batch_key_fn(vertex, r) == head_key:
                partners.append((rm.deadline_s, rid, r))
        if not partners:
            return [head_req]
        if len(partners) > 1:
            partners.sort(key=lambda x: (x[0], x[1]))
        best_b, best_saving = 1, 0.0
        n_avail = 1 + len(partners)
        for cand_b in valid_sizes[1:]:
            if cand_b > n_avail:
                break
            if multi_lane_parallel and not dag.batch_dominates_parallel(vertex, cand_b, margin=0.0):
                continue
            saving = dag.batch_net_saving_ms(vertex, cand_b)
            if saving <= cfg.min_batch_saving_ms or saving <= best_saving:
                continue
            if dag.duration_ms(vertex, cand_b, quantile="p50") - c1_ms > cfg.drain_band_ms:
                break
            best_b, best_saving = cand_b, saving
        if best_b <= 1:
            return [head_req]
        batch = [head_req] + [r for _, _, r in partners[: best_b - 1]]
        if head_meta.priority_class != "urgent":
            return batch
        b1_p99 = dag.duration_ms(vertex, 1, quantile="p99")
        rem_after = dag.remaining_work_after_ms(head_meta.completed_stages, vertex)
        head_rem = (head_meta.deadline_s - now_s) * 1000.0
        if head_rem < b1_p99 + rem_after + 1.0:
            # Head is already tight/late: never drag non-urgent partners into its batch.
            urgent_only = [head_req] + [
                r for r in batch[1:]
                if (rm := requests_by_id.get(r.id)) is not None and rm.priority_class == "urgent"
            ]
            if len(urgent_only) == 1:
                return urgent_only
            chosen_b = 1
            for b in valid_sizes:
                if b <= len(urgent_only):
                    chosen_b = b
                else:
                    break
            return urgent_only[:chosen_b]
        pm = requests_by_id.get(batch[1].id)
        if pm is not None and pm.priority_class == "urgent":
            cur_p99 = dag.duration_ms(vertex, len(batch), quantile="p99")
            pm_rem_after = dag.remaining_work_after_ms(pm.completed_stages, vertex)
            if (pm.deadline_s - now_s) * 1000.0 < b1_p99 + cur_p99 + pm_rem_after:
                return batch
        while len(batch) > 1 and head_rem < dag.duration_ms(vertex, len(batch), quantile="p99") + rem_after + 1.0:
            prev_b = 1
            for b in valid_sizes:
                if b < len(batch):
                    prev_b = b
                else:
                    break
            del batch[prev_b:]
        return batch

    def _blocking_guard_defer(
        self,
        now_s: float,
        cand_vertex: str,
        cand_meta: RequestMeta,
        cand_dur_ms: float,
        waiting_dep_by_stage: Mapping[str, Sequence[Any]],
        requests_by_id: Mapping[int, RequestMeta],
        entries: Mapping[str, ActiveLedgerEntry],
    ) -> tuple[bool, float | None]:
        cfg, dag = self.config, self.dag
        if not cfg.enable_blocking_guard:
            return False, None
        cand_cls = (
            "slack"
            if (cand_meta.priority_class == "slack" or self.classify_budget(cand_meta.budget_ms) == "slack")
            else cand_meta.priority_class
        )
        if cand_cls == "urgent":
            return False, None
        first_def = self._defer_started_at.get(cand_meta.request_id)
        if first_def is not None and (now_s - first_def) * 1000.0 > cfg.max_defer_ms:
            return False, None
        rem_after = dag.remaining_work_after_ms(cand_meta.completed_stages, cand_vertex)
        cand_slack = (cand_meta.deadline_s - now_s) * 1000.0 - (cand_dur_ms + rem_after)
        drain_s = cfg.drain_band_ms / 1000.0
        max_end = now_s
        for e in entries.values():
            if e.expected_end_s > max_end:
                max_end = e.expected_end_s
        finish_s = max_end + cand_dur_ms / 1000.0

        def _yields(dl_s: float, earliest_s: float, rem_ms: float, budget_ms: float) -> bool:
            if dl_s >= cand_meta.deadline_s - drain_s:
                return False
            if cand_cls != "slack" and self.classify_budget(budget_ms) != "urgent":
                return False
            if (dl_s - finish_s) * 1000.0 - rem_ms >= cfg.safety_margin_ms:
                return False
            wait_ms = max(0.0, (earliest_s - now_s) * 1000.0)
            return wait_ms <= cfg.max_defer_ms and (cand_slack - wait_ms) >= cfg.safety_margin_ms

        for v, wlist in waiting_dep_by_stage.items():
            if not wlist:
                continue
            v_rank = dag.rank(v)
            for wreq in wlist:
                wm = requests_by_id.get(wreq.id)
                if wm is None or wm.deadline_s >= cand_meta.deadline_s - drain_s:
                    continue
                earliest_s = now_s
                for e in entries.values():
                    if wreq.id in e.request_ids and e.expected_end_s > earliest_s:
                        earliest_s = e.expected_end_s
                if earliest_s <= now_s:
                    for e in entries.values():
                        if dag.rank(e.stage) < v_rank and e.expected_end_s > earliest_s:
                            earliest_s = e.expected_end_s
                rem_w = dag.remaining_work_ms(wm.completed_stages, quantile="p99")
                if earliest_s > now_s and _yields(wm.deadline_s, earliest_s, rem_w, wm.budget_ms):
                    self._defer_started_at.setdefault(cand_meta.request_id, now_s)
                    return True, earliest_s

        if len(requests_by_id) > cfg.lookahead_backlog_limit:
            return False, None
        active_robots = {m.robot for m in requests_by_id.values() if m.robot}
        full_work = dag.remaining_work_ms((), quantile="p99")
        forecasts = self.forecaster.forecast(
            now_s, horizon_s=cfg.forecast_horizon_ms / 1000.0, active_robots=active_robots
        )
        for fc in forecasts:
            if _yields(fc.predicted_deadline_s, fc.predicted_arrival_s, full_work, fc.predicted_budget_ms):
                self._defer_started_at.setdefault(cand_meta.request_id, now_s)
                return True, fc.predicted_arrival_s
        return False, None

    def _should_hold_partial_wave(
        self,
        vertex: str,
        batch: list[Any],
        head_req: Any,
        head_meta: RequestMeta,
        valid_sizes: tuple[int, ...],
        now_s: float,
        total_inflight: int,
        device_inflight: int,
        has_supply: bool,
        target_producer_end_s: float | None,
        entries: Mapping[str, ActiveLedgerEntry],
        *,
        multi_lane_parallel: bool = False,
        supply_count: int = 1,
        ready_count: int | None = None,
    ) -> tuple[bool, float | None]:
        cfg, dag = self.config, self.dag
        if not (cfg.enable_batching and cfg.enable_wave_coalescing) or not has_supply:
            return False, None
        min_inf = max(2, int(cfg.coalesce_min_inflight))
        cur_b = len(batch)
        avail_ready = cur_b if ready_count is None else max(cur_b, int(ready_count))
        if valid_sizes[-1] < 2 or cur_b >= valid_sizes[-1] or (total_inflight + device_inflight) < min_inf:
            return False, None
        # Only hold toward a target batch size that _select_feasible_batch will actually accept.
        target_b = 0
        for b in valid_sizes:
            if b > avail_ready and (not multi_lane_parallel or dag.batch_dominates_parallel(vertex, b, margin=0.0)):
                target_b = b
                break
        if target_b == 0:
            return False, None
        missing = target_b - avail_ready
        # Under 2+ parallel lanes, never idle both lanes waiting for 2+ upstream completions.
        if multi_lane_parallel and missing > 1:
            return False, None
        # Do not hold if even all currently active supply cannot reach target_b.
        if avail_ready + max(0, int(supply_count)) < target_b:
            return False, None
        save_cur = dag.batch_net_saving_ms(vertex, cur_b)
        save_nxt = dag.batch_net_saving_ms(vertex, target_b)
        marg = (save_nxt / target_b) - (save_cur / cur_b)
        if save_nxt <= max(cfg.min_batch_saving_ms, save_cur) or marg < cfg.min_coalesce_margin_ms:
            return False, None
        rem_after = dag.remaining_work_after_ms(head_meta.completed_stages, vertex)
        dur_next = dag.duration_ms(vertex, target_b, quantile="p99")
        slack_ms = (head_meta.deadline_s - now_s) * 1000.0 - (dur_next + rem_after)
        if slack_ms <= max(cfg.critical_flush_slack_ms, cfg.safety_margin_ms):
            return False, None
        # Profile-derived Pareto cap: never hold longer than the marginal GPU time saved by coalescing.
        base_cap = dag.marginal_coalesce_window_ms(
            vertex,
            avail_ready,
            target_b,
            max_ms=cfg.coalesce_window_max_ms,
            overrides=cfg.vertex_coalesce_ms,
        )
        if base_cap <= 0.15:
            return False, None
        # Require concrete immediate supply: pending ingress for sources, active immediate predecessor otherwise.
        if dag.is_source(vertex):
            if not entries and device_inflight <= 0:
                return False, None
        elif target_producer_end_s is None:
            return False, None
        boost = cfg.busy_coalesce_boost_ms if entries else 0.0
        hold_cap = min(base_cap + boost, max(0.0, slack_ms - cfg.safety_margin_ms))
        if hold_cap <= 0.25:
            return False, None
        # Never hold for a producer whose remaining time already exceeds the Pareto cap.
        if target_producer_end_s is not None:
            rem_prod_ms = (target_producer_end_s - now_s) * 1000.0
            if rem_prod_ms > hold_cap:
                return False, None
        key = (vertex, head_req.id)
        started = self._vertex_hold_started.get(key)
        rem_hold = hold_cap - (0.0 if started is None else (now_s - started) * 1000.0)
        if rem_hold <= 0.20:
            return False, None
        wake_s = now_s + min(rem_hold, 1.5) / 1000.0
        if target_producer_end_s is not None and target_producer_end_s > now_s + 0.00015:
            wake_s = min(target_producer_end_s, now_s + rem_hold / 1000.0)
        self._vertex_hold_started.setdefault(key, now_s)
        return True, wake_s

    def _clear_holds(self, vertex: str, batch: Sequence[Any]) -> None:
        for r in batch:
            self._defer_started_at.pop(r.id, None)
            self._vertex_hold_started.pop((vertex, r.id), None)

    def _decide_unserialized_edf(self, state: DispatchState, regime: GraphRegime) -> DispatchCommand | None:
        dag, cfg = self.dag, self.config
        ready_map, metas = state.ready_by_stage, state.requests_by_id
        best = None
        best_key = None
        for v in dag.vertices:
            q = ready_map.get(v)
            if not q:
                continue
            ln = state.free_lane_fn(v)
            if ln is None:
                continue
            neg_rank = -dag.rank(v)
            for r in q:
                m = metas.get(r.id)
                if m is None:
                    continue
                k = (m.deadline_s, neg_rank, r.id) if cfg.enable_edf else (neg_rank, m.arrival_s, r.id)
                if best_key is None or k < best_key:
                    best_key = k
                    best = (v, r, m, ln)
        if best is None:
            return None
        v, head_req, head_meta, ln = best
        valid = regime.valid_sizes[v]
        batch = self._select_feasible_batch(
            v, head_req, head_meta, ready_map[v], metas, state.batch_key_fn, valid, state.now_s
        )
        return DispatchCommand(
            stage=v,
            requests=tuple(batch),
            lane_index=ln,
            expected_duration_ms=dag.duration_ms(v, len(batch), quantile="p50"),
            reason=f"edf_noser:b{len(batch)}",
        )

    def decide_dispatch(self, state: DispatchState) -> DispatchCommand | None:
        self._last_wakeup_hint_s = None
        cfg, dag = self.config, self.dag
        now_s = state.now_s
        ledger: ActiveLedger | None = state.ledger
        if ledger is not None:
            entries = ledger.entries
            if entries:
                ledger.advance_clock(now_s, dag)
        else:
            entries = {}

        ready_map = state.ready_by_stage
        metas = state.requests_by_id
        sink_set = dag.sink_set

        # Step 1: Zero-overhead N=1 fastpath (before GraphRegime lookup or sorting)
        if (
            cfg.enable_serialization
            and cfg.enable_n1_fastpath
            and not entries
            and len(metas) == 1
            and state.waiting_count == 0
            and state.device_inflight == 0
        ):
            for v in reversed(dag.vertices):
                q = ready_map.get(v)
                if not q:
                    continue
                req = q[0]
                meta = metas.get(req.id)
                if meta is None:
                    continue
                ln = state.free_lane_fn(v)
                if ln is not None:
                    dur = dag.duration_ms(v, 1, quantile="p50")
                    defer, wake_s = self._blocking_guard_defer(
                        now_s, v, meta, dur, state.waiting_dep_by_stage, metas, entries
                    )
                    if defer:
                        self._set_wakeup_hint(wake_s)
                        return None
                    self._clear_holds(v, (req,))
                    return DispatchCommand(v, (req,), ln, f"{v}_{ln}", dur, f"n1:{v}_{ln}")
            return None

        caps_arg = cfg.vertex_concurrency_caps or None
        regime = dag.regime(
            allowed_batch_sizes=state.allowed_batch_sizes,
            lane_capacity_by_stage=state.lane_capacity_by_stage,
            alpha_cap=cfg.self_contention_alpha_cap,
            dominance_margin=cfg.funnel_dominance_margin,
            multi_sink_alpha_cap=cfg.multi_sink_alpha_cap,
            superadditive_margin=cfg.superadditive_margin,
            min_batch_saving_ms=cfg.min_batch_saving_ms,
            sink_funnel_inflight=cfg.sink_funnel_inflight,
            vertex_concurrency_caps=caps_arg,
        )
        if not cfg.enable_serialization:
            return self._decide_unserialized_edf(state, regime)

        sink_ready: list[tuple[str, Any, RequestMeta]] = []
        up_ready: list[tuple[str, Any, RequestMeta]] = []
        for v in dag.vertices:
            q = ready_map.get(v)
            if not q:
                continue
            target_list = sink_ready if v in sink_set else up_ready
            for r in q:
                m = metas.get(r.id)
                if m is not None:
                    target_list.append((v, r, m))
        if not sink_ready and not up_ready:
            return None

        # Step 2: Graph-derived concurrency regime
        total_inflight = len(metas) + state.waiting_count
        saturated = total_inflight > cfg.lookahead_backlog_limit
        multi_up = regime.multi_upstream
        superadd_sink = regime.superadditive_sink
        single_sink_superadd = regime.single_sink_superadditive
        funnel_inflight = regime.funnel_inflight
        drain_s = cfg.drain_band_ms / 1000.0
        active_partners = tuple(e.stage for e in entries.values()) if entries else ()
        preds_done = VertexRunQueue.are_predecessors_complete

        if superadd_sink and not regime.any_upstream_can_batch and regime.any_multi_sink:
            any_sink_dom = any(
                (vs_sz := regime.valid_sizes[vs])[-1] >= 2
                and dag.batch_dominates_parallel(vs, vs_sz[-1], margin=cfg.funnel_dominance_margin)
                for vs in dag.sinks
            )
            if any_sink_dom:
                lam_rps = self.forecaster.estimated_demand_rate_rps(now_s)
                u_b2 = lam_rps / max(regime.unbatched_pair_capacity_rps, 1.0)
                saturation_coalesce = (
                    (u_b2 >= 1.02 and total_inflight >= 6)
                    or (lam_rps <= 0.0 and total_inflight >= max(10, 2 * funnel_inflight))
                )
            else:
                saturation_coalesce = False
            desync_dual_b1 = not saturation_coalesce
        else:
            saturation_coalesce = desync_dual_b1 = False

        if sink_ready:
            if len(sink_ready) > 1:
                if cfg.enable_edf:
                    sink_ready.sort(key=lambda x: (x[2].deadline_s, x[1].id))
                else:
                    sink_ready.sort(key=lambda x: (x[2].arrival_s, x[1].id))
            min_sink_dl = sink_ready[0][2].deadline_s
        else:
            min_sink_dl = float("inf")

        if up_ready:
            min_up_dl = min(m.deadline_s for _, _, m in up_ready)
            if len(up_ready) > 1:
                if not cfg.enable_edf:
                    if cfg.enable_progress_drain:
                        up_ready.sort(key=lambda x: (-dag.rank(x[0]), x[2].arrival_s, x[1].id))
                    else:
                        up_ready.sort(key=lambda x: (x[2].arrival_s, x[1].id))
                elif cfg.enable_progress_drain:
                    up_ready.sort(
                        key=lambda x: (
                            (0, -dag.rank(x[0]), x[2].deadline_s, x[1].id)
                            if (x[2].deadline_s - min_up_dl) <= drain_s
                            else (1, x[2].deadline_s, -dag.rank(x[0]), x[1].id)
                        )
                    )
                else:
                    up_ready.sort(key=lambda x: (x[2].deadline_s, x[1].id))
        else:
            min_up_dl = float("inf")

        def _shared_slack_ok(v: str, meta: RequestMeta) -> bool:
            if not cfg.enable_shared_slack_rta or ledger is None or not entries:
                return True
            return ledger.check_shared_slack_admission(
                v, now_s, dag, cand_deadline_s=meta.deadline_s, cand_priority_class=meta.priority_class,
                saturated=saturated, drain_band_ms=cfg.drain_band_ms,
            )

        def _emit(v: str, ln: int, batch: list[Any], head_meta: RequestMeta) -> DispatchCommand | None:
            dur = dag.concurrent_duration_ms(v, len(batch), active_partners, quantile="p50")
            if not entries:
                defer, wake_s = self._blocking_guard_defer(
                    now_s, v, head_meta, dur, state.waiting_dep_by_stage, metas, entries
                )
                if defer:
                    self._set_wakeup_hint(wake_s)
                    return None
            self._clear_holds(v, batch)
            sid = f"{v}_{ln}"
            return DispatchCommand(v, tuple(batch), ln, sid, dur, f"rt:{sid}:b{len(batch)}")

        def _try_hold_wave(
            v: str,
            batch: list[Any],
            head_req: Any,
            head_meta: RequestMeta,
            valid: tuple[int, ...],
            extra_supply: bool,
            *,
            multi_lane_parallel: bool = False,
            ready_count: int | None = None,
        ) -> bool:
            avail_ready = len(batch) if ready_count is None else max(len(batch), int(ready_count))
            target_b = 0
            for b in valid:
                if b > avail_ready and (not multi_lane_parallel or dag.batch_dominates_parallel(v, b, margin=0.0)):
                    target_b = b
                    break
            if target_b == 0:
                return False
            missing = target_b - avail_ready
            if dag.is_source(v):
                supply_count = state.device_inflight + state.waiting_count
                has_sup = supply_count >= missing
                target_end = None
            else:
                preds = dag.in_edges(v)
                pred_ends: list[float] = []
                for e in entries.values():
                    if e.stage in preds:
                        eff_end = e.expected_end_s if e.expected_end_s > now_s + 0.00015 else now_s + 0.00015
                        for _ in range(max(1, e.batch_size)):
                            pred_ends.append(eff_end)
                supply_count = len(pred_ends)
                if supply_count >= missing:
                    pred_ends.sort()
                    target_end = pred_ends[missing - 1]
                    has_sup = extra_supply or True
                else:
                    target_end = None
                    has_sup = False
            hold, wake = self._should_hold_partial_wave(
                v, batch, head_req, head_meta, valid, now_s, total_inflight,
                state.device_inflight, has_sup, target_end, entries,
                multi_lane_parallel=multi_lane_parallel,
                supply_count=supply_count,
                ready_count=avail_ready,
            )
            if hold:
                self._set_wakeup_hint(wake)
            return hold

        def _try_sink() -> DispatchCommand | None:
            seen_sinks: set[str] = set()
            for vs, _, _ in sink_ready:
                if vs in seen_sinks:
                    continue
                seen_sinks.add(vs)
                ln = state.free_lane_fn(vs)
                if ln is None or f"{vs}_{ln}" in entries:
                    continue
                valid = regime.valid_sizes[vs]
                max_b = valid[-1]
                multi_sink = regime.multi_sink_flags[vs]
                max_b_dominates = max_b >= 2 and dag.batch_dominates_parallel(vs, max_b, margin=0.0)
                # Funnel into 1 lane only when batching genuinely dominates 2-lane parallelism on this profile.
                funnel_cap = (
                    not desync_dual_b1
                    and cfg.enable_batching
                    and max_b >= 2
                    and total_inflight >= funnel_inflight
                    and (not multi_sink or dag.batch_dominates_parallel(vs, max_b, margin=cfg.funnel_dominance_margin))
                )
                if vs in cfg.vertex_concurrency_caps:
                    kappa = max(1, int(cfg.vertex_concurrency_caps[vs]))
                elif not multi_sink:
                    kappa = 1
                elif (
                    funnel_cap
                    and len(ready_map[vs]) >= 2
                    and dag.batch_dominates_parallel(vs, min(max_b, len(ready_map[vs])), margin=0.0)
                ):
                    kappa = 1
                else:
                    kappa = 2
                n_sink_act = sum(1 for e in entries.values() if e.stage == vs)
                if n_sink_act >= kappa:
                    continue
                n_up_act_now = sum(1 for e in entries.values() if e.stage not in sink_set)
                # Multi-lane parallel B=1 is only an alternative when 2+ sink lanes are free and not
                # already contending with superadditive upstream work on a batch-dominant profile.
                multi_lane_effective = (
                    multi_sink
                    and kappa >= 2
                    and not (
                        max_b_dominates
                        and (n_sink_act >= kappa - 1 or (superadd_sink and n_up_act_now >= 1))
                    )
                )
                v_reqs = [r for v, r, _ in sink_ready if v == vs]
                deps = dag.in_edges(vs)
                done_reqs: list[Any] = []
                inf_reqs: list[Any] = []
                for r in v_reqs:
                    if preds_done(r, deps):
                        done_reqs.append(r)
                    else:
                        inf_reqs.append(r)
                use_done = bool(done_reqs) and (
                    not inf_reqs
                    or (metas[done_reqs[0].id].deadline_s - metas[inf_reqs[0].id].deadline_s) <= drain_s
                )
                n_act_preds = sum(1 for e in entries.values() if e.stage in deps)

                if single_sink_superadd or use_done:
                    pool = v_reqs if (single_sink_superadd or not self.hw_stream_priorities) else done_reqs
                    head_req, head_meta = pool[0], metas[pool[0].id]
                    batch = self._select_feasible_batch(
                        vs, head_req, head_meta, pool, metas, state.batch_key_fn,
                        valid if max_b > 1 else (1,), now_s,
                        multi_lane_parallel=multi_lane_effective,
                    )
                    if use_done and not single_sink_superadd:
                        # Case A: Cost-dominance edge pairing under serial upstream
                        if (
                            cfg.enable_batching and cfg.enable_pareto_pairing and not multi_up
                            and len(batch) == 1 and max_b >= 2 and head_meta.priority_class != "urgent"
                            and total_inflight >= 3
                        ):
                            fd = self._defer_started_at.get(head_req.id)
                            elapsed = 0.0 if fd is None else (now_s - fd) * 1000.0
                            inf_map = {r.id: r for r in inf_reqs}
                            head_key = state.batch_key_fn(vs, head_req)
                            b2_p99 = dag.duration_ms(vs, valid[1], quantile="p99")
                            head_dl_ms = (head_meta.deadline_s - now_s) * 1000.0
                            best_wake = None
                            for ad in entries.values():
                                w_pair = dag.edge_pairing_window_ms(ad.stage, vs) if ad.stage in deps else 0.0
                                rem_u = (ad.expected_end_s - now_s) * 1000.0
                                if w_pair > 0.25 and elapsed < w_pair and 0.0 < rem_u <= w_pair:
                                    compat = head_key is not None and any(
                                        (cr := inf_map.get(rid)) is not None and state.batch_key_fn(vs, cr) == head_key
                                        for rid in ad.request_ids
                                    )
                                    if compat and head_dl_ms >= rem_u + b2_p99 + cfg.safety_margin_ms:
                                        best_wake = (
                                            ad.expected_end_s if best_wake is None
                                            else min(best_wake, ad.expected_end_s)
                                        )
                            if best_wake is not None:
                                self._defer_started_at.setdefault(head_req.id, now_s)
                                self._set_wakeup_hint(best_wake)
                                continue
                        # Case B: Saturation super-additive wave pairing (strictly Pareto-bounded)
                        if (
                            superadd_sink and cfg.enable_batching and cfg.enable_pareto_pairing
                            and saturation_coalesce and max_b >= 2 and head_meta.priority_class != "urgent"
                            and len(batch) < max_b
                        ):
                            if _try_hold_wave(
                                vs, batch, head_req, head_meta, valid, True,
                                multi_lane_parallel=multi_lane_effective,
                                ready_count=len(pool),
                            ):
                                continue
                        # Case C: General Pareto-bounded sink wave coalescing
                        if (
                            not saturation_coalesce and not desync_dual_b1 and max_b >= 2 and len(batch) < max_b
                            and (not multi_lane_effective or dag.batch_dominates_parallel(vs, max_b, margin=0.0))
                        ):
                            ancs = dag.ancestors(vs)
                            extra = (
                                bool(inf_reqs) or bool(up_ready)
                                or any(e.stage in ancs for e in entries.values())
                            )
                            if _try_hold_wave(
                                vs, batch, head_req, head_meta, valid, extra,
                                multi_lane_parallel=multi_lane_effective,
                                ready_count=len(pool),
                            ):
                                continue
                else:
                    if not inf_reqs:
                        continue
                    head_req, head_meta = inf_reqs[0], metas[inf_reqs[0].id]
                    is_preempt = bool(done_reqs)
                    allow_overlap = (
                        (superadd_sink and (desync_dual_b1 or total_inflight < funnel_inflight))
                        or (multi_sink and kappa >= 2)
                    )
                    if (
                        superadd_sink and not single_sink_superadd and not desync_dual_b1
                        and n_act_preds >= 1 and total_inflight >= funnel_inflight
                    ):
                        continue
                    if cfg.enable_wave_coalescing and n_sink_act > 0 and not is_preempt and not allow_overlap:
                        continue
                    if (
                        cfg.enable_wave_coalescing and cfg.enable_batching and max_b >= 2
                        and head_meta.priority_class != "urgent" and not is_preempt
                        and not allow_overlap and n_act_preds >= 2
                    ):
                        continue
                    if cfg.enable_batching and max_b >= 2 and not self.hw_stream_priorities:
                        batch = self._select_feasible_batch(
                            vs, head_req, head_meta, v_reqs, metas, state.batch_key_fn,
                            valid if max_b > 1 else (1,), now_s,
                            multi_lane_parallel=multi_lane_effective,
                        )
                    else:
                        batch = [head_req]

                if not _shared_slack_ok(vs, head_meta):
                    continue
                cmd = _emit(vs, ln, batch, head_meta)
                if cmd is not None:
                    return cmd
            return None

        def _try_upstream() -> DispatchCommand | None:
            if not up_ready:
                return None
            max_up = (
                int(cfg.max_active_upstream) if cfg.max_active_upstream is not None
                else sum(regime.self_caps[u] for u in dag.upstream_vertices) if (superadd_sink or multi_up)
                else 2 if (
                    regime.can_expand_upstream_at_saturation
                    and total_inflight >= cfg.saturation_expand_inflight
                )
                else 1
            )
            if superadd_sink:
                n_up_act = len({rid for e in entries.values() if e.stage not in sink_set for rid in e.request_ids})
            else:
                n_up_act = sum(1 for e in entries.values() if e.stage not in sink_set)
            if n_up_act >= max_up:
                return None
            r_done: list[tuple[str, Any, RequestMeta, bool]] = []
            r_chain: list[tuple[str, Any, RequestMeta, bool]] = []
            for v_u, req_u, meta_u in up_ready:
                if preds_done(req_u, dag.in_edges(v_u)):
                    r_done.append((v_u, req_u, meta_u, True))
                else:
                    r_chain.append((v_u, req_u, meta_u, False))
            prefer_done = r_done and (not r_chain or r_chain[0][2].deadline_s >= r_done[0][2].deadline_s - drain_s)
            ordered = (r_done + r_chain) if prefer_done else (r_chain + r_done)

            for v, head_req, head_meta, head_done in ordered:
                n_act_v = sum(1 for e in entries.values() if e.stage == v)
                kappa_v = regime.self_caps[v]
                if n_act_v >= kappa_v:
                    continue
                # Allow zero-bubble GPU-event chaining across parallel lanes whenever multi_upstream holds!
                if (
                    not dag.is_source(v) and not head_done and n_act_v >= 1
                    and not multi_up and not single_sink_superadd
                    and not (
                        superadd_sink
                        and (saturation_coalesce or desync_dual_b1 or total_inflight < funnel_inflight)
                    )
                ):
                    continue
                ln = state.free_lane_fn(v)
                if ln is None or f"{v}_{ln}" in entries or not _shared_slack_ok(v, head_meta):
                    continue
                valid = regime.valid_sizes[v]
                if cfg.enable_wave_coalescing and cfg.enable_batching and valid[-1] >= 2:
                    pool = [
                        req_u for v_u, req_u, _, d_u in ordered
                        if v_u == v and (not head_done or d_u)
                    ]
                    batch = self._select_feasible_batch(
                        v, head_req, head_meta, pool, metas, state.batch_key_fn, valid, now_s
                    )
                    if len(batch) < valid[-1] and _try_hold_wave(
                        v, batch, head_req, head_meta, valid, False, ready_count=len(pool)
                    ):
                        continue
                else:
                    batch = [head_req]
                cmd = _emit(v, ln, batch, head_meta)
                if cmd is not None:
                    return cmd
            return None

        # Step 3: Cross-group arbitration (sink drain unless an upstream request is strictly more urgent)
        if sink_ready and up_ready and (min_up_dl + drain_s < min_sink_dl):
            cmd = _try_upstream()
            if cmd is not None:
                return cmd
        cmd = _try_sink()
        if cmd is not None:
            return cmd
        return _try_upstream()
