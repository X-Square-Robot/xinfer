"""Weighted Task-Interference DAG G = (V, E, C, I) with versioned regime precomputation.

Pure mathematical graph model binding any model ``StageGraph`` with an optional measured
``ExecutionProfile`` JSON and online EWMA timing observations. Contains zero hardcoded stage,
model, architecture, or quantization names.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .profile import ExecutionProfile, InterferenceEntry, StageTimingStats


@dataclass(frozen=True, slots=True)
class GraphRegime:
    """Precomputed concurrency and batching regime derived strictly from ``TaskDAG`` measurements."""

    multi_upstream: bool
    superadditive_sink: bool
    any_upstream_can_batch: bool
    any_multi_sink: bool
    single_sink_superadditive: bool
    can_expand_upstream_at_saturation: bool
    funnel_inflight: int
    unbatched_pair_capacity_rps: float
    self_caps: Mapping[str, int]
    multi_sink_flags: Mapping[str, bool]
    valid_sizes: Mapping[str, tuple[int, ...]]
    total_nominal_p50_ms: float


class TaskDAG:
    """Stage-agnostic weighted DAG combining model topology with calibrated and online costs."""

    def __init__(
        self,
        stage_graph: Any = None,
        profile: ExecutionProfile | None = None,
        *,
        ewma_alpha: float = 0.25,
    ) -> None:
        self.profile = profile or ExecutionProfile()
        self.ewma_alpha = float(ewma_alpha)
        self._online_ewma_ms: dict[tuple[str, int], float] = {}
        self._version: int = 0
        self._vertices: tuple[str, ...] = ()
        self._rank: dict[str, int] = {}
        self._in_edges: dict[str, tuple[str, ...]] = {}
        self._out_edges: dict[str, tuple[str, ...]] = {}
        self._ancestors: dict[str, frozenset[str]] = {}
        self._sources: tuple[str, ...] = ()
        self._source_set: frozenset[str] = frozenset()
        self._sinks: tuple[str, ...] = ()
        self._sink_set: frozenset[str] = frozenset()
        self._upstream: tuple[str, ...] = ()

        # Fast-path flat caches rebuilt only on topology change or significant EWMA shift.
        self._dur_p50: dict[tuple[str, int], float] = {}
        self._dur_p99: dict[tuple[str, int], float] = {}
        self._tail_p99_ms: dict[str, float] = {}
        self._tail_p99_s: dict[str, float] = {}
        self._total_p50_ms: float = 0.0
        self._total_p99_ms: float = 0.0
        self._cal_batch_sizes: dict[str, tuple[int, ...]] = {}
        self._rem_work_p99_cache: dict[tuple[str, ...], float] = {}
        self._regime_cache: dict[tuple[Any, ...], GraphRegime] = {}
        self._regime_fast: tuple[Any, ...] | None = None

        if stage_graph is not None:
            self.bind_stage_graph(stage_graph)
        elif self.profile.stages:
            order = tuple(self.profile.stages)
            self._set_topology(
                order,
                {v: ((order[i - 1],) if i > 0 else ()) for i, v in enumerate(order)},
                {v: ((order[i + 1],) if i + 1 < len(order) else ()) for i, v in enumerate(order)},
            )

    @property
    def version(self) -> int:
        return self._version

    @property
    def vertices(self) -> tuple[str, ...]:
        return self._vertices

    @property
    def sources(self) -> tuple[str, ...]:
        return self._sources

    @property
    def sinks(self) -> tuple[str, ...]:
        return self._sinks

    @property
    def sink_set(self) -> frozenset[str]:
        return self._sink_set

    @property
    def upstream_vertices(self) -> tuple[str, ...]:
        return self._upstream

    def bind_stage_graph(self, stage_graph: Any) -> None:
        stages = tuple(stage_graph.order if hasattr(stage_graph, "order") else stage_graph)
        if not stages:
            return
        verts = tuple(s.name if hasattr(s, "name") else str(s) for s in stages)
        in_map: dict[str, tuple[str, ...]] = {}
        out_lists: dict[str, list[str]] = {v: [] for v in verts}
        for s in stages:
            name = s.name if hasattr(s, "name") else str(s)
            deps = tuple(getattr(s, "depends_on", ()))
            in_map[name] = deps
            for d in deps:
                if d in out_lists:
                    out_lists[d].append(name)
        self._set_topology(verts, in_map, {v: tuple(out_lists[v]) for v in verts})

    def _set_topology(
        self,
        verts: tuple[str, ...],
        in_map: dict[str, tuple[str, ...]],
        out_map: dict[str, tuple[str, ...]],
    ) -> None:
        self._vertices = verts
        self._in_edges = in_map
        self._out_edges = out_map
        self._rank = {v: i for i, v in enumerate(verts)}
        anc: dict[str, frozenset[str]] = {}
        for v in verts:
            acc = set(in_map.get(v, ()))
            for p in in_map.get(v, ()):
                acc.update(anc.get(p, ()))
            anc[v] = frozenset(acc)
        self._ancestors = anc
        self._sources = tuple(v for v in verts if not in_map.get(v))
        self._source_set = frozenset(self._sources)
        self._sinks = tuple(v for v in verts if not out_map.get(v))
        self._sink_set = frozenset(self._sinks)
        self._upstream = tuple(v for v in verts if v not in self._sink_set)
        self._rebuild_caches()

    def _rebuild_caches(self) -> None:
        self._version += 1
        self._dur_p50.clear()
        self._dur_p99.clear()
        self._rem_work_p99_cache.clear()
        self._regime_cache.clear()
        self._regime_fast = None
        self._cal_batch_sizes = {}
        for v in self._vertices:
            sizes = set(self.profile.stages.get(v, ()))
            for stage_k, b_k in self._online_ewma_ms:
                if stage_k == v:
                    sizes.add(b_k)
            sizes.add(1)
            self._cal_batch_sizes[v] = tuple(sorted(sizes))
        for v in self._vertices:
            for b in self._cal_batch_sizes[v]:
                self._dur_p50[(v, b)] = self._compute_duration_ms(v, b, "p50")
                self._dur_p99[(v, b)] = self._compute_duration_ms(v, b, "p99")
            if (v, 1) not in self._dur_p50:
                self._dur_p50[(v, 1)] = self._compute_duration_ms(v, 1, "p50")
                self._dur_p99[(v, 1)] = self._compute_duration_ms(v, 1, "p99")

        # Bottom-up topological DP for worst-case tail critical path L_99(v).
        tail_ms: dict[str, float] = {}
        for v in reversed(self._vertices):
            children = self._out_edges.get(v, ())
            tail_ms[v] = max((self._dur_p99[(w, 1)] + tail_ms[w] for w in children), default=0.0)
        self._tail_p99_ms = tail_ms
        self._tail_p99_s = {v: ms / 1000.0 for v, ms in tail_ms.items()}
        self._total_p50_ms = sum(self._dur_p50[(v, 1)] for v in self._vertices)
        self._total_p99_ms = sum(self._dur_p99[(v, 1)] for v in self._vertices)

    def rank(self, v: str) -> int:
        return self._rank.get(v, 0)

    def in_edges(self, v: str) -> tuple[str, ...]:
        return self._in_edges.get(v, ())

    def out_edges(self, v: str) -> tuple[str, ...]:
        return self._out_edges.get(v, ())

    def is_source(self, v: str) -> bool:
        return v in self._source_set

    def is_sink(self, v: str) -> bool:
        return v in self._sink_set

    def ancestors(self, v: str) -> frozenset[str]:
        return self._ancestors.get(v, frozenset())

    def priority_tier(self, v: str) -> str:
        """Logical priority tier derived purely from DAG topology: sink stages are ``"high"``."""
        return "high" if v in self._sink_set else "normal"

    def is_high_priority(self, v: str) -> bool:
        return v in self._sink_set

    def calibrated_batch_sizes(self, v: str) -> tuple[int, ...]:
        sizes = self._cal_batch_sizes.get(v)
        if sizes is not None:
            return sizes
        timings = self.profile.stages.get(v)
        return tuple(sorted(timings)) if timings else (1,)

    def observe(self, v: str, batch_size: int, duration_ms: float) -> None:
        if not (0.0 < duration_ms <= 5000.0):
            return
        b = max(1, int(batch_size))
        timings = self.profile.stages.get(v)
        cal: StageTimingStats | None = timings.get(b) if timings else None
        if cal is not None and duration_ms > max(cal.p99_ms * 1.5, cal.p99_ms + 8.0):
            return
        key = (v, b)
        prev = self._online_ewma_ms.get(key)
        a = self.ewma_alpha
        updated = float(duration_ms) if prev is None else (1.0 - a) * prev + a * float(duration_ms)
        self._online_ewma_ms[key] = updated
        old_p50 = self._dur_p50.get(key)
        new_p50 = self._compute_duration_ms(v, b, "p50")
        self._dur_p50[key] = new_p50
        self._dur_p99[key] = self._compute_duration_ms(v, b, "p99")
        # Invalidate derived graph caches only when EWMA shifts meaningfully (> 1%).
        if prev is None or old_p50 is None or abs(new_p50 - old_p50) > max(0.05, 0.01 * old_p50):
            self._rebuild_caches()

    def _compute_duration_ms(self, v: str, b: int, quantile: str) -> float:
        timings = self.profile.stages.get(v)
        if timings:
            stats = timings.get(b)
            if stats is not None:
                val = stats.p99_ms if quantile == "p99" else stats.p50_ms
                obs = self._online_ewma_ms.get((v, b))
                return 0.7 * val + 0.3 * obs if (obs is not None and quantile == "p50") else val
            if b > 1:
                below = [k for k in timings if k < b]
                above = [k for k in timings if k > b]
                if below and above:
                    lo, hi = max(below), min(above)
                    v_lo = timings[lo].p99_ms if quantile == "p99" else timings[lo].p50_ms
                    v_hi = timings[hi].p99_ms if quantile == "p99" else timings[hi].p50_ms
                    return v_lo + ((b - lo) / (hi - lo)) * (v_hi - v_lo)
                if 1 in timings:
                    base = timings[1].p99_ms if quantile == "p99" else timings[1].p50_ms
                    return base * (0.4 + 0.6 * b)
        obs = self._online_ewma_ms.get((v, b))
        if obs is not None:
            return obs * (1.15 if quantile == "p99" else 1.0)
        obs1 = self._online_ewma_ms.get((v, 1))
        if obs1 is not None:
            return obs1 * (1.15 if quantile == "p99" else 1.0) * (1.0 if b == 1 else 0.75 * b)
        return 10.0 * (1.0 if b == 1 else 0.75 * b)

    def duration_ms(self, v: str, batch_size: int = 1, *, quantile: str = "p99") -> float:
        b = 1 if batch_size <= 1 else int(batch_size)
        cache = self._dur_p99 if quantile == "p99" else self._dur_p50
        val = cache.get((v, b))
        if val is None:
            val = self._compute_duration_ms(v, b, quantile)
            cache[(v, b)] = val
        return val

    def interference_entry(self, fg: str, bg: str) -> InterferenceEntry | None:
        return self.profile.interference_matrix.get((fg, bg))

    def concurrent_duration_ms(
        self, v: str, batch_size: int = 1, partners: Sequence[str] = (), *, quantile: str = "p50"
    ) -> float:
        base_ms = self.duration_ms(v, batch_size, quantile=quantile)
        if not partners:
            return base_ms
        interf = self.profile.interference_matrix
        if batch_size <= 1:
            best_exact = 0.0
            found_exact = False
            for p in partners:
                if not p:
                    continue
                e = interf.get((v, p))
                if e is not None:
                    found_exact = True
                    val = e.p99_ms if quantile == "p99" else e.p50_ms
                    if val > best_exact:
                        best_exact = val
            if found_exact:
                return best_exact
        max_alpha = 1.0
        for p in partners:
            if not p:
                continue
            e = interf.get((v, p))
            a = e.alpha if e is not None else 1.25
            if a > max_alpha:
                max_alpha = a
        return base_ms * max_alpha

    def tail_critical_path_ms(self, v: str, *, quantile: str = "p99") -> float:
        if quantile == "p99":
            return self._tail_p99_ms.get(v, 0.0)
        memo: dict[str, float] = {}

        def _dp(node: str) -> float:
            if node not in memo:
                memo[node] = max(
                    (self.duration_ms(w, 1, quantile=quantile) + _dp(w) for w in self._out_edges.get(node, ())),
                    default=0.0,
                )
            return memo[node]

        return _dp(v)

    def sub_deadline_s(self, req_deadline_s: float, v: str) -> float:
        return req_deadline_s - self._tail_p99_s.get(v, 0.0)

    def remaining_work_ms(self, completed_vertices: Iterable[str], *, quantile: str = "p99") -> float:
        if quantile == "p99":
            if not completed_vertices:
                return self._total_p99_ms
            if isinstance(completed_vertices, tuple):
                cached = self._rem_work_p99_cache.get(completed_vertices)
                if cached is not None:
                    return cached
                done = set(completed_vertices)
                val = sum(self._dur_p99[(w, 1)] for w in self._vertices if w not in done)
                if len(self._rem_work_p99_cache) < 64:
                    self._rem_work_p99_cache[completed_vertices] = val
                return val
        done = set(completed_vertices)
        return sum(self.duration_ms(w, 1, quantile=quantile) for w in self._vertices if w not in done)

    def remaining_work_after_ms(self, completed_vertices: tuple[str, ...], extra_vertex: str) -> float:
        """Fast path for ``remaining_work_ms(completed | {extra_vertex}, quantile='p99')``."""
        if extra_vertex in completed_vertices:
            return self.remaining_work_ms(completed_vertices, quantile="p99")
        rem = self.remaining_work_ms(completed_vertices, quantile="p99") - self.duration_ms(
            extra_vertex, 1, quantile="p99"
        )
        return rem if rem > 0.0 else 0.0

    def total_nominal_ms(self, *, quantile: str = "p50") -> float:
        return self._total_p50_ms if quantile == "p50" else self._total_p99_ms

    def batch_net_saving_ms(self, v: str, batch_size: int) -> float:
        if batch_size <= 1:
            return 0.0
        return batch_size * self.duration_ms(v, 1, quantile="p50") - self.duration_ms(v, batch_size, quantile="p50")

    def can_batch(self, v: str, *, max_allowed: int | None = None, min_saving_ms: float = 0.35) -> bool:
        for b in self.calibrated_batch_sizes(v):
            if b > 1 and (max_allowed is None or b <= max_allowed) and self.batch_net_saving_ms(v, b) > min_saving_ms:
                return True
        return False

    def self_concurrency_cap(
        self,
        v: str,
        lane_cap: int = 2,
        *,
        alpha_cap: float = 1.90,
        dominance_margin: float = 0.05,
        min_saving_ms: float = 0.35,
        overrides: Mapping[str, int] | None = None,
    ) -> int:
        if overrides and v in overrides:
            return max(1, int(overrides[v]))
        cap = max(1, int(lane_cap))
        ent = self.interference_entry(v, v)
        if self.can_batch(v, min_saving_ms=min_saving_ms):
            sizes = [b for b in self.calibrated_batch_sizes(v) if b > 1]
            if ent is not None and sizes and (
                ent.alpha >= alpha_cap
                or self.duration_ms(v, sizes[0], quantile="p50") < (1.0 - dominance_margin) * ent.p50_ms
            ):
                return 1
        elif ent is not None and ent.alpha >= alpha_cap:
            return 1
        return cap

    def is_superadditive_pair(self, v: str, u: str, *, margin: float = 0.02) -> bool:
        vu, uv = self.interference_entry(v, u), self.interference_entry(u, v)
        if vu is None or uv is None:
            return False
        serial = self.duration_ms(v, 1, quantile="p50") + self.duration_ms(u, 1, quantile="p50")
        return max(vu.p50_ms, uv.p50_ms) > (1.0 + margin) * serial

    def has_sink_superadditive_conflict(self, *, margin: float = 0.02) -> bool:
        return any(self.is_superadditive_pair(vs, u, margin=margin) for vs in self._sinks for u in self._upstream)

    def allow_multi_upstream(self, *, alpha_cap: float = 1.90) -> bool:
        if any((e := self.interference_entry(u, u)) is not None and e.alpha >= alpha_cap for u in self._upstream):
            return False
        return not any(
            self.is_superadditive_pair(u1, u2, margin=0.03)
            for i, u1 in enumerate(self._upstream)
            for u2 in self._upstream[i + 1 :]
        )

    def can_expand_upstream_at_saturation(self) -> bool:
        return bool(self._upstream) and all(
            (e := self.interference_entry(u, u)) is not None and e.alpha < 2.00 for u in self._upstream
        )

    def allow_multi_sink(self, v_s: str, lane_cap: int = 2, *, alpha_cap: float = 1.50) -> bool:
        """Whether 2+ concurrent lanes on sink ``v_s`` yield positive parallel speedup over serial B=1."""
        ent = self.interference_entry(v_s, v_s)
        return int(lane_cap) >= 2 and ent is not None and ent.alpha < alpha_cap

    def batch_dominates_parallel(self, v: str, batch_size: int, *, margin: float = 0.05) -> bool:
        """True iff executing one batch of ``batch_size`` beats 2 concurrent B=1 lanes per request."""
        if batch_size <= 1:
            return False
        ent = self.interference_entry(v, v)
        if ent is None:
            return self.batch_net_saving_ms(v, batch_size) > 0.0
        parallel_per_req = 0.5 * ent.p50_ms
        batch_per_req = self.duration_ms(v, batch_size, quantile="p50") / batch_size
        return batch_per_req < (1.0 - margin) * parallel_per_req

    def edge_pairing_window_ms(self, u: str, v: str) -> float:
        ent = self.interference_entry(v, u)
        if ent is None:
            return 0.0
        sizes = [b for b in self.calibrated_batch_sizes(v) if b > 1]
        c_v_b2 = self.duration_ms(v, sizes[0] if sizes else 2, quantile="p50")
        return min(0.45 * self.duration_ms(u, 1, quantile="p50"), max(0.0, ent.p50_ms - c_v_b2 - 1.0))

    def marginal_coalesce_window_ms(
        self,
        v: str,
        cur_batch: int,
        target_batch: int,
        *,
        max_ms: float = 3.5,
        overrides: Mapping[str, float] | None = None,
    ) -> float:
        """Pareto-optimal maximum wait (ms) to coalesce ``cur_batch`` -> ``target_batch``.

        Derived strictly from the measured timing curve ``C(v, B)``: holding ``cur_batch`` waiting
        requests for ``w`` ms adds ``cur_batch * w`` request-ms while saving ``delta_b * saving_per_added``
        device-ms. Break-even Pareto cap is ``(delta_b / target_batch) * saving_per_added``.
        """
        if overrides and v in overrides:
            return max(0.0, float(overrides[v]))
        delta_b = target_batch - cur_batch
        if delta_b <= 0 or cur_batch < 1:
            return 0.0
        c1 = self.duration_ms(v, 1, quantile="p50")
        c_cur = self.duration_ms(v, cur_batch, quantile="p50")
        c_tgt = self.duration_ms(v, target_batch, quantile="p50")
        marginal_cost = (c_tgt - c_cur) / delta_b
        saving_per_added = c1 - marginal_cost
        if saving_per_added <= 0.0:
            return 0.0
        pareto_ms = (delta_b / target_batch) * saving_per_added
        return min(max_ms, max(0.0, pareto_ms))

    def unbatched_pair_capacity_rps(self) -> float:
        c_eff = sum(
            0.5 * e.p50_ms if (e := self.interference_entry(u, u)) is not None
            else self.duration_ms(u, 1, quantile="p50")
            for u in self._upstream
        )
        for vs in self._sinks:
            s1 = self.duration_ms(vs, 1, quantile="p50")
            timings = self.profile.stages.get(vs)
            s2 = 0.5 * self.duration_ms(vs, 2, quantile="p50") if (timings and 2 in timings) else s1
            ss = self.interference_entry(vs, vs)
            rho = min(1.0, max(0.25, ss.p50_ms / (2.0 * s1))) if (ss is not None and s1 > 0.0) else 0.60
            c_eff += rho * s2
        return 1000.0 / max(1.0, c_eff)

    def regime(
        self,
        *,
        allowed_batch_sizes: Mapping[str, Sequence[int]],
        lane_capacity_by_stage: Mapping[str, int],
        alpha_cap: float = 1.90,
        dominance_margin: float = 0.05,
        multi_sink_alpha_cap: float = 1.50,
        superadditive_margin: float = 0.02,
        min_batch_saving_ms: float = 0.35,
        sink_funnel_inflight: int | None = None,
        vertex_concurrency_caps: Mapping[str, int] | None = None,
    ) -> GraphRegime:
        """Return the cached ``GraphRegime`` for the current DAG version and lane/batch limits."""
        immutable_inputs = (
            isinstance(allowed_batch_sizes, MappingProxyType)
            and isinstance(lane_capacity_by_stage, MappingProxyType)
            and (vertex_concurrency_caps is None or isinstance(vertex_concurrency_caps, MappingProxyType))
        )
        fast = self._regime_fast
        if (
            immutable_inputs
            and fast is not None
            and fast[0] == self._version
            and fast[1] is allowed_batch_sizes
            and fast[2] is lane_capacity_by_stage
            and fast[3] == alpha_cap
            and fast[4] == dominance_margin
            and fast[5] == multi_sink_alpha_cap
            and fast[6] == superadditive_margin
            and fast[7] == min_batch_saving_ms
            and fast[8] == sink_funnel_inflight
            and fast[9] is vertex_concurrency_caps
        ):
            return fast[10]
        bs_key = tuple((v, tuple(allowed_batch_sizes.get(v, (1,)))) for v in self._vertices)
        ln_key = tuple((v, int(lane_capacity_by_stage.get(v, 2))) for v in self._vertices)
        cap_key = tuple(sorted((vertex_concurrency_caps or {}).items()))
        key = (
            self._version, bs_key, ln_key, alpha_cap, dominance_margin, multi_sink_alpha_cap,
            superadditive_margin, min_batch_saving_ms, sink_funnel_inflight, cap_key,
        )
        cached = self._regime_cache.get(key)
        if cached is not None:
            return cached

        valid_sizes: dict[str, tuple[int, ...]] = {}
        for v in self._vertices:
            raw = allowed_batch_sizes.get(v, (1,))
            valid_sizes[v] = tuple(sorted({1} | {int(b) for b in raw if int(b) >= 1}))

        multi_up = self.allow_multi_upstream(alpha_cap=alpha_cap)
        superadd_sink = self.has_sink_superadditive_conflict(margin=superadditive_margin)
        any_up_batch = any(
            self.can_batch(u, max_allowed=valid_sizes[u][-1], min_saving_ms=min_batch_saving_ms)
            for u in self._upstream
        )
        multi_sink_flags = {
            vs: self.allow_multi_sink(
                vs, lane_cap=int(lane_capacity_by_stage.get(vs, 2)), alpha_cap=multi_sink_alpha_cap
            )
            for vs in self._sinks
        }
        any_multi_sink = any(multi_sink_flags.values())
        single_sink_superadd = superadd_sink and not any_up_batch and not any_multi_sink
        nom_ms = max(self._total_p50_ms, 5.0)
        funnel_inflight = (
            int(sink_funnel_inflight) if sink_funnel_inflight is not None
            else 3 if superadd_sink else max(4, int(round(135.0 / nom_ms)))
        )
        self_caps = {
            v: self.self_concurrency_cap(
                v,
                lane_cap=int(lane_capacity_by_stage.get(v, 2)),
                alpha_cap=alpha_cap,
                dominance_margin=dominance_margin,
                min_saving_ms=min_batch_saving_ms,
                overrides=vertex_concurrency_caps,
            )
            for v in self._vertices
        }
        regime = GraphRegime(
            multi_upstream=multi_up,
            superadditive_sink=superadd_sink,
            any_upstream_can_batch=any_up_batch,
            any_multi_sink=any_multi_sink,
            single_sink_superadditive=single_sink_superadd,
            can_expand_upstream_at_saturation=self.can_expand_upstream_at_saturation(),
            funnel_inflight=funnel_inflight,
            unbatched_pair_capacity_rps=self.unbatched_pair_capacity_rps(),
            self_caps=self_caps,
            multi_sink_flags=multi_sink_flags,
            valid_sizes=valid_sizes,
            total_nominal_p50_ms=nom_ms,
        )
        if len(self._regime_cache) > 16:
            self._regime_cache.clear()
        self._regime_cache[key] = regime
        if immutable_inputs:
            self._regime_fast = (
                self._version,
                allowed_batch_sizes,
                lane_capacity_by_stage,
                alpha_cap,
                dominance_margin,
                multi_sink_alpha_cap,
                superadditive_margin,
                min_batch_saving_ms,
                sink_funnel_inflight,
                vertex_concurrency_caps,
                regime,
            )
        return regime
