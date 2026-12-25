#!/usr/bin/env python3
"""Compare theoretical SchedulerPolicy timeline against a measured device ScheduleTrace.

Stage-, model-, architecture-, and precision-agnostic: reads pure Schema v2 JSON profiles and
JSONL traces emitted by ``Engine(..., schedule_trace_out=...)``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import html
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from xinfer.engine.scheduler import (
    ActiveDispatch,
    ActiveLedger,
    DispatchState,
    ExecutionProfile,
    FifoPolicy,
    RealtimeDAGPolicy,
    RealtimePolicyConfig,
    RequestMeta,
    TaskDAG,
    load_profile,
)
from xinfer.models.interface import Stage, StageGraph

_PALETTE = ("#2563eb", "#d97706", "#059669", "#7c3aed", "#dc2626", "#0891b2")


@dataclass
class Interval:
    request_id: int
    stage: str
    start_ms: float
    end_ms: float
    partition_id: str = "full"
    batch_size: int = 1
    robot: str | None = None
    deadline_ms: float | None = None

    @property
    def duration_ms(self) -> float:
        return max(0.0, self.end_ms - self.start_ms)


def _build_chain_graph(stage_names: tuple[str, ...]) -> StageGraph:
    stages: list[Stage] = []
    for idx, name in enumerate(stage_names):
        deps = (stage_names[idx - 1],) if idx > 0 else ()
        stages.append(Stage(name, name, depends_on=deps))
    return StageGraph(*stages)


def parse_schedule_trace(trace_path: Path) -> tuple[list[Interval], list[dict[str, Any]], float]:
    records = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not records:
        return [], [], 0.0
    t0_s = min(float(r["ts_s"]) for r in records)
    arr_map: dict[int, dict[str, Any]] = {}
    disp_map: dict[tuple[int, str], dict[str, Any]] = {}
    intervals: list[Interval] = []
    for rec in records:
        kind, rid, ts = rec.get("kind"), int(rec.get("request_id", -1)), float(rec["ts_s"])
        extra = rec.get("extra") or {}
        if kind == "arrive":
            b_ms = float(extra.get("budget_ms", 150.0))
            dl_s = float(rec["deadline_s"]) if rec.get("deadline_s") is not None else ts + b_ms / 1000.0
            arr_map[rid] = {
                "request_id": rid,
                "robot": rec.get("robot"),
                "ts_s": ts,
                "ready_s": ts,
                "budget_ms": b_ms,
                "deadline_s": dl_s,
            }
        elif kind == "ready" and rid in arr_map:
            arr_map[rid]["ready_s"] = ts
        elif kind == "dispatch":
            st = str(rec.get("stage", ""))
            for member_id in extra.get("request_ids") or [rid]:
                disp_map[(int(member_id), st)] = rec
        elif kind == "gpu_end":
            st = str(rec.get("stage", ""))
            dur = rec.get("gpu_duration_ms")
            member_ids = [int(x) for x in (extra.get("request_ids") or [rid])]
            s_key = "device_start_s" if extra.get("device_start_s") is not None else "gpu_start_s"
            e_key = "device_end_s" if extra.get("device_end_s") is not None else "gpu_end_s"
            for member_id in member_ids:
                disp = disp_map.get((member_id, st))
                if extra.get(s_key) is not None and extra.get(e_key) is not None:
                    s_ms = (float(extra[s_key]) - t0_s) * 1000.0
                    e_ms = (float(extra[e_key]) - t0_s) * 1000.0
                elif dur is not None:
                    e_ms = (ts - t0_s) * 1000.0
                    s_ms = max(0.0, e_ms - float(dur))
                elif disp is not None:
                    s_ms, e_ms = (float(disp["ts_s"]) - t0_s) * 1000.0, (ts - t0_s) * 1000.0
                else:
                    continue
                arr = arr_map.get(member_id)
                dl_ms = ((float(arr["deadline_s"]) - t0_s) * 1000.0) if arr is not None else None
                intervals.append(
                    Interval(
                        member_id,
                        st,
                        s_ms,
                        e_ms,
                        str(rec.get("partition_id", "full")),
                        int(rec.get("batch_size", 1)),
                        arr.get("robot") if arr is not None else rec.get("robot"),
                        dl_ms,
                    )
                )
    return intervals, [arr_map[k] for k in sorted(arr_map)], t0_s


def simulate_theoretical(
    arrivals: list[dict[str, Any]],
    profile: ExecutionProfile,
    *,
    t0_s: float,
    stage_names: tuple[str, ...] | None = None,
    scheduler: str = "realtime",
    config: RealtimePolicyConfig | None = None,
    allowed_batch_sizes: dict[str, tuple[int, ...]] | None = None,
    lanes_per_stage: dict[str, int] | None = None,
) -> list[Interval]:
    order = stage_names or tuple(profile.stages.keys())
    if not order or not arrivals:
        return []
    graph = _build_chain_graph(order)
    dag = TaskDAG(graph, profile)
    pol = (
        FifoPolicy(dag)
        if scheduler == "fifo"
        else RealtimeDAGPolicy(dag, config or RealtimePolicyConfig(),
                               hw_stream_priorities=profile.target.hw_stream_priorities)
    )
    allowed = MappingProxyType(
        allowed_batch_sizes
        or {st: tuple(sorted(set(profile.stages.get(st, {}).keys()) | {1})) for st in order}
    )
    lanes_cfg = MappingProxyType(lanes_per_stage or {st: 2 for st in order})
    pending = sorted(arrivals, key=lambda x: (float(x.get("ready_s", x["ts_s"])), x["request_id"]))
    ready: dict[str, list[Any]] = {s: [] for s in order}
    waiting_dep: dict[str, list[Any]] = {s: [] for s in order}
    metas: dict[int, RequestMeta] = {}
    ledger, out = ActiveLedger(), []

    class _Done:
        def query(self) -> bool:
            return True

    class _Req:
        def __init__(self, d: dict[str, Any]) -> None:
            self.id = int(d["request_id"])
            self.robot = d.get("robot")
            self.deadline_s = float(d["deadline_s"])
            self.events: dict[str, Any] = {}
            self.dispatched: set[str] = set()
            self.future = None

    reqs: dict[int, _Req] = {}
    now_s = float(pending[0].get("ready_s", pending[0]["ts_s"]))

    def _free_lane(stage: str) -> int | None:
        busy = {e.lane_index for e in ledger.entries.values() if e.stage == stage}
        cap = max(1, int(lanes_cfg.get(stage, 2)))
        return next((i for i in range(cap) if i not in busy), None)

    while pending or any(ready.values()) or ledger:
        ledger.advance_clock(now_s, dag)
        done_keys = [k for k, e in ledger.entries.items() if e.expected_end_s <= now_s + 1e-7]
        for k in done_keys:
            ent = ledger.entries.pop(k)
            st = ent.stage
            idx = order.index(st)
            nxt_st = order[idx + 1] if idx + 1 < len(order) else None
            for rid in ent.request_ids:
                rq = reqs.get(rid)
                out.append(
                    Interval(
                        rid,
                        st,
                        (ent.start_s - t0_s) * 1000.0,
                        (now_s - t0_s) * 1000.0,
                        ent.stream_id,
                        ent.batch_size,
                        rq.robot if rq is not None else None,
                        ((rq.deadline_s - t0_s) * 1000.0) if rq is not None else None,
                    )
                )
                if (m := metas.get(rid)) is not None:
                    m.completed_stages = (*m.completed_stages, st)
                if rq is not None:
                    rq.events[st] = _Done()
                if nxt_st is not None and rq is not None:
                    waiting_dep[nxt_st] = [x for x in waiting_dep[nxt_st] if x.id != rid]
                    ready[nxt_st].append(rq)
                elif nxt_st is None and (m := metas.pop(rid, None)) is not None:
                    pol.record_completion(m, now_s)
        if done_keys:
            ledger._dirty = True
            ledger.advance_clock(now_s, dag)

        while pending and float(pending[0].get("ready_s", pending[0]["ts_s"])) <= now_s + 1e-7:
            d = pending.pop(0)
            rq = _Req(d)
            m = RequestMeta(
                request_id=rq.id,
                robot=rq.robot,
                arrival_s=float(d["ts_s"]),
                budget_ms=float(d["budget_ms"]),
                deadline_s=rq.deadline_s,
                priority_class=pol.classify_budget(float(d["budget_ms"])),
            )
            pol.record_arrival(m, float(d["ts_s"]))
            rq.deadline_s = m.deadline_s
            reqs[rq.id], metas[rq.id] = rq, m
            ready[order[0]].append(rq)

        while any(ready.values()):
            cmd = pol.decide_dispatch(
                DispatchState(
                    now_s=now_s,
                    ready_by_stage=ready,
                    waiting_dep_by_stage=waiting_dep,
                    free_lane_fn=_free_lane,
                    batch_key_fn=lambda _v, _r: ("compat",),
                    requests_by_id=metas,
                    allowed_batch_sizes=allowed,
                    lane_capacity_by_stage=lanes_cfg,
                    waiting_count=len(pending),
                    device_inflight=len(metas),
                    ledger=ledger,
                )
            )
            if cmd is None:
                break
            ids = {r.id for r in cmd.requests}
            ready[cmd.stage] = [r for r in ready[cmd.stage] if r.id not in ids]
            dur = (
                cmd.expected_duration_ms
                if cmd.expected_duration_ms > 0
                else dag.duration_ms(cmd.stage, len(cmd.requests), quantile="p50")
            )
            end_s = now_s + dur / 1000.0
            ledger.register_dispatch(
                now_s=now_s,
                dag=dag,
                dispatch=ActiveDispatch(
                    cmd.stream_id,
                    cmd.stage,
                    cmd.lane_index,
                    now_s,
                    end_s,
                    len(cmd.requests),
                    tuple(r.id for r in cmd.requests),
                    min(r.deadline_s for r in cmd.requests),
                ),
            )
            idx = order.index(cmd.stage)
            nxt_st = order[idx + 1] if idx + 1 < len(order) else None
            if nxt_st is not None:
                waiting_dep[nxt_st].extend(cmd.requests)
            for r in cmd.requests:
                r.dispatched.add(cmd.stage)

        cands = [e.expected_end_s for e in ledger.entries.values()]
        if pending:
            cands.append(float(pending[0].get("ready_s", pending[0]["ts_s"])))
        if (hint := pol.next_wakeup_hint_s(now_s)) is not None and hint > now_s + 1e-7 and any(ready.values()):
            cands.append(float(hint))
        if not cands:
            break
        now_s = max(now_s, min(cands))
    return out


def compute_fidelity(
    actual: list[Interval], theory: list[Interval], *, stage_names: tuple[str, ...] | None = None
) -> dict[str, Any]:
    act_m = {(iv.request_id, iv.stage): iv for iv in actual}
    th_m = {(iv.request_id, iv.stage): iv for iv in theory}
    common = sorted(set(act_m) & set(th_m))
    stages = stage_names or tuple(dict.fromkeys([iv.stage for iv in actual] + [iv.stage for iv in theory]))
    by_stage: dict[str, dict[str, float]] = {}
    for st in stages:
        pairs = [(act_m[k], th_m[k]) for k in common if k[1] == st]
        if not pairs:
            continue
        by_stage[st] = {
            "count": float(len(pairs)),
            "actual_p50_ms": float(np.percentile([a.duration_ms for a, _ in pairs], 50)),
            "theory_p50_ms": float(np.percentile([t.duration_ms for _, t in pairs], 50)),
            "dur_mae_ms": float(np.mean([abs(a.duration_ms - t.duration_ms) for a, t in pairs])),
            "dur_mape_pct": float(
                np.mean([abs(a.duration_ms - t.duration_ms) / max(a.duration_ms, 0.1) for a, t in pairs]) * 100.0
            ),
            "start_mae_ms": float(np.mean([abs(a.start_ms - t.start_ms) for a, t in pairs])),
        }

    def _cnt(ivs: list[Interval]) -> dict[str, int]:
        c = Counter(f"{iv.stage}:{iv.partition_id}:B{iv.batch_size}" for iv in ivs)
        return {k: int(v) for k, v in sorted(c.items())}

    return {
        "matched_stages": len(common),
        "by_stage": by_stage,
        "actual_dispatch_counts": _cnt(actual),
        "theory_dispatch_counts": _cnt(theory),
        "actual_count": len(actual),
        "theory_count": len(theory),
    }


def render_gantt_svg(
    actual: list[Interval],
    theory: list[Interval],
    *,
    stage_names: tuple[str, ...] | None = None,
    window_ms: float = 220.0,
    title: str = "Theory vs Measured Device Timeline",
) -> str:
    if not actual:
        return ""
    stages = stage_names or tuple(dict.fromkeys(iv.stage for iv in actual))
    colors = {st: _PALETTE[i % len(_PALETTE)] for i, st in enumerate(stages)}
    w_start = max(0.0, actual[len(actual) // 2].start_ms - 20.0)
    w_end = w_start + window_ms
    n_st = max(1, len(stages))
    track_h = n_st * 26 + 24
    w_px, h_px, pad_l, pad_r = 960, 56 + 2 * track_h, 110, 24

    def x_of(t: float) -> float:
        return pad_l + (t - w_start) / max(window_ms, 1.0) * (w_px - pad_l - pad_r)

    parts = [
        f'<svg viewBox="0 0 {w_px} {h_px}" width="100%" xmlns="http://www.w3.org/2000/svg" '
        'style="background:#ffffff;border:1px solid #cbd5e1;border-radius:8px;font-family:system-ui,sans-serif">',
        f'<rect x="0" y="0" width="{w_px}" height="{h_px}" fill="#ffffff" '
        'style="fill:var(--card,#ffffff);stroke:none"/>',
        f'<text x="{pad_l}" y="26" fill="#0f172a" style="fill:var(--foreground,#0f172a)" '
        f'font-size="14" font-weight="700">{html.escape(title)}</text>',
    ]
    for i, st in enumerate(stages):
        col = colors[st]
        lx = w_px - max(240, n_st * 84) + i * 80
        parts.append(
            f'<rect x="{lx}" y="15" width="10" height="10" rx="2" fill="{col}" style="fill:{col}"/>'
        )
        parts.append(
            f'<text x="{lx + 14}" y="24" fill="#334155" style="fill:var(--muted-foreground,#334155)" '
            f'font-size="11">{html.escape(st)}</text>'
        )
    for track_idx, (label, ivs) in enumerate([("Theoretical", theory), ("Measured Device", actual)]):
        y0 = 48 + track_idx * track_h
        parts.append(
            f'<text x="12" y="{y0 + (n_st * 13)}" fill="#0f172a" style="fill:var(--foreground,#0f172a)" '
            f'font-size="12" font-weight="600">{label}</text>'
        )
        for row_i, st in enumerate(stages):
            ry = y0 + row_i * 26
            parts.append(
                f'<line x1="{pad_l}" y1="{ry + 10}" x2="{w_px - pad_r}" y2="{ry + 10}" '
                'stroke="#e2e8f0" style="stroke:var(--border,#e2e8f0)" stroke-width="1"/>'
            )
            col = colors[st]
            for iv in ivs:
                if iv.stage != st or iv.end_ms < w_start or iv.start_ms > w_end:
                    continue
                x1, x2 = max(pad_l, x_of(iv.start_ms)), min(w_px - pad_r, x_of(iv.end_ms))
                if x2 > x1 + 0.5:
                    parts.append(
                        f'<rect x="{x1:.1f}" y="{ry}" width="{max(1.5, x2 - x1):.1f}" height="20" rx="3" '
                        f'fill="{col}" style="fill:{col}" opacity="0.88"/>'
                    )
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare theoretical scheduler timeline vs measured device trace.")
    p.add_argument("--profile", "--config", dest="profile", type=Path, required=True)
    p.add_argument("--schedule-trace", type=Path, required=True)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-svg", type=Path, default=None)
    p.add_argument("--scheduler", choices=("realtime", "fifo"), default="realtime")
    p.add_argument("--stages", default="", help="comma-separated topological stage order (defaults to profile order)")
    p.add_argument("--allowed-batch-json", default="")
    p.add_argument("--lanes-json", default="")
    p.add_argument("--scheduler-overrides", default="{}")
    p.add_argument("--title", default="Theory vs Measured Device Timeline")
    args = p.parse_args()

    profile = load_profile(args.profile)
    stage_names = tuple(s.strip() for s in args.stages.split(",") if s.strip()) if args.stages else tuple(
        profile.stages.keys()
    )
    pol_cfg = RealtimePolicyConfig.from_mapping(None, json.loads(args.scheduler_overrides or "{}"))
    actual, arrivals, t0_s = parse_schedule_trace(args.schedule_trace)
    allowed = (
        {k: tuple(int(x) for x in v) for k, v in json.loads(args.allowed_batch_json).items()}
        if args.allowed_batch_json
        else None
    )
    lanes = {k: int(v) for k, v in json.loads(args.lanes_json).items()} if args.lanes_json else None
    theory = simulate_theoretical(
        arrivals,
        profile,
        t0_s=t0_s,
        stage_names=stage_names,
        scheduler=args.scheduler,
        config=pol_cfg,
        allowed_batch_sizes=allowed,
        lanes_per_stage=lanes,
    )
    fid = compute_fidelity(actual, theory, stage_names=stage_names)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(fid, indent=2), encoding="utf-8")
    print("[FIDELITY]", json.dumps(fid, indent=2))
    if args.out_svg is not None:
        args.out_svg.parent.mkdir(parents=True, exist_ok=True)
        args.out_svg.write_text(
            render_gantt_svg(actual, theory, stage_names=stage_names, title=args.title),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
