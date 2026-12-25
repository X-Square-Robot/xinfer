#!/usr/bin/env python3
"""Calibrate single-device per-stage timings and pairwise interference matrix into a pure JSON profile.

Works across all accelerators (CUDA, Ascend NPU, and eager/CPU fallback), all registered models,
and all quantization precisions (bf16, mxfp8, hifp8, nvfp4). Outputs strictly Schema v2 pure JSON
with zero policy hyperparameters or per-stage override hacks.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import time
from types import MappingProxyType

import numpy as np
import torch

from xinfer import Policy
from xinfer.engine import batching
from xinfer.engine.device_images import DeviceImageDecoder
from xinfer.engine.executor import _to_device, allocate_outputs
from xinfer.engine.scheduler import (
    PROFILE_ROOT,
    ExecutionProfile,
    InterferenceEntry,
    MeasuredProvenance,
    StageTimingStats,
    TargetMetadata,
    canonical_model_slug,
    normalize_quant_label,
    save_profile,
)
from xinfer.frontend.protocol import read_requests
from xinfer.models.interface import DeviceImage, StageBatch
from xinfer.platforms.devices import device_module_for, device_properties_for, graph_api_for, warm_clocks


def _git_short_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mean, std = float(np.mean(arr)), float(np.std(arr))
    return {
        "mean_ms": mean,
        "std_ms": std,
        "cv": float(std / mean) if mean > 0 else 0.0,
        "min_ms": float(np.min(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


def _capture_graph(fn, stream, device: str, dev_mod, g_api, *, warmup: int = 8, pool=None):
    with dev_mod.stream(stream), torch.inference_mode():
        for _ in range(warmup):
            fn()
    dev_mod.synchronize(device)
    g = g_api.CUDAGraph()
    graph_kw = {"stream": stream} if pool is None else {"stream": stream, "pool": pool}
    with torch.inference_mode(), dev_mod.stream(stream), g_api.graph(g, **graph_kw):
        fn()
    dev_mod.synchronize(device)
    return g


def _bench_callable(runner, stream, device: str, dev_mod, *, iters: int = 40, warmup: int = 10) -> dict[str, float]:
    if dev_mod is None:
        with torch.inference_mode():
            for _ in range(warmup):
                runner()
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                runner()
                times.append((time.perf_counter() - t0) * 1000.0)
        return _stats(times)

    with dev_mod.stream(stream), torch.inference_mode():
        for _ in range(warmup):
            runner()
    dev_mod.synchronize(device)
    times = []
    for _ in range(iters):
        s, e = dev_mod.Event(enable_timing=True), dev_mod.Event(enable_timing=True)
        with dev_mod.stream(stream):
            s.record(stream)
            runner()
            e.record(stream)
        dev_mod.synchronize(device)
        times.append(float(s.elapsed_time(e)))
    return _stats(times)


def _stage_axes(model, stage: str) -> dict[str, int]:
    axes = dict(model.batch_axes)
    for h in model.handoffs:
        if h.producer == stage or h.consumer == stage:
            for k, spec in h.tensors.items():
                axes[k] = spec.batch_axis
    return axes


def _materialize_inputs(model, stage: str, views: list[dict]) -> MappingProxyType:
    if len(views) == 1:
        return MappingProxyType(dict(views[0]))
    axes = {k: _stage_axes(model, stage).get(k, 0) for k, v in views[0].items() if torch.is_tensor(v)}
    merged = batching.merge(views, axes, batching.ragged_inputs(model, stage))
    return MappingProxyType({k: merged[k] for k in merged})


def _build_stage_closures(model, preps: list[dict], device: str, dev_mod, *, max_batch_cap: int = 4):
    stage_names = [s.name for s in model.stage_graph]
    in_maps: list[dict] = []

    def _run_once(stage: str, view: dict) -> dict:
        sb = StageBatch(stage, 1, MappingProxyType(view))
        sb.out = allocate_outputs(model, stage, sb, device)
        with torch.inference_mode():
            model.stage_fn(model.stage_graph[stage])(sb)
        if dev_mod is not None:
            dev_mod.synchronize(device)
        return sb.out

    n_slots = max(4, max_batch_cap)
    base_prep = preps[0]
    for _slot in range(n_slots):
        m = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in base_prep.items()}
        for st in stage_names:
            if model.stage_graph.consumers(st):
                m.update(_run_once(st, m))
        in_maps.append(m)

    caps = model.capabilities().batch_sizes
    stages: dict[tuple[str, int, int], object] = {}
    for st in stage_names:
        fn = model.stage_fn(model.stage_graph[st])
        allowed = sorted(b for b in (set(caps.get(st, (1,))) | {1}) if 1 <= b <= max_batch_cap)
        for b in allowed:
            for slot in ((0, 1) if b == 1 else (0,)):
                views = [in_maps[slot]] if b == 1 else [in_maps[(slot + j) % len(in_maps)] for j in range(b)]
                x_proxy = _materialize_inputs(model, st, views)
                outs = allocate_outputs(model, st, StageBatch(st, b, x_proxy), device)
                sb = StageBatch(st, b, x_proxy, outs)
                stages[(st, b, slot)] = lambda sb=sb, fn=fn: fn(sb)
    return stages


def _bench_pair(fg_run, fg_s, bg_run, bg_s, fg_iso: float, bg_iso: float, device: str, dev_mod, *, iters: int = 25):
    bg_rep = max(2, int(math.ceil(1.6 * fg_iso / max(bg_iso, 0.2))) + 1)
    fg_rep = max(1, int(math.ceil(1.1 * bg_iso / max(fg_iso, 0.2))) if bg_iso > fg_iso else 1)
    for _ in range(3):
        with dev_mod.stream(bg_s):
            bg_run()
        with dev_mod.stream(fg_s):
            fg_run()
    dev_mod.synchronize(device)
    fg_t, bg_t = [], []
    for _ in range(iters):
        sb, eb = dev_mod.Event(enable_timing=True), dev_mod.Event(enable_timing=True)
        sf, ef = dev_mod.Event(enable_timing=True), dev_mod.Event(enable_timing=True)
        bar = dev_mod.Event()
        with dev_mod.stream(bg_s):
            bar.record(bg_s)
            sb.record(bg_s)
            for _ in range(bg_rep):
                bg_run()
            eb.record(bg_s)
        fg_s.wait_event(bar)
        with dev_mod.stream(fg_s):
            sf.record(fg_s)
            for _ in range(fg_rep):
                fg_run()
            ef.record(fg_s)
        dev_mod.synchronize(device)
        fg_t.append(float(sf.elapsed_time(ef)) / fg_rep)
        bg_t.append(float(sb.elapsed_time(eb)) / bg_rep)
    return _stats(fg_t), _stats(bg_t)


def _parse_op_backends(text: str | None) -> dict[str, str] | None:
    if not text:
        return None
    out: dict[str, str] = {}
    for item in text.split(","):
        if "=" in item:
            op, _, backend = item.partition("=")
            if op.strip() and backend.strip():
                out[op.strip()] = backend.strip()
    return out or None


def main() -> None:
    p = argparse.ArgumentParser(description="Calibrate pure JSON execution profile for any (model, arch, precision).")
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--quantization", default=None, help="quantization override (omitted when using quantization_config)"
    )
    p.add_argument("--model-options", default="{}")
    p.add_argument("--op-backends", default=None)
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--max-batch-cap", type=int, default=4)
    p.add_argument("--eager", action="store_true", help="measure eager stages without graph capture")
    p.add_argument("--evidence", default="", help="optional provenance note recorded in measured.evidence")
    p.add_argument("--out", type=Path, default=None, help="output JSON path (default: xinfer/profiles/scheduler/...)")
    p.add_argument("--json-dump", type=Path, default=None, help="optional raw timing statistics dump")
    args = p.parse_args()

    raw_reqs = read_requests(args.requests)
    if not raw_reqs:
        raise RuntimeError(f"no requests found in {args.requests}")

    extra_opts = json.loads(args.model_options) if args.model_options else {}
    if args.quantization and "quantization" not in extra_opts and "quantization_config" not in extra_opts:
        extra_opts["quantization"] = args.quantization
    op_backends = _parse_op_backends(args.op_backends)
    policy = Policy(
        args.model, args.checkpoint, device=args.device, cudagraphs=False, op_backends=op_backends, **extra_opts
    )
    try:
        platform = policy.platform
        dev_str = platform.device
        dev_obj = torch.device(dev_str)
        dev_mod = device_module_for(dev_str)
        use_graphs = (
            (not args.eager)
            and bool(platform.capabilities.cudagraphs)
            and (graph_api_for(dev_str) is not None)
        )
        g_api = graph_api_for(dev_str) if use_graphs else None
        props = device_properties_for(dev_str)
        eff_quant = getattr(policy.model, "quantization", None)
        if eff_quant is None:
            eff_quant = extra_opts.get("quantization")
        if eff_quant is None:
            eff_quant = extra_opts.get("quantization_config")
        if eff_quant is None:
            eff_quant = args.quantization or "bf16"
        quant_label = normalize_quant_label(eff_quant)
        model_slug = canonical_model_slug(args.model)
        out_path = args.out or (PROFILE_ROOT / model_slug / f"{props.arch}-{quant_label}.json")

        print(
            f"[CALIBRATE] model={model_slug} quant={quant_label} device={props.name} "
            f"({props.arch}, {props.compute_units} units, dev={dev_str}, graphs={use_graphs})",
            flush=True,
        )

        ctx = dev_mod.device(dev_obj) if dev_mod is not None else _nullcontext()
        with ctx:
            model = policy.model
            preps: list[dict] = []
            dec: DeviceImageDecoder | None = None
            try:
                for r in raw_reqs[:8]:
                    tensors = {k: _to_device(v, dev_obj) for k, v in policy.prepare(r).tensors.items()}
                    if any(isinstance(v, DeviceImage) for v in tensors.values()):
                        if dec is None:
                            dec = DeviceImageDecoder(dev_obj)
                        tensors = dec(tensors)
                    preps.append(tensors)
            finally:
                if dec is not None:
                    dec.close()
            if dev_mod is not None:
                dev_mod.synchronize(dev_str)
                warm_clocks(dev_str)

            stages = _build_stage_closures(model, preps, dev_str, dev_mod, max_batch_cap=args.max_batch_cap)
            stage_names = [s.name for s in model.stage_graph]
            terminal = {s.name for s in model.stage_graph if not model.stage_graph.consumers(s.name)}
            hi_prio = platform.capabilities.lower_stage_priority("high")

            def _make_stage_stream(stage_name: str):
                if dev_mod is None:
                    return None
                if platform.capabilities.stream_priorities and stage_name in terminal and hi_prio != 0:
                    return dev_mod.Stream(device=dev_str, priority=hi_prio)
                return dev_mod.Stream(device=dev_str)

            # Every (stage, slot) gets its own dedicated stream & graph pool so stream-keyed
            # workspaces/barriers (e.g. SM120 Stream-K GEMMs) are strictly disjoint during co-execution.
            isolated: dict[str, dict] = {}
            runners_b1: dict[tuple[str, int], object] = {}
            streams_b1: dict[tuple[str, int], object] = {}
            stage_timings: dict[str, dict[int, StageTimingStats]] = {}
            caps = model.capabilities().batch_sizes

            for st in stage_names:
                st_s0 = _make_stage_stream(st)
                st_pool0 = g_api.graph_pool_handle() if (use_graphs and g_api is not None) else None
                timings_b: dict[int, StageTimingStats] = {}
                allowed = sorted(b for b in (set(caps.get(st, (1,))) | {1}) if 1 <= b <= args.max_batch_cap)
                for b in allowed:
                    if (st, b, 0) not in stages:
                        continue
                    if use_graphs and g_api is not None:
                        g = _capture_graph(stages[(st, b, 0)], st_s0, dev_str, dev_mod, g_api, pool=st_pool0)
                        run_fn = g.replay
                    else:
                        run_fn = stages[(st, b, 0)]
                    st_m = _bench_callable(run_fn, st_s0, dev_str, dev_mod, iters=args.iters)
                    isolated[f"{st}:B{b}"] = st_m
                    timings_b[b] = StageTimingStats(
                        p50_ms=st_m["p50_ms"],
                        p95_ms=st_m["p95_ms"],
                        p99_ms=st_m["p99_ms"],
                        mean_ms=st_m["mean_ms"],
                        cv=st_m["cv"],
                    )
                    print(
                        f"  ISO {st}:B{b} p50={st_m['p50_ms']:.3f}ms p95={st_m['p95_ms']:.3f}ms "
                        f"p99={st_m['p99_ms']:.3f}ms cv={st_m['cv']:.4f}",
                        flush=True,
                    )
                    if b == 1:
                        runners_b1[(st, 0)] = run_fn
                        streams_b1[(st, 0)] = st_s0
                        if (st, 1, 1) in stages:
                            st_s1 = _make_stage_stream(st)
                            if use_graphs and g_api is not None:
                                st_pool1 = g_api.graph_pool_handle()
                                g1 = _capture_graph(stages[(st, 1, 1)], st_s1, dev_str, dev_mod, g_api, pool=st_pool1)
                                runners_b1[(st, 1)] = g1.replay
                            else:
                                runners_b1[(st, 1)] = stages[(st, 1, 1)]
                            streams_b1[(st, 1)] = st_s1
                stage_timings[st] = timings_b

            interf: dict[tuple[str, str], InterferenceEntry] = {}
            raw_interf: dict[str, dict] = {}
            if dev_mod is not None:
                for fg in stage_names:
                    for bg in stage_names:
                        bg_slot = 1 if (fg == bg and (bg, 1) in runners_b1) else 0
                        if (fg, 0) not in runners_b1 or (bg, bg_slot) not in runners_b1:
                            continue
                        fg_s = streams_b1[(fg, 0)]
                        bg_s = streams_b1[(bg, bg_slot)]
                        fg_iso = isolated[f"{fg}:B1"]["p50_ms"]
                        bg_iso = isolated[f"{bg}:B1"]["p50_ms"]
                        fg_st, _ = _bench_pair(
                            runners_b1[(fg, 0)], fg_s, runners_b1[(bg, bg_slot)], bg_s,
                            fg_iso, bg_iso, dev_str, dev_mod, iters=max(15, args.iters // 2),
                        )
                        alpha = fg_st["p50_ms"] / max(fg_iso, 1e-3)
                        interf[(fg, bg)] = InterferenceEntry(
                            p50_ms=fg_st["p50_ms"],
                            p95_ms=fg_st["p95_ms"],
                            p99_ms=fg_st["p99_ms"],
                            alpha=alpha,
                        )
                        raw_interf[f"{fg}||{bg}"] = {**fg_st, "alpha": alpha}
                        print(f"  INTERF {fg}||{bg}: p50={fg_st['p50_ms']:.3f}ms alpha={alpha:.3f}", flush=True)

            now_utc = datetime.now(timezone.utc)
            profile = ExecutionProfile(
                target=TargetMetadata(
                    model=model_slug,
                    arch=props.arch,
                    device_type=props.device_type,
                    quantization=quant_label,
                    device_name=props.name,
                    compute_units=props.compute_units,
                    hw_stream_priorities=bool(platform.capabilities.stream_priorities),
                ),
                measured=MeasuredProvenance(
                    method="benchmarks/rt_calibrate.py",
                    commit=_git_short_commit(),
                    date=now_utc.strftime("%Y-%m-%d"),
                    timestamp_utc=now_utc.isoformat(),
                    iters=args.iters,
                    evidence=args.evidence or f"{props.arch} {quant_label} {'graphed' if use_graphs else 'eager'}",
                ),
                stages=stage_timings,
                interference_matrix=interf,
            )
            save_profile(profile, out_path)
            print(f"[CALIBRATE] wrote pure JSON profile: {out_path}", flush=True)
            if args.json_dump is not None:
                args.json_dump.parent.mkdir(parents=True, exist_ok=True)
                args.json_dump.write_text(
                    json.dumps({"isolated": isolated, "interference": raw_interf}, indent=2),
                    encoding="utf-8",
                )
    finally:
        policy.close()


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


if __name__ == "__main__":
    main()
