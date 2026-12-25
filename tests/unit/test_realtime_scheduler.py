"""Unit tests for the unified FIFO / DAG-RTOS scheduler, pure JSON execution profiles, and Engine integration."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
import torch

from tools.rt_timeline_compare import compute_fidelity, parse_schedule_trace, render_gantt_svg, simulate_theoretical
from xinfer.config import ConfigError, ExplicitSettings, TunedTable, resolve
from xinfer.config.rpu import resolve as resolve_rpu
from xinfer.engine import batching
from xinfer.engine.core import Engine, EngineConfig
from xinfer.engine.scheduler import (
    PROFILE_ROOT,
    PROFILE_SCHEMA_VERSION,
    ActiveDispatch,
    ActiveLedger,
    DispatchKernel,
    DispatchState,
    ExecutionProfile,
    FifoPolicy,
    InterferenceEntry,
    MeasuredProvenance,
    PhaseArrivalForecaster,
    RealtimeDAGPolicy,
    RealtimePolicyConfig,
    RequestMeta,
    StageTimingStats,
    TargetMetadata,
    TaskDAG,
    canonical_model_slug,
    create_scheduler,
    find_profile,
    load_profile,
    normalize_quant_label,
    save_profile,
)
from xinfer.entrypoints.serve import parse_args as parse_serve_args
from xinfer.models.interface import (
    Capabilities,
    HandoffSpec,
    OutputSpec,
    PreparedRequest,
    Stage,
    StageGraph,
    TensorSpec,
    VLAModel,
)
from xinfer.platforms.interface import Platform, PlatformCapabilities


def _cpu_platform() -> Platform:
    return Platform(
        name="cpu",
        device="cpu",
        capabilities=PlatformCapabilities(
            device_type="cpu",
            arch=None,
            cudagraphs=False,
            stream_priorities=False,
            unified_memory=False,
            multiprocess_service=None,
            sm_count=0,
            total_memory_bytes=0,
        ),
    )


def _rpu_platform() -> Platform:
    return Platform(
        name="rpu-test",
        device="rpu:0",
        capabilities=PlatformCapabilities(
            device_type="rpu",
            arch="rpu-tp8",
            execution_model="explicit-completion",
            cudagraphs=False,
            stream_priorities=False,
            unified_memory=False,
            multiprocess_service=None,
            sm_count=0,
            total_memory_bytes=0,
        ),
    )


def _vla_graph() -> StageGraph:
    return StageGraph(
        Stage("vision", "run_vision"),
        Stage("prefill", "run_prefill", depends_on="vision"),
        Stage("action", "run_action", depends_on="prefill"),
    )


def _sample_profile(
    *,
    arch: str = "sm120",
    quant: str = "mxfp8",
    hw_prio: bool = True,
    action_b2_ms: float = 2.49,
    action_b4_ms: float = 3.38,
    action_self_alpha: float = 1.13,
) -> ExecutionProfile:
    a1 = 2.14
    return ExecutionProfile(
        target=TargetMetadata(
            model="wall-oss-1.0-nano",
            arch=arch,
            device_type="cuda" if arch.startswith("sm") else "ascend",
            quantization=quant,
            device_name="TestDevice",
            compute_units=170,
            hw_stream_priorities=hw_prio,
        ),
        measured=MeasuredProvenance(commit="test123", date="2026-12-25", iters=20, evidence="unit-test"),
        stages={
            "vision": {1: StageTimingStats(1.88, 1.89, 1.90, 1.88, 0.002)},
            "prefill": {1: StageTimingStats(4.28, 4.31, 4.32, 4.28, 0.005)},
            "action": {
                1: StageTimingStats(a1, a1 + 0.02, a1 + 0.03, a1, 0.002),
                2: StageTimingStats(action_b2_ms, action_b2_ms + 0.02, action_b2_ms + 0.03, action_b2_ms, 0.002),
                4: StageTimingStats(action_b4_ms, action_b4_ms + 0.02, action_b4_ms + 0.03, action_b4_ms, 0.002),
            },
        },
        interference_matrix={
            ("vision", "vision"): InterferenceEntry(2.96, 3.00, 3.05, 1.576),
            ("vision", "prefill"): InterferenceEntry(4.08, 4.12, 4.15, 2.170),
            ("vision", "action"): InterferenceEntry(2.35, 2.38, 2.40, 1.247),
            ("prefill", "vision"): InterferenceEntry(6.03, 6.08, 6.12, 1.410),
            ("prefill", "prefill"): InterferenceEntry(7.45, 7.50, 7.55, 1.742),
            ("prefill", "action"): InterferenceEntry(5.46, 5.50, 5.55, 1.278),
            ("action", "vision"): InterferenceEntry(3.75, 3.80, 3.85, 1.750),
            ("action", "prefill"): InterferenceEntry(3.73, 3.78, 3.82, 1.740),
            ("action", "action"): InterferenceEntry(
                a1 * action_self_alpha,
                a1 * action_self_alpha + 0.05,
                a1 * action_self_alpha + 0.08,
                action_self_alpha,
            ),
        },
    )


class _DummyReq:
    __slots__ = ("id", "robot", "deadline_s", "submitted_at", "events", "dispatched", "future", "inputs_ready")

    def __init__(self, rid: int, deadline_s: float, *, robot: str = "r0", submitted_at: float = 0.0) -> None:
        self.id = rid
        self.robot = robot
        self.deadline_s = deadline_s
        self.submitted_at = submitted_at
        self.events: dict[str, object] = {}
        self.dispatched: set[str] = set()
        self.future = None
        self.inputs_ready = None


# ---------------------------------------------------------------------------
# 1. Pure JSON ExecutionProfile Schema v2 & Bundled Profile Registry
# ---------------------------------------------------------------------------


def test_execution_profile_json_roundtrip_and_strict_schema(tmp_path: Path):
    prof = _sample_profile()
    out = tmp_path / "sm120-mxfp8.json"
    save_profile(prof, out)
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["schema_version"] == PROFILE_SCHEMA_VERSION
    assert set(raw) == {"schema_version", "target", "measured", "stages", "interference_matrix"}
    loaded = load_profile(out)
    assert loaded.target == prof.target
    assert loaded.stages["action"][4].p50_ms == pytest.approx(3.38)
    assert loaded.interference_matrix[("action", "action")].alpha == pytest.approx(1.13)

    # Reject policy/mechanism keys strictly (separation of profile vs policy)
    for forbidden in ("policy", "ingress_decode", "vertex_coalesce_ms"):
        bad = dict(raw)
        bad[forbidden] = {}
        bad_path = tmp_path / f"bad_{forbidden}.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="unsupported key"):
            load_profile(bad_path)

    # Reject bad schema version
    bad_ver = dict(raw, schema_version=1)
    ver_path = tmp_path / "bad_ver.json"
    ver_path.write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_profile(ver_path)

    # Reject non-monotonic quantiles (including p95 > p99 and interference quantiles)
    with pytest.raises(ValueError, match="invalid quantile ordering"):
        StageTimingStats(p50_ms=5.0, p95_ms=4.0, p99_ms=6.0, mean_ms=5.0)
    with pytest.raises(ValueError, match="invalid quantile ordering"):
        StageTimingStats(p50_ms=5.0, p95_ms=7.0, p99_ms=6.0, mean_ms=5.0)
    with pytest.raises(ValueError, match="invalid interference quantile ordering"):
        InterferenceEntry(p50_ms=5.0, p95_ms=6.0, p99_ms=4.0, alpha=1.2)

    # Reject unsupported keys nested inside target / measured / timings / interference
    bad_target = json.loads(json.dumps(raw))
    bad_target["target"]["policy_override"] = 1
    bad_t_path = tmp_path / "bad_target.json"
    bad_t_path.write_text(json.dumps(bad_target), encoding="utf-8")
    with pytest.raises(ValueError, match="target has unsupported key"):
        load_profile(bad_t_path)

    bad_meas = json.loads(json.dumps(raw))
    bad_meas["measured"]["unknown_field"] = True
    bad_m_path = tmp_path / "bad_meas.json"
    bad_m_path.write_text(json.dumps(bad_meas), encoding="utf-8")
    with pytest.raises(ValueError, match="measured has unsupported key"):
        load_profile(bad_m_path)


def test_quant_and_model_slug_normalization():
    assert normalize_quant_label(None) == "bf16"
    assert normalize_quant_label("BF16") == "bf16"
    assert normalize_quant_label("HiFP8") == "hifp8"
    assert normalize_quant_label("hifloat8") == "hifp8"
    assert normalize_quant_label("mxfp8_e4m3") == "mxfp8"
    assert normalize_quant_label("nvfp4_e2m1") == "nvfp4"
    assert normalize_quant_label({"vision": "bf16", "action": "hifp8"}) == "hifp8"
    assert normalize_quant_label({"vision": "mxfp8", "action": "hifp8"}) == "hifp8-mxfp8"
    assert find_profile("wall-oss-1.0-nano", "ascend950dt9582", {"vision": "mxfp8", "action": "hifp8"}) is None
    assert canonical_model_slug("Wall-OSS-1.0-Nano") == "wall-oss-1.0-nano"
    assert canonical_model_slug("pkg.mod:wall_oss_0_5") == "wall-oss-0-5"


def test_all_bundled_json_profiles_are_pure_and_resolvable():
    files = sorted(PROFILE_ROOT.glob("*/*.json"))
    assert len(files) >= 10, f"expected >= 10 calibrated JSON profiles, found {len(files)}"
    for path in files:
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert "policy" not in raw and "ingress_decode" not in raw
        prof = load_profile(path)
        assert prof.schema_version == PROFILE_SCHEMA_VERSION
        assert prof.stages and prof.interference_matrix
        assert find_profile(prof.target.model, prof.target.arch, prof.target.quantization) == path
    # Strict precision lookup: never silently fall back from a missing precision to bf16
    assert find_profile("wall-oss-0.5", "sm120", "hifp8") is None


# ---------------------------------------------------------------------------
# 2. TaskDAG & Pareto Batch-vs-Parallel Dominance on Arbitrary Topologies
# ---------------------------------------------------------------------------


def test_task_dag_arbitrary_diamond_and_multi_sink_topologies():
    diamond = StageGraph(
        Stage("ingest", "f0"),
        Stage("branch_a", "fa", depends_on="ingest"),
        Stage("branch_b", "fb", depends_on="ingest"),
        Stage("fuse", "f_out", depends_on=("branch_a", "branch_b")),
    )
    prof = ExecutionProfile(
        target=TargetMetadata(model="diamond", arch="test", quantization="bf16"),
        stages={
            "ingest": {1: StageTimingStats(2.0, 2.1, 2.2, 2.0)},
            "branch_a": {1: StageTimingStats(3.0, 3.1, 3.2, 3.0)},
            "branch_b": {1: StageTimingStats(5.0, 5.1, 5.2, 5.0)},
            "fuse": {1: StageTimingStats(4.0, 4.2, 4.5, 4.0), 2: StageTimingStats(5.5, 5.8, 6.0, 5.5)},
        },
    )
    dag = TaskDAG(diamond, prof)
    assert dag.sources == ("ingest",)
    assert dag.sinks == ("fuse",)
    assert dag.priority_tier("fuse") == "high"
    assert dag.priority_tier("ingest") == "normal"
    # Critical path from ingest goes through slower branch_b (5.2) + fuse (4.5) = 9.7 ms
    assert dag.tail_critical_path_ms("ingest", quantile="p99") == pytest.approx(9.7)
    assert dag.marginal_coalesce_window_ms("fuse", 1, 2) > 0.0

    # Online EWMA updates invalidate cached durations cleanly
    before = dag.duration_ms("ingest", 1, quantile="p50")
    dag.observe("ingest", 1, 8.0)
    assert dag.duration_ms("ingest", 1, quantile="p50") > before


def test_pareto_batch_dominance_rejects_dominated_batch_sizes():
    # Emulate Ascend wall-oss-0.5 where B=2/B=4 are slower per-request than 2 parallel B=1 lanes
    prof = _sample_profile(
        arch="ascend950dt9582",
        quant="bf16",
        hw_prio=False,
        action_b2_ms=6.00,  # > 2 * 2.14 = 4.28 (negative saving!)
        action_b4_ms=7.00,  # 1.75 ms/req > 0.5 * 2.14 * 1.13 = 1.21 ms/req (dominated by parallel!)
        action_self_alpha=1.13,
    )
    dag = TaskDAG(_vla_graph(), prof)
    assert not dag.batch_dominates_parallel("action", 2, margin=0.0)
    assert not dag.batch_dominates_parallel("action", 4, margin=0.0)

    pol = RealtimeDAGPolicy(dag, RealtimePolicyConfig(), hw_stream_priorities=False)
    now = 100.0
    reqs = [_DummyReq(i, now + 0.15) for i in range(4)]
    metas = {r.id: RequestMeta(r.id, f"r{r.id}", now, 150.0, r.deadline_s) for r in reqs}
    cmd = pol.decide_dispatch(
        DispatchState(
            now_s=now,
            ready_by_stage={"vision": [], "prefill": [], "action": reqs},
            waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
            free_lane_fn=lambda _v: 0,
            batch_key_fn=lambda _v, _r: ("k",),
            requests_by_id=metas,
            allowed_batch_sizes={"vision": (1,), "prefill": (1,), "action": (1, 2, 4)},
            lane_capacity_by_stage={"vision": 2, "prefill": 2, "action": 2},
            waiting_count=0,
            device_inflight=4,
            ledger=ActiveLedger(),
        )
    )
    assert cmd is not None and cmd.stage == "action" and len(cmd.requests) == 1

    # Conversely, when B=4 strictly dominates 2 parallel B=1 lanes, B=4 is selected
    prof_dom = _sample_profile(arch="sm120", quant="mxfp8", hw_prio=True, action_b2_ms=2.49, action_b4_ms=3.38)
    dag_dom = TaskDAG(_vla_graph(), prof_dom)
    assert dag_dom.batch_dominates_parallel("action", 4, margin=0.0)
    pol_dom = RealtimeDAGPolicy(dag_dom, RealtimePolicyConfig(), hw_stream_priorities=True)
    cmd_dom = pol_dom.decide_dispatch(
        DispatchState(
            now_s=now,
            ready_by_stage={"vision": [], "prefill": [], "action": reqs},
            waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
            free_lane_fn=lambda _v: 0,
            batch_key_fn=lambda _v, _r: ("k",),
            requests_by_id=metas,
            allowed_batch_sizes={"vision": (1,), "prefill": (1,), "action": (1, 2, 4)},
            lane_capacity_by_stage={"vision": 2, "prefill": 2, "action": 2},
            waiting_count=0,
            device_inflight=4,
            ledger=ActiveLedger(),
        )
    )
    assert cmd_dom is not None and cmd_dom.stage == "action" and len(cmd_dom.requests) == 4


# ---------------------------------------------------------------------------
# 3. EDF Admission, Blocking Guard, Shared-Slack RTA, and Phase Forecaster
# ---------------------------------------------------------------------------


def test_edf_admission_and_phase_forecaster():
    dag = TaskDAG(_vla_graph(), _sample_profile())
    pol = RealtimeDAGPolicy(dag, RealtimePolicyConfig())
    now = 100.0
    waiting = [
        _DummyReq(1, now + 0.40, submitted_at=now),
        _DummyReq(2, now + 0.08, submitted_at=now + 0.001),
        _DummyReq(3, now + 0.15, submitted_at=now + 0.002),
    ]
    assert pol.select_admission_index(waiting, now_s=now) == 1
    assert FifoPolicy(dag).select_admission_index(waiting, now_s=now) == 0

    fc = PhaseArrivalForecaster()
    for i in range(6):
        fc.observe("robot-0", 10.0 + i * 0.175, 150.0)
    assert fc.locked_period_ms("robot-0") == pytest.approx(175.0, abs=1.0)
    fc.remove_robot("robot-0")
    assert fc.locked_period_ms("robot-0") is None


def test_shared_slack_rta_protects_urgent_sink_from_slack_upstream():
    dag = TaskDAG(_vla_graph(), _sample_profile(arch="sm120", quant="mxfp8"))
    ledger = ActiveLedger()
    now = 50.0
    # Urgent action active with tight remaining slack (~1.0 ms); prefill slows action by alpha=1.74 (~1.58 ms induced)
    ledger.register_dispatch(
        now_s=now,
        dag=dag,
        dispatch=ActiveDispatch(
            stream_id="action_0",
            stage="action",
            lane_index=0,
            start_s=now,
            expected_end_s=now + 0.00214,
            batch_size=1,
            request_ids=(1,),
            min_deadline_s=now + 0.0032,
            priority_class="urgent",
        ),
    )
    assert not ledger.check_shared_slack_admission(
        "prefill",
        now,
        dag,
        cand_deadline_s=now + 0.400,
        cand_priority_class="slack",
        saturated=True,
    )
    # Same-urgency urgent candidate with close deadline is not blocked by mixed-criticality guard
    assert ledger.check_shared_slack_admission(
        "prefill",
        now,
        dag,
        cand_deadline_s=now + 0.0030,
        cand_priority_class="urgent",
        saturated=True,
    )


# ---------------------------------------------------------------------------
# 4. Unified Engine Execution (FIFO & Realtime), Tracing, RPU, Config, & Batching
# ---------------------------------------------------------------------------


class _TwoStageToy(VLAModel):
    stage_graph = StageGraph(Stage("enc", "run_enc"), Stage("dec", "run_dec", depends_on="enc"))
    handoffs = (HandoffSpec("enc", "dec", {"h": TensorSpec(batch_axis=0)}),)

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.order_seen: list[tuple[str, list[float]]] = []
        self._lock = threading.Lock()

    def capabilities(self) -> Capabilities:
        return Capabilities(num_steps=1, batch_sizes={"enc": (1,), "dec": (1, 2, 4)})

    def stage_outputs(self, stage: str, batch):
        if stage == "enc":
            return {"h": OutputSpec((batch.batch_size, 4), torch.float32)}
        return {"y": OutputSpec((batch.batch_size, 4), torch.float32)}

    def run_enc(self, batch):
        if self.delay_s:
            time.sleep(self.delay_s)
        batch.out["h"].copy_(batch.inputs["x"] + 1.0)

    def run_dec(self, batch):
        vals = [float(batch.inputs["h"][i, 0]) for i in range(batch.batch_size)]
        with self._lock:
            self.order_seen.append(("dec", vals))
        batch.out["y"].copy_(batch.inputs["h"] * 2.0)


@pytest.mark.parametrize("scheduler_kind", ["fifo", "realtime"])
def test_unified_engine_executes_both_policies_and_emits_verifiable_trace(scheduler_kind: str, tmp_path: Path):
    prof = ExecutionProfile(
        target=TargetMetadata(model="toy", arch="cpu", device_type="cpu", quantization="bf16"),
        stages={
            "enc": {1: StageTimingStats(1.0, 1.1, 1.2, 1.0, 0.01)},
            "dec": {
                1: StageTimingStats(2.0, 2.2, 2.4, 2.0, 0.01),
                2: StageTimingStats(2.6, 2.8, 3.0, 2.6, 0.01),
                4: StageTimingStats(3.2, 3.4, 3.6, 3.2, 0.01),
            },
        },
    )
    trace_path = tmp_path / f"{scheduler_kind}.jsonl"
    model = _TwoStageToy()
    cfg = EngineConfig(
        scheduler=scheduler_kind,
        scheduler_profile=prof if scheduler_kind == "realtime" else None,
        schedule_trace_out=str(trace_path),
        max_batch={"dec": 4},
        max_running_requests=8,
    )
    eng = Engine(model, _cpu_platform(), cfg)
    try:
        futs = [
            eng.submit(
                PreparedRequest({"x": torch.full((1, 4), float(i))}),
                robot=f"r{i}",
                budget_ms=80.0 if i % 2 == 0 else 300.0,
            )
            for i in range(6)
        ]
        for i, fut in enumerate(futs):
            res = fut.result(timeout=10)
            assert torch.equal(res["y"], torch.full((1, 4), (float(i) + 1.0) * 2.0))
        eng.disconnect_robot("r0")
    finally:
        eng.shutdown()

    assert trace_path.is_file() and trace_path.stat().st_size > 0
    records = [json.loads(ln) for ln in trace_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    kinds = {r["kind"] for r in records}
    assert {"arrive", "ready", "dispatch", "gpu_end", "complete"}.issubset(kinds)
    assert sum(1 for r in records if r["kind"] == "complete") == 6
    actual, arrivals, t0 = parse_schedule_trace(trace_path)
    theory = simulate_theoretical(arrivals, prof, t0_s=t0, scheduler=scheduler_kind)
    fid = compute_fidelity(actual, theory)
    assert fid["matched_stages"] == 12
    svg = render_gantt_svg(actual, theory)
    assert "<svg" in svg and 'fill="#' in svg


def test_config_resolution_rpu_rejection_and_cli_parsing(tmp_path: Path):
    model = _TwoStageToy()
    cpu = _cpu_platform()
    res_rt = resolve(model, cpu, model_name="unknown-toy", explicit=ExplicitSettings(scheduler="realtime"), tuned=None)
    assert res_rt.value("scheduler") == "realtime"
    assert res_rt.settings["scheduler_profile"].source == "online:ewma"
    assert res_rt.engine_config().scheduler == "realtime"

    # Explicit JSON profile loading
    p = tmp_path / "p.json"
    save_profile(_sample_profile(), p)
    res_p = resolve(
        model,
        cpu,
        model_name="wall-oss-1.0-nano",
        explicit=ExplicitSettings(scheduler="realtime", scheduler_profile=str(p)),
        tuned=None,
    )
    assert res_p.settings["scheduler_profile"].source == "explicit"
    assert isinstance(res_p.engine_config().scheduler_profile, ExecutionProfile)

    # TunedTable.max_batch honored under FIFO and skipped under realtime
    tt = TunedTable(
        "toy/cpu-bf16",
        lanes={"enc": 1, "dec": 1},
        measured={"commit": "abc", "date": "2026-12-25", "method": "t", "evidence": "t"},
        max_batch={"dec": 2},
    )
    assert resolve(model, cpu, model_name="toy", tuned=tt).value("batch_sizes.dec") == [1, 2]
    assert (
        resolve(model, cpu, model_name="toy", explicit=ExplicitSettings(scheduler="realtime"), tuned=tt).value(
            "batch_sizes.dec"
        )
        == [1, 2, 4]
    )

    # RPU rejects realtime cleanly
    with pytest.raises(ConfigError, match="fifo"):
        resolve_rpu(
            model, _rpu_platform(), model_name="toy", explicit=ExplicitSettings(scheduler="realtime"), tuned=None
        )

    # serve CLI defaults to realtime and accepts --scheduler-profile / --scheduler-config / --scheduler-overrides
    args = parse_serve_args(["--model", "m", "--checkpoint", "c"])
    assert args.scheduler == "realtime" and args.default_budget_ms == 150.0
    args2 = parse_serve_args(
        ["--model", "m", "--checkpoint", "c", "--scheduler", "fifo", "--scheduler-profile", str(p)]
    )
    assert args2.scheduler == "fifo" and args2.scheduler_profile == str(p)

    # create_scheduler rejects unknown kind
    with pytest.raises(ValueError, match="unknown scheduler"):
        create_scheduler("bogus", stage_graph=_vla_graph())


def test_merged_inputs_copy_into_and_peek_meta():
    views = [
        {"a": torch.tensor([[1.0, 2.0]]), "kv": torch.tensor([[[1.0], [2.0]]]), "tag": "ok"},
        {"a": torch.tensor([[3.0, 4.0]]), "kv": torch.tensor([[[5.0], [6.0], [7.0]]]), "tag": "ok"},
    ]
    merged = batching.merge(views, {"a": 0, "kv": 0}, {"kv": (0, 1)}, reads={"a", "kv", "tag"})
    assert merged.peek_meta("a") == (True, ((2, 2), torch.float32))
    assert merged.peek_meta("kv") == (True, ((2, 3, 1), torch.float32))
    assert merged.peek_meta("kv_lengths") == (True, ((2,), torch.int32))
    assert merged.peek_meta("tag") == (False, "ok")
    dst_a = torch.empty((2, 2), dtype=torch.float32)
    dst_kv = torch.empty((2, 3, 1), dtype=torch.float32)
    dst_len = torch.empty((2,), dtype=torch.int32)
    merged.copy_into("a", dst_a)
    merged.copy_into("kv", dst_kv)
    merged.copy_into("kv_lengths", dst_len)
    assert torch.equal(dst_a, torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    assert torch.equal(dst_len, torch.tensor([2, 3], dtype=torch.int32))
    assert torch.equal(dst_kv[0], torch.tensor([[0.0], [1.0], [2.0]]))
    assert torch.equal(dst_kv[1], torch.tensor([[5.0], [6.0], [7.0]]))


def test_dispatch_kernel_ingress_queue_edf_vs_fifo():
    dag = TaskDAG(_vla_graph(), _sample_profile())
    k_rt = DispatchKernel(dag, prioritized_ingress=True)
    k_rt.ingress.push(30.0, 1, "late")
    k_rt.ingress.push(10.0, 2, "urgent")
    k_rt.ingress.push(20.0, 3, "mid")
    assert k_rt.ingress.pop_batch(2) == ["urgent", "mid"]
    assert k_rt.ingress.pop_batch(2) == ["late"]
    k_rt.ingress.close()
    assert k_rt.ingress.pop_batch(1) is None

    k_fifo = DispatchKernel(dag, prioritized_ingress=False)
    k_fifo.ingress.push(30.0, 1, "first")
    k_fifo.ingress.push(10.0, 2, "second")
    assert k_fifo.ingress.pop_batch(2) == ["first", "second"]


def test_realtime_engine_online_ewma_without_profile():
    model = _TwoStageToy(delay_s=0.002)
    eng = Engine(
        model,
        _cpu_platform(),
        EngineConfig(scheduler="realtime", scheduler_profile=None, max_batch={"dec": 2}),
    )
    try:
        assert eng.scheduler_profile is None
        before = eng.scheduler_dag.duration_ms("enc", 1, quantile="p50")
        for i in range(4):
            res = eng.run(PreparedRequest({"x": torch.full((1, 4), float(i))}))
            assert torch.equal(res["y"], torch.full((1, 4), (float(i) + 1.0) * 2.0))
        after = eng.scheduler_dag.duration_ms("enc", 1, quantile="p50")
        assert after != before
    finally:
        eng.shutdown()


def test_realtime_engine_cancellation_releases_slots():
    gate = threading.Event()

    class _GatedToy(_TwoStageToy):
        def run_enc(self, batch):
            gate.wait(timeout=5.0)
            super().run_enc(batch)

    eng = Engine(
        _GatedToy(),
        _cpu_platform(),
        EngineConfig(scheduler="realtime", max_running_requests=1, max_queued_requests=4),
    )
    try:
        f1 = eng.submit(PreparedRequest({"x": torch.ones(1, 4)}), robot="r1", budget_ms=100.0)
        f2 = eng.submit(PreparedRequest({"x": torch.ones(1, 4)}), robot="r2", budget_ms=100.0)
        assert f2.cancel()
        gate.set()
        assert torch.equal(f1.result(timeout=10)["y"], torch.full((1, 4), 4.0))
        deadline = time.perf_counter() + 5.0
        while eng.slots.in_use() != 0 and time.perf_counter() < deadline:
            time.sleep(0.01)
        assert eng.slots.in_use() == 0
    finally:
        gate.set()
        eng.shutdown()


def test_rpu_engine_rejects_realtime_scheduler():
    from xinfer.engine.rpu.engine import RpuEngine

    with pytest.raises(ValueError, match="fifo"):
        RpuEngine(
            _TwoStageToy(),
            _rpu_platform(),
            EngineConfig(
                scheduler="realtime",
                max_running_requests=1,
                max_queued_requests=1,
                per_robot_inflight=1,
            ),
        )


def test_funneled_sink_batches_b2_without_useless_hold():
    """Verify Pareto batch-vs-parallel consistency under both kappa=2 and funneled kappa=1."""
    # sm120-mxfp8-like profile: B=2 (2.49/2=1.245) is slightly > 0.5*C(A||A) (1.211),
    # while B=4 (3.38/4=0.845) strictly dominates parallel execution.
    prof = _sample_profile(arch="sm120", quant="mxfp8", hw_prio=True, action_b2_ms=2.49, action_b4_ms=3.38)
    dag = TaskDAG(_vla_graph(), prof)
    assert not dag.batch_dominates_parallel("action", 2, margin=0.0)
    assert dag.batch_dominates_parallel("action", 4, margin=0.0)

    now = 100.0
    reqs = [_DummyReq(i, now + 0.15) for i in range(6)]
    metas = {r.id: RequestMeta(r.id, f"r{r.id}", now, 150.0, r.deadline_s) for r in reqs}

    # Under default kappa=2 with only 2 ready requests (where B=2 does not beat 2 parallel lanes),
    # policy dispatches B=1 immediately on lane 0 so lane 1 can run req 1 in parallel (no useless hold).
    pol_par = RealtimeDAGPolicy(dag, RealtimePolicyConfig(sink_funnel_inflight=4), hw_stream_priorities=True)
    cmd_par = pol_par.decide_dispatch(
        DispatchState(
            now_s=now,
            ready_by_stage={"vision": [], "prefill": [], "action": reqs[:2]},
            waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
            free_lane_fn=lambda _v: 0,
            batch_key_fn=lambda _v, _r: ("k",),
            requests_by_id=metas,
            allowed_batch_sizes={"vision": (1,), "prefill": (1,), "action": (1, 2, 3, 4)},
            lane_capacity_by_stage={"vision": 2, "prefill": 2, "action": 2},
            waiting_count=0,
            device_inflight=0,
            ledger=ActiveLedger(),
        )
    )
    assert cmd_par is not None and cmd_par.stage == "action" and len(cmd_par.requests) == 1

    # Once funneled onto 1 lane (kappa=1), B=2 beats serial B=1 and must be dispatched immediately.
    pol = RealtimeDAGPolicy(
        dag,
        RealtimePolicyConfig(sink_funnel_inflight=4, vertex_concurrency_caps={"action": 1}),
        hw_stream_priorities=True,
    )
    cmd = pol.decide_dispatch(
        DispatchState(
            now_s=now,
            ready_by_stage={"vision": [], "prefill": [], "action": reqs[:2]},
            waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
            free_lane_fn=lambda _v: 0,
            batch_key_fn=lambda _v, _r: ("k",),
            requests_by_id=metas,
            allowed_batch_sizes={"vision": (1,), "prefill": (1,), "action": (1, 2, 3, 4)},
            lane_capacity_by_stage={"vision": 2, "prefill": 2, "action": 2},
            waiting_count=0,
            device_inflight=0,
            ledger=ActiveLedger(),
        )
    )
    assert cmd is not None and cmd.stage == "action" and len(cmd.requests) == 2

    # When only 1 action request is ready and NO immediate predecessor (prefill) is active,
    # Case C must dispatch B=1 immediately rather than holding fruitlessly.
    ledger_vision_only = ActiveLedger()
    ledger_vision_only.register_dispatch(
        now_s=now,
        dag=dag,
        dispatch=ActiveDispatch(
            stream_id="vision_0",
            stage="vision",
            lane_index=0,
            start_s=now,
            expected_end_s=now + 0.00188,
            batch_size=1,
            request_ids=(2,),
            min_deadline_s=now + 0.15,
        ),
    )
    cmd_no_hold = pol.decide_dispatch(
        DispatchState(
            now_s=now,
            ready_by_stage={"vision": [], "prefill": [], "action": reqs[:1]},
            waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
            free_lane_fn=lambda _v: 0,
            batch_key_fn=lambda _v, _r: ("k",),
            requests_by_id=metas,
            allowed_batch_sizes={"vision": (1,), "prefill": (1,), "action": (1, 2, 3, 4)},
            lane_capacity_by_stage={"vision": 2, "prefill": 2, "action": 2},
            waiting_count=0,
            device_inflight=0,
            ledger=ledger_vision_only,
        )
    )
    assert cmd_no_hold is not None and cmd_no_hold.stage == "action" and len(cmd_no_hold.requests) == 1


def test_wakeup_multiplexer_avoids_spin_storm():
    dag = TaskDAG(_vla_graph(), _sample_profile())
    kernel = DispatchKernel(dag, prioritized_ingress=True)
    now = 100.0
    # Empty ledger with admitted work waiting on ingress decode keeps default poll (no 50us GIL spin)
    assert kernel.wakeup.compute_timeout_s(
        now, 0.0005, kernel.ledger, None, has_admitted=True, has_pending=False
    ) == pytest.approx(0.0005)
    # Active GPU work 3 ms away keeps default_poll_s; work 0.2 ms away shrinks to 0.2 ms; imminent clamps to 0.15 ms
    kernel.ledger.register_dispatch(
        now_s=now,
        dag=dag,
        dispatch=ActiveDispatch("action_0", "action", 0, now, now + 0.003, 1, (1,), now + 0.15),
    )
    assert kernel.wakeup.compute_timeout_s(
        now, 0.0005, kernel.ledger, None, has_admitted=True, has_pending=True
    ) == pytest.approx(0.0005)
    assert kernel.wakeup.compute_timeout_s(
        now + 0.0028, 0.0005, kernel.ledger, None, has_admitted=True, has_pending=True
    ) == pytest.approx(0.0002, abs=1e-4)
    assert kernel.wakeup.compute_timeout_s(
        now, 0.0005, kernel.ledger, now + 0.00001, has_admitted=True, has_pending=True
    ) == pytest.approx(0.0002)
    # With calibrated max_sleep_s, sleep stretches toward expected end (2.14 ms from profile) minus lead margin
    assert kernel.wakeup.compute_timeout_s(
        now, 0.0002, kernel.ledger, None, has_admitted=True, has_pending=True, max_sleep_s=0.0015
    ) == pytest.approx(0.0015)
    assert kernel.wakeup.compute_timeout_s(
        now + 0.0010, 0.0002, kernel.ledger, None, has_admitted=True, has_pending=True, max_sleep_s=0.0015
    ) == pytest.approx(0.00079, abs=1e-4)
    # Idle calibrated engine sleeps up to max_sleep_s (notify() wakes instantaneously on submit/decode)
    empty_ledger = ActiveLedger()
    assert kernel.wakeup.compute_timeout_s(
        now, 0.0002, empty_ledger, None, has_admitted=False, has_pending=False, has_waiting=False, max_sleep_s=0.0015
    ) == pytest.approx(0.0015)


def test_online_ewma_exact_batch_observations_and_mutable_regime_cache():
    dag = TaskDAG(_vla_graph(), ExecutionProfile())
    dag.observe("action", 1, 4.0)
    dag.observe("action", 2, 5.0)
    # Exact B=2 observation must NOT be multiplied again by 0.75 * B
    assert dag.duration_ms("action", 2, quantile="p50") == pytest.approx(5.0)
    assert dag.duration_ms("action", 2, quantile="p99") == pytest.approx(5.0 * 1.15)
    assert 2 in dag.calibrated_batch_sizes("action")
    assert dag.can_batch("action")

    # Mutating plain dicts in-place must never serve a stale GraphRegime
    allowed = {"vision": (1,), "prefill": (1,), "action": (1, 2, 4)}
    lanes = {"vision": 2, "prefill": 2, "action": 2}
    r1 = dag.regime(allowed_batch_sizes=allowed, lane_capacity_by_stage=lanes)
    assert r1.valid_sizes["action"] == (1, 2, 4)
    allowed["action"] = (1,)
    r2 = dag.regime(allowed_batch_sizes=allowed, lane_capacity_by_stage=lanes)
    assert r2.valid_sizes["action"] == (1,)


def test_resolve_none_quantization_never_silently_loads_bf16_profile():
    model = _TwoStageToy()
    cuda_plat = Platform(
        name="cuda-sm120",
        device="cuda:0",
        capabilities=PlatformCapabilities(
            device_type="cuda",
            arch="sm120",
            cudagraphs=True,
            stream_priorities=True,
            stream_priority_range=(-5, 0),
            unified_memory=False,
            multiprocess_service=None,
            sm_count=170,
            total_memory_bytes=32 << 30,
        ),
    )
    res_none = resolve(
        model, cuda_plat, model_name="wall-oss-1.0-nano", quantization=None,
        explicit=ExplicitSettings(scheduler="realtime"), tuned=None,
    )
    assert res_none.scheduler_profile is None
    assert res_none.settings["scheduler_profile"].source == "online:ewma"
    res_bf16 = resolve(
        model, cuda_plat, model_name="wall-oss-1.0-nano", quantization="bf16",
        explicit=ExplicitSettings(scheduler="realtime"), tuned=None,
    )
    assert res_bf16.scheduler_profile is not None
    assert res_bf16.scheduler_profile.target.quantization == "bf16"


def test_tight_urgent_head_does_not_drag_slack_partner_and_ascend_n20_no_false_hold():
    prof = _sample_profile(arch="sm120", quant="mxfp8", hw_prio=True, action_b2_ms=2.49, action_b4_ms=3.38)
    dag = TaskDAG(_vla_graph(), prof)
    pol = RealtimeDAGPolicy(
        dag, RealtimePolicyConfig(vertex_concurrency_caps={"action": 1}), hw_stream_priorities=True
    )
    now = 100.0
    # Urgent head with only 0.5 ms left (< b1_p99=2.17 + 1.0), plus a slack partner
    u_req = _DummyReq(1, now + 0.0005, robot="r0")
    s_req = _DummyReq(2, now + 0.4000, robot="r1")
    metas = {
        1: RequestMeta(1, "r0", now, 80.0, u_req.deadline_s, priority_class="urgent"),
        2: RequestMeta(2, "r1", now, 400.0, s_req.deadline_s, priority_class="slack"),
    }
    cmd = pol.decide_dispatch(
        DispatchState(
            now_s=now,
            ready_by_stage={"vision": [], "prefill": [], "action": [u_req, s_req]},
            waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
            free_lane_fn=lambda _v: 0,
            batch_key_fn=lambda _v, _r: ("k",),
            requests_by_id=metas,
            allowed_batch_sizes={"vision": (1,), "prefill": (1,), "action": (1, 2, 4)},
            lane_capacity_by_stage={"vision": 2, "prefill": 2, "action": 2},
            waiting_count=0,
            device_inflight=0,
            ledger=ActiveLedger(),
        )
    )
    assert cmd is not None and len(cmd.requests) == 1 and cmd.requests[0].id == 1

    # Ascend 950DT wall-oss-1.0-nano HiFP8 at N=20 (u_b2 < 1.02) must NOT hold 12ms for B=4
    asc_path = find_profile("wall-oss-1.0-nano", "ascend950dt9582", "hifp8")
    assert asc_path is not None
    asc_dag = TaskDAG(_vla_graph(), load_profile(asc_path))
    asc_pol = RealtimeDAGPolicy(asc_dag, RealtimePolicyConfig(), hw_stream_priorities=False)
    for r_idx in range(20):
        for k in range(4):
            asc_pol.forecaster.observe(f"r{r_idx}", now - (4 - k) * 0.180, 150.0)
    a_reqs = [_DummyReq(i, now + 0.15, robot=f"r{i}") for i in range(20)]
    a_metas = {r.id: RequestMeta(r.id, r.robot, now, 150.0, r.deadline_s) for r in a_reqs}
    cmd_asc = asc_pol.decide_dispatch(
        DispatchState(
            now_s=now,
            ready_by_stage={"vision": [], "prefill": [], "action": a_reqs[:2]},
            waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
            free_lane_fn=lambda _v: 0,
            batch_key_fn=lambda _v, _r: ("k",),
            requests_by_id=a_metas,
            allowed_batch_sizes={"vision": (1,), "prefill": (1,), "action": (1, 2, 3, 4)},
            lane_capacity_by_stage={"vision": 2, "prefill": 2, "action": 2},
            waiting_count=0,
            device_inflight=0,
            ledger=ActiveLedger(),
        )
    )
    assert cmd_asc is not None and cmd_asc.stage == "action" and len(cmd_asc.requests) == 1


def test_engine_rejects_invalid_budget_and_diamond_cancel_is_idempotent():
    class _DiamondToy(VLAModel):
        stage_graph = StageGraph(
            Stage("src", "run_src"),
            Stage("left", "run_left", depends_on="src"),
            Stage("right", "run_right", depends_on="src"),
            Stage("join", "run_join", depends_on=("left", "right")),
        )
        handoffs = (
            HandoffSpec("src", "left", {"a": TensorSpec(batch_axis=0)}),
            HandoffSpec("src", "right", {"b": TensorSpec(batch_axis=0)}),
            HandoffSpec("left", "join", {"la": TensorSpec(batch_axis=0)}),
            HandoffSpec("right", "join", {"rb": TensorSpec(batch_axis=0)}),
        )

        def capabilities(self) -> Capabilities:
            return Capabilities(num_steps=1, batch_sizes={"src": (1,), "left": (1,), "right": (1,), "join": (1,)})

        def stage_outputs(self, stage: str, batch):
            key = {"src": ("a", "b"), "left": ("la",), "right": ("rb",), "join": ("y",)}[stage]
            return {k: OutputSpec((batch.batch_size, 2), torch.float32) for k in key}

        def run_src(self, batch):
            batch.out["a"].copy_(batch.inputs["x"])
            batch.out["b"].copy_(batch.inputs["x"])

        def run_left(self, batch):
            batch.out["la"].copy_(batch.inputs["a"] + 1.0)

        def run_right(self, batch):
            batch.out["rb"].copy_(batch.inputs["b"] + 2.0)

        def run_join(self, batch):
            batch.out["y"].copy_(batch.inputs["la"] + batch.inputs["rb"])

    eng = Engine(_DiamondToy(), _cpu_platform(), EngineConfig(scheduler="realtime", per_robot_inflight=1), start=False)
    for bad_budget in (0.0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="budget_ms"):
            eng.submit(PreparedRequest({"x": torch.ones(1, 2)}), robot="r0", budget_ms=bad_budget)

    # Simulate cancelling a request queued simultaneously in both parallel branches of a diamond DAG
    fut = eng.submit(PreparedRequest({"x": torch.ones(1, 2)}), robot="r0", budget_ms=100.0)
    req = eng._waiting[0]
    assert eng._inflight["r0"] == 1
    fut.cancel()
    eng._cancel_request(req)
    eng._cancel_request(req)  # second branch cancel must be idempotent
    assert eng._inflight["r0"] == 0


def test_cuda_jpeg_sof_header_parser_and_shape_bucketed_reuse(monkeypatch):
    from types import SimpleNamespace
    from xinfer.platforms.cuda.jpeg import CudaJpegDecoder, _jpeg_hw

    def _fake_jpeg(h: int, w: int) -> torch.Tensor:
        # Minimal valid SOI + SOF0 segment with exact (h, w)
        return torch.tensor(
            [0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08, (h >> 8) & 0xFF, h & 0xFF, (w >> 8) & 0xFF, w & 0xFF,
             0x03, 0x01, 0x11, 0x00, 0xFF, 0xD9],
            dtype=torch.uint8,
        )

    j_big = _fake_jpeg(720, 1280)
    j_small = _fake_jpeg(480, 640)
    assert _jpeg_hw(memoryview(j_big.numpy())) == (720, 1280)
    assert _jpeg_hw(memoryview(j_small.numpy())) == (480, 640)
    assert _jpeg_hw(memoryview(torch.tensor([1, 2, 3], dtype=torch.uint8).numpy())) is None

    # Verify shape-bucketed reuse picks exact matching shapes regardless of prior ordering
    dec = object.__new__(CudaJpegDecoder)
    dec._free = []
    img_small = SimpleNamespace(shape=(480, 640, 3), tag="small")
    img_big = SimpleNamespace(shape=(720, 1280, 3), tag="big")
    dec._copying = [(SimpleNamespace(query=lambda: True), [img_small, img_big])]
    dec._free_by_hw = {}
    dec([])  # reclaim into _free_by_hw
    assert len(dec._free_by_hw[(480, 640)]) == 1
    assert len(dec._free_by_hw[(720, 1280)]) == 1
    dec.close()
    assert not dec._free_by_hw


def test_timeline_compare_tracks_dynamic_interference_and_ready_order():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "rt_timeline_compare",
        Path(__file__).resolve().parents[2] / "tools" / "rt_timeline_compare.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    prof = _sample_profile(arch="sm120", quant="mxfp8", hw_prio=True)
    # Request 2 arrives slightly after Request 1 (ts_s) but finishes decode earlier (ready_s),
    # and Request 1 overlaps vision with Request 2's vision so dynamic ActiveLedger slowdown applies.
    arrivals = [
        {
            "request_id": 1, "robot": "r0", "ts_s": 100.000, "ready_s": 100.001,
            "budget_ms": 150.0, "deadline_s": 100.150,
        },
        {
            "request_id": 2, "robot": "r1", "ts_s": 100.0005, "ready_s": 100.0005,
            "budget_ms": 150.0, "deadline_s": 100.1505,
        },
    ]
    ivs = mod.simulate_theoretical(arrivals, prof, t0_s=100.0, scheduler="realtime")
    by_key = {(iv.request_id, iv.stage): iv for iv in ivs}
    assert len(by_key) == 6
    # Request 2 is ready at 0.5 ms and must start vision before Request 1 (ready at 1.0 ms)
    assert by_key[(2, "vision")].start_ms == pytest.approx(0.5, abs=0.05)
    assert by_key[(1, "vision")].start_ms == pytest.approx(1.0, abs=0.05)
    # Request 2's vision overlaps Request 1's vision starting at 1.0 ms (alpha_VV = 1.60), so duration > solo 1.88 ms
    assert by_key[(2, "vision")].duration_ms > prof.stages["vision"][1].p50_ms + 0.3



