"""Unit tests for the graph-theoretic RTOS scheduler, TaskDAG, DispatchKernel, and YAML config."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
import yaml

from tests.unit.echo_model import EchoModel
from xinfer.engine.core import Engine, EngineConfig
from xinfer.engine.scheduler import (
    ActiveDispatch,
    ActiveLedger,
    DAGSlackScheduler,
    DispatchKernel,
    HardwareProfile,
    IngressHeap,
    InterferenceEntry,
    PhaseArrivalForecaster,
    PolicyConfig,
    RequestMeta,
    SchedulerBundleConfig,
    StageTimingStats,
    TaskDAG,
    VertexHardwareSpec,
    default_config_path,
)
from xinfer.models.interface import PreparedRequest, Stage, StageGraph
from xinfer.platforms import resolve_platform


@dataclass
class _Req:
    id: int
    robot: str | None
    deadline_s: float
    events: dict[str, object] = field(default_factory=dict)
    dispatched: set[str] = field(default_factory=set)


@dataclass
class _Ev:
    done: bool

    def query(self) -> bool:
        return self.done


def _diamond_dag() -> TaskDAG:
    sg = StageGraph(
        Stage("ingest", "s0"), Stage("branch_a", "s1", depends_on="ingest"),
        Stage("branch_b", "s2", depends_on="ingest"), Stage("fuse", "s3", depends_on=("branch_a", "branch_b")),
        Stage("decode_out", "s4", depends_on="fuse"),
    )
    t = lambda p50, p99: StageTimingStats(p50, (p50 + p99) / 2.0, p99, p50)  # noqa: E731
    hw = HardwareProfile(
        model="diamond",
        stages={
            "ingest": VertexHardwareSpec(0, {1: t(2.0, 2.2), 2: t(3.0, 3.2)}),
            "branch_a": VertexHardwareSpec(0, {1: t(4.0, 4.2)}),
            "branch_b": VertexHardwareSpec(0, {1: t(8.0, 8.5)}),
            "fuse": VertexHardwareSpec(0, {1: t(3.0, 3.2), 2: t(4.4, 4.6)}),
            "decode_out": VertexHardwareSpec(-1, {1: t(5.0, 5.2), 2: t(6.0, 6.2)}),
        },
        interference_matrix={
            ("ingest", "ingest"): InterferenceEntry(3.1, 3.2, 3.3, 1.55),
            ("fuse", "fuse"): InterferenceEntry(5.5, 5.6, 5.7, 1.83),
            ("decode_out", "fuse"): InterferenceEntry(9.0, 9.2, 9.4, 1.80),
            ("fuse", "decode_out"): InterferenceEntry(3.6, 3.7, 3.8, 1.20),
            ("decode_out", "decode_out"): InterferenceEntry(5.6, 5.7, 5.8, 1.12),
        },
    )
    return TaskDAG(sg, hw)


@pytest.mark.parametrize(
    ("model", "quant", "multi_up", "superadd", "kappa_p"),
    [
        ("wall-oss-1.0-nano", "mxfp8", True, True, 2),
        ("wall-oss-1.0-nano", "bf16", True, True, 2),
        ("wall-oss-0.5", "bf16", False, False, 2),
    ],
)
def test_yaml_profiles_and_schema_validation(tmp_path: Path, model, quant, multi_up, superadd, kappa_p):
    sg = StageGraph(
        Stage("vision", "e"), Stage("prefill", "p", depends_on="vision"), Stage("action", "a", depends_on="prefill")
    )
    bundle = SchedulerBundleConfig.from_yaml(default_config_path(model, quant))
    dag = TaskDAG(sg, bundle.hardware)
    got = (dag.allow_multi_upstream(), dag.has_sink_superadditive_conflict(), dag.self_concurrency_cap("prefill"))
    assert got == (multi_up, superadd, kappa_p)
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump({"schema_version": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        SchedulerBundleConfig.from_yaml(bad)
    with pytest.raises(ValueError, match="unknown scheduler policy"):
        PolicyConfig.from_mapping(None, {"unknown_knob": 1})


def test_diamond_dag_critical_path_and_runqueue():
    dag = _diamond_dag()
    assert dag.tail_critical_path_ms("ingest", quantile="p99") == pytest.approx(8.5 + 3.2 + 5.2)
    assert dag.self_concurrency_cap("fuse") == 1 and dag.self_concurrency_cap("ingest") == 2
    assert dag.is_superadditive_pair("decode_out", "fuse")
    kernel, sched = DispatchKernel(dag), DAGSlackScheduler(dag, PolicyConfig(enable_blocking_guard=False))
    now, r1, r2 = 50.0, _Req(1, "r0", 50.12), _Req(2, "r1", 50.08)
    kernel.active_metas = {
        1: RequestMeta(1, "r0", now, 120.0, r1.deadline_s),
        2: RequestMeta(2, "r1", now, 80.0, r2.deadline_s),
    }
    for r in (r1, r2):
        kernel.runq.enqueue_sources(r, dag)
    kernel.runq.promote_ready(now, dag, kernel.active_metas, chain_on_dispatch=True, allow_chain_init=True)
    cmd = sched.decide_dispatch(
        now_s=now, ready_by_stage=kernel.runq.ready,
        waiting_dep_by_stage={k: list(v) for k, v in kernel.runq.dep_waiting.items()},
        active_dispatches={}, free_lanes={v: 0 for v in dag.vertices}, compatible_batch_fn=lambda *_: True,
        max_batch_by_stage={v: 2 for v in dag.vertices}, requests_by_id=kernel.active_metas, ledger=kernel.ledger,
    )
    assert cmd is not None and cmd.stage == "ingest" and [r.id for r in cmd.requests] == [2, 1]
    r2.dispatched.add("branch_a")
    kernel.runq.enqueue_dependents([r2], "branch_a", dag)
    assert not kernel.runq.dep_waiting["fuse"]
    r2.dispatched.add("branch_b")
    kernel.runq.enqueue_dependents([r2], "branch_b", dag)
    assert len(kernel.runq.dep_waiting["fuse"]) == 1


def test_active_ledger_progress_and_shared_slack_rta():
    dag, ledger, t0 = _diamond_dag(), ActiveLedger(), 100.0
    d_tight = ActiveDispatch("decode_out_0", "decode_out", 0, t0, t0 + 0.005, 1, (1,), t0 + 0.006, "urgent")
    ledger.register_dispatch(now_s=t0, dag=dag, dispatch=d_tight)
    t1 = t0 + 0.0025
    ledger.advance_clock(t1, dag)
    assert ledger.entries["decode_out_0"].progress == pytest.approx(0.5, abs=1e-4)
    assert ledger.check_shared_slack_admission(
        "fuse", t1, dag, cand_deadline_s=t0 + 0.150, cand_priority_class="slack"
    ) is False
    ledger2 = ActiveLedger()
    d_loose = ActiveDispatch("decode_out_0", "decode_out", 0, t0, t0 + 0.005, 1, (1,), t0 + 0.100)
    ledger2.register_dispatch(now_s=t0, dag=dag, dispatch=d_loose)
    assert ledger2.check_shared_slack_admission("fuse", t1, dag, cand_deadline_s=t0 + 0.150) is True
    d_fuse = ActiveDispatch("fuse_0", "fuse", 0, t1, t1 + 0.0036, 1, (2,), t0 + 0.150)
    ledger2.register_dispatch(now_s=t1, dag=dag, dispatch=d_fuse)
    assert (ledger2.entries["decode_out_0"].dispatch.expected_end_s - t1) * 1000.0 == pytest.approx(4.5, abs=1e-3)


def test_edge_coalescing_hold_and_timer_rescue():
    sg = StageGraph(
        Stage("vision", "e"), Stage("prefill", "p", depends_on="vision"), Stage("action", "a", depends_on="prefill")
    )
    dag = TaskDAG(sg, SchedulerBundleConfig.from_yaml(default_config_path("wall-oss-0.5", "bf16")).hardware)
    sched, now = DAGSlackScheduler(dag, PolicyConfig(enable_wave_coalescing=False)), 200.0
    r1 = _Req(1, "r0", now + 0.150, events={"prefill": _Ev(True)})
    r2 = _Req(2, "r1", now + 0.155, events={"prefill": _Ev(False)})
    metas = {
        1: RequestMeta(1, "r0", now - 0.025, 150.0, r1.deadline_s, completed_stages=("vision", "prefill")),
        2: RequestMeta(2, "r1", now - 0.020, 150.0, r2.deadline_s, completed_stages=("vision",)),
    }
    act = {"prefill_0": ActiveDispatch("prefill_0", "prefill", 0, now - 0.020, now + 0.001, 1, (2,), r2.deadline_s)}
    kw = dict(
        ready_by_stage={"vision": [], "prefill": [], "action": [r1, r2]},
        waiting_dep_by_stage={"vision": [], "prefill": [], "action": []},
        active_dispatches=act, free_lanes={"vision": 0, "prefill": 1, "action": 0},
        compatible_batch_fn=lambda *_: True, max_batch_by_stage={"vision": 1, "prefill": 1, "action": 4},
        requests_by_id=metas, waiting_count=1,
    )
    assert sched.decide_dispatch(now_s=now, **kw) is None and sched.next_wakeup_hint_s(now) is not None
    cmd = sched.decide_dispatch(now_s=now + 0.015, **kw)
    assert cmd is not None and cmd.stage == "action" and [r.id for r in cmd.requests] == [1]


def test_forecaster_period_tightening_blocking_guard_and_ingress_heap():
    sg = StageGraph(
        Stage("vision", "e"), Stage("prefill", "p", depends_on="vision"), Stage("action", "a", depends_on="prefill")
    )
    dag = TaskDAG(sg, SchedulerBundleConfig.from_yaml(default_config_path("wall-oss-0.5", "bf16")).hardware)
    fc = PhaseArrivalForecaster(default_period_s=0.100, min_samples=3)
    sched = DAGSlackScheduler(dag, PolicyConfig(enable_wave_coalescing=False), forecaster=fc)
    for k in range(5):
        m = RequestMeta(k, "u0", 10.0 + k * 0.065, 150.0, 10.0 + k * 0.065 + 0.150)
        sched.record_arrival(m, m.arrival_s)
        if k >= 3:
            assert m.budget_ms == pytest.approx(62.5, abs=0.2)
    now = 10.320
    r_slack = _Req(9, "s0", now + 0.400, events={"vision": _Ev(True)})
    m_slack = RequestMeta(
        9, "s0", now - 0.015, 400.0, r_slack.deadline_s, priority_class="slack", completed_stages=("vision",)
    )
    assert sched.decide_dispatch(
        now_s=now, ready_by_stage={"vision": [], "prefill": [r_slack], "action": []},
        waiting_dep_by_stage={"vision": [], "prefill": [], "action": []}, active_dispatches={},
        free_lanes={"vision": 0, "prefill": 0, "action": 0}, compatible_batch_fn=lambda *_: True,
        max_batch_by_stage={"vision": 1, "prefill": 1, "action": 4}, requests_by_id={9: m_slack},
    ) is None
    sched.record_disconnect("u0")
    assert fc.locked_period_ms("u0") is None
    heap = IngressHeap()
    for rid, dl in ((1, 10.2), (2, 10.05), (3, 10.1)):
        heap.push(dl, rid, rid)
    assert heap.pop_batch(2) == [2, 3]


def test_engine_realtime_serving_and_trace(tmp_path: Path):
    trace_file = tmp_path / "trace.jsonl"
    cfg = EngineConfig(scheduler="realtime", schedule_trace_out=str(trace_file))
    engine = Engine(EchoModel.from_checkpoint("unused", device="cpu", scale=2.0), resolve_platform("cpu"), cfg)
    try:
        futs = [
            engine.submit(
                PreparedRequest({"x": torch.full((4,), float(i))}),
                robot=f"r{i}", budget_ms=90.0 if i == 2 else 200.0,
            )
            for i in range(4)
        ]
        for i, fut in enumerate(futs):
            assert torch.allclose(fut.result(timeout=10)["y"], torch.full((4,), float(i) * 2.0 + 1.0))
    finally:
        engine.shutdown()
    assert len(trace_file.read_text(encoding="utf-8").strip().splitlines()) >= 12
