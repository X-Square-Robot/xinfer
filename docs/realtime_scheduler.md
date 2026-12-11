# Real-Time Graph-Theoretic VLA Scheduler

English | [简体中文](realtime_scheduler.zh-CN.md)

XInfer includes a real-time, graph-theoretic scheduler for single-GPU, single-model, multi-robot Vision-Language-Action (VLA) serving.
All latency, jitter, and fleet-capacity improvements are achieved purely at the scheduling, dispatch, and runtime orchestration layers with **zero modifications to `xinfer/ops/`** (`git diff origin/main -- xinfer/ops/` is empty).

## 1. Motivation and Real-Time Problem Formulation

In Real-Time Chunking (RTC) robotics serving [Zhang et al., 2026], each robot streams observations periodically (e.g., 180 ms RTC cadence with a 150 ms response budget) and requires the next action chunk before its local execution buffer underflows. When one GPU serves a fleet of $R$ robots concurrently, work-conserving FIFO dispatch suffers from three structural tail-latency pathologies:

1. **Uncontrolled cross-stage GPU interference.** Launching upstream stages (`vision`, `prefill`) concurrently with the latency-critical sink (`action`) creates asymmetric SM, L2, and HBM contention on RTX 5090 (SM120). Calibrated measurements show that concurrent `action || prefill` stretches `action` duration by $\alpha = 1.78\times$ on `wall-oss-1.0-nano` (MXFP8) and $\alpha = 2.52\times$ on `wall-oss-0.5` (BF16).
2. **Batch fragmentation under random robot arrival phases.** Batched action decoding is strongly sub-additive because model weights are read once per wave: on `wall-oss-1.0-nano` (MXFP8), `action B=4` takes `7.02 ms` (`1.75 ms/robot`) versus `5.18 ms` for `B=1` (`2.95\times` per-robot speedup); on `wall-oss-0.5` (BF16), `action B=4` takes `9.34 ms` (`2.34 ms/robot`) versus `6.46 ms` for `B=1` (`2.76\times`). Zero-wait FIFO fires fragmented `B=1` dispatches whenever requests arrive a few milliseconds apart.
3. **Priority inversion across ingress, CPU preparation, and GPU queues.** Under mixed-criticality fleets (e.g., urgent `90 ms` robots alongside relaxed `400 ms` robots) or bursty arrivals, FIFO admission, unprioritized image decoding, and non-preemptive long kernels delay tighter deadlines.

### Background Primer for Non-RTOS Readers

Classic Real-Time Operating System (RTOS) theory models each inference request $i$ by its release time $r_i$, execution cost $C_i$, and absolute deadline $d_i = r_i + D_i$:

- **Earliest Deadline First (EDF)** [Liu & Layland, 1973] always dispatches the ready job with the smallest $d_i$, achieving optimal schedulability on preemptive single-resource systems.
- **Non-Preemptive EDF (NP-EDF) and Bounded Blocking** [Jeffay et al., 1991; Baker, 1991; Baruah, 2006]: CUDA graph replays cannot be preempted once launched. Starting a long low-urgency kernel immediately before an urgent job becomes ready induces priority inversion; a **blocking guard** bounds this deferral safely.
- **DAG Critical-Path Response-Time Analysis** [Melani et al., 2015; Guan et al., 2009]: A multi-stage VLA request is a Directed Acyclic Graph (DAG). Computing a vertex's slack requires deducting its remaining critical path $L(v)$ to the sink.
- **GPU Interference-Aware Dispatch** [Elliott et al., 2013; Yang et al., 2018]: Co-executing two GPU streams scales remaining work by a calibrated slowdown factor $\alpha(u \parallel v) \ge 1$. Tracking active stream progress enables online admission checks before launching concurrent work.

## 2. Three-Layer RTOS Architecture

To keep the scheduler mathematically principled, compact, and portable across arbitrary model graphs and accelerators, the implementation separates **mechanism**, **policy**, and **declarative configuration** (Figure 1):

![Three-layer RTOS scheduler architecture](assets/rt_fig1_rtos_architecture.svg)

| Layer | Modules | Responsibility | Stage-Name Agnostic? |
|---|---|---|---|
| Layer 1: Mechanism Kernel | `xinfer/engine/scheduler/kernel.py`, `xinfer/engine/core.py` | Policy-agnostic primitives: `IngressHeap`, `VertexRunQueue`, `ActiveLedger`, `WakeupTimer`, CUDA stream priorities, zero-alloc `MergedInputs.copy_into()` | Yes (reads `TaskDAG` topology only) |
| Layer 2: Graph Policy | `xinfer/engine/scheduler/policy.py`, `forecaster.py`, `fifo.py` | `DAGSlackScheduler`: EDF admission, period auto-tightening, NP-EDF blocking guard, shared-slack RTA, Pareto edge pairing, and slack-bounded wave coalescing | Yes (zero hardcoded `"vision"`, `"prefill"`, `"action"` strings) |
| Layer 3: Declarative YAML | `xinfer/engine/scheduler/config.py`, `dag.py`, `xinfer/config/realtime/*/*.yaml` | Strict `schema_version: 1` dual-section YAML (`hardware_profile` + `policy`) and weighted graph model `TaskDAG` | Yes (auto-derives concurrency caps and superadditivity from graph weights) |

## 3. Graph-Theoretic Model and Scheduling Mechanisms

Every served VLA model is represented by `TaskDAG` as a weighted task-interference graph $G = (V, E, c, \alpha)$ (Figure 2):

![Weighted task-interference DAG and timeline comparison](assets/rt_fig2_dag_theorems.svg)

- **Vertices $v \in V$ and precedence edges $(u, v) \in E$:** Automatically constructed from `VLAModel.stage_graph` (supports linear chains as well as arbitrary branching or diamond DAGs).
- **Batch execution cost $c_q(v, B)$:** Calibrated `p50`, `p95`, and `p99` GPU durations per valid batch size $B$, adapted online via exponential moving average (`ewma_alpha`) from isolated CUDA event timings.
- **Directed interference weights $\alpha(u \parallel v)$:** Calibrated slowdown factor experienced by vertex $u$ when co-executing concurrently with vertex $v$ on the target GPU.

From $(V, E, c, \alpha)$ alone—with zero hardcoded stage names—`TaskDAG` derives all scheduling parameters automatically:

1. **Critical Tail Path $L(v)$:** Reverse topological dynamic programming computes worst-case remaining GPU cost from vertex $v$ to any sink, determining per-vertex effective deadlines and slack.
2. **Self-Concurrency Cap $\kappa(v)$:** Restricts same-stage parallel lanes to `1` when self-contention $\alpha(v \parallel v)$ exceeds the calibrated threshold, or `2` when dual-lane pipelining increases throughput safely.
3. **Superadditive Conflict Detection:** Identifies any sink/upstream pair $(v_s, u)$ where co-execution sum $\alpha(v_s \parallel u) c(v_s) + \alpha(u \parallel v_s) c(u)$ strictly exceeds isolated serialization $(1 + \epsilon)(c(v_s) + c(u))$.
4. **Event-Gated Run Queue and N=1 Zero-Bubble Fastpath:** When one robot runs on an idle GPU, `VertexRunQueue` chains all stages immediately with zero host waiting (`N=1` P50 `18.58 ms` on `wall-oss-1.0-nano` MXFP8, `46.69 ms` on `wall-oss-0.5` BF16). Under multi-robot load, downstream promotion is gated by CUDA `event.query()` so ready requests coalesce into sub-additive waves (`B=2..4`) without blocking the host loop.
5. **ActiveLedger Progress and Shared-Slack Admission (RTA):** `ActiveLedger` integrates each active launch's progress $p \in [0, 1]$ at rate $1 / \alpha_{\text{eff}}(t)$ whenever the active set changes. Before admitting concurrent work alongside protected high-criticality streams, `check_shared_slack_admission` verifies that every active stream's stretched completion time remains within its deadline.
6. **Pareto Edge Pairing, Slack-Bounded Wave Coalescing, and Hard Rescue Timer:** When coalescing from $B \to B'$ saves strictly more GPU time $\Delta c(v, B') = B' c(v, 1) - c(v, B')$ than waiting for an in-flight upstream producer, the scheduler holds the partial wave within its safe slack margin and arms `WakeupTimer` so no request ever misses its deadline because of waiting.
7. **End-to-End EDF Ingress and Period Forecasting:** Frontend `_PriorityExecutor` prioritizes egress `finish` (tier 0) above ingress `prepare` (tier 1) ordered by deadline; `IngressHeap` drives batched GPU JPEG decoding (`DeviceImageDecoder.decode_batch`) in EDF order; `PhaseArrivalForecaster` locks each periodic robot's cadence $T_i$ and tightens default budgets to $\max(T_i - \text{wire-headroom}, \text{floor})$.

## 4. Configuration and Calibration

Each model, GPU architecture, and quantization mode ships a self-contained dual-section YAML profile under `xinfer/config/realtime/<model>/<arch>-<quant>.yaml`:

```yaml
schema_version: 1
metadata:
  model: wall-oss-1.0-nano
  arch: sm120
  quantization: mxfp8
  device_name: NVIDIA GeForce RTX 5090
  sm_count: 170
hardware_profile:
  ingress_decode:
    enabled: true
    worker_threads: 4
    max_batch_size: 4
  stages:
    action:
      stream_priority: -1
      timings_ms:
        1: {p50: 5.1841, p95: 5.1913, p99: 5.1946, mean: 5.1846, cv: 0.0008}
        4: {p50: 7.0177, p95: 7.0268, p99: 7.0284, mean: 7.0181, cv: 0.00072}
policy:
  default_budget_ms: 150.0
  wire_headroom_ms: 2.5
  ewma_alpha: 0.25
  enable_auto_period_deadline: true
  enable_blocking_guard: true
  enable_wave_coalescing: true
```

### Usage

Start serving with the real-time scheduler (enabled by default; pass `--scheduler fifo` to select legacy FIFO):

```bash
xinfer-serve \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/wall-oss-1.0-nano-checkpoint \
  --model-options '{"quantization":"mxfp8"}' \
  --device cuda \
  --scheduler realtime \
  --default-budget-ms 150 \
  --warmup observation.msgpack
```

Calibrate a new GPU or checkpoint into a schema-validated YAML profile:

```bash
python benchmarks/rt_calibrate.py \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/wall-oss-1.0-nano-checkpoint \
  --model-options '{"quantization":"mxfp8"}' \
  --out xinfer/config/realtime/wall-oss-1.0-nano/sm120-mxfp8.yaml
```

Verify theory-vs-actual GPU timeline alignment using `--schedule-trace-out` and `tools/rt_timeline_compare.py`:

```bash
python tools/rt_timeline_compare.py \
  --config xinfer/config/realtime/wall-oss-1.0-nano/sm120-mxfp8.yaml \
  --schedule-trace /tmp/schedule_trace.jsonl \
  --out-json /tmp/alignment.json \
  --out-svg /tmp/timeline_compare.svg
```

## 5. Experimental Evaluation on RTX 5090

All benchmarks were measured on an exclusive NVIDIA GeForce RTX 5090 (32 GB, SM120, PyTorch 2.10 / CUDA 13.0) using the standard closed-loop RTC harness (`benchmarks/robot_load.py`, 6 random-phase rounds, 80 steady requests/robot/round, 150 ms budget) and `benchmarks/rt_eval.py`, with **zero modifications to `xinfer/ops/`**.

![RTX 5090 capacity and tail latency comparison](assets/rt_fig3_capacity_tail.svg)

### 5.1 WALL-OSS-1.0-Nano (MXFP8 & BF16) and WALL-OSS-0.5 (BF16) Fleet Serving

| Model / Precision | Fleet Load | `origin/main` (FIFO) Med P50 / P95 / P99 (Pool P99) | DAG-RTOS (Ours) Med P50 / P95 / P99 (Pool P99) | Delta |
|---|---|---|---|---|
| `wall-oss-1.0-nano` `mxfp8` | `N=1` Latency | — | 18.58 / 19.05 / 19.50 ms (`engine` 16.18 ms) | 0 post-warmup captures |
| `wall-oss-1.0-nano` `mxfp8` | `R=1` | 39.84 / 42.88 / 45.07 ms | 38.73 / 40.29 / 41.69 ms (41.58 ms) | -3.38 ms P99, 0.0% DMR |
| `wall-oss-1.0-nano` `mxfp8` | `R=12` | 48.74 / 61.80 / 69.67 ms | 49.22 / 61.32 / 66.01 ms (82.47 ms) | -3.66 ms P99, gap -19.8% |
| `wall-oss-1.0-nano` `mxfp8` | `R=20` | 74.37 / 98.30 / 106.79 ms (162.71 ms) | 71.92 / 90.49 / 97.27 ms (112.04 ms) | -50.67 ms pool P99 (-31.1%) |
| `wall-oss-1.0-nano` `mxfp8` | `R=25` | 128.88 / 182.99 / 196.39 ms (203.09 ms) | 124.22 / 152.14 / 162.99 ms (163.71 ms) | -39.38 ms pool P99 (-19.4%), gap -42.6% |
| `wall-oss-1.0-nano` `mxfp8` | `R=28` | Overloaded | 115.60 / 145.99 / 163.07 ms (192.33 ms) | 153.2 req/s peak (+12% load) |
| `wall-oss-1.0-nano` `bf16` | `N=1` Latency | — | 23.83 / 24.76 / 24.85 ms (`engine` 21.34 ms) | 0 post-warmup captures |
| `wall-oss-1.0-nano` `bf16` | `R=1` | 44.44 / 47.13 / 49.19 ms | 43.25 / 44.87 / 47.08 ms (48.76 ms) | -2.11 ms P99, 0.0% DMR |
| `wall-oss-1.0-nano` `bf16` | `R=14` | 85.66 / 101.25 / 108.96 ms | 92.74 / 114.01 / 117.38 ms (148.48 ms) | 0.0% DMR, 0.0 ms underflow |
| `wall-oss-1.0-nano` `bf16` | `R=15` | 155.92 / 172.26 / 176.66 ms (181.70 ms) | 101.93 / 123.56 / 129.90 ms (148.14 ms) | -46.76 ms P99 (-26.5%), 0.0% DMR (+7.1% cap) |
| `wall-oss-0.5` `bf16` | `N=1` Latency | — | 46.69 / 50.22 / 56.11 ms (`engine` 43.73 ms) | 0 post-warmup captures |
| `wall-oss-0.5` `bf16` | `R=2` | 61.11 / 74.21 / 76.43 ms (96.70 ms, 0.10% DMR) | 61.42 / 73.45 / 77.55 ms (89.18 ms, 0.0% DMR) | -7.52 ms pool P99, 0.0% DMR |
| `wall-oss-0.5` `bf16` | `R=3` | 95.92 / 102.75 / 112.85 ms (121.43 ms, 0.14% DMR) | 68.30 / 76.88 / 82.60 ms (91.27 ms, 0.0% DMR) | -30.16 ms pool P99 (-24.8%) |
| `wall-oss-0.5` `bf16` | `R=4` | 106.76 / 119.13 / 132.98 ms (162.41 ms, 11.93% DMR) | 90.51 / 113.83 / 118.80 ms (130.34 ms, 0.0% DMR) | -32.07 ms pool P99 (-19.7%), 0.0% DMR (+33.3% cap) |

### 5.2 Mixed-Criticality, Bursty Fleet & Scheduler CPU Overhead

| Evaluation Suite | Configuration (`wall-oss-1.0-nano` `mxfp8`) | `origin/main` (FIFO) | DAG-RTOS (Ours) |
|---|---|---|---|
| Mixed-Criticality (`rt_eval --mode heterog`) | `R=24` (12 urgent 90 ms + 12 slack 400 ms, 4 rounds) | Urgent pool P50 / P95 / P99 = 87.02 / 150.93 / 173.25 ms (gap 86.23 ms) | Urgent pool P50 / P95 / P99 = 88.10 / 135.27 / 148.20 ms (gap 60.10 ms, -25.05 ms P99); Slack pool P99 = 209.38 ms (0.0% slack DMR) |
| Bursty Fleet (`rt_eval --mode bursty`) | `18 -> +10 -> 18` robots (peak 28) | Pre-burst P50 / P99 = 57.48 / 195.28 ms (gap 137.79 ms) | Pre P50 / P99 = 74.95 / 134.09 ms (-61.19 ms P99, 0.0% DMR); Burst P99 = 193.00 ms (140.9 req/s); Post P99 = 116.44 ms (0.0% DMR, 0.0 ms underflow) |
| Scheduler CPU Overhead (`rt_eval --mode cpu_bench`) | 1,000 iterations (`n1_idle` / `n8_active` / `n16_cosched`) | — | P50 = 10.8 us / 61.6 us / 75.2 us (< 0.45% of one GPU inference) |

### 5.3 Theory-vs-Actual GPU ScheduleTrace Verification

Figure 4 compares `TaskDAG` pairwise interference predictions against `6,000` matched CUDA-event GPU dispatches captured at `R=25` on `wall-oss-1.0-nano` (MXFP8). Because dual-lane pipelining ($\kappa=2$) occasionally overlaps three or more streams under heavy saturation, online EWMA adaptation automatically closes the residual gap between pairwise offline calibration and multi-stream runtime duration.

![Theory-vs-actual GPU ScheduleTrace alignment](assets/rt_fig4_trace_alignment.svg)

## 6. References

1. C. L. Liu and J. W. Layland, "Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment," *Journal of the ACM*, vol. 20, no. 1, pp. 46–61, 1973.
2. T. P. Baker, "Stack-Based Scheduling of Realtime Processes," *Real-Time Systems*, vol. 3, no. 1, pp. 67–99, 1991.
3. K. Jeffay, D. F. Stanat, and C. U. Martel, "On Non-Preemptive Scheduling of Periodic and Sporadic Tasks," *IEEE Real-Time Systems Symposium (RTSS)*, pp. 129–139, 1991.
4. S. Baruah, "The Non-Preemptive Scheduling of Periodic Tasks upon Multiprocessors," *Real-Time Systems*, vol. 32, pp. 9–20, 2006.
5. N. Guan, M. Stigge, W. Yi, and G. Yu, "New Response Time Bounds for Fixed Priority Multiprocessor Scheduling," *IEEE Real-Time Systems Symposium (RTSS)*, pp. 387–396, 2009.
6. G. A. Elliott, B. C. Ward, and J. H. Anderson, "GPUSync: A Framework for Real-Time GPU Management," *IEEE Real-Time Systems Symposium (RTSS)*, pp. 33–44, 2013.
7. A. Melani, M. Bertogna, V. Bonifaci, A. Marchetti-Spaccamela, and G. C. Buttazzo, "Response-Time Analysis of Conditional DAG Tasks in Multiprocessor Systems," *Euromicro Conference on Real-Time Systems (ECRTS)*, pp. 211–221, 2015.
8. M. Yang, N. Otterness, T. Amert, J. Bakita, J. H. Anderson, and F. D. Smith, "Avoiding Pitfalls when Using NVIDIA GPUs for Real-Time Tasks in Autonomous Systems," *Euromicro Conference on Real-Time Systems (ECRTS)* / *RTAS*, 2018.
9. Y. Zhang et al., "Scaling VLA Serving Under Robotic Execution Constraints," *arXiv:2611.14969*, 2026.
