# Unified Real-Time DAG-RTOS & FIFO Scheduler

English | [简体中文](realtime_scheduler.zh-CN.md)

XInfer schedules Vision-Language-Action (VLA) inference stages through a single unified, policy-agnostic `DispatchKernel` shared identically by both the **FIFO (`fifo`)** and **Real-Time DAG-RTOS (`realtime`, default)** schedulers across every accelerator architecture (`CUDA`, `Ascend 950DT`, `CPU`, and `RPU` FIFO), model topology (`WALL-OSS-0.5`, `WALL-OSS-1.0-Nano`, or any custom `StageGraph`), and quantization precision (`bf16`, `mxfp8`, `hifp8` / Calibrated Per-Tensor Static HiFP8, `nvfp4`).

<p align="center">
  <img src="assets/rt_fig1_rtos_architecture.svg" alt="Unified four-plane scheduler architecture separating pure JSON profiles, weighted TaskDAG and unified policies, policy-agnostic dispatch mechanism, and hardware calibration tools." width="100%">
</p>

## 1. Design Principles: Four-Plane Decoupling

Production VLA serving spans heterogeneous accelerators (NVIDIA RTX 5090 `sm120` with hardware CUDA stream priorities vs Huawei Ascend 950DT `ascend950dt9582` without hardware stream priorities), multi-stage DAG topologies, and multiple numerical precisions. Mixing measured hardware timings with policy heuristics or model/stage names creates fragile per-platform forks and silent regressions.

XInfer enforces strict separation across four orthogonal planes:

1. **Plane 1 — Pure Measured JSON Execution Profiles (`xinfer/profiles/scheduler/<model>/<arch>-<quant>.json`, Schema v2):**
   - Strictly measured accelerator facts only: `target` metadata, per-stage batch timing curves $C(v, B)$ (`p50`, `p95`, `p99`, `mean`, `cv`), and pairwise concurrent interference matrix $I(u \parallel v)$ (`p50`, `p95`, `p99`, $\alpha$).
   - Zero PyYAML dependency, zero policy hyperparameters, and zero architecture override hacks; `load_profile()` rejects any unsupported or policy key.
   - Strict `(model, arch, quantization)` auto-resolution via `find_profile()`: an uncalibrated precision never silently falls back to a different precision's timings; instead, `TaskDAG` seamlessly self-calibrates online via solo EWMA observations.
2. **Plane 2 — Weighted `TaskDAG` & Unified `SchedulerPolicy` (`xinfer/engine/scheduler/{dag,fifo,realtime,forecaster}.py`):**
   - `TaskDAG` binds any arbitrary `StageGraph` with an optional `ExecutionProfile` JSON and online EWMA timing observations, precomputing an $O(1)$-cached `GraphRegime` with zero hardcoded stage, model, architecture, or precision names.
   - Both `FifoPolicy` (`fifo`) and `RealtimeDAGPolicy` (`realtime`) implement the identical `SchedulerPolicy` protocol (`select_admission_index`, `decide_dispatch`, `stage_priority_tier`, `classify_budget`, `record_*`).
   - All `RealtimeDAGPolicy` knobs live exclusively in dimensionless `RealtimePolicyConfig` (overridable via `--scheduler-overrides` for ablations, never embedded inside JSON profiles).
3. **Plane 3 — Policy-Agnostic Dispatch Mechanism (`xinfer/engine/scheduler/kernel.py`, `xinfer/engine/core.py`):**
   - `DispatchKernel` owns `IngressQueue` (strict FIFO deque for `fifo` or EDF min-heap for `realtime`), shape-bucketed batched `DeviceImageDecoder` ingress (`ingress_decode_max_batch=4`, `ingress_decode_threads=2`), event-gated `VertexRunQueue`, continuous-progress `ActiveLedger`, `WakeupMultiplexer` (deadline-aligned sleep stretching up to 1.5 ms with a 200 µs floor to eliminate CPython GIL spin-storms), and thread-safe `ScheduleTrace`.
   - `Engine._step()` runs a single unified loop for both policies with zero duplicate scheduler branches.
   - Logical priority tiers (`"high"` for DAG sink vertices, `"normal"` for upstream vertices) lower cleanly through `PlatformCapabilities.lower_stage_priority()` (`-1`/`0` on CUDA, `0` on Ascend 950DT / CPU).
4. **Plane 4 — Hardware-Agnostic Measurement & Verification (`benchmarks/rt_calibrate.py`, `benchmarks/rt_eval.py`, `tools/rt_timeline_compare.py`):**
   - `benchmarks/rt_calibrate.py` captures disjoint per-`(stage, slot)` streams and graph pools (avoiding Stream-K barrier aliasing across concurrent graphs) and writes pure Schema v2 JSON profiles directly.
   - `benchmarks/rt_eval.py` evaluates single-load points, mixed-criticality fleets, bursty overload recovery, and microsecond CPU dispatch overhead identically across `fifo` and `realtime`.
   - `tools/rt_timeline_compare.py` replays the deterministic weighted DAG interference model against live hardware `ScheduleTrace` JSONL logs.

## 2. Graph-Theoretic Model & Scheduling Algorithms

<p align="center">
  <img src="assets/rt_fig2_dag_theorems.svg" alt="Reverse-topological critical path, Pareto batch-vs-parallel dominance, continuous-progress ActiveLedger with Shared-Slack RTA, and phase-locked blocking guard." width="100%">
</p>

### 2.1 Reverse-Topological Critical Path and Sub-Deadlines

Given any DAG $G = (V, E, C, I)$ derived from `StageGraph`, `TaskDAG` computes the worst-case tail critical path $L_{99}(v)$ bottom-up:

```text
L_99(v) = max_{w in out(v)} [ C_99(w, 1) + L_99(w) ],   L_99(v_sink) = 0
d_i(v)  = D_i - L_99(v)
```

Sink stages ($out(v) = \emptyset$) receive logical priority tier `"high"` and drain first unless an upstream ready request has an earlier deadline by more than `drain_band_ms` (20 ms).

### 2.2 Pareto Batch-vs-Parallel Dominance and Concurrency Regime

A critical failure mode in naive batching schedulers occurs when batch execution $C_{50}(v, B) / B$ is slower per request than executing two $B=1$ instances concurrently across two accelerator lanes, $0.5 \cdot I_{50}(v \parallel v)$ — for example on Ascend 950DT `WALL-OSS-0.5`, where `action` $B=4$ takes $16.60 / 4 = 4.15\text{ ms/req}$ in Calibrated Per-Tensor Static HiFP8 whereas two parallel $B=1$ lanes take $0.5 \times 7.41 = 3.70\text{ ms/req}$.

`TaskDAG` derives every batching and concurrency decision mathematically from the measured JSON profile:

- **Pareto batch dominance:** `batch_dominates_parallel(v, B)` holds iff $C_{50}(v, B) / B < (1 - \varepsilon) \cdot 0.5 \cdot I_{50}(v \parallel v)$.
- **Unified architecture-agnostic sink concurrency $\kappa_s$:** A sink uses $\kappa_s = 2$ concurrent lanes whenever $I(v_s \parallel v_s)$ has self-contention $\alpha < 1.50$, and funnels to $\kappa_s = 1$ only when saturation backlog exceeds `funnel_inflight` **and** the ready batch size strictly dominates two parallel lanes. Once funneled to $\kappa_s = 1$, any positive-saving batch ($B \ge 2$) dominates serial $B=1$ and is formed immediately.
- **Pareto-bounded wave coalescing:** `marginal_coalesce_window_ms(v, b, b')` bounds partial-wave wait to $\min(w_{\max}, \frac{b' - b}{b'}[C(v, 1) - \frac{C(v, b') - C(v, b)}{b' - b}])$, and non-source stages hold only when an actively executing immediate predecessor can supply the missing batch elements within that window.

### 2.3 Continuous-Progress `ActiveLedger`, Shared-Slack RTA, and Blocking Guard

- **`ActiveLedger`:** Integrates piecewise execution progress $p_e(t + \Delta t) = \min(1, p_e(t) + \Delta t / C_{\text{conc}}(v_e, B_e, \text{partners}(t)))$ without per-tick object allocations. When a calibrated JSON profile is loaded and neither Prometheus metrics nor `ScheduleTrace` is enabled, `Engine` skips extra `Event(enable_timing=True)` barriers to eliminate GPU timestamp flush overhead.
- **Shared-Slack RTA:** Before admitting a lower-priority candidate $c$ concurrently with an active urgent sink $h$, the kernel verifies that the induced interference delay $(1 - p_h)[C_{\text{conc}}(h, P \cup \{c\}) - C_{\text{conc}}(h, P)]$ stays below $h$'s remaining slack minus safety margin. Same-priority saturated traffic bypasses the gate to preserve full steady-state throughput.
- **Periodic Phase Forecaster & Blocking Guard:** `PhaseArrivalForecaster` locks onto each robot's inter-arrival period $\hat{T}_r$ (median with $\text{MAD}/\text{median} \le 0.15$ over $\ge 4$ arrivals) to tighten implicit deadlines and briefly defer slack-class work (capped at `max_defer_ms = 22 ms`) right before an imminent urgent arrival.

## 3. Calibrated Pure JSON Profiles (All 10 Tuples)

All 10 profiles under `xinfer/profiles/scheduler/` were calibrated live with `benchmarks/rt_calibrate.py` (40 measured iterations on `sm120` `bf16`/`mxfp8`, 30 on Ascend 950DT, 25 on `sm120` `nvfp4`; $\le 0.71\%$ CV across all solo timings):

| Model | Accelerator (`arch`) | Precision | Vision B1 (ms) | Prefill B1 (ms) | Action B1 / B2 / B3 / B4 (ms) | $\alpha(A \parallel A)$ | Pair Cap (req/s) | Profile Path |
|---|---|---|---:|---:|---|---:|---:|---|
| `wall-oss-1.0-nano` | RTX 5090 (`sm120`) | `mxfp8` | 1.88 | 4.28 | 2.14 / 2.49 / 3.09 / 3.38 | 1.13 | 169.2 | `wall-oss-1.0-nano/sm120-mxfp8.json` |
| `wall-oss-1.0-nano` | RTX 5090 (`sm120`) | `bf16` | 3.44 | 7.70 | 2.13 / 2.46 / 3.05 / 3.33 | 1.11 | 91.8 | `wall-oss-1.0-nano/sm120-bf16.json` |
| `wall-oss-1.0-nano` | RTX 5090 (`sm120`) | `nvfp4`¹ | 77.99 | 220.03 | 2.13 / 2.47 / 3.07 / 3.35 | 1.12 | 3.4 | `wall-oss-1.0-nano/sm120-nvfp4.json` |
| `wall-oss-0.5` | RTX 5090 (`sm120`) | `bf16` | 15.04 | 21.48 | 6.48 / 7.88 / 8.99 / 9.46 | 1.15 | 27.0 | `wall-oss-0.5/sm120-bf16.json` |
| `wall-oss-1.0-nano` | Ascend 950DT (`ascend950dt9582`) | `hifp8` (Calibrated Per-Tensor Static HiFP8) | 3.32 | 4.98 | 5.05 / 7.05 / 9.41 / 10.64 | 1.12 | 125.7 | `wall-oss-1.0-nano/ascend950dt9582-hifp8.json` |
| `wall-oss-1.0-nano` | Ascend 950DT (`ascend950dt9582`) | `mxfp8` | 3.58 | 5.02 | 5.47 / 7.78 / 10.19 / 11.60 | 1.41 | 111.8 | `wall-oss-1.0-nano/ascend950dt9582-mxfp8.json` |
| `wall-oss-1.0-nano` | Ascend 950DT (`ascend950dt9582`) | `bf16` | 4.47 | 6.77 | 5.47 / 7.79 / 10.24 / 11.60 | 1.40 | 90.8 | `wall-oss-1.0-nano/ascend950dt9582-bf16.json` |
| `wall-oss-0.5` | Ascend 950DT (`ascend950dt9582`) | `hifp8` (Calibrated Per-Tensor Static HiFP8) | 7.51 | 8.69 | 6.72 / 13.24 / 14.79 / 16.60 | 1.10 | 59.7 | `wall-oss-0.5/ascend950dt9582-hifp8.json` |
| `wall-oss-0.5` | Ascend 950DT (`ascend950dt9582`) | `mxfp8` | 8.75 | 9.66 | 7.56 / 20.80 / 22.76 / 24.93 | 1.29 | 46.8 | `wall-oss-0.5/ascend950dt9582-mxfp8.json` |
| `wall-oss-0.5` | Ascend 950DT (`ascend950dt9582`) | `bf16` | 13.12 | 17.24 | 7.53 / 20.81 / 22.78 / 24.95 | 1.30 | 32.2 | `wall-oss-0.5/ascend950dt9582-bf16.json` |

¹ `wall-oss-1.0-nano/sm120-nvfp4.json` reflects the current in-tree PyTorch reference NVFP4 linear path on `sm120`.

## 4. Usage & Calibration Workflow

### Serving with `realtime` (default) or `fifo`

```bash
# Default: unified DAG-RTOS scheduler with automatic pure JSON profile resolution
xinfer-serve \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/checkpoint \
  --model-options '{"quantization": "hifp8"}' \
  --warmup observation.msgpack \
  --port 33985

# Explicit FIFO baseline through the exact same DispatchKernel
xinfer-serve \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/checkpoint \
  --scheduler fifo \
  --warmup observation.msgpack \
  --port 33985

# Optional: record hardware ScheduleTrace JSONL or override algorithm hyperparameters
xinfer-serve \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/checkpoint \
  --scheduler realtime \
  --default-budget-ms 150 \
  --scheduler-overrides '{"drain_band_ms": 15.0}' \
  --schedule-trace-out artifacts/schedule_trace.jsonl \
  --warmup observation.msgpack
```

### Calibrating a New Hardware / Model / Precision Profile

```bash
python benchmarks/rt_calibrate.py \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/checkpoint \
  --device cuda:0 \
  --model-options '{"quantization": "mxfp8"}' \
  --requests observation.msgpack \
  --iters 40 \
  --out xinfer/profiles/scheduler/wall-oss-1.0-nano/sm120-mxfp8.json
```

### Running Scheduler Evaluation & Timeline Fidelity Verification

```bash
# CPU scheduling overhead microbenchmark (both fifo and realtime)
python benchmarks/rt_eval.py --mode cpu_bench \
  --profile xinfer/profiles/scheduler/wall-oss-1.0-nano/sm120-mxfp8.json \
  --iters 10000 --out artifacts/cpu_bench.json

# Theory-vs-measured hardware ScheduleTrace verification
python tools/rt_timeline_compare.py \
  --profile xinfer/profiles/scheduler/wall-oss-1.0-nano/sm120-mxfp8.json \
  --schedule-trace artifacts/schedule_trace.jsonl \
  --out-json artifacts/fidelity.json \
  --out-svg artifacts/fidelity.svg
```

## 5. Refreshed Hardware Benchmark Results

<p align="center">
  <img src="assets/rt_fig3_capacity_tail.svg" alt="Refreshed live hardware comparison of FIFO vs Realtime DAG-RTOS across Ascend 950DT, RTX 5090, mixed-criticality, bursty overload, and CPU dispatch overhead." width="100%">
</p>

All live serving numbers below were collected with `benchmarks/rt_eval.py` (2 rounds per point, zero errors, zero underflow, default 150 ms budget unless noted).

### 5.1 Ascend 950DT (`ascend950dt9582`, CANN 9.3.0, CPU & NPU DVPP Image Preprocess)

| Model & Precision | Workload | FIFO Server P50 / P99 (ms) | Realtime Server P50 / P99 (ms) | P99 Delta | Jitter Gap (P99−P50) | DMR (150 ms / Urgent) |
|---|---|---:|---:|---:|---:|---:|
| `wall-oss-0.5` · Calibrated Static HiFP8 | `N=1` (5.7 req/s) | 32.1 / 32.9 | 32.5 / 33.1 | +0.6% | 0.8 → **0.6 ms** | 0.0% → 0.0% |
| `wall-oss-0.5` · Calibrated Static HiFP8 | `N=8` (43.9 req/s) | 99.1 / 113.2 | **65.1 / 88.4** | **−21.9%** | 14.2 → 23.3 ms | 0.0% → 0.0% |
| `wall-oss-0.5` · Calibrated Static HiFP8 | `N=10` (54.7 req/s) | 113.9 / 149.2 | **78.8 / 116.8** | **−21.7%** | 35.3 → 38.0 ms | **3.44% → 0.00%** |
| `wall-oss-0.5` · MXFP8 | `N=6` (33.2 req/s) | 75.1 / 99.7 | **71.2 / 85.4** | **−14.3%** | 24.5 → **14.2 ms** | 0.0% → 0.0% |
| `wall-oss-0.5` · MXFP8 | `N=8` (43.9 req/s) | 122.9 / 135.4 | **103.8 / 112.6** | **−16.8%** | 12.5 → **8.8 ms** | **0.39% → 0.00%** |
| `wall-oss-0.5` · BF16 | `N=4` (22.3 req/s) | 88.6 / 101.9 | **79.9 / 98.2** | **−3.7%** | 13.3 → 18.3 ms | 0.0% → 0.0% |
| `wall-oss-0.5` · BF16 | `N=6` (32.6 req/s) | 149.3 / 188.8 | 160.3 / **170.2** | **−9.8%** | 39.4 → **9.9 ms** | 48.4% / 64.8% |
| `wall-oss-1.0-nano` · Calibrated Static HiFP8 | `N=8` (44.5 req/s) | 52.2 / 59.9 | **43.7 / 54.8** | **−8.6%** | 7.7 → 11.0 ms | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · Calibrated Static HiFP8 | `N=12` (66.5 req/s) | 40.1 / 55.6 | **39.5 / 52.4** | **−5.7%** | 15.4 → **13.0 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · Calibrated Static HiFP8 | `N=16` (88.6 req/s) | 50.1 / 76.8 | 51.2 / **75.9** | **−1.2%** | 26.7 → **24.7 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · Calibrated Static HiFP8 | `N=20` (110.4 req/s) | 77.0 / 105.0 | **71.2 / 98.5** | **−6.2%** | 27.9 → **27.3 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · Calibrated Static HiFP8 (DVPP) | `N=16` (88.7 req/s) | 42.8 / 77.7 | 43.4 / 83.5 | +7.5% | 34.9 → 40.1 ms | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · Calibrated Static HiFP8 (DVPP) | `N=20` (110.5 req/s) | 80.2 / 115.5 | **70.7 / 98.8** | **−14.4%** | 35.3 → **28.2 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · Calibrated Static HiFP8 | **Mixed `N=16` (90 / 400 ms)** | Urg 74.4 / 100.9 | **Urg 44.2 / 70.3** | **−30.3%** | Slk 103.0 → **91.8** | **19.46% → 0.00%** |
| `wall-oss-1.0-nano` · Calibrated Static HiFP8 (EWMA¹) | **Mixed `N=16` (uncalibrated)** | Urg 74.4 / 100.9 | **Urg 45.3 / 79.2** | **−21.5%** | Slk 103.0 → **93.1** | **19.46% → 0.18%** |
| `wall-oss-1.0-nano` · Calibrated Static HiFP8 | **Bursty `12+6` (100.5 req/s)** | Burst 95.6 / 117.8 | **Burst 69.8 / 92.2** | **−21.7%** | Rec: never → **0.0 s** | Post 89.0 → **70.1 ms** |
| `wall-oss-1.0-nano` · MXFP8 | `N=8` (44.5 req/s) | 45.7 / 62.0 | **41.6 / 47.8** | **−23.0%** | 16.2 → **6.2 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · BF16 | `N=12` (66.1 req/s) | 82.5 / 110.4 | **72.0 / 95.1** | **−13.9%** | 27.9 → **23.2 ms** | 0.0% → 0.0% |

¹ Online EWMA fallback verified with an intentionally empty JSON profile (`stages: {}, interference_matrix: {}`) to prove self-calibration stability on uncalibrated `(model, arch, quant)` tuples.

### 5.2 NVIDIA RTX 5090 (`sm120`, CUDA 13.3, Shape-Bucketed `nvImageCodec` GPU JPEG Decode)

| Model & Precision | Workload | FIFO Server P50 / P99 (ms) | Realtime Server P50 / P99 (ms) | P99 Delta | Jitter Gap (P99−P50) | Throughput / Notes |
|---|---|---:|---:|---:|---:|---|
| `wall-oss-1.0-nano` · MXFP8 | `N=1` (5.7 req/s) | 25.5 / 41.1 | **25.4 / 33.0** | **−19.7%** | 15.6 → **7.6 ms** | 0.0% DMR |
| `wall-oss-1.0-nano` · MXFP8 | `N=16` (88.5 req/s) | 28.5 / 45.2 | **28.4** / 46.1 | +2.0% | 16.7 → 17.7 ms | 0.0% DMR |
| `wall-oss-1.0-nano` · MXFP8 | `N=20` (110.3 req/s) | 33.7 / 61.1 | 35.2 / **60.0** | **−1.7%** | 27.3 → **24.8 ms** | 0.0% DMR |
| `wall-oss-1.0-nano` · MXFP8 | `N=24` (132.8 req/s) | 32.4 / 48.7 | 34.9 / 49.9 | +2.5% | 16.2 → **15.1 ms** | 0.0% DMR |
| `wall-oss-1.0-nano` · MXFP8 | `N=28` (154.3 req/s) | 63.3 / 93.5 | **62.0 / 89.2** | **−4.6%** | 30.1 → **27.2 ms** | 0.0% DMR, 0 underflow |
| `wall-oss-1.0-nano` · MXFP8 | **Mixed `N=24` (90 / 400 ms)** | Urg 32.3 / 51.3 | Urg 33.6 / **47.3** | **−7.8%** | — | **0.0% Urgent DMR** |
| `wall-oss-1.0-nano` · MXFP8 | **Bursty `18+10` (155 req/s)** | Burst 52.0 / 78.5 | **Burst 50.6 / 72.4** | **−7.8%** | 26.5 → **21.8 ms** | Post **69.5 → 61.4 ms**, 0.0 s rec |
| `wall-oss-1.0-nano` · BF16 | `N=1` (5.7 req/s) | 31.0 / 39.2 | **29.4 / 37.5** | **−4.3%** | 8.2 → **8.1 ms** | 0.0% DMR |
| `wall-oss-1.0-nano` · BF16 | `N=12` (66.1 req/s) | 42.4 / 58.1 | **41.9 / 58.0** | **−0.2%** | 15.7 → 16.1 ms | 0.0% DMR |
| `wall-oss-1.0-nano` · BF16 | `N=18` (87.3 req/s) | 200.6 / 210.5 | 200.7 / **205.1** | **−2.6%** | 9.9 → **4.4 ms** | −56% tail spread |
| `wall-oss-0.5` · BF16 (GPU JPEG) | `N=4` (22.0 req/s) | 109.9 / 127.6 | **99.1 / 121.2** | **−5.0%** | **−9.9% P50** | 0.0% DMR |
| `wall-oss-0.5` · BF16 (GPU JPEG) | `N=5` (25.8 req/s) | 175.0 / 219.0 | 187.8 / **198.0** | **−9.6%** | 44.0 → **10.2 ms** | −77% tail spread |
| `wall-oss-0.5` · BF16 (CPU JPEG) | `N=4` (22.0 req/s) | 134.3 / 153.5 | **97.5 / 113.1** | **−26.3%** | **−27.4% P50** | **27.5% → 0.0% DMR** |

> **High-throughput GPU JPEG note (`sm120` MXFP8 at `N=28`):** Shape-bucketed `CudaJpegDecoder` buffer reuse (`_jpeg_hw` SOF header parser + `_free_by_hw`, `ingress_decode_max_batch=4`, `ingress_decode_threads=2`) eliminates `cudaMalloc` stalls on heterogeneous camera resolutions (100% buffer hit rate across `720×1280` + `480×640` views) and raises the 2-thread decode ceiling from ~172 req/s to ~235 req/s without container CPU-quota contention on `wall-oss-0.5`. Combined with deadline-aligned `WakeupMultiplexer` sleep, `realtime` sustains **154.3 req/s** at `N=28` with **62.0 / 89.2 ms** (beating FIFO's 63.3 / 93.5 ms at 0% DMR and 0 underflow).

### 5.3 CPU Dispatch Overhead (`benchmarks/rt_eval.py --mode cpu_bench`)

| Host Platform | Policy | `N=1` Idle P50 / P99 (µs) | `N=8` Active P50 / P99 (µs) | `N=16` Co-Scheduled P50 / P99 (µs) |
|---|---|---:|---:|---:|
| Ascend 950DT Host (Python 3.11, 5,000 iters) | `fifo` | 1.67 / 1.76 | 1.60 / 1.68 | 2.13 / 2.22 |
| Ascend 950DT Host (Python 3.11, 5,000 iters) | `realtime` | **4.68 / 4.89** | **14.68 / 15.22** | **16.96 / 18.18** |
| RTX 5090 Host (Python 3.10, 10,000 iters) | `fifo` | 1.68 / 2.21 | 1.60 / 2.06 | 2.35 / 2.95 |
| RTX 5090 Host (Python 3.10, 10,000 iters) | `realtime` | **6.26 / 8.40** | **18.32 / 23.04** | **22.43 / 30.29** |

### 5.4 Theory-vs-Actual Hardware Timeline Fidelity

<p align="center">
  <img src="assets/rt_fig4_trace_alignment.svg" alt="Theory-vs-measured ScheduleTrace stage duration and start-time alignment on RTX 5090 MXFP8 N=20 and Ascend 950DT HiFP8 N=12." width="100%">
</p>

Both `realtime` and `fifo` emit complete hardware `ScheduleTrace` JSONL logs (`arrive`, `ready`, `dispatch`, `gpu_end`, `complete`) verifiable identically with `tools/rt_timeline_compare.py`. On RTX 5090 `wall-oss-1.0-nano` MXFP8 (`N=20`, 6,600 / 6,600 stages matched), the weighted `TaskDAG` interference model predicts live CUDA hardware timings with **0.30–0.67 ms duration MAE** (`action` 7.9% MAPE, `prefill` 10.8% MAPE) and **0.55–0.75 ms start-time MAE**, with zero inter-stage launch bubbles (`0.01 ms` GPU handoff latency). On Ascend 950DT `wall-oss-1.0-nano` Calibrated Per-Tensor Static HiFP8 (`N=12`, 3,240 / 3,240 stages matched), upstream `vision` and `prefill` align within **0.61–0.71 ms duration MAE** (8.7%–12.3% MAPE) and **0.46–1.02 ms start-time MAE**.
