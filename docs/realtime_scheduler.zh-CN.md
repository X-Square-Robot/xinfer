# 统一实时图论 DAG-RTOS 与 FIFO 调度器

[English](realtime_scheduler.md) | 简体中文

XInfer 通过一套统一、策略无关的 `DispatchKernel` 执行内核，在所有硬件架构（`CUDA`、`昇腾 950DT`、`CPU` 及 `RPU` FIFO）、模型拓扑（`WALL-OSS-0.5`、`WALL-OSS-1.0-Nano` 或任意自定义 `StageGraph`）以及量化精度（`bf16`、`mxfp8`、`hifp8` / 带校准的逐张量静态 HiFP8、`nvfp4`）上同构驱动 **FIFO（`fifo`）** 与 **实时图论 DAG-RTOS（`realtime`，默认）** 调度器。

<p align="center">
  <img src="assets/rt_fig1_rtos_architecture.svg" alt="统一四平面调度器架构：彻底分离纯 JSON 实测 Profile、加权 TaskDAG 与统一策略、策略无关派发机制及硬件校准评测工具。" width="100%">
</p>

## 1. 设计原则：四平面彻底解耦

生产级 VLA 推理同时跨越异构加速器（具备硬件 CUDA 流优先级的 NVIDIA RTX 5090 `sm120` 与无硬件流优先级的华为昇腾 950DT `ascend950dt9582`）、多阶段 DAG 拓扑及多种量化精度。将实测硬件画像与策略启发式、模型/阶段名称耦合在一起，会导致按平台分叉和隐蔽的性能退化。

XInfer 强制在四个正交平面之间实现彻底解耦：

1. **平面 1 — 纯实测 JSON 执行画像（`xinfer/profiles/scheduler/<model>/<arch>-<quant>.json`，Schema v2）：**
   - 仅存储严格实测的硬件事实：`target` 元数据、逐阶段批大小时延曲线 $C(v, B)$（`p50`、`p95`、`p99`、`mean`、`cv`），以及成对并发干扰矩阵 $I(u \parallel v)$（`p50`、`p95`、`p99`、$\alpha$）。
   - 零 PyYAML 依赖、零策略超参、零平台覆盖补丁；`load_profile()` 会严格拒绝任何未知字段或策略键。
   - 通过 `find_profile()` 按 `(model, arch, quantization)` 精确匹配：未校准精度绝不静默回退到其他精度画像，而是由 `TaskDAG` 通过单发 EWMA 观测在线自适应校准。
2. **平面 2 — 加权 `TaskDAG` 与统一 `SchedulerPolicy`（`xinfer/engine/scheduler/{dag,fifo,realtime,forecaster}.py`）：**
   - `TaskDAG` 将任意 `StageGraph` 与可选的 `ExecutionProfile` JSON 及在线 EWMA 观测绑定，预计算 $O(1)$ 缓存的 `GraphRegime`，代码中零硬编码阶段名、模型名、架构名或精度名。
   - `FifoPolicy`（`fifo`）与 `RealtimeDAGPolicy`（`realtime`）共同实现同一 `SchedulerPolicy` 协议（`select_admission_index`、`decide_dispatch`、`stage_priority_tier`、`classify_budget`、`record_*`）。
   - `RealtimeDAGPolicy` 的全部算法超参独立收敛于无量纲 `RealtimePolicyConfig`（可通过 `--scheduler-overrides` 做消融覆盖，绝不写入 JSON 画像）。
3. **平面 3 — 策略无关的派发机制（`xinfer/engine/scheduler/kernel.py`、`xinfer/engine/core.py`）：**
   - `DispatchKernel` 统一托管 `IngressQueue`（`fifo` 使用严格 FIFO 双端队列，`realtime` 使用 EDF 最小堆）、按分辨率分桶的批量 `DeviceImageDecoder` 入队解码（`ingress_decode_max_batch=4`、`ingress_decode_threads=2`）、基于设备事件门控的 `VertexRunQueue`、连续进度 `ActiveLedger`、`WakeupMultiplexer`（截止时间对齐休眠最长延展至 1.5 ms，下限 200 µs，彻底消除 CPython GIL 自旋风暴）及线程安全的 `ScheduleTrace`。
   - `Engine._step()` 对两种调度策略运行完全一致的统一主循环，零重复调度分支。
   - 逻辑优先级档位（DAG 汇点阶段为 `"high"`，上游阶段为 `"normal"`）通过 `PlatformCapabilities.lower_stage_priority()` 下沉到具体硬件（CUDA 为 `-1`/`0`，昇腾 950DT 与 CPU 为 `0`）。
4. **平面 4 — 硬件无关的测量、校准与校验工具（`benchmarks/rt_calibrate.py`、`benchmarks/rt_eval.py`、`tools/rt_timeline_compare.py`）：**
   - `benchmarks/rt_calibrate.py` 为每个 `(stage, slot)` 分配互不重叠的独立流与图内存池（消除并发重放时的 Stream-K 栅栏地址冲突），直接输出纯 Schema v2 JSON 画像。
   - `benchmarks/rt_eval.py` 以完全一致的协议评测单点并发、混合关键性机队、突发过载恢复以及微秒级 CPU 派发开销。
   - `tools/rt_timeline_compare.py` 将加权 DAG 干扰理论模型与真实硬件 `ScheduleTrace` JSONL 日志逐阶段对齐核验。

## 2. 图论模型与调度算法

<p align="center">
  <img src="assets/rt_fig2_dag_theorems.svg" alt="逆拓扑关键路径、帕累托批处理与并行支配条件、连续进度 ActiveLedger 与共享松弛 RTA、锁相阻塞保护。" width="100%">
</p>

### 2.1 逆拓扑关键路径与子截止时间

对于任意由 `StageGraph` 导出的 DAG $G = (V, E, C, I)$，`TaskDAG` 自底向上计算最坏尾部关键路径 $L_{99}(v)$：

```text
L_99(v) = max_{w in out(v)} [ C_99(w, 1) + L_99(w) ],   L_99(v_sink) = 0
d_i(v)  = D_i - L_99(v)
```

汇点阶段（$out(v) = \emptyset$）自动获得 `"high"` 逻辑优先级并优先排空，仅当上游就绪请求的截止时间严格早于汇点超过 `drain_band_ms`（20 ms）时才向上游让渡。

### 2.2 帕累托批处理与并行支配及并发度机制

朴素批处理调度器常见的退化场景是：当单批均摊耗时 $C_{50}(v, B) / B$ 反而慢于双通道并行执行两个 $B=1$ 实例的均摊耗时 $0.5 \cdot I_{50}(v \parallel v)$ 时仍盲目凑批——例如在昇腾 950DT `WALL-OSS-0.5` 带校准的逐张量静态 HiFP8 上，`action` $B=4$ 均摊为 $16.60 / 4 = 4.15\text{ ms/req}$，而双通道并行 $B=1$ 仅需 $0.5 \times 7.41 = 3.70\text{ ms/req}$。

`TaskDAG` 完全依据实测 JSON 画像进行数学推导：

- **帕累托批支配判据：** 当且仅当 $C_{50}(v, B) / B < (1 - \varepsilon) \cdot 0.5 \cdot I_{50}(v \parallel v)$ 时，`batch_dominates_parallel(v, B)` 为真。
- **架构无关的统一汇点并发度 $\kappa_s$：** 只要自竞争系数 $\alpha(v_s \parallel v_s) < 1.50$，汇点即保持 $\kappa_s = 2$ 双通道并行；仅当在途积压达到 `funnel_inflight` **且** 当前就绪批大小严格支配双通道并行时，才收敛到 $\kappa_s = 1$。一旦收敛到 $\kappa_s = 1$，任意具备正净收益的批大小（$B \ge 2$）均支配串行 $B=1$ 并立即组批派发。
- **帕累托有界波次聚合：** `marginal_coalesce_window_ms(v, b, b')` 将局部波次等待严格限制在 $\min(w_{\max}, \frac{b' - b}{b'}[C(v, 1) - \frac{C(v, b') - C(v, b)}{b' - b}])$ 内，且非源节点仅在存在正在执行且可在该窗口内完成补给的直接前驱时才会短暂聚合。

### 2.3 连续进度 `ActiveLedger`、共享松弛 RTA 与阻塞保护

- **`ActiveLedger`：** 以零热路径分配的连续进度积分 $p_e(t + \Delta t) = \min(1, p_e(t) + \Delta t / C_{\text{conc}}(v_e, B_e, \text{partners}(t)))$ 追踪在途内核。当已加载校准 JSON 画像且未开启 Prometheus 或 `ScheduleTrace` 时，`Engine` 自动跳过额外的 `Event(enable_timing=True)` 时间戳栅栏，消除 GPU 刷新开销。
- **共享松弛 RTA：** 在高优先级紧急汇点 $h$ 运行期间，内核接纳低优先级候选任务 $c$ 并发执行前，先校核其诱发干扰增量 $(1 - p_h)[C_{\text{conc}}(h, P \cup \{c\}) - C_{\text{conc}}(h, P)]$ 是否低于 $h$ 的剩余松弛与安全裕量之差；同优先级饱和流量则绕过该门控以维持满载吞吐。
- **周期相位预测器与阻塞保护：** `PhaseArrivalForecaster` 自动锁定各机器人的到达周期 $\hat{T}_r$（至少 4 次到达且满足 $\text{MAD}/\text{median} \le 0.15$ 时锁定），用于收紧隐式截止时间并在紧急波次到来前对松弛任务做有界让行（上限 `max_defer_ms = 22 ms`），避免非抢占式优先级反转。

## 3. 全量 10 组实测纯 JSON 执行画像

`xinfer/profiles/scheduler/` 下全部 10 组画像均使用 `benchmarks/rt_calibrate.py` 实机校准生成（`sm120` `bf16`/`mxfp8` 采样 40 轮，昇腾 950DT 采样 30 轮，`sm120` `nvfp4` 采样 25 轮；全部单发实测 CV $\le 0.71\%$）：

| 模型 | 加速器（`arch`） | 精度 | Vision B1 (ms) | Prefill B1 (ms) | Action B1 / B2 / B3 / B4 (ms) | $\alpha(A \parallel A)$ | 理论容量 (req/s) | 画像路径 |
|---|---|---|---:|---:|---|---:|---:|---|
| `wall-oss-1.0-nano` | RTX 5090 (`sm120`) | `mxfp8` | 1.88 | 4.28 | 2.14 / 2.49 / 3.09 / 3.38 | 1.13 | 169.2 | `wall-oss-1.0-nano/sm120-mxfp8.json` |
| `wall-oss-1.0-nano` | RTX 5090 (`sm120`) | `bf16` | 3.44 | 7.70 | 2.13 / 2.46 / 3.05 / 3.33 | 1.11 | 91.8 | `wall-oss-1.0-nano/sm120-bf16.json` |
| `wall-oss-1.0-nano` | RTX 5090 (`sm120`) | `nvfp4`¹ | 77.99 | 220.03 | 2.13 / 2.47 / 3.07 / 3.35 | 1.12 | 3.4 | `wall-oss-1.0-nano/sm120-nvfp4.json` |
| `wall-oss-0.5` | RTX 5090 (`sm120`) | `bf16` | 15.04 | 21.48 | 6.48 / 7.88 / 8.99 / 9.46 | 1.15 | 27.0 | `wall-oss-0.5/sm120-bf16.json` |
| `wall-oss-1.0-nano` | 昇腾 950DT (`ascend950dt9582`) | `hifp8`（带校准的逐张量静态 HiFP8） | 3.32 | 4.98 | 5.05 / 7.05 / 9.41 / 10.64 | 1.12 | 125.7 | `wall-oss-1.0-nano/ascend950dt9582-hifp8.json` |
| `wall-oss-1.0-nano` | 昇腾 950DT (`ascend950dt9582`) | `mxfp8` | 3.58 | 5.02 | 5.47 / 7.78 / 10.19 / 11.60 | 1.41 | 111.8 | `wall-oss-1.0-nano/ascend950dt9582-mxfp8.json` |
| `wall-oss-1.0-nano` | 昇腾 950DT (`ascend950dt9582`) | `bf16` | 4.47 | 6.77 | 5.47 / 7.79 / 10.24 / 11.60 | 1.40 | 90.8 | `wall-oss-1.0-nano/ascend950dt9582-bf16.json` |
| `wall-oss-0.5` | 昇腾 950DT (`ascend950dt9582`) | `hifp8`（带校准的逐张量静态 HiFP8） | 7.51 | 8.69 | 6.72 / 13.24 / 14.79 / 16.60 | 1.10 | 59.7 | `wall-oss-0.5/ascend950dt9582-hifp8.json` |
| `wall-oss-0.5` | 昇腾 950DT (`ascend950dt9582`) | `mxfp8` | 8.75 | 9.66 | 7.56 / 20.80 / 22.76 / 24.93 | 1.29 | 46.8 | `wall-oss-0.5/ascend950dt9582-mxfp8.json` |
| `wall-oss-0.5` | 昇腾 950DT (`ascend950dt9582`) | `bf16` | 13.12 | 17.24 | 7.53 / 20.81 / 22.78 / 24.95 | 1.30 | 32.2 | `wall-oss-0.5/ascend950dt9582-bf16.json` |

¹ `wall-oss-1.0-nano/sm120-nvfp4.json` 对应仓库当前内置的 `sm120` PyTorch 参考 NVFP4 线性算子路径。

## 4. 使用与校准流程

### 使用 `realtime`（默认）或 `fifo` 启动服务

```bash
# 默认启用统一 DAG-RTOS 调度器，并按 (model, arch, quantization) 自动解析纯 JSON 画像
xinfer-serve \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/checkpoint \
  --model-options '{"quantization": "hifp8"}' \
  --warmup observation.msgpack \
  --port 33985

# 显式指定 FIFO 基线，复用完全一致的 DispatchKernel
xinfer-serve \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/checkpoint \
  --scheduler fifo \
  --warmup observation.msgpack \
  --port 33985

# 可选：导出硬件 ScheduleTrace JSONL 或覆盖无量纲算法超参
xinfer-serve \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/checkpoint \
  --scheduler realtime \
  --default-budget-ms 150 \
  --scheduler-overrides '{"drain_band_ms": 15.0}' \
  --schedule-trace-out artifacts/schedule_trace.jsonl \
  --warmup observation.msgpack
```

### 校准新的硬件 / 模型 / 精度画像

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

### 运行调度评测与时间线一致性核验

```bash
# CPU 调度开销微基准（同时覆盖 fifo 与 realtime）
python benchmarks/rt_eval.py --mode cpu_bench \
  --profile xinfer/profiles/scheduler/wall-oss-1.0-nano/sm120-mxfp8.json \
  --iters 10000 --out artifacts/cpu_bench.json

# 理论模型与真实硬件 ScheduleTrace 逐阶段对齐校验
python tools/rt_timeline_compare.py \
  --profile xinfer/profiles/scheduler/wall-oss-1.0-nano/sm120-mxfp8.json \
  --schedule-trace artifacts/schedule_trace.jsonl \
  --out-json artifacts/fidelity.json \
  --out-svg artifacts/fidelity.svg
```

## 5. 更新后的实机基准评测结果

<p align="center">
  <img src="assets/rt_fig3_capacity_tail.svg" alt="昇腾 950DT 与 RTX 5090 上 FIFO 与实时 DAG-RTOS 的实机对比：含混合关键性、突发过载与 CPU 调度开销。" width="100%">
</p>

以下全部实机在线服务指标均使用 `benchmarks/rt_eval.py` 测得（每档 2 轮、0 错误、0 欠载，除特别说明外默认截止时间预算为 150 ms）。

### 5.1 昇腾 950DT（`ascend950dt9582`，CANN 9.3.0，CPU 与 NPU DVPP 图像预处理）

| 模型与精度 | 负载场景 | FIFO 服务端 P50 / P99 (ms) | Realtime 服务端 P50 / P99 (ms) | P99 变化 | 抖动间隙 (P99−P50) | 截止期违约率 DMR (150 ms / 紧急) |
|---|---|---:|---:|---:|---:|---:|
| `wall-oss-0.5` · 带校准的逐张量静态 HiFP8 | `N=1` (5.7 req/s) | 32.1 / 32.9 | 32.5 / 33.1 | +0.6% | 0.8 → **0.6 ms** | 0.0% → 0.0% |
| `wall-oss-0.5` · 带校准的逐张量静态 HiFP8 | `N=8` (43.9 req/s) | 99.1 / 113.2 | **65.1 / 88.4** | **−21.9%** | 14.2 → 23.3 ms | 0.0% → 0.0% |
| `wall-oss-0.5` · 带校准的逐张量静态 HiFP8 | `N=10` (54.7 req/s) | 113.9 / 149.2 | **78.8 / 116.8** | **−21.7%** | 35.3 → 38.0 ms | **3.44% → 0.00%** |
| `wall-oss-0.5` · MXFP8 | `N=6` (33.2 req/s) | 75.1 / 99.7 | **71.2 / 85.4** | **−14.3%** | 24.5 → **14.2 ms** | 0.0% → 0.0% |
| `wall-oss-0.5` · MXFP8 | `N=8` (43.9 req/s) | 122.9 / 135.4 | **103.8 / 112.6** | **−16.8%** | 12.5 → **8.8 ms** | **0.39% → 0.00%** |
| `wall-oss-0.5` · BF16 | `N=4` (22.3 req/s) | 88.6 / 101.9 | **79.9 / 98.2** | **−3.7%** | 13.3 → 18.3 ms | 0.0% → 0.0% |
| `wall-oss-0.5` · BF16 | `N=6` (32.6 req/s) | 149.3 / 188.8 | 160.3 / **170.2** | **−9.8%** | 39.4 → **9.9 ms** | 48.4% / 64.8% |
| `wall-oss-1.0-nano` · 带校准的逐张量静态 HiFP8 | `N=8` (44.5 req/s) | 52.2 / 59.9 | **43.7 / 54.8** | **−8.6%** | 7.7 → 11.0 ms | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · 带校准的逐张量静态 HiFP8 | `N=12` (66.5 req/s) | 40.1 / 55.6 | **39.5 / 52.4** | **−5.7%** | 15.4 → **13.0 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · 带校准的逐张量静态 HiFP8 | `N=16` (88.6 req/s) | 50.1 / 76.8 | 51.2 / **75.9** | **−1.2%** | 26.7 → **24.7 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · 带校准的逐张量静态 HiFP8 | `N=20` (110.4 req/s) | 77.0 / 105.0 | **71.2 / 98.5** | **−6.2%** | 27.9 → **27.3 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · 带校准的逐张量静态 HiFP8（DVPP） | `N=16` (88.7 req/s) | 42.8 / 77.7 | 43.4 / 83.5 | +7.5% | 34.9 → 40.1 ms | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · 带校准的逐张量静态 HiFP8（DVPP） | `N=20` (110.5 req/s) | 80.2 / 115.5 | **70.7 / 98.8** | **−14.4%** | 35.3 → **28.2 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · 带校准的逐张量静态 HiFP8 | **混合关键性 `N=16` (90 / 400 ms)** | 紧急 74.4 / 100.9 | **紧急 44.2 / 70.3** | **−30.3%** | 松弛 103.0 → **91.8** | **19.46% → 0.00%** |
| `wall-oss-1.0-nano` · 带校准的逐张量静态 HiFP8（EWMA¹） | **混合关键性 `N=16`（无画像）** | 紧急 74.4 / 100.9 | **紧急 45.3 / 79.2** | **−21.5%** | 松弛 103.0 → **93.1** | **19.46% → 0.18%** |
| `wall-oss-1.0-nano` · 带校准的逐张量静态 HiFP8 | **突发过载 `12+6` (100.5 req/s)** | 突发 95.6 / 117.8 | **突发 69.8 / 92.2** | **−21.7%** | 恢复：未恢复 → **0.0 s** | 恢复后 89.0 → **70.1 ms** |
| `wall-oss-1.0-nano` · MXFP8 | `N=8` (44.5 req/s) | 45.7 / 62.0 | **41.6 / 47.8** | **−23.0%** | 16.2 → **6.2 ms** | 0.0% → 0.0% |
| `wall-oss-1.0-nano` · BF16 | `N=12` (66.1 req/s) | 82.5 / 110.4 | **72.0 / 95.1** | **−13.9%** | 27.9 → **23.2 ms** | 0.0% → 0.0% |

¹ 在线 EWMA 自校准回退使用刻意置空的 JSON 画像（`stages: {}, interference_matrix: {}`）实测，用于验证未校准 `(model, arch, quant)` 组合在混合关键性负载下的稳定性。

### 5.2 NVIDIA RTX 5090（`sm120`，CUDA 13.3，按分辨率分桶的 `nvImageCodec` GPU JPEG 解码）

| 模型与精度 | 负载场景 | FIFO 服务端 P50 / P99 (ms) | Realtime 服务端 P50 / P99 (ms) | P99 变化 | 抖动间隙 (P99−P50) | 吞吐 / 备注 |
|---|---|---:|---:|---:|---:|---|
| `wall-oss-1.0-nano` · MXFP8 | `N=1` (5.7 req/s) | 25.5 / 41.1 | **25.4 / 33.0** | **−19.7%** | 15.6 → **7.6 ms** | 0.0% DMR |
| `wall-oss-1.0-nano` · MXFP8 | `N=16` (88.5 req/s) | 28.5 / 45.2 | **28.4** / 46.1 | +2.0% | 16.7 → 17.7 ms | 0.0% DMR |
| `wall-oss-1.0-nano` · MXFP8 | `N=20` (110.3 req/s) | 33.7 / 61.1 | 35.2 / **60.0** | **−1.7%** | 27.3 → **24.8 ms** | 0.0% DMR |
| `wall-oss-1.0-nano` · MXFP8 | `N=24` (132.8 req/s) | 32.4 / 48.7 | 34.9 / 49.9 | +2.5% | 16.2 → **15.1 ms** | 0.0% DMR |
| `wall-oss-1.0-nano` · MXFP8 | `N=28` (154.3 req/s) | 63.3 / 93.5 | **62.0 / 89.2** | **−4.6%** | 30.1 → **27.2 ms** | 0.0% DMR、0 欠载 |
| `wall-oss-1.0-nano` · MXFP8 | **混合关键性 `N=24` (90 / 400 ms)** | 紧急 32.3 / 51.3 | 紧急 33.6 / **47.3** | **−7.8%** | — | **0.0% 紧急 DMR** |
| `wall-oss-1.0-nano` · MXFP8 | **突发过载 `18+10` (155 req/s)** | 突发 52.0 / 78.5 | **突发 50.6 / 72.4** | **−7.8%** | 26.5 → **21.8 ms** | 恢复后 **69.5 → 61.4 ms**，0.0 s 恢复 |
| `wall-oss-1.0-nano` · BF16 | `N=1` (5.7 req/s) | 31.0 / 39.2 | **29.4 / 37.5** | **−4.3%** | 8.2 → **8.1 ms** | 0.0% DMR |
| `wall-oss-1.0-nano` · BF16 | `N=12` (66.1 req/s) | 42.4 / 58.1 | **41.9 / 58.0** | **−0.2%** | 15.7 → 16.1 ms | 0.0% DMR |
| `wall-oss-1.0-nano` · BF16 | `N=18` (87.3 req/s) | 200.6 / 210.5 | 200.7 / **205.1** | **−2.6%** | 9.9 → **4.4 ms** | 尾差收窄 56% |
| `wall-oss-0.5` · BF16（GPU JPEG） | `N=4` (22.0 req/s) | 109.9 / 127.6 | **99.1 / 121.2** | **−5.0%** | **P50 −9.9%** | 0.0% DMR |
| `wall-oss-0.5` · BF16（GPU JPEG） | `N=5` (25.8 req/s) | 175.0 / 219.0 | 187.8 / **198.0** | **−9.6%** | 44.0 → **10.2 ms** | 尾差收窄 77% |
| `wall-oss-0.5` · BF16（CPU JPEG） | `N=4` (22.0 req/s) | 134.3 / 153.5 | **97.5 / 113.1** | **−26.3%** | **P50 −27.4%** | **27.5% → 0.0% DMR** |

> **高吞吐 GPU JPEG 说明（`sm120` MXFP8 `N=28`）：** 按分辨率分桶的 `CudaJpegDecoder` 缓冲复用（`_jpeg_hw` SOF 头解析 + `_free_by_hw`，默认 `ingress_decode_max_batch=4`、`ingress_decode_threads=2`）消除了异构相机视角下的 `cudaMalloc` 抖动（`720×1280` 与 `480×640` 视角缓冲命中率 100%），在避免 `wall-oss-0.5` 容器 CPU 配额竞争的同时，将双线程解码上限从约 172 req/s 提升至约 235 req/s。结合 `WakeupMultiplexer` 截止时间对齐休眠，`realtime` 在 `N=28`（**154.3 req/s**）下稳定达到 **62.0 / 89.2 ms**（全面优于 FIFO 的 63.3 / 93.5 ms，0% DMR、0 欠载）。

### 5.3 CPU 调度派发开销（`benchmarks/rt_eval.py --mode cpu_bench`）

| 宿主机平台 | 调度策略 | `N=1` 空闲 P50 / P99 (µs) | `N=8` 在途 P50 / P99 (µs) | `N=16` 并发 P50 / P99 (µs) |
|---|---|---:|---:|---:|
| 昇腾 950DT 宿主机（Python 3.11，5,000 次） | `fifo` | 1.67 / 1.76 | 1.60 / 1.68 | 2.13 / 2.22 |
| 昇腾 950DT 宿主机（Python 3.11，5,000 次） | `realtime` | **4.68 / 4.89** | **14.68 / 15.22** | **16.96 / 18.18** |
| RTX 5090 宿主机（Python 3.10，10,000 次） | `fifo` | 1.68 / 2.21 | 1.60 / 2.06 | 2.35 / 2.95 |
| RTX 5090 宿主机（Python 3.10，10,000 次） | `realtime` | **6.26 / 8.40** | **18.32 / 23.04** | **22.43 / 30.29** |

### 5.4 理论模型与实测硬件时间线对齐校验

<p align="center">
  <img src="assets/rt_fig4_trace_alignment.svg" alt="RTX 5090 MXFP8 N=20 与昇腾 950DT HiFP8 N=12 上的理论模型与真实硬件 ScheduleTrace 对齐结果。" width="100%">
</p>

`realtime` 与 `fifo` 均输出完整的硬件 `ScheduleTrace` JSONL 日志（`arrive`、`ready`、`dispatch`、`gpu_end`、`complete`），并可通过 `tools/rt_timeline_compare.py` 同构对齐核验。在 RTX 5090 `wall-oss-1.0-nano` MXFP8（`N=20`，6,600 / 6,600 阶段完全匹配）上，加权 `TaskDAG` 干扰模型对真实 CUDA 硬件耗时的预测误差仅 **0.30–0.67 ms MAE**（`action` MAPE 7.9%，`prefill` MAPE 10.8%），起始时刻 MAE 仅 **0.55–0.75 ms**，且阶段间 GPU 交接气泡低至 `0.01 ms`。在昇腾 950DT `wall-oss-1.0-nano` 带校准的逐张量静态 HiFP8（`N=12`，3,240 / 3,240 阶段完全匹配）上，上游 `vision` 与 `prefill` 耗时误差仅 **0.61–0.71 ms MAE**（MAPE 8.7%–12.3%），起始时刻 MAE 为 **0.46–1.02 ms**。
