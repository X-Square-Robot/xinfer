# 实时图论 VLA 调度器

[English](realtime_scheduler.md) | 简体中文

XInfer 提供面向单卡、单模型、多机器人视觉-语言-动作（VLA）服务的实时图论调度器。
所有尾延迟收敛、抖动压缩与机队容量提升均在调度、发射与运行时编排层完成，**对 `xinfer/ops/` 算子库零修改**（`git diff origin/main -- xinfer/ops/` 为空）。

## 1. 问题背景与实时系统建模

在实时分块（RTC）机器人推理服务中 [Zhang et al., 2026]，每台机器人以固定节拍持续发送观测帧（如 180 ms RTC 周期、150 ms 响应预算），并必须在本地动作缓冲区耗尽前收到下一个动作块。当单张 GPU 同时服务 $R$ 台机器人时，传统的先到先服务（FIFO）调度存在三大结构性尾延迟根因：

1. **跨阶段 GPU 争用不可控。** 当上游阶段（`vision`、`prefill`）与延迟敏感的终点阶段（`action`）无约束并发执行时，会在 RTX 5090（SM120）上引发不对称的 SM、L2 与显存带宽争用。真机标定表明，`action || prefill` 并发会将 `action` 执行耗时拉长至 $\alpha = 1.78\times$（`wall-oss-1.0-nano` MXFP8）与 $\alpha = 2.52\times$（`wall-oss-0.5` BF16）。
2. **随机相位到达下的合批碎片化。** 批化动作解码在 GPU 上呈显著亚可加性（权重读取在同波内摊销）：在 `wall-oss-1.0-nano`（MXFP8）上，`action B=4` 仅需 `7.02 ms`（单台 `1.75 ms`），而 `B=1` 需 `5.18 ms`（单台提速 `2.95×`）；在 `wall-oss-0.5`（BF16）上，`action B=4` 仅需 `9.34 ms`（单台 `2.34 ms`），而 `B=1` 需 `6.46 ms`（`2.76×`）。零等待 FIFO 会在多台机器人相差几毫秒到达时频繁发射碎片化的 `B=1` 批次。
3. **入口、CPU 预处理与 GPU 队列中的优先级反转。** 在混合关键度车队（如 `90 ms` 紧急机器人与 `400 ms` 宽松机器人混跑）或突发到达场景下，FIFO 准入、无优先级图像解码与非抢占长算子会延迟更紧迫的截止时间。

### 面向非实时系统读者的基础知识

经典实时操作系统（RTOS）理论将每条推理请求 $i$ 建模为到达时刻 $r_i$、执行代价 $C_i$ 与绝对截止时间 $d_i = r_i + D_i$：

- **最早截止时间优先（EDF）** [Liu & Layland, 1973]：始终优先调度 $d_i$ 最小的就绪任务，在可抢占单资源系统上具有最优可调度性。
- **非抢占 EDF（NP-EDF）与有界阻塞** [Jeffay et al., 1991; Baker, 1991; Baruah, 2006]：CUDA Graph 一旦发射到 GPU 便不可抢占。若在紧急任务即将就绪前发射低优先级长算子，会引发优先级反转；**阻塞护栏（blocking guard）** 通过有界延迟发射安全消除此类阻塞。
- **DAG 关键路径响应时间分析** [Melani et al., 2015; Guan et al., 2009]：多阶段 VLA 请求本质上是有向无环图（DAG）。计算顶点松弛度时必须扣除其到终点的剩余关键路径耗时 $L(v)$。
- **GPU 干涉感知调度** [Elliott et al., 2013; Yang et al., 2018]：GPU 上双流并发会按标定膨胀系数 $\alpha(u \parallel v) \ge 1$ 拉长在飞任务的剩余工作量。实时追踪在飞流进度，可在发射并发任务前执行在线准入校验。

## 2. 三层 RTOS 架构

为保持调度器数学抽象优雅、代码精炼且可跨任意模型 DAG 与加速器移植，重构后的实现严格分离**机制层**、**策略层**与**声明式配置层**（图 1）：

![三层 RTOS 调度器架构图](assets/rt_fig1_rtos_architecture.svg)

| 架构层次 | 核心模块 | 职责划分 | 阶段名无关？ |
|---|---|---|---|
| 第一层：机制内核 | `xinfer/engine/scheduler/kernel.py`, `xinfer/engine/core.py` | 策略无关的执行原语：`IngressHeap`、`VertexRunQueue`、`ActiveLedger`、`WakeupTimer`、CUDA 流优先级、零拷贝 `MergedInputs.copy_into()` | 是（仅读取 `TaskDAG` 拓扑） |
| 第二层：图论策略 | `xinfer/engine/scheduler/policy.py`, `forecaster.py`, `fifo.py` | `DAGSlackScheduler`：EDF 准入、周期自适应收紧、NP-EDF 阻塞护栏、共享松弛度 RTA、Pareto 边配对与松弛度有界合批 | 是（零硬编码 `"vision"`、`"prefill"`、`"action"`） |
| 第三层：声明式 YAML | `xinfer/engine/scheduler/config.py`, `dag.py`, `xinfer/config/realtime/*/*.yaml` | 严格 `schema_version: 1` 双段式 YAML（`hardware_profile` + `policy`）与带权图模型 `TaskDAG` | 是（从图权自动推导并发上限与超可加冲突） |

## 3. 图论模型与核心调度机制

每个被服务的 VLA 模型均由 `TaskDAG` 抽象为带权任务-干涉有向无环图 $G = (V, E, c, \alpha)$（图 2）：

![带权任务干涉 DAG 与时序对比](assets/rt_fig2_dag_theorems.svg)

- **顶点 $v \in V$ 与依赖边 $(u, v) \in E$**：由 `VLAModel.stage_graph` 自动构建，原生支持线性流水线及任意分叉或菱形 DAG。
- **批化执行代价 $c_q(v, B)$**：各合法批大小 $B$ 对应的标定 `p50`/`p95`/`p99` GPU 耗时，并在运行期基于孤立 CUDA 事件实测值通过指数滑动平均（`ewma_alpha`）在线适配。
- **有向干涉边权 $\alpha(u \parallel v)$**：目标 GPU 上顶点 $u$ 与顶点 $v$ 并发执行时，顶点 $u$ 承受的实测耗时膨胀倍率。

仅凭图权 $(V, E, c, \alpha)$（零硬编码阶段名），`TaskDAG` 自动推导全部调度参数：

1. **尾部关键路径 $L(v)$**：通过逆拓扑动态规划计算顶点 $v$ 到任意终点的最坏剩余 GPU 耗时，据此确定各阶段有效截止时间与松弛度。
2. **自并发上限 $\kappa(v)$**：当同阶段自争用 $\alpha(v \parallel v)$ 超过标定阈值时自动收紧为单通道（`1`），否则允许双通道流水（`2`）以安全提升吞吐。
3. **超可加冲突判定**：自动识别满足 $\alpha(v_s \parallel u) c(v_s) + \alpha(u \parallel v_s) c(u) > (1 + \epsilon)(c(v_s) + c(u))$ 的终点/上游干涉对。
4. **事件门控就绪队列与 N=1 零气泡快路径**：单机空闲场景下，`VertexRunQueue` 立即链式发射全流程，实现零气泡单请求低延迟（`wall-oss-1.0-nano` MXFP8 `N=1` P50 `18.58 ms`，`wall-oss-0.5` BF16 `46.69 ms`）；多机负载下，下游顶点由 CUDA `event.query()` 门控提升，使就绪请求在不阻塞宿主循环的前提下汇聚为亚可加波次（`B=2..4`）。
5. **ActiveLedger 在飞进度账本与共享松弛度准入（RTA）**：每当在飞集合变化时，`ActiveLedger` 按瞬时速率 $1/\alpha_{\text{eff}}(t)$ 积分更新各在飞任务进度 $p \in [0, 1]$。向受保护的高关键度在飞流旁发射并发任务前，`check_shared_slack_admission` 校验所有在飞流被拉长后的预计完成时刻仍不超出其截止时间。
6. **Pareto 边配对、松弛度有界合批与硬定时救援**：当合批 $B \to B'$ 节省的 GPU 时间 $\Delta c(v, B') = B' c(v, 1) - c(v, B')$ 大于等待在飞上游完成的剩余时间时，调度器在安全松弛度余量内短暂等待并武装 `WakeupTimer`，确保绝不因等待导致超期。
7. **端到端 EDF 入口与周期预测器**：前端 `_PriorityExecutor` 将出口 `finish`（第 0 档）置于入口 `prepare`（第 1 档）之前按截止时间排序；`IngressHeap` 按 EDF 顺序驱动批化 GPU JPEG 解码（`DeviceImageDecoder.decode_batch`）；`PhaseArrivalForecaster` 锁定周期机器人的到达周期 $T_i$ 并将默认预算自动收紧至 $\max(T_i - \text{wire-headroom}, \text{floor})$。

## 4. 配置与硬件标定

每个模型、GPU 架构与量化档位均配备一份位于 `xinfer/config/realtime/<model>/<arch>-<quant>.yaml` 的自包含双段式 YAML 档案：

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

### 使用方式

使用实时调度器启动服务（默认开启；传入 `--scheduler fifo` 可切回传统 FIFO）：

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

在新 GPU 或新模型权重上自动标定并生成带 Schema 校验的 YAML 档案：

```bash
python benchmarks/rt_calibrate.py \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/wall-oss-1.0-nano-checkpoint \
  --model-options '{"quantization":"mxfp8"}' \
  --out xinfer/config/realtime/wall-oss-1.0-nano/sm120-mxfp8.yaml
```

通过 `--schedule-trace-out` 与 `tools/rt_timeline_compare.py` 核验理论模型与真实 GPU 时间轴的对齐精度：

```bash
python tools/rt_timeline_compare.py \
  --config xinfer/config/realtime/wall-oss-1.0-nano/sm120-mxfp8.yaml \
  --schedule-trace /tmp/schedule_trace.jsonl \
  --out-json /tmp/alignment.json \
  --out-svg /tmp/timeline_compare.svg
```

## 5. RTX 5090 真机实验评测

所有实验均在独占 NVIDIA GeForce RTX 5090（32 GB，SM120，PyTorch 2.10 / CUDA 13.0）上完成，采用标准闭环 RTC 压测工具（`benchmarks/robot_load.py`，6 轮随机相位、每机每轮 80 条稳态请求、150 ms 预算）与 `benchmarks/rt_eval.py`，全程**对 `xinfer/ops/` 算子库零修改**。

![RTX 5090 容量与尾延迟对比](assets/rt_fig3_capacity_tail.svg)

### 5.1 WALL-OSS-1.0-Nano（MXFP8 / BF16）与 WALL-OSS-0.5（BF16）多机并发压测

| 模型 / 精度 | 并发档位 | `origin/main`（FIFO）中位 P50 / P95 / P99（池化 P99） | DAG-RTOS（本文）中位 P50 / P95 / P99（池化 P99） | 优化收益 |
|---|---|---|---|---|
| `wall-oss-1.0-nano` `mxfp8` | `N=1` 单请求 | — | 18.58 / 19.05 / 19.50 ms（`engine` 16.18 ms） | 预热后 0 次图重捕获 |
| `wall-oss-1.0-nano` `mxfp8` | `R=1` | 39.84 / 42.88 / 45.07 ms | 38.73 / 40.29 / 41.69 ms（41.58 ms） | P99 -3.38 ms，0.0% 超期 |
| `wall-oss-1.0-nano` `mxfp8` | `R=12` | 48.74 / 61.80 / 69.67 ms | 49.22 / 61.32 / 66.01 ms（82.47 ms） | P99 -3.66 ms，差值 -19.8% |
| `wall-oss-1.0-nano` `mxfp8` | `R=20` | 74.37 / 98.30 / 106.79 ms（162.71 ms） | 71.92 / 90.49 / 97.27 ms（112.04 ms） | 池化 P99 -50.67 ms（-31.1%） |
| `wall-oss-1.0-nano` `mxfp8` | `R=25` | 128.88 / 182.99 / 196.39 ms（203.09 ms） | 124.22 / 152.14 / 162.99 ms（163.71 ms） | 池化 P99 -39.38 ms（-19.4%），差值 -42.6% |
| `wall-oss-1.0-nano` `mxfp8` | `R=28` | 过载 | 115.60 / 145.99 / 163.07 ms（192.33 ms） | 峰值 153.2 req/s（承载 +12%） |
| `wall-oss-1.0-nano` `bf16` | `N=1` 单请求 | — | 23.83 / 24.76 / 24.85 ms（`engine` 21.34 ms） | 预热后 0 次图重捕获 |
| `wall-oss-1.0-nano` `bf16` | `R=1` | 44.44 / 47.13 / 49.19 ms | 43.25 / 44.87 / 47.08 ms（48.76 ms） | P99 -2.11 ms，0.0% 超期 |
| `wall-oss-1.0-nano` `bf16` | `R=14` | 85.66 / 101.25 / 108.96 ms | 92.74 / 114.01 / 117.38 ms（148.48 ms） | 0.0% 超期，0.0 ms 欠载 |
| `wall-oss-1.0-nano` `bf16` | `R=15` | 155.92 / 172.26 / 176.66 ms（181.70 ms） | 101.93 / 123.56 / 129.90 ms（148.14 ms） | P99 -46.76 ms（-26.5%），0.0% 超期（容量 +7.1%） |
| `wall-oss-0.5` `bf16` | `N=1` 单请求 | — | 46.69 / 50.22 / 56.11 ms（`engine` 43.73 ms） | 预热后 0 次图重捕获 |
| `wall-oss-0.5` `bf16` | `R=2` | 61.11 / 74.21 / 76.43 ms（96.70 ms，0.10% 超期） | 61.42 / 73.45 / 77.55 ms（89.18 ms，0.0% 超期） | 池化 P99 -7.52 ms，0.0% 超期 |
| `wall-oss-0.5` `bf16` | `R=3` | 95.92 / 102.75 / 112.85 ms（121.43 ms，0.14% 超期） | 68.30 / 76.88 / 82.60 ms（91.27 ms，0.0% 超期） | 池化 P99 -30.16 ms（-24.8%） |
| `wall-oss-0.5` `bf16` | `R=4` | 106.76 / 119.13 / 132.98 ms（162.41 ms，11.93% 超期） | 90.51 / 113.83 / 118.80 ms（130.34 ms，0.0% 超期） | 池化 P99 -32.07 ms（-19.7%），0.0% 超期（容量 +33.3%） |

### 5.2 混合关键度、突发车队与调度器 CPU 开销

| 评测套件 | 测试配置（`wall-oss-1.0-nano` `mxfp8`） | `origin/main`（FIFO） | DAG-RTOS（本文） |
|---|---|---|---|
| 混合关键度（`rt_eval --mode heterog`） | `R=24`（12 台 90 ms 紧急 + 12 台 400 ms 宽松，4 轮） | 紧急池化 P50 / P95 / P99 = 87.02 / 150.93 / 173.25 ms（差值 86.23 ms） | 紧急池化 P50 / P95 / P99 = 88.10 / 135.27 / 148.20 ms（差值 60.10 ms，P99 -25.05 ms）；宽松池化 P99 = 209.38 ms（0.0% 超期） |
| 突发车队（`rt_eval --mode bursty`） | `18 -> +10 -> 18` 台机器人（峰值 28 台） | 突发前 P50 / P99 = 57.48 / 195.28 ms（差值 137.79 ms） | 突发前 P50 / P99 = 74.95 / 134.09 ms（P99 -61.19 ms，0.0% 超期）；突发期 P99 = 193.00 ms（140.9 req/s）；恢复期 P99 = 116.44 ms（0.0% 超期，0.0 ms 欠载） |
| 调度器 CPU 开销（`rt_eval --mode cpu_bench`） | 1,000 次迭代（`n1_idle` / `n8_active` / `n16_cosched`） | — | P50 = 10.8 us / 61.6 us / 75.2 us（不足单次 GPU 推理的 0.45%） |

### 5.3 理论与真实 GPU ScheduleTrace 时间轴对齐核验

图 4 对比了 `TaskDAG` 成对干涉模型预测与 `wall-oss-1.0-nano`（MXFP8，`R=25`）上捕获的 `6,000` 次 CUDA 事件实测耗时。由于双通道流水（$\kappa=2$）在高饱和下存在三流及以上并发，在线 EWMA 机制会自动弥合成对离线标定与多流实测耗时之间的残差。

![理论与真实 GPU ScheduleTrace 对齐](assets/rt_fig4_trace_alignment.svg)

## 6. 参考文献

1. C. L. Liu and J. W. Layland, "Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment," *Journal of the ACM*, vol. 20, no. 1, pp. 46–61, 1973.
2. T. P. Baker, "Stack-Based Scheduling of Realtime Processes," *Real-Time Systems*, vol. 3, no. 1, pp. 67–99, 1991.
3. K. Jeffay, D. F. Stanat, and C. U. Martel, "On Non-Preemptive Scheduling of Periodic and Sporadic Tasks," *IEEE Real-Time Systems Symposium (RTSS)*, pp. 129–139, 1991.
4. S. Baruah, "The Non-Preemptive Scheduling of Periodic Tasks upon Multiprocessors," *Real-Time Systems*, vol. 32, pp. 9–20, 2006.
5. N. Guan, M. Stigge, W. Yi, and G. Yu, "New Response Time Bounds for Fixed Priority Multiprocessor Scheduling," *IEEE Real-Time Systems Symposium (RTSS)*, pp. 387–396, 2009.
6. G. A. Elliott, B. C. Ward, and J. H. Anderson, "GPUSync: A Framework for Real-Time GPU Management," *IEEE Real-Time Systems Symposium (RTSS)*, pp. 33–44, 2013.
7. A. Melani, M. Bertogna, V. Bonifaci, A. Marchetti-Spaccamela, and G. C. Buttazzo, "Response-Time Analysis of Conditional DAG Tasks in Multiprocessor Systems," *Euromicro Conference on Real-Time Systems (ECRTS)*, pp. 211–221, 2015.
8. M. Yang, N. Otterness, T. Amert, J. Bakita, J. H. Anderson, and F. D. Smith, "Avoiding Pitfalls when Using NVIDIA GPUs for Real-Time Tasks in Autonomous Systems," *Euromicro Conference on Real-Time Systems (ECRTS)* / *RTAS*, 2018.
9. Y. Zhang et al., "Scaling VLA Serving Under Robotic Execution Constraints," *arXiv:2611.14969*, 2026.
