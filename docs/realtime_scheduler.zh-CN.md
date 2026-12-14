# 实时图论 VLA 调度器

[English](realtime_scheduler.md) | 简体中文

XInfer 提供面向单卡、单模型、多机器人视觉-语言-动作（VLA）服务的实时图论调度器（`DAG-RTOS`）。
所有尾延迟收敛、抖动压缩与机队容量提升均在调度、发射与运行时编排层完成，**对 `xinfer/ops/` 算子库零修改**（`git diff origin/main -- xinfer/ops/` 为空）。

## 1. 问题背景与实时系统建模

在实时分块（RTC）机器人推理服务中 [Zhang et al., 2026]，每台机器人 $k \in \{1, \dots, R\}$ 以固定节拍持续发送多相机观测帧（例如 180 ms RTC 周期、150 ms 响应预算），并提交实时作业 $J_i = (r_i, D_i, d_i)$，其中 $r_i$ 为到达时刻、$D_i$ 为相对响应预算、$d_i = r_i + D_i$ 为绝对截止时间。推理在 $f_i$ 时刻完成，端到端响应时间为 $R_i = f_i - r_i$；当且仅当 $R_i \le D_i$ 时，机器人本地动作缓冲区不发生欠载（underflow）。

当单张 GPU（NVIDIA RTX 5090，SM120，170 SMs）同时服务 $R$ 台机器人时，传统的阶段级先到先服务（FIFO）调度存在三大结构性尾延迟根因：

1. **跨阶段 GPU 争用呈显著不对称性。** 当上游计算阶段（`vision`、`prefill`）与延迟敏感的终点阶段（`action`）无约束并发执行时，会在 SM120 上引发剧烈的 SM、L2 与显存带宽争用。真机标定表明，`action || prefill` 并发会将 `action` 耗时拉长至 $\alpha = 1.78\times$（`9.22 ms` vs `5.18 ms`，`wall-oss-1.0-nano` MXFP8）、$\alpha = 2.65\times$（`13.73 ms` vs `5.19 ms`，`wall-oss-1.0-nano` BF16）以及 $\alpha = 2.52\times$（`16.28 ms` vs `6.46 ms`，`wall-oss-0.5` BF16）。
2. **亚可加终点波次的合批碎片化。** 上游 `vision` 与 `prefill` 以 `B=1` 执行，而终点 `action` 去噪可在 `B=1..4` 波次内摊销模型权重读取：在 `wall-oss-1.0-nano`（MXFP8）上，`action B=4` 仅需 `7.02 ms`（单台 `1.75 ms`），对比 `B=1` 的 `5.18 ms` 单台提速 `2.95×`；在 `wall-oss-1.0-nano`（BF16）上为 `6.98 ms` 对比 `5.19 ms`（`2.97×`）；在 `wall-oss-0.5`（BF16）上为 `9.34 ms` 对比 `6.46 ms`（`2.77×`）。零等待 FIFO 在多台机器人相差几毫秒到达时会频繁发射碎片化的 `B=1` 批次。
3. **入口、CPU 预处理与 GPU 队列中的端到端优先级反转。** 在混合关键度车队（如 `90 ms` 紧急机器人与 `400 ms` 宽松机器人混跑）或突发流量场景下，FIFO 准入、无优先级图像解码与非抢占 CUDA Graph 发射会导致宽松或新到达请求阻塞临近截止时间的紧急任务。

### 面向非实时系统读者的基础知识

经典实时操作系统（RTOS）理论为多阶段 VLA 服务提供了严格的数学原语：

- **最早截止时间优先（EDF）** [Liu & Layland, 1973]：始终优先调度绝对截止时间 $d_i$ 最小的就绪任务，在可抢占单资源系统上具备最优可调度性。
- **非抢占 EDF（NP-EDF）与有界阻塞** [Baker, 1991; Jeffay et al., 1991; Baruah, 2006]：CUDA Graph 一旦提交至 GPU 便无法在执行中途抢占。若在紧急任务即将就绪前发射低优先级长算子，会造成非抢占阻塞；**阻塞护栏（blocking guard）** 通过有界延迟发射安全消除此类优先级反转，同时防止低优先级任务饥饿。
- **DAG 关键路径响应时间分析** [Guan et al., 2009; Melani et al., 2015]：多阶段 VLA 推理请求本质上是一个带依赖的有向无环图（DAG）。衡量任意顶点的截止时间紧迫度与剩余松弛度时，必须扣除其到终点的最坏关键路径耗时 $L_{99}(v)$。
- **GPU 干涉感知准入** [Elliott et al., 2013; Yang et al., 2018]：GPU 上双流并发会按标定成对减速系数 $\alpha(u \parallel v) \ge 1$ 拉长在飞任务的剩余工作量。连续积分追踪在飞流进度，可在发射并发流之前完成在线响应时间准入校验。

## 2. 三层 RTOS 架构

为保持调度器数学抽象严谨、代码精炼且可跨任意模型 DAG 与加速器移植，实现严格解耦了**机制层**、**策略层**与**声明式配置层**（图 1）：

![三层 RTOS 调度器架构图](assets/rt_fig1_rtos_architecture.svg)

| 架构层次 | 核心模块 | 职责划分 | 阶段名无关？ |
|---|---|---|---|
| 第一层：机制内核 | `xinfer/engine/scheduler/kernel.py`, `xinfer/engine/core.py` | 策略无关的执行原语：`IngressHeap`、`VertexRunQueue`、`ActiveLedger`、`WakeupMultiplexer`、CUDA 流优先级、零拷贝 `MergedInputs.copy_into()` | 是（仅读取 `TaskDAG` 拓扑） |
| 第二层：图论策略 | `xinfer/engine/scheduler/policy.py`, `forecaster.py`, `fifo.py` | `DAGSlackScheduler`：EDF 准入、周期预测与预算收紧、NP-EDF 阻塞护栏、共享松弛度 RTA、Pareto 边配对与松弛度有界合批 | 是（零硬编码 `"vision"`、`"prefill"`、`"action"`） |
| 第三层：声明式 YAML | `xinfer/engine/scheduler/config.py`, `dag.py`, `xinfer/config/realtime/*/*.yaml` | 严格 `schema_version: 1` 双段式 YAML（`hardware_profile` + `policy`）与带权任务-干涉图模型 `TaskDAG` | 是（从图权自动推导并发上限、超可加冲突与未批化容量） |

## 3. 带权任务-干涉图模型与核心调度机制

每个被服务的 VLA 模型均由 `TaskDAG` 抽象为带权任务-干涉有向无环图 $G = (V, E, c_q, \alpha)$（图 2）：

![带权任务干涉 DAG 与时序对比](assets/rt_fig2_dag_theorems.svg)

- **前驱依赖图 $(V, E)$**：直接从 `VLAModel.stage_graph` 自动绑定，将顶点划分为源点集 $V_{\text{src}}$、终点集 $V_{\text{sink}}$ 与上游集 $V_{\text{up}} = V \setminus V_{\text{sink}}$ 并赋予拓扑秩 $\text{rank}(v)$（原生支持线性流水线以及任意分叉或菱形 DAG）。
- **标定批化执行代价张量 $c_q(v, B)$**：各合法批大小 $B$ 对应的离线标定分位 GPU 耗时（$q \in \{\text{p50}, \text{p95}, \text{p99}\}$），并在运行期结合孤立 CUDA 事件的指数滑动平均（`ewma_alpha`）在线微调：

$$\tilde{c}_{50}(v, B) = 0.7\,c_{50}(v, B) + 0.3\,\hat{c}_{\text{ewma}}(v, B)$$

- **有向成对干涉边权 $\alpha(u \parallel v)$**：前景顶点 $u$ 与背景顶点 $v$ 并发执行时承受的实测耗时膨胀倍率：

$$\alpha(u \parallel v) = \frac{c_{50}(u \parallel v)}{c_{50}(u, 1)} \ge 1$$

### 3.1 逆拓扑尾部关键路径、子截止时间与动态松弛度

借助逆拓扑动态规划（`tail_critical_path_ms`），`TaskDAG` 计算任意顶点 $v \in V$ 到终点的最坏剩余 GPU 耗时，从而唯一确定顶点级子截止时间（`sub_deadline_s`）与动态松弛度：

$$L_{99}(v) = \max_{w \in \text{out}(v)} \bigl(c_{99}(w, 1) + L_{99}(w)\bigr), \qquad d_{i,v} = d_i - \frac{L_{99}(v)}{1000}$$

$$\text{slack}_i(t, v, B) = (d_i - t)\cdot 1000 - \Bigl(c_{99}(v, B) + \sum_{w \notin \text{done}(i) \cup \{v\}} c_{99}(w, 1)\Bigr)$$

按 $(d_{i,v}, \text{slack}_i, r_i)$ 对就绪候选排序，可从根源消除新到达上游阶段抢占临近交付终点阶段的优先级反转。

### 3.2 图权自动推导的开源模型并发调度域

仅依据图权 $(V, E, c_q, \alpha)$（**零模型专属 `if/else` 分支**），`TaskDAG` 自动推导四项结构判定：

1. **自并发上限 $\kappa(v)$（`self_concurrency_cap`）**：对于支持合批的顶点 $v$，当同阶段自争用 $\alpha(v \parallel v) \ge \alpha_{\text{self}}$（`1.90`）或批化波次显著优于双通道并发（$c_{50}(v, B_2) < (1 - \delta)\,c_{50}(v \parallel v)$）时，自动收紧为单通道（$\kappa(v) = 1$）；否则开放双通道流水（$\kappa(v) = 2$）。
2. **成对超可加冲突判定（`is_superadditive_pair`）**：当终点与上游顶点对 $(v_s, u)$ 的并发拉伸耗时严格超过孤立串行之和时，标记为超可加冲突：

$$\max\bigl(c_{50}(v_s \parallel u),\; c_{50}(u \parallel v_s)\bigr) > (1 + \epsilon)\bigl(c_{50}(v_s, 1) + c_{50}(u, 1)\bigr)$$

3. **饱和门控上游扩张（`allow_multi_upstream`、`can_expand_upstream_at_saturation`）**：当所有上游自争用 $\alpha(u \parallel u) < 1.90$ 时直接允许双通道流水；当处于 $1.90 \le \alpha(u \parallel u) < 2.00$ 区间时，先维持单通道洁净执行，待高负载积压出现后再自动扩张至双通道。
4. **未批化容量需求门控（`unbatched_pair_capacity_rps`）**：根据图权估算不合批时的瓶颈吞吐上限 $C_{\text{unbatched}} = 1000 / c_{\text{eff}}$，并与 `PhaseArrivalForecaster` 观测的实时车队到达率 $\lambda$ 比较，仅在 $\lambda > C_{\text{unbatched}}$ 时激活高强度终点波次合批。

在 RTX 5090（SM120）上，同一套图论方程无需任何硬编码即自动将三份开源模型档案归入三种物理调度域：

| 模型 / 精度 | 孤立 `V` / `P` / `A` `B=1`（ms） | `action` `B=4`（单台提速） | `A` 与 `P` 并发耗时（减速比） | `P` 自并发减速比 | `TaskDAG` 自动推导的调度域 |
|---|---|---|---|---|---|
| `wall-oss-1.0-nano` `mxfp8` | 1.85 / 4.18 / 5.18 | 7.02 ms（2.95×） | 9.22 ms（1.78×，亚可加） | 1.72×（< 1.90） | 双通道流水重叠 + 需求门控 `B=2..4` 终点合批 |
| `wall-oss-1.0-nano` `bf16` | 3.43 / 7.65 / 5.19 | 6.98 ms（2.97×） | 13.73 ms（2.65×，超可加） | 1.86×（< 1.90） | 终点/上游冲突串行化 + 事件门控 `B=2..4` 波次合批 |
| `wall-oss-0.5` `bf16` | 14.76 / 21.74 / 6.46 | 9.34 ms（2.77×） | 16.28 ms（2.52×，超可加） | 1.94×（≥ 1.90） | 常规单通道上游 + 饱和双通道扩张 + `B=2..4` 终点保护 |

### 3.3 分段在飞进度积分（`ActiveLedger`）与共享松弛度准入（RTA）

随着并发批次的发射与完成，在飞 GPU 流集合 $\mathcal{A}(t)$ 随时间分段恒定。`ActiveLedger` 按当前干扰修正后的瞬时执行速率，持续积分推进每个在飞批次 $k$ 的归一化进度 $p_k(t) \in [0, 1]$：

$$p_k(t + \Delta t) = \min\Bigl(1,\; p_k(t) + \frac{\Delta t}{c_{50}(v_k, B_k, \mathcal{A}(t))}\Bigr)$$

在向在飞流旁并发发射候选顶点 $v$ 之前，`check_shared_slack_admission` 预测加入 $v$ 后（即 $\mathcal{A}(t) \cup \{v\}$ 下）所有受保护在飞流 $k$ 被拉长的剩余耗时，并严格校验其满足安全余量 $M_{\text{safe}}$：

$$t + \bigl(1 - p_k(t)\bigr)\, \frac{c_{50}\bigl(v_k, B_k, \mathcal{A}(t) \cup \{v\}\bigr)}{1000} + \frac{R_{\text{rem}}(k) + M_{\text{safe}}}{1000} \le d_k$$

### 3.4 带周期相位前瞻的非抢占 EDF 阻塞护栏

由于 GPU 核函数一经发射便不可抢占，`_blocking_guard_defer` 负责消除低优先级（`slack`）任务引发的无界优先级反转。在发射预计于 $f_{\text{cand}}$ 结束的非紧急阶段前，护栏同时扫描在飞等待依赖的紧急任务以及 `PhaseArrivalForecaster` 预测的未来窗口 $[t, t + H]$ 内即将到达的紧急请求 $\hat{r}_u$：若立刻发射会使紧急任务松弛度跌破 $M_{\text{safe}}$，而延迟至 $\hat{r}_u$ 既不危及候选任务自身余量又不超过硬防饥饿上限 `max_defer_ms`（`22 ms`），则主动延迟发射并由 `WakeupMultiplexer` 在 $\hat{r}_u$ 精准唤醒。

### 3.5 亚可加波次合批、Pareto 边配对与硬定时救援

对任意支持批化的顶点 $v$，将 $B$ 条请求合并为单波可节省的 GPU 净时间为：

$$\Delta c(v, B) = B \cdot c_{50}(v, 1) - c_{50}(v, B)$$

当部分波次 $B < B'$ 就绪且仍有上游生产者正在执行时，`_should_hold_partial_wave` 仅在同时满足以下条件时短暂攒批：（1）单请求边际省时 $(\Delta c(v, B')/B') - (\Delta c(v, B)/B) \ge \delta_{\text{marg}}$；（2）队首请求松弛度高于 `critical_flush_slack_ms`；（3）有界等待窗口 $W_{\text{hold}}$ 严格落入剩余安全余量内。针对超可加依赖边 $(u, v)$，Pareto 边配对进一步给出配对窗口 $W(u \to v) = \min\bigl(0.45\,c_{50}(u, 1),\, \max(0,\, c_{50}(v \parallel u) - c_{50}(v, B_2) - 1.0)\bigr)$，将紧随完成的上游输出汇聚为洁净的 `B=2..4` 波次。`WakeupMultiplexer` 将硬救援定时武装至 $\min(\hat{t}_{\text{producer}}, t + W_{\text{hold}})$，保证等待绝不诱发截止时间违约。

### 3.6 事件门控就绪队列、`N=1` 零气泡快路径与端到端 EDF 入口

- **`N=1` 零气泡快路径**：当 GPU 空闲且仅单台机器人运行时，`VertexRunQueue` 跳过宿主事件轮询并在设备流上直接链式发射全流程（`wall-oss-1.0-nano` MXFP8 `N=1` P50 `18.58 ms`，BF16 `23.83 ms`，`wall-oss-0.5` BF16 `46.69 ms`，预热后 `0` 次 CUDA Graph 重捕获）。
- **多机事件门控提升**：在车队负载下，下游顶点暂存于 `dep_waiting` 并通过非阻塞 CUDA `event.query()` 提升至 `ready`，在不阻塞宿主调度循环的前提下自然汇聚为亚可加波次。
- **端到端 EDF 入口与周期自适应收紧**：前端 `_PriorityExecutor` 按 `(tier, deadline_s)` 将出口 `finish`（第 0 档）严格排在入口 `prepare`（第 1 档）之前；`IngressHeap` 按 EDF 顺序驱动批化 GPU JPEG 解码（`DeviceImageDecoder.decode_batch`，`B=1..4`）；`PhaseArrivalForecaster` 在线锁定周期机器人的到达间隔 $T_i$，并将保守默认预算自动收紧至 $\max(T_i - \text{wire-headroom}, \text{floor})$。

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

所有实验均在独占 NVIDIA GeForce RTX 5090（32 GB，SM120，PyTorch 2.10 / CUDA 13.0）上同机同构建对比 `--scheduler fifo` 与 `--scheduler realtime`，采用标准闭环 RTC 压测工具（`benchmarks/robot_load.py`，6 轮随机相位、每机每轮 80 条稳态请求、150 ms 预算）与 `benchmarks/rt_eval.py`，全程**对 `xinfer/ops/` 算子库零修改**。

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

图 4 对比了 `TaskDAG` 成对干涉模型预测与 `wall-oss-1.0-nano`（MXFP8，`R=25`）上捕获的 `6,000` 次 CUDA 事件实测耗时。全局时长 MAE 为 `3.84 ms`（`vision` `3.10 ms`、`prefill` `3.72 ms`、`action` `4.69 ms`），调度器策略与真实硬件流之间的派发顺序保真度达 `100.0%`。由于双通道流水（$\kappa=2$）在高饱和下存在三流及以上并发，在线 EWMA 机制会自动弥合成对离线标定与多流实测耗时之间的残差。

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
