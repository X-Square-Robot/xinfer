# 面向 VLA 推理服务的昇腾 950DT 片上数据流、耦合 SuperKernel 与动态核重配置技术报告

[English](ascend950dt_dataflow.md) | 简体中文

## 1. 研究动机与昇腾 950DT Roofline 硬件模型

实时视觉-语言-动作（VLA）具身控制需要在单次 `12–42 ms` 控制周期内，连续串行执行三个计算特征截然不同的阶段。在 XInfer 中，**WALL-OSS-0.5**（32 层 Qwen2.5-VL ViT + 36 层 Qwen2.5-VL MoT Expert-0 预填充 + 36 层 1024 宽 MoT Expert-1 流匹配动作专家，5 步欧拉采样）与 **WALL-OSS-1.0-Nano**（24 层 Qwen3.5 ViT + 24 层混合 18 层门控 DeltaNet 与 6 层门控全注意力预填充 + 24 层 10 步 AdaRMS 流匹配动作流）已经配备了静态 `NPUGraph` 图回放、加载期 `FRACTAL_NZ` 权重预格式化（稳态零 `TransData`）、`1×128` SIMD `MXFP8` 以及**带校准的逐张量静态 HiF8**（[昇腾 950DT HiF8 技术研究报告](ascend950dt_hif8_report.zh-CN.md)）。

然而，即便完成了上述单算子融合与完整的 `NPUGraph` 捕获，在**昇腾 950DT**（`Ascend950DT_9582`，`dav-3510` / `arch35`，CANN 9.3.0）上采集的 `msprof` 硬件 PMU 追踪数据仍然暴露出四项制约硬件效率的深层结构性瓶颈：

1. **FixPipe 落盘全局显存（GM）的尾声往返开销**：独立 GEMM 必须通过 FixPipe 将数百 MiB 的 FP32/BF16 中间激活（`[2112, 6912]`、`[464, 12288]`、`[16, 4096]`）写出至 L2/HBM（`aic_fixpipe_ratio = 31%–59%`），迫使下游 Vector 尾声（`SwiGLU`、`GELU_tanh`、残差归一化与静态量化）阻塞在显存读取上。
2. **`M = 16` 去噪循环中 AIC 与 AIV 的串行空转交替**：单次请求历经 240–360 层 Transformer 访问，当 `16` 或 `64` 个向量核（`AIV`）执行 RMSNorm/AdaRMSNorm 及激活量化时，`32` 个矩阵核（`AIC`）完全闲置等待；反之当 AIC 从 HBM 流式读取权重时，`64` 个 AIV 又处于空等状态。
3. **`128 MiB` 共享 L2 缓存冲刷污染**：动作阶段每步欧拉迭代流式读取 `186–756 MiB` 的一次性线性权重，直接驱逐了可跨步复用的 `2.81–27.00 MiB` 提示词 KV 缓存、分块 KV 局部累加缓冲与门控 DeltaNet 状态缓冲，导致下游算子的 L2 读命中率暴跌至 `16.8%–31.0%`。
4. **僵化的核数网格与跨波次尾部溢出**：在异构张量形状上使用固定启动网格，要么严重浪费 `64` 个 AIV（`M = 16` 归一化与归约仅占 `16/64` AIV，`26`-DoF FP32 读出头仅占 `2/32` AIC），要么刚好越过 `32`-AIC 单波次物理边界（`52` 个 Mix 块拆成 `32 + 20` 双波次尾溢出，在 `WALL-OSS-0.5` 动作注意力上凭空损失 `+1.415 ms`）。

本文系统阐述 XInfer 的 **`ascend:dataflow`** 架构（`priority = 15`，在昇腾 950DT 上默认自动接管，零模型分叉、零配置开关）：包含 25 个全新 `STATIC_ASCENDC` 耦合 `__mix__(1, 2)` SuperKernel 与波次均衡 Vector/Mix 算子、显式双层 `128 MiB` L2 缓存驱逐分级机制，以及跨阶段与 SuperKernel 核内的动态 `AIC / AIV` 核数及耦合模式重配置。

### 1.1 芯片微架构与实测稳态 Roofline 拐点

表 1 汇总了 `Ascend950DT_9582`（`1650 MHz`，`xinfer/observability/roofline.py`）的核心物理参数及其对片上数据流调度的设计约束。

| 硬件资源 | 昇腾 950DT（`dav-3510`）物理规格 | 实测稳态峰值与数据流设计含义 |
|---|---|---|
| **异构计算核心** | **32 AIC**（Cube）+ **64 AIV**（Vector）@ `1650 MHz`；硬件 **`__mix__(1, 2)`** 耦合将 `1 AIC`（`bid`）绑定至 `2 AIV`（`aiv_id = 2 * bid + sid`，`sid in {0, 1}`） | 纯矩阵算子以 `AI_CORE`（`<= 32` AIC）运行；纯向量算子须打满全部 **`64` 个 AIV**（`AI_VECTOR`）；耦合 `L0C -> UB` 流水线以 `MIX_AIC`（单波次 `<= 32` 组 `1 AIC + 2 AIV`）运行。 |
| **AIC 私有片上缓存** | 每核 **`512 KiB` L1**（总计 `16.0 MiB`）、**`64 KiB` L0A**、**`64 KiB` L0B**、**`256 KiB` FP32 L0C** | 单波次即可容纳完整 `M = 16` 激活（`16–32 KiB`）加双缓冲权重切片（`64–256 KiB`），或分块 KV 注意力的 `K + V + Q + P` 瓦片（`84 KiB < 512 KiB`）。 |
| **AIV 私有片上缓存** | 每核 **`248 KiB` 统一缓冲区（UB）**（总计 `15.5 MiB`）+ **`16 KiB` 指令缓存（I-Cache）** | 将第二相位 `L0C -> UB` 累加窗口（`[0..8192)`）与 `post_attn_mlp_norm` 跨相位常驻残差/归一化区（`[8192..28672)` / `[8192..29696)`，门控版 `[8192..36864)`）及预加载 HiF8 标量缩放槽（`[41984..42272)`）严格隔离；`16 KiB` I-Cache 约束 SuperKernel 以 3 层为粒度展开。 |
| **片上硬件直连旁路** | 直连 FixPipe **`L0C -> UB`**（`asc_copy_l0c2ub`）与 MTE3 **`UB -> L1`**（`asc_copy_ub2l1`） | 将 FP32 Cube 累加结果直投配对 AIV UB（支持 `DUAL_DST_SPLIT_N` / `DUAL_DST_SPLIT_M`），并将 Softmax 概率 `P_c` 直回 AIC L1，**全程零 L2/HBM 落盘流量**。 |
| **共享 L2 与 HBM** | **`128 MiB` 片上共享 L2**；`96 GiB` HBM（理论 `4,000 GB/s`，`1 GiB` `copy_` 稳态实测 **`3,299 GB/s`**） | 可跨步复用的 `prompt_kv`（`2.81–27.00 MiB`）与核间转置工作区（`16–64 KiB`）仅占 L2 的 `5%–22%`（标记 `NORMAL_LAST_VICTIM`）；单步流式动作权重（`186–756 MiB/步`）超出 L2 容量（标记 `NORMAL_FIRST_VICTIM`）。 |
| **Cube 算力峰值拐点** | `8192^3` 稳态 GEMM：**BF16 `428.8 TFLOP/s`**、**MXFP8 `785.5 TFLOP/s`**、**HiF8 `845.8 TFLOP/s`** | 对照 `3,299 GB/s` HBM 的算术强度拐点： $\mathcal{I}^\star_{\mathrm{BF16}} = 130.0\text{ FLOP/B}$， $\mathcal{I}^\star_{\mathrm{MXFP8}} = 238.1\text{ FLOP/B}$， $\mathcal{I}^\star_{\mathrm{HiF8}} = 256.4\text{ FLOP/B}$。 |

### 1.2 单次控制周期内的两类悬殊计算区间

对于激活矩阵 $\mathbf{X} \in \mathbb{R}^{M \times K}$ 与权重矩阵 $\mathbf{W} \in \mathbb{R}^{N \times K}$ 的线性投影，设激活与权重每元素字节数分别为 $b_a$ 与 $b_w$（BF16 下 $b_w = 2$，静态 HiF8 下 $b_w = 1$，`1×128` MXFP8 下 $b_w = 1.0078$），其有效算术强度为：

$$
\mathcal{I}(M, N, K) = \frac{2 M N K}{b_a M K + b_w N K + 2 M N}
$$

将该式代入 VLA 三个阶段，硬件执行立即分化为两个截然相反的物理区间：

- **区间 I —— Cube 算力受限与尾声带宽受限的视觉编码 / 预填充阶段（ $M \in [464, 2112]$）**：此时 $\mathcal{I} \in [190, 680]\text{ FLOP/B} > \mathcal{I}^\star$，`msprof` 实测 `aic_mac_ratio = 73%–86%`。由于 Cube 乘累加单元已高度饱和，收益不可能来自小批量 GEMM，而来自：**通过耦合 `L0C -> UB` GEMM+SwiGLU / GEMM+GELU 消除 FixPipe 落盘尾声流量**（在 `WALL-OSS-0.5` ViT 上省去 `891.0 MiB` 中间张量及 `1.74 GiB` GM 读写往返流量，在 `WALL-OSS-1.0-Nano` 预填充上省去 `250.1 MiB` 中间张量及 `500.25 MiB` GM 读写往返流量）、**将碎片化多遍 Vector 链融为单遍 64-AIV 算子**（`prefill_gdn_prestate`、`vision_res_layernorm`），以及**多行 64-AIV 向量组批**（`_mx_pick_batch`、`hf8_*_static_quant`）。
- **区间 II —— HBM 权重带宽与跨核同步受限的动作去噪循环（ $M = 16$， $S \in \lbrace 5, 10 \rbrace$ 步欧拉采样）**：当 $M = 16 \ll N, K \in [1024, 5120]$ 时，权重读取主导访存分母，算术强度退化为 $\mathcal{I} \approx 2M / b_w$，在 BF16 下仅为 $\mathbf{16.0\text{ FLOP/B}}$（低于拐点 $8.1$ 倍），在静态 HiF8 下仅为 $\mathbf{32.0\text{ FLOP/B}}$（低于拐点 $8.0$ 倍）。`msprof` 实测 `aic_mac_ratio = 7%–13%`，而 `aic_mte2_ratio = 50%–79%`。在此区间内，每一次多余的 GM 激活落盘、每一段 HBM MTE2 停摆等待 AIV 的串行空隙、每一次 `prompt_kv` 的 L2 驱逐未命中，以及每一次越过 32-AIC 边界的双波次尾溢出，都会 1:1 直接叠加到端到端延迟上——这正是**耦合多层 SuperKernel、跨相位权重预取重叠、L2 驱逐分级与动态核重配置**发挥决定性作用的根源。

---

## 2. 端到端 VLA 推理计算流与数学形式化表达

图 1 给出了 **WALL-OSS-0.5** 与 **WALL-OSS-1.0-Nano** 完整的三阶段推理计算图、张量几何尺寸、L2 常驻 `prompt_kv` 交接路径与 `StageQuant` 精度边界。

![三阶段 VLA 推理计算流与精度边界](assets/dataflow_vla_architecture_flow.png)

### 2.1 三阶段张量几何、预填充末层仅写 KV 提前退出与 StageQuant 边界

**三阶段模型几何与预填充末层仅写 KV 提前退出机制**：

- **WALL-OSS-0.5**：第一阶段运行 `32` 层 Qwen2.5-VL ViT（ $D_v = 1280, H_v = 16, d_v = 80$，中间维 $I_v = 3420$ 在 `xinfer/models/wall_oss_0_5/model.py` 中对齐填充至 $3456$，使 `gate_up` 宽度为 $2 I_v = 6912$），处理 3 路相机共 $M_{\mathrm{vit}} = 2112$ 个图像块，再经 $2 \times 2$ 空间 `PatchMerger`（ $[528, 5120] \to [528, 2048]$）。第二阶段运行 `36` 层 MoT Expert-0 GQA 预填充（ $P = 768, D_p = 2048, H_q / H_{kv} = 16 / 2, d = 128, I_p = 11008$）；由于下游动作专家仅读取提示词 KV 缓存，**第 35 层在写完 KV 缓存后立即提前返回**（`xinfer/models/wall_oss_0_5/optimized.py`），仅执行 `35` 次 SwiGLU MLP 并跳过末层归一化与词表头投影。第三阶段在 $S = 5$ 步欧拉循环上运行 `36` 层 MoT Expert-1（ $M = 16, D_a = 1024, I_a = 2048, H_q / H_{kv} = 16 / 2, d = 128$，动作自由度 $A = 26 \to 20$）。
- **WALL-OSS-1.0-Nano**：第一阶段运行 `24` 层 Qwen3.5 ViT（ $M_{\mathrm{vit}} = 868 \to 217, D_v = 1024, H_v = 16, d_v = 64, I_v = 4096$）。第二阶段运行 `24` 层混合架构预填充（ $P = 464, D_p = 2048, I_p = 6144$），由 $6 \times (\text{3 层门控 DeltaNet} + \text{1 层门控全注意力})$ 组成（ $H_q / H_{kv} = 8 / 2, d = 256$，局部旋转维 $R = 64$），同样在**第 23 层写完第 6 组全注意力 KV 后立即提前退出**（共执行 `23` 次 MLP，输出 `[6, 2, 1, 2, 464, 256]` `prompt_kv`）。第三阶段在 $S = 10$ 步欧拉循环上运行 `24` 层动作流（ $M = 16, D_a = 1024, I_a = 2048, A = 26 \to 14$），按架构天然划分为 $6 \times (\text{3 层 Identity-Mixer SuperKernel} + \text{1 层联合门控注意力 SuperKernel})$。

**统一 `StageQuant` 精度策略**（`xinfer/models/layers/quantization/stage.py`）：

- **BF16**：视觉、预填充与动作全部线性投影采用 BF16 输入与 FP32 Cube 累加，流时间条件投影、AdaRMS 调制表以及末尾欧拉速度读出头全程保持精确 FP32。
- **MXFP8（`1×128`，视觉 + 预填充量化，动作保持 BF16）**：每个 $1 \times 128$ 激活分组 $g$ 通过硬件 `vcmax` 与进位取整（`_mx_common.h`）计算 2 的幂次共享 E8M0 指数，而 $M = 16$ 动作阶段保留在 BF16 SuperKernel（因为 `1×128` 块缩放归约要求单 AIV 持有单行连续 128 列 SwiGLU 输出，而 32-AIC `DUAL_DST_SPLIT_N` 每 AIV 仅持有单行 32 列）：

$$
e_g = \max\left(0, \left\lfloor \log_2 \max_{j \in g} \lvert x_j \rvert \right\rfloor_{\mathrm{ceil\text{-}pow2}} + 119\right), \qquad s_g = 2^{e_g - 127}, \qquad q_j = \mathrm{round}_{\mathrm{RNE,sat448}}\left(\frac{x_j}{s_g}\right)
$$

- **带校准的逐张量静态 HiF8（`quantization="hif8"`，全三阶段量化）**：每个量化线性层持有离线校准好的标量对 $(s_w^\star, s_a^\star)$（`WALL-OSS-0.5` 共量化 `418` 个线性层，`quantize_attention=False`；`WALL-OSS-1.0-Nano` 共量化 `296` 个线性层并开启 `D = 256` HiF8 Cube 注意力，`quantize_attention=True`）。由于 $s_a^\star$ 是全局逐张量标量，任意 AIV 局部亚瓦片均可直接在寄存器内独立完成静态量化，零跨核归约：

$$
\mathbf{Q}_A = \mathrm{round}_{\mathrm{RNA,sat}}^{\mathrm{HiF8}}\left(\mathbf{X} \cdot (s_a^\star)^{-1}\right), \qquad \mathbf{Y} = \left(\mathbf{Q}_A \mathbf{Q}_W^\top\right)_{\mathrm{FP32}} \cdot \left(s_a^\star s_w^\star\right)
$$

### 2.2 第一与第二阶段数学公式：ViT 尾声融合与混合门控 DeltaNet 预填充

在 **WALL-OSS-0.5** BF16 ViT（ $M = 2112$）与 **WALL-OSS-1.0-Nano** BF16 预填充（ $P = 464$）中，`dataflow_prefill_gemm_swiglu` 将 `[M, K] x [2I, K]^T` 矩阵乘通过片上 `L0C -> UB` 直连融合进 FP32 SwiGLU（ViT `HAS_BIAS = 1`，预填充 `HAS_BIAS = 0`），仅写出宽度减半后的 BF16 激活 $\mathbf{H} \in \mathbb{R}^{M \times I}$：

$$
[\mathbf{G}, \mathbf{U}] = \mathbf{X}\mathbf{W}_{\mathrm{gu}}^\top + \mathbf{1}_M \mathbf{b}_{\mathrm{gu}}^\top \quad (\text{于 L0C}), \qquad H_{t,j} = \mathrm{BF16}\left(\frac{G_{t,j}}{1 + \exp(-G_{t,j})} \cdot U_{t,j}\right) \quad (\text{于 UB})
$$

在 **WALL-OSS-1.0-Nano** ViT（ $M = 868$）中，`dataflow_vision_gemm_epilogue` 通过 `L0C -> UB` 融合 `fc1` GEMM + 偏置 + `GELU_tanh` 以及 `o_proj`/`fc2` GEMM + 偏置 + 残差相加，并与 64-AIV `dataflow_vision_res_layernorm` 首尾相接。

在 **WALL-OSS-1.0-Nano** 的 `18` 个**门控 DeltaNet** 预填充层（ $H_k = 16, H_v = 32, d_k = d_v = 128, P = 464$）中，`dataflow_prefill_gdn_prestate`（`prefill_gdn_prestate.asc`）将因果 4 抽头逐通道卷积 `Conv1d`、`SiLU`、逐头无缩放 `L2` 归一化（严格对齐硬件 BF16 中间舍入）、Sigmoid 写入门 $\beta_{t,h}$ 与 Softplus 对数衰减率 $g_{t,h}$ 融合进单次 64-AIV 启动，**彻底消除 `[464, 6144]` GM 中间张量**，随后交由 `ChunkGatedDeltaRule` 在读出时施加 $d_k^{-1/2}$ 查询缩放：

$$
\begin{aligned}
u_{t,c} &= \mathrm{SiLU}\left(\sum_{r=0}^{3} W^{\mathrm{conv}}_{c,r} x^{\mathrm{qkv}}_{t - 3 + r, c}\right), \qquad [\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t] = \mathbf{u}_t, \qquad \hat{\mathbf{q}}_{t,h} = \frac{\mathbf{q}_{t,h}}{\sqrt{\lVert \mathbf{q}_{t,h} \rVert_2^2 + \varepsilon}}, \qquad \hat{\mathbf{k}}_{t,h} = \frac{\mathbf{k}_{t,h}}{\sqrt{\lVert \mathbf{k}_{t,h} \rVert_2^2 + \varepsilon}} \\
\beta_{t,h} &= \frac{1}{1 + \exp(-b_{t,h})}, \qquad g_{t,h} = -\exp(A^{\log}_h) \log\left(1 + \exp(a_{t,h} + b^{\mathrm{dt}}_h)\right) \\
\mathbf{S}_t &= \exp(g_{t,h}) \mathbf{S}_{t-1} + \beta_{t,h}\Bigl(\mathbf{v}_{t,h} - \exp(g_{t,h}) \mathbf{S}_{t-1}\hat{\mathbf{k}}_{t,h}\Bigr)\hat{\mathbf{k}}_{t,h}^\top, \qquad \mathbf{o}_{t,h} = d_k^{-1/2} \mathbf{S}_t \hat{\mathbf{q}}_{t,h}
\end{aligned}
$$

### 2.3 第三阶段数学公式：RTC 指针选路 AdaRMS、多层耦合 MLP 链、分块 KV 与正向欧拉更新

**1. 单核前导准备与 RTC 指针选路 AdaRMS**：
在 `WALL-OSS-1.0-Nano` 每次请求开始时，`dataflow_action_preamble`（`16` 个 AIV，`4.4 µs`，取代基线 `36` 次 `blk=1` 小算子启动）一次性算出交织三维 M-RoPE $(\cos, \sin)$、设备端标量 `pinned_rows` $d_{\mathrm{delay}}$、初始流状态 $\mathbf z_{0,i} = \mathbf x_{\mathrm{pin},i}$（当 $i < d_{\mathrm{delay}}$）否则 $\boldsymbol\epsilon_i$，以及非受控自由度填充速度 $\mathbf v_{\mathrm{pad}} = \mathbf a_{\mathrm{pad}} - \boldsymbol\epsilon$。在每一个 AdaRMS 核与 SuperKernel 内部，负责第 $i \in \lbrace 0, \dots, 15 \rbrace$ 行的 AIV 直接根据 $i < d_{\mathrm{delay}}$ 动态切换预计算 FP32 调制表指针 $[\boldsymbol\gamma_i, \boldsymbol\beta_i, \boldsymbol\alpha_i] = \mathbf m_{\mathrm{pin}}$ 或 $\mathbf m_{t_s}$——无需额外启动独立锁定行算子，**100% 消除了基线 `+2.44 ms` 的 RTC 延迟惩罚**：

$$
\mathrm{AdaRMS}(\mathbf{h}_i; \boldsymbol{\gamma}_i, \boldsymbol{\beta}_i) = \frac{\mathbf{h}_i}{\sqrt{\frac{1}{D_a}\sum_{j=1}^{D_a} h_{i,j}^2 + \varepsilon}} \odot (\mathbf{1} + \boldsymbol{\gamma}_i) + \boldsymbol{\beta}_i
$$

**2. 三层耦合 Identity-Mixer SuperKernel（`identity_mlp_chain` / `hifloat8_identity_mlp_chain`）**：
在 `WALL-OSS-1.0-Nano` 每段连续 3 层 Identity-Mixer 区间 $\ell \in \lbrace 3c, 3c+1, 3c+2 \rbrace$（ $c \in \lbrace 0, \dots, 5 \rbrace$）上，单次 `__mix__(1, 2)` 核启动即可在片上连续执行完 3 层（并在 $c = 0, \ell = 0$ 时直接在 UB 内处理首层 `branch is None` 初始化）：

$$
\begin{aligned}
\mathbf{h} &\leftarrow \mathbf{h} + \mathbf{g} \odot \mathbf{b} \quad (\text{当 } c = 0, \ell = 0 \text{ 且初始 branch 为空时跳过}) \\
\tilde{\mathbf{h}}_1 &= \mathrm{AdaRMS}_{\mathrm{in}}^{(\ell)}(\mathbf{h}), \qquad \mathbf{h} \leftarrow \mathbf{h} + \boldsymbol{\alpha}_{\mathrm{in}}^{(\ell)} \odot \tilde{\mathbf{h}}_1, \qquad \tilde{\mathbf{h}}_2 = \mathrm{AdaRMS}_{\mathrm{post}}^{(\ell)}(\mathbf{h}), \qquad \mathbf{g} \leftarrow \boldsymbol{\alpha}_{\mathrm{post}}^{(\ell)} \\
\mathbf{m} &= \mathrm{SiLU}\left(\tilde{\mathbf{h}}_2 \mathbf{W}_{\mathrm{gate}}^{(\ell)\top}\right) \odot \left(\tilde{\mathbf{h}}_2 \mathbf{W}_{\mathrm{up}}^{(\ell)\top}\right) \quad (\text{经 } \mathrm{L0C}\to\mathrm{UB}), \qquad \mathbf{b} = \mathbf{m}\mathbf{W}_{\mathrm{down}}^{(\ell)\top} \quad (\text{驻留 L2 last-victim})
\end{aligned}
$$

**3. 耦合注意力后投影 + MLP + 归一化 SuperKernel（`post_attn_mlp_norm`、`gated_post_attn_mlp` 及 `hf8_*`）**：
在 `WALL-OSS-0.5` 的全部 `36` 个动作层中，`post_attn_mlp_norm`（及同时融合了 BF16 FIA 输出 $\mathbf O_{\mathrm{attn}}$ 64-AIV 前导静态量化的 `hifloat8_post_attn_mlp_norm`）将 `o_proj`、注意力后残差 RMSNorm、GateUp GEMM、`L0C -> UB` SwiGLU、Down GEMM 与**下一层**输入残差 RMSNorm 融为单次核启动：

$$
\begin{aligned}
\mathbf{H}_{\mathrm{mid}} &= \mathbf{H}_{\mathrm{res}} + \mathbf{O}_{\mathrm{attn}}\mathbf{W}_O^\top, \qquad \mathbf{X}_{\mathrm{mlp}} = \mathrm{RMSNorm}(\mathbf{H}_{\mathrm{mid}}; \mathbf{w}_{\mathrm{post}}) \\
\mathbf{M} &= \mathrm{SiLU}\left(\mathbf{X}_{\mathrm{mlp}}\mathbf{W}_{\mathrm{gate}}^\top\right) \odot \left(\mathbf{X}_{\mathrm{mlp}}\mathbf{W}_{\mathrm{up}}^\top\right), \qquad \mathbf{H}_{\mathrm{out}} = \mathbf{H}_{\mathrm{mid}} + \mathbf{M}\mathbf{W}_{\mathrm{down}}^\top, \qquad \mathbf{X}_{\mathrm{next}} = \mathrm{RMSNorm}(\mathbf{H}_{\mathrm{out}}; \mathbf{w}_{\mathrm{next}})
\end{aligned}
$$

在 `WALL-OSS-1.0-Nano` 的 `6` 个全注意力动作层上，`gated_post_attn_mlp`（及 `hifloat8_gated_post_attn_mlp`）对应融合 `o_proj`、门控残差 AdaRMSNorm（ $\mathbf H_{\mathrm{mid}} = \mathbf H_{\mathrm{res}} + \mathbf G_{\mathrm{in}} \odot [\mathbf O_{\mathrm{attn}}\mathbf W_O^\top]$）、GateUp、`L0C -> UB` SwiGLU 与 Down 投影。

**4. 片上 `L0C -> UB -> L1` 分块 KV 联合注意力与 64-AIV 正向欧拉积分**：
每个分块 KV 单元 $c \in \lbrace 0, \dots, N_c - 1 \rbrace$ 在 AIC 上计算局部注意力分数，通过 `L0C -> UB` 将 FP32 分数直传配对 AIV 执行带掩码在线 Softmax，再通过 **`UB -> L1`**（`asc_copy_ub2l1`）将 BF16/HiF8 概率矩阵 $\mathbf P_c$ 直送回 AIC L1 累加 $\mathbf O_c = \mathbf P_c \mathbf V_c$，最后由 64-AIV 归约核完成在线对数和归约（在 `Nano` 上同时融合输出门 $\sigma(\mathbf G_{\mathrm{attn}})$）：

$$
\mathbf{S}_c = \frac{\mathbf{Q}\mathbf{K}_c^\top}{\sqrt{d}} + \mathcal{M}_c \xrightarrow{\mathrm{L0C}\to\mathrm{UB}} \bigl(m_c, \ell_c, \mathbf{P}_c\bigr) \xrightarrow{\mathrm{UB}\to\mathrm{L1}} \mathbf{O}_c = \mathbf{P}_c \mathbf{V}_c, \qquad \mathbf{O} = \frac{\sum_{c=0}^{N_c - 1} \exp(m_c - m) \mathbf{O}_c}{\sum_{c=0}^{N_c - 1} \exp(m_c - m) \ell_c}
$$

在每步欧拉迭代 $s$ 末尾（时间步长 $\Delta t_s = t_{s+1} - t_s > 0$，沿 $t_0 = 0 \to t_S \in \lbrace 0.999, 1.0 \rbrace$ 正向积分），`dataflow_action_euler_head`（`64` 个 AIV 全程 FP32）对末尾归一化隐状态 $\mathbf H_{\mathrm{final}}$ 做线性读出，按有效自由度掩码 $\mathbf m_{\mathrm{dof}} \in \lbrace 0, 1 \rbrace^{A}$ 与填充速度 $\mathbf v_{\mathrm{pad}} = \mathbf a_{\mathrm{pad}} - \boldsymbol\epsilon$ 线性混合，并以正向加法推进非锁定行：

$$
\begin{aligned}
\mathbf{v}_s &= \left(\mathbf{H}_{\mathrm{final}}\mathbf{W}_{\mathrm{head}}^\top\right) \odot \mathbf{m}_{\mathrm{dof}} + (\mathbf{a}_{\mathrm{pad}} - \boldsymbol{\epsilon}) \odot (\mathbf{1} - \mathbf{m}_{\mathrm{dof}}) \\
\mathbf{x}_{s+1,i} &= \begin{cases}
\mathbf{x}_{\mathrm{pin},i}, & i < d_{\mathrm{delay}} \quad \text{（RTC 锁定行）} \\
\mathbf{x}_{s,i} + \Delta t_s \mathbf{v}_{s,i}, & \text{其他行}
\end{cases}
\end{aligned}
$$

---

## 3. 为什么在已有融合核与 NPUGraph 之上，耦合 SuperKernel 仍能继续提升性能

一种常见误解是：既然模型已被捕获进 `NPUGraph`（消除了 Python 与 ACL 主机下发延迟），且已具备单算子级融合（如 `add_rms_norm`、`hf8_swiglu_static_quant`），继续把多个层融合成 SuperKernel 不会再有明显收益。昇腾 950DT 上的 `msprof` 实测给出了截然相反的结论：即便在稳态 `NPUGraph` 回放中，耦合 SuperKernel 仍将动作专家 MLP+Norm 算子簇的纯设备耗时进一步削减 **`-21.8%` 至 `-32.2%`（Flow 模式节省 `859–1,242 µs`）**，在 **RTC 模式下更是削减 `-51.2%`（节省 `3,254 µs`）**。图 2 拆解了这一提升背后的四重微架构机制。

![SuperKernel 核内双流水时序、主动权重预取与 UB 内存分区](assets/dataflow_superkernel_pipeline.png)

### 3.1 机制一：零 GM 落盘的 L0C->UB 与 UB->L1 片上直连数据流

在传统的 `GEMM -> Vector 尾声` 拆分管线中，FixPipe 必须先把 FP32/BF16 累加结果从 `L0C` 序列化写出至 L2/GM（`asc_copy_l0c2gm`），经历全局流同步屏障后，再由 `64` 个 AIV 通过 `PIPE_MTE2` 从显存读回 `UB`。而在我们的 `__mix__(1, 2)` SuperKernel 及视觉/预填充 `L0C -> UB` 算子中，`asc_copy_l0c2ub` 直接通过核内 FixPipe-UB 交叉开关完成传输：

- **消除的片外显存流量**：`WALL-OSS-0.5` BF16 ViT（ $I_v = 3420$ 对齐填充至 $3456$， $2 I_v = 6912$）省去了 $32 \times 2112 \times 6912 \times 2\text{ B} = \mathbf{891.0\text{ MiB}}$（`934.3 MB`）的 `gate_up` 中间张量——相当于削减 **`1,782.0 MiB`（`1.74 GiB`）** 的 FixPipe 写出与 AIV 读入 GM 往返流量；`WALL-OSS-1.0-Nano` BF16 预填充省去了 $23 \times 464 \times 12288 \times 2\text{ B} = \mathbf{250.1\text{ MiB}}$（`262.3 MB`）中间张量（**`500.25 MiB`** GM 读写往返流量）；动作 SuperKernel 则在每次请求 180–240 次 MLP 求值中彻底消除了 `[16, 4096]` FP32/BF16 `gate_up` 中间张量的落盘。
- **PMU 硬件计数器直接证据**：在 `msprof` 中，`aic_fixpipe_ratio` 从独立 `MatMulV3` / `QuantBatchMatmulV3` 的 `31%–59%` 骤降至 **`1%–5%`**（`dataflow_prefill_gemm_swiglu = 3%–5%`、`dataflow_vision_gemm_epilogue = 3%`），同时 `aiv_mte2_ratio` 降至 **`0%–5%`**（`dataflow_vision_gemm_epilogue` 为 **`0%`**），确证 Vector 流水线 100% 从片上 `UB` 直接消费累加结果。

### 3.2 机制二：跨相位主动 AIC 权重预取与 AIV 向量计算重叠

在 `NPUGraph` 相邻两次核启动之间，硬件流调度器必须等待全芯片排空：在前序 AIV 归一化或量化核全部结束前，`32` 个 AIC 无法发起下一个 GEMM 的 `HBM -> L1` 权重 DMA。而在耦合 SuperKernel（`identity_mlp_chain.asc`、`post_attn_mlp_norm.asc`、`hf8_identity_mlp_chain.asc`、`hf8_post_attn_mlp_norm.asc`）内部，AIC 与 AIV 运行在**各自独立的异步指令流**上，仅在细粒度 `PIPE_S` 事件点汇合：

```text
32 AIC (MTE2/M/FIX): |-- gm2l1_nd2nz(W_gu, kt=0) --|等待evt 4 |gm2l1(x)|Cube(kt=0..K-1)|L0C->UB|-- gm2l1_nd2nz(W_dn, kt=0) --|等待evt 4 |gm2l1(h)|Cube(kt=0..K-1)|L0C->L2|
64 AIV (V/MTE2/3)  : |-- 16-AIV 归一化(+量化)->L2  |触发就绪->| (UB[8192..) 原位常驻!) |等待-->|-- 64-AIV SwiGLU(+量化)->L2  |触发就绪->| (下一层归一化 / 层 l+1)      |
```

在执行 `asc_sync_intra_wait(PIPE_S, SYNC_AIV_TO_AIC)` 等待激活就绪**之前**，全部 `32` 个 AIC 已提前发起 `W_gate_up` 第 0 个 K 分块（`kt = 0`，每 AIC `64 KiB`，全芯片 `2.0 MiB`）的 `asc_copy_gm2l1_nd2nz` 预取，与 `16` 个 AIV 的 `AdaRMSNorm` / `AddRMSNorm` 完全并行；同理，`L0C -> UB` 一完成，`32` 个 AIC 立即预取 `W_down` 的 `kt = 0` 分块（`32–64 KiB`/AIC），与 `64` 个 AIV 的 `SwiGLU`（及 `asc_float2hif8_rna_sat`）完全重叠。每次线性投影均将 **`2.5–3.2 µs` 的 AIV 向量耗时**隐藏在不可避免的 HBM 权重流之后。

### 3.3 机制三：精度匹配双目标分块、UB 常驻分区与 16 KiB 指令缓存控制

为在不破坏片上状态的前提下压榨向量吞吐，BF16 与静态 HiF8 SuperKernel 针对各自的数据排布定制了 `asc_copy_l0c2ub` 双目标投递模式与 `248 KiB` UB 地址空间（图 2B–C）：

1. **BF16 `DUAL_DST_SPLIT_N`（每 AIV `16 × 64` FP32）与静态 HiF8 `DUAL_DST_SPLIT_M`（每 AIV `8 × 128` FP32）**：
   - 在 **BF16**（`identity_mlp_chain.asc`、`post_attn_mlp_norm.asc`）中，`gate_up` 输出列为交织排布 `[gate_0, up_0, gate_1, up_1, ...]`。每个 AIC 的 `L0C` 持有 `[16, 128]` FP32，通过 **`DUAL_DST_SPLIT_N`** 按列均分，向配对的两个 AIV 各投递 `[16, 64]`（`4 KiB` 至 `UB[0..4096)`），由 128 线程 `__simt_vf__` 计算 `g / (1 + expf(-g)) * u` 写入 `UB[4096..5120)`。
   - 在**静态 HiF8**（`_mix_hif8_common.h`）中，`asc_float2hif8_rna_sat` 配合 `asc_storealign_pack_quarter` 要求 **64 元素连续 SIMD 向量**。因此每个 AIC 在 L1 NZ 中将 `[W_gate(64, 512); W_up(64, 512)]` 上下拼接，使 `L0C` 形成 `[16, 128]`（左 64 列 `gate`、右 64 列 `up`），再通过 **`DUAL_DST_SPLIT_M`** 按行均分，向每个配对 AIV 投递 `8` 行 `[8, 128]`（`4 KiB` 至 `UB[0..4096)`），从而以纯 `__simd_vf__` 向量指令一次性完成 SwiGLU 与静态 HiF8 饱和量化（写入 `UB[4096..4608)` 共 `512 B`），**零 SIMT 线程束启动开销**。
2. **与源码逐字节一致的 `UB[0..8192)` 隔离与跨相位常驻设计**：将第二相位 `L0C -> UB`（`UB[0..4096)`）与 SwiGLU 输出（BF16 `UB[4096..5120)` / HiF8 `UB[4096..4608)`）严格限制在 `UB[0..8192)` 内，确保高位地址不被覆写。具体而言，`post_attn_mlp_norm.asc`（`UB[8192..28672)`）将 `next_norm`（`w2_off = 12288`）与 BF16 `h_mid`（`sum_off = 24576`）全程常驻在 `UB[8192..)`，横跨第二相位且 `h_mid` 零 GM/L2 写回；`hf8_post_attn_mlp_norm.asc`（`UB[8192..29696)`）同样将预乘 `inv_nx` 的 `next_norm`（`nw_off = 12288`）跨第二相位常驻 UB，并在第三相位从 L2 热读取 `h_out`（`dataflow_gated_post_attn_mlp` 亦在 `UB[8192..36864)` 高位隔离调制与残差缓冲）。而在 3 层 `identity_mlp_chain.asc`（`UB[0..41216)`）与 `hf8_identity_mlp_chain.asc`（`UB[0..40192)`）中，每层第一相位的 16-AIV AdaRMS 工作区（`pr_off = 0`、`mod_a_off` / `m1_off = 256`）先将归一化结果刷入 L2（`asc_store_l2_cache_mode::NORMAL_LAST_VICTIM`），随后第二相位 `L0C -> UB` 安全复用 `UB[0..5120)` / `UB[0..4608)`，同时循环前一次性预加载的 HiF8 标量缩放槽（供 `_mix_hif8_common.h` 使用）始终稳居最高位 **`UB[41984..42272)`**（`hf8_post_attn_mlp_norm.asc` 为 `41984..42144`，`hf8_gated_post_attn_mlp.asc` 为 `41984..42112`），全程零冲突。
3. **适配 `16 KiB` AIV 指令缓存的 3 层分块粒度**：若将 18 层 Identity-Mixer 强行展开进单个巨型核，代码体积将冲刷 `16 KiB` AIV I-Cache。以 **3 层 SuperKernel** 为粒度配合 `asc_icache_preload(..., 6)` 预取，使纯 SIMD HiF8 SuperKernel 的 I-Cache 未命中率低至 **`0.1%–4.7%`**（`hf8_post_attn_mlp_norm = 0.1%`、`hf8_gated_post_attn_mlp = 3.3%`、`hf8_identity_mlp_chain = 4.7%`）。即便在混用 `__simd_vf__` AdaRMS 与 `__simt_vf__` SwiGLU 的 BF16 SuperKernel 中（I-Cache 未命中率 `18.1%–38.1%`），由于 `aiv_vec_ratio` 仅占 `3%–4%` 而 `aic_mte2_ratio` 达 `64%–70%`，取指延迟亦被 AIC HBM DMA 完全掩盖。

### 3.4 机制四：百纳秒级片上硬件标志同步与真实 msprof 泳道级启动压缩实证

在 SuperKernel 内部，跨核全局完成同步直接走硬件屏障标志（`FLAG_AIV_GATE = 5`、`FLAG_AIV_INTER = 6`、`FLAG_AIC_INTER = 7`，通过 `asc_sync_inter_arrive/wait`），配对组内 AIC<->AIV 握手直接走片上事件寄存器（`SYNC_L0C_TO_UB = 0/+16`、`SYNC_AIV_TO_AIC = 4/+16`、`SYNC_AIC_TO_AIV = 5/+16`）。用 `< 100 ns` 的硅片寄存器握手替代单请求 `670–1,075` 次流任务边界，在全部 6 组模型与精度配置上消除了核间排空气泡（全图设备核启动数削减 `-35.4%` 至 `-46.7%`）。

图 3 与图 4 展示了**基于昇腾 950DT 真机采集的 CANN 9.3.0 `msprof_*.json` 硬件流追踪数据、在 Perfetto UI 中锁定严格一致纳秒级水平时间轴原样截取的真实硬件泳道图**（`Ascend Hardware` 物理流），从“单层 / 多层簇放大”与“同时间尺度完整 Euler 步”两个层级直观呈现了碎片化算子任务向连续 SuperKernel 的坍缩过程：

![单层与多层簇真实 msprof 泳道放大对比：从多个碎片算子任务到一个耦合 SuperKernel](assets/dataflow_msprof_superkernel_zoom.png)

- **图 3 —— 单层与 3 层簇的硬件泳道放大对比（`5 -> 1`、`12 -> 1` 与 `7 -> 1` 个流任务）**：
  - **放大区 A（`WALL-OSS-1.0-Nano · 静态 HiF8`，第 3 层门控 Post-Attn-MLP，严格一致 `17.5 µs` 时间窗口）**：关闭 SuperKernel 时，`Stream 19` 连续下发 **`5` 个独立算子任务**（`hf8_smallm_cube` `o_proj` -> `hf8_gated_residual_modulated_rmsnorm_quant` -> `hf8_smallm_cube` `gate_up` -> `hf8_swiglu_static_quant` -> `hf8_smallm_cube` `down`），耗时 **`16.131 µs`**。开启 `ascend:dataflow` 后，5 个碎片任务收敛为 **`1` 个耦合 `__mix__(1, 2)` 任务条**（`xinfer_aot_hf8_gated_post_attn_mlp_device`，**启动数 `-80.0%`**），耗时压至 **`13.488 µs`（`-16.4%`）**。
  - **放大区 B（`WALL-OSS-1.0-Nano · 静态 HiF8`，紧邻的第 4..6 层 3 层 Identity-Mixer 簇，严格一致 `41.0 µs` 时间窗口）**：关闭 SuperKernel 时，连续 3 层 Identity-Mixer 在泳道上产生 **`12` 个 AIV/AIC 交替切换任务**（`3 × [double_adarms_quant -> smallm_cube(gate_up) -> swiglu_quant -> smallm_cube(down)]`），累计耗时 **`39.147 µs`**（首簇第 0..2 层为 `13` 个任务、`42.362 µs`）。开启 `ascend:dataflow` 后，整段 3 层循环合并为 **`1` 个跨层驻留 SuperKernel 任务条**（`xinfer_aot_hf8_identity_mlp_chain_device`，**启动数 `-91.7%`**），在 **`25.068 µs`** 内一步跑完（**耗时直降 `-36.0%`**，单簇立省 `14.079 µs`；首簇亦压至 `23.804 µs`）。
  - **放大区 C（`WALL-OSS-0.5 · 静态 HiF8`，第 0 层 Post-Attn-MLP-Norm，严格一致 `24.5 µs` 时间窗口）**：将 `Stream 220` 上的 **`7` 个独立算子任务**（`hf8_static_quant` + `3 × hf8_smallm_cube` + `hf8_swiglu_static_quant` + `2 × hf8_rmsnorm_static_add`，共 **`22.756 µs`**）压缩为 `Stream 221` 上的 **`1` 个 SuperKernel 任务条**（`xinfer_aot_hf8_post_attn_mlp_norm_device`，**启动数 `-85.7%`**，耗时 **`14.271 µs`，`-37.3%`**），且全程 **`0` 次 `MEMCPY_ASYNC`**。

![同时间尺度真实 msprof 单步泳道对比：关闭 SK、阶段融合 SK 与全套数据流融合 SK](assets/dataflow_msprof_swimlane_comparison.png)

- **图 4 —— 锁定相同水平时间尺度的单步完整泳道递进缩短对比**：
  - **面板 A（`WALL-OSS-1.0-Nano · BF16`，第 5 步欧拉采样锁定同一 `600.0 µs` Perfetto 时间轴）**：
    1. **关闭 SK（`Baseline`，`Stream 10`）**：24 层共产生 **`113` 个碎片计算任务**，密布填满 **`581.521 µs / 步`**（10 步 Flow 动作共 `1,166` 个计算任务、`5.899 ms`；RTC 模式下单步更拉长至 `821.831 µs`、10 步 `8.326 ms`）。
    2. **阶段融合 SK（`Gate-1`，`Stream 10`）**：将 6 组 3 层 Identity-Mixer 簇融合为 `identity_mlp_chain` 后，单步计算任务几乎减半至 **`57` 个（`-49.6%`）**，在同一 `600 µs` 标尺上任务带明显提前收束至 **`489.408 µs / 步（`-15.8%`**；10 步动作 `605` 个任务、`5.024 ms`）。
    3. **全套融合 SK（`ascend:dataflow`，`Stream 102`）**：进一步叠加 6 层全注意力 `gated_post_attn_mlp` 与单波次 `[20/40]` QKV 融合后，单步计算任务再压至 **`39` 个（`-65.5%`**；10 步动作 `406` 个任务、全图核数由 `2,200 -> 1,172` **`-46.7%`**），单步耗时进一步缩短至 **`471.077 µs / 步（`-19.0%`**；10 步 `4.783 ms`）。
  - **面板 B1 与 B2（两代 VLA 架构在 `静态 HiF8` 下锁定 `550.0 µs` 与 `1,500.0 µs` 时间轴的单步对比）**：
    - **面板 B1 —— `WALL-OSS-1.0-Nano · 静态 HiF8`（`Stream 19`，固定 `550.0 µs` 窗口）**：单步计算核启动数锐减 **`-67.2%`（`137 -> 45`** 个计算核，外加 `16` 个亚微秒 `.clone()` `MEMCPY_ASYNC`；10 步动作 `1,405 -> 466` `-66.8%`，全图 `2,283 -> 1,345` **`-41.1%`**），单步泳道长度由 **`527.701 µs` 缩短至 `432.559 µs`（`-18.0%`）**。
    - **面板 B2 —— `WALL-OSS-0.5 · 静态 HiF8`（`Stream 220` 对比 `Stream 221`，固定 `1,500.0 µs` 窗口）**：在 36 层全注意力动作专家上，`hf8_post_attn_mlp_norm`（每层 `7 -> 1` 次启动）配合单波次 `[28/56]` 分块 KV 选路，将单步计算任务数削减 **`-52.3%`（`415 -> 198`**，**`0` 次 `MEMCPY_ASYNC`**；全图 `2,869 -> 1,784` **`-37.8%`**），单步耗时由 **`1,469.692 µs` 缩短至 `1,205.144 µs`（`-18.0%`）**。

---

## 4. 利用 128 MiB 共享 L2 构建片上数据流交换网络

图 5 展示了 `ascend:dataflow` 如何将昇腾 950DT 的 `128 MiB` 共享 L2 从被流式权重反复冲刷的普通缓存，改造为确定性的片上常驻存储与跨核转置交换网络。

![昇腾 950DT L2 缓存层次与实测读命中率跃升](assets/dataflow_l2_sram_hierarchy.png)

### 4.1 流式欧拉去噪权重与可复用状态之间的容量不对称性

表 2 精确对比了两类 VLA 架构在动作阶段中，流式线性权重与可复用 KV 缓存及核间工作区的二进制字节体积（`1 MiB = 1,048,576 B`）。

| 张量类别 | `WALL-OSS-0.5`（ $P = 768, M = 16, S = 5$） | `WALL-OSS-1.0-Nano`（ $P = 464, M = 16, S = 10$） | L2 缓存策略与物理依据 |
|---|---|---|---|
| **单步流式动作权重** | **`756.00 MiB`/步 BF16**（`3.69 GiB`/请求）<br>**`378.00 MiB`/步 HiF8**（`1.85 GiB`/请求） | **`372.00 MiB`/步 BF16**（`3.63 GiB`/请求）<br>**`186.00 MiB`/步 HiF8**（`1.82 GiB`/请求） | **`NORMAL_FIRST_VICTIM`**：每步体积均达 `128 MiB` L2 的 `1.45×–5.91×`，步内零复用。 |
| **可复用 `prompt_kv` 缓存** | **`27.00 MiB` BF16**（`[36, 2, 1, 2, 768, 128]`） | **`5.44 MiB` BF16**（`[6, 2, 1, 2, 464, 256]`）<br>**`2.81 MiB` HiF8**（`[6, 2, 1, 2, 480, 256]` `uint8`） | **`NORMAL_LAST_VICTIM`**：仅占 L2 的 `2.2%–21.1%`，跨 `5` 或 `10` 步欧拉迭代高频重读。 |
| **分块 KV 与 GDN 中间态** | `o_part` + `ml_part`（`< 1.1 MiB`） | `o_part`（`768 KiB`）+ `ml_part`（`6 KiB`）；GDN `q, k, v, beta, g` | **`NORMAL_LAST_VICTIM`**：前序核写出后立即由 64-AIV 归约核或递推核消费。 |
| **跨核环形转置工作区** | `proj_ws`（`32 KiB`）、`mid_ws`（`16–32 KiB`）、`hid_ws`（`32–64 KiB`） | `h_io, br_io, gate_io`（各 `32 KiB`）、`normed_ws`（`16–32 KiB`）、`hidden_ws`（`32–64 KiB`） | **`NORMAL_LAST_VICTIM`**：持久复用的 `Carver` 切片（`_runtime.py`），合计 `< 256 KiB`（`< 0.2%` L2）。 |
| **L2 锁定工作集总容量** | **`< 28.5 MiB`（仅占 `128 MiB` L2 的 `22.3%`）** | **`< 6.5 MiB`（仅占 `128 MiB` L2 的 `5.1%`）** | 一旦流式权重被隔离驱逐，常驻集可轻松锁在 L2 内达成 `> 99.7%` 命中率！ |

### 4.2 双层缓存驱逐分级与跨核列分片到行分片片上转置交换

在默认的无分级缓存策略下，每步欧拉迭代流经 L2 的 `186–756 MiB` 权重会按 LRU 逐出持有 `prompt_kv`、`o_part`/`ml_part` 与 GDN 状态张量的缓存行。`ascend:dataflow` 在 `src/dataflow/*.asc`、`src/hif8/*.asc` 与 `src/mxfp8/*.asc` 的每一条 DMA 指令上实施严格的双层驱逐提示分级：

1. **流式权重与一次性输入标记 `asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM`**：所有 `asc_copy_gm2l1_nd2nz` 权重加载（`W_qkv, W_o, W_gu, W_dn`）与一次性标量读取均被标记为优先驱逐对象，使权重流仅在少量牺牲路（victim ways）内自循环，绝不挤占常驻状态。
2. **`prompt_kv` 与跨核列-行转置工作区标记 `asc_load_l2_cache_mode::NORMAL_LAST_VICTIM` 与 `asc_store_l2_cache_mode::NORMAL_LAST_VICTIM`**：为什么 `identity_mlp_chain` 与 `post_attn_mlp_norm` 必须让 `br_io`、`o_ws`、`normed_ws` 与 `hidden_ws` 经过 L2，而不是全部留在各自私有 UB 内？根本原因在于 **Cube 核与 Vector 核沿正交维度切分矩阵**：
   - 在 `down_proj` 与 `o_proj` 中，**`32` 个 AIC** 将输出列 $N = 1024$ 切分为 **`32` 个 `[16, 32]` 的列分片**（每个 AIC 仅产出列 `bid * 32 .. bid * 32 + 31`）。
   - 而紧随其后的 `RMSNorm` 或 `AdaRMSNorm` 计算均方根 $\frac{1}{1024}\sum_{j=1}^{1024} x_{i,j}^2$ 时，单个 AIV（`aiv_id = 0..15`）必须同时拥有**单个 token 行的全部 `1024` 列 `[1, 1024]`**！
   - 反过来，当 `16` 个 AIV 产出 `16` 行归一化激活（或 `64` 个 AIV 产出 `64` 个 `hidden_ws` `[16, 2048]` 亚瓦片）后，**全部 `32` 个 AIC** 又必须将完整的 `[16, 1024]` 或 `[16, 2048]` 激活矩阵广播加载进各自的私有 `L1` 用于下一次 GEMM。
   - 写出时用 `asc_store_l2_cache_mode::NORMAL_LAST_VICTIM`、读入时用 `asc_load_l2_cache_mode::NORMAL_LAST_VICTIM` 将这些 `16–64 KiB` 的 `RuntimeState.scratch` 环形缓冲区锁定在 L2 中，相当于把 `128 MiB` 片上 L2 变成了一座**零 HBM 流量的片上跨核列-行转置与全核广播交换机**，实测读写命中率达 `99.94%–100.00%`！

### 4.3 msprof 硬件 L2 缓存命中/未命中计数器实证

表 3 列出了通过 `msprof --aic-metrics=L2Cache` 在 `WALL-OSS-1.0-Nano · BF16` 上采集的硬件 L2 缓存计数器实测对比（`prof_base_l2` vs `gate1_df1_l2`）。

| 算子 / 统计范围 | 基线 L2 读命中率（`命中 / 未命中`） | `ascend:dataflow` L2 读命中率（`命中 / 未命中`） | `ascend:dataflow` L2 写命中率 | 验证的硬件机制 |
|---|---|---|---|---|
| **预填充 GDN 预状态**（`dconv4` `60.5%` + `silu_norm` **`16.82%`** + `beta` `92.5%`） | **`51.23%`**（`8.673M / 7.880M` 未命中） | **`99.92%`**（`15.458M / 0.0124M` 未命中） | **`100.00%`**（`0` 未命中） | **读未命中削减 `-99.84%`**：消除 `[464, 6144]` GM 卷积落盘并锁定 GDN 输入。 |
| **动作分块 KV 归约**（`attn_reduce_d256`，`64` AIV） | **`31.00%`**（`2.118M / 4.715M` 未命中） | **`99.96%`**（`24.993M / 0.0094M` 未命中） | **`100.00%`**（`0` 未命中） | **读未命中削减 `-99.80%`**：`FIRST_VICTIM` 权重不再逐出 `o_part` / `ml_part`。 |
| **预填充 GDN 输出归一化**（`gdn_gated_rmsnorm`，**算子二进制未改！**） | **`75.16%`**（`4.085M / 1.350M` 未命中） | **`99.97%`**（`7.165M / 0.0024M` 未命中） | **`100.00%`**（`0` 未命中） | **读未命中削减 `-99.82%`**：直接证明上游权重 `FIRST_VICTIM` 治愈了下游 L2 驻留！ |
| **预填充 GDN 递推核**（`ChunkGatedDeltaRule`） | **`78.66%`**（`24.410M / 6.623M` 未命中） | **`99.76%`**（`34.890M / 0.0850M` 未命中） | **`100.00%`**（`0` 未命中） | **读未命中削减 `-98.72%`**：`q, k, v, beta, g` 经 `LAST_VICTIM` 全程热驻留 L2。 |
| **动作调制 AdaRMS**（`adarms_gated`，`64` AIV） | `95.32%–95.74%`（`0.705M` 未命中） | **`99.94%`**（`11.092M / 0.0065M` 未命中） | **`100.00%`**（`0` 未命中） | **读未命中削减 `-99.08%`**：`h_io`、`br_io`、`gate_io` 跨 10 步常驻 L2。 |
| **动作 64-AIV 欧拉读出头**（`dataflow_action_euler_head`） | — | **`99.81%`**（`4.889M / 0.0094M` 未命中） | `93.99%`（`0.0017M` 未命中） | 64 个 AIV 直接从 L2 热读取 `h_final` 与 FP32 `W_head`。 |
| **视觉 LayerNorm**（`LayerNormV4` $\to$ `vision_layernorm_cast`） | `56.60%`（`4.509M / 3.458M` 未命中） | **`72.85%`**（`6.067M / 2.260M` 未命中） | **`100.00%`**（`0` 未命中） | 单遍 FP32 统计量融合 + L2 提示削减 **`-34.6%` 读未命中**。 |
| **视觉与预填充 `L0C -> UB` GEMM**（`vision_gemm` / `prefill_swiglu`） | `90.71%`（`MatMulV3`） | **`97.53%` / `94.38%`** | **`100.00%`**（`0` 未命中） | 消除 `[868, 4096]` 与 `[464, 12288]` GM 尾声落盘往返。 |
| **单次稳态请求全图总计**（`2,205 -> 1,417` Gate-1） | `88.58%` 读 / `96.60%` 写（`6.25M` 写） | **`90.85%` 读**（多请求 `87.27%`） | `96.32%` 写（**`4.22M` 写，`-32.5%`**） | **单请求总 L2 写请求减少 `-32.5%`**（多请求全追踪 L2 写未命中减少 `-27.3%`）。 |

请特别注意第 3 行（`gdn_gated_rmsnorm`）：**该算子本身的代码与二进制完全未做任何改动**，仅因上游权重加载全部打上了 `NORMAL_FIRST_VICTIM` 标签不再污染 L2，其 L2 读未命中次数便从 `1.350M` 暴降至 **`0.0024M`（`-99.82%`）**，读命中率从 `75.16%` 跃升至 **`99.97%`**！

---

## 5. 算子管线与动态 AIC / AIV 核数及耦合模式重配置

昇腾 950DT 拥有 `32` 个 AIC 与 `64` 个 AIV，但在整条 VLA 前向链路上固定单一核数或单一耦合模式会导致严重的波次空转。图 6 与表 4 展示了 `ascend:dataflow` 为何在跨阶段管线中不断动态切换**任务耦合模式**（`AI_CORE`、`MIX_AIC __mix__(1, 2)`、`AI_VECTOR`）与**活跃物理核数**，甚至在同一个运行中的 SuperKernel 核内动态执行 `16 <-> 64` AIV 扩缩容。

![动态 AIC/AIV 核数与耦合模式重配置及波次量化悬崖](assets/dataflow_core_reconfiguration_waves.png)

### 5.1 跨阶段与 SuperKernel 核内的动态核数及模式切换表

| 阶段 | 算子名称（`msprof` 符号） | 耦合模式 | 活跃核网格（`AIC / AIV`） | 硬件设计依据与重配置目的 |
|---|---|---|---|---|
| **视觉** | `QuantBatchMatmulV3` / `aclnnMm`（`o_proj`、`down_proj`、FP8 ViT） | `AI_CORE` | **`30..32 / 0`** | 纯 Cube 模式在大 $M$ GEMM 上打满 `aic_mac_ratio = 73%–85%`，不占用任何 AIV。 |
| **视觉** | `dataflow_vision_gemm_epilogue`（`Nano` ViT / `0.5` Merger） | `MIX_AIC` | **`32 / 64`** | 单波次 `128×128` 二维螺旋 Cube 分块经 `L0C -> UB` 直馈 `64` 个 AIV（`64×128`）融合偏置 + `GELU_tanh` / 残差（`aiv_mte2 = 0%`）。 |
| **视觉** | `dataflow_vision_res_layernorm` / `mx_*` / `hf8_*` | `AI_VECTOR` | **`0 / 64`** | 多行向量组批（`_mx_pick_batch` 每 AIV 最多 `8` 行）打满全部 `64` 个 AIV（`aiv_vec = 62%–85%`），释放 Cube 核。 |
| **预填充** | `dataflow_prefill_gemm_swiglu`（BF16 MLP 及 `0.5` BF16 ViT） | `MIX_AIC` | **`32 / 64`** | `32` 个 AIC（`aic_mac = 85%–86%`、`fixpipe = 3%–5%`）片上直驱 `64` 个 AIV 计算 SwiGLU，省去 `250.1–891.0 MiB` 中间张量（`500 MiB–1.74 GiB` GM 往返流量）。 |
| **预填充** | `dataflow_prefill_gdn_prestate`（`Nano` 18 层 GDN） | `AI_VECTOR` | **`0 / 64`** | 按 `(32 行切片) × (4 头通道组)` 二维铺满全部 `64` 个 AIV（`aiv_vec = 82%`，L2 读命中 `99.92%`）。 |
| **预填充** | `prefill_qkv_norm_split` / `rope_d64` / `attn_gate` | `AI_VECTOR` | **`0 / 64`**、**`0 / 58`** | 按每核 8 个 token 精确切分（ $P = 464$ 时 $58 = 464 / 8$），彻底消除尾部空转向量核。 |
| **动作** | `dataflow_action_preamble`（每请求 `1` 次） | `AI_VECTOR` | **`0 / 16`** | 每个动作 token（ $M = 16$）精确分配 1 个 AIV，`4.4 µs` 完成 M-RoPE、`pinned_rows`、 $\mathbf z_0$ 与 $\mathbf v_{\mathrm{pad}}$（取代 `36` 个 `blk=1` 算子）。 |
| **动作** | `identity_mlp_chain` / `hf8_identity_mlp_chain`（每次 `3` 层） | `MIX_AIC` | **`32 / 64`**（核内 `16 <-> 64` AIV） | **核内动态 AIV 重配置**：相位 A 由 `16` 个 AIV 执行单行 `[1, 1024]` AdaRMS（与 `32`-AIC `W_gu` 预取重叠） $\to$ 相位 B 扩展至**全部 `64` 个 AIV** 执行 `L0C -> UB` SwiGLU+量化 $\to$ 片上循环 3 层。 |
| **动作** | `post_attn_mlp_norm` / `gated_post_attn_mlp` / `hf8_*` | `MIX_AIC` | **`32 / 64`**（核内 `16 <-> 64` AIV） | `64`-AIV 前导量化（HiF8） $\to$ `32`-AIC `o_proj` $\to$ `16`-AIV 归一化（+`W_gu` 预取） $\to$ `64`-AIV `L0C -> UB` SwiGLU $\to$ `32`-AIC `down` $\to$ `16`-AIV 下一层归一化。 |
| **动作** | `action_qkv_norm_rope_kvcache` / `action_qkv_rope_kvcache` | `MIX_AIC` | **`20 / 40`** | **精确 1 头/AIC 单波次配平**：`Nano` 为 `8Q + 2K + 2V + 8Gate = 20` 块（ $5120 / 256$）；`0.5` 为 `16Q + 2K + 2V = 20` 块（ $2560 / 128$），取代 `32/0` GEMM + 2–3 波次 `88..180/0` Vector（提速 `-31.1%` 至 `-45.1%`）。 |
| **动作** | `action_attn_scan64_d256`（`Nano`）与 `KEY_TILE=128`（`0.5`） | `MIX_AIC` | **`32 / 64`**、**`28 / 56`** | **波次感知的分块 KV 选路**：严控 Mix 网格 $\le 32$（`Nano` `4 × 8 = 32`；`0.5` `4 × 7 = 28`），规避 `52/104` 双波次尾溢出（立省 **`-1.415 ms`**！）。 |
| **动作** | `dataflow_action_attn_reduce_d256`（`Nano` BF16 / MXFP8） | `AI_VECTOR` | **`0 / 64`** | 三维亚行切分：`8 头 × 2 行半区（8 行）× 4 列切片（64 列）= 64` 个 AIV（基线仅用 `0 / 16` AIV；L2 读命中 `99.96%`）。 |
| **动作** | `dataflow_action_euler_head`（每请求 `5` 或 `10` 步） | `AI_VECTOR` | **`0 / 64`** | 二维亚行切分：`16 行 × 4 自由度切片（7 DoF/AIV）= 64` 个 AIV 纯 FP32 归约（取代 `2/4` Mix + `16/0` AIV；`127.8 -> 40.2 µs`，**`3.18×`**）。 |

### 5.2 定量机理：32-AIC 波次量化悬崖、精确单头配平与 64-AIV 亚行切分

支配上述核数重配置的三条定量硬件法则如下：

1. **`32`-AIC 单波次量化悬崖（在 `WALL-OSS-0.5` 上消除 `+1.415 ms` 双波次溢出惩罚）**：
   在昇腾 950DT 上，网格数为 $G$ 的 `__mix__(1, 2)` 算子需要占用 $\lceil G / 32 \rceil$ 个物理波次。记总 KV 序列长度为 $L = P + M$，KV 分块长度为 $T_K$（`KEY_TILE`），单 AIC 块打包的查询头数为 $Q_{\mathrm{blk}}$（`Q_PER_BLK`），则启动块数 $G = (H_q / Q_{\mathrm{blk}}) \cdot \lceil L / T_K \rceil$：
   - 在 **`WALL-OSS-1.0-Nano`**（ $H_q = 8, H_{kv} = 2, d = 256, P = 464, M = 16 \implies L = 480$）上，`action_attn_mix.asc` 取 $T_K = 64, Q_{\mathrm{blk}} = 2$（`4` 组头对），得到 $G = 4 \times \lceil 480 / 64 \rceil = 4 \times 8 = \mathbf{32}$ 个 Mix 块（`32 AIC / 64 AIV`）——**恰好 100% 满载塞进 1 个硬件波次**（60 次调用累计仅 `398.0 µs`）。
   - 而在 **`WALL-OSS-0.5`**（ $H_q = 16, H_{kv} = 2, d = 128, P = 768, M = 16 \implies L = 784$）上，若套用 $T_K = 64, Q_{\mathrm{blk}} = 4$，则启动网格膨胀为 $G = (16 / 4) \times \lceil 784 / 64 \rceil = 4 \times 13 = \mathbf{52}$ 个 Mix 块（`52 AIC / 104 AIV`）。由于 $52 > 32$，硬件被迫串行拆分为**第 1 波（`32 AIC / 64 AIV`）+ 第 2 波（`20 AIC / 40 AIV`，导致 `12` 个 AIC 与 `24` 个 AIV 陪跑空转）**，`180` 次调用总耗时飙升至 **`3,302.0 µs`**（动作阶段 P50 `7.11 ms`）。通过 `action_mlp.py` 将 $d = 128$ 保持在 `ascend:kernels` 的 `KEY_TILE = 128, Q_PER_BLK = 4` 分块 KV 扫描核（`xinfer/ops/backends/ascend/src/attn/attention_kvcache.py` 中的 `attention_kvcache_scan_h16_kv2_d128`，每个 KV 头切为 2 个 `4 头 × 16 行 = 64` 查询行瓦片）后，启动网格精确收敛为 $G = (16 / 4) \times \lceil 784 / 128 \rceil = 4 \times 7 = \mathbf{28}$ 个 Mix 块（`28 AIC / 56 AIV` $\le 32$），**单波次仅需 `1,897.3 µs`**，在全部三种 `WALL-OSS-0.5` 精度上稳定夺回 **`-1,404.7 µs` 注意力耗时 / `-1.415 ms` 总设备耗时（`-42.5%`）**！

2. **精确单头配平的 `20 / 40` 单波次 QKV+RoPE+KVCache 重配置（`-31.1%` 至 `-45.1%`）**：
   基线 `Nano` 动作 QKV 先用 `32`-AIC `MatMulV3`（`~401 µs`）将 `[16, 5120]` 落盘 GM，再启动 `180` 块 Vector 核（`180 / 64 = 2.81` 波 = **3 个 AIV 波次**，`491.0 µs`）执行 QK-Norm、局部 RoPE、门控拆分与 KV 缓存追加（合计 `892.0 µs`）。重配置为 **`20 AIC / 40 AIV`** `__mix__(1, 2)` 网格后，**每个 AIC 精确负责 1 个宽度为 `256` 的头（或门控分片）**：块 `0..7` 负责 8 个 Q 头（`L0C -> UB` Q-RMSNorm + 局部 RoPE），块 `8..9` 负责 2 个 K 头（`L0C -> UB` K-RMSNorm + 局部 RoPE + 直写 `k_cache`），块 `10..11` 负责 2 个 V 头（`L0C -> UB` 转 BF16 + 直写 `v_cache`），块 `12..19` 负责 8 个注意力门控分片——**单波次 `489.6 µs` 一步到位（`-45.1%`）**，`aic_mte2_ratio` 高达 `79%`。同一 `20 / 40` 几何在 `WALL-OSS-0.5`（`16Q + 2K + 2V`，头宽 `128`）上亦将耗时从 `1,570 µs`（`32/0` + `88/0` 双波次）压至 **`1,081.3 µs`（`-31.1%`）**。

3. **SuperKernel 核内 `16 <-> 64` AIV 动态切换与 `64`-AIV 亚行切分（`3.18×`）**：
   在 $M = 16$ 上若机械地按行并行，最多只能用上 `16 / 64 = 25%` 的 AIV。在必须做整行方差归约的 `RMSNorm` / `AdaRMSNorm` 相位（ $D_a = 1024$ 仅 16 个 64-float 向量块），用 `16` 个 AIV 零跨核归约在 `< 3 µs` 内即可算完并被 `32`-AIC 权重预取完全掩盖；一进入逐元素 `SwiGLU + 量化` 相位，SuperKernel 立即在核内唤醒**全部 `64` 个 AIV**（`100%` 向量核利用率）。而对独立 Vector 瓶颈算子（`adarms_norm`、`attn_reduce_d256`、`action_euler_head`），我们同时沿**行与列/自由度亚分片**二维展开（`dataflow_action_euler_head` 采用 `16 行 × 4 自由度切片 = 64` 个 AIV），将 10 步 FP32 读出与欧拉更新从 `127.8 µs`（`2/4` Cube + `16/0` Vector）锐减至 **`40.2 µs`（`3.18×` 加速）**。

### 5.3 多通道并发服务下耦合 MIX_AIC 调度的吞吐-尾延迟权衡

在多机器人闭环生产服务压测（`benchmarks/performance.py`）中，XInfer 引擎通过多条异步流/通道（lane）跨请求并发交叠执行视觉、预填充与动作阶段。纯 `AI_CORE`（`32/0`）算子与纯 `AI_VECTOR`（`0/64`）算子允许两条并发通道同时分别占用 Cube 核与 Vector 核并行发射；而耦合 `MIX_AIC`（`32/64`）算子为了打通 `L0C -> UB` 直连通路，必须成对同时锁定 `1 AIC + 2 AIV`。

这一硬件调度对偶性精确解释了第 7.1 节的机群服务曲线：
- **全部 6 组配置的单请求时延与同并发档位服务端尾延迟全面下降**：同负载下服务端 P95 在 `Nano MXFP8`（`@17` 台：`119.1 -> 84.1 ms`，**`-29.4%`**，峰值吞吐升至 **`98.4 req/s`，`+3.8%`**）、`Nano HiF8`（`@19` 台：`108.0 -> 84.1 ms`，**`-22.1%`**）、`0.5 BF16`（`@6` 台：`166.2 -> 135.3 ms`，**`-18.6%`**）及 `0.5 HiF8`（`@10` 台：`111.2 -> 99.5 ms`，**`-10.6%`**）上均显著降低。
- **`Nano BF16` 与 `Nano HiF8` 在 `14–20` 台极限饱和区的权衡**：将视觉/预填充 BF16 GEMM（`Nano BF16`）以及动作阶段原本分离的 `hf8_smallm_cube`（`32/0`）+ Vector（`0/64`）核（`Nano HiF8`）合并为 `MIX_AIC`（`32/64`）后，在极限并发满载点略微减少了跨通道（lane）Cube/Vector 异构双发重叠空间，使 `1.5×` 容量拐点从 `14 -> 13` 台（`Nano BF16`）与 `20 -> 19` 台（`Nano HiF8`）微调 1 台，换取拐点处服务端 P95 尾延迟大幅下降 `-22%` 至 `-35%`（`88.7` vs `137.7 ms`、`84.1` vs `129.3 ms`）。尤其值得注意的是，`Nano MXFP8` 在视觉与预填充保持 `AI_CORE` `QuantBatchMatmulV3`（`32/0`）+ `AI_VECTOR` `mx_*`（`0/64`），同时在动作阶段运行 `MIX_AIC` SuperKernel——从而**同时**实现了更低尾延迟（`-21.6%` P50、`-29.4%` P95）与更高机群峰值吞吐（`98.4 req/s`）。

---

## 6. 零分叉跨后端分层软件架构

整套 `ascend:dataflow` 实现干净地嵌入 XInfer 共享主干，零模型层分叉、零后端泄漏：

- **零模型与引擎主干分叉**：`0` 个 `_forward_dataflow` 模型分支、`0` 个环境变量开关、`0` 个特殊模型参数。`WALL-OSS-0.5`（`xinfer/models/wall_oss_0_5/optimized.py`、`xinfer/models/wallx/optimized.py`）与 `WALL-OSS-1.0-Nano`（`xinfer/models/wall_oss_1_0_nano/optimized.py`）在 CPU、CUDA 与昇腾 NPU 上调用完全一致的算子接口。
- **基于优先级的算子注册表（`ascend:dataflow`，`priority = 15`）**：`xinfer/ops/backends/ascend/dataflow/__init__.py` 以高于 `ascend:kernels` / `ascend:torch_npu`（`priority = 10`）的优先级注册了 `25` 个新 AscendC 设备核（`src/dataflow/` 下 `10` 个 `.asc` 文件导出 `22` 个核——其中 `xinfer/ops/backends/ascend/src/dataflow/sources.cmake` 对 `5` 个耦合 Mix/GEMM 编译单元 `action_attn_mix.asc`、`identity_mlp_chain.asc`、`post_attn_mlp_norm.asc`、`prefill_gemm_swiglu.asc` 与 `vision_gemm_gelu.asc` 显式开启 `-ffp-contract=off` 以保证非收缩 FP32 乘加舍入一致性——外加 `src/hif8/` 新增 `3` 个耦合 HiF8 SuperKernel，使 `src/hif8/` 由 `21` 核扩展至 `24` 核）。每个算子均可继续通过 `--op-backends` 或 `--reference-ops` 单独指定覆盖，并在输入形状超出约束时无缝回退（例如 `WALL-OSS-0.5` ViT 的 `o_proj`/`down_proj` 将 `gemm_add_rms_norm` 干净委托给 `aclnnMm` + `buffered_add_rmsnorm`，`patch_embed` 在 $K = 1176, K \bmod 64 \neq 0$ 时自动走通用路径）。
- **8 个一等宏算子规格（`OpSpec`）**：`xinfer/ops/__init__.py` 定义了 `action_step_preamble`、`add_layer_norm_cast`、`identity_mlp_chain`、`post_attn_mlp_norm`、`gated_post_attn_mlp`、`hifloat8_identity_mlp_chain`、`hifloat8_post_attn_mlp_norm` 与 `hifloat8_gated_post_attn_mlp`，全部配套纯 PyTorch 参考实现（`xinfer/ops/reference/`）、CUDA 组合委托（`xinfer/ops/backends/cuda/`）、`FUSED_OPS` 严格回退门禁（`XINFER_OPS_STRICT=1`）以及 `xinfer/observability/op_cost.py` 中的精确 FLOPs/字节代价公式。
- **统一 `StageQuant`、共享 `_runtime.py` 与 AST 分层门禁**：`StageQuant`（`xinfer/models/layers/quantization/stage.py`）统一了所有模型的 `bf16`、`mxfp8`、`nvfp4`、`hif8` 阶段分发；`xinfer/ops/backends/_runtime.py` 在 CUDA 与昇腾间共享加固版 `derived()` 派生权重缓存与 `Carver` 静态工作区切分；`xinfer/observability/load_profile.py` 为 `SpanRecorder` 补齐原生 `torch.npu.Event` 阶段计时；`tests/unit/test_layering.py` 通过静态 AST 检查强制禁止 `xinfer/models/**` 导入 `xinfer.ops.backends`、`torch.cuda`、`torch.npu` 或 `torch_npu`。

### 6.1 可复现命令行：默认服务启动、A/B 算子后端切换与硬件剖析

`ascend:dataflow`（`priority = 15`）在昇腾 950DT 上无需任何额外开关即默认生效；如需做细粒度单算子 A/B 对比，可通过 `--op-backends` 随时将指定算子钉回 `ascend:kernels`（BF16/MXFP8 `priority = 10`）或 `ascend:torch_npu`（HiF8 宏算子 `priority = 10`）：

```bash
# 1. 默认启用 ascend:dataflow 启动在线服务与单请求 / 单卡独占机群基准测试（开启 DVPP）
source examples/ascend/wall_oss_1_0_nano_hif8.env
xinfer-serve --model wall-oss-1.0-nano --checkpoint /path/to/nano-hif8 --device npu:0 \
  --model-options "$ASCEND_MODEL_OPTIONS" --warmup requests_216.msgpack \
  --resolved-config artifacts/resolved-dataflow.json --port 33985

python benchmarks/request_latency.py --model wall-oss-1.0-nano --checkpoint /path/to/nano-hif8 \
  --device npu:0 --model-options "$ASCEND_MODEL_OPTIONS" \
  --requests-file requests_216.msgpack --runs 216 --out artifacts/nano-hif8-dataflow.json

python benchmarks/performance.py --name "WALL-OSS-1.0-Nano · Static HiF8 · Ascend 950DT" \
  --model wall-oss-1.0-nano --checkpoint /path/to/nano-hif8 --device npu:0 \
  --model-options "$ASCEND_MODEL_OPTIONS" --latency-requests flow.msgpack \
  --warmup flow.msgpack rtc.msgpack --robots 17 18 19 20 --out artifacts/perf-nano-hif8

# 2. 使用 --op-backends 做逐算子 A/B 消融切换（切回 priority=10 基线实现）
#    （BF16/MXFP8 算子钉至 ascend:kernels；HiF8 耦合 SuperKernel 钉至 ascend:torch_npu）
source examples/ascend/wall_oss_1_0_nano.env
python benchmarks/request_latency.py --model wall-oss-1.0-nano --checkpoint /path/to/nano-bf16 \
  --device npu:0 --model-options "$ASCEND_MODEL_OPTIONS" --requests-file requests_216.msgpack \
  --op-backends identity_mlp_chain=ascend:kernels,gated_post_attn_mlp=ascend:kernels,qkv_norm_rope_kvcache=ascend:kernels,gemm_epilogue=ascend:kernels,gemm_glu_epilogue=ascend:kernels \
  --runs 216 --out artifacts/nano-bf16-ab-kernels.json

python benchmarks/request_latency.py --model wall-oss-1.0-nano --checkpoint /path/to/nano-hif8 \
  --device npu:0 --model-options '{"quantization":"hif8","quantize_attention":true,"image_preprocess_device":"gpu"}' \
  --requests-file requests_216.msgpack \
  --op-backends hifloat8_identity_mlp_chain=ascend:torch_npu,hifloat8_gated_post_attn_mlp=ascend:torch_npu \
  --runs 216 --out artifacts/nano-hif8-ab-unfused.json

# 3. 闭环多机器人阶段时延剖析（torch.npu.Event）与 CANN msprof PMU / L2Cache 硬件采集
xinfer-profile load --model wall-oss-1.0-nano --checkpoint /path/to/nano-hif8 --device npu:0 \
  --model-options '{"quantization":"hif8","image_preprocess_device":"gpu"}' \
  --requests requests_216.msgpack --robots 19 --out artifacts/nano-hif8-load

msprof --output=artifacts/msprof-pmu --aic-mode=task-based --aic-metrics=PipeUtilization \
  --application="python benchmarks/request_latency.py --model wall-oss-1.0-nano --checkpoint /path/to/nano-bf16 --device npu:0 --model-options '{\"image_preprocess_device\":\"gpu\"}' --requests-file flow.msgpack --warmup-runs 3 --runs 1 --out artifacts/pmu-run.json"

msprof --output=artifacts/msprof-l2 --aic-mode=task-based --aic-metrics=L2Cache \
  --application="python benchmarks/request_latency.py --model wall-oss-1.0-nano --checkpoint /path/to/nano-bf16 --device npu:0 --model-options '{\"image_preprocess_device\":\"gpu\"}' --requests-file flow.msgpack --warmup-runs 3 --runs 1 --out artifacts/l2-run.json"
```

---

## 7. 端到端基准评测、msprof 硬件剖析与多维消融实验

图 7 汇总了 CANN 9.3.0 真机核验的全部 6 组 `模型 × 精度` 端到端基准、12 个算子簇的 `msprof` 微秒级耗时消融、`Eager vs NPUGraph` 与 `Flow vs RTC` 递进机制隔离消融，以及单卡独占多机器人闭环机群压测结果。

![六行基准评测、十二算子簇消融瀑布与递进机制消融](assets/dataflow_ablation_and_benchmarks.png)

### 7.1 六行同口径端到端时延、单卡独占机群服务与数值一致性矩阵

表 5 列出数据流前基线（`4505890` / `8c23cb8`）与 `ascend:dataflow`（`9873cfc`）在**昇腾 950DT**（CANN 9.3.0，DVPP 设备侧图像预处理，单卡独占空闲 NPU、完整主机 CPU、零并行竞争作业）上的严格同口径对比。单请求空载延迟同时明确列出两种标准测试集口径：**`50` 次 Flow 口径**（`benchmarks/performance.py` 内置单请求步骤；`0.5` 为 `flow + rtc`）与 **`216` 次 Flow+RTC 混合口径**（`benchmarks/request_latency.py` 跑满 Nano 全部 216 条录制轨迹请求）。

| # | 模型 · 精度 | 版本 | 分阶段 P50 `V + P + A = 合计` | 空载 E2E P50 DVPP（`50` 次 / `216` 次） | `msprof` 单轮设备耗时 | `msprof` 核数（`AIC / AIV / MIX`） | 单卡独占容量与服务端 `P50 / P95` | 峰值 `req/s` | 端到端余弦与确定性 |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| **1** | **WALL-OSS-0.5 · BF16** | 基线（`8c23cb8`） | `13.25 + 17.27 + 7.57 = 38.10 ms` | `44.75 ms`（独立测 `45.16 ms`） | `38.481 ms` | `2,575`（`827 / 1316 / 432`） | `6`（`154.3 / 166.2 ms`） | `33.1`（`33.4`） | — |
| | | **`ascend:dataflow`** | **`12.77 + 16.39 + 6.02 = 35.18 ms`**（`-7.7%`，A **`-20.5%`**） | **`41.98 ms`**（较 `44.75` `-6.2%`；较 `45.16` `-7.0%`） | **`36.634 ms`**（`-4.8%`） | **`1,634`**（`253 / 740 / 641`，**`-36.5%`**） | `6`（**`126.3 / 135.3 ms`**，**`-18.2% / -18.6%`**） | **`33.2`**（`33.6`） | `cos=0.999847`，`diff=0.0` |
| **2** | **WALL-OSS-0.5 · MXFP8 (1×128 V+P)** | 基线（`8c23cb8`） | `8.88 + 9.71 + 7.58 = 26.17 ms` | `33.12 ms`（独立测 `32.42 ms`） | `26.859 ms` | `2,488`（`827 / 1229 / 432`） | `9`（`92.0 / 131.3 ms`） | `49.7`（`50.0`） | — |
| | | **`ascend:dataflow`** | **`8.93 + 9.71 + 6.02 = 24.67 ms`**（`-5.7%`，A **`-20.6%`**） | **`32.32 ms`**（`-2.4%`，引擎侧 **`-4.8%`**） | **`25.080 ms`**（`-6.6%`） | **`1,607`**（`287 / 713 / 607`，**`-35.4%`**） | `9`（`95.9 /` **`126.7 ms`**，**`-3.5%` P95**） | `49.5`（`50.1`） | `cos=0.999964`，`diff=0.0` |
| **3** | **WALL-OSS-0.5 · 静态 HiF8 (V+P+A)** | 基线（`4505890`） | `7.88 + 8.67 + 6.78 = 23.33 ms`（`rtc`：`23.47 ms`） | `29.46 ms`（`base2` 为 `30.46 ms`） | `24.021 ms` | `2,869`（`1007 / 1610 / 252`） | `10`（`84.9 / 111.2 ms`） | `57.7`（`58.6`） | `quantize_attention=False` |
| | | **`ascend:dataflow`** | **`7.72 + 8.74 + 5.78 = 22.24 ms`**（`-4.7%`，A **`-14.7%`**；`rtc` **`22.19 ms`**） | **`28.19 ms`**（`-4.3%` / **`-7.5%`**） | **`22.729 ms`**（`-5.4%`） | **`1,784`**（`467 / 890 / 427`，**`-37.8%`**） | `10`（**`84.4 / 99.5 ms`**，**`-10.6%` P95**；`@9` `-20.4%` P50） | `55.3`（`56.1`） | `cos=0.998087`（`flow`），`diff=0.0` |
| **4** | **WALL-OSS-1.0-Nano · BF16** | 基线（`8c23cb8`） | `4.47 + 6.74 + 5.48 = 16.69 ms`（`rtc`：`19.30 ms`） | `21.14 ms` / `23.65 ms` | `17.992 ms` | `2,200`（`551 / 1289 / 358 + 2`） | `14`（`84.6 / 137.7 ms`；`@13`：`68.8 / 92.5 ms`） | `79.5`（`79.8`） | — |
| | | **`ascend:dataflow`** | **`4.29 + 6.44 + 4.70 = 15.44 ms`**（`-7.5%`；`rtc` **`15.26 ms`，`-20.9%`**，A **`-39.7%`**） | **`20.00 ms`（`-5.4%`）/ `19.70 ms`（`-16.7%`）** | **`16.185 ms`**（`-10.0%`） | **`1,172`**（`65 / 691 / 414 + 2`，**`-46.7%`**） | `13`（**`68.3 / 88.7 ms`**，较 `@13` 基线 `-4.1%` P95） | `73.7`（`73.8`） | `cos=0.999973`（`iso_A 0.999999`），`diff=0.0` |
| **5** | **WALL-OSS-1.0-Nano · MXFP8 (1×128 V+P)** | 基线（`8c23cb8`） | `3.67 + 4.99 + 5.50 = 14.16 ms` | `18.38 ms` / `21.03 ms` | `14.764 ms` | `2,104`（`551 / 1193 / 358 + 2`） | `17`（`78.7 / 119.1 ms`） | `94.8`（`95.7`） | — |
| | | **`ascend:dataflow`** | **`3.63 + 4.72 + 4.70 = 13.05 ms`**（`-7.8%`，A **`-14.5%`**） | **`17.57 ms`（`-4.4%`）/ `17.40 ms`（`-17.2%`）** | **`13.916 ms`**（`-5.7%`） | **`1,258`**（`189 / 777 / 290 + 2`，**`-40.2%`**） | **`17`（`61.7 / 84.1 ms`，`-21.6%` P50，`-29.4%` P95！）** | **`98.4`（`+3.8%`）** | `cos=0.999954`，`diff=0.0` |
| **6** | **WALL-OSS-1.0-Nano · 静态 HiF8 (+Cube Attn)** | 基线（`8c23cb8`） | `3.33 + 4.98 + 5.14 = 13.44 ms` | `18.03 ms` / `17.96 ms` | `14.601 ms` | `2,283`（`810 / 1354 / 117 + 2`） | `20`（`65.5 / 129.3 ms`；`@19`：`82.4 / 108.0 ms`） | `111.4`（`111.9`） | `quantize_attention=True` |
| | | **`ascend:dataflow`** | **`3.33 + 5.01 + 4.27 = 12.61 ms`**（`-6.2%`，A **`-16.9%`**） | **`17.12 ms`（`-5.0%`）/ `16.96 ms`（`-5.5%`）** | **`13.571 ms`**（`-7.1%`） | **`1,345`**（`269 / 846 / 228 + 2`，**`-41.1%`**） | `19`（**`61.9 / 84.1 ms`**，较 `@19` **`-24.9%` P50，`-22.1%` P95**） | `110.1`（`110.3`） | `cos=0.999935`（`3L 0.999996`），`diff=0.0` |

### 7.2 十二个算子簇的 msprof 稳态设备耗时消融瀑布表

表 6 基于 `msprof` `op_summary_*.csv` 单次稳态 `NPUGraph` 回放追踪，逐项拆解了全部 `12` 个融合算子簇的启动次数削减与纯设备耗时收益。

| # | 模型 · 模式 | 融合算子簇 | 基线算子组合（`启动数`，`累计 µs`） | `ascend:dataflow` 算子（`启动数`，`累计 µs`） | 启动数 $\Delta$ | 设备耗时 $\Delta$ |
|---:|---|---|---|---:|---:|---:|
| **1** | **Nano · BF16 (RTC)** | 动作 MLP + O-Proj + Pinned AdaRMS（`24L × 10`） | `gateup` + `down`（`3,141.9`）+ `adarms_dbl_pin`（`170`，`2,003.5`）+ `gated_pin`（`150`，`1,213.2`）= **`860`，`6,358.6 µs`** | 指针选路 `identity_mlp_chain`（`60`）+ `gated_post_attn_mlp`（`60`）+ `adarms_gated`（`70`）= **`190`，`~3,105 µs`** | **`-670`（`-77.9%`）** | **`-3,254 µs`（`-51.2%`）** |
| **2** | **0.5 · HiF8** | 动作 HiF8 Post-Attn + MLP + Norm（`36L × 5`） | `hf8_smallm`（`540`，`2,085.7`）+ `swiglu_q`（`180`，`420.3`）+ `rmsnorm_add`（`355`，`913.8`）+ `quant`（`180`，`434.0`）= **`1,255`，`3,853.8 µs`** | `hf8_post_attn_mlp_norm`（`180`，`2,611.9`）= **`180`，`2,611.9 µs`** | **`-1,075`（`-85.7%`）** | **`-1,241.9 µs`（`-32.2%`）** |
| **3** | **0.5 · BF16** | 动作 BF16 Post-Attn + MLP + Norm（`36L × 5`） | `gateup_glu`（`180`，`1,338.0`）+ `down`（`360`，`1,639.5`）+ `rmsnorm_m16`（`360`，`1,093.5`）= **`900`，`4,071.0 µs`** | `dataflow_post_attn_mlp_norm`（`180`，`2,847.5`）= **`180`，`2,847.5 µs`** | **`-720`（`-80.0%`）** | **`-1,223.5 µs`（`-30.1%`）** |
| **4** | **Nano · HiF8** | 动作 HiF8 MLP + O-Proj + 量化 + 归一化（`24L × 10`） | `hf8_smallm`（`540`，`2,053.7`）+ `swiglu_q`（`240`，`499.4`）+ `dbl_adarms_q`（`170`，`543.7`）+ `gated_q`（`70`，`210.1`）= **`1,020`，`3,306.9 µs`** | `hf8_identity_mlp_chain`（`60`，`1,467.6`）+ `hf8_gated_post_attn_mlp`（`60`，`773.4`）= **`120`，`2,241.0 µs`** | **`-900`（`-88.2%`）** | **`-1,065.9 µs`（`-32.2%`）** |
| **5** | **Nano · BF16 (Flow)** | 动作 MLP + O-Proj + AdaRMS（`24L × 10`） | `gateup`（`240`，`1,776.2`）+ `down`（`300`，`1,365.7`）+ `adarms_dbl`（`170`，`452.6`）+ `gated`（`150`，`349.5`）= **`860`，`3,944.0 µs`** | `identity_mlp_chain`（`60`，`1,943.8`）+ `gated_post_attn_mlp`（`60`，`933.6`）+ `adarms_gated`（`70`，`207.5`）= **`190`，`3,084.9 µs`** | **`-670`（`-77.9%`）** | **`-859.1 µs`（`-21.8%`）** |
| **6** | **0.5 · BF16** | ViT `L0C -> UB` 偏置 + SwiGLU（`32L`， $M = 2112$） | `Addmm`（`32`，`3,182.2`）+ `main_kernel` SwiGLU（`32`，`1,015.7`）= **`64`，`4,197.9 µs`** | `dataflow_prefill_gemm_swiglu`（`HAS_BIAS=1`，`[32/64]`，`32`，`3,705.4`）= **`32`，`3,705.4 µs`** | **`-32`（`-50.0%`）** | **`-492.5 µs`（`-11.7%`，`-891 MiB / -1.74 GiB GM`）** |
| **7** | **0.5 · BF16/MXFP8** | 动作单波次 QKV + 偏置 + RoPE + KV（`36L × 5`） | `MatMulV3`（`180`，`~760`）+ `qkv_cache_bias_rope_m16`（`[88/0]`，`180`，`810.4`）= **`360`，`~1,570 µs`** | `dataflow_action_qkv_rope_kvcache`（`[20/40]`，`180`，`1,081.3`）= **`180`，`1,081.3 µs`** | **`-180`（`-50.0%`）** | **`-489.0 µs`（`-31.1%`）** |
| **8** | **Nano · BF16** | ViT `L0C -> UB` GEMM+GELU/Res + 64-AIV ResLN（`24L`） | `MatMulV3` + `GeluV2`（`189.1`）+ `bias_res`（`274.3`）+ `LayerNormV4`（`348.7`）+ `Add` = **`~305`，`~3,820 µs`** | `vision_gemm_epilogue`（`104`，`2,874.7`）+ `res_ln`（`47`，`441.1`）+ `ln_cast`（`2`，`15.5`）= **`153`，`3,331.3 µs`** | **`-152`（`-49.8%`）** | **`-489.0 µs`（`-12.8%`）** |
| **9** | **Nano · BF16/MXFP8** | 动作单波次 QKV + QK-Norm + RoPE + Gate + KV | `MatMulV3`（`60`，`~401`）+ `qkv_2b_norm_gate_cache`（`[180/0]`，`60`，`491.0`）= **`120`，`892.0 µs`** | `dataflow_action_qkv_norm_rope_kvcache`（`[20/40]`，`60`，`489.6`）= **`60`，`489.6 µs`** | **`-60`（`-50.0%`）** | **`-402.4 µs`（`-45.1%`）** |
| **10** | **Nano · BF16** | 预填充 `L0C -> UB` SwiGLU（`23L`， $P = 464$） | `MatMulV3`（`23`，`~1,720`）+ `glu_split_c6144`（`23`，`404.2`）= **`46`，`~2,124 µs`** | `dataflow_prefill_gemm_swiglu`（`[32/64]`，`23`，`1,760.2`）= **`23`，`1,760.2 µs`** | **`-23`（`-50.0%`）** | **`-364.0 µs`（`-17.1%`，`-250 MiB / -500 MiB GM`）** |
| **11** | **Nano · BF16/MXFP8** | 预填充 64-AIV GDN 预状态（`18L`， $P = 464$） | `dconv4`（`222.9`）+ `silu_qkv_norm`（`178.6`）+ `beta_decay`（`98.1`）= **`54`，`499.6 µs`** | `dataflow_prefill_gdn_prestate`（`[0/64]`，`18`，`408.6`）= **`18`，`408.6 µs`** | **`-36`（`-66.7%`）** | **`-91.0 µs`（`-18.2%`）** |
| **12** | **Nano · 全模式** | 64-AIV FP32 流速度欧拉读出头（`10` 步） | `fp32head_cube`（`[2/4]`，`10`，`89.8`）+ `prep`（`[16/0]`，`10`，`38.0`）= **`20`，`127.8 µs`** | `dataflow_action_euler_head`（`[0/64]`，`10`，`40.2`）= **`10`，`40.2 µs`** | **`-10`（`-50.0%`）** | **`-87.6 µs`（`-68.5%`，`3.18×`）** |

### 7.3 递进机制隔离消融：Eager vs NPUGraph、Flow vs RTC 与波次溢出

表 7 隔离展示了在 Eager 即时执行、`NPUGraph` 图回放、实时分块（`RTC`）对比纯 `Flow`，以及单波次对比双波次分块 KV 选路四个正交维度上各单项机制的独立贡献。

| 消融维度 | 递进阶段 / 配置 | 核数 / 请求 | 视觉 P50 | 预填充 P50 | 动作 P50（`Flow` / `RTC`） | 三阶段合计（`Flow` / `RTC`） | 隔离验证的核心机制 |
|---|---|---:|---:|---:|---:|---:|---|
| **Eager 主机+设备**（`Nano BF16`） | 基线（`cudagraphs=False`） | `2,200` | `39.02 ms` | `22.89 ms` | `69.98` / `72.58 ms` | `131.90` / `134.50 ms` | Python/ACL 主机下发与流同步墙 |
| **Eager 主机+设备**（`Nano BF16`） | **Gate-1 SuperKernel** | `1,417` | `29.96 ms` | `19.59 ms` | **`32.56` / `33.08 ms`（`-53.5%` / `-54.4%`）** | **`82.11` / `82.63 ms`（`-37.7%` / `-38.6%`）** | 减少 `783` 次启动，省去 `~49.8 ms` Eager 调度开销 |
| **`NPUGraph` 递进消融**（`Nano BF16`） | 基线（`stage_df0`） | `2,200` | `4.52 ms` | `6.79 ms` | `5.55` / `7.99 ms` | `16.85` / `19.30 ms` | `+2.44 ms` RTC `adarms_*_pinned` 惩罚（仅 `16/64` AIV） |
| **`NPUGraph` 递进消融**（`Nano BF16`） | **Gate-1**（`+identity_mlp_chain`、`+V/P L0C->UB`、`+64-AIV`） | `1,417` | `4.09 ms` | `6.35 ms` | **`4.80` / `4.82 ms`（`-13.5%` / `-39.7%`）** | **`15.23` / `15.26 ms`（`-9.6%` / `-20.9%`）** | **100% 消除 RTC 惩罚**（差距仅 `0.03 ms`）+ 纯设备再省 `-0.75 ms` |
| **`NPUGraph` 递进消融**（`Nano BF16`） | **最终版**（`+gated_post_attn_mlp`、`+vision_res_ln`） | **`1,172`** | `4.29 ms` | `6.44 ms` | **`4.70` / `4.72 ms`（Flow `-15.3%`）** | **`15.44` / `15.26 ms`**（`msprof 16.185 ms`） | 再减 `245` 次启动；动作阶段进一步下探 `-0.10 ms` |
| **波次量化边界**（`0.5 HiF8`， $L = 784$） | **双波次溢出**（`KEY_TILE=64, Q_PER_BLK=4`，`blk = 52/104`） | `1,784` | `7.66 ms` | `8.68 ms` | `7.11 ms`（`attn = 3,302.0 µs`） | `23.45 ms`（`msprof 24.144 ms`） | `52 > 32` AIC 触发 `32 + 20` 双波次尾部空转 |
| **波次量化边界**（`0.5 HiF8`， $L = 784$） | **单波次收敛**（`KEY_TILE=128, Q_PER_BLK=4`，`blk = 28/56`） | `1,784` | `7.72 ms` | `8.74 ms` | **`5.78 ms`（`attn = 1,897.3 µs`）** | **`22.24 ms`（`msprof 22.729 ms`）** | 收敛进单波次后直接夺回 **`-1.415 ms` 设备耗时**！ |

### 7.4 核心算子 PMU 流水线利用率与 AIV 指令缓存特征

表 8 给出了代表性 Cube 核、Vector 核与耦合 `MIX_AIC` SuperKernel 的单次调用耗时、PMU 各流水线繁忙占比及 AIV 指令缓存未命中率（`msprof` `op_summary_*.csv`）。

| 算子名称（`msprof` 符号） | 模式与网格 | 单次耗时 `µs` | `aic_mac` | `aic_mte2` | `aic_fixpipe` | `aiv_vec` | `aiv_mte2` | `aiv_mte3` | `aiv_icache_miss` | 硬件受限特征与微架构实证 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `QuantBatchMatmulV3`（`0.5 HiF8` ViT/预填充） | `AIC 30..32/0` | `36.81` | **`85%`** | `75%` | `59%` | — | — | — | — | 接近 FP8 Cube 算力峰值；`fixpipe` 负载高达 `59%`。 |
| `dataflow_prefill_gemm_swiglu`（`0.5` / `Nano`） | `MIX 32/64` | `115.8 / 76.5` | **`86% / 85%`** | **`96% / 95%`** | **`5% / 3%`** | `26% / 13%` | `4% / 0%` | `4% / 2%` | `2.2% / 5.2%` | 保持 `86%` MAC 满载的同时，`L0C -> UB` 将 FixPipe 压至 `3%–5%`！ |
| `dataflow_vision_gemm_epilogue`（`Nano BF16`） | `MIX 32/64` | `27.64` | **`61%`** | **`86%`** | **`3%`** | `30%` | **`0%`** | `4%` | `4.0%` | `aiv_mte2 = 0%` 确证尾声激活 100% 由片上 `L0C -> UB` 供给。 |
| `dataflow_prefill_gdn_prestate`（`Nano`） | `AIV 0/64` | `22.70` | — | — | — | **`82%`** | `10%` | `6%` | `7.6%` | 纯 64-AIV SIMD 算力饱和（向量流水线繁忙率达 `82%`）。 |
| `dataflow_identity_mlp_chain`（`Nano BF16`，3 层） | `MIX 32/64` | `32.40`（`10.80/层`） | `11%` | **`70%`** | `3%` | `4%` | `3%` | `4%` | `18.1%` | $M = 16$ HBM 权重带宽受限（`aic_mte2 = 70%`）；SIMT 取指被完全掩盖。 |
| `hf8_identity_mlp_chain`（`Nano HiF8`，3 层） | `MIX 32/64` | `24.46`（**`8.15/层`**） | `8%` | **`57%`** | `3%` | `4%` | `5%` | `4%` | **`4.7%`** | 1 字节 HiF8 权重再省 **`-24.5%`** 耗时，纯 SIMD 将 I-Cache 未命中压至 `4.7%`。 |
| `hf8_gated_post_attn_mlp`（`Nano HiF8`，1 层） | `MIX 32/64` | `12.89` | `8%` | **`49%`** | `4%` | `3%` | `4%` | `3%` | **`3.3%`** | 较 BF16（`15.56 µs`）再快 **`-17.2%`**，I-Cache 未命中 `3.3%` vs `38.1%`。 |
| `hf8_post_attn_mlp_norm`（`0.5 HiF8`，1 层） | `MIX 32/64` | `14.51` | `7%` | **`50%`** | `3%` | `2%` | `8%` | `4%` | **`0.1%`** | 6 个算子融进 `14.51 µs`（I-Cache 未命中仅 **`0.1%`**！），基线需 `21.41 µs`。 |
| `action_qkv_norm_rope_kvcache`（`Nano BF16`） | `MIX 20/40` | `8.16` | `23%` | **`79%`** | `1%` | `7%` | `2%` | `3%` | `11.6%` | 单波次 `20/40` Mix 打满 `79%` HBM MTE2，FixPipe 仅 `1%`。 |

### 7.5 测量协议、运行时不变量与消融边界说明

- **硬件环境与性能剖析统计口径**：全部数据均采集自 `Ascend950DT_9582`（CANN 9.3.0、PyTorch 2.10.0、`torch_npu` 2.10.0.post4、DVPP `"image_preprocess_device":"gpu"`）上的 20 份原始 `msprof` `op_summary_*.csv` / `task_time_*.csv` / `msprof_*.json` 追踪文件及 76 份单卡独占 `benchmarks/performance.py`、`benchmarks/request_latency.py`、精度门禁对齐与图回放确定性 JSON 结果。在 `WALL-OSS-1.0-Nano` 上，`msprof` `op_summary` 除计算核外还记录了 `+2` 个图边界系统任务（即 `1,170 + 2 = 1,172`、`1,256 + 2 = 1,258`、`1,343 + 2 = 1,345`）。
- **全 6 行验证通过的运行时不变量**：
  - 预热后新增图捕获次数 `captures_after_warmup = 0`
  - `XINFER_OPS_STRICT=1` 严格模式下慢速回退 `slow_fallbacks = []`
  - 稳态推理期 `TransData = 0`（全部 `FRACTAL_NZ` 权重转换在模型加载期一次性完成）
  - 稳态推理期 `hf8_scale_to_qparam* = 0`
  - 图重复回放与图对比 Eager 最大绝对误差 `graph_repeat_max_abs_diff = 0.0`、`graph_vs_eager_max_abs_diff = 0.0`（逐位一致）
- **消融范围与精度口径说明**：表 5 第 3 行（`WALL-OSS-0.5 · 静态 HiF8`）的端到端余弦相似度（`flow.msgpack` 为 `0.998087`，`rtc.msgpack` 为 `0.99644`）对比的是 `ascend:dataflow` 单次舍入 FP32 `L0C -> UB` `hf8_post_attn_mlp_norm` SuperKernel 与 `ascend:torch_npu` 组合参考路径（在 40 条 LIBERO 开环轨迹评测中，静态 HiF8 相对 BF16 的余弦相似度达 `0.99983`，详见[昇腾 950DT HiF8 技术研究报告](ascend950dt_hif8_report.zh-CN.md#62-40-条-libero-轨迹开环动作精度)）。表 3 与表 7 的子机制消融均基于真实生产 AOT 构建产物（`基线 -> Gate-1 -> 最终版`、`单波次` vs `双波次`、`Eager` vs `NPUGraph`、`Flow` vs `RTC`），无需单独重编关闭单个编译指令的调试版 `.asc` 二进制。编译、服务配置与性能剖析命令详见[昇腾 950DT 指南](ascend950dt.zh-CN.md)、[算子指南](kernels.zh-CN.md#昇腾)、[HiF8 指南](hif8.zh-CN.md)与[性能剖析指南](profiling.zh-CN.md)。
