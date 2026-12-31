# 昇腾 950DT 上面向视觉-语言-动作模型的带校准逐张量静态 HiF8 技术研究报告

[English](ascend950dt_hif8_report.md) | 简体中文

## 1. 研究动机与背景

与传统大语言模型文本生成相比，实时视觉-语言-动作（VLA）推理具有显著不同的计算与访存特征。**WALL-OSS-0.5**（Qwen2.5-VL 3B 主干 + 32 层 ViT + 1024 宽流匹配动作专家，5 步欧拉采样）和 **WALL-OSS-1.0-Nano**（Qwen3.5 混合 18 层门控 DeltaNet + 6 层全注意力 + 24 层 ViT + 1024 宽 AdaRMS 动作专家，10 步欧拉采样）的单次控制请求需要在 `15–50 ms` 内串联执行三个异构阶段：

1. **视觉编码器（`M ≈ 2,000–3,000`）**：计算与向量混合密集的 ViT 块，包含融合 QKV/RoPE 与 SwiGLU/GELU-Tanh MLP。
2. **VLM 预填充（`P ≈ 500–800`）**：中等批宽的提示词前向，写出每层 KV 缓存（并在 `WALL-OSS-1.0-Nano` 上执行 18 层门控 DeltaNet 递推扫描）。
3. **动作专家（`M = 16`，5–10 次欧拉迭代）**：极小 `M`、高度受限于显存带宽与核启动开销的去噪循环，动态分块量化的向量税极易抵消甚至反超 Cube 矩阵乘收益。

在华为昇腾 950DT（`ascend950dt9582`，`arch35`，CANN 9.3.0）上，微缩放 `MXFP8 (1×128)` 必须结合 AscendC SIMD 核优化与加载期 `FRACTAL_NZ` 权重预格式化才能兑现 Cube 加速（未优化的 TileLang/ND 基线因 `30.42 ms` 向量量化开销导致 `WALL-OSS-0.5` 设备耗时退化至 `48.89 ms`；经基线优化后锐减 `-45.1%` 至 `26.86 ms`、`50.0 req/s`，较 BF16 快 `-30.2%`）。然而，即便将 `MXFP8 (1×128)` 优化至与 HiF8 完全持平的 `QuantBatchMatmulV3` Cube 耗时（同为 `10.01 ms`），动态微缩放仍存在两类结构性短板：
- **动态向量量化税**：每层激活在线执行 1×128 `vcmax` / E8M0 块缩放计算与缩放缓冲打包，即便手写 SIMD 核在 `WALL-OSS-0.5` 上仍需 `10.03 ms` 向量（`AIV`）耗时，高于全三阶段静态 HiF8 的 `8.21 ms`（`-18.2%`）。
- **动作阶段无法收益**：`M = 16` 下动态微缩放开销过高，导致两款模型的 `MXFP8` 预设均只能将动作专家保留在 BF16（`Mix` 耗时 `4.17 ms` / `3.55 ms`，对比 HiF8 的 `2.83 ms` / `1.89 ms`）。

昇腾 950DT 硬件原生支持 **HiFloat8（`HiF8`）** 变精度 8 位浮点格式，专为无分块缩放缓冲的逐张量量化设计。本报告系统阐述 XInfer 的**带校准的逐张量静态 HiF8（Calibrated Per-Tensor Static HiF8，`quantization="hif8"`）** 端到端实现——涵盖数值表示、离线校准算法、架构感知的注意力边界、21 个融合算子及 CANN 9.3.0 实证评测，且对 CUDA/NV、平台公共层与 RPU 保持零侵入。

## 2. HiFloat8 变精度数值格式

与固定指数位宽的 FP8（`E4M3` 上限 `448`、`E5M2` 仅 2-bit 尾数）不同，**HiFloat8** 采用哈夫曼前缀动态分配指数与尾数位宽（`1` 位符号 + 可变指数 + 渐进递减尾数，四舍五入远离零，`0x80` 为 NaN 哨兵，参考实现见 `xinfer/ops/reference/hifloat8.py`）：

| 幅值区间（`\|v\|`） | 有效尾数位宽 | 数值表示作用 |
|---|---|---|
| `[0.0625, 16]`（`2^-4` 至 `2^4`） | **3 bits**（`0.5` ULP 最大相对误差 ≈ `3.1%`） | 高密度核心区，覆盖 >99% 归一化后的权重与激活主体 |
| `[1/256, 0.0625)` 与 `(16, 256]` | **2 bits** | 渐进余量区，无硬截断地吸收温和通道离群值 |
| `(256, 32768]` 与低至 `2^-22` 的次正规区 | **1 bit / 0 bit** | 宽动态尾部，避免偶发汇聚 token 触发灾难性饱和 |

两项硬件特性使 HiFloat8 高度契合昇腾 950DT VLA 推理：
1. **逐张量标量缩放**：每个权重张量与激活张量仅需一个 FP32 标量 `scale`，彻底消除 E8M0 块缩放访存、`SWIZZLE_32_4_4` 缩放重排以及推理期在线 `amax` 归约。
2. **原生 Arch35 向量与 Cube 执行**：`asc_float2hif8_rna_sat` 指令可在融合向量尾声中将 FP32 寄存器直接打包为 `hifloat8_t`；`aclnnQuantMatmulWeightNz`（加载期预转 `FRACTAL_NZ` 权重）与自研 Arch35 `hifloat8_t` Cube 核则让大矩阵与极小 `M = 16` 动作投影均直接运行在 Cube 单元上。

## 3. 带校准的逐张量静态 HiF8 方法论

通用昇腾大模型量化工具链请参考 CANN 官方仓库 [msModelSlim](https://gitcode.com/Ascend/msit/tree/master/msmodelslim) 与 [cann/ops-nn](https://gitcode.com/cann/ops-nn)。XInfer 内置的轻量化 VLA 导出脚本（`tools/quantize_hif8.py`）直接委托 CANN `torch_npu.npu_quantize` 执行硬件编码，复用 XInfer 原生模型权重映射，将全部离线优化收敛为单一默认、零额外参数、零推理开销的统一校准流程：

### 3.1 一维 MSE 权重缩放与运行时融合投影联合共享缩放校准

记 $Q_{\mathrm{HiF8}}(\mathbf{Z}; s)$ 为标量缩放 $s > 0$ 下的逐张量 HiFloat8 编码（在 NPU 上委托 `torch_npu.npu_quantize(..., torch_npu.hifloat8)` 执行，在 CPU 上回退至逐位对齐的 LUT 编码器），并记 $\widehat{\mathbf{Z}}(s) = D_{\mathrm{HiF8}}\!\bigl(Q_{\mathrm{HiF8}}(\mathbf{Z}; s),\, s\bigr)$ 为其反量化后的 FP32 重构张量。朴素 $\lVert\mathbf{W}\rVert_{\max} / 16$ 缩放会因单个极端权重把整块主体压出 `[0.0625, 16]` 的 3-bit 尾数核心区。对任意独立线性层权重 $\mathbf{W} \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$ ，`quantize_weight(w, mode="mse")` 在 31 个候选缩放点上执行一维网格搜索，允许极少数长尾元素（归一化峰值不超过 $16 / 0.40 = 40$ ）无损落入 HiFloat8 的 2-bit `(16, 256]` 变精度余量带而不发生饱和截断：

$$
\mathcal{G}_w(\mathbf{W}) = \left\{\alpha \cdot \frac{\lVert\mathbf{W}\rVert_{\max}}{16} \;\colon\; \alpha \in \mathrm{linspace}(0.40,\, 1.00,\, 31)\right\}, \qquad s_w^\star = \arg\min_{s_w \in \mathcal{G}_w(\mathbf{W})} \bigl\lVert\mathbf{W} - \widehat{\mathbf{W}}(s_w)\bigr\rVert_F^2
$$

该一维 MSE 寻优使 Vision、Prefill 与 Action 全部三个阶段的实际部署权重 SQNR 达到 `31.53–31.55 dB`（全面超越 `1×128` MXFP8 的 `31.51 dB`）。

**为何必须对运行时融合投影做联合共享缩放校准**：在 `WALL-OSS-1.0-Nano` 中，共有 72 个检查点权重分片——6 层全注意力 Prefill 与 6 层全注意力 Action 的 `(q_proj, k_proj, v_proj)`，以及 18 层门控 DeltaNet 的 `(in_proj_qkv, in_proj_z)`——在磁盘 safetensors 中按独立键分开存储，但在实际推理中会融合为 24 次单算子 HiF8 GEMM，而每次 HiF8 GEMM 仅接受单一标量 `weight_scale` 与单一标量 `act_scale`。若离线阶段对各分片 $k$ 独立校准各自的 $s_{w,k}$ ，加载期在 Loader 中取 $s_{\max} = \max_k s_{w,k}$ 反量化后再二次量化，不仅无法沿用各分片原本优化的独立缩放，还会引入可避免的二次舍入误差（使这 72 个融合分片的实际部署权重 SQNR 从 `31.55 dB` 跌至 `29.92 dB`，最差分片跌至 `26.41 dB`）。

**融合组联合求解与 Loader `uint8` 零二次量化直拼重排**：`tools/quantize_hif8.py` 直接从优化态权重映射解析所有运行时融合兄弟组 $(\mathbf{W}_1, \dots, \mathbf{W}_m)$ （`_collect_fused_groups`）。给定该组共享的输入激活样本库 $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{in}}}$ 与流式全局峰值 $a_{\max} = \max_{1 \le k \le m} a_{\max, k}$ ，`solve_fused_group` 将原始 FP32 权重沿输出维拼接并一次性联合求解统一共享的 $(s_w^\star, s_a^\star)$ ：

$$
\mathbf{W}_{\mathrm{cat}} = \begin{bmatrix} \mathbf{W}_1 \\ \vdots \\ \mathbf{W}_m \end{bmatrix}, \qquad s_w^\star = \arg\min_{s_w \in \mathcal{G}_w(\mathbf{W}_{\mathrm{cat}})} \bigl\lVert\mathbf{W}_{\mathrm{cat}} - \widehat{\mathbf{W}}_{\mathrm{cat}}(s_w)\bigr\rVert_F^2
$$

$$
s_a^\star = \arg\min_{s_a \in \mathcal{G}_a(\mathbf{X}, a_{\max})} L_{\mathrm{rel}}\!\Bigl(\mathbf{X}\mathbf{W}_{\mathrm{cat}}^\top,\; \widehat{\mathbf{X}}(s_a)\widehat{\mathbf{W}}_{\mathrm{cat}}(s_w^\star)^\top\Bigr)
$$

随后每个分片 $k \in \{1, \dots, m\}$ 均以相同共享缩放 $(s_w^\star, s_a^\star)$ 导出编码分片 $Q_{\mathrm{HiF8}}(\mathbf{W}_k; s_w^\star)$ 至各自的原始 schema-v1 safetensors 键。由于同一标量缩放下的逐元素量化与任意行拼接或行置换算子 $\Pi$ 严格可交换：

$$
\Pi\bigl(Q_{\mathrm{HiF8}}(\mathbf{W}_1; s_w^\star),\, \dots,\, Q_{\mathrm{HiF8}}(\mathbf{W}_m; s_w^\star)\bigr) \equiv Q_{\mathrm{HiF8}}\bigl(\Pi(\mathbf{W}_1, \dots, \mathbf{W}_m);\, s_w^\star\bigr)
$$

加载期 `xinfer/loader/hif8.py` 校验分片缩放一致后，直接在已编码 `uint8` 行上执行 $\Pi$ （Prefill QKV / GDN `qkv_z` 执行 `torch.cat`，按头交错的 Action QKV+gate 执行 `q_k_v_gate`），**彻底消除加载期二次量化（`0` 次重编码）**，保证导出 safetensors 与 Loader 实际部署权重逐字节严格一致（72 个融合分片部署权重 SQNR 达 `31.54 dB`，最低 `31.45 dB`）。

### 3.2 变精度余量平衡输出 MSE 静态激活校准

静态逐张量量化可彻底移除运行时 `amax` 归约——从 `NPUGraph` 中消灭数百次核间同步——前提是静态 `act_scale` 能在极端汇聚 token 与主体 token 精度间取得最优权衡。`LayerStats` 在 16 条 LIBERO 校准样本上于精确的矩阵乘输入边界（`mod.quant.apply`，即归一化与 SwiGLU 之后）拦截激活，记录流式全局峰值 $a_{\max} = \max_{t,i} \lvert X_{t,i} \rvert$ 、逐通道峰值 $c_i = \max_t \lvert X_{t,i} \rvert$ ，以及容量有界的代表性样本矩阵 $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{in}}}$ （ $T \le 2048$ ，由前 $1/8$ 高范数峰值 token 与均匀分层抽样 token 组成）。

`_solve_output_mse_act_scale` 在区间 $[s_{\mathrm{lo}}, s_{\max}]$ 上取 24 个对数均匀网格点并入 $\{s_{\mathrm{amax}16}\}$ ，构成候选集合 $\mathcal{G}_a(\mathbf{X}, a_{\max})$ ：

$$
s_{\min} = \max\!\left(\frac{a_{\max}}{128},\, 10^{-12}\right), \quad s_{\mathrm{amax}16} = \max\!\left(\frac{a_{\max}}{16},\, 10^{-12}\right), \quad s_{\max} = \max\!\left(\frac{a_{\max}}{8},\, s_{\mathrm{amax}16}\right)
$$

$$
s_{\mathrm{lo}} = \max\!\left(s_{\min},\; \min\!\left(s_{\mathrm{amax}16},\; 0.25 \cdot \frac{Q_{0.99}(\lvert\mathbf{X}\rvert)}{16}\right)\right)
$$

下界 $s_a \ge a_{\max} / 128$ 保证了全部校准 token 零饱和截断——落入 $(16\, s_a, 128\, s_a]$ 的极少数离群激活无损映射到 HiFloat8 的 2-bit `(16, 256]` 变精度余量带，而主体 token 全部保留在 `[0.0625, 16]` 核心区内。给定参考目标输出 $\mathbf{Y}_{\mathrm{ref}} \in \mathbb{R}^{T \times d_{\mathrm{out}}}$ （默认取 $\mathbf{X}\mathbf{W}^\top + \mathbf{1}_T \mathbf{b}^\top$ ，其中 $\mathbf{1}_T \in \mathbb{R}^{T}$ ）与量化层输出 $\widehat{\mathbf{Y}}(s_a) = \widehat{\mathbf{X}}(s_a)\widehat{\mathbf{W}}(s_w^\star)^\top + \mathbf{1}_T \mathbf{b}^\top$ ，`tools/quantize_hif8.py` 通过最小化全局与逐 token 平衡相对输出 MSE 求解 $s_a^\star = \arg\min_{s_a \in \mathcal{G}_a(\mathbf{X}, a_{\max})} L_{\mathrm{rel}}\bigl(\mathbf{Y}_{\mathrm{ref}},\, \widehat{\mathbf{Y}}(s_a)\bigr)$ ：

$$
L_{\mathrm{rel}}\bigl(\mathbf{Y}_{\mathrm{ref}},\, \widehat{\mathbf{Y}}(s_a)\bigr) = 0.5 \cdot \frac{\sum_{t=1}^{T} \lVert\mathbf{y}_{\mathrm{ref}, t} - \hat{\mathbf{y}}_t(s_a)\rVert_2^2}{\max\!\left(\sum_{t=1}^{T} \lVert\mathbf{y}_{\mathrm{ref}, t}\rVert_2^2,\, 10^{-12}\right)} + 0.5 \cdot \frac{1}{T}\sum_{t=1}^{T} \frac{\lVert\mathbf{y}_{\mathrm{ref}, t} - \hat{\mathbf{y}}_t(s_a)\rVert_2^2}{\max\!\left(\lVert\mathbf{y}_{\mathrm{ref}, t}\rVert_2^2,\, 10^{-12}\right)}
$$

全局能量项与逐 token 相对误差项各占 `0.5` 权重，可有效防止个别高范数汇聚 token 主导平方误差和并剥夺其余正常 token 的 3-bit 尾数分辨率。

### 3.3 上游尾数保护与全 MLP 闭环联合寻优的 SwiGLU 离群值均衡

考虑输入为 $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{in}}}$ 的 SwiGLU MLP 块，其上游融合权重为 $\mathbf{W}_{\mathrm{gu}} = [\mathbf{W}_{\mathrm{gate}}^\top, \mathbf{W}_{\mathrm{up}}^\top]^\top \in \mathbb{R}^{2 d_{\mathrm{ff}} \times d_{\mathrm{in}}}$ （可选偏置 $\mathbf{b}_{\mathrm{gu}} = [\mathbf{b}_{\mathrm{gate}}^\top, \mathbf{b}_{\mathrm{up}}^\top]^\top \in \mathbb{R}^{2 d_{\mathrm{ff}}}$ ），下游投影为 $\mathbf{W}_{\mathrm{dn}} \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{ff}}}$ （可选偏置 $\mathbf{b}_{\mathrm{dn}} \in \mathbb{R}^{d_{\mathrm{out}}}$ ）。在部分块中，`mlp.down` 输入具有极高的通道波峰比（`amax / median > 16`），使朴素逐张量激活 SQNR 跌破 `27 dB`。`tools/quantize_hif8.py` 将 `gate_up -> SiLU * mul -> down` 视为一个上下游耦合整体，按以下三步完成闭环联合寻优：

**第 1 步——实数精确代数恒等式及逐张量量化下的三重上下游耦合失效机理**：由于 `up` 分支严格线性进入逐元素乘积，对任意正通道向量 $\mathbf{s} = (s_1, \dots, s_{d_{\mathrm{ff}}})^\top > \mathbf{0}$ 在精确算术下恒成立：

$$
\begin{aligned}
&\Bigl(\mathrm{SiLU}(\mathbf{X}\mathbf{W}_{\mathrm{gate}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{gate}}^\top) \odot \bigl((\mathbf{X}\mathbf{W}_{\mathrm{up}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{up}}^\top)\mathrm{diag}(\mathbf{s})^{-1}\bigr)\Bigr)\bigl(\mathbf{W}_{\mathrm{dn}}\mathrm{diag}(\mathbf{s})\bigr)^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top \\
&\quad \equiv \Bigl(\mathrm{SiLU}(\mathbf{X}\mathbf{W}_{\mathrm{gate}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{gate}}^\top) \odot (\mathbf{X}\mathbf{W}_{\mathrm{up}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{up}}^\top)\Bigr)\mathbf{W}_{\mathrm{dn}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top
\end{aligned}
$$

然而在单标量逐张量 HiF8 量化下，通道变换 $(\mathbf{W}_{\mathrm{up}} \to \mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\mathrm{up}},\, \mathbf{W}_{\mathrm{dn}} \to \mathbf{W}_{\mathrm{dn}}\mathrm{diag}(\mathbf{s}))$ 会引入三重上下游量化耦合：
1. *上游 `up_proj` 3-bit 尾数塌缩与下游放大*：`gate_up` 使用**单一共享** $s_{w,\mathrm{gu}}$ 同时量化 $\mathbf{W}_{\mathrm{gate}}$ 与 $\mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\mathrm{up}}$ 。当通道 $j$ 的激活尖峰 $c_j$ 源自 $\mathrm{SiLU}(\mathrm{gate}_j)$ 、而对应行 $\mathbf{W}_{\mathrm{up}, j, :}$ 幅值正常甚至偏小时，除以较大的 $s_j$ 会把 $\lvert\mathbf{W}_{\mathrm{up}, j, :}\rvert / (s_j s_{w,\mathrm{gu}})$ 压破 `0.0625` 下界而跌入粗糙的 2-bit/1-bit 次正规区间，随后下游 $\mathbf{W}_{\mathrm{dn}, :, j} \cdot s_j$ 又将该粗糙舍入噪声反向放大 $s_j$ 倍。
2. *`gate_up` 共享缩放漂移*：缩小 `up` 半区会改变 $\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s})$ 的整体幅值分布，移动其一维 MSE 最优解 $s_{w,\mathrm{gu}}(\mathbf{s})$ ，进而扰动 $\mathbf{W}_{\mathrm{gate}}$ 在非线性 $\mathrm{SiLU}$ 前的量化舍入。
3. *非线性 SwiGLU 激活偏离理想线性缩放假设*：实际推理时进入 `down_proj` 的是上游量化后的真实 SwiGLU 隐状态 $\widehat{\mathbf{H}}(\mathbf{s}) = \mathrm{SiLU}(\widehat{\mathbf{G}}(\mathbf{s})) \odot \widehat{\mathbf{U}}(\mathbf{s})$ ，而非假想的线性缩放激活 $\mathbf{H}_{\mathrm{raw}} \oslash \mathbf{s}^\top$ 。仅在假想 $\mathbf{H}_{\mathrm{raw}} \oslash \mathbf{s}^\top$ 上孤立优化 `down_proj` 往往降低了 `down_proj` 局部误差，却推高了整块 MLP 的真实输出误差。

**第 2 步——兼顾上下游约束的通道缩放因子闭式构造（`compute_swiglu_balance_scales`）**：记 `mlp.down` 输入的流式逐通道峰值为 $c_j = \max_t \lvert H_{\mathrm{raw}, t, j} \rvert$ （ $j \in \{1, \dots, d_{\mathrm{ff}}\}$ ），非零通道集合为 $\mathcal{J}_+ = \{j \colon c_j > 0\}$ 。仅当 $\lvert\mathcal{J}_+\rvert \ge 16$ 且通道波峰比超过阈值 $\tau_{\mathrm{crest}} = 16$ 时才触发均衡搜索：

$$
\frac{\max_j c_j}{\max\!\bigl(\mathrm{median}_{k \in \mathcal{J}_+}(c_k),\, 10^{-12}\bigr)} > 16, \qquad a_{\mathrm{target}} = \max\!\Bigl(1.5 \cdot Q_{0.95}\bigl(\{c_k\}_{k \in \mathcal{J}_+}\bigr),\; 4.0 \cdot \mathrm{median}_{k \in \mathcal{J}_+}(c_k),\; 10^{-12}\Bigr)
$$

（波峰比未超阈值的平滑 MLP 直接保持 $\mathbf{s}^\star = \mathbf{1}$ 。）对触发均衡的 MLP，每个通道 $j$ 同时受**下游 `down_proj` 列增长上限** $s_{\mathrm{dn}, j}^{\max}(\gamma)$ 与**上游 `gate_up` 3-bit 尾数保护上限** $s_{\mathrm{up}, j}^{\max}(\eta)$ 双重约束：

$$
s_{\mathrm{dn}, j}^{\max}(\gamma) = \mathrm{clamp}\!\left(\frac{\gamma \cdot \max\bigl(\lVert\mathbf{W}_{\mathrm{dn}}\rVert_{\max},\, 10^{-12}\bigr)}{\max\bigl(\lVert\mathbf{W}_{\mathrm{dn}, :, j}\rVert_\infty,\, 10^{-12}\bigr)},\; 1,\; 32\right)
$$

$$
s_{\mathrm{up}, j}^{\max}(\eta) = \mathrm{clamp}\!\left(\frac{\mathrm{RMS}(\mathbf{W}_{\mathrm{up}, j, :})}{\max\bigl(\eta \cdot s_{w,\mathrm{gate}}^\star,\, 10^{-12}\bigr)},\; 1,\; 32\right), \qquad \mathrm{RMS}(\mathbf{W}_{\mathrm{up}, j, :}) = \sqrt{\frac{1}{d_{\mathrm{in}}}\sum_{i=1}^{d_{\mathrm{in}}} W_{\mathrm{up}, j, i}^2}
$$

其中 $s_{w,\mathrm{gate}}^\star$ 为 $\mathbf{W}_{\mathrm{gate}}$ 单独求解的一维 MSE 权重缩放因子， $\eta = 0.25 = 4 \times 0.0625$ 确保缩放后任意 `up_proj` 行的均方根幅值始终保持在 HiFloat8 `0.0625` 3-bit 核心下界的 $4\times$ 以上——即只有当 $\mathbf{W}_{\mathrm{up}, j, :}$ 本身偏大时才允许大比例缩放；若尖峰来自 `gate_proj` 而 $\mathbf{W}_{\mathrm{up}, j, :}$ 幅值正常或偏小， $s_{\mathrm{up}, j}^{\max}$ 会自动将 $s_j$ 限幅在 $1$ 附近以保护 `up_proj` 不跌出 3-bit 核心区。结合阻尼指数 $\beta$ 与上下游双重上限，得到闭式候选因子 $\mathbf{s}(\beta, \gamma)$ ：

$$
s_j(\beta, \gamma) = \begin{cases} \min\!\Bigl(\max(c_j / a_{\mathrm{target}},\, 1)^{\beta},\; s_{\mathrm{dn}, j}^{\max}(\gamma),\; s_{\mathrm{up}, j}^{\max}(0.25)\Bigr), & c_j > 0 \\ 1, & c_j = 0 \end{cases}
$$

在五点超参网格 $(\beta, \gamma) \in \{(0.50, 1.10),\, (0.50, 1.50),\, (0.75, 1.10),\, (0.75, 1.50),\, (0.75, 2.20)\}$ 上生成候选向量，去除近似重复向量（ $\mathrm{rtol} = \mathrm{atol} = 10^{-3}$ ）并仅保留满足 $\max_j s_j > 1.05$ 的有效候选构成集合 $\mathcal{S}$ 。

**第 3 步——全 MLP 闭环量化仿真与上下游联合校准选优（`apply_swiglu_balancing`）**：基于上游采集的 MLP 原始输入样本库 $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{in}}}$ （及其流式峰值 $a_{\max,\mathrm{gu}}$ ），首先严格对齐硬件 BF16 中间舍入计算精确的参考 MLP 输出：

$$
[\mathbf{G}_{\mathrm{ref}},\, \mathbf{U}_{\mathrm{ref}}] = \mathrm{BF16}\bigl(\mathbf{X}\mathbf{W}_{\mathrm{gu}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{gu}}^\top\bigr), \quad \mathbf{H}_{\mathrm{ref}} = \mathrm{BF16}\bigl(\mathrm{SiLU}(\mathbf{G}_{\mathrm{ref}}) \odot \mathbf{U}_{\mathrm{ref}}\bigr), \quad \mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}} = \mathbf{H}_{\mathrm{ref}}\mathbf{W}_{\mathrm{dn}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top
$$

摒弃假想的 $\mathbf{H}_{\mathrm{raw}} \oslash \mathbf{s}^\top$ 近似，`apply_swiglu_balancing` 对未缩放基线 $\mathbf{s} = \mathbf{1}$ 与每一个候选 $\mathbf{s} \in \mathcal{S}$ 统一执行以下完整量化 MLP 闭环前向：

**（3a）试量化上游 `gate_up`**：构造等价变换后的上游参数 $\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}) = [\mathbf{W}_{\mathrm{gate}}^\top,\, (\mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\mathrm{up}})^\top]^\top$ 与 $\tilde{\mathbf{b}}_{\mathrm{gu}}(\mathbf{s}) = [\mathbf{b}_{\mathrm{gate}}^\top,\, (\mathbf{b}_{\mathrm{up}} \oslash \mathbf{s})^\top]^\top$ ，在 $(\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}), \mathbf{X}, a_{\max,\mathrm{gu}})$ 上调用 `solve_layer` 求解上游 $(s_{w,\mathrm{gu}}^\star(\mathbf{s}),\, s_{a,\mathrm{gu}}^\star(\mathbf{s}))$ （对所有均衡候选 $\mathbf{s} \in \mathcal{S}$ 要求权重 $\mathrm{SQNR}\bigl(\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}), \widehat{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s})\bigr) \ge 30.8\text{ dB}$ ）。

**（3b）重算真实量化 SwiGLU 隐层激活** $\widehat{\mathbf{H}}(\mathbf{s})$ （`_quantized_swiglu_hidden`，严格对齐融合 AscendC 核 `hf8_swiglu_static_quant` 将 BF16 Cube GEMM 输出转回 FP32 计算 $\mathrm{SiLU}(\mathrm{gate}) \odot \mathrm{up}$ 后直接由 FP32 送入 `torch_npu.npu_quantize` 编码为 HiF8 的硬件算术——跳过冗余的中间 BF16 转换，与 `hf8_swiglu_static_quant` 及 CPU LUT 编码器达成 `0 / 7,864,320` 逐位零差异）：

$$
[\widehat{\mathbf{G}}(\mathbf{s}),\, \widehat{\mathbf{U}}(\mathbf{s})] = \mathrm{BF16}\!\Bigl(\widehat{\mathbf{X}}\bigl(s_{a,\mathrm{gu}}^\star(\mathbf{s})\bigr)\widehat{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s})^\top + \mathbf{1}_T \tilde{\mathbf{b}}_{\mathrm{gu}}(\mathbf{s})^\top\Bigr), \qquad \widehat{\mathbf{H}}(\mathbf{s}) = \mathrm{SiLU}\bigl(\widehat{\mathbf{G}}(\mathbf{s})\bigr) \odot \widehat{\mathbf{U}}(\mathbf{s})
$$

**（3c）直接在真实** $\widehat{\mathbf{H}}(\mathbf{s})$ **上以** $\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}}$ **为目标校准下游 `down_proj`**：构造 $\widetilde{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s}) = \mathbf{W}_{\mathrm{dn}}\mathrm{diag}(\mathbf{s})$ 并求解一维 MSE 权重缩放 $s_{w,\mathrm{dn}}^\star(\mathbf{s})$ （同样要求 $\mathbf{s} \in \mathcal{S}$ 满足权重 SQNR $\ge 30.8\text{ dB}$ ），取安全全局峰值 $\tilde{a}_{\max,\mathrm{dn}}(\mathbf{s}) = \max\bigl(\max_j (c_j / s_j),\, \lVert\widehat{\mathbf{H}}(\mathbf{s})\rVert_{\max}\bigr)$ ，直接最小化整块 MLP 输出误差求解 `down_proj` 的静态 `act_scale`：

$$
s_{a,\mathrm{dn}}^\star(\mathbf{s}) = \arg\min_{s_a \in \mathcal{G}_a(\widehat{\mathbf{H}}(\mathbf{s}),\, \tilde{a}_{\max,\mathrm{dn}}(\mathbf{s}))} L_{\mathrm{rel}}\!\Bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\; \widehat{\mathbf{H}}(\mathbf{s}; s_a)\widehat{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s})^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top\Bigr)
$$

**（3d）基于整块 MLP 总误差严格下降判据选优**：记 $\mathcal{S}_{\mathrm{valid}} \subseteq \mathcal{S}$ 为上下游两块权重均满足 SQNR $\ge 30.8\text{ dB}$ 的可行候选子集，计算整块量化 MLP 输出 $\widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s}) = \widehat{\mathbf{H}}\bigl(\mathbf{s}; s_{a,\mathrm{dn}}^\star(\mathbf{s})\bigr)\widehat{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s})^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top$ ，并按以下闭环目标做最终决策：

$$
\begin{aligned}
\mathbf{s}_{\mathrm{cand}}^\star &= \arg\min_{\mathbf{s} \in \mathcal{S}_{\mathrm{valid}}} L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s})\bigr) \\
\mathbf{s}^\star &= \begin{cases} \mathbf{s}_{\mathrm{cand}}^\star, & \mathcal{S}_{\mathrm{valid}} \neq \emptyset \;\text{ 且 }\; L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s}_{\mathrm{cand}}^\star)\bigr) < 0.99 \cdot L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{1})\bigr) \\ \mathbf{1}, & \text{否则} \end{cases}
\end{aligned}
$$

仅当最优候选 $\mathbf{s}_{\mathrm{cand}}^\star$ 相较未均衡基线 $\mathbf{s} = \mathbf{1}$ 使整块量化 MLP 相对损失严格降低至少 `1%` 时，才直接导出上下游联合校准解 $(\widehat{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}^\star), s_{w,\mathrm{gu}}^\star(\mathbf{s}^\star), s_{a,\mathrm{gu}}^\star(\mathbf{s}^\star))$ 与 $(\widehat{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s}^\star), s_{w,\mathrm{dn}}^\star(\mathbf{s}^\star), s_{a,\mathrm{dn}}^\star(\mathbf{s}^\star))$ （含偏置层的 $\tilde{\mathbf{b}}_{\mathrm{gu}}(\mathbf{s}^\star)$ ）；若无正收益则保持 $\mathbf{s}^\star = \mathbf{1}$ 原权重及 `mlp.down` 自身的峰值分层样本库不变，交由独立 `solve_layer` 校准。全部寻优完全融合于 `tools/quantize_hif8.py` 单一默认流程（零新增命令行参数），在线推理 **0.0 µs 额外耗时**、**0 行额外推理代码**，在 `WALL-OSS-0.5` 上优选激活 35 对 `(gate_up, down)`（`70` 个投影层），在 `WALL-OSS-1.0-Nano` 上优选激活 19 对（`38` 个投影层）。

## 4. 架构感知的注意力与混合线性注意力边界

本研究的一项核心结论是：注意力核心的 HiF8 量化不能跨模型架构一刀切，而必须由 Logits 幅值边界与 CANN 9.3.0 硬件能力共同决定，并通过唯一配置项 `quantize_attention` 精确控制：

| 模型与注意力模块 | Logits 数值特征与硬件边界 | 生产 HiF8 策略 |
|---|---|---|
| **WALL-OSS-0.5** Qwen2.5-VL LLM Prefill 与 Action | 无 QK-Norm；大 Q/K Bias 导致 `max\|S\| ≈ 1,765`。即便 Q 保持 BF16、仅量化 K 为 HiF8，Softmax 前仍产生 `\|ΔS\| ≈ 40` 分数偏移（Layer 0/27 注意力 SQNR 跌至 `5.4–7.7 dB`）。同时 CANN 9.3.0 FIA V5 FullQuant 仅针对 MLA Mode 18 而非通用 GQA。 | `quantize_attention=False`：保留零拷贝 BF16 FIA V5 与 TileLang `attention_kvcache`；全部 418 层 Q/K/V/O 与 MLP 线性投影全量化为 HiF8。 |
| **WALL-OSS-1.0-Nano** Qwen3.5 全注意力（6 层） | 具备零中心 **QK-Norm**，将 Softmax Logits 稳定约束在 `O(10)` 量级。自研 Arch35 HiF8 Cube Attention 核以 `hifloat8_t` 执行 `Q@K^T` 与 `P@V`、FP32 执行 Softmax 归约（`hf8_cube_causal_prefill_d256`、`hf8_cube_gated_kvcache_action_scan64_d256` 与单次启动 TileLang `hf8_quant_prompt_kv`）。 | `quantize_attention=True`：Prefill 与 Action 启用 HiF8 Cube Attention；Vision ViT 保持 BF16 FIA V5（24 层合计仅 `432 µs`）。 |
| **WALL-OSS-1.0-Nano** 门控 DeltaNet（18 层） | 大宽度输入/输出投影（`in_proj_qkv`、`in_proj_z`、`out_proj`）占主要计算量且对逐张量 HiF8 鲁棒；而指数衰减门控投影（`in_proj_a`、`in_proj_b`，宽度仅 `2 * hv`）与递推状态扫描（`chunk_gated_delta_rule`）计算量极小（`< 1%` FLOPs）但对指数舍入高度敏感。 | 加载期拆分投影（`qkv_z_q` 走 HiF8、`ba` 保留 BF16）+ 融合 `hf8_gdr_gate_rmsnorm_quant` 尾声直喂 `out_proj`；`in_a`/`in_b` 与分块递推保持 BF16。 |

> **为何我们在 WALL-OSS-0.5 上经论证放弃 `K - μ_K` 平移救援**：尽管减去按头 Key 均值利用 Softmax 平移不变性（`softmax(q(k - μ_K)^T) = softmax(qk^T)`）在数学仿真上可挽回 `+22.7 dB` 注意力 SQNR，但在真机上引入额外均值归约与定制 `D=128` GQA Cube 核相较 CANN 9.3.0 已高度优化的零拷贝 BF16 FIA V5（全部 67 次调用仅 `1.70 ms`）几乎无端到端收益且增加维护复杂度。因此在 `WALL-OSS-0.5` 上保留 BF16 FIA、在 `WALL-OSS-1.0-Nano` 上开启定制 `D=256` HiF8 Cube Attention 构成严格的帕累托最优解。

## 5. 算子融合与零开销 NPUGraph 架构

昇腾后端将 BF16（`backends/ascend/bf16/`）、优化版 MXFP8（`backends/ascend/mxfp8/`，由 `src/mxfp8/` 下 10 个运行时动态形状 AscendC SIMD `1×128` 核与加载期 `FRACTAL_NZ` 权重支撑）与 HiF8（`backends/ascend/hif8/`，`WALL-OSS-0.5` 的 QKV+bias+RoPE+KV-cache 复用 `mx_qkv_bias_rope_kvcache`）解耦为独立子目录。全部 21 个 HiF8 定制核统一收敛于 `xinfer/ops/backends/ascend/src/hif8/`，并在 `hif8/aot_glue.cc` 中全部导出为强类型 TVM-FFI 接口（通过 `aot_glue_gen.py --check` 逐字节校验）：

| 算子核类别 | 实现位置 | 数量 | 在 VLA 前向中的职责 |
|---|---|---:|---|
| TileLang `.py` 向量核（`ROUND_H` -> `asc_float2hif8_rna_sat`） | `quantize.py`、`activation_quant.py`、`norm_quant.py`、`adarms_quant.py`、`gdn_epilogue.py`、`qkv_rope.py` | 7 | `hf8_scale_to_qparam`、`hf8_scale_to_qparam_bias`、`hf8_gelu_static_quant`、`hf8_add_rmsnorm_keep_quant`、`hf8_modulated_rmsnorm_quant`、`hf8_gdr_gate_rmsnorm_quant`、`hf8_quant_prompt_kv` |
| 运行时形状泛化 `STATIC_ASCENDC` 向量核（`.asc`） | `_vec_static_common.h` | 10 | 高频融合量化核（`hf8_static_quant`、`hf8_swiglu_static_quant`、`hf8_gelu_tanh_static_quant`、`hf8_rmsnorm_static_quant`、`hf8_layernorm_static_quant`、`hf8_gated_residual_modulated_rmsnorm_quant`、`hf8_double_adarmsnorm_gated_residual_quant`、`hf8_qkv_norm_rope_kvcache_hf8`、`hf8_qkv_norm_rope_prefill_hf8`、`hf8_qkv_rope_split`） |
| `STATIC_ASCENDC` Cube `hifloat8_t` 核（`.asc`） | `smallm_cube.asc`、`_cube_attn_common.h` | 4 | `hf8_smallm_cube`（Action `M=16` GEMM）+ `hf8_cube_causal_prefill_d256`、`hf8_cube_gated_kvcache_action_scan64_d256`、`hf8_action_splitkv_reduce_gate_d256`（支持 `n_chunks <= 64`） |

三项关键图执行优化彻底消除了 `NPUGraph` 内部的冗余开销：
1. **加载期 `FRACTAL_NZ` 权重预格式化**：所有预量化 `weight_q` 在模型加载时一次性完成转置与 `torch_npu.npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)`，推理期达成 **`0` 次 `TransData`**。
2. **`NPUGraph` 内命中 `uint64` 缩放/偏置缓存**：`hif8/matmul.py` 在热身阶段按张量标识与版本号（不可变推理张量记 `-1`）缓存 `(w_q_nz, qparam_u64, bias_f32)`，并在 `NPUGraph` 捕获期间直接命中缓存，使稳态请求内 **`hf8_scale_to_qparam*` 启动次数清零（`0` 次）**。
3. **单核 Prefill KV 量化与融合残差归一化**：`WALL-OSS-1.0-Nano` 每层全注意力的 `[2, 1, kv_h, P, 256]` 提示词 KV 缓存仅需单次 TileLang `hf8_quant_prompt_kv` 启动（全模型共 `6` 次）；`WALL-OSS-0.5` 将残差加、RMSNorm 与静态 HiF8 量化融合进 `hf8_rmsnorm_static_add_device`（单请求 `488` 次融合启动）。

## 6. 实证精度评测

### 6.1 逐块实际部署权重、激活与输出 SQNR 对比

图 1 展示了 **WALL-OSS-0.5**（全部 418 个量化线性层）与 **WALL-OSS-1.0-Nano**（全部 296 个量化线性层）在留出 LIBERO 观测样本上的逐 Transformer 块权重与激活 SQNR，对比 `MXFP8 (1×128)` 与**带校准的逐张量静态 HiF8**。所有 HiF8 指标均严格基于 **Loader 加载融合后实际送入 NPU 算子的运行时部署权重与缩放因子**统计（经核验 `WALL-OSS-1.0-Nano` 全部 72 个融合 QKV / GDN `qkv_z` 分片加载期二次量化次数为 `0`）。

![逐块权重与激活 SQNR 对比](assets/hif8_sqnr_comparison.png)

| 模型 | 阶段（层数） | 权重 SQNR：MXFP8 / HiF8 | 激活 SQNR：MXFP8 / HiF8 | 输出 SQNR：MXFP8 / HiF8 |
|---|---|---:|---:|---:|
| WALL-OSS-0.5 | Vision（130） | 31.50 / **31.54 dB** | 31.53 / **31.76 dB** | 32.47 / **32.66 dB** |
| WALL-OSS-0.5 | VLM Prefill（144） | 31.51 / **31.53 dB** | 31.47 / 31.38 dB | 31.03 / 30.98 dB |
| WALL-OSS-0.5 | Action Expert（144） | 31.50 / **31.55 dB** | 31.49 / **31.63 dB** | 33.73 / **33.86 dB** |
| **WALL-OSS-0.5** | **全量化层（418）** | **31.51 / 31.54 dB (+0.03)** | **31.49 / 31.59 dB (+0.10)** | **32.42 / 32.51 dB (+0.09)** |
| WALL-OSS-1.0-Nano | Vision（98） | 31.51 / **31.55 dB** | 31.48 / **31.55 dB** | 30.77 / 30.74 dB |
| WALL-OSS-1.0-Nano | VLM Prefill（126） | 31.51 / **31.54 dB** | 31.45 / **31.62 dB** | 30.07 / **30.18 dB** |
| WALL-OSS-1.0-Nano | Action Expert（72） | 31.51 / **31.53 dB** | 31.50 / **31.53 dB** | 29.26 / **29.29 dB** |
| **WALL-OSS-1.0-Nano** | **全量化层（296）** | **31.51 / 31.54 dB (+0.03)** | **31.47 / 31.58 dB (+0.11)** | **30.10 / 30.15 dB (+0.05)** |

**图 1 揭示的核心结论**：
- **单标量逐张量 HiF8 在两款 VLA 架构上实现了权重 SQNR、激活 SQNR 与层输出 SQNR 三项指标同时超越 `1×128` 分块缩放 MXFP8**：`WALL-OSS-0.5` 上权重 `31.54` vs `31.51 dB`、激活 `31.59` vs `31.49 dB`、输出 `32.51` vs `32.42 dB`；`WALL-OSS-1.0-Nano` 上权重 `31.54` vs `31.51 dB`、激活 `31.58` vs `31.47 dB`、输出 `30.15` vs `30.10 dB`。
- **运行时融合投影联合校准 + Loader `uint8` 零二次量化直拼**彻底消除了 `WALL-OSS-1.0-Nano` 上全部 72 个 QKV / GDN `qkv_z` 分片的加载期重编码损耗，使融合分片实际部署权重 SQNR 稳定在 `31.54 dB`（最低 `31.45 dB`，对比旧版 `s_max` 二次量化的平均 `29.92 dB` / 最低 `26.41 dB`），融合层输出 SQNR 提升 `+1.07 dB`（`30.59` vs `29.52 dB`）。
- **上游尾数保护与全 MLP 闭环 SwiGLU 均衡**在彻底消除 `mlp.down` 极端激活尖峰（`WALL-OSS-0.5` 最差层激活 SQNR 下界从 `24.81 dB` 抬升 `+1.32 dB` 至 `26.13 dB`）的同时，剔除了由 `gate_proj` 主导尖峰但会损伤 `up_proj` 尾数的假阳性均衡，使 Action Expert 块实际部署权重 SQNR 保持在 `31.53–31.55 dB`。

### 6.2 40 条 LIBERO 轨迹开环动作精度

图 2 在昇腾 950DT 上以固定逐请求初始噪声与 DVPP 设备端图像预处理对比了 40 条 LIBERO 轨迹的端到端开环动作预测误差（针对 14-DoF 桌面双臂欧拉角进行周期解包），以 BF16 参考组合为基准。

![40 轨迹 LIBERO 开环动作精度对比](assets/hif8_open_loop_comparison.png)

| 模型 | 模式（量化阶段） | 原始 MAE | 解包 MAE | 解包 RMSE | 相对 L2 | 相对 BF16 余弦相似度 |
|---|---|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | MXFP8 (1×128, 仅 V+P) | 0.02859 | **0.00919** | 0.01592 | 0.01886 | 0.99982 |
| WALL-OSS-0.5 | 带校准的逐张量静态 HiF8（V+P+A） | **0.01821** | 0.00986 | **0.01537** | **0.01821** | **0.99983** |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, 仅 V+P) | **0.07753** | **0.04908** | **0.21775** | **0.21825** | **0.97599** |
| WALL-OSS-1.0-Nano | 带校准的逐张量静态 HiF8（V+P+A + Cube Attn） | 0.08857 | 0.05486 | 0.24007 | 0.24062 | 0.97082 |

**图 2 揭示的核心结论**：
- 在 **WALL-OSS-0.5** 上，全三阶段量化（包含 MXFP8 保留 BF16 的 5 步动作专家）结合与 `hf8_swiglu_static_quant` 逐位一致的 FP32 直编 HiF8 SwiGLU 校准后，**在原始 MAE（`0.01821` vs `0.02859`，`-36.3%`）、解包 RMSE（`0.01537` vs `0.01592`，`-3.5%`）、相对 L2（`0.01821` vs `0.01886`，`-3.4%`）、12-DoF 机械臂姿态 MAE（`0.00939` vs `0.01011`）与余弦相似度（`0.99983` vs `0.99982`）上全面反超保留 BF16 动作专家的 MXFP8**，且 14-DoF 解包 MAE 仅相差 `0.00067`（`0.00986` vs `0.00919`；零慢速回退、零热身后图捕获、Eager 与图重放逐比特一致 `0.0`）。
- 在 **WALL-OSS-1.0-Nano** 上，尽管**带校准的逐张量静态 HiF8** 量化了**全部三个阶段及 Prefill/Action Cube Attention**（而优化版 `MXFP8` 基线将整个 10 步动作专家与全部注意力保留在 BF16，解包 MAE `0.04908` / RMSE `0.21775` / 余弦 `0.97599`），融合 QKV / GDN `qkv_z` 联合共享缩放校准与全 MLP 闭环 SwiGLU 均衡使连续 12-DoF 双臂姿态误差与保留 BF16 动作专家的 MXFP8 紧密对齐（臂部 MAE `0.03128` vs `0.02952`、臂部 RMSE `0.05317` vs `0.04780`），14-DoF 解包 MAE 保持在 `0.05486`、余弦相似度达 `0.97082`（剩余 14-DoF RMSE 差异主要来自 `[-1, +1]` 二值夹爪开合跳变），同时权重、激活与输出 SQNR 全面领先 MXFP8，并带来 `-14.6%` 端到端延迟降低与 `+16.9%` 闭环吞吐提升。

## 7. 性能、闭环机群容量与 msprof 硬件拆解

图 3 汇总了 CANN 9.3.0 真机全套性能实测：空载单请求延迟（`benchmarks/request_latency.py`）、三阶段 `NPUGraph` 纯计算耗时、多机器人闭环机群压测（`benchmarks/performance.py`，每机 8 轮 × 80 请求，DVPP 设备端图像预处理）及 1 次稳态迭代 `msprof` 硬件核拆解。

![昇腾 950DT 延迟、机群吞吐与 msprof 硬件拆解](assets/hif8_perf_msprof_comparison.png)

### 7.1 分阶段延迟与空载单请求端到端延迟

| 模型 | 模式 | Vision P50 | Prefill P50 | Action P50 | 三阶段合计 P50 | 空载 E2E P50（DVPP） | 对比 MXFP8 / BF16 降幅 |
|---|---|---:|---:|---:|---:|---:|---|
| WALL-OSS-0.5 | BF16 | 13.25 ms | 17.27 ms | 7.57 ms | 38.10 ms | 45.16 ms | — |
| WALL-OSS-0.5 | MXFP8 (1×128) | 8.88 ms | 9.71 ms | 7.58 ms | 26.17 ms | 32.42 ms | 基线（较 BF16 -28.2%） |
| **WALL-OSS-0.5** | **带校准静态 HiF8** | **7.64 ms** | **8.72 ms** | **6.76 ms** | **23.12 ms** | **30.36 ms** | **-6.3% / -32.8%** |
| WALL-OSS-1.0-Nano | BF16 | 4.47 ms | 6.74 ms | 5.48 ms | 16.69 ms | 23.65 ms | — |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 3.67 ms | 4.99 ms | 5.50 ms | 14.16 ms | 21.03 ms | 基线（较 BF16 -11.1%） |
| **WALL-OSS-1.0-Nano** | **带校准静态 HiF8** | **3.33 ms** | **4.98 ms** | **5.14 ms** | **13.44 ms** | **17.96 ms** | **-14.6% / -24.1%** |

### 7.2 闭环机群容量与 msprof 硬件剖析

| 模型 | 模式 | 单卡容量（台） | 容量点服务端 P50 / P95 | 峰值吞吐 | `msprof` 设备核累计耗时 | Cube (AIC) | Mix (AIC+AIV) | Vector (AIV) | `TransData` / `qparam` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 6 | 154 / 166 ms | 33.4 req/s | 38.48 ms（2,575 核） | 23.47 ms | 4.20 ms | 10.81 ms | 0 / 0 |
| WALL-OSS-0.5 | MXFP8 (1×128) | 9 | 92 / 131 ms | 50.0 req/s | 26.86 ms（2,488 核） | 12.66 ms | 4.17 ms | 10.03 ms | 0 / 0 |
| **WALL-OSS-0.5** | **带校准静态 HiF8** | **10** | **85 / 111 ms** | **58.6 req/s** | **23.94 ms（2,869 核）** | **12.91 ms** | **2.83 ms** | **8.21 ms** | **0 / 0** |
| WALL-OSS-1.0-Nano | BF16 | 14 | 85 / 138 ms | 79.8 req/s | 17.99 ms（2,200 核） | 7.66 ms | 3.61 ms | 6.73 ms | 0 / 0 |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 17 | 79 / 119 ms | 95.7 req/s | 14.76 ms（2,104 核） | 4.92 ms | 3.55 ms | 6.29 ms | 0 / 0 |
| **WALL-OSS-1.0-Nano** | **带校准静态 HiF8** | **20** | **66 / 129 ms** | **111.9 req/s** | **14.60 ms（2,283 核）** | **5.55 ms** | **1.89 ms** | **7.16 ms** | **0 / 0** |

**图 3 揭示的硬件机理结论**：
1. **建立高水平 `MXFP8 (1×128)` 基线，以及静态 HiF8 为何仍在 `WALL-OSS-0.5` 上领先 `+17.2%`**：早期 `msprof` 剖析定位出未优化 `MXFP8` 耗时 `48.89 ms`（向量 `30.42 ms`、DVPP E2E `54.70 ms`、`25.2 req/s` / `4` 台）的根因在于 TileLang `swiglu_mx_quant`（`17.06 ms`）、`zc_rmsnorm_mx_quant`（`4.44 ms`）、ND 权重（`QuantBatchMatmulV3` `11.59 ms`）以及未融合的 Prefill QKV/KV-cache 算子。将其替换为 10 个双缓冲 AscendC SIMD `1×128` 核（硬件 `vcmax`、零分散 E8M0 打包、BF16 直输 SwiGLU、融合 LayerNorm 与 QKV+RoPE+KVcache）及加载期 `FRACTAL_NZ` 权重后，`WALL-OSS-0.5` MXFP8 设备耗时**锐减 45.1%**（`48.89 -> 26.86 ms`：Vector `30.42 -> 10.03 ms`，Cube `14.24 -> 12.66 ms`，与 HiF8 的 `QuantBatchMatmulV3` `10.01 ms` 精确打平），DVPP E2E 降至 `32.42 ms`（较 BF16 `-28.2%`），闭环峰值吞吐跃升至 `50.0 req/s`（`9` 台，较 BF16 `+49.7%`）。即便对照这一深度优化的 MXFP8 基线，**带校准的逐张量静态 HiF8** 仍凭借消除动态块量化（覆盖全三阶段后 `Vector` 仍为 `8.21` vs `10.03 ms`，**`-18.2%`**）以及 `hf8_smallm_cube` 加速 5 步动作专家（`Mix` `2.83` vs `4.17 ms`，**`-32.1%`**；动作阶段 `6.76` vs `7.58 ms`），取得 **`23.94 ms` 总设备耗时（较优化 MXFP8 `-10.9%`，较 BF16 `-37.8%`）**、**`23.12 ms` 三阶段合计（`-11.7%`）**、**`30.36 ms` 空载 DVPP E2E（较 MXFP8 `-6.3%`，较 BF16 `-32.8%`）** 与 **`58.6 req/s` 峰值闭环吞吐（较优化 MXFP8 `+17.2%` / `1.17×`，较 BF16 `+75.4%`；`10` 台服务端 `85 / 111 ms`，11 台仍保持零 RTC 欠载）**。
2. **`WALL-OSS-1.0-Nano` 全三阶段与 Cube Attention 联合提速**：同样的 AscendC SIMD + `FRACTAL_NZ` + 融合 LayerNorm 优化将 `WALL-OSS-1.0-Nano` `MXFP8` 设备耗时从 `16.17 -> 14.76 ms`（`-8.7%`）、机群容量从 `16 -> 17` 台（`89.9 -> 95.7 req/s`，较 BF16 `+19.9%`）。由于 `MXFP8` 仍将 10 步动作专家留在 BF16（`action_gemm_m16_*` 在 `Mix` 占 `3.14 ms`），**带校准的逐张量静态 HiF8** 通过 `hf8_smallm_cube`（540 次动作 GEMM 合计 `2.05 ms`）与 Arch35 HiF8 Cube Attention（`hf8_cube_gated_kvcache_action_scan64_d256` `0.40 ms` + `hf8_action_splitkv_reduce_gate_d256` `0.42 ms` + 6 次启动 `hf8_quant_prompt_kv` `0.57 ms`）释放了第二层加速。`Cube + Mix` 总耗时从 `11.27 ms`（BF16）/ `8.47 ms`（MXFP8）降至 **`7.44 ms`**（较 MXFP8 `-12.2%`，`Mix` 降 `-46.8%`），三阶段合计降至 `13.44 ms`（`-5.0%`），216 条请求空载 DVPP E2E P50 降至 **`17.96 ms`**（**较优化 MXFP8 `-14.6%`**，较 BF16 `-24.1%`），单卡闭环容量从 `14`（BF16）/ `17`（MXFP8）跃升至 **`20` 台**（`66 / 129 ms`，峰值 **`111.9 req/s`**，**较优化 MXFP8 `+16.9%` / `1.17×`**，较 BF16 `+40.2%`）。
3. **零图捕获冗余**：两种量化模式在稳态 `NPUGraph` 重放中均实现 **`0` 次 `TransData`**，且 HiF8 实现 **`0` 次 `hf8_scale_to_qparam*`**，验证了加载期 `FRACTAL_NZ` 权重预格式化与静态缩放预打包 100% 生效。

## 8. 总结

**带校准的逐张量静态 HiF8**（`quantization="hif8"`）在昇腾 950DT（CANN 9.3.0）上证明：结合运行时融合投影联合共享缩放校准、Loader `uint8` 零二次量化直拼、变精度余量输出 MSE 静态激活校准、上游尾数保护的全 MLP 闭环 SwiGLU 均衡、架构感知的注意力边界以及 21 个融合 TileLang/AscendC 核，可在单标量逐张量量化框架下取得全面领先 `MXFP8 (1×128)` 的实际部署权重、激活与输出 SQNR，在全三阶段量化下保持优异开环保真度（相对 BF16 余弦相似度达 `0.99983` 与 `0.97082`），并持续取得端到端延迟（`-6.3%` 至 `-14.6%`）与闭环吞吐（`+16.9%` 至 `+17.2%`）优势（相对 `BF16` 延迟降 `-24.1%` 至 `-32.8%`、吞吐升 `+40.2%` 至 `+75.4%`），同时保持代码实现简洁且与 CUDA/NV 路径完全隔离。在此基线之上，`ascend:dataflow` 进一步引入耦合 `__mix__(1, 2)` `L0C -> UB` HiF8 SuperKernel（`hf8_identity_mlp_chain`、`hf8_post_attn_mlp_norm`、`hf8_gated_post_attn_mlp`）、双层 `128 MiB` L2 驱逐分级与动态 `AIC / AIV` 核重配置，将稳态设备核启动数再减 `-35.4%` 至 `-46.7%`，并将单请求 DVPP P50 推至 `28.19 ms`（`WALL-OSS-0.5`）与 `16.96 ms`（`WALL-OSS-1.0-Nano`）；详见 [昇腾 950DT 数据流报告](ascend950dt_dataflow.zh-CN.md)、[昇腾 950DT HiF8 指南](hif8.zh-CN.md) 与 [昇腾 950DT 使用指南](ascend950dt.zh-CN.md)。
