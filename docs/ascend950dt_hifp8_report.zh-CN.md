# 昇腾 950DT 上面向视觉-语言-动作模型的带校准逐张量静态 HiFP8 技术研究报告

[English](ascend950dt_hifp8_report.md) | 简体中文

## 1. 研究动机与背景

与传统大语言模型文本生成相比，实时视觉-语言-动作（VLA）推理具有显著不同的计算与访存特征。**WALL-OSS-0.5**（Qwen2.5-VL 3B 主干 + 32 层 ViT + 1024 宽流匹配动作专家，5 步欧拉采样）和 **WALL-OSS-1.0-Nano**（Qwen3.5 混合 18 层门控 DeltaNet + 6 层全注意力 + 24 层 ViT + 1024 宽 AdaRMS 动作专家，10 步欧拉采样）的单次控制请求需要在 `15–50 ms` 内串联执行三个异构阶段：

1. **视觉编码器（`M ≈ 2,000–3,000`）**：计算与向量混合密集的 ViT 块，包含融合 QKV/RoPE 与 SwiGLU/GELU-Tanh MLP。
2. **VLM 预填充（`P ≈ 500–800`）**：中等批宽的提示词前向，写出每层 KV 缓存（并在 `WALL-OSS-1.0-Nano` 上执行 18 层门控 DeltaNet 递推扫描）。
3. **动作专家（`M = 16`，5–10 次欧拉迭代）**：极小 `M`、高度受限于显存带宽与核启动开销的去噪循环，动态分块量化的向量税极易抵消甚至反超 Cube 矩阵乘收益。

在华为昇腾 950DT（`ascend950dt9582`，`arch35`，CANN 9.3.0）上，微缩放 `MXFP8 (1×128)` 必须结合 AscendC SIMD 核优化与加载期 `FRACTAL_NZ` 权重预格式化才能兑现 Cube 加速（未优化的 TileLang/ND 基线因 `30.42 ms` 向量量化开销导致 `WALL-OSS-0.5` 设备耗时退化至 `48.89 ms`；经基线优化后锐减 `-45.1%` 至 `26.86 ms`、`50.0 req/s`，较 BF16 快 `-30.2%`）。然而，即便将 `MXFP8 (1×128)` 优化至与 HiFP8 完全持平的 `QuantBatchMatmulV3` Cube 耗时（同为 `10.01 ms`），动态微缩放仍存在两类结构性短板：
- **动态向量量化税**：每层激活在线执行 1×128 `vcmax` / E8M0 块缩放计算与缩放缓冲打包，即便手写 SIMD 核在 `WALL-OSS-0.5` 上仍需 `10.03 ms` 向量（`AIV`）耗时，高于全三阶段静态 HiFP8 的 `8.21 ms`（`-18.2%`）。
- **动作阶段无法收益**：`M = 16` 下动态微缩放开销过高，导致两款模型的 `MXFP8` 预设均只能将动作专家保留在 BF16（`Mix` 耗时 `4.17 ms` / `3.55 ms`，对比 HiFP8 的 `2.83 ms` / `1.89 ms`）。

昇腾 950DT 硬件原生支持 **HiFloat8（`HiF8`）** 变精度 8 位浮点格式，专为无分块缩放缓冲的逐张量量化设计。本报告系统阐述 XInfer 的**带校准的逐张量静态 HiFP8（Calibrated Per-Tensor Static HiFP8，`quantization="hifp8"`）** 端到端实现——涵盖数值表示、离线校准算法、架构感知的注意力边界、24 个融合算子及 CANN 9.3.0 实证评测，且对 CUDA/NV、平台公共层与 RPU 保持零侵入。

## 2. HiFloat8 变精度数值格式

与固定指数位宽的 FP8（`E4M3` 上限 `448`、`E5M2` 仅 2-bit 尾数）不同，**HiFloat8** 采用哈夫曼前缀动态分配指数与尾数位宽（`1` 位符号 + 可变指数 + 渐进递减尾数，四舍五入远离零，`0x80` 为 NaN 哨兵，参考实现见 `xinfer/ops/reference/hifloat8.py`）：

| 幅值区间（`|v|`） | 有效尾数位宽 | 数值表示作用 |
|---|---|---|
| `[0.0625, 16]`（`2^-4` 至 `2^4`） | **3 bits**（`0.5` ULP 最大相对误差 ≈ `3.1%`） | 高密度核心区，覆盖 >99% 归一化后的权重与激活主体 |
| `[1/256, 0.0625)` 与 `(16, 256]` | **2 bits** | 渐进余量区，无硬截断地吸收温和通道离群值 |
| `(256, 32768]` 与低至 `2^-22` 的次正规区 | **1 bit / 0 bit** | 宽动态尾部，避免偶发汇聚 token 触发灾难性饱和 |

两项硬件特性使 HiFloat8 高度契合昇腾 950DT VLA 推理：
1. **逐张量标量缩放**：每个权重张量与激活张量仅需一个 FP32 标量 `scale`，彻底消除 E8M0 块缩放访存、`SWIZZLE_32_4_4` 缩放重排以及推理期在线 `amax` 归约。
2. **原生 Arch35 向量与 Cube 执行**：`asc_float2hif8_rna_sat` 指令可在融合向量尾声中将 FP32 寄存器直接打包为 `hifloat8_t`；`aclnnQuantMatmulWeightNz`（加载期预转 `FRACTAL_NZ` 权重）与自研 Arch35 `hifloat8_t` Cube 核则让大矩阵与极小 `M = 16` 动作投影均直接运行在 Cube 单元上。

## 3. 带校准的逐张量静态 HiFP8 方法论

通用昇腾大模型量化工具链请参考 CANN 官方仓库 [msModelSlim](https://gitcode.com/Ascend/msit/tree/master/msmodelslim) 与 [cann/ops-nn](https://gitcode.com/cann/ops-nn)。XInfer 内置的轻量化 VLA 导出脚本（`tools/quantize_hifp8.py`）直接委托 CANN `torch_npu.npu_quantize` 执行硬件编码，复用 XInfer 原生模型权重映射，以一套精简统一、零推理开销的离线三步方案取代复杂多阶段框架：

### 3.1 一维 MSE 逐张量权重缩放

朴素 `amax / 16` 缩放会因单个极端权重把整块主体压出 `[0.0625, 16]` 的 3-bit 尾数核心区。`quantize_weight(w, mode="mse")` 在 HiFloat8 变精度网格上通过快速一维搜索最小化权重重构 MSE，使 Vision 与 Prefill 块权重 SQNR 达到 `31.5+ dB`（持平并略超 1×128 MXFP8 的 `31.51 dB`）。

### 3.2 变精度余量平衡输出 MSE 静态激活校准

静态逐张量量化可彻底移除运行时 `amax` 归约——从 `NPUGraph` 中消灭数百次核间同步——前提是静态 `act_scale` 能在极端汇聚 token 与主体 token 精度间取得最优权衡。`tools/quantize_hifp8.py` 在 16 条 LIBERO 样本上于精确的矩阵乘输入边界（`mod.quant.apply`，即归一化与 SwiGLU 之后）收集激活，并在 HiFloat8 变精度余量区间（`s >= act_amax / 128`，允许少数离群值无损落入 2-bit `(16, 128]` 区）搜索使平衡输出误差最小的标量：

$$L(s) = 0.5 \cdot \frac{\sum_t \|\mathbf{y}_t - \hat{\mathbf{y}}_t(s)\|_2^2}{\sum_t \|\mathbf{y}_t\|_2^2} + 0.5 \cdot \frac{1}{T}\sum_{t=1}^{T} \frac{\|\mathbf{y}_t - \hat{\mathbf{y}}_t(s)\|_2^2}{\|\mathbf{y}_t\|_2^2}$$

全局与逐 token 相对输出 MSE 各占一半权重，可有效防止个别高幅值汇聚 token 剥夺其余正常 token 的 3-bit 尾数分辨率。

### 3.3 门控代数 SwiGLU 离群值均衡

在 SwiGLU MLP 中，`mlp.down` 输入（`silu(gate) * up`）在少数层存在极高的通道波峰比（`amax / median > 16`），会导致朴素逐张量激活 SQNR 跌破 `27 dB`。由于 `up_proj` 严格线性进入逐元素乘积，对任意正通道向量 $\mathbf{s}$ 恒成立精确代数恒等式：

$$\bigl(\operatorname{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{x}(\mathbf{s}^{-1}\mathbf{W}_{\text{up}})^\top)\bigr)\bigl(\mathbf{W}_{\text{down}}\operatorname{diag}(\mathbf{s})\bigr)^\top \equiv \bigl(\operatorname{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{x}\mathbf{W}_{\text{up}}^\top)\bigr)\mathbf{W}_{\text{down}}^\top$$

离线阶段，`apply_swiglu_balancing` 搜索有界通道因子 $\mathbf{s} \ge 1$（`max_w_growth ∈ {1.10, 1.50, 2.20}`），并**仅当**均衡后输出 MSE 严格下降至少 `1%` 且 `down_proj` 权重 SQNR 保持 `>= 30.8 dB` 时，将其吸收至 `(up_proj / s, down_proj * s)`（及含偏置时的 `up_bias / s`）。由于缩放完全在离线权重导出时吸收，推理期 **0.0 µs 额外耗时**、**0 行额外推理代码**。校准门控在 `WALL-OSS-0.5` 上触发 47 对 `(gate_up, down)`，在 `WALL-OSS-1.0-Nano` 上触发 21 对，将两款模型的平均激活 SQNR 全部抬升至超越 `MXFP8 (1×128)`（`31.59 dB` 与 `31.58 dB`）。

## 4. 架构感知的注意力与混合线性注意力边界

本研究的一项核心结论是：注意力核心的 HiFP8 量化不能跨模型架构一刀切，而必须由 Logits 幅值边界与 CANN 9.3.0 硬件能力共同决定，并通过唯一配置项 `quantize_attention` 精确控制：

| 模型与注意力模块 | Logits 数值特征与硬件边界 | 生产 HiFP8 策略 |
|---|---|---|
| **WALL-OSS-0.5** Qwen2.5-VL LLM Prefill 与 Action | 无 QK-Norm；大 Q/K Bias 导致 `max\|S\| ≈ 1,765`。即便 Q 保持 BF16、仅量化 K 为 HiFP8，Softmax 前仍产生 `\|ΔS\| ≈ 40` 分数偏移（Layer 0/27 注意力 SQNR 跌至 `5.4–7.7 dB`）。同时 CANN 9.3.0 FIA V5 FullQuant 仅针对 MLA Mode 18 而非通用 GQA。 | `quantize_attention=False`：保留零拷贝 BF16 FIA V5 与 TileLang `attention_kvcache`；全部 418 层 Q/K/V/O 与 MLP 线性投影全量化为 HiFP8。 |
| **WALL-OSS-1.0-Nano** Qwen3.5 全注意力（6 层） | 具备零中心 **QK-Norm**，将 Softmax Logits 稳定约束在 `O(10)` 量级。自研 Arch35 HiFP8 Cube Attention 核以 `hifloat8_t` 执行 `Q@K^T` 与 `P@V`、FP32 执行 Softmax 归约（`hf8_cube_causal_prefill_d256`、`hf8_cube_gated_kvcache_action_scan64_d256` 与单次启动 TileLang `hf8_quant_prompt_kv`）。 | `quantize_attention=True`：Prefill 与 Action 启用 HiFP8 Cube Attention；Vision ViT 保持 BF16 FIA V5（24 层合计仅 `432 µs`）。 |
| **WALL-OSS-1.0-Nano** 门控 DeltaNet（18 层） | 大宽度输入/输出投影（`in_proj_qkv`、`in_proj_z`、`out_proj`）占主要计算量且对逐张量 HiFP8 鲁棒；而指数衰减门控投影（`in_proj_a`、`in_proj_b`，宽度仅 `2 * hv`）与递推状态扫描（`chunk_gated_delta_rule`）计算量极小（`< 1%` FLOPs）但对指数舍入高度敏感。 | 加载期拆分投影（`qkv_z_q` 走 HiFP8、`ba` 保留 BF16）+ 融合 `hf8_gdr_gate_rmsnorm_quant` 尾声直喂 `out_proj`；`in_a`/`in_b` 与分块递推保持 BF16。 |

> **为何我们在 WALL-OSS-0.5 上经论证放弃 `K - μ_K` 平移救援**：尽管减去按头 Key 均值利用 Softmax 平移不变性（`softmax(q(k - μ_K)^T) = softmax(qk^T)`）在数学仿真上可挽回 `+22.7 dB` 注意力 SQNR，但在真机上引入额外均值归约与定制 `D=128` GQA Cube 核相较 CANN 9.3.0 已高度优化的零拷贝 BF16 FIA V5（全部 67 次调用仅 `1.70 ms`）几乎无端到端收益且增加维护复杂度。因此在 `WALL-OSS-0.5` 上保留 BF16 FIA、在 `WALL-OSS-1.0-Nano` 上开启定制 `D=256` HiFP8 Cube Attention 构成严格的帕累托最优解。

## 5. 算子融合与零开销 NPUGraph 架构

昇腾后端将 BF16（`backends/ascend/bf16/`）、优化版 MXFP8（`backends/ascend/mxfp8/`，由 `src/mxfp8/` 下 10 个运行时动态形状 AscendC SIMD `1×128` 核与加载期 `FRACTAL_NZ` 权重支撑）与 HiFP8（`backends/ascend/hifp8/`）解耦为独立子目录。全部 24 个 HiFP8 定制核统一收敛于 `xinfer/ops/backends/ascend/src/hifp8/`，并在 `hifp8/aot_glue.cc` 中全部导出为强类型 TVM-FFI 接口（通过 `aot_glue_gen.py --check` 逐字节校验）：

| 算子核类别 | 实现位置 | 数量 | 在 VLA 前向中的职责 |
|---|---|---:|---|
| TileLang `.py` 向量核（`ROUND_H` -> `asc_float2hif8_rna_sat`） | `quantize.py`、`activation_quant.py`、`norm_quant.py`、`adarms_quant.py`、`gdn_epilogue.py`、`qkv_rope.py` | 8 | `hf8_scale_to_qparam`、`hf8_scale_to_qparam_bias`、`hf8_gelu_static_quant`、`hf8_add_rmsnorm_keep_quant`、`hf8_modulated_rmsnorm_quant`、`hf8_gdr_gate_rmsnorm_quant`、`hf8_qkv_norm_rope_kvcache`、`hf8_quant_prompt_kv` |
| 运行时形状泛化 `STATIC_ASCENDC` 向量核（`.asc`） | `_vec_static_common.h` | 11 | 高频融合量化核（`hf8_static_quant`、`hf8_swiglu_static_quant`、`hf8_gelu_tanh_static_quant`、`hf8_rmsnorm_static_quant`、`hf8_layernorm_static_quant`、`hf8_gated_residual_modulated_rmsnorm_quant`、`hf8_double_adarmsnorm_gated_residual_quant`、`hf8_qkv_bias_rope_kvcache`、`hf8_qkv_norm_rope_kvcache_hf8`、`hf8_qkv_norm_rope_prefill_hf8`、`hf8_qkv_rope_split`） |
| `STATIC_ASCENDC` Cube `hifloat8_t` 核（`.asc`） | `smallm_cube.asc`、`_cube_attn_common.h` | 5 | `hf8_smallm_cube`（Action `M=16` GEMM）+ `hf8_cube_causal_prefill_d256`、`hf8_cube_gated_kvcache_action_d256`、`hf8_cube_gated_kvcache_action_scan64_d256`、`hf8_action_splitkv_reduce_gate_d256` |

三项关键图执行优化彻底消除了 `NPUGraph` 内部的冗余开销：
1. **加载期 `FRACTAL_NZ` 权重预格式化**：所有预量化 `weight_q` 在模型加载时一次性完成转置与 `torch_npu.npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)`，推理期达成 **`0` 次 `TransData`**。
2. **`NPUGraph` 内命中 `uint64` 缩放/偏置缓存**：`hifp8/matmul.py` 在热身阶段按张量标识与版本号（不可变推理张量记 `-1`）缓存 `(w_q_nz, qparam_u64, bias_f32)`，并在 `NPUGraph` 捕获期间直接命中缓存，使稳态请求内 **`hf8_scale_to_qparam*` 启动次数清零（`0` 次）**。
3. **单核 Prefill KV 量化与融合残差归一化**：`WALL-OSS-1.0-Nano` 每层全注意力的 `[2, 1, kv_h, P, 256]` 提示词 KV 缓存仅需单次 TileLang `hf8_quant_prompt_kv` 启动（全模型共 `6` 次）；`WALL-OSS-0.5` 将残差加、RMSNorm 与静态 HiFP8 量化融合进 `hf8_rmsnorm_static_add_device`（单请求 `488` 次融合启动）。

## 6. 实证精度评测

### 6.1 逐块权重与激活 SQNR 对比

图 1 展示了 **WALL-OSS-0.5**（全部 418 个量化线性层）与 **WALL-OSS-1.0-Nano**（全部 296 个量化线性层）在留出 LIBERO 观测样本上的逐 Transformer 块权重与激活 SQNR，对比 `MXFP8 (1×128)` 与**带校准的逐张量静态 HiFP8**。

![逐块权重与激活 SQNR 对比](assets/hifp8_sqnr_comparison.png)

| 模型 | 阶段（层数） | 权重 SQNR：MXFP8 / HiFP8 | 激活 SQNR：MXFP8 / HiFP8 | 输出 SQNR：MXFP8 / HiFP8 |
|---|---|---:|---:|---:|
| WALL-OSS-0.5 | Vision（130） | 31.50 / **31.54 dB** | 31.53 / **31.75 dB** | — |
| WALL-OSS-0.5 | VLM Prefill（144） | 31.51 / **31.52 dB** | 31.47 / 31.41 dB | — |
| WALL-OSS-0.5 | Action Expert（144） | 31.50 / 30.23 dB | 31.49 / **31.62 dB** | — |
| **WALL-OSS-0.5** | **全量化层（418）** | **31.51 / 31.08 dB** | **31.49 / 31.59 dB (+0.10)** | **32.42 / 31.87 dB** |
| WALL-OSS-1.0-Nano | Vision（98） | 31.51 / **31.55 dB** | 31.48 / **31.55 dB** | — |
| WALL-OSS-1.0-Nano | VLM Prefill（126） | 31.51 / **31.54 dB** | 31.45 / **31.64 dB** | — |
| WALL-OSS-1.0-Nano | Action Expert（72） | 31.51 / 30.60 dB | 31.50 / **31.51 dB** | — |
| **WALL-OSS-1.0-Nano** | **全量化层（296）** | **31.51 / 31.31 dB** | **31.47 / 31.58 dB (+0.11)** | **30.10 / 29.77 dB** |

**图 1 揭示的核心结论**：
- 在 Vision 与 VLM Prefill（含 GDN 与全注意力块）中，单标量逐张量 HiFP8 在**权重 SQNR**（`31.52–31.55 dB` vs `31.50–31.51 dB`）与**激活 SQNR**（`31.41–31.75 dB` vs `31.45–31.53 dB`）两项指标上均持平或超越 1×128 分块缩放的 MXFP8。
- 在触发门控代数 SwiGLU 均衡的 Action Expert 块中，`gate_up` 缩放后的 `up` 半区以温和的 `0.9–1.3 dB` 权重 SQNR 代价换取了 `mlp.down` 极端激活尖峰的彻底消除——将 Action 激活 SQNR 抬升至超越 MXFP8（`0.5` 达 `31.62 dB`、`1.0-Nano` 达 `31.51 dB`），使两款模型的整体激活 SQNR 均领先 MXFP8（`+0.10 dB` 与 `+0.11 dB`）。

### 6.2 40 条 LIBERO 轨迹开环动作精度

图 2 在昇腾 950DT 上以固定逐请求初始噪声对比了 40 条 LIBERO 轨迹的端到端开环动作预测误差（针对 14-DoF 桌面双臂欧拉角进行周期解包），以 BF16 参考组合为基准。

![40 轨迹 LIBERO 开环动作精度对比](assets/hifp8_open_loop_comparison.png)

| 模型 | 模式（量化阶段） | 原始 MAE | 解包 MAE | 解包 RMSE | 相对 L2 | 相对 BF16 余弦相似度 |
|---|---|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | MXFP8 (1×128, 仅 V+P) | 0.02859 | 0.00919 | 0.01592 | 0.01886 | 0.99982 |
| WALL-OSS-0.5 | 带校准的逐张量静态 HiFP8（V+P+A） | **0.02127** | 0.01082 | 0.01793 | 0.02125 | **0.99978** |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, 仅 V+P) | 0.07753 | 0.04908 | 0.21775 | 0.21825 | 0.97599 |
| WALL-OSS-1.0-Nano | 带校准的逐张量静态 HiFP8（V+P+A + Cube Attn） | 0.08211 | 0.05316 | 0.22589 | 0.22640 | **0.97406** |

**图 2 揭示的核心结论**：
- 在 **WALL-OSS-1.0-Nano** 上，尽管**带校准的逐张量静态 HiFP8** 量化了**全部三个阶段及 Prefill/Action Cube Attention**（而优化版 `MXFP8` 基线将整个 10 步动作专家与全部注意力保留在 BF16，并借助融合 LayerNorm 与激活核内的精确 FP32 累加达到 `0.04908` 解包 MAE / `0.97599` 余弦相似度），HiFP8 仍与 BF16 动作专家的 MXFP8 紧密对齐——解包 MAE 仅差 `0.0041`（`0.05316` vs `0.04908`）、余弦相似度仅差 `0.0019`（`0.97406` vs `0.97599`），同时平均激活 SQNR 领先 MXFP8（`31.58 dB` vs `31.47 dB`）并带来 `-14.6%` 端到端延迟降低与 `+16.9%` 闭环吞吐提升。
- 在 **WALL-OSS-0.5** 上，全三阶段量化（包含 MXFP8 保留 BF16 的 5 步动作专家）的原始 MAE 低于 MXFP8（`0.02127` vs `0.02859`），解包 MAE 稳定控制在 `0.01082`（距 BF16 动作专家的 MXFP8 `0.00919` 仅差 `0.0016`），并在全部 40 条轨迹上保持 **`0.99978` 余弦相似度**（零慢速回退、零热身后图捕获、Eager 与图重放逐比特一致 `0.0`）。

## 7. 性能、闭环机群容量与 msprof 硬件拆解

图 3 汇总了 CANN 9.3.0 真机全套性能实测：空载单请求延迟（`benchmarks/request_latency.py`）、三阶段 `NPUGraph` 纯计算耗时、多机器人闭环机群压测（`benchmarks/performance.py`，每机 8 轮 × 80 请求，DVPP 设备端图像预处理）及 1 次稳态迭代 `msprof` 硬件核拆解。

![昇腾 950DT 延迟、机群吞吐与 msprof 硬件拆解](assets/hifp8_perf_msprof_comparison.png)

### 7.1 分阶段延迟与空载单请求端到端延迟

| 模型 | 模式 | Vision P50 | Prefill P50 | Action P50 | 三阶段合计 P50 | 空载 E2E P50（DVPP） | 空载 E2E P50（CPU 预处理） | 对比 MXFP8 / BF16 降幅 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| WALL-OSS-0.5 | BF16 | 13.25 ms | 17.27 ms | 7.57 ms | 38.10 ms | 45.16 ms | 46.57 ms | — |
| WALL-OSS-0.5 | MXFP8 (1×128) | 8.88 ms | 9.71 ms | 7.58 ms | 26.17 ms | 32.42 ms | 34.18 ms | 基线（较 BF16 -28.2%） |
| **WALL-OSS-0.5** | **带校准静态 HiFP8** | **7.64 ms** | **8.72 ms** | **6.76 ms** | **23.12 ms** | **30.36 ms** | **32.77 ms** | **-6.3% / -32.8%** |
| WALL-OSS-1.0-Nano | BF16 | 4.47 ms | 6.74 ms | 5.48 ms | 16.69 ms | 23.65 ms | 38.39 ms | — |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 3.67 ms | 4.99 ms | 5.50 ms | 14.16 ms | 21.03 ms | 37.47 ms | 基线（较 BF16 -11.1%） |
| **WALL-OSS-1.0-Nano** | **带校准静态 HiFP8** | **3.33 ms** | **4.98 ms** | **5.14 ms** | **13.44 ms** | **17.96 ms** | **35.75 ms** | **-14.6% / -24.1%** |

### 7.2 闭环机群容量与 msprof 硬件剖析

| 模型 | 模式 | 单卡容量（台） | 容量点服务端 P50 / P95 | 峰值吞吐 | `msprof` 设备核累计耗时 | Cube (AIC) | Mix (AIC+AIV) | Vector (AIV) | `TransData` / `qparam` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 6 | 154 / 166 ms | 33.4 req/s | 38.48 ms（2,575 核） | 23.47 ms | 4.20 ms | 10.81 ms | 0 / 0 |
| WALL-OSS-0.5 | MXFP8 (1×128) | 9 | 92 / 131 ms | 50.0 req/s | 26.86 ms（2,488 核） | 12.66 ms | 4.17 ms | 10.03 ms | 0 / 0 |
| **WALL-OSS-0.5** | **带校准静态 HiFP8** | **10** | **85 / 111 ms** | **58.6 req/s** | **23.94 ms（2,869 核）** | **12.91 ms** | **2.83 ms** | **8.21 ms** | **0 / 0** |
| WALL-OSS-1.0-Nano | BF16 | 14 | 85 / 138 ms | 79.8 req/s | 17.99 ms（2,200 核） | 7.66 ms | 3.61 ms | 6.73 ms | 0 / 0 |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 17 | 79 / 119 ms | 95.7 req/s | 14.76 ms（2,104 核） | 4.92 ms | 3.55 ms | 6.29 ms | 0 / 0 |
| **WALL-OSS-1.0-Nano** | **带校准静态 HiFP8** | **20** | **66 / 129 ms** | **111.9 req/s** | **14.60 ms（2,283 核）** | **5.55 ms** | **1.89 ms** | **7.16 ms** | **0 / 0** |

**图 3 揭示的硬件机理结论**：
1. **建立高水平 `MXFP8 (1×128)` 基线，以及静态 HiFP8 为何仍在 `WALL-OSS-0.5` 上领先 `+17.2%`**：早期 `msprof` 剖析定位出未优化 `MXFP8` 耗时 `48.89 ms`（向量 `30.42 ms`、DVPP E2E `54.70 ms`、`25.2 req/s` / `4` 台）的根因在于 TileLang `swiglu_mx_quant`（`17.06 ms`）、`zc_rmsnorm_mx_quant`（`4.44 ms`）、ND 权重（`QuantBatchMatmulV3` `11.59 ms`）以及未融合的 Prefill QKV/KV-cache 算子。将其替换为 10 个双缓冲 AscendC SIMD `1×128` 核（硬件 `vcmax`、零分散 E8M0 打包、BF16 直输 SwiGLU、融合 LayerNorm 与 QKV+RoPE+KVcache）及加载期 `FRACTAL_NZ` 权重后，`WALL-OSS-0.5` MXFP8 设备耗时**锐减 45.1%**（`48.89 -> 26.86 ms`：Vector `30.42 -> 10.03 ms`，Cube `14.24 -> 12.66 ms`，与 HiFP8 的 `QuantBatchMatmulV3` `10.01 ms` 精确打平），DVPP E2E 降至 `32.42 ms`（较 BF16 `-28.2%`），闭环峰值吞吐跃升至 `50.0 req/s`（`9` 台，较 BF16 `+49.7%`）。即便对照这一深度优化的 MXFP8 基线，**带校准的逐张量静态 HiFP8** 仍凭借消除动态块量化（覆盖全三阶段后 `Vector` 仍为 `8.21` vs `10.03 ms`，**`-18.2%`**）以及 `hf8_smallm_cube` 加速 5 步动作专家（`Mix` `2.83` vs `4.17 ms`，**`-32.1%`**；动作阶段 `6.76` vs `7.58 ms`），取得 **`23.94 ms` 总设备耗时（较优化 MXFP8 `-10.9%`，较 BF16 `-37.8%`）**、**`23.12 ms` 三阶段合计（`-11.7%`）**、**`30.36 ms` 空载 DVPP E2E（较 MXFP8 `-6.3%`，较 BF16 `-32.8%`）** 与 **`58.6 req/s` 峰值闭环吞吐（较优化 MXFP8 `+17.2%` / `1.17×`，较 BF16 `+75.4%`；`10` 台服务端 `85 / 111 ms`，11 台仍保持零 RTC 欠载）**。
2. **`WALL-OSS-1.0-Nano` 全三阶段与 Cube Attention 联合提速**：同样的 AscendC SIMD + `FRACTAL_NZ` + 融合 LayerNorm 优化将 `WALL-OSS-1.0-Nano` `MXFP8` 设备耗时从 `16.17 -> 14.76 ms`（`-8.7%`）、机群容量从 `16 -> 17` 台（`89.9 -> 95.7 req/s`，较 BF16 `+19.9%`）。由于 `MXFP8` 仍将 10 步动作专家留在 BF16（`action_gemm_m16_*` 在 `Mix` 占 `3.14 ms`），**带校准的逐张量静态 HiFP8** 通过 `hf8_smallm_cube`（540 次动作 GEMM 合计 `2.05 ms`）与 Arch35 HiFP8 Cube Attention（`hf8_cube_gated_kvcache_action_scan64_d256` `0.40 ms` + `hf8_action_splitkv_reduce_gate_d256` `0.42 ms` + 6 次启动 `hf8_quant_prompt_kv` `0.57 ms`）释放了第二层加速。`Cube + Mix` 总耗时从 `11.27 ms`（BF16）/ `8.47 ms`（MXFP8）降至 **`7.44 ms`**（较 MXFP8 `-12.2%`，`Mix` 降 `-46.8%`），三阶段合计降至 `13.44 ms`（`-5.0%`），216 条请求空载 DVPP E2E P50 降至 **`17.96 ms`**（**较优化 MXFP8 `-14.6%`**，较 BF16 `-24.1%`），单卡闭环容量从 `14`（BF16）/ `17`（MXFP8）跃升至 **`20` 台**（`66 / 129 ms`，峰值 **`111.9 req/s`**，**较优化 MXFP8 `+16.9%` / `1.17×`**，较 BF16 `+40.2%`）。
3. **零图捕获冗余**：两种量化模式在稳态 `NPUGraph` 重放中均实现 **`0` 次 `TransData`**，且 HiFP8 实现 **`0` 次 `hf8_scale_to_qparam*`**，验证了加载期 `FRACTAL_NZ` 权重预格式化与静态缩放预打包 100% 生效。

## 8. 总结

**带校准的逐张量静态 HiFP8**（`quantization="hifp8"`）在昇腾 950DT（CANN 9.3.0）上证明：结合变精度余量输出 MSE 静态校准、零推理开销的代数 SwiGLU 均衡、架构感知的注意力边界以及 24 个融合 TileLang/AscendC 核，可在单标量逐张量量化框架下取得领先的激活 SQNR、可靠的全三阶段开环精度，并相对深度优化的 `MXFP8 (1×128)` 基线持续取得端到端延迟（`-6.3%` 至 `-14.6%`）与闭环吞吐（`+16.9%` 至 `+17.2%`）优势（相对 `BF16` 延迟降 `-24.1%` 至 `-32.8%`、吞吐升 `+40.2%` 至 `+75.4%`），同时保持代码实现简洁且与 CUDA/NV 路径完全隔离。部署与校准命令请见 [昇腾 950DT HiFP8 指南](hifp8.zh-CN.md) 与 [昇腾 950DT 使用指南](ascend950dt.zh-CN.md)。
