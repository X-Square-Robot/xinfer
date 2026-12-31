# 昇腾 950DT HiF8 指南

[English](hif8.md) | 简体中文

XInfer 在华为昇腾 950DT（`ascend950dt9582`，CANN 9.3.0）上为 **WALL-OSS-0.5** 和 **WALL-OSS-1.0-Nano** 提供 **带校准的逐张量静态 HiF8（Calibrated Per-Tensor Static HiF8）** 推理支持（`quantization="hif8"`），对 CUDA/NV、平台公共层与 RPU 代码路径零侵入。完整的数值机理分析、算子融合设计、耦合 `__mix__(1, 2)` `L0C -> UB` SuperKernel 管线与实测数据详见 [昇腾 950DT HiF8 技术研究报告](ascend950dt_hif8_report.zh-CN.md) 与 [昇腾 950DT 数据流报告](ascend950dt_dataflow.zh-CN.md)。

## 概述

昇腾 950DT（`arch35`）硬件原生支持 **HiFloat8（`HiF8`）** 变精度 8 位浮点格式，其动态范围覆盖 `[-32768, 32768]`，并在高密度核心区间 `[0.0625, 16]` 内保持 `3-bit` 尾数精度。由于单个逐张量 FP32 缩放因子即可覆盖整块矩阵、无需每块 E8M0 缩放缓冲，**带校准的逐张量静态 HiF8** 彻底消除了动态 `1×128` MXFP8 的向量量化瓶颈，并可覆盖 VLA 全部三个阶段（`vision`、`prefill` 与 `action`）。

| 维度 | WALL-OSS-0.5（`hif8`） | WALL-OSS-1.0-Nano（`hif8`） |
|---|---|---|
| 量化线性层数量 | 418（Vision ViT + Merger + VLM Prefill + Action Expert） | 296（Vision ViT + Merger + GDN `in_qkv`/`in_z`/`out_proj` + Full-Attn + Action Expert） |
| 注意力路径（`quantize_attention`） | `False`（保留零拷贝 BF16 FIA V5 与 `attention_kvcache`） | `True`（Prefill 与 Action 启用 Arch35 HiF8 Cube Attention；Vision 保持 BF16 FIA V5） |
| 保留高精度层 | `vision.patch_embed`、`embed_tokens`、`action_head`、归一化层 | `vision.patch_embed`、`embed_tokens`、GDN `in_a`/`in_b` 与递推扫描、AdaRMS `dense`、`flow_head`、归一化层 |
| 运行时融合共享缩放组 | 所有 QKV 投影在 safetensors 中已预融合（加载期 `0` 次二次量化） | 24 组 / 72 键（18 组 GDN `qkv_z` + 6 组 Prefill QKV + 6 组 Action QKV；Loader `uint8` 直拼重排） |
| 全 MLP 闭环 SwiGLU 均衡 | 35 对 `(gate_up, down)`（共 70 个均衡投影层） | 19 对 `(gate_up, down)`（共 38 个均衡投影层） |
| 昇腾 950DT 定制核 | `src/hif8/` 下 24 个融合核（7 个 TileLang `.py` + 10 个 Vector `.asc` + 4 个 Cube `.asc` + 3 个耦合 `__mix__(1, 2)` `L0C -> UB` SuperKernel `.asc`） | 共用同一 `xinfer_kernels_ascend.so` 构建产物（并复用 `mx_qkv_bias_rope_kvcache`） |

## 校准与权重导出

通用昇腾大模型后训练量化（PTQ）工作流请参考 CANN 官方量化与算子仓库：[msModelSlim](https://gitcode.com/Ascend/msit/tree/master/msmodelslim) 与 [cann/ops-nn](https://gitcode.com/cann/ops-nn)。XInfer 提供轻量化 VLA 导出脚本（`tools/quantize_hif8.py`），在 NPU 上直接委托 CANN `torch_npu.npu_quantize` 完成硬件 HiFloat8 编码，复用 XInfer 原生模型权重映射，并输出 schema-v1 `quantization_config.json` 与预量化 safetensors（包含 `weight_q`、标量 `[1]` `weight_scale` 与标量 `[1]` `act_scale`）。

离线校准收敛为单一默认流程，零新增命令行参数、零推理期开销（完整数学推导详见 [技术研究报告第 3 节](ascend950dt_hif8_report.zh-CN.md#3-带校准的逐张量静态-hif8-方法论)）：

**1. 一维 MSE 权重缩放与运行时融合投影联合校准**：对独立线性层在 $\alpha \in \mathrm{linspace}(0.40, 1.00, 31) \cdot \lVert\mathbf{W}\rVert_{\max} / 16$ 网格上求解 $s_w^\star = \arg\min_{s_w} \lVert\mathbf{W} - \widehat{\mathbf{W}}(s_w)\rVert_F^2$ ；对运行时融合为单次 GEMM 的兄弟分片 $(\mathbf{W}_1, \dots, \mathbf{W}_m)$ （`WALL-OSS-1.0-Nano` Prefill/Action QKV 与 GDN `in_proj_qkv` + `in_proj_z`），`solve_fused_group` 在拼接矩阵 $\mathbf{W}_{\mathrm{cat}} = [\mathbf{W}_1^\top, \dots, \mathbf{W}_m^\top]^\top$ 与 $\mathbf{X}\mathbf{W}_{\mathrm{cat}}^\top$ 上一次性联合求解统一共享的 $(s_w^\star, s_a^\star)$ 。利用共享标量缩放下逐元素量化与行拼接/置换算子 $\Pi$ 的可交换性：

$$
\Pi\bigl(Q_{\mathrm{HiF8}}(\mathbf{W}_1; s_w^\star),\, \dots,\, Q_{\mathrm{HiF8}}(\mathbf{W}_m; s_w^\star)\bigr) \equiv Q_{\mathrm{HiF8}}\bigl(\Pi(\mathbf{W}_1, \dots, \mathbf{W}_m);\, s_w^\star\bigr)
$$

`xinfer/loader/hif8.py` 在加载期直接拼接或按头重排 `uint8` 编码行（`torch.cat` / `q_k_v_gate`），**彻底消除二次量化舍入误差**。

**2. 变精度余量平衡输出 MSE 静态激活校准**：在 16 条代表性样本的归一化/SwiGLU 后矩阵乘输入边界收集激活 $\mathbf{X}$ ，在区间 $[s_{\mathrm{lo}}, s_{\max}]$ （满足 $s_{\mathrm{lo}} \ge a_{\max} / 128$ ，使不超过 $128\, s_a$ 的极少数尖峰无损落入 HiFloat8 的 2-bit `(16, 256]` 变精度余量带而零截断）的 24 个对数均匀网格点上，搜索最小化全局（`0.5`）与逐 token（`0.5`）平衡相对输出误差 $L_{\mathrm{rel}}\bigl(\mathbf{Y}_{\mathrm{ref}},\, \widehat{\mathbf{Y}}(s_a)\bigr)$ 的静态 `act_scale`。

**3. 上游尾数保护与全 MLP 闭环联合寻优的 SwiGLU 离群值均衡**：对高波峰比 `mlp.down` 输入（ $c_j = \max_t \lvert H_{\mathrm{raw}, t, j} \rvert$ ， $\max_j c_j / \mathrm{median}_{k \in \mathcal{J}_+}(c_k) > 16$ ），将 `gate_up -> SiLU * mul -> down` 作为一个耦合整体求解：

**（3a）上下游双重保护的通道缩放构造**：取目标阈值 $a_{\mathrm{target}} = \max\!\bigl(1.5 \cdot Q_{0.95}(\{c_k\}_{k \in \mathcal{J}_+}),\, 4.0 \cdot \mathrm{median}_{k \in \mathcal{J}_+}(c_k),\, 10^{-12}\bigr)$ ，同时施加下游 `down_proj` 列增长上限 $s_{\mathrm{dn}, j}^{\max}(\gamma) = \mathrm{clamp}\bigl(\gamma \lVert\mathbf{W}_{\mathrm{dn}}\rVert_{\max} / \lVert\mathbf{W}_{\mathrm{dn}, :, j}\rVert_\infty,\, 1,\, 32\bigr)$ 与上游 `gate_up` 3-bit 尾数保护上限 $s_{\mathrm{up}, j}^{\max}(0.25) = \mathrm{clamp}\bigl(\mathrm{RMS}(\mathbf{W}_{\mathrm{up}, j, :}) / (0.25\, s_{w,\mathrm{gate}}^\star),\, 1,\, 32\bigr)$ ，按 $s_j(\beta, \gamma) = \min\!\bigl(\max(c_j / a_{\mathrm{target}}, 1)^\beta,\, s_{\mathrm{dn}, j}^{\max}(\gamma),\, s_{\mathrm{up}, j}^{\max}(0.25)\bigr)$ （ $\beta \in \{0.50, 0.75\}$ ， $\gamma \in \{1.10, 1.50, 2.20\}$ ）构造候选因子——若尖峰源自 `gate_proj` 而 $\mathbf{W}_{\mathrm{up}, j, :}$ 本身偏小， $s_{\mathrm{up}, j}^{\max}$ 自动将 $s_j$ 限幅在 $1$ 附近，保护 `up_proj` 不跌出 3-bit 核心区。

**（3b）全 MLP 闭环联合寻优**：摒弃假想的 $\mathbf{H}_{\mathrm{raw}} \oslash \mathbf{s}^\top$ ，先在原始输入 $\mathbf{X}$ 上试量化 $\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}) = [\mathbf{W}_{\mathrm{gate}}^\top, (\mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\mathrm{up}})^\top]^\top$ ，重算真实量化 FP32 SwiGLU 激活 $\widehat{\mathbf{H}}(\mathbf{s}) = \mathrm{SiLU}(\widehat{\mathbf{G}}(\mathbf{s})) \odot \widehat{\mathbf{U}}(\mathbf{s})$ （在 NPU 上直接以 FP32 送入 `torch_npu.npu_quantize` 编码为 HiF8、跳过冗余的中间 BF16 舍入，与 `hf8_swiglu_static_quant` 融合核逐位一致），再直接用真实 $\widehat{\mathbf{H}}(\mathbf{s})$ 以原始 BF16 整块 MLP 输出 $\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}}$ 为目标校准 `down_proj` 的 $s_{a,\mathrm{dn}}^\star(\mathbf{s})$ ，在满足上下游权重 SQNR $\ge 30.8\text{ dB}$ 的可行候选集 $\mathcal{S}_{\mathrm{valid}} \subseteq \mathcal{S}$ 上按整块量化 MLP 总误差最小化决策：

$$
\begin{aligned}
\mathbf{s}_{\mathrm{cand}}^\star &= \arg\min_{\mathbf{s} \in \mathcal{S}_{\mathrm{valid}}} L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s})\bigr) \\
\mathbf{s}^\star &= \begin{cases} \mathbf{s}_{\mathrm{cand}}^\star, & \mathcal{S}_{\mathrm{valid}} \neq \emptyset \;\text{ 且 }\; L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s}_{\mathrm{cand}}^\star)\bigr) < 0.99 \cdot L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{1})\bigr) \\ \mathbf{1}, & \text{否则} \end{cases}
\end{aligned}
$$

仅当整块 MLP 输出损失严格下降 $\ge 1\%$ 且上下游权重均满足 SQNR $\ge 30.8\text{ dB}$ 时，才将 $(\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}^\star), \widetilde{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s}^\star))$ （及含偏置时的 $\mathbf{b}_{\mathrm{up}} \oslash \mathbf{s}^\star$ ）离线吸收进导出权重（无正收益则保持 $\mathbf{s}^\star = \mathbf{1}$ ）。

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh

# WALL-OSS-0.5（默认 quantize_attention=False）
python tools/quantize_hif8.py \
  --model wall-oss-0.5 \
  --checkpoint /path/to/wall-oss-0.5-bf16 \
  --output /path/to/wall-oss-0.5-hif8 \
  --requests /path/to/calibration_requests \
  --num-samples 16 --device npu:0

# WALL-OSS-1.0-Nano（默认 quantize_attention=True）
python tools/quantize_hif8.py \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/wall-oss-1.0-nano-bf16 \
  --output /path/to/wall-oss-1.0-nano-hif8 \
  --requests /path/to/calibration_requests \
  --num-samples 16 --device npu:0
```

**迁移说明：** 早期开发阶段使用 `quant_method="hifp8"` 导出的权重检查点现已被拒绝加载，必须使用 `tools/quantize_hif8.py` 重新导出，并在加载时使用规范预设 `hif8`（`quantization="hif8"`）。

## 服务部署与 Python 调用

推理配置统一使用标准参数 `quantization="hif8"`（同时向下兼容旧别名 `"hifloat8"`）。部署前请按 [昇腾 950DT 指南](ascend950dt.zh-CN.md#编译) 在 CANN 9.3.0 下构建 `xinfer_kernels_ascend.so`。

```bash
# WALL-OSS-1.0-Nano
source examples/ascend/wall_oss_1_0_nano_hif8.env
xinfer-serve --model wall-oss-1.0-nano --checkpoint /path/to/wall-oss-1.0-nano-hif8 \
  --device npu:0 --model-options "$ASCEND_MODEL_OPTIONS" \
  --warmup flow.msgpack rtc.msgpack --port 33985

# WALL-OSS-0.5
source examples/ascend/wall_oss_0_5_hif8.env
xinfer-serve --model wall-oss-0.5 --checkpoint /path/to/wall-oss-0.5-hif8 \
  --device npu:0 --model-options "$ASCEND_MODEL_OPTIONS" \
  --warmup flow.msgpack rtc.msgpack --port 33985
```

```python
from pathlib import Path

from xinfer import Policy
from xinfer.frontend.protocol import unpackb

observation = unpackb(Path("observation.msgpack").read_bytes())
policy = Policy(
    "wall-oss-1.0-nano",
    "/path/to/wall-oss-1.0-nano-hif8",
    device="npu:0",
    quantization="hif8",
    image_preprocess_device="gpu",
)
try:
    policy.warmup([observation])
    response = policy.infer(observation)
finally:
    policy.engine.shutdown()
```

`QuantConfig(options={"hif8": {...}})` 仅保留最小必要配置项：`quantize_attention`（`bool`）、`act_scales`（单测用内存字典）以及 `allow_cpu`（`bool`，仅用于 CPU 参考单测）；如需覆盖 `quantization_config.json`，请向 `Policy` / `from_checkpoint` 传入顶层 `quantization_config=...` 参数。

## 实测结果总览（昇腾 950DT，CANN 9.3.0）

以下数据均在昇腾 950DT（`ascend950dt9582`、CANN 9.3.0、PyTorch 2.10.0 与 `xinfer_kernels_ascend.so`）上启用 `image_preprocess_device="gpu"`（DVPP）实测获得，全程零慢速回退、热身后零新增图捕获，且 Eager 与 `NPUGraph` 重放逐比特一致（`max_abs_diff = 0.0`）。

| 模型 | 模式 | 三阶段纯计算 P50 | 空载单请求 P50（DVPP） | 机群容量 | 容量点服务端 P50 / P95 | 峰值吞吐 | 实际部署 W / Act / Out SQNR | 40 轨迹 LIBERO 解包 MAE / 余弦 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 38.10 ms | 45.16 ms | 6 台 | 154 / 166 ms | 33.4 req/s | — | 基线（0 / 1.00000） |
| WALL-OSS-0.5 | MXFP8 (1×128, V+P) | 26.17 ms | 32.42 ms | 9 台 | 92 / 131 ms | 50.0 req/s | 31.51 / 31.49 / 32.42 dB | 0.00919 / 0.99982 |
| WALL-OSS-0.5 | 带校准的逐张量静态 HiF8 | **23.12 ms** | **30.36 ms** | **10 台** | **85 / 111 ms** | **58.6 req/s** | **31.54 / 31.59 / 32.51 dB** | 0.00986 / **0.99983** |
| WALL-OSS-1.0-Nano | BF16 | 16.69 ms | 23.65 ms | 14 台 | 85 / 138 ms | 79.8 req/s | — | 基线（0 / 1.00000） |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, V+P) | 14.16 ms | 21.03 ms | 17 台 | 79 / 119 ms | 95.7 req/s | 31.51 / 31.47 / 30.10 dB | 0.04908 / 0.97599 |
| WALL-OSS-1.0-Nano | 带校准的逐张量静态 HiF8 | **13.44 ms** | **17.96 ms** | **20 台** | **66 / 129 ms** | **111.9 req/s** | **31.54 / 31.58 / 30.15 dB** | 0.05486 / 0.97082 |

- **WALL-OSS-0.5**：对照深度优化的 AscendC SIMD + `FRACTAL_NZ` `MXFP8 (1×128)` 基线（`32.42 ms` / `50.0 req/s` / `9` 台），带校准的逐张量静态 HiF8 将空载端到端 P50 延迟较 MXFP8 再降 **6.3%**（较 BF16 降 **32.8%**），闭环机群峰值吞吐较 MXFP8 提升 **+17.2%（1.17×）**（较 BF16 提升 **+75.4%**）、单卡容量扩展至 `10` 台（服务端 P50 仅 `85 ms`），实际部署权重（`31.54` vs `31.51 dB`）、激活（`31.59` vs `31.49 dB`）与输出（`32.51` vs `32.42 dB`）三项 SQNR 全部超越 MXFP8，且在全三阶段量化下于 40 条轨迹开环原始 MAE（`0.01821` vs `0.02859`，`-36.3%`）、解包 RMSE（`0.01537` vs `0.01592`）、相对 L2（`0.01821` vs `0.01886`）与动作余弦相似度（`0.99983` vs `0.99982`，解包 MAE `0.00986`）上反超保留 BF16 动作专家的 MXFP8。
- **WALL-OSS-1.0-Nano**：对照优化后的 `MXFP8 (1×128)` 基线（`21.03 ms` / `95.7 req/s` / `17` 台），带校准的逐张量静态 HiF8 将空载端到端 P50 延迟较 MXFP8 再降 **14.6%**（较 BF16 降 **24.1%**），闭环机群峰值吞吐较 MXFP8 提升 **+16.9%（1.17×）**（较 BF16 提升 **+40.2%**）、单卡容量扩展至 `20` 台（服务端 P50 仅 `66 ms`），实际部署权重（`31.54` vs `31.51 dB`）、激活（`31.58` vs `31.47 dB`）与输出（`30.15` vs `30.10 dB`）三项 SQNR 全部超越 MXFP8，且全三阶段 + Cube 注意力量化的开环精度与 BF16 动作专家的 MXFP8 紧密对齐（12-DoF 机械臂姿态 MAE `0.03128` vs `0.02952`；14-DoF 解包 MAE `0.05486` vs `0.04908`、余弦相似度 `0.97082` vs `0.97599`）。
