# 昇腾 950DT HiFP8 指南

[English](hifp8.md) | 简体中文

XInfer 在华为昇腾 950DT（`ascend950dt9582`，CANN 9.3.0）上为 **WALL-OSS-0.5** 和 **WALL-OSS-1.0-Nano** 提供 **带校准的逐张量静态 HiFP8（Calibrated Per-Tensor Static HiFP8）** 推理支持（`quantization="hifp8"`），对 CUDA/NV、平台公共层与 RPU 代码路径零侵入。完整的数值机理分析、算子融合设计与实测数据详见 [昇腾 950DT HiFP8 技术研究报告](ascend950dt_hifp8_report.zh-CN.md)。

## 概述

昇腾 950DT（`arch35`）硬件原生支持 **HiFloat8（`HiF8`）** 变精度 8 位浮点格式，其动态范围覆盖 `[-32768, 32768]`，并在高密度核心区间 `[0.0625, 16]` 内保持 `3-bit` 尾数精度。由于单个逐张量 FP32 缩放因子即可覆盖整块矩阵、无需每块 E8M0 缩放缓冲，**带校准的逐张量静态 HiFP8** 彻底消除了动态 `1×128` MXFP8 的向量量化瓶颈，并可覆盖 VLA 全部三个阶段（`vision`、`prefill` 与 `action`）。

| 维度 | WALL-OSS-0.5（`hifp8`） | WALL-OSS-1.0-Nano（`hifp8`） |
|---|---|---|
| 量化线性层数量 | 418（Vision ViT + Merger + VLM Prefill + Action Expert） | 296（Vision ViT + Merger + GDN `in_qkv`/`in_z`/`out_proj` + Full-Attn + Action Expert） |
| 注意力路径（`quantize_attention`） | `False`（保留零拷贝 BF16 FIA V5 与 `attention_kvcache`） | `True`（Prefill 与 Action 启用 Arch35 HiFP8 Cube Attention；Vision 保持 BF16 FIA V5） |
| 保留高精度层 | `vision.patch_embed`、`embed_tokens`、`action_head`、归一化层 | `vision.patch_embed`、`embed_tokens`、GDN `in_a`/`in_b` 与递推扫描、AdaRMS `dense`、`flow_head`、归一化层 |
| SwiGLU 代数通道均衡 | 47 对 `(gate_up, down)`（共 92 个均衡投影层） | 21 对 `(gate_up, down)`（共 42 个均衡投影层） |
| 昇腾 950DT 定制核 | `src/hifp8/` 下 23 个融合核（7 个 TileLang `.py` + 11 个 Vector `.asc` + 5 个 Cube `.asc`） | 共用同一 23 核 `xinfer_kernels_ascend.so` 构建产物 |

## 校准与权重导出

通用昇腾大模型后训练量化（PTQ）工作流请参考 CANN 官方量化与算子仓库：[msModelSlim](https://gitcode.com/Ascend/msit/tree/master/msmodelslim) 与 [cann/ops-nn](https://gitcode.com/cann/ops-nn)。XInfer 提供轻量化 VLA 导出脚本（`tools/quantize_hifp8.py`），在 NPU 上直接委托 CANN `torch_npu.npu_quantize` 完成硬件 HiFloat8 编码，复用 XInfer 原生模型权重映射，并输出 schema-v1 `quantization_config.json` 与预量化 safetensors（包含 `weight_q`、标量 `[1]` `weight_scale` 与标量 `[1]` `act_scale`）。

离线校准包含三个零推理开销的步骤：

1. **一维 MSE 逐张量权重缩放**：在 HiFloat8 变精度网格上最小化重构 MSE，求解每层标量 `weight_scale`。
2. **变精度余量平衡输出 MSE 静态激活校准**：在 16 条代表性样本（LIBERO 或桌面机器人请求）的归一化/SwiGLU 后矩阵乘输入边界收集激活，并在 HiFloat8 变精度余量区间（`s >= act_amax / 128`）内搜索最小化全局与逐 token 平衡输出相对 MSE 的静态 `act_scale`。
3. **门控代数 SwiGLU 离群值均衡**：对高波峰比 `mlp.down` 输入，仅当输出 MSE 严格下降且满足 `weight_sqnr >= 30.8 dB` 时，将有界通道因子 `s` 等价吸收到 `(up_proj / s, down_proj * s)` 权重中。

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh

# WALL-OSS-0.5（默认 quantize_attention=False）
python tools/quantize_hifp8.py \
  --model wall-oss-0.5 \
  --checkpoint /path/to/wall-oss-0.5-bf16 \
  --output /path/to/wall-oss-0.5-hifp8 \
  --requests /path/to/calibration_requests \
  --num-samples 16 --device npu:0

# WALL-OSS-1.0-Nano（默认 quantize_attention=True）
python tools/quantize_hifp8.py \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/wall-oss-1.0-nano-bf16 \
  --output /path/to/wall-oss-1.0-nano-hifp8 \
  --requests /path/to/calibration_requests \
  --num-samples 16 --device npu:0
```

## 服务部署与 Python 调用

推理配置统一使用标准参数 `quantization="hifp8"`（同时向下兼容旧别名 `"hifloat8"`）。部署前请按 [昇腾 950DT 指南](ascend950dt.zh-CN.md#编译) 在 CANN 9.3.0 下构建 `xinfer_kernels_ascend.so`。

```bash
# WALL-OSS-1.0-Nano
source examples/ascend/wall_oss_1_0_nano_hifp8.env
xinfer-serve --model wall-oss-1.0-nano --checkpoint /path/to/wall-oss-1.0-nano-hifp8 \
  --device npu:0 --model-options "$ASCEND_MODEL_OPTIONS" \
  --warmup flow.msgpack rtc.msgpack --port 33985

# WALL-OSS-0.5
source examples/ascend/wall_oss_0_5_hifp8.env
xinfer-serve --model wall-oss-0.5 --checkpoint /path/to/wall-oss-0.5-hifp8 \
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
    "/path/to/wall-oss-1.0-nano-hifp8",
    device="npu:0",
    quantization="hifp8",
    image_preprocess_device="gpu",
)
try:
    policy.warmup([observation])
    response = policy.infer(observation)
finally:
    policy.engine.shutdown()
```

`QuantConfig(options={"hifp8": {...}})` 仅保留最小必要配置项：`quantize_attention`（`bool`）、`quantization_config`（路径或字典）、`act_scales`（单测用内存字典）以及 `allow_cpu`（`bool`，仅用于 CPU 参考单测）。

## 实测结果总览（昇腾 950DT，CANN 9.3.0）

以下数据均在昇腾 950DT（`ascend950dt9582`、CANN 9.3.0、PyTorch 2.10.0 与 `xinfer_kernels_ascend.so`）上启用 `image_preprocess_device="gpu"`（DVPP）实测获得，全程零慢速回退、热身后零新增图捕获，且 Eager 与 `NPUGraph` 重放逐比特一致（`max_abs_diff = 0.0`）。

| 模型 | 模式 | 三阶段纯计算 P50 | 空载单请求 P50（DVPP） | 机群容量 | 容量点服务端 P50 / P95 | 峰值吞吐 | 平均激活 SQNR | 40 轨迹 LIBERO 解包 MAE / 余弦 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 38.10 ms | 45.16 ms | 6 台 | 154 / 166 ms | 33.4 req/s | — | 基线（0 / 1.00000） |
| WALL-OSS-0.5 | MXFP8 (1×128, V+P) | 26.17 ms | 32.42 ms | 9 台 | 92 / 131 ms | 50.0 req/s | 31.49 dB | 0.00919 / 0.99982 |
| WALL-OSS-0.5 | 带校准的逐张量静态 HiFP8 | **23.12 ms** | **30.36 ms** | **10 台** | **85 / 111 ms** | **58.6 req/s** | **31.59 dB** | 0.01082 / 0.99978 |
| WALL-OSS-1.0-Nano | BF16 | 16.69 ms | 23.65 ms | 14 台 | 85 / 138 ms | 79.8 req/s | — | 基线（0 / 1.00000） |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, V+P) | 14.16 ms | 21.03 ms | 17 台 | 79 / 119 ms | 95.7 req/s | 31.47 dB | 0.04908 / 0.97599 |
| WALL-OSS-1.0-Nano | 带校准的逐张量静态 HiFP8 | **13.44 ms** | **17.96 ms** | **20 台** | **66 / 129 ms** | **111.9 req/s** | **31.58 dB** | 0.05316 / 0.97406 |

- **WALL-OSS-0.5**：对照深度优化的 AscendC SIMD + `FRACTAL_NZ` `MXFP8 (1×128)` 基线（`32.42 ms` / `50.0 req/s` / `9` 台），带校准的逐张量静态 HiFP8 将空载端到端 P50 延迟较 MXFP8 再降 **6.3%**（较 BF16 降 **32.8%**），闭环机群峰值吞吐较 MXFP8 提升 **+17.2%（1.17×）**（较 BF16 提升 **+75.4%**）、单卡容量扩展至 `10` 台（服务端 P50 仅 `85 ms`），激活 SQNR 超越 MXFP8（`+0.10 dB`），并在全三阶段量化下保持 `0.99978` 的开环动作余弦相似度。
- **WALL-OSS-1.0-Nano**：对照优化后的 `MXFP8 (1×128)` 基线（`21.03 ms` / `95.7 req/s` / `17` 台），带校准的逐张量静态 HiFP8 将空载端到端 P50 延迟较 MXFP8 再降 **14.6%**（较 BF16 降 **24.1%**），闭环机群峰值吞吐较 MXFP8 提升 **+16.9%（1.17×）**（较 BF16 提升 **+40.2%**）、单卡容量扩展至 `20` 台（服务端 P50 仅 `66 ms`），平均激活 SQNR 超越 MXFP8（`+0.11 dB`），并在全三阶段 + Cube 注意力量化下与 BF16 动作专家的 MXFP8 紧密对齐（余弦 `0.97406` vs `0.97599`）。
