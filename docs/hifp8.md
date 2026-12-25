# HiFP8 on Ascend 950DT

English | [简体中文](hifp8.zh-CN.md)

XInfer supports **Calibrated Per-Tensor Static HiFP8** (`quantization="hifp8"`) on Huawei Ascend 950DT (`ascend950dt9582`, CANN 9.3.0) for **WALL-OSS-0.5** and **WALL-OSS-1.0-Nano**, with zero changes to CUDA/NV, platform, or RPU code paths. For full numeric analysis, kernel design, and empirical benchmark breakdowns, see the [Ascend 950DT HiFP8 Technical Report](ascend950dt_hifp8_report.md).

## Overview

Ascend 950DT (`arch35`) provides native silicon support for **HiFloat8 (`HiF8`)**, a tapered 8-bit floating-point format with dynamic range `[-32768, 32768]` and `3-bit` mantissa precision across the high-density core `[0.0625, 16]`. Because a single per-tensor FP32 scale covers an entire matrix without per-block E8M0 scale buffers, **Calibrated Per-Tensor Static HiFP8** avoids the vector quantization overhead of dynamic `1×128` MXFP8 while quantizing all three VLA stages (`vision`, `prefill`, and `action`).

| Aspect | WALL-OSS-0.5 (`hifp8`) | WALL-OSS-1.0-Nano (`hifp8`) |
|---|---|---|
| Quantized linear layers | 418 (Vision ViT + Merger + VLM Prefill + Action Expert) | 296 (Vision ViT + Merger + GDN `in_qkv`/`in_z`/`out_proj` + Full-Attn + Action Expert) |
| Attention path (`quantize_attention`) | `False` (zero-copy BF16 FIA V5 & `attention_kvcache`) | `True` (Arch35 HiFP8 Cube Attention on Prefill & Action; Vision BF16 FIA V5) |
| High-precision retained layers | `vision.patch_embed`, `embed_tokens`, `action_head`, norms | `vision.patch_embed`, `embed_tokens`, GDN `in_a`/`in_b` & recurrence, AdaRMS `dense`, `flow_head`, norms |
| SwiGLU algebraic balancing | 47 `(gate_up, down)` pairs (92 balanced projections) | 21 `(gate_up, down)` pairs (42 balanced projections) |
| Custom Ascend 950DT kernels | 24 fused kernels in `src/hifp8/` (8 TileLang `.py` + 11 vector `.asc` + 5 Cube `.asc`) | Same 24-kernel `xinfer_kernels_ascend.so` build |

## Calibration and Export

For general LLM post-training quantization workflows on Ascend, refer to CANN's official quantization and operator repositories: [msModelSlim](https://gitcode.com/Ascend/msit/tree/master/msmodelslim) and [cann/ops-nn](https://gitcode.com/cann/ops-nn). XInfer ships a lightweight VLA exporter (`tools/quantize_hifp8.py`) that delegates hardware HiFloat8 encoding to CANN `torch_npu.npu_quantize`, reuses XInfer's model weight mappings, and writes schema-v1 `quantization_config.json` plus pre-quantized safetensors (`weight_q`, scalar `[1]` `weight_scale`, and scalar `[1]` `act_scale`).

Calibration uses three offline steps with zero runtime overhead:

1. **1D MSE Per-Tensor Weight Scaling**: selects each layer's scalar `weight_scale` by minimizing reconstruction MSE across HiFloat8's tapered quantization grid.
2. **Tapered-Headroom Balanced Output-MSE Static Activation Calibration**: collects post-norm / post-SwiGLU activations on 16 representative observations (LIBERO or desktop robot requests) and searches `act_scale` inside HiFloat8's tapered headroom (`s >= act_amax / 128`) to minimize balanced global + per-token output relative MSE.
3. **Gated Algebraic SwiGLU Outlier Balancing**: for high-crest `mlp.down` inputs, folds bounded per-channel scales `s` into `(up_proj / s, down_proj * s)` when output MSE strictly improves and `weight_sqnr >= 30.8 dB`.

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh

# WALL-OSS-0.5 (defaults to quantize_attention=False)
python tools/quantize_hifp8.py \
  --model wall-oss-0.5 \
  --checkpoint /path/to/wall-oss-0.5-bf16 \
  --output /path/to/wall-oss-0.5-hifp8 \
  --requests /path/to/calibration_requests \
  --num-samples 16 --device npu:0

# WALL-OSS-1.0-Nano (defaults to quantize_attention=True)
python tools/quantize_hifp8.py \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/wall-oss-1.0-nano-bf16 \
  --output /path/to/wall-oss-1.0-nano-hifp8 \
  --requests /path/to/calibration_requests \
  --num-samples 16 --device npu:0
```

## Serving and Python Usage

Use the canonical option `quantization="hifp8"` (the legacy alias `"hifloat8"` is also accepted for backward compatibility). Build `xinfer_kernels_ascend.so` on CANN 9.3.0 first as described in the [Ascend 950DT guide](ascend950dt.md#build).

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

Allowed keys inside `QuantConfig(options={"hifp8": {...}})` are intentionally minimal: `quantize_attention` (`bool`), `quantization_config` (path or dict), `act_scales` (in-memory dict for unit tests), and `allow_cpu` (`bool`, CPU reference tests only).

## Summary Results (Ascend 950DT, CANN 9.3.0)

All measurements below were captured on Ascend 950DT (`ascend950dt9582`, CANN 9.3.0, PyTorch 2.10.0, `xinfer_kernels_ascend.so`) with `image_preprocess_device="gpu"` (DVPP), zero slow fallbacks, zero post-warmup graph captures, and bitwise eager-vs-`NPUGraph` determinism (`max_abs_diff = 0.0`).

| Model | Mode | Stage Sum P50 | Idle E2E P50 (DVPP) | Fleet Capacity | Server P50 / P95 | Peak Throughput | Mean Act SQNR | 40-Traj LIBERO Unwrapped MAE / Cosine |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 38.10 ms | 45.16 ms | 6 robots | 154 / 166 ms | 33.4 req/s | — | Reference (0 / 1.00000) |
| WALL-OSS-0.5 | MXFP8 (1×128, V+P) | 26.17 ms | 32.42 ms | 9 robots | 92 / 131 ms | 50.0 req/s | 31.49 dB | 0.00919 / 0.99982 |
| WALL-OSS-0.5 | Calibrated Per-Tensor Static HiFP8 | **23.12 ms** | **30.36 ms** | **10 robots** | **85 / 111 ms** | **58.6 req/s** | **31.59 dB** | 0.01082 / 0.99978 |
| WALL-OSS-1.0-Nano | BF16 | 16.69 ms | 23.65 ms | 14 robots | 85 / 138 ms | 79.8 req/s | — | Reference (0 / 1.00000) |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, V+P) | 14.16 ms | 21.03 ms | 17 robots | 79 / 119 ms | 95.7 req/s | 31.47 dB | 0.04908 / 0.97599 |
| WALL-OSS-1.0-Nano | Calibrated Per-Tensor Static HiFP8 | **13.44 ms** | **17.96 ms** | **20 robots** | **66 / 129 ms** | **111.9 req/s** | **31.58 dB** | 0.05316 / 0.97406 |

- On **WALL-OSS-0.5**, against the optimized AscendC SIMD + `FRACTAL_NZ` `MXFP8 (1×128)` baseline (`32.42 ms` / `50.0 req/s` / `9` robots), Calibrated Per-Tensor Static HiFP8 cuts idle E2E P50 latency by **6.3% vs MXFP8** (**32.8% vs BF16**), lifts peak closed-loop throughput **+17.2% (1.17×) vs MXFP8** (**+75.4% vs BF16**) to `10` robots at `85 ms` server P50, exceeds MXFP8 activation SQNR (`+0.10 dB`), and preserves `0.99978` open-loop cosine similarity while quantizing all three stages.
- On **WALL-OSS-1.0-Nano**, against the optimized `MXFP8 (1×128)` baseline (`21.03 ms` / `95.7 req/s` / `17` robots), Calibrated Per-Tensor Static HiFP8 cuts idle E2E P50 latency by **14.6% vs MXFP8** (**24.1% vs BF16**), lifts peak closed-loop throughput **+16.9% (1.17×) vs MXFP8** (**+40.2% vs BF16**) to `20` robots at `66 ms` server P50, exceeds MXFP8 mean activation SQNR (`+0.11 dB`), and keeps all-3-stage + Cube Attention open-loop accuracy closely aligned with BF16-action MXFP8 (`0.97406` vs `0.97599` cosine).
