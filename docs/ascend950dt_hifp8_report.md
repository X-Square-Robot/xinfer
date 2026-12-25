# Calibrated Per-Tensor Static HiFP8 for Vision-Language-Action Inference on Ascend 950DT

English | [简体中文](ascend950dt_hifp8_report.zh-CN.md)

## 1. Motivation and Background

Real-time Vision-Language-Action (VLA) serving imposes a distinctive hardware profile compared to conventional LLM text generation. A single control step of **WALL-OSS-0.5** (Qwen2.5-VL 3B backbone + 32-block ViT + 1024-wide flow action expert, 5 Euler steps) or **WALL-OSS-1.0-Nano** (Qwen3.5 hybrid 18 Gated DeltaNet + 6 full-attention layers + 24-block ViT + 1024-wide AdaRMS action expert, 10 Euler steps) executes three heterogeneous stages back-to-back inside a `15–50 ms` budget:

1. **Vision Encoder (`M ≈ 2,000–3,000`)**: compute- and vector-intensive ViT blocks with fused QKV/RoPE and SwiGLU/GELU-Tanh MLPs.
2. **VLM Prefill (`P ≈ 500–800`)**: medium-batch autoregressive prompt pass generating per-layer KV caches (and running 18 Gated DeltaNet scans on `WALL-OSS-1.0-Nano`).
3. **Action Expert (`M = 16`, 5–10 Euler iterations)**: ultra-small-M, memory-bandwidth- and launch-overhead-dominated denoising loops where dynamic per-block quantization overhead quickly outweighs Cube MAC savings.

On Ascend 950DT (`ascend950dt9582`, `arch35`, CANN 9.3.0), microscaling `MXFP8 (1×128)` requires careful AscendC SIMD kernel optimization and load-time `FRACTAL_NZ` weight pre-formatting to realize its Cube speedup (an unoptimized TileLang/ND baseline regresses `WALL-OSS-0.5` to `48.89 ms` device time due to `30.42 ms` of Vector quantization overhead; our baseline optimization cuts it by `-45.1%` to `26.86 ms` and `50.0 req/s`, beating BF16 by `-30.2%`). Even after optimizing `MXFP8 (1×128)` to identical `QuantBatchMatmulV3` Cube parity (`10.01 ms`), dynamic microscaling still retains two structural bottlenecks:
- **Dynamic vector quantization tax**: computing per-128-column `vcmax` / E8M0 block scales and packing scale buffers on every activation keeps `WALL-OSS-0.5` vector (`AIV`) time at `10.03 ms` even with hand-tuned SIMD kernels, compared to `8.21 ms` (`-18.2%`) for all-3-stage static HiFP8.
- **Action stage exclusion**: dynamic microscaling overhead on `M = 16` forces `MXFP8` presets to leave the Action Expert in BF16 on both models (`4.17 ms` / `3.55 ms` `Mix` time vs `2.83 ms` / `1.89 ms` under HiFP8).

Ascend 950DT natively implements **HiFloat8 (`HiF8`)**, a tapered 8-bit floating-point format engineered specifically for per-tensor scaling without block-scale side buffers. This report documents XInfer's end-to-end **Calibrated Per-Tensor Static HiFP8** (`quantization="hifp8"`) design—from numerical representation and offline calibration to architecture-aware attention, 24 fused kernels, and full CANN 9.3.0 empirical validation—while maintaining zero intrusion into CUDA/NV, platform, and RPU code paths.

## 2. HiFloat8 Tapered Numeric Format

Unlike uniform-exponent FP8 (`E4M3` max `448`, `E5M2` 2-bit mantissa), **HiFloat8** allocates bits via a Huffman-coded dot/exponent/mantissa prefix (`1` sign bit + variable exponent + tapered mantissa, round-half-away-from-zero, `0x80` NaN sentinel, `xinfer/ops/reference/hifloat8.py`):

| Magnitude Regime (`|v|`) | Effective Mantissa Bits | Representation Role |
|---|---|---|
| `[0.0625, 16]` (`2^-4` to `2^4`) | **3 bits** (`0.5` ULP ≈ `3.1%` max relative error) | High-density core holding >99% of normalized weights and activations |
| `[1/256, 0.0625)` and `(16, 256]` | **2 bits** | Tapered headroom absorbing mild channel outliers without hard clipping |
| `(256, 32768]` and subnormals down to `2^-22` | **1 bit / 0 bits** | Wide dynamic tail preventing catastrophic saturation on rare sink tokens |

Two hardware properties make HiFloat8 uniquely suited to Ascend 950DT VLA serving:
1. **Per-Tensor Scalar Scaling**: a single FP32 scalar `scale` per weight tensor and per activation tensor eliminates E8M0 block-scale memory traffic, `SWIZZLE_32_4_4` scale repacking, and dynamic `amax` reductions during inference.
2. **Native Arch35 Vector & Cube Execution**: `asc_float2hif8_rna_sat` packs FP32 registers directly into `hifloat8_t` in fused vector epilogues, while `aclnnQuantMatmulWeightNz` (`FRACTAL_NZ` pre-formatted weights) and custom Arch35 `hifloat8_t` Cube kernels execute both large-M GEMMs and small-M (`M = 16`) Action projections directly on Cube units.

## 3. Calibrated Per-Tensor Static HiFP8 Methodology

For general Ascend LLM quantization pipelines, CANN provides [msModelSlim](https://gitcode.com/Ascend/msit/tree/master/msmodelslim) and [cann/ops-nn](https://gitcode.com/cann/ops-nn). XInfer's lightweight VLA exporter (`tools/quantize_hifp8.py`) delegates hardware encoding to CANN `torch_npu.npu_quantize`, reuses XInfer's native model weight mappings, and replaces complex multi-stage calibration frameworks with a single unified, zero-runtime-overhead offline recipe:

### 3.1 1D MSE Per-Tensor Weight Scaling

Naive `amax / 16` scaling maps a single extreme weight entry to `16`, pushing bulk weights out of the 3-bit mantissa core `[0.0625, 16]` whenever a tensor has heavy tails. Instead, `quantize_weight(w, mode="mse")` performs a fast 1D grid search over candidate scalar scales to minimize reconstructed weight MSE across HiFloat8's tapered grid, achieving `31.5+ dB` weight SQNR on Vision and Prefill blocks (matching or exceeding 1×128 MXFP8's `31.51 dB`).

### 3.2 Tapered-Headroom Balanced Output-MSE Static Activation Calibration

Static per-tensor quantization completely removes runtime `amax` reductions—cutting hundreds of synchronization barriers out of `NPUGraph` capture—provided `act_scale` balances rare sink-token peaks against bulk-token fidelity. Collecting post-norm and post-SwiGLU activations at the exact linear matmul boundary (`mod.quant.apply`) over 16 LIBERO observations, `tools/quantize_hifp8.py` searches `act_scale` within HiFloat8's tapered headroom (`s >= act_amax / 128`, permitting extreme outliers to land safely in the 2-bit `(16, 128]` band without clipping) to minimize a balanced objective:

$$L(s) = 0.5 \cdot \frac{\sum_t \|\mathbf{y}_t - \hat{\mathbf{y}}_t(s)\|_2^2}{\sum_t \|\mathbf{y}_t\|_2^2} + 0.5 \cdot \frac{1}{T}\sum_{t=1}^{T} \frac{\|\mathbf{y}_t - \hat{\mathbf{y}}_t(s)\|_2^2}{\|\mathbf{y}_t\|_2^2}$$

The equal weight on global and per-token relative output MSE prevents a single high-norm sink token from starving the remaining bulk tokens of 3-bit mantissa resolution.

### 3.3 Gated Algebraic SwiGLU Outlier Balancing

In SwiGLU MLPs, `mlp.down` inputs (`silu(gate) * up`) occasionally exhibit extreme channel-wise crest factors (`amax / median > 16`) that depress naive per-tensor activation SQNR below `27 dB`. Because `up_proj` enters the product strictly linearly, any positive per-channel vector $\mathbf{s}$ satisfies the exact algebraic identity:

$$\bigl(\operatorname{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{x}(\mathbf{s}^{-1}\mathbf{W}_{\text{up}})^\top)\bigr)\bigl(\mathbf{W}_{\text{down}}\operatorname{diag}(\mathbf{s})\bigr)^\top \equiv \bigl(\operatorname{SiLU}(\mathbf{x}\mathbf{W}_{\text{gate}}^\top) \odot (\mathbf{x}\mathbf{W}_{\text{up}}^\top)\bigr)\mathbf{W}_{\text{down}}^\top$$

Offline, `apply_swiglu_balancing` computes bounded channel factors $\mathbf{s} \ge 1$ (`max_w_growth ∈ {1.10, 1.50, 2.20}`) and folds them directly into `(up_proj / s, down_proj * s)` (plus `up_bias / s` when biased) **only** when the balanced pair strictly improves output MSE by at least `1%` and retains `down_proj` weight SQNR `>= 30.8 dB`. Because the rescaling is absorbed completely into offline weights, it adds **0.0 µs runtime overhead** and **0 lines of inference code**. Across calibration, this gate triggers on 47 `(gate_up, down)` pairs in `WALL-OSS-0.5` and 21 pairs in `WALL-OSS-1.0-Nano`, lifting overall activation SQNR above `MXFP8 (1×128)` on both models (`31.59 dB` and `31.58 dB`).

## 4. Architecture-Aware Attention and Hybrid Linear Attention

A key finding of this study is that quantizing attention cores cannot be applied blindly across Transformer families—attention logit dynamic range and CANN 9.3.0 hardware contracts dictate an architecture-aware boundary controlled by a single option, `quantize_attention`:

| Model & Attention Module | Logit Structure & Hardware Boundary | Production HiFP8 Policy |
|---|---|---|
| **WALL-OSS-0.5** Qwen2.5-VL LLM Prefill & Action | No QK-Norm; large Q/K biases drive `max\|S\| ≈ 1,765`. Even BF16 Q with HiFP8 K induces `\|ΔS\| ≈ 40` logit drift before Softmax (collapsing Layer 0/27 attention SQNR to `5.4–7.7 dB`). Moreover, CANN 9.3.0 FIA V5 FullQuant targets MLA Mode 18 rather than general GQA. | `quantize_attention=False`: keep zero-copy BF16 FIA V5 & TileLang `attention_kvcache`; quantize all 418 Q/K/V/O and MLP linear projections in HiFP8. |
| **WALL-OSS-1.0-Nano** Qwen3.5 Full-Attention (6 layers) | Zero-centered **QK-Norm** bounds Q/K norms and keeps Softmax logits well within `O(10)`. Custom Arch35 HiFP8 Cube Attention kernels execute `Q@K^T` and `P@V` in `hifloat8_t` with FP32 Softmax accumulation (`hf8_cube_causal_prefill_d256`, `hf8_cube_gated_kvcache_action_scan64_d256`, single-launch TileLang `hf8_quant_prompt_kv`). | `quantize_attention=True`: HiFP8 Cube Attention on Prefill & Action; Vision ViT stays on BF16 FIA V5 (`432 µs` across 24 blocks). |
| **WALL-OSS-1.0-Nano** Gated DeltaNet (18 layers) | Large input/output projections (`in_proj_qkv`, `in_proj_z`, `out_proj`) dominate compute and tolerate per-tensor HiFP8 cleanly. In contrast, exponential decay gates (`in_proj_a`, `in_proj_b`, width `2 * hv`) and the recurrent state update (`chunk_gated_delta_rule`) are tiny (`< 1%` FLOPs) yet highly sensitive to exponent rounding. | Split projection in loader (`qkv_z_q` HiFP8 + `ba` BF16) + fused `hf8_gdr_gate_rmsnorm_quant` epilogue feeding `out_proj`; keep `in_a`/`in_b` and chunk recurrence in BF16. |

> **Why we evaluated and declined `K - μ_K` shift rescue on WALL-OSS-0.5**: while subtracting per-head key means recovers `+22.7 dB` of Softmax stability in mathematical simulation by removing the constant bias offset (`softmax(q(k - μ_K)^T) = softmax(qk^T)`), executing the extra runtime reduction and custom `D=128` GQA Cube Attention on `WALL-OSS-0.5` offers negligible latency upside over CANN 9.3.0's already-optimal zero-copy BF16 FIA V5 (`1.70 ms` across all 67 calls) while adding complexity. Retaining BF16 FIA on `WALL-OSS-0.5` and enabling custom `D=256` HiFP8 Cube Attention on `WALL-OSS-1.0-Nano` is the Pareto-optimal boundary.

## 5. Operator Fusion and Zero-Overhead NPUGraph Architecture

The Ascend backend organizes BF16 (`backends/ascend/bf16/`), optimized MXFP8 (`backends/ascend/mxfp8/`, backed by 10 runtime-shape-generic AscendC SIMD `1×128` kernels under `src/mxfp8/` and load-time `FRACTAL_NZ` weights), and HiFP8 (`backends/ascend/hifp8/`) cleanly in dedicated subdirectories. All custom HiFP8 device kernels live under `xinfer/ops/backends/ascend/src/hifp8/` (24 kernels total, all exported with typed TVM-FFI faces in `hifp8/aot_glue.cc`, verified by `aot_glue_gen.py --check`):

| Kernel Family | Implementation | Count | Role in VLA Forward Pass |
|---|---|---:|---|
| TileLang `.py` Vector (`ROUND_H` -> `asc_float2hif8_rna_sat`) | `quantize.py`, `activation_quant.py`, `norm_quant.py`, `adarms_quant.py`, `gdn_epilogue.py`, `qkv_rope.py` | 8 | `hf8_scale_to_qparam`, `hf8_scale_to_qparam_bias`, `hf8_gelu_static_quant`, `hf8_add_rmsnorm_keep_quant`, `hf8_modulated_rmsnorm_quant`, `hf8_gdr_gate_rmsnorm_quant`, `hf8_qkv_norm_rope_kvcache`, `hf8_quant_prompt_kv` |
| Runtime-Shape-Generic `STATIC_ASCENDC` Vector (`.asc`) | `_vec_static_common.h` | 11 | Hot fused quantizers (`hf8_static_quant`, `hf8_swiglu_static_quant`, `hf8_gelu_tanh_static_quant`, `hf8_rmsnorm_static_quant`, `hf8_layernorm_static_quant`, `hf8_gated_residual_modulated_rmsnorm_quant`, `hf8_double_adarmsnorm_gated_residual_quant`, `hf8_qkv_bias_rope_kvcache`, `hf8_qkv_norm_rope_kvcache_hf8`, `hf8_qkv_norm_rope_prefill_hf8`, `hf8_qkv_rope_split`) |
| `STATIC_ASCENDC` Cube `hifloat8_t` (`.asc`) | `smallm_cube.asc`, `_cube_attn_common.h` | 5 | `hf8_smallm_cube` (Action `M=16` GEMMs) + `hf8_cube_causal_prefill_d256`, `hf8_cube_gated_kvcache_action_d256`, `hf8_cube_gated_kvcache_action_scan64_d256`, `hf8_action_splitkv_reduce_gate_d256` |

Three critical graph-execution optimizations eliminate host/device waste inside `NPUGraph`:
1. **Load-Time `FRACTAL_NZ` Weight Pre-Formatting**: all quantized `weight_q` tensors are transposed and converted via `torch_npu.npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)` once at model load, achieving **`0` `TransData` kernels** during inference.
2. **Pre-Cached `uint64` Scale & Bias Tuples Inside `NPUGraph`**: `hifp8/matmul.py` caches `(w_q_nz, qparam_u64, bias_f32)` keyed by tensor identity and version (`-1` for immutable inference-mode tensors) during warmup and hits the cache directly during `NPUGraph` capture—yielding **`0` `hf8_scale_to_qparam*` kernel launches** per steady-state request.
3. **Single-Launch Prefill KV Quantization & Fused Residual Norms**: `WALL-OSS-1.0-Nano` quantizes each full-attention layer's `[2, 1, kv_h, P, 256]` prompt KV slot via a single TileLang `hf8_quant_prompt_kv` launch (`6` launches total per request), while `WALL-OSS-0.5` fuses residual add + RMSNorm + static HiFP8 quantization into `hf8_rmsnorm_static_add_device` (`488` fused launches per request).

## 6. Empirical Accuracy Evaluation

### 6.1 Per-Block Weight and Activation SQNR

Figure 1 reports per-block Weight and Activation SQNR across all 418 quantized linear layers of **WALL-OSS-0.5** and all 296 quantized linear layers of **WALL-OSS-1.0-Nano**, evaluated on held-out LIBERO observations comparing `MXFP8 (1×128)` against **Calibrated Per-Tensor Static HiFP8**.

![Per-Block Weight & Activation SQNR Comparison](assets/hifp8_sqnr_comparison.png)

| Model | Stage (Layers) | Weight SQNR: MXFP8 / HiFP8 | Activation SQNR: MXFP8 / HiFP8 | Output SQNR: MXFP8 / HiFP8 |
|---|---|---:|---:|---:|
| WALL-OSS-0.5 | Vision (130) | 31.50 / **31.54 dB** | 31.53 / **31.75 dB** | — |
| WALL-OSS-0.5 | VLM Prefill (144) | 31.51 / **31.52 dB** | 31.47 / 31.41 dB | — |
| WALL-OSS-0.5 | Action Expert (144) | 31.50 / 30.23 dB | 31.49 / **31.62 dB** | — |
| **WALL-OSS-0.5** | **All Quantized (418)** | **31.51 / 31.08 dB** | **31.49 / 31.59 dB (+0.10)** | **32.42 / 31.87 dB** |
| WALL-OSS-1.0-Nano | Vision (98) | 31.51 / **31.55 dB** | 31.48 / **31.55 dB** | — |
| WALL-OSS-1.0-Nano | VLM Prefill (126) | 31.51 / **31.54 dB** | 31.45 / **31.64 dB** | — |
| WALL-OSS-1.0-Nano | Action Expert (72) | 31.51 / 30.60 dB | 31.50 / **31.51 dB** | — |
| **WALL-OSS-1.0-Nano** | **All Quantized (296)** | **31.51 / 31.31 dB** | **31.47 / 31.58 dB (+0.11)** | **30.10 / 29.77 dB** |

**What Figure 1 reveals**:
- Across Vision and VLM Prefill (both GDN and Full-Attention blocks), single-scale per-tensor HiFP8 matches or exceeds 1×128 block-scaled MXFP8 in **both** weight SQNR (`31.52–31.55 dB` vs `31.50–31.51 dB`) and activation SQNR (`31.41–31.75 dB` vs `31.45–31.53 dB`).
- On Action Expert blocks where gated algebraic SwiGLU balancing activates, `gate_up`'s rescaled `up` half trades a modest `0.9–1.3 dB` of weight SQNR in exchange for eliminating severe `mlp.down` activation spikes—raising Action activation SQNR above MXFP8 (`31.62 dB` on `0.5`, `31.51 dB` on `1.0-Nano`) and lifting overall model activation SQNR above MXFP8 on both architectures (`+0.10 dB` and `+0.11 dB`).

### 6.2 40-Trajectory LIBERO Open-Loop Action Accuracy

Figure 2 evaluates end-to-end 40-trajectory LIBERO open-loop predictions (with fixed per-request initial flow noise, Euler-unwrapped angular diffs on 14-DoF desktop dual-arm outputs) against the BF16 reference composition on Ascend 950DT.

![40-Trajectory LIBERO Open-Loop Action Accuracy Comparison](assets/hifp8_open_loop_comparison.png)

| Model | Mode (Stages Quantized) | Raw MAE | Unwrapped MAE | Unwrapped RMSE | Relative L2 | Cosine Sim vs BF16 |
|---|---|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | MXFP8 (1×128, V+P only) | 0.02859 | 0.00919 | 0.01592 | 0.01886 | 0.99982 |
| WALL-OSS-0.5 | Calibrated Per-Tensor Static HiFP8 (V+P+A) | **0.02127** | 0.01082 | 0.01793 | 0.02125 | **0.99978** |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, V+P only) | 0.07753 | 0.04908 | 0.21775 | 0.21825 | 0.97599 |
| WALL-OSS-1.0-Nano | Calibrated Per-Tensor Static HiFP8 (V+P+A + Cube Attn) | 0.08211 | 0.05316 | 0.22589 | 0.22640 | **0.97406** |

**What Figure 2 reveals**:
- On **WALL-OSS-1.0-Nano**, even though **Calibrated Per-Tensor Static HiFP8** quantizes **all three stages plus Prefill/Action Cube Attention** (whereas the optimized `MXFP8` baseline keeps the entire 10-step Action Expert and all Attention in BF16, achieving `0.04908` unwrapped MAE / `0.97599` cosine with exact FP32 accumulation in fused LayerNorm and activation kernels), HiFP8 stays tightly aligned with BF16-action MXFP8—within `0.0041` unwrapped MAE (`0.05316` vs `0.04908`) and `0.0019` cosine similarity (`0.97406` vs `0.97599`)—while exceeding MXFP8 mean activation SQNR (`31.58 dB` vs `31.47 dB`) and delivering a `-14.6%` E2E latency reduction and `+16.9%` fleet throughput gain.
- On **WALL-OSS-0.5**, quantizing all three stages (including the 5-step Action Expert that MXFP8 leaves in BF16) achieves lower raw MAE than MXFP8 (`0.02127` vs `0.02859`), keeps unwrapped MAE at `0.01082` (within `0.0016` of BF16-action MXFP8's `0.00919`), and achieves **`0.99978` cosine similarity** against BF16 across all 40 trajectories (`0` slow fallbacks, `0` post-warmup graph captures, bitwise eager-vs-graph determinism `0.0`).

## 7. Performance, Closed-Loop Fleet Capacity, and msprof Breakdown

Figure 3 synthesizes our fresh CANN 9.3.0 hardware measurements across single-request latency (`benchmarks/request_latency.py`), per-stage `NPUGraph` compute times, multi-robot closed-loop fleet serving (`benchmarks/performance.py`, 8 rounds × 80 req/robot, DVPP GPU preprocess), and 1-iteration steady-state `msprof` kernel profiling.

![Ascend 950DT Latency, Fleet Throughput & msprof Hardware Breakdown](assets/hifp8_perf_msprof_comparison.png)

### 7.1 Stage Latency and Single-Request End-to-End Latency

| Model | Mode | Vision P50 | Prefill P50 | Action P50 | Stage Sum P50 | Idle E2E P50 (DVPP) | Idle E2E P50 (CPU Pre) | Speedup vs MXFP8 / BF16 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| WALL-OSS-0.5 | BF16 | 13.25 ms | 17.27 ms | 7.57 ms | 38.10 ms | 45.16 ms | 46.57 ms | — |
| WALL-OSS-0.5 | MXFP8 (1×128) | 8.88 ms | 9.71 ms | 7.58 ms | 26.17 ms | 32.42 ms | 34.18 ms | baseline (-28.2% vs BF16) |
| **WALL-OSS-0.5** | **Calibrated Static HiFP8** | **7.64 ms** | **8.72 ms** | **6.76 ms** | **23.12 ms** | **30.36 ms** | **32.77 ms** | **-6.3% / -32.8%** |
| WALL-OSS-1.0-Nano | BF16 | 4.47 ms | 6.74 ms | 5.48 ms | 16.69 ms | 23.65 ms | 38.39 ms | — |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 3.67 ms | 4.99 ms | 5.50 ms | 14.16 ms | 21.03 ms | 37.47 ms | baseline (-11.1% vs BF16) |
| **WALL-OSS-1.0-Nano** | **Calibrated Static HiFP8** | **3.33 ms** | **4.98 ms** | **5.14 ms** | **13.44 ms** | **17.96 ms** | **35.75 ms** | **-14.6% / -24.1%** |

### 7.2 Closed-Loop Fleet Capacity and msprof Hardware Profile

| Model | Mode | Capacity (Robots) | Server P50 / P95 at Capacity | Peak Throughput | `msprof` Summed Device Time | Cube (AIC) | Mix (AIC+AIV) | Vector (AIV) | `TransData` / `qparam` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 6 | 154 / 166 ms | 33.4 req/s | 38.48 ms (2,575 kernels) | 23.47 ms | 4.20 ms | 10.81 ms | 0 / 0 |
| WALL-OSS-0.5 | MXFP8 (1×128) | 9 | 92 / 131 ms | 50.0 req/s | 26.86 ms (2,488 kernels) | 12.66 ms | 4.17 ms | 10.03 ms | 0 / 0 |
| **WALL-OSS-0.5** | **Calibrated Static HiFP8** | **10** | **85 / 111 ms** | **58.6 req/s** | **23.94 ms (2,869 kernels)** | **12.91 ms** | **2.83 ms** | **8.21 ms** | **0 / 0** |
| WALL-OSS-1.0-Nano | BF16 | 14 | 85 / 138 ms | 79.8 req/s | 17.99 ms (2,200 kernels) | 7.66 ms | 3.61 ms | 6.73 ms | 0 / 0 |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 17 | 79 / 119 ms | 95.7 req/s | 14.76 ms (2,104 kernels) | 4.92 ms | 3.55 ms | 6.29 ms | 0 / 0 |
| **WALL-OSS-1.0-Nano** | **Calibrated Static HiFP8** | **20** | **66 / 129 ms** | **111.9 req/s** | **14.60 ms (2,283 kernels)** | **5.55 ms** | **1.89 ms** | **7.16 ms** | **0 / 0** |

**What Figure 3 reveals**:
1. **Establishing an optimized `MXFP8 (1×128)` baseline, and why Static HiFP8 still leads by `+17.2%` on `WALL-OSS-0.5`**: initial `msprof` traces showed unoptimized `MXFP8` spending `48.89 ms` (`30.42 ms` Vector, `54.70 ms` DVPP E2E, `25.2 req/s` / `4` robots) because TileLang `swiglu_mx_quant` (`17.06 ms`), `zc_rmsnorm_mx_quant` (`4.44 ms`), ND weights (`11.59 ms` `QuantBatchMatmulV3`), and unfused Prefill QKV/KV-cache ops dominated execution. Replacing those with 10 double-buffered AscendC SIMD `1×128` kernels (hardware `vcmax`, zero-scatter E8M0 packing, direct BF16 SwiGLU input, fused LayerNorm & QKV+RoPE+KVcache) plus load-time `FRACTAL_NZ` weights slashed `WALL-OSS-0.5` MXFP8 device time by **-45.1%** (`48.89 -> 26.86 ms`: Vector `30.42 -> 10.03 ms`, Cube `14.24 -> 12.66 ms`, matching HiFP8's `10.01 ms` `QuantBatchMatmulV3` to `0.00 ms`), bringing DVPP E2E to `32.42 ms` (`-28.2%` vs BF16) and fleet throughput to `50.0 req/s` (`9` robots, `+49.7%` vs BF16). Even against this heavily optimized MXFP8 baseline, **Calibrated Per-Tensor Static HiFP8** removes dynamic block-scale quantization (`Vector` `8.21` vs `10.03 ms`, **`-18.2%`** even while adding Action quantization) and accelerates the 5-step Action Expert via `hf8_smallm_cube` (`Mix` `2.83` vs `4.17 ms`, **`-32.1%`**; Action stage `6.76` vs `7.58 ms`), delivering **`23.94 ms` total device time (`-10.9%` vs optimized MXFP8, `-37.8%` vs BF16)**, **`23.12 ms` stage sum (`-11.7%`)**, **`30.36 ms` idle DVPP E2E (`-6.3%` vs MXFP8, `-32.8%` vs BF16)**, and **`58.6 req/s` peak fleet throughput (`+17.2%` / `1.17×` vs optimized MXFP8, `+75.4%` vs BF16; `10` robots at `85 / 111 ms`, zero RTC underflow through 11 robots)**.
2. **All-stage + Cube Attention acceleration on `WALL-OSS-1.0-Nano`**: the same AscendC SIMD + `FRACTAL_NZ` + fused LayerNorm baseline optimization cuts `WALL-OSS-1.0-Nano` `MXFP8` device time from `16.17 -> 14.76 ms` (`-8.7%`) and raises fleet capacity from `16 -> 17` robots (`89.9 -> 95.7 req/s`, `+19.9%` vs BF16). Because `MXFP8` still leaves the 10-step Action Expert in BF16 (`3.14 ms` in `Mix` for `action_gemm_m16_*`), **Calibrated Per-Tensor Static HiFP8** unlocks a second tier of acceleration via `hf8_smallm_cube` (`2.05 ms` total across 540 Action GEMMs) and Arch35 HiFP8 Cube Attention (`hf8_cube_gated_kvcache_action_scan64_d256` `0.40 ms` + `hf8_action_splitkv_reduce_gate_d256` `0.42 ms` + 6-launch `hf8_quant_prompt_kv` `0.57 ms`). Total `Cube + Mix` drops from `11.27 ms` (BF16) / `8.47 ms` (MXFP8) to **`7.44 ms`** (`-12.2%` vs MXFP8; `Mix` `-46.8%`), cutting stage sum to `13.44 ms` (`-5.0%`), idle DVPP E2E P50 across all 216 requests to **`17.96 ms`** (**`-14.6%` vs optimized MXFP8**, `-24.1%` vs BF16), and scaling single-accelerator fleet capacity from `14` (BF16) / `17` (MXFP8) to **`20` robots** (`66 / 129 ms`, **`111.9 req/s`**, **`+16.9%` / `1.17×` vs optimized MXFP8**, `+40.2%` vs BF16).
3. **Zero Graph-Capture Overhead**: both quantized modes record **`0` `TransData` kernels** and HiFP8 records **`0` `hf8_scale_to_qparam*` kernels** inside steady-state `NPUGraph` replays, confirming full load-time `FRACTAL_NZ` weight formatting and static scale pre-packing.

## 8. Conclusion

**Calibrated Per-Tensor Static HiFP8** (`quantization="hifp8"`) demonstrates that tapered per-tensor 8-bit floating-point quantization—paired with output-MSE tapered-headroom calibration, zero-overhead algebraic SwiGLU balancing, architecture-aware attention boundaries, and 24 fused TileLang/AscendC kernels—delivers higher activation SQNR, strong open-loop fidelity across all three quantized stages, and consistent end-to-end latency (`-6.3%` to `-14.6%`) and fleet throughput (`+16.9%` to `+17.2%`) advantages over even a heavily optimized `MXFP8 (1×128)` baseline (and `-24.1%` to `-32.8%` latency / `+40.2%` to `+75.4%` throughput over `BF16`) on Ascend 950DT (CANN 9.3.0), while keeping the codebase concise, maintainable, and completely isolated from CUDA/NV paths. See [HiFP8 on Ascend 950DT](hifp8.md) and [Ascend 950DT Setup](ascend950dt.md) for deployment commands.
