# HiF8 on Ascend 950DT

English | [简体中文](hif8.zh-CN.md)

XInfer supports **Calibrated Per-Tensor Static HiF8** (`quantization="hif8"`) on Huawei Ascend 950DT (`ascend950dt9582`, CANN 9.3.0) for **WALL-OSS-0.5** and **WALL-OSS-1.0-Nano**, with zero changes to CUDA/NV, platform, or RPU code paths. For full numeric analysis, kernel design, coupled `__mix__(1, 2)` `L0C -> UB` SuperKernel pipelines, and empirical benchmark breakdowns, see the [Ascend 950DT HiF8 Technical Report](ascend950dt_hif8_report.md) and the [Ascend 950DT Dataflow Report](ascend950dt_dataflow.md).

## Overview

Ascend 950DT (`arch35`) provides native silicon support for **HiFloat8 (`HiF8`)**, a tapered 8-bit floating-point format with dynamic range `[-32768, 32768]` and `3-bit` mantissa precision across the high-density core `[0.0625, 16]`. Because a single per-tensor FP32 scale covers an entire matrix without per-block E8M0 scale buffers, **Calibrated Per-Tensor Static HiF8** avoids the vector quantization overhead of dynamic `1×128` MXFP8 while quantizing all three VLA stages (`vision`, `prefill`, and `action`).

| Aspect | WALL-OSS-0.5 (`hif8`) | WALL-OSS-1.0-Nano (`hif8`) |
|---|---|---|
| Quantized linear layers | 418 (Vision ViT + Merger + VLM Prefill + Action Expert) | 296 (Vision ViT + Merger + GDN `in_qkv`/`in_z`/`out_proj` + Full-Attn + Action Expert) |
| Attention path (`quantize_attention`) | `False` (zero-copy BF16 FIA V5 & `attention_kvcache`) | `True` (Arch35 HiF8 Cube Attention on Prefill & Action; Vision BF16 FIA V5) |
| High-precision retained layers | `vision.patch_embed`, `embed_tokens`, `action_head`, norms | `vision.patch_embed`, `embed_tokens`, GDN `in_a`/`in_b` & recurrence, AdaRMS `dense`, `flow_head`, norms |
| Runtime-fused shared-scale groups | All QKV projections pre-fused in safetensors (`0` load-time re-quantizations) | 24 groups / 72 keys (18 GDN `qkv_z` + 6 Prefill QKV + 6 Action QKV; direct `uint8` loader permutation) |
| Closed-loop SwiGLU balancing | 35 `(gate_up, down)` pairs (70 balanced projections) | 19 `(gate_up, down)` pairs (38 balanced projections) |
| Custom Ascend 950DT kernels | 24 fused kernels in `src/hif8/` (7 TileLang `.py` + 10 vector `.asc` + 4 Cube `.asc` + 3 coupled `__mix__(1, 2)` `L0C -> UB` SuperKernels `.asc`) | Same `xinfer_kernels_ascend.so` build (plus shared `mx_qkv_bias_rope_kvcache`) |

## Calibration and Export

For general LLM post-training quantization workflows on Ascend, refer to CANN's official quantization and operator repositories: [msModelSlim](https://gitcode.com/Ascend/msit/tree/master/msmodelslim) and [cann/ops-nn](https://gitcode.com/cann/ops-nn). XInfer ships a lightweight VLA exporter (`tools/quantize_hif8.py`) that delegates hardware HiFloat8 encoding to CANN `torch_npu.npu_quantize`, reuses XInfer's model weight mappings, and writes schema-v1 `quantization_config.json` plus pre-quantized safetensors (`weight_q`, scalar `[1]` `weight_scale`, and scalar `[1]` `act_scale`).

Calibration executes as a single default offline pass with zero extra CLI options and zero runtime inference overhead (see [Section 3 of the Technical Report](ascend950dt_hif8_report.md#3-calibrated-per-tensor-static-hif8-methodology) for the full derivation):

**1. 1D MSE Weight Scaling & Joint Fused-Projection Calibration**: solves each standalone weight's scalar scale $s_w^\star = \arg\min_{s_w} \lVert\mathbf{W} - \widehat{\mathbf{W}}(s_w)\rVert_F^2$ over $\alpha \in \mathrm{linspace}(0.40, 1.00, 31) \cdot \lVert\mathbf{W}\rVert_{\max} / 16$. For sibling slices $(\mathbf{W}_1, \dots, \mathbf{W}_m)$ fused into one runtime GEMM (`WALL-OSS-1.0-Nano` Prefill/Action QKV and GDN `in_proj_qkv` + `in_proj_z`), `solve_fused_group` calibrates one shared $(s_w^\star, s_a^\star)$ on $\mathbf{W}_{\mathrm{cat}} = [\mathbf{W}_1^\top, \dots, \mathbf{W}_m^\top]^\top$ and $\mathbf{X}\mathbf{W}_{\mathrm{cat}}^\top$. Because elementwise quantization under a shared scalar scale commutes with row concatenation/permutation $\Pi$,

$$
\Pi\bigl(Q_{\mathrm{HiF8}}(\mathbf{W}_1; s_w^\star),\, \dots,\, Q_{\mathrm{HiF8}}(\mathbf{W}_m; s_w^\star)\bigr) \equiv Q_{\mathrm{HiF8}}\bigl(\Pi(\mathbf{W}_1, \dots, \mathbf{W}_m);\, s_w^\star\bigr)
$$

`xinfer/loader/hif8.py` concatenates or permutes the encoded `uint8` rows directly (`torch.cat` / `q_k_v_gate`) at load time with **zero second-rounding error**.

**2. Tapered-Headroom Balanced Output-MSE Static Activation Calibration**: collects post-norm / post-SwiGLU inputs $\mathbf{X}$ across 16 representative observations and searches 24 log-spaced candidate scales over $[s_{\mathrm{lo}}, s_{\max}]$ (with $s_{\mathrm{lo}} \ge a_{\max} / 128$, keeping rare spikes up to $128\, s_a$ inside HiFloat8's 2-bit `(16, 256]` tapered band without clipping) to minimize balanced global (`0.5`) + per-token (`0.5`) relative output MSE $L_{\mathrm{rel}}\bigl(\mathbf{Y}_{\mathrm{ref}},\, \widehat{\mathbf{Y}}(s_a)\bigr)$.

**3. Upstream-Protected Closed-Loop Full-MLP SwiGLU Outlier Balancing**: for high-crest `mlp.down` inputs with $c_j = \max_t \lvert H_{\mathrm{raw}, t, j} \rvert$ and $\max_j c_j / \mathrm{median}_{k \in \mathcal{J}_+}(c_k) > 16$, treats `gate_up -> SiLU * mul -> down` as a single coupled quantized block:

**(3a) Dual-bounded channel scale construction**: sets target threshold $a_{\mathrm{target}} = \max\!\bigl(1.5 \cdot Q_{0.95}(\{c_k\}_{k \in \mathcal{J}_+}),\, 4.0 \cdot \mathrm{median}_{k \in \mathcal{J}_+}(c_k),\, 10^{-12}\bigr)$ and bounds every candidate $s_j(\beta, \gamma) = \min\!\bigl(\max(c_j / a_{\mathrm{target}}, 1)^\beta,\, s_{\mathrm{dn}, j}^{\max}(\gamma),\, s_{\mathrm{up}, j}^{\max}(0.25)\bigr)$ across $\beta \in \{0.50, 0.75\}$ and $\gamma \in \{1.10, 1.50, 2.20\}$ simultaneously by downstream `down_proj` column growth $s_{\mathrm{dn}, j}^{\max}(\gamma) = \mathrm{clamp}\bigl(\gamma \lVert\mathbf{W}_{\mathrm{dn}}\rVert_{\max} / \lVert\mathbf{W}_{\mathrm{dn}, :, j}\rVert_\infty,\, 1,\, 32\bigr)$ and an upstream `gate_up` 3-bit mantissa-protection cap $s_{\mathrm{up}, j}^{\max}(0.25) = \mathrm{clamp}\bigl(\mathrm{RMS}(\mathbf{W}_{\mathrm{up}, j, :}) / (0.25\, s_{w,\mathrm{gate}}^\star),\, 1,\, 32\bigr)$, automatically limiting $s_j$ near $1$ whenever a spike originates from `gate_proj` while $\mathbf{W}_{\mathrm{up}, j, :}$ is small.

**(3b) Closed-loop full-MLP optimization**: instead of assuming idealized $\mathbf{H}_{\mathrm{raw}} \oslash \mathbf{s}^\top$, trial-quantizes $\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}) = [\mathbf{W}_{\mathrm{gate}}^\top, (\mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\mathrm{up}})^\top]^\top$ on $\mathbf{X}$, recomputes the true quantized FP32 SwiGLU activation $\widehat{\mathbf{H}}(\mathbf{s}) = \mathrm{SiLU}(\widehat{\mathbf{G}}(\mathbf{s})) \odot \widehat{\mathbf{U}}(\mathbf{s})$ (encoded directly from FP32 to HiF8 via `torch_npu.npu_quantize` without an extra BF16 rounding pass, matching `hf8_swiglu_static_quant` bitwise), calibrates `down_proj`'s static scale $s_{a,\mathrm{dn}}^\star(\mathbf{s})$ directly on $\widehat{\mathbf{H}}(\mathbf{s})$ against the exact BF16 MLP output $\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}}$, and optimizes over the $30.8\text{ dB}$ weight-SQNR-feasible subset $\mathcal{S}_{\mathrm{valid}} \subseteq \mathcal{S}$:

$$
\begin{aligned}
\mathbf{s}_{\mathrm{cand}}^\star &= \arg\min_{\mathbf{s} \in \mathcal{S}_{\mathrm{valid}}} L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s})\bigr) \\
\mathbf{s}^\star &= \begin{cases} \mathbf{s}_{\mathrm{cand}}^\star, & \mathcal{S}_{\mathrm{valid}} \neq \emptyset \;\text{ and }\; L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s}_{\mathrm{cand}}^\star)\bigr) < 0.99 \cdot L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{1})\bigr) \\ \mathbf{1}, & \text{otherwise} \end{cases}
\end{aligned}
$$

folding $(\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}^\star), \widetilde{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s}^\star))$ (and $\mathbf{b}_{\mathrm{up}} \oslash \mathbf{s}^\star$ when biased) offline strictly when full-MLP output loss drops by $\ge 1\%$ and both quantized matrices retain weight SQNR $\ge 30.8\text{ dB}$ (keeping $\mathbf{s}^\star = \mathbf{1}$ otherwise).

```bash
source /usr/local/Ascend/cann-9.3.0/set_env.sh

# WALL-OSS-0.5 (defaults to quantize_attention=False)
python tools/quantize_hif8.py \
  --model wall-oss-0.5 \
  --checkpoint /path/to/wall-oss-0.5-bf16 \
  --output /path/to/wall-oss-0.5-hif8 \
  --requests /path/to/calibration_requests \
  --num-samples 16 --device npu:0

# WALL-OSS-1.0-Nano (defaults to quantize_attention=True)
python tools/quantize_hif8.py \
  --model wall-oss-1.0-nano \
  --checkpoint /path/to/wall-oss-1.0-nano-bf16 \
  --output /path/to/wall-oss-1.0-nano-hif8 \
  --requests /path/to/calibration_requests \
  --num-samples 16 --device npu:0
```

**Migration note:** Earlier development checkpoints exported with `quant_method="hifp8"` are rejected and must be re-exported with `tools/quantize_hif8.py`, using the canonical `hif8` preset (`quantization="hif8"`).

## Serving and Python Usage

Use the canonical option `quantization="hif8"` (the legacy alias `"hifloat8"` is also accepted for backward compatibility). Build `xinfer_kernels_ascend.so` on CANN 9.3.0 first as described in the [Ascend 950DT guide](ascend950dt.md#build).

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

Allowed keys inside `QuantConfig(options={"hif8": {...}})` are intentionally minimal: `quantize_attention` (`bool`), `act_scales` (in-memory dict for unit tests), and `allow_cpu` (`bool`, CPU reference tests only); pass top-level `quantization_config=...` to `Policy` / `from_checkpoint` when overriding `quantization_config.json`.

## Summary Results (Ascend 950DT, CANN 9.3.0)

All measurements below were captured on Ascend 950DT (`ascend950dt9582`, CANN 9.3.0, PyTorch 2.10.0, `xinfer_kernels_ascend.so`) with `image_preprocess_device="gpu"` (DVPP), zero slow fallbacks, zero post-warmup graph captures, and bitwise eager-vs-`NPUGraph` determinism (`max_abs_diff = 0.0`).

| Model | Mode | Stage Sum P50 | Idle E2E P50 (DVPP) | Fleet Capacity | Server P50 / P95 | Peak Throughput | Deployed W / Act / Out SQNR | 40-Traj LIBERO Unwrapped MAE / Cosine |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 38.10 ms | 45.16 ms | 6 robots | 154 / 166 ms | 33.4 req/s | — | Reference (0 / 1.00000) |
| WALL-OSS-0.5 | MXFP8 (1×128, V+P) | 26.17 ms | 32.42 ms | 9 robots | 92 / 131 ms | 50.0 req/s | 31.51 / 31.49 / 32.42 dB | 0.00919 / 0.99982 |
| WALL-OSS-0.5 | Calibrated Per-Tensor Static HiF8 | **23.12 ms** | **30.36 ms** | **10 robots** | **85 / 111 ms** | **58.6 req/s** | **31.54 / 31.59 / 32.51 dB** | 0.00986 / **0.99983** |
| WALL-OSS-1.0-Nano | BF16 | 16.69 ms | 23.65 ms | 14 robots | 85 / 138 ms | 79.8 req/s | — | Reference (0 / 1.00000) |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, V+P) | 14.16 ms | 21.03 ms | 17 robots | 79 / 119 ms | 95.7 req/s | 31.51 / 31.47 / 30.10 dB | 0.04908 / 0.97599 |
| WALL-OSS-1.0-Nano | Calibrated Per-Tensor Static HiF8 | **13.44 ms** | **17.96 ms** | **20 robots** | **66 / 129 ms** | **111.9 req/s** | **31.54 / 31.58 / 30.15 dB** | 0.05486 / 0.97082 |

- On **WALL-OSS-0.5**, against the optimized AscendC SIMD + `FRACTAL_NZ` `MXFP8 (1×128)` baseline (`32.42 ms` / `50.0 req/s` / `9` robots), Calibrated Per-Tensor Static HiF8 cuts idle E2E P50 latency by **6.3% vs MXFP8** (**32.8% vs BF16**), lifts peak closed-loop throughput **+17.2% (1.17×) vs MXFP8** (**+75.4% vs BF16**) to `10` robots at `85 ms` server P50, outperforms MXFP8 across deployed Weight (`31.54` vs `31.51 dB`), Activation (`31.59` vs `31.49 dB`), and Output (`32.51` vs `32.42 dB`) SQNR, and surpasses even BF16-action MXFP8 on 40-trajectory open-loop Raw MAE (`0.01821` vs `0.02859`, `-36.3%`), Unwrapped RMSE (`0.01537` vs `0.01592`), Relative L2 (`0.01821` vs `0.01886`), and Cosine Similarity (`0.99983` vs `0.99982`, with `0.00986` unwrapped MAE) while quantizing all three stages.
- On **WALL-OSS-1.0-Nano**, against the optimized `MXFP8 (1×128)` baseline (`21.03 ms` / `95.7 req/s` / `17` robots), Calibrated Per-Tensor Static HiF8 cuts idle E2E P50 latency by **14.6% vs MXFP8** (**24.1% vs BF16**), lifts peak closed-loop throughput **+16.9% (1.17×) vs MXFP8** (**+40.2% vs BF16**) to `20` robots at `66 ms` server P50, outperforms MXFP8 across deployed Weight (`31.54` vs `31.51 dB`), Activation (`31.58` vs `31.47 dB`), and Output (`30.15` vs `30.10 dB`) SQNR, and keeps all-3-stage + Cube Attention open-loop predictions closely aligned with BF16-action MXFP8 (`0.03128` vs `0.02952` 12-DoF arm MAE; `0.05486` vs `0.04908` 14-DoF unwrapped MAE and `0.97082` vs `0.97599` cosine similarity).
