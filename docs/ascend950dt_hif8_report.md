# Calibrated Per-Tensor Static HiF8 for Vision-Language-Action Inference on Ascend 950DT

English | [简体中文](ascend950dt_hif8_report.zh-CN.md)

## 1. Motivation and Background

Real-time Vision-Language-Action (VLA) serving imposes a distinctive hardware profile compared to conventional LLM text generation. A single control step of **WALL-OSS-0.5** (Qwen2.5-VL 3B backbone + 32-block ViT + 1024-wide flow action expert, 5 Euler steps) or **WALL-OSS-1.0-Nano** (Qwen3.5 hybrid 18 Gated DeltaNet + 6 full-attention layers + 24-block ViT + 1024-wide AdaRMS action expert, 10 Euler steps) executes three heterogeneous stages back-to-back inside a `15–50 ms` budget:

1. **Vision Encoder (`M ≈ 2,000–3,000`)**: compute- and vector-intensive ViT blocks with fused QKV/RoPE and SwiGLU/GELU-Tanh MLPs.
2. **VLM Prefill (`P ≈ 500–800`)**: medium-batch autoregressive prompt pass generating per-layer KV caches (and running 18 Gated DeltaNet scans on `WALL-OSS-1.0-Nano`).
3. **Action Expert (`M = 16`, 5–10 Euler iterations)**: ultra-small-M, memory-bandwidth- and launch-overhead-dominated denoising loops where dynamic per-block quantization overhead quickly outweighs Cube MAC savings.

On Ascend 950DT (`ascend950dt9582`, `arch35`, CANN 9.3.0), microscaling `MXFP8 (1×128)` requires careful AscendC SIMD kernel optimization and load-time `FRACTAL_NZ` weight pre-formatting to realize its Cube speedup (an unoptimized TileLang/ND baseline regresses `WALL-OSS-0.5` to `48.89 ms` device time due to `30.42 ms` of Vector quantization overhead; our baseline optimization cuts it by `-45.1%` to `26.86 ms` and `50.0 req/s`, beating BF16 by `-30.2%`). Even after optimizing `MXFP8 (1×128)` to identical `QuantBatchMatmulV3` Cube parity (`10.01 ms`), dynamic microscaling still retains two structural bottlenecks:
- **Dynamic vector quantization tax**: computing per-128-column `vcmax` / E8M0 block scales and packing scale buffers on every activation keeps `WALL-OSS-0.5` vector (`AIV`) time at `10.03 ms` even with hand-tuned SIMD kernels, compared to `8.21 ms` (`-18.2%`) for all-3-stage static HiF8.
- **Action stage exclusion**: dynamic microscaling overhead on `M = 16` forces `MXFP8` presets to leave the Action Expert in BF16 on both models (`4.17 ms` / `3.55 ms` `Mix` time vs `2.83 ms` / `1.89 ms` under HiF8).

Ascend 950DT natively implements **HiFloat8 (`HiF8`)**, a tapered 8-bit floating-point format engineered specifically for per-tensor scaling without block-scale side buffers. This report documents XInfer's end-to-end **Calibrated Per-Tensor Static HiF8** (`quantization="hif8"`) design—from numerical representation and offline calibration to architecture-aware attention, 21 fused kernels, and full CANN 9.3.0 empirical validation—while maintaining zero intrusion into CUDA/NV, platform, and RPU code paths.

## 2. HiFloat8 Tapered Numeric Format

Unlike uniform-exponent FP8 (`E4M3` max `448`, `E5M2` 2-bit mantissa), **HiFloat8** allocates bits via a Huffman-coded dot/exponent/mantissa prefix (`1` sign bit + variable exponent + tapered mantissa, round-half-away-from-zero, `0x80` NaN sentinel, `xinfer/ops/reference/hifloat8.py`):

| Magnitude Regime (`\|v\|`) | Effective Mantissa Bits | Representation Role |
|---|---|---|
| `[0.0625, 16]` (`2^-4` to `2^4`) | **3 bits** (`0.5` ULP ≈ `3.1%` max relative error) | High-density core holding >99% of normalized weights and activations |
| `[1/256, 0.0625)` and `(16, 256]` | **2 bits** | Tapered headroom absorbing mild channel outliers without hard clipping |
| `(256, 32768]` and subnormals down to `2^-22` | **1 bit / 0 bits** | Wide dynamic tail preventing catastrophic saturation on rare sink tokens |

Two hardware properties make HiFloat8 uniquely suited to Ascend 950DT VLA serving:
1. **Per-Tensor Scalar Scaling**: a single FP32 scalar `scale` per weight tensor and per activation tensor eliminates E8M0 block-scale memory traffic, `SWIZZLE_32_4_4` scale repacking, and dynamic `amax` reductions during inference.
2. **Native Arch35 Vector & Cube Execution**: `asc_float2hif8_rna_sat` packs FP32 registers directly into `hifloat8_t` in fused vector epilogues, while `aclnnQuantMatmulWeightNz` (`FRACTAL_NZ` pre-formatted weights) and custom Arch35 `hifloat8_t` Cube kernels execute both large-M GEMMs and small-M (`M = 16`) Action projections directly on Cube units.

## 3. Calibrated Per-Tensor Static HiF8 Methodology

For general Ascend LLM quantization pipelines, CANN provides [msModelSlim](https://gitcode.com/Ascend/msit/tree/master/msmodelslim) and [cann/ops-nn](https://gitcode.com/cann/ops-nn). XInfer's lightweight VLA exporter (`tools/quantize_hif8.py`) delegates hardware encoding to CANN `torch_npu.npu_quantize`, reuses XInfer's native model weight mappings, and consolidates offline calibration into a single default, zero-configuration, zero-runtime-overhead pipeline:

### 3.1 1D MSE Weight Scaling and Joint Fused-Projection Calibration

Let $Q_{\mathrm{HiF8}}(\mathbf{Z}; s)$ denote per-tensor HiFloat8 encoding at scalar scale $s > 0$ (delegated to `torch_npu.npu_quantize(..., torch_npu.hifloat8)` on NPU or XInfer's bit-exact LUT encoder on CPU), and let $\widehat{\mathbf{Z}}(s) = D_{\mathrm{HiF8}}\!\bigl(Q_{\mathrm{HiF8}}(\mathbf{Z}; s),\, s\bigr)$ denote its dequantized FP32 reconstruction. Naive $\lVert\mathbf{W}\rVert_{\max} / 16$ scaling maps a single extreme weight entry to `16`, pushing bulk weights out of the 3-bit mantissa core `[0.0625, 16]` whenever a tensor has heavy tails. Instead, for any standalone linear weight $\mathbf{W} \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{in}}}$, `quantize_weight(w, mode="mse")` searches a 31-point scale grid that permits rare tail entries (up to $16 / 0.40 = 40$ ) to spill safely into HiFloat8's 2-bit `(16, 256]` tapered band without saturation:

$$
\mathcal{G}_w(\mathbf{W}) = \left\{\alpha \cdot \frac{\lVert\mathbf{W}\rVert_{\max}}{16} \;\colon\; \alpha \in \mathrm{linspace}(0.40,\, 1.00,\, 31)\right\}, \qquad s_w^\star = \arg\min_{s_w \in \mathcal{G}_w(\mathbf{W})} \bigl\lVert\mathbf{W} - \widehat{\mathbf{W}}(s_w)\bigr\rVert_F^2
$$

This 1D MSE search achieves `31.53–31.55 dB` deployed weight SQNR across Vision, Prefill, and Action stages (exceeding `1×128` MXFP8's `31.51 dB`).

**Why runtime-fused projections require joint shared-scale export**: in `WALL-OSS-1.0-Nano`, 72 checkpoint projections—`(q_proj, k_proj, v_proj)` across 6 full-attention prefill blocks and 6 action blocks, plus `(in_proj_qkv, in_proj_z)` across 18 Gated DeltaNet blocks—are stored under separate safetensors keys on disk, yet fused into 24 single-GEMM operators at runtime, each accepting a single scalar `weight_scale` and `act_scale`. If each slice $k$ is calibrated independently at its own $s_{w,k}$ and then dequantized and re-quantized to $s_{\max} = \max_k s_{w,k}$ when merged by the loader, the mismatch discards individually tuned scales and injects an avoidable second rounding pass (depressing deployed weight SQNR across those 72 fused projections from `31.55 dB` to `29.92 dB`, with worst-slice SQNR dropping to `26.41 dB`).

**Joint fused-group calibration and lossless `uint8` loader permutation**: `tools/quantize_hif8.py` derives all runtime-fused sibling groups $(\mathbf{W}_1, \dots, \mathbf{W}_m)$ directly from the optimized weight mapping (`_collect_fused_groups`). Given their shared input activation reservoir $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{in}}}$ and streaming peak $a_{\max} = \max_{1 \le k \le m} a_{\max, k}$, `solve_fused_group` concatenates the original FP32 weights vertically and solves one shared $(s_w^\star, s_a^\star)$:

$$
\mathbf{W}_{\mathrm{cat}} = \begin{bmatrix} \mathbf{W}_1 \\ \vdots \\ \mathbf{W}_m \end{bmatrix}, \qquad s_w^\star = \arg\min_{s_w \in \mathcal{G}_w(\mathbf{W}_{\mathrm{cat}})} \bigl\lVert\mathbf{W}_{\mathrm{cat}} - \widehat{\mathbf{W}}_{\mathrm{cat}}(s_w)\bigr\rVert_F^2
$$

$$
s_a^\star = \arg\min_{s_a \in \mathcal{G}_a(\mathbf{X}, a_{\max})} L_{\mathrm{rel}}\!\Bigl(\mathbf{X}\mathbf{W}_{\mathrm{cat}}^\top,\; \widehat{\mathbf{X}}(s_a)\widehat{\mathbf{W}}_{\mathrm{cat}}(s_w^\star)^\top\Bigr)
$$

Each slice $k \in \{1, \dots, m\}$ is exported under its original schema-v1 safetensors key as $Q_{\mathrm{HiF8}}(\mathbf{W}_k; s_w^\star)$ carrying identical $(s_w^\star, s_a^\star)$. Because elementwise quantization under a common scalar scale commutes with any row concatenation or row permutation $\Pi$:

$$
\Pi\bigl(Q_{\mathrm{HiF8}}(\mathbf{W}_1; s_w^\star),\, \dots,\, Q_{\mathrm{HiF8}}(\mathbf{W}_m; s_w^\star)\bigr) \equiv Q_{\mathrm{HiF8}}\bigl(\Pi(\mathbf{W}_1, \dots, \mathbf{W}_m);\, s_w^\star\bigr)
$$

`xinfer/loader/hif8.py` verifies matching slice scales and applies $\Pi$ directly on the encoded `uint8` rows (`torch.cat` for prefill QKV / GDN `qkv_z`, head-interleaved `q_k_v_gate` for action QKV+gate) with **zero second quantization**, guaranteeing bit-exact parity between exported safetensors and Loader-deployed runtime weights (`31.54 dB` deployed weight SQNR across all 72 fused projections, minimum `31.45 dB`).

### 3.2 Tapered-Headroom Balanced Output-MSE Static Activation Calibration

Static per-tensor quantization completely removes runtime `amax` reductions—cutting hundreds of synchronization barriers out of `NPUGraph` capture—provided `act_scale` balances rare sink-token peaks against bulk-token fidelity. Across 16 LIBERO calibration observations, `LayerStats` intercepts inputs at the exact linear matmul boundary (`mod.quant.apply`, i.e., post-norm and post-SwiGLU), recording the exact global peak $a_{\max} = \max_{t,i} \lvert X_{t,i} \rvert$, per-channel peaks $c_i = \max_t \lvert X_{t,i} \rvert$, and a bounded token reservoir $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{in}}}$ (with $T \le 2048$, combining top $1/8$ peak-norm tokens with uniform stratified samples).

`_solve_output_mse_act_scale` builds a 24-point log-spaced candidate grid over $[s_{\mathrm{lo}}, s_{\max}]$ unioned with $\{s_{\mathrm{amax}16}\}$, denoted $\mathcal{G}_a(\mathbf{X}, a_{\max})$:

$$
s_{\min} = \max\!\left(\frac{a_{\max}}{128},\, 10^{-12}\right), \quad s_{\mathrm{amax}16} = \max\!\left(\frac{a_{\max}}{16},\, 10^{-12}\right), \quad s_{\max} = \max\!\left(\frac{a_{\max}}{8},\, s_{\mathrm{amax}16}\right)
$$

$$
s_{\mathrm{lo}} = \max\!\left(s_{\min},\; \min\!\left(s_{\mathrm{amax}16},\; 0.25 \cdot \frac{Q_{0.99}(\lvert\mathbf{X}\rvert)}{16}\right)\right)
$$

Enforcing $s_a \ge a_{\max} / 128$ guarantees zero clipping across all calibration tokens—rare outliers in $(16\, s_a, 128\, s_a]$ land safely in HiFloat8's 2-bit `(16, 256]` tapered headroom while bulk tokens remain inside `[0.0625, 16]`. Given reference output $\mathbf{Y}_{\mathrm{ref}} \in \mathbb{R}^{T \times d_{\mathrm{out}}}$ (defaulting to $\mathbf{X}\mathbf{W}^\top + \mathbf{1}_T \mathbf{b}^\top$ with $\mathbf{1}_T \in \mathbb{R}^{T}$ ) and quantized layer output $\widehat{\mathbf{Y}}(s_a) = \widehat{\mathbf{X}}(s_a)\widehat{\mathbf{W}}(s_w^\star)^\top + \mathbf{1}_T \mathbf{b}^\top$, `tools/quantize_hif8.py` selects $s_a^\star = \arg\min_{s_a \in \mathcal{G}_a(\mathbf{X}, a_{\max})} L_{\mathrm{rel}}\bigl(\mathbf{Y}_{\mathrm{ref}},\, \widehat{\mathbf{Y}}(s_a)\bigr)$ under the balanced global and per-token relative MSE objective:

$$
L_{\mathrm{rel}}\bigl(\mathbf{Y}_{\mathrm{ref}},\, \widehat{\mathbf{Y}}(s_a)\bigr) = 0.5 \cdot \frac{\sum_{t=1}^{T} \lVert\mathbf{y}_{\mathrm{ref}, t} - \hat{\mathbf{y}}_t(s_a)\rVert_2^2}{\max\!\left(\sum_{t=1}^{T} \lVert\mathbf{y}_{\mathrm{ref}, t}\rVert_2^2,\, 10^{-12}\right)} + 0.5 \cdot \frac{1}{T}\sum_{t=1}^{T} \frac{\lVert\mathbf{y}_{\mathrm{ref}, t} - \hat{\mathbf{y}}_t(s_a)\rVert_2^2}{\max\!\left(\lVert\mathbf{y}_{\mathrm{ref}, t}\rVert_2^2,\, 10^{-12}\right)}
$$

Weighting global energy and per-token relative error equally prevents a single high-norm sink token from dominating the sum of squares and starving bulk tokens of 3-bit mantissa resolution.

### 3.3 Upstream-Protected Closed-Loop Full-MLP SwiGLU Outlier Balancing

Consider a SwiGLU MLP block with input $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{in}}}$, fused upstream weight $\mathbf{W}_{\mathrm{gu}} = [\mathbf{W}_{\mathrm{gate}}^\top, \mathbf{W}_{\mathrm{up}}^\top]^\top \in \mathbb{R}^{2 d_{\mathrm{ff}} \times d_{\mathrm{in}}}$ (with optional bias $\mathbf{b}_{\mathrm{gu}} = [\mathbf{b}_{\mathrm{gate}}^\top, \mathbf{b}_{\mathrm{up}}^\top]^\top \in \mathbb{R}^{2 d_{\mathrm{ff}}}$ ), and downstream projection $\mathbf{W}_{\mathrm{dn}} \in \mathbb{R}^{d_{\mathrm{out}} \times d_{\mathrm{ff}}}$ (with optional bias $\mathbf{b}_{\mathrm{dn}} \in \mathbb{R}^{d_{\mathrm{out}}}$ ). In several blocks, `mlp.down` inputs exhibit extreme channel-wise crest factors (`amax / median > 16`) that depress naive per-tensor activation SQNR below `27 dB`. `tools/quantize_hif8.py` resolves this by treating `gate_up -> SiLU * mul -> down` as a single coupled quantized block in three concrete steps:

**Step 1 — Exact algebraic equivariance and why isolated `down_proj` optimization breaks under per-tensor HiF8**: because the `up` branch enters the elementwise product linearly, any positive channel vector $\mathbf{s} = (s_1, \dots, s_{d_{\mathrm{ff}}})^\top > \mathbf{0}$ satisfies the exact real-arithmetic identity:

$$
\begin{aligned}
&\Bigl(\mathrm{SiLU}(\mathbf{X}\mathbf{W}_{\mathrm{gate}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{gate}}^\top) \odot \bigl((\mathbf{X}\mathbf{W}_{\mathrm{up}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{up}}^\top)\mathrm{diag}(\mathbf{s})^{-1}\bigr)\Bigr)\bigl(\mathbf{W}_{\mathrm{dn}}\mathrm{diag}(\mathbf{s})\bigr)^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top \\
&\quad \equiv \Bigl(\mathrm{SiLU}(\mathbf{X}\mathbf{W}_{\mathrm{gate}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{gate}}^\top) \odot (\mathbf{X}\mathbf{W}_{\mathrm{up}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{up}}^\top)\Bigr)\mathbf{W}_{\mathrm{dn}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top
\end{aligned}
$$

Under single-scale per-tensor quantization, however, rescaling $(\mathbf{W}_{\mathrm{up}} \to \mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\mathrm{up}},\, \mathbf{W}_{\mathrm{dn}} \to \mathbf{W}_{\mathrm{dn}}\mathrm{diag}(\mathbf{s}))$ couples the upstream and downstream projections in three ways:
1. *Upstream `up_proj` mantissa underflow*: `gate_up` quantizes $\mathbf{W}_{\mathrm{gate}}$ and $\mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\mathrm{up}}$ under **one shared** $s_{w,\mathrm{gu}}$. Whenever the post-SwiGLU spike $c_j$ of channel $j$ originates from $\mathrm{SiLU}(\mathrm{gate}_j)$ while row $\mathbf{W}_{\mathrm{up}, j, :}$ has normal or small magnitude, dividing by a large $s_j$ pushes $\lvert\mathbf{W}_{\mathrm{up}, j, :}\rvert / (s_j s_{w,\mathrm{gu}})$ below `0.0625` into coarse 2-bit/1-bit subnormal bins, and downstream $\mathbf{W}_{\mathrm{dn}, :, j} \cdot s_j$ amplifies that rounding noise back by $s_j$.
2. *Shared `gate_up` scale shift*: shrinking the `up` half alters the joint histogram of $\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s})$, shifting its 1D MSE optimum $s_{w,\mathrm{gu}}(\mathbf{s})$ and perturbing $\mathbf{W}_{\mathrm{gate}}$ rounding prior to non-linear $\mathrm{SiLU}$.
3. *Non-linear post-SwiGLU activation drift*: at runtime, `down_proj` consumes the quantized upstream SwiGLU hidden state $\widehat{\mathbf{H}}(\mathbf{s}) = \mathrm{SiLU}(\widehat{\mathbf{G}}(\mathbf{s})) \odot \widehat{\mathbf{U}}(\mathbf{s})$ rather than idealized $\mathbf{H}_{\mathrm{raw}} \oslash \mathbf{s}^\top$. Selecting $\mathbf{s}$ on idealized $\mathbf{H}_{\mathrm{raw}} \oslash \mathbf{s}^\top$ can reduce local `down_proj` error while increasing total MLP output error.

**Step 2 — Dual-bounded channel-scale construction (`compute_swiglu_balance_scales`)**: let $c_j = \max_t \lvert H_{\mathrm{raw}, t, j} \rvert$ for $j \in \{1, \dots, d_{\mathrm{ff}}\}$ denote the streaming per-channel peak of `mlp.down` inputs and $\mathcal{J}_+ = \{j \colon c_j > 0\}$. Balancing is triggered only when $\lvert\mathcal{J}_+\rvert \ge 16$ and the crest ratio exceeds $\tau_{\mathrm{crest}} = 16$:

$$
\frac{\max_j c_j}{\max\!\bigl(\mathrm{median}_{k \in \mathcal{J}_+}(c_k),\, 10^{-12}\bigr)} > 16, \qquad a_{\mathrm{target}} = \max\!\Bigl(1.5 \cdot Q_{0.95}\bigl(\{c_k\}_{k \in \mathcal{J}_+}\bigr),\; 4.0 \cdot \mathrm{median}_{k \in \mathcal{J}_+}(c_k),\; 10^{-12}\Bigr)
$$

(Low-crest MLPs immediately keep $\mathbf{s}^\star = \mathbf{1}$.) For triggered MLPs, every channel $j$ is simultaneously bounded by a **downstream `down_proj` column-growth cap** $s_{\mathrm{dn}, j}^{\max}(\gamma)$ and an **upstream `gate_up` 3-bit mantissa-protection cap** $s_{\mathrm{up}, j}^{\max}(\eta)$:

$$
s_{\mathrm{dn}, j}^{\max}(\gamma) = \mathrm{clamp}\!\left(\frac{\gamma \cdot \max\bigl(\lVert\mathbf{W}_{\mathrm{dn}}\rVert_{\max},\, 10^{-12}\bigr)}{\max\bigl(\lVert\mathbf{W}_{\mathrm{dn}, :, j}\rVert_\infty,\, 10^{-12}\bigr)},\; 1,\; 32\right)
$$

$$
s_{\mathrm{up}, j}^{\max}(\eta) = \mathrm{clamp}\!\left(\frac{\mathrm{RMS}(\mathbf{W}_{\mathrm{up}, j, :})}{\max\bigl(\eta \cdot s_{w,\mathrm{gate}}^\star,\, 10^{-12}\bigr)},\; 1,\; 32\right), \qquad \mathrm{RMS}(\mathbf{W}_{\mathrm{up}, j, :}) = \sqrt{\frac{1}{d_{\mathrm{in}}}\sum_{i=1}^{d_{\mathrm{in}}} W_{\mathrm{up}, j, i}^2}
$$

where $s_{w,\mathrm{gate}}^\star$ is the standalone 1D MSE weight scale of $\mathbf{W}_{\mathrm{gate}}$ and $\eta = 0.25 = 4 \times 0.0625$ guarantees that every rescaled `up_proj` row maintains its RMS at least $4\times$ above HiFloat8's `0.0625` 3-bit core boundary—so spikes originating from `gate_proj` automatically clamp $s_j$ near $1$ whenever $\mathbf{W}_{\mathrm{up}, j, :}$ itself is not large. Combining damping exponent $\beta$ with both caps yields the closed-form candidate vector $\mathbf{s}(\beta, \gamma)$:

$$
s_j(\beta, \gamma) = \begin{cases} \min\!\Bigl(\max(c_j / a_{\mathrm{target}},\, 1)^{\beta},\; s_{\mathrm{dn}, j}^{\max}(\gamma),\; s_{\mathrm{up}, j}^{\max}(0.25)\Bigr), & c_j > 0 \\ 1, & c_j = 0 \end{cases}
$$

evaluated across $(\beta, \gamma) \in \{(0.50, 1.10),\, (0.50, 1.50),\, (0.75, 1.10),\, (0.75, 1.50),\, (0.75, 2.20)\}$, deduplicating nearly identical vectors (at tolerance $\mathrm{rtol} = \mathrm{atol} = 10^{-3}$ ) and retaining candidates with $\max_j s_j > 1.05$ to form the candidate set $\mathcal{S}$.

**Step 3 — Closed-loop quantized MLP simulation and joint scale selection (`apply_swiglu_balancing`)**: on the collected upstream MLP input reservoir $\mathbf{X} \in \mathbb{R}^{T \times d_{\mathrm{in}}}$ (with streaming input peak $a_{\max,\mathrm{gu}}$ ), we first compute the exact BF16 MLP reference output matching hardware BF16 intermediate rounding:

$$
[\mathbf{G}_{\mathrm{ref}},\, \mathbf{U}_{\mathrm{ref}}] = \mathrm{BF16}\bigl(\mathbf{X}\mathbf{W}_{\mathrm{gu}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{gu}}^\top\bigr), \quad \mathbf{H}_{\mathrm{ref}} = \mathrm{BF16}\bigl(\mathrm{SiLU}(\mathbf{G}_{\mathrm{ref}}) \odot \mathbf{U}_{\mathrm{ref}}\bigr), \quad \mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}} = \mathbf{H}_{\mathrm{ref}}\mathbf{W}_{\mathrm{dn}}^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top
$$

Rather than substituting a hypothetical $\mathbf{H}_{\mathrm{raw}} \oslash \mathbf{s}^\top$, `apply_swiglu_balancing` evaluates both the unbalanced baseline $\mathbf{s} = \mathbf{1}$ and every candidate $\mathbf{s} \in \mathcal{S}$ through the full quantized MLP forward:

**(3a) Trial-quantize upstream `gate_up`**: form rescaled parameters $\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}) = [\mathbf{W}_{\mathrm{gate}}^\top,\, (\mathrm{diag}(\mathbf{s})^{-1}\mathbf{W}_{\mathrm{up}})^\top]^\top$ and $\tilde{\mathbf{b}}_{\mathrm{gu}}(\mathbf{s}) = [\mathbf{b}_{\mathrm{gate}}^\top,\, (\mathbf{b}_{\mathrm{up}} \oslash \mathbf{s})^\top]^\top$, and solve upstream scales $(s_{w,\mathrm{gu}}^\star(\mathbf{s}),\, s_{a,\mathrm{gu}}^\star(\mathbf{s}))$ via `solve_layer` on $(\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}), \mathbf{X}, a_{\max,\mathrm{gu}})$, requiring $\mathrm{SQNR}\bigl(\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}), \widehat{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s})\bigr) \ge 30.8\text{ dB}$ for every balanced candidate $\mathbf{s} \in \mathcal{S}$.

**(3b) Recompute true quantized SwiGLU hidden activations** $\widehat{\mathbf{H}}(\mathbf{s})$ (`_quantized_swiglu_hidden`, matching the fused AscendC `hf8_swiglu_static_quant` epilogue where the BF16 Cube GEMM output is unpacked to FP32 for $\mathrm{SiLU}(\mathrm{gate}) \odot \mathrm{up}$ and encoded directly from FP32 to HiF8 via `torch_npu.npu_quantize` without an intermediate BF16 cast—verified at `0 / 7,864,320` mismatches against `hf8_swiglu_static_quant` and the CPU LUT encoder):

$$
[\widehat{\mathbf{G}}(\mathbf{s}),\, \widehat{\mathbf{U}}(\mathbf{s})] = \mathrm{BF16}\!\Bigl(\widehat{\mathbf{X}}\bigl(s_{a,\mathrm{gu}}^\star(\mathbf{s})\bigr)\widehat{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s})^\top + \mathbf{1}_T \tilde{\mathbf{b}}_{\mathrm{gu}}(\mathbf{s})^\top\Bigr), \qquad \widehat{\mathbf{H}}(\mathbf{s}) = \mathrm{SiLU}\bigl(\widehat{\mathbf{G}}(\mathbf{s})\bigr) \odot \widehat{\mathbf{U}}(\mathbf{s})
$$

**(3c) Calibrate downstream `down_proj` directly on** $\widehat{\mathbf{H}}(\mathbf{s})$ **against** $\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}}$: form $\widetilde{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s}) = \mathbf{W}_{\mathrm{dn}}\mathrm{diag}(\mathbf{s})$, solve 1D MSE weight scale $s_{w,\mathrm{dn}}^\star(\mathbf{s})$ with the same floor $\mathrm{SQNR}\bigl(\widetilde{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s}), \widehat{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s})\bigr) \ge 30.8\text{ dB}$ for $\mathbf{s} \in \mathcal{S}$, set global-safe post-SwiGLU peak $\tilde{a}_{\max,\mathrm{dn}}(\mathbf{s}) = \max\bigl(\max_j (c_j / s_j),\, \lVert\widehat{\mathbf{H}}(\mathbf{s})\rVert_{\max}\bigr)$, and optimize `down_proj`'s static `act_scale` directly against the end-to-end BF16 MLP output:

$$
s_{a,\mathrm{dn}}^\star(\mathbf{s}) = \arg\min_{s_a \in \mathcal{G}_a(\widehat{\mathbf{H}}(\mathbf{s}),\, \tilde{a}_{\max,\mathrm{dn}}(\mathbf{s}))} L_{\mathrm{rel}}\!\Bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\; \widehat{\mathbf{H}}(\mathbf{s}; s_a)\widehat{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s})^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top\Bigr)
$$

**(3d) Full-MLP selection with strict improvement gate**: let $\mathcal{S}_{\mathrm{valid}} \subseteq \mathcal{S}$ denote the candidates satisfying the $30.8\text{ dB}$ weight-SQNR floor on both $\widetilde{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s})$ and $\widetilde{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s})$, and let $\widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s}) = \widehat{\mathbf{H}}\bigl(\mathbf{s}; s_{a,\mathrm{dn}}^\star(\mathbf{s})\bigr)\widehat{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s})^\top + \mathbf{1}_T \mathbf{b}_{\mathrm{dn}}^\top$. We select:

$$
\begin{aligned}
\mathbf{s}_{\mathrm{cand}}^\star &= \arg\min_{\mathbf{s} \in \mathcal{S}_{\mathrm{valid}}} L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s})\bigr) \\
\mathbf{s}^\star &= \begin{cases} \mathbf{s}_{\mathrm{cand}}^\star, & \mathcal{S}_{\mathrm{valid}} \neq \emptyset \;\text{ and }\; L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{s}_{\mathrm{cand}}^\star)\bigr) < 0.99 \cdot L_{\mathrm{rel}}\!\bigl(\mathbf{Y}_{\mathrm{MLP}}^{\mathrm{BF16}},\, \widehat{\mathbf{Y}}_{\mathrm{MLP}}(\mathbf{1})\bigr) \\ \mathbf{1}, & \text{otherwise} \end{cases}
\end{aligned}
$$

When $\mathbf{s}^\star \neq \mathbf{1}$ improves full quantized MLP relative loss by at least `1%`, both jointly calibrated quantized matrices $(\widehat{\mathbf{W}}_{\mathrm{gu}}(\mathbf{s}^\star), s_{w,\mathrm{gu}}^\star(\mathbf{s}^\star), s_{a,\mathrm{gu}}^\star(\mathbf{s}^\star))$ and $(\widehat{\mathbf{W}}_{\mathrm{dn}}(\mathbf{s}^\star), s_{w,\mathrm{dn}}^\star(\mathbf{s}^\star), s_{a,\mathrm{dn}}^\star(\mathbf{s}^\star))$ (plus $\tilde{\mathbf{b}}_{\mathrm{gu}}(\mathbf{s}^\star)$ when biased) are emitted directly; otherwise $\mathbf{s}^\star = \mathbf{1}$ leaves the block weights and `mlp.down`'s own peak-stratified post-SwiGLU reservoir untouched for standalone `solve_layer` calibration. Because all rescaling and scale calibration happen offline inside the single default `tools/quantize_hif8.py` pass (zero extra CLI options), runtime inference incurs **0.0 µs extra latency** and **0 lines of extra kernel/model code**, selecting 35 `(gate_up, down)` pairs (`70` projections) on `WALL-OSS-0.5` and 19 pairs (`38` projections) on `WALL-OSS-1.0-Nano`.

## 4. Architecture-Aware Attention and Hybrid Linear Attention

A key finding of this study is that quantizing attention cores cannot be applied blindly across Transformer families—attention logit dynamic range and CANN 9.3.0 hardware contracts dictate an architecture-aware boundary controlled by a single option, `quantize_attention`:

| Model & Attention Module | Logit Structure & Hardware Boundary | Production HiF8 Policy |
|---|---|---|
| **WALL-OSS-0.5** Qwen2.5-VL LLM Prefill & Action | No QK-Norm; large Q/K biases drive `max\|S\| ≈ 1,765`. Even BF16 Q with HiF8 K induces `\|ΔS\| ≈ 40` logit drift before Softmax (collapsing Layer 0/27 attention SQNR to `5.4–7.7 dB`). Moreover, CANN 9.3.0 FIA V5 FullQuant targets MLA Mode 18 rather than general GQA. | `quantize_attention=False`: keep zero-copy BF16 FIA V5 & TileLang `attention_kvcache`; quantize all 418 Q/K/V/O and MLP linear projections in HiF8. |
| **WALL-OSS-1.0-Nano** Qwen3.5 Full-Attention (6 layers) | Zero-centered **QK-Norm** bounds Q/K norms and keeps Softmax logits well within `O(10)`. Custom Arch35 HiF8 Cube Attention kernels execute `Q@K^T` and `P@V` in `hifloat8_t` with FP32 Softmax accumulation (`hf8_cube_causal_prefill_d256`, `hf8_cube_gated_kvcache_action_scan64_d256`, single-launch TileLang `hf8_quant_prompt_kv`). | `quantize_attention=True`: HiF8 Cube Attention on Prefill & Action; Vision ViT stays on BF16 FIA V5 (`432 µs` across 24 blocks). |
| **WALL-OSS-1.0-Nano** Gated DeltaNet (18 layers) | Large input/output projections (`in_proj_qkv`, `in_proj_z`, `out_proj`) dominate compute and tolerate per-tensor HiF8 cleanly. In contrast, exponential decay gates (`in_proj_a`, `in_proj_b`, width `2 * hv`) and the recurrent state update (`chunk_gated_delta_rule`) are tiny (`< 1%` FLOPs) yet highly sensitive to exponent rounding. | Split projection in loader (`qkv_z_q` HiF8 + `ba` BF16) + fused `hf8_gdr_gate_rmsnorm_quant` epilogue feeding `out_proj`; keep `in_a`/`in_b` and chunk recurrence in BF16. |

> **Why we evaluated and declined `K - μ_K` shift rescue on WALL-OSS-0.5**: while subtracting per-head key means recovers `+22.7 dB` of Softmax stability in mathematical simulation by removing the constant bias offset (`softmax(q(k - μ_K)^T) = softmax(qk^T)`), executing the extra runtime reduction and custom `D=128` GQA Cube Attention on `WALL-OSS-0.5` offers negligible latency upside over CANN 9.3.0's already-optimal zero-copy BF16 FIA V5 (`1.70 ms` across all 67 calls) while adding complexity. Retaining BF16 FIA on `WALL-OSS-0.5` and enabling custom `D=256` HiF8 Cube Attention on `WALL-OSS-1.0-Nano` is the Pareto-optimal boundary.

## 5. Operator Fusion and Zero-Overhead NPUGraph Architecture

The Ascend backend organizes BF16 (`backends/ascend/bf16/`), optimized MXFP8 (`backends/ascend/mxfp8/`, backed by 10 runtime-shape-generic AscendC SIMD `1×128` kernels under `src/mxfp8/` and load-time `FRACTAL_NZ` weights), and HiF8 (`backends/ascend/hif8/`, sharing `mx_qkv_bias_rope_kvcache` for `WALL-OSS-0.5` QKV+bias+RoPE+KV-cache) cleanly in dedicated subdirectories. All custom HiF8 device kernels live under `xinfer/ops/backends/ascend/src/hif8/` (21 kernels total, all exported with typed TVM-FFI faces in `hif8/aot_glue.cc`, verified by `aot_glue_gen.py --check`):

| Kernel Family | Implementation | Count | Role in VLA Forward Pass |
|---|---|---:|---|
| TileLang `.py` Vector (`ROUND_H` -> `asc_float2hif8_rna_sat`) | `quantize.py`, `activation_quant.py`, `norm_quant.py`, `adarms_quant.py`, `gdn_epilogue.py`, `qkv_rope.py` | 7 | `hf8_scale_to_qparam`, `hf8_scale_to_qparam_bias`, `hf8_gelu_static_quant`, `hf8_add_rmsnorm_keep_quant`, `hf8_modulated_rmsnorm_quant`, `hf8_gdr_gate_rmsnorm_quant`, `hf8_quant_prompt_kv` |
| Runtime-Shape-Generic `STATIC_ASCENDC` Vector (`.asc`) | `_vec_static_common.h` | 10 | Hot fused quantizers (`hf8_static_quant`, `hf8_swiglu_static_quant`, `hf8_gelu_tanh_static_quant`, `hf8_rmsnorm_static_quant`, `hf8_layernorm_static_quant`, `hf8_gated_residual_modulated_rmsnorm_quant`, `hf8_double_adarmsnorm_gated_residual_quant`, `hf8_qkv_norm_rope_kvcache_hf8`, `hf8_qkv_norm_rope_prefill_hf8`, `hf8_qkv_rope_split`) |
| `STATIC_ASCENDC` Cube `hifloat8_t` (`.asc`) | `smallm_cube.asc`, `_cube_attn_common.h` | 4 | `hf8_smallm_cube` (Action `M=16` GEMMs) + `hf8_cube_causal_prefill_d256`, `hf8_cube_gated_kvcache_action_scan64_d256`, `hf8_action_splitkv_reduce_gate_d256` (up to `n_chunks = 64`) |

Three critical graph-execution optimizations eliminate host/device waste inside `NPUGraph`:
1. **Load-Time `FRACTAL_NZ` Weight Pre-Formatting**: all quantized `weight_q` tensors are transposed and converted via `torch_npu.npu_format_cast(..., ACL_FORMAT_FRACTAL_NZ)` once at model load, achieving **`0` `TransData` kernels** during inference.
2. **Pre-Cached `uint64` Scale & Bias Tuples Inside `NPUGraph`**: `hif8/matmul.py` caches `(w_q_nz, qparam_u64, bias_f32)` keyed by tensor identity and version (`-1` for immutable inference-mode tensors) during warmup and hits the cache directly during `NPUGraph` capture—yielding **`0` `hf8_scale_to_qparam*` kernel launches** per steady-state request.
3. **Single-Launch Prefill KV Quantization & Fused Residual Norms**: `WALL-OSS-1.0-Nano` quantizes each full-attention layer's `[2, 1, kv_h, P, 256]` prompt KV slot via a single TileLang `hf8_quant_prompt_kv` launch (`6` launches total per request), while `WALL-OSS-0.5` fuses residual add + RMSNorm + static HiF8 quantization into `hf8_rmsnorm_static_add_device` (`488` fused launches per request).

## 6. Empirical Accuracy Evaluation

### 6.1 Per-Block Deployed Weight, Activation, and Output SQNR

Figure 1 reports per-block Weight and Activation SQNR across all 418 quantized linear layers of **WALL-OSS-0.5** and all 296 quantized linear layers of **WALL-OSS-1.0-Nano**, evaluated on held-out LIBERO observations comparing `MXFP8 (1×128)` against **Calibrated Per-Tensor Static HiF8**. All HiF8 metrics are measured directly on the **Loader-deployed runtime weights and scales** consumed by NPU kernels (verifying `0` load-time re-quantizations across all 72 fused QKV / GDN `qkv_z` projections on `WALL-OSS-1.0-Nano`).

![Per-Block Weight & Activation SQNR Comparison](assets/hif8_sqnr_comparison.png)

| Model | Stage (Layers) | Weight SQNR: MXFP8 / HiF8 | Activation SQNR: MXFP8 / HiF8 | Output SQNR: MXFP8 / HiF8 |
|---|---|---:|---:|---:|
| WALL-OSS-0.5 | Vision (130) | 31.50 / **31.54 dB** | 31.53 / **31.76 dB** | 32.47 / **32.66 dB** |
| WALL-OSS-0.5 | VLM Prefill (144) | 31.51 / **31.53 dB** | 31.47 / 31.38 dB | 31.03 / 30.98 dB |
| WALL-OSS-0.5 | Action Expert (144) | 31.50 / **31.55 dB** | 31.49 / **31.63 dB** | 33.73 / **33.86 dB** |
| **WALL-OSS-0.5** | **All Quantized (418)** | **31.51 / 31.54 dB (+0.03)** | **31.49 / 31.59 dB (+0.10)** | **32.42 / 32.51 dB (+0.09)** |
| WALL-OSS-1.0-Nano | Vision (98) | 31.51 / **31.55 dB** | 31.48 / **31.55 dB** | 30.77 / 30.74 dB |
| WALL-OSS-1.0-Nano | VLM Prefill (126) | 31.51 / **31.54 dB** | 31.45 / **31.62 dB** | 30.07 / **30.18 dB** |
| WALL-OSS-1.0-Nano | Action Expert (72) | 31.51 / **31.53 dB** | 31.50 / **31.53 dB** | 29.26 / **29.29 dB** |
| **WALL-OSS-1.0-Nano** | **All Quantized (296)** | **31.51 / 31.54 dB (+0.03)** | **31.47 / 31.58 dB (+0.11)** | **30.10 / 30.15 dB (+0.05)** |

**What Figure 1 reveals**:
- **Single-scale per-tensor HiF8 outperforms `1×128` block-scaled MXFP8 across Weight, Activation, and Output SQNR simultaneously on both VLA architectures**: `31.54` vs `31.51 dB` Weight SQNR, `31.59` vs `31.49 dB` Activation SQNR, and `32.51` vs `32.42 dB` Output SQNR on `WALL-OSS-0.5`; `31.54` vs `31.51 dB` Weight SQNR, `31.58` vs `31.47 dB` Activation SQNR, and `30.15` vs `30.10 dB` Output SQNR on `WALL-OSS-1.0-Nano`.
- **Joint fused-projection scale calibration + direct `uint8` loader permutation** eliminates all 72 load-time QKV / GDN `qkv_z` re-quantizations on `WALL-OSS-1.0-Nano`, keeping deployed fused-layer weight SQNR at `31.54 dB` (minimum `31.45 dB`, vs `29.92 dB` mean / `26.41 dB` minimum under post-hoc `s_max` re-quantization) and raising fused-layer output SQNR by `+1.07 dB` (`30.59` vs `29.52 dB`).
- **Upstream-protected closed-loop full-MLP SwiGLU balancing** eliminates severe `mlp.down` activation spikes (`WALL-OSS-0.5` worst-layer activation SQNR floor rises `+1.32 dB` from `24.81` to `26.13 dB`) while preserving `31.53–31.55 dB` deployed weight SQNR across Action Expert blocks—rejecting false-positive rescalings where `gate_proj`-driven crests would have eroded `up_proj` mantissa precision.

### 6.2 40-Trajectory LIBERO Open-Loop Action Accuracy

Figure 2 evaluates end-to-end 40-trajectory LIBERO open-loop predictions (with fixed per-request initial flow noise, DVPP device image preprocessing, and Euler-unwrapped angular diffs on 14-DoF desktop dual-arm outputs) against the BF16 reference composition on Ascend 950DT.

![40-Trajectory LIBERO Open-Loop Action Accuracy Comparison](assets/hif8_open_loop_comparison.png)

| Model | Mode (Stages Quantized) | Raw MAE | Unwrapped MAE | Unwrapped RMSE | Relative L2 | Cosine Sim vs BF16 |
|---|---|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | MXFP8 (1×128, V+P only) | 0.02859 | **0.00919** | 0.01592 | 0.01886 | 0.99982 |
| WALL-OSS-0.5 | Calibrated Per-Tensor Static HiF8 (V+P+A) | **0.01821** | 0.00986 | **0.01537** | **0.01821** | **0.99983** |
| WALL-OSS-1.0-Nano | MXFP8 (1×128, V+P only) | **0.07753** | **0.04908** | **0.21775** | **0.21825** | **0.97599** |
| WALL-OSS-1.0-Nano | Calibrated Per-Tensor Static HiF8 (V+P+A + Cube Attn) | 0.08857 | 0.05486 | 0.24007 | 0.24062 | 0.97082 |

**What Figure 2 reveals**:
- On **WALL-OSS-0.5**, quantizing all three stages (including the 5-step Action Expert that MXFP8 leaves in BF16)—with direct FP32-to-HiF8 SwiGLU calibration matching `hf8_swiglu_static_quant` bitwise—**surpasses even BF16-action MXFP8 across Raw MAE (`0.01821` vs `0.02859`, `-36.3%`), Unwrapped RMSE (`0.01537` vs `0.01592`, `-3.5%`), Relative L2 (`0.01821` vs `0.01886`, `-3.4%`), 12-DoF arm pose MAE (`0.00939` vs `0.01011`), and Cosine Similarity (`0.99983` vs `0.99982`)**, while keeping 14-DoF unwrapped MAE within `0.00067` (`0.00986` vs `0.00919`, `0` slow fallbacks, `0` post-warmup graph captures, bitwise eager-vs-graph determinism `0.0`).
- On **WALL-OSS-1.0-Nano**, even though **Calibrated Per-Tensor Static HiF8** quantizes **all three stages plus Prefill/Action Cube Attention** (whereas the optimized `MXFP8` baseline keeps the entire 10-step Action Expert and all Attention in BF16 at `0.04908` unwrapped MAE / `0.21775` RMSE / `0.97599` cosine), joint QKV / GDN `qkv_z` shared-scale calibration and closed-loop full-MLP SwiGLU balancing keep continuous 12-DoF dual-arm pose error tightly aligned with BF16-action MXFP8 (`0.03128` vs `0.02952` arm MAE, `0.05317` vs `0.04780` arm RMSE) and 14-DoF accuracy at `0.05486` unwrapped MAE / `0.97082` cosine similarity (where the residual 14-DoF RMSE spread originates from discrete `[-1, +1]` binary gripper open/close transitions)—while exceeding MXFP8 across Weight, Activation, and Output SQNR and delivering a `-14.6%` E2E latency reduction and `+16.9%` fleet throughput gain.

## 7. Performance, Closed-Loop Fleet Capacity, and msprof Breakdown

Figure 3 synthesizes our fresh CANN 9.3.0 hardware measurements across single-request latency (`benchmarks/request_latency.py`), per-stage `NPUGraph` compute times, multi-robot closed-loop fleet serving (`benchmarks/performance.py`, 8 rounds × 80 req/robot, DVPP GPU preprocess), and 1-iteration steady-state `msprof` kernel profiling.

![Ascend 950DT Latency, Fleet Throughput & msprof Hardware Breakdown](assets/hif8_perf_msprof_comparison.png)

### 7.1 Stage Latency and Single-Request End-to-End Latency

| Model | Mode | Vision P50 | Prefill P50 | Action P50 | Stage Sum P50 | Idle E2E P50 (DVPP) | Speedup vs MXFP8 / BF16 |
|---|---|---:|---:|---:|---:|---:|---|
| WALL-OSS-0.5 | BF16 | 13.25 ms | 17.27 ms | 7.57 ms | 38.10 ms | 45.16 ms | — |
| WALL-OSS-0.5 | MXFP8 (1×128) | 8.88 ms | 9.71 ms | 7.58 ms | 26.17 ms | 32.42 ms | baseline (-28.2% vs BF16) |
| **WALL-OSS-0.5** | **Calibrated Static HiF8** | **7.64 ms** | **8.72 ms** | **6.76 ms** | **23.12 ms** | **30.36 ms** | **-6.3% / -32.8%** |
| WALL-OSS-1.0-Nano | BF16 | 4.47 ms | 6.74 ms | 5.48 ms | 16.69 ms | 23.65 ms | — |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 3.67 ms | 4.99 ms | 5.50 ms | 14.16 ms | 21.03 ms | baseline (-11.1% vs BF16) |
| **WALL-OSS-1.0-Nano** | **Calibrated Static HiF8** | **3.33 ms** | **4.98 ms** | **5.14 ms** | **13.44 ms** | **17.96 ms** | **-14.6% / -24.1%** |

### 7.2 Closed-Loop Fleet Capacity and msprof Hardware Profile

| Model | Mode | Capacity (Robots) | Server P50 / P95 at Capacity | Peak Throughput | `msprof` Summed Device Time | Cube (AIC) | Mix (AIC+AIV) | Vector (AIV) | `TransData` / `qparam` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| WALL-OSS-0.5 | BF16 | 6 | 154 / 166 ms | 33.4 req/s | 38.48 ms (2,575 kernels) | 23.47 ms | 4.20 ms | 10.81 ms | 0 / 0 |
| WALL-OSS-0.5 | MXFP8 (1×128) | 9 | 92 / 131 ms | 50.0 req/s | 26.86 ms (2,488 kernels) | 12.66 ms | 4.17 ms | 10.03 ms | 0 / 0 |
| **WALL-OSS-0.5** | **Calibrated Static HiF8** | **10** | **85 / 111 ms** | **58.6 req/s** | **23.94 ms (2,869 kernels)** | **12.91 ms** | **2.83 ms** | **8.21 ms** | **0 / 0** |
| WALL-OSS-1.0-Nano | BF16 | 14 | 85 / 138 ms | 79.8 req/s | 17.99 ms (2,200 kernels) | 7.66 ms | 3.61 ms | 6.73 ms | 0 / 0 |
| WALL-OSS-1.0-Nano | MXFP8 (1×128) | 17 | 79 / 119 ms | 95.7 req/s | 14.76 ms (2,104 kernels) | 4.92 ms | 3.55 ms | 6.29 ms | 0 / 0 |
| **WALL-OSS-1.0-Nano** | **Calibrated Static HiF8** | **20** | **66 / 129 ms** | **111.9 req/s** | **14.60 ms (2,283 kernels)** | **5.55 ms** | **1.89 ms** | **7.16 ms** | **0 / 0** |

**What Figure 3 reveals**:
1. **Establishing an optimized `MXFP8 (1×128)` baseline, and why Static HiF8 still leads by `+17.2%` on `WALL-OSS-0.5`**: initial `msprof` traces showed unoptimized `MXFP8` spending `48.89 ms` (`30.42 ms` Vector, `54.70 ms` DVPP E2E, `25.2 req/s` / `4` robots) because TileLang `swiglu_mx_quant` (`17.06 ms`), `zc_rmsnorm_mx_quant` (`4.44 ms`), ND weights (`11.59 ms` `QuantBatchMatmulV3`), and unfused Prefill QKV/KV-cache ops dominated execution. Replacing those with 10 double-buffered AscendC SIMD `1×128` kernels (hardware `vcmax`, zero-scatter E8M0 packing, direct BF16 SwiGLU input, fused LayerNorm & QKV+RoPE+KVcache) plus load-time `FRACTAL_NZ` weights slashed `WALL-OSS-0.5` MXFP8 device time by **-45.1%** (`48.89 -> 26.86 ms`: Vector `30.42 -> 10.03 ms`, Cube `14.24 -> 12.66 ms`, matching HiF8's `10.01 ms` `QuantBatchMatmulV3` to `0.00 ms`), bringing DVPP E2E to `32.42 ms` (`-28.2%` vs BF16) and fleet throughput to `50.0 req/s` (`9` robots, `+49.7%` vs BF16). Even against this heavily optimized MXFP8 baseline, **Calibrated Per-Tensor Static HiF8** removes dynamic block-scale quantization (`Vector` `8.21` vs `10.03 ms`, **`-18.2%`** even while adding Action quantization) and accelerates the 5-step Action Expert via `hf8_smallm_cube` (`Mix` `2.83` vs `4.17 ms`, **`-32.1%`**; Action stage `6.76` vs `7.58 ms`), delivering **`23.94 ms` total device time (`-10.9%` vs optimized MXFP8, `-37.8%` vs BF16)**, **`23.12 ms` stage sum (`-11.7%`)**, **`30.36 ms` idle DVPP E2E (`-6.3%` vs MXFP8, `-32.8%` vs BF16)**, and **`58.6 req/s` peak fleet throughput (`+17.2%` / `1.17×` vs optimized MXFP8, `+75.4%` vs BF16; `10` robots at `85 / 111 ms`, zero RTC underflow through 11 robots)**.
2. **All-stage + Cube Attention acceleration on `WALL-OSS-1.0-Nano`**: the same AscendC SIMD + `FRACTAL_NZ` + fused LayerNorm baseline optimization cuts `WALL-OSS-1.0-Nano` `MXFP8` device time from `16.17 -> 14.76 ms` (`-8.7%`) and raises fleet capacity from `16 -> 17` robots (`89.9 -> 95.7 req/s`, `+19.9%` vs BF16). Because `MXFP8` still leaves the 10-step Action Expert in BF16 (`3.14 ms` in `Mix` for `action_gemm_m16_*`), **Calibrated Per-Tensor Static HiF8** unlocks a second tier of acceleration via `hf8_smallm_cube` (`2.05 ms` total across 540 Action GEMMs) and Arch35 HiF8 Cube Attention (`hf8_cube_gated_kvcache_action_scan64_d256` `0.40 ms` + `hf8_action_splitkv_reduce_gate_d256` `0.42 ms` + 6-launch `hf8_quant_prompt_kv` `0.57 ms`). Total `Cube + Mix` drops from `11.27 ms` (BF16) / `8.47 ms` (MXFP8) to **`7.44 ms`** (`-12.2%` vs MXFP8; `Mix` `-46.8%`), cutting stage sum to `13.44 ms` (`-5.0%`), idle DVPP E2E P50 across all 216 requests to **`17.96 ms`** (**`-14.6%` vs optimized MXFP8**, `-24.1%` vs BF16), and scaling single-accelerator fleet capacity from `14` (BF16) / `17` (MXFP8) to **`20` robots** (`66 / 129 ms`, **`111.9 req/s`**, **`+16.9%` / `1.17×` vs optimized MXFP8**, `+40.2%` vs BF16).
3. **Zero Graph-Capture Overhead**: both quantized modes record **`0` `TransData` kernels** and HiF8 records **`0` `hf8_scale_to_qparam*` kernels** inside steady-state `NPUGraph` replays, confirming full load-time `FRACTAL_NZ` weight formatting and static scale pre-packing.

## 8. Conclusion

**Calibrated Per-Tensor Static HiF8** (`quantization="hif8"`) demonstrates that tapered per-tensor 8-bit floating-point quantization—paired with joint fused-projection scale calibration, zero-requantization `uint8` loader permutation, output-MSE tapered-headroom activation calibration, upstream-protected closed-loop full-MLP SwiGLU balancing, architecture-aware attention boundaries, and 21 fused TileLang/AscendC kernels—delivers higher deployed Weight, Activation, and Output SQNR, strong open-loop fidelity across all three quantized stages (`0.99983` and `0.97082` cosine similarity vs BF16), and consistent end-to-end latency (`-6.3%` to `-14.6%`) and fleet throughput (`+16.9%` to `+17.2%`) advantages over even a heavily optimized `MXFP8 (1×128)` baseline (and `-24.1%` to `-32.8%` latency / `+40.2%` to `+75.4%` throughput over `BF16`) on Ascend 950DT (CANN 9.3.0), while keeping the codebase concise, maintainable, and completely isolated from CUDA/NV paths. Building atop this baseline, `ascend:dataflow` adds coupled `__mix__(1, 2)` `L0C -> UB` HiF8 SuperKernels (`hf8_identity_mlp_chain`, `hf8_post_attn_mlp_norm`, `hf8_gated_post_attn_mlp`), two-tier `128 MiB` L2 victim scoping, and dynamic `AIC / AIV` core reconfiguration, cutting steady-state device kernel launches by a further `-35.4%` to `-46.7%` and pushing single-request DVPP P50 down to `28.19 ms` (`WALL-OSS-0.5`) and `16.96 ms` (`WALL-OSS-1.0-Nano`); see the [Ascend 950DT Dataflow Report](ascend950dt_dataflow.md), [HiF8 on Ascend 950DT](hif8.md), and [Ascend 950DT Setup](ascend950dt.md).
