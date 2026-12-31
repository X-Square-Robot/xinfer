# Ascend 950DT On-Chip Dataflow, Coupled SuperKernels, and Dynamic Core Reconfiguration for VLA Serving

English | [简体中文](ascend950dt_dataflow.zh-CN.md)

## 1. Motivation and Ascend 950DT Roofline Model

Real-time Vision-Language-Action (VLA) robot control executes three structurally heterogeneous workloads back-to-back within a single `12–42 ms` control cycle. In XInfer, **WALL-OSS-0.5** (32-block Qwen2.5-VL ViT + 36-layer Qwen2.5-VL MoT Expert-0 prefill + 36-layer 1024-wide MoT Expert-1 flow Action Expert over 5 Euler steps) and **WALL-OSS-1.0-Nano** (24-block Qwen3.5 ViT + 24-layer hybrid 18 Gated DeltaNet and 6 gated full-attention prefill + 24-layer 10-step AdaRMS flow Action stream) already benefit from static `NPUGraph` replay, load-time `FRACTAL_NZ` weight formatting (`0` steady-state `TransData`), `1×128` SIMD `MXFP8`, and **Calibrated Per-Tensor Static HiF8** ([Ascend 950DT HiF8 Technical Report](ascend950dt_hif8_report.md)).

Even after those operator-level optimizations and full `NPUGraph` capture, `msprof` hardware PMU traces on **Ascend 950DT** (`Ascend950DT_9582`, `dav-3510` / `arch35`, CANN 9.3.0) expose four structural sources of hardware under-utilization:

1. **Off-chip FixPipe-to-GM epilogue round-trips**: standalone GEMMs spill multi-hundred-MiB FP32/BF16 intermediates (`[2112, 6912]`, `[464, 12288]`, `[16, 4096]`) through FixPipe to L2/HBM (`aic_fixpipe_ratio = 31%–59%`), forcing downstream Vector epilogues (`SwiGLU`, `GELU_tanh`, residual norms, static quantizers) to stall on memory reads.
2. **Serial AIC/AIV alternation in `M = 16` denoising loops**: across 240–360 Transformer layer visits per request, `32` Cube cores (`AIC`) wait idle while `16` or `64` Vector cores (`AIV`) execute RMSNorm/AdaRMSNorm and activation quantization, and `64` AIVs sit idle while AICs stream weights from HBM.
3. **`128 MiB` shared L2 cache thrashing**: streaming `186–756 MiB` of single-use Action weights per Euler step evicts reusable `2.81–27.00 MiB` prompt KV caches, split-KV partial accumulators, and Gated DeltaNet state buffers, collapsing downstream L2 read hit rates to `16.8%–31.0%`.
4. **Rigid core grids and multi-wave tail spills**: launching uniform grids across heterogeneous tensor shapes either under-populates the `64` AIVs (`16/64` on `M = 16` norms and reductions, `2/32` AICs on `26`-DoF FP32 readout heads) or spills just past the `32`-AIC single-wave boundary (`52` Mix blocks = `32 + 20` two-wave stall, costing `+1.415 ms` on `WALL-OSS-0.5` Action attention).

This report documents XInfer's **`ascend:dataflow`** architecture (`priority = 15`, enabled automatically by default on Ascend 950DT with zero model forks and zero configuration flags): 25 new `STATIC_ASCENDC` coupled `__mix__(1, 2)` SuperKernels and wave-balanced Vector/Mix kernels, explicit two-tier `128 MiB` L2 cache victim scoping, and stage-by-stage plus intra-kernel `AIC / AIV` core reconfiguration.

### 1.1 Silicon Microarchitecture and Measured Steady-State Roofline Ridges

Table 1 summarizes the physical silicon parameters of `Ascend950DT_9582` (`1650 MHz`, `xinfer/observability/roofline.py`) and their direct consequences for dataflow scheduling.

| Hardware Resource | Ascend 950DT (`dav-3510`) Specification | Measured Steady-State Peak & Dataflow Implication |
|---|---|---|
| **Heterogeneous Cores** | **32 AIC** (Cube) + **64 AIV** (Vector) @ `1650 MHz`; hardware **`__mix__(1, 2)`** coupling binds `1 AIC` (`bid`) to `2 AIVs` (`aiv_id = 2 * bid + sid`, `sid in {0, 1}`) | Pure Cube tasks run as `AI_CORE` (`<= 32` AICs); pure Vector tasks must saturate all **`64` AIVs** (`AI_VECTOR`); coupled `L0C -> UB` pipelines run as `MIX_AIC` (`<= 32` coupled `1 AIC + 2 AIV` groups per wave). |
| **AIC Private SRAM** | **`512 KiB` L1** (`16.0 MiB` total), **`64 KiB` L0A**, **`64 KiB` L0B**, **`256 KiB` FP32 L0C** per AIC | Holds full `M = 16` activations (`16–32 KiB`) plus double-buffered weight stages (`64–256 KiB`), or full split-KV `K + V + Q + P` tiles (`84 KiB < 512 KiB`) in one wave. |
| **AIV Private SRAM** | **`248 KiB` Unified Buffer (UB)** (`15.5 MiB` total) + **`16 KiB` I-Cache** per AIV | Isolates Phase-2 `L0C -> UB` tiles (`[0..8192)`) from `post_attn_mlp_norm` persistent norm/residual states (`[8192..28672)` / `[8192..29696)`, `[8192..36864)` gated) and preloaded HiF8 scalar scales (`[41984..42272)`); `16 KiB` I-Cache bounds SuperKernel unrolling to 3 layers. |
| **On-Chip Bypass Paths** | Direct FixPipe **`L0C -> UB`** (`asc_copy_l0c2ub`) and MTE3 **`UB -> L1`** (`asc_copy_ub2l1`) | Delivers FP32 Cube accumulators directly into paired AIV UB (`DUAL_DST_SPLIT_N` / `DUAL_DST_SPLIT_M`) and Softmax probabilities `P_c` back into AIC L1 with **zero L2/HBM traffic**. |
| **Shared L2 & HBM** | **`128 MiB` shared on-die L2**; `96 GiB` HBM (`4,000 GB/s` theoretical, **`3,299 GB/s`** steady-state `1 GiB` `copy_`) | Reusable `prompt_kv` (`2.81–27.00 MiB`) and cross-core transpose workspaces (`16–64 KiB`) occupy `5%–22%` of L2 (`asc_load` / `asc_store_l2_cache_mode::NORMAL_LAST_VICTIM`); streamed Action weights (`186–756 MiB/step`) exceed L2 (`asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM`). |
| **Cube Compute Ridges** | Steady-state `8192^3` GEMM: **BF16 `428.8 TFLOP/s`**, **MXFP8 `785.5 TFLOP/s`**, **HiF8 `845.8 TFLOP/s`** | Ridge arithmetic intensities against `3,299 GB/s` HBM: $\mathcal{I}^\star_{\mathrm{BF16}} = 130.0\text{ FLOP/B}$, $\mathcal{I}^\star_{\mathrm{MXFP8}} = 238.1\text{ FLOP/B}$, $\mathcal{I}^\star_{\mathrm{HiF8}} = 256.4\text{ FLOP/B}$. |

### 1.2 Two Distinct Compute Regimes Inside One Control Cycle

For a linear projection multiplying activation $\mathbf{X} \in \mathbb{R}^{M \times K}$ by weight $\mathbf{W} \in \mathbb{R}^{N \times K}$ at $b_a$ activation bytes and $b_w$ weight bytes per element ($b_w = 2$ for BF16, $b_w = 1$ for Static HiF8, $b_w = 1.0078$ for `1×128` MXFP8), the operational arithmetic intensity is:

$$
\mathcal{I}(M, N, K) = \frac{2 M N K}{b_a M K + b_w N K + 2 M N}
$$

Evaluating $\mathcal{I}(M, N, K)$ across our VLA stages separates execution into two sharply contrasting regimes:

- **Regime I — Cube Compute-Bound & Epilogue-Bandwidth-Bound Vision / Prefill ($M \in [464, 2112]$)**: here $\mathcal{I} \in [190, 680]\text{ FLOP/B} > \mathcal{I}^\star$. `msprof` confirms `aic_mac_ratio = 73%–86%`. Because Cube MAC pipes are already saturated, optimization cannot come from smaller-M GEMM kernels; instead, gains come from **eliminating FixPipe-to-GM epilogue spills** via coupled `L0C -> UB` GEMM+SwiGLU / GEMM+GELU (eliminating an `891.0 MiB` intermediate tensor / `1.74 GiB` GM write+read round-trip on `WALL-OSS-0.5` ViT, and a `250.1 MiB` tensor / `500.25 MiB` GM round-trip on `WALL-OSS-1.0-Nano` Prefill), **fusing fragmented multi-pass Vector chains** (`prefill_gdn_prestate`, `vision_res_layernorm`), and **multi-row 64-AIV batching** (`_mx_pick_batch`, `hf8_*_static_quant`).
- **Regime II — HBM Weight-Bandwidth & Synchronization-Bound Action Denoising ($M = 16$, $S \in \lbrace 5, 10 \rbrace$ Euler steps)**: when $M = 16 \ll N, K \in [1024, 5120]$, weight reads dominate denominator bytes and $\mathcal{I} \approx 2M / b_w$, giving $\mathbf{16.0\text{ FLOP/B}}$ in BF16 ($8.1\times$ below $\mathcal{I}^\star_{\mathrm{BF16}}$) and $\mathbf{32.0\text{ FLOP/B}}$ in Static HiF8 ($8.0\times$ below $\mathcal{I}^\star_{\mathrm{HiF8}}$). `msprof` confirms `aic_mac_ratio = 7%–13%` while `aic_mte2_ratio = 50%–79%`. In this regime, every extra GM activation round-trip, every serial AIV-then-AIC gap where HBM MTE2 sits idle, every L2 miss on `prompt_kv`, and every 2-wave tail spill adds directly to wall-clock latency—making **coupled multi-layer SuperKernels, proactive weight DMA overlap, L2 victim scoping, and dynamic core reconfiguration** decisive.

---

## 2. End-to-End VLA Inference Computation Flow and Mathematical Formulation

Figure 1 illustrates the complete three-stage computation graph, tensor shapes, L2-pinned `prompt_kv` handoffs, and `StageQuant` precision boundaries for **WALL-OSS-0.5** and **WALL-OSS-1.0-Nano**.

![Three-Stage VLA Inference Computation Flow](assets/dataflow_vla_architecture_flow.png)

### 2.1 Stage Geometries, KV-Only Prefill Early Exit, and StageQuant Boundaries

**Three-stage model geometries and KV-only Prefill early exit**:

- **WALL-OSS-0.5**: Stage 1 runs a `32`-layer Qwen2.5-VL ViT ($D_v = 1280, H_v = 16, d_v = 80$, intermediate width $I_v = 3420$ padded to $3456$ in `xinfer/models/wall_oss_0_5/model.py` so `gate_up` has width $2 I_v = 6912$) over $M_{\mathrm{vit}} = 2112$ image patches across 3 camera views, followed by a $2 \times 2$ spatial `PatchMerger` ($[528, 5120] \to [528, 2048]$). Stage 2 runs `36`-layer MoT Expert-0 GQA prefill ($P = 768, D_p = 2048, H_q / H_{kv} = 16 / 2, d = 128, I_p = 11008$); because downstream action generation consumes only the prompt KV cache, **Layer 35 exits immediately after writing its KV cache** (`xinfer/models/wall_oss_0_5/optimized.py`), executing `35` SwiGLU MLPs instead of `36` and skipping final norm and LM head projection. Stage 3 runs `36`-layer MoT Expert-1 over $S = 5$ Euler steps ($M = 16, D_a = 1024, I_a = 2048, H_q / H_{kv} = 16 / 2, d = 128$, action width $A = 26 \to 20$).
- **WALL-OSS-1.0-Nano**: Stage 1 runs a `24`-layer Qwen3.5 ViT ($M_{\mathrm{vit}} = 868 \to 217, D_v = 1024, H_v = 16, d_v = 64, I_v = 4096$). Stage 2 runs a `24`-layer hybrid prefill ($P = 464, D_p = 2048, I_p = 6144$) structured as $6 \times (\text{3 Gated DeltaNet} + \text{1 Gated Full-Attention})$ with $H_q / H_{kv} = 8 / 2, d = 256$, partial rotary width $R = 64$, and **Layer 23 KV-only early exit** (`23` MLPs, emitting `[6, 2, 1, 2, 464, 256]` `prompt_kv`). Stage 3 runs $S = 10$ Euler steps ($M = 16, D_a = 1024, I_a = 2048, A = 26 \to 14$) across `24` layers partitioned into $6 \times (\text{3-Layer Identity-Mixer SuperKernel} + \text{1 Joint Gated-Attention SuperKernel})$.

**Unified `StageQuant` precision policies** (`xinfer/models/layers/quantization/stage.py`):

- **BF16**: all Vision, Prefill, and Action linear projections run in BF16 with FP32 Cube accumulation, while flow conditioning, AdaRMS modulation tables, and the final Euler readout head execute in exact FP32.
- **MXFP8 (`1×128`, Vision + Prefill quantized, Action in BF16)**: each $1 \times 128$ activation group $g$ computes a shared power-of-two E8M0 scale via hardware `vcmax` and bit-carry ceiling (`_mx_common.h`), leaving the $M = 16$ Action stage on BF16 SuperKernels (since `1×128` block-scale reduction requires 128 contiguous post-SwiGLU columns per row, whereas 32-AIC `DUAL_DST_SPLIT_N` holds 32 columns/row/AIV):

$$
e_g = \max\left(0, \left\lfloor \log_2 \max_{j \in g} \lvert x_j \rvert \right\rfloor_{\mathrm{ceil\text{-}pow2}} + 119\right), \qquad s_g = 2^{e_g - 127}, \qquad q_j = \mathrm{round}_{\mathrm{RNE,sat448}}\left(\frac{x_j}{s_g}\right)
$$

- **Calibrated Per-Tensor Static HiF8 (`quantization="hif8"`, all 3 stages quantized)**: every quantized linear layer carries offline-calibrated scalar $(s_w^\star, s_a^\star)$ (`418` linears on `WALL-OSS-0.5` with `quantize_attention=False`; `296` linears plus `D = 256` HiF8 Cube Attention on `WALL-OSS-1.0-Nano` with `quantize_attention=True`). Because $s_a^\star$ is a per-tensor scalar, any AIV sub-tile quantizes independently in-register with zero cross-core reduction:

$$
\mathbf{Q}_A = \mathrm{round}_{\mathrm{RNA,sat}}^{\mathrm{HiF8}}\left(\mathbf{X} \cdot (s_a^\star)^{-1}\right), \qquad \mathbf{Y} = \left(\mathbf{Q}_A \mathbf{Q}_W^\top\right)_{\mathrm{FP32}} \cdot \left(s_a^\star s_w^\star\right)
$$

### 2.2 Stage 1 and Stage 2 Formulation: ViT Epilogues and Hybrid Gated DeltaNet Prefill

In **WALL-OSS-0.5** BF16 ViT ($M = 2112$) and **WALL-OSS-1.0-Nano** BF16 Prefill ($P = 464$), `dataflow_prefill_gemm_swiglu` fuses `[M, K] x [2I, K]^T` directly into on-chip `L0C -> UB` FP32 SwiGLU (`HAS_BIAS = 1` on ViT, `0` on Prefill), writing only the halved BF16 output $\mathbf{H} \in \mathbb{R}^{M \times I}$:

$$
[\mathbf{G}, \mathbf{U}] = \mathbf{X}\mathbf{W}_{\mathrm{gu}}^\top + \mathbf{1}_M \mathbf{b}_{\mathrm{gu}}^\top \quad (\text{in L0C}), \qquad H_{t,j} = \mathrm{BF16}\left(\frac{G_{t,j}}{1 + \exp(-G_{t,j})} \cdot U_{t,j}\right) \quad (\text{in UB})
$$

In **WALL-OSS-1.0-Nano** ViT ($M = 868$), `dataflow_vision_gemm_epilogue` fuses `fc1` GEMM + bias + `GELU_tanh` and `o_proj`/`fc2` GEMM + bias + residual add via `L0C -> UB`, paired with 64-AIV `dataflow_vision_res_layernorm`.

Across the `18` **Gated DeltaNet** prefill layers of **WALL-OSS-1.0-Nano** ($H_k = 16, H_v = 32, d_k = d_v = 128, P = 464$), `dataflow_prefill_gdn_prestate` (`prefill_gdn_prestate.asc`) fuses causal 4-tap depthwise `Conv1d`, `SiLU`, per-head unscaled `L2` normalization (with hardware-matched BF16 intermediate rounding), sigmoid write-gate $\beta_{t,h}$, and softplus log-decay $g_{t,h}$ into a single 64-AIV launch with **zero `[464, 6144]` GM intermediate**, feeding `ChunkGatedDeltaRule` (which applies the $d_k^{-1/2}$ query scaling on readout):

$$
\begin{aligned}
u_{t,c} &= \mathrm{SiLU}\left(\sum_{r=0}^{3} W^{\mathrm{conv}}_{c,r} x^{\mathrm{qkv}}_{t - 3 + r, c}\right), \qquad [\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t] = \mathbf{u}_t, \qquad \hat{\mathbf{q}}_{t,h} = \frac{\mathbf{q}_{t,h}}{\sqrt{\lVert \mathbf{q}_{t,h} \rVert_2^2 + \varepsilon}}, \qquad \hat{\mathbf{k}}_{t,h} = \frac{\mathbf{k}_{t,h}}{\sqrt{\lVert \mathbf{k}_{t,h} \rVert_2^2 + \varepsilon}} \\
\beta_{t,h} &= \frac{1}{1 + \exp(-b_{t,h})}, \qquad g_{t,h} = -\exp(A^{\log}_h) \log\left(1 + \exp(a_{t,h} + b^{\mathrm{dt}}_h)\right) \\
\mathbf{S}_t &= \exp(g_{t,h}) \mathbf{S}_{t-1} + \beta_{t,h}\Bigl(\mathbf{v}_{t,h} - \exp(g_{t,h}) \mathbf{S}_{t-1}\hat{\mathbf{k}}_{t,h}\Bigr)\hat{\mathbf{k}}_{t,h}^\top, \qquad \mathbf{o}_{t,h} = d_k^{-1/2} \mathbf{S}_t \hat{\mathbf{q}}_{t,h}
\end{aligned}
$$

### 2.3 Stage 3 Formulation: RTC Pointer-Selected AdaRMS, Coupled MLP Chains, Split-KV, and Forward Euler

**1. Single-launch step preamble and RTC pointer-selected AdaRMS**:
Once per request on `WALL-OSS-1.0-Nano`, `dataflow_action_preamble` (`16` AIVs, `4.4 µs`, replacing `36` `blk=1` launches) computes interleaved 3D M-RoPE $(\cos, \sin)$, device scalar `pinned_rows` $d_{\mathrm{delay}}$, initial flow state $\mathbf z_{0,i} = \mathbf x_{\mathrm{pin},i}$ (if $i < d_{\mathrm{delay}}$) else $\boldsymbol\epsilon_i$, and uncommanded padding velocity $\mathbf v_{\mathrm{pad}} = \mathbf a_{\mathrm{pad}} - \boldsymbol\epsilon$. Inside every AdaRMS kernel and SuperKernel, each AIV row $i \in \lbrace 0, \dots, 15 \rbrace$ selects its precomputed FP32 modulation pointer $[\boldsymbol\gamma_i, \boldsymbol\beta_i, \boldsymbol\alpha_i] = \mathbf m_{\mathrm{pin}}$ when $i < d_{\mathrm{delay}}$ and $\mathbf m_{t_s}$ otherwise—eliminating separate pinned-row kernel launches and removing `100%` of the `+2.44 ms` RTC latency penalty:

$$
\mathrm{AdaRMS}(\mathbf{h}_i; \boldsymbol{\gamma}_i, \boldsymbol{\beta}_i) = \frac{\mathbf{h}_i}{\sqrt{\frac{1}{D_a}\sum_{j=1}^{D_a} h_{i,j}^2 + \varepsilon}} \odot (\mathbf{1} + \boldsymbol{\gamma}_i) + \boldsymbol{\beta}_i
$$

**2. Three-layer coupled Identity-Mixer SuperKernel (`identity_mlp_chain` / `hifloat8_identity_mlp_chain`)**:
Across each contiguous 3-layer Identity-Mixer segment $\ell \in \lbrace 3c, 3c+1, 3c+2 \rbrace$ ($c \in \lbrace 0, \dots, 5 \rbrace$) on `WALL-OSS-1.0-Nano`, a single `__mix__(1, 2)` kernel launch executes all 3 layers back-to-back (handling Layer 0's `branch is None` initialization in UB when $c = 0, \ell = 0$):

$$
\begin{aligned}
\mathbf{h} &\leftarrow \mathbf{h} + \mathbf{g} \odot \mathbf{b} \quad (\text{skipped at } c = 0, \ell = 0 \text{ when initial branch is None}) \\
\tilde{\mathbf{h}}_1 &= \mathrm{AdaRMS}_{\mathrm{in}}^{(\ell)}(\mathbf{h}), \qquad \mathbf{h} \leftarrow \mathbf{h} + \boldsymbol{\alpha}_{\mathrm{in}}^{(\ell)} \odot \tilde{\mathbf{h}}_1, \qquad \tilde{\mathbf{h}}_2 = \mathrm{AdaRMS}_{\mathrm{post}}^{(\ell)}(\mathbf{h}), \qquad \mathbf{g} \leftarrow \boldsymbol{\alpha}_{\mathrm{post}}^{(\ell)} \\
\mathbf{m} &= \mathrm{SiLU}\left(\tilde{\mathbf{h}}_2 \mathbf{W}_{\mathrm{gate}}^{(\ell)\top}\right) \odot \left(\tilde{\mathbf{h}}_2 \mathbf{W}_{\mathrm{up}}^{(\ell)\top}\right) \quad (\text{via } \mathrm{L0C}\to\mathrm{UB}), \qquad \mathbf{b} = \mathbf{m}\mathbf{W}_{\mathrm{down}}^{(\ell)\top} \quad (\text{in L2 last-victim})
\end{aligned}
$$

**3. Coupled Post-Attention + MLP + Norm SuperKernels (`post_attn_mlp_norm`, `gated_post_attn_mlp`, and `hf8_*`)**:
Across all `36` Action layers of `WALL-OSS-0.5`, `post_attn_mlp_norm` (and `hifloat8_post_attn_mlp_norm`, which also fuses optional 64-AIV prelude quantization of BF16 FIA output $\mathbf O_{\mathrm{attn}}$) fuses `o_proj`, post-attention residual RMSNorm, GateUp GEMM, `L0C -> UB` SwiGLU, Down GEMM, and *next-layer* input residual RMSNorm into one kernel:

$$
\begin{aligned}
\mathbf{H}_{\mathrm{mid}} &= \mathbf{H}_{\mathrm{res}} + \mathbf{O}_{\mathrm{attn}}\mathbf{W}_O^\top, \qquad \mathbf{X}_{\mathrm{mlp}} = \mathrm{RMSNorm}(\mathbf{H}_{\mathrm{mid}}; \mathbf{w}_{\mathrm{post}}) \\
\mathbf{M} &= \mathrm{SiLU}\left(\mathbf{X}_{\mathrm{mlp}}\mathbf{W}_{\mathrm{gate}}^\top\right) \odot \left(\mathbf{X}_{\mathrm{mlp}}\mathbf{W}_{\mathrm{up}}^\top\right), \qquad \mathbf{H}_{\mathrm{out}} = \mathbf{H}_{\mathrm{mid}} + \mathbf{M}\mathbf{W}_{\mathrm{down}}^\top, \qquad \mathbf{X}_{\mathrm{next}} = \mathrm{RMSNorm}(\mathbf{H}_{\mathrm{out}}; \mathbf{w}_{\mathrm{next}})
\end{aligned}
$$

On `WALL-OSS-1.0-Nano`'s `6` full-attention Action layers, `gated_post_attn_mlp` (and `hifloat8_gated_post_attn_mlp`) analogously fuses `o_proj`, gated residual AdaRMSNorm (where $\mathbf H_{\mathrm{mid}} = \mathbf H_{\mathrm{res}} + \mathbf G_{\mathrm{in}} \odot [\mathbf O_{\mathrm{attn}}\mathbf W_O^\top]$), GateUp, `L0C -> UB` SwiGLU, and Down projection.

**4. On-chip `L0C -> UB -> L1` split-KV joint attention and 64-AIV forward Euler integration**:
Each split-KV block $c \in \lbrace 0, \dots, N_c - 1 \rbrace$ computes partial scores on AIC, streams FP32 logits via `L0C -> UB` for masked online Softmax on paired AIVs, returns BF16/HiF8 probabilities $\mathbf P_c$ directly to AIC L1 via **`UB -> L1`** (`asc_copy_ub2l1`), and accumulates $\mathbf O_c = \mathbf P_c \mathbf V_c$ before 64-AIV online log-sum-exp reduction (with optional sigmoid output gate $\sigma(\mathbf G_{\mathrm{attn}})$ on `Nano`):

$$
\mathbf{S}_c = \frac{\mathbf{Q}\mathbf{K}_c^\top}{\sqrt{d}} + \mathcal{M}_c \xrightarrow{\mathrm{L0C}\to\mathrm{UB}} \bigl(m_c, \ell_c, \mathbf{P}_c\bigr) \xrightarrow{\mathrm{UB}\to\mathrm{L1}} \mathbf{O}_c = \mathbf{P}_c \mathbf{V}_c, \qquad \mathbf{O} = \frac{\sum_{c=0}^{N_c - 1} \exp(m_c - m) \mathbf{O}_c}{\sum_{c=0}^{N_c - 1} \exp(m_c - m) \ell_c}
$$

At the end of each Euler step $s$ ($\Delta t_s = t_{s+1} - t_s > 0$, integrating forward from $t_0 = 0$ to $t_S \in \lbrace 0.999, 1.0 \rbrace$), `dataflow_action_euler_head` (`64` AIVs in pure FP32) projects the final normalized hidden state $\mathbf H_{\mathrm{final}}$, blends active degrees of freedom $\mathbf m_{\mathrm{dof}} \in \lbrace 0, 1 \rbrace^{A}$ with uncommanded padding velocity $\mathbf v_{\mathrm{pad}} = \mathbf a_{\mathrm{pad}} - \boldsymbol\epsilon$, and advances non-pinned tokens via forward Euler addition:

$$
\begin{aligned}
\mathbf{v}_s &= \left(\mathbf{H}_{\mathrm{final}}\mathbf{W}_{\mathrm{head}}^\top\right) \odot \mathbf{m}_{\mathrm{dof}} + (\mathbf{a}_{\mathrm{pad}} - \boldsymbol{\epsilon}) \odot (\mathbf{1} - \mathbf{m}_{\mathrm{dof}}) \\
\mathbf{x}_{s+1,i} &= \begin{cases}
\mathbf{x}_{\mathrm{pin},i}, & i < d_{\mathrm{delay}} \quad \text{(when RTC pinned)} \\
\mathbf{x}_{s,i} + \Delta t_s \mathbf{v}_{s,i}, & \text{otherwise}
\end{cases}
\end{aligned}
$$

---

## 3. Why Coupled SuperKernels Beat Fused Operators Under NPUGraph

A common misconception is that once a model is captured inside `NPUGraph` (eliminating Python and ACL host launch latency) and uses single-operator fusions (`add_rms_norm`, `hf8_swiglu_static_quant`), further fusing multiple layers into a SuperKernel yields little benefit. On Ascend 950DT, `msprof` proves the opposite: even under steady-state `NPUGraph` replay, coupled SuperKernels cut Action MLP+Norm cluster device time by **`-21.8%` to `-32.2%` in Flow** (`-859` to `-1,242 µs`) and **`-51.2%` in RTC** (`-3,254 µs`). Figure 2 dissects the four hardware mechanisms responsible for this gain.

![Intra-SuperKernel Dual-Pipe Execution Timeline and UB Layout](assets/dataflow_superkernel_pipeline.png)

### 3.1 Mechanism 1: Zero-GM Direct L0C-to-UB and UB-to-L1 Silicon Dataflow

In a conventional split `GEMM -> Vector Epilogue` sequence, FixPipe must serialize FP32/BF16 accumulators from `L0C` out to L2/GM (`asc_copy_l0c2gm`), wait for a global stream barrier, and have `64` AIVs DMA those tensors back into `UB` (`PIPE_MTE2`). Inside our `__mix__(1, 2)` SuperKernels and `L0C -> UB` Vision/Prefill kernels, `asc_copy_l0c2ub` transfers FP32 accumulators directly across the on-core FixPipe-to-UB crossbar:

- **Eliminated off-chip traffic**: `WALL-OSS-0.5` BF16 ViT ($I_v = 3420$ padded to $3456$, $2 I_v = 6912$) eliminates a $32 \times 2112 \times 6912 \times 2\text{ B} = \mathbf{891.0\text{ MiB}}$ (`934.3 MB`) `gate_up` intermediate tensor—saving **`1,782.0 MiB` (`1.74 GiB`)** of FixPipe-write + AIV-read GM round-trip traffic; `WALL-OSS-1.0-Nano` BF16 Prefill eliminates a $23 \times 464 \times 12288 \times 2\text{ B} = \mathbf{250.1\text{ MiB}}$ (`262.3 MB`) intermediate tensor (**`500.25 MiB`** GM write+read round-trip); and Action SuperKernels eliminate all `[16, 4096]` FP32/BF16 `gate_up` intermediates across 180–240 MLP evaluations per request.
- **Direct PMU proof**: in `msprof`, `aic_fixpipe_ratio` collapses from `31%–59%` (standalone `MatMulV3` / `QuantBatchMatmulV3`) down to **`1%–5%`** (`dataflow_prefill_gemm_swiglu = 3%–5%`, `dataflow_vision_gemm_epilogue = 3%`), while `aiv_mte2_ratio` drops to **`0%–5%`** (`0%` on `dataflow_vision_gemm_epilogue`), proving that Vector pipes consume accumulators directly from `UB` without external memory reads.

### 3.2 Mechanism 2: Proactive Cross-Phase AIC Weight Prefetch Overlapped with AIV Vector Compute

Between consecutive kernels in `NPUGraph`, the hardware stream scheduler enforces a full device-wide drain: `32` AICs cannot issue the next GEMM's `HBM -> L1` weight DMA until all `64` AIVs finish the preceding normalization or quantization kernel. Inside our coupled SuperKernels (`identity_mlp_chain.asc`, `post_attn_mlp_norm.asc`, `hf8_identity_mlp_chain.asc`, `hf8_post_attn_mlp_norm.asc`), AICs and AIVs run **asynchronously on independent instruction streams** synchronized only at fine-grained `PIPE_S` flags:

```text
32 AIC (MTE2/M/FIX): |-- gm2l1_nd2nz(W_gu, kt=0) --|wait(evt 4)|gm2l1(x)|Cube(kt=0..K-1)|L0C->UB|-- gm2l1_nd2nz(W_dn, kt=0) --|wait(evt 4)|gm2l1(h)|Cube(kt=0..K-1)|L0C->L2|
64 AIV (V/MTE2/3)  : |-- 16-AIV Norm(+Quant) -> L2 |arrive---->| (UB[8192..) preserved!) |wait-->|-- 64-AIV SwiGLU(+Quant)->L2 |arrive---->| (next norm / layer l+1)      |
```

Before waiting on `asc_sync_intra_wait(PIPE_S, SYNC_AIV_TO_AIC)`, all `32` AICs proactively issue `asc_copy_gm2l1_nd2nz` for the first K-tile (`kt = 0`, `64 KiB` per AIC, `2.0 MiB` across `32` AICs) of `W_gate_up` while `16` AIVs execute `AdaRMSNorm` / `AddRMSNorm`, and immediately issue `kt = 0` (`32–64 KiB`/AIC) of `W_down` as soon as `L0C -> UB` completes while `64` AIVs execute `SwiGLU` (+ `asc_float2hif8_rna_sat`). This hides **`2.5–3.2 µs` of AIV Vector latency per projection** behind unavoidable HBM weight streaming.

### 3.3 Mechanism 3: Precision-Matched Dual-Destination Tiling, Persistent UB Residency, and 16 KiB I-Cache Control

To maximize vector throughput without corrupting on-chip state, BF16 and Static HiF8 SuperKernels tailor both their `asc_copy_l0c2ub` dual-destination delivery mode and their `248 KiB` UB layout (Figure 2B–C):

1. **BF16 `DUAL_DST_SPLIT_N` (`16 × 64` FP32/AIV) vs Static HiF8 `DUAL_DST_SPLIT_M` (`8 × 128` FP32/AIV)**:
   - In **BF16** (`identity_mlp_chain.asc`, `post_attn_mlp_norm.asc`), `gate_up` columns are interleaved `[gate_0, up_0, gate_1, up_1, ...]`. Each AIC holds `[16, 128]` FP32 in `L0C` and delivers `[16, 64]` (`4 KiB`) to each paired AIV (`UB[0..4096)`) via **`DUAL_DST_SPLIT_N`**, where a 128-thread `__simt_vf__` evaluates `g / (1 + expf(-g)) * u` into `UB[4096..5120)`.
   - In **Static HiF8** (`_mix_hif8_common.h`), `asc_float2hif8_rna_sat` + `asc_storealign_pack_quarter` requires **64-element contiguous SIMD vectors**. Each AIC therefore stacks `[W_gate(64, 512); W_up(64, 512)]` in L1 NZ so `L0C` holds `[16, 128]` (`[gate_64 | up_64]`) and delivers `8` rows `[8, 128]` (`4 KiB`) to each paired AIV via **`DUAL_DST_SPLIT_M`**, enabling pure `__simd_vf__` SwiGLU + static HiF8 saturation into `UB[4096..4608)` (`512 B`) with **zero SIMT warp-launch overhead**.
2. **Code-exact `UB[0..8192)` isolation and cross-phase UB residency**: confining Phase-2 `L0C -> UB` (`UB[0..4096)`) and SwiGLU output (`UB[4096..5120)` BF16 / `UB[4096..4608)` HiF8) strictly inside `UB[0..8192)` protects upper UB regions without spill. Specifically, `post_attn_mlp_norm.asc` (`UB[8192..28672)`) keeps `next_norm` (`w2_off = 12288`) and BF16 `h_mid` (`sum_off = 24576`) resident across Phase 2 with zero GM/L2 write-back of `h_mid`, while `hf8_post_attn_mlp_norm.asc` (`UB[8192..29696)`) keeps pre-scaled `next_norm` (`nw_off = 12288`, scaled by `inv_nx`) resident across Phase 2 and reloads L2-pinned `h_out` in Phase 3 (`dataflow_gated_post_attn_mlp` likewise stages `UB[8192..36864)` above `UB[0..8192)`). Meanwhile, in 3-layer `identity_mlp_chain.asc` (`UB[0..41216)`) and `hf8_identity_mlp_chain.asc` (`UB[0..40192)`), each layer's 16-AIV AdaRMS working buffers (`pr_off = 0`, `mod_a_off` / `m1_off = 256`) drain normalized outputs to L2 (`asc_store_l2_cache_mode::NORMAL_LAST_VICTIM`) before Phase-2 `L0C -> UB` reuses `UB[0..5120)` / `UB[0..4608)`, while preloaded HiF8 scalar scale slots (`_mix_hif8_common.h` consumers) sit permanently untouched above all phases at **`UB[41984..42272)`** (`41984..42144` in `hf8_post_attn_mlp_norm.asc`, `41984..42112` in `hf8_gated_post_attn_mlp.asc`).
3. **3-layer chunking for the `16 KiB` AIV I-Cache**: unrolling all 18 Identity-Mixer layers into one monolith would thrash the `16 KiB` AIV I-Cache. Chunking into **3-layer SuperKernels** with `asc_icache_preload(..., 6)` keeps pure-SIMD HiF8 SuperKernel I-Cache miss rates at **`0.1%–4.7%`** (`hf8_post_attn_mlp_norm = 0.1%`, `hf8_gated_post_attn_mlp = 3.3%`, `hf8_identity_mlp_chain = 4.7%`). Even in BF16 where mixing `__simd_vf__` AdaRMS and `__simt_vf__` SwiGLU yields `18.1%–38.1%` I-Cache miss, `aiv_vec_ratio` is only `3%–4%` vs `aic_mte2_ratio = 64%–70%`, so instruction fetches remain completely hidden behind AIC HBM DMA.

### 3.4 Mechanism 4: Sub-100 ns Hardware Flag Barriers and Measured msprof Swimlane Collapse

Inside a SuperKernel, inter-core completion uses dedicated hardware barrier flags (`FLAG_AIV_GATE = 5`, `FLAG_AIV_INTER = 6`, `FLAG_AIC_INTER = 7` via `asc_sync_inter_arrive/wait`), while intra-group AIC<->AIV handshakes use hardware event registers (`SYNC_L0C_TO_UB = 0/+16`, `SYNC_AIV_TO_AIC = 4/+16`, `SYNC_AIC_TO_AIV = 5/+16`). Replacing `670–1,075` stream task boundaries per request with `< 100 ns` silicon register handshakes removes inter-kernel drain bubbles across all 6 model-precision configurations (`-35.4%` to `-46.7%` total device kernel launches).

Figures 3 and 4 show **authentic CANN 9.3.0 `msprof_*.json` hardware stream swimlanes rendered directly in Perfetto UI on exact matching nanosecond horizontal scales** (`Ascend Hardware` streams on `Ascend950DT_9582`), visualizing how fragmented operator launches collapse into single contiguous SuperKernel bars both at the single-layer / 3-layer cluster level and across full Euler denoising steps:

![Single-Layer and Multi-Layer Cluster msprof Swimlane Zoom: From Fragmented Operator Launches to One Coupled SuperKernel](assets/dataflow_msprof_superkernel_zoom.png)

- **Figure 3 — Single-layer and 3-layer cluster collapse (`5 -> 1`, `12 -> 1`, and `7 -> 1` tasks)**:
  - **Callout A (`WALL-OSS-1.0-Nano · Static HiF8`, Layer 3 Gated Post-Attn-MLP, identical `17.5 µs` window)**: with SuperKernels disabled, `Stream 19` dispatches **`5` back-to-back tasks** (`hf8_smallm_cube` `o_proj` -> `hf8_gated_residual_modulated_rmsnorm_quant` -> `hf8_smallm_cube` `gate_up` -> `hf8_swiglu_static_quant` -> `hf8_smallm_cube` `down`) spanning **`16.131 µs`**. Under `ascend:dataflow`, all 5 launches collapse into **`1` coupled `__mix__(1, 2)` task** (`xinfer_aot_hf8_gated_post_attn_mlp_device`, **`-80.0%` launches**) completing in **`13.488 µs` (`-16.4%`)**.
  - **Callout B (`WALL-OSS-1.0-Nano · Static HiF8`, adjacent Layers 4..6 3-Layer Identity-Mixer cluster, identical `41.0 µs` window)**: with SuperKernels disabled, three consecutive Identity-Mixer layers emit **`12` alternating Vector/Cube tasks** (`3 × [double_adarms_quant -> smallm_cube(gate_up) -> swiglu_quant -> smallm_cube(down)]`) spanning **`39.147 µs`** (and `13` tasks / `42.362 µs` on Cluster 0 Layers 0..2). Under `ascend:dataflow`, the entire 3-layer loop executes as **`1` persistent SuperKernel launch** (`xinfer_aot_hf8_identity_mlp_chain_device`, **`-91.7%` launches**) finishing in **`25.068 µs` (`-36.0%`**, saving `14.079 µs` in a single cluster; Cluster 0 drops to `23.804 µs`).
  - **Callout C (`WALL-OSS-0.5 · Static HiF8`, Layer 0 Post-Attn-MLP-Norm, identical `24.5 µs` window)**: collapses **`7` separate tasks** (`hf8_static_quant` + `3 × hf8_smallm_cube` + `hf8_swiglu_static_quant` + `2 × hf8_rmsnorm_static_add`, **`22.756 µs`** on `Stream 220`) into **`1` SuperKernel launch** (`xinfer_aot_hf8_post_attn_mlp_norm_device`, **`-85.7%` launches**, **`14.271 µs`, `-37.3%`** on `Stream 221`) with **`0` `MEMCPY_ASYNC`** tasks.

![Same-Time-Scale msprof Step Swimlane Comparison: SK Disabled, Stage Fusion, and Full Dataflow Fusion](assets/dataflow_msprof_swimlane_comparison.png)

- **Figure 4 — Same-horizontal-time-scale step swimlane shortening across progressive fusion stages and both VLA models**:
  - **Panel A (`WALL-OSS-1.0-Nano · BF16`, Euler Step 5 locked to an identical `600.0 µs` Perfetto window)**:
    1. **SK Disabled (`Baseline`, `Stream 10`)**: `113` fragmented compute tasks fill **`581.521 µs / step`** (`1,166` compute tasks / `5.899 ms` across 10-step Flow Action; `821.831 µs / step` / `8.326 ms` under RTC).
    2. **Stage Fusion SK (`Gate-1`, `Stream 10`)**: fusing the six 3-layer Identity-Mixer clusters into `identity_mlp_chain` cuts launches nearly in half to **`57` compute tasks / step (`-49.6%`)** and visibly shortens the step bar on the same `600 µs` scale to **`489.408 µs / step (`-15.8%`**; `605` tasks / `5.024 ms` Action).
    3. **Full Dataflow SK (`ascend:dataflow`, `Stream 102`)**: adding `gated_post_attn_mlp` across all 6 full-attention layers and 1-wave `[20/40]` QKV fusion compresses the step further to **`39` compute tasks / step (`-65.5%`**; `406` tasks / `4.783 ms` Action, `2,200 -> 1,172` E2E kernels **`-46.7%`**) and **`471.077 µs / step (`-19.0%`)`**.
  - **Panels B1 & B2 (`Static HiF8` step swimlanes on matching `550.0 µs` and `1,500.0 µs` Perfetto scales)**:
    - **Panel B1 — `WALL-OSS-1.0-Nano · Static HiF8` (`Stream 19`, `550.0 µs` window)**: compute launches per Euler step drop by **`-67.2%` (`137 -> 45`** compute tasks, plus `16` sub-µs `.clone()` `MEMCPY_ASYNC`; Action `1,405 -> 466` `-66.8%`, E2E `2,283 -> 1,345` **`-41.1%`**), shortening step duration from **`527.701 -> 432.559 µs` (`-18.0%`)**.
    - **Panel B2 — `WALL-OSS-0.5 · Static HiF8` (`Stream 220` vs `Stream 221`, `1,500.0 µs` window)**: across all 36 full-attention Action layers, combining `hf8_post_attn_mlp_norm` (`7 -> 1` tasks/layer) with 1-wave `[28/56]` split-KV routing cuts compute launches per step by **`-52.3%` (`415 -> 198`**, `0` `MEMCPY_ASYNC`; E2E `2,869 -> 1,784` **`-37.8%`**) and shortens step duration from **`1,469.692 -> 1,205.144 µs` (`-18.0%`)**.

---

## 4. Exploiting the 128 MiB Shared L2 Cache as an On-Die Dataflow Fabric

Figure 5 shows how `ascend:dataflow` transforms Ascend 950DT's `128 MiB` shared L2 cache from a thrashing victim cache into a deterministic on-die storage and cross-core transpose fabric.

![Ascend 950DT L2 Cache Hierarchy and Measured Read-Hit Gains](assets/dataflow_l2_sram_hierarchy.png)

### 4.1 Capacity Asymmetry Between Streamed Euler Weights and Reusable State

Table 2 compares the exact binary byte footprints (`1 MiB = 1,048,576 B`) of streamed Action weights against reusable KV caches and active inter-core workspaces across both VLA architectures.

| Tensor Family | `WALL-OSS-0.5` ($P = 768, M = 16, S = 5$) | `WALL-OSS-1.0-Nano` ($P = 464, M = 16, S = 10$) | L2 Cache Policy & Rationale |
|---|---|---|---|
| **Streamed Action Weights / Step** | **`756.00 MiB`/step BF16** (`3.69 GiB`/req)<br>**`378.00 MiB`/step HiF8** (`1.85 GiB`/req) | **`372.00 MiB`/step BF16** (`3.63 GiB`/req)<br>**`186.00 MiB`/step HiF8** (`1.82 GiB`/req) | **`NORMAL_FIRST_VICTIM`**: `1.45×–5.91×` larger than `128 MiB` L2 every single step; zero intra-step reuse. |
| **Reusable `prompt_kv` Cache** | **`27.00 MiB` BF16** (`[36, 2, 1, 2, 768, 128]`) | **`5.44 MiB` BF16** (`[6, 2, 1, 2, 464, 256]`)<br>**`2.81 MiB` HiF8** (`[6, 2, 1, 2, 480, 256]` `uint8`) | **`NORMAL_LAST_VICTIM`**: fits in `2.2%–21.1%` of L2; read `5×` or `10×` across Euler steps. |
| **Split-KV & GDN Intermediates** | `o_part` + `ml_part` (`< 1.1 MiB`) | `o_part` (`768 KiB`) + `ml_part` (`6 KiB`); GDN `q, k, v, beta, g` | **`NORMAL_LAST_VICTIM`**: written by producer kernel and consumed immediately by 64-AIV reducer / recurrence. |
| **Cross-Core Ring Workspaces** | `proj_ws` (`32 KiB`), `mid_ws` (`16–32 KiB`), `hid_ws` (`32–64 KiB`) | `h_io, br_io, gate_io` (`32 KiB` each), `normed_ws` (`16–32 KiB`), `hidden_ws` (`32–64 KiB`) | **`NORMAL_LAST_VICTIM`**: persistent `Carver` ring slices (`_runtime.py`); `< 256 KiB` total (`< 0.2%` of L2). |
| **Total Pinned L2 Working Set** | **`< 28.5 MiB` (`22.3%` of `128 MiB` L2)** | **`< 6.5 MiB` (`5.1%` of `128 MiB` L2)** | Comfortably co-resides in `128 MiB` L2 with `> 99.7%` hit rate once weights are victim-scoped! |

### 4.2 Two-Tier Victim Scoping and Cross-Core Column-to-Row Transpose Workspaces

Under default unscoped caching, streaming `186–756 MiB` of linear weights through L2 on every Euler step overwrites LRU ways holding `prompt_kv`, `o_part`/`ml_part`, and GDN state tensors. `ascend:dataflow` enforces a strict two-tier per-DMA cache policy across `src/dataflow/*.asc`, `src/hif8/*.asc`, and `src/mxfp8/*.asc`:

1. **`asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM` on streamed weights and one-shot inputs**: every `asc_copy_gm2l1_nd2nz` weight load (`W_qkv, W_o, W_gu, W_dn`) and single-use scale fetch marks its cache lines as first-eviction candidates so streaming weights recycle a small victim subset of L2 ways without displacing resident state.
2. **`asc_load_l2_cache_mode::NORMAL_LAST_VICTIM` and `asc_store_l2_cache_mode::NORMAL_LAST_VICTIM` on `prompt_kv` and cross-core column-to-row transpose workspaces**: why must `identity_mlp_chain` and `post_attn_mlp_norm` pass `br_io`, `o_ws`, `normed_ws`, and `hidden_ws` through L2 at all instead of keeping everything inside private UB? Because **Cube and Vector cores partition matrices along orthogonal axes**:
   - In `down_proj` and `o_proj`, **`32` AICs** partition output columns $N = 1024$ into **`32` column shards of `[16, 32]`** (`bid * 32 .. bid * 32 + 31`).
   - In the immediately following `RMSNorm` or `AdaRMSNorm`, variance reduction $\frac{1}{1024}\sum_{j=1}^{1024} x_{i,j}^2$ requires **all `1024` columns of a single token row `[1, 1024]`** on one AIV (`aiv_id = 0..15`)!
   - Conversely, after `16` AIVs produce `16` normalized rows (or `64` AIVs produce `64` sub-tiles of `hidden_ws` `[16, 2048]`), **all `32` AICs** must broadcast the entire `[16, 1024]` or `[16, 2048]` activation matrix into their private `L1` buffers for the next GEMM.
   - Pinning these `16–64 KiB` `RuntimeState.scratch` ring buffers in L2 with `asc_store_l2_cache_mode::NORMAL_LAST_VICTIM` on writes and `asc_load_l2_cache_mode::NORMAL_LAST_VICTIM` on reads turns the `128 MiB` L2 cache into a **zero-HBM on-die cross-core column-to-row transpose and broadcast switch** operating at `99.94%–100.00%` L2 hit rate!

### 4.3 Hardware L2 Cache Hit/Miss Counter Proof

Table 3 reports hardware L2 cache counters captured via `msprof --aic-metrics=L2Cache` on `WALL-OSS-1.0-Nano · BF16` (`prof_base_l2` vs `gate1_df1_l2`).

| Operator / Measurement Scope | Baseline L2 Read Hit (`Hits / Misses`) | `ascend:dataflow` L2 Read Hit (`Hits / Misses`) | `ascend:dataflow` L2 Write Hit | Hardware Mechanism Verified |
|---|---|---|---|---|
| **Prefill GDN Pre-State** (`dconv4` `60.5%` + `silu_norm` **`16.82%`** + `beta` `92.5%`) | **`51.23%`** (`8.673M / 7.880M` miss) | **`99.92%`** (`15.458M / 0.0124M` miss) | **`100.00%`** (`0` miss) | **`-99.84%` read misses**: eliminates `[464, 6144]` GM conv spill & pins GDN inputs. |
| **Action Split-KV Reduce** (`attn_reduce_d256`, `64` AIVs) | **`31.00%`** (`2.118M / 4.715M` miss) | **`99.96%`** (`24.993M / 0.0094M` miss) | **`100.00%`** (`0` miss) | **`-99.80%` read misses**: `FIRST_VICTIM` weights stop evicting `o_part` / `ml_part`. |
| **Prefill GDN OutNorm** (`gdn_gated_rmsnorm`, **unchanged kernel!**) | **`75.16%`** (`4.085M / 1.350M` miss) | **`99.97%`** (`7.165M / 0.0024M` miss) | **`100.00%`** (`0` miss) | **`-99.82%` read misses**: proves upstream `FIRST_VICTIM` weight scoping heals downstream L2 residency! |
| **Prefill GDN Recurrence** (`ChunkGatedDeltaRule`) | **`78.66%`** (`24.410M / 6.623M` miss) | **`99.76%`** (`34.890M / 0.0850M` miss) | **`100.00%`** (`0` miss) | **`-98.72%` read misses**: `q, k, v, beta, g` arrive L2-hot via `LAST_VICTIM`. |
| **Action Modulated AdaRMS** (`adarms_gated`, `64` AIVs) | `95.32%–95.74%` (`0.705M` miss) | **`99.94%`** (`11.092M / 0.0065M` miss) | **`100.00%`** (`0` miss) | **`-99.08%` read misses**: `h_io`, `br_io`, `gate_io` stay L2-resident across all 10 steps. |
| **Action 64-AIV Euler Head** (`dataflow_action_euler_head`) | — | **`99.81%`** (`4.889M / 0.0094M` miss) | `93.99%` (`0.0017M` miss) | All 64 AIVs read `h_final` and FP32 `W_head` hot from L2. |
| **Vision LayerNorm** (`LayerNormV4` $\to$ `vision_layernorm_cast`) | `56.60%` (`4.509M / 3.458M` miss) | **`72.85%`** (`6.067M / 2.260M` miss) | **`100.00%`** (`0` miss) | **`-34.6%` read misses** via single-pass FP32 stats + L2 hints. |
| **Vision & Prefill `L0C -> UB` GEMMs** (`vision_gemm` / `prefill_swiglu`) | `90.71%` (`MatMulV3`) | **`97.53%` / `94.38%`** | **`100.00%`** (`0` miss) | Eliminates `[868, 4096]` and `[464, 12288]` GM epilogue write/read spills. |
| **1-Iter Steady-State Flow Total** (`2,205 -> 1,417` Gate-1) | `88.58%` R / `96.60%` W (`6.25M` W) | **`90.85%` R** (`87.27%` multi-req) | `96.32%` W (**`4.22M` W, `-32.5%`**) | **`-32.5%` total L2 writes/request** (and `-27.3%` L2 write misses across multi-req trace). |

Note the third row (`gdn_gated_rmsnorm`): **that kernel's binary was not modified at all**, yet its L2 read misses dropped by **`-99.82%` (`1.350M -> 0.0024M`, hit rate `75.16% -> 99.97%`)** purely because upstream weight DMAs were tagged `NORMAL_FIRST_VICTIM` and stopped polluting L2!

---

## 5. Dynamic AIC / AIV Core-Count and Coupling-Mode Reconfiguration

Ascend 950DT provides `32` AICs and `64` AIVs, but fixing one static core count or one coupling mode across a VLA forward pass severely degrades performance. Figure 6 and Table 4 detail why `ascend:dataflow` continuously reconfigures both **task coupling mode** (`AI_CORE`, `MIX_AIC __mix__(1, 2)`, `AI_VECTOR`) and **active core counts** across stages—and dynamically switches between `16` and `64` active AIVs *inside* running SuperKernels.

![Dynamic AIC/AIV Reconfiguration and Wave Quantization Cliff](assets/dataflow_core_reconfiguration_waves.png)

### 5.1 Stage-by-Stage and Intra-Kernel Core Reconfiguration Schedule

| Stage | Operator (`msprof` symbol) | Coupling Mode | Active Grid (`AIC / AIV`) | Hardware Rationale & Reconfiguration Purpose |
|---|---|---|---|---|
| **Vision** | `QuantBatchMatmulV3` / `aclnnMm` (`o_proj`, `down_proj`, FP8 ViT) | `AI_CORE` | **`30..32 / 0`** | Pure Cube execution saturates `aic_mac_ratio = 73%–85%` on large $M$ GEMMs without reserving AIVs. |
| **Vision** | `dataflow_vision_gemm_epilogue` (`Nano` ViT / `0.5` Merger) | `MIX_AIC` | **`32 / 64`** | 1-wave `128×128` 2D spiral Cube tiles stream `L0C -> UB` into `64` AIVs (`64×128`) for Bias + `GELU_tanh` / Residual (`aiv_mte2 = 0%`). |
| **Vision** | `dataflow_vision_res_layernorm` / `mx_*` / `hf8_*` | `AI_VECTOR` | **`0 / 64`** | Multi-row vector batching (`_mx_pick_batch` up to `8` rows/AIV) saturates all `64` AIVs (`aiv_vec = 62%–85%`) while freeing Cube cores. |
| **Prefill** | `dataflow_prefill_gemm_swiglu` (BF16 MLP & `0.5` BF16 ViT) | `MIX_AIC` | **`32 / 64`** | `32` AICs (`aic_mac = 85%–86%`, `fixpipe = 3%–5%`) feed `64` AIVs on-chip for SwiGLU, eliminating `250.1–891.0 MiB` tensors (`500 MiB–1.74 GiB` GM round-trip). |
| **Prefill** | `dataflow_prefill_gdn_prestate` (`Nano` 18L GDN) | `AI_VECTOR` | **`0 / 64`** | 2D `(row_tile=32) × (4-head group)` tiling across all `64` AIVs (`aiv_vec = 82%`, `99.92%` L2 read hit). |
| **Prefill** | `prefill_qkv_norm_split` / `rope_d64` / `attn_gate` | `AI_VECTOR` | **`0 / 64`**, **`0 / 58`** | Exact 8-token chunking ($58 = 464 / 8$ at $P = 464$) eliminates idle tail vector cores. |
| **Action** | `dataflow_action_preamble` (`1` call/req) | `AI_VECTOR` | **`0 / 16`** | Exact 1 AIV per action token ($M = 16$) computes M-RoPE, `pinned_rows`, $\mathbf z_0$, and $\mathbf v_{\mathrm{pad}}$ in `4.4 µs` (replaces `36` `blk=1` ops). |
| **Action** | `identity_mlp_chain` / `hf8_identity_mlp_chain` (`3` layers/call) | `MIX_AIC` | **`32 / 64`** (`16 <-> 64` AIV) | **Intra-kernel AIV reconfiguration**: `16` AIVs run 1-row `[1, 1024]` AdaRMS (overlapped with `32`-AIC `W_gu` prefetch) $\to$ expands to **all `64` AIVs** for `L0C -> UB` SwiGLU+Quant $\to$ loops 3 layers on-chip. |
| **Action** | `post_attn_mlp_norm` / `gated_post_attn_mlp` / `hf8_*` | `MIX_AIC` | **`32 / 64`** (`16 <-> 64` AIV) | `64`-AIV prelude quant (HiF8) $\to$ `32`-AIC `o_proj` $\to$ `16`-AIV norm (+`W_gu` prefetch) $\to$ `64`-AIV `L0C -> UB` SwiGLU $\to$ `32`-AIC `down` $\to$ `16`-AIV next norm. |
| **Action** | `action_qkv_norm_rope_kvcache` / `action_qkv_rope_kvcache` | `MIX_AIC` | **`20 / 40`** | **Exact 1-head-per-AIC single wave**: `8Q + 2K + 2V + 8Gate = 20` blocks on `Nano` ($5120 / 256$); `16Q + 2K + 2V = 20` blocks on `0.5` ($2560 / 128$), replacing `32/0` GEMM + 2–3-wave `88..180/0` Vector (`-31.1%` to `-45.1%`). |
| **Action** | `action_attn_scan64_d256` (`Nano`) vs `KEY_TILE=128` (`0.5`) | `MIX_AIC` | **`32 / 64`**, **`28 / 56`** | **Wave-aware split-KV routing**: keeps Mix block grid $\le 32$ (`4 × 8 = 32` on `Nano`; `4 × 7 = 28` on `0.5`), preventing `52/104` 2-wave spill (`-1.415 ms`!). |
| **Action** | `dataflow_action_attn_reduce_d256` (`Nano` BF16 / MXFP8) | `AI_VECTOR` | **`0 / 64`** | 3D sub-row split: `8 heads × 2 row-halves (8 rows) × 4 col-slices (64 cols) = 64` AIVs (was `0 / 16` AIVs; `99.96%` L2 read hit). |
| **Action** | `dataflow_action_euler_head` (`5` or `10` steps/req) | `AI_VECTOR` | **`0 / 64`** | 2D sub-row split: `16 tokens × 4 DoF-slices (7 DoFs/AIV) = 64` AIVs in pure FP32 (was `2/4` Mix + `16/0` AIV; `127.8 -> 40.2 µs`, **`3.18×`**). |

### 5.2 Quantitative Rationale: Wave Quantization Cliff, Exact-Head Grids, and 64-AIV Sub-Row Splitting

Three hardware laws govern why core counts must adapt to each operator's exact tensor geometry:

1. **The `32`-AIC Single-Wave Quantization Cliff (`-1.415 ms` on `WALL-OSS-0.5`)**:
   On Ascend 950DT, a `__mix__(1, 2)` kernel with grid $G$ occupies $\lceil G / 32 \rceil$ hardware waves. Let $L = P + M$ denote total KV sequence length, $T_K$ the KV tile size (`KEY_TILE`), and $Q_{\mathrm{blk}}$ the number of query heads packed per AIC block (`Q_PER_BLK`), so $G = (H_q / Q_{\mathrm{blk}}) \cdot \lceil L / T_K \rceil$:
   - On **`WALL-OSS-1.0-Nano`** ($H_q = 8, H_{kv} = 2, d = 256, P = 464, M = 16 \implies L = 480$), `action_attn_mix.asc` sets $T_K = 64$ and $Q_{\mathrm{blk}} = 2$ (`4` head-pairs), yielding $G = 4 \times \lceil 480 / 64 \rceil = 4 \times 8 = \mathbf{32}$ Mix blocks (`32 AIC / 64 AIV`)—an **exact 100%-occupancy single wave** (`398.0 µs` across 60 calls).
   - On **`WALL-OSS-0.5`** ($H_q = 16, H_{kv} = 2, d = 128, P = 768, M = 16 \implies L = 784$), applying $T_K = 64$ with $Q_{\mathrm{blk}} = 4$ launches $G = (16 / 4) \times \lceil 784 / 64 \rceil = 4 \times 13 = \mathbf{52}$ Mix blocks (`52 AIC / 104 AIV`). Because $52 > 32$, hardware serializes execution into **Wave 1 (`32 AIC / 64 AIV`) + Wave 2 (`20 AIC / 40 AIV`, leaving `12` AICs and `24` AIVs idle)**, ballooning attention time across `180` calls to **`3,302.0 µs`** (`Action P50 = 7.11 ms`). Keeping $d = 128$ on `ascend:kernels`'s `KEY_TILE = 128, Q_PER_BLK = 4` split-KV scan (`attention_kvcache_scan_h16_kv2_d128` in `xinfer/ops/backends/ascend/src/attn/attention_kvcache.py`, packing two 4-head tiles of 64 query rows per KV head, routed via `action_mlp.py`) yields $G = (16 / 4) \times \lceil 784 / 128 \rceil = 4 \times 7 = \mathbf{28}$ Mix blocks (`28 AIC / 56 AIV` $\le 32$), completing in **1 wave at `1,897.3 µs`** and saving **`-1,404.7 µs` attention / `-1.415 ms` total `msprof` device time (`-42.5%`)** across all three `WALL-OSS-0.5` precisions!

2. **Exact-Head `20 / 40` Single-Wave QKV+RoPE+KVCache Reconfiguration (`-31.1%` to `-45.1%`)**:
   In baseline `Nano` Action QKV, a `32`-AIC `MatMulV3` (`~401 µs`) wrote `[16, 5120]` to GM, followed by a `180`-block Vector kernel (`180 / 64 = 2.81` waves = **3 AIV waves**, `491.0 µs`) for QK-Norm, partial RoPE, gate split, and KV cache append (`892.0 µs` total). Reconfiguring into a **`20 AIC / 40 AIV`** `__mix__(1, 2)` grid maps **exactly 1 head (or gate slice) of width `256` per AIC**: blocks `0..7` compute 8 Q heads (`L0C -> UB` Q-RMSNorm + partial RoPE), blocks `8..9` compute 2 K heads (`L0C -> UB` K-RMSNorm + partial RoPE + direct `k_cache` write), blocks `10..11` compute 2 V heads (`L0C -> UB` BF16 cast + `v_cache` write), and blocks `12..19` compute 8 attention gate slices—finishing in **1 wave at `489.6 µs` (`-45.1%`)** with `aic_mte2_ratio = 79%`. The same `20 / 40` geometry on `WALL-OSS-0.5` (`16Q + 2K + 2V` of width `128`) cuts `1,570 µs` (`32/0` + `88/0` 2-wave) down to **`1,081.3 µs` (`-31.1%`)**.

3. **Intra-Kernel `16 <-> 64` AIV Switching and Sub-Row `64`-AIV Vector Decomposition (`3.18×`)**:
   Naive row-parallel dispatch on $M = 16$ assigns 1 token per AIV (`16 / 64 = 25%` AIV utilization). Where a row reduction is mandatory (`RMSNorm` / `AdaRMSNorm` over $D_a = 1024$, just `16 × 64`-float vector chunks), `16` active AIVs finish in `< 3 µs` without cross-core reduction overhead while all `32` AICs prefetch weights, after which the SuperKernel immediately expands to **all `64` AIVs** (`100%` AIV utilization) on elementwise `SwiGLU + Quant`. For standalone Vector bottlenecks (`adarms_norm`, `attn_reduce_d256`, `action_euler_head`), we partition **both token rows and column/DoF slices** (`16 rows × 4 DoF slices = 64` AIVs in `dataflow_action_euler_head`), slashing 10-step FP32 readout + Euler integration from `127.8 µs` (`2/4` Cube + `16/0` Vector) to **`40.2 µs` (`3.18×` speedup)**.

### 5.3 Multi-Lane Serving Duality of Coupled MIX_AIC Scheduling

Under multi-robot closed-loop fleet serving (`benchmarks/performance.py`), XInfer's engine overlaps Vision, Prefill, and Action dispatches across multiple streams/lanes. Pure `AI_CORE` (`32/0`) and pure `AI_VECTOR` (`0/64`) kernels allow two concurrent lanes to co-execute simultaneously on Cube and Vector pipes, whereas a coupled `MIX_AIC` (`32/64`) kernel reserves paired `1 AIC + 2 AIV` blocks together to keep its `L0C -> UB` crossbar open.

This architectural duality explains the exact fleet curves in Section 7.1:
- **Single-request & sub-knee tail latency drops across all 6 configurations**: server P95 at matched load drops by **`-29.4%`** on `Nano MXFP8` (`@17` robots: `119.1 -> 84.1 ms`, lifting peak throughput to **`98.4 req/s`, `+3.8%`**), **`-22.1%`** on `Nano HiF8` (`@19` robots: `108.0 -> 84.1 ms`), **`-18.6%`** on `0.5 BF16` (`@6` robots: `166.2 -> 135.3 ms`), and **`-10.6%`** on `0.5 HiF8` (`@10` robots: `111.2 -> 99.5 ms`).
- **Extreme saturation (`14–20` robots) on `Nano BF16` and `Nano HiF8`**: converting Vision/Prefill BF16 GEMMs (`Nano BF16`) and Action standalone `hf8_smallm_cube` (`32/0`) + Vector (`0/64`) kernels (`Nano HiF8`) into `MIX_AIC` (`32/64`) slightly reduces cross-lane Cube/Vector co-issuance right at the `1.5×` knee (`14 -> 13` robots on `Nano BF16`, `20 -> 19` robots on `Nano HiF8`), trading 1 robot of saturation count for `-22%` to `-35%` lower server P95 tail latency (`88.7` vs `137.7 ms`, `84.1` vs `129.3 ms`). Notably, `Nano MXFP8` keeps Vision/Prefill on `AI_CORE` `QuantBatchMatmulV3` (`32/0`) + `AI_VECTOR` `mx_*` (`0/64`) while running `MIX_AIC` SuperKernels in Action—achieving **both** lower latency (`-21.6%` P50, `-29.4%` P95) **and** higher peak fleet throughput (`98.4 req/s`).

---

## 6. Zero-Fork Cross-Backend Software Architecture

The entire `ascend:dataflow` stack integrates into the shared XInfer trunk without any model-level branching or backend leaks:

- **Zero model or engine forks**: `0` `_forward_dataflow` branches, `0` environment toggles, and `0` special model options. `WALL-OSS-0.5` (`xinfer/models/wall_oss_0_5/optimized.py`, `xinfer/models/wallx/optimized.py`) and `WALL-OSS-1.0-Nano` (`xinfer/models/wall_oss_1_0_nano/optimized.py`) invoke identical operator interfaces on CPU, CUDA, and Ascend NPU.
- **Priority-based operator registry (`ascend:dataflow`, `priority = 15`)**: `xinfer/ops/backends/ascend/dataflow/__init__.py` registers `25` new AscendC kernels (`22` in `src/dataflow/` across `10` `.asc` files—with `-ffp-contract=off` applied in `xinfer/ops/backends/ascend/src/dataflow/sources.cmake` to the `5` coupled Mix/GEMM `.asc` translation units `action_attn_mix.asc`, `identity_mlp_chain.asc`, `post_attn_mlp_norm.asc`, `prefill_gemm_swiglu.asc`, and `vision_gemm_gelu.asc` to preserve uncontracted FP32 multiply-add rounding parity—plus `3` coupled HiF8 SuperKernels in `src/hif8/`, expanding `src/hif8/` from `21` to `24` kernels) above `priority = 10` of `ascend:kernels` / `ascend:torch_npu`. Every operator remains individually overridable via `--op-backends` or `--reference-ops`, and falls back cleanly when shapes lie outside specialized constraints (such as `WALL-OSS-0.5` ViT `o_proj`/`down_proj` delegating `gemm_add_rms_norm` to `aclnnMm` + `buffered_add_rmsnorm`, and `patch_embed` $K = 1176$ falling back cleanly on $K \bmod 64 \neq 0$).
- **8 first-class macro `OpSpec`s**: `xinfer/ops/__init__.py` defines `action_step_preamble`, `add_layer_norm_cast`, `identity_mlp_chain`, `post_attn_mlp_norm`, `gated_post_attn_mlp`, `hifloat8_identity_mlp_chain`, `hifloat8_post_attn_mlp_norm`, and `hifloat8_gated_post_attn_mlp`, each backed by pure-PyTorch references (`xinfer/ops/reference/`), composed CUDA delegates (`xinfer/ops/backends/cuda/`), strict fallback tracking in `FUSED_OPS` (`XINFER_OPS_STRICT=1`), and exact FLOP/byte formulas in `xinfer/observability/op_cost.py`.
- **Unified `StageQuant`, shared `_runtime.py`, and AST layering gate**: `StageQuant` (`xinfer/models/layers/quantization/stage.py`) unifies `bf16`, `mxfp8`, `nvfp4`, and `hif8` dispatch across all model modules; `xinfer/ops/backends/_runtime.py` shares hardened `derived()` weight caching and `Carver` scratch allocation across CUDA and Ascend; `xinfer/observability/load_profile.py` records native `torch.npu.Event` stage spans in `SpanRecorder`; and `tests/unit/test_layering.py` statically forbids `xinfer/models/**` from importing `xinfer.ops.backends`, `torch.cuda`, `torch.npu`, or `torch_npu`.

### 6.1 Reproducible CLI: Default Serving, A/B Backend Pinning, and Hardware Profiling

`ascend:dataflow` (`priority = 15`) activates automatically on Ascend 950DT with zero flags, while `--op-backends` enables surgical per-operator A/B comparisons against `ascend:kernels` (BF16/MXFP8 `priority = 10`) or `ascend:torch_npu` (HiF8 `priority = 10`):

```bash
# 1. Default ascend:dataflow serving & single-request / solo-fleet benchmarking (DVPP enabled)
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

# 2. Surgical --op-backends A/B pinning back to priority=10 baseline providers
#    (BF16/MXFP8 ops pin to ascend:kernels; HiF8 macro SuperKernels pin to ascend:torch_npu)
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

# 3. Closed-loop stage span breakdown (torch.npu.Event) & CANN msprof PMU / L2Cache capture
xinfer-profile load --model wall-oss-1.0-nano --checkpoint /path/to/nano-hif8 --device npu:0 \
  --model-options '{"quantization":"hif8","image_preprocess_device":"gpu"}' \
  --requests requests_216.msgpack --robots 19 --out artifacts/nano-hif8-load

msprof --output=artifacts/msprof-pmu --aic-mode=task-based --aic-metrics=PipeUtilization \
  --application="python benchmarks/request_latency.py --model wall-oss-1.0-nano --checkpoint /path/to/nano-bf16 --device npu:0 --model-options '{\"image_preprocess_device\":\"gpu\"}' --requests-file flow.msgpack --warmup-runs 3 --runs 1 --out artifacts/pmu-run.json"

msprof --output=artifacts/msprof-l2 --aic-mode=task-based --aic-metrics=L2Cache \
  --application="python benchmarks/request_latency.py --model wall-oss-1.0-nano --checkpoint /path/to/nano-bf16 --device npu:0 --model-options '{\"image_preprocess_device\":\"gpu\"}' --requests-file flow.msgpack --warmup-runs 3 --runs 1 --out artifacts/l2-run.json"
```

---

## 7. Empirical Benchmarks, msprof Hardware Profiling, and Multi-Axis Ablations

Figure 7 synthesizes our primary-verified CANN 9.3.0 hardware measurements across all 6 `Model × Precision` configurations, 12 operator-cluster `msprof` ablations, progressive `Eager vs NPUGraph` and `Flow vs RTC` mechanism isolations, and solo closed-loop multi-robot fleet tests.

![6-Row Benchmarks, 12-Cluster Waterfall, and Progressive Ablations](assets/dataflow_ablation_and_benchmarks.png)

### 7.1 Six-Row Apples-to-Apples End-to-End, Fleet, and Numerical Parity Matrix

Table 5 reports strictly apples-to-apples comparisons between the pre-dataflow baseline (`4505890` / `8c23cb8`) and `ascend:dataflow` (`9873cfc`) on **Ascend 950DT** (CANN 9.3.0, DVPP GPU image preprocessing, single-tenant idle NPU with full host CPUs and zero competing jobs). Both single-request latency harnesses are listed explicitly where applicable: **`50`-run Flow** (`benchmarks/performance.py` internal latency step; `flow + rtc` on `0.5`) and **`216`-run Mixed Flow+RTC** (`benchmarks/request_latency.py` over the full 216-request recorded Nano trajectory set).

| # | Model · Precision | Variant | Stage P50 `V + P + A = Sum` | Idle E2E P50 DVPP (`50`-run / `216`-run) | `msprof` 1-Iter Device Time | `msprof` Kernels (`AIC / AIV / MIX`) | Solo Fleet Capacity & Server `P50 / P95` | Peak `req/s` | E2E Parity Cosine & Determinism |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| **1** | **WALL-OSS-0.5 · BF16** | Base (`8c23cb8`) | `13.25 + 17.27 + 7.57 = 38.10 ms` | `44.75 ms` (`45.16 ms` standalone) | `38.481 ms` | `2,575` (`827 / 1316 / 432`) | `6` (`154.3 / 166.2 ms`) | `33.1` (`33.4`) | — |
| | | **`ascend:dataflow`** | **`12.77 + 16.39 + 6.02 = 35.18 ms`** (`-7.7%`, A **`-20.5%`**) | **`41.98 ms`** (`-6.2%` vs `44.75`; `-7.0%` vs `45.16`) | **`36.634 ms`** (`-4.8%`) | **`1,634`** (`253 / 740 / 641`, **`-36.5%`**) | `6` (**`126.3 / 135.3 ms`**, **`-18.2% / -18.6%`**) | **`33.2`** (`33.6`) | `cos=0.999847`, `diff=0.0` |
| **2** | **WALL-OSS-0.5 · MXFP8 (1×128 V+P)** | Base (`8c23cb8`) | `8.88 + 9.71 + 7.58 = 26.17 ms` | `33.12 ms` (`32.42 ms` standalone) | `26.859 ms` | `2,488` (`827 / 1229 / 432`) | `9` (`92.0 / 131.3 ms`) | `49.7` (`50.0`) | — |
| | | **`ascend:dataflow`** | **`8.93 + 9.71 + 6.02 = 24.67 ms`** (`-5.7%`, A **`-20.6%`**) | **`32.32 ms`** (`-2.4%`, engine **`-4.8%`**) | **`25.080 ms`** (`-6.6%`) | **`1,607`** (`287 / 713 / 607`, **`-35.4%`**) | `9` (`95.9 /` **`126.7 ms`**, **`-3.5%` P95**) | `49.5` (`50.1`) | `cos=0.999964`, `diff=0.0` |
| **3** | **WALL-OSS-0.5 · Static HiF8 (V+P+A)** | Base (`4505890`) | `7.88 + 8.67 + 6.78 = 23.33 ms` (`rtc`: `23.47 ms`) | `29.46 ms` (`30.46 ms` `base2`) | `24.021 ms` | `2,869` (`1007 / 1610 / 252`) | `10` (`84.9 / 111.2 ms`) | `57.7` (`58.6`) | `quantize_attention=False` |
| | | **`ascend:dataflow`** | **`7.72 + 8.74 + 5.78 = 22.24 ms`** (`-4.7%`, A **`-14.7%`**; `rtc` **`22.19 ms`**) | **`28.19 ms`** (`-4.3%` / **`-7.5%`**) | **`22.729 ms`** (`-5.4%`) | **`1,784`** (`467 / 890 / 427`, **`-37.8%`**) | `10` (**`84.4 / 99.5 ms`**, **`-10.6%` P95**; `@9` `-20.4%` P50) | `55.3` (`56.1`) | `cos=0.998087` (`flow`), `diff=0.0` |
| **4** | **WALL-OSS-1.0-Nano · BF16** | Base (`8c23cb8`) | `4.47 + 6.74 + 5.48 = 16.69 ms` (`rtc`: `19.30 ms`) | `21.14 ms` / `23.65 ms` | `17.992 ms` | `2,200` (`551 / 1289 / 358 + 2`) | `14` (`84.6 / 137.7 ms`; `@13`: `68.8 / 92.5 ms`) | `79.5` (`79.8`) | — |
| | | **`ascend:dataflow`** | **`4.29 + 6.44 + 4.70 = 15.44 ms`** (`-7.5%`; `rtc` **`15.26 ms`, `-20.9%`**, A **`-39.7%`**) | **`20.00 ms` (`-5.4%`) / `19.70 ms` (`-16.7%`)** | **`16.185 ms`** (`-10.0%`) | **`1,172`** (`65 / 691 / 414 + 2`, **`-46.7%`**) | `13` (**`68.3 / 88.7 ms`**, `-4.1%` P95 vs `@13` Base) | `73.7` (`73.8`) | `cos=0.999973` (`iso_A 0.999999`), `diff=0.0` |
| **5** | **WALL-OSS-1.0-Nano · MXFP8 (1×128 V+P)** | Base (`8c23cb8`) | `3.67 + 4.99 + 5.50 = 14.16 ms` | `18.38 ms` / `21.03 ms` | `14.764 ms` | `2,104` (`551 / 1193 / 358 + 2`) | `17` (`78.7 / 119.1 ms`) | `94.8` (`95.7`) | — |
| | | **`ascend:dataflow`** | **`3.63 + 4.72 + 4.70 = 13.05 ms`** (`-7.8%`, A **`-14.5%`**) | **`17.57 ms` (`-4.4%`) / `17.40 ms` (`-17.2%`)** | **`13.916 ms`** (`-5.7%`) | **`1,258`** (`189 / 777 / 290 + 2`, **`-40.2%`**) | **`17` (`61.7 / 84.1 ms`, `-21.6%` P50, `-29.4%` P95!)** | **`98.4` (`+3.8%`)** | `cos=0.999954`, `diff=0.0` |
| **6** | **WALL-OSS-1.0-Nano · Static HiF8 (+Cube Attn)** | Base (`8c23cb8`) | `3.33 + 4.98 + 5.14 = 13.44 ms` | `18.03 ms` / `17.96 ms` | `14.601 ms` | `2,283` (`810 / 1354 / 117 + 2`) | `20` (`65.5 / 129.3 ms`; `@19`: `82.4 / 108.0 ms`) | `111.4` (`111.9`) | `quantize_attention=True` |
| | | **`ascend:dataflow`** | **`3.33 + 5.01 + 4.27 = 12.61 ms`** (`-6.2%`, A **`-16.9%`**) | **`17.12 ms` (`-5.0%`) / `16.96 ms` (`-5.5%`)** | **`13.571 ms`** (`-7.1%`) | **`1,345`** (`269 / 846 / 228 + 2`, **`-41.1%`**) | `19` (**`61.9 / 84.1 ms`**, **`-24.9%` P50, `-22.1%` P95** vs `@19`) | `110.1` (`110.3`) | `cos=0.999935` (`3L 0.999996`), `diff=0.0` |

### 7.2 Twelve-Cluster msprof Operator-Level Device-Time Ablation Waterfall

Table 6 attributes the exact steady-state `NPUGraph` device-time and kernel-launch savings across all `12` fused operator clusters audited directly from `msprof` `op_summary_*.csv` traces (`1` steady-state replay iteration).

| # | Model · Mode | Fused Operator Cluster | Baseline Kernels (`launches`, `sum µs`) | `ascend:dataflow` Kernels (`launches`, `sum µs`) | Launch $\Delta$ | Device Time $\Delta$ |
|---:|---|---|---|---:|---:|---:|
| **1** | **Nano · BF16 (RTC)** | Action MLP + O-Proj + Pinned AdaRMS (`24L × 10`) | `gateup` + `down` (`3,141.9`) + `adarms_dbl_pin` (`170`, `2,003.5`) + `gated_pin` (`150`, `1,213.2`) = **`860`, `6,358.6 µs`** | Pointer-selected `identity_mlp_chain` (`60`) + `gated_post_attn_mlp` (`60`) + `adarms_gated` (`70`) = **`190`, `~3,105 µs`** | **`-670` (`-77.9%`)** | **`-3,254 µs` (`-51.2%`)** |
| **2** | **0.5 · HiF8** | Action HiF8 Post-Attn + MLP + Norm (`36L × 5`) | `hf8_smallm` (`540`, `2,085.7`) + `swiglu_q` (`180`, `420.3`) + `rmsnorm_add` (`355`, `913.8`) + `quant` (`180`, `434.0`) = **`1,255`, `3,853.8 µs`** | `hf8_post_attn_mlp_norm` (`180`, `2,611.9`) = **`180`, `2,611.9 µs`** | **`-1,075` (`-85.7%`)** | **`-1,241.9 µs` (`-32.2%`)** |
| **3** | **0.5 · BF16** | Action BF16 Post-Attn + MLP + Norm (`36L × 5`) | `gateup_glu` (`180`, `1,338.0`) + `down` (`360`, `1,639.5`) + `rmsnorm_m16` (`360`, `1,093.5`) = **`900`, `4,071.0 µs`** | `dataflow_post_attn_mlp_norm` (`180`, `2,847.5`) = **`180`, `2,847.5 µs`** | **`-720` (`-80.0%`)** | **`-1,223.5 µs` (`-30.1%`)** |
| **4** | **Nano · HiF8** | Action HiF8 MLP + O-Proj + Quant + Norm (`24L × 10`) | `hf8_smallm` (`540`, `2,053.7`) + `swiglu_q` (`240`, `499.4`) + `dbl_adarms_q` (`170`, `543.7`) + `gated_q` (`70`, `210.1`) = **`1,020`, `3,306.9 µs`** | `hf8_identity_mlp_chain` (`60`, `1,467.6`) + `hf8_gated_post_attn_mlp` (`60`, `773.4`) = **`120`, `2,241.0 µs`** | **`-900` (`-88.2%`)** | **`-1,065.9 µs` (`-32.2%`)** |
| **5** | **Nano · BF16 (Flow)** | Action MLP + O-Proj + AdaRMS (`24L × 10`) | `gateup` (`240`, `1,776.2`) + `down` (`300`, `1,365.7`) + `adarms_dbl` (`170`, `452.6`) + `gated` (`150`, `349.5`) = **`860`, `3,944.0 µs`** | `identity_mlp_chain` (`60`, `1,943.8`) + `gated_post_attn_mlp` (`60`, `933.6`) + `adarms_gated` (`70`, `207.5`) = **`190`, `3,084.9 µs`** | **`-670` (`-77.9%`)** | **`-859.1 µs` (`-21.8%`)** |
| **6** | **0.5 · BF16** | ViT `L0C -> UB` Bias + SwiGLU (`32L`, $M = 2112$) | `Addmm` (`32`, `3,182.2`) + `main_kernel` SwiGLU (`32`, `1,015.7`) = **`64`, `4,197.9 µs`** | `dataflow_prefill_gemm_swiglu` (`HAS_BIAS=1`, `[32/64]`, `32`, `3,705.4`) = **`32`, `3,705.4 µs`** | **`-32` (`-50.0%`)** | **`-492.5 µs` (`-11.7%`, `-891 MiB / -1.74 GiB GM`)** |
| **7** | **0.5 · BF16/MXFP8** | Action 1-Wave QKV + Bias + RoPE + KV (`36L × 5`) | `MatMulV3` (`180`, `~760`) + `qkv_cache_bias_rope_m16` (`[88/0]`, `180`, `810.4`) = **`360`, `~1,570 µs`** | `dataflow_action_qkv_rope_kvcache` (`[20/40]`, `180`, `1,081.3`) = **`180`, `1,081.3 µs`** | **`-180` (`-50.0%`)** | **`-489.0 µs` (`-31.1%`)** |
| **8** | **Nano · BF16** | ViT `L0C -> UB` GEMM+GELU/Res + 64-AIV ResLN (`24L`) | `MatMulV3` + `GeluV2` (`189.1`) + `bias_res` (`274.3`) + `LayerNormV4` (`348.7`) + `Add` = **`~305`, `~3,820 µs`** | `vision_gemm_epilogue` (`104`, `2,874.7`) + `res_ln` (`47`, `441.1`) + `ln_cast` (`2`, `15.5`) = **`153`, `3,331.3 µs`** | **`-152` (`-49.8%`)** | **`-489.0 µs` (`-12.8%`)** |
| **9** | **Nano · BF16/MXFP8** | Action 1-Wave QKV + QK-Norm + RoPE + Gate + KV | `MatMulV3` (`60`, `~401`) + `qkv_2b_norm_gate_cache` (`[180/0]`, `60`, `491.0`) = **`120`, `892.0 µs`** | `dataflow_action_qkv_norm_rope_kvcache` (`[20/40]`, `60`, `489.6`) = **`60`, `489.6 µs`** | **`-60` (`-50.0%`)** | **`-402.4 µs` (`-45.1%`)** |
| **10** | **Nano · BF16** | Prefill `L0C -> UB` SwiGLU (`23L`, $P = 464$) | `MatMulV3` (`23`, `~1,720`) + `glu_split_c6144` (`23`, `404.2`) = **`46`, `~2,124 µs`** | `dataflow_prefill_gemm_swiglu` (`[32/64]`, `23`, `1,760.2`) = **`23`, `1,760.2 µs`** | **`-23` (`-50.0%`)** | **`-364.0 µs` (`-17.1%`, `-250 MiB / -500 MiB GM`)** |
| **11** | **Nano · BF16/MXFP8** | Prefill 64-AIV GDN Pre-State (`18L`, $P = 464$) | `dconv4` (`222.9`) + `silu_qkv_norm` (`178.6`) + `beta_decay` (`98.1`) = **`54`, `499.6 µs`** | `dataflow_prefill_gdn_prestate` (`[0/64]`, `18`, `408.6`) = **`18`, `408.6 µs`** | **`-36` (`-66.7%`)** | **`-91.0 µs` (`-18.2%`)** |
| **12** | **Nano · All Modes** | 64-AIV FP32 Flow-Velocity Euler Head (`10` steps) | `fp32head_cube` (`[2/4]`, `10`, `89.8`) + `prep` (`[16/0]`, `10`, `38.0`) = **`20`, `127.8 µs`** | `dataflow_action_euler_head` (`[0/64]`, `10`, `40.2`) = **`10`, `40.2 µs`** | **`-10` (`-50.0%`)** | **`-87.6 µs` (`-68.5%`, `3.18×`)** |

### 7.3 Progressive Mechanism Isolation: Eager vs NPUGraph, Flow vs RTC, and Wave Spill

Table 7 isolates how each individual mechanism contributes across eager execution, `NPUGraph` replay, real-time chunking (`RTC`) vs `Flow`, and single-wave vs two-wave attention sizing.

| Ablation Axis | Step / Variant | Kernels / Req | Vision P50 | Prefill P50 | Action P50 (`Flow` / `RTC`) | Stage Sum (`Flow` / `RTC`) | Primary Mechanism Isolated |
|---|---|---:|---:|---:|---:|---:|---|
| **Eager Host+Device** (`Nano BF16`) | Baseline (`cudagraphs=False`) | `2,200` | `39.02 ms` | `22.89 ms` | `69.98` / `72.58 ms` | `131.90` / `134.50 ms` | Python/ACL host dispatch + stream sync wall |
| **Eager Host+Device** (`Nano BF16`) | **Gate-1 SuperKernels** | `1,417` | `29.96 ms` | `19.59 ms` | **`32.56` / `33.08 ms` (`-53.5%` / `-54.4%`)** | **`82.11` / `82.63 ms` (`-37.7%` / `-38.6%`)** | `-783` launches eliminate `~49.8 ms` eager launch overhead |
| **`NPUGraph` Progressive** (`Nano BF16`) | Baseline (`stage_df0`) | `2,200` | `4.52 ms` | `6.79 ms` | `5.55` / `7.99 ms` | `16.85` / `19.30 ms` | `+2.44 ms` RTC `adarms_*_pinned` penalty (`16/64` AIVs) |
| **`NPUGraph` Progressive** (`Nano BF16`) | **Gate-1** (`+identity_mlp_chain`, `+V/P L0C->UB`, `+64-AIV`) | `1,417` | `4.09 ms` | `6.35 ms` | **`4.80` / `4.82 ms` (`-13.5%` / `-39.7%`)** | **`15.23` / `15.26 ms` (`-9.6%` / `-20.9%`)** | Eliminates `100%` of RTC penalty (`0.03 ms` gap) + `-0.75 ms` pure device time |
| **`NPUGraph` Progressive** (`Nano BF16`) | **Final** (`+gated_post_attn_mlp`, `+vision_res_ln`) | **`1,172`** | `4.29 ms` | `6.44 ms` | **`4.70` / `4.72 ms` (`-15.3%` Flow)** | **`15.44` / `15.26 ms`** (`msprof 16.185 ms`) | `-245` more launches; Action drops another `-0.10 ms` |
| **Wave Quantization** (`0.5 HiF8`, $L = 784$) | **2-Wave Spill** (`KEY_TILE=64, Q_PER_BLK=4`, `blk = 52/104`) | `1,784` | `7.66 ms` | `8.68 ms` | `7.11 ms` (`attn = 3,302.0 µs`) | `23.45 ms` (`msprof 24.144 ms`) | `52 > 32` AICs forces `32 + 20` 2-wave tail spill |
| **Wave Quantization** (`0.5 HiF8`, $L = 784$) | **1-Wave Fit** (`KEY_TILE=128, Q_PER_BLK=4`, `blk = 28/56`) | `1,784` | `7.72 ms` | `8.74 ms` | **`5.78 ms` (`attn = 1,897.3 µs`)** | **`22.24 ms` (`msprof 22.729 ms`)** | **`-1.415 ms` device time** recovered via single-wave fit! |

### 7.4 Kernel PMU Pipe-Utilization and AIV I-Cache Signatures

Table 8 lists per-invocation hardware PMU pipe-utilization ratios and AIV I-Cache miss rates across our representative Cube, Vector, and coupled `MIX_AIC` SuperKernels (`msprof` `op_summary_*.csv`).

| Kernel (`msprof` symbol) | Mode & Grid | Avg `µs` / Call | `aic_mac` | `aic_mte2` | `aic_fixpipe` | `aiv_vec` | `aiv_mte2` | `aiv_mte3` | `aiv_icache_miss` | Hardware Bottleneck & Architectural Proof |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `QuantBatchMatmulV3` (`0.5 HiF8` ViT/Prefill) | `AIC 30..32/0` | `36.81` | **`85%`** | `75%` | `59%` | — | — | — | — | Near-peak FP8 Cube compute saturation; high `fixpipe` (`59%`). |
| `dataflow_prefill_gemm_swiglu` (`0.5` / `Nano`) | `MIX 32/64` | `115.8 / 76.5` | **`86% / 85%`** | **`96% / 95%`** | **`5% / 3%`** | `26% / 13%` | `4% / 0%` | `4% / 2%` | `2.2% / 5.2%` | `L0C -> UB` collapses FixPipe ratio (`3%–5%` vs `45%–59%`) at `86%` MAC! |
| `dataflow_vision_gemm_epilogue` (`Nano BF16`) | `MIX 32/64` | `27.64` | **`61%`** | **`86%`** | **`3%`** | `30%` | **`0%`** | `4%` | `4.0%` | `aiv_mte2 = 0%` proves `100%` on-chip `L0C -> UB` epilogue delivery. |
| `dataflow_prefill_gdn_prestate` (`Nano`) | `AIV 0/64` | `22.70` | — | — | — | **`82%`** | `10%` | `6%` | `7.6%` | Pure 64-AIV SIMD compute-bound (`82%` vector pipe utilization). |
| `dataflow_identity_mlp_chain` (`Nano BF16`, 3L) | `MIX 32/64` | `32.40` (`10.80/L`) | `11%` | **`70%`** | `3%` | `4%` | `3%` | `4%` | `18.1%` | $M = 16$ HBM weight-bandwidth bound (`aic_mte2 = 70%`); SIMT I-Cache hidden. |
| `hf8_identity_mlp_chain` (`Nano HiF8`, 3L) | `MIX 32/64` | `24.46` (**`8.15/L`**) | `8%` | **`57%`** | `3%` | `4%` | `5%` | `4%` | **`4.7%`** | 1-byte HiF8 weights cut time **`-24.5%`** + pure SIMD cuts I-Cache miss to `4.7%`. |
| `hf8_gated_post_attn_mlp` (`Nano HiF8`, 1L) | `MIX 32/64` | `12.89` | `8%` | **`49%`** | `4%` | `3%` | `4%` | `3%` | **`3.3%`** | **`-17.2%`** faster than BF16 (`15.56 µs`), `3.3%` vs `38.1%` I-Cache miss. |
| `hf8_post_attn_mlp_norm` (`0.5 HiF8`, 1L) | `MIX 32/64` | `14.51` | `7%` | **`50%`** | `3%` | `2%` | `8%` | `4%` | **`0.1%`** | Fuses 6 ops into `14.51 µs` (`0.1%` I-Cache miss!) vs `21.41 µs` unfused Base. |
| `action_qkv_norm_rope_kvcache` (`Nano BF16`) | `MIX 20/40` | `8.16` | `23%` | **`79%`** | `1%` | `7%` | `2%` | `3%` | `11.6%` | Exact 1-wave `20/40` Mix saturates HBM MTE2 (`79%`) with `1%` FixPipe. |

### 7.5 Measurement Protocol, Runtime Invariants, and Scope Boundaries

- **Hardware & profiler accounting**: all measurements come from 20 raw CANN 9.3.0 `msprof` `op_summary_*.csv` / `task_time_*.csv` / `msprof_*.json` captures and 76 single-tenant `benchmarks/performance.py`, `benchmarks/request_latency.py`, parity, and graph-determinism JSON artifacts on `Ascend950DT_9582` (PyTorch 2.10.0, `torch_npu` 2.10.0.post4, DVPP `"image_preprocess_device":"gpu"`). On `WALL-OSS-1.0-Nano`, `msprof` `op_summary` includes `+2` runtime graph-boundary system tasks alongside compute kernels (`1,170 + 2 = 1,172`, `1,256 + 2 = 1,258`, `1,343 + 2 = 1,345`).
- **Verified runtime invariants across all 6 rows**:
  - `captures_after_warmup = 0`
  - `slow_fallbacks = []` under `XINFER_OPS_STRICT=1`
  - Steady-state `TransData = 0` (all `FRACTAL_NZ` casts execute once at model load)
  - Steady-state `hf8_scale_to_qparam* = 0`
  - `graph_repeat_max_abs_diff = 0.0` and `graph_vs_eager_max_abs_diff = 0.0` (bitwise equal)
- **Scope boundaries**: in Table 5 Row 3 (`WALL-OSS-0.5 · Static HiF8`), E2E cosine (`0.998087` on `flow.msgpack`, `0.99644` on `rtc.msgpack`) compares `ascend:dataflow`'s single-rounding FP32 `L0C -> UB` `hf8_post_attn_mlp_norm` SuperKernel against the `ascend:torch_npu` composite reference path (`0.99983` 40-trajectory LIBERO open-loop cosine vs BF16 in [Ascend 950DT HiF8 Technical Report](ascend950dt_hif8_report.md#62-40-trajectory-libero-open-loop-action-accuracy)). Sub-mechanism ablations in Tables 3 and 7 compare production AOT builds (`Base -> Gate-1 -> Final`, `1-wave` vs `2-wave`, `Eager` vs `NPUGraph`, `Flow` vs `RTC`) without requiring custom single-pragma-disabled `.asc` debug binaries. See [Ascend 950DT Setup](ascend950dt.md), [Kernels](kernels.md#ascend), [HiF8 Guide](hif8.md), and [Profiling](profiling.md) for build and deployment instructions.
