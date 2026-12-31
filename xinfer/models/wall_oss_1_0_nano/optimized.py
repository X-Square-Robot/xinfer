"""WALL-OSS-1.0-Nano on the CUDA / Ascend backend kernels (``numerics="optimized"``, the default).

The ViT and the prompt stream are the shared ``xinfer/models/wallx/optimized.py``. The action stage runs the steps
of the reference composition (``numerics="reference"``, the wall-x model under autocast) on operators of
``xinfer/ops/reference/`` (each a kernel call) chosen for its 16 rows and width 1024, where the GEMMs with
fused norms and residuals have no fast kernel: the adaptive norms are separate calls that also add the gated residual
(the two norms of a linear layer, around its identity mixer, in one call), and the GEMMs are plain (the output
projections and the MLP down projection read ``[K, N]`` weights, which select the small-M kernel).
Differences to the reference:

- conditioning: the flow condition and every adaptive norm's modulation are computed in FP32 once at load, for the
  fixed flow times (``t_k`` of the generated rows, 1 of the pinned RTC rows), and the norms take them in FP32. The
  reference projects the modulations in BF16;
- each step embeds ``[z | dof mask]`` in FP32 in one call; the full layers' ``[q | k | v | gate]`` GEMM, q/k norms,
  RoPE and K/V append are one call, attention reads the prompt K/V and the action keys from the head-major cache,
  and the post-attention residual norm + MLP run as ``gated_post_attn_mlp`` (or ``hifloat8_gated_post_attn_mlp``);
  contiguous identity-mixer runs execute via ``identity_mlp_chain`` (or ``hifloat8_identity_mlp_chain``);
- the readout uses the FP32 weight on the normed rows (FP32 accumulation) and the velocity stays FP32; the
  readout, the velocity of the uncommanded dimensions, the Euler step and the pinned rows are one call. The
  reference reads out with a BF16 GEMM and rounds the velocity to BF16.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from xinfer.loader import Source
from xinfer.models.layers.quantization.stage import StageQuant
from xinfer.models.wallx.optimized import (PREFILL_STAGE_OPS, VISION_STAGE_OPS, ParamGroup, column_ranges,
                                           q_k_v_gate, vision_prompt_weight_mapping)
from xinfer.ops import active_ops

DTYPE = torch.bfloat16

OPTIMIZED_STAGE_OPS = {
    "vision": VISION_STAGE_OPS,
    "prefill": PREFILL_STAGE_OPS,
    "action": (
        "action_step_preamble", "flow_input_embed", "modulated_rms_norm", "gated_residual_modulated_rms_norm",
        "identity_layer_norms_", "identity_mlp_chain", "qkv_norm_rope_kvcache", "gated_kvcache_attention",
        "gated_post_attn_mlp", "gemm_epilogue", "gemm_glu_epilogue", "flow_velocity_euler",
    ),
}
ACTION_STAGE_OPS_HIF8 = (
    "action_step_preamble", "hifloat8_quantize", "hifloat8_gemm_epilogue", "hifloat8_gemm_glu_quantize",
    "hifloat8_qkv_norm_rope_kvcache", "hifloat8_quant_prompt_kv",
    "hifloat8_qkv_norm_rope_kvcache_hf8", "hifloat8_cube_action_splitkv",
    "gated_kvcache_attention", "modulated_rms_norm",
    "gated_residual_modulated_rms_norm", "identity_layer_norms_", "hifloat8_modulated_rms_norm_quantize",
    "hifloat8_gated_residual_modulated_rms_norm_quantize", "hifloat8_identity_layer_norms_quantize",
    "hifloat8_identity_mlp_chain", "hifloat8_gated_post_attn_mlp",
    "flow_input_embed", "flow_velocity_euler",
)


def _selected_backend(ops, name: str) -> str | None:
    """Selected backend of operator ``name`` on ``ops``, or None when ``name`` is not in the table."""
    try:
        return ops.selection(name).backend
    except KeyError:
        return None


class OptimizedAction(nn.Module):
    """The action stream over the ``H`` action rows and the model's FP32 flow head.

    GEMM weights are ``[N, K]``; the output and down projections are stored ``[K, N]`` (``o_t``, ``down_t``).
    ``prepare`` builds the modulation tables after the weights are loaded and releases the FP32 projections.
    """

    def __init__(self, config, flow_head, quant: str | None = None, *, hf8_opts: dict | None = None):
        super().__init__()
        self.ops = active_ops()
        self._quant = StageQuant(ops=self.ops, quant=quant, hf8_opts=hf8_opts, zero_centered_norm=False)
        if self._quant.quant not in (None, "hif8"):
            raise ValueError(f"OptimizedAction: quant must be None or 'hif8', got {self._quant.quant!r}")
        self.quant = self._quant.quant
        self.quantize_attention = self._quant.quantize_attention
        self.allow_cpu = self._quant.allow_cpu
        if self.quant == "hif8":
            stage_ops = ACTION_STAGE_OPS_HIF8
            if self.quantize_attention:
                stage_ops = tuple(
                    "hifloat8_gated_kvcache_attention" if op == "gated_kvcache_attention" else op
                    for op in stage_ops
                )
            self.stage_ops = stage_ops
        else:
            self.stage_ops = OPTIMIZED_STAGE_OPS["action"]
        self.config = config
        m = config.model
        a, i, cond = m.action_hidden_size, m.action_intermediate_size, m.adarms_cond_dim
        heads, kv, d = m.num_attention_heads, m.num_key_value_heads, m.head_dim
        self.layers = nn.ModuleList()
        for kind in m.layer_types:
            if self.quant == "hif8":
                shapes = dict(gate_up=(2 * i, a), down=(a, i))
                if kind == "full_attention":  # qkv rows [q | k | v | gate]
                    shapes.update(qkv=((2 * heads + 2 * kv) * d, a), q_norm=(d,), k_norm=(d,), o=(a, heads * d))
            else:
                shapes = dict(gate_up=(2 * i, a), down_t=(i, a))
                if kind == "full_attention":  # qkv rows [q | k | v | gate]
                    shapes.update(qkv=((2 * heads + 2 * kv) * d, a), q_norm=(d,), k_norm=(d,), o_t=(heads * d, a))
            self.layers.append(ParamGroup(**shapes))
        # The adaptive norms' projections in call order (layer i input, then post; the final norm), FP32.
        self.projections = nn.ModuleList(ParamGroup(weight=(3 * a, cond), bias=(3 * a,))
                                         for _ in range(2 * len(m.layer_types) + 1))
        self.flow_head = flow_head
        self.host_steps: list[float] = []
        self._inv_freq: torch.Tensor | None = None
        full_set = set(m.full_attention_layers)
        segments: list[tuple] = []
        idx = 0
        while idx < len(m.layer_types):
            if idx in full_set:
                segments.append(("full", idx))
                idx += 1
            else:
                end = idx + 1
                while end < len(m.layer_types) and end not in full_set:
                    end += 1
                segments.append(("identity", idx, end))
                idx = end
        self._segments = tuple(segments)

    def _scale_kw(self, group: nn.Module, name: str) -> dict:
        return self._quant.scale_kw(group, name)

    def hif8_targets(self, prefix: str = "action") -> set[str]:
        if self.quant != "hif8":
            return set()
        targets: set[str] = set()
        for i, kind in enumerate(self.config.model.layer_types):
            names = ("qkv", "o", "gate_up", "down") if kind == "full_attention" else ("gate_up", "down")
            targets.update(f"{prefix}.layers.{i}.{w}" for w in names)
        return targets

    def quantize_weights(self) -> None:
        """After loading, quantize action weights to per-tensor HiF8."""
        if self.quant != "hif8":
            return
        for kind, layer in zip(self.config.model.layer_types, self.layers):
            names = ("qkv", "o", "gate_up", "down") if kind == "full_attention" else ("gate_up", "down")
            layer.quantize(self.quant, self.ops, *names, allow_cpu=self.allow_cpu)

    def times(self, device) -> torch.Tensor:
        """FP32 flow times ``linspace(0, 1, steps + 1)``, shifted, times ``s`` (as ``WallOSS10Nano.denoise``)."""
        m = self.config.model
        times = torch.linspace(0.0, 1.0, self.config.num_steps + 1, device=device, dtype=torch.float32)
        if m.time_shift != 1.0:
            times = (m.time_shift * times) / (1 + (m.time_shift - 1) * times)
        return times * m.flow_time_scale

    @torch.no_grad()
    def prepare(self) -> None:
        """After loading, on the weights' device: build FP32 modulation tables and release projection weights."""
        head = self.flow_head
        times = self.times(head.w1.weight.device)
        conditions = head.condition(torch.cat((times[:-1], times.new_ones(1))))  # [steps + 1, cond] FP32
        mods = torch.stack([F.linear(conditions, p.weight, p.bias) for p in self.projections], dim=1)
        mods = mods.unsqueeze(2).contiguous()
        self.modulations = tuple(step.unbind(0) for step in mods.unbind(0))
        self.host_steps = (times[1:] - times[:-1]).tolist()
        self.embed_weight = head.w1.weight.float()[None].contiguous()
        del self.projections
        m = self.config.model
        exponents = (
            torch.arange(0, m.rotary_dim, 2, dtype=torch.int64, device=head.w1.weight.device).to(torch.float32)
            / m.rotary_dim
        )
        self._inv_freq = (1.0 / (m.rope_theta ** exponents)).contiguous()

    def forward(self, x, prompt_kv, out, *, cos=None, sin=None):
        """Euler flow over the action rows; writes ``out`` ``[1, H, D]`` FP32."""
        c, ops, m = self.config, self.ops, self.config.model
        heads, kv_heads, d, eps = m.num_attention_heads, m.num_key_value_heads, m.head_dim, m.rms_norm_eps
        noise, dof = x["noise"].to(torch.float32), x["dof_mask"].to(torch.float32)
        rows, p = noise.shape[1], prompt_kv.shape[-2]
        dof_mask_all = bool(x["dof_mask_all"])
        has_rtc = "rtc_actions" in x
        padding_action = None if dof_mask_all else x["padding_action"].to(torch.float32)
        inference_delay = x["inference_delay"] if has_rtc else None
        prefix = x["rtc_actions"].to(torch.float32) if has_rtc else None

        if cos is None or sin is None:
            inv_freq = self._inv_freq
            if inv_freq is None or inv_freq.device != noise.device:
                exponents = (
                    torch.arange(0, m.rotary_dim, 2, dtype=torch.int64, device=noise.device).to(torch.float32)
                    / m.rotary_dim
                )
                inv_freq = (1.0 / (m.rope_theta ** exponents)).contiguous()
                self._inv_freq = inv_freq
            cos_step, sin_step, pr_out, start, z_out, pad_out = ops.action_step_preamble(
                x["action_positions"],
                inv_freq,
                m.mrope_section,
                p,
                inference_delay=inference_delay,
                noise=noise,
                prefix=prefix,
                padding_action=padding_action,
            )
            pinned = pr_out if has_rtc else None
            z = z_out if has_rtc else noise
            dof_mask = None if dof_mask_all else dof
            padding = None if dof_mask_all else pad_out
        else:
            cos_step, sin_step = cos, sin
            dof_mask = None if dof_mask_all else dof
            padding = None if dof_mask_all else (padding_action - noise)
            z = noise
            pinned = None
            if has_rtc:
                pinned = inference_delay.reshape(1).to(torch.int32)
                z = torch.where((torch.arange(rows, device=noise.device) < pinned)[None, :, None], prefix, noise)
            start = torch.full((1,), p, dtype=torch.int32, device=noise.device)

        full = m.full_attention_layers
        use_hf8_kvcache = (
            self.quant == "hif8"
            and self.quantize_attention
            and heads == 8 and kv_heads == 2 and d == 256 and m.rotary_dim == 64
            and 0 < rows and p + rows <= 4096
            and _selected_backend(ops, "hifloat8_gated_kvcache_attention") == "ascend"
            and all(
                _selected_backend(ops, name) == "ascend"
                for name in ("hifloat8_quant_prompt_kv", "hifloat8_qkv_norm_rope_kvcache_hf8",
                             "hifloat8_cube_action_splitkv")
            )
        )
        cache_hf8 = kv_scales_list = None
        cache = None
        if use_hf8_kvcache:
            qkv_res = ops.hifloat8_quant_prompt_kv(prompt_kv, rows)
            if qkv_res is None:
                use_hf8_kvcache = False
            else:
                cache_hf8, kv_scales_all, scales_5_all = qkv_res
                kv_scales_list = [
                    (kv_scales_all[slot, 0:1], kv_scales_all[slot, 1:2], kv_scales_all[slot], scales_5_all[slot])
                    for slot in range(len(full))
                ]
        if not use_hf8_kvcache:
            cache = torch.empty((*prompt_kv.shape[:-2], p + rows, prompt_kv.shape[-1]), dtype=prompt_kv.dtype,
                                device=prompt_kv.device)
            cache[..., :p, :].copy_(prompt_kv)

        flash_mask = column_ranges(x["action_mask"])
        pinned_mods = self.modulations[c.num_steps]

        def mod(step_mods, j, name="modulation"):
            if pinned is None:
                return {name: step_mods[j]}
            return {name: step_mods[j], f"pinned_{name}": pinned_mods[j], "pinned_rows": pinned}

        gated_residual_modulated_rms_norm = ops.gated_residual_modulated_rms_norm
        for step in range(c.num_steps):
            mods = self.modulations[step]
            h = ops.flow_input_embed(z, self.embed_weight, extra=dof)
            branch = gate = None
            for seg in self._segments:
                if seg[0] == "full":
                    i = seg[1]
                    layer = self.layers[i]
                    slot = full.index(i)
                    if self.quant == "hif8":
                        qkv_w = layer.quantized("qkv")
                        qkv_kw = self._scale_kw(layer, "qkv")
                        if branch is None:
                            nq, gate_in = ops.hifloat8_modulated_rms_norm_quantize(
                                h, eps=eps, **mod(mods, 2 * i), **qkv_kw
                            )
                        else:
                            nq, gate_in, h = ops.hifloat8_gated_residual_modulated_rms_norm_quantize(
                                h, branch, gate, eps=eps, **mod(mods, 2 * i), **qkv_kw
                            )
                        o_w = layer.quantized("o")
                        o_kw = self._scale_kw(layer, "o")
                        if use_hf8_kvcache:
                            k_s, v_s, kv_s_vec, s5 = kv_scales_list[slot]
                            keys_hf8, vals_hf8 = cache_hf8[slot, 0], cache_hf8[slot, 1]
                            q_bnsd_hf8, q_row_scales, gate_out = ops.hifloat8_qkv_norm_rope_kvcache_hf8(
                                nq, qkv_w, layer.q_norm, layer.k_norm, cos_step, sin_step,
                                keys_hf8[0], vals_hf8[0], kv_s_vec, p, heads, kv_heads, d, m.rotary_dim, eps,
                            )
                            oq = ops.hifloat8_cube_action_splitkv(
                                q_bnsd_hf8, q_row_scales, keys_hf8, vals_hf8, k_s, v_s, gate_out,
                                seq_len=p + rows, flash_mask=flash_mask, scale=d ** -0.5, scales_5=s5,
                                emit_hf8=True, out_scale=o_kw["scale"],
                            )
                        else:
                            keys, vals = cache[slot, 0], cache[slot, 1]  # [1, KV, P + H, D]
                            q_bnsd, gate_out = ops.hifloat8_qkv_norm_rope_kvcache(
                                nq, qkv_w, layer.q_norm, layer.k_norm, cos_step, sin_step,
                                keys[0], vals[0], p, heads, kv_heads, d, m.rotary_dim, eps,
                            )
                            attn_op = (
                                ops.hifloat8_gated_kvcache_attention if self.quantize_attention
                                else ops.gated_kvcache_attention
                            )
                            o = attn_op(
                                q_bnsd.transpose(0, 1)[None], keys.transpose(1, 2), vals.transpose(1, 2),
                                start, p, gate_out[None], flash_mask=flash_mask, scale=d ** -0.5,
                            )
                            oq = ops.hifloat8_quantize(o[0], **o_kw)
                        h, branch, gate = ops.hifloat8_gated_post_attn_mlp(
                            oq, h, gate_in, o_w, mods[2 * i + 1],
                            layer.quantized("gate_up"), layer.quantized("down"), eps,
                            gate_up_act_scale=self._scale_kw(layer, "gate_up")["scale"],
                            down_act_scale=self._scale_kw(layer, "down")["scale"],
                            o_act_scale=None,
                            pinned_post_mod=pinned_mods[2 * i + 1] if pinned is not None else None,
                            pinned_rows=pinned,
                        )
                    else:
                        keys, vals = cache[slot, 0], cache[slot, 1]  # [1, KV, P + H, D]
                        if branch is None:
                            normed, gate_in = ops.modulated_rms_norm(h, eps=eps, **mod(mods, 2 * i))
                        else:
                            normed, gate_in, h = gated_residual_modulated_rms_norm(
                                h, branch, gate, eps=eps, **mod(mods, 2 * i)
                            )
                        packed = ops.qkv_norm_rope_kvcache(
                            normed[0], layer.qkv, layer.q_norm, layer.k_norm, cos_step, sin_step,
                            keys[0], vals[0], p, heads, kv_heads, d, eps,
                        )
                        if isinstance(packed, tuple):
                            q_attn, gate_rows = packed
                            o = ops.gated_kvcache_attention(
                                q_attn.transpose(1, 2), keys.transpose(1, 2), vals.transpose(1, 2),
                                start, p, gate_rows, flash_mask=flash_mask, scale=d ** -0.5,
                            )
                        else:
                            o = ops.gated_kvcache_attention(
                                packed[:, :heads * d].view(1, rows, heads, d),
                                keys.transpose(1, 2), vals.transpose(1, 2),
                                start, p, packed[None, :, heads * d:], flash_mask=flash_mask, scale=d ** -0.5,
                            )
                        h, branch, gate = ops.gated_post_attn_mlp(
                            o[0], h, gate_in, layer.o_t, mods[2 * i + 1],
                            layer.gate_up, layer.down_t, eps,
                            pinned_post_mod=pinned_mods[2 * i + 1] if pinned is not None else None,
                            pinned_rows=pinned,
                            o_transposed=True, down_transposed=True,
                        )
                else:
                    _, start_idx, end_idx = seg
                    seg_layers = [self.layers[k] for k in range(start_idx, end_idx)]
                    seg_mods = mods[2 * start_idx : 2 * end_idx]
                    seg_pmods = pinned_mods[2 * start_idx : 2 * end_idx] if pinned is not None else None
                    if self.quant == "hif8":
                        h, branch, gate = ops.hifloat8_identity_mlp_chain(
                            h, branch, gate,
                            tuple(lyr.quantized("gate_up") for lyr in seg_layers),
                            tuple(lyr.quantized("down") for lyr in seg_layers),
                            tuple(self._scale_kw(lyr, "gate_up")["scale"] for lyr in seg_layers),
                            tuple(self._scale_kw(lyr, "down")["scale"] for lyr in seg_layers),
                            seg_mods, eps,
                            pinned_modulations=seg_pmods, pinned_rows=pinned,
                        )
                    else:
                        h, branch, gate = ops.identity_mlp_chain(
                            h, branch, gate,
                            tuple(lyr.gate_up for lyr in seg_layers),
                            tuple(lyr.down_t for lyr in seg_layers),
                            seg_mods, eps,
                            pinned_modulations=seg_pmods, pinned_rows=pinned,
                            down_transposed=True,
                        )
            normed, _, h = gated_residual_modulated_rms_norm(h, branch, gate, eps=eps, **mod(mods, -1))
            z = ops.flow_velocity_euler(z, normed, self.flow_head.action_proj_back.weight, self.host_steps[step],
                                        dof_mask, padding, pinned, prefix)
        out.copy_(z)


def optimized_weight_mapping(model) -> dict[str, Source]:
    """Checkpoint key → tensor of the optimized composition, in its dtypes and orientations."""
    from xinfer.models.wall_oss_1_0_nano.model import flow_head_mapping

    bf16, fp32 = torch.bfloat16, torch.float32
    m = model.config.model
    lm = "model.language_model"
    one = lambda key: Source.one(key, bf16)  # noqa: E731
    t = lambda key: Source((key,), bf16, combine=lambda w: w[0].t().contiguous())  # noqa: E731
    mapping = flow_head_mapping()
    mapping["flow_head.action_proj_back.weight"] = Source.one("model.action_processor.action_proj_back.weight", fp32)
    mapping.update(
        vision_prompt_weight_mapping(
            m.vision.depth, m.layer_types, len(model.prefill_stack.layers),
            split_gdn_qkv_z=(model.prefill_stack.quant == "hif8"),
        )
    )
    action_hf8 = model.action.quant == "hif8"
    norms = []
    for i, kind in enumerate(m.layer_types):
        source, action = f"{lm}.layers.{i}", f"action.layers.{i}"
        attn = f"{source}.self_attn"
        norms += [f"{source}.input_layernorm_action", f"{source}.post_attention_layernorm_action"]
        mapping[f"{action}.gate_up"] = one(f"{source}.mlp_action_expert.gate_up_proj.weight")
        if action_hf8:
            mapping[f"{action}.down"] = one(f"{source}.mlp_action_expert.down_proj.weight")
        else:
            mapping[f"{action}.down_t"] = t(f"{source}.mlp_action_expert.down_proj.weight")
        if kind == "full_attention":  # [q·gate per head | k | v] → [q | k | v | gate]
            mapping[f"{action}.qkv"] = Source(
                (f"{attn}.q_proj_action.weight", f"{attn}.k_proj_action.weight", f"{attn}.v_proj_action.weight"), bf16,
                combine=lambda w, h=m.num_attention_heads: q_k_v_gate(*w, h))
            if action_hf8:
                mapping[f"{action}.o"] = one(f"{attn}.o_proj_action.weight")
            else:
                mapping[f"{action}.o_t"] = t(f"{attn}.o_proj_action.weight")
            mapping[f"{action}.q_norm"] = one(f"{attn}.q_norm_action.weight")
            mapping[f"{action}.k_norm"] = one(f"{attn}.k_norm_action.weight")
    for j, norm in enumerate(norms + [f"{lm}.norm_action"]):
        for part in ("weight", "bias"):
            mapping[f"action.projections.{j}.{part}"] = Source.one(f"{norm}.dense.{part}", fp32)
    return mapping
