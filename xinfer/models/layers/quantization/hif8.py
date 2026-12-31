"""Calibrated Per-Tensor Static HiF8 quantization for Linear layers (Ascend 950DT exclusive)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from xinfer.models.layers.quantization.base import (
    METHODS,
    QuantConfig,
    QuantMethod,
    merge_method_options,
    quant_config,
)
from xinfer.ops import active_ops
from xinfer.ops.layout.mxfp8 import gate_up_interleave, rope_pair_permutation

HIF8_ALIASES = frozenset({"hif8", "hifloat8"})
ALLOWED_HIF8_OPTIONS = frozenset({"quantize_attention", "act_scales", "allow_cpu"})


def normalize_loaded_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Canonicalize legacy ``"hifloat8"`` method/group names in a loaded ``quantization_config.json`` dict."""
    out = dict(cfg)
    method = out.get("quant_method")
    if isinstance(method, str) and method in HIF8_ALIASES:
        out["quant_method"] = "hif8"
    raw_groups = out.get("groups")
    if isinstance(raw_groups, Mapping):
        out["groups"] = {
            str(k): ("hif8" if isinstance(v, str) and v in HIF8_ALIASES else v)
            for k, v in raw_groups.items()
        }
    return out


def normalize_hif8_config(quant: QuantConfig) -> QuantConfig:
    """Canonicalize legacy ``"hifloat8"`` method/option keys in ``QuantConfig`` to ``"hif8"``.

    Alias and canonical option mappings merge through ``merge_method_options``: ``"hifloat8"``
    supplies defaults and ``"hif8"`` overrides per option key, independent of insertion order.
    """
    default = "hif8" if quant.default in HIF8_ALIASES else quant.default
    groups = {k: ("hif8" if v in HIF8_ALIASES else v) for k, v in quant.groups.items()}
    options: dict[str, Mapping[str, Any]] = {k: v for k, v in quant.options.items() if k not in HIF8_ALIASES}
    if any(k in HIF8_ALIASES for k in quant.options):
        options["hif8"] = merge_method_options(quant.options, HiF8.name, HiF8.aliases)
    return QuantConfig(groups=groups, default=default, options=options)


normalize_quant_config = normalize_hif8_config


def resolve_prequantized_config(
    path,
    prequant_cfg: Mapping[str, Any],
    quantization,
    presets: Mapping[str, QuantConfig],
    default_groups: tuple[str, ...],
) -> QuantConfig:
    """Resolve user ``quantization`` against a calibrated static HiF8 ``quantization_config.json`` (schema v1)."""
    method = prequant_cfg.get("quant_method")
    if not isinstance(method, str) or method not in HIF8_ALIASES:
        raise ValueError(f"unsupported checkpoint quantization_config {prequant_cfg!r}")
    schema = prequant_cfg.get("schema_version", 1)
    if schema != 1:
        raise ValueError(f"unsupported quantization_config schema_version {schema!r}")

    raw_groups = prequant_cfg.get("groups", default_groups)
    if isinstance(raw_groups, Mapping):
        exported_groups = {
            str(k): ("hif8" if str(v) in HIF8_ALIASES else str(v))
            for k, v in raw_groups.items()
        }
    else:
        exported_groups = {str(g): "hif8" for g in raw_groups}

    exported_opts: dict[str, Any] = {}
    if "quantize_attention" in prequant_cfg:
        exported_opts["quantize_attention"] = bool(prequant_cfg["quantize_attention"])

    if quantization is None or (isinstance(quantization, str) and quantization in HIF8_ALIASES):
        return QuantConfig(groups=exported_groups, options={"hif8": exported_opts})
    if isinstance(quantization, str):
        raise ValueError(f"checkpoint {path} is pre-quantized HiF8; incompatible with {quantization!r}")

    user_quant = normalize_hif8_config(quant_config(quantization, presets))
    if user_quant.default != "bf16":
        raise ValueError(
            f"checkpoint {path} is pre-quantized HiF8; incompatible with quantization default={user_quant.default!r}"
        )
    user_groups = dict(user_quant.groups or {})
    for ug, um in user_groups.items():
        if um not in ("bf16", "hif8"):
            raise ValueError(
                f"checkpoint {path} is pre-quantized HiF8; incompatible group method {um!r} for group {ug!r}"
            )
        for eg, em in exported_groups.items():
            related = ug == eg or ug.startswith(eg + ".") or eg.startswith(ug + ".")
            if em == "hif8" and um != "hif8" and related:
                raise ValueError(
                    f"checkpoint {path} has pre-quantized HiF8 group {eg!r}; incompatible with {um!r} "
                    f"(user group {ug!r}; pre-quantized HiF8 weights have no BF16 fallback)"
                )

    user_hf8 = dict(user_quant.options.get("hif8") or {})
    if not set(user_hf8).issubset(ALLOWED_HIF8_OPTIONS):
        raise ValueError(f"unsupported hif8 quantization options {user_hf8!r}")

    merged_groups = {**exported_groups, **user_groups}
    merged_opts = {**user_quant.options, "hif8": {**exported_opts, **user_hf8}}
    return QuantConfig(default="bf16", groups=merged_groups, options=merged_opts)


class HiF8(QuantMethod):
    """Calibrated Per-Tensor Static HiF8 linear quantization (Ascend 950DT exclusive).

    Options under ``QuantConfig.options["hif8"]``:
    - ``quantize_attention``: enable HiF8 Cube Attention on supported QK-Norm attention stacks.
    - ``act_scales``: optional mapping of layer prefix -> scalar FP32 activation scale tensor/float.
    - ``allow_cpu``: allow CPU reference execution in unit tests.
    """

    name = "hif8"
    aliases = ("hifloat8",)

    @classmethod
    def validate_options(cls, options: Any) -> dict[str, Any]:
        if options is None:
            return {}
        if not isinstance(options, Mapping) or not set(options).issubset(ALLOWED_HIF8_OPTIONS):
            raise ValueError(f"unsupported hif8 quantization options {options!r}")
        return dict(options)

    @classmethod
    def check_platform(
        cls,
        platform_or_device: Any,
        *,
        options: Mapping[str, Any] | None = None,
        numerics: str = "optimized",
    ) -> None:
        """Enforce that HiF8 is only invoked on Ascend NPU platforms (or CPU reference tests)."""
        caps = getattr(platform_or_device, "capabilities", None)
        if caps is not None:
            dev_kind = str(getattr(caps, "device_type", "")).lower()
            p_name = getattr(platform_or_device, "name", dev_kind)
            p_dev = getattr(platform_or_device, "device", dev_kind)
            label = f"{p_name} ({p_dev})"
        else:
            prefix = str(platform_or_device).split(":", 1)[0].lower()
            dev_kind = "ascend" if prefix in ("npu", "ascend") else prefix
            label = repr(platform_or_device)
        if dev_kind == "ascend":
            return
        allow_cpu = bool((options or {}).get("allow_cpu", False))
        if dev_kind == "cpu" and (allow_cpu or numerics == "reference"):
            return
        raise ValueError(
            f"HiF8 quantization is Ascend-exclusive and requires an Ascend NPU platform, got {label}"
        )

    def __init__(
        self,
        *,
        quantize_attention: bool = False,
        act_scales: Mapping[str, Any] | None = None,
        allow_cpu: bool = False,
    ):
        super().__init__()
        self.quantize_attention = bool(quantize_attention)
        self.act_scales = dict(act_scales or {})
        self.allow_cpu = bool(allow_cpu)

        ops = active_ops()
        p_name = str(getattr(ops, "platform_name", "") or "").lower()
        if p_name and not p_name.startswith(("ascend", "npu", "cpu")):
            raise ValueError(
                "HiF8 quantization is Ascend-exclusive and requires an Ascend NPU platform, "
                f"got {ops.platform_name!r}"
            )
        self._quantize = ops.hifloat8_quantize
        self._rmsnorm_quantize = ops.hifloat8_rms_norm_quantize
        self._silu_mul_quantize = ops.hifloat8_silu_mul_quantize
        self._gemm = ops.hifloat8_gemm
        self._gemm_rope = ops.hifloat8_gemm_rope
        self._gemm_silu_mul = ops.hifloat8_gemm_silu_mul
        self._gemm_residual = ops.hifloat8_gemm_residual

    def supports(self, in_features: int, out_features: int) -> bool:
        return in_features > 0 and out_features > 0

    def _static_scale_for(self, prefix: str | None, scale=None):
        if scale is not None:
            return scale
        if self.act_scales and prefix:
            if prefix in self.act_scales:
                return self.act_scales[prefix]
            matches = [
                (len(key), val) for key, val in self.act_scales.items()
                if key and prefix.startswith(key + ".")
            ]
            if matches:
                return max(matches, key=lambda item: item[0])[1]
        raise ValueError(
            f"Calibrated Per-Tensor Static HiF8 requires calibrated 'act_scale' buffers for {prefix!r}; "
            "export a calibrated checkpoint with tools/quantize_hif8.py"
        )

    def _check_tensor_device(self, device: torch.device) -> None:
        if device.type != "npu" and not (device.type == "cpu" and self.allow_cpu):
            raise RuntimeError(
                f"HiF8 quantization is Ascend-exclusive and requires an NPU device, got {device}"
            )

    def process_weights_after_loading(self, layer) -> None:
        layout = layer.layout
        if hasattr(layer, "weight_q") and hasattr(layer, "weight_scales"):
            self._check_tensor_device(layer.weight_q.device)
            if hasattr(layer, "weight") and getattr(layer, "weight") is not None:
                del layer.weight
            if layout is not None:
                if hasattr(layout, "q_dim"):
                    perm = rope_pair_permutation(layout.q_dim, layout.k_dim, layout.head_dim, layer.weight_q.shape[0])
                else:
                    perm = gate_up_interleave(layout.intermediate)
                perm = perm.to(layer.weight_q.device)
                layer.weight_q.data = layer.weight_q.data[perm].contiguous()
                if layer.bias is not None:
                    layer.bias.data = layer.bias.data[perm].contiguous()
            return
        weight = layer.weight
        self._check_tensor_device(weight.device)
        if layout is not None:
            if hasattr(layout, "q_dim"):
                perm = rope_pair_permutation(layout.q_dim, layout.k_dim, layout.head_dim, weight.shape[0])
            else:
                perm = gate_up_interleave(layout.intermediate)
            perm = perm.to(weight.device)
            weight = weight[perm].contiguous()
            if layer.bias is not None:
                layer.bias.data = layer.bias.data[perm].contiguous()
        q, scales = self._quantize(weight, per_tensor=True)
        del layer.weight
        layer.register_buffer("weight_q", q, persistent=False)
        layer.register_buffer("weight_scales", scales, persistent=False)

    def _act_scale(self, layer):
        return self._static_scale_for(getattr(layer, "_quant_prefix", None), getattr(layer, "act_scale", None))

    def _input(
        self, x: torch.Tensor, *, prefix: str | None = None, norm=None, input_act: str | None = None, scale=None
    ):
        shape = x.shape[:-1]
        flat = x.reshape(-1, x.shape[-1])
        scale = self._static_scale_for(prefix, scale)
        if norm is not None:
            q, scales = self._rmsnorm_quantize(flat, norm.weight, norm.eps, scale=scale, per_tensor=True)
        elif input_act == "silu_and_mul":
            q, scales = self._silu_mul_quantize(flat, scale=scale, per_tensor=True)
            return q, scales, shape
        else:
            if input_act is not None:
                raise ValueError(f"unknown input activation {input_act!r}")
            q, scales = self._quantize(flat, scale=scale, per_tensor=True)
        return q, scales, shape

    def _plain_gemm(self, a_q, a_scales, layer, shape, out_features: int | None = None) -> torch.Tensor:
        y = self._gemm(a_q, a_scales, layer.weight_q, layer.weight_scales, layer.bias)
        return y.reshape(*shape, layer.out_features if out_features is None else out_features)

    def apply(self, layer, x: torch.Tensor) -> torch.Tensor:
        a_q, a_scales, shape = self._input(
            x, prefix=getattr(layer, "_quant_prefix", None), scale=getattr(layer, "act_scale", None)
        )
        return self._plain_gemm(a_q, a_scales, layer, shape)

    def apply_fused(self, layer, x, *, norm=None, input_act: str | None = None, residual=None) -> torch.Tensor:
        a_q, a_scales, shape = self._input(
            x, prefix=getattr(layer, "_quant_prefix", None), norm=norm, input_act=input_act,
            scale=getattr(layer, "act_scale", None),
        )
        if residual is None:
            return self._plain_gemm(a_q, a_scales, layer, shape)
        res = residual.reshape(-1, layer.out_features)
        return self._gemm_residual(a_q, a_scales, layer.weight_q, layer.weight_scales, res, layer.bias).reshape_as(
            residual
        )

    def apply_qkv(self, layer, x, rope, *, norm=None):
        layout = layer.layout
        a_q, a_scales, shape = self._input(
            x, prefix=getattr(layer, "_quant_prefix", None), norm=norm, scale=getattr(layer, "act_scale", None)
        )
        qkv = self._gemm_rope(
            a_q, a_scales, layer.weight_q, layer.weight_scales, layer.bias,
            rope.packed(), layout.q_dim, layout.k_dim, layout.head_dim,
        )
        q, k, v = qkv.split([layout.q_dim, layout.k_dim, layout.k_dim], dim=-1)
        return (
            q.reshape(*shape, layout.num_heads, layout.head_dim),
            k.reshape(*shape, layout.num_kv_heads, layout.head_dim),
            v.reshape(*shape, layout.num_kv_heads, layout.head_dim),
        )

    def apply_gated(self, layer, x, *, norm=None) -> torch.Tensor:
        a_q, a_scales, shape = self._input(
            x, prefix=getattr(layer, "_quant_prefix", None), norm=norm, scale=getattr(layer, "act_scale", None)
        )
        y = self._gemm_silu_mul(a_q, a_scales, layer.weight_q, layer.weight_scales, layer.bias)
        return y.reshape(*shape, layer.layout.intermediate)


METHODS["hif8"] = HiF8
METHODS["hifloat8"] = HiF8

__all__ = [
    "ALLOWED_HIF8_OPTIONS",
    "HIF8_ALIASES",
    "HiF8",
    "normalize_hif8_config",
    "normalize_loaded_config",
    "normalize_quant_config",
    "resolve_prequantized_config",
]
