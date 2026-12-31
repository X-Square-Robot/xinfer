"""Unified stage-level quantization dispatch across optimized model stages."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from xinfer.models.layers.basic import ParamGroup
from xinfer.models.layers.quantization.base import QuantConfig, make_method
from xinfer.models.layers.quantization.config import canonical_method_name
from xinfer.ops import active_ops

QUANT_METHODS = ("mxfp8", "nvfp4", "nvfp4_mse", "hif8")


def _resolve_fmt(quant: str | None) -> tuple[str | None, str | None]:
    if quant is None:
        return None, None
    if quant == "mxfp8":
        return "mxfp8", "mxfp8"
    if quant == "hif8":
        return "hif8", "hifloat8"
    return "nvfp4", "nvfp4"


class StageQuant(nn.Module):
    """Format-aware stage dispatch bridging ``ParamGroup`` weights to ``bf16``/``mxfp8``/``nvfp4``/``hif8`` ops."""

    def __init__(
        self,
        ops=None,
        method=None,
        *,
        quant: str | None = None,
        hf8_opts: Mapping[str, Any] | None = None,
        zero_centered_norm: bool = False,
    ):
        super().__init__()
        self.ops = ops if ops is not None else active_ops()
        self.zero_centered_norm = bool(zero_centered_norm)
        if method is not None:
            self.method = method
            q_name = canonical_method_name(method.name)
            if q_name not in QUANT_METHODS:
                raise ValueError(
                    f"{type(self).__name__}: method.name must be one of {QUANT_METHODS}, got {method.name!r}"
                )
            self.quant = q_name
            self.fmt, self.op_prefix = _resolve_fmt(q_name)
            self.quantize_attention = bool(getattr(method, "quantize_attention", False))
            self.allow_cpu = bool(getattr(method, "allow_cpu", False))
            return
        self.method = None
        if quant is not None:
            quant = canonical_method_name(quant)
        if quant not in (None, *QUANT_METHODS):
            raise ValueError(f"{type(self).__name__}: quant must be None or one of {QUANT_METHODS}, got {quant!r}")
        self.quant = quant
        self.fmt, self.op_prefix = _resolve_fmt(quant)
        opts = dict(hf8_opts or {}) if self.fmt == "hif8" else {}
        self.quantize_attention = bool(opts.get("quantize_attention", False))
        self.allow_cpu = bool(opts.get("allow_cpu", False))

    @classmethod
    def from_quant(
        cls,
        quant: str | None = None,
        *,
        ops=None,
        hf8_opts: Mapping[str, Any] | None = None,
        zero_centered_norm: bool = False,
    ) -> "StageQuant":
        return cls(ops=ops, quant=quant, hf8_opts=hf8_opts, zero_centered_norm=zero_centered_norm)

    def op(self, name: str):
        """Return operator ``name`` for this stage's format (``name`` in BF16, else ``{op_prefix}_{name}``)."""
        return getattr(self.ops, name if self.op_prefix is None else f"{self.op_prefix}_{name}")

    def weight(self, group: ParamGroup, name: str):
        """Return weight ``name`` from ``group`` in the active stage format."""
        if self.fmt is None:
            return getattr(group, name)
        return group.quantized(name) if hasattr(group, f"{name}_q") else getattr(group, name)

    def scale_kw(
        self,
        group: ParamGroup | None,
        scale_attr: str | None,
        *,
        out: bool = False,
        prefix: str | None = None,
    ) -> dict[str, Any]:
        """Return static HiFloat8 activation scale keyword arguments when ``op_prefix == 'hifloat8'``."""
        if self.op_prefix != "hifloat8":
            return {}
        s_key, pt_key = ("out_scale", "out_per_tensor") if out else ("scale", "per_tensor")
        if group is not None and scale_attr is not None:
            base = scale_attr[:-7] if scale_attr.endswith("_weight") else scale_attr
            candidates = [f"{scale_attr}_act_scale", f"{base}_act_scale"]
            if scale_attr == "weight":
                candidates.append("act_scale")
            elif base == "qkv_z":
                candidates.append("qkv_zba_act_scale")
            elif base == "qkv_zba":
                candidates.append("qkv_z_act_scale")
            for attr in dict.fromkeys(candidates):
                buf = getattr(group, attr, None)
                if buf is not None:
                    return {s_key: buf, pt_key: True}
        if prefix and self.method is not None and prefix in getattr(self.method, "act_scales", {}):
            return {s_key: self.method.act_scales[prefix], pt_key: True}
        if group is not None and scale_attr == "qkv_z" and hasattr(group, "ba"):
            return {pt_key: True}
        raise ValueError(
            f"Calibrated Per-Tensor Static HiF8 requires calibrated '{scale_attr}_act_scale' buffers"
        )

    def quantize_weight(self, group: ParamGroup, *names: str) -> None:
        """Quantize ``names`` on ``group`` according to this stage's quantization method."""
        if self.quant is None:
            return
        group.quantize(self.quant, self.ops, *names, allow_cpu=self.allow_cpu)

    def gemm(self, x, group: ParamGroup, name: str, *args, **kwargs):
        """Run ``gemm_epilogue`` in the stage's format with weight ``name`` (quantizing BF16 ``x`` if needed)."""
        w = self.weight(group, name)
        if self.fmt is not None and isinstance(x, torch.Tensor):
            x = self.op("quantize")(x, **self.scale_kw(group, name))
        return self.op("gemm_epilogue")(x, w, *args, **kwargs)

    def quantize(
        self,
        x: torch.Tensor,
        *,
        prefix: str | None = None,
        group: ParamGroup | None = None,
        scale_attr: str | None = None,
    ):
        return self.op("quantize")(x, **self.scale_kw(group, scale_attr, prefix=prefix))

    def rmsnorm_quantize(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        prefix: str | None = None,
        group: ParamGroup | None = None,
        scale_attr: str | None = None,
    ):
        if self.zero_centered_norm:
            return self.zero_centered_rmsnorm_quantize(
                x, weight, eps, prefix=prefix, group=group, scale_attr=scale_attr
            )
        op_name = "hifloat8_rms_norm_quantize" if self.op_prefix == "hifloat8" else f"{self.op_prefix}_rmsnorm_quantize"
        return getattr(self.ops, op_name)(x, weight, eps, **self.scale_kw(group, scale_attr, prefix=prefix))

    def zero_centered_rmsnorm_quantize(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        prefix: str | None = None,
        group: ParamGroup | None = None,
        scale_attr: str | None = None,
    ):
        return self.op("zero_centered_rms_norm_quantize")(
            x, weight, eps, **self.scale_kw(group, scale_attr, prefix=prefix)
        )

    def add_rms_norm_quantize(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        prefix: str | None = None,
        group: ParamGroup | None = None,
        scale_attr: str | None = None,
    ):
        if self.zero_centered_norm:
            return self.add_zero_centered_rmsnorm_quantize(
                x, residual, weight, eps, prefix=prefix, group=group, scale_attr=scale_attr
            )
        if self.op_prefix == "hifloat8":
            return self.ops.hifloat8_add_rms_norm_quantize(
                x, residual, weight, eps, **self.scale_kw(group, scale_attr, prefix=prefix)
            )
        add_quant = getattr(self.ops.mxfp8_rmsnorm_quantize, "add_quant", None)
        if add_quant is not None:
            return add_quant(x, residual, weight, eps)
        x_sum, normed = self.ops.add_rms_norm(x, residual, weight, eps)
        return x_sum, self.quantize(
            normed.reshape(-1, normed.shape[-1]), prefix=prefix, group=group, scale_attr=scale_attr
        )

    def add_zero_centered_rmsnorm_quantize(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        *,
        prefix: str | None = None,
        group: ParamGroup | None = None,
        scale_attr: str | None = None,
    ):
        return self.op("add_zero_centered_rms_norm_quantize")(
            x, residual, weight, eps, **self.scale_kw(group, scale_attr, prefix=prefix)
        )

    def layer_norm_quantize(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        eps: float,
        *,
        prefix: str | None = None,
        group: ParamGroup | None = None,
        scale_attr: str | None = None,
    ):
        return self.op("layer_norm_quantize")(
            x, weight, bias, eps, **self.scale_kw(group, scale_attr, prefix=prefix)
        )

    def gemm_epilogue(
        self,
        x,
        weight,
        bias=None,
        *,
        activation=None,
        residual=None,
        out_quant: bool = False,
        prefix: str | None = None,
        out_group: ParamGroup | None = None,
        out_scale_attr: str | None = None,
    ):
        kw = self.scale_kw(out_group, out_scale_attr, out=True, prefix=prefix) if out_quant else {}
        return self.op("gemm_epilogue")(
            x, weight, bias, activation=activation, residual=residual, out_quant=out_quant, **kw
        )

    def gemm_glu_quantize(
        self,
        x,
        weight,
        *,
        prefix: str | None = None,
        group: ParamGroup | None = None,
        scale_attr: str | None = None,
    ):
        return self.op("gemm_glu_quantize")(x, weight, **self.scale_kw(group, scale_attr, prefix=prefix))

    def silu_mul_quantize(
        self,
        gu: torch.Tensor,
        *,
        prefix: str | None = None,
        group: ParamGroup | None = None,
        scale_attr: str | None = None,
    ):
        return self.op("silu_mul_quantize")(gu, **self.scale_kw(group, scale_attr, prefix=prefix))

    def qkv_rope_epilogue(self, x, weight, bias, cos, sin, num_heads: int, head_dim: int):
        return self.op("qkv_rope_epilogue")(x, weight, bias, cos, sin, num_heads, head_dim)


def stage_quant_for(
    config: QuantConfig | None,
    group: str,
    in_features: int | None = None,
    out_features: int | None = None,
    *,
    ops=None,
    zero_centered_norm: bool = False,
) -> StageQuant | None:
    """Resolve a ``StageQuant`` for ``group`` from ``config``, or ``None`` for BF16/unsupported shapes."""
    if config is None:
        return None
    name = config.method_for(group)
    if name == "bf16":
        return None
    method = make_method(name, config)
    if in_features is not None and out_features is not None and not method.supports(in_features, out_features):
        return None
    return StageQuant(ops, method, zero_centered_norm=zero_centered_norm)
