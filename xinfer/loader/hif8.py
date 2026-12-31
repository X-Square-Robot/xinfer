"""Pre-quantized Calibrated Per-Tensor Static HiF8 checkpoint target preparation for ``load_mapped``."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

import torch

from xinfer.loader.mapping import Source
from xinfer.loader.safetensors import SafetensorsCheckpoint
from xinfer.ops.reference import hifloat8 as hifloat8_ref

HIF8_QUANT_METHOD = "hif8"


def _find_scale_key(key: str, available: set[str]) -> str | None:
    for suffix in (".weight_scale", ".weight_scales"):
        cand = f"{key}{suffix}"
        if cand in available:
            return cand
    return None


def _combine_scalar_scales(keys: tuple[str, ...]) -> Source:
    if len(keys) == 1:
        return Source.one(keys[0], torch.float32)
    return Source(keys, torch.float32, combine=lambda w: torch.stack([t.reshape(1) for t in w]).amax(0))


def _rescaled_uint8_source(
    q_keys: tuple[str, ...],
    s_keys: tuple[str, ...],
    checkpoint: SafetensorsCheckpoint,
    combine_fn,
) -> Source:
    """Reorder encoded ``uint8`` slices directly when scales match, else rescale to ``amax(scales)``."""
    s_vals = tuple(checkpoint.get(sk, torch.float32).reshape(1) for sk in s_keys)
    s_max = torch.stack(s_vals).amax(0)
    same_scale = all(torch.equal(s, s_max) for s in s_vals)

    def combine_quantized(
        tensors: list[torch.Tensor],
        scales: tuple[torch.Tensor, ...] = s_vals,
        target_scale: torch.Tensor = s_max,
        fn=combine_fn,
        can_reorder: bool = same_scale,
    ) -> torch.Tensor:
        if can_reorder:
            return fn(tensors).contiguous()
        deq = [hifloat8_ref.dequantize(t, s) for t, s in zip(tensors, scales)]
        combined = fn(deq)
        if combined.ndim == 1:
            return hifloat8_ref.quantize_values(
                combined.unsqueeze(0), scale=target_scale, per_tensor=True
            )[0].squeeze(0)
        return hifloat8_ref.quantize_values(combined, scale=target_scale, per_tensor=True)[0]

    return Source(q_keys, torch.uint8, combine=combine_quantized)


def _dequantized_source(
    q_keys: tuple[str, ...],
    s_keys: tuple[str, ...],
    source: Source,
    a_keys: tuple[str, ...] = (),
) -> Source:
    """Dequantize pre-quantized checkpoint slices into an unquantized target tensor via ``source.combine``."""
    n_q = len(q_keys)
    combine_fn = source.combine

    def combine_dequantized(tensors: list[torch.Tensor]) -> torch.Tensor:
        qs, ss = tensors[:n_q], tensors[n_q : 2 * n_q]
        deq = [hifloat8_ref.dequantize(q, s) for q, s in zip(qs, ss)]
        return combine_fn(deq) if combine_fn is not None else deq[0]

    return Source((*q_keys, *s_keys, *a_keys), source.dtype, combine=combine_dequantized)


def _to_scalar_act_scale(value: Any, label: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        t = value.detach().to(device="cpu", dtype=torch.float32)
    else:
        t = torch.tensor(value, dtype=torch.float32, device="cpu")
    if t.numel() != 1:
        raise ValueError(f"{label}: expected scalar act_scale override, got shape {tuple(t.shape)}")
    return t.reshape(1)


def resolve_act_scale_override(
    act_scales: Mapping[str, Any] | None,
    *,
    target_name: str,
    owner_name: str,
    a_attr: str,
    source_keys: Collection[str] = (),
    ckpt_key: str | None = None,
) -> torch.Tensor | None:
    """Resolve an optional ``act_scale`` override tensor of shape ``(1,)`` FP32 on CPU."""
    if not act_scales:
        return None
    candidates: list[str] = []
    if ckpt_key is not None:
        candidates.extend((f"{ckpt_key}.act_scale", ckpt_key))
    a_dotted = f"{owner_name}.{a_attr}" if owner_name else a_attr
    candidates.extend((a_dotted, target_name))
    if owner_name:
        candidates.append(owner_name)
    if ckpt_key is None:
        for k in source_keys:
            candidates.extend((f"{k}.act_scale", k))
    for key in candidates:
        if key in act_scales:
            return _to_scalar_act_scale(act_scales[key], key)
    prefix_matches = [
        (len(p), p)
        for p in act_scales
        if isinstance(p, str)
        and p
        and (target_name.startswith(p + ".") or (owner_name and owner_name.startswith(p + ".")))
    ]
    if prefix_matches:
        _, best_prefix = max(prefix_matches, key=lambda item: item[0])
        return _to_scalar_act_scale(act_scales[best_prefix], best_prefix)
    if "" in act_scales:
        return _to_scalar_act_scale(act_scales[""], "")
    return None


def validate_or_apply_act_scales(
    module: torch.nn.Module,
    raw_mapping: Mapping[str, Source],
    quantized_targets: Collection[str],
    checkpoint: SafetensorsCheckpoint,
    act_scales: Mapping[str, Any] | None,
    device: str | torch.device,
) -> None:
    """Verify every quantized target has an ``act_scale`` buffer or apply an explicit override."""
    for target in sorted(quantized_targets):
        owner_name, _, attr = target.rpartition(".")
        owner = module.get_submodule(owner_name) if owner_name else module
        a_attr = "act_scale" if attr == "weight" else f"{attr}_act_scale"
        candidates = [f"{attr}_act_scale"]
        if attr == "weight":
            candidates.append("act_scale")
        elif attr.endswith("_weight"):
            candidates.append(f"{attr[:-7]}_act_scale")
        if any(getattr(owner, buf_name, None) is not None for buf_name in candidates):
            continue
        src = raw_mapping.get(target)
        source_keys = src.keys if src is not None else ()
        override = resolve_act_scale_override(
            act_scales,
            target_name=target,
            owner_name=owner_name,
            a_attr=a_attr,
            source_keys=source_keys,
        )
        if override is not None:
            owner.register_buffer(a_attr, override.to(device=device, dtype=torch.float32), persistent=True)
            continue
        missing_keys = [f"{k}.act_scale" for k in source_keys if f"{k}.act_scale" not in checkpoint]
        missing_desc = ", ".join(missing_keys) if missing_keys else target
        raise ValueError(
            f"Calibrated Per-Tensor Static HiF8 requires calibrated 'act_scale' buffer for {target!r} "
            f"(missing checkpoint keys: {missing_desc}); export a calibrated checkpoint with tools/quantize_hif8.py"
        )


def prepare_prequantized_targets(
    module: torch.nn.Module,
    mapping: Mapping[str, Source],
    checkpoint: SafetensorsCheckpoint,
    quant_cfg: Mapping,
    *,
    quantized_targets: Collection[str] | None = None,
    act_scales: Mapping[str, Any] | None = None,
) -> dict[str, Source]:
    """Rewrite meta targets and ``mapping`` for pre-quantized per-tensor HiF8 checkpoints.

    The model layer normalizes quantization method aliases to canonical ``"hif8"``, defines weight
    layouts and combination rules via ``Source.combine``, and optionally specifies ``quantized_targets``
    to select which mapped targets consume ``uint8`` quantized buffers.
    """
    method = quant_cfg.get("quant_method")
    if not isinstance(method, str) or method != HIF8_QUANT_METHOD:
        raise ValueError(f"unsupported pre-quantized format {method!r}")
    allowed = set(quantized_targets) if quantized_targets is not None else None
    if allowed is not None:
        unknown = sorted(allowed - set(mapping))
        if unknown:
            raise KeyError(f"quantized_targets names unmapped model tensors, e.g. {unknown[:5]}")
    available = set(checkpoint.keys())
    targets = dict(module.named_parameters())
    targets.update(dict(module.named_buffers()))

    # Validate all pre-quantized entries up front before mutating module parameters/buffers.
    plans: list[
        tuple[str, Source, tuple[str, ...] | None, tuple[str, ...], bool, tuple[str, ...], dict[str, torch.Tensor]]
    ] = []
    for target_name, source in mapping.items():
        q_keys = tuple(f"{k}.weight_q" for k in source.keys)
        if not source.keys or not any(qk in available for qk in q_keys):
            plans.append((target_name, source, None, (), False, (), {}))
            continue
        missing_q = [qk for qk in q_keys if qk not in available]
        if missing_q:
            raise KeyError(f"{target_name}: checkpoint lacks pre-quantized slices {missing_q}")
        s_keys = tuple(_find_scale_key(k, available) for k in source.keys)
        missing_s = [f"{k}.weight_scale" for k, sk in zip(source.keys, s_keys) if sk is None]
        if missing_s:
            raise KeyError(f"{target_name}: checkpoint lacks weight scales {missing_s}")
        s_keys_clean = tuple(sk for sk in s_keys if sk is not None)
        if any(checkpoint.shape(sk) != (1,) for sk in s_keys_clean):
            raise ValueError(f"{target_name}: Calibrated Per-Tensor Static HiF8 requires scalar [1] weight scales")
        if target_name not in targets:
            raise KeyError(f"mapping names unknown model tensor {target_name!r}")
        if len(q_keys) > 1 and source.combine is None:
            raise ValueError(f"{target_name}: multi-key Source requires an explicit Source.combine callable")
        consumes_q = True if allowed is None else (target_name in allowed)
        a_keys: tuple[str, ...] = ()
        slice_overrides: dict[str, torch.Tensor] = {}
        if consumes_q:
            owner_name, _, attr = target_name.rpartition(".")
            a_attr = "act_scale" if attr == "weight" else f"{attr}_act_scale"
            a_keys = tuple(f"{k}.act_scale" for k in source.keys)
            missing_a = [ak for ak in a_keys if ak not in available]
            if len(a_keys) > 1 and 0 < len(missing_a) < len(a_keys):
                for k, ak in zip(source.keys, a_keys):
                    if ak not in available:
                        ov = resolve_act_scale_override(
                            act_scales,
                            target_name=target_name,
                            owner_name=owner_name,
                            a_attr=a_attr,
                            source_keys=source.keys,
                            ckpt_key=k,
                        )
                        if ov is None:
                            raise KeyError(f"{target_name}: checkpoint lacks activation scales {missing_a}")
                        slice_overrides[ak] = ov
        plans.append((target_name, source, q_keys, s_keys_clean, consumes_q, a_keys, slice_overrides))

    new_mapping: dict[str, Source] = {}
    for target_name, source, q_keys, s_keys_clean, consumes_q, a_keys, slice_overrides in plans:
        if q_keys is None:
            new_mapping[target_name] = source
            continue
        if not consumes_q:
            if all(k in available for k in source.keys):
                new_mapping[target_name] = source
            else:
                a_keys_present = tuple(f"{k}.act_scale" for k in source.keys if f"{k}.act_scale" in available)
                new_mapping[target_name] = _dequantized_source(q_keys, s_keys_clean, source, a_keys_present)
            continue

        owner_name, _, attr = target_name.rpartition(".")
        owner = module.get_submodule(owner_name) if owner_name else module
        shape = tuple(targets[target_name].shape)
        if attr == "weight":
            q_attr, s_attr, a_attr = "weight_q", "weight_scales", "act_scale"
        else:
            q_attr, s_attr, a_attr = f"{attr}_q", f"{attr}_scales", f"{attr}_act_scale"
        if attr in owner._parameters:
            del owner._parameters[attr]
        elif attr in owner._buffers:
            del owner._buffers[attr]
        owner.register_buffer(q_attr, torch.empty(shape, dtype=torch.uint8, device="meta"), persistent=True)
        owner.register_buffer(s_attr, torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True)

        q_dotted = f"{owner_name}.{q_attr}" if owner_name else q_attr
        s_dotted = f"{owner_name}.{s_attr}" if owner_name else s_attr
        if len(q_keys) == 1 and source.combine is None:
            new_mapping[q_dotted] = Source.one(q_keys[0], torch.uint8)
            new_mapping[s_dotted] = Source.one(s_keys_clean[0], torch.float32)
        else:
            new_mapping[q_dotted] = _rescaled_uint8_source(q_keys, s_keys_clean, checkpoint, source.combine)
            new_mapping[s_dotted] = _combine_scalar_scales(s_keys_clean)

        missing_a = [ak for ak in a_keys if ak not in available]
        a_dotted = f"{owner_name}.{a_attr}" if owner_name else a_attr
        if not missing_a:
            owner.register_buffer(a_attr, torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True)
            new_mapping[a_dotted] = _combine_scalar_scales(a_keys)
        elif len(missing_a) < len(a_keys):
            present_a_keys = tuple(ak for ak in a_keys if ak in available)
            override_tensors = tuple(slice_overrides[ak] for ak in a_keys if ak not in available)
            owner.register_buffer(a_attr, torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True)
            new_mapping[a_dotted] = Source(
                present_a_keys,
                torch.float32,
                combine=lambda ws, ov=override_tensors: torch.stack([*(t.reshape(1) for t in ws), *ov]).amax(0),
            )
        elif act_scales:
            override_t = resolve_act_scale_override(
                act_scales,
                target_name=target_name,
                owner_name=owner_name,
                a_attr=a_attr,
                source_keys=source.keys,
            )
            if override_t is not None:
                owner.register_buffer(a_attr, torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True)
                new_mapping[a_dotted] = Source((), torch.float32, combine=lambda _, ov=override_t: ov.clone())

    return new_mapping
