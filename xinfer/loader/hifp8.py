"""Pre-quantized Calibrated Per-Tensor Static HiFP8 checkpoint target preparation for ``load_mapped``."""

from __future__ import annotations

from collections.abc import Collection, Mapping

import torch

from xinfer.loader.mapping import Source
from xinfer.loader.safetensors import SafetensorsCheckpoint
from xinfer.ops.reference import hifloat8 as hifloat8_ref

HIFP8_QUANT_METHOD = "hifp8"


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


def _same_float_or_nan(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape:
        return False
    if torch.equal(a, b):
        return True
    return bool(((a == b) | (a.isnan() & b.isnan())).all().item())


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
        deq = [hifloat8_ref.dequantize(t, s) for t, s in zip(tensors, scales)]
        combined = fn(deq)
        if len(tensors) == 1 and combined is deq[0]:
            return tensors[0]
        if can_reorder:
            try:
                direct = fn(tensors)
            except (RuntimeError, TypeError):
                direct = None
            if (
                isinstance(direct, torch.Tensor)
                and direct.dtype == torch.uint8
                and _same_float_or_nan(hifloat8_ref.dequantize(direct, target_scale), combined)
            ):
                return direct.contiguous()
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


def prepare_prequantized_targets(
    module: torch.nn.Module,
    mapping: Mapping[str, Source],
    checkpoint: SafetensorsCheckpoint,
    quant_cfg: Mapping,
    *,
    quantized_targets: Collection[str] | None = None,
) -> dict[str, Source]:
    """Rewrite meta targets and ``mapping`` for pre-quantized per-tensor HiFP8 checkpoints.

    The model layer normalizes quantization method aliases to canonical ``"hifp8"``, defines weight
    layouts and combination rules via ``Source.combine``, and optionally specifies ``quantized_targets``
    to select which mapped targets consume ``uint8`` quantized buffers.
    """
    method = quant_cfg.get("quant_method")
    if not isinstance(method, str) or method != HIFP8_QUANT_METHOD:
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
    plans: list[tuple[str, Source, tuple[str, ...] | None, tuple[str, ...], bool]] = []
    for target_name, source in mapping.items():
        q_keys = tuple(f"{k}.weight_q" for k in source.keys)
        if not source.keys or not any(qk in available for qk in q_keys):
            plans.append((target_name, source, None, (), False))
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
            raise ValueError(f"{target_name}: Calibrated Per-Tensor Static HiFP8 requires scalar [1] weight scales")
        if target_name not in targets:
            raise KeyError(f"mapping names unknown model tensor {target_name!r}")
        if len(q_keys) > 1 and source.combine is None:
            raise ValueError(f"{target_name}: multi-key Source requires an explicit Source.combine callable")
        consumes_q = True if allowed is None else (target_name in allowed)
        plans.append((target_name, source, q_keys, s_keys_clean, consumes_q))

    new_mapping: dict[str, Source] = {}
    for target_name, source, q_keys, s_keys_clean, consumes_q in plans:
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

        a_keys = tuple(f"{k}.act_scale" for k in source.keys)
        if all(k in available for k in a_keys):
            owner.register_buffer(a_attr, torch.empty((1,), dtype=torch.float32, device="meta"), persistent=True)
            a_dotted = f"{owner_name}.{a_attr}" if owner_name else a_attr
            new_mapping[a_dotted] = _combine_scalar_scales(a_keys)

    return new_mapping
