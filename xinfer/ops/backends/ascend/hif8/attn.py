"""Graph-safe HiFloat8 Attention and Gated DeltaNet operators on Ascend 950DT."""

from __future__ import annotations

from collections import OrderedDict
from numbers import Integral

import torch

from xinfer.ops.backends.ascend import _native
from xinfer.ops.backends.ascend._support import PRIORITY, partial
from xinfer.ops.backends.ascend.hif8 import ops as _ascend_hf8
from xinfer.ops.reference import hifloat8 as hf8_reference
from xinfer.ops.registry import current_dispatch_table, register

_HF8_ATTN_REQUIRES = _ascend_hf8._HF8_REQUIRES
_HF8_ATTN_PLATFORMS = _ascend_hf8._HF8_PLATFORMS
_HF8_ATTN_VERSION = _ascend_hf8._HF8_VERSION

_HF8_CACHE_CAP = 256
_HF8_CAUSAL_MASKS: OrderedDict[tuple[int, torch.device], torch.Tensor] = OrderedDict()
_HF8_P_SCALES: OrderedDict[torch.device, torch.Tensor] = OrderedDict()
_RETIRED_HF8_CACHE_TENSORS: list[torch.Tensor] = []


def _note_graph_tensor(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "npu" and torch.is_tensor(t) and _native.capturing(device):
        t._in_graph = True
    return t


def _cache_put(cache: OrderedDict, key, value, cap: int = _HF8_CACHE_CAP):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > cap:
        _, evicted = cache.popitem(last=False)
        if isinstance(evicted, torch.Tensor) and (
            getattr(evicted, "_in_graph", False) or getattr(evicted, "_xc_in_graph", False)
        ):
            _RETIRED_HF8_CACHE_TENSORS.append(evicted)


def _hf8_prob_scale(device: torch.device) -> torch.Tensor:
    s = _HF8_P_SCALES.get(device)
    if s is None:
        s = torch.tensor([1.0 / hf8_reference.HIFLOAT8_DYN_MAX], device=device, dtype=torch.float32)
        _cache_put(_HF8_P_SCALES, device, s)
    return s


def _hf8_causal_mask(length: int, device: torch.device) -> torch.Tensor:
    key = (int(length), device)
    mask = _HF8_CAUSAL_MASKS.get(key)
    if mask is None:
        mask = torch.ones((1, 1, length, length), dtype=torch.bool, device=device).tril()
        _cache_put(_HF8_CAUSAL_MASKS, key, mask)
    return _note_graph_tensor(mask, device)


def _attn_ok(q, k, v, *, ndim: int, head_dim_idx: int) -> bool:
    return (
        q.device.type == "npu"
        and q.ndim == ndim
        and k.ndim == ndim
        and v.shape == k.shape
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and q.shape[-1] == k.shape[-1]
        and q.shape[head_dim_idx] % k.shape[head_dim_idx] == 0
    )


def _hifloat8_attention(
    q, k, v, *, scale=None, mask=None, causal=False,
    q_scale=None, k_scale=None, v_scale=None, p_scale=None,
):
    torch_npu = _ascend_hf8.torch_npu
    hf8_dtype = _ascend_hf8._HF8_DTYPE
    if k.shape[1] != q.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    vis_kv = hf8_reference._visible_kv_mask(q, k.shape[2], mask, causal)
    if vis_kv is not None:
        vis_b = vis_kv.unsqueeze(-1)
        k = torch.where(vis_b, k, torch.zeros_like(k))
        v = torch.where(vis_b, v, torch.zeros_like(v))
        if k_scale is None:
            k_scale = hf8_reference._masked_per_tensor_scale(k, vis_kv)
        if v_scale is None:
            v_scale = hf8_reference._masked_per_tensor_scale(v, vis_kv)
    q_q, q_s = _ascend_hf8.hifloat8_quantize(q, scale=q_scale, per_tensor=True)
    k_q, k_s = _ascend_hf8.hifloat8_quantize(k, scale=k_scale, per_tensor=True)
    v_q, v_s = _ascend_hf8.hifloat8_quantize(v, scale=v_scale, per_tensor=True)
    scores = torch_npu.npu_quant_matmul(
        q_q, k_q.transpose(-1, -2), q_s.float().reshape(1) * k_s.float().reshape(1),
        pertoken_scale=None, x1_dtype=hf8_dtype, x2_dtype=hf8_dtype, output_dtype=torch.bfloat16,
    )
    inv_sqrt_d = q.shape[-1] ** -0.5 if scale is None else scale
    scores = scores.float() * inv_sqrt_d
    if causal:
        scores = scores.masked_fill(~_hf8_causal_mask(q.shape[2], q.device), float("-inf"))
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    empty = (scores == float("-inf")).all(dim=-1, keepdim=True)
    probs = scores.masked_fill(empty, 0).softmax(-1)
    ps = _hf8_prob_scale(q.device) if p_scale is None else p_scale
    p_q, p_s = _ascend_hf8.hifloat8_quantize(probs.to(q.dtype), scale=ps, per_tensor=True)
    out = torch_npu.npu_quant_matmul(
        p_q, v_q, p_s.float().reshape(1) * v_s.float().reshape(1),
        pertoken_scale=None, x1_dtype=hf8_dtype, x2_dtype=hf8_dtype, output_dtype=torch.bfloat16,
    ).to(q.dtype)
    return out.masked_fill(empty, 0)


@register("hifloat8_gated_causal_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.gated_causal_attention,
         check=lambda q, k, v, gate, **kw: _attn_ok(q, k, v, ndim=3, head_dim_idx=1) and gate.device == q.device)
def hifloat8_gated_causal_attention(
    q, k, v, gate, *, scale=None, q_scale=None, k_scale=None, v_scale=None, p_scale=None
):
    t = q.shape[0]
    tbl = current_dispatch_table()
    has_cube_sel = tbl is not None and "hifloat8_cube_prefill_causal" in tbl._selections
    cube_backend = tbl.selection("hifloat8_cube_prefill_causal").backend if has_cube_sel else "ascend"
    cube_ready = (
        cube_backend != "ascend"
        or (_native.enabled() and _ascend_hf8._has_aot_kernels(("hf8_cube_causal_prefill_d256",)))
    )
    if (
        cube_ready
        and q.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and q.shape[1] == 8
        and q.shape[2] == 256
        and k.shape == (t, 2, 256)
        and v.shape == k.shape
        and t > 0
        and gate.numel() == t * 2048
    ):
        quant_fn = (
            tbl.hifloat8_quantize
            if tbl is not None and "hifloat8_quantize" in tbl._selections
            else _ascend_hf8.hifloat8_quantize
        )
        cube_fn = tbl.hifloat8_cube_prefill_causal if has_cube_sel else _ascend_hf8.hifloat8_cube_prefill_causal
        q_q, q_s = quant_fn(q.transpose(0, 1).contiguous(), scale=q_scale, per_tensor=True)
        k_q, k_s = quant_fn(k.transpose(0, 1).contiguous(), scale=k_scale, per_tensor=True)
        v_q, v_s = quant_fn(v.transpose(0, 1).contiguous(), scale=v_scale, per_tensor=True)
        return cube_fn(
            q_q, None, k_q, k_s, v_q, v_s, gate.reshape(t, 2048), scale=scale, q_scale=q_s, p_scale=p_scale,
        ).reshape(gate.shape)
    out = _hifloat8_attention(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
        scale=scale, causal=True, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out[0].transpose(0, 1).reshape(t, -1).to(gate.dtype) * torch.sigmoid(gate)


hifloat8_gated_causal_attention._needs_dispatch_table = True
hifloat8_gated_causal_attention.__wrapped__._needs_dispatch_table = True


def _hifloat8_prefix_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, *, flash_mask=None, scale=None,
                                       q_scale=None, k_scale=None, v_scale=None, p_scale=None):
    b, m = q.shape[:2]
    rows = torch.arange(k_cache.shape[1], device=q.device)
    keep = (rows[None] < prefix_len.reshape(-1, 1)) | ((rows >= new_pos) & (rows < new_pos + m))[None]
    keep = keep[:, None, :].expand(b, m, -1)
    if flash_mask is not None:
        t = torch.arange(m, device=q.device)[None, :, None]
        keep = keep & (t < flash_mask[:, 0, None, :, 0]) & (t >= flash_mask[:, 0, None, :, 1])
    out = _hifloat8_attention(
        q.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2),
        scale=scale, mask=keep[:, None], q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.transpose(1, 2).reshape(b, m, -1)


@register("hifloat8_gated_kvcache_attention", backend="ascend", priority=PRIORITY, requires=_HF8_ATTN_REQUIRES,
          version=_HF8_ATTN_VERSION, platforms=_HF8_ATTN_PLATFORMS, deterministic=False)
@partial(hf8_reference.gated_kvcache_attention,
         check=lambda q, k_cache, v_cache, prefix_len, new_pos, gate, **kw:
         _attn_ok(q, k_cache, v_cache, ndim=4, head_dim_idx=2) and gate.device == q.device)
def hifloat8_gated_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, gate, *, flash_mask=None, scale=None,
                                     q_scale=None, k_scale=None, v_scale=None, p_scale=None):
    tbl = current_dispatch_table()
    has_cube_sel = tbl is not None and "hifloat8_cube_action_splitkv" in tbl._selections
    cube_backend = tbl.selection("hifloat8_cube_action_splitkv").backend if has_cube_sel else "ascend"
    cube_ready = (
        cube_backend != "ascend"
        or (
            _native.enabled()
            and _ascend_hf8._has_aot_kernels((
                "hf8_cube_gated_kvcache_action_scan64_d256",
                "hf8_action_splitkv_reduce_gate_d256",
            ))
        )
    )
    if (
        cube_ready
        and q.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and q.shape[0] == 1
        and q.shape[2] == 8
        and q.shape[3] == 256
        and k_cache.shape[0] == 1
        and k_cache.shape[2] == 2
        and k_cache.shape[3] == 256
        and isinstance(new_pos, Integral)
    ):
        sq = q.shape[1]
        l_val = int(new_pos) + sq
        prefix_scalar = (not torch.is_tensor(prefix_len)) or prefix_len.numel() == 1
        fm_numel_ok = (
            flash_mask is None
            or (flash_mask.shape[-2] == l_val and flash_mask.numel() == q.shape[0] * l_val * 2)
        )
        if (
            prefix_scalar
            and 0 < l_val <= 4096
            and k_cache.shape[1] >= l_val
            and k_cache.device == q.device
            and v_cache.device == q.device
            and fm_numel_ok
        ):
            b_sz = q.shape[0]
            cols = torch.arange(l_val, device=q.device, dtype=torch.int32)
            pl_dev = (
                prefix_len.to(device=q.device, dtype=torch.int32).reshape(-1, 1)
                if torch.is_tensor(prefix_len)
                else torch.full((1, 1), int(prefix_len), dtype=torch.int32, device=q.device)
            )
            gap = (cols[None] >= pl_dev) & (cols[None] < int(new_pos))
            if flash_mask is not None:
                fm2 = flash_mask.reshape(b_sz, l_val, 2).to(device=q.device, dtype=torch.int32)
                lts0, ute0 = fm2[..., 0], fm2[..., 1]
            else:
                lts0 = torch.full((b_sz, l_val), sq, dtype=torch.int32, device=q.device)
                ute0 = torch.zeros((b_sz, l_val), dtype=torch.int32, device=q.device)
            lts = torch.where(gap, torch.zeros_like(lts0), lts0)
            fm_eff = torch.stack((lts, ute0), dim=-1).to(torch.int32).unsqueeze(1).contiguous()
            r_idx = torch.arange(sq, device=q.device, dtype=torch.int32).reshape(1, sq, 1)
            vis_kv = ((r_idx < lts[:, None, :]) & (r_idx >= ute0[:, None, :])).any(dim=-2).unsqueeze(1)
            k_raw = k_cache[:, :l_val].transpose(1, 2)
            v_raw = v_cache[:, :l_val].transpose(1, 2)
            k_slice = torch.where(vis_kv.unsqueeze(-1), k_raw, torch.zeros_like(k_raw)).contiguous()
            v_slice = torch.where(vis_kv.unsqueeze(-1), v_raw, torch.zeros_like(v_raw)).contiguous()
            ks_in = hf8_reference._masked_per_tensor_scale(k_slice, vis_kv) if k_scale is None else k_scale
            vs_in = hf8_reference._masked_per_tensor_scale(v_slice, vis_kv) if v_scale is None else v_scale
            quant_fn = (
                tbl.hifloat8_quantize
                if tbl is not None and "hifloat8_quantize" in tbl._selections
                else _ascend_hf8.hifloat8_quantize
            )
            cube_fn = tbl.hifloat8_cube_action_splitkv if has_cube_sel else _ascend_hf8.hifloat8_cube_action_splitkv
            q_q, q_s = quant_fn(q.transpose(1, 2).contiguous(), scale=q_scale, per_tensor=True)
            k_q, k_s = quant_fn(k_slice, scale=ks_in, per_tensor=True)
            v_q, v_s = quant_fn(v_slice, scale=vs_in, per_tensor=True)
            return cube_fn(
                q_q, None, k_q, v_q, k_s, v_s, gate,
                seq_len=l_val, flash_mask=fm_eff, scale=scale, q_scale=q_s, p_scale=p_scale, emit_hf8=False,
            ).reshape(gate.shape)
    out = _hifloat8_prefix_kvcache_attention(
        q, k_cache, v_cache, prefix_len, new_pos, flash_mask=flash_mask, scale=scale,
        q_scale=q_scale, k_scale=k_scale, v_scale=v_scale, p_scale=p_scale,
    )
    return out.to(gate.dtype) * torch.sigmoid(gate)


hifloat8_gated_kvcache_attention._needs_dispatch_table = True
hifloat8_gated_kvcache_attention.__wrapped__._needs_dispatch_table = True
