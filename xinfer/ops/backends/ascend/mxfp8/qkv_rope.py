# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""MXFP8 QKV projection with FP32 bias, partial rotate-half RoPE and BF16 Q/K/V split.

The fast path computes the FP32 accumulator without bias (``output_dtype=torch.float32``)
and runs the general runtime-shape AOT kernel ``qkv_rope_split_bf16`` which adds BF16 bias
in FP32, applies RoPE to the first ``2 * rot_half`` channels of Q and K heads and rounds
once to contiguous ``[3, rows, num_heads, head_dim]`` BF16 before returning the three
contiguous views.  Non-NPU inputs, missing kernel entry points or widths beyond the
kernel's UB staging budgets use a PyTorch reference fallback on the same FP32 accumulator.
"""

from __future__ import annotations

import torch

from xinfer.ops.backends.ascend import _aot, _native
from xinfer.ops.backends.ascend.mxfp8 import ops as _mxfp8
from xinfer.ops.reference import mxfp8 as reference_mx
from xinfer.ops.reference.gemm import rope_qk_heads

_MAX_HEAD_DIM = 512  # matches MAX_HEAD_DIM UB row buffer budget in src/mxfp8/qkv_rope_split.py
_MAX_SEC = 4096  # matches MAX_SEC section-width UB budget in src/mxfp8/qkv_rope_split.py


def _can_fuse(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim) -> bool:
    """Fundamental device/layout/UB-capacity contract (no model-shape specialization)."""
    if not (isinstance(x_pair, tuple) and len(x_pair) == 2):
        return False
    if not (isinstance(weight_pair, (tuple, list)) and len(weight_pair) == 2):
        return False
    a_q = x_pair[0]
    if not (isinstance(a_q, torch.Tensor) and a_q.device.type == "npu" and a_q.dim() == 2):
        return False
    if not (isinstance(cos, torch.Tensor) and isinstance(sin, torch.Tensor)):
        return False
    if not (num_heads > 0 and head_dim > 0 and head_dim <= _MAX_HEAD_DIM and num_heads * head_dim <= _MAX_SEC):
        return False
    if not (cos.dim() == 2 and sin.shape == cos.shape and cos.shape[0] == a_q.shape[0]
            and 0 <= 2 * cos.shape[-1] <= head_dim and cos.device == a_q.device and sin.device == a_q.device):
        return False
    if bias is not None and not (isinstance(bias, torch.Tensor) and bias.numel() == 3 * num_heads * head_dim
                                 and bias.device == a_q.device):
        return False
    return True


def _from_accumulator(y, cos, sin, num_heads, head_dim):
    rows = y.shape[0]
    out = rope_qk_heads(y, cos, sin, num_heads, head_dim).to(torch.bfloat16).view(rows, 3, num_heads, head_dim)
    return tuple(t.contiguous() for t in out.unbind(1))


def qkv_rope_split(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim):
    """Compute MXFP8 QKV + bias + partial rotate-half RoPE; return contiguous BF16 ``(q, k, v)``.

    Each returned tensor has shape ``(rows, num_heads, head_dim)`` where ``rows = x_pair[0].shape[0]``.
    Always returns a 3-tuple (never ``None``).  Safe to capture in NPUGraph after warmup.
    """
    num_heads, head_dim = int(num_heads), int(head_dim)
    if num_heads <= 0 or head_dim <= 0:
        raise ValueError(f"mxfp8_qkv_rope_split: num_heads={num_heads} and head_dim={head_dim} must be positive")
    a_q, a_scales = x_pair
    if a_q.ndim != 2:
        raise ValueError(f"mxfp8_qkv_rope_split: expected 2-D input activation, got shape {tuple(a_q.shape)}")
    rows, k = a_q.shape
    expected_w_shape = (3 * num_heads * head_dim, k)
    if rows > 0 or weight_pair is not None:
        if (
            not (isinstance(weight_pair, (tuple, list)) and len(weight_pair) == 2)
            or not isinstance(weight_pair[0], torch.Tensor)
            or tuple(weight_pair[0].shape) != expected_w_shape
        ):
            got = (
                tuple(weight_pair[0].shape)
                if isinstance(weight_pair, (tuple, list))
                and len(weight_pair) == 2
                and isinstance(weight_pair[0], torch.Tensor)
                else type(weight_pair).__name__
            )
            raise ValueError(f"mxfp8_qkv_rope_split: weight shape must be {expected_w_shape}, got {got}")
    if rows == 0:
        return tuple(torch.empty((0, num_heads, head_dim), dtype=torch.bfloat16, device=a_q.device) for _ in range(3))

    can_fuse = _can_fuse(x_pair, weight_pair, bias, cos, sin, num_heads, head_dim)
    if can_fuse:
        a_qc = a_q.contiguous()
        a_mx = _mxfp8._unpack_swizzle(a_scales, rows, a_q.shape[1])
        y = _mxfp8._mx_matmul(a_qc, a_mx, weight_pair[0], weight_pair[1], None, output_dtype=torch.float32)
        packed = torch.empty((3, rows, num_heads, head_dim), dtype=torch.bfloat16, device=y.device)
        if bias is not None:
            bias_bf = (
                bias
                if bias.dtype == torch.bfloat16 and bias.is_contiguous()
                else _native.derived(
                    "mxfp8_qkv_bias_bf16",
                    bias,
                    lambda: bias.to(device=y.device, dtype=torch.bfloat16).contiguous(),
                )
            )
            has_bias = 1
        else:
            bias_bf = packed  # dummy BF16 pointer; kernel never reads bh when has_bias == 0
            has_bias = 0
        cos32 = cos if cos.dtype == torch.float32 and cos.is_contiguous() else cos.float().contiguous()
        sin32 = sin if sin.dtype == torch.float32 and sin.is_contiguous() else sin.float().contiguous()
        rot_half = cos.shape[-1]
        if _aot.launch(
            "qkv_rope_split_bf16",
            (packed.view(-1), y.view(-1), bias_bf.view(-1), cos32.view(-1), sin32.view(-1)),
            (rows, num_heads, head_dim, rot_half, has_bias),
        ):
            return packed.unbind(0)
        # Kernel entry disappeared after warmup-less dispatch: reuse y without recomputing matmul.
        y_bias = y if bias is None else y + bias.float().reshape(1, -1)
        return _from_accumulator(y_bias, cos, sin, num_heads, head_dim)

    # Non-NPU platforms (e.g. CPU reference execution of an MXFP8-quantized model) use pure PyTorch ops
    # only; _mx_matmul is the Ascend CANN path and must never run on non-NPU tensors.
    if a_q.device.type != "npu":
        y = reference_mx.dequantize(a_q, a_scales) @ reference_mx.dequantize(*weight_pair).t()
        if bias is not None:
            y = y + bias.float()
        return _from_accumulator(y, cos, sin, num_heads, head_dim)

    # NPU fallback when the fused kernel is outside its UB budgets or unavailable.
    y = _mxfp8._mx_matmul(
        a_q.contiguous(),
        _mxfp8._unpack_swizzle(a_scales, rows, a_q.shape[1]),
        *weight_pair,
        bias,
        output_dtype=torch.float32,
    )
    return _from_accumulator(y, cos, sin, num_heads, head_dim)


def fuse_qkv_bias_rope_kvcache(
    y: torch.Tensor,
    bias: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    num_heads: int,
    kv_heads: int,
    head_dim: int,
    *,
    bias_f32: torch.Tensor | None = None,
    start: int = 0,
    q_bnsd: bool = True,
    check_native: bool = False,
):
    """Fused BF16 QKV accumulator + optional FP32 bias + FP32 partial RoPE + KV-cache write."""
    rows = int(y.shape[0])
    num_heads, kv_heads, head_dim = int(num_heads), int(kv_heads), int(head_dim)
    start_int = int(start)
    q_dim, kv_dim = num_heads * head_dim, kv_heads * head_dim
    tot_dim = q_dim + 2 * kv_dim
    if cos.ndim == 0 or sin.ndim == 0 or cos.shape[-1] != sin.shape[-1]:
        raise ValueError(
            f"cos/sin must be >=1-D with matching last dim, got {tuple(cos.shape)} and {tuple(sin.shape)}"
        )
    rot_half = int(cos.shape[-1])
    has_bias = bias is not None or bias_f32 is not None
    can_fuse = (
        (not check_native or _native.enabled())
        and y.device.type == "npu"
        and y.dtype == torch.bfloat16
        and keys.ndim == 3
        and values.ndim == 3
        and keys.shape == values.shape
        and keys.shape[0] == kv_heads
        and keys.shape[2] == head_dim
        and keys.dtype == torch.bfloat16
        and values.dtype == torch.bfloat16
        and keys.device == y.device
        and values.device == y.device
        and cos.device == y.device
        and sin.device == y.device
        and (not has_bias or (
            bias_f32 is not None and bias_f32.device == y.device and bias_f32.numel() >= tot_dim
        ) or (
            bias is not None and bias.device == y.device and bias.numel() >= tot_dim
        ))
        and rows > 0
        and head_dim % 64 == 0
        and 64 <= head_dim <= 256
        and tot_dim <= 8192
        and rot_half % 8 == 0
        and 0 <= rot_half <= head_dim // 2
        and sin.shape[-1] == rot_half
        and cos.numel() >= rows * rot_half
        and sin.numel() >= rows * rot_half
        and 0 <= start_int
        and start_int + rows <= int(keys.shape[1])
        and keys.is_contiguous()
        and values.is_contiguous()
    )
    if can_fuse:
        q_out = torch.empty(
            (num_heads, rows, head_dim) if q_bnsd else (1, rows, num_heads, head_dim),
            dtype=torch.bfloat16,
            device=y.device,
        )
        c_arg = cos.reshape(-1, rot_half)[:rows].float().contiguous() if rot_half > 0 else cos.float().contiguous()
        s_arg = sin.reshape(-1, rot_half)[:rows].float().contiguous() if rot_half > 0 else sin.float().contiguous()
        if has_bias:
            b_arg = (
                bias_f32
                if bias_f32 is not None and bias_f32.is_contiguous()
                else (
                    _native.derived("mxfp8_qkv_bias_f32", bias_f32, lambda: bias_f32.contiguous())
                    if bias_f32 is not None
                    else (
                        bias
                        if bias.dtype == torch.float32 and bias.is_contiguous()
                        else _native.derived(
                            "mxfp8_qkv_bias_f32",
                            bias,
                            lambda: bias.to(device=y.device, dtype=torch.float32).contiguous(),
                        )
                    )
                )
            )
        else:
            b_arg = c_arg
        if _aot.launch(
            "mx_qkv_bias_rope_kvcache",
            (
                q_out.view(-1),
                keys.view(-1),
                values.view(-1),
                y.contiguous().view(-1),
                b_arg.view(-1),
                c_arg.view(-1),
                s_arg.view(-1),
            ),
            (rows, num_heads, kv_heads, head_dim, rot_half, int(keys.shape[1]), start_int, int(has_bias), int(q_bnsd)),
        ):
            if q_bnsd:
                return q_out.transpose(0, 1)[None], keys.transpose(0, 1)[None], values.transpose(0, 1)[None]
            return q_out

    if has_bias:
        b_add = bias_f32 if bias_f32 is not None else bias.to(device=y.device, dtype=torch.float32)
        y_work = y.float() + b_add
    else:
        y_work = y
    q_raw, k_raw, v_raw = y_work.split((q_dim, kv_dim, kv_dim), dim=-1)
    q_h = q_raw.view(rows, num_heads, head_dim).float()
    k_h = k_raw.view(rows, kv_heads, head_dim).float()
    v_h = v_raw.view(rows, kv_heads, head_dim).to(torch.bfloat16)
    if rot_half > 0:
        c_rows = cos.reshape(-1, cos.shape[-1])
        s_rows = sin.reshape(-1, sin.shape[-1])
        if c_rows.shape[0] < rows or s_rows.shape[0] < rows or c_rows.shape[1] < rot_half or s_rows.shape[1] < rot_half:
            raise ValueError(
                f"cos/sin tables too small for m={rows}, rot_half={rot_half}: "
                f"got cos {tuple(cos.shape)} and sin {tuple(sin.shape)}"
            )
        c = c_rows[:rows, :rot_half].to(device=y.device, dtype=torch.float32)[:, None, :]
        s = s_rows[:rows, :rot_half].to(device=y.device, dtype=torch.float32)[:, None, :]
        r = 2 * rot_half
        q_rot = torch.cat((q_h[..., :rot_half] * c - q_h[..., rot_half:r] * s,
                           q_h[..., rot_half:r] * c + q_h[..., :rot_half] * s, q_h[..., r:]), dim=-1)
        k_rot = torch.cat((k_h[..., :rot_half] * c - k_h[..., rot_half:r] * s,
                           k_h[..., rot_half:r] * c + k_h[..., :rot_half] * s, k_h[..., r:]), dim=-1)
        q_bf, k_bf = q_rot.to(torch.bfloat16), k_rot.to(torch.bfloat16)
    else:
        q_bf, k_bf = q_h.to(torch.bfloat16), k_h.to(torch.bfloat16)
    cap_k = int(keys.shape[1]) if keys.ndim >= 2 else -1
    cap_v = int(values.shape[1]) if values.ndim >= 2 else -1
    if start_int < 0 or cap_k < 0 or start_int + rows > cap_k or start_int + rows > cap_v:
        raise ValueError(
            f"KV cache write range [{start_int}, {start_int + rows}) out of bounds for capacities ({cap_k}, {cap_v})"
        )
    keys[:, start_int : start_int + rows, :].copy_(k_bf.transpose(0, 1))
    values[:, start_int : start_int + rows, :].copy_(v_h.transpose(0, 1))
    if q_bnsd:
        q_view = q_bf.transpose(0, 1).contiguous().transpose(0, 1)[None]
        return q_view, keys.transpose(0, 1)[None], values.transpose(0, 1)[None]
    return q_bf[None].contiguous()


def kvcache_bias_rope(
    x_pair,
    weight_pair,
    bias,
    cos,
    sin,
    keys,
    values,
    num_heads,
    kv_heads,
    head_dim,
    *,
    start: int = 0,
    q_bnsd: bool = True,
):
    """Fused MXFP8 QKV projection (with bias) + FP32 RoPE + KV-cache write (prefill & action).

    ``keys`` and ``values`` are contiguous ``[kv_heads, cap, head_dim]`` BF16 caches.
    When ``q_bnsd=True``, writes Q in BNSD storage and returns zero-copy BSND views
    ``(q_view, k_view, v_view)``; otherwise returns contiguous ``[1, rows, num_heads, head_dim]``.
    """
    a_q, a_scales = x_pair
    rows, k = a_q.shape
    if a_q.device.type == "npu":
        y = _mxfp8._mx_matmul(
            a_q.contiguous(),
            _mxfp8._unpack_swizzle(a_scales, rows, k),
            weight_pair[0],
            weight_pair[1],
            bias,
            output_dtype=torch.bfloat16,
        )
    else:
        yf = reference_mx.dequantize(a_q, a_scales) @ reference_mx.dequantize(*weight_pair).t()
        if bias is not None:
            yf = yf + bias.float()
        y = yf.to(torch.bfloat16)
    return fuse_qkv_bias_rope_kvcache(
        y, None, cos, sin, keys, values, num_heads, kv_heads, head_dim, start=start, q_bnsd=q_bnsd
    )
