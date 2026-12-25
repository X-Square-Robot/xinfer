"""NPU parity tests for the MXFP8 QKV+RoPE epilogue (FP32 accumulator, 1x128 scales)."""

from __future__ import annotations

import pytest
import torch

from xinfer.ops.backends.ascend import _aot
from xinfer.ops.backends.ascend.mxfp8 import ops as mx
from xinfer.ops.backends.ascend.mxfp8 import qkv_rope as mxfp8_qkv_rope
from xinfer.ops.reference import mxfp8 as reference


@pytest.fixture
def npu950():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    if "950" not in str(torch.npu.get_device_name(0)):
        pytest.skip("requires Ascend 950")
    return "npu:0"


@pytest.mark.parametrize("num_heads,head_dim,rot_half", [(1, 64, 32), (4, 64, 32), (8, 128, 64), (4, 128, 32)])
@pytest.mark.parametrize("rows", [8, 37])
def test_qkv_rope_epilogue_matches_reference(npu950, num_heads, head_dim, rot_half, rows):
    gen = torch.Generator().manual_seed(20261223 + num_heads * 7 + rows)
    k = 256
    out_cols = 3 * num_heads * head_dim
    x = torch.randn(rows, k, generator=gen).bfloat16()
    w = torch.randn(out_cols, k, generator=gen).bfloat16() * (k ** -0.5)
    bias = torch.randn(out_cols, generator=gen)
    cos = torch.randn(rows, rot_half, generator=gen).bfloat16()
    sin = torch.randn(rows, rot_half, generator=gen).bfloat16()

    xq = mx.quantize(x.to(npu950))
    wq = mx.quantize(w.to(npu950))
    got = mx.qkv_rope_epilogue(
        (xq[0], xq[1]), (wq[0], wq[1]), bias.to(npu950),
        cos.to(npu950), sin.to(npu950), num_heads, head_dim,
    )
    ref = reference.qkv_rope_epilogue(
        reference.quantize(x), reference.quantize(w), bias, cos, sin, num_heads, head_dim
    )
    torch.testing.assert_close(got.cpu(), ref, atol=0.1, rtol=0.1)


@pytest.mark.parametrize(
    "rows,num_heads,kv_heads,head_dim,rot_half,start,q_bnsd",
    [
        (65, 16, 2, 128, 64, 0, True),
        (16, 16, 2, 128, 64, 32, False),
        (13, 8, 2, 64, 32, 5, True),
    ],
)
def test_kvcache_bias_rope_parity(npu950, monkeypatch, rows, num_heads, kv_heads, head_dim, rot_half, start, q_bnsd):
    gen = torch.Generator().manual_seed(4200 + rows + head_dim + start)
    k_in = 256
    q_dim = num_heads * head_dim
    kv_dim = kv_heads * head_dim
    tot_dim = q_dim + 2 * kv_dim
    cap = start + rows + 16
    x = torch.randn(rows, k_in, generator=gen).bfloat16()
    w = torch.randn(tot_dim, k_in, generator=gen).bfloat16() * (k_in ** -0.5)
    bias = torch.randn(tot_dim, generator=gen)
    cos = torch.randn(rows, rot_half, generator=gen)
    sin = torch.randn(rows, rot_half, generator=gen)

    xq = mx.quantize(x.to(npu950))
    wq = mx.quantize(w.to(npu950))
    keys = torch.zeros((kv_heads, cap, head_dim), dtype=torch.bfloat16, device=npu950)
    values = torch.zeros_like(keys)

    called = []
    orig_launch = _aot.launch

    def spy(name, tensors, scalars):
        called.append(name)
        return orig_launch(name, tensors, scalars)

    monkeypatch.setattr(_aot, "launch", spy)
    out = mxfp8_qkv_rope.kvcache_bias_rope(
        xq,
        wq,
        bias.to(npu950),
        cos.to(npu950),
        sin.to(npu950),
        keys,
        values,
        num_heads,
        kv_heads,
        head_dim,
        start=start,
        q_bnsd=q_bnsd,
    )
    assert "mx_qkv_bias_rope_kvcache" in called

    # Reference from the exact same matmul BF16 output to isolate RoPE + KV-cache parity.
    y_bf = mx._mx_matmul(xq[0].contiguous(), mx._unpack_swizzle(xq[1], rows, k_in), wq[0], wq[1], bias.to(npu950))
    q_raw, k_raw, v_raw = y_bf.cpu().split((q_dim, kv_dim, kv_dim), dim=-1)
    q_h = q_raw.view(rows, num_heads, head_dim).float()
    k_h = k_raw.view(rows, kv_heads, head_dim).float()
    v_h = v_raw.view(rows, kv_heads, head_dim)
    c = cos[:, None, :]
    s = sin[:, None, :]
    q_ref = torch.cat(
        (q_h[..., :rot_half] * c - q_h[..., rot_half:] * s, q_h[..., rot_half:] * c + q_h[..., :rot_half] * s),
        dim=-1,
    ).to(torch.bfloat16)
    k_ref = torch.cat(
        (k_h[..., :rot_half] * c - k_h[..., rot_half:] * s, k_h[..., rot_half:] * c + k_h[..., :rot_half] * s),
        dim=-1,
    ).to(torch.bfloat16)

    q_got = out[0][0].cpu() if q_bnsd else out[0].cpu()
    torch.testing.assert_close(q_got, q_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(keys[:, start : start + rows, :].cpu(), k_ref.transpose(0, 1), atol=0.0, rtol=0.0)
    assert torch.equal(values[:, start : start + rows, :].cpu(), v_h.transpose(0, 1))
