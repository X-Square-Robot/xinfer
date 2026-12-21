"""Unit tests for Ascend MXFP8 zero-copy scale wrapping and operator parity."""

from __future__ import annotations

import torch

from xinfer.observability.op_cost import _bytes
from xinfer.ops.backends.ascend import _mxfp8_scales as _mxfp8
from xinfer.ops.layout.mxfp8 import BLOCK, scale_elements, scale_offsets


def test_ascend_mx_scale_elides_internal_swizzle_and_lazily_materializes(monkeypatch):
    rows, k = 37, 192  # non-multiple of 128 rows and odd block pair count (6 blocks -> 3x2)
    blocks = k // BLOCK
    raw = torch.arange(rows * ((blocks + 1) // 2) * 2, dtype=torch.uint8).view(rows, (blocks + 1) // 2, 2)
    pack_calls = 0
    orig_pack = _mxfp8._pack_swizzle

    def counted_pack(*args):
        nonlocal pack_calls
        pack_calls += 1
        return orig_pack(*args)

    monkeypatch.setattr(_mxfp8, "_pack_swizzle", counted_pack)
    scale = _mxfp8._wrap_scale(raw, rows, k)
    assert tuple(scale.shape) == (scale_elements(rows, k),)
    assert scale.dtype == torch.uint8
    assert _bytes(scale) == scale_elements(rows, k)
    assert _mxfp8._unpack_swizzle(scale, rows, k) is raw
    assert pack_calls == 0

    expected = torch.zeros(scale_elements(rows, k), dtype=torch.uint8)
    raw_2d = raw.view(rows, -1)[:, :blocks]
    offsets = scale_offsets(rows, k, raw.device)[:, :blocks]
    expected[offsets.reshape(-1)] = raw_2d.reshape(-1)
    assert torch.equal(scale, expected)
    assert pack_calls == 1
    assert torch.equal(scale[:16], expected[:16])
    assert pack_calls == 1


def test_ascend_mxfp8_unpack_roundtrips_external_swizzled_scales():
    rows, k = 64, 160  # odd block count (5 blocks -> padded to 3x2)
    blocks = k // BLOCK
    raw_2d = torch.randint(110, 135, (rows, blocks), dtype=torch.uint8)
    swizzled = torch.zeros(scale_elements(rows, k), dtype=torch.uint8)
    swizzled[scale_offsets(rows, k, raw_2d.device)[:, :blocks].reshape(-1)] = raw_2d.reshape(-1)
    unpacked = _mxfp8._unpack_swizzle(swizzled, rows, k)
    assert tuple(unpacked.shape) == (rows, (blocks + 1) // 2, 2)
    assert torch.equal(unpacked.view(rows, -1)[:, :blocks], raw_2d)
