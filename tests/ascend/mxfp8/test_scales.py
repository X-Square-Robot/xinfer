"""Scale cache synchronization regressions for in-place MXFP8 scale updates."""

from __future__ import annotations

import torch

from xinfer.ops.backends.ascend import _mxfp8_scales as _mxfp8
from xinfer.ops.backends.ascend import _native


def test_mxfp8_prepare_weight_refreshes_after_raw_copy(monkeypatch):
    monkeypatch.setattr(_native, "_derived", {})
    monkeypatch.setattr(_native, "capturing", lambda device: False)
    rows, k = 8, 256
    w_q = torch.randint(0, 120, (rows, k), dtype=torch.uint8).to(torch.float8_e4m3fn)
    raw = torch.full((rows, k // 64, 2), 127, dtype=torch.uint8)
    scales = _mxfp8._wrap_scale(raw, rows, k)
    _, s_first = _mxfp8._prepare_weight(w_q, scales)
    raw.copy_(torch.full_like(raw, 129))
    _, s_second = _mxfp8._prepare_weight(w_q, scales)
    assert not torch.equal(s_first, s_second)
    assert torch.equal(s_second, raw.transpose(0, 1).contiguous())
