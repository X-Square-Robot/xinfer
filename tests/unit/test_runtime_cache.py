"""Unit tests for shared _runtime.py (Carver, RuntimeState.derived, and inference_mode caching)."""

from __future__ import annotations

import gc

import pytest
import torch

from xinfer.ops.backends._runtime import Carver, RuntimeState
from xinfer.ops.backends.ascend import _native as ascend_native
from xinfer.ops.backends.cuda import _native as cuda_native


def test_carver_alignment_and_slices():
    buf = torch.empty(Carver.size(10, 512), dtype=torch.uint8)
    carver = Carver(buf)
    t1 = carver.tensor((2, 2), torch.float32)  # 16 bytes -> padded to 256
    t2 = carver.tensor((4, 8), torch.bfloat16)  # 64 bytes -> padded to 256
    assert carver.off == 512
    assert t1.shape == (2, 2) and t1.dtype == torch.float32
    assert t2.shape == (4, 8) and t2.dtype == torch.bfloat16


def test_runtime_state_derived_caches_under_inference_mode_and_evicts_on_owner_drop():
    state = RuntimeState("npu")
    calls = []

    def _run():
        with torch.inference_mode():
            w = torch.randn(4, 8)
            assert w.is_inference()
            out1 = state.derived(
                "test_tag", w, lambda: calls.append(1) or w.t().contiguous(), capturing_fn=lambda _d: False
            )
            out2 = state.derived(
                "test_tag", w, lambda: calls.append(1) or w.t().contiguous(), capturing_fn=lambda _d: False
            )
            assert out1 is out2
            assert len(calls) == 1

    _run()
    gc.collect()
    assert state.derived_cache == {}


def test_runtime_state_rejects_invalid_kind_and_cold_capture():
    with pytest.raises(ValueError, match="RuntimeState kind"):
        RuntimeState("cpu")

    state = RuntimeState("cuda")
    w = torch.ones(4, 4)
    with pytest.raises(RuntimeError, match="CUDA graph capture"):
        state.derived("x", w, lambda: w.clone(), capturing_fn=lambda _d: True)
    assert hasattr(cuda_native, "Carver") and hasattr(ascend_native, "Carver")
    assert cuda_native._derived_lock is cuda_native._STATE._derived_lock
    assert ascend_native._derived_lock is ascend_native._STATE._derived_lock
