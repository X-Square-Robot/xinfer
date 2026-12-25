"""Opt-in hardware regressions for Ascend 950DT. Verify the selected provider before checking results."""

import pytest
import torch

from xinfer import ops
from xinfer.ops.reference import mxfp8
from xinfer.platforms import resolve_platform


@pytest.fixture(scope="module")
def ascend():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("no NPU available")
    platform = resolve_platform("npu")
    if platform.capabilities.arch != "ascend950dt9582":
        pytest.skip("requires Ascend 950DT")
    return ops.registry.build_table(platform)


def require_provider(table, name, expected):
    selected = table.selection(name).name
    if selected != expected:
        pytest.skip(f"{name} selected {selected}, requires {expected}")


def test_down_projection_cancels_across_split_boundaries(ascend):
    require_provider(ascend, "gemm_epilogue", "ascend:kernels")
    x = torch.ones(16, 11008, dtype=torch.bfloat16, device="npu")
    w = torch.zeros(2048, 11008, dtype=x.dtype, device=x.device)
    w[:, 0], w[:, 1], w[:, 2752] = 256, 1, -256
    out = ascend.gemm_epilogue(x, w)
    assert torch.equal(out.cpu(), torch.ones(16, 2048, dtype=x.dtype))


def test_split_scales_before_rounding(ascend):
    require_provider(ascend, "gemm_split", "ascend:kernels")
    x = torch.zeros(16, 2048, dtype=torch.bfloat16, device="npu")
    x[:, 0], x[:, 1] = 1, 1 / 256
    w = torch.ones(8224, 2048, dtype=x.dtype, device=x.device)
    scale = torch.full((16,), 1.5, dtype=torch.float32, device=x.device)
    left, right = ascend.gemm_split(x, w, 6144, row_scale=scale)
    expected = torch.full((16, 8224), (1 + 1 / 256) * 1.5, dtype=x.dtype)
    assert torch.equal(left.cpu(), expected[:, :6144])
    assert torch.equal(right.cpu(), expected[:, 6144:])


@pytest.mark.parametrize("share", [True, False])
def test_mxfp8_scales_and_inplace_update(ascend, share):
    for name in ("mxfp8_quantize", "mxfp8_gemm_epilogue"):
        require_provider(ascend, name, "ascend:torch_npu")
    x = torch.ones(128, 128, dtype=torch.bfloat16)
    x[:, 32:] = 1024
    q, scales = ascend.mxfp8_quantize(x.to("npu"), share_scale_128=share)
    ref_q, ref_scales = mxfp8.quantize(x, share_scale_128=share)
    assert torch.equal(q.view(torch.uint8).cpu(), ref_q.view(torch.uint8))
    assert torch.equal(scales.cpu(), ref_scales)
    weight = ascend.mxfp8_quantize(torch.ones_like(x, device="npu"), share_scale_128=share)
    before = ascend.mxfp8_gemm_epilogue((q, scales), weight).cpu()
    weight[1].copy_(weight[1] + 1)
    after = ascend.mxfp8_gemm_epilogue((q, scales), weight).cpu()
    assert torch.equal(before, x.float().sum(dim=1, keepdim=True).bfloat16().expand_as(x))
    assert torch.equal(after, 2 * before)
