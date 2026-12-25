"""The CUDA device's platform: discovery and JPEG decoding (NVIDIA's nvImageCodec)."""

from __future__ import annotations

from xinfer.platforms.cuda.jpeg import CudaJpegDecoder, _nvimgcodec_decoder
from xinfer.platforms.interface import Platform, PlatformCapabilities

__all__ = ["CudaJpegDecoder", "cuda_platform"]

# Compute capabilities with known deployment roles. Others are accepted as
# generic CUDA platforms; capability-specific kernels decide their own support.
_KNOWN_ARCH = {
    (12, 0): "sm120",  # RTX 5090
    (11, 0): "sm110",  # Jetson Thor
    (10, 0): "sm100",
    (9, 0): "sm90",
    (8, 0): "sm80",
}


def cuda_platform(device: str) -> Platform:
    """Describe a CUDA device from its properties.

    The architecture is ``sm<major><minor>``; graph capture and stream
    priorities follow the runtime range, unified memory follows ``is_integrated``, MPS
    availability is left undetermined, and device images need nvImageCodec (``CudaJpegDecoder``).

    Args:
        device: ``"cuda"`` (current device) or ``"cuda:N"``.

    Returns:
        A ``Platform`` named ``cuda-<arch>`` with device ``cuda:<index>``.
    """
    import torch

    index = torch.device(device).index
    if index is None:
        index = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    capability = (props.major, props.minor)
    arch = _KNOWN_ARCH.get(capability, f"sm{props.major}{props.minor}")
    with torch.cuda.device(index):
        least_priority, greatest_priority = torch.cuda.Stream.priority_range()
    capabilities = PlatformCapabilities(
        device_type="cuda",
        arch=arch,
        cudagraphs=True,
        stream_priorities=greatest_priority < least_priority,
        stream_priority_range=(greatest_priority, least_priority),
        unified_memory=bool(getattr(props, "is_integrated", False)),
        # MPS availability is a deployment property (daemon, driver); v1's
        # colocated layout does not use it, so it is left undetermined.
        multiprocess_service=None,
        sm_count=props.multi_processor_count,
        total_memory_bytes=props.total_memory,
        device_images=_nvimgcodec_decoder(index) is not None,
    )
    return Platform(name=f"cuda-{arch}", device=f"cuda:{index}", capabilities=capabilities)
