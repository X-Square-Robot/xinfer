"""The Ascend device's platform: TorchNPU discovery and capability resolution.

CANN DVPP V2 JPEG decoding lives in ``xinfer.platforms.npu.jpeg`` behind the shared
``jpeg_decoder_for`` contract; ``npu_platform`` queries ``npu_device_images_available()``
from that module while keeping TorchNPU device, graph, and stream-priority discovery here.
"""

from __future__ import annotations

import re

import torch

from xinfer.platforms.devices import device_module_for
from xinfer.platforms.interface import Platform, PlatformCapabilities
from xinfer.platforms.npu.jpeg import NpuJpegDecoder, load_npu_media, npu_device_images_available

__all__ = [
    "NpuJpegDecoder",
    "load_npu_media",
    "npu_device_images_available",
    "npu_platform",
    "npu_stream_priority_range",
]


def npu_stream_priority_range(module, index):
    """A verifiable TorchNPU priority range, or None when the runtime cannot report it.

    Some TorchNPU releases accept the constructor argument but expose neither a working range query nor
    priority readback. Constructor acceptance alone cannot establish that the runtime honors priorities.
    """
    with module.device(index):
        stream = module.current_stream(index)
        try:
            least, greatest = module.Stream.priority_range()
            current = stream.priority
        except (AttributeError, NotImplementedError, RuntimeError):
            return None
    if (any(isinstance(value, bool) or not isinstance(value, int) for value in (least, greatest, current))
            or not greatest <= current <= least or not greatest <= 0 <= least or greatest == least):
        return None
    return greatest, least


def npu_platform(device: str) -> Platform:
    """Resolve an explicit Ascend device and its supported runtime features."""
    try:
        module = device_module_for(device)
    except ImportError as exc:
        raise RuntimeError(f"device {device!r} requires TorchNPU and its matching CANN runtime") from exc
    if not module.is_available():
        raise RuntimeError(f"device {device!r} requested but no NPU is available")

    index = torch.device(device).index
    if index is None:
        index = module.current_device()
    count = module.device_count()
    if not 0 <= index < count:
        raise ValueError(f"NPU device index {index} is out of range for {count} visible cards")
    props = module.get_device_properties(index)
    name = str(getattr(props, "name", "") or "Ascend")
    arch = re.sub(r"[^a-z0-9]", "", name.lower()) or "ascend"
    memory = getattr(props, "total_memory", None)
    graphs = all(callable(getattr(module, name, None)) for name in ("NPUGraph", "graph", "graph_pool_handle"))
    priority_range = npu_stream_priority_range(module, index)
    return Platform(
        # The platform is named after its hardware and backend (``ascend``), as ``cuda-<arch>`` is on the other
        # side; the torch device below stays ``npu:N``. The vendor's own name already starts with "ascend"
        # (``ascend950dt9582``), so the family prefix is dropped instead of yielding ``ascend-ascend950dt9582``.
        # docs/design.md §3.1 gives the rule.
        name=f"ascend-{arch.removeprefix('ascend')}",
        device=f"npu:{index}",
        capabilities=PlatformCapabilities(
            device_type="ascend",
            arch=arch,
            cudagraphs=graphs,
            stream_priorities=priority_range is not None,
            stream_priority_range=priority_range,
            unified_memory=False,
            multiprocess_service=None,
            sm_count=getattr(props, "cube_core_num", None) or getattr(props, "multi_processor_count", None),
            total_memory_bytes=int(memory) if memory is not None else None,
            device_images=npu_device_images_available(),
        ),
    )
