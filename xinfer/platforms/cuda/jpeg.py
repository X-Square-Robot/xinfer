"""Batch JPEG decoding with NVIDIA nvImageCodec on a dedicated CUDA stream."""

from __future__ import annotations

import functools


@functools.lru_cache(maxsize=None)
def _nvimgcodec_decoder(index: int):
    """NVIDIA's nvImageCodec decoder for CUDA device ``index`` and its sRGB decode parameters, one per device; None
    where nvImageCodec is not installed or has no decoder for the device (the capability ``device_images``).

    Two host threads let nvJPEG process multiple camera views during hybrid decoding. Bounding their number also
    avoids a spinning thread per visible core in containers with a CPU quota. Decoding at platform
    resolution left every later CUDA graph replay of the process slower (on an RTX 5090, up to 1 ms per WALL-OSS-0.5
    request).
    """
    try:
        from nvidia import nvimgcodec

        return (nvimgcodec.Decoder(device_id=index, max_num_cpu_threads=2),
                nvimgcodec.DecodeParams(color_spec=nvimgcodec.ColorSpec.SRGB))
    except (ImportError, OSError, RuntimeError):  # not installed, or no decoder for this device
        return None


class CudaJpegDecoder:
    """Batch JPEG decode with NVIDIA's nvImageCodec (``nvidia-nvimgcodec-cu13``), ordered before work on the caller's
    current stream. It decodes on the GPU's JPEG engine where there is one (NVJPG: RTX 5090, Jetson Thor).

    The decoded images are nvImageCodec's memory. The decoder copies them into tensors on its own stream, keeps them
    until an event after that copy has completed, and then decodes into them again instead of allocating new ones; the
    caller never waits. Called from one thread only (the engine's device-image thread).
    """

    def __init__(self, device):
        import torch

        decoder = _nvimgcodec_decoder(device.index)
        if decoder is None:
            raise RuntimeError(f'DeviceImage inputs (image_preprocess_device "gpu") need NVIDIA\'s nvImageCodec for '
                               f"{device} (pip install xinfer[gpu-image])")
        self.device = device
        self._decoder, self._params = decoder
        self._stream = torch.cuda.Stream(self.device)
        self._copying = []  # (event after the copy, images) of earlier calls
        self._free = []  # images whose copy has completed

    def __call__(self, jpegs):
        import torch

        # If querying one event fails, no earlier image should end up in both lists.
        ready = [event.query() for event, _ in self._copying]
        previous = self._copying
        self._copying = [entry for entry, done in zip(previous, ready) if not done]
        for (_, images), done in zip(previous, ready):
            if done:
                self._free.extend(images)
        reuse = {}
        if len(self._free) >= len(jpegs):
            reuse["images"], self._free = self._free[:len(jpegs)], self._free[len(jpegs):]
        current = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self._stream):
            images = self._decoder.decode([jpeg.numpy() for jpeg in jpegs], params=self._params,
                                          cuda_stream=self._stream.cuda_stream, **reuse)
            if any(image is None for image in images):
                raise RuntimeError("nvImageCodec could not decode a JPEG view")
            views = [torch.as_tensor(image, device=self.device).permute(2, 0, 1).clone(
                memory_format=torch.contiguous_format) for image in images]
            copied = torch.cuda.Event()
            copied.record(self._stream)
        self._copying.append((copied, images))
        current.wait_stream(self._stream)
        for view in views:
            view.record_stream(current)
        return views

    def close(self) -> None:
        """Drop the kept images; the nvImageCodec decoder itself is shared per device."""
        self._copying, self._free = [], []
