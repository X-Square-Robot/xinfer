"""Batch JPEG decoding with NVIDIA nvImageCodec on a dedicated CUDA stream."""

from __future__ import annotations

from collections import Counter
import functools


_MAX_FREE_PER_SHAPE = 64
_SOF_MARKERS = frozenset((0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF))


def _jpeg_hw(buf: memoryview) -> tuple[int, int] | None:
    """Parse ``(height, width)`` from a JPEG bitstream's SOF header in O(header) without decoding."""
    if buf.ndim != 1 or buf.format != "B":
        return None
    n = len(buf)
    if n < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return None
    i = 2
    while i + 3 < n:
        if buf[i] != 0xFF:
            return None
        while i < n and buf[i] == 0xFF:
            i += 1
        if i >= n:
            return None
        marker = buf[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        if i + 2 > n:
            return None
        seg_len = (buf[i] << 8) | buf[i + 1]
        if seg_len < 2 or i + seg_len > n:
            return None
        if marker in _SOF_MARKERS:
            if seg_len >= 7:
                return ((buf[i + 3] << 8) | buf[i + 4], (buf[i + 5] << 8) | buf[i + 6])
            return None
        if marker == 0xDA:  # Start of Scan
            return None
        i += seg_len
    return None


def _image_hw(image) -> tuple[int, int] | None:
    shape = getattr(image, "shape", None)
    if shape is not None and len(shape) >= 2:
        return (int(shape[0]), int(shape[1]))
    return None


@functools.lru_cache(maxsize=None)
def _nvimgcodec_decoder(index: int, max_num_cpu_threads: int = 2):
    """NVIDIA's nvImageCodec decoder for CUDA device ``index`` and its sRGB decode parameters, one per device; None
    where nvImageCodec is not installed or has no decoder for the device (the capability ``device_images``).

    Two host threads let nvJPEG process multiple camera views during hybrid decoding. Bounding their number also
    avoids a spinning thread per visible core in containers with a CPU quota. Decoding at platform
    resolution left every later CUDA graph replay of the process slower (on an RTX 5090, up to 1 ms per WALL-OSS-0.5
    request).
    """
    try:
        from nvidia import nvimgcodec

        return (nvimgcodec.Decoder(device_id=index, max_num_cpu_threads=int(max_num_cpu_threads)),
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

    def __init__(self, device, *, max_num_cpu_threads: int = 2):
        import torch

        threads = max(1, int(max_num_cpu_threads))
        decoder = _nvimgcodec_decoder(device.index, threads)
        if decoder is None and threads != 2:
            decoder = _nvimgcodec_decoder(device.index, 2)
        if decoder is None:
            raise RuntimeError(f'DeviceImage inputs (image_preprocess_device "gpu") need NVIDIA\'s nvImageCodec for '
                               f"{device} (pip install xinfer[gpu-image])")
        self.device = device
        self._decoder, self._params = decoder
        self._stream = torch.cuda.Stream(self.device)
        self._copying = []  # (event after the copy, images) of earlier calls
        self._free = []  # unshaped/stub images whose copy has completed
        self._free_by_hw: dict[tuple[int, int], list] = {}  # (H, W) -> reusable decoded nvImageCodec buffers

    def __call__(self, jpegs):
        import torch

        # If querying one event fails, no earlier image should end up in both lists.
        ready = [event.query() for event, _ in self._copying]
        previous = self._copying
        self._copying = [entry for entry, done in zip(previous, ready) if not done]
        by_hw = getattr(self, "_free_by_hw", None)
        if by_hw is None:
            by_hw = {}
            self._free_by_hw = by_hw
        for (_, images), done in zip(previous, ready):
            if done:
                for image in images:
                    hw = _image_hw(image)
                    if hw is None:
                        self._free.append(image)
                    else:
                        bucket = by_hw.setdefault(hw, [])
                        if len(bucket) < _MAX_FREE_PER_SHAPE:
                            bucket.append(image)
        if not jpegs:
            return []
        arrays = [jpeg.numpy() for jpeg in jpegs]
        reuse = {}
        if by_hw:
            hws = [_jpeg_hw(memoryview(arr)) for arr in arrays]
            if all(hw is not None for hw in hws):
                needed = Counter(hws)
                if all(len(by_hw.get(hw, ())) >= cnt for hw, cnt in needed.items()):
                    reuse["images"] = [by_hw[hw].pop() for hw in hws]
        if "images" not in reuse and len(self._free) >= len(jpegs):
            reuse["images"], self._free = self._free[:len(jpegs)], self._free[len(jpegs):]
        current = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self._stream):
            images = self._decoder.decode(arrays, params=self._params,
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
        by_hw = getattr(self, "_free_by_hw", None)
        if by_hw is not None:
            by_hw.clear()
