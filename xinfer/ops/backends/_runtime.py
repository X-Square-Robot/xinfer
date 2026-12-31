"""Shared device runtime state (graph-owned scratch pools, carved slices, and derived weight caches).

Both ``cuda/_native.py`` and ``ascend/_native.py`` instantiate :class:`RuntimeState`
to manage per-stream scratch memory and owner-lifetime-bound derived weight caches
with thread safety, version tracking, and inference-tensor compatibility.
"""

from __future__ import annotations

from threading import Lock
import weakref

import torch


class Carver:
    """Hands out 256-byte aligned slices of one scratch buffer in order."""

    ALIGN = 256

    def __init__(self, buf: torch.Tensor):
        self.buf, self.off = buf, 0

    @classmethod
    def size(cls, *nbytes: int) -> int:
        return sum((b + cls.ALIGN - 1) // cls.ALIGN * cls.ALIGN for b in nbytes)

    def take(self, nbytes: int) -> torch.Tensor:
        piece = self.buf[self.off : self.off + nbytes]
        self.off += self.size(nbytes)
        return piece

    def tensor(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        count = 1
        for dim in shape:
            count *= dim
        return self.take(count * torch.empty((), dtype=dtype).element_size()).view(dtype).view(shape)


class RuntimeState:
    """Per-backend graph-safe scratch buffers and owner-keyed derived weight cache."""

    def __init__(self, kind: str):
        if kind not in ("cuda", "npu"):
            raise ValueError(f"RuntimeState kind must be 'cuda' or 'npu', got {kind!r}")
        self.kind = kind
        self._graph_label = "CUDA graph" if kind == "cuda" else "NPU graph"
        self._stream_attr = "cuda_stream" if kind == "cuda" else "npu_stream"
        self.scratch_cache: dict = {}
        self.retired: list = []
        self.derived_cache: dict = {}
        self._derived_lock = Lock()

    def _backend(self):
        if self.kind == "npu" and not hasattr(torch, "npu"):
            import torch_npu  # noqa: F401 - registers torch.npu
        return getattr(torch, self.kind)

    def capturing(self, device: torch.device) -> bool:
        """Whether the current stream of ``device`` is capturing a device graph."""
        backend = self._backend()
        if device.index is None or device.index == backend.current_device():
            return bool(backend.is_current_stream_capturing())
        with backend.device(device):
            return bool(backend.is_current_stream_capturing())

    def stream_handle(self, device: torch.device) -> int:
        """Return the raw stream handle for the current stream of ``device``."""
        backend = self._backend()
        return int(getattr(backend.current_stream(device), self._stream_attr))

    def scratch(
        self,
        name: str,
        nbytes: int,
        device: torch.device,
        zeroed: bool = False,
        *,
        cache: dict | None = None,
        retired: list | None = None,
        capturing_fn=None,
    ) -> torch.Tensor | None:
        """A uint8 buffer of at least ``nbytes`` for the current stream of ``device``; grows, never shrinks."""
        if nbytes == 0:
            return None
        scratch_map = self.scratch_cache if cache is None else cache
        retired_list = self.retired if retired is None else retired
        is_capturing = self.capturing if capturing_fn is None else capturing_fn
        key = (name, device.index, self.stream_handle(device))
        buf = scratch_map.get(key)
        if buf is None or buf.numel() < nbytes:
            if is_capturing(device):
                raise RuntimeError(
                    f"{name} needs {nbytes} scratch bytes on a stream that is capturing a {self._graph_label}; "
                    "run each shape once before capture"
                )
            if buf is not None and getattr(buf, "_in_graph", False):
                retired_list.append(buf)
            buf = (torch.zeros if zeroed else torch.empty)(max(int(nbytes), 4096), dtype=torch.uint8, device=device)
            scratch_map[key] = buf
        if not getattr(buf, "_in_graph", False) and is_capturing(device):
            buf._in_graph = True
        return buf

    def derived(
        self,
        what: str,
        weight: torch.Tensor,
        make,
        *,
        cache: dict | None = None,
        capturing_fn=None,
    ):
        """Cache an independent derived tensor for the lifetime of its source tensor owner."""
        derived_map = self.derived_cache if cache is None else cache
        is_capturing = self.capturing if capturing_fn is None else capturing_fn
        owner = weight if weight._base is None else weight._base
        version = None if owner.is_inference() else owner._version
        key = (
            what,
            weight.device,
            weight.dtype,
            id(owner),
            weight.data_ptr(),
            tuple(weight.shape),
            weight.stride(),
            version,
        )
        entry = derived_map.get(key)
        if entry is not None and entry[0]() is owner:
            return entry[1]
        with self._derived_lock:
            entry = derived_map.get(key)
            if entry is not None and entry[0]() is owner:
                return entry[1]
            if is_capturing(weight.device):
                raise RuntimeError(
                    f"the {what} form of a weight is built on its first call, which must not be inside "
                    f"a {self._graph_label} capture; retain its owner through warmup and capture"
                )
            result = make()

            def discard(reference):
                if derived_map.get(key, (None,))[0] is reference:
                    derived_map.pop(key, None)

            derived_map[key] = weakref.ref(owner, discard), result
            return result
