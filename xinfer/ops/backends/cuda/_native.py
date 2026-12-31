"""The native kernel library of the CUDA backend and the memory its kernels need.

``xinfer_kernels.so`` is built from ``src/`` with CMake (docs/kernels.md) and loaded through TVM-FFI: ``lib`` is the
loaded module, or None when it was not built, ``tvm_ffi`` is not installed or ``XINFER_KERNELS=0``; the operators
registered with ``NATIVE`` then run on other implementations, at the end their torch references.
``XINFER_KERNELS_LIBRARY`` names a library built elsewhere from the same sources.

Buffers: scratch memory per (device, stream) and tensors derived once from a weight. A CUDA graph keeps the
addresses it captured, so a buffer never moves once a graph may point at it: growing one while its stream captures
is an error (run each shape once before capturing), and an outgrown buffer that a graph used is kept alive.
"""

from __future__ import annotations

import hashlib
import logging
import os
import types
from pathlib import Path

import torch

from xinfer.ops.backends._runtime import Carver as Carver, RuntimeState
from xinfer.ops.layout import mxfp8 as mxfp8_layout

logger = logging.getLogger(__name__)

ENV = "XINFER_KERNELS_LIBRARY"


def _load():
    """``(module, path)`` of the kernel library, or ``(None, None)`` (the reason is logged).

    Raises:
        FileNotFoundError: ``$XINFER_KERNELS_LIBRARY`` does not exist.
    """
    if os.environ.get("XINFER_KERNELS", "1") == "0":
        return None, None
    explicit = os.environ.get(ENV)
    path = Path(explicit) if explicit else Path(__file__).with_name("xinfer_kernels.so")
    if not path.exists():
        if explicit:
            raise FileNotFoundError(f"{ENV}={explicit} does not exist")
        logger.info("the CUDA kernel library is not built (%s): docs/kernels.md", path)
        return None, None
    try:
        import tvm_ffi
    except ImportError:
        logger.info("the CUDA kernel library needs the apache-tvm-ffi package: docs/kernels.md")
        return None, None
    return tvm_ffi.load_module(str(path)), str(path.resolve())


lib, LIBRARY_PATH = _load()
# Architectures the library was built for, e.g. (120,): kernels of other architectures are not in it. A library of
# another device family (it reports no compute capability) registers nothing here.
BUILD_ARCHS = () if lib is None else tuple(int(a) for a in str(lib.build_target_archs()).split(",") if a.isdigit())
if not BUILD_ARCHS:
    lib = None
# ``register`` arguments of every operator that calls the library
NATIVE = dict(requires=None, platforms=(), version=None)
if lib is not None:
    _digest = hashlib.sha256(Path(LIBRARY_PATH).read_bytes()).hexdigest()
    NATIVE = dict(requires=types.SimpleNamespace(__name__="kernels"), platforms=tuple(f"sm{a}" for a in BUILD_ARCHS),
                  version=f"xinfer_kernels.so sha256:{_digest[:12]}")

_arch = {}


def arch(device) -> int:
    """Compute capability of ``device`` as an integer (12.0 -> 120)."""
    index = torch.cuda.current_device() if device.index is None else device.index
    if index not in _arch:
        major, minor = torch.cuda.get_device_capability(index)
        _arch[index] = major * 10 + minor
    return _arch[index]


# GEMM kernels of an architecture: operation -> classes with ``arch``, ``takes(call)`` and ``run(call, out)``, asked
# in order (gemm.py; the classes are in gemm_sm<arch>.py).
KERNELS = {"gemm": [], "gemm_glu": [], "qkv_proj_rope": [], "fused_mlp": []}


def kernel(op, arch):
    """Class decorator: list a kernel of ``op`` for GPUs of compute capability ``arch``."""

    def add(cls):
        cls.arch = arch
        if arch in BUILD_ARCHS:
            KERNELS[op].append(cls)
        return cls

    return add


def empty_mxfp8(rows, columns, device):
    """An uninitialized MXFP8 pair ``(E4M3 values [rows, columns], uint8 scales)``."""
    return (torch.empty((rows, columns), dtype=torch.float8_e4m3fn, device=device),
            torch.empty(mxfp8_layout.scale_elements(rows, columns), dtype=torch.uint8, device=device))


_STATE = RuntimeState("cuda")
_scratch = _STATE.scratch_cache  # (name, device index, stream) -> uint8 tensor
_retired = _STATE.retired  # outgrown buffers a captured graph may still point at
_derived = _STATE.derived_cache  # weight identity and layout -> (weak owner, derived tensor)
_derived_lock = _STATE._derived_lock


def capturing(device) -> bool:
    """Whether the current stream of ``device`` is capturing a CUDA graph."""
    return _STATE.capturing(device)


def scratch(name, nbytes, device, zeroed=False):
    """A uint8 buffer of at least ``nbytes`` for the current stream of ``device``; grows, never shrinks.

    ``zeroed``: cleared when allocated, for kernels that leave their flags zeroed.
    """
    return _STATE.scratch(name, nbytes, device, zeroed=zeroed, cache=_scratch, retired=_retired, capturing_fn=capturing)


def derived(what, weight, make):
    """``make()``, computed once per weight and dropped when the tensor that owns the weight's memory is freed
    (a later tensor at the same address never gets another weight's result)."""
    return _STATE.derived(what, weight, make, cache=_derived, capturing_fn=capturing)
