"""Default Ascend 950DT dataflow operator backend (``ascend:dataflow``)."""

from __future__ import annotations

import importlib
import sys
import types

from xinfer.ops.backends.ascend import _native
from xinfer.ops.registry import Contract

DATAFLOW_PRIORITY = 15  # > PRIORITY (10) of ascend:kernels / ascend:torch_npu
DATAFLOW_CONTRACT = Contract(numerics="tolerance", deterministic=True, graph_safe=True)

_DATAFLOW_LIB = (
    None
    if _native.NATIVE["requires"] is None
    else types.SimpleNamespace(__name__="dataflow")
)
DATAFLOW_NATIVE = dict(
    requires=_DATAFLOW_LIB,
    platforms=_native.NATIVE["platforms"],
    version=_native.NATIVE["version"],
)

_SUBMODULES = (
    ("xinfer.ops.backends.ascend.dataflow.norm", False),
    ("xinfer.ops.backends.ascend.dataflow.action_mlp", True),
    ("xinfer.ops.backends.ascend.dataflow.vision_prefill", True),
    ("xinfer.ops.backends.ascend.dataflow.hif8_blocks", True),
)


def _load_submodule(name: str, *, optional: bool) -> None:
    if name in sys.modules:
        importlib.reload(sys.modules[name])
        return
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as exc:
        missing = exc.name or ""
        if optional and (missing == name or name.startswith(missing + ".")):
            return
        raise


def register() -> None:
    """Import/reload available Ascend dataflow operator modules."""
    for mod_name, optional in _SUBMODULES:
        _load_submodule(mod_name, optional=optional)


register()
