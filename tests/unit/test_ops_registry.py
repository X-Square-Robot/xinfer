from types import SimpleNamespace

import pytest
import torch

from xinfer import ops
from xinfer.ops import Contract, OpRegistry, OpSpec, use_ops
from xinfer.ops.registry import current_dispatch_table
from xinfer.platforms.interface import Platform, PlatformCapabilities


def _platform(name="cuda-sm120", arch="sm120", device_type="cuda"):
    capabilities = PlatformCapabilities(device_type, arch, True, True, False, None, 170, 32 << 30)
    return Platform(name, f"{device_type}:0" if device_type == "cuda" else "cpu", capabilities)


def _registry():
    reg = OpRegistry()
    reg.define(OpSpec("double", "double(x)", lambda x: x * 2))
    return reg


TOL = Contract(numerics="tolerance")


def test_reference_is_default():
    table = _registry().build_table(_platform())
    assert table.selection("double").backend == "reference"
    assert table.double(3) == 6


def test_highest_priority_supported_backend_wins():
    reg = _registry()
    reg.add("double", lambda x: "fast", backend="fast", contract=TOL, platforms=("sm120",), priority=1)
    reg.add("double", lambda x: "thor", backend="thor", contract=TOL, platforms=("sm110",), priority=5)
    assert reg.build_table(_platform()).double(1) == "fast"
    assert reg.build_table(_platform("cuda-sm110", "sm110")).double(1) == "thor"
    assert reg.build_table(_platform("cpu", None, "cpu")).double(1) == 2


BACKEND = """
from types import SimpleNamespace

from xinfer.ops import register

fast = SimpleNamespace(__name__="fast", __version__="2.0")  # an imported kernel library
missing = None  # a kernel library that did not import


@register("double", backend="cuda", requires=fast, platforms=("sm120",), priority=7, deterministic=False)
def double(x):
    return "fast"


@register("double", backend="cuda", requires=missing)
def double_missing(x):
    return "missing"


@register("double", backend="cuda", priority=1)
def double_plain(x):
    return "plain"


@register("triple", backend="cuda", requires=fast)
def triple(x):
    return "fast triple"
"""


@pytest.fixture
def cuda_ops(tmp_path, monkeypatch):
    """A fresh process-wide registry that defines ``double``, and an importable backend module ``cuda_ops``."""
    import importlib
    import sys

    reg = _registry()
    registry_module = importlib.import_module("xinfer.ops.registry")
    monkeypatch.setattr(registry_module, "registry", reg)
    # This fixture defines only double/triple; real backend operators belong to
    # the production registry, regardless of which tests imported them first.
    monkeypatch.setattr(registry_module, "BUILTIN_MODULES", ())
    (tmp_path / "cuda_ops.py").write_text(BACKEND)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield reg
    sys.modules.pop("cuda_ops", None)


def test_importing_a_backend_module_registers_its_implementations(cuda_ops):
    import importlib

    reg = cuda_ops
    with pytest.raises(KeyError, match="triple"):  # an operator the registry does not define
        importlib.import_module("cuda_ops")
    reg.define(OpSpec("triple", "triple(x)", lambda x: x * 3))
    importlib.import_module("cuda_ops")
    assert [i.name for i in reg.implementations("double")] == ["reference", "cuda:fast", "cuda"]  # not "missing"
    double = reg.implementations("double")[1]
    assert (double.platforms, double.priority, double.version) == (("sm120",), 7, "fast 2.0")
    assert double.contract == Contract(numerics="tolerance", deterministic=False)
    assert reg.implementations("double")[2].platforms == ("cuda",)  # by default the backend's device type
    assert reg.build_table(_platform()).double(1) == "fast"
    assert reg.build_table(_platform("cuda-sm110", "sm110")).double(1) == "plain"
    assert reg.build_table(_platform("cpu", None, "cpu")).double(1) == 2
    assert reg.build_table(_platform(), backends={"double": "cuda"}).double(1) == "fast"  # the highest priority
    assert reg.build_table(_platform(), backends={"double": "fast"}).double(1) == "fast"
    with pytest.raises(RuntimeError, match="does not support"):
        reg.build_table(_platform(), backends={"double": "cuda:missing"})
    assert [row["library"] for row in reg.build_table(_platform()).report()] == ["fast", "fast"]
    importlib.reload(importlib.import_module("cuda_ops"))  # importing again replaces the implementations
    assert [i.name for i in reg.implementations("double")] == ["reference", "cuda:fast", "cuda"]


def test_load_plugins_imports_the_built_in_modules_and_the_entry_points(cuda_ops, monkeypatch):
    """``XINFER_<NAME>=0`` skips an entry point without importing it."""
    import importlib
    import importlib.metadata

    reg = cuda_ops
    reg.define(OpSpec("triple", "triple(x)", lambda x: x * 3))
    monkeypatch.setattr(importlib.import_module("xinfer.ops.registry"), "BUILTIN_MODULES", ())
    loads = []
    entries = [SimpleNamespace(name=name, load=lambda name=name: loads.append(name) or importlib.import_module(name))
               for name in ("cuda_ops", "skipped")]
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: entries if group == "xinfer.ops" else [])
    monkeypatch.setenv("XINFER_SKIPPED", "0")
    monkeypatch.delenv("XINFER_CUDA_OPS", raising=False)
    assert reg.load_plugins() == ["cuda:fast", "cuda"]
    assert loads == ["cuda_ops"]  # "skipped" was not imported
    assert reg.load_plugins() == []  # once per registry


def test_the_process_wide_registry_loads_the_plugins_before_it_selects(cuda_ops, monkeypatch):
    loaded = []
    monkeypatch.setattr(cuda_ops, "load_plugins", lambda: loaded.append(True))
    cuda_ops.build_table(_platform())
    assert loaded == [True]
    other = _registry()
    monkeypatch.setattr(other, "load_plugins", lambda: loaded.append(False))
    other.build_table(_platform())
    assert loaded == [True]


def test_legacy_attention_plugin_loads_before_cpu_platform_filter(tmp_path, monkeypatch):
    import importlib
    import importlib.metadata
    import sys

    module_name = "legacy_attention_plugin"
    (tmp_path / f"{module_name}.py").write_text(
        """from xinfer.ops import register

@register("causal_attention", backend="legacy-attention", platforms=("cuda",))
def causal_attention(q, k, v, *, scale=None):
    return q

@register("prefix_kvcache_attention", backend="legacy-attention", platforms=("cuda",))
def prefix_kvcache_attention(q, k_cache, v_cache, prefix_len, new_pos, *, flash_mask=None, scale=None):
    return q.flatten(-2)
"""
    )
    distribution_path = tmp_path / "legacy_attention_plugin-1.0.dist-info"
    distribution_path.mkdir()
    (distribution_path / "entry_points.txt").write_text(f"[xinfer.ops]\nlegacy_attention_plugin = {module_name}\n")
    distribution = importlib.metadata.Distribution.at(distribution_path)
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group: distribution.entry_points.select(group=group))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv("XINFER_LEGACY_ATTENTION_PLUGIN", raising=False)

    reg = OpRegistry()
    names = ("causal_attention", "prefix_kvcache_attention")
    for name in names:
        reg.define(ops.registry.spec(name))
    registry_module = importlib.import_module("xinfer.ops.registry")
    monkeypatch.setattr(registry_module, "registry", reg)
    monkeypatch.setattr(registry_module, "BUILTIN_MODULES", ())

    try:
        cpu = reg.build_table(_platform("cpu", None, "cpu"))
        cuda = reg.build_table(_platform())
        assert module_name in sys.modules
        assert [cpu.selection(name).backend for name in names] == ["reference", "reference"]
        assert [cuda.selection(name).backend for name in names] == ["legacy-attention", "legacy-attention"]
    finally:
        sys.modules.pop(module_name, None)


def test_an_implementation_takes_the_parameters_of_its_reference():
    with pytest.raises(TypeError, match=r"fast implements 'double' with parameters \['y'\], the reference takes"):
        _registry().add("double", lambda y: y, backend="fast", contract=TOL)


def test_reference_only_and_pinned_backends():
    reg = _registry()
    reg.add("double", lambda x: "fast", backend="fast", contract=TOL, platforms=("sm120",), priority=1)
    assert reg.build_table(_platform(), reference_only=True).double(1) == 2
    assert reg.build_table(_platform(), backends={"double": "fast"}).double(1) == "fast"
    with pytest.raises(RuntimeError, match="does not support"):
        reg.build_table(_platform("cuda-sm110", "sm110"), backends={"double": "fast"})
    with pytest.raises(KeyError):
        reg.build_table(_platform(), backends={"nope": "fast"})


def test_backends_must_declare_their_numerics():
    reg = _registry()
    with pytest.raises(ValueError, match="bitwise, tolerance or unqualified"):
        reg.add("double", lambda x: x, backend="x", contract=Contract())
    with pytest.raises(ValueError, match="numerics"):
        Contract(numerics="close enough")
    reg.add("double", lambda x: x, backend="x", contract=TOL)
    with pytest.raises(ValueError, match="already registered"):
        reg.add("double", lambda x: x, backend="x", contract=TOL)


def test_report_lists_selection_and_contract():
    rows = _registry().build_table(_platform()).report()
    assert rows == [
        dict(op="double", backend="reference", library=None, version=None, numerics="reference",
             deterministic=True, graph_safe=True)
    ]


def test_active_table_is_scoped():
    table = _registry().build_table(_platform())
    with pytest.raises(RuntimeError, match="no active op table"):
        ops.active_ops()
    with use_ops(table):
        assert ops.active_ops() is table
    with pytest.raises(RuntimeError):
        ops.active_ops()


def test_builtin_reference_ops():
    x = torch.randn(2, 4, 8, 16)
    table = ops.registry.build_table(_platform("cpu", None, "cpu"))
    w = torch.full((16,), 2.0)
    torch.testing.assert_close(table.rms_norm(x, w, 1e-6), 2 * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6))
    # One rounding: BF16 input, FP32 weight -> scale in FP32, round once.
    xb, wf = x.bfloat16(), torch.randn(16)
    n = xb.float() * torch.rsqrt(xb.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.equal(table.rms_norm(xb, wf, 1e-6), (wf * n).bfloat16())
    # Grouped-query attention equals attention with explicitly repeated K/V.
    q, k, v = torch.randn(1, 4, 5, 8), torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8)
    expect = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), scale=0.5)
    torch.testing.assert_close(ops.reference.attention(q, k, v, scale=0.5), expect)  # used by the attention references


def test_varlen_attention_isolates_segments():
    torch.manual_seed(0)
    q, k, v = (torch.randn(7, 2, 8) for _ in range(3))
    cu_seqlens = torch.tensor([0, 3, 7])
    out = ops.reference.varlen_attention(q, k, v, cu_seqlens, scale=0.3)
    first = ops.reference.varlen_attention(q[:3], k[:3], v[:3], torch.tensor([0, 3]), scale=0.3)
    torch.testing.assert_close(out[:3], first)
    # Changing the second segment does not change the first.
    k2 = k.clone()
    k2[3:] += 1
    torch.testing.assert_close(ops.reference.varlen_attention(q, k2, v, cu_seqlens, scale=0.3)[:3], out[:3])


def test_slow_fallbacks_warn_on_cuda_only(caplog):
    references = OpRegistry()  # the operators without backends, whatever the process has loaded
    for name in ops.registry.names():
        references.define(ops.registry.spec(name))
    table = references.build_table(_platform())  # every operator on its reference
    # linear and silu have plain references; gemm_epilogue and qkv_rope_kvcache stand in for backend kernels
    stage_ops = {"prefill": ("gemm_epilogue", "linear"), "action": ("gemm_epilogue", "qkv_rope_kvcache", "silu")}
    with caplog.at_level("WARNING", logger="xinfer.ops"):
        assert ops.warn_slow_fallbacks("tiny", table, stage_ops, "cpu") == []
        assert not caplog.records
        # "rpu:0" is a platform device string, not a torch device; it must not be parsed.
        assert ops.warn_slow_fallbacks("tiny", table, stage_ops, "rpu:0") == []
        assert not caplog.records
        assert ops.warn_slow_fallbacks("tiny", table, stage_ops, "cuda") == ["gemm_epilogue", "qkv_rope_kvcache"]
    assert "tiny: 2 operators have no fast kernel loaded" in caplog.text and "docs/kernels.md" in caplog.text


def test_slow_fallbacks_fail_in_strict_mode(monkeypatch):
    references = OpRegistry()
    for name in ops.registry.names():
        references.define(ops.registry.spec(name))
    table = references.build_table(_platform())
    monkeypatch.setenv("XINFER_OPS_STRICT", "1")
    with pytest.raises(RuntimeError, match="XINFER_OPS_STRICT"):
        ops.warn_slow_fallbacks("tiny", table, {"action": ("gemm_epilogue",)}, "cuda")
    assert ops.warn_slow_fallbacks("tiny", table, {"action": ("gemm_epilogue",)}, "cpu") == []


def test_cuda_checks_composed_references_when_the_kernel_library_is_absent():
    catalog = OpRegistry()
    names = ("linear", "flow_input_embed", "qkv_norm_split", "nvfp4_gemm_epilogue", "mxfp8_layer_norm_quantize")
    for name in names:
        catalog.define(ops.registry.spec(name))
    table = catalog.build_table(_platform())
    assert ops.warn_slow_fallbacks("tiny", table, {"stage": names}, "cuda") == sorted(names[1:])


@pytest.fixture
def prepared_registry():
    reg = OpRegistry()
    reg.define(OpSpec("prepare", "prepare(context, *, tensors) -> Operation"))
    assert reg.implementations("prepare") == ()

    def prepare(context, *, tensors):
        return context, tensors

    reg.add("prepare", prepare, backend="rpu", platforms=("rpu",),
            contract=Contract(numerics="unqualified", graph_safe=False))
    return reg


def test_prepared_operator_selects_backend_factory_without_a_reference(prepared_registry):
    table = prepared_registry.build_table(_platform("rpu", None, "rpu"))
    context, tensors = object(), {"out": object()}
    selected_context, selected_tensors = table.prepare(context, tensors=tensors)
    assert selected_context is context and selected_tensors is tensors
    assert table.report() == [dict(op="prepare", backend="rpu", library=None, version=None,
                                   numerics="unqualified", deterministic=True, graph_safe=False)]


def test_operators_without_platform_candidates_are_omitted(prepared_registry):
    prepared_registry.define(OpSpec("unavailable", "unavailable()"))
    table = prepared_registry.build_table(_platform("cpu", None, "cpu"), reference_only=True)
    assert table.report() == []
    with pytest.raises(AttributeError, match="not in this op table"):
        table.prepare


def test_reference_only_rejects_supported_prepared_operator_but_pin_takes_precedence(prepared_registry):
    platform = _platform("rpu", None, "rpu")
    with pytest.raises(RuntimeError, match="'prepare' has no reference implementation supporting rpu"):
        prepared_registry.build_table(platform, reference_only=True)
    table = prepared_registry.build_table(platform, reference_only=True, backends={"prepare": "rpu"})
    assert table.selection("prepare").backend == "rpu"


def test_pinned_operators_cannot_silently_disappear(prepared_registry):
    platform = _platform("cpu", None, "cpu")
    with pytest.raises(RuntimeError, match="backend 'rpu' for 'prepare' does not support cpu"):
        prepared_registry.build_table(platform, backends={"prepare": "rpu"})


@pytest.mark.parametrize("device_type", ["cpu", "cuda", "ascend", "custom"])
def test_rpu_reference_exclusion_preserves_other_and_custom_platforms(device_type):
    cpu_ops = {row["op"] for row in ops.registry.build_table(_platform("cpu", None, "cpu")).report()}
    target = _platform(device_type, None, device_type)
    table = ops.registry.build_table(target)
    assert table.selection("linear").backend == "reference"
    if device_type == "custom":
        assert {row["op"] for row in table.report()} == cpu_ops
        assert len(cpu_ops) >= 71

    reg = OpRegistry()
    reg.define(ops.registry.spec("linear"))
    assert reg.build_table(_platform("rpu", None, "rpu")).report() == []
    explicit_rpu = Platform(
        "custom-explicit", "custom-explicit:0",
        PlatformCapabilities("custom", None, False, False, False, None, None, None,
                             execution_model="explicit-completion"),
    )
    assert reg.build_table(explicit_rpu).report() == []


def test_split_fallback_coexists_with_reference_free_and_rpu_platforms():
    reg = OpRegistry()
    reg.define(OpSpec("packed", "packed(x) -> x", lambda x: x))
    reg.define(OpSpec("split", "split(x) -> (x, x)", lambda x: (x, x),
                      fallback=("packed", lambda fn, x: (fn(x), fn(x)))))
    reg.define(OpSpec("prepare", "prepare(ctx) -> ctx"))
    reg.add("prepare", lambda ctx: ctx, backend="rpu", platforms=("rpu",),
            contract=Contract(numerics="unqualified", graph_safe=False))
    reg.add("packed", lambda x: x + 1, backend="cuda", library="kernels", platforms=("cuda",), contract=TOL)

    rpu_table = reg.build_table(_platform("rpu", None, "rpu"))
    assert [row["op"] for row in rpu_table.report()] == ["prepare"]
    cuda_table = reg.build_table(_platform())
    assert {row["op"] for row in cuda_table.report()} == {"packed", "split"}
    assert cuda_table.selection("split").name == "cuda:kernels"
    assert cuda_table.split(2) == (3, 3)


def test_wrapped_wraps_only_table_entries_under_their_own_names():
    from dataclasses import replace

    reg = _registry()
    reg.add("double", lambda x: x * 10, backend="fast", contract=TOL, platforms=("cpu",), priority=5)
    table = reg.build_table(_platform("cpu", None, "cpu"))
    impl = table.selection("double")

    def qkv_like(x):
        return x * 10

    def side_callable(x):
        return -x

    qkv_like.side_callable = side_callable
    qkv_like.can_run_extra = lambda: True
    custom = ops.OpTable("cpu", {**table._selections, "double": replace(impl, function=qkv_like)})

    seen = []

    def wrap(i):
        def call(*a, **kw):
            seen.append(i.op)
            return i.function(*a, **kw)
        return call

    wrapped = custom.wrapped(wrap)
    assert not hasattr(wrapped.double, "side_callable")
    assert not hasattr(wrapped.double, "can_run_extra")
    assert seen == []
    assert wrapped.double(3) == 30
    assert seen == ["double"]
    assert wrapped.report() == custom.report()


def test_wrapped_table_preserves_instrumentation_when_replacing_implementations():
    reg = OpRegistry()
    reg.define(OpSpec("op", "op(x) -> x", lambda x: x + 1))

    def fast_fn(x):
        return x * 10, current_dispatch_table()

    fast_fn.can_fuse = lambda x: x > 0
    fast_fn.sub_op = lambda x: x * 20
    fast_fn.bind = lambda *, layer_index: (lambda x: x * 10 + layer_index)
    fast_fn._needs_dispatch_table = True
    base_impl = reg.add("op", lambda x: x + 2, backend="ascend", library="kernels", platforms=("ascend",), contract=TOL)
    fast_impl = reg.add("op", fast_fn, backend="ascend", library="alt", platforms=("ascend",), contract=TOL)
    assert base_impl.name == "ascend:kernels"

    calls = []

    def make_recorder(tag):
        def recorder(implementation):
            def call(*args, **kwargs):
                calls.append((tag, implementation.op, implementation.name))
                return implementation.function(*args, **kwargs)

            return call

        return recorder

    table = (
        reg.build_table(_platform("ascend-950dt9582", "ascend950dt9582", "ascend"), backends={"op": "ascend:kernels"})
        .wrapped(make_recorder("inner"))
        .wrapped(make_recorder("outer"))
    )
    assert table.op(3) == 5
    replaced = table.replacing({"op": fast_impl})
    assert replaced.selection("op").name == "ascend:alt"
    assert not hasattr(replaced.op, "can_fuse")
    assert not hasattr(replaced.op, "sub_op")
    val, active_tbl = replaced.op(3)
    assert val == 30 and active_tbl is replaced
    bound = replaced.bind("op", layer_index=7)
    assert bound(3) == 37
    assert calls == [
        ("outer", "op", "ascend:kernels"),
        ("inner", "op", "ascend:kernels"),
        ("outer", "op", "ascend:alt"),
        ("inner", "op", "ascend:alt"),
        ("outer", "op", "ascend:alt"),
        ("inner", "op", "ascend:alt"),
    ]
    with pytest.raises(KeyError, match="unknown operators"):
        replaced.replacing({"missing": fast_impl})


def test_pinned_fallback_source_preserves_same_backend_native_split():
    reg = OpRegistry()
    reg.define(OpSpec("packed", "packed(x) -> x", lambda x: x))
    reg.define(OpSpec("split", "split(x) -> (x, x)", lambda x: (x, x),
                      fallback=("packed", lambda fn, x: ("adapted", fn(x)))))
    reg.add("packed", lambda x: ("kernels_packed", x), backend="ascend", library="kernels",
            platforms=("ascend",), priority=10, contract=TOL)
    reg.add("packed", lambda x: ("overlay_packed", x), backend="ascend", library="overlay",
            platforms=("ascend",), priority=15, contract=TOL)
    reg.add("split", lambda x: ("kernels_split", x), backend="ascend", library="kernels",
            platforms=("ascend",), priority=10, contract=TOL)
    reg.add("packed", lambda x: ("other_packed", x), backend="other",
            platforms=("ascend",), priority=5, contract=TOL)

    plat = _platform("ascend-950dt9582", "ascend950dt9582", "ascend")
    # Backend-wide pin without a direct split match in the top overlay preserves same-backend native split.
    same_backend = reg.build_table(plat, backends={"packed": "ascend"})
    assert same_backend.selection("packed").name == "ascend:overlay"
    assert same_backend.selection("split").name == "ascend:kernels"
    assert same_backend.split(4) == ("kernels_split", 4)

    # Library-qualified pin selects that library's adapter when it has no dedicated split.
    library_pin = reg.build_table(plat, backends={"packed": "ascend:overlay"})
    assert library_pin.selection("packed").name == "ascend:overlay"
    assert library_pin.selection("split").name == "ascend:overlay"
    assert library_pin.split(4) == ("adapted", ("overlay_packed", 4))

    # Cross-backend pin on packed adapts packed rather than keeping an unrelated backend's split.
    cross_backend = reg.build_table(plat, backends={"packed": "other"})
    assert cross_backend.selection("packed").name == "other"
    assert cross_backend.selection("split").name == "other"
    assert cross_backend.split(4) == ("adapted", ("other_packed", 4))
