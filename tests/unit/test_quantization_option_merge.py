"""Order-independent canonical-name precedence for quantization option merging."""

from __future__ import annotations

import copy
import itertools
import json

import pytest

from xinfer import ops
from xinfer.models.layers.quantization import (
    QuantConfig,
    load_quantization_config,
    make_method,
    normalize_quant_config,
    resolve_quant_config,
    validate_method_options,
    validate_quant_platform,
)
from xinfer.models.layers.quantization.base import merge_method_options
from xinfer.models.layers.quantization.hif8 import normalize_hif8_config, normalize_loaded_config
from xinfer.platforms import resolve_platform


def _cpu_table():
    return ops.registry.build_table(resolve_platform("cpu"))


def _ordered(mapping: dict[str, dict], order: tuple[str, ...]) -> dict[str, dict]:
    return {k: copy.deepcopy(mapping[k]) for k in order}


def test_merge_method_options_precedence_across_all_insertion_orders():
    sources = {
        "alias_a": {"shared": "a", "from_a": 1},
        "alias_b": {"shared": "b", "tier": "b", "from_b": 2},
        "req": {"tier": "req", "top": "req", "from_req": 3},
        "canon": {"top": "canon", "from_c": 4},
    }
    expected = {
        "shared": "b",      # alias_b beats alias_a
        "tier": "req",      # requested name beats aliases
        "top": "canon",     # canonical beats requested name and aliases
        "from_a": 1,
        "from_b": 2,
        "from_req": 3,
        "from_c": 4,
    }
    for perm in itertools.permutations(sources):
        raw = {k: copy.deepcopy(sources[k]) for k in perm}
        snapshot = copy.deepcopy(raw)
        assert merge_method_options(raw, "canon", ("alias_a", "alias_b"), name="req") == expected
        assert raw == snapshot


def test_merge_method_options_skips_none_rejects_non_mapping_and_validates():
    assert merge_method_options(None, "hif8", ("hifloat8",)) == {}
    assert merge_method_options({"hifloat8": None, "hif8": None}, "hif8", ("hifloat8",)) == {}

    raw = {"hifloat8": {"allow_cpu": True, "nested": [1]}, "hif8": None}
    snapshot = copy.deepcopy(raw)
    seen = []
    merged = merge_method_options(
        raw,
        "hif8",
        ("hifloat8",),
        validate=lambda c: seen.append(dict(c)) or dict(c, validated=True),
    )
    assert seen == [{"allow_cpu": True, "nested": [1]}]
    assert merged == {"allow_cpu": True, "nested": [1], "validated": True}
    merged["allow_cpu"] = False
    assert raw == snapshot

    for bad_opts in ({"hifloat8": "bad", "hif8": {}}, {"hif8": {}, "hifloat8": 123}, {"hif8": ["bad"]}):
        with pytest.raises(ValueError, match="unsupported hif8 quantization options"):
            merge_method_options(bad_opts, "hif8", ("hifloat8",))


@pytest.mark.parametrize("order", [("hif8", "hifloat8"), ("hifloat8", "hif8")])
@pytest.mark.parametrize(
    ("canon_vals", "alias_vals", "expected"),
    [
        ({"allow_cpu": True, "quantize_attention": False}, {"allow_cpu": False, "quantize_attention": True},
         {"allow_cpu": True, "quantize_attention": False}),
        ({"allow_cpu": False, "quantize_attention": True}, {"allow_cpu": True, "quantize_attention": False},
         {"allow_cpu": False, "quantize_attention": True}),
        ({"allow_cpu": True}, {"allow_cpu": False, "quantize_attention": True},
         {"allow_cpu": True, "quantize_attention": True}),
    ],
)
def test_hif8_paths_agree_in_both_key_orders(order, canon_vals, alias_vals, expected):
    opts = _ordered({"hif8": canon_vals, "hifloat8": alias_vals, "mxfp8": {"share_scale_128": False}},
                    (*order, "mxfp8"))
    snapshot = copy.deepcopy(opts)
    qc = QuantConfig(default="hifloat8", groups={"vision": "hifloat8"}, options=opts)

    norm_hf8 = normalize_hif8_config(qc)
    norm_pub = normalize_quant_config(qc)
    assert norm_hf8 == norm_pub
    assert norm_hf8.default == "hif8"
    assert norm_hf8.groups == {"vision": "hif8"}
    assert norm_hf8.options == {"hif8": expected, "mxfp8": {"share_scale_128": False}}

    with ops.use_ops(_cpu_table()):
        for cfg in (qc, norm_hf8):
            for name in ("hif8", "hifloat8"):
                m = make_method(name, cfg)
                assert m.name == "hif8"
                assert (m.allow_cpu, m.quantize_attention) == (expected["allow_cpu"], expected["quantize_attention"])

    for cfg in (qc, norm_hf8, {"default": "hifloat8", "options": copy.deepcopy(opts)}):
        if expected["allow_cpu"]:
            validate_quant_platform(cfg, "cpu")
        else:
            with pytest.raises(ValueError, match="Ascend-exclusive"):
                validate_quant_platform(cfg, "cpu")
    assert opts == snapshot


@pytest.mark.parametrize("order", [("hif8", "hifloat8"), ("hifloat8", "hif8")])
@pytest.mark.parametrize("allow_cpu", [True, False])
def test_resolve_quant_config_with_json_preserves_canonical_precedence(tmp_path, order, allow_cpu):
    disk_cfg = {
        "schema_version": 1,
        "quant_method": "hifloat8",
        "quantize_attention": True,
        "groups": {"vision": "hifloat8", "prefill": "hif8", "action": "hif8"},
    }
    (tmp_path / "quantization_config.json").write_text(json.dumps(disk_cfg), encoding="utf-8")
    loaded = load_quantization_config(tmp_path)
    assert loaded == normalize_loaded_config(disk_cfg)
    assert loaded["quant_method"] == "hif8"
    assert loaded["groups"] == {"vision": "hif8", "prefill": "hif8", "action": "hif8"}

    user_opts = _ordered(
        {"hif8": {"allow_cpu": allow_cpu, "quantize_attention": False},
         "hifloat8": {"allow_cpu": not allow_cpu, "quantize_attention": True}},
        order,
    )
    resolved = resolve_quant_config(
        tmp_path,
        {"options": user_opts},
        {"bf16": QuantConfig()},
        default_groups=("vision", "prefill", "action"),
    )
    assert resolved.config.options == {"hif8": {"allow_cpu": allow_cpu, "quantize_attention": False}}
    with ops.use_ops(_cpu_table()):
        m = make_method("hif8", resolved.config)
    assert (m.allow_cpu, m.quantize_attention) == (allow_cpu, False)
    if allow_cpu:
        validate_quant_platform(resolved.config, "cpu")
    else:
        with pytest.raises(ValueError, match="Ascend-exclusive"):
            validate_quant_platform(resolved.config, "cpu")


def test_unknown_and_non_mapping_options_rejected():
    opts = {"hifloat8": {"allow_cpu": True, "bogus": 1}, "hif8": {"allow_cpu": True}}
    nq = normalize_hif8_config(QuantConfig(default="hif8", options=opts))
    with pytest.raises(ValueError, match="unsupported hif8 quantization options"):
        validate_method_options("hif8", nq.options["hif8"])
    with ops.use_ops(_cpu_table()), pytest.raises(ValueError, match="unsupported hif8 quantization options"):
        make_method("hif8", QuantConfig(default="hif8", options=opts))
