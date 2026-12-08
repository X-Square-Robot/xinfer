English | [简体中文](wall_oss_1_0_nano_rpu.zh-CN.md)

# WALL-OSS-1.0-Nano on RPU TP8

The `wall-oss-1.0-nano` registry entry selects the `wall-oss-1.0-nano-fp16-r1` profile when the
device is `rpu` or `rpu:0`. Other devices keep the GPU WALL-OSS-1.0-Nano implementation
and its checkpoint format. The RPU profile has no CPU, BF16 or MXFP8 execution
fallback.

This profile targets Rhino RPU (R1) through Rhino Launch SDK. Install the SDK
separately and build the native operator backend and external `.ref` assets
from `xinfer/ops/backends/rpu/src` (see [Native RPU operators](../rpu_ops.md)).
Execution requires the matching RPU operator backend, specifications,
registry registration, runtime shared library, and compiled `.ref` assets.

Execution is experimental and requires both explicit candidate admission and
a matching AOT `xinfer_rpu.so` library and external kernel assets. Host-side model plans, processing
and lifecycle contracts are implemented; board-level numerical, ABI and
latency acceptance remains required before production use.

## Execution profile

| Property | Contract |
| --- | --- |
| Device | One RPU, physical cores 0–7; only `rpu:0` is accepted |
| Batching | B1, one admitted request, one lane per stage |
| Actions | FP32 physical relative26 `[1,16,26]`; eight denoising steps, without RTC |
| Images | Three canonical cameras with fixed resize, patch packing and M-RoPE rules |
| Execution | SDK-prepared ordered executions with explicit completion waits |
| Intermediates | Native resident buffers; the final output is copied to owned CPU storage |

`torch.device` does not describe this device, and the RPU path does not use a
CUDA graph, Torch stream/event or the generic CUDA `Engine`. Execution uses
the in-process `Policy` interface. The frozen-request format below describes
inputs for inspection, not an additional execution command; this profile does
not add an RPU mode to `xinfer-serve`.

The model/profile supplies the FP16 default used by `Policy` for configuration
and tuned-table lookup. The RPU
configuration adapter supplies the one-request and one-lane defaults; B1 comes
from the model and stream-priority support from the platform. `xinfer-profile load`
is unsupported because this engine does not emit the admission and stage spans
required by load profiling.

## Board-free checkpoint inspection

Install the model-processing dependencies, for example in an environment
provisioned with `python -m pip install -e ".[models]"`. Preflight checks
checkpoint metadata, configuration and asset hashes without loading tensors or
loading the native operator library:

```python
from xinfer.models.wall_oss_1_0_nano.rpu.config import preflight_checkpoint

manifest = preflight_checkpoint(checkpoint_path)
print(manifest)
```

For frozen-request inspection, provide a non-pickled NPZ with `face_view`,
`left_wrist_view` and `right_wrist_view` as RGB uint8 HWC arrays, `state` as
`[26]`, a Unicode scalar `instruction`, and `initial_noise` as FP32
`[1,16,26]`. Supply the actual noise array; a seed alone does not establish
identical input bytes. The request's views, state and explicit initial noise
are then handed to the same input processor the serving path uses.

Video decoding, task evaluation and ground-truth scoring are outside this
interface.

## Explicit candidate admission

Build the AOT operator library against Rhino Launch SDK before creating a real
execution context. A host-only resolver library cannot execute requests. Select
the runtime library and the separate kernel assets before starting the process:

```bash
export XINFER_RPU_LIBRARY=/path/to/xinfer_rpu.so
export XINFER_RPU_ASSETS=/path/to/rpu-assets
```

The provider checks the ABI, catalog fingerprint and asset manifest hashes.
Acquire the deployment's board lease and check device occupancy first. Importing
Python modules never compiles the library or device kernels.

Execution is available through `Policy`. Its context manager closes the engine
and the input processor even when inference raises:

```python
from xinfer import Policy

with Policy("wall-oss-1.0-nano", checkpoint, device="rpu:0", quantization="fp16",
            allow_candidate=True) as policy:
    result = policy.infer(observation)
```

Execution never enables candidate capabilities implicitly. A backend that does
not implement a selected family, selector, collective window or fused queue
fails admission instead of silently substituting a different execution plan.

RPU uses the same registry and `build_table` as CPU, CUDA and Ascend. The matching
in-tree operator package registers `prepare_<family>` callables, such as
`prepare_gemm` and `prepare_attention`, with resident-buffer signatures and
`numerics="unqualified"`. They have no Torch reference: unsupported operator
pins or `reference_ops=True` fail explicitly. An empty RPU selection fails when
bound; a missing callable fails when that operation is prepared.

The factory injects `rpu.bind_ops(model.ops)` into the platform context. Model
plans keep calling `context.prepare(...)`; this invokes the table-selected
callable and then native preparation. Family selectors pass to the native
resolver unchanged. Batch execution and completion waits are unchanged, and
registry selection does not establish board numerical acceptance.

## Model options

The RPU model accepts `quantization` values `"fp16"` (default), `"action_mxint8"`
(Action Expert MXINT8 W8A16), and `"w8"` (Vision FP8 W8A8 with compact SPM and
single-chunk merger, Language Prefill FP8 W8A8 with fused reduce-RMSNorm-quant and
SiLU-mul-quant, plus Action MXINT8 with Layer 0 LocalSPM residency; `"rpu_c3"` is
accepted as an alias for `"w8"`), and requires `allow_candidate=True`. These options
are separate from the public `image_preprocess_device` setting: RPU input processing
stays on the CPU.

| Option | Default | Contract |
| --- | --- | --- |
| `image_workers` | `6` | Size of the input processor's camera pool |
| `audit_inputs` | `False` | Retain additional large input hashes |
| `max_cached_signatures` | `2` | Cached prefix signatures, from one to two |
| `prefill_collective_window` | `1` | Requested AR collective window, from 1 through 15 |
| `action_collective_window` | `1` | Requested M16 collective window, one or four |
| `action_whole_stage` | `False` | Prepare one fused action stage |
| `action_fused_steps` | `False` | Fold the action entry into its stage preparation |
| `vision_whole_stage` | `False` | Prepare one fused vision stage |
| `vision_fused_stage` | `False` | Fuse the vision stage without its whole-stage option |
| `prefill_whole_stage` | `False` | Prepare one fused prefill stage |
| `action_spm_layers` | `None` | Action MXINT8 layers staged in LocalSPM (`(0,)` default for `w8`, `()` otherwise) |

Non-default collective and fused modes require their corresponding native
capabilities. Mutually exclusive combinations are rejected before checkpoint
loading. Window settings are retained across normal requests and explicit
reset; they are not silently reduced.

For example:

```python
with Policy("wall-oss-1.0-nano", checkpoint, device="rpu:0", quantization="w8",
            allow_candidate=True, vision_whole_stage=True,
            prefill_whole_stage=True, action_whole_stage=True) as policy:
    result = policy.infer(observation)
```

## Processing and weights

The input processor preserves the checkpoint's two-step image resize, camera
ordering, patch layout, state-token prompt, flow tokens and multimodal RoPE
construction. `audit_inputs=True` records additional input hashes. Close the
processor through `Policy.close()` to drain its camera pool; cancellation is
registered before camera jobs are submitted, and failed camera processing
drains already-submitted work before request teardown.

`preflight_checkpoint` admits the checkpoint's complete configuration, assets
and tensor manifest. `WeightPreparer` then produces host FP16 weight records
for native packing and immutable device allocation. All weights and resident
plans are prepared before the first request; plan construction must not execute
a state-advancing warmup. Ordinary requests bind their explicit inputs and
replay the prepared stages without re-preparing a queue.

Stage outputs stay in native owners. The final normalized action result is
materialized as independent CPU storage and denormalized in the model's
collection callback; the output processor returns that physical result.
Geometry helpers for relative26 and absolute14 are
available for evaluation; ground-truth scoring is not part of policy timing.

## Upstream sources

Checkpoint semantics, the banded image pipeline and evaluation geometry are
adapted from the publicly available RhinoForge Wall Qwen3.5 implementation:

- [Profile](https://github.com/HUIXI-AI/RhinoForge/blob/2535a27756486bdb139b06764975edbe00004d63/python/rpu_backend/adapters/wall_qwen35/profile.py) and [checkpoint admission](https://github.com/HUIXI-AI/RhinoForge/blob/2535a27756486bdb139b06764975edbe00004d63/python/rpu_backend/adapters/wall_qwen35/checkpoint.py).
- [Camera preprocessing](https://github.com/HUIXI-AI/RhinoForge/blob/2535a27756486bdb139b06764975edbe00004d63/python/rpu_backend/adapters/wall_qwen35/preprocessing.py).
- [Evaluation geometry helpers](https://github.com/HUIXI-AI/RhinoForge/blob/2535a27756486bdb139b06764975edbe00004d63/examples/wall_qwen35_openloop.py).

## Failure and lifecycle ownership

The RPU engine admits one request at a time. Cancellation is possible before
its worker starts; after device submission, shutdown and result handling wait
for real completion because the public TP ABI has no nonblocking completion
query or mid-execution cancellation.

A preparation, execution or collection error blocks further requests until an
explicit reset. Rollback releases request bindings and marks plans invalid; only
explicit reset rebuilds the full plans. Model plans do not replay partially executed work. Reset must
be called while the engine is idle and open; it invalidates state generations,
resets native state owners and rebuilds plans while retaining packed weights.
If reset fails, the engine remains blocked. Neither recovery nor a fallback to
another runtime is automatic.

Request outcome statistics include binding cleanup. A request is completed only
after output collection and binding release both succeed. A release failure
counts once as failed and requires reset.

`Policy.close()` drains outstanding engine work, then closes the model's
execution resources and input processor. `RpuEngine.shutdown()` performs the
same drain and model/context cleanup; an externally supplied execution context
keeps its pre-existing resources. Repeated close calls are safe. Cleanup
failure does not leave a failed native release advertised as an available
context. When a Policy context exits with an active error, cleanup preserves
that original error.

Prefix plans are bounded by `max_cached_signatures`. Request-owned resources
are released after completion, while immutable weights and cached prepared
batches persist until model close. Returned CPU arrays remain valid after
later requests, resets and close.

## Validation and limitations

The `test_rpu_runtime.py` host lifecycle contracts use native fakes and run
without a board or native operator library. They cover ownership, explicit waits, request
admission, cancellation, failure, reset and release. Other model tests cover
processing, checkpoint manifests, weight transforms and CPU numerical
references; some planner tests require the in-tree host-only `rpu_tp_resolve`
library export and are skipped when that export is unavailable.

```bash
python -m pytest -q -m "not gpu and not assets" \
  tests/models/test_wall_oss_1_0_nano_action.py \
  tests/models/test_wall_oss_1_0_nano_denoise.py \
  tests/models/test_wall_oss_1_0_nano_family_calls.py \
  tests/models/test_wall_oss_1_0_nano_identity.py \
  tests/models/test_wall_oss_1_0_nano_model.py \
  tests/models/test_wall_oss_1_0_nano_position_reference.py \
  tests/models/test_wall_oss_1_0_nano_prefill.py \
  tests/models/test_wall_oss_1_0_nano_profile.py \
  tests/models/test_wall_oss_1_0_nano_rpu_processing.py \
  tests/models/test_wall_oss_1_0_nano_rpu_w8.py \
  tests/models/test_wall_oss_1_0_nano_static_steps.py \
  tests/models/test_wall_oss_1_0_nano_vision.py \
  tests/models/test_wall_oss_1_0_nano_weights.py \
  tests/unit/test_rpu_runtime.py
```

These checks do not qualify the board implementation. Complete validation
must use the actual checkpoint, the selected SDK/AOT library and an isolated
board to verify library selection, exported ABI symbols, prepared-operation
replay, output alignment against the reference, failure recovery and repeated
close/reopen behavior. No complete-request numerical or latency acceptance for
this integration is claimed here.
