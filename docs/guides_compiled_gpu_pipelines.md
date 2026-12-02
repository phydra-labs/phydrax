# Compiled multi-stage GPU pipelines, IREE GPU targets, and MLIR-TensorRT export

Phydrax provides host-orchestrated JAX pipelines, CUDA copy pipelines, and separate
compiled inference export tools. Pipeline preparation resolves port wiring and size
estimates; the selected execution mode determines which operations actually run.

## Port address-stability and zero-copy negotiation

`BufferAddressContract` declares three properties on every input or output port:

- `provides_fixed_address`: whether the producer guarantees an invariant pointer address
  across steady-state steps;
- `requires_fixed_address`: whether the consumer (for example, a captured CUDA Graph
  node or fixed-pointer native stage) requires a stable address;
- `alignment_bytes` (power of two) and `memory_space` (`"device"`, `"host-pinned"`, or
  `"host"`).

`negotiate_port_copy_mode(upstream, downstream)` deterministically resolves each directed
connection to `"zero-copy"` or `"staged-copy"` (`ConnectionCopyMode`). Zero-copy is
admitted only when memory spaces match, alignment requirements are satisfied, and any
fixed-address requirement on the downstream port is provided by the upstream port.
Otherwise negotiation selects a detached copy. In eager-JAX and host coupling, this
copies the array or signal without changing its placement or guaranteeing an address.
Host participants own any transfer from the canonical JAX signal to their runtime.

## Pre-allocation block sizing and five-tier static bump arena

### Block, memory, and latency admission

`ResourceRequest` accepts `maximum_device_bytes` and `maximum_step_latency_ns` alongside
CPU and host memory limits. `StageResourceModel` declares each stage's fixed and per-item
device bytes and latency. `plan_execution_block_size(request, BlockSizingObjective(...))`
evaluates candidate block sizes under `prefer="largest-feasible" | "smallest-memory" |
"lowest-latency"` and returns an immutable `BlockSizingPlan`. Eager pipeline admission
includes arena alignment padding for each candidate, so a smaller feasible block can
be selected instead of refusing the entire plan. These are declared estimates, not
allocator-headroom or runtime allocation bounds; certified memory requests are refused.

### Five-tier aligned static arena

`PIPELINE_ARENA_TIERS` lists five categories for logical buffer planning:

| Arena tier | Role |
|---|---|
| `"static-desc-host"` | Host-side immutable descriptor capacity. |
| `"static-desc-device"` | Device-side immutable descriptor capacity. |
| `"dynamic-desc-host"` | Host-side dynamic descriptor capacity. |
| `"dynamic-desc-device"` | Device-side dynamic descriptor capacity. |
| `"device-tensors"` | Device tensor capacity. |

`resolve_pipeline_buffer_plan` packs `StageBufferRequirement` entries into deterministic,
power-of-two aligned, non-overlapping `StageBufferSlice` offsets inside a
`PipelineBufferPlan`.

## Pipeline execution

`CompiledPipelinePlan` connects `PipelineStageSpec` stages with `PipelineEdgeSpec` edges.

- `"eager-jax"` calls each stage's `fn(input, params)` in topological order on the
  host and returns every stage's output. Stage functions may already be JIT-compiled;
  preparation does not compile the entire DAG or allocate its logical arena. A named
  source port selects a key from the producer's mapping output. A single default input
  port receives the value directly; named ports, multiple inputs, and inputs merged
  with an external value are passed as a mapping (external value under `"external"`).
- `"cuda-stream"` submits a linear chain of built-in device copies to the XLA caller
  stream. Use `stage_kind="cuda-kernel", ffi_target="memcpy"` for each stage.
- `"cuda-graph"` replays that copy chain using a CUDA Graph with fixed internal tensor
  slots. A `stage_kind="captured-child-graph", ffi_target="memcpy"` stage captures its
  copy on a CUDA stream and inserts the resulting child graph into the parent.

```python
import jax.numpy as jnp
from phydrax.execution import (
    CompiledPipelinePlan,
    PipelineEdgeSpec,
    PipelineStageSpec,
    ResourceRequest,
    execute_compiled_pipeline,
    prepare_compiled_pipeline,
)

s0 = PipelineStageSpec(
    "preprocess",
    fn=lambda x, _: x * 2.0,
)
s1 = PipelineStageSpec(
    "accumulate",
    fn=lambda x, _: x + 1.0,
)
plan = CompiledPipelinePlan(
    "scale-and-accumulate",
    (s0, s1),
    (PipelineEdgeSpec("e0", "preprocess", "accumulate"),),
    execution_mode="eager-jax",
    resources=ResourceRequest(
        cpu_cores=1,
        memory_bytes=65_536,
        maximum_device_bytes=16_384,
        maximum_step_latency_ns=10_000_000,
    ),
)
prepared = prepare_compiled_pipeline(plan)
outputs, evidence = execute_compiled_pipeline(
    prepared, {"preprocess": jnp.ones((8,), dtype=jnp.float64)}
)
```

Native CUDA preparation requires `warmup_inputs` with one nonempty CUDA-resident JAX
array at the root stage. It initializes the arena and executes a warmup; steps keep
the same input shape, dtype, and device. Only the sink output is returned. Interstage
slots are shared across each edge, but there are copies at the XLA input/output
boundaries and at each explicit `memcpy` stage. Use `with prepare_compiled_pipeline(...)`
or call `prepared.close()` to release the arena and graph. Native admission refuses
unsupported routes, including arbitrary FFI targets, callbacks, staged internal edges,
descriptor uploads, Green Context, conditional graphs, and GDRCopy status.

`execute_compiled_pipeline` waits for results and reports wall-clock completion latency
and budget overrun status. Zero-copy/staged-copy counts apply to interstage edges.
Descriptor capacities in a logical layout are not evidence of a transfer; these
execution routes do not upload descriptors.

To benchmark eager execution on a small case, run
`JAX_PLATFORMS=cpu python -m benchmarks.compiled_pipeline --smoke`. The benchmark
alternates detached and forwarded edges, checks the results against a NumPy reference,
reports logical layout separately from compiler estimates, and measures an independently
compiled whole-chain baseline.
The baseline's explicit copies may be eliminated by the compiler; it is not a
native CUDA Graph benchmark.

## Shared StableHLO MLIR lowering, precision admission, and complex boundaries

`phydrax.export` shares one MLIR AST lowering substrate across IREE and TensorRT export:

- `export_stablehlo_module` lowers deterministic JAX callables to StableHLO MLIR.
- `legalize_stablehlo_scatters_and_gathers` rewrites scatters to point form and clamps
  gather indices directly via MLIR IR AST transforms.
- `wrap_complex_boundary` handles complex inputs/outputs under `ComplexBoundaryMode`:
  `"split-real-imag"` wraps the function with reversible `(Re, Im)` slot mappings
  (`ComplexBoundaryAdapter`, `ComplexBoundaryMetadata`, `ComplexBoundarySlot`), while
  `"refuse"` fails closed on any complex tensor.
- `admit_export_dtypes` checks every `ExportTensorSpec` against target-admitted dtypes.
  `PrecisionEvidenceEnvelope` records that the exporter refused dtype narrowing;
  it is not a proof of the compiler's arithmetic precision.
- `rewrite_custom_calls_to_opaque_plugins` rewrites `stablehlo.custom_call` operations to
  `tensorrt.opaque_plugin` nodes via MLIR AST using validated `OpaquePluginBinding`
  entries.

## GPU-target IREE and optional MLIR-TensorRT export

### GPU-target IREE deployment

`IREEExportPolicy` extends compiled IREE deployment beyond CPU targets to GPU backends:

- `IREETargetBackend`: `"llvm-cpu"`, `"vmvx"`, `"cuda"`, `"rocm"`, `"metal-spirv"`, and
  `"vulkan-spirv"`.
- `IREERuntimeDriver`: `"local-task"`, `"local-sync"`, `"cuda"`, `"hip"`, `"metal"`, and
  `"vulkan"`.
- The selected target and HAL driver must be registered by the installed providers.
  `target_arch` can select a CUDA, ROCm, or Vulkan compiler target. For example,
  `IREEExportPolicy(target_backend="cuda", runtime_driver="cuda", target_arch="sm_80")`
  selects the Ampere-compatible PTX target supported by IREE 3.11.
- `validate=False` compiles and checks the reflected ABI without opening a GPU.
  The default `validate=True` additionally runs the installed HAL driver and checks
  parity before publication. Calling the loaded executable returns host NumPy arrays.
- `save_iree` compiles and atomically publishes a verifiable bundle with an
  `IREEArtifactManifest`; `load_iree(..., trusted_module_sha256=...)` verifies the
  out-of-band SHA-256 trust pin before loading.

### Optional MLIR-TensorRT AST lowering and cryptographic manifest

The pinned CUDA 13 provider is available for CPython 3.13 on Linux x86_64 and aarch64.
In a checkout, install it with `uv sync --extra tensorrt`. For other installers, supply
the [NVIDIA MLIR-TensorRT release wheel page](https://github.com/NVIDIA/TensorRT-Incubator/releases/expanded_assets/mlir-tensorrt-v0.4.9)
as a find-links source and the [NVIDIA package index](https://pypi.nvidia.com/) for
TensorRT CUDA libraries. `tensorrt_availability()` reports missing packages, link errors,
or an unavailable CUDA device.

1. Configure `TensorRTExportPolicy` with `strongly_typed=True`, the builder optimization
   level, and the complex boundary policy. `target_sm_arch`, if supplied, must match
   visible CUDA device zero: it is not a cross-compilation switch.
2. `prepare_tensorrt_mlir` adapts complex boundaries, lowers StableHLO, admits dtypes, and
   rewrites supported pure custom calls into TensorRT V3 opaque plugin operations.
   Plugins must be pinned by SHA-256 and independently register their creators when
   loaded for execution. The pinned DSO cannot rely on colocated relative dependencies.
3. `save_tensorrt` compiles and publishes a checksummed `.rtexe` executor plus a
   `TensorRTArtifactManifest`. The executor can contain TensorRT engines, CUDA
   kernels, and host code; it is not a standalone TensorRT `.plan`.
4. `load_tensorrt(..., trusted_manifest_sha256=..., expected_sm_arch=...)`
   verifies the trusted manifest pin, executable bytes, provider versions, plugin DSOs,
   and the actual device architecture. Use `.execute()` with concrete host arrays or
   `.to_pipeline_stage()` in an eager pipeline. Native CUDA graph capture and
   device-pointer handoff are not provided by this adapter.

## Capability boundaries and non-claims

- **No implicit boundary narrowing**: TensorRT export refuses `float64` and `int64`
  rather than changing parameter or result dtypes. Callers must downcast explicitly
  and qualify the reduced-precision error separately. Compiler arithmetic choices
  remain subject to parity checks and workload qualification.
- **Fail-closed native CUDA and optional compilers**: `"cuda-stream"` and `"cuda-graph"`
  fail closed with `ExecutionAdmissionError` whenever the native `graph_pipeline` CUDA
  companion is absent; `save_tensorrt` and `save_iree` fail closed when `phydrax[tensorrt]`
  or `phydrax[iree]` is unavailable or unsupported on the host platform.
- **Out-of-band trust pins**: TensorRT pins the manifest with `trusted_manifest_sha256`;
  IREE pins the executable bytes with `trusted_module_sha256`. Only TensorRT loads
  pinned plugin DSOs. An IREE executable pin does not authenticate descriptive manifest
  metadata such as an application domain contract.

`benchmarks/spark_wave_pipeline_qualification.json` records single-device DGX Spark
evidence: the audited sm_121 wheel, CUDA stream and graph copy tests, native ray
parity, and separate live IREE and MLIR-TensorRT roundtrips. It does not qualify
external engine capture, custom plugin execution, multi-host transport, or other GPUs.

See the [Execution API](api/execution.md) and [Export API](api/export.md).
