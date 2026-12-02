# Compiled multi-stage GPU pipelines, IREE GPU targets, and MLIR-TensorRT export

Phydrax separates steady-state pipeline planning from runtime execution and compiled
inference deployment. Before a single kernel launches, ports negotiate address stability
and zero-copy eligibility, block sizes are admitted against device memory and step-latency
budgets, static arenas compute aligned non-overlapping offsets, and optional CUDA Graph,
GPU-IREE, or MLIR-TensorRT targets enforce explicit precision and cryptographic integrity
contracts.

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
Otherwise the pipeline explicitly schedules a staged copy rather than aliasing an unsafe
buffer. The same `BufferAddressContract` attaches to `InterfaceEndpoint.address_contract`
for host-coupled partitioned execution.

## Pre-allocation block sizing and five-tier static bump arena

### Block, memory, and latency admission

`ResourceRequest` accepts `maximum_device_bytes` and `maximum_step_latency_ns` alongside
CPU and host memory limits. `StageResourceModel` declares each stage's fixed and per-item
device bytes and latency. `plan_execution_block_size(request, BlockSizingObjective(...))`
evaluates candidate block sizes under `prefer="largest-feasible" | "smallest-feasible" |
"lowest-latency"` before any buffer is allocated, returning an immutable
`BlockSizingPlan` or failing closed with `ExecutionAdmissionError` / `MemoryBudgetError`
when no candidate fits within budget.

### Five-tier aligned static arena

`PIPELINE_ARENA_TIERS` partitions steady-state pipeline allocations into five explicit
static tiers (`PipelineArenaTier`):

| Arena tier | Role |
|---|---|
| `"static-desc-host"` | Immutable host-side descriptors and launch tables prepared once. |
| `"static-desc-device"` | Immutable device-side descriptors uploaded during preparation. |
| `"dynamic-desc-host"` | Per-step host staging metadata updated without allocation. |
| `"dynamic-desc-device"` | Per-step device metadata updated into fixed-address slots. |
| `"device-tensors"` | Primary fixed-address device tensor buffers exchanged across stages. |

`resolve_pipeline_buffer_plan` packs `StageBufferRequirement` entries into deterministic,
power-of-two aligned, non-overlapping `StageBufferSlice` offsets inside a
`PipelineBufferPlan`.

## Deterministic compiled pipeline spine and CUDA Graph child splicing

`CompiledPipelinePlan` composes `PipelineStageSpec` nodes and `PipelineEdgeSpec` dataflow
edges across three execution modes (`PipelineExecutionMode`):

- `"eager-jax"`: Executes deterministically on every JAX backend (CPU, Metal, CUDA, ROCm,
  TPU), enforcing the exact negotiated copy modes, budget checks, and evidence schema.
- `"cuda-stream"`: Dispatches stages on a managed CUDA stream via the native
  `graph_pipeline` CUDA companion.
- `"cuda-graph"`: Captures steady-state execution into a CUDA Graph and splices
  `stage_kind="captured-child-graph"` stages (such as compiled TensorRT engines or native
  CUDA kernels) directly as child-graph nodes alongside `"jax-callable"` and
  `"cuda-kernel"` stages.

```python
import jax.numpy as jnp
from phydrax.execution import (
    BufferAddressContract,
    CompiledPipelinePlan,
    PipelineEdgeSpec,
    PipelineStageSpec,
    ResourceRequest,
    execute_compiled_pipeline,
    prepare_compiled_pipeline,
)

fixed_device = BufferAddressContract(
    provides_fixed_address=True,
    requires_fixed_address=True,
    alignment_bytes=128,
    memory_space="device",
)
s0 = PipelineStageSpec(
    "preprocess",
    input_contract=fixed_device,
    output_contract=fixed_device,
    fn=lambda x, _: x * 2.0,
)
s1 = PipelineStageSpec(
    "accumulate",
    input_contract=fixed_device,
    output_contract=fixed_device,
    fn=lambda x, _: x + 1.0,
)
plan = CompiledPipelinePlan(
    "rf-front-to-back",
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

`prepare_compiled_pipeline` admits the execution mode, negotiates edge copy modes,
validates resource budgets, resolves arena slices, and runs warmup (and child-graph
capture when `"cuda-graph"` is admitted). `execute_compiled_pipeline` runs steady-state
steps and emits `PipelineStepEvidence` recording `status` (`"ok"` or `"overrun"`),
measured step latency, and zero-copy/staged-copy accounting.

## Shared StableHLO MLIR lowering, precision admission, and complex boundaries

`phydrax.export` shares one MLIR AST lowering substrate across IREE and TensorRT export:

- `export_stablehlo_module` lowers deterministic JAX callables to StableHLO MLIR.
- `legalize_stablehlo_scatters_and_gathers` rewrites scatters to point form and clamps
  gather indices directly via MLIR IR AST transforms.
- `wrap_complex_boundary` handles complex inputs/outputs under `ComplexBoundaryMode`:
  `"split-real-imag"` wraps the function with reversible `(Re, Im)` slot mappings
  (`ComplexBoundaryAdapter`, `ComplexBoundaryMetadata`, `ComplexBoundarySlot`), while
  `"refuse"` fails closed on any complex tensor.
- `admit_export_dtypes` checks every `ExportTensorSpec` against target-admitted dtypes
  and emits an immutable `PrecisionEvidenceEnvelope` proving zero silent precision
  narrowing.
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
- `save_iree` compiles and atomically publishes a verifiable bundle with an
  `IREEArtifactManifest`; `load_iree(..., trusted_module_sha256=...)` verifies the
  out-of-band SHA-256 trust pin before loading.

### Optional MLIR-TensorRT AST lowering and cryptographic manifest

1. Probe optional dependencies without eager import using `tensorrt_availability()`
   (`TENSORRT_CAPABILITIES`).
2. Declare `TensorRTExportPolicy` with `strongly_typed=True`, `builder_opt_level`,
   `complex_boundary`, `target_sm_arch`, and any cryptographically pinned
   `TensorRTPluginBinding` entries (each binding pins `dso_sha256` and verifies the
   plugin DSO bytes).
3. `prepare_tensorrt_mlir` performs host-portable complex adaptation, StableHLO lowering,
   strict dtype admission (explicitly refusing `float64` and `int64` rather than silently
   narrowing), and MLIR AST plugin rewriting into `PreparedTensorRTProgram`.
4. `save_tensorrt` compiles via optional `mlir_tensorrt` / `tensorrt` (`phydrax[tensorrt]`)
   and atomically publishes the engine bundle with `TensorRTArtifactManifest` and
   `manifest_sha256`.
5. `load_tensorrt(path, trusted_manifest_sha256=..., expected_sm_arch=...)` verifies the
   manifest hash, engine bytes, plugin DSO hashes, and GPU SM architecture before
   returning a `TensorRTExecutable`, which exposes `.execute()`,
   `.capture_child_graph()`, and `.to_pipeline_stage()` for direct splicing into
   `CompiledPipelinePlan`.

## Capability boundaries and non-claims

- **No silent precision narrowing**: TensorRT export explicitly refuses `float64` and
  `int64` tensors via `PrecisionEvidenceEnvelope`. Callers must downcast explicitly at
  the scientific model boundary and qualify the reduced-precision error separately.
- **Fail-closed native CUDA and optional compilers**: `"cuda-stream"` and `"cuda-graph"`
  fail closed with `ExecutionAdmissionError` whenever the native `graph_pipeline` CUDA
  companion is absent; `save_tensorrt` and `save_iree` fail closed when `phydrax[tensorrt]`
  or `phydrax[iree]` is unavailable or unsupported on the host platform.
- **Out-of-band cryptographic trust pins**: `load_tensorrt` and `load_iree` validate
  artifact integrity against caller-supplied SHA-256 digests (`trusted_manifest_sha256`,
  `trusted_module_sha256`) and verify pinned plugin DSO hashes; they do not execute
  unverified binary engines or implicitly trust mutable filesystem paths.
- **Host vs device execution**: `prepare_tensorrt_mlir` and `CompiledPipelinePlan` arena
  layout run portably on any host, whereas GPU engine compilation and CUDA Graph replay
  require matching target hardware.

See the [Execution API](api/execution.md) and [Export API](api/export.md).
