# Apple GPU execution

The optional `phydrax[metal]` extra selects the lockstep `phydrax-metal`
companion. It implements JAX's `mps` platform using a pinned and patched JAX-MPS,
MLX, and OpenXLA/StableHLO source closure. It does not introduce a second Phydrax
array API or translate CUDA-specific providers into Metal kernels.

The capability catalog records **candidate profiles**, not released scientific
qualification. A successful install, device probe, or individual numerical
example does not qualify every Phydrax operation. Local artifacts and their
exact qualification reports must be distinguished from published releases.

## Installation and explicit selection

See [Installation](installation.md#apple-silicon-gpus) for the wheel contract and
[the native build guide](https://github.com/phydra-labs/phydrax/tree/dev/native/metal)
for developer builds. Users of published, qualified wheels do not need a source
compiler toolchain.

Select the platform before a numerical import or array initializes JAX:

```python
import phydrax as phx

phx.config.configure(
    phx.config.RuntimeConfig(platforms=("mps",), enable_x64=True)
)

from phydrax.backends import metal_environment

report = metal_environment()
print(report.successful, report.facts.device_kind, report.facts.runtime_version)
for issue in report.issues:
    print(issue.code, issue.message)
```

The equivalent process selection is `JAX_PLATFORMS=mps JAX_ENABLE_X64=1`.
Select `JAX_PLATFORMS=cpu` in a separate process to run CPU references with the
companion installed. Do not change platform selection after device initialization.
An unavailable or conflicting MPS runtime is an error, not permission to fall
back to CPU. Pure inspection uses `metal_environment(initialize_backend=False)`;
it does not discover devices. The default inspection explicitly probes MPS.

## Source-build dependency cache

A dependency cache hit requires both matching build inputs and matching files
under that dependency's install prefix. The builder checks regular-file
contents and permissions, and accepts symlinks only to files within the prefix.
Missing, changed, or unrecorded files trigger a rebuild of that dependency.
Interrupted installs do not leave a reusable stamp.

To measure warm cache validation without building LLVM or MLX, run this from
the checkout with CMake, Ninja, and pytest available. Each repeat installs a
tiny CMake project during setup; the timed operation only validates and reuses it.

```sh
python -m timeit -n 100 -r 5 -s '
from pathlib import Path
from tempfile import TemporaryDirectory
from tests.unit.test_metal_build_tools import _install_tiny_dependency, _tiny_cmake_project
temporary = TemporaryDirectory()
project = _tiny_cmake_project(Path(temporary.name))
_install_tiny_dependency(*project)
assert _install_tiny_dependency(*project)[1].record["commands"] == []
' '_install_tiny_dependency(*project)'
```

## Numerical precision is distinct from index width

Apple GPU arithmetic in this profile is float32 or complex64. Exact int64 and
uint64 addressing remains necessary for Morton keys, stable IDs, and sparse
ordering. **Keep x64 enabled**, and explicitly construct each numerical role in
the supported precision. Enabling x64 does not require floating-point arrays to
use float64. Disabling it globally would corrupt full-width addressing rather
than establish a safe lower-precision scientific profile.

`Linear` and `MLP` accept `dtype=jnp.float32`; `HyperRectangle` accepts an explicit
float32 geometry dtype. Their omitted-dtype defaults are unchanged. A float32
model does not convert its inputs, geometry, coefficients, optimizer state, or
other modules automatically. Phydrax does not silently downcast an existing
float64 model or artifact. Host arrays should be rounded once at their declared
boundary, then compared against references constructed from those same inputs.

Float64 and complex128 device transfers, runtime values, and arithmetic are
refused by the companion. Explicit compile-time casts of real float64 literals
or bounded, fully constant scalar setup graphs are evaluated before device-type
admission. Arithmetic depending on runtime values is not erased merely because
its final result is cast to float32. This permits ordinary JAX weak scalar
literals and fixed time-direction sentinels without emulated float64 kernels or
broad floating-point simplification. Float32 storage alone
is not an accuracy guarantee: conditioning, accumulation order, cancellation,
underflow, derivative order, and the problem's error budget still determine
whether a calculation is scientifically admissible. Preserve native status,
residual, support, and derivative-validity evidence instead of accepting finite
values as proof of success.

The native build disables MLX TF32 math and does not relax Phydrax's highest
matmul precision. Unsupported precision algorithms fail. Ordinary reductions
retain their declared reducer; compensated sparse execution remains an explicit
Phydrax policy rather than an invisible replacement of all sums.

## Scientific profile boundaries

| Candidate workload | Required boundary |
| --- | --- |
| MLP and Poisson residual | Explicit float32 parameters, geometry, input derivatives, Laplacian, parameter gradient, and optimizer update |
| Prepared Morton neighbors | Float32 geometry, exact full-width keys and stable IDs, prepared topology, capacity and stale-source refusal |
| Streamed sparse relations | Fixed replay, deterministic or explicitly compensated accumulation, masks, zero-event derivatives, and failure evidence |
| Native-JAX MACE | Float32 for every numerical role, native graph preparation, ordered energy/force/strain and parameter derivatives |
| Fourier resampling | Float32/complex64, declared mode ordering and normalization, Nyquist transfer and derivative/adjoint contracts |
| Native iterative linalg | Supported operator actions, true residual and termination status, preserved failure and derivative validity |
| Explicit temporal recurrence | Float32 state and clock, explicit fixed-step controller, bounded recurrence and sensitivity checks |

These boundaries are not blanket claims for every model architecture, hierarchy,
solver, FFT operation, or precision policy. In particular, other hierarchy and
voxel geometry can still require float64. Active dropout has not been admitted
by this profile. CUDA Pallas MACE, cuDSS, AmgX, QUDA, MPI, multiple devices,
GPU LAPACK, and arbitrary direct factorizations are not Metal capabilities.
Native MACE is a JAX route, not a new Pallas `metal` target.

There is no CPU numerical route. Compilation refuses every
`stablehlo.custom_call` target without a Metal GPU handler wherever it appears
in the module, including unselected and loop-nested branches. This includes
`mps.eigh`, `mps.qr`, and `mps.svd`, whose inherited JAX-MPS handlers called CPU
LAPACK while labeling their results as MPS arrays and have been removed, and
jaxlib's `lapack_*_ffi` targets. The error names the refused target; no
executable is produced. Explicit host callbacks and the host orchestration of
loops and branches remain admitted. The refusal is not a GPU eigendecomposition,
QR, or SVD capability.

The temporal qualification and benchmark use a fixed interval, save schedule, and
step size, with dynamic state and rate parameters. Dynamically supplied Diffrax
time bounds can introduce wide sentinel arithmetic and are not qualified here.

Prepared-neighbor measurements use
`tools/spatial_query_benchmarks.py --scenario nearest --route morton`. The generic
graph-neighbor reference deliberately uses float64; the Morton-only campaign
instead validates against an independent, bounded host dense reference on the
same rounded input coordinates. It does not run that reference as a GPU route.

## Bounded native optimizations

The companion selects optimizations from the actual lowered operation and its
declared shapes/dtypes; callers retain the same Phydrax APIs.

- **Ordinary and extrema reductions:** row-contiguous float32 sums, integer
  sums/products, Boolean AND/OR, and IEEE 754-safe float32/integer min/max
  extrema can use MLX's parallel GPU reductions (`TryParallelExtremaReduction`
  guards NaN propagation and signed-zero ordering). Admission bounds
  conservative reduction scratch to 64 MiB without materializing input layouts.
  StableHLO permits implementation-defined ordinary reduction trees, so float32
  rounding can differ from the earlier serial implementation. This does not
  permit reassociation of explicitly deterministic or compensated event loops.
  Paired-index and window contracts retain their owning implementations.
- **Single indexed windows:** a provably injective scatter window bypasses
  destination sorting and searching. Complete-window dropping, full-width
  indices, reducer arithmetic, and NaN/signed-zero behavior remain intact.
  Multiple or overlapping updates retain the stable general route.
- **Multi-mode pure device regions:** bounded pure `stablehlo.while` regions
  execute on GPU across six explicit admission modes:
  1. `DataParallelMap` (independent indexed maps up to 65,536 trips, one GPU
     thread per trip writing directly to output storage);
  2. `LeadingLaneParallel` (lane-independent loops such as full-width uint64
     `searchsorted` and batched int32 `searchsorted`, one GPU thread per lane);
  3. `TrailingChannelParallel` (channel-independent ordered recurrences for
     small unsegmented event loops, one GPU thread per channel);
  4. `SegmentGroupParallel` (2D `(segment_group, channel)` parallel dispatch
     for deterministic and compensated segmented sums and their reverse-mode
     scans, including skip-branch `CaseOp` tape lookthrough and sentinel
     out-of-bounds guards);
  5. `DirectSequential` (single-thread bounded loops up to 2,048 mutable
     elements, keeping larger carries directly in output storage); and
  6. `CooperativeSlab` + `BatchedCooperativeSlab` + `ChunkedDeviceWhilePrimitive`
     (multi-operand pure counted and dynamic loops with threadgroup SRAM
     promotion up to 16 KiB, 2D batch-parallel dispatch across `vmap` ensembles
     with active-item masking for heterogeneous termination, explicit
     threadgroup/device memory barriers, 256-step GPU chunking, and a 4,096-element
     cooperative-slab admission cap so large-grid vector loops such as Krylov
     PCG retain multi-SM MLX vector throughput).
  All custom calls (including pure callbacks), tokens, and unsupported patterns
  remain on the general host-orchestrated GPU route.
- **Bounded small control-flow inlining and MLX compile graph invariants:**
  pure static-trip loops (`trips <= 4`, `trips * bodyOps <= 192`, nested loops
  permitted only when `trips <= 1`), pure bounded conditional loops
  (`max_trips <= 2`, `<= 128` ops, no integer division/remainder), and small
  pure `stablehlo.case` switches (`<= 128` ops, `<= 1 MiB`, no nested loops or
  integer division/remainder) inline directly into the enclosing compiled graph
  to eliminate per-call host synchronization. Guarded or side-effecting
  branches retain `CasePrimitive` / `WhileLoopPrimitive` so unselected branches
  never execute. Patch `27` repairs MLX `compile_simplify` dead-node scrubbing
  across multi-pass CSE and `compile_fuse` `split_one` broadcast-split rollback
  on `>31`-buffer fusion aborts.
- **Fused threadgroup bitonic sort:** multi-key stable `stablehlo.sort` over
  axes of length `<= 1024` (up to 3 keys, `<= 24 KiB` threadgroup scratch)
  executes in one threadgroup-local bitonic sort kernel using full-width
  signed/unsigned key encodings and IEEE 754 float32 total-order canonicalization.
  Wider axes and unsupported dtypes retain the general radix/comparison route.
- **Weighted O(3) contractions:** a matched three-stage float32 `uvu` contraction
  can use one kernel, including intermediate outputs required by JAX-generated
  derivatives. Coefficients and weights remain dynamic; component/path ordering
  is retained. Admission bounds total fused outputs, including saved derivative
  activations, to 64 MiB. Unsupported shapes or consumer dependencies retain
  ordinary native execution.

Metal's fill-gather lowering checks signed/unsigned indices before any address
narrowing. This also prevents out-of-range scatter cotangents from wrapping into
valid entries through JAX 0.12's generic shape-selected index conversion. The
correction is a platform-specific lowering registration, not a replacement of
JAX numerical functions or a change to CPU execution.

Bitwise XOR is an exact `lax.reduce` and `lax.reduce_window` reducer for bool
and signed or unsigned 8-, 16-, 32-, and 64-bit integers. Strict reducer
detection admits it to the custom Metal reduction shader, where one thread per
output folds serially at the declared width. The portable contract is the
neutral initial value (`0` or `False`); empty, no-axis, scalar, padded, and
dilated cases keep their StableHLO meaning. StableHLO leaves how often a
nonidentity initial value is combined implementation-defined. The qualifier
also pins this companion's once-per-output behavior, but that is not a portable
guarantee. XOR does not use the parallel MLX route of ordinary sums and Boolean
AND/OR, and no performance claim is made.
The uint64 array-tree lineage of prepared low-rank updates uses this reducer.
Mandatory cases compare its Metal values with an independent
arbitrary-precision host evaluation of the same formula, so existing lineage
values are unchanged and single high-bit changes alter them. Lineage is a change
detector, not a cryptographic hash.

## Execution, memory, and failure

The companion executes synchronously. Completion evidence must still be
observed at timing and host-read boundaries. Host control-flow predicates and
explicit callbacks are not hidden numerical CPU fallback, but they can make
small or highly iterative workloads CPU-favored. Host topology preparation and
shape-derived FFT tables are immutable preparation; execution of the caller's
numerical FFT arrays remains on the GPU.

Compile-time admission checks each value's dimensions and byte count against
native limits before allocating or folding it. This is **not** an aggregate
program working-set bound. Unknown compiler memory estimates remain unknown.
Apple unified memory means host RSS, allocator counters, device arrays, and
logical retained bytes can overlap; do not add them and call the sum physical
memory usage. Input donation is an ownership contract, not a promise that every
operation physically reuses storage in place.

Unsupported operations and zero-copy/pointer exports fail explicitly. Callback,
readback, allocation, and numerical errors must reach the consumer. No failed
solve may be replaced with a plausible zero or a CPU result under an MPS label.

## Compiled-program inspection

`Compiled.as_text()` and `compiled.runtime_executable().hlo_modules()` report
the finalized module the companion executes: the program after native parser
inlining, exact constant folding, and admission. PJRT `OptimizedProgram`
returns that module as MLIR text with format `mlir`, and XLA converts it to an
`HloModule`. JAX also queries it while compiling to obtain default parameter
and output layouts, so printing the report is part of measured compilation.

Phydrax's active frontend registers only its gather and host-callback/debug
lowerings; it does not use upstream JAX-MPS Python lowerings. Its programs
contain ordinary StableHLO, CHLO as JAX serializes it (for example `chlo.sinh`
as a `stablehlo.composite`), single-device Shardy annotations, and
`phydrax_metal.host_callback` calls, rather than upstream `mhlo.*` or fused
`mps.*` custom calls. The companion keeps its own parser pipeline, without
aggressive floating-point simplification or upstream's fusion pass, so reports
need not match upstream JAX-MPS text. The executed module is never rewritten
for reporting. Two export spellings let XLA's HLO conversion succeed: a
single-device Shardy constraint is reported as the equivalent replicated
`@Sharding` custom call, and an admitted incoming `mhlo.*` custom call (`mhlo.topk`
and the native unary `mhlo.*` targets) is reported as `mps.mhlo.*` with only its
target name changed, because the conversion reserves the `mhlo.*` namespace.
The companion admits and executes `mps.mhlo.X` exactly like `mhlo.X`. Unknown
targets in either namespace, such as `mps.mhlo.eigh`, are still refused at
compilation and named as written.

A query is read-only: it does not compile, execute, or run host callbacks. The
text is printed once per executable and cached for that executable's lifetime.
The size query and fill therefore agree, and the report is identical before
and after execution. The first print is serialized with compilation and
execution, and concurrent queries are safe. An undersized caller buffer
returns `INVALID_ARGUMENT` without copying; a report of 2 GiB or more returns
`RESOURCE_EXHAUSTED` instead of aborting the process.

Executable serialization and deserialization remain unimplemented. The report
is not an HLO protocol buffer or a source of cost analysis. A reported program
containing host callbacks cannot be recompiled in another process because
callback identifiers are process-local. The executable fingerprint remains the
SHA-256 digest of the submitted program.

## Reproduce scientific and performance evidence

`examples/metal_scientific_execution.py` runs a float32 Poisson PINN with native
coordinate derivatives and Adam updates. It checks actual MPS placement and
reports numerical error, loss, gradient/update norms, runtime identity, and
status. Run it with the exact installed core and companion wheels; it refuses a
CPU-only setup.

The installed-wheel qualifier in `tools/qualify_metal_wheels.py` creates a fresh
environment outside the checkout, verifies installed-file hashes and the current
native source closure, and runs the mandatory primitive, scientific, import,
lifetime, custom-call admission, XOR and lineage, and optimized-program
inspection cases in isolated processes. The current inventory includes scaled
complex arithmetic, singleton real FFTs, and narrow signed indexing. Missing,
skipped, duplicated, stale, or failed cases cannot produce a successful
campaign. Its source/build and hardware identities are necessary to interpret
any results.

Performance measurements follow numerical and lifetime qualification. Compare
CPU float32 against Metal float32 using the same rounded inputs and algorithm;
use independent host float64 only for accuracy references. Run one campaign at
a time, without competing builds or tests. Keep preparation, transfer, lowering,
compilation, first execution, warm samples, explicit synchronization, compiler
memory, and logical retained bytes separate. Sweep the controlling capacity and
retain slow cases as well as fast ones. A favorable GEMM or successful device
probe is not evidence of end-to-end scientific acceleration.

No speedup is implied by the extra's name. Report the actual workload, capacity,
precision, numerical checks, runtime/build, and measurements before recommending
Metal over CPU for that workload.

## Local M1 Max results

The initial baseline is retained in `benchmarks/m1_max_qualification.json`.
`benchmarks/m1_max_optimization.json` records the optimized artifacts, all raw
measurements, 81 scientific and 12 primitive comparisons, accuracy checks,
failed development attempts, and nonclaims. The host is an Apple M1 Max with
32 GPU cores and 64 GiB unified memory, macOS 15.7.2, standard CPython 3.13.11,
and JAX/JAXlib 0.12.0.

The optimized companion passed all **293 mandatory installed-wheel cases**
without skips, plus the standalone Poisson example. Its source identity is
`f346b2ade03dd5b73fe0542791411f2d2c154489cbcfc0b5da90795086d7f4b8`;
the frozen wheels are under `.tmp/metal-native/frozen/f346b2ade03dd5b7/`.
These are local artifacts, not a publication or qualification of every Apple GPU.
That earlier inventory predates the custom-call admission, XOR, lineage, and
optimized-program cases; its result does not qualify a companion containing
those changes, and the timings below were not remeasured with them.

Representative synchronized warm medians, in milliseconds:

| Workload | Capacity / route | CPU | Initial Metal | Optimized Metal |
| --- | --- | ---: | ---: | ---: |
| Ordinary sum | 1,000,001 float32 values | 0.067 | 114.975 | 0.470 |
| Singleton scatter | 512 rows, 8-value window | 0.009 | 0.338 | 0.233 |
| Ordered indexed map | 32 rows, 8 channels | 0.008 | 1.485 | 0.675 |
| Weighted `uvu` contraction | 256 lanes, 8 channels | 0.059 | 0.367 | 0.205 |
| Streamed sparse forward | 512 receivers, deterministic | 0.468 | 1,384.647 | 710.216 |
| MACE energy and forces | 16 atoms, streamed | 2.777 | 4,013.035 | 986.006 |
| Poisson PINN update | Width 256, depth 4 | 4.193 | 2.559 | 1.788 |
| Fixed Heun with reverse derivative | 512 steps, 128 states | 0.484 | 6,193.137 | 6,674.414 |
| Prepared Morton query | 512 sources, 128 queries, 8 neighbors | 11.817 | 47.995 | 52.098 |

The initial serial sum fails the new mixed-magnitude accuracy gate; the optimized
sum passes. Its timing ratio is not a comparison between two equally accurate
reductions. The smaller scatter changes are modest, not universal acceleration.
Heun, Morton, and some spectral/iterative cases regress; every measured capacity
and route is retained rather than selecting only favorable results.

The Poisson PINN uses identical rounded inputs and initial parameters: float32
MLP, 198,145 parameters at width 256, 64 training points, 500 Adam updates, and
learning rate `0.001 * 32 / width`. Width 256 passes the unchanged
`rtol=1e-4, atol=1e-5` CPU/Metal comparisons for all losses, initial diagnostics,
sampled first/second derivatives, and final errors. Its median update is
**2.34× faster than CPU** across 499 post-first updates. The 500-update training
phase is 2.147 seconds on CPU and 1.082 seconds on optimized Metal; preparation,
lowering, and compilation are separate. Final relative L2 error is about 0.00337.

Width 32 also passes agreement checks but remains CPU-favored. Width 1024 remains
faster on Metal but fails trajectory/derivative/error agreement, so it is not an
accuracy-qualified speedup. No tolerance was relaxed. The reporting-only
gradient norm uses host float64 over actual float32 gradient leaves; training
precision remains float32.

Complete MACE coupling/model outputs at every measured capacity match the CPU
reference within the predeclared `1e-4` relative/absolute bound, with matching
input/model hashes. The speedups over initial Metal do not make these MACE cases
competitive with CPU. CPU remains the recommendation for the other measured
scientific workloads.

Metal System Trace captured the optimized workload, but its default shader
timeline does not expose the kernel labels needed for per-kernel dispatch counts.
Explicit GPU capture was unavailable under the qualified runtime policy; that
policy was not bypassed, and no launch-count speedup is claimed. Instrumented
trace timings are excluded from the table. Each benchmark process used a fresh
JAX cache; the MLX cache was not reset. There is no cold Metal compiler-cache
claim, and unsupported compiler estimates remain unknown.

### Scientific-kernel companion

The scientific-kernel wheel pair is qualified for the 32-core Apple M1 Max
on macOS 26.1 with JAX/JAXlib 0.12.0. The installed-wheel receipt records
412 mandatory passes and the standalone scientific example on the physical
`mps` device. Its build ID is
`6dcde7619e9b9c2453a74ac474c80b3cb3489cd2cacb62f40aa888f33708f96a`.
`benchmarks/metal_scientific_build.json` and
`benchmarks/metal_scientific_qualification.json` contain the build inputs,
wheel digests, precision profile, and device-bound evidence. This record does
not extend to another wheel with the same version string or to a different
device or operating-system stack.

### Runtime-completion companion

`benchmarks/metal_runtime_completion.json` binds the companion containing the
custom-call admission, XOR, and optimized-program changes to its build evidence,
full installed-wheel qualification, and wheel hashes. Its source identity is
`3e24c46ab32036fd512dce2ec115304489b2d9559ef64c82cc74f50b18039442`. On the same
M1 Max host, it passed all **401 mandatory installed-wheel cases** without skips,
plus the standalone Poisson example. A throwaway C-level check of the
`OptimizedProgram` protocol against the same library passed all 22 checks; its
source and output are retained in the file. These are local artifacts, not a
publication.

The same file retains the phase-separated runs of
`benchmarks/metal_runtime_completion.py` on MPS and on CPU through the installed
wheels. All 19 cases pass on both backends with identical input hashes. Integer
results match the NumPy oracle bit for bit. The CHLO `sinh` case stays within
its predeclared float32 bound. Every inspection report is identical before and
after execution. The measurements describe costs, not acceleration:

- Serial XOR grows with the reduced-axis length. A 1,048,577-element uint64
  reduction has a 143 ms warm median on Metal versus 0.14 ms on CPU. A
  17-row reduction with 65,536 outputs is 0.29 ms on Metal.
- `as_text()` on an unrolled 2,048-operation uint64 program, with 1.6 MB of
  report text, takes about 92 ms per call, and repeated calls cost the same as
  the first. For small programs, a call takes about 1 ms.
- The first execution of the same unrolled program takes 34.1 s on Metal,
  separate from its 0.45 s compilation. Its warm median is 2.6 ms.

The backend exposes no compiler cost or memory analysis, so those values remain
unknown. CPU remains faster for every measured case.

### Device-execution companion

`benchmarks/m1_max_device_execution.json` binds the companion containing
patches `21`–`27` (multi-mode device regions, bounded small control-flow
inlining, fused threadgroup bitonic sort, parallel IEEE 754-safe extrema
reductions, SRAM-promoted and batch-parallel cooperative slabs with the
4,096-element admission cap, `SegmentGroupParallel` sparse reductions with
skip-branch `CaseOp` support, and MLX `compile_simplify` / `compile_fuse` graph
invariant fixes) to its build receipt, 11/11 resolver checks, installed-wheel
hardware qualification, phase-separated CPU-vs-Metal benchmarks, alternating
paired comparisons, GPU-scale crossover sweeps, and unshipped `libIOReport`
hardware telemetry. Its native source identity is
`47bbc4be4721e652332cd7b56922f24a2ecb097c142789d91de6e954774c6293` and its build
identity is `974e6afacba98f544ac1041b771eac7849254469924db76919281d1cb53664ee`.

On the same 32-core Apple M1 Max host (macOS 15.7.2, CPython 3.13.11,
JAX/JAXlib 0.12.0), the rebuilt companion passed all **466 mandatory
installed-wheel cases** without skips or failures (covering 23-bit float32
impulse-basis mantissa preservation for matrix multiplication and 1×1
convolution, adversarial cancellation, extreme-argument `tanh` signed-zero/NaN
checks, parallel extrema reductions with NaN/signed-zero contracts, all six
device-region modes including SRAM-promoted and batched cooperative slabs,
`SegmentGroupParallel` forward/reverse/2nd-order tiled `force-loss`, chunked
dynamic while loops, small-loop/case inlining, and fused multi-key sort), plus
the standalone Poisson example. These are local artifacts, not a publication or
qualification of untested Apple GPUs.

Representative synchronized warm medians, in milliseconds:

| Workload | Capacity / route | CPU | Prior Optimized Metal | Device-Execution Metal | vs Prior Metal | vs CPU |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Two-key sort (`f32` + `i64`) | 128 × 512 (4 arrays) | 8.592 | — | 0.410 | — | 20.93× faster |
| Batched Heun ensemble (`vmap`) | 512 trajs × 512 steps, 8 states | 15.503 | — | 2.573 | — | 6.03× faster |
| Compensated segmented sum | 512 groups × 8 events × 8 ch | 1.872 | — | 0.412 | — | 4.55× faster |
| Batched `searchsorted` (`i32`) | 128 × 512 | 0.565 | — | 0.269 | — | 2.10× faster |
| Poisson PINN update | Width 256, depth 4 (64 pts) | 4.287 | 1.788 | 2.710 | 0.66× | 1.58× faster |
| Streamed sparse forward | 512 recv, `512×4096` tile, comp | 2.203 | 837.410 | 1.836 | 456.11× | 1.20× faster |
| Streamed sparse forward | 512 recv, `512×4096` tile, det | 0.385 | 710.216 | 1.885 | 376.77× | CPU-favored |
| Parallel `jnp.max` (`f32`) | 1,000,000 float32 values | 0.177 | — | 0.333 | — | CPU-favored |
| Ordered indexed map (`lax.map`) | 512 rows, 8 channels | 0.010 | 19.796 | 0.270 | 73.32× | CPU-favored |
| Fixed Heun + reverse (Revolve) | 512 steps, 1 state | 0.156 | 6,678.827 | 28.223 | 236.64× | CPU-favored |
| Fixed Heun + reverse (Revolve) | 512 steps, 128 states | 0.539 | 6,674.414 | 71.178 | 93.77× | CPU-favored |
| Streamed sparse forward | 512 recv, `8×64` tile, det | 0.461 | 710.216 | 34.766 | 20.43× | CPU-favored |
| Streamed sparse forward | 512 recv, `8×64` tile, comp | 0.517 | 837.410 | 44.947 | 18.63× | CPU-favored |
| MACE coupling forward | 256 nodes, streamed (`4×32` tile) | 1.530 | 1,049.646 | 75.127 | 13.97× | CPU-favored |
| MACE energy and forces | 16 atoms, exact | 3.881 | 2,632.658 | 542.759 | 4.85× | CPU-favored |
| MACE energy and forces | 16 atoms, streamed | 3.133 | 986.006 | 408.224 | 2.42× | CPU-favored |
| Prepared Morton query | 512 sources, 128 queries, 8 nbrs | 12.254 | 52.098 | 18.602 | 2.80× | CPU-favored |
| Krylov PCG | `n = 16` | 0.081 | 20.941 | 8.104 | 2.58× | CPU-favored |
| Krylov PCG | `n = 65,536` | 2.575 | 28.365 | 9.400 | 3.02× | CPU-favored |
| Krylov PCG | `n = 1,048,576` | 14.552 | — | 61.742 | — | CPU-favored |

GPU-scale crossover sweeps on the same M1 Max host (synchronized warm medians in milliseconds, all accuracy checks passed):

| Workload | Capacity sweep | CPU (ms) | Metal (ms) | CPU / Metal |
| --- | --- | ---: | ---: | ---: |
| 2D Poisson PINN Laplacian + grad (`w=256, d=4`) | `N = 64` / `1,024` / `4,096` / `8,192` | 4.221 / 20.213 / 90.579 / 212.758 | 2.319 / 4.169 / 10.336 / 19.648 | **1.82×** / **4.85×** / **8.76×** / **10.83×** |
| 2D spectral diffusion (`8 × rfft2/irfft2`) | `64²` / `256²` / `512²` / `1024²` | 0.192 / 1.925 / 4.697 / 15.996 | 1.343 / 1.738 / 2.659 / 3.416 | 0.14× / **1.11×** / **1.77×** / **4.68×** |
| Batched 512-step Heun primal (`state=16`) | `B = 1` / `16` / `128` / `1,024` | 0.059 / 0.375 / 2.744 / 22.402 | 5.777 / 5.959 / 7.820 / 10.212 | 0.01× / 0.06× / 0.35× / **2.19×** |
| Prepared Morton nearest (`q = 512, k = 8`) | `src = 128` / `512` / `1,024` / `4,096` | 20.207 / 32.132 / 60.532 / 61.807 | 18.666 / 26.220 / 37.419 / 45.750 | **1.08×** / **1.23×** / **1.62×** / **1.35×** |

Alternating-order paired benchmarks confirm negligible overhead between
`ordered-map-gather` and `direct-gather` (0.287 ms vs 0.259 ms on Metal) and
between `compensated` and `deterministic` segmented sums (0.324 ms vs 0.343 ms).
All 12 MACE configurations match CPU outputs within `9.68e-5` relative error
(`<= 8.63e-7` on coupling) and all 4 larger MACE-64 configurations (`64 atoms,
32 channels`) match within `7.57e-5`; the width-256 Poisson PINN matches all 500
CPU losses and all 5 sampled derivative checks within `rtol=1e-4, atol=1e-5`
(`relative_l2 = 0.003372`); and streamed sparse `hub-32` plus all `8×64`,
`128×1024`, and `512×4096` tile sweeps pass with zero nonfinite values.

Patch `25`'s 4,096-element cooperative-slab admission cap resolves the earlier
Krylov PCG `n = 65,536` regression (`89.395 ms -> 9.400 ms`, 3.02× faster than
the prior optimized companion), while trading off small-tile MACE coupling
(`256 nodes, streamed 4×32 tile`: `36.970 ms -> 75.127 ms`, still 13.97× faster
than prior `1,049.646 ms`); that regression is retained transparently. CPU
remains the recommendation for unbatched single-trajectory Heun, Krylov PCG,
small-tile (`8×64`) streamed sparse, large-tile 2nd-order `force-loss`
(`1,982–5,035 ms`), batched Heun reverse-mode gradients (`B = 16, 128`:
`3,749–4,084 ms`), and MACE (including MACE-64 at `8,412 ms` streamed vs `240 ms`
CPU). Developer-only `tools/profile_metal_ioreport.py` discovered 442 live
`libIOReport` counters on the M1 Max host (recording e.g. `+12.56 GB/s` DRAM
delta and `+1.37 W` GPU power on `pinn-256-n4096`, `+5.60 GB/s` DRAM delta on
`krylov-1m`, and `+1.26 W` GPU power with `-1.09 GB/s` DRAM delta on
SRAM-resident `batched-heun-1024`); these counters are system-wide (not
process-isolated, including desktop WindowServer activity) and `libIOReport` is
never linked into `phydrax-metal`.
Only complete active/idle pairs from the same trial contribute to a metric or delta. Missing residency pairs leave classification unavailable; a different counter is not a substitute for GPUPH.
