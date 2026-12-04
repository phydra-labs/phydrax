# External solver backends

`phydrax.backends` is the explicit boundary between Phydrax problem contracts and
optional solver runtimes. Importing `phydrax` does not require MPAX, PETSc, SLEPc,
PyAMGCL, CUDA, or AmgX. Backend symbols load from their canonical owners on
first access; importing the facade does not initialize a JAX device.

External providers are never candidates of the native automatic linear policy.
Selecting one is an explicit user decision; an unavailable provider raises
`BackendUnavailableError` with the backend, capability, requirement, and import or
linker evidence. No external path silently materializes a matrix-free operator,
changes provider, or falls back to a native solve.

## Apple Metal environment

`metal_environment(initialize_backend=False)` inspects installed distribution,
entry-point, native-asset, source/build, JAX/JAXlib, and operating-system evidence
without loading the plugin or initializing devices. `assess_metal_environment(facts)`
is the pure equivalent for supplied immutable `MetalEnvironmentFacts`.

```python
from phydrax import config
from phydrax.backends import metal_environment

report = metal_environment(initialize_backend=False)
print(report.successful, report.facts.device_probed)
for issue in report.issues:
    print(issue.code, issue.severity, issue.message)
```

`successful` means the checks represented by those facts succeeded. It is not a
hardware or scientific qualification claim. The default explicit inspection,
`metal_environment()`, additionally probes MPS unless an explicit runtime
selection excludes it or installation assessment already failed.

Metal issues remain separate from the CUDA-specific
`BackendAvailability.environment_issues`. A matching `phydrax-metal` companion
must identify its exact `mps` runtime, source, assets, and JAX/JAXlib pair.
Explicit MPS selection through `config.RuntimeConfig` refuses a known-invalid
installation before applying settings. Competing Apple plugins are refused,
not selected by discovery order.

The Apple candidate profile is single-device float32/complex64 numerical
execution with exact 64-bit integer addressing. It does not authorize float64,
complex128, CUDA providers, Pallas Metal kernels, or distributed execution.
Keep x64 enabled for integer addresses and construct numerical arrays explicitly
in the scientifically admitted precision; x64 enablement alone is not a request
to execute float64 arithmetic.

::: phydrax.backends.MetalEnvironmentFacts

::: phydrax.backends.MetalEnvironmentIssue

::: phydrax.backends.MetalEnvironmentReport

::: phydrax.backends.metal_environment

::: phydrax.backends.assess_metal_environment

## Upstream TPU and oneAPI environments

`phydrax[tpu]` uses the upstream JAX TPU runtime (JAX/JAXlib 0.12.0 and
upstream stable `libtpu` releases matching `0.0.50.*`, requiring native Linux
x86_64 and glibc 2.31 or newer), not a Phydrax-owned native companion; Cloud
TPU provisioning is outside the package's scope. The public Intel oneAPI extra
is currently parked from `pyproject.toml` until upstream ships a matched
JAX/JAXlib 0.12.0 release; the `oneapi_environment` diagnostic helpers remain
available for inspecting existing user-managed Intel oneAPI environments (whose
historical mixed stack paired JAX 0.12.0 with JAXlib/plugin 0.11.2 and an
external Intel compute GPU driver).

`collect_oneapi_environment()` and `collect_tpu_environment()` collect host
facts without calling `jax.devices()` or loading a provider client.
`assess_oneapi_environment(facts)` and `assess_tpu_environment(facts)` are pure
assessments. `oneapi_environment(initialize_backend=False)` and
`tpu_environment(initialize_backend=False)` combine host collection and
assessment by default; request `initialize_backend=True` explicitly to probe
the runtime. Existing JAX import/startup side effects are not covered by the
no-client-initialization guarantee.

Reports expose immutable `facts` and `issues`, including canonical installed
version pairs, selected platforms, probe state, and observed runtime/device
facts when probed. `successful` means the represented assessment has no errors,
not that hardware or scientific qualification passed. An unprobed assessment
cannot establish device availability. CPU execution is never accepted as Intel
or TPU evidence. Upstream distribution, file, and runtime identities remain
upstream identities: no Phydrax native source/build ID is synthesized for them.

```python
from phydrax.backends import oneapi_environment, tpu_environment

for inspect in (oneapi_environment, tpu_environment):
    report = inspect()  # Host inspection only.
    print(report.successful, report.facts.device_probed)
    for issue in report.issues:
        print(issue.code, issue.severity, issue.message)
```

The evidence-free candidate catalogs contain bounded, single-device float32
MLP/PDE differentiation and parameter updates, exact wide integer addressing,
compiled control flow and callback errors, iterative linear solving, and real
Fourier resampling. They are **not release authorization**. Neither the
installation metadata nor software-only tests qualify an Intel GPU or TPU;
hardware qualification remains pending until the installed-wheel qualifier
passes every exact required case on the selected real runtime, without skips.
The support coordinate `execution_device_count=1` names the one selected local
device exercised by the qualifier, not the host's visible topology. Other
visible devices may be recorded but are not thereby qualified.

Keep x64 enabled for exact integer addressing, while selecting numerical dtypes
explicitly. x64 enablement is not evidence of native FP64 arithmetic. The Intel
candidate makes no float64/complex, multi-device, multi-host, MPI, CUDA-provider,
or Pallas-kernel qualification claim. TPU's candidate is float32 with
`matmul_precision="highest"`: on TPU this is six BF16 passes, **not native IEEE
float32 matrix multiplication**. TPU float64, emulated float64, and complex
coordinates are not qualified by these profiles. Native TPU meshes and JAX
collectives remain separate admission mechanisms; these single-device candidate
profiles do not qualify distributed execution.

::: phydrax.backends.oneapi_environment

::: phydrax.backends.assess_oneapi_environment

::: phydrax.backends.tpu_environment

::: phydrax.backends.assess_tpu_environment

## AMD ROCm runtime

`phydrax[rocm10]` selects the matched JAX/JAXlib/AMD plugin (`jax-rocm10-plugin==0.12.0`)
stack from PyPI and admits a compatible system/external ROCm 10.1 runtime
directly, or an optional locally built ROCm 10.1.0 wheelhouse bundle with
`gfx942`, `gfx950`, and `gfx1250` device payloads for MI300/MI350 and published
MI400/CDNA 5 targets. Model names are not an admission allowlist; MI400 coverage
remains provisional and untested on MI400 hardware. When the optional wheelhouse
bundle is installed, its loader selects native libraries and compiler resources
without manual library-path setup. A compatible AMD kernel driver and device
permissions remain external prerequisites.

```python
from phydrax.backends import rocm_environment

report = rocm_environment()  # Host facts only.
for issue in report.issues:
    print(issue.code, issue.severity, issue.message)
observed = rocm_environment(initialize_backend=True)
```

`collect_rocm_environment()` reads installation metadata, the bundle manifest,
and relevant overrides without discovering devices.
`assess_rocm_environment(facts)` is pure. Incomplete or mismatched components,
missing architecture payloads, conflicting installations, and unsafe native
bindings fail admission. Configuration preflight remains device-inert.

The opt-in probe preserves the exception chain on failure and requires the
loaded client to identify ROCm. A generic `gpu` platform, an AMD-looking display
name, CPU results, or installed plugin metadata alone is not runtime identity.
Existing explicit platform selection is preserved. `successful` reports only
represented checks; it is not hardware or release qualification.

Pure JAX routes do not authorize CUDA-only cuDSS, AmgX, QUDA, mpi4jax, compiled
Pallas MACE, or compiled particle-FMM routes. Raw serialized `gpu` platform values
remain unchanged; `accelerator_vendor="amd"` is the resource discriminator.
Packed HIP versions such as `rocm 71626385` do not identify the SDK release.
The bundle's verified component identity and raw client version are retained
separately.

::: phydrax.backends.RocmDeviceFacts

::: phydrax.backends.RocmEnvironmentFacts

::: phydrax.backends.RocmEnvironmentIssue

::: phydrax.backends.RocmEnvironmentReport

::: phydrax.backends.rocm_environment

::: phydrax.backends.assess_rocm_environment

## Spatial Pallas capability boundaries

`PALLAS_SPATIAL_CAPABILITIES` describes the CUDA/explicit-interpreter aggregate,
including float32/float64 distance leaves and the particle-FMM fragment route.
`PALLAS_TPU_SPATIAL_CAPABILITIES` retains implemented **float32 distance and
Morton neighbor/radius leaves only**. It does not declare TPU float64 or compiled
particle FMM: the bounded particle-FMM fragment kernel uses the CUDA-only route.
`pallas_spatial_availability()` returns the capabilities for the selected
runtime, so inspect `availability.capabilities` and require the specific
operation rather than treating any available Pallas device as supporting the
whole aggregate. Unsupported routes refuse rather than executing on CPU.
CPU interpreter tests establish semantics only, not accelerator qualification.

## Common inspection and transfer contract

Every backend publishes immutable `BackendCapabilities` and returns
`BackendAvailability`. Capabilities distinguish host-only from device execution,
assembled from matrix-free support, supported coordinate dtypes, lifecycle support,
and required explicit release. `BackendTransferEvidence` records host-to-device bytes,
device-to-host bytes, and explicit synchronization count for each result.

`BackendAvailability.environment_issues` is a tuple of `CudaEnvironmentIssue`
records (empty by default). cuDSS, AmgX, QUDA, and `cusparse_precond` load lazily
from the matching CUDA companion wheel, with version, component, handler, and
CUDA-major checks.
NVIDIA dependencies are preloaded by absolute path from installed NVIDIA wheels,
not selected through `LD_LIBRARY_PATH`. GPU-direct mpi4jax remains user-provided
and must match JAX's CUDA major.

```python
import jax.numpy as jnp
import phydrax as phx

availability = phx.backends.petsc_availability()
if availability.available:
    availability.require("linear-system")
else:
    print(availability.requirement, availability.reason)
```

::: phydrax.backends.BackendUnavailableError

---

::: phydrax.backends.BackendCapabilities

---

::: phydrax.backends.BackendAvailability

---

::: phydrax.backends.BackendTransferEvidence

---

::: phydrax.backends.AbstractExternalBackend

## CUDA environment

`cuda_environment()` collects host facts, probes the JAX backend, and reports
mapped CUDA libraries through the Linux or Windows observation owner.
`assess_cuda_environment(facts)` assesses an explicit immutable
`CudaEnvironmentFacts` record without collecting host state or initializing a
backend. `CudaEnvironmentReport.successful` means no represented issue has
severity `"error"`; it is not hardware or scientific qualification.

Facts contain `plugins: tuple[CudaPluginInstallation, ...]`, not a deduplicated
tuple of major numbers. Each installation records its canonical distribution,
version, and CUDA major, so two CUDA 13 implementations remain a conflict.
The old `plugin_majors` field is removed without an alias. Facts also retain host
platform/machine, requested major, foreign NVIDIA distributions, wheel library
ownership, selected platforms, backend/probe state, driver/runtime versions,
`backend_error`, `installation_error`, `inspection_error`, and mapped libraries.
Missing inspection evidence is not a clean-library claim.

On Windows, `compiled_cuda_major` identifies the admitted wheel stack, while
`driver_compatibility_version` records the explicit driver API version query.
`runtime_version` remains the JAX client's observed platform version, not a
wheel-generation inference. A compatible newer driver is not foreign CUDA
userland. Linux retains its shared-cudart runtime-major contract.

Windows `runtime_identity` is an immutable tuple of text pairs (convert with
`dict(...)`) holding `linkage="driver-hybrid"`, `owner="display-driver"`,
`runtime_path`/`runtime_sha256`, `driver_path`/`driver_sha256`, and
`driver_dispatch_path`/`driver_dispatch_sha256`. These identify the observed
`nvcudart_hybrid64.dll`, actual `nvcuda64.dll`, and System32 `nvcuda.dll`,
respectively. Observation checks driver ownership and cohort, then hashes mapped
files; it does not call CUDA APIs. Empty identity means unobserved, never
successful qualification. Missing or inconsistent inspection produces
`native-inspection-unavailable`.

The driver cohort is separate from `mapped_libraries` and
`wheel_library_majors`, which describe NVIDIA userland dependencies.
`unowned-cuda-library` refuses Windows userland DLLs without CUDA 13 wheel
ownership, including same-major foreign paths. Other-major cudart/cuBLAS DLLs
remain incompatible. Benchmark environment identity includes the observed driver
cohort independently of the compiled stack/build identity; CPU-selected,
uninitialized processes retain `runtime_identity=None` rather than loading CUDA.

`MappedCudaLibrary.soname` is the loader name: an ELF SONAME or Windows DLL
basename. Its `major` is `None` when unknown; math-library version digits are
not CUDA-major identity. `CudaEnvironmentIssue` records `code`, `severity`,
`message`, and related `paths`. `CudaIssueCode` remains closed and
`CudaIssueSeverity` is `"error"` or `"warning"`.

The mapped-library audit is diagnostic only; companion availability validates
installed identities and preloads NVIDIA wheel dependencies. Provider-specific issues appear in
`BackendAvailability.environment_issues`, not by probing every provider in
`cuda_environment()`. See [Installation](../installation.md#inspect-the-environment)
for usage, every issue code, and remedies.

Companion refusals use `companion-missing`, `companion-invalid`,
`companion-version-mismatch`, `companion-major-mismatch`, or
`native-dependency-missing`. Availability retains these typed issues without
changing the `BackendAvailability` record.

`cuda_native_resources()` snapshots loaded component identities and native memo
partitions without discovering or loading other components. Each partition
reports its component, device, partition key, live entries, declared capacity,
and counted rebuilds. Native state is released by the owned process-exit handler.

cuDSS and AmgX memo partitions are device-local. AmgX also owns its cuBLAS and
cuSPARSE handles, memory pools, allocation bookkeeping, and thread streams per
device; switching devices does not borrow another GPU's allocations.
Provider calls remain serialized and do not constitute a distributed solve.
Releasing a live preparation retires its named memo. Reusing a released or
evicted immutable preparation rebuilds under a fresh native ID without changing
the preparation's token; releasing that stale token cannot retire the rebuilt
entry. Reconstructed entries remain bounded by the device/plan cache capacity
and are reclaimed by eviction or component shutdown.
AmgX drains the owning device before retirement. A failed destroy with uncertain vendor ownership quarantines the remaining hierarchy or resource; another shutdown cannot destroy that handle twice or report it clean. A failed device restoration can be retried only by the original host thread.

cuTENSOR and cuTensorNet teardown is likewise fail-closed. Device
selection/restoration, stream drain, scratch release, and every vendor descriptor,
plan, optimizer, network, and handle destruction status reach the component error
channel. Unestablished cleanup poisons the owning budget and preserves its charge;
repeated release or shutdown cannot relabel that partition clean.

cuEST also selects the owning device and drains its stream before destroying
parameters, plans, bases, workspaces, cuBLAS state, or the stream. If ownership
or drainage cannot be established, it abandons every device-bound handle without
calling a vendor destructor, preserves outstanding workspace charges, and
poisons the partition so later admission cannot report clean reuse.

::: phydrax.backends.cuda_native_resources

---


::: phydrax.backends.cuda_environment

---

::: phydrax.backends.assess_cuda_environment

---

::: phydrax.backends.CudaEnvironmentReport

---

::: phydrax.backends.CudaEnvironmentIssue

---

::: phydrax.backends.CudaEnvironmentFacts

---

::: phydrax.backends.CudaPluginInstallation

---

::: phydrax.backends.MappedCudaLibrary

---

::: phydrax.backends.CudaIssueCode

---

::: phydrax.backends.CudaIssueSeverity

`frontend_index_patch_identity()` returns detached evidence for the authenticated
JAX NumPy indexing, lax slicing, and index-width sources and the Phydrax patch.
It does not initialize a device. A source match records frontend compatibility,
not GPU execution or physical qualification.

::: phydrax.backends.frontend_index_patch_identity


## Distributed and vendor execution capabilities

`BackendDistributionCapabilities` distinguishes global JAX arrays from
rank-local and host-only providers. It records admissible execution scopes,
platforms, collectives, transformations, communicator ownership, process-local
input, distributed output, and topology-changing restart. These fields describe
a provider boundary; an exact `qualification.SupportTuple` is still required
for a hardware support claim.

`JaxCollectiveProvider` is the native named-axis route used inside
`shard_map`, using JAX/NCCL for NVIDIA multi-GPU and multi-node communication.
[Startup coordination](execution.md#bootstrap-before-device-initialization)
automatically handles `srun`/`mpirun` launches; MPI is only a launcher or optional
interop route. `Mpi4JaxCollectiveProvider` is an explicit rank-local MPI route
requiring site-matched `mpi4py` and `mpi4jax` built against the site MPI
runtime (Phydrax does not publish a universal `mpi` extra). Its communicator is caller-owned, and
automatic differentiation and batching remain operation-specific. Host
`mpi4py` traffic must not be interleaved on the same communicator with deferred
device MPI operations. mpi4jax selects GPU transport once per process from
`MPI4JAX_USE_CUDA_MPI`; set it to `1` before importing/using mpi4jax for
`gpu_direct=True`, or `0` for `gpu_direct=False` (host staging), and do not change
it afterward. Direct transport requires a CUDA-enabled mpi4jax build, a CUDA
device, and CUDA-aware MPI: the MPI library actually linked by mpi4py must
report `MPIX_Query_cuda_support() == 1`. Use a site CUDA-aware MPI and build both
mpi4py and mpi4jax against that installation's `mpicc`; use its matching
`mpirun`, not a launcher from another MPI installation. Ordinary PyPI MPI wheels
are built without CUDA support and may shadow the site's MPI. The mpi4jax CUDA
bridge must match the supported CUDA 13 JAX stack and is checked before import,
even for host-staged use. See the [CUDA 13 build recipe](../installation.md#gpu-direct-mpi-interoperability)
using a `CUDA_ROOT` toolkit view, an explicit NVIDIA-wheel RPATH, and
`uv pip install --no-cache --no-build-isolation --reinstall mpi4jax`.
MPI libraries must remain discoverable through RPATH or the deployment's library
path. Direct mode passes device buffers to MPI
without mpi4jax host staging; MPI may still copy internally. CUDA awareness does
not guarantee CUDA IPC or network GPUDirect RDMA. Single-node OpenMPI can use
its CUDA-aware shared-memory transport without UCX, including a copy route when
CUDA IPC export is unavailable. The provider refuses an unqualified direct
route instead of falling back.
Rank-local MPI does not require JAX multi-host initialization; avoid enabling
the independent launcher-detected Phydrax/JAX distributed bootstrap when both
ranks deliberately share one GPU. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` for
that deployment. The CUDA MPI integration test accepts a matching launcher
(and deployment-specific flags) through `PHYDRAX_MPI_LAUNCHER`, and the requested
rank count through `PHYDRAX_MPI_RANKS` (default `2`).

`tools.qualify_cuda_mpi --visible-devices 0,1,2,3 ...` requests four ranks, not a
two-rank subset of four visible devices. Any explicit allocation of at least two
devices is supported by the qualification harness. Each rank must see the exact
allocation; the distinct-GPU cases require unique physical CUDA UUIDs and one
MPI shared-memory domain. The full distinct/shared placement × direct/staged
transport × float32/float64 matrix must pass without skips for that rank count.
The deliberately shared-GPU cases exercise compatibility and are never physical
multi-GPU evidence. Exchanges form a ring (receive from the previous rank, send
to the next); collective references include every rank. Both communicator
generations, supported AD paths, and unsupported-transform refusals are checked.

`benchmarks.cuda_mpi` requires an explicit matching `--ranks N`. Measurements
validate every rank's ownership and complete point/sample sets, then aggregate
the maximum of corresponding synchronized samples, never the maximum of rank
medians. Optional profiling is a separate workload with one bounded artifact
per requested rank (512 MiB each, `N × 512 MiB` total); instrumented timings are
not performance evidence. These are single-host CUDA-aware MPI checks, not
claims of network RDMA or absence of MPI-internal host staging.
The qualifier forwards and records an explicitly supplied `NCCL_NVLS_ENABLE`
deployment setting without selecting a default or retry fallback; MPI/UCX
measurements do not establish NCCL transport support.

The pinned mpi4jax transformation contract is narrower than a generic transpose
of stacked rank outputs: SUM JVP reduces tangents, while SUM VJP returns the
rank-local cotangent; mean VJP divides that local cotangent by communicator size.
The default same-shape `sendrecv` path supports VJP. Its receive argument is
read-only shape/dtype metadata, so Phydrax reuses the input rather than creating
an AD-inactive zero placeholder. Other explicitly supplied receive-buffer
differentiation combinations are not qualified by these checks.
MAX/MIN differentiation and forward-mode `sendrecv` remain unsupported and
refuse explicitly. Use the JIT dispatcher for ordered MPI effects; repeated
AOT `Compiled.__call__` execution loses an effect token in JAX 0.11.2 and is not
a qualified entry point.
The [two-A100 qualification](../installation.md#two-a100-results) distinguishes
large CUDA-IPC exchanges from SUM's internal host staging; `gpu_direct=True`
does not promise GPU-resident reduction.

Vendor profiles are admission envelopes rather than blanket qualification:

| Profile | Platform | Admissible scope |
| --- | --- | --- |
| `NVIDIA_JAX_PROFILE` | CUDA | single-device, multi-device, multi-host |
| `AMD_JAX_PROFILE` | ROCm | single-device, multi-device, multi-host |
| `TPU_JAX_PROFILE` | TPU | float32/bfloat16 admission on the upstream stable runtime; single-device, multi-device, multi-host; Phydrax qualification remains candidate |
| `INTEL_JAX_PROFILE` | oneAPI (`jax-oneapi`) | experimental single-device float32; no MPI or multi-host |
| `APPLE_METAL_PROFILE` | MPS (`phydrax-metal`) | experimental single-device, float32/complex64 |

Mixed vendors execute as separate workflow stages with explicit transfer.
Phydrax does not claim one heterogeneous global JAX mesh.

::: phydrax.backends.BackendDistributionCapabilities

---

::: phydrax.backends.JaxCollectiveProvider

---

::: phydrax.backends.Mpi4JaxCollectiveProvider

---

::: phydrax.backends.mpi4jax_availability

## Lattice kernel providers

`create_lattice_provider("jax-native-lattice" | "quda" | "gpt-grid" | "qlat")`
selects one canonical `LatticeKernelProvider`. The external availability functions
(`quda_availability`, `grid_availability`, `qlat_availability`, and
`optional_lattice_provider_availability`) admit executable adapter prerequisites,
not merely importable packages. Construction refuses unavailable runtimes; no
adapter silently substitutes native JAX execution.

Gauge operations take canonical `(site, direction, color, color)` links, `beta`,
an owned-output mask, and explicit `lattice_shape` and `periodic` keyword arguments.
Site ordering is C order. Action masks are `(site, plane)` with planes ordered
by ascending `mu < nu`; force masks are `(site, direction)`. Native JAX supports
periodic axes and bounded halo-extended blocks, excluding faces that leave bounded
axes. External adapters currently support single-process periodic 4D SU(3)
lattices; their action requires full ownership, while force supports output masks.
The QUDA and Grid adapters additionally require even lattice extents; QUDA
requires Wilson `r=1`.
No external adapter currently declares distributed halo exchange or MPI reductions.

Fermion operations consume canonical Wilson/clover-Wilson operators and
`(site, spin, color)` spinors (an optional final RHS axis denotes a block).
They execute the full Dirac action, including mass, spacing, boundary phases,
spin-basis conversion, and supplied local clover blocks—not just the library's
raw hopping term. The adjoint flag denotes the Hermitian adjoint.
QUDA uses Wilson hopping with faithful spin-basis conversion, including arbitrary
validated gamma bases, and applies the operator's arbitrary local clover blocks
on device through the native JAX clover owner; it does not replace those blocks
with QUDA's gauge-generated clover term.

| Provider | Operations | Dtypes | JAX transformations |
| --- | --- | --- | --- |
| Native JAX | Gauge action/force, Wilson/clover/block, projected halo | complex64/complex128 | jit, vmap, jvp, vjp, rematerialization |
| QUDA | Gauge action/force, Wilson/clover/block | complex64/complex128 | jit (device-resident public JAX FFI); no autodiff |
| Grid/gpt | Gauge action/force, Wilson/clover/block | complex64/complex128 | eager only |
| Qlat | Gauge action/force | complex128 | eager only |

QUDA executes through the companion's public JAX FFI handlers without host-staged
callbacks. Every call reloads device gauge links; only the scalar action result
crosses to the host. Calls synchronize XLA inputs and await QUDA completion, so
they are explicit synchronization points. A process mutex serializes QUDA's
global runtime. Only one JAX process is supported; the first call initializes one
CUDA device and later calls on another device are refused.

When unset, `QUDA_RESOURCE_PATH` defaults to
`$XDG_CACHE_HOME/phydrax/quda/<build hash>/<QUDA variant>` (using `~/.cache` when
`XDG_CACHE_HOME` is unset). The variant is QUDA's own tune-cache key (CPU
architecture, compiled GPU architectures, CUDA compiler version), so development
and release builds never share a tune cache that QUDA would reject. An explicit
resource path is preserved. The owned exit
handler calls `endQuda`.

CPU adapters explicitly transfer arrays to their host runtime. External adapters
declare no automatic differentiation; differentiating through them is refused
rather than returning an incorrect derivative. Provider status preserves runtime
and version evidence.

::: phydrax.backends.quda_availability

::: phydrax.backends.create_lattice_provider



## Clarabel conic programming

Clarabel is an optional host interior-point backend for LP, QP, and the public
Phydrax cone product. Install `phydrax[solvers]` and select
`ClarabelInteriorPoint` explicitly. The initial qualification targeted
Clarabel 0.11.1; the extra allows `clarabel>=0.11.1,<0.12`. The provider retains
settings and version evidence; the optimization adapter maps cone and bound
layouts, restores rotated-SOC coordinates, and independently audits
original-coordinate KKT residuals and rays.

Clarabel execution transfers dense or canonical sparse program data to SciPy CSC on
the host. It is not JIT-compatible and exposes no PhydraX differentiation mode. No
native or other external method is selected after a Clarabel failure.

`NativeHomogeneousConic` is the separate accelerator-resident PhydraX method over
the same canonical coordinates, cone ordering, tolerances, result, and audit surface;
it is not Clarabel code running on an accelerator.

::: phydrax.backends.ClarabelBackend

---

::: phydrax.backends.ClarabelPlan

---

::: phydrax.backends.PreparedClarabel

---

::: phydrax.backends.clarabel_availability

---

::: phydrax.backends.prepare_clarabel

## SCIP mixed-integer programming

SCIP is an optional host MILP provider installed with `phydrax[solvers]`.
The adapter was introduced against PySCIPOpt 6.2.1; the extra allows
`pyscipopt>=6.3.0,<7`. Provider evidence records the version actually used.

`SCIPMixedInteger` consumes canonical `LinearProgram` data through PySCIPOpt;
the canonical program remains the source of truth and every returned incumbent
passes the same independent mixed-integer primal audit as native search.

The initial adapter is deliberately narrow: assembled MILP, full incumbent
starts, typed deterministic settings, and explicit model release. It does not
expose arbitrary SCIP parameters, Python constraint-handler plugins, conic
constraints, or nonlinear expressions. One thread is the deterministic
default.

SCIP's termination and dual bound are provider evidence rather than an
independently verified Phydrax branch proof. A result can therefore be
`provider_solved` and primal-feasible while `certified` and `successful` remain
false. Native audited branch-and-bound remains the independently certified
route until an external exact proof artifact is verified.

::: phydrax.backends.SCIPBackend

---

::: phydrax.backends.SCIPPlan

---

::: phydrax.backends.scip_availability

---

::: phydrax.backends.prepare_scip

## HiGHS linear, quadratic, and mixed-integer programming

HiGHS is an optional host LP, convex QP, and MILP provider installed with
`phydrax[highs]` (`highspy>=1.10.0,<2`) and exposed lazily through
`phydrax.backends.highs` and `phydrax.backends`. `HiGHSPlan` fixes deterministic
solver tolerances, iteration/node limits, presolve, seed, and thread count
(default `threads=1`). Optimization callers select it explicitly via
`phydrax.optim.HiGHSConvex` (for LP, convex QP, and zero/nonnegative conic
programs) or `phydrax.optim.HiGHSMixedInteger` (for MILP); every returned primal
and dual solution or incumbent passes Phydrax's independent audit.
HiGHS MILP results that stop at a configured positive gap report `GAP_REACHED`,
not a completed search.

::: phydrax.backends.HiGHSBackend

---

::: phydrax.backends.HiGHSPlan

---

::: phydrax.backends.PreparedHiGHS

---

::: phydrax.backends.highs_availability

---

::: phydrax.backends.prepare_highs

## FINUFFT and cuFINUFFT nonuniform Fourier transforms

`phydrax.backends.nufft` provides lazy host (`finufft`) and optional CUDA
(`cufinufft`) inspection and execution boundaries for Type-1, Type-2, and Type-3
nonuniform Fourier transforms. Install `phydrax[nufft]` and select
`route="finufft"` explicitly on `NonuniformFourierPlan` or
`NonuniformFourierType3Plan`; installing `finufft` never alters native `"direct"`,
`"chunked"`, or `"gridded"` routes. `cufinufft_availability()` requires a CUDA
JAX runtime, a compatible cuFINUFFT library, and CuPy. For Type-1 and Type-2,
`PreparedNonuniformFourier.provider_name` records the provider selected during
preparation; subsequent applications cannot silently switch from GPU to CPU.
Type-3 uses CPU FINUFFT. External plans are constructed inside a host callback
per application; the cuFINUFFT route is not a zero-copy JAX FFI kernel.

::: phydrax.backends.FINUFFTBackend

---

::: phydrax.backends.CuFINUFFTBackend

---

::: phydrax.backends.nufft_availability

---

::: phydrax.backends.cufinufft_availability

---

::: phydrax.backends.require_finufft

---

::: phydrax.backends.require_cufinufft

## FLINT exact arithmetic and symbolic algebra

`phydrax.backends.flint` is an optional runtime-only host boundary to
`python-flint` (LGPL-3.0, installed separately via `phydrax[flint]` and never
bundled in Phydrax wheels). It exposes exact integer rank, determinant, and Smith
invariant factors, exact rational linear solves, univariate polynomial GCD,
square-free decomposition, resultant, discriminant, and real-root isolation, as
well as `prepare_flint_symbolic` / `execute_flint_symbolic` for
`phydrax.algebraic.ExactSymbolicPlan`. When `python-flint` is absent,
`flint_availability().available` is false and pure-Python exact arithmetic
remains canonical.

::: phydrax.backends.FLINTBackend

---

::: phydrax.backends.flint_availability

---

::: phydrax.backends.require_flint

---

::: phydrax.backends.prepare_flint_symbolic

---

::: phydrax.backends.execute_flint_symbolic

---

::: phydrax.backends.flint_integer_rank

---

::: phydrax.backends.flint_integer_determinant

---

::: phydrax.backends.flint_smith_invariant_factors

---

::: phydrax.backends.flint_rational_solve

---

::: phydrax.backends.flint_univariate_gcd

---

::: phydrax.backends.flint_univariate_square_free

---

::: phydrax.backends.flint_univariate_resultant

---

::: phydrax.backends.flint_univariate_discriminant

---

::: phydrax.backends.flint_isolate_real_roots

---

## CVXPY canonicalization interoperability

CVXPY is an optional host modeling boundary, not a solver fallback.
`cvxpy_availability` inspects it lazily. Supported real continuous problems are
canonicalized to sparse LP/QP/product-cone data by `import_cvxpy_problem`; variable
slices and parameter topology live in `CVXPYProgramBinding`. Complex graphs, custom
atoms outside the supported canonical cones, graph-topology refresh, and mixed
integer models fail closed.

`refresh_cvxpy_program` re-canonicalizes parameter values and rejects any changed
cone ordering, sparse relation, variable slice, or canonical inverse map.
`restore_cvxpy_solution` sends canonical primal and cone-dual coordinates through
CVXPY's recorded solving-chain inverse data, restoring original variable and
constraint-dual values with their canonical signs.
::: phydrax.backends.cvxpy_availability

---

::: phydrax.backends.CVXPY_CAPABILITIES

## Optional prepared tensor CUDA execution

`phydrax[cuda13,cuda13-tensor]` adds explicitly selected cuTENSOR
(Linux/Windows) and cuTensorNet (Linux) implementations beneath
`phydrax.tensor_network`. Neither intercepts ordinary `ein.contract`, matrix
multiplication, or native symmetry-sector execution. See the
[prepared tensor contract](tensor_network.md).

`ContractionExecutionPolicy` selects the executor independently of an imported
path or `ContractionPathPlanner`. The latter performs bounded, shape-only
cuTensorNet planning, while its returned path still passes native schedule and
resource admission. Numerical arrays remain dynamic; current values are rebound
for every call. Descriptor reuse is not numerical-result caching.

The admitted numerical surface covers real/complex 32-/64-bit values, explicit
computation/accumulation precision, and native-owned derivative actions through
order two. Unsupported transformations, precision, layout, or resource requests
refuse explicitly. Vendor workspace/cache budgets count external device storage;
opaque vendor host descriptor bytes remain unknown.

Native host slice placement/checkpoint reduction remains separate from pure
device-local numerical execution. It is not differentiable orchestration and
does not silently enable vendor MPI or hidden slicing. Candidate declarations
are not hardware or release qualification.

## Optional cuEST molecular integrals

Optional cuEST molecular integrals pair `phydrax[cuda13]` (which carries the
small companion wrapper) with a separately built local wheelhouse
`phydrax-cuest` C-runtime wheel (parked from public PyPI extras). Native Gaussian, molecular SCF,
convergence, units, result evidence, and PES owners remain authoritative.
The selected profile is nonperiodic all-electron real-FP64 integer DF-RHF with
analytic first nuclear forces—not exact ERIs, a vendor SCF engine, arbitrary
autodiff, or analytic Hessians.

The integral definition includes the actual orbital/auxiliary basis, fitting,
screening, and precision choices. Explicit bound geometry is reused through SCF
and associated force work; changing coordinates or a prepared recipe requires
the owning rebind/restore path. A density-factor fast path must certify the
actual current density, including damping, rather than substituting the newest
orbitals. Same-definition energy/Pulay/force and stationary checks are retained.
See [molecular electronic structure](../guides_computational_chemistry.md) and
the [typed production workflow](../guides_production_computational_chemistry.md).

## Site cuDecomp transposes

`cudecomp_availability` discovers the explicitly supplied site component.
`CudecompBackend` does not create an independent MPI world or imply actual
hardware qualification. The numerical owner is the distributed spectral
substrate: regular divisible three-dimensional slabs, one GPU per rank on one
host, explicit complex64/complex128, exact source/target layout validation, and
bounded known scratch.

Local JAX FFTs, normalization, mathematical adjoints, and native scientific
owners remain unchanged. Canonical pencil layouts, local guarded transforms,
unsupported dimensions, batching, and rematerialization refuse explicit
cuDecomp selection instead of falling back or replacing the native pencil
schedule. Payload packing and opaque resident bytes are reported separately.
See [execution ownership](execution.md#supervised-site-mpi-and-ordered-vendor-collectives).

::: phydrax.backends.CudecompBackend

::: phydrax.backends.cudecomp_availability

::: phydrax.backends.CUDECOMP_CAPABILITIES

## cuDSS (native)

The Linux x86-64 and aarch64 CUDA 13 companion provides cuDSS through
`phydrax[cuda13]`. Inspect `cudss_availability`, then select
`SparseLDLT(provider="cudss", factor_cache_capacity=8)` explicitly.
Importing Phydrax does not load the companion or initialize CUDA.

The local provider accepts sorted canonical 32-bit CSR structure and real
float32/float64 symmetric systems, including shared-pattern numeric value
batches. It retains symbolic analysis across `phydrax.linalg.refresh`, reuses
factors for true multiple RHS, and supports `phydrax.linalg.release` to retire
memo entries early. Ordinary device-local preparations retire only their owned
IDs on the executing device, preserving same-plan factors on other devices.
An MG preparation retires its complete host-owned partition because refresh and
read reconstruction can create descendant IDs that never reach Python. This
also releases the ordered device-group reservation before another overlapping
group is admitted. Refinement and original-coordinate residual certification
remain native Phydrax operations.

Each local/MG plan has a separate bounded native factor-cache partition; the
positive `factor_cache_capacity` participates in policy and plan identity.
Evicted state is rebuilt from call operands, so release or eviction does not
invalidate a prepared value. Solve provenance reports exact int32
`native_rebuilds`.
Use `cuda_native_resources()` to inspect live entries, capacities, and rebuilds.
Failed resident numeric refresh retires the affected memo before releasing its
operation lock. The error reaches the caller, and the original preparation's
next solve rebuilds from its original operands rather than reusing partial factors.

`SparseLDLT.execution` is a `CudssExecutionPolicy`:

| Mode | Ownership and admission |
| --- | --- |
| `local` | Existing device-local CSR and value-batch lifecycle |
| `mg` | Explicit ordered 2/4/8-GPU group in one process; one full CSR/RHS on the first initiating device, vendor-owned peer streams/scratch, one group solve, no distributed input or matrix batching |
| `mgmn` | Explicit unpadded rank-local CSR, one GPU per process on the same host, exact site-linked GPU-aware MPI/shim provenance and authenticated live collective lease; separate `collective` and `cudss_mgmn` DSOs, not universal companion-wheel components |

The native lease proves that every participating MPI rank belongs to one
`MPI_COMM_TYPE_SHARED` domain in addition to authenticated local process
supervision. Vendor MGMN potential is not an admitted multi-host Phydrax
execution profile.

`cudss_availability(execution_mode=...)` and
`sparse_provider_capabilities("cudss", execution_mode=...)` distinguish artifact
availability and mode capabilities. Neither allocates a group nor certifies
transport. MG refuses capture and conflicting live vendor reservations.
MGMN requires the lease owner's explicit invocation boundary: dynamic live
tickets, actual transformed all-rank schedule agreement, effect/token ordering,
stream completion, and explicit collective retirement. Numerical invocation
takes only an explicitly staged host-only `CollectiveProgram`; its owned graph
supplies the schedule and the exact associated executable. Invocation does not
retrace or execute arbitrary Python callbacks. User-code staging belongs to the
named preparation boundary. A side-effect flag or process-local registry
integer alone is not this contract. Site MPI is not bundled, and
`CUDSS_COMM_LIB`/arbitrary loader search paths are not accepted communication
library provenance.

The pinned NVIDIA CUDA 13
[cuDSS 0.8.0 redistribution index](https://developer.download.nvidia.com/compute/cudss/redist/redistrib_0.8.0.json)
supplies `src/cudss_commlayer_openmpi.cu` in its 0.8.0.10 archive.
`native/cuda/src/cudss_mgmn/commlayer/CMakeLists.txt` builds that unmodified,
SHA256-pinned source against an explicit GPU-aware site OpenMPI prefix and the
wheel-owned CUDA 13 toolchain. Both host and device communicators use MPI; the
site recipe records source/interface/MPI hashes and build identity. It neither
copies vendor source into the repository nor accepts a prebuilt shim merely
because its SONAME is compatible.

For authorized distribution, the standalone shim install stages the NVIDIA
source's BSD-3-Clause terms and `communication-build.json` alongside the shim,
without bundling the site MPI runtime.

`memory_mode="hybrid"` remains the existing vendor hybrid-memory choice.
`CudssMemoryPolicy(hybrid_device_limit_bytes=...)` applies a checked
factorization/solve device limit after analysis; it does not bound analysis,
host factors, pinned pages, or other live states. Certified all-phase bounds
and host-limit requests are refused. `diagnostics.external_memory` retains
per-calling-device vendor estimates, with unknown host aggregation rather than
an inferred sum or RSS-derived bound. `provider_estimate` evidence cannot
satisfy a certified memory envelope.

Local cuDSS retains its partial positive/negative inertia report without
claiming reliable zero inertia. MG/MGMN inertia is unknown: the documented
diagonal-query reorderings are not supported in those modes. Consequently no
mode gains structured-IPM admission from multi-GPU execution. No unavailable or
insufficient-inertia execution falls back to another provider.

See the [linear-solve ownership contract](linalg.md#cudss-memory-and-execution-ownership)
and NVIDIA's pinned cuDSS 0.8
[advanced features](https://docs.nvidia.com/cuda/cudss/0.8.0/advanced_features.html),
[memory/data queries](https://docs.nvidia.com/cuda/cudss/0.8.0/types.html), and
[execution/distribution functions](https://docs.nvidia.com/cuda/cudss/0.8.0/functions.html).

::: phydrax.backends.CudssBackend

---

::: phydrax.backends.CUDSS_CAPABILITIES

---

::: phydrax.backends.cudss_availability

---

## MPAX mathematical programming

MPAX 0.2.4 is an optional device backend for assembled LPs and convex QPs. Install
the compatible `mpax==0.2.4` wheel separately, then select `MPAXraPDHG` for LP/QP
or `MPAXr2HPDHG` for LP only. MPAX's Darwin x86_64 wheel pins an incompatible JAX,
so Phydrax does not publish an unsatisfiable cross-platform `mpax` extra.
Phydrax maps inequality and dual signs explicitly, preserves native variable bounds,
and independently audits the original unscaled program before assigning an optimal,
infeasible, or unbounded status.

MPAX's default JIT loop is not reverse-mode differentiable. Algorithmic
differentiation requires `unroll=True`, a finite iteration capacity, and
`ConvexDifferentiationPolicy("algorithmic")`. It is not implicit KKT sensitivity.
Warm starts require an MPAX method configured with `warm_start=True`.

`MPAXPlan(representation="sparse")` requests the provider's assembled sparse LP/QP
surface; `"dense"` remains explicit. This does not accept arbitrary PhydraX callback
operators or general SOC/PSD/exponential/power cones. MPAX may use multiplication-only
iterations internally, but `supports_matrix_free` remains false for callback input.

::: phydrax.backends.MPAXBackend

---

::: phydrax.backends.MPAXPlan

---

::: phydrax.backends.PreparedMPAX

---

::: phydrax.backends.mpax_availability

---

::: phydrax.backends.prepare_mpax

---

## PETSc KSP and SNES

The PETSc KSP path accepts an unbatched square `LinearSystem` whose operator and
optional preconditioning operator expose sorted canonical CSR storage through
`AbstractSparseLinearOperator`. The two operators retain distinct identities and
PETSc handles: the action matrix is not silently replaced by the preconditioning
matrix. `PETScKSPPolicy` makes KSP type, PC type, tolerances, options, and
preconditioner reuse explicit. Convergence is determined from PETSc's reason and an
independently recomputed Phydrax residual, never from iteration count alone.

```python
matrix = jnp.asarray([[4.0, -1.0], [-1.0, 3.0]])
rows, columns = jnp.nonzero(matrix)
relation = phx.sparse.EdgeRelation(
    columns,
    rows,
    source_size=2,
    target_size=2,
)
space = phx.linalg.ArraySpace((2,), dtype=matrix.dtype)
operator = phx.sparse.SparseCoordinateOperator(
    relation,
    matrix[rows, columns],
    source=space,
    target=space,
    operator_id="external-backend-example",
)
system = phx.linalg.LinearSystem(operator, problem_id="external-backend-system")
right_hand_side = jnp.asarray([1.0, 2.0])

if phx.backends.petsc_availability().available:
    policy = phx.backends.PETScKSPPolicy(
        ksp_type="gmres",
        pc_type="ilu",
        reuse_preconditioner=True,
    )
    plan = phx.backends.plan_petsc_linear(system, policy)
    prepared = phx.backends.prepare_petsc_linear(plan)
    result = phx.backends.solve_petsc_linear(prepared, right_hand_side)
```

`PETScSNESPolicy(jacobian_mode="matrix-free")` is the nonlinear default and asks
PETSc for a matrix-free/JFNK Jacobian. `jacobian_mode="dense-autodiff"` is a separate,
user-declared mode guarded by maximum dimension and byte limits. Neither mode is
chosen as a fallback for the other. PETSc execution is host-only and is not a JIT or
autodiff boundary; use native `phydrax.nonlinear` methods when transformed execution
is required.

::: phydrax.backends.PETScBackend

---

::: phydrax.backends.PETScKSPPolicy

---

::: phydrax.backends.PETScSNESPolicy

---

::: phydrax.backends.PETScLinearPlan

---

::: phydrax.backends.PreparedPETScLinearSolve

---

::: phydrax.backends.PETScLinearResult

---

::: phydrax.backends.PETScLinearDiagnostics

---

::: phydrax.backends.PETScNonlinearPlan

---

::: phydrax.backends.PreparedPETScNonlinearSolve

---

::: phydrax.backends.PETScNonlinearResult

---

::: phydrax.backends.PETScNonlinearDiagnostics

---

::: phydrax.backends.PETScProvenance

---

::: phydrax.backends.petsc_availability

---

::: phydrax.backends.plan_petsc_linear

---

::: phydrax.backends.prepare_petsc_linear

---

::: phydrax.backends.solve_petsc_linear

---

::: phydrax.backends.refresh_petsc_linear

---

::: phydrax.backends.plan_petsc_nonlinear

---

::: phydrax.backends.prepare_petsc_nonlinear

---

::: phydrax.backends.solve_petsc_nonlinear

---

::: phydrax.backends.refresh_petsc_nonlinear

## SLEPc EPS

The SLEPc backend consumes `phydrax.linalg.eigen.GeneralEigenproblem`. Its default
`operator_mode="shell"` maps PETSc shell matrix actions directly to Phydrax operator
applications in canonical coordinates, including adjoint actions for two-sided
left/right solves. `operator_mode="csr"` instead requires canonical sparse storage.
Shift-invert and Cayley modes require the assembled CSR path plus explicit
`SLEPcSTOptions`; requesting either transform with a shell is rejected rather than
materialized.

The result retains the SLEPc convergence reason and partial count, then independently
checks selected count, original-pencil right and left residuals, pairing, and
biorthogonality. The prepared PETSc/SLEPc objects own host resources and must be
released explicitly.

```python
if phx.backends.slepc_availability().available:
    problem = phx.linalg.eigen.GeneralEigenproblem(operator)
    selection = phx.linalg.eigen.GeneralEigenSelection(
        "largest-real",
        count=1,
    )
    policy = phx.backends.SLEPcEigenPolicy(
        selection,
        operator_mode="shell",
    )
    plan = phx.backends.plan_slepc_eigensolve(problem, policy)
    prepared = phx.backends.prepare_slepc_eigensolve(problem, plan)
    try:
        result = phx.backends.slepc_eigensolve(prepared)
    finally:
        phx.backends.release_slepc_eigensolve(prepared)
```

::: phydrax.backends.SLEPcBackend

---

::: phydrax.backends.SLEPcEigenPolicy

---

::: phydrax.backends.SLEPcSTOptions

---

::: phydrax.backends.SLEPcEigenPlan

---

::: phydrax.backends.PreparedSLEPcEigenSolve

---

::: phydrax.backends.SLEPcEigenResult

---

::: phydrax.backends.SLEPcEigenDiagnostics

---

::: phydrax.backends.SLEPcEigenProvenance

---

::: phydrax.backends.slepc_availability

---

::: phydrax.backends.plan_slepc_eigensolve

---

::: phydrax.backends.prepare_slepc_eigensolve

---

::: phydrax.backends.slepc_eigensolve

---

::: phydrax.backends.refresh_slepc_eigensolve

---

::: phydrax.backends.release_slepc_eigensolve

## PyAMGCL and NVIDIA AmgX

Both AMG providers accept only square canonical-CSR `LinearSystem` problems with real
32- or 64-bit coordinates. The plan fingerprints the exact sparsity pattern and an
immutable, recursively canonicalized configuration. Numeric refresh preserves the
pattern and increments the numeric version; structural drift is an error.

PyAMGCL is a host provider. Its result reports iteration or reason data only when
the binding exposes them; missing counters remain absent. AmgX uses the CUDA
companion's public JAX FFI for device-resident, jittable execution, without
automatic differentiation. Its dDDI specialization promotes float32 buffers to
float64 and casts results back; `provenance.promoted_to_float64` records this.
The companion synchronizes the XLA stream before and after AmgX work, so these
calls are explicit synchronization points despite keeping numerical arrays on
device. Restricting compiled modes to dDDI does not prune solver algorithms.

`AmgXPolicy(hierarchy_cache_capacity=2)` declares a positive per-plan native
hierarchy-cache capacity and includes it in policy identity. Native refresh
replaces coefficients and resets the solver in place when resident, while
`refresh_amgx` returns an independent preparation. The old value remains usable:
its next solve rebuilds its original hierarchy once and counts that rebuild.
Evicted state is also rebuilt from complete operands. Diagnostics expose per-RHS
`native_status`, `iterations`, and `native_residual_norm`, plus `native_rebuilds`;
independent residual verification remains JAX-side. `release_amgx` is idempotent
and optional: it retires entries early without invalidating preparations. A
subsequent solve rebuilds state and records that work in `native_rebuilds`.
If coefficient replacement or resetup fails, native work is drained and the
affected memo is retired before the error returns. The original preparation
remains reconstructible; failed resetup never becomes a usable partial hierarchy.
AmgX initialization/finalization is reference counted inside the companion.
The owned exit handler releases native state and finalizes loaded components.

`AmgXPolicy` also exposes coupled-block and tolerance-caching controls:

- `block_size` (default `1`, positive integer dividing the system dimension)
  declares the nodal vector-DOF block size for component-aware residual checks
  and noise guarding;
- `noise_guard` (`AmgXNoiseGuardMode`: `"none"`, `"component-relative"`, or
  `"block-zero-noise"`) and `component_noise_floor` (default `1e-12`) protect
  multi-component solves whose nominally zero components carry floating-point
  noise. Under `"component-relative"`, components whose RHS norm exceeds
  `component_noise_floor * ||rhs||` (and is positive) are marked active, and
  JAX-side convergence checks both the global relative residual and every
  active component's relative residual against the configured tolerance. Under
  `"block-zero-noise"`, inactive noise-only component blocks are additionally
  zeroed in the RHS before invoking AmgX while retaining the same
  active-component residual check. When residual verification accepts a solve
  whose native status was nonzero, `provider_reasons` records
  `"verified-under-noise-guard"`;
- `quantize_tolerance_decade` (default `False`) rounds `solver.tolerance` down
  to the nearest decade (`10**floor(log10(tolerance))`) for the effective AmgX
  configuration and native setup-cache key, avoiding repeated hierarchy rebuilds
  when outer forcing tolerances vary continuously while retaining the policy's
  declared convergence tolerance.

Default values preserve canonical `policy_id` fingerprints; non-default values
participate in policy and plan identity.

```python
if phx.backends.amgx_availability().available:
    plan = phx.backends.plan_amgx(system, phx.backends.AmgXPolicy())
    prepared = phx.backends.prepare_amgx(system, plan)
    try:
        result = phx.backends.solve_amgx(prepared, right_hand_side)
    finally:
        phx.backends.release_amgx(prepared)
```

::: phydrax.backends.PyAMGCLBackend

---

::: phydrax.backends.PyAMGCLPolicy

---

::: phydrax.backends.PyAMGCLPlan

---

::: phydrax.backends.PreparedPyAMGCL

---

::: phydrax.backends.AmgXBackend

---

::: phydrax.backends.AmgXNoiseGuardMode

---

::: phydrax.backends.AmgXPolicy

---

::: phydrax.backends.AmgXPlan

---

::: phydrax.backends.PreparedAmgX

---

::: phydrax.backends.AMGSolveResult

---

::: phydrax.backends.AMGSolveDiagnostics

---

::: phydrax.backends.AMGProvenance

---

::: phydrax.backends.AMGSolveStatus

---

::: phydrax.backends.pyamgcl_availability

---

::: phydrax.backends.amgx_availability

---

::: phydrax.backends.plan_pyamgcl

---

::: phydrax.backends.prepare_pyamgcl

---

::: phydrax.backends.solve_pyamgcl

---

::: phydrax.backends.refresh_pyamgcl

---

::: phydrax.backends.plan_amgx

---

::: phydrax.backends.prepare_amgx

---

::: phydrax.backends.solve_amgx

---

::: phydrax.backends.refresh_amgx

---

::: phydrax.backends.release_amgx

## Accelerated atomistic Pallas kernels

`phydrax.backends.atomistic` is the admission owner for the accelerated MACE
edge-coupling kernels (`phydrax.nn.atomistic.MACEAcceleratedCoupling`). These
kernels are written once against JAX Pallas Mosaic GPU, where one warpgroup of
`WARPGROUP_LANES = 128` lanes owns a channel tile. They have five
receiver/source/radial/harmonic/coefficient roles (`MACECouplingRole`), whose
backend problem kinds are given by `mace_coupling_problem_kind(role)`. A
streamed relation owns the fragment schedule and calls these kernels as its
whole-fragment aggregator. No target substitutes ordinary JAX for a kernel. The
ordinary-JAX streamed route remains the portable reference.

`pallas_atomistic_availability(target)` returns `BackendAvailability` for one
`AtomisticAccelerationTarget`:

| Target | Lowering | Admission |
| --- | --- | --- |
| `"cuda"` | `"pallas_mosaic_gpu"` | Active NVIDIA CUDA client with the actual Mosaic compiler and an admitted compute capability: exactly 8.0, 9.0, 10.0, 10.3, 12.0, or 12.1. Hardware capability alone does not admit a runtime without Mosaic. |
| `"cpu_interpret"` | `"pallas_mosaic_gpu_interpret"` | Always available. The CPU Mosaic GPU interpreter executes the same kernel bodies for semantic reference verification. |

HIP/ROCm and TPU are not implemented targets. `AtomisticKernelTarget(target)`
resolves and refuses an unavailable target at construction. `target_id` includes
device kind, compute capability, platform version, JAX/jaxlib versions, and
`compiler_id`, which binds the admitted runtime/compiler build and capabilities.
Reprepare compiler-bound artifacts after this identity change.

`AtomisticKernelAdmission(request, target, limits=ATOMISTIC_KERNEL_LIMITS)`
admits one `AtomisticKernelRequest` before execution. Each of the following
raises a refusal error:

- `accumulation="fast"`: only receiver-owned `"deterministic"` or
  `"compensated"` accumulation is implemented, so atomic scatter is refused;
- a channel tile that is not a power-of-two multiple of 128 lanes, or any
  channel/receiver/edge tile above `maximum_tile`;
- more reduction programs than `maximum_reduction_programs`;
- a coupling degree, path count, or coefficient count outside the admitted
  limits;
- a planned per-program workspace above `maximum_workspace_bytes`;
- a derivative order above `maximum_derivative_order`;
- declared fragment operand/result bytes above the caller's explicit
  `fragment_budget_bytes`.

`AtomisticKernelLimits.maximum_workspace_bytes` is a planning bound computed
from static structure and tiles, not a measured occupancy, register, or
shared-memory figure. `AtomisticKernelPrecision` admits `"float32"` and
`"float64"`.

Admission is not qualification. For `"cpu_interpret"`,
`qualification_scope` states that it is reference verification and not GPU
correctness, performance, or memory qualification; interpreter runs are not GPU
performance evidence. For `"cuda"`, admission names a runtime-admitted CUDA
candidate on the resolved device at the requested precision. Numerical,
derivative, and performance qualification of that `(device, precision)` tuple
is separate evidence. No CUDA tuple has been hardware-qualified, and
`PALLAS_ATOMISTIC_CAPABILITIES` describes the provider boundary only.

::: phydrax.backends.pallas_atomistic_availability

---

::: phydrax.backends.PALLAS_ATOMISTIC_CAPABILITIES

---

::: phydrax.backends.AtomisticKernelTarget

---

::: phydrax.backends.AtomisticKernelRequest

---

::: phydrax.backends.AtomisticKernelLimits

---

::: phydrax.backends.ATOMISTIC_KERNEL_LIMITS

---

::: phydrax.backends.AtomisticKernelAdmission

---

::: phydrax.backends.mace_coupling_problem_kind

---

::: phydrax.backends.MACECouplingRole

---

::: phydrax.backends.AtomisticAccelerationTarget

---

::: phydrax.backends.AtomisticKernelLowering

---

::: phydrax.backends.AtomisticKernelPrecision

---

::: phydrax.backends.WARPGROUP_LANES

## Polynomial geometry providers

The HomotopyContinuation boundary is a host-only numerical polynomial provider.
Callers supply a hash-pinned Julia executable and project containing the supported
package version. Preparation verifies the executable, project, manifest, worker, and
package identities; execution uses a fresh bounded no-shell process. Phydrax never
installs Julia packages, evaluates caller source, or silently falls back to a native
root method.

The Macaulay2 boundary is a separately installed exact symbolic provider. It accepts
only canonical integer, rational, or prime-field sparse polynomial data and a closed
operation enum. The fixed worker has no general evaluator, serialization entry point,
package loader, shell, socket, or numerical-provider route.

Both providers are external software with their own licenses. The process boundary is
operational isolation, not a sandbox.

::: phydrax.backends.HomotopyContinuationProvider

---

::: phydrax.backends.homotopy_continuation_availability

---

::: phydrax.backends.Macaulay2Provider

---

::: phydrax.backends.macaulay2_availability
