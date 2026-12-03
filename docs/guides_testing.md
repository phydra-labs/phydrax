# Testing Phydrax

Phydrax tests are organized around consumer-visible contracts and independent
scientific oracles. Test modules do not pin import spelling, private wiring,
forwarding calls, source text, or incidental defaults.

## Running affected tests

Select the smallest conservative set affected since the latest merge into `dev`, then
run that set in parallel:

```bash
uv run --extra tests pytest -n auto tests/unit/<area>
```

A change to shared support additionally runs every family that imports the changed
support module. A repository-wide test refactor or cross-cutting configuration change
runs the full default suite. Real-provider and multi-device sessions run separately
when their requirements are available.

Use stable parametrization IDs so pytest's cache can address failures precisely:

```bash
uv run --extra tests pytest -n auto --lf
uv run --extra tests pytest -n auto --ff
```

Rerunning a failed statistical test is not an acceptance policy. Statistical tests use
deterministic key addressing and a tolerance justified by their standard error.

Static checks enforce mutable field overrides. For an immutable abstract
Equinox slot whose concrete implementations narrow the type, expose a read-only
property under `TYPE_CHECKING` and keep `eqx.AbstractVar` at runtime. For an
inherited *stored* field that must retain its dataclass constructor and PyTree
position, keep the concrete field and document the Equinox checker limitation
with a line-local `ty: ignore[incompatible-mutable-override]`. Neither
exception applies to writable objects or class variables.

## Configuration boundaries in tests

The `strict_jax` marker enters a native configuration context for strict dtype
promotion and rank-promotion refusal. Keep such contexts local to the numerical
contract they test rather than changing process settings for unrelated tests:

```python executable
from phydrax import config

before = config.snapshot()
with config.context(
    config.NumericsConfig(dtype_promotion="strict", rank_promotion="raise")
):
    assert config.snapshot().dtype_promotion == "strict"
assert config.snapshot().dtype_promotion == before.dtype_promotion
```

Startup behavior needs a fresh subprocess: project launch settings with
`config.environment(config.RuntimeConfig(...), base=...)` and pass the result
to the subprocess environment before it imports Phydrax. Test explicit x64 false,
CPU topology, cold lazy-root/config access without backend initialization, and
launcher coordination separately from device discovery. A context in an already
initialized pytest worker cannot test startup or late-bootstrap refusal.

## Memory benchmark smoke runs

Run memory drivers serially with `python -m benchmarks.memory_<area> --smoke`.
Use `--output /tmp/memory_<area>.json` to avoid replacing qualification records.
The paired `memory_cut_cochain_transfer` and `memory_integration_lowering` drivers
instead accept `--output-dir /tmp/memory-smoke`; they measure independent reference
routes in the same run and write both records there. `memory_linalg_operators`
also requires `--phase candidate`, and `memory_linalg_spectral` requires an
explicit `--output` path.

`memory_operator_workspace` defaults to the candidate campaign at the committed
baseline capacities. Its `--smoke` campaign uses the first two matching capacities
of each route; `--full` explicitly selects the default full campaign. Gate
comparisons match both target capacity and source width, not record position.
Missing or duplicate historical problem sizes are errors; baseline measurements
are neither synthesized nor extrapolated. Capture a new baseline only deliberately
with `--phase baseline`, before changing the implementation being qualified.

## Test structure

Shared test infrastructure lives under `tests/_support`. Area-specific construction
stays beside its tests:

```text
tests/unit/<area>/
  _cases.py
  _fixtures.py
  test_contracts.py
  test_<unique_science>.py
```

Case rows are frozen, precisely typed records. They state expected capabilities
independently of the subject under test. A conformance test first compares the product
declaration with that expectation, then exercises every advertised route and refuses
relevant unadvertised routes.

Use one collected test for one coherent contract family. Do not hide independently
selectable cases in runtime subtests or a loop merely to reduce pytest's item count.
Small data matrices may be asserted as one contract when the failure reports the
failing row.

A helper belongs in shared support only when it owns a real invariant. Domain-specific
physics, tolerances, evidence, and provenance stay with their owner.

## Typing

Every function, method, fixture, nested helper, and factory is fully annotated. Prefer:

- Protocols for subjects, prepared artifacts, results, and adapters;
- typed factory callables;
- package-owned selector aliases and Literals;
- native `phydrax.typing` forms for arrays;
- precise PyTree types.

`Any` is limited to external or runtime-dynamic boundaries that static types cannot
express. A deliberate static misuse may pair a line-local ty suppression with the
runtime refusal:

```python
with pytest.raises(TypeError):
    function(invalid)  # ty: ignore[invalid-argument-type]
```

The repository-wide typing gate rejects unused suppressions:

```bash
uv run --extra qa python tools/check_typing.py check
```

## Native C and C++ formatting and linting

First-party C, C++, and CUDA sources (`native/meshcore`, `native/cuda`,
`tools/metal_ioreport_probe.cpp`, `tests/_support/collective_lease_native.cpp`, and the
FMI C fixtures under `tests/interchange/data`) use the pinned `clang-format` and
`clang-tidy` versions declared in the `qa` extra alongside root `.clang-format` and
`.clang-tidy` policies:

```bash
uv run --extra qa python tools/check_cpp.py format --check
uv run --extra qa python tools/check_cpp.py check
```

Format files in place with `uv run --extra qa python tools/check_cpp.py format`. Any
`NOLINT` comment must name its exact check (for example `// NOLINT(bugprone-empty-catch)`);
bare or wildcard suppressions are rejected. To enforce compiler warnings as errors during
native CMake builds, pass `-DPHX_MC_WARNINGS_AS_ERRORS=ON` (Meshcore) or
`-DPHX_CUDA_WARNINGS_AS_ERRORS=ON` (CUDA companion).

Phydrax does not install a test-only annotation hook. Opted-in StrictModules validate
construction in production, and `phydrax.typing.checked` boundaries check their
arguments in production. Tests call `phydrax.typing.validate` explicitly after a
tree transformation or reconstruction.

`tests/unit/typing/test_signature.py` owns the semantics of checked signatures. The
repository declaration test compiles every checked boundary, so a consumer test of a
migrated constructor or method asserts its scientific behavior and the refusal
category (`TypeError` naming the argument), not the wording of a removed hand-written
guard.

## Hypothesis and JAX

Hypothesis generates host-side semantic descriptors and NumPy arrays. Tests convert
through the public Phydrax boundary once. Shapes come from a small declared set so one
compiled callable can be reused across examples.

Use properties for:

- scope binding and rollback;
- sparse permutation and duplicate reduction;
- linearity, transpose, and adjoint identities;
- deterministic key replay;
- canonical ordering and tamper refusal;
- prepared, refresh, checkpoint, and rollback sequences;
- capacity boundaries and resource refusal.

Do not use property generation to replace independent analytic references, create
unbounded shape sets, or compile a distinct JAX program for every example.

## Numerical and failure assertions

Tree comparisons require matching structure, leaf types, shapes, and dtypes in
addition to values. Tolerances are explicit and justified by dtype, conditioning,
problem scale, discretization order, or statistical error.

Failure tests assert the public error or result contract:

- `TypeError` for wrong object kinds;
- `ValueError` for invalid values or incompatible semantics;
- domain errors for failed scientific contracts;
- failed status, validity masks, and evidence for data-dependent traced failures.

Constructor, static-planning, and resource-admission errors fail before assignment or
allocation. Dynamic numerical invalidity remains in compiled execution and is reported
through status and evidence; it is not forced into host validation.

## Providers and topology

Provider tests consume each owner's availability evidence and retain real-provider
coverage. A fake may test process containment, timeout, or failure parsing, but never
stand in for a claimed scientific provider result.

For the real scikit-learn conversion tests, select the provider extra explicitly:

```bash
uv run --extra tests --extra ml pytest tests/unit/ml/interop/test_sklearn.py
```

Ordinary tests use the natural device topology. Multi-device tests run in a fresh
subprocess whose startup environment configures the requested devices. The root
conftest never changes the global device count.

## Reference fixtures

JSON fixtures use the owner's canonical JSON writer and may carry a separately
computed canonical fingerprint. Independent numerical references use a neutral host
format such as NPZ plus a canonical JSON provenance manifest. Product archives are
used only when the archive format itself is under test.

Reference generators live in `tools/`, provide `generate` and `check` modes, and never
update an oracle from Phydrax output. Manifests record source, method, generator,
provider release, precision, input regime, tolerance rationale, digest, and license.
They do not carry internal schema-version fields.

### Bounded identity hashing

Array fingerprints preserve the historical metadata framing and C-order byte stream,
including scalar promotion, byte order, and NaN payloads. Contiguous host arrays are
hashed through a byte view; strided arrays use bounded 64-KiB staging chunks.
Atomistic surface evaluation transfers identity leaves together and reuses the host
snapshot for its source and evaluation IDs. Runtime distribution integrity hashes
files incrementally and retains before/after mutation checks.

Prepared worksets count active lanes while forming buckets and stream the historical
sorted canonical JSON into their identity digest. Bucket order, padding, semantic RNG
addresses, and `prepared_id` do not change. Tests compare array hashing to an
independent legacy byte-stream oracle and workset identity to ordinary Python rows.
Run `python -m benchmarks.memory_fingerprint_workset --smoke` for phase-separated
host-allocation evidence, including legacy-reference versus streamed identity scratch.

### Host preparation retention

Dynamic host-table caches use deterministic LRU eviction under both entry and
logical-payload byte ceilings. Site budgets are the larger of one MiB and the
next power of two covering eight times the measured representative hot set;
oversized results are returned without retention. The quota excludes in-flight
calculations, allocator overhead, and caller-held references. Weak class keys
keep trainable-role metadata from retaining transient classes. Virasoro plans
admit descendant counts before enumerating partitions.

Run `python -m benchmarks.memory_host_caches --smoke` to exercise all migrated
sites, oversized-result behavior, and the retained-byte plateau.

### Memory-pattern audit and scaling ratchet

Run `python tools/audit_memory_patterns.py` for deterministic AST candidates.
Its exact symbol/rule allowlist rejects new findings, stale entries, and duplicate
entries. See [the audit policy](plans/memory-pattern-audit.md) before adding a
disposition; public dense outputs and bounded local physical tensors are not
interchangeable with avoidable dense scratch.

Run `python -m benchmarks.memory_scaling --check` to recompute the committed
aggregate memory summary. The ratchet uses the shared memory gate and ratios
within a matching environment fingerprint; timing and RSS remain observations.
The focused tests are `tests/integration/test_audit_memory_patterns.py` and
`tests/unit/test_benchmark_memory.py`.

### Exact-rational hot-path audit

Run `python tools/audit_fraction_hotpaths.py` to list hand-written `Fraction`
elimination loops (pivot selection plus row updates) outside
`phydrax.linalg._exact`, which owns exact solve, inverse, rank, determinant,
and nullspace. Every finding needs an exact path/symbol/rule row with a
rationale in `docs/plans/fraction-hotpath-allowlist.tsv`; new, stale,
duplicate, and unsorted rows fail. Loops over a literal dimension of at most
four entries are the fixed tiny-system case and are not reported. Polynomial
and Bernstein work uses integer numerators over one shared denominator, and
binary64 bounds use integer cross-multiplied directed rounding. The focused
test is `tests/integration/test_audit_fraction_hotpaths.py`.

## Performance evidence

`--durations`, collection timing, import timing, process RSS, and JAX compile logs only
locate candidates. An accepted performance change uses `benchmarks/_runtime.py` to
measure separately:

- lowering;
- compilation;
- first synchronized execution;
- warmed execution;
- compiler argument, output, temporary, and generated-code bytes;
- logical retained bytes;
- the controlling capacity.

Correctness is checked first: RNG addressing, reduction order, numerical stability,
masks, overflow evidence, rollback, failure status, caller-state reuse, and donation
ownership must be unchanged.

Persistent compilation-cache campaigns keep cold and warm evidence separate. Mutation
campaigns always disable the cache, and writable caches are trusted per-run resources.
