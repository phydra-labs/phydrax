# Astrodynamics

`phydrax.applications.astrodynamics` provides explicit scale, epoch, frame, state,
force, propagation, transfer, event, ephemeris, many-body, and spacecraft contracts.
Numeric solver time is always relative to a two-part reference epoch. State arrays do
not carry runtime quantity objects; every state and product carries a static context ID.

## Two-body propagation

```python
import jax.numpy as jnp
import phydrax as phx

astro = phx.applications.astrodynamics
context = astro.AstrodynamicsContext(
    astro.AstrodynamicsScaleContract.si(),
    astro.ReferenceEpoch(
        astro.TimeInstant(astro.JulianDate(2451545.0), "TT")
    ),
    astro.FrameDefinition("central", "inertial", pseudo_inertial=True),
)
initial = astro.CartesianOrbitState(
    jnp.asarray([1.0, 0.0, 0.0]),
    jnp.asarray([0.0, 1.0, 0.0]),
    context,
)
result = astro.propagate_universal_kepler(initial, 0.25, 1.0)
assert bool(result.valid)
```

Universal propagation covers elliptic, near-parabolic, and hyperbolic conics
using stable Stumpff functions and a bounded universal-anomaly solve. A custom
JVP implicitly differentiates the converged equation; convergence and the
chosen conic regime remain explicit evidence. Invalid propagation keeps the
finite input state available for inspection but poisons forward and reverse
derivatives rather than differentiating the rollback branch.

## Numerical and geometric propagation

`AstrodynamicsPropagationPlan` lowers a pure force to `ContinuousSystem` and
`DifferentialProblem`. It delegates adaptive execution to `solve_differential` and
canonical fixed-step Hamiltonian execution to `StormerVerlet`. The result retains the
native `DifferentialSolution` plus context and energy/angular-momentum diagnostics.

## Elements, Lambert, and events

Modified equinoctial elements are the nonsingular primary chart. Classical elements
return an explicit singular status for circular or equatorial states. `LambertPlan`
returns fixed-capacity zero- and multi-revolution branches without choosing one for the
caller. Orbital events adapt scalar guards and resets to the existing hybrid-event and
saltation substrate.

## Regularized encounters and native TLE propagation

`CloseEncounterRegularizationPlan` prepares exactly one dominant pair for a bounded
segment. Preparation rejects simultaneous close pairs, tied/grazing selection,
collisions, non-finite state, and invalid mass capacity. Execution uses a Sundman
universal-variable solve, retains the KS coordinate and momentum evidence, and rolls
back the complete state if time closure, perturbation ratio, collision separation, or
iteration capacity fails. Collision merge/bounce remains an event reset rather than
part of the smooth segment. `detect_close_encounter(...,
regularization_prepared=True)` marks the explicit handoff; it never silently enables
regularization.

`TLEPropagationPlan` is the clean-cutover native TLE surface. The parsed period fixes a
`near-earth` or `deep-space` route at preparation. The deep-space route includes
solar/lunar secular and long-period terms plus fixed-capacity synchronous and
twelve-hour resonance scans. Results retain the UTC epoch, TEME frame, WGS-72 constant
set, regime, resonance kind, range/decay checks, residual, and executed resonance
steps. Position and velocity metadata are `UnitDefinition` values; use `.symbol` for
display. Requests outside `maximum_minutes` fail rather than truncate. TLE parsing,
regime, resonance, and revolution metadata are discrete; elapsed time remains a
continuous input inside the prepared route.

## External data

Ephemeris and time products require producer, version, checksum, license, frame,
epoch, scale, and differentiability provenance. SPICE, SGP4, and coordinate-system
adapters execute on the host, accept or declare `UnitDefinition` source units, and
convert only the raw numeric arrays into the destination scale. Conversion never
changes the destination frame, reference epoch, coordinate kind, or astronomical time
scale; adapters reject a context that disagrees with fixed provider semantics. No
provider lookup, network access, or file parsing occurs inside transformed computation.

`bundled_astronomy_data_store()` resolves the small packaged, content-addressed
astronomy set without networking: UTC/TAI leap seconds with an explicit coverage end,
a bounded historical EOP/CIP interval, low-order Earth gravity, a one-day
Sun/Earth/Moon Chebyshev example, and bounded IAU precession coefficients. The typed
`load_bundled_*` functions verify digest and byte size before constructing the native
product. These data are deterministic examples, not auto-current operational EOP,
ephemeris, gravity, or TLE services; out-of-coverage evaluation fails and callers must
provide an explicit `AstrodynamicsDataStore` for other coverage.

## Differentiability boundaries

Smooth fixed branches support JIT, vmap, JVP, and VJP. Branch selection, event bracket
selection, grazing events, collisions, classical-element singularities, external data
loading, and static-capacity transitions do not have an ordinary smooth derivative.
Inspect `valid`, `status`, residuals, and iteration evidence before consuming results.

## Shared core substrates

`AstrodynamicsScaleContract` is exactly the shared `DimensionalScaleContract`.
Its length, mass, and time fields and its derived velocity, acceleration, gravitational,
and momentum units are exact `UnitDefinition` objects; human-readable displays use
their `.symbol`. Coordinate kind remains part of the scale identity, while epoch and
frame remain astrodynamics-owned.

`DirectNBodyGravityPlan` and `NearlyKeplerianPlan` evaluate every direct pair
exactly with a shared bounded target-row action. Their positive integer
`pair_workspace_bytes` defaults to 4 MiB, admitting the quiet qualification's
direct problems through 256 bodies and near-Keplerian problems through 32 bodies
as a single parallel tile. With `target_chunk_size=None` (the default), the tile
is `clamp(pair_workspace_bytes // (6 * N * dtype.itemsize), 1, N)`.
The full tile executes directly through the parallel action, without a map
wrapper; above budget the exact source-axis reductions run in bounded tiles.
An explicit positive integer `target_chunk_size` overrides the budget.
The six-floating-array model bounds logical pair workspace, not total compiler
storage, and one row is the minimum even when it exceeds the budget.
The budget and override are recorded in plan identity and static PyTree metadata;
neither selects Barnes–Hut nor truncates interactions.
Active masks, self exclusion, softened pair-once potential,
minimum separation, net force, collision status, and rollout rollback remain
explicit. Near-Keplerian integration retains its indirect heliocentric term and
universal-Kepler drift.

Hierarchical gravity delegates to the core `NewtonianPairKernel`,
sparse runtime Morton hierarchy, `BarnesHutGravityPlan`, and
`UniformFMMPlan`. The Cartesian FMM supports orders one through seven,
power-of-two coefficient scaling, exact near completion, explicit opening and
capacity evidence, and a whole-operator rematerializing VJP. Point membership,
Morton ordering, and tree routes are discrete; positions, masses, node
moments, and the realized force remain differentiable while topology is fixed.
Free-space tree gravity does not imply periodic support. Capacity, root-domain,
scale, and traversal evidence must be accepted before consuming acceleration.

Orbit-determination whitening
uses the core Cholesky covariance action, while range/range-rate/RA-Dec geometry remains
astrodynamics-specific. Artifact manifests use the core checksum/lineage contract.
