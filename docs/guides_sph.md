# Smoothed particle hydrodynamics

The first Phydrax SPH method is fixed-h conservative barotropic SPH with
summation density. It is a complete Hamiltonian spatial discretization rather
than a graphics-oriented time-step routine.

## Discrete model

For particle masses mᵢ, current positions qᵢ, and smoothing length h, density is

```text
ρᵢ(q) = Σⱼ mⱼ W(‖qᵢ − qⱼ‖, h).
```

A barotropic material provides pressure p(ρ), sound speed c(ρ), and specific
internal energy e(ρ) satisfying

```text
de/dρ = p(ρ) / ρ².
```

The discrete potential and kinetic energies are

```text
V(q) = Σᵢ mᵢ e(ρᵢ(q)),
T(p) = Σᵢ ‖pᵢ‖² / (2mᵢ),
```

where canonical momentum is pᵢ = mᵢvᵢ. `PreparedBarotropicSPHDynamics` evaluates
the analytic symmetric pressure gradient once per unordered pair. Its permanent
qualification compares that gradient with automatic differentiation of V.

## Kernels

`WendlandC2SPHKernel`, `WendlandC4SPHKernel`, `WendlandC6SPHKernel`,
`CubicSplineSPHKernel`, `QuinticSplineSPHKernel`, `B7SPHKernel`,
`CohesionSPHKernel`, and `AdhesionSPHKernel` expose value, radial derivative,
spatial gradient, regularized NaN-free Hessian, smoothing-length derivative,
normalization dimension, support factor, and cutoff regularity. Coincident-particle
gradients and Hessians are finite and well-behaved.

## Compilation and integration

```python
import jax.numpy as jnp
import phydrax as phx

count = 16
spacing = 1.0 / count
particles = phx.discretization.ParticleSetPlan(
    jnp.arange(count),
    jnp.full((count,), spacing),
    ambient_dimension=1,
).prepare()

problem = phx.equations.BarotropicFluidProblemIR(
    "periodic-fluid",
    phx.equations.TaitBarotropicMaterial(1.0, 1.0),
)
method = phx.discretization.BarotropicSPHMethodPlan(
    phx.discretization.WendlandC2SPHKernel(1),
    1.25 * spacing,
)
compiled = phx.equations.compile_barotropic_sph_problem(
    problem,
    particles,
    method,
    neighborhood=phx.discretization.CellListParticleNeighborhoodPlan(
        search_radius=2.5 * spacing,
        maximum_particles_per_cell=8,
        maximum_pairs=4 * count,
        box=phx.discretization.ParticleBox([0.0], [1.0]),
    ),
)

position = (jnp.arange(count, dtype="float64") + 0.5)[:, None] * spacing
velocity = jnp.zeros_like(position)
ivp = compiled.as_differential_problem(
    position,
    velocity,
    t0=0.0,
    t1=0.01,
)
solution = phx.solver.solve_differential(
    ivp,
    save_times=jnp.asarray([0.0, 0.01]),
    solver=phx.solver.StormerVerlet(1),
    dt0=1.0e-4,
)
```

The compiler packs `[position, momentum]` on the trailing state axis, binds the
particle, neighborhood, and method records into one `DiscretizationBundle`, and
sets the canonical Euclidean state geometry required by `StormerVerlet`.

Use `DenseParticleNeighborhoodPlan` as the O(N²) correctness authority.
`CellListParticleNeighborhoodPlan` uses fixed particle-per-cell and edge
capacities. Its runtime `ParticleNeighborhoodState` reports actual pair count,
maximum cell occupancy, cell overflow, pair overflow, and nonperiodic-domain
violations. SPH refuses to evaluate an unsuccessful relation. The search radius
must cover the full kernel support radius.

`compiled.dynamics.graph_view(position)` exposes the exact kernel-supported
interaction graph as directed or undirected `GraphIR`, preserving logical
particle IDs and padding masks.

## Evidence and diagnostics

Prepared dynamics expose:

- density and pair counts;
- internal, kinetic, external-potential, and total energy;
- linear and angular momentum;
- net internal force and torque;
- material admissibility;
- acoustic and force step restrictions;
- JVP and VJP linearization;
- preparation, resource, precision, and bundle identities.

An optional external potential must be scalar, conservative, and carry a stable
ID. Arbitrary accelerations are intentionally excluded from this Hamiltonian
route.

## Differentiability

Gradients are derivatives of the implemented fixed-step discrete trajectory.
Kernel support, periodic images, cell IDs, sorting, and packed edge choices are
almost-everywhere branches; geometry and kernel weights remain differentiable
on the selected routes. Use a fixed step schedule for inverse problems and avoid
configurations exactly on a cell boundary, kernel cutoff, or half-box tie.
`OnlineBinomialAdjoint` and `FrozenScheduleReplayAdjoint` remain available
through the standard temporal solver interface (`solve_differential`).

## Runtime population and inflow emission

`SPHParticleSourcePlan` prepares finite source sites, normals, quadrature areas,
deterministic offsets, per-site masses, clearances, and event capacity.
`emit_sph_particles` integrates positive mass flux, carries exact
unmaterialized remainder, allocates through `ParticlePopulationPlan`, and
atomically initializes position, velocity, and continuity density. Mass,
momentum, and barotropic reset-energy ledgers accompany a solver
`HybridEventTape`. Capacity shortage returns an explicit
`ParticleCapacityRequest`; epoch growth and neighborhood/splat rebuilding occur
only between accepted compiled epochs.

Allocation count, slot choice, clearance, and activity topology are discrete.
Frozen successful resets may differentiate continuous flux/velocity/density
leaves; threshold ties, changed allocation, or growth have invalid event
derivatives.

## Related particle-hydrodynamics and solid-SPH paths

The fixed-h barotropic path remains the minimal conservative Hamiltonian baseline.
Extended SPH, meshfree, and astrophysical hydrodynamics capabilities live in dedicated
plans on `phydrax.discretization`:

- [weakly compressible SPH](guides_wcsph.md): continuity/summation density, Padé(1,1)
  positive density updates, Fourtakas arbitrary-gravity δ-SPH, non-Newtonian harmonic,
  deviatoric-stress, and implicit Weiler viscosity, dual-criteria acoustic substepping,
  Mach-limited acoustic Riemann SPH, EDAC/GTVF/implicit shifting, analytic SDF tube maps,
  mDBC2 boundaries, non-reflecting characteristic outlets, and diffuse/implicit surface tension;
- incompressible SPH (`IISPHMethodPlan`, `DFSPHMethodPlan`, `IISPHMatrixFreeOperator`,
  windowed Anderson acceleration, and frozen-active-set implicit differentiation);
- total-Lagrangian solid SPH (`TotalLagrangianSPHPlan`, `Kee2023ImplicitElasticSPHPlan`,
  pullback and Ganzenmüller hourglass stabilization, `HolzapfelOgdenActiveCardiacLaw`,
  and `InverseCholeskyAnisotropicDiffusionPlan`);
- compressible, meshless finite-mass/volume, MHD, and dust hydrodynamics
  (`PressureEnergySPHPlan`, `CompSPHPlan`, `CRKSPHPlan`, `REMIXGDFRSPHPlan`,
  `MAGMA2EntropyTrigger`, `GizmoMFMPlan`, `GizmoMFVPlan`, `ParticleSPMHDPlan`,
  `MultiGrainOneFluidDustPlan`, `SemiImplicitTwoFluidDragPlan`,
  `CoupledSummationSmoothingLengthPlan`, and `OwenASPHTensorPlan`);
- single-pass weighted-SVD GMLS deviatoric viscoplastic stress (`GMLSDeviatoricStressOperator`)
  and smooth cubic-ridge moment regularization (`regularize_moment_matrix_cubic`).
