# Sparse Eulerian flow, particle surface meshing, and NanoVDB export

Phydrax composes fixed-capacity halo-padded sparse 3-D block topologies with
MAC-staggered advection, vorticity confinement, native multigrid Poisson
projection, a reduced-order phenomenological plume surrogate, anisotropic
particle surface extraction, sparse FLIP integration, and standard NanoVDB
(`.nvdb`) binary interchange. Sparse execution avoids dense background grid
allocations while keeping fixed array capacities, deterministic lookup, and
explicit overflow and residual evidence.

## Architecture map

| Concern | Public owner | Principal contracts |
| --- | --- | --- |
| Halo-padded 3-D sparse blocks & hysteresis | `phydrax.discretization.spatial` | `HaloSparseBlockTopologyPlan`, `HaloSparseBlockTopologyState`, `HaloSparseBlockTransition`, `HaloBoundaryMode`, `BlockActivitySummary`, `compute_neighbor_block_lut`, `sync_block_halos`, `evaluate_block_activity_summary` |
| Sparse MAC advection, vorticity & Poisson projection | `phydrax.discretization.finite_volume`, `phydrax.linalg` | `SparseMACAdvectionPlan`, `PreparedSparseMACAdvection`, `SparseVorticityConfinementPlan`, `SparseMultigridPoissonPlan`, `PreparedSparseMultigridPoisson`, `compute_velocity_divergence`, `compute_pressure_gradient`, `MultigridHierarchy`, `MultigridPreconditioner` |
| Reduced-order phenomenological plume surrogate | `phydrax.discretization.finite_volume` | `PhenomenologicalPlumeCombustionPlan`, `PlumeCombustionState`, `PlumeCombustionStepResult`, `PlumeModelFidelity` |
| Particle anisotropy, MC/DC meshing & diffuse particles | `phydrax.discretization.particle` | `YuTurkAnisotropyPlan`, `YuTurkAnisotropyState`, `SparseIsosurfaceExtractionPlan`, `PreparedSparseIsosurfaceExtraction`, `ExtractedSurfaceMesh`, `DiffuseFluidParticlePlan`, `DiffuseFluidParticleState` |
| Sparse FLIP halo-block bridge | `phydrax.discretization.flip` | `SparseFLIPParticleTransferPlan`, `build_halo_sparse_topology`, `pack_flip_face_velocity_to_halo_blocks`, `project_sparse_flip_velocity`, `unpack_halo_blocks_to_flip_face_velocity`, `extract_flip_isosurface` |
| NanoVDB `.nvdb` interchange | `phydrax.interchange` | `NanoVDBExportPolicy`, `NanoVDBGridSpec`, `NanoVDBHeaderInfo`, `grid_spec_from_halo_blocks`, `grid_spec_from_quantized_subgrid_sdf`, `grid_spec_from_sparse_voxel_field`, `encode_nanovdb_bytes`, `write_nanovdb_file`, `decode_nanovdb_header`, `sample_nanovdb_voxel` |

## Halo-padded sparse block topology

`HaloSparseBlockTopologyPlan` layers a 27-neighbor physical slot lookup table
(LUT), 1-voxel halo synchronization, and hysteresis block-lifetime tracking on
top of a canonical `SparseBlockTopologyPlan`:

- **27-neighbor physical slot LUT**: `compute_neighbor_block_lut(base,
  periodic_axes=...)` precomputes a `(block_capacity, 27)` `int32` table
  mapping every active block and $(\Delta i, \Delta j, \Delta k) \in \{-1, 0, 1\}^3$
  offset to its neighbor's physical slot (or `-1` when absent/ambient). Stencil
  passes never perform hash lookups or binary searches during inner iterations.
- **1-voxel halo synchronization**: `sync_block_halos(state, interior_values,
  ambient_value=0.0, boundary_mode=...)` materializes halo-padded blocks of
  shape `(C, Bx + 2w, By + 2w, Bz + 2w, *trailing)` purely through the
  27-neighbor LUT under `HaloBoundaryMode` (`"ambient"`, `"zero-gradient"`, or
  `"periodic"`).
- **Hysteresis block lifetimes**: `evaluate_block_activity_summary(state,
  interior_values, threshold=..., hysteresis_steps=...)` computes per-block
  peak magnitude and energy (`BlockActivitySummary`) and decrements block
  lifetimes when a block drops below `activity_threshold` instead of evicting
  it immediately. `halo_plan.refresh_from_activity(...)` produces a
  `HaloSparseBlockTransition` whose `remap_interior(values, ambient_value=...)`
  copies persistent interior fields cleanly from old slots into new slots.

## Sparse MAC Eulerian flow operators

### Clamped MacCormack and BFECC advection

`SparseMACAdvectionPlan(halo_plan, scheme=..., velocity_layout=...,
sampling_mode=...)` prepares `PreparedSparseMACAdvection` for both scalar
(`advect_scalar`) and vector (`advect_velocity`) transport:

- **Schemes (`SparseAdvectionScheme`)**: `"semi-lagrangian"` (1st-order
  monotone), `"maccormack"` (2-pass forward–backward predictor–corrector,
  default), and `"bfecc"` (Back-and-Forth Error Compensation and Correction).
- **Donor clamping**: MacCormack and BFECC corrections are strictly clamped to
  the 8-corner donor stencil `[donor_lower, donor_upper]` via
  `ADVECTION_CLAMP_SWITCH` so sharp edges cannot overshoot or undershoot.
  `SparseMACAdvectionResult` reports `limiter_active_count`, `max_cfl`, and
  `halo_exceeded`.
- **Sampling modes (`SparseAdvectionSamplingMode`)**: `"halo-local"` samples
  purely inside the synced 1-voxel halo (fast for $\mathrm{CFL} \le 1$),
  `"global-sparse"` performs full sparse-block lookups for large CFL, and
  `"adaptive-halo"` (default) uses halo-local sampling whenever the departure
  point stays inside the padded block and falls back seamlessly to sparse block
  lookup when $\mathrm{CFL} > 1$.
- **Velocity layout & dissipation**: Supports `"mac-staggered"` and
  `"collocated"` (`SparseVelocityLayout`) plus optional exponential
  `damping_rate` and linear `fade_rate`.

### Vorticity confinement

`SparseVorticityConfinementPlan` computes curl $\omega = \nabla \times u$ and
confinement force $f_{\text{vc}} = \varepsilon h (N \times \omega)$ in two
halo-padded central-difference passes (`evaluate` and `apply_to_velocity`).
Where $\|\nabla |\omega|\| \le \text{norm\_guard\_threshold}$,
`VORTICITY_NORM_SWITCH` zeroes the normalized direction $N$ without $0/0$
singularities; optional `speed_modulation_scale` suppresses confinement noise
in quiescent regions via `VORTICITY_MODULATION_SWITCH`.

### Multigrid Poisson projection

`SparseMultigridPoissonPlan` projects MAC-staggered or collocated sparse
velocities onto divergence-free (or prescribed-divergence) fields by composing
Phydrax's native `phydrax.linalg.MultigridHierarchy` and
`MultigridPreconditioner` directly over sparse active blocks:

- **Hierarchy & smoothers**: Coarsens active sparse blocks up to `max_levels`
  until the coarse DOF count falls below `coarse_direct_max_dofs`. Smoothers
  (`SparseMultigridSmoother`) select `"red-black-gauss-seidel"` (default) or
  `"damped-jacobi"` with configurable `pre_smoothing`, `post_smoothing`, and
  `cycle_kind` (`"v"` or `"w"`).
- **Coarse and outer solvers**: Coarse levels solve via
  `SparseCoarseSolveMethod` (`"dense-lu"`, `"krylov-pcg"`, `"krylov-gmres"`).
  The top-level solve (`SparsePoissonOuterSolver`) executes standalone
  `"stationary-cycle"` multigrid iterations (default, supporting periodic,
  zero-gradient, and ambient boundaries) or uses the `MultigridPreconditioner`
  inside `"pcg"` (which requires a strictly SPD `"ambient"` Dirichlet boundary
  and self-adjoint `"damped-jacobi"` smoother) or `"fgmres"`.
- **Evidence**: `PreparedSparseMultigridPoisson.project_velocity` and
  `solve_pressure` return `SparsePoissonResult` carrying `pressure`,
  `projected_velocity`, `divergence_before` / `divergence_after` (computed by
  `compute_velocity_divergence` and `compute_pressure_gradient`), L2/L∞
  residuals, `level_count`, `hierarchy_id`, `converged`, and `successful`.

### Phenomenological plume surrogate and scope boundary

`PhenomenologicalPlumeCombustionPlan` implements a 4-channel
`(temperature, fuel, burn, smoke)` reduced-order plume surrogate
(`PlumeCombustionState`) with Boussinesq thermal buoyancy, smoke drag, an
ignition threshold gate (`PLUME_IGNITION_SWITCH`), and kinematic expansion
divergence `expansion_divergence` fed directly as `target_divergence` into
`SparseMultigridPoissonPlan`.

> **Scientific scope boundary vs `LowMachReactingFlowPlan`**:
> `PhenomenologicalPlumeCombustionPlan` declares
> `model_fidelity="reduced-order-phenomenological-surrogate"` and
> `scientific_capability_tag="reduced-order-plume-surrogate:not-cantera-low-mach-reacting-flow"`.
> It intentionally omits detailed elementary chemical kinetics, thermodynamic
> equations of state, multicomponent Fick/Soret species diffusion,
> variable-density continuity, and participating-media radiation. Use it for
> visual plumes, buoyant smoke/fire surrogates, and fast reduced-order control
> loops. For quantitative reacting-flow physics with detailed chemical
> mechanisms and variable-density conservation laws, use
> `phydrax.applications.reacting_flow.LowMachReactingFlowPlan` (see the
> [reacting flow guide](guides_reacting_flow.md)).

## Particle surface meshing and diffuse fluid particles

### Yu–Turk anisotropic kernels

`YuTurkAnisotropyPlan` implements Yu & Turk (2013) anisotropic surface
reconstruction kernels for particle fluids:

1. Computes weighted neighborhood averages to produce Laplacian-smoothed
   particle positions (`position_smoothing_lambda`).
2. Assembles per-particle weighted covariance matrices, eigendecomposes them
   via `phydrax.linalg.eigen.self_adjoint_spectrum`, and clamps singular-value
   ratios to `[1 / maximum_anisotropy, 1]` with absolute bounds `[k_min, k_max]`.
3. Falls back smoothly to isotropic spherical kernels for isolated particles
   with fewer than `minimum_neighbors` neighbors (`isotropic_fallback`),
   returning `YuTurkAnisotropyState` containing `smoothed_positions`, SPD
   anisotropy tensors `anisotropy_matrix`, `principal_axes`, `semi_axes`, and
   `determinant`.

### Sparse isosurface extraction (Marching Cubes & Dual Contouring)

`SparseIsosurfaceExtractionPlan` prepares `PreparedSparseIsosurfaceExtraction`
to convert particles or sparse block SDF fields into watertight triangle meshes
purely in JAX with static vertex and triangle capacities:

- **Particle-to-SDF splatting & filtering**: `splat_particles` deposits
  isotropic or Yu–Turk anisotropic kernels onto active halo blocks;
  `filter_sdf` applies an ordered pipeline of `SDFFilterOp` operations
  (`"gaussian-smooth"`, `"morph-grow"`, `"morph-shrink"`).
- **Isosurface algorithms (`IsosurfaceAlgorithm`)**:
  - `"marching-cubes"`: canonical 256-case watertight table using the
    Montani–Scateni–Scopigno (1994) face disambiguation rule so opposing
    half-edges match across shared cube faces.
  - `"dual-contouring"`: per-cell regularized Quadratic Error Function (QEF)
    solve (`qef_regularization`) via `phydrax.linalg.solve_small_linear`
    preserving sharp creases and corners.
- **Shrinkage-free Taubin smoothing**: Setting `smoothing_iterations > 0`
  applies alternating $(\lambda, \mu)$ Taubin passes (`taubin_lambda`,
  `taubin_mu`) to smooth staircase artifacts without shrinking fluid volume.
- **Fail-closed capacity watermarks**: `ExtractedSurfaceMesh` reports
  `vertex_count`, `required_vertices`, `triangle_count`, `required_triangles`,
  `vertex_overflow`, `triangle_overflow`, and `capacity_sufficient`, and
  converts valid host geometry to a `TriangleMesh` via `.to_triangle_mesh()`.

### Ihmsen diffuse fluid particles

`DiffuseFluidParticlePlan` implements the unified Ihmsen et al. (2012) model
for secondary `"spray"`, `"foam"`, and `"bubble"` particles
(`DiffuseParticleKind` / `DiffuseParticleRegime`):

- `compute_spawn_potentials` evaluates trapped-air velocity difference,
  wave-crest curvature, and kinetic-energy ramps;
- `spawn` populates fixed-capacity inactive slots deterministically using a
  `phydrax.typing.PRNGKey`, flagging `overflow` rather than silently dropping
  tracking; and
- `step` classifies each diffuse particle by its signed distance relative to
  `foam_half_band` and advances ballistic spray, surface-advected foam, and
  buoyant/dragged subsurface bubbles (`DiffuseFluidParticleState`).

## Sparse FLIP integration

`phydrax.discretization.flip` bridges compact particle-to-grid transfers
directly to sparse halo-block multigrid projection and surface meshing without
allocating a dense 3-D MAC grid:

1. Build particle routes and compact sparse block topologies with
   `SparseFLIPParticleTransferPlan` and transfer velocities via
   `particle_to_grid`.
2. Promote the compact 3-D cell topology into a 27-neighbor halo state with
   `build_halo_sparse_topology(transfer_state, halo_plan)`.
3. Pack compact per-axis face velocities onto halo MAC blocks with
   `pack_flip_face_velocity_to_halo_blocks`, project with
   `project_sparse_flip_velocity(velocity_blocks, halo_state, poisson_plan, dt, density)`,
   and unpack back to compact FLIP faces with
   `unpack_halo_blocks_to_flip_face_velocity`.
4. Extract a free-surface mesh directly from FLIP particle positions with
   `extract_flip_isosurface(positions, active_mask, extraction_plan,
   anisotropy_plan=...)`.

## NanoVDB `.nvdb` export

`phydrax.interchange` provides host-only serialization to the standard NanoVDB
(`.nvdb`) 5-4-3 binary tree format (supporting `"float32"`, `"float64"`, and
`"vec3f"` grids across `"level-set"`, `"fog-volume"`, `"staggered"`,
`"voxel-volume"`, and `"unknown"` classes):

- Adapters convert Phydrax sparse owners directly into a canonical
  `NanoVDBGridSpec`: `grid_spec_from_halo_blocks`,
  `grid_spec_from_quantized_subgrid_sdf`, and
  `grid_spec_from_sparse_voxel_field`.
- `encode_nanovdb_bytes(source, policy=...)` encodes leaf-pruned `.nvdb` bytes
  with optional full or partial CRC32 checksums (`NanoVDBExportPolicy`).
- `write_nanovdb_file(path, source, policy=...)` writes and validates the file
  atomically through `publish_bytes`, returning a `PublicationReceipt`.
- `decode_nanovdb_header(data)` and `sample_nanovdb_voxel(data, ijk)` verify
  file headers, bounding boxes, CRC32 checksums, and binary tree lookups.

## Quickstart examples

### Sparse MAC advection, vorticity confinement, multigrid Poisson, and NanoVDB export

```python
import jax.numpy as jnp

from phydrax.discretization import (
    SparseBlockTopologyPlan,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from phydrax.discretization.finite_volume import (
    SparseMACAdvectionPlan,
    SparseMultigridPoissonPlan,
    SparseVorticityConfinementPlan,
)
from phydrax.discretization.spatial import HaloSparseBlockTopologyPlan
from phydrax.interchange import (
    NanoVDBExportPolicy,
    decode_nanovdb_header,
    encode_nanovdb_bytes,
)

# 1. Prepare a 16^3 periodic domain with 4^3 sparse blocks and 1-voxel halos.
grid_plan = TensorGridPlan(
    (
        UniformCellAxisSpec(16, periodic=True),
        UniformCellAxisSpec(16, periodic=True),
        UniformCellAxisSpec(16, periodic=True),
    ),
    axis_names=("x", "y", "z"),
)
index_space = grid_plan.prepare_index_space(
    jnp.asarray(((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)), dtype=jnp.float64)
)
block_coords = jnp.asarray(
    [[x, y, z] for x in range(4) for y in range(4) for z in range(4)],
    dtype=jnp.int32,
)
topo_plan = SparseBlockTopologyPlan(
    index_space, (4, 4, 4), block_coords.shape[0], layout=index_space.primary_entity_layout
)
halo_plan = HaloSparseBlockTopologyPlan(
    topo_plan, halo_width=1, default_boundary_mode="periodic"
)
state = halo_plan.build_from_block_coordinates(block_coords)

# 2. Initialize a Gaussian scalar puff and divergent velocity field.
xyz = state.voxel_coordinates(dtype=jnp.float64)
r2 = (xyz[..., 0] - 0.5) ** 2 + (xyz[..., 1] - 0.5) ** 2 + (xyz[..., 2] - 0.5) ** 2
smoke = jnp.exp(-r2 / (2.0 * 0.14**2))
vel = halo_plan.allocate_interior(trailing_shape=(3,), dtype=jnp.float64)
vel = vel.at[..., 0].set(jnp.sin(2.0 * jnp.pi * xyz[..., 0]))

# 3. Advect, add vorticity confinement, and project onto divergence-free flow.
dt = jnp.asarray(0.04, dtype=jnp.float64)
advect = SparseMACAdvectionPlan(halo_plan, scheme="maccormack").prepare()
vort = SparseVorticityConfinementPlan(halo_plan, confinement_strength=0.2)
poisson = SparseMultigridPoissonPlan(
    halo_plan, smoother="red-black-gauss-seidel", outer_solver="stationary-cycle"
).prepare(state)

smoke_next = advect.advect_scalar(state, smoke, vel, dt).values
vel_confined, _ = vort.apply_to_velocity(state, vel, dt)
proj = poisson.project_velocity(vel_confined, dt=dt, density=1.0)

# 4. Serialize the sparse smoke volume to NanoVDB bytes and verify the header.
nvdb_bytes = encode_nanovdb_bytes(
    state,
    values=smoke_next,
    name="smoke",
    policy=NanoVDBExportPolicy(grid_type="float32", grid_class="fog-volume"),
)
header = decode_nanovdb_header(nvdb_bytes)
```

## Related references

- [Spatial discretization API](api/discretization/spatial.md)
- [Structured finite-volume API](api/discretization/finite_volume.md)
- [Free-surface FLIP API](api/discretization/flip.md)
- [Reacting flow guide](guides_reacting_flow.md)
- [Sparse spatial hierarchies guide](guides_sparse_spatial_hierarchies.md)
