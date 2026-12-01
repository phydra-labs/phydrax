# DEM bonds and fracture

Bonds are permanent sparse material relations, not transient contact candidates. `FixedBondGraphPlan` resolves stable endpoint IDs once and retains independent stable bond IDs, local anchors, reference vectors, cross-sections, stiffnesses, and damping.

`evaluate_bonds` computes axial, shear, bending, and twisting response in the current rigid-body pose. Bond force and moment reduce directly to owners even when no contact candidate exists. Stored energy and global force/torque residuals remain explicit.

`MixedModeBondDamagePlan` advances monotone scalar damage between declared initiation and failure loading. Damage never heals. Fracture energy grows monotonically and `break_step` is written exactly once when an intact bond fails. Compression/contact after failure remains a separate contact-law decision.

## Topology events

`TopologyEventPlan` fixes owner, child, and event capacities. `split_preallocated_owner` deactivates one source owner and activates preallocated child slots only when mass, linear momentum, angular momentum, IDs, capacity, and finite-state checks all pass. Failure returns the unchanged accepted pool and record.

Topology choices are discrete stopped-gradient events. Replays use event IDs, source/child IDs, causal bond IDs, conservation residuals, and the plan fingerprint. Dynamic allocation, remeshing, and arbitrary fragment creation are unsupported.

## Quasi-static 6-DOF rigid bond stress-graph analysis

When brittle rigid assemblies carry gravitational, impact, or centrifugal loads
prior to fracture, `BondStressGraphPlan` (exported from both
`phydrax.discretization.particle` and `phydrax.applications.fracture`) solves
the quasi-static 6-DOF force-and-moment equilibrium system over intact bonds to
determine internal bond stresses and damage before splitting:

- **Nondimensionalized equilibrium operator (`BondEquilibriumOperator`)**:
  Forms the matrix-free scaled map $B = I^{-1/2} C$ from 6-DOF bond
  force/torque impulses to mass- and inertia-weighted rigid-body equilibrium
  residuals, exposing exact `dual_transpose()` adjoints for `phydrax.linalg`.
- **Linear solve (`BondStressSolverPolicy`, `solve_bond_stress`)**: Solves the
  equilibrium system $(C^\top I^{-1} C) J = -C^\top v_{\text{ext}}$ through
  `phydrax.linalg` using `linear_solver="lsmr"` (default, least-squares minimum
  norm) or `"cg"` (`PCG` with optional `cg_damping`), supporting gravity,
  external body forces/torques, external accelerations, and outward centrifugal
  acceleration via `bond_stress_centrifugal_acceleration`.
- **Stress decomposition and elastic/fatal limits (`BondStressMaterialPlan`)**:
  Decomposes solved 6-DOF bond reactions into `normal_stress` (split into
  `compression_stress` and `tension_stress`), `axial_stress`, `bending_stress`,
  `shear_stress`, and `twisting_stress` using bond cross-sectional area and
  `lever_arm_diameter` (or `equivalent_sphere_diameter(node_volumes)`).
  Comparing against compression, tension, and shear elastic and fatal stress
  limits produces `damage_increment`, `overstressed_mask`, `newly_broken_mask`,
  updated `DEMBondState`, and residual `excess_body_force` /
  `excess_body_torque` (`BondStressResult`).

## Dynamic support-graph island splitting and impact damage

Once bonds break, `SupportGraphHierarchyPlan` tracks hierarchical chunk
visibility, connected structural islands, world-grounding, and topological
impact attenuation purely in JAX:

- **Exact-support-coverage hierarchy**: Validates on host that the chunk tree
  is acyclic and every root-to-leaf path crosses strictly one support chunk,
  separating super-support (LOD parent) chunks, support-graph nodes, and
  sub-support (fine child) chunks.
- **Pure-JAX connected-component island splitting**:
  `split_support_graph_islands(prepared, state, bond_intact_mask, ...)` updates
  connected islands via fixed-capacity pointer jumping, propagates
  world-grounded support flags (`world_supported_mask`), detects
  `newly_unsupported_mask` chunks and `did_split`, updates hierarchical LOD
  `visible_chunk_mask`, and flags `island_overflow` fail-closed if the active
  island count exceeds `maximum_islands` (`IslandSplitResult`).
- **Topological graph-BFS impact damage**: `compute_graph_impact_damage`
  propagates impact energy from a `source_node_index` strictly along intact
  bond edges within `[inner_radius, outer_radius]` via pure-JAX graph
  shortest-path relaxation (`GraphImpactDamageResult`), preventing shock damage
  from jumping across pre-existing cracks.
- **Atomic topology-pool commit**: `commit_island_split_to_topology_pool`
  lowers an island split directly into an atomic `split_preallocated_owner`
  transaction on `TopologyEventPlan` conserving total mass, linear momentum,
  and angular momentum (`IslandTopologySplitResult`), while
  `build_rigid_topology_split_proposal` emits a replay-bound
  `RigidTopologyProposal`.

## Deterministic convex fracture authoring

Host-side deterministic authoring plans partition any watertight convex shell
(`ConvexShapePlan`, including axis-aligned boxes from `box_convex_shape`) into
watertight convex fragment chunks and lower them directly into bond and support
graphs:

- **Seeded anisotropic Voronoi fragmentation (`VoronoiFractureAuthoringPlan`,
  `author_voronoi_fracture`)**: Generates deterministic site distributions
  across `VoronoiSitePattern` (`"uniform"`, `"clustered"`, `"radial"`,
  `"sphere"`) with optional anisotropic `cell_scale` and `cell_rotation`, and
  clips the shell against exact Voronoi half-spaces.
- **Multi-axis noisy-plane slicing (`NoisyPlaneSliceAuthoringPlan`,
  `author_noisy_plane_fracture`)**: Recursively slices a convex shell along
  multi-axis planes perturbed by deterministic multi-octave $C^2$ 3-D value
  noise (`value_noise_3d_with_gradient`).
- **Exact interface areas and one-call lowering (`FractureAuthoringResult`)**:
  Computes exact polygonal contact areas, centroids, and outward normals
  between adjacent fragments, certifies shell volume conservation
  (`volume_residual`), and emits ready-to-prepare `FixedBondGraphPlan` and
  `SupportGraphHierarchyPlan` instances plus
  `result.prepare_rigid_body_system(fixed_mask=...)`.

### End-to-end fracture authoring, stress solve, and island split

```python
import jax.numpy as jnp
import numpy as np

from phydrax.applications.fracture import (
    BondStressGraphPlan,
    BondStressMaterialPlan,
    BondStressSolverPolicy,
    VoronoiFractureAuthoringPlan,
    author_voronoi_fracture,
    solve_bond_stress,
    split_support_graph_islands,
)
from phydrax.discretization.particle import box_convex_shape

# 1. Fragment a 1 m cube into 8 deterministic Voronoi chunks grounded at z = 0.
shell = box_convex_shape((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
authored = author_voronoi_fracture(
    VoronoiFractureAuthoringPlan(
        shell,
        8,
        pattern="uniform",
        seed=42,
        density=2400.0,
        ground_plane_z=0.0,
    )
)
_, bodies, kinematics, _, support_graph = authored.prepare_rigid_body_system()

# 2. Solve quasi-static 6-DOF bond stresses under lateral overload.
material = BondStressMaterialPlan(
    compression_elastic_limit=2.0e6,
    compression_fatal_limit=4.0e6,
    tension_elastic_limit=2.0e5,
    tension_fatal_limit=4.0e5,
    shear_elastic_limit=3.0e5,
    shear_fatal_limit=6.0e5,
)
stress_graph = BondStressGraphPlan(
    authored.bond_graph_plan,
    material,
    policy=BondStressSolverPolicy(linear_solver="lsmr", tolerance=1.0e-8),
    node_volumes=authored.chunk_volumes,
).prepare(bodies)

ext_force = jnp.zeros((authored.chunk_volumes.shape[0], 3), dtype=jnp.float64)
ext_force = ext_force.at[0, 0].set(jnp.asarray(1.0e7, dtype=jnp.float64))
stress_res = solve_bond_stress(
    stress_graph, kinematics, external_force=ext_force, gravity=(0.0, 0.0, -9.81)
)

# 3. Split newly disconnected structural islands on the support graph.
support_state = support_graph.initialize_state()
intact_mask = stress_res.bond_state.intact
split_res = split_support_graph_islands(support_graph, support_state, intact_mask)
```
