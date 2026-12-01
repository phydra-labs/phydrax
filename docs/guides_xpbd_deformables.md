# XPBD deformables, skinning, and unified attachments

Phydrax provides compliance-regularized substepped Extended Position-Based
Dynamics (XPBD) solvers for volumetric tetrahedral solids and discrete-shell
cloth alongside inversion-safe polar decompositions, barycentric mesh skinning
with exact virtual-work pullback, element-level collision exclusion filters,
and unified bilateral attachments coupling deformables to world anchors, rigid
bodies, and reduced-coordinate articulations.

## Architecture map

| Concern | Public owner | Principal contracts |
| --- | --- | --- |
| Inversion-safe polar decomposition & cofactors | `phydrax.linalg` | `signed_polar_rotation3`, `signed_polar_rotation2`, `cofactor3x3`, `SignedPolarRotation3Result`, `SignedPolarRotation2Result` |
| Tetrahedral & surface mesh skinning | `phydrax.discretization.fem` | `TetrahedralSkinningPlan`, `PreparedTetrahedralSkinning`, `SurfaceSkinningPlan`, `PreparedSurfaceSkinning`, `evaluate_skinned_positions`, `pullback_skinned_forces`, `compute_area_weighted_vertex_normals`, `skinning_duality_evidence`, `SkinningDualityEvidence` |
| Element-level collision exclusion filters | `phydrax.discretization.contact` | `DeformableElementFilterPlan`, `PreparedDeformableElementFilter`, `ElementExclusionRule`, `ElementFilterFeatureKind`, `ElementFilterTargetKind`, `ANY_BODY_ID`, `pack_element_filter_key`, `pack_element_filter_keys`, `unpack_element_filter_key` |
| Unified world/rigid/articulated/deformable attachments | `phydrax.discretization.fem` | `DeformableAttachmentAnchorKind`, `DeformableAttachmentAnchorSpec`, `UnifiedDeformableAttachmentPlan`, `PreparedUnifiedDeformableAttachment`, `UnifiedAttachmentSideState`, `UnifiedAttachmentSidePullback`, `UnifiedAttachmentProjectionResult`, `UnifiedAttachmentDualityEvidence` |
| Substepped XPBD volumetric tetrahedral FEM | `phydrax.applications.solid_mechanics` | `XPBDTetrahedralMaterial`, `XPBDTetrahedralPlan`, `PreparedXPBDTetrahedral`, `XPBDTetrahedralState`, `CauchyStressState`, `XPBDTetConstitutiveKind`, `XPBDTetTopologyKind`, `VelocityAveragingMode` |
| Substepped XPBD discrete-shell cloth | `phydrax.applications.solid_mechanics` | `XPBDShellClothMaterial`, `XPBDShellClothPlan`, `PreparedXPBDShellCloth`, `XPBDShellClothState`, `NonManifoldEdgePolicy`, `project_cloth_self_collisions`, `XPBDDeformableEvidence` |

## Capability boundary vs implicit Newmark elastodynamics

XPBD deformables and implicit Newmark finite-element dynamics serve distinct
scientific regimes and carry distinct capability identifiers. Do not treat one
as a drop-in replacement for the other:

| Property | Substepped XPBD (`XPBDTetrahedralPlan`, `XPBDShellClothPlan`) | Implicit Newmark FEM (`FiniteElementDynamicsPlan`) |
| --- | --- | --- |
| Capability ID | `solid-mechanics.xpbd-tetrahedral-substepped-compliance`, `solid-mechanics.xpbd-discrete-shell-cloth-substepped-compliance` | Implicit elastodynamics / variational FEM (`phydrax.applications.solid_mechanics`) |
| Formulation | Substepped compliance-regularized local Gauss–Seidel / Jacobi position projection over graph-colored partitions | Global implicit Newton–Krylov / sparse tangent solve of momentum equilibrium |
| High stiffness & exact stress convergence | Compliance scales with $1/\Delta t_{\text{sub}}^2$; high Young's modulus requires more substeps/iterations to approach exact quasi-static stiffness | Exact global residual convergence to user-specified Newton and Krylov tolerances |
| Inversion robustness | Smooth through $\det(F) \le 0$ via `signed_polar_rotation3` / `cofactor3x3` and smooth up to $\nu = 0.5$ | Standard log-barrier / hyperelastic laws refuse inverted quadrature points ($\det(F) \le 0$) |
| Primary use | Interactive/batched soft robotics, cloth manipulation, large-deformation compliant contact, differentiable RL rollouts | High-accuracy structural mechanics, modal/harmonic analysis, certified stress/strain verification |

Every XPBD step emits `XPBDDeformableEvidence` containing `capability_id`,
`max_constraint_residual`, `min_determinant`, `inverted_element_count`,
`kinetic_energy`, `elastic_potential_energy`, `AdmissibilityHeader`, and a
`ValidityReport` monitoring element inversion and residual bounds.

## Inversion-safe polar decomposition and cofactors

Volumetric and shell elasticity near crushing or folding contacts must remain
finite and differentiable even when an element collapses ($\det(F) = 0$) or
inverts ($\det(F) < 0$). `phydrax.linalg` provides three inversion-safe small
tensor primitives:

- `cofactor3x3(F)`: computes the exact polynomial cofactor matrix
  $\operatorname{cof}(F) = \det(F) F^{-\top}$ directly from cross products of
  columns of $F$ without ever forming $F^{-1}$. It stays smooth and exact even
  at $\det(F) \le 0$.
- `signed_polar_rotation3(F)`: computes the closest proper 3-D rotation
  $R \in SO(3)$ minimizing $\|F - R\|_F^2$ via signed SVD (flipping the
  smallest singular vector when $\det(U V^\top) < 0$), returning
  `SignedPolarRotation3Result(value, determinant, proper, finite, successful)`.
- `signed_polar_rotation2(F)`: computes the exact closed-form closest proper
  2-D rotation $R \in SO(2)$ minimizing $\|F - R\|_F^2$, used by discrete-shell
  cloth membrane constraints (`SignedPolarRotation2Result`).

## Tetrahedral and surface mesh skinning

Simulation meshes are often coarser than visual, sensor, or contact proxy
meshes. Phydrax separates rest-pose host binding from pure-JAX evaluation and
exact virtual-work force pullback:

- **Volumetric tetrahedral skinning (`TetrahedralSkinningPlan`)**: embeds each
  skinned vertex in its containing (or nearest, when `allow_extrapolation=True`
  or `clamp_outside_to_surface=True`) simulation tetrahedron using constant
  barycentric weights $x_{\text{skin}} = \sum_{a=0}^3 w_a x_{i_a}$.
- **Surface triangle skinning (`SurfaceSkinningPlan`)**: embeds each skinned
  vertex relative to a simulation triangle in local barycentric coordinates
  $(u, v)$ plus a signed offset $h$ along the interpolated unit area-weighted
  vertex normal (`compute_area_weighted_vertex_normals`).

Calling `plan.prepare()` yields `PreparedTetrahedralSkinning` or
`PreparedSurfaceSkinning`. On device:

- `evaluate_skinned_positions(prepared, sim_positions)` (or
  `prepared.evaluate(sim_positions)`) computes skinned vertex coordinates.
- `pullback_skinned_forces(prepared, skinned_forces, sim_positions=...)` (or
  `prepared.pullback(...)`) applies the exact Jacobian transpose $J_S^\top$
  (linear barycentric gather for tetrahedral skinning, and full VJP including
  normal-rotation dependence for surface skinning when `sim_positions` is
  supplied).
- `skinning_duality_evidence(prepared, sim_positions, sim_variation,
  skinned_forces)` certifies virtual-work duality
  $\langle f_{\text{skin}}, J_S \delta x \rangle = \langle J_S^\top f_{\text{skin}}, \delta x \rangle$
  along with global linear force and angular moment balance defects
  (`SkinningDualityEvidence`).

## Deformable element collision exclusion filters

When a deformable solid or cloth is attached to a rigid link, gripper pad, or
another deformable mesh, immediate contact between the attached elements and
the anchor body produces conflicting impulses. `DeformableElementFilterPlan`
compiles declarative `ElementExclusionRule` entries into a sorted `int64`
key-pair table (`PreparedDeformableElementFilter`):

- Feature keys pack `(body_id, kind, element_index)` into nonnegative `int64`
  integers (`pack_element_filter_key`, `pack_element_filter_keys`,
  `unpack_element_filter_key`) across `ElementFilterFeatureKind`
  (`"vertex"`, `"edge"`, `"triangle"`, `"tetrahedron"`, `"body"`, `"all"`),
  with `ANY_BODY_ID` wildcarding body matches.
- Rules operate at `"vertex"`, `"triangle"`, `"tetrahedron"`, `"body"`, or
  `"all"` granularity (`ElementFilterTargetKind`), automatically expanding
  tetrahedral and triangular exclusions to incident lower-dimensional features
  when `tetrahedral_meshes` or `triangle_meshes` are supplied.
- On device, `prepared_filter.is_excluded(left_keys, right_keys)` answers
  batched exclusions in $O(\log K)$ via pure-JAX binary search without dynamic
  allocation.

## Unified rigid, articulated, and deformable attachments

`UnifiedDeformableAttachmentPlan` binds arbitrary left/right pairs of
`DeformableAttachmentAnchorSpec` endpoints across six anchor kinds
(`DeformableAttachmentAnchorKind`):

- `"world"` (`DeformableAttachmentAnchorSpec.world(world_positions)`)
- `"rigid-body"` (`DeformableAttachmentAnchorSpec.rigid_body(body_ids, local_anchors)`)
- `"articulation-link"` (`DeformableAttachmentAnchorSpec.articulation_link(link_body_ids, local_anchors)`)
- `"vertex"` (`DeformableAttachmentAnchorSpec.vertex(vertex_indices, vertex_count=V)`)
- `"triangle-barycentric"` (`DeformableAttachmentAnchorSpec.triangle_barycentric(...)`)
- `"tetrahedron-barycentric"` (`DeformableAttachmentAnchorSpec.tetrahedron_barycentric(...)`)

Preparing the plan against any referenced `PreparedRigidBodySet` and/or
`PreparedReducedArticulation` yields `PreparedUnifiedDeformableAttachment`,
which exposes:

- `project(left_state, right_state, dt, previous_multipliers=..., is_tgs=True)`:
  performs bilateral mass-splitting XPBD/TGS position/velocity projection using
  effective inverse mass (nodal $w_i$, rigid $m^{-1} + (r \times n)^\top I^{-1} (r \times n)$,
  or articulated Delassus mobility) plus optional compliance $\alpha / \Delta t^2$,
  returning `UnifiedAttachmentProjectionResult` with position/velocity deltas,
  exact left/right pullbacks, and action–reaction `force_balance` /
  `moment_balance` residuals.
- `pullback(left_state, right_state, multiplier)`: maps constraint multipliers
  directly to deformable nodal forces, `RigidBodyLoad` wrenches, or articulated
  generalized joint efforts (`UnifiedAttachmentSidePullback`).
- `duality_evidence(...)`: certifies virtual-work duality and equilibrium
  across mixed rigid, articulated, and deformable sides
  (`UnifiedAttachmentDualityEvidence`).

## Substepped XPBD volumetric tetrahedral FEM

`XPBDTetrahedralPlan` prepares a volumetric tetrahedral solid from rest vertex
coordinates, element connectivity, and `XPBDTetrahedralMaterial(young_modulus,
poisson_ratio, density, constitutive=..., rayleigh_damping=...,
linear_damping=...)`:

- **Constitutive laws (`XPBDTetConstitutiveKind`)**:
  - `"co-rotational-arap"`: separates deviatoric rotation-invariant strain
    $\|F - R\|_F$ (using `signed_polar_rotation3`) from hydrostatic volume
    conservation $\det(F) - 1$.
  - `"neo-hookean"`: rest-volume-scaled Stable Neo-Hookean elasticity using
    exact polynomial `cofactor3x3(F)`, remaining smooth through element
    inversion ($\det(F) \le 0$) and well-defined up to the exact incompressible
    limit $\nu = 0.5$.
- **Topology partitions (`XPBDTetTopologyKind`)**:
  - `"conforming-tet"`: arbitrary unstructured tetrahedral meshes.
  - `"voxel-hex-5tet"`: hexahedral voxel grids split into alternating-parity
    5-tetrahedron partitions so face diagonals match across neighboring voxels.
  - `"voxel-hex-6tet"`: hexahedral voxel grids split into 6-tetrahedron
    partitions.
- **Coloring, damping, stress, and AD**: Host preparation graph-colors
  elements into at most `max_color_partitions` conflict-free Gauss–Seidel
  buckets (with optional `vertex_duplication_averaging=True` and overflow
  elements handled by damped Jacobi with `jacobi_damping`). Substepped velocity
  updates support `velocity_averaging="linear-blend"` to attenuate position
  projection overshoot (`XPBD_TET_SWITCH_DECLARATIONS`). Setting
  `enable_stress_output=True` (or calling `prepared.evaluate_cauchy_stress`)
  computes per-element `CauchyStressState` (`stress`, `von_mises`,
  `hydrostatic_pressure`, `jacobian_determinant`). Both `step` and `rollout`
  use `checkpointed_scan` for memory-bounded reverse-mode differentiation
  through material parameters, initial states, and external forces.

## Substepped XPBD discrete-shell cloth

`XPBDShellClothPlan` models thin membranes and textiles with separate in-plane
stretching/shearing and out-of-plane bending stiffnesses:

- **Isotropic and orthotropic anisotropic membrane elasticity**:
  - `XPBDShellClothMaterial.isotropic(young_modulus, poisson_ratio, thickness=..., density=..., bending_scale=...)`
  - `XPBDShellClothMaterial.anisotropic(young_warp, young_weft, shear_modulus, poisson_warp_weft, thickness=..., density=..., bending_modulus=...)`
  Evaluated over per-triangle warp/weft material frames using
  `signed_polar_rotation2` for inversion-safe 2-D polar extraction.
- **2-manifold dihedral hinge bending**: Host preparation extracts interior
  hinge quads for Grinspun/Bridson dihedral bending (`XPBD_CLOTH_SWITCH_DECLARATIONS`),
  handling non-manifold edges explicitly via `NonManifoldEdgePolicy`
  (`"skip-hinge"` or `"dominant-pair"`). Greedy edge-matched triangle-pair
  graph coloring avoids write conflicts during Gauss–Seidel sweeps.
- **Momentum-conserving velocity damping**: `apply_velocity_damping` damps
  relative in-plane and bending strain rates while conserving total linear and
  angular momentum of free cloth patches.
- **3-bit edge-ownership self-collision**: Setting `enable_self_collision=True`
  with positive `contact_thickness` (or calling `project_cloth_self_collisions`
  directly) projects unilateral vertex–triangle (VT) and edge–edge (EE)
  contacts while assigning each mesh edge to strictly one owning triangle via a
  3-bit ownership mask so shared edges are never double-projected. Passing a
  `PreparedDeformableElementFilter` excludes attached or masked element pairs.

## Quickstart examples

### Differentiable XPBD tetrahedral solid with skinning pullback

```python
import jax
import jax.numpy as jnp
import numpy as np

from phydrax.applications.solid_mechanics import (
    XPBDTetrahedralMaterial,
    XPBDTetrahedralPlan,
)
from phydrax.discretization.fem import (
    TetrahedralSkinningPlan,
    evaluate_skinned_positions,
    pullback_skinned_forces,
)

rest_verts = np.asarray(
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    dtype=np.float64,
)
tets = np.asarray(((0, 1, 2, 3),), dtype=np.int32)

material = XPBDTetrahedralMaterial(
    5.0e4,
    0.45,
    1000.0,
    constitutive="neo-hookean",
    rayleigh_damping=1.0e-3,
)
solid = XPBDTetrahedralPlan(
    rest_verts,
    tets,
    material,
    fixed_mask=np.asarray((True, False, False, False), dtype=np.bool_),
    substeps=4,
    solver_iterations=6,
    enable_stress_output=True,
).prepare()

# Embed one surface sensor/render vertex inside the tetrahedron.
skin = TetrahedralSkinningPlan(
    rest_verts, tets, np.asarray(((0.25, 0.25, 0.25),), dtype=np.float64)
).prepare()

state = solid.initial_state()
skinned_force = jnp.asarray(((0.0, 0.0, -5.0),), dtype=jnp.float64)
nodal_forces = pullback_skinned_forces(skin, skinned_force)
next_state, evidence = solid.step(
    state, jnp.asarray(1.0 / 60.0, dtype=jnp.float64), external_forces=nodal_forces
)
sensor_pos = evaluate_skinned_positions(skin, next_state.positions)
```

### Orthotropic discrete-shell cloth with world attachment

```python
import jax.numpy as jnp
import numpy as np

from phydrax.applications.solid_mechanics import (
    XPBDShellClothMaterial,
    XPBDShellClothPlan,
)
from phydrax.discretization.fem import (
    DeformableAttachmentAnchorSpec,
    UnifiedAttachmentSideState,
    UnifiedDeformableAttachmentPlan,
)

verts = np.asarray(
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)),
    dtype=np.float64,
)
tris = np.asarray(((0, 1, 3), (0, 3, 2)), dtype=np.int32)
cloth_mat = XPBDShellClothMaterial.anisotropic(
    young_warp=2.0e5,
    young_weft=1.2e5,
    shear_modulus=4.0e4,
    poisson_warp_weft=0.25,
    thickness=1.0e-3,
    density=400.0,
    in_plane_damping=1.0e-3,
)
cloth = XPBDShellClothPlan(
    verts,
    tris,
    cloth_mat,
    fixed_mask=np.asarray((True, True, False, False), dtype=np.bool_),
    substeps=4,
    solver_iterations=6,
).prepare()

# Attach cloth vertex 2 to a fixed world anchor via a compliant bilateral constraint.
attachment = UnifiedDeformableAttachmentPlan(
    DeformableAttachmentAnchorSpec.vertex(np.asarray((2,), dtype=np.int32), vertex_count=4),
    DeformableAttachmentAnchorSpec.world(np.asarray(((0.0, 1.0, 0.0),), dtype=np.float64)),
    compliance=1.0e-5,
).prepare()

cloth_state = cloth.initial_state()
cloth_state, cloth_ev = cloth.step(
    cloth_state,
    jnp.asarray(1.0 / 60.0, dtype=jnp.float64),
    external_acceleration=jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64),
)
_, inv_mass = cloth.nodal_masses()
proj = attachment.project(
    UnifiedAttachmentSideState(
        positions=cloth_state.positions,
        velocities=cloth_state.velocities,
        inverse_masses=inv_mass,
    ),
    UnifiedAttachmentSideState(),
    jnp.asarray(1.0 / 60.0, dtype=jnp.float64),
)
```

## Related references

- [Finite-element discretization API](api/discretization/finite_element.md)
- [Linear algebra API](api/linalg.md)
- [Deformable contact guide](guides_deformable_contact.md)
- [Soft robotics guide](guides_soft_robotics.md)
