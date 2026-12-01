# Convex cores, quantized subgrid SDFs, and scene queries

Phydrax unifies Minkowski-rounded convex collision geometry, fixed-budget
differentiable GJK/EPA proximity and linear sweeps, 3-D contact manifold face
clipping, two-level quantized narrow-band signed distance fields (SDFs),
multi-environment broadphase addressing, and posed multi-shape scene queries
under one pure-JAX contract. Every kernel separates immutable host preparation
from device execution, preserves fixed static capacities, and reports explicit
admissibility and overflow evidence instead of silently returning truncated or
degenerate contacts.

## Architecture map

| Concern | Public owner | Principal contracts |
| --- | --- | --- |
| Minkowski-rounded convex cores | `phydrax.geometry` | `ConvexCoreParameters`, `ConvexCoreGeometry`, `ConvexCorePack`, `CubemapGaussMap`, `cook_cubemap_gauss_map`, `convex_core_support`, `convex_core_aabb`, `convex_core_contact_face`, `convex_core_mass_properties` |
| Fixed-budget differentiable GJK/EPA & sweeps | `phydrax.geometry` | `GJKPolicy`, `EPAPolicy`, `gjk_distance`, `epa_penetration`, `convex_core_proximity`, `gjk_raycast_sweep`, `GJKResult`, `EPAResult`, `ConvexProximityResult`, `GJKSweepResult` |
| 3-D face clipping, 4-pt reduction & active-edge filter | `phydrax.discretization.contact` | `ContactManifoldClipPolicy`, `ClippedContactManifold`, `convex_core_contact_manifold`, `clip_polygon_polygon_2d`, `clip_segment_segment_2d`, `reduce_contact_manifold_4pt`, `build_triangle_mesh_edge_adjacency`, `validate_triangle_adjacency_contact` |
| Two-level quantized narrow-band SDFs | `phydrax.discretization.spatial`, `phydrax.geometry` | `QuantizedSubgridSDFPlan`, `SDFHoleRepairPolicy`, `build_quantized_subgrid_sdf`, `sample_quantized_subgrid_sdf_from_geometry`, `PreparedQuantizedSubgridSDF`, `sample_quantized_subgrid_sdf`, `QuantizedSDFQueryResult` |
| Analytic-simplex SDF narrowphase | `phydrax.discretization.contact` | `SubgridSDFContactGeometry`, `SDFNarrowphasePolicy`, `SDFContactWitnessResult`, `vertex_sdf_contact`, `segment_sdf_contact`, `triangle_sdf_contact`, `tetrahedron_sdf_contact`, `mesh_sdf_contact` |
| Ordered IEEE-754 & multi-environment broadphase keys | `phydrax.discretization.spatial`, `phydrax.discretization.contact` | `encode_ordered_float32`, `decode_ordered_float32`, `encode_ordered_aabb_bounds`, `pack_env_morton_keys`, `pack_env_ordered_bounds`, `LBVHContactSearchPlan` |
| Unified posed multi-shape scene queries | `phydrax.geometry` | `SceneQueryPlan`, `SceneShapeEntry`, `HeightFieldGeometrySpec`, `SceneQueryFilter`, `prepare_scene_query`, `PreparedSceneQuery` (`refit`, `raycast`, `sweep`, `overlap`, `point_distance`, `compute_penetration`) |

## Minkowski-rounded convex cores

Every convex core represents the Minkowski sum $K \oplus B(0, r)$ of a local
core primitive $K$ and a closed ball of nonnegative rounding radius
`margin` ($r \ge 0$). Separating the core $K$ from its rounding radius $r$ gives
exact support maps, tight world-space AABBs, closed-form unit-density mass
properties, and smooth first-order proximity derivatives through grazing and
margin-overlapping contact.

`ConvexCoreParameters` declares seven primitive kinds (`ConvexCoreKind`,
encoded on device by `ConvexCoreKindCode`):

- `"point"` (`ConvexCoreParameters.point(margin=r)`): sphere of radius $r$.
- `"segment"` (`ConvexCoreParameters.segment(half_length, margin=r)`): capsule
  with axis half-length and radius $r$.
- `"box"` (`ConvexCoreParameters.box(half_extents, margin=r)`): rounded or
  sharp oriented box.
- `"ellipsoid"` (`ConvexCoreParameters.ellipsoid(radii, margin=r)`): triaxial
  ellipsoid with optional rounding margin.
- `"cylinder"` (`ConvexCoreParameters.cylinder(radius, half_height, margin=r)`):
  finite right circular cylinder along local $z$.
- `"cone"` (`ConvexCoreParameters.cone(radius, half_height, margin=r)`): finite
  right circular cone with base at $z = -h$ and apex at $z = +h$.
- `"polytope"` (`ConvexCoreParameters.polytope(vertices, faces, margin=r, ...)`):
  general closed convex polyhedron.

### Cubemap Gauss maps and packed batches

For polytopes with many vertices, `cook_cubemap_gauss_map(vertices, faces,
subdivision=8, max_hill_climb_steps=16)` (or passing `cook_gauss_map=True` to
`ConvexCoreParameters.polytope`) precomputes on host a 6-face cubemap seed
table and CSR 1-skeleton vertex adjacency graph (`CubemapGaussMap`). Device
support queries (`convex_core_support` and `convex_core_support_with_index`)
map the query direction to its cubemap cell and execute bounded adjacency hill
climbing without scanning all vertices.

`ConvexCoreGeometry(parameters)` wraps a single `ConvexCoreParameters` as an
`AbstractGeometryKernel` supporting `boundary_field`, `boundary_normal`,
`closest_point`, `contains`, `support_map`, `mass_properties`, `bounds`, and
sampling. When heterogeneous shapes participate in one vectorized scene or
solver kernel, `ConvexCorePack.from_cores(cores)` packs all shapes into a
fixed-capacity device structure evaluated uniformly by
`convex_core_pack_support`, `convex_core_pack_aabb`, and
`convex_core_pack_contact_face`.

## Fixed-budget differentiable GJK, EPA, and linear sweeps

`gjk_distance`, `epa_penetration`, `convex_core_proximity`, and
`gjk_raycast_sweep` operate on the Minkowski difference $C = K_A \ominus K_B$
of two posed convex cores, applying `margin_a` and `margin_b` analytically
after core evaluation.

### Shared sign and normal convention

Across GJK, EPA, unified proximity, and 3-D face clipping:

- `normal` is a unit vector pointing **from shape A toward shape B**
  (equivalently, the outward unit normal of $C = K_A \ominus K_B$ at its
  closest boundary point to the origin).
- `witness_a = core_witness_a + margin_a * normal` and
  `witness_b = core_witness_b - margin_b * normal`.
- `signed_distance = (witness_b - witness_a) · normal = core_distance - (margin_a + margin_b)`
  is strictly positive when separated, zero at grazing contact, and negative
  when penetrating.

### Fixed budgets, Danskin differentiation, and fail-closed guards

All iterations and polytope capacities are statically bounded by `GJKPolicy`
(`max_iterations`, `tolerance`, `relative_tolerance`, `simplex_tolerance`) and
`EPAPolicy` (`max_iterations`, `max_vertices`, `max_faces`, `tolerance`,
`degenerate_tolerance`). Terminal status enums (`GJKStatus`, `EPAStatus`,
`GJKSweepStatus`) and `AdmissibilityHeader` record convergence, iteration
limits, capacity exhaustion, and degeneracy without host synchronization.

`convex_core_proximity` attaches a `custom_jvp` implementing exact first-order
Danskin envelope derivatives with respect to poses, half-extents, and margins
whenever `core_distance > 0`. Because rounding shifts the zero-crossing of
`signed_distance` away from `core_distance == 0`, shapes with
`margin_a + margin_b > 0` remain $C^1$-differentiable across grazing contact
and shallow margin overlap (`0 < core_distance <= margin_a + margin_b`). When
the unrounded cores touch or penetrate (`core_distance == 0`, including
zero-margin contact or EPA penetration) or when GJK/EPA fails to converge, the
primal result remains inspectable while derivatives are guarded fail-closed.
Both transitions are audited by `PROXIMITY_CORE_REGIME_SWITCH` and
`PROXIMITY_ZERO_MARGIN_SWITCH`.

`gjk_raycast_sweep` computes linear time-of-impact `toi` in $[0, 1]$ between
two translating cores via fixed-budget conservative advancement, distinguishing
`HIT`, `MISS`, `INITIAL_OVERLAP`, `ITERATION_LIMIT`, and `DEGENERATE` lanes.

## 3-D face clipping, 4-point reduction, active edges, and geometric PCM

Single witness points from GJK/EPA cannot stabilize flat-on-flat stacking or
edge-on-face contact without rotational jitter. `convex_core_contact_manifold`
combines `convex_core_proximity`, `convex_core_contact_face`, and 2-D tangent-plane
clipping into a fixed-capacity 4-point `ClippedContactManifold` governed by
`ContactManifoldClipPolicy`:

1. **Incident and reference face extraction**: Each core emits its supporting
   face (`convex_core_contact_face`), returning a 1-point apex/sphere witness,
   a 2-point generator segment (such as a cylinder side or cone slant), or a
   polygonal face (box face, cylinder cap, cone base, polytope facet).
2. **Tangent-plane clipping**: Segment–segment pairs use
   `clip_segment_segment_2d` (handling both crossing and parallel overlapping
   generators); polygon–polygon pairs project onto the reference face frame and
   run fixed-capacity Sutherland–Hodgman clipping (`clip_polygon_polygon_2d`),
   flagging `clip_overflow` if `max_polygon_vertices` is exceeded.
3. **4-point deepest + max-area reduction**: `reduce_contact_manifold_4pt`
   retains the deepest point, the farthest point from it, the point maximizing
   triangle area, and the fourth point maximizing inscribed quadrilateral area
   (for example, reducing an 8-gon contact patch between two boxes rotated by
   $45^\circ$ to its maximal-area inscribed square).

### Triangle active-edge Voronoi filtering

On piecewise-linear triangle meshes, colliding along an internal flat or
concave edge can generate spurious lateral normals ("ghost-edge snagging").
`build_triangle_mesh_edge_adjacency(vertices, faces, flat_angle_tolerance=...)`
precomputes per-triangle 3-bit active-edge masks and neighbor face normals on
host. On device, `validate_triangle_adjacency_contact` checks whether a contact
lies on an inactive internal edge or violates a convex neighbor's Voronoi
plane, clamping or rejecting the normal and returning a
`TriangleAdjacencyContactResult` (`corrected_normal`, `is_valid`,
`was_corrected`, `on_edge_mask`, `face_normal`).

### SE(3)-anchored geometric persistent contact manifolds (PCM)

Across time steps, persistent contact manifolds preserve spatial contact
anchors in each body's local frame (`ContactManifoldState` in
`phydrax.applications.contact`). On each step, retained local anchors are
transformed to current world poses; points exceeding the normal separation
threshold or tangential drift bound are evicted; incoming clipped candidates
inherit transported warm-start impulses and tangential slip from spatially
matched retained anchors; and contacts are clustered by normal cone
($n_1 \cdot n_2 \ge \cos\theta$) before reducing each cluster to at most four
points with `reduce_contact_manifold_4pt`.

## Two-level quantized narrow-band SDF subgrids

For complex concave rigid shapes, `QuantizedSubgridSDFPlan` prepares a compact
two-level signed distance representation on host via
`build_quantized_subgrid_sdf(source, plan)` (in `phydrax.discretization.spatial`)
or `sample_quantized_subgrid_sdf_from_geometry(source, plan)` (in
`phydrax.geometry`), accepting either a `TriangleBVH` or any 3-D
`CompiledGeometry`:

- **Level 0 (coarse background grid)**: Dense float32 trilinear grid of shape
  `(Nx + 1, Ny + 1, Nz + 1)` covering the padded domain box.
- **Level 1 (sparse quantized narrow-band subgrids)**: Coarse cells within the
  narrow band whose interior deviates from coarse trilinear interpolation by
  more than `linearity_tolerance` allocate a duplicated-boundary subgrid block
  of $(S + 1)^3$ samples (`subgrid_size=S`), indexed by an `int32` indirection
  table (`-1` marks coarse-only cells). Linear far-field blocks are pruned, and
  `QuantizedSubgridSDFEvidence` reports `active_blocks`,
  `pruned_outside_band_blocks`, `pruned_linear_blocks`, `compression_ratio`,
  and `max_linearity_pruning_error`.
- **Quantization precision**: `quantization` selects `"uint8"` (255 levels),
  `"uint16"` (65535 levels, default), or `"float32"` (unquantized). The
  verified `float32` representation/dequantization error bound is recorded
  explicitly in `PreparedQuantizedSubgridSDF.quantization_error_bound` and
  propagated into downstream contact proxy-error bounds.
- **Analytical trilinear gradients & smooth outside-box extrapolation**:
  `sample_quantized_subgrid_sdf(sdf, points, gradient_floor=1e-8)` evaluates
  both signed distance and its exact analytical trilinear derivative. Queries
  outside the SDF support box clamp smoothly to the box boundary
  (`SDF_SUBGRID_CLAMP_SWITCH`), extrapolate via $\sqrt{d_{\text{in}}^2 + \|q - q_{\text{box}}\|^2}$
  for $d_{\text{in}} \ge 0$ (and $d_{\text{in}} + \|q - q_{\text{box}}\|$ for
  $d_{\text{in}} < 0$) so outside distance and analytical gradient remain
  continuous, `jax.grad`-consistent, and 1-Lipschitz for enclosed geometry, and
  mark `in_bounds=False` with `SDFSubgridReason.OUTSIDE_GRID_BOX` in
  `AdmissibilityHeader`. Vanishing trilinear gradients (such as medial-axis
  saddles) trigger `SDF_SUBGRID_GRADIENT_FLOOR_SWITCH`, set
  `degenerate_gradient=True`, and substitute a deterministic unit direction.
- **Opt-in Eikonal hole repair**: Closed meshes default to
  `SDFHoleRepairPolicy(mode="none")` using `"winding_number"` or
  `"pseudonormal"` sign determination. For open or leaky meshes, explicitly
  supplying `SDFHoleRepairPolicy(mode="eikonal-relaxation", max_iterations=128,
  eikonal_tolerance=1e-2)` performs host-side Eikonal sign-flip relaxation and
  reports `repaired_hole_voxels` and `max_eikonal_defect` in
  `QuantizedSubgridSDFEvidence`.

## Analytic-simplex SDF narrowphase

`SubgridSDFContactGeometry(sdf, position=..., orientation=...)` wraps a
`PreparedQuantizedSubgridSDF` as a posed `AbstractImplicitContactGeometry`
declaring `ContactGuaranteeLevel.PRACTICAL_CONSERVATIVE` and binding
`sdf.quantization_error_bound` into `feature_policy.proxy_error`. Pose updates
stay pure-JAX via `geometry.with_pose(position, orientation)`.

Five fixed-budget pure-JAX narrowphase kernels evaluate `SDFContactWitnessResult`
against any `SDFTarget` (`PreparedQuantizedSubgridSDF` or
`SubgridSDFContactGeometry`) under `SDFNarrowphasePolicy`:

- `vertex_sdf_contact`: direct point-vs-SDF evaluation with medial-axis
  detection (`SDF_MEDIAL_AXIS_SWITCH`).
- `segment_sdf_contact`: fixed-iteration Golden Section minimization along line
  segments (`SDF_GOLDEN_SECTION_SWITCH`).
- `triangle_sdf_contact`: 1-Lipschitz circumscribed-sphere culling
  (`SDF_SPHERICAL_CULL_SWITCH`), 1-to-4 triangle subdivision refinement, and
  monotone 2-simplex barycentric projected gradient descent
  (`SDF_PGD_ACCEPT_SWITCH`).
- `tetrahedron_sdf_contact`: spherical culling followed by 3-simplex
  barycentric PGD for volumetric deformable elements.
- `mesh_sdf_contact`: symmetric two-pass triangle-mesh-vs-SDF narrowphase
  clustering witnesses by normal cone (`cluster_normal_dot`) and reducing each
  cluster to at most `max_contacts_per_cluster` (4) contacts.

## Multi-environment broadphase keys

When simulating $E$ parallel reinforcement-learning or ensemble environments in
one packed scene at overlapping world coordinates, environment isolation is
enforced directly in the radix-sort keys of `phydrax.discretization.spatial`:

- `encode_ordered_float32` and `decode_ordered_float32` map IEEE-754 `float32`
  coordinates monotonically onto unsigned `uint32` integers (flipping all bits
  for negatives and only the sign bit for nonnegatives).
- `encode_ordered_aabb_bounds(lower, upper, snap_bits=4)` quantizes float32
  AABB endpoints into conservative even-min / odd-max `uint32` sweep keys so
  minimum bounds always sort before coincident maximum bounds.
- `pack_env_morton_keys(env_ids, morton_codes, env_bits=16, code_bits=30)`
  places the environment ID in the most significant bits of a `uint64` key
  above the 30-bit Morton code.
- `pack_env_ordered_bounds(env_ids, lower, upper, env_bits=10, shift_bits=10,
  shared_env_id=-1)` packs environment IDs into ordered `uint32` AABB keys
  while expanding shared-environment obstacles (`env_id == shared_env_id`) to
  the full key span so they intersect every environment.

Passing `env_ids`, `shared_env_id=-1`, and `env_bits=16` to
`LBVHContactSearchPlan` partitions the linear BVH into environment-isolated
subtrees with shared static/ground actors, eliminating cross-environment pairs
and yielding $O(E)$ traversal work instead of $O(E^2)$.

## Unified posed-scene queries

`SceneQueryPlan` builds a queryable posed scene from `SceneShapeEntry` items
spanning all four `SceneShapeKind` representations: `"convex-core"`,
`"triangle-mesh"` (`TriangleRayQueryPlan` / `PreparedTriangleRayQuery`),
`"heightfield"` (`HeightFieldGeometrySpec`, with optional per-cell boolean
`hole_mask` and thickness), and `"subgrid-sdf"`
(`PreparedQuantizedSubgridSDF`).

Calling `prepare_scene_query(plan)` (or `plan.prepare()`) returns a
`PreparedSceneQuery` owning:

- an immutable host-built SAH `PackedBVH` for static actors;
- a dynamic `PackedBVH` refitted purely on device via
  `prepared.refit(scene_poses)` whenever actor poses change; and
- Level-2 actor-local `PackedBVH` trees for multi-shape compound actors.

All five query methods accept a `SceneQueryFilter` (4-word `uint32` bitwise
mask plus `include_static` / `include_dynamic`) and return fail-closed result
structures carrying `SceneQueryStatus` (`HIT`, `MISS`, `TOUCH_OVERFLOW`,
`STACK_OVERFLOW`, `INVALID_INPUT`, `UNSUPPORTED_SHAPE`, `NONCONVERGED`) and
`AdmissibilityHeader`:

- `raycast(origins, directions, max_distances, poses=None, ..., mode=...)`:
  exact analytic/BVH/heightfield/sphere-tracing rays in `"closest-block"`,
  `"any-hit"`, or `"multi-touch"` mode (`SceneRaycastResult`).
- `sweep(swept_core, start_poses, directions, max_distances, ...)`: linear
  convex-core sweeps applying **long-range origin-offset AABB clipping** before
  GJK conservative advancement so million-meter sweeps retain local
  floating-point accuracy, with optional MTD resolution on initial overlap
  (`SceneSweepResult`).
- `overlap(query_core, query_poses, ...)`: convex-core overlap enumeration in
  `"any-hit"` or `"multi-touch"` mode (`SceneOverlapResult`).
- `point_distance(points, ...)`: closest point, signed/unsigned distance,
  outward normal, inside flag, and shape ownership (`ScenePointDistanceResult`).
- `compute_penetration(query_core, query_poses, ...)`: minimum translation
  distance (MTD) push-out direction and depth (`ScenePenetrationResult`).

## Quickstart examples

### Differentiable rounded convex proximity and 4-point face clipping

```python
import jax
import jax.numpy as jnp

from phydrax.discretization.contact import convex_core_contact_manifold
from phydrax.geometry import ConvexCoreParameters, convex_core_proximity

box_a = ConvexCoreParameters.box((0.5, 0.5, 0.5), margin=0.05)
box_b = ConvexCoreParameters.box((0.5, 0.5, 0.5), margin=0.05)
eye = jnp.eye(3, dtype=jnp.float64)

def signed_gap(z_b: jax.Array) -> jax.Array:
    res = convex_core_proximity(
        box_a,
        jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
        eye,
        box_b,
        jnp.asarray((0.0, 0.0, z_b), dtype=jnp.float64),
        eye,
    )
    return res.signed_distance

# Exact Danskin derivative d(signed_distance)/d(z_b) == 1.0 across grazing/margin overlap.
z_grazing = jnp.asarray(1.08, dtype=jnp.float64)
gap, dgap_dz = jax.value_and_grad(signed_gap)(z_grazing)

# Generate a fixed-capacity 4-point contact manifold between two stacked boxes.
manifold = convex_core_contact_manifold(
    box_a,
    jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
    eye,
    box_b,
    jnp.asarray((0.0, 0.0, 1.08), dtype=jnp.float64),
    eye,
)
```

### Quantized subgrid SDF and unified multi-shape scene query

```python
import jax.numpy as jnp
import numpy as np

from phydrax.discretization.contact import (
    SubgridSDFContactGeometry,
    triangle_sdf_contact,
)
from phydrax.discretization.spatial import QuantizedSubgridSDFPlan
from phydrax.geometry import (
    ConvexCoreParameters,
    HeightFieldGeometrySpec,
    SceneQueryPlan,
    SceneShapeEntry,
    Sphere,
    prepare_scene_query,
    sample_quantized_subgrid_sdf_from_geometry,
)

# 1. Build a two-level uint16 narrow-band SDF from compiled geometry.
sphere = Sphere((0.0, 0.0, 0.0), 0.5, feature_id="obstacle").compile()
sdf = sample_quantized_subgrid_sdf_from_geometry(
    sphere,
    QuantizedSubgridSDFPlan(
        coarse_dims=(8, 8, 8),
        subgrid_size=4,
        quantization="uint16",
        narrow_band_relative=0.15,
    ),
)
sdf_geom = SubgridSDFContactGeometry(
    sdf, position=jnp.asarray((0.0, 0.0, 0.5), dtype=jnp.float64)
)

# Evaluate a triangle against the posed subgrid SDF.
witness = triangle_sdf_contact(
    sdf_geom,
    jnp.asarray((-0.2, -0.2, 0.0), dtype=jnp.float64),
    jnp.asarray((0.2, -0.2, 0.0), dtype=jnp.float64),
    jnp.asarray((0.0, 0.2, 0.0), dtype=jnp.float64),
)

# 2. Compose a multi-shape scene combining heightfield, box, and subgrid SDF.
terrain = HeightFieldGeometrySpec(
    np.zeros((4, 4), dtype=np.float64), row_scale=1.0, column_scale=1.0
)
scene = prepare_scene_query(
    SceneQueryPlan(
        (
            SceneShapeEntry("heightfield", heightfield=terrain, is_static=True),
            SceneShapeEntry(
                "convex-core",
                convex_core=ConvexCoreParameters.box((0.5, 0.5, 0.5)),
                is_static=False,
            ),
            SceneShapeEntry("subgrid-sdf", subgrid_sdf=sdf, is_static=True),
        ),
        initial_poses=np.asarray(
            (
                (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
                (2.0, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0),
                (0.0, 2.0, 0.5, 1.0, 0.0, 0.0, 0.0),
            ),
            dtype=np.float64,
        ),
    )
)
ray_hit = scene.raycast(
    origins=jnp.asarray(((2.0, 0.0, 5.0),), dtype=jnp.float64),
    directions=jnp.asarray(((0.0, 0.0, -1.0),), dtype=jnp.float64),
    max_distances=jnp.asarray((20.0,), dtype=jnp.float64),
)
```

## Related references

- [Geometry API](api/geometry.md)
- [Spatial discretization API](api/discretization/spatial.md)
- [Contact discretization API](api/discretization/contact.md)
- [Deformable contact guide](guides_deformable_contact.md)
