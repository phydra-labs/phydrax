# Differentiable fixed-topology geometry

Phydrax separates discrete topology discovery from differentiable coordinate
realization. Geometry and mesh topology are never differentiated. A prepared
realization is valid only while its explicit evidence remains accepted.

## Exact analytic sweeps

`Extrusion(profile, height)` lifts a two-dimensional region into a centered
local-z prism. `Revolution(profile)` interprets the profile coordinates as
`(radius, axial)` and revolves it around local z. Existing rigid transforms
place either result in world coordinates.

```python
import phydrax as phx

profile = phx.geometry.Circle((0.0, 0.0), 1.0)
cylinder = profile.extruded(2.0).compile()

torus_profile = phx.geometry.Circle((2.0, 0.0), 0.25)
torus = torus_profile.revolved().compile()
```

Extrusion preserves exact signed-distance semantics only when the profile is
an exact signed distance. Revolution additionally requires the complete
profile to remain in the non-negative radial half-plane. Query
`compiled.validity()` before using a state-dependent representation.
Revolution measure, uniform sampling, and boundary charts are intentionally
unavailable until radial-moment cubature is supplied.

## Runtime geometry validity

`CompiledGeometry.validity()` checks finite parameter leaves, every declared
`ParameterSpec.bounds`, and representation-specific conditions supplied by a
`GeometryValidityProvider`.

The disposition is one of `VALID`, `INVALID`, or `INCONCLUSIVE`. Restricted
representations without an executable provider are inconclusive. Global design
search accepts restricted representations only when their runtime validity can
be evaluated; invalid candidates are counted as invalid objective evaluations.

Field certificates remain semantic contracts. Runtime validity determines
whether those contracts apply at the current design state.

## Sparse voxel sampling

`VoxelGeometrySamplingPlan` evaluates a compiled boundary field on a prepared
`SparseVoxelGrid`. The resulting numeric values remain differentiable with
respect to the geometry state while voxel topology is fixed. Morton lookup,
active support, and narrow-band selection are discrete.

Sampling and multilinear interpolation do not preserve exact signed-distance
semantics. The returned certificate is explicitly approximate and
piecewise-smooth. An optional `ExactSDFEnclosureCertificate` can certify cell
sign only where its Lipschitz interval excludes zero; cells intersecting that
interval remain unresolved.

## Surfel geometry

`SurfelGeometryPlan` validates current positions, unit normals, scaled tangent
axes, and physical surface weights on stable point ownership. Those arrays
remain differentiable while activation, Morton ownership, overlap routes, ray
hit order, and footprint membership are fixed.

`SurfelGeometryCertificate` separates numeric validity from source authority.
It records position/normal accuracy, orientation scope, coverage scope,
footprint meaning, and optional curvature/error bounds. Local tangent patches
never acquire watertight or exact-SDF semantics implicitly. See
[Surfels](guides_surfels.md).

## Implicit point projection

`ImplicitPointProjectionPlan` binds fixed reference points to one compiled
boundary field. The primal map solves each point back onto the current zero set
inside a fixed trust region. Its derivative uses the normal gauge

```text
point_tangent = -field_parameter_tangent * field_gradient
                / squared_field_gradient_norm
```

Higher derivatives are total derivatives along the normal-gauge level-set flow
`dx/dtheta = point_tangent(x, theta)`. Under an enclosing derivative the
returned point itself moves along that flow, so nested `jax.jacfwd`,
`jax.hessian`, and reverse-over-forward compositions return the flow's second
and higher derivatives at fixed topology. They are not derivatives of the
fixed-anchor Newton iterate, whose foot point drifts tangentially from the flow
at second order.

The derivative is valid only when the returned root residual, field-gradient
margin, and trust-region evidence pass. Failed proposals return finite
reference points and zero accepted motion, but their forward and reverse
sensitivities are NaN. The finite rollback is diagnostic state, not a
zero-sensitivity physical solution.

```python
projection = phx.geometry.ImplicitPointProjectionPlan(
    compiled,
    reference_boundary_points,
    trust_radii,
    source_id="body-boundary",
)
result = projection.realize(candidate_state)
if not result.accepted:
    # Reject the candidate or rebuild the topology epoch.
    ...
```

The normal gauge describes one mesh parameterization. It is not the derivative
of a topology-changing meshing operation and does not preserve arbitrary
tangential CAD correspondence. Use a source chart when tangential material
identity is part of the model.

## Implicit surface discovery

`discover_implicit_surface` consumes a valid three-dimensional region and a
nonperiodic `PreparedTensorGrid`. Discovery is host-side and concrete:

1. evaluate the lattice sign pattern in one batched field call;
2. locate every sign-changing edge root with one vectorized ITP program;
3. split active-cell inside corners into connected components through
   lookup tables over the 256 cube sign configurations;
4. build manifold dual incidence;
5. fit batched regularized QEF vertices with native small solves;
6. orient (one batched gradient) and validate a closed triangle topology;
7. freeze topology, anchor routes, face diagonals, and the BVH overlap pairs
   of triangles' reachable dual-cell boxes, which is the complete
   self-intersection candidate set for every accepted realization.

```python
grid = phx.discretization.TensorGridPlan(
    tuple(phx.discretization.UniformAxisSpec(17) for _ in range(3)),
    axis_names=("x", "y", "z"),
).prepare([[-1.5, -1.5, -1.5], [1.5, 1.5, 1.5]])

surface_plan = phx.geometry.discover_implicit_surface(
    compiled,
    grid,
    source_id="body-surface",
)
surface = surface_plan.realize(candidate_state)
```

Runtime realization preserves static connectivity and output shapes. It checks
geometry validity, the complete lattice sign pattern, root regularity and trust,
QEF solve status, cell containment, face orientation/area, and intersections
between nonadjacent triangles. Invalid output falls back to the discovery
vertices. `refresh_required` means the host must stop the current topology
epoch and rediscover.

Lattice values within the configured zero tolerance fail discovery. Shift or
refine the grid rather than relying on an arbitrary tie convention.

`ImplicitSurfaceRealization.to_triangle_mesh()` is host-only and requires an
accepted concrete realization. Ordinary dense-grid evidence is sampled/local;
it is not a global topology theorem. A `CertifiedImplicitTopology` is required
for a certified-topology claim.

## Neural implicit regions

`NeuralImplicitRegion(network, bounds, ...)` represents the region
`{x in bounds : phi(x; w) <= 0}` of a scalar network `phi`, negative inside, over
explicit axis-aligned bounds. Every PARAMETER array of the network (by its
resolved array roles) becomes a design parameter `ParameterId(feature_id, path)`
of the compiled `DesignState`; FIXED arrays such as `fixed_field` data stay fixed
kernel data and never become design parameters, and networks with model state are
refused. The kernel rebuilds the network from the state, its fixed data, and its
static structure. Weights therefore train only through the geometry design-state
route (`with_parameters`, `with_state`, or an objective over the state). A
`GeometryDomain` wrapping the compiled geometry stays a fixed domain.

Construction checks sampled evidence at the current weights host-side and
refuses (`ValueError`) when a check fails:

1. a Lipschitz upper bound, constructed for a plain `MLP` as the product of layer
   Frobenius norms and activation Lipschitz constants (`CONSTRUCTED`), or declared
   through `lipschitz_upper_bound` (`DECLARED`); either is checked against
   sampled gradient norms;
2. an `evaluation_error` bound on evaluated field values;
3. sign margins: `interior_points` satisfy `phi <= -(sign_margin + error)`, while
   `exterior_points` and the lattice nodes on the bounds satisfy
   `phi >= sign_margin + error`;
4. a sampled topology: the Betti numbers and boundary components of the zero set
   resolved from the field signs on a uniform `discovery_resolution` lattice.

The evidence is sampled, not a proof. No covering argument bounds the field
between lattice nodes and sample points, so a zero-set component or sign change
between samples can go undetected. The `FieldCertificate` therefore reports
`SignReliability.LOCAL`, `ZeroSetAccuracy.APPROXIMATE`, and no
`topology_identity`, whether the Lipschitz bound is constructed or declared; it
carries the Lipschitz bound and evaluation error. Consumers that require reliable
sign, such as implicit curve and surface discovery, refuse these regions.
`BOUNDARY_NORMAL` is advertised only for networks whose declared regularity is at
least C1 (for example `tanh` or `sin`, not ReLU) when `gradient_margin` holds at
the lattice zero crossings. Measures, boundary sampling, and closest points are
not advertised.

```python
# `network`: a pretrained phx.nn.models.MLP(in_size=2, out_size="scalar", ...)
# whose zero set bounds the body.
region = phx.geometry.NeuralImplicitRegion(
    network,
    [[-1.5, -1.5], [1.5, 1.5]],
    interior_points=[[0.0, 0.0]],
    exterior_points=[[1.4, 1.4]],
    sign_margin=0.05,
    evaluation_error=1.0e-12,
    gradient_margin=0.1,
    discovery_resolution=33,
    feature_id="neural-body",
)
geometry = region.compile()
domain = phx.domain.GeometryDomain(geometry)

trained = geometry.with_parameters({region.parameter_ids[0]: updated_weight})
checked = region.recertify(trained.state).compile()
```

`CompiledGeometry.validity(state)` rechecks every sampled margin at any state but
stays inconclusive away from the checked weights, because the sampled topology is
resolved only at those weights. `region.recertify(state)` reruns every check at
the trained weights and rejects the state when a margin fails or the sampled
`ImplicitRegionTopology` differs, for example when a disk splits in two or
vanishes.

## Finite-element mesh motion

`FiniteElementMeshMotionPlan` maps a fixed boundary-coordinate provider into a
full-dimensional vertex-coordinate FE mesh. The support envelope is:

- two- or three-dimensional full-dimensional meshes;
- triangle, quadrilateral, tetrahedron, hexahedron, prism, or pyramid cells;
- P1/Q1 vertex coordinates;
- fixed connectivity and entity IDs;
- one supplied coordinate for every topological boundary vertex (every vertex for
  the `PRESCRIBED` route).

`FiniteElementMeshMotionPolicy(route=...)` selects the interior extension:
`HARMONIC` (graph Laplacian, valid on convex planar domains), `LINEAR_ELASTICITY`
(Jacobian-stiffened elasticity that keeps small cells near moving inclusions rigid),
`WINSLOW` (inverse harmonic map whose barrier keeps maps onto a convex reference
valid), `MMPDE` (Huang–Russell moving-mesh PDE equilibrium for a monitor `M(points)`,
an `AbstractMeshMonitor` PyTree passed to `realize`), or `PRESCRIBED`. Linear
operators are fixed at preparation and solved through `phydrax.linalg` with RHS-only
differentiation; nonlinear routes solve
through `phydrax.nonlinear` with implicit root derivatives in the boundary design and
monitor parameters. The shared `MotionValidityPlan` validates signed corner
Jacobians inside the traced step and rejects orientation reversal, small Jacobians,
excessive displacement, nonfinite values, rejected boundary maps, or failed route
solves; `motion.certify(coordinates)` is the host-epoch Bernstein certificate.

```python
motion = phx.discretization.FiniteElementMeshMotionPlan(
    discretization,
    projection,
)
realization = motion.realize(candidate_state, numeric_version="shape-design-7")
context = phx.equations.FiniteElementExecutionContext(
    realization.runtime,
)
```

The caller-supplied nonempty `numeric_version` identifies the proposed numeric
coordinate state and participates in runtime identity; it is not inferred from array
values or a display label. The execution runtime always contains finite accepted
coordinates. On a failed proposal it contains the base coordinates, while
`realization.accepted` remains false. State-design line searches must include
`accepted` in both `state_admissibility` and `state_realization`; fallback physics
must never make an invalid candidate acceptable.

Boundary entity membership is static during an epoch. Reclassifying a boundary,
changing connectivity, or rebuilding a volume mesh is a topology event. Phydrax
does not differentiate or automatically transfer state across that event.

## Learned design on a fixed physical realization

Learned parameterizations restrict an existing physical state/design problem;
they do not discover mesh topology or train a decoder.
`reparameterize_state_design(problem, decode, latent_template,
physical_template, *, decoder_id, realization_id, latent_bounds=None,
design_admissibility=None)` freezes the decoder and composes it through the
physical residual, objective, constraints, bounds, and state certification.
Templates fix both PyTree schemas, shapes, and dtypes. The realization identity
must continue to name the same geometry, mesh, and schema, and the optional
admissibility predicate must reject invalid decoded geometry before the
physical solver runs rather than substitute fallback geometry.

Original physical bounds remain composed constraints; latent bounds are
additional and never replace them. `StateDesignParameterization.response_vjp`
solves and accepts the physical state and transpose system before pulling the
response through the decoder. It forms neither a dense decoder Jacobian nor an
optimizer derivative. A stationary result for
`parameterization.problem` is stationary only over the frozen decoder image,
not the full coordinate, density, or topology space.

Solid mechanics supplies two exact lowerings over this foundation:

- `prepare_learned_shape_design` requires an existing `StateDesignProblem`
  whose state solver is `FiniteElementStateSolver` or
  `NeuralVariationalStateSolver`, an exact-schema `DesignState` physical
  template, and a mandatory realized-geometry admissibility predicate.
  Nontrainable schema parameters must remain equal to the template, and schema
  bounds are retained in addition to the original physical constraints.
- `prepare_learned_topology_design` requires a
  `TopologyMechanicsProblem` and a decoder returning the prepared cell-density
  array. Cells outside the prepared design mask remain exactly at their fixed
  densities before and after the existing density transform. The original
  filter, projection, material interpolation, volume constraint, load cases,
  branch gates, and FE authority remain in force. Despite the API name, the FE
  cell connectivity and prepared density-transform realization are fixed.

Shape lowering returns a `StateDesignParameterization`; solve its `.problem`
with the ordinary state/design methods and separately decide the required
physical reporting or reanalysis route. Topology lowering returns
`LearnedTopologyDesign`.
`solve_learned_topology_design(design, initial_states, initial_latent,
reanalysis_plan, initial_reference_state, *, method=None, termination=None,
args=None)` performs the latent solve—`ReducedMMA` by default—and then
mandatorily calls the existing `reanalyze_topology_design` protocol from its
`TopologyReanalysisPlan`.

`LearnedTopologyResult.accepted` requires latent solve success, accepted source
state/adjoint evidence, accepted reference transfer and FE mechanics
reanalysis, and the reference problem's volume constraint. Its
`latent_result` certificate remains a latent-coordinate certificate.
Independent reference FE reanalysis, not the decoder or a learned proposal, is
the final physical authority.

If a binary or otherwise hard design is required, implement extraction in the
reanalysis plan's transfer function. That transfer and the final reference
solve occur after the smooth latent optimization and outside every derivative.
Thresholding is never smuggled into the decoder VJP, and successful relaxed
mechanics cannot stand in for acceptance of the extracted design.

## Signed-distance reinitialization, boundary blending, and trust gating

Implicit level-set optimization often requires restoring signed-distance
properties, locking preserved boundary patches, and gating surface movement
between design epochs:

- **Exact surface-BVH reinitialization** (`reinitialize_sdf_exact`): discovers
  the zero set of a 3D `CompiledGeometry` adaptively without allocating a dense
  Cartesian grid, builds a `TriangleBVH`, and evaluates signed distances at
  arbitrary query points with `SignedDistanceSign` (`"winding_number"` or
  `"pseudonormal"`). Returns `(distances, SDFReinitializationEvidence)` with
  sampled Eikonal residuals, zero-set drift, and an honest `FieldCertificate`.
- **Uniform-grid PDE reinitialization** (`reinitialize_sdf_pde` with
  `RussoSmerekaPolicy`): runs Russo–Smereka (2000) subcell-corrected upwind
  reinitialization in pure JAX on 2D or 3D grids with optional `active_mask`,
  inside `jax.jit` with zero host synchronization, and reports Eikonal
  residuals, zero-set drift, and acceptance in `SDFReinitializationEvidence`.
- **Differentiable boundary-patch locking** (`ImplicitBoundaryPatchBlend`):
  wraps a preserved patch's `TriangleBVH` or `SegmentBVH` and evaluates
  `C^1` (`"cubic_smoothstep"`) or `C^2` (`"quintic_smoothstep"`) blend weights
  (`BoundaryPatchBlendProfile`) transitioning from `0` inside `inner_radius` to
  `1` outside `outer_radius`. Calling `.blend(points, reference_values,
  design_values)` locks the combined field onto the reference geometry near the
  patch while remaining differentiable in the design field; `.certificate(
  reference, design)` honestly downgrades combined distance semantics to
  `LEVEL_SET` across the transition band.
- **Host-side surface-distance trust gate** (`audit_surface_distance_trust` with
  `SurfaceDistanceTrustPolicy`): compares a proposed `TriangleMesh` against a
  reference `TriangleMesh` via symmetric `TriangleBVH` distances at vertices
  and face centroids to bound the symmetric `percentile` displacement (default
  `0.99`), and optionally computes certified directed triangle-to-triangle
  Hausdorff enclosures when `certify_hausdorff_bounds=True` or
  `max_hausdorff_distance` is specified. Reject the design proposal or shrink
  the step whenever `SurfaceDistanceTrustEvidence.accepted` is false.

```python
import jax.numpy as jnp
import phydrax as phx

# Pure-JAX PDE reinitialization on a 2D or 3D uniform grid.
phi_reinit, reinit_evidence = phx.geometry.reinitialize_sdf_pde(
    phi_grid,
    (0.05, 0.05),
    policy=phx.geometry.RussoSmerekaPolicy(steps=20, eikonal_tolerance=0.05),
)

# Differentiable C2 lock near a preserved boundary patch.
patch_blend = phx.geometry.ImplicitBoundaryPatchBlend(
    preserved_patch_bvh,
    inner_radius=0.02,
    outer_radius=0.10,
    profile="quintic_smoothstep",
)
combined_phi = patch_blend.blend(query_points, reference_phi, design_phi)

# Host-side trust audit gating surface drift between updates.
trust = phx.geometry.audit_surface_distance_trust(
    proposed_mesh,
    reference_mesh,
    policy=phx.geometry.SurfaceDistanceTrustPolicy(
        max_percentile_distance=0.05,
        max_hausdorff_distance=0.10,
    ),
)
```

## Surface facet selection and quadrature mapping

When loads, supports, or preserved patches are defined geometrically on an
extracted or imported `TriangleMesh`, use the host-side selectors in
`phydrax.geometry.surface` (also re-exported from `phydrax.geometry`):

- `select_surface_facets_by_predicate` selects faces matching a vectorized
  boolean callback `predicate(face_centroids, face_normals)`;
- `select_surface_facets_by_plane`, `select_surface_facets_by_box`, and
  `select_surface_facets_by_normal_cone` provide plane-band, axis-aligned box,
  and normal-cone `SurfaceSelection` constructors and refuse empty selections;
- `map_quadrature_to_surface_selection(bvh, selection, points,
  maximum_distance=...)` projects `(Q, 3)` quadrature points onto a
  `TriangleBVH` and returns a `SurfaceQuadratureMapping` with
  `nearest_face_indices`, `distances`, outward `normals`, and the boolean
  `in_selection_mask` (true where the nearest face belongs to `selection` and
  lies within `maximum_distance`).

## Choosing another geometry route

Use fixed-topology B-Rep realization when stable CAD charts and source-face
identity are available. Use IGA when the simulation is already represented by
an exact supported spline parameterization. Use cut-cell, immersed, or embedded
methods when conforming mesh coordinates are unnecessary. Use implicit surface
realization for explicit surface output or fixed-topology boundary motion; it
does not create a conforming volume topology.

See `examples/differentiable_geometry_fem.py` for an executable surface and FE
workflow.
