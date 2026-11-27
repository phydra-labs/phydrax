# Meshing

`phydrax.meshing` owns mesh construction, adaptation, certification, provider
execution, and topology transitions. Solvers consume the resulting native
carriers; they do not own external meshing sessions.

The built-in qualification catalog includes fourteen scoped native workflow
candidates, covering the original scientific families and explicit T-spline
CAD-to-analysis. For example,
`phx.qualification.builtin_capability_catalog().declaration("meshing.native-implicit")`
describes its support and required gates. The current declarations identify
CPU/binary64 scope and remain unreleased: registration is not a completed
campaign, installed-engine-free witness, or release authorization.
`tools.meshing_qualification` remains the sole authored case inventory and
workflow runner; the catalog does not create another execution system.

## Workflows

Each script is a complete, bounded public-API workflow that checks its own
evidence and prints a JSON summary:

- [`examples/meshing_native.py`](https://github.com/phydra-labs/phydrax/blob/main/examples/meshing_native.py):
  certification, bisection, exact linear field transfer, and a finite-element
  solve on the refined carrier.
- [`examples/adaptive_bisection_heat.py`](https://github.com/phydra-labs/phydrax/blob/main/examples/adaptive_bisection_heat.py):
  adaptive 2D and 3D heat solves with Zienkiewicz-Zhu recovery, Dörfler marking,
  and `NATIVE_BISECTION` refinement.
- [`examples/adaptive_device_simplex.py`](https://github.com/phydra-labs/phydrax/blob/main/examples/adaptive_device_simplex.py):
  solve, mark, refine, and coarsen on the device inside one capacity bucket,
  then commit one certified mesh.
- [`examples/anisotropic_metric_adaptation.py`](https://github.com/phydra-labs/phydrax/blob/main/examples/anisotropic_metric_adaptation.py):
  recovered Hessian, `L^p` metric, `NATIVE_METRIC_2D` adaptation, and re-solve.
- [`examples/ale_conservative_remesh.py`](https://github.com/phydra-labs/phydrax/blob/main/examples/ale_conservative_remesh.py):
  mesh motion assessed by `MeshMotionMonitor`, remeshing on its decision, and a
  conservative second-order remap through the common refinement.
- [`examples/cad_high_order_curving.py`](https://github.com/phydra-labs/phydrax/blob/main/examples/cad_high_order_curving.py):
  OCCT cylinder and sphere, Gmsh tetrahedra, B-Rep association, P2/P3 curving,
  and the Bernstein validity certificate.
- [`examples/boundary_layer_core_mesh.py`](https://github.com/phydra-labs/phydrax/blob/main/examples/boundary_layer_core_mesh.py):
  native advancing boundary layers, a Gmsh core fill, and the merged-mesh audit.
- [`examples/delaunay_voronoi.py`](https://github.com/phydra-labs/phydrax/blob/main/examples/delaunay_voronoi.py):
  exact meshcore Delaunay, constrained Delaunay, Voronoi, and power diagrams.
- [`examples/meshing_omega_h.py`](https://github.com/phydra-labs/phydrax/blob/main/examples/meshing_omega_h.py):
  serial or MPI metric adaptation through the persistent Omega_h worker.

The code blocks of this guide form one sequence: later blocks reuse the
`result` certified in the first.

The native planar-feature qualification's closed sphere, torus, and capped
cylinder PDEs additionally compare the measured source-surface energy error
with the energy error of the exact nodal P1 interpolant. For an exactly
integrated coercive Galerkin problem, best approximation makes the former no
larger than the latter. The qualification evaluates P1 values and gradients on
the certified source cells independently of the form assembler, using analytic
tangential gradients and two tensor Gauss rules on the reference triangle.
It reports both energy errors and their 4-versus-6-point-rule difference, and
requires that difference to be small relative to the measured energies.
The comparison includes twice that observed difference as a numerical
quadrature allowance; it is not an interval error bound. Assembly quadrature and
linear-solver errors are not separately bounded by this criterion, so it is a
numerical qualification rather than a proof of the exact Galerkin inequality:
their effects are included in the measured field error and can make the check
fail. The algebraic residual is checked separately and cannot replace this
accuracy check. For the capped cylinder, forcing is restricted by certified
source-cell ownership to the cylindrical side; the cap forcing is zero.

## Certify an existing mesh

```python
import numpy as np
import phydrax as phx

mesh = phx.discretization.CellMesh.from_triangles(
    np.asarray(((0., 0.), (1., 0.), (0., 1.))),
    np.asarray(((0, 1, 2),), dtype=np.int32),
)
result = phx.meshing.certify_cell_mesh(
    mesh, phx.SpatialCoordinateContract.si(),
)
assert result.audit.passed
```

A `CellMeshingResult` contains the canonical `CellMesh`, independent
`CellGeometrySpec`, physical coordinate contract, quality and audit reports,
compliance, staged trace, provider/runtime identity, and derivative mode.
A failed audit or compliance check is not a successful result.
An optional `surface_source` retains the authoritative boundary chart source,
not a replacement tessellation. `region_boundary_evidence` binds oriented source
region sides to the result's actual labels and patches. An explicit
`planar_embedding` preserves the map from intrinsic two-dimensional coordinates
to the source's world frame. These scientific fields contribute to `result_id`;
runtime provider identity and trace timing do not. Retaining a source chart is
not, by itself, proof of target-to-source fidelity.


`CellGeometrySpec` belongs to `phydrax.discretization`, not FEM. Its coordinate
nodes and element routes can represent geometry of a different polynomial order
from a solver's unknown field. Corner topology remains separate from curved
geometry nodes.

`CellGeometryTransition.reconstruct_surface` handles a nonnested 2D surface edit
when every target cell has an explicit exact reference chart into the source
coordinate geometry. It samples that map at the requested target coordinate
element nodes, then retains endpoint-bound outward displacement and shared-edge
continuity bounds. Corner-only chart inference is unresolved; a reconstruction
whose certified bounds exceed either request is refused. Exact nested transitions
continue to use their existing coordinate-map equality witnesses.

`evaluate_cell_quality` samples differentiable corner quality per cell family:
signed measure, mean ratio, radius ratio, edge aspect ratio, scaled Jacobian,
corner or dihedral angles, condition number, tetrahedral sliver measure, face
warpage, and metric-space quality when a `MeshMetricField` is supplied.
`sampled_valid` is corner evidence, not a validity proof. Audit
`quality_scope` states whether those samples describe the full geometry
(`vertex_geometry`) or only the straight corner cell (`corner_cells`).
Concrete evaluations use specified host binary64 arithmetic without requiring
meshcore. Evaluations under JAX tracing retain differentiability and can differ
in their last bits; a traced evaluation need not bind as the concrete evaluation
supplied to an audit. Metric interpolation remains device-dependent.

Geometric validity is certified by
`phydrax.discretization.certify_cell_geometry_validity`. Polynomial and rational
coordinate maps use whole-cell Bernstein bounds and adaptive subdivision;
variable-topology cells use their native polygon or polyhedral proofs. A map is
`CERTIFIED_VALID` only when its required strict margins are proved, `INVALID`
when an inadmissible value is proved, and otherwise `UNRESOLVED` when the
represented numerical resolution or a missing mathematical premise prevents
proof. There is no caller work/depth budget that turns an unfinished proof into
success. Positive corner samples cannot certify an inverted interior. A
polyhedron that is not star-shaped about its selected center remains
`UNRESOLVED`; that is not a validity disproof.

Native interval/simplex field views compile complete support worksets from the
source boundary without caller-selected face-entry or byte allowances. Structural
and index representability and real runtime allocation limits still apply.

For source-backed coordinates, `CellGeometrySpec` retains a canonical immutable
exact coefficient snapshot and validates its binary64 execution shadows.
Validity certifies the exact scientific map and the execution coefficient map
independently. The combined `status` is invalid if either proof is invalid,
unresolved if either remains unresolved, and valid only when both are valid.
`source_status`, `source_determinant_lower`, `source_determinant_upper`, and
`source_depth` retain the exact-source result. The reported
`maximum_coefficient_rounding_error` is scoped to the coordinate bank and has
physical-coordinate units. `maximum_element_coefficient_rounding_error` reports
dimensionless element-basis coefficient rounding separately; neither is a
whole-map or Jacobian error bound. Source snapshots, both proofs, and both
rounding measures participate in identity and are regenerated by the owning
cold-restoration methods.

An exact `CellGeometryCoordinateMap.source_coordinates()` bank is aligned with
`CellGeometrySpec.coordinates` and its element routes, not implicitly with the
target mesh's vertex table. Restricted maps may retain parent coefficients and
bind exact target-vertex images separately; those images are checked through
the retained maps rather than inferred from rounded coordinate equality.
Layer source-chart revalidation evaluates composed or restricted coordinate maps
at the exact target reference nodes; parent coefficient slots are not treated
as target nodal values.

A cell's Jacobian is certified only above `CellValidityPolicy.determinant_floor()`:
the requested `relative_determinant_floor` (default 2^-35), but never below what
finite-element geometry preparation can evaluate, so no certified cell is
refused there. The policy measures a full-dimensional map by its relative
determinant `r = |det J| / prod |c_j|` (`c_j` the Jacobian's columns) and an
embedded map by its Gram-relative determinant `r^2`. Preparation evaluates the
signed `det(J)` of a full-dimensional cell, whose binary64 sign holds down to a
few units of roundoff relative to `prod |c_j|`, and the Gram determinant
`det(J^T J)` only for embedded cells. Each Jacobian is solved after scaling its
columns to unit length, so the solve's condition number is at most `d^2 / r`
(full-dimensional) or `d^2 / r^2` (embedded) for reference dimension `d`. With
the small-solve limits (condition `1e12`, scaled-determinant tolerance `1e-12`),
full-dimensional cells are evaluable for `r > 16 / 1e12` and embedded cells for
`r^2 > 9 / 1e12`; 2^-35 is the next power of two above both. Both measures are
angles, so the floor does not limit thin (high-aspect-ratio) cells.
For full-dimensional rational coordinate maps, directed Bernstein enclosures
of the Jacobian entries can prove a positive determinant and the same relative
floor without expanding the rational determinant. Coordinate denominators must
also be bounded away from zero. Inconclusive interval bounds fall back to the
exact determinant proof; certificates can therefore carry different bounds and
identities when this proof route establishes validity.
Quadratic tetrahedral maps can similarly bound their affine Jacobian entries
from the four reference vertices before applying outward-rounded determinant
and column-norm bounds. This is a sufficient whole-cell proof, not a sampled
determinant test. Both routes preserve the requested relative floor and prove
the exact source and binary64 execution maps separately. An inconclusive screen
never authorizes acceptance: the exact route remains responsible for the result.
For eligible quadratic tetrahedra, the proof can screen bounded blocks without
materializing each exact polynomial map. A directly screened cell may have no
reusable map-index record; this absence is not a map identity or proof. A later
parent-assisted certification screens such cells again, while indexed reuse
still requires comparison of the complete exact map. Changed enclosures and
map-index availability can change certificate and containing artifact
identities; they do not change the source geometry or validity policy.

Polygon cells are certified without assuming star-shapedness. A planar polygon
is `CERTIFIED_VALID` iff its vertices are finite and distinct, every edge is at
least 2^-30 times the polygon diameter (binary64 resolves the direction of such
an edge, and so its normal, to 2^-20: the edge vector's rounding is at most
`8 u` times the diameter), its boundary is simple
(`polygon_simplicity_2d`: non-adjacent edges are disjoint and adjacent edges meet
only at their shared vertex), it is counterclockwise, and twice its signed area
exceeds the policy floor. An embedded polygon must instead lie within
`CellValidityPolicy.relative_planarity_tolerance` of its Newell plane (relative
to the polygon diameter), be simple in its dominant-axis projection, and have a
squared vector area above the floor. Repeated vertices, self-intersecting
boundaries, clockwise planar loops, and nonplanar embedded loops are `INVALID`;
an undecided simplicity, orientation, planarity, or area decision leaves the cell
`UNRESOLVED`, never valid. The segment and polygon predicates are documented
with the [exact predicates](api/geometry.md#exact-predicates-triangulations-and-diagrams).

`CellMeshAuditPolicy` assigns each audit check a `CellMeshAuditDisposition`
(`REJECT`, `RECORD`, or `SKIP`). Topology checks run on the welded complex in
which vertices within `coincident_vertex_tolerance` of each other (relative to
the bounding-box diagonal, found through a Morton-sorted grid) are merged:
coincident vertices, collapsed and duplicate cells, non-manifold facets, edges,
and vertices (disconnected cell stars), inconsistent facet orientation,
watertight boundary, and self-intersection of the cells of planar and surface
meshes or the welded boundary of volume meshes, through BVH candidate pairs and
exact-or-filtered orientation predicates. By default every check is `REJECT`
except `watertight_boundary`, which is `SKIP`.

Each report partitions its dispositioned checks into `evaluated_checks` and
`skipped_checks`, by finding name in check order (`unused_vertices`,
`unused_geometry_nodes`, `coincident_vertices`, `collapsed_cells`,
`duplicate_cells`, `nonmanifold_facets`, `nonmanifold_edges`,
`nonmanifold_vertices`, `inconsistent_orientation`, `open_boundary`,
`self_intersection`, `invalid_geometry`); a default report skips only
`open_boundary`. `check_counts` gives the finding count of every evaluated check
and every `unresolved_*` entry. `audit.passed` is `True` iff `issues` is empty:
no evaluated `REJECT` check found anything, the geometry, quality, and evidence
bindings held, the quality thresholds and association requirement were met, and
no rejected check was unresolved. It certifies nothing about a skipped check,
and `RECORD` findings appear in `recorded` without failing the audit.

Uncertain predicates are never reported as a pass: self-intersection pairs whose
predicates stay uncertain name `self_intersection_predicates` in `unresolved`,
as do undecided coordinate-map validity certificates (`geometry_validity`).
`CellMeshAuditPolicy.unresolved` rejects or records these findings; it cannot
skip them. Native candidate traversal is complete and streamed, without
caller-supplied connectivity or intersection-count ceilings. Actual allocation
failure and numerical inability to decide a predicate remain distinct failures.
Supplying a `CellGeometrySpec` before a mesh reorder is refused; canonicalize
the mesh before constructing row-bound geometry. Periodic quotient topology is
rebuilt by stable lifted entity IDs while retaining source vertex representative
IDs, periodic lattice, and winding across canonical block/cell ordering.

Local audit success does not prove coverage of an authored source domain.
`certify_cell_mesh(..., certification_inputs=...)` additionally computes a
`MeshCertificationReport` from the retained source, coordinate map, material
assignments, and source-bound witnesses. The result retains it as
`result.certification`; this field is `None` for audit-only certification.
The report composes global embedding, source coverage, continuous fidelity,
and applicable feature obligations. Unsupported proofs remain unresolved, not
successful. `report.revalidate(mesh, geometry)` independently recomputes the
proofs; stored IDs or a passed flag are not substitutes for source operands.
For an exactly affine coordinate map, equality against the complete source
expressions licenses a canonical affine polynomial in the embedding proof.
This removes removable pyramid denominators from shared-vertex and shared-edge
sign tests without changing mesh coordinates or geometry identity. Affine-looking
corners alone do not license this reduction; genuinely curved maps retain their
full expressions and overlapping positive-Jacobian cells are not accepted.
The global-embedding theorem is computed once per mesh, coordinate map and
validity policy and handed on explicitly: a route that already proved it
passes the certificate in its certification request (or
`certify_cell_mesh(..., embedding=...)`), and `revalidate(..., embedding=...)`
accepts an in-hand certificate. Each consumer, including tubular-projection
coverage replay, reuses it only after checking that it binds the same mesh,
coordinate map, local-validity proof and junction set; there is no process
cache.
A restore of a stored report first calls `report.require_premises(inputs,
audit_policy=..., organization=...)` with the rebuilt premises. It compares only
claims fixed by content identity (request, mesh and coordinate-map bindings,
junctions, source revisions, coverage region IDs and occurrence paths, material
assignment, organization IDs, report identity), so a tampered archive is refused
before any proof replay. It accepts nothing: the embedding, coverage, fidelity
and audit proofs are then recomputed once from the same premises, because a
stored claim is not determined by the identities it binds.
Native model archives store per-entity static rows of geometry associations,
embedding witnesses and surface cell tags as array columns (a value table with
int64 row indices, or UTF-8 text with offsets), so manifests stay within the
canonical `MODEL_ARCHIVE_LIMITS`; the decoder rebuilds each record through its
constructor and requires its stored identity.
Ordered association collections and exact facet-overlap records also use
batched owner-specific columns. Their archive content IDs change with this
representation; reconstructed association identities, row order, exact
parameters, occurrence paths, and numerical values do not.
Exact PLC vertex witnesses and retained mixed-adaptation coefficient banks use
the same exact column representation. The retained bank's copied source IDs are
provenance, not authority: accepted adaptation restore checks them and every
exact coefficient against the independently restored source or root geometry,
then reproves the complete coordinate-map transition.
Archive writers use compact, sorted-key JSON manifests. This changes archive
bytes compared with earlier indented manifests but not their JSON data or native
model content IDs; readers continue to admit either whitespace representation.
`MODEL_ARCHIVE_LIMITS` allows 16 MiB of manifest metadata for source identities,
occurrence paths, and exact evidence alongside its 4,096 array leaves. The
1 GiB container and aggregate limits, 256 MiB member limit, and existing
nesting, dtype, and shape checks remain enforced. This admission policy does
not change archive bytes, content identities, or mathematical restoration.
Staged prerequisite reads also validate unselected column records and their local
content identities. Each raw subtree must reproduce its admitted recipe before
column decoding; the reader discards unrequested records rather than rebuilding
their enclosing target geometry. Selecting one field never bypasses malformed
columns elsewhere, and admission still does not certify stored mathematics.
Selected paths can traverse declared record fields, registered named-tuple fields,
and canonical nonnegative decimal tuple indices. An index selects stored data;
it does not establish scientific identity. Consumers must also check the selected
owner, revision, and dependency bindings.
Accepted-state reconstruction can borrow read-only NumPy leaves from immutable
archive-byte snapshots after the complete archive and checksums are admitted.
The ordinary array and model inventory readers retain their existing behavior;
this storage choice does not change archive identities or certify source proofs.
Structured source archives retain the declared blocks, oriented curve or surface
controls, interfaces and source boundary query. Cold restoration replays their
constructors, recomputes the scope banks and identities, and compares the full
stored content before recertifying the retained mesh. A saved finite-element
restart carries the accepted field values and layout; continuation uses the
restored state rather than rerunning the meshing request.
Swept sources likewise retain the profile coordinate element and station
control, and mapped sweeps reconstruct their exact root authority and boundary
query. Independently restored query and domain content must agree before they
are rebound for a new source-fidelity proof.
Layer-core carrier identities now retain only the original and required source
edge inventories derived from the source and request. Recovery history and a
historical core-mesh ID are not scientific authority. Cold restoration derives
actual source-edge support from the retained endpoint and independently checks
complete coverage of required edges, even when the archive content hash matches.
This intentionally changes carrier and dependent result identities and rejects
the superseded archive structure.
Missing continuous fidelity witnesses produce an unresolved certificate with
unbounded directed deviation evidence. Those bounds remain infinity; they are
not replaced with finite estimates or accepted merely because mesh samples agree.

Within one certification operation, identical overall and scoped fidelity
requests can share the freshly computed certificate. Reuse requires the same
actual source and witness, the same tolerance representation, and no additional
normal-angle or parent-proof premise. Different scoped bounds remain separate
obligations, and findings retain their original order. This is not a persisted
proof cache: reconstruction still validates the current scientific operands.
Implicit source-cover existence checks scan bounded host blocks rather than
materializing a mask for the complete cover.
Numeric polygon staging uses mapped scratch blocks that are released while the
final owning arrays are assembled. The retained scaffold and mesh data are not
reduced. A connected triangular complex already has canonical component label
zero, so topology preparation does not sort and copy that complete label bank.
Triangle topology duplicate detection and large vertex-incidence ordering use
released mapped scratch rather than retaining full-size sort buffers in the host
allocator. Incidence order and component labels remain unchanged.

Distance-only analytic or envelope witnesses do not establish source topology.
An explicitly changed envelope has its own source domain; its original-source
deviation and its derived-domain coverage are separate obligations.

For raw or dirty triangle soups (cracked float32 STL/OBJ exports, T-junctions,
degenerate slivers, holes, self-intersections, internal baffles, inverted
shells, nested cavities, or stray debris), `phydrax.geometry.surface.repair_surface_mesh`
(or `phydrax.geometry.surface.repair_surface_arrays` when host NumPy arrays and
`SurfaceRepairEvidence` are desired without JAX `SurfaceModel` wrapping, plus the
optional `SurfaceImportPolicy.repair_policy` hook on `import_surface`)
provides an explicit, audited native C++20 repair pipeline sitting cleanly
between zero-displacement `AuthoredTriangleSheet` and offset-band
`SurfaceEnvelopeSource`. Every geometry-changing switch on `SurfaceRepairPolicy`
defaults to disabled; use `SurfaceRepairPolicy.watertight_solid(...)` for the
canonical solid-repair preset. Single-soup self-arrangement decomposes exact
3D arrangement cells via indirect-predicate radial edge sorting and Kirchhoff
integer winding propagation (falling back to Van Oosterom–Strackee generalized
winding on non-cycle or open soups), Liepa minimum-dihedral dynamic programming
fills eligible loops with exact illegal-contact cap verification, and every run
records `SurfaceRepairEvidence` (max vertex displacement, entity edit counts,
`SurfaceClosureEvidence`, exact `verify_surface_embedding` status, optional
certified Hausdorff bound, and canonical `evidence_id`).

`evaluate_finite_volume_quality` reports skewness and non-orthogonality of every
interior face of a full-dimensional mesh.

## Scopes and organization

A `MeshingScope` names a source, its exact revision, entity kind and degree,
authoritative entity set, and persistent IDs. Boolean scope operations require
matching identity domains. Stale revisions are errors, not empty selections.

`MeshingScope.whole(source, dimension)` includes all declared source occurrences.
For CAD, `from_geometry` resolves a `BRepEntityId` through the actual source
owner, revision, definition, and occurrence. A selector without an occurrence
path is accepted only when its definition has one physical use; reused
definitions require an explicit path. Numeric scope IDs are canonical source
bank IDs, not B-Rep definition indices or provider tags. Accepted label-field
extraction results use the same source projection for scope creation and native
material meshing.

Native BRep-to-`MeshingDomain` conversion retains periodic coedges' native
integer-period gauge and continuous UV loop and pole data. The supplied BRep
authority is rechecked against exact corner incidence, occurrence, patch, and
p-curve-lift evidence. Floating trigonometric endpoint roundoff is not a
geometric gap, and a tolerance cannot authorize replacing source BRep corners
or trims. A placed-domain `authority_id` binds `model.model_id`.
The placed binary64 query linear map must also remain nonsingular and
orientation-preserving; an exact nonsingular placement is refused when its
query realization is singular or reverses orientation.

Exact `MeshingDomain` BRep authority requires a retained `BRepModel`;
`MeshingDomain.from_brep` retains that model. Bare
`MeshingDomain.from_brep_geometry` input without its owning model is an unbound,
generic conversion that checks endpoints only and confers no exact source authority.

`MeshingDomain.stratum_entity_ids(dimension)` returns every canonical source key
of one stratum in slot order, the same keys `entity_id(dimension, slot)` returns
one at a time, and `resolve_entity_id` bisects a per-stratum key index instead of
fingerprinting every slot. Per-entity loops over a domain with one patch per source
face therefore stay linear. Scope-bank numeric IDs and the `domain_id` are unchanged.
Method access on a domain or any other source module costs the same whatever its
size: every `StrictModule` binds methods as Equinox bound-method pytrees without
flattening the receiver.

BRep material regions bind to their source solid occurrences, and each region's
full oriented face/sign boundary must match the supplied topology. Missing
solids or faces and reversed boundary signs are refused.

- `MeshPatch`: geometric boundary support.
- `MeshZone`: exclusive solver/material organization.
- `MeshLabel`: overlapping semantic grouping.
- `MeshAttribute`: entity-associated numerical or categorical data.

When a `MeshPatch` records source-side regions, `source_adjacent_region_ids`
and `source_adjacent_region_occurrence_paths` are parallel oriented pairs. An
exterior side is `None` in both fields; an authored side carries its raw source
region ID and exact occurrence path. Repeated raw region IDs are distinct when
their paths differ. `RegionBoundaryEvidence` binds one such occurrence through
its `MeshingScope`, records the same raw ID and path, and selects current target
boundary entities with explicit patch-side orientations. Its `control_id` is
`None` when no explicit region control was supplied.

Occurrence paths are part of `MeshPatch.patch_id` and
`RegionBoundaryEvidence.evidence_id`; publishing them intentionally changes
those fingerprints and the static result organization structure. Recomputed
result IDs and persisted organization records therefore use the occurrence-aware
representation.

`PiecewiseLinearDomain.region_occurrence_paths` is likewise aligned with its
raw `region_ids`: an empty path denotes an uninstanced region, while repeated
IDs require distinct explicit paths. The paths contribute to the domain source
revision and identity.


Geometry associations record source entities, target IDs, residuals, and
resolution/ambiguity evidence. Persistent IDs are not positional array indices.

## Controls and providers

`SurfaceMeshingSpec`, `SurfaceRemeshingSpec`, and `VolumeMeshingSpec` separate
physical requests from backend options. Cell-family policies, fill strategies,
size controls, regions, patches, layers, and periodic constraints are explicit.
A control's presence in the native contract does not imply every provider can
honor it. Provider preflight rejects unsupported combinations before work.

Family acceptance uses the reference-cell owner's declared family classification.
A native `simplex:3` block satisfies a `tetrahedron` request, and `tensor:3`
satisfies `hexahedron`; the block kind, reference topology ID, and source identity
are not relabeled. Equal dimension or vertex count alone never establishes a
family match.
Cell-quality and finite-volume face diagnostics use the same classification and
the canonical simplex incidence banks, including dimension-qualified meshes.
Scalar form coordinate elements also use the canonical exact affine-map validity
proof. Dimension-qualified simplex and tensor cells retain their reference
identities while positive, inverted, and collapsed maps receive the same
determinant checks as other affine representations.

When no `NativeSurfaceSchedule` is supplied, native surface meshing uses the
canonical `spacing_fraction=0.9` default. The fraction scales resolved physical
size controls; it is not a source-fidelity tolerance. Explicit caller schedules,
size controls, and deviation bounds remain unchanged.

### Size compliance

A hard `UniformSizeControl` of target size h is judged on the quantity its
producing kernel bounds. The route takes the p50 and/or p95 of a per-entity
statistic (`SizeCompliancePolicy.target_statistics`) and compares it with
`bound_factor * h`. The tolerance is `relative_tolerance` times the bound plus
`absolute_tolerance`, in length units. The declarations live in one table,
`SIZE_COMPLIANCE_DECLARATIONS` in `phydrax/meshing/_sizing.py`:

| Route | Statistic | Comparison | Bound | Guarantee |
| --- | --- | --- | --- | --- |
| native CAD solid boundary triangles | triangle circumradius | at most | h/sqrt(2) | chart kernel: metric circumradius <= sqrt(1/2) under I/h^2 |
| PLC volume boundary faces | edge length | at most | h | The native PLC volume kernel splits boundary edges above 4/sqrt(6) of the stored sqrt(6)/4 h |
| implicit volume carrier, implicit surface | edge length | two-sided | h | octree cell diagonal <= h(1+rel)+abs |
| restricted implicit volume facets | edge length | at most | h | facet longest edge <= min(h, reach diameter) |
| point-cloud reconstruction | edge length | two-sided | h | red refinement until the statistic is met |
| planar triangles | edge length | two-sided | h | free edges <= local size |
| curves | arc length | two-sided | h | ceil(length / h) equidistributed intervals |
| Gmsh | edge length | report only | h | Gmsh size fields are target edge lengths |
| structured and mapped surface quads | edge length | two-sided | h | none; the user's divisions are checked |
| dual quads, balanced/frame/mapped grid hexes | edge length | two-sided | h | scaffold edges <= h, grid spacing h, ceil(length / h) divisions |
| polyhedral cells | edge length | two-sided | h | cell diameter <= maximum_size or h(1+rel)+abs |
| conforming Voronoi cells | cube root of cell volume | two-sided | h | interior lattice of cell volume h^3, surface samples at spacing 0.75 h |
| periodic quotient edges (serial and owner-local) | edge length | two-sided | h | periodic metric I/h^2, exact at zero tolerance |
| periodic algebraic carrier | edge length | construction objective | h | the edge search targets the quantile |

The native CAD route reports `size:<control>:p50_circumradius` and
`size:<control>:p95_circumradius` with the requested bound h/sqrt(2).

For direct native CAD with P2 or P3 geometry, `NativeMeshingOptions` can also
request `sampled_minimum_scaled_jacobian` and
`sampled_minimum_determinant_ratio`. Both default to zero (disabled). The
native route evaluates these dimensionless targets on the degree-six
tetrahedral lattice and reports the number of cells missing each target.
Unmet mapped targets are compliance issues even with a soft affine shape
schedule. Interior shape correction leaves the authored CAD wall fixed and
does not relax the requested size cap. The sampled targets do not establish
exact map validity, embedding, or source fidelity; `candidate.prove()`
checks those separately on the actual emitted map.

### Native trimmed-chart surfaces

The native `parametric_surface` route accepts affine as well as rational and
spline p-curves when their chart intervals provide continuous enclosures. Each
source curve is discretized in its canonical parameter once and that chain is
shared by every selected trim use. Mapped interval boxes bound both physical
chord deviation and edge length; those bounds, rather than a finite witness
sample, drive trim refinement and remain in the construction evidence.
Native chart triangulations coordinate newly requested trim splits by source
curve and exact parent interval before publishing them. Competing uses accept
one event and remesh from the shared parameter; authored points are never
merged by chart-coordinate proximity. Independent intervals may advance in the
same round, and later quality requests remain eligible.
For rational spline surfaces, trim-lens Jacobian bounds use the prepared exact
knot-span derivative enclosures and their positive-denominator certificates.
When a facet reverses the source normal, refinement can split its longest exact
chart edge rather than its longest physical edge, so a full-turn polar chart
cannot hide a fold behind physically nearby endpoints. Physical acceptance
criteria and source-curve identities remain unchanged.

Curve-loop classification recognizes exact affine trim spans, including
affine-harmonic p-curves whose harmonic coefficients vanish and whose phase is
exactly zero. If a guaranteed source span intersects the query box, separation
cannot succeed; classification retains `UNRESOLVED` without repeated interval
subdivision. Symbolic endpoints use the interior of their certified parameter
brackets, not rounded endpoint shadows. This shortcut does not assert a boundary
hit or replace continuous bounds for curved or undecided spans.

At a certified shared-root junction, the chart partition uses one deterministic
representative on the proved native sheet. That representative is a point of
the constructed reference partition, not a claim that the source root equals
its binary64 realization. Endpoint and carrier enclosures contribute to the
continuous trim and physical lens bounds, including the local junction gap.
Exact polygon areas prove only the reference partition; source coverage also
requires the separately bound trim, sheet, and topology premises. Distinct or
unproved roots and incompatible native sheets are not joined by proximity.

Surface protected features select exact source face occurrences. Hard features
refine and certify each selected patch against its own deviation tolerance;
soft features report the achieved bound without imposing that refinement.
Scoped fidelity retains and validates the complete target-cell chart witness
before selecting proof rows, and requires a complete partition of each selected
patch. Exact rational spline corner evaluations avoid interval-rounding inflation;
zero deviation is certified only when the target correspondence and all other
continuous bounds actually establish it.

For quadrilateral targets the tensor-spline route retains the authored control
and weight bank and exactly elevates its Bernstein extraction to the requested
geometry order. Each cell is an exact affine restriction of a source knot-span
map; execution vertices are rounded from exact rational source images. Zero
deviation requires a verified whole-map restriction and complete source-chart
partition, not a bound on chords or sampled points. The admitted route is one
positively oriented tensor patch with a rectangular linear trim; unsupported
trim, region, normal-aim, and non-surface feature requests are refused.
When a tensor patch has no authored control-point IDs, its control authority is
explicitly identified by source revision, canonical patch occurrence, and the
two control-net indices; internal extraction row numbers do not assert authored
identities. Authored control IDs remain unchanged when supplied.
For rational mapped-cell injectivity, the embedding proof first establishes the
sign of every rational denominator on the complete reference cell with exact
Bernstein controls. It then clears the Jacobian by a proved-positive common
factor and verifies projected symmetric-Jacobian principal minors on the whole
cell. Embedded projections may combine ambient axes; their exact coefficients
and denominator controls are retained in the proof witness.
Hard scoped uniform-size bounds and target statistics are checked against
certified physical mapped-edge length enclosures with the declared compliance
tolerances. Hard surface minimum-angle targets use the mapped edge tangents at
each cell corner, not chords between rounded mesh vertices.

Sphere and cone pole trims use their authored collapsed-edge corner as one mesh
vertex. The provider places a regular chart ring from continuous surface-box
bounds, removes chart triangles that collapse onto the pole edge, and retains
the cap deviation bound while constructing positive fan triangles. Periodic
chart seams identify their equivalent endpoint vertices, so a singular chart
does not create zero-area output cells or duplicate seam nodes.

Chart triangulation shapes cells in parameters, and an anisotropic chart can
map a well-shaped chart triangle to a physical sliver (a sphere chart away from
its equator). Before each refinement round, an interior chart edge flips to the
other diagonal of its convex chart quad when that raises the smaller physical
minimum angle of the two cells. Trim edges, source-piece root-cell boundaries
and pole fans never flip. A hard physical angle target also marks violating
triangles for conforming refinement. For a direct CAD tetrahedral fill, the
surface target is derived from a supplied volume radius-edge bound $B$: every fixed
boundary triangle must have minimum angle at least $\arcsin(1/(2B))$, a
necessary condition for any incident tetrahedron to meet that bound. Source
fidelity and protected-feature checks remain independent of this quality gate.
An explicitly absent radius-edge target adds no such derived angle constraint.

A surface of revolution whose profile is an exact line perpendicular to the
axis, with its radial offset along that line (a cylinder or cone cap, a flat
annulus), is proved planar from its carrier alone. CAD tetrahedral filling
declares the exact plane of such a patch on the PLC, and the volume chart
witness charts its faces in that exact affine plane chart (chart ID
`<face>#plane`). In the plane chart the rim circles are the trims, and the
authored seam and pole are interior points. Region containment is proved there
against the rim circles mapped exactly. Trim points take the curve and corner
labels that the neighboring faces give the shared rim.

Limitation: the cap surface itself is still meshed in its authored (angle,
profile) chart with graded pole rings. A plane-chart triangulation cannot be
stored in those authored rows: three rim vertices are collinear in
(angle, profile), and triangles that span a large angle invert. Isotropic
plane-chart surface meshing therefore needs explicit per-row chart identity in
the surface chart records (`SurfaceSourceCharts`, `SurfaceChartWitness`), not an
implicit rule that every consumer would have to re-derive.


An empty `size_controls` tuple declares no physical size obligation. Routes
whose discretization is already defined by authored sites, blocks, stations,
or source cells do not require a fabricated sizing field. A route that needs
additional physical resolution must reject the missing input during preflight,
not invent a tolerance or silently ignore supplied controls. In particular,
periodic power cells use their authored sites and signed weights.



Transfinite surface blocks accept a `MeshQualityTarget` without changing their
authored edge counts or connectivity. Minimum corner angles are evaluated from
the realized coordinate map's incident edge tangents, not straight chords of a
curved cell. Compliance records both the requested and achieved angle in radians:
an unmet hard target prevents acceptance, while a soft target remains diagnostic.
These corner-quality measurements do not replace whole-cell validity, embedding,
or source-fidelity certification.
For higher-order or nonvertex coordinate elements, accepted audit quality retains
per-cell physical measures from certified exact-map integration, including
absolute integration error bounds, exactness status, and the bound geometry
identity. Corner shape and angle quality remain sampled diagnostics; a chordal
carrier area is not substituted for the curved physical measure.

For ambient-two-dimensional blocks, `NativeStructuredSource.domain` must retain
the independently authored `PiecewiseLinearDomain`. Canonical acceptance uses
the planar coverage route and the declared block-to-region assignment, rather
than treating the mesh as an embedded three-dimensional surface. Missing domain
coverage premises are refused during source inspection.
Planar block fidelity uses a `ParametricCurveBoundarySource` retaining the
authored exterior curves and parameter intervals. Publication carries exact
source/target chart coordinates and boundary curve associations; explicitly
glued internal faces are excluded from the physical boundary witness. Association
endpoint residuals are diagnostics, not substitutes for continuous fidelity.
Embedded two-dimensional blocks in three-space instead retain their authored
`SourceBoundaryQuery` and use surface certification. The planar curve witness
does not apply to these blocks: their source query describes the surface, not
only its one-dimensional boundary, and is not required to be a curve query.

### Sweep source identity and chart maps

For continuous piecewise-linear boundary fidelity on a native sweep, bind each
source-domain vertex to its profile vertex and station with
`NativeSweepSource.domain_vertex_map`. This integer table has one row per
`domain.vertices` row and stores `(profile vertex global ID, station index)`.
It is an explicit topological correspondence: coordinate equality does not
infer profile ancestry, and the map contributes to the source binding identity.
The PWL boundary query must be full-scope and bound to that same domain.

A graded `LayerSchedule` sweeps a whole slab natively without a core fill: the
stations are the cumulative layer thicknesses, so the first-cell height is the
first scheduled thickness exactly. A PWL facet spanning several swept faces is
covered by an exact affine boundary overlay, without changing the source facet.
For a triangular whole-slab extrusion, an `EXACT_SWEEP` layer control may bind
the complete original PWL wall, cap, and volume scopes; its physical schedule
must match the sweep schedule. Partial or mismatched scopes are refused.

For an ambient-3 periodic profile, straight extrusion rebuilds the target
quotient from the profile's representative and winding at every station.
The exact periodic generators must preserve the extrusion direction; otherwise
the sweep is refused. Periodic revolution and frame sweeps are not supported.
The rebuilt vertex quotient does not by itself certify higher-order periodic
face traces; those remain a separate geometry and embedding obligation.

The composed boundary witness keeps source-chart and target-reference
coordinates distinct. A standard triangular boundary face of a 3D swept cell
retains all three coordinates in the parent cell's 3D reference domain even
though its source chart is 2D. A polyhedral face-local chart instead uses 2D
target-face coordinates and explicit target vertex IDs. Chart dimensions are
declared independently; matching dimensions do not establish identity or
correspondence. Certification checks the witness against the retained source,
mesh, and geometry maps; matching sampled coordinates alone is not proof.


### Typing and structural contracts

Meshing conversion boundaries accept JAX/NumPy array-like values and convert once;
compiled kernels consume canonical JAX arrays. `MaskedSimplexMesh`,
`MeshMetricField`, and `MeshMetricSamples` opt into `phydrax.typing` structural
contracts. Their nominal dimensions enforce aligned vertex/cell slots, coordinate
components, simplex widths, and square metric tensors after transformations such as
`equinox.tree_at`, without adding device operations. Scientific admissibility remains
with the owning constructors and evidence: simplex orientation/capacity, metric SPD
properties, hard size/anisotropy bounds, gradation, and provider compliance are not
inferred from shapes.

`RegionControl` assigns a named material-neutral region to an explicit solid
scope. `PatchControl` assigns a named exterior or two-region interface to an
explicit face or edge scope. Create scopes with
`MeshingScope.from_geometry(model, model.face_ids[face])` or
`MeshingScope.whole(model, dimension)`. B-Rep scopes use
revision-bound numeric projections of canonical source entity keys and occurrence
paths. Gmsh binds source definitions through native CAD exporter provenance,
source-directed entity imports, and its exact OCC input/output correspondence;
it verifies geometry and topology incidence after exporter identity is bound. It
never casts scope values to rows or infers identity from display labels,
unassociated provider tags, or shape coincidence. Gmsh source evidence requires
one physical occurrence per definition; repeated definitions are rejected rather
than merged. Scoped plans also refuse nonidentity assembly placements, which this
source-directed import path cannot preserve.
This keeps every patch adjacency tied to one exact B-Rep revision.
An exact `CADSelectionSet` can also be passed to
`MeshingScope.from_geometry(target_model, selection)`. For an operation's
descendants, first use its `AssociationGraph.resolve_target_selection` and pass
the resulting target-revision selection with that operation's target B-Rep model.
For a partition operand, first transport from its model revision through
`partition.operand_association_graph(operand_id)` into the partition's composite
source revision, then through `partition.association_graph`. The same two steps
apply at each subsequent partition, so the exact output selection—not a newly
inferred geometric match—is the input to the next operation. Missing operand
history is a refusal, not a request to infer a correspondence.
The scope authenticates every selector against the model's occurrence inventory;
it does not infer descendants or use geometric proximity. Selections must be
nonempty and contain one supported entity kind. Graph transport defaults to
same-kind descendants; use its `target_kind` argument for explicitly requested
generated entities of another kind. Deleted or unresolved correspondence and
partial merges cannot be transported as a selection.
An orientation rebase must be certified by the correspondence; an
ancestry-only edge with unresolved orientation cannot transport a selection.
For a shared face, a CAD-selection scope retains each incident solid occurrence
and its orientation even though its numeric facet slot denotes the shared facet.
Unqualified facet selection and sided selection are distinct; an ambiguous
coincident-copy pairing is refused instead of being inferred from ordering.
Cold partition restoration replays the retained operand plan and verifies the
result geometry, correspondence graphs, regions, and patches against that
operation. A standalone graph is not proof of its own provenance. Organized
partition names whose organization inputs were not retained are refused during
reconstruction rather than authenticated by a fingerprint alone.
A geometry scope can then be supplied to `RegionControl` or `PatchControl`;
actual mesh boundary entities and boundary conditions still require the mesher's
source association and resulting mesh organization, not the CAD IDs themselves.
For FE, `resolve_mesh_scope(result.mesh, patch.scope)` yields an entity selection
for a Dirichlet constraint. Unstructured FV instead accepts named boundary
patches as mesh-face vertex incidences; construct those from the resolved mesh
selection, assign every other exterior face to a patch, and let the FV plan
validate and bind its own face ordering before applying boundary conditions.
If split descendants have different adjacent regions, declare separate patch
controls with their actual adjacencies; their resulting mesh scopes can be
unioned before applying a shared condition. FE constraints must still anchor
every connected component, including components separated by the operation.
Native CAD volume controls resolve source IDs through the domain's exact
entity key and occurrence path, not the order of its sorted numeric scope bank.
Region control names are semantic labels; patch adjacency uses those declared
names rather than requiring internal CAD domain region names.
For a volume request scoped by its boundary faces, region controls still select
three-dimensional solids from their own entity set. Face IDs and solid IDs are
not compared as though they belonged to one set. Controls must retain the same
source identity and revision, and patches must name declared adjacent regions.

Uniform, curvature, and proximity controls compile into a resolved size field.
Proximity gaps are exact BVH nearest distances between samples of the source and
target scopes; opposite-normal controls require sample normals. Hard growth
limits enforce the edge-length-aware bound `h_i <= h_j + (rate - 1) |x_i - x_j|`
exactly. `size_field_metric` compiles a resolved field into isotropic metric
constraints bound to the same entity IDs.

`MeshMetricField` represents an SPD anisotropic metric whose eigenvalues are
inverse squared target lengths. Construction certifies every row against the
declared hard bounds, `1 / maximum_size**2 <= lambda <= 1 / minimum_size**2` and
`sqrt(lambda_max / lambda_min) <= maximum_anisotropy`, on the
`phydrax.linalg.verify_dense_properties` spectrum; only eigenvalue roundoff
(dtype epsilon times the row spectrum, hence condition-scaled at `lambda_min`) is
admitted, and a violating tensor raises `ValueError` instead of being repaired.
A field carries no gradation bound: requested gradation belongs to a
`MetricGradationPolicy` (certified by `MetricGradationEvidence`) or to provider
options such as `MmgOptions.gradation` and `OmegaHOptions.gradation_rate`.
`normalize_mesh_metric` applies an explicit `MetricNormalizationPolicy`: size and
anisotropy bounds, a target complexity `sum_i V_i sqrt(det M_i)` over vertex
volumes solved by the native bracketed root, and optional gradation. Untrusted
tensors enter as `MeshMetricSamples`, are symmetrized or projected only when the
policy requests it, and `MetricNormalizationEvidence` counts every repair and
clamp. `grade_mesh_metric` bounds growth with the physical law
`h_q <= h_p + (beta - 1) |pq|` or the metric-space law
`h_q <= h_p beta**l_p(pq)`: scalar gradation is an exact minimum-first
relaxation and anisotropic gradation uses Alauzet grow-and-intersect sweeps.
`MetricGradationStatus` distinguishes `CONVERGED`, `BOUNDS_CONFLICT`, and
`SWEEP_LIMIT`; convergence requires the independently measured
`maximum_violation` to meet `relative_tolerance`. `grade_mesh_metric` and
`normalize_mesh_metric` raise `MetricGradationError` carrying that evidence
instead of returning an executable field when hard bounds or the sweep budget
prevent the requested gradation.
`combine_mesh_metrics` intersects metrics by canonical simultaneous reduction
(order independent) and returns a `MetricCombinationResult`: the combined field
exists exactly when `successful`, while `MetricCombinationEvidence` reports an
empty intersection of the declared size intervals or every tensor row that
conflicts with the most restrictive declared bounds, so a contradictory metric
can never reach an adaptation route. Adaptation requests,
`BackgroundMetricControl`, and the Mmg and Omega_h plans accept only a certified
`MeshMetricField`. `interpolate_mesh_metric` is log-Euclidean,
`metric_edge_lengths` returns Riemannian edge lengths, and `lp_metric_from_hessian`
builds the Loseille-Alauzet `L^p` metric from a recovered Hessian
(`phydrax.discretization.fem.recover_hessian`). These operations prepare
requests; they do not certify that an external generator met them.

`LayerSchedule` declares physical layer thicknesses, ordered from the wall
outward. `BoundaryLayerControl` binds a schedule to a wall scope and one explicit
`BoundaryLayerRoute`:

- `EXACT_SWEEP` meshes a pre-partitioned straight slab cap to cap (wall, cap,
  and volume scopes);
- `CAD_EXTRUSION` is realized before meshing by
  `prepare_boundary_layer_extrusion`, which extrudes planar walls along their
  inward normals, splits the source by the exact prisms, publishes the
  partition, and returns the `EXACT_SWEEP` control that meshes it; it rejects
  prisms that leave their solid, overlapping slabs, and slab sides that would
  meet the core;
- `ADVANCING` grows native layers (`prepare_boundary_layers`) from an oriented
  triangle/quadrilateral wall mesh, or from closed BRep walls inside
  `GmshProvider`;
- `PROVIDER` lowers the schedule to Gmsh: a `BoundaryLayer` field on planar wall
  curves (geometric schedules), or boundary-layer extrusion of closed 3D walls.

Native advancing layers classify wall edges by dihedral angle, split columns at
convex ridges into fan columns and corner patches (`BoundaryLayerCornerPolicy.FAN`),
and point every column along the visibility-optimal direction, the unit `d`
maximizing `min_i n_i·d` over its face normals: the normalized minimum-norm point
of their convex hull, found exactly by enumerating hull faces of at most three
normals and certified by a closed weak-duality gap. Columns whose normals enclose
the origin have no visible direction and are rejected with their wall vertices.
Concave corners are accepted only while the height stretch stays within
`maximum_corner_stretch`; otherwise they are rejected with the offending wall
vertices. Heights are limited by the
smooth concave radius and by BVH-nearest medial-crossing probes; every layer is
certified by Bernstein validity and exact-predicate intersection against earlier
layers, the wall, adjacent surfaces, and obstacles. Collisions resolve only by
`BoundaryLayerCollisionPolicy`: `FAIL`, `TERMINATE_LOCALLY` (pyramid/tetrahedron
terminations, never below the first layer), `REDUCE_THICKNESS` (never below
`minimum_thickness_fraction`), or `MERGE` (mutually paired, face-to-face opposing
fronts share their midsurface). Failures carry the wall vertices and locations.
An authored periodic wall may be intrinsically two-dimensional in a
three-dimensional identification frame. Its lifted vertex representatives and
windings define quotient edge and column ancestry; advancing layers carry that
identity to both the volume layer mesh and its cap. Periodic seam directions and
growth limits are synchronized in the declared isometry frame, and published
coordinates must satisfy the same exact identification checks as the wall.

`BoundaryLayerMesh` holds the certified layer cells, the exact cap (quadrilateral
cap faces are closed by transition pyramids), and `BoundaryLayerEvidence` with
thicknesses measured as exact distances to the wall. Per-layer statistics cover
the surviving columns that carry each layer; `layer_active[k]` is `True` iff at
least one column carries requested layer `k`. A layer carried by no column (for
example after `TERMINATE_LOCALLY` stops every column early) has
`layer_active[k] == False`, NaN achieved, minimum, and maximum thickness, NaN
maximum level deviation, and NaN for every growth rate touching it
(`achieved_growth_rates[k]` is the ratio of achieved thicknesses `k + 1` and
`k`). Read layer support from `layer_active`, not from NaNs;
`terminated_vertex_count`, `reduced_vertex_count`, and `merged_vertex_count`
state why columns stopped short of or shrank the schedule.
`maximum_level_deviations[k]` is the largest `|d - s h|` over the columns
carrying layer `k`, with `d` the distance of the column's level `k + 1` vertex to
the wall triangles, `h` that level's scheduled height and `s` the column scale.

Closed, fully grown triangle walls without split ridges, obstacles or
periodicity, under `FAIL` or `REDUCE_THICKNESS`, grow on the native prism layers
(`phx_mc_prism_layers`): one straight column per wall vertex, every prism
certified by the exact signs of its nine Bernstein Jacobian controls and the top
level by exact triangle contacts. Their level heights are measured from the
smooth surface the wall samples, not from the triangles, and ridge columns reach
the scheduled height from every smooth sector. A CAD wall (a source-face layer
control on a BRep volume) passes its per-corner source frames, the source
patch's inward normal and shape operator at each corner's chart point, as
`source_frames`: its levels are measured from the source surface itself (within
1e-5 of each level on a sphere and on a coarsely meshed cylinder, rims
included). A corner at a singular chart point (a cap center, a pole) carries no
frame, and its sectors, like every sector of a bare triangle wall, take normal
and curvature from a weighted quadratic fit through the wall vertices. The
result retains the frames as `source_frames`, fingerprinted and archived, and a
cold restore reruns the kernel on them to reprove the columns.
`maximum_level_deviations` reports the levels' departure from the triangles.
Every other wall takes the advancing-front route, whose probed column stretch
measures levels from the triangles.

The result retains the original obstacle surface (or its absence) and the actual
final column scales, layer counts, stretches, merge targets, and level coordinates,
including coordinates not present in the compacted cell mesh. These are source
state, not a substitute for rechecking the retained geometry and controls. Collision
prediction and resolution iteration counts describe historical work, not a proof
that the final cells are valid or collision-free.
Layer-core source archives retain these actual layer arrays, wall and obstacle
owners, controls, and policy. Cold restoration reconstructs their owners and
independently rechecks the retained geometry, controls, and contacts; it does
not rerun growth or collision-resolution decisions.

Warped layer faces are checked as bilinear images, not as triangulated corner
surrogates. If exact plane separation is inconclusive, a nondegenerate
tetrahedral control hull provides a conservative enclosure. Its exact
intersection with each wall triangle must lie entirely in the declared shared
stratum. An inconclusive enclosure is still refused; neither wall penetration
nor a nearby undeclared contact is accepted through a numerical tolerance.

`GmshProvider.fill_boundary_layer_core` tetrahedralizes between a closed cap and
the remaining boundary while keeping both fixed: fixed nodes are verified
bitwise and core faces must match the fixed triangles exactly; the merged mesh
carries `boundary-layer` and `core` zones and `wall`, `layer-core-interface`, and
`outer` patches. `PlanarBandControl` instead declares explicit side schedules over
a planar partition patch; `prepare_planar_bands` returns the per-layer partition
evidence.

`NativeLayerCoreSource` can explicitly request `noncap_refinement="conforming"`
while keeping `cap_refinement="fixed"`. This permits conforming subdivision of
the noncap core boundary, not movement of original vertices or changes to the
authored geometry, layer controls, material sides, or quality targets. The
original layer control and policy must be retained on the source. The accepted
result retains source ancestry and independently checks the realized boundary
and the layer/core interface. Its organization keeps the authored
`facet:<source face>` patches. A subdivided core boundary face joins a patch only
when its execution facet's source polygons all lie on that one facet, and a layer
side strip joins the facet above its rim edge, as in the fixed organization.
Fixed remains the default; cap refinement is a separate opt-in.
For this conforming noncap policy, native quality repair may collapse only
eligible generated boundary vertices; the original execution vertex bank and
protected facets remain constraints. Repair status, unmet criteria, and its
predecessor native identity remain distinct from the final quality evidence.


For a charted planar CAD or native surface source, the source-face layer/core
builder can construct the remaining core boundary by an exact arrangement of
the original face trims and the realized layer boundary. The fixed cap and
true source curves remain constraints; earlier surface-mesh diagonals do not
become CAD edges. A derived core face may cross several earlier surface cells
and is bound to the original face by an independently checked exact overlap,
not by a fabricated single-cell ancestor. This changes derived core/source
association identities, while the authored CAD geometry, occurrence paths,
material sides and fixed cap remain unchanged. This construction requires
independently proved planar source and layer images, and boundary vertices
that retain actual layer or source-wall ancestry and are exactly representable
by the native carrier. Unsupported nonbinary or unowned arrangement vertices
are refused, not treated as exact rounded shadows.


For mapped layer/core meshes, the native volume schedule is evaluated on the
physical affine corner tetrahedra. Reference-space refinement and improvement
findings remain historical evidence, not physical quality results. Curved
whole-cell validity is certified separately; the affine quality measurement
does not claim a whole-map radius-edge or dihedral bound.
When a mapped physical improvement proposes a topology change, its retained
reference size targets are derived from the actual native snapshot. Each
changed material cavity must preserve the native reference size bound, and the
validated targets are retained on the rebound mesh. Missing or ambiguous
target correspondence is refused rather than treated as unconstrained.

`NativeLayerCoreSource` can instead declare a `core_power_source` and request
`VolumeFillStrategy.POLYHEDRAL` with the polyhedron family. The native layer/core
route keeps the accepted layer cells and cap fixed, fills only the remaining
core with authored restricted-power sites, and composes the result as a mixed
standard/polyhedral `CellMesh`; each cap facet must have one layer and one core
incident cell. Missing authored core sites refuse rather than synthesizing a
power source. This route currently refuses mapped or high-order polyhedral cores
that cannot retain their exact geometry through the mixed assembly.
Restricted-power generation joins every site's carrier pieces across
unconstrained carrier faces and splits a site into per-tetrahedron pieces only
when an authored segment or protected vertex lies off every facet polygon.
Periodic PLC power quotients require the transformed source facets to have the
exact transformed output face subdivision, not only matching vertices. Two
polyhedra whose common interface is several coplanar faces declare contact only
on their exact convex face union.
`CAD_EXTRUSION` also admits a whole-solid sweep: if the authored slabs consume
the controlled solid, the partition has no core solid, and the swept cap is a
one-sided exterior patch. Source-solid volume must equal the sum of its slab
volumes; an empty core is not inferred from an absent region alone. Mesh this
case with a layer-only region control and no core fill.

`NativeMeshingProvider` grows one `ADVANCING` `BoundaryLayerControl` straight
from a BRep model (`cad_tetrahedral` route). The wall scope names source faces and
the volume scope names the whole solid. The accepted boundary's exact
per-cell charts resolve those faces to wall cells. Layers grow inward from them.
The fixed core boundary is the cap plus every unselected surface cell; each rim
vertex of an unselected cell moves to the top of its column, so the core
conforms to the cap. The core is filled with tetrahedra. The target must allow
mixed `prism`/`tetrahedron` cells (transition pyramids optional) and use the
`SIMPLEX` fill. Rim columns slide along the adjacent surfaces. A schedule
whose fronts meet those surfaces before the collision policy can resolve them is
refused with the colliding wall vertices and their locations, so choose
thicknesses that are small relative to the surface size. That refusal is a
per-column quality predictor: each interior column ray stays below
`proximity_fraction` of the sampled height at which it becomes nearer another
boundary triangle than its own wall fan, so it depends on where the surface
mesh places wall vertices near the rim. Soundness does not rest on it: every
layer is accepted only after Bernstein validity and exact-predicate intersection
of its cell faces against earlier layers, the wall, and obstacles (rim side
sheets touching their adjacent plane are contact, not penetration), and the
result then carries the global embedding and domain coverage certificates.
Source fidelity covers every exterior facet: the grown cells keep their charts,
and fixed cells and layer side strips take the closest-point charts of their
source face. A column shared by two faces lies exactly on their common trim.
The `wall` patch is only
the exterior layer faces that lie on the wall. A side strip rising from rim edge
`(a, b)` joins the `facet:` patch of the fixed core polygon holding the tops of
the columns of `a` and `b`. Strips without such a unique polygon form the
`layer-side` patch. Refinement that cannot reach its targets because of the fixed
boundary is reported as evidence; improvement that leaves unmet quality criteria
fails compliance.

An adaptive implicit layer wall comes from the implicit volume carrier path:
`implicit_layer_wall(query, radius_edge_bound=..., edge_length=..., inward=True)`
(`phydrax.meshing.providers._native_layer`) returns the discovery scaffold
triangles when each is within the radius-edge bound of the core fill schedule
(a layer column and its cap triangle inherit the wall triangle's shape), else
the native zero-set remesh toward `edge_length`, constructed by floating point
and then certified: every triangle within the scaffold distance bound,
transversal to the field gradient and embedded, refused triangles repaired
locally. Layer thickness is never adjusted to accommodate sliver
triangles. The zero set is oriented out of its solid, so the default `inward`
wall is reversed and layers grow into the solid. Each remeshed wall cell names
its nearest scaffold triangle as chart seed; repeated seeds are legitimate and
the boundary degree comes from the covering proof, as for the volume carrier.
A field without a native interval lowering of itself and its gradient is a
typed `UNSUPPORTED_CAPABILITY` refusal when the scaffold needs the remesh.
High-order implicit layer curving lifts only non-vertex boundary nodes to
their root charts; layer/core mesh vertices stay fixed, and the final chart
proofs bound every face point, corners included.

`prepare_periodic_layer_core_source(source, core_vertex_representatives,
core_vertex_shifts, core_seam_polygon_pairs)` binds source-authored PLC orbits
and seam facets to the accepted layer mesh's periodic topology identity. The
precursor must retain source-bound `SurfaceSourceCharts` and their fidelity
query. Its result carries that same periodic topology identity; generated
vertices are never paired by coordinate proximity.

Gmsh is optional (`pip install 'phydrax[meshing-gmsh]'`). Use
`GmshProvider` with a `BRepModel` or solid `BRepSource`; a reopenable source path
is not required. On cache miss Gmsh exports the current model to native BRep text,
re-decodes it in the declared coordinate contract, and requires an exact
`source_revision` match before any provider import input is created. Unsupported
native exports refuse this optional route without changing the in-memory CAD
operation. Cache keys bind source owner, revision, and coordinates. `GmshOptions`
does not own coordinates. Sessions are host-side resources and must not enter JAX
state. Use a context manager for an explicit `GmshSession`; its cleanup does not
suppress the original exception. Open CAD faces use `BRepModel`; `BRepSource`
retains its closed-solid invariant. Required mixed families must actually occur in
the generated result; permitting mixed recombination does not guarantee that
triangles will remain.

### Exact semantic B-Rep and planar routes

`BRepImportReport.source_digest` identifies the original persisted CAD bytes;
`source_revision` binds the current native geometry, coordinate contract, and
physical source accuracy. Gmsh does not treat that artifact digest as authority: it
validates a native BRep-text round-trip against the supplied model's exact revision.
Replacing the original file therefore cannot silently replace the immutable model
bound to a meshing plan. `BRepPartitionPlan` and `PlanarPartitionPlan` are geometry-owned
Boolean operations: they publish persisted B-Rep output, exact
`CADRevision`/`AssociationGraph` evidence, and named solid/face regions with
face/edge patches.
Gmsh uses native exporter declarations and its explicit OCC fragment map to bind
provider tags. It accepts only one-to-one source-definition maps; a fragment that
splits a solid or collapses distinct definitions is refused, never used to infer
material meaning from labels or proximity.

`RegionControl` and `PatchControl` are dimension-generic. A volume request binds
regions to solid scopes and patches to face scopes; an ambient-two surface request
binds regions to planar B-Rep faces and patches to exact B-Rep edges through one
`PlanarEmbedding`. The resulting planar `CellMeshingResult` has ordinary
top-cell zones and main-mesh edge patches, no synthetic `SurfaceModel` boundary.

For finite-area planar requests with enough estimated interior work relative
to the authored input, the constrained Delaunay kernel can seed the interior
with a bounded triangular lattice. It admits sites against
the coarse constrained domain, away from source edges, before refining with
the same size and angle criteria. Seeds are generated mesh vertices, not
authored inputs, and do not acquire source-edge ancestry. This can change
the output connectivity and mesh identity without changing the source.

`LayerSchedule` is explicit physical thickness data. `EXACT_SWEEP` boundary layers
admit only complete, straight prism sweeps that join unswept tetrahedra through
triangular caps. `PlanarBandControl` creates exact straight CAD strip partitions;
it rejects corners, junctions, collisions, insufficient clearance, and any
topology change. Pure-Q4 band requests require an entirely rectangular
transfinite closure; otherwise request an allowed triangular remainder.

Size bounds and growth become hard only when explicitly supplied. `target_size`
is a preference, not an unstated exact bound. Provider compliance records
per-control observed edges, hard-bound tolerances, and growth evidence.

Native initial meshing uses one source-bound plan/execute API:

```python
from phydrax.meshing import NativeMeshingProvider

plan = NativeMeshingProvider().plan(
    source,
    specification,
    coordinate_contract=coordinates,
)
candidate = plan.execute()
```

`NativeMeshingOptions.route` may select a route explicitly. When omitted,
planning deterministically resolves a route from source capabilities and the
request; unsupported combinations fail rather than falling back to another
algorithm. The result is published only after canonical mathematical
acceptance. Sources that own a coordinate contract bind it directly; otherwise
the caller must supply the actual units and reference frame.

Construction and certification are separate steps. `plan.execute()` (or
`plan.execute(prove=False)`) returns a `CellMeshingCandidate` with a `mesh`,
`geometry`, and `coordinate_contract`, but no acceptance proof.
Where deferred proof is supported, `candidate.prove()` certifies exactly that
mesh without reconstruction or repair. On the PLC tetrahedral route this
returns the same certified result as `plan.execute(prove=True)`.
The `plc_octree_hex_dominant` route omits required proof data from unproved
candidates, so `candidate.prove()` refuses them. For certified octree meshes
or owner-local execution, pass `prove=True` up front.

Acceptance of the PLC tetrahedral route decides embedding and region coverage
by exact native theorems over affine tetrahedra (`tetrahedral_degree`): every
cell is positively oriented, every face lies in at most two oppositely oriented
cells, the boundary triangles are edge-manifold and meet only in shared vertices
and edges, and every boundary shell has winding number zero in front of it, so
the covering degree is zero or one; the boundary and region interfaces must be
exactly the declared oriented source triangles with the cells' regions on their
sides. Local validity uses the native exact determinant enclosure. The
acceptance audit takes what the embedding theorem implies from its certificate
instead of re-deriving it: no duplicate, collapsed, nonmanifold or
inconsistently oriented cells and facets, no open boundary or boundary
self-intersection, connected vertex stars wherever each boundary vertex has one
fan of boundary triangles, and no failure of zero measure and mean-ratio
thresholds or of an aspect threshold of at least 2^294. Welded vertices, a
pinched boundary vertex or other thresholds are evaluated as on every route; the
audit report records the selection (`tetrahedral_degree`). A mesh these
theorems do not decide (a boundary that subdivides the source triangles,
coordinates outside the exact predicate domain) takes the rational proofs. The
certificates record which proof ran, and restore reproves the same one.

The native `cad_tetrahedral` route admits affine multi-solid meshes when the
exact B-Rep proves separated material interiors, strictly convex planar trims,
and a manifold union exterior. A shared interface is one source face with
opposite outward uses in its adjacent regions. Certification checks the
exterior and each region boundary independently, and proves that the labeled
tetrahedra tile exactly the declared sides. Source associations retain both
interface sides and each cell's solid occurrence. Eager and deferred proof use
the same constructed mesh and labels. Sources or requests outside this scope
take their existing CAD route before construction; a failed native candidate
is not remeshed by a different route.

On the direct native CAD route, `NativeMeshingOptions` accepts
`cad_maximum_dihedral_degrees` in `[90, 180]` (180 disables the target).
The existing volume schedule controls the minimum angle and whether shape
targets are hard or soft. Compliance reports the number of affine cells
exceeding the cap; an acute CAD rim does not exempt an upper-angle violation.
The cap is not a bound on the curved Jacobian or a geometry certificate.

The proof binds the actual coordinate map, not just the mesh vertices. For
an affine restriction produced by adaptation, proof checks exact agreement
of incident cells at each vertex, certifies embedding on the actual map, and
includes the maximum vertex-rounding displacement in the deviation bound.
Replay re-proves the original labeled CAD mesh and the current map.

For a single-material CAD solid, the same native wall certificate can also
discharge hard protection of the entire unqualified source face set when
the feature's deviation is no tighter than the global one. The requested
protection remains attached to the candidate; its achieved deviation is
reported only after proof, using the certified two-sided wall bound. Sided,
partial, tighter, and soft feature requests retain their scoped route.
Newly admitted requests can produce different meshes and result identities.

For a single-material native CAD solid with `geometry_order=2` or
`geometry_order=3`, eager or deferred proof certifies the actual nonperiodic
nodal tetrahedral map. Cubic geometry uses two shared edge nodes and one
shared face node per incident entity, with equispaced reference coordinates.
The affine reference complex establishes material coverage; the mapped
boundary proof uses the actual traces, including polar slivers, for both
directed distance bounds. A closed cubic shell can use an exact radial
degree-one proof of embedding when its charts meet the radial tests.
Unsupported maps or unresolved bounds are refused. Archive restore
re-proves the same map and source.
Canonical quadratic maps with an exact nodal source bank retain that bank.
The native trace proof requires exact affine corners and reserves an outward
bound for the difference between the exact map and the binary64 trace used
by the native verifier. Global embedding is proved on the exact map.
If ordinary chart pairing cannot prove a quadratic trace, the verifier can
change the correspondence at shared interior chart midpoints. It proves
positive child triangles, unchanged oriented trim boundaries, and outward
two-sided bounds on the same physical map. This changes neither the
constructed mesh nor the requested tolerance.

The native quadratic validity screen packs nonzero derivative weights once
per cell bank, preserving each coordinate's summation order. Uncertain
screens still take the exact polynomial path; requested outward bounds
always take that path.

On spherical charts, curving proposes surface-owned nodes by normalizing
the weighted corner directions in the unit chart before applying the physical
frame. This also works with stretched frames. Curve-owned edges still use
their authored curve parameters. The proof checks the resulting map, not
the placement rule.

`PHX_MESHCORE_THREADS` controls native CAD face preparation. Faces share
the already discretized curves, run in bounded batches, and are assembled
in source order, so the worker count does not change the mesh or findings.
Curve discretization and the fixed-boundary volume fill remain sequential.

When surface refinement stalls on an identified source chord, the native CAD
route can subdivide the shared curve samples and rebuild the faces with the
same size, angle, and deviation limits. It tries the affected intervals first,
then at most one retry on their source curves. Every incident chart uses the
same added samples. The minimum spacing and sag checks still apply. A
successful first pass is not rebuilt; on refusal, initial and final face
findings are reported separately.

For small solids, retries reuse chart meshes whose incident curve sample
banks are bitwise unchanged, subject to a bounded temporary cache. Assembly
still uses the final shared bank and assigns global indices in source order.
Native work counters describe the emitted curve and face banks. Discarded
curve proposals contribute to the solid's curve-phase time, not to the
emitted bank's evaluation counts.

The native CAD solid (`cad_tetrahedral`, `prove=False`) keeps the requested size
h. `ProximitySizeControl`
on source faces is its thickness sizing: at a point of a scoped face the size is
the gap to the other scope over `elements_per_gap`, clamped to the control's
bounds. The gap is a lower bound taken from a first surface pass at h (proxy
distance less each proxy triangle's circumcircle sag on the osculating sphere of
its largest corner curvature, at most the deviation). Scopes that touch need
`minimum_size`. The compliance rows state the control's request, the smallest
gap estimate (`gap_estimate`) and the largest ratio of a scoped triangle's
circumradius to size/√2. The sag bound uses corner curvatures only, so the gap
is not certified on curved scopes. The rows are therefore report-only and raise
no issue, even for a HARD control. Without such a control, an UNRESOLVED solid reports
`input_thin_region_below_volume_targets` for a face pair whose unmet cells lie
where the faces are closer than h/(√2·k), k = min(√(4B²−1), 2/tan θ) for
radius-edge bound B and dihedral target θ (h/√30 at 2 and 15.5°): the best
layer cell on a boundary triangle of circumradius h/√2 misses a target there.

PLC-backed sources scope dimension-1 entities by stable source identity: explicit
segments and original polygon-loop edges, including shared seams between polygons
of one facet. Edges introduced only by recovery triangulation are not source curves;
they retain their incident source-facet and region-side ancestry and are associated
to the facet rather than assigned a new curve identity.
Coplanar grouped facets, including internal material interfaces, need not be
faces of the initial tetrahedralization. Recovery retains their authored
subfaces until an alternative planar mesh covers the group exactly, then
preserves its facet identity and region sides on the recovered faces.

Native PLC boundary recovery splits a missing segment or subface only at exactly
witnessed source points (`S = A + t(B - A)` or `A + l1(B - A) + l2(C - A)` with
dyadic parameters); every predicate evaluates `S` itself, so split points stay
exactly collinear/coplanar with their sources even when `S` is not a binary64
point. After recovery such points are suppressed again: under `FIXED` every
boundary split point, under `CONFORMING` every split point that is not a binary64
point. Suppression retriangulates the subfaces through the point within their own
planes and refills each wedge of its star by contraction onto a neighbor, else by
the first of: the exact constrained Delaunay gift-wrapped fill, cones from one
cavity vertex, the constrained Delaunay fill with interior volume points, cones
from one binary64 interior point, and finally an exact exhaustive Steiner-free
search. Deciding whether a Steiner-free fill exists is NP-complete, so the
polynomial fills come first and the search, whose use is reported in
`PlcRecovery3D.suppression_search`, runs only when they all fail. Every fill is
accepted only after exact positivity and cavity-boundary checks. Published boundary vertices
therefore lie exactly on their sources. A point that cannot be removed is a typed
refusal naming its source entity: `STEINER_SUPPRESSION` under `CONFORMING`,
`FIXED_SEGMENT`/`FIXED_FACET` under `FIXED`. A requested curve feature on an
internal diagonal of a coplanar facet group is recovered like any other segment.

An analytic implicit profile with established reach is meshed by restricted
Delaunay refinement (`implicit_restricted_delaunay`) by default, surface first.
Seeds are the roots on the sign-change edges of an interval-pruned box tree, so
every component of the zero set is seeded. Restricted facets are refined at
their surface Delaunay ball centers until their edges meet the bound the
certified facet deviation d^2 / (6 (R - d)) gives for the fidelity tolerance,
their angles 30° and their ball centers the tolerance. Interior cells of the
same Delaunay triangulation are refined to the radius-edge bound, and slivers
are removed by flips and relocation to at least 15° minimum dihedral angle. No
point is inserted closer to a vertex than a separation bound, so the
refinement terminates by a packing argument; a refinement the bound refuses is
an `UNRESOLVED` construction failure, never a silently coarser mesh.
Construction uses floating point with exact predicates. The candidate retains
the profile topology, feasibility checks, and facet-deviation checks that
steer refinement (failing facets re-seed it). Local map validity, global
embedding, two-directed source fidelity, and tubular-projection coverage are
checked by `candidate.prove()` or `plan.execute(prove=True)`.
Adaptive implicit volume discovery is distinct and must be selected explicitly as
`implicit_adaptive_tetrahedral`; it is not a fallback for restricted Delaunay
failure. A direct `BRepModel` volume request
builds and accepts its parametric boundary mesh internally before CAD
tetrahedral filling. It requires a whole-source face scope and an explicit
`maximum_deviation`; no tolerance is inferred from source tessellation or
import accuracy. Initial topology decisions are nondifferentiable.

The adaptive implicit carrier is the cell-band extraction of the discovery
scaffold, whose triangles can be slivers. Because a tetrahedron on a `FIXED`
face has a radius-edge ratio at least the face's, a carrier with any face above
`NativeVolumeSchedule.radius_edge_bound` is first remeshed natively toward the
requested uniform target size (else its mean edge length) and a 30° minimum
angle. Construction is floating point (splits, collapses, flips and
relocations, vertices projected onto the zero set by Newton steps on point
jets, sizes lowered where the zero set curves) and proves nothing; the result
is then certified with the zero-set band predicate using the smallest
explicitly declared whole-surface `maximum_deviation` and hard
protected-feature deviation, further limited by the analytic profile's
established tube when a profile is present. Soft protected features do not
tighten this admission bound. Foreign or partial implicit feature scopes are
refused. If remeshing is required, an absent positive declared bound or a zero
exact bound is refused rather than replaced with an invented tolerance.

Native interval enclosures certify each face's distance to the zero set within
that selected bound and its normal transversal to the field gradient with the
carrier's orientation, and exact contact classification certifies the surface
embedded. Triangles touching an input crease (adjacent input triangles turning
more than 45°) are kept bitwise from the scaffold. A scaffold face whose proof
fails (next to a crease transversality is not decidable) retains the
independently established original scaffold distance bound; that bound is not
substituted for the requested admission tolerance. Any other refused triangle
is repaired locally by splitting its longest edge at a projected midpoint and
certified again, for at most four rounds; a triangle still refused is a typed
refusal. The native result reports the maximum distance over proved and kept
faces, and the volume fidelity bound adds the fill's boundary-witness
deviation outward before checking the original request and hard features.
The remeshed carrier identity
binds both distance bounds, and achieved evidence includes
`carrier_remesh_admission_tolerance`, the certification refusals, the kept
scaffold triangles and the repair splits.

Each face's chart witness names the nearest scaffold triangle, and coverage
proves degree one without a one-to-one scaffold correspondence: the certified
charts make the lift a covering, and one lifted point per boundary component
has exactly one preimage, so folded or duplicated sheets are refused. These
independent charts, normal and source-coverage proofs are still required; native
admission alone does not establish them. A remeshed face still above the
radius-edge bound is a typed `QUALITY_REJECTED` refusal; carriers already within
the bound keep the scaffold triangles and their one-to-one certificate. The
compliance report records the carrier ratio and minimum angle before and after.

The adaptive implicit route fills its carrier with the PLC tetrahedral fill but
reads a hard uniform size h differently from the PLC routes. A PLC route bounds
edge lengths by h: it refines to circumradius √6/4·h, the circumradius of the
regular tetrahedron of edge h, capped at half the maximum size. The implicit
route declares the `"circumradius"` fill size convention, as the restricted
implicit volume did. It refines to circumradius h, with no conversion and no
cap, so h is the target edge length that metric adaptation also uses for its
unit metric length. The maximum size is enforced at compliance instead. Every
tetrahedron edge must be at most the maximum widened by the compliance tolerance
on that maximum (2.25·h for a 1.5·h maximum at relative tolerance 0.5), and the
achieved value is recorded as `maximum_cell_edge`. The carrier's boundary-edge
size statistics and the local bound of target plus tolerance on every boundary
edge are unchanged. `generate_plc_volume(size_convention=...)` accepts only
`"edge-length"` (the default) or `"circumradius"`. A non-default convention
joins the fill stage identity.

`AdaptiveImplicitSurfacePolicy.relative_cell_diameter` defaults to `None`, so a
policy can customize other controls without imposing a discovery resolution.
For an omitted or `None` diameter and a positive `maximum_deviation`, the
native implicit route tries dyadic resolutions from coarse to fine and chooses
the first whose certified carrier-to-zero-set distance is at most half the
deviation. The other uniform size controls still cap the cell diameter. Each
carrier triangle uses an outward interval Taylor bound when the field is smooth
and its gradient is nonzero in the proved tube and that tube lies inside the
declared domain. Otherwise it retains the surface-box bound. Unsupported or
nonfinite interval evaluations also retain the surface-box bound; if no
coarser carrier meets the target, the original resolution is used.
An explicit diameter remains a cap, and the root tolerance is at most a quarter
of `maximum_deviation`. Without a deviation
or size candidate, the default diameter is `0.001`. Direct discovery without a
meshing specification also resolves an unspecified diameter to `0.001`.
`source_fidelity_bound` reports the forward association distance; the final
source-fidelity certificate independently proves both directions.

For a uniformly resolved smooth surface, each successive coarser level has
approximately one quarter as many surface cells, so the ladder's additional
discovery work is a geometric series; actual times also include resolution and
contour-certification overhead.

Discovery re-anchors its
lattice only when a lattice vertex lies on a sign crossing (its point enclosure
contains zero while its neighbor stencil takes both certified signs): it
restarts on a deterministic shifted lattice at the declared resolution. Touching
or degenerate vertex zeros and other singular cells refuse on the current
lattice. A `NativeImplicitSource` republishes the discovery under its own
revision; fidelity and domain coverage bind it through the discovery's adaptive
boundary query and the source ID, and its zero-set scope is the one canonical
surface entity.

Discovery retains the complete interval-leaf cover, root witnesses, and
boundary-band scaffold; packing the frontier and leaf columns does not change
the requested resolution or discard components. Interval classification is
batched; nonambiguous cell contours use the ABI-matched meshcore native batch
kernel, with the canonical scalar contour kernel resolving cases not decided by
the batch.
The internally produced immutable cover and scaffold adopt their
sealed owning buffers rather than making a second full copy. The retained
cover and scaffold still scale with the resolved geometry; polygon ordering and
root ancestry also require scratch proportional to the boundary band. Rejected
refinement and re-anchoring attempts are released before the next attempt.
Boundary-cover samples match witness boxes by exact numeric keys in bounded
batches, retaining duplicate-box refusals and the geometric fallback for
nonmatching boxes. Fresh sealed sample buffers transfer into their validated
immutable result without a second full copy; public sample construction still
copies caller-owned inputs.
Source-coverage qualification independently replays the interval leaves and
checks the retained lattice, roots, and polygon ancestry instead of retaining a
second complete discovery. The exact dyadic cells must partition the domain;
their outward-rounded interval enclosures may overlap at rounded boundaries,
but each is independently checked to contain its corresponding exact cell.
Its partition and source-map checks remain separate from mesh generation.
Earlier refinement and lattice choices are replayed when needed to bind the
retained evidence to the requested policy.

Root charts map each target face (P1–P3) to the zero set along gradient lines.
A face is certified piece by piece: undecided pieces split and siblings share
one batched interval evaluation. The field and gradient use mean-value forms
about the piece center, and the residual also uses a second-order Taylor form.
The retained residual enclosure bounds the absolute field magnitude, including
pieces lying entirely on the negative side of zero. A signed upper endpoint
alone is not an absolute residual bound.
The normal-line root interval is one-sided and narrowed by an interval Newton
step. Its endpoint signs are also bounded by the residual plus the interval
times the certified normal-line derivative. A bracket that misses a sign widens
until it is signed, its tube leaves the certified domain, or that derivative
loses strict positivity; no attempt count caps it. The chart Jacobian is
`det[B P_u, B P_v, g_p] |g_q|^2 / (g_q . g_p)`, and a certainly non-positive
Jacobian refuses. Needle faces (centroid tangent condition number above 8) use
tangents conditioned by the inverse QR factor of their centroid tangents. Each
conditioned column is enclosed from its own exact polynomial, so a nearly
parallel tangent pair does not cancel.

Whole-face injectivity is first proved transversally. Two target points with
the same root satisfy `det[(I + t H) A_u, (I + t H) A_v, g] = 0`, where `A` is
the chord mean of `DP`, `H` is the mean Hessian on the chord, `t` is the first
point's root parameter and `g` is the gradient at the second point. A map of
degree at most three has `A = DP(m) + D^2(DP)[d, d] / 24`. The P3 chord error
`D^3 P[d, d, B e_j] / 24` is formed exactly along the conditioned basis `B`,
and the chord is bounded by `B^-1`. The determinant, a quadratic in `t`, must
be strictly signed in one of four forms. Three are whole-face forms, using the
face's gradient and Hessian, with or without expanding `(I + t H)^-1`. The
fourth is local. Two pieces can only collide when their root boxes meet, so
for each piece it uses the Hessian over the pieces whose root boxes meet its
own, their root parameters, and the chord means of the pieces around them. The
local form tightens as pieces shrink, so large faces of coarse carriers
certify; the pieces that block it are refined. Strong monotonicity under the
inverse or the transposed mean projected Jacobian is checked alongside, and
its undecided pieces are refined too. The transposed form pairs each chord
image with its mean image, which keeps rotating thin faces positive.

A smooth field needs nothing more. A sphere or ring torus with an exact
`AnalyticImplicitProfile` whose singular set misses the certified zero-set
cover keeps that exact route. Any other field — an ellipsoid, a sharp CSG
union or intersection, a field with `abs` or a selection — proves smoothness
box by box. The discovery's interval value program reports, from the same
evaluation as its enclosure (`PreparedIntervalFunction.evaluate_branches`),
whether every min/max, absolute value, extremum reduction, selection,
comparison or index is decided on the box. It also checks that square roots,
reciprocals, logarithms and fractional powers stay away from their singular
points. Values that do not depend on the box are constants. Equations with the
same primitive, static parameters and operands denote one value, so
`primitive | primitive` ties no branch. Host evaluation of any program with
min/max tracks the same identities. A decided selection then decides the
comparisons in JAX's min/max derivative rules, and a reduction's attaining
count is at least one, so gradient and Hessian enclosures of sharp CSG stay
finite. A face whose proof only meets decided boxes keeps its root chart,
since the Hessian program is then exact there.

A face that meets a crease, such as the seam of overlapping spheres, takes the
root-witness bound instead. Every retained root witness encloses a zero, so a
face piece's distance to the zero set is at most its farthest distance to a
witness box. Pieces split until that bound meets the tolerance, or until they
are smaller than `2^-6` of it. The evidence row records `bound="root_witness"`
and claims no Jacobian, normal or gradient bound. The forward fidelity is the
maximum over both kinds of row. Such a face never projects or excludes a point,
so a carrier with crease faces leaves the root-chart degree, and with it
coverage, unresolved. Sharp CSG certificates are `NONSMOOTH`, so their
discovery policy must set `allow_nonsmooth_field=True`.

Point lifts double a
bracket from the coordinate spacing, independently of the face, so faces
sharing a node lift it to the same root. A remeshed carrier proves that each
lifted point has one preimage by excluding it from every other face. Only the
pieces whose interval-Newton root boxes still reach the point are refined,
without a depth cap. Certification takes the prepared root charts explicitly
(`root_charts=`) and checks them against its operands. Interval products take an
exact zero times an unbounded side as zero (IEEE 1788).

The reverse bound, from the zero set to the mesh, is proved locally. The
retained discovery cover already shows that every box outside its possible-zero
boxes is sign-definite. Each possible-zero box is handled in one of three ways:

- It is accepted once one exact face point `q` satisfies
  `max_{x in box} |x - q| <= tol`. The face parameter of `q` is chosen by
  Gauss–Newton, and `q` is enclosed from outward-rounded coefficients.
  An exact affine face can instead bound only the zero set in a branch-proved
  smooth box. On `F(x) = 0`, its plane residual `q(x)` equals `q(x) - λ F(x)`.
  A centered enclosure with derivative `n - λ ∇F` cancels off-source normal
  box width before bounding distance. Three outward-rounded edge halfspaces
  must also prove that orthogonal projection remains inside the triangle.
  Curved, uncertain, degenerate, or nonsmooth cases retain the ordinary proof.
- It is dropped once its own enclosure is sign-definite.
- Otherwise it is halved.

Expanding face searches retain each query's minimum and evaluate only faces
outside its previously searched, outward-rounded neighborhood. A nearby
noncertifying face never stops the search for another face. No growing pair
cache is retained; candidate completeness, enclosed point bounds, and the
subdivision radius are unchanged.

Refinement stays local to possible-zero boxes. Its depth also depends on the
remaining distance margin and enclosure tightness; the source is not rediscovered
globally. A far box, farther than
`tol` from every face box (found by a BVH box query), whose corners certify a
sign change contains a zero point beyond the tolerance: the bound is violated.
A box that halving shrinks below `2^-24 tol` while still undecided leaves the
bound unresolved. The retained source roots give the lower bound.

Native curve meshing binds each `SegmentMesh` edge to a `SegmentChartCurve`: the
exact affine map of the edge onto its declared chart parameter range. Its rational
coefficients make chart fidelity an exact polynomial bound per target edge, and its
float realization reproduces both authored endpoints bit for bit. Point placement
inverts the chart's adaptive size-density table panel by panel rather than
re-integrating the chart for every bisection step. A hard `UniformSizeControl`
target is compared with measured arc lengths at the `SizeCompliancePolicy`
tolerances, which default to zero; a target such as 0.2 m that floating-point
placement cannot reproduce exactly needs an explicit tolerance in the request.

Interval meshes also represent authored curve networks. Junctions retain every
incident source-curve point restriction and the authored source vertex; they are
not split into disconnected interval endpoints. Certification admits multiple
curve associations at a vertex only when current, independently validated curve
charts prove each exact source parameter and occurrence at that target endpoint.
Missing proof, a changed parameter, or an unrelated occurrence is refused.
Degree-one vertices remain the graph boundary, and conforming H1 diffusion
assembles the incident fluxes at the shared junction.

A recovered PLC becomes a native tetrahedral mesh by adoption:
`TetMesh3D.from_recovery(recovery, ...)` takes the recovery's points, cells,
regions, constrained faces and segments, protection radii and cell adjacency
from its native result (`PlcRecovery3D.native`) rather than from the exported
arrays, and does not prove again what recovery proved: the adjacency and,
without an explicit source complex, the coverage of the constrained faces and
segments by their own source rows. The state is the one the array
constructor builds from the same recovery; `validate=True` repeats every check
of the array route. A recovery assembled from arrays has no native result and
is refused.

Native tetrahedral refinement and quality improvement (`TetMesh3D.refine` and
`TetMesh3D.improve`, run in that order by the native volume routes) have these
contracts:

For an execution PLC derived from original exact source points, boundary
stencils compose back to those original points before rounding the final
carrier. Candidate quality is evaluated on the corrected coordinates with the
native connectivity and retained size field, without modifying the original
native state. Its payload-bound candidate identity is distinct from the native
historical identity. This quality check does not replace source, coverage, or
global embedding certification, and historical unresolved work remains visible.

`NativeVolumeSchedule` retains its default radius-edge target `2.0` and minimum
dihedral target `10.0` degrees. Set `radius_edge_bound=None` to omit only the
radius-edge target; `minimum_dihedral_degrees=0.0` already represents no positive
angle target. This does not disable retained size controls, orientation,
finiteness, determinant validity, or construction failures. Reports omit an
unrequested radius target rather than claiming that an arbitrary large bound
was achieved. Existing numeric schedules keep their identities. At the C
interchange boundary only, zero encodes absence; Python callers use `None`,
and an explicit numeric zero remains invalid.

`NativeVolumeSchedule.plc_search_budget` takes
`phydrax.meshing.PlcSearchBudget(nodes=..., bytes=...)`; the immutable
`PLC_SEARCH_BUDGET` constant supplies the documented default. These positive
integer limits are declared inputs, never inferred from host memory. They
bound exhaustive Steiner-free suppression search, not the physical mesh size.
An exhausted search is inconclusive: the native recovery owner may still
complete through its exact peeling route. A final refusal retains the search
counts and route evidence. Nondefault budgets enter schedule identity and are
preserved by portable archives.

`shape_strength` (a `SizeControlStrength`, default `HARD`) sets how acceptance
reads both shape targets. `HARD` gates them: every unmet radius-edge or
dihedral row is a `native_final_quality` finding unless an input-forced
exemption covers it. `SOFT` refines and improves toward the same targets, so
the native mesh is identical. Unmet radius-edge and dihedral rows are then
published as `soft_shape_target:*` evidence (with `soft_shape_target_unmet_count`)
instead of findings. Validity, determinant, construction and nonrepresentable
rows, size, source fidelity, protected features and coverage stay hard. Hard
schedules keep their identities; `SOFT` enters the schedule identity. The PLC, CAD,
image, envelope and adaptive implicit volume routes support soft targets. Routes
whose acceptance never reads these rows (analytic restricted Delaunay, layer
core, hex families, polyhedral carriers) refuse `SOFT` rather than ignore it.
Qualification profiles declare `SOFT` only where the source authored the
targets as aims; the profile records that source.

- **Size field.** `sizes` holds one circumradius target per current vertex (0:
  unconstrained). A cell's target is the mean of its corners' targets, and is
  unconstrained if any corner is. The field is retained on the mesh: refinement
  installs it, every vertex either pass inserts receives the target interpolated
  at its position, and a removed vertex's entry is erased. `improve()` without
  `sizes` uses the retained field, so a route's refinement size field (for
  example a `UniformSizeControl`) constrains improvement too.
- **Uniform fixed-wall fill.** Large single-material triangular walls with one
  hard size over every facet can propose interior lattice sites before
  tetrahedralization. The native route keeps the combined triangulation only
  if it recovers every fixed wall triangle, and classifies the cells from that
  wall before refinement. If the wall does not qualify, ordinary PLC recovery
  applies. Interior IDs can change on this route; the requested radius,
  boundary, and subsequent quality and proof requirements do not.
- **Refinement.** Circumcenters of cells violating an active radius-edge bound or
  their size target are inserted through a checked cavity; an encroached
  splittable boundary face is split instead. No point is inserted closer than
  min(lfs(x), h(x))/2 to an existing vertex, h(x) the target interpolated at
  the point and lfs(x) the local feature size: each vertex entering the pass
  measures its distance to the nearest constrained vertex, segment, facet edge
  or facet not incident to it, and lfs grows from the point's neighbors by the
  distance to them. Next to a thin fixed face the spacing floor is that face's
  own scale, not the shortest edge anywhere in the mesh. Since refinement
  removes no vertex, the inserted points are packed at a positive spacing in a
  bounded domain, so finitely many are inserted, and densely only near small
  features. A cell the guard blocks is reported as `REFUSED`; one whose
  circumcenter lies beyond a fixed face as `FIXED_BOUNDARY`.
- **Conforming boundary refinement.** Under `CONFORMING`, an encroached
  subsegment is split at its midpoint and an encroached subfacet at its
  circumcenter, each inserted with the Bowyer-Watson cavity of its subfacet
  disk (Shewchuk's order: a subsegment the point encroaches is split
  instead). Size-driven boundary splits come first; a facet edge whose
  midpoint would encroach a subsegment splits that subsegment first. Every
  split point is an exact source point: the mean of the edge endpoints' exact
  source parameters when one source row carries both, otherwise the point is
  located in whichever source triangle (or segment) of the face group holds
  it. The carrier is that point's correctly rounded realization and the
  insertion cavity is checked with the commit's exact predicate on exact
  source positions. A face group is one declared PLC facet; without a
  declared exact plane, the authored triangles of a rotated (not exactly
  coplanar) facet stay the geometry and their shared edges stay segments.
  Next to an acute input feature (two segments, a segment and a facet, or two
  facets meeting below 90 degrees through the domain) a quality split point
  within the feature's protected radius is not inserted, and a cell left for
  that reason is reported as `INPUT_ANGLE` with the feature's apex vertex and
  angle (`TetMeshUnmet.apex_vertex_ids`, `apex_angles`).
- **Declared exact planes.** A PLC facet may declare an exact plane
  (`facet_planes`: origin, first axis, second axis in binary64, with
  `facet_plane_tolerances`); the TetMesh source carries it per face row
  (`TetMeshSourceComplex.face_planes`, `face_plane_tolerances`). Its
  triangles then form one face group whatever their rounding, and the shared
  edges between them are not segments. A boundary vertex of the group is
  admitted on the plane if and only if the plane meets the closed box of reals
  that round to its carrier, or the carrier lies within the declared
  tolerance of the plane; both tests are exact. Creation refuses the
  declaration otherwise, raising `TetMeshPlaneRefusal` with the first refused
  vertex, the plane's face row, the rounded parameters of the carrier's
  projection onto the plane, its outward distance bound and the tolerance;
  nothing is created. `TetMesh3D.plane_records()` lists every admitted
  (vertex, plane) incidence with the same record. Boundary split points of a
  declared group are placed on the plane itself (witness stratum 3: the point
  `origin + s * first_axis + t * second_axis` of the face row's plane, carrier
  its correctly rounded realization), a subfacet is valid when every corner
  is admitted and its projection onto the plane keeps the facet's orientation
  inside the group's triangles, and acute input angles use the plane normals.
  Downstream, a stratum-3 vertex is a facet point of that face row's facet.
  Without a declaration a rotated facet keeps its authored triangles, as above.
- **Coverage of boundary splits.** A split point's exact source point S (the
  segment, triangle or declared-plane point named by its witness parameters)
  is authoritative and its binary64 carrier is only S rounded, so a split
  boundary is not exactly on the rounded source triangles. When refinement
  inserted boundary points, the native PLC route therefore retains a
  `PlcSourcePointWitness` (each vertex's source kind, row and parameters,
  with the source segments, triangles and declared planes) as the
  certificate's `source_coverage_witness`. Coverage recomputes every S in
  rationals, refuses a parameter that leaves its segment or triangle
  (`source_point_parameter`) and a carrier that is not the correctly rounded
  S (`source_point_rounding`), and then matches the oriented facet chain and
  integrates the region measures on S. Without declared planes the proof
  stays an exact chain equality (`exact_oriented_facets`) whose
  `source_distance_upper` is the carriers' rounding bound. A declared facet
  whose rounded triangles leave its plane is compared after exact orthogonal
  projection onto that plane; every corner must be admitted to the plane as
  above, and the certificate is a `source_boundary_homotopy` bounded by twice
  the largest corner distance to the plane plus the rounding bound. Unsplit
  boundaries (every `FIXED` route) retain no witness and certify exactly as
  before.
- **Bounded carrier deviation after nested refinement.** Refining a PLC mesh
  renews its witness (`renew_plc_source_point_witness`): retained vertices keep
  their rows, and a created boundary vertex takes the lowest source chart
  (segment, then triangle, then declared plane) shared by all of its exact
  stencil parents. Nested refinement places the carrier at the rounded stencil
  combination of its parents' carriers, and when the parents are themselves
  rounded source points no point of that chart need round to it. Such a vertex
  keeps its nested carrier. Its source point S is the exact stencil combination
  of the parents' source points, which lies in the chart, at the nearest
  admissible binary64 parameters. `PlcSourcePointWitness.vertex_deviations` then
  records an outward-rounded bound on |carrier - S|: the stencil-weighted parent
  bounds plus the carrier's own rounding plus the parameter rounding. The bound
  covers both the binary64 carrier and the exact nested geometry corner that
  certification measures. `vertex_deviations` is `None` exactly when every
  carrier is its S correctly rounded; otherwise it holds one value per row,
  positive for every row with a source point and zero for rows without one.
  Construction refuses any other bank. With a bank present, coverage checks
  each carrier against its recorded bound instead of the correct rounding and
  refuses an excess as `source_point_deviation`, whose message reports the
  outward-rounded measured distance and the recorded bound and whose entity is
  the vertex. `source_point_parameter` still refuses a parameter outside its
  chart, so stratum membership stays exact. A created boundary vertex with
  neither an exactly rounded point nor a bounded point is refused by
  `AssociationPropagationError` with its global ID. Model archives store the
  bank with the witness; restore rebuilds the witness and refuses a changed
  identity, so a tampered bound does not restore.
- **Witness identity.** The bank enters `witness_id` only when present.
  Unrefined meshes keep their witness and result IDs, as does a refinement in
  which every created boundary vertex's carrier is the correctly rounded point
  of its lowest shared chart. A refined witness in which any created vertex
  needed a bound changes ID, because every row then carries its bound. A
  created vertex that previously took an exactly rounded point of a higher
  chart (a triangle) now takes its lowest shared chart (the segment), which
  also changes the refined witness ID.
- **Exact stratum membership in PLC association transfer.**
  `PlcAssociationTransfer` admits a target vertex in the closed vertex, segment
  or facet stratum its class names only by an exact test: its witness chart is
  that stratum or one of its boundary strata (edge rows are matched to the
  segment by their vertex pair), its carrier lies exactly in the stratum, or
  the stratum meets the closed box of reals that round to the carrier. Facets
  that are not one convex loop admit only exact carrier membership. There is no
  tolerance scaled to the domain's bounding box, and `propagate` checks target
  rows against the renewed witness.
- **Improvement acceptance.** Each cell scores the worse of its dihedral-angle
  and radius-edge target fractions (1 when both hold), floored to multiples of
  `TetMeshRun.score_quantum` (2^-20); a cell below the determinant floor scores
  0 whatever its angles and ratio (a flat cell on a cocircular boundary quad
  has a finite circumsphere and could otherwise score 1; a sliver has a small
  radius-edge ratio and, with a dihedral target of 0, would also score 1).
  The floor is the requested relative determinant (|det E| over the largest
  product of a vertex's three edge lengths) or 2^-22, whichever is larger:
  downstream consumers evaluate the metric determinant det(E^T E) = det(E)^2
  in binary64, whose rounding error is a small multiple of u times the
  squared edge-length product, so its sign is certain only above that floor
  (2^-44 = 2^9 u once squared). Every face flip,
  edge-ring reconnection, interior vertex insertion, collapse, and relocation
  is accepted only if the cells it creates pass the hard gates (relative
  determinant above its floor, source constraints preserved) and the size
  gate, and the affected cells' worst-first sorted scores strictly improve. An
  interior insertion either cones a circumsphere cavity to a candidate point
  or, for a cell whose edits are otherwise exhausted, cones a kernel cavity to
  a point in its kernel: the closed ring of one of the cell's unconstrained
  edges, else the star of one of its vertices (a boundary vertex stays, held
  by its constrained faces; the commit refuses a star whose removal would
  drop a vertex, a constrained face or segment, or mix regions). These remove
  a flat cell whose four vertices lie on a fixed boundary (two constrained
  faces splitting a planar or slightly folded quad) without moving the
  boundary: no flip can remove such a cell and no circumsphere cavity
  contains it, and at a folded rim the ring of its single free edge may admit
  no better cone while a vertex star does. The kernel point is searched in
  the edit's own order (a cone passing the gates beats one that does not,
  then the larger sorted score vector wins), since a point merely clear of
  the cavity faces can cone a nearly flat cavity into worse or oversized
  cells. A relocation must also make sufficient progress: at the first
  position where its star's sorted scores change, the new score meets the
  target or closes at least an eighth of that score's gap to the target (at
  least one quantum). A cell's gap therefore shrinks geometrically rather than
  one quantum per move.
- **Precedence.** The determinant floor binds every edit. The size gate is
  relative to the cells an edit removes: no created cell may exceed its target
  by more than the largest excess (circumradius over target) among them, or at
  all where they were all within target. Edits therefore never create a size
  violation where none existed and never grow the mesh's largest excess, while
  cells refinement left beyond size (at a fixed boundary, or refused by the
  separation guard) can still be repaired. An edit that removes a degenerate
  cell (below the determinant floor or scoring 0, a ratio beyond 2^20 times
  its target) is not size-bound: repairing degeneracy takes precedence. The
  whole-mesh fixed-boundary retessellation must keep every cell within target.
- **Termination.** Every accepted edit strictly improves the whole mesh's
  sorted score vector, and over the finite score alphabet that order admits no
  infinite improving sequence. The gates above only discard edits, so they do
  not affect this argument. Improvement therefore ends without pass,
  candidate, or time limits, although insertion and collapse change the vertex
  set; no complexity bound is claimed.
- **Unmet evidence.** Targets the edits cannot reach end valid but unmet: the
  run status is unresolved and `TetMesh3D.unmet()` reports each remaining cell
  per criterion with its reason. Refinement reports the radius-edge ratio and
  size (circumradius over target); improvement reports the radius-edge ratio,
  minimum dihedral, and determinant validity, since the size field constrains
  improvement but is not one of its targets. Improvement never edits a
  constrained face, and a tetrahedron's radius-edge ratio is at least that of
  each of its faces (its circumsphere contains the face's circumcircle and its
  shortest edge is at most the face's). A radius-edge residual on a
  constrained face whose own triangle already exceeds the bound is therefore
  `FIXED_BOUNDARY`: no tetrahedron on that face can meet it, and the boundary
  producer must supply better-shaped faces. The record names that facet and
  its triangle ratio (`TetMeshUnmet.facet_ids`, `facet_ratios`; the largest
  when several force the cell). Other improvement residuals are
  `NO_IMPROVEMENT`. Volume routes refuse a mesh with improvement residuals
  rather than publish it, with one exception for an authored PLC. A dihedral
  row is exempt only when it is forced by the input: the cell has an edge on the
  recovered chain of an authored ridge between exactly two planar source
  polygons, its region lies inside that ridge's convex wedge, the ridge's exact
  input dihedral is below the requested target, and every other dihedral of the
  cell meets the target. Dihedral angles around an edge sum to the input angle,
  so no mesh can satisfy the target there. The comparison is exact rational
  arithmetic against an outward enclosure of the target's cosine, and anything
  unresolved stays a finding. A radius-edge row is likewise exempt only when
  the cell has a face triangulating an authored planar facet at a facet vertex
  whose exact interior angle α forces 1/(2·sin α) above the bound: every
  triangle at that vertex, and every tetrahedron on it, must exceed the bound.
  Other radius-edge rows, dihedral rows elsewhere, mapped/CAD-charted sources
  and tessellated CAD planes are never exempt. The compliance report records
  the exemption count, each exempt cell's achieved value, each ridge's input
  angle, and each forcing vertex's angle, forced ratio and face ratio. These
  records change the report identity only when an exemption applies.

`ImplicitSurfacePlan`, created by `geometry.discover_implicit_surface`, is the
geometry-owned fixed-lattice, fixed-topology operation. Its `realize(state)`
keeps the actual discovered numerical/QEF plan and triangle connectivity fixed
while JAX differentiates the realized coordinates. This does not differentiate
adaptive discovery, topology selection, or host acceptance.

An explicit `ImplicitSurfacePolicy` selects the native fixed-lattice surface
route; the default adaptive policy remains a distinct route. Authored lattice
points and projection controls are not replaced by adaptive defaults. For
republication, `NativeMeshingProvider.plan(..., fixed_plan=...)` accepts
a validated prior fixed-route native plan with compatible source, complete
kernel contract, parameter schema, physical frame, grid, and policy. Preserve
the compiled geometry schema with `original_geometry.with_state(...)`; a
newly compiled shape can have a different parameter scale despite sharing its
displayed formula.

Changed source state requires truthful revision/content binding and fresh
independent source authority, fidelity, coverage, geometry, and physical
analysis. That authority does not replace the reused fixed numerical plan:
rediscovering a new QEF plan is not the same fixed-event calculation.
Tree-edited preparations, stale revisions, and changed branch/regularity
conditions cannot be published under prior plan identity. Soft size guidance
does not become an unrequested hard source-deviation tolerance.

`ManifoldProvider` performs n-ary union, difference (first operand minus all
others), and intersection of closed, oriented triangular `SurfaceModel`
operands in the same physical frame. It preserves source-face ancestry and cell
tags through the backend's face relations. Named `vertex_properties` are carried
through the backend and published per face corner, each checked against
barycentric interpolation on its reported source face. Semantic
selections/interfaces require explicit transfer and are rejected rather than
silently dropped. Empty output is reported as a failure because
`CellMeshingResult` requires a nonempty carrier. Boolean topology changes are
nondifferentiable.

The separate `geometry.surface.arrange_triangle_surfaces` and
`geometry.surface.surface_boolean` APIs operate on triangle-mesh geometry and
retain source-face ancestry only. They do not perform or certify exact CAD
source operations; use `BRepPartitionPlan` or `PlanarPartitionPlan` when CAD
entities and their associations must remain authoritative.

`OpenVDBProvider` ingests sparse voxel bricks in bulk and may re-distance the
isosurface with `OpenVDBLevelSetRebuild` before extraction. `PoissonProvider`
publishes native per-vertex sample density, optional density-quantile trimming,
an explicit thread count, and the declared (Neumann) boundary condition.

### TPMS lattices

A triply periodic minimal surface (TPMS) lattice is a `TrigonometricLevelSet`:
an exact rational trigonometric table on the reduced coordinates of a
`PeriodicCell`, with a region selector. The named tables are the gyroid and its
mirror image, Schwarz P, Schwarz D (diamond), I-WP and the lidinoid; user tables
use the same representation. They are nodal approximations of the minimal
surfaces, not the surfaces themselves. The regions are `network` (`F <= c`),
`complement` (`F >= c`) and `sheet` (`|F - c| <= tau`, with the sheet-thickness
semantics of the geometry reference). Each boundary level is checked against
the table's certified critical values when the source is built. Separation
refines overlapping enclosures; a proved singular level or a level that cannot
be separated at binary64 resolution raises `TrigonometricSingularLevelError`
with the separation evidence rather than silently meshing it.

A periodic cell goes through four owners:

1. `discover_periodic_trigonometric_surface(source, policy=..., source_id=...)`
   discovers the zero set on the three-torus quotient. It reports the quotient
   topology (`PeriodicSurfaceTopology`: components, Euler characteristic, genus)
   and, through `lattice_metrics()`, the certified solid-fraction and porosity
   enclosure and the measured surface area.
2. `mesh_periodic_trigonometric_region(surface)` fills the quotient region with
   a periodic tetrahedral mesh (`PeriodicImplicitVolume`). The upper cell-face
   caps are exact lattice translates of the lower ones, and
   `quotient_region_components` counts the region's quotient components.
3. `PeriodicCellProblem(volume.mesh, physics="conductivity")` (or
   `"elasticity"`) homogenizes the cell with Hill–Mandel evidence. The
   cubic-symmetry defect of the effective tensor is measured, never imposed.
4. `prepare_periodic_implicit_realization(volume, source)` freezes the
   topology for design sensitivities in the level, sheet half-width and cell
   scale.

Symmetry facts used as oracles are proved from the table.
`TrigonometricTable.symmetry_sign(A, b)` proves `F(A u + b) = ±F(u)` exactly for
a signed permutation `A` and a quarter-lattice shift `b`. For Schwarz P the
half-lattice shift gives `-F`, so the network fraction at `c = 0` is exactly
1/2. For the gyroid, the maps with sign `±1` preserve every sheet
`{|F| <= tau}`, and their linear parts leave only multiples of the identity
invariant among symmetric rank-2 tensors. The exact effective conductivity of a
gyroid sheet is therefore isotropic, and the discrete tensor's cubic defect is a
measured discretization error.

### Finite lattice specimens

`construct_lattice_specimen_surface(Intersection(region, envelope), ...)`
builds the closed, oriented boundary of a lattice clipped by a `Box`, a full
`Cylinder` or a `Sphere`. The boundary has implicit faces (the clipped
discovery contour) and trimmed envelope caps. Creases and sharp envelope edges
are protected segments. A certified unresolved event, such as a crease tangent
to the envelope, raises `LatticeSpecimenEventError` and nothing is meshed.

Implicit-face edges no longer than `short_edge_ratio` (default 0.25) times the
longest edge around their free end are collapsed onto existing vertices.
Creases, rims and caps never move. A collapse is accepted only when:

- the link condition holds;
- no moved triangle flips or grows an edge;
- the worst nearby triangle quality does not drop.

The surface's fidelity bounds are certified on the final triangles:
`implicit_face_distance`, `cap_deviation` and `crease_root_distance`. Each
implicit-face triangle takes the smaller of two certified bounds on the
distance of its points to the region's zero set:

- a gradient-flow bound `U/m`, where `U` bounds `|F|` on the triangle (vertex
  values plus the interval Hessian's spectral bound times `e²/6`, `e` the
  longest edge) and `m` bounds `‖∇F‖` from below on the triangle's box grown
  by `δ ≥ U/m`; `m` is the larger of the componentwise interval bound and the
  centered form `‖∇F(c)‖ − M·(s + δ)` about the centroid `c`, `s` its largest
  vertex distance. A triangle this does not prove is split at its edge
  midpoints, and the pieces are bounded in turn, while the Taylor term still
  dominates `U`;
- a root-witness bound `e/√3` plus the largest vertex root distance, which
  holds even where no gradient bound is proved.

`mesh_lattice_specimen` fills the surface through the native fixed-boundary
`plc_tetrahedral` route, with one facet per triangle. The default schedule sets
no radius-edge or dihedral target, so only cell validity is enforced. The
result counts as a certified solid only when all of these pass:

- the audit, with the watertight check rejected;
- an exact match between the mesh boundary and the surface (bit-identical
  vertices, outward orientation);
- coverage: the summed cell volume equals the enclosed volume.

`measure` and `porosity` are measured values; the fidelity bounds are their
evidence.

### Surface and mesh import identity

Surface imports without embedded Phydrax metadata use the format name and the
first 16 hexadecimal SHA-256 digits of the exact input file as their source
identity. Embedded source metadata remains authoritative. The input path is
available on the import report, not in the model identity. Mesh array imports
use the same rule and retain their path on the artifact; finite-element imports
retain it on the report. Single-file mesh readers admit bounded single-file payloads, while multi-file
formats such as XDMF, TetGen, and OpenFOAM `polyMesh` admit bounded resource
sets. The native surface OBJ reader stages only the OBJ bytes and ignores
material-file references, so companion material files are not read or included
in the digest.

### Lattice solid export

`export_lattice_solid(path, volume, policy, file_format=None)` writes an
accepted lattice as an STL or 3MF solid through `export_surface`, the surface
interchange owner. It returns a `LatticeSolidExport` with the audit, the
certificate, the declared losses and the fidelity bounds. The exported surface
depends on the volume:

- for a `LatticeSpecimenVolume` that is a certified solid, the specimen
  surface;
- for an audited `PeriodicImplicitVolume`, the closed boundary of the lifted
  fundamental cell (the contour and the paired cell-face caps), which is one
  printable unit cell, not the quotient.

`lattice_solid_surface(volume)` returns that surface as a `SurfaceModel`. It
keeps only boundary vertices, numbered in order of first appearance, so formats
that store bare triangles reproduce the numbering. Its metadata records the
source identity, the accepted result identity (`source_revision`) and the
fidelity bounds.

Solid export requires a closed, oriented 2-manifold certificate: a valid
`SurfaceModel.audit(SurfaceAuditPolicy(require_closed=True,
require_outward_orientation=True))`, issued as a `SurfaceValidityCertificate`.
The audit requires:

- every edge on exactly two triangles with opposite directions;
- every vertex joining a single fan (the audit's `manifold` flag also covers
  vertices, so two solids touching at one vertex are refused);
- no unused vertices;
- nondegenerate triangles;
- a positive enclosed volume for every component.

A surface that fails raises `SurfaceSolidCertificateError`, which carries the
audit report and its issues; nothing is published. The certificate is
combinatorial and orientational. Embedding (no self-intersection) is evidence of
the producing volume mesh's audit, which `export_lattice_solid` requires.

The formats differ in what they keep:

- **3MF** (`.3mf`, `SurfaceFileFormat.THREE_MF`) is read and written natively,
  with no provider dependency. General surface interchange supports both
  single-object models and multi-object assemblies with base materials;
  `export_lattice_solid` writes a 3MF core model with one `model` object and one
  build item. Coordinates are written as shortest round-trip decimals, so they
  decode bit for bit. The 3MF unit is micron, millimeter, centimeter, inch, foot
  or meter; other units are refused. Metadata in the `urn:phydrax:3mf:surface`
  namespace records the source identity and revision, the coordinate system, the
  length unit, the model identity, the provenance (including the fidelity
  bounds) and the certificate identity. Packages are deterministic: fixed member
  order, timestamps, host system and permissions, so equal inputs give equal
  bytes. Every package is decoded again and compared before it is published.
  `export_surface` requires the same certificate for any 3MF write. Global IDs
  (other than `0..n-1`) and portable fields are declared losses.
- **STL** (`.stl`) uses Phydrax's native ASCII/binary STL codec; lattice solid
  export writes ASCII STL, which keeps binary64 coordinates but no units,
  identities, provenance, fidelity bounds or certificate. `export_lattice_solid`
  therefore declares STL lossy with respect to the source
  (`stl_lossy_with_respect_to_source`), on top of the format's own losses, and
  requires `allow_lossy=True`. Binary STL stores float32 coordinates, so its
  round-trip comparison refuses it.

### TPMS qualification and benchmarks

`python -m tools.meshing_qualification --scenario native-tpms` runs five
profiles, each against an independent oracle:

- `gyroid-sheet-cell`: the sheet `{|F| <= 0.3}`. The profile checks:
  - quotient topology (two genus-5 boundary sheets per conventional cell);
  - exact lattice lifts and exact pairing of every cell-face cap triangle;
  - the certified volume-fraction enclosure against an independent quadrature
    (exact along `x`, composite Gauss–Legendre in `(y, z)`, with its
    self-convergence reported);
  - homogenized conductivity within the Hashin–Shtrikman void bracket, with the
    isotropy proved from the table and the cubic defect measured.
- `schwarz-p-network`: the fraction 1/2 proved by the half-lattice shift and
  enclosed by the cover, with one percolating quotient component (winding
  rank 3) for the network and one for the complement.
- `schwarz-p-singular`: levels `1`, `-1` and `3` lie inside critical-value
  enclosures and are refused with `quarter_point` evidence; `c = 0.5` is
  accepted.
- `diamond-cylinder-specimen`: a Schwarz D network clipped by a cylinder. The
  profile checks:
  - certified creases and caps, a certified solid and its 3MF export;
  - mesh volume and porosity against an exact-per-line oracle, within the
    fidelity tube (boundary area times the larger fidelity bound);
  - linear-elastic compression between bonded platens. The FE strain energy
    must not exceed the energy of the uniaxial-strain trial field, which is P1
    and meets every Dirichlet value, so this bound holds exactly in the
    discrete space. An affine field imposed on the boundary must also be
    reproduced at the interior nodes (patch test).
- `periodic-cold-restore`: a separate process reads the archived Schwarz P cell
  and recomputes its identities, certification, quotient components and
  measure. It re-solves the homogenized conductivity, which must match bit for
  bit.

`examples/native_tpms_lattice.py` walks through the same pieces at example
size. `python -m benchmarks.tpms_lattice` measures the following as separate
phases:

- critical-level certification;
- quotient discovery, cold, warm and host allocation;
- the periodic fill;
- the specimen surface, and its six-face crease discovery alone;
- the specimen fill;
- homogenization: preparation, lowering, compilation, first and warm runs, and
  XLA memory.

It scales with the level near the Schwarz P critical value, with lattice cells
per specimen and with the quotient mesh size. Run it without the correctness
environment's JAX cache. Its record states that the shared workstation was
contended.

### Native quadrilateral and hexahedral family routes

`NativeMeshingOptions.route` selects distinct native family constructions; an
unsupported family or source capability is refused rather than replaced by a
different mesh family or a simpler route. `planar_dual_quad` solves a
source-feature-guided cross field and uses it to drive constrained triangle
recombination, including field alignment, interior valence, boundary parity,
and quad quality. This field-guided layout changes connectivity; it is distinct
from explicit triangle-dual conversion. When the scaffold has no complete
positive pairing (for example a four-triangle star), the route keeps the
largest positive pairing. Unpaired triangles split into three quads at their
edge midpoints and centroid. Each split edge forces the opposite edge of the
adjacent paired quad to split too, so the splits run along whole quad strips
and the mesh stays conforming. Every new vertex keeps its exact source-vertex
support. Calling `extract_surface_quads` directly keeps the refusal unless it
passes `unpaired_triangles="subdivide"`.

`SurfaceMeshingSpec.cross_field` supplies an independently prepared,
source-bound `SurfaceCrossField` to this route. Its source mesh and physical
features must match the actual scaffold; equal dimensions or matching array
shapes do not establish that binding. Unsupported routes reject the field
instead of ignoring it. Distinct admitted fields can select distinct quad
topologies while keeping the physical source and feature constraints fixed.

The accepted result retains the validated construction as
`CellMeshingResult.surface_quad_field_event`. The event binds the source,
cross field, singularity/valence constraints, layout, and extracted mesh.
Restoration reconstructs and revalidates the field and layout through their
owners rather than trusting their IDs. An independently archived event uses a
`Composition` container; accepted result archives carry the event directly.
Field and event arrays remain dynamic, fixed-role scientific data.

These request/result fields change the canonical PyTree and archive field
sets and their fingerprints, including absent fields/events. Older exact
templates are not identity-preserving current results. Rebuild canonical
artifacts from their actual scientific sources and controls; do not patch
historical IDs or manufacture compatibility payloads.

`plc_dual_hex` is the explicit tetrahedral dual conversion. It retains parent
cell, source-vertex, material-block, and exact coordinate-map ancestry, but is
not a general all-hexahedron PLC mesher. `plc_hex_dominant` reports its actual
hexahedron, pyramid, and tetrahedron transition blocks; it does not satisfy an
all-hexahedron request by silently retaining those transitions.
`plc_hex_dominant` composes exact source charts through its mixed blocks. Curved
PLC input also requires the independent mapped-root authority described below.

`plc_octree_hex_dominant` (`HEX_DOMINANT_POLYHEDRAL_TRANSITION`) meshes a
single-solid affine PLC with a snapped octree and publishes every cell as a
polyhedron with OpenFOAM face semantics: a non-planar face is the fan of
triangles from its exact vertex average, and the request's target is
`CellFamilyPolicy(required=("polyhedron",))`. Its `cell_shape` marker counts
hexahedra by shape (0 six quadrilaterals, 1 feature-step prism, 2 other).
Consumers that need trilinear hexahedra use `plc_hex_dominant`.

`plc_balanced_grid_hex` constructs cut cells from exact PLC/tetrahedral
intersections, then closes their conforming face arrangements with an
all-hexahedron transition. It supports nonsimple shared interfaces and cavity
domains while retaining source-cell regions and exact reference coverage.
The lattice knots stay a fixed fraction of the spacing away from every source
vertex. They also stay that far from every crossing of a source edge with a
grid plane and every crossing of a source face with a grid line. Cut cells
therefore never collapse to a numerically zero volume because of binary64
coincidences.
The public PLC cut route never infers curved geometry from vertex positions.
Curved sources require both an authored `complex.geometry` and an independent
`MappedReferenceDomain` binding the root geometry, reference carrier, frame,
and region relation. Tetrahedral recovery must retain exact target-to-root
charts before this route creates new cut-cell topology; this is not the
pre-authored mapped-grid route. Internal cut axes must match the affine carrier
exactly, and uncut curved axes must fit their outer interval by Bernstein
bounds; other curved plane intersections are refused.
The source-aware relocation fixes source corners and keeps each moving cut node
within its authored root vertex/edge/face/cell support; artificial grid planes
are not treated as fixed source features. Every proposal retains exact chart and
region ancestry and must pass reference coverage, whole-cell validity, global
embedding, and the unchanged quality schedule before publication.

When a target's exact charts restrict an intermediate physical parent rather
than the mapped domain directly, coverage takes that current parent's mesh and
geometry as the operation-local `chart_parent`. It reconstructs those owners,
proves the parent's partition of the mapped root, the target's complete
partition of the parent, and equality of the composed physical maps. A
source-bound layer/core certification supplies its independently validated
retained root; standalone coverage revalidation or cold reconstruction must
supply the same actual parent. A missing parent is unresolved and a foreign
parent is refused. The compact retained coefficient bank is data, not a
historical-parent authority, and direct-root coverage needs no parent argument.
For this parent-input cutover, AST decision counts changed from 49 to 55 for
`_certify_intermediate_parent_chain`, 83 to 86 for
`certify_child_chart_partition`, 7 to 9 for coverage `require_current`, 6 to 8
for coverage `from_stored_fields`, and 42 to 46 for the mesh certification
report constructor; coverage boundary/proof traversal counts remain 64 and 29.
The additions own parent reconstruction, source binding and explicit missing
premise refusal, not a new geometric lineage model.

`plc_frame_grid_hex` is separate from that balanced carrier-grid route. It
solves spatially varying per-tetrahedron frames and exact block/integer charts,
then checks face-axis transitions, offsets, boundary parity, and cycle
holonomy. A nonintegrable field or incompatible parity produces a
source-bound obstruction; it does not fall back to one global frame or to
tetrahedral dualization. `mapped_balanced_grid_hex` and `mapped_frame_grid_hex`
are separate again: they subdivide an already mapped hexahedral root mesh and
retain its exact root-face transitions.
Their target geometry is the exact per-cell restriction of the root map, so a
request without `maximum_deviation` is certified at zero source deviation; an
explicit bound is honored as requested.

On a curved PLC source, `plc_hex_dominant` and `plc_balanced_grid_hex` both
restrict one curved tetrahedral fill. Every output cell keeps an exact chart
into its fill tetrahedron, and that tetrahedron keeps its affine chart into the
curved root.
Global embedding reuses the fill's own proof through these child-in-fill maps
(a forward reference chain) rather than proving curved cell pairs apart one by
one. Source fidelity carries the fill's boundary chart witness onto the output
faces. A quadrilateral face that is a twisted bilinear patch of its fill face
is split into straight pieces until the correspondence error stays within half
the tolerance; that error is bounded with the fill map's exact Bernstein
Lipschitz constant. Parallelogram faces keep two pieces. Curved transition
pyramids are per-cell restrictions with rational charts. Such a chart is
accepted only when its `1 - z` pole cancels in collapsed-cube form, the
remaining denominator has a strict sign, and the apex has one image. Evaluating
the gradient exactly at the apex is still refused when it depends on the
direction of approach.

Every accepted family still passes the common continuous whole-cell validity,
embedding, coverage, and source-fidelity checks. Quality samples are
observations only; they cannot prove those claims or authorize a different
cell family.

### Periodic point-site and power routes

`PeriodicPointOrbits` binds authored site IDs to a fully periodic lattice;
`NativePeriodicSource` adds the source revision, optional fixed power weights,
and, for owner-local execution, one execution-group owner slot per local site.
Periodic surface and simplex-volume requests use periodic Delaunay via the
native provider's plan and execute API.
Three-dimensional `POLYHEDRAL` volume requests that require the `polyhedron`
family select periodic power cells. Power sites and weights remain scientific
source identity: the route computes exact source-bound carrier/power
intersections and does not move or reseed authored sites to meet a size target.
Orbit keys and windings are proven from those exact intersections and deck
actions. Each binary64 vertex is validated independently as the exact-coordinate
shadow; transforming an already-rounded representative need not reproduce a
separately rounded lifted vertex bit for bit.

For owner-local execution, each rank supplies its owned and resident ghost site
rows and calls `plan.execute(execution_group=group, prove=True)`. Generation
closes native support by exact periodic predicates and returns a `MeshAssembly`
containing a compact local `OwnerLocalCellGeometry` without a global mesh gather.
The local view retains stable cell owners, exact quotient keys, absolute deck
windings, source/map context, and the collectively proved quotient-facet coverage.

Periodic Delaunay views exchange every face-neighbor cell of an owned cell that
is not already resident before publication. The owner-pair transfer retains
exact lifted coordinates, quotient IDs and windings, and cumulative
interpolation ancestry; it follows certified face adjacency rather than a fixed
local cell ring.

Periodic power views grow owner-pair site support from an initial seed until
exact provisional-cell bounds exclude all missing competitors. The proof
includes ties, and is recomputed as support or face-neighbor candidates change.
Only owned cells and their actual quotient face neighbors are materialized in
the resident mesh, whose source map binds the expanded support. Weight ranges
can make global influence genuine; locality and a bounded support size are not
guaranteed for every source. Cell ownership follows authored site identity,
including after graph repartition or changed-placement reattachment. Inactive
sites and their weights remain in the source bank even though they produce no
cell. Collective quotient face coverage checks every owned face neighbor and
its owner.
The native clipper constructs selected target images and the support components
needed for their actual face neighbors; support-only cells are not published.
Remote interfaces retain native site/carrier-tetrahedron witnesses tied to the
exact face, orientation, owner and periodic action. Cold reattachment checks
those witnesses against the actual source, positive-area carrier intersection
and owner graph. A shifted self-neighbor cannot be replaced by the same
zero-winding image. Retained coordinate and witness banks cover the resident
mesh rather than all transient clipped cells.

Exact rational zero now has one native binary64 realization, positive zero,
regardless of denominator sign. Negative nonzero underflow keeps its sign, and
zero denominators remain errors. This can change execution-array fingerprints
and dependent container identities; exact scientific site, vertex and orbit
identities are not inferred from those floating-point representations.

Owner-local uniform size controls bind the common complete fundamental-domain
scope, not rank-local point subsets; each process validates the same source,
revision, entity set, and domain ID.

Periodic triangle metric adaptation decides on the quotient, not on the lifted
fundamental-domain cut: boundary and material-interface edges are those whose
quotient edge orbit meets one cell orbit or cell orbits of different classes,
so seam edges stay unclassified. A collapse removes every lifted member of the
vertex orbit onto exact deck images of the kept vertex; a lifted member row the
collapse empties is retired onto another member of its orbit, keeping the
quotient vertex and the feature/lineage records of its quotient edges. Seam
edge orbits flip across the seam. The device route collapses on the lifted
cover when the edge orbit's members remove every copy of the removed vertex;
landing on only some copies of the kept vertex additionally requires the exact
quotient link condition (every vertex a pure-translation deck image; no new
edge `(orbit k, orbit x, t_x - t_k)` may already exist at another kept copy or
close a quotient loop), and the balls of all kept copies join the collapse's
independence footprint. When the route stalls it refuses with
`COMPLIANCE_FAILED`: the message reports `status=stalled`, and the
`MeshingFailureEvidence` holds each remaining edge's metric length and refusal
reasons.

Exact periodic proofs use the quotient chart: a lifted vertex's exact position
is its root's exact position translated exactly by its deck winding, and the
binary64 carrier holds the canonical rounding of that translate. Orbit-locked
bisection on a non-dyadic lattice can create midpoints that are not binary64;
its target is then published on the lifted vertex-indexed P1 carrier with an
`ExactPlcCellGeometrySource` bank of the exact midpoints. The target's
`PeriodicMeshTopology` retains that exact vertex witness, independently of the
full coordinate map. Restore reconstructs the witness and quotient, verifies
every incident cell's actual map at its reference corners against the witness,
and proves the exact deck actions. The supplied actual periodic mesh and its
current geometry are ephemeral proof inputs, not retained topology history.
Any separately topology-bound lifted-carrier geometry retains its own epoch;
restore compares its complete map and source content with the current endpoint,
without relabeling either geometry. Vertex agreement alone does not certify
curved facet traces: periodic embedding separately proves the
complete oriented mapped traces and the required global contact conditions.
The same retained-witness contract applies to exact periodic power sources;
cyclic carrier/witness graphs are refused.

Quotient-history replay evaluates its actual root-point/supporting-cell requests
in one exact batch, materializing the root coordinate bank once. Every candidate
and shared-cell agreement is still checked; this is not a Cartesian expansion.
If speculative batch preparation fails, the original ordered verification path
reports the first refusal rather than accepting a partial result.

Mapped layer association replay accepts an independently reconstructed root
endpoint only after comparing its complete mesh and coordinate-map content with
the certified root. Its cell charts are then the exact reference identities;
the root's own restriction to an earlier authored map is not a restriction
from that root to itself. Descendant endpoints still require their complete
exact restrictions to the current root.
A local AST decision count records 17 to 24 for `_conforming_current_rows`,
with the added decisions belonging to full-content root identity validation
and exact per-cell identity-chart construction.

For the retained-witness cutover, an AST decision count (one base plus each
conditional, loop, handler, comprehension, and extra Boolean operand) changed
`PeriodicMeshTopology.__init__` from 74 to 80 and
`PeriodicMeshTopology.from_stored_fields` from 30 to 47;
`CellMesh.from_stored_fields` changed from 44 to 45. New, separately owned
checks measure 11 for cycle refusal, 3 for exact-source reconstruction, and
24 for actual-map vertex binding. These counts describe control-flow decisions,
not asymptotic runtime or a bound on exact arithmetic.

Every owner-local periodic view retains the exact `specification_id`, including
nonadaptive periodic-power views. Cold reattachment requires the archived typed
surface/volume request to match; a map/context fingerprint cannot substitute for
the request identity.

For owner-local periodic Delaunay, passing `graph_partition_plan=plan` with the
execution group applies canonical graph labels before metric adaptation. Exact
cell, vertex, and cumulative interpolation-ancestry rows move through sparse
owner-pair exchanges; quotient-face, volume, geometry, and directory authority
are rebuilt before the assembly is accepted. The same graph evidence can label
an already accepted `OwnerLocalCellGeometry`; the provider then repartitions
the current local view and binds the renewed part/directory without changing
its global topology or geometry. Periodic power repartition moves ownership of
the exact authored site/weight bank, including inactive sites, and rebuilds the
same exact source-bound map rather than moving or reseeding sites.

The exact periodic-power context retains whether weights were authored; an
absent weight bank and an explicit all-zero bank are distinct source identities.

Periodic graph partitioning uses positive int64 work units per owned cell, not
physical cell measures; exact measures remain separate geometry evidence.

Cold replay keeps authored `source_value` distinct from the support-expanded
native source or exact power map. It validates authored site rows against the
current owner bank, then recomputes the sharded source-content root used by part
and candidate identities; lifecycle entry record IDs are not carrier identities.

Cell- and composite-entity field/history rows can be migrated with
`OwnerLocalGraphMigrationEvidence.transfer_keyed_values(...)`, supplying the
typed source entry, fixed-width integer source keys and owner ranks, source
values, target keys and owner ranks, execution group, target structure ID, and
key identity. Source and target keys must form an exact bijection; only
owner-local rows are routed. The resulting `OwnerLocalGraphKeyedStateTransfer`
preserves target row order and exact value bits. Its
`gather_target_local_values(...)` fetches local/ghost rows in request order,
including repeated keys and typed PRNG keys. Empty owner requests retain their
empty row shape. Its `composition_transport` carries partition-independent
fixed-bucket source/target content roots, not floating-point hash words or
numeric tolerances, and must be committed through the existing
`CompositionRebind` transaction. These routes do not gather a global mesh,
owner table, or field bank.
`value_fiber_shape` can declare that logical row tail from its accepted layout;
the empty tuple denotes one scalar fiber, and zero-row shards preserve the
declared shape during migration.

`OwnerLocalCellGeometry.reconstruct_local_geometry()` returns the canonical
local `(CellMesh, CellGeometrySpec)` pair without duplicating periodic lifted
vertices per cell. An empty owner shard returns `(None, None)`; a nonempty
power shard retains its exact source map rather than falling back to affine
geometry. `source_mesh_id` remains the authored source/lattice scope identity,
while global topology/geometry IDs describe the current accepted target and
`local_mesh_id`, `local_topology_id`, and `local_geometry_id` identify that
rank's reconstructed endpoint.

Nonempty periodic Delaunay views retain a cumulative exact
`VertexInterpolationStencil` from authored site IDs plus exact lattice offsets
for each target vertex. The materializer and cold replay evaluate that stencil
against the current exact root bank; rounded coordinates are only checked
execution shadows, never the ancestry carrier.

Periodic orbit-coordinate verification uses exact numeric equality: signed-zero
bits remain in the stored arrays/fingerprints, while every nonzero one-ULP
mismatch is refused rather than pruned by a geometric tolerance.

Global periodic topology/geometry identities are independent of process
placement: ranks route stable entity-key and record hashes to deterministic
logical buckets rather than gathering a global mesh or owner table. Fresh
owner-local restore rebuilds the exact point/image context and native support,
then re-proves quotient faces/CSR and recomputes those identities before
publishing the local view.
Periodic topology identity records quotient cell/source-key incidence and the
declared lattice/generator, not current coordinates or measures. The current
geometry/part authority separately binds exact vertex coordinates, site and
weight content, source-root/winding correspondence, and quotient-face coverage.
The authored source entry retains site IDs and declared source/lattice semantics;
coordinate-only motion with the same authored revision keeps that entry identity
while advancing current geometry. Cold restoration recomputes current source
content from the exact banks and stored execution-bit patterns before rebinding.

In serial periodic Delaunay, size controls are uniform source-vertex scopes;
metric edits use exact interpolation ancestry and are committed only after
whole-orbit closure. `periodic_orbit_closure` and
`stage_periodic_topology_edit` are the explicit APIs for orbit-complete
periodic topology transitions.
Across such an edit, an entity that keeps its identity key (vertex ID, sorted
vertex IDs, or cell ID) keeps its lifted ID, and its quotient entity keeps its
quotient ID. Removed quotient IDs are retired. New lifted edges and faces and
new quotient entities take consecutive IDs from the lineage allocator
(`allocator_next_ids`) in canonical key order, so a native tetra mesh never
sees a retired identity again. An edit may change the star of one lifted copy
of a vertex orbit and leave the other copies alone. Every copy must still
carry its exact winding and image.

### Periodic quotient embedding proofs

`certify_global_embedding` proves exact degree one for closed affine 2D
periodic triangle quotients, including skew lattices; a folded map is refused
as invalid. For curved 3D periodic tetrahedra, the mapped route replays exact
reference-face maps under periodic actions, checks the closed oriented quotient
and local injectivity, and compares the mapped pullback volume with the lattice
covolume. A periodic restriction premise retains the source proof and exact
refinement transition, then certifies parent-volume partitions and boundary
subdivision; the certificate, including its premise, round-trips through the
model archive. Mapped restriction separately proves an exact common subcomplex.

Affine periodic quotients may be partially periodic or rotational: a
translational lattice of any rank up to the ambient dimension (for example, a
z-periodic channel in 3D or an x-periodic strip in 2D) or a commuting proper
`PeriodicIsometryGroup`, such as a quarter-turn wedge, including vertices on a
fixed rotation axis. The exact image frame enumerates group actions only along
periodic directions, every lifted triangle or tetrahedron is checked against
each overlapping image, and the nonperiodic directions are closed by the
quotient's oriented physical boundary. A mesh that wraps the quotient twice
overlaps its own image and is refused as violated.

For mapped lattice quotients and `PeriodicIsometryGroup` quotients whose
generators have exact identity linear parts, with an oriented physical boundary,
the exact contact route enumerates potentially overlapping images from outward cell
image bounds and proves their contacts on declared lifted strata. It uses exact
mapped facet and edge separation, Bernstein subdivision for disjoint mapped
images, or exact affine-piece contacts where applicable; unsupported contacts
remain unresolved. This includes the curved
periodic hexahedron–pyramid refinement and two-round coarsening lifecycle.
Mapped contact for nontranslational isometry groups remains unresolved by this
route; rotational affine quotients use the separate affine proof.

Quotient cells may be convex vertex-defined polyhedra, as produced by the
restricted-power polyhedral fill, and a single cell may span a whole period or
touch a fixed rotation axis. The quotient is then a cell complex rather than a
simplicial one: an edge may be a loop whose two ends lie in one vertex orbit,
and a face may traverse an edge twice (the folded cap at a rotation axis). The
boundary check therefore reads each boundary face's corners from its lifted
representative and requires every boundary vertex to join all of its
boundary edge ends (an edge plus its start or finish) into one cycle. Pinched
quotients, such as two columns touching along one edge, are left unresolved.

Reusable periodic image frames retain lifted-source roots, shifts, and group
actions for translational lattices and isometry groups. `PeriodicIsometryGroup`
admits exact screw generators whose finite linear-order power is a nonzero
translation; orientation-reversing generators such as glide reflections are
refused because their quotient cannot carry consistently oriented cells.
Generic periodic power preparation uses exact representability/refusal
semantics rather than an arbitrary image-count or work cap.

### Gmsh sizing, protection, generation, and remeshing

`ProximitySizeControl` lowers to Gmsh distance fields between its two exact
B-Rep scopes: the requested size is the local gap (sum of distances to both
walls) divided by `elements_per_gap`, clamped to the control's bounds and
combined with every other scalar request by minimum. With
`opposite_normals_only`, the closest chord must be normal to both scopes.
Compliance measures every edge against the exact CAD gap at its midpoint.

`BackgroundMetricControl` binds a `MeshMetricField` to every vertex of an
explicit affine simplex background mesh in the source coordinate contract and
lowers it to a Gmsh post-processing view. `ISOTROPIC` uses the smallest
directional size; `ANISOTROPIC` passes the full tensor and is the sole size
field for the BAMG surface algorithm (anisotropic volumes belong to
`MmgProvider`). Compliance reports every edge's metric length as Gmsh
interpolates the view.

`ProtectedFeature` scopes on B-Rep corners and curves (and bounded faces in
volumes) are certified present in the canonical mesh with measured CAD
deviation. Free B-Rep curves and points are embedded into the unique host face
or solid containing them; unprotected free entities are discarded.

`GmshOptions` selects `GmshSurfaceAlgorithm`/`GmshVolumeAlgorithm` (including
`HXT`), sets the positive provider-level `num_threads` for `General.NumThreads`
(default one), selects Netgen optimization, and sets
`GmshHighOrderOptimization` for geometry orders two through four. Multi-threaded
runs report nondeterministic runtime; deterministic specifications preflight-
require one thread, while nondeterministic specifications may request more.
Order-three and order-four simplex maps are
resampled exactly at the canonical Lagrange nodes with shared entity nodes.
Compliance records Gmsh's native `minSICN`/`minSIGE` element quality.

`SurfaceRemeshingSpec` on a `SurfaceModel` (or a `CellMesh` with an explicit
coordinate contract) classifies sharp features and boundary curves per
`SurfaceReconstructionControl`, reparametrizes the discrete patches, and
remeshes them. Compliance bounds the two-sided vertex deviation and requires the
Euler characteristic, component count, and boundary loops to be preserved.

GmshSession caches CAD imports by source owner, revision, and coordinate contract.
Cache misses export the supplied model to native BRep text and require an exact
`source_revision` round trip before any Gmsh import. Unscoped plans import the
private snapshot directly; scoped plans use per-definition exporter provenance
and Gmsh's explicit OCC fragment correspondence. Unresolved or many-to-one maps
refuse. Cache hits verify the snapshot digest; replacing the original path cannot
mutate the immutable model bound to a meshing plan.

## Interchange

`MeshArrayArtifact` is the neutral host interchange representation.
`export_mesh_array_artifact` and `import_cell_mesh(artifact)` preserve native
block names, per-degree persistent IDs, geometry-node/vertex ordering,
attributes and units, zones/labels, coordinate contracts, and source revisions.
Pass explicit geometry-node IDs to preserve non-vertex node identities.

External `export_cell_mesh` uses Phydrax's native mesh and surface codecs
(including OBJ, STL, OFF, PLY, VTU, legacy VTK, VTKHDF, CGNS/HDF5, Exodus II,
Gmsh MSH 4.1/2.2, OpenFOAM `polyMesh`, XDMF, and TetGen read support, alongside
native 3MF read/write and glTF 2.0 / GLB read/write for surfaces). Because
external formats cannot encode the full native contract, `export_cell_mesh`
requires `allow_lossy=True` and enumerates missing metadata and any codec-level
data losses; numerical fields are checked by reading the written representation.
A successful file write alone is not a lossless round trip.

Shared reference-node ordering lives in the discretization layer. External
connectivity order must be converted there rather than duplicated in solvers.

## Adaptation and optimization

```python
refined = phx.meshing.execute_mesh_adaptation(
    phx.meshing.prepare_mesh_adaptation(
        result,
        phx.meshing.MarkedMeshAdaptation(np.asarray(result.mesh.blocks[0].global_ids)),
        policy=phx.meshing.MeshAdaptationPolicy(
            phx.meshing.MeshAdaptationRoute.NATIVE_BISECTION
        ),
    )
)
values = refined.transfer.apply(result.mesh.coordinates[:, 0])
coarsened = phx.meshing.execute_mesh_adaptation(
    phx.meshing.prepare_mesh_adaptation(
        refined.target,
        phx.meshing.MarkedMeshAdaptation(
            (), refined.target.mesh.blocks[0].global_ids, hierarchy=refined.hierarchy
        ),
        policy=phx.meshing.MeshAdaptationPolicy(
            phx.meshing.MeshAdaptationRoute.NATIVE_BISECTION
        ),
    )
)
```

`prepare_mesh_adaptation(source, request, policy=...)` binds one typed request
to one certified `CellMeshingResult` under one explicit `MeshAdaptationRoute`;
`execute_mesh_adaptation` runs exactly that route and never falls back to
another. Requests are `MarkedMeshAdaptation` (cells to refine and to coarsen by
global ID, plus the `hierarchy` returned by the previous adaptation),
`MetricMeshAdaptation`, and `RelocationMeshAdaptation` (a `MeshMetricField`
bound to the source vertices). Routes:

- `NATIVE_BISECTION`: Maubach/Stevenson tagged-simplex bisection of triangle
  (newest-vertex bisection) and tetrahedron meshes. The initial refinement edge
  is the longest edge (ties by global IDs). A triangle labeling that violates
  the matching condition is rejected unless
  `BisectionCompatibility.UNIFORM_REFINEMENT` explicitly requests one barycentric
  compatibility refinement. An incompatible tetrahedral labeling under the
  default `REJECT` is instead relabeled as Arnold–Mukherjee–Pouly marked
  tetrahedra: every face marks its longest edge under the same strict global
  order, so neighbors agree on shared faces and the conformity closure of any
  conforming tetrahedral mesh terminates without the matching condition.
  Planar, mixed and flagged-planar marked tetrahedra are Maubach tags 2, 3 and
  1; adjacent and opposite ones carry tags 4 and 5, whose children are tag 2.
  The evidence then reports `initially_compatible=False` with
  `uniform_refinement_applied=False`, and the hierarchy persists the tags, so
  later refinement and coarsening continue the same forest (device bisection
  included). The barycentric subdivision is recorded in the
  `BisectionHierarchy` as a refinement level (each source cell, its exact block
  row, its (d+1)! children, and its created edge, face, and center vertices). The
  conformity closure is vectorized per iteration; coarsening removes complete
  bisection patches (Chen–Zhang vertex removal) and then every subdivision whose
  children are all marked and whose created vertices' stars are undone together
  (whole edge-connected components), restoring the recorded cell, edge, and face
  IDs, so a refine/coarsen round trip reproduces the source topology exactly,
  including an incompatible source. Restored incompatible cells carry tag 0;
  refining such a hierarchy subdivides all of them again under
  `UNIFORM_REFINEMENT` (device bisection does so at preparation) and rejects
  otherwise.
- `NATIVE_METRIC_2D`: planar triangle metric adaptation by edge split
  (metric length above sqrt(2)), collapse (below 1/sqrt(2); a collapse that
  removes or keeps a vertex born in the run must not create an edge above
  sqrt(2)), flip, and relocation, with deterministic independent-cavity
  selection. A flip is accepted when it raises the minimum quality of its two
  cells, or when it strictly lowers the quantized `|ln L|` deviation of its
  diagonal without lowering their quality pair; a relocation likewise when it
  raises its star's minimum quality or keeps it and strictly improves the
  worst-first quantized deviations of its edges. Neither rule creates vertices,
  so each phase terminates. A full pass that applies nothing outside the unit
  criterion is a stall. It first tries optimal-point collapse: both endpoints
  merge along an edge (or slide on the survivor's straight source curve)
  without creating an edge above `sqrt(2)`. The host tries a fixed seed lattice
  first. For identical current vertex-ball tensors with no callback, it also
  subdivides the remaining representable parameters using interval geometry
  and metric bounds. Other seed misses remain unresolved: ideal P1 bounds do
  not certify JAX execution, and callback ranges alone do not certify the
  executed locator and metric or guarantee progress. An accepted point retains
  its exact source stencil. The compiled device search also subdivides the
  remainder for nonperiodic interior stars with identical current tensors;
  curve, periodic, and nonconstant missed remainders remain unresolved.
  All merged-star cells and source stencils are rechecked, including periodic
  orphan retirement. If this does not improve
  the stall, an endpoint escape admits every collapse up to metric length 2,
  births included (the next split phase splits the long edges). An escape
  stands when the run reaches the unit criterion or a stall whose potential
  `(out-of-band edges, sum of floor(band excess of |ln L| / 2^-20))` is
  strictly lower; otherwise it rolls back to the escaped stall and tries the
  next escape, returning that stall if neither improves it. Host and device
  routes use this same ordering. Escaped stall potentials strictly decrease in the
  well-founded lexicographic order on pairs of natural numbers, so escapes are
  finitely many and no pass cap is needed. Orientation decisions use the
  policy's predicate mode; unresolved filtered signs reject the operation. The
  status is COMPLETE when the unit-mesh criterion holds, STALLED or
  NUMERICAL_STOP otherwise; a stalled `LocalMetricEvidence.stalled_edges`
  lists every remaining edge (one per quotient orbit) with its metric length
  and refusal reasons, for example
  `collapse=hysteresis+inadmissible;optimal=long;flip=invalid`
  (`hysteresis`: endpoint collapse exceeds the split threshold and its escape
  did not lower the stall potential; host `optimal=long`: the searched segments
  were excluded by bounds; `optimal=periodic`: an endpoint orbit is not simple,
  having several copies or a stabilizer, so optimal-point collapse is not
  attempted on the periodic quotient). `RelocationMeshAdaptation` moves vertices
  only. An unprotected, nonperiodic, single-region Cartesian rectangle in a
  graded scalar metric with both topology operations and relocation enabled can
  instead be retessellated in one native transaction (`phx_mc_metric_adapt_2d_box`),
  spacing boundary walls by integrated metric length, relaxing interior and wall
  sites, repairing edge lengths and triangle quality without widening the strict
  `[1/sqrt(2), sqrt(2)]` band, and recording exact source-bound dyadic transfer
  stencils and positive-area cell ancestry (verified on both rounded and exact
  lifted coordinates). A refusal leaves the original mesh available for local
  operations. `LocalMetricEvidence.retriangulations` records committed
  transactions (zero on local-only and no-op runs) and enters `evidence_id`
  only when positive, preserving existing local-only and no-op fingerprints.
  This native box route executes sequentially and returns bit-identical mesh
  and evidence identities across worker requests (`PHX_MESHCORE_THREADS`).
- `DEVICE_BISECTION`: the marked bisection request executed as compiled
  fixed-capacity device passes (below); it commits the meshes, IDs, lineage,
  and hierarchy of `NATIVE_BISECTION` byte for byte. The device passes coarsen
  bisection families; the commit then removes the recorded barycentric
  subdivisions they expose by the host rule.
- `DEVICE_METRIC_2D`: the planar metric and relocation requests executed as
  compiled device passes with FILTERED_DEVICE predicates (below).
- `MMG`, `OMEGA_H`: the configured provider's metric adaptation; the lineage
  records every entity as created/deleted and no vertex stencil is claimed. With
  an `association_transfer` the providers re-derive the B-Rep associations on the
  adapted target (see below); without one Mmg records the dropped associations as
  an adapter loss and Omega_h rejects the source.
- `HP`: tensor-product h-refinement or coarsening of a `FiniteElementHPEpoch`,
  with lineage projected by `project_hp_lineage`. Accepted conforming results
  retain compact source topology, geometry, current field specifications and
  marked-request data for independent archive replay. Restore reconstructs
  prepared field/trace owners and verifies the replayed transition before
  exposing field transfer or continuing with complete-sibling coarsening.
  It does not serialize callbacks, retain the prepared source epoch, or infer
  historical degree offsets from clamped element degrees. Hanging-interface
  epochs retain their own trace constraints when archived as epochs; exporting
  a nonconforming `CellMesh` through the general meshing route still requires
  that route's audit and is not silently treated as conforming.

### Embedded-surface metric adaptation

`NATIVE_METRIC_SURFACE` adapts triangular two-dimensional meshes embedded in
three-space using the retained source-chart UV coordinates. It pulls the full
ambient SPD tensor back as `J.T @ M @ J`; anisotropy is never reduced to a scalar
size. The route reuses the native local split, collapse, flip, and relocation
operations, evaluating proposal vertices on the fixed source chart. Regular
periodic UV seams use an exact quotient so every lifted edit is staged as one
orbit; a singular periodic direction, such as the polar axis of a sphere chart,
is instead a chart cut whose seam edges are protected. On a B-Rep source chart
the cut and its vertices are fixed. On an implicit sphere the poles are
collapsed chart points: every UV copy of a pole is one physical vertex. The
copies stay fixed, but the ring vertices around them are free, and collapses
and flips check the link condition on the physical surface, where all copies
are one vertex. The exact pullback is rank one at a pole (the azimuth stretch
`R sin(polar)` vanishes), so there the azimuth axis lies on the pole's tangent
plane, aligned with the copy's own azimuth, with its stretch floored at
`R eps**0.25`; the azimuth/polar eigenvalue ratio thus stays at least
`sqrt(eps)`, the smallest a binary64 eigendecomposition still resolves. Split
and relocation points on such a source take the exact pullback at their own
chart point of the physical metric interpolated over their source location.
Every target vertex keeps an exact chart point on the source face shared by its
parent cells, so a split of a source-cell interface stays on that exact edge.

For an analytic implicit source, every cell must retain an unambiguous lift in
each declared periodic chart direction: at least two corners are regular, and
their exact coordinate span is strictly less than half the declared period.
Explicitly collapsed boundary corners do not constrain that span. Split,
collapse, flip, and relocation candidates are admitted only when conservative
rounding enclosures prove the condition; an uncertain candidate is refused.
Publication rechecks the synchronized exact source-stencil charts before any
continuation or final certification. This does not replace the independent
geometry, embedding, fidelity, or transfer checks. Planar and other periodic
routes do not acquire this implicit-chart constraint.

If ordinary edits stall with short edges and relocation is enabled, the implicit
route can also backtrack a free singleton-orbit vertex away from a neighbor.
The move must strictly reduce the number of out-of-band edges and pass the same
chart, orientation, and exact source-support checks; a quality decrease alone
does not count as convergence. The final publication and certification checks
remain unchanged.
The source must retain either `SurfaceSourceCharts` for a `MeshingDomain` or an
analytic implicit `SourceBoundaryChartWitness` together with its authoring
profile and `ImplicitAssociationTransfer`. Target cells retain exact chart
coordinates and source-cell reference maps. A cell that crosses a source chart
or implicit root cell without a witnessed transition is refused. Target geometry
is reconstructed under the retained source-fidelity displacement bound and an
endpoint continuity check; target charts and source associations are rebound
before certification.
Local UV carriers must canonically round their exact source stencils before
publication. Where a B-Rep target vertex belongs to a shared source face, the
published chart instead uses the explicit exact face-restricted stencil; source
edge restrictions use exact orthogonal projection. Periodic chart copies are
synchronized by their exact source weights. The final published physical tensor
is pulled back at the published chart points and measured again on the final
unprotected edges, using periodic quotient representatives. If publication
changes an unmet local state, the local engine continues from that state with
the original source bindings. Numerical cycle detection retains one checkpoint,
not a growing history of mesh-sized snapshots. A detected cycle reports
`NUMERICAL_STOP`; it proves neither exact-source equality nor infeasibility.
`COMPLETE`, `STALLED`, and `NUMERICAL_STOP` remain distinct; an unresolved
predicate or an unmet unit-mesh criterion is not reported as success, including
when both topology operations and relocation are disabled.

Protected scopes (including periodic boundaries) are never split, moved, or
removed; marks whose closure would split them are rejected and reported, with
status PARTIAL. Patches, zones, and labels are inherited through the lineage.
`MeshAdaptationResult` carries the certified target, `CellMeshTransition`,
complete `MeshLineage`, `VertexInterpolationStencil`, sparse P1
`FiniteElementTopologyTransfer`, route evidence (`BisectionEvidence`,
`LocalMetricEvidence`, or the provider result), compliance, and an optional
`MeshDistributionTransition`. `VertexInterpolationStencil.apply` resolves source
IDs once and applies one sparse gather; `as_transfer` certifies linear
reproduction and conservation claims. A `FiniteElementTopologyTransaction`
consumes the `MeshAdaptationResult`; rejection preserves the accepted state.
Unknown parentage remains unknown, never guessed from new positions; B-Rep
associations are re-derived by classification, not inherited.

When the input retains a computed source `certification`, native bisection and planar metric transitions rebuild and revalidate that acceptance on the target. Exact cell maps bind inherited geometry, regions are assigned from actual lineage, and chart/feature witnesses are carried only where source ancestry is known; a missing or ambiguous source map refuses the transition instead of retaining a stale witness or inventing a parent. Source domain, revision, and organization objects remain attached to an accepted target. Audit-only inputs keep the audit-only contract.

Layer-curving evidence is also endpoint-bound. A transition without the layer
owner’s exact source-chart rebinding refuses rather than dropping the evidence
or copying stale projection and layer-column records.

A material chain starts only from an explicitly authored accepted configuration
using `declare_material_reference` and
`MaterialReferencePolicy.ACCEPTED_CONFIGURATION`. Pass that declaration as
`material_reference=` to `prepare_mesh_adaptation` to seed a new chain. Preparation
revalidates its mesh, geometry, coverage, source map, material rows, and frame;
the declaration participates in the prepared identity. Do not supply a new seed
alongside a prior transition that already retains a reference or chain.

`material_source_map_from_cell_association` constructs the source-map capability
from a complete, uniquely resolved volume-cell `REGION` association and certified
domain coverage. CAD, PLC, mapped-root, and compartment identities remain distinct
from the coverage's material-region identifiers. The helper does not declare a
material reference or infer one from proximity.
For a mapped descendant with an intermediate chart parent, supply the actual
parent mesh and geometry as `chart_parent=(parent_mesh, parent_geometry)` to
this helper and to `declare_material_reference`. They independently reprove
coverage; a certificate ID or matching source label cannot replace the parent
geometry. The parent is an operation input, not an added coordinate-history
field. Material transfer and restore likewise accept explicit endpoint chart
parents when the authored material reference is not that immediate parent.

An Eulerian overlap, vertex stencil, or new physical proximity does not establish
material identity; without an explicit reference the adaptation leaves the
material chain absent. Eulerian common-root overlap requires both endpoint maps
to be exact restrictions of the same physical root map. Material-reference
overlap instead retains separate reference, source-physical, and target-physical
Jacobian measures; these are not interchangeable with physical intersections.

For continuation, pass the exact accepted `CellMeshTransition` as
`prior_transition=` to `prepare_mesh_adaptation`. Its target must be the current
source result and geometry. Renewal uses the last deformation's exact material
charts (or the declared reference's identity charts for a seed), fresh endpoint
coverage, and target-bound region/occurrence rows to build a new paired-Jacobian
map. Exact nested coarsening composes the full chart expressions; stale or
incomplete ancestry refuses rather than reusing old overlap evidence.

`FiniteElementFieldTransferSemantics` selects the transfer independently for
each accepted field. Material-following extensive content uses a reusable
`MaterialChainSchedule` and exponent-scaled `material_chain_apply` action;
Eulerian averages use physical common-refinement overlap; compatible nested
forms keep their exact reference-map and Piola transfer; and explicitly
nonconservative fields use a vertex stencil or their declared interpolation
action. Configure `material_field_transfer`, `eulerian_field_transfer`,
`nested_field_transfer`, and `nonconservative_field_transfer` independently on
`FiniteElementTopologyTransaction`. If one required action or its coverage is
missing, the accepted state remains unchanged for the whole transition; other
fields are not zero-filled or silently switched to another route.

Compatible nested and partitioned-coarsening transfers share one bounded,
operation-local native host cache for exact reference moments. Reuse requires
the complete ordered maps, pieces, orientation transforms, element owners, and
integration policy. Global cell ownership and sparse assembly remain outside
the cache. Cached numerical evidence is read-only; an evicted or oversized
entry is recomputed normally, never turned into scientific refusal.

Owner-local nested P0 transfer consumes the many-to-many `MeshLineage`, not one
representative source cell per target. Refinement assigns the target's physical
measure to each nested overlap; coarsening sums child content using each child's
exact physical measure and divides by the restored parent's measure. Both source
and target coverage must be exact. This rule applies only to declared
conservative cell averages; higher-order and form fields retain their own
nested/projection actions.

`material_csr_rows` is an explicit, policy-bounded material-action view; ordinary
Eulerian remap keeps its own physical-overlap CSR. `MappedNestedRemapEvidence`
binds a physical coverage report to an exact geometry-transition witness, while
`MappedSurfaceChartRemapEvidence` retains chart deformation, carried contents,
target measures, and coverage. `rational_geometry_lift` builds a
`CellGeometrySpec` from exact parent-relative rational CSR coordinate actions;
the binary64 coordinates are only the checked execution representatives.

Periodic bisection can be restricted to a selected orbit by binding a
`PeriodicRefinementEdgeLock` with `prepare_periodic_refinement_edge_lock` and
passing it on `MarkedMeshAdaptation(periodic_edge_lock=...)`. The selected edge
and its mate are split as one operation; orbit, winding, and lifted endpoint
identity are checked before the target is certified.

Surface-material charts coarsen only when exact ancestry preserves their source
root and piece. Source-boundary chart pieces compose through exact fine-to-parent
reference maps. When a restored parent entity is covered by its children's
pieces of one source chart, the pieces must agree on one exact affine parent
chart and are published as that single row; missing or ambiguous lineage refuses
rather than merging source chart, entity, or occurrence identities.

Source-boundary chart witnesses retain exact rational reference/source-parameter
tokens; their float arrays are checked realizations, not ancestry authority.
Polyhedral volume faces bind actual target triangle vertex IDs in the standard
two-dimensional face chart. Identity-lineage renewal carries those rows forward
and revalidates the canonical target triangulation; changed IDs without an exact
face/vertex map refuse.

For a planar target face whose complete coordinate map is bilinear, an exact
face-image witness may instead retain physical overlap pieces separately for
each original source entity, occurrence, and oriented material side. Each
target support is the pullback of its exact physical piece through the bound
whole-face map; it is not an affine reference triangle. Acceptance replays
the regular face-image theorem and the complete, disjoint source and target
partitions. Zero exact set distance does not assert zero error in any rounded
binary64 realization of those physical pieces.

`TargetMatrixOptimizationPlan` and `optimize_cell_mesh` optimize fixed-topology
triangle, tetrahedron, quadrilateral, hexahedron, prism, pyramid, and polygon corner
Jacobians, plus the face-centroid star simplices of polyhedra, against
target matrices with `phydrax.optim.minimize` (`ProjectedLBFGS` by default,
`NewtonTrustRegion` optionally). `MeshQualityObjective` selects the generalized
Knupp shape measure, shape plus size, metric alignment with a `MeshMetricField`,
or the Frobenius Gram-determinant energy; every objective rejects inverted
corners. Fixed vertices are eliminated from the parameters and stay
bit-identical; coordinate boxes are enforced by projection. Inverted input runs
the explicit Escobar untangling stages of `MeshUntanglingPolicy`; a stage is
accepted only when the inversion count reaches zero, the audit passes, and its
minimization converged. The optimized iterate is checked for inversions and
audited independently of the native termination status, and non-convergence is
never reported as optimized: a valid iterate is `OPTIMIZED` only when the
minimization converged, `VALID_NONCONVERGED` (accepted, certified) when it did
not and the plan sets `accept_valid_nonconverged=True` (which also admits
non-converged untangling stages), and `NONCONVERGED` (not accepted) otherwise.
`MeshOptimizationResult.result` is present exactly when `accepted`; every other
status returns the unmodified coordinates, and
`MeshOptimizationResult.minimization` carries the native termination evidence,
including the rejected iterate. `optimize_cell_geometry_coordinates` runs the
same route for user-defined high-order objectives; `length_scale=` makes its
parameters the free-row displacements in units of that length. The objective
must encode the required curved-element validity, and
`CellGeometryOptimizationResult` reports `optimizer_status`/`converged` for the
caller's explicit acceptance decision.
Derivatives of numerical objectives do not differentiate topology changes or
host-side acceptance.

`MeshMotionMonitor` assesses a moved fixed-topology coordinate proposal against its
reference mesh: the certified Bernstein lower bound of every cell Jacobian relative to
the reference certificate, per-cell mean-ratio degradation, displacement in units of
the smallest reference cell, and the caller's boundary residual.
`MeshMotionMonitorPolicy` thresholds yield a deterministic `MeshMotionDecision`
(`ACCEPT_MOTION`, `RELOCATE`, `REMESH`, or `REJECT`); uncertified cells always request
relocation first because an inverted mesh cannot seed a remesh.
`advance_mesh_motion` certifies accepted motion, relocates or untangles the free
vertices through `optimize_cell_mesh` toward the reference shapes on any crossing
(bounded by `MeshMotionMonitorPolicy.relocation_termination`; a relocation that
does not converge fails unless `accept_valid_nonconverged_relocation=True` admits
its valid iterate), and
escalates a still-failing proposal to a `MetricMeshAdaptation` (default metric: the
isotropic reference cell size) through the explicit `MeshAdaptationPolicy` route;
without a policy the advance returns the unexecuted request (candidate mesh and
`remesh_metric`, `accepted` false). The returned `MeshMotionAdvance` carries every
assessment and, for executed remeshes, the `CellMeshTransition` and adaptation
transfer consumed by the solver transaction.

Each `MeshMotionAdvance` binds its exact `source_mesh_id` and `source_result_id`
and retains the source-to-motion `CellGeometryTransition`; a remesh additionally
retains its motion-candidate-to-target `CellMeshTransition`. The vertex-coordinate
proposal cannot define new high-order control points, so non-P1 source maps are
rejected rather than silently replaced with affine geometry.
Passing `prior_transition=` to `advance_mesh_motion` requires its target to be the
exact source result. When it carries a material reference, the advance retains a
source-to-motion `material_transition`; an executed remesh keeps the distinct
motion-candidate-to-target transition and continues the same reference. Neither
stage infers material identity from the moved coordinates.

When the input retains a computed source certification, an accepted fixed-topology
move requires a fresh target-bound report: its original domain and revision,
regions, and any retained geometry-fidelity, source-coverage, and global-embedding
claims are checked against the moved geometry. A boundary move that no longer
satisfies those claims is rejected with its failed report; the immutable accepted
result remains available for retry. Audit-only results keep the monitor/audit
contract without acquiring source claims.

For an authored `NativePlanarSource`, `NativePlanarMotionSource(source,
translation)` derives a new source revision by translating its region and
embedded strata while retaining their authored numeric identities.
`advance_mesh_motion(..., source_transition=transition)` requires the entire
coordinate proposal to equal the same binary64 translation of the predecessor
mesh. It rebuilds the source domain, associations, protected scopes and
point/curve fidelity witnesses for the successor and certifies the target against
those actual sources. The accepted advance retains `source_transition`; use
its `successor` as the source for the next epoch only after committing the
advance. Omitting this authority retains the fixed-source checks above; a stale
source or noncommuting proposal is rejected. This route does not authorize
arbitrary deformations or source witness types outside planar point and curve
charts.

On periodic owner-local views, `advance_owner_local_mesh_motion` certifies each
rank's resident patch (owned cells plus one face halo). That patch is legitimately
pinched where its halo ends, and an owned vertex may still lack cells that only
touch it. The certification
therefore declares an owned-star `manifold_scope` (`CellMeshManifoldScope`): every
owner checks vertex and edge manifoldness on the complete stars of its own
vertices. The other owners send it the non-resident star cells by stable ID.
Halo vertices belong to their owners' scopes. The audit report records the scope
(`audit.manifold_scope`): the checked vertex IDs and the supplied star cells. The
accepted owner-local `MeshMotionAdvance` returns it as `local_manifold_scope`. All
other audit checks still apply to the whole resident patch.

An adapted mesh reaches a running coupled problem only through one accepted
cross-owner rebind (`phx.lifecycle.CompositionRebind`). A certified conservative
`FiniteElementTopologyTransfer` (the adaptation transfer, or
`vertex_interpolation_transfer` with P1 coordinates and basis integrals) becomes a
topology-epoch transition with `transfer.epoch_transition(source_field,
target_field, source_epoch, target_epoch, source_measures, target_measures)`; its
claims come from the transfer's own certification. The transition's
`composition_transport(source_entry, target_entry)` reports the conserved content
and succeeds only if the staged field is the transfer image, so observations,
factorizations, and interface routes bound to the old topology must be
reprepared or the rebind refuses them (see the lifecycle section of the
numerical interoperability guide and `examples/adaptive_fe_fv_rebind.py`).

## Device adaptation epochs

```python
import jax.numpy as jnp


def near(mesh, center, radius):
    centroids = jnp.mean(mesh.coordinates[mesh.cells], axis=1)
    return jnp.linalg.norm(centroids - jnp.asarray(center), axis=1) < radius


policy = phx.meshing.MeshAdaptationPolicy(
    phx.meshing.MeshAdaptationRoute.DEVICE_BISECTION,
    device_policy=phx.discretization.AdaptiveSimplexPolicy(
        vertex_capacity=1 << 12, cell_capacity=1 << 13
    ),
)
prepared = phx.meshing.prepare_adaptive_simplex(result, policy=policy)
layout, state = prepared.layout, prepared.state
for center in ((0.2, 0.2), (0.25, 0.25), (0.3, 0.3), (0.35, 0.35)):
    marks = near(state.mesh, center, 0.3) & state.mesh.cell_active
    state = phx.discretization.refine_adaptive_simplex(layout, state, marks).state
    coarse = ~near(state.mesh, center, 0.45) & state.mesh.cell_active
    state = phx.discretization.coarsen_adaptive_simplex(layout, state, coarse).state
adapted = phx.meshing.commit_adaptive_simplex(prepared, state)
assert adapted.target.audit.passed
```

`prepare_adaptive_simplex(source, policy=..., hierarchy=None)` validates one
certified triangle or tetrahedron source on the host, computes the same
Maubach labels as `NATIVE_BISECTION` (or binds the supplied
`BisectionHierarchy`), resolves protection and organization classes, and pads
the epoch into an `AdaptiveSimplexState` of the policy's capacity bucket.
`AdaptiveSimplexLayout` is the static compile identity (dimension, ambient
dimension, vertex/cell/protected-edge capacities, closure and coarsening
bounds, precision); the source topology never enters it, so every epoch and
cycle in one bucket reuses one executable per entry point.

The state's `MaskedSimplexMesh` is the solver-visible layout: vertex and cell
slots with activity masks, positively oriented cell rows, and packed sibling
half-facets. Slot order equals global-ID order and slots are never reused inside
an epoch. The compiled closure repeatedly bisects selected cells and cells
forced by split edges in a `lax.while_loop` until conformity is reached or a
real refusal occurs; `closure_iterations` records actual work and is not a
limit. Marks whose own closure would split a protected edge are found by one
reverse-reachability fixed point over the union closure and rejected, as on the
host. Coarsening likewise removes every unprotected bisection vertex whose star
is exactly the marked, class-uniform children of its bisections, restores the
parents under their original IDs, and continues to its natural fixed point.
Every call records its `AdaptiveSimplexStatus` flags in
`AdaptiveSimplexState.status_flags`, which accumulate over the prepared epoch.

Capacity overflow is a transient execution request: the host wrapper grows the
private layout to the reported vertex and cell requirements, resizes the
unchanged accepted state, and retries the identical update. Capacity requests
are not recorded as epoch status flags. Protected conflicts and certified
invalid geometry are terminal scientific failures: the call rolls back every
mesh, topology, and numerical array but records its terminal flags, and later
refine or coarsen calls on that state are refused with zero operation counts.
Children are checked with FILTERED_DEVICE orientation predicates; unresolved
signs set `NEEDS_HOST_RESOLUTION`, which remains applied for exact host
orientation certification at commit.

`commit_adaptive_simplex(prepared, state)` performs one device-to-host transfer
and decides acceptance from the cumulative scientific flags: protected conflict
raises `MeshingFailure` (INVALID_SPECIFICATION), invalid geometry is rejected
(QUALITY_REJECTED), and `NEEDS_HOST_RESOLUTION` requires every committed cell
to be certified POSITIVE by exact host orientation predicates. Capacity
overflow and closure/coarsening iteration counts are not terminal limits.
Coarsening that leaves marked families ineligible is reported as a valid
partial result, not a numerical stop. An accepted epoch runs the host edit
assembly: canonical `CellMesh`, organization inherited by exact IDs,
certification, `CellMeshTransition`, complete `MeshLineage`, sparse P1
transfer, `BisectionEvidence`, and the next `BisectionHierarchy`, returned as
the `MeshAdaptationResult` the solver transaction consumes. Cell lineage
follows bisection-tree containment, so cells coarsened and re-created inside one
epoch still relate to their source cells. The next epoch is prepared from
`adapted.target` and `adapted.hierarchy`; with explicit capacities it reuses
the compiled entry points. `execute_mesh_adaptation` with the
`DEVICE_BISECTION` route runs one refine-then-coarsen epoch of a
`MarkedMeshAdaptation` and commits it.

Multi-device epochs: `partition_adaptive_simplex(prepared)` splits the epoch by
the policy's `MeshDistribution` (space-filling-curve, graph, or provider
ownership) into stacked per-part states on an `AdaptiveSimplexParts` device
mesh. `refine_adaptive_simplex_parts` refines each part's owned cells inside
one `shard_map`; every closure round all-gathers the candidate refinement edges
and selected cell IDs, so shared-boundary splits select the neighbor part's
cells until the global fixed point and new IDs are global ranks, independent of
`commit_partitioned_adaptive_simplex` returns a `PartitionedAdaptiveSimplexResult`
of owner-local source/target meshes, exact lineage/stencils, cell measures,
owner ranks, and restart state; it does not gather a global candidate mesh or
produce a global `MeshAdaptationResult`. The collective commit validates every
part before publishing the result. Periodic source meshes are refused until an
exact quotient and whole-orbit closure witness is available.

The `DEVICE_METRIC_2D` route runs split, collapse, flip, and relocation passes of
the planar metric adaptation as compiled fixed-capacity device passes: fixed-width
cavities, a deterministic independent set of non-overlapping cavities per round,
and FILTERED_DEVICE orientation predicates. An operation whose predicate is
unresolved is never applied and the pass reports `NEEDS_HOST_RESOLUTION`; there
is no host callback inside the passes. The commit reuses the host metric edit
assembly, so the result carries the same lineage kinds and vertex stencil as
`NATIVE_METRIC_2D`. The collapse length admission and the stall escape with its
potential are the host route's; the compiled loop carries the escaped stall's
state and restores it when the next stall does not lower the potential.

`prepare_device_metric_adaptation(source, request, policy=...)` binds a
`MetricMeshAdaptation` or `RelocationMeshAdaptation` to a `DeviceMetricState`
of the policy's capacity bucket; `adapt_device_metric(layout, state)` runs up to
`maximum_passes` passes in one compiled executable per `DeviceMetricLayout` and
returns a `DeviceMetricReport` (`AdaptiveSimplexStatus` flags, operation and
rejection counts, unit-mesh measurements); capacity overflow restores the
exact accepted arrays, grows the required static workspace at a host barrier,
and retries the same operation. Invalid geometry is terminal and refuses
later calls on that state.
Nonfinite or nonpositive measured metric lengths and nonfinite collapse scores
pause for host numerical resolution; affected numerical-failure epochs or
periodic orbit transactions roll back without mutating the caller's state.
Filtered geometric uncertainty remains separately resolvable.
`commit_device_metric_adaptation` applies the same acceptance as
`commit_adaptive_simplex` (terminal flags raise; filtered geometric
`NEEDS_HOST_RESOLUTION` is resolved by exact host orientation of committed
cells), performs one transfer, and returns the `MeshAdaptationResult` with `DeviceMetricEvidence`; a
run that applied nothing is UNCHANGED, with convergence or stall in the
evidence (as for `NATIVE_METRIC_2D`).

`NATIVE_METRIC_3D` performs SPD-metric tetrahedral split, collapse, flip,
ring-reconnection, and relocation edits in one native adaptation loop
(`TetMesh3D.metric_adapt`). Every edit strictly decreases the termination
objective; when no edit applies, the loop enables in turn boundary relocation,
collapses that move their survivor on its source carrier, deeper relocation
searches, joint moves of both ends of an out-of-band edge, and boundary
tangents. With relocation enabled, the native loop reports STALLED only
after exhausting the enabled searches on one unchanged mesh generation.
If an edit invalidates an earlier sweep, the loop requeues the live mesh
before reporting residual edges.
On an authored Cartesian face with a rounded-image source chart, shallow
boundary relocation tries the current wall ring's mean first. A candidate
at that target still needs the same source carrier, transported metric, and
transaction checks. Seam and deeper searches retain their existing order.
After the ordinary searches exhaust or an edited mesh first meets the
requested band, a closed-cavity search improves aggregate metric shape
without changing vertex coordinates, constrained facets, or protected
edges. New edges must meet the strict unit band and any stricter requested
completion lower bound.
Admitted replacements retain source-cell ancestry. If the band is not yet
met, they reopen the ordinary searches rather than confer completion.
When an edited mesh meets the band and relocation is enabled, a separate
interior sweep improves mean cell shape using exact source carriers. It
revisits changed stars until no improving move preserves those bounds.
It does not move boundary vertices or vertices incident to a protected edge.
The route returns the exact dyadic source stencils, source-cell lineage, and
`TetraMetricEvidence` measured on the final mesh. A periodic lift is adapted
by the host phase schedule until native periodic local commits exist.

An unprotected, single-block Cartesian box can instead be rebuilt in one
transaction. For one varying diagonal metric component and two constant
tangential components, the route integrates the transported metric along
columns. For graded scalar refinement and coarsening, it spaces sites along the
twelve seams by metric length and relaxes interior, face, and seam sites within
their respective strata. It corrects edge lengths and tetrahedron shapes through
local-first augmented-Lagrangian L-BFGS repair; a local change of connectivity
must retain its oriented interface and the boundary of each wall patch. The
scalar proposal checks mean-ratio quality of at least 0.60 after snapping. Both
routes remeasure the strict band on the actual source-bound vertices. Each new
cell records positive-volume source intersections; an edge or face contact alone
is not a parent. Rounded mesh geometry and exact stencil geometry are checked
separately when they disagree. A refusal leaves the original mesh available for
local adaptation. The `retriangulations` evidence counter counts committed
transactions, not cells. Its stored value is zero on local-only and no-op
routes. Only a positive count enters the fingerprint; unchanged local evidence
retains its ID. Both box retessellation routes and native physical gradation
execute sequentially and produce bit-identical mesh and evidence identities
across worker requests (`PHX_MESHCORE_THREADS`).

On CPU, physical gradation of an exactly diagonal binary64 tensor can fold
its candidates in the coordinate basis. The ordered square-root products
are retained; a componentwise maximum is not rounding-equivalent. Growth,
bounds decisions and the terminal certificate use the dense spectral program.

For an audited single-region affine tetrahedral source without additional
constraints, native metric measurements can establish an unchanged result
before mutable edit state is allocated. This requires the strict unit band
on every edge. The measured extrema both decide admission and appear in the
evidence, so no protection or violation masks are needed. A relaxed
completion length does not widen this initial check.

Host preparation gathers and sorts fixed-width entity keys by row without
changing entity order. Variable-width polyhedral faces keep trailing padding.
One-block cell classes need no cell-ID join, and absent facet memberships
leave every facet in the same class.
Vertex metric tensors use a direct copy when source vertex IDs already match
the metric scope order; differently ordered IDs still require an exact join.
For scalar physical gradation, satisfying the growth bound on every edge
skips the relaxation queue; the final measured violation is still reported.
Tetrahedral preparation retains the constrained source facets and their
group IDs rather than a second lookup table of every face ID and class.
Lineage lookup matches a full simplex support by sorted global vertex IDs.
Smaller supports still retain every source entity that contains them.

`MetricMeshAdaptation(metric, accepted_minimum_length=...)` declares the
smallest metric edge length a `NATIVE_METRIC_3D` request accepts as complete.
The default `None` is the unit band `[1/sqrt(2), sqrt(2)]`. A smaller value in
`(0, 1/sqrt(2))` widens only the completion criterion: every edit phase still
targets the unit band, the schedule stops at the first pass whose measured
edges all lie in `[accepted_minimum_length, sqrt(2)]`, and
`TetraMetricEvidence` counts unmet edges against that accepted band while
reporting the measured minimum and maximum lengths unchanged. The value enters
`request_id` only when declared, so default requests keep their identities.
Geometry validity, source fidelity, and embedding certification are not
relaxed. Every other route refuses a declared value.

Tetrahedral relocation rounds located source barycentric weights to dyadic
weights, retaining their exact source image and binary64 carrier. If a P1 map
has authored rational vertices, split and relocation carriers round the
exact stencil images, not images of the already-rounded coordinates. Boundary
vertices remain on their source facet or segment; source corners stay pinned.
A collapse may relocate its survivor while replacing both endpoint stars.
Its smallest-enclosing-ball goal uses a finite support search (at most four
support points in three dimensions), not a capped iterative approximation.
The native owner rechecks every affected cell and every retained or replaced
facet and segment at the new carrier before committing atomically.
Moved surviving vertex IDs retain relocation lineage and the exact source
stencil; collapsed source-vertex ancestry remains explicit after the move.
The in-place collapse screen distinguishes a newly created long edge from an
unchanged survivor spoke. An unchanged spoke cancels in the band comparison
but is still measured and reported on the result.
Within one directed star, collapse reuses its invariant pre-edit objective and
identical rejected numerical variants. Source-stencil checks and native
admission remain independent; this does not retain proposals across changed stars.
A stationary, witness-free boundary survivor or a witness-free exterior
facet relocation can use a local commit when its exact stencil image and its
correctly rounded binary64 point both lie inside one declared axis-aligned
source facet group. The rounding displacement must avoid the group rim and
source segments. Crossing an internal triangle edge without a source feature
is allowed.

For an ordinary binary64-exact source, a seam shared by two exterior
Cartesian facet groups uses immutable source segments derived from their
shared source edges. These segments do not add live constraints or protection.
An unambiguous seam vertex can relocate within the same seam chart using a
segment witness reconstructed from its dyadic stencil, including when the
exact point rounds to a different binary64 value. The native commit still
checks the witness, the affected facets, and positive cell orientation.
Oblique and authored rational geometry keep their existing admission paths.
Edge worksets use persistent endpoint IDs for measurement and tie-breaking.
Proposed edits and final band evidence measure in the same endpoint order,
including when only one endpoint moves or a split introduces a new one.
Persistent split parents, not storage slots, order fresh cell and facet IDs.
After binding the input, a mesh already within both the requested band and
the enabled topology triggers completes without building edit worksets.
The native adapter may skip an exhausted deep relocation search only while
its stage, ordered incident cells, carrier revisions, and source chart remain
unchanged. Reuse is bounded per adaptation call and never skips a candidate
that reached the native edit checks.
For an adaptive implicit volume, a nonnested metric edit proposes root-chart
ancestry from the actual oriented target boundary. The candidate ancestry is
not a certificate: source fidelity, coverage, and embedding are checked again.
Nonperiodic relocation reuses stage-specific local proposals only while their
closed stars are unchanged; moved stars invalidate the affected entries.
With topology enabled, nonperiodic relocation yields only after the canonical
collapse phase actually admits a collapse. A host proposal or native refusal
does not preempt the remaining relocation workset.
Internal remaining-work continuation binds authenticated checkpoint state and
actual prior counters and passes. Refusal evidence adds only the current native
handle's observed increment to recorded history; it never resets or restamps
native counters. Worksets are rebuilt, not represented as restored Python
generators. This does not add a public partial-native-state archive API.
The relocation search compares admissible coarse and fine dyadic carriers by
the same band-first objective; if the coarse search exhausts its moves, a
finite finer-grid search can find a descent that coarse quantization missed.
Source-cell location uses precomputed exact affine coefficients. Unchanged
incidence and boundary controls are reused only after the corresponding native
snapshot banks agree, and moved vertices invalidate their incident edge metrics.

Coupled relocation exhausts the existing pair/source-carrier search before
considering a neighbor patch. For nonperiodic meshes, an audited local
infeasibility ray can identify omitted adjacent blockers through its metric rows.
Eligibility uses the aggregate omitted-coordinate action, not an individual dual
coefficient. Its infinity norm must exceed the owning audit's reported
stationarity residual in the same ray units; metric-ray normalization is accounted
for before comparison. Unresolved numerical-scale actions do not become unit
movement directions, and no separate cutoff or relaxed audit tolerance is used.
Eligible neighbors form an operation-local frontier keyed by explicit vertex
identity. The next vertex enters in deterministic target-ID order, and the model
is recomputed after that single strict enlargement. Unconsumed candidates retain
their prior audited justification while the physical/source state is unchanged;
only another audited infeasible model can add or refresh them. Quantization or
native refusal cannot invent neighbors or erase the remaining frontier. Search
stops immediately on native admission. Selected carriers remain unchanged and each
new vertex uses one validated direction-preferred carrier. Source rows and
native-refusal rows never select
metric neighbors. Only one such closure per violating edge is retained, without
recursion or Cartesian carrier expansion. Existing resource admission checks each
enlarged model before dense allocation or solving; a resource refusal propagates
its actual demand rather than becoming STALLED or success. Quantization, the
severity-multiset objective, and native source checks remain unchanged. Periodic
meshes retain their pair/orbit route; local infeasibility is not global
impossibility.

The production coupled route explicitly composes the dense method's KKT dimension
ceiling as `isqrt(materialization.max_entries)` using the same materialization
policy instance. Entry, array-byte, workspace, and factorization limits still
apply independently. Global optimizer defaults and caller-supplied explicit
dimension limits are not rewritten. This computational admission has its own
policy identity; termination, regularization, and scientific acceptance criteria
are unchanged.

An implicit distance refusal can carry barycentric coordinates of the first
rejecting or unsplittable subdivision piece's centroid, in the refused facet's
original vertex order. Coupled relocation binds this sample to the actual source,
generation, facet, orientation, and proposed coordinates before using one weighted
normal-displacement row for the moved facet vertices. This permits compensating
facet motion that separate per-vertex rows would exclude. The sample is neither
a distance extremizer nor a fidelity certificate; an unsplittable sample can even
lie inside the source tube. Every new candidate still undergoes full native
admission. Only the first row for a facet and affected-vertex set is retained,
and repeated refusal does not establish global infeasibility. Without a distance
sample, the existing individual proposal rows remain in use.

Each accepted tetrahedral edit strictly decreases a lexicographic potential:
the descending multiset of long-edge band violations, the descending multiset
of short-edge violations, then the worst-first cell qualities. Violations are
rounded upward in log-length quanta of `2^-10`; an out-of-band edge always
contributes at least one quantum. Local multiset comparisons are compatible
with union with the unchanged mesh. Finite binary64 coordinates and strict
decrease prevent edit cycles without a pass cap. Quality can decrease when
the band potential improves, but every new cell must still clear the native
relative determinant floor. COMPLETE requires the actual published edge
lengths to lie in `[1/sqrt(2), sqrt(2)]`; STALLED retains typed source-boundary,
unrepresentable-point, or unimproved-edge findings, not a claim that every
possible remeshing of the domain is geometrically impossible.


### Stable-ID forest migration and restart

`extract_simplex_forest` converts active leaves and their live coarsenable
ancestors in an `AdaptiveSimplexState` to stable scientific IDs. It retains
parent/child links, exact connectivity, required vertex ancestry, classes, and
protected edges, not retired descendants or previous execution snapshots.
Restored parents keep their original IDs; allocation cursors remain monotone,
so discarded descendant IDs are never reused. Slot numbers remain local storage
details. `validate_simplex_forest` rechecks the full link closure;
`reconstruct_adaptive_simplex_state` rebuilds a capacity-bucketed state from
those ID-keyed records while retaining the supplied epoch clocks.

`PeriodicSimplexForest` additionally binds exact lifted coordinates, source
representatives, integer winding, block identity, source revision, and lattice
identity. Reconstruction verifies midpoint restrictions and that each child
pair exactly tiles its recorded parent. Current-view validation must also check
the active leaves against the accepted source, quotient, and owner directory.

Periodic family migration routes complete live families only to owners of their
leaves; split families retain checked replicas until an explicit reunification.
The family-contracted graph honors the authored partition shares and capacity
constraints, without collecting the mesh on one owner. Reunion and subsequent
topology coarsening are separate accepted transactions. A refused coarsening
leaves the reunited state and its history unchanged. Live vertex levels are
canonical parent-ancestry depths rather than owner-specific closure rounds;
coarsening orders midpoint orbits by their exact unshifted coordinates.

Distributed partition evidence distinguishes graph refinement, family
contraction, and explicitly authored placement. That provenance participates in
the result identity. A topology-only field transfer retains its own route and
lineage validation; it does not manufacture graph-migration evidence.

Restoring a periodic target renews its current geometry and live families, not a
historical source-to-target transfer merely because its result ID matches.
Before transferring FE fields or registered history, topology transactions
rederive vertex stencils, complete entity lineage, and exact cell measures from
both current views. Inactive family ancestors are bound to either current
frontier when present. Coarsening uses the source's live children, so the target
archive need not retain retired descendants. False transfer claims with
recomputed identities are refused collectively before composition commit.

For owner-local execution, wrap the forest and any cell- or vertex-aligned field
rows in `OwnerLocalMigrationState`. `prepare_ownerlocal_migration` stages cell,
vertex, protected-edge, and field packets for current target owner ranks. It
validates the exact local target ID inventories and collective content identity
before returning a `PreparedOwnerLocalMigration`; the source remains unchanged
until every owner calls `accept_ownerlocal_migration`.

`repack_simplex_restart` restores a saved owner-local forest on a changed
execution group. It requires the complete set of archived
`ShardedOwnerDirectoryData` shards plus the new current-owner row banks; stored
shard digests alone cannot reconstruct the saved global identity set. The
repacker reassigns stable-ID records, rebuilds hash-sharded owner directories,
and verifies that forest, field, and history content is unchanged before it
returns a `SimplexRestartRepack`.

`LogicalMigrationParts(execution_group, saved_part_count)` keeps the historical
rank axis separate from current physical devices. `partition_map` executes the
same rank-local kernel and its logical routes on the current group, even when
the saved rank count differs from the device count. Device handles and physical
placement are not persisted. The real-process regression in
`tests/unit/meshing/test_distribution_migration.py` exercises refinement on
three owners, migration and restart repacking onto two and four owners, logical
rank replay, and coarsening back to the original roots; run it with `pytest -n 0`.


## CAD association and high-order curving

```python
from OCP.BRepPrimAPI import BRepPrimAPI_MakeSphere

from phydrax.interchange import import_occt_shape

shape = BRepPrimAPI_MakeSphere(1.0).Shape()
model = import_occt_shape(
    shape, coordinate_contract=phx.SpatialCoordinateContract.si()
).model
# An octahedron inscribed in the unit sphere, turned off its seam and poles.
c, s = np.cos(0.3), np.sin(0.3)
turn = np.asarray(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
tilt = np.asarray(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))
mesh = phx.discretization.CellMesh.from_triangles(
    np.concatenate((np.eye(3), -np.eye(3))) @ (tilt @ turn).T,
    np.asarray(
        ((0, 1, 2), (1, 3, 2), (3, 4, 2), (4, 0, 2),
         (1, 0, 5), (3, 1, 5), (4, 3, 5), (0, 4, 5)),
        dtype=np.int32,
    ),
)
projection = phx.geometry.prepare_brep_projection(model)
policy = phx.meshing.AssociationPropagationPolicy(classification_tolerance=1e-8)
association = phx.meshing.associate_mesh_vertices(mesh, projection, policy=policy)
curved = phx.meshing.curve_cell_mesh(
    mesh,
    association,
    projection,
    policy=phx.meshing.HighOrderCurvingPolicy(degree=2),
)
assert curved.status is phx.meshing.HighOrderCurvingStatus.CURVED
```

A B-Rep `GeometryAssociation` classifies mesh entities against one source owner
and exact revision. Each row retains the definition dimension and index
(`source_dimensions`, `source_indices`), exact `source_occurrence_paths`,
closest-point `parameters`, projection residual, ambiguity, and orientation
relative to the source tangent or oriented normal. Source entity keys bind the
owner, revision, definition, and occurrence; they are opaque identities, not
parseable revision/index strings. Two placed uses of the same definition remain
distinct. Unclassified rows also retain their owner and any known occurrence,
but do not claim a resolved source stratum. Parent provenance is recorded in
`parent_dimensions`, `parent_ids`, `parent_association_id`, and
`GeometryAssociationProvenance`.

CAD selection scopes are bound to the source owner and revision, the entity
dimension, and the qualified occurrence, including its incident region side.
The two sides of a shared face therefore have distinct scope identities even
though they refer to the same geometric face. Reused definitions and independent
coincident occurrences retain their own identities; equal coordinates or a
shared definition do not authorize merging them. Selectors must authenticate
against the target revision's occurrence inventory, and a scope from another
owner or revision cannot be used as a substitute.
When coincident repeated solid uses do not carry enough assembly ancestry to
identify the shared-face slot pairing, a side selection is refused; occurrence
ordering is not evidence of a pairing.

For a purely sided CAD scope, `resolve_sided_integration_domains(result, source,
scope, discretization, tolerance=...)` returns `(domain, side)` pairs suitable
for `discretization.prepare_side_trace(field, domain, rule=rule, side=side)`.
The required tolerance is a finite nonnegative source-association residual
tolerance. The bridge partitions the result where owner/neighbor or
exterior/interior routing differs,
while retaining each selected side. Its outward normals are relative to the
incident region, not the arbitrary storage order of mesh cells. The bridge rejects
mixed sided and unqualified scopes; choose the intended semantics explicitly.
A one-sided interface selection is not an exterior boundary condition:
consumers that require an exterior boundary or cannot represent the selected
side must reject it rather than silently apply it to both sides.
For native volume meshing, declare the complete shared facet in `PatchControl`;
then resolve each incident side separately against the accepted result. A
single-side interface scope cannot be flattened into an undirected patch
control.
Gmsh likewise requires `PatchControl` and periodic surface scopes to select all
incident sides of a shared face, or the unqualified whole face. A single
exterior side is complete. For exact sweep, a sided wall or cap must
belong to the selected volume solid. Geometric sizing controls may use sided
scopes: sizing acts on the geometric entity rather than imposing a one-sided
boundary condition.

`associate_mesh_vertices` classifies each vertex geometrically: mesh-boundary
vertices on the lowest-dimensional B-Rep entity within the classification
tolerance, interior vertices of volume meshes in their solid.
`associate_mesh_entities` derives edge, face, and cell classes from the vertex
classes: a cell lies in the unique region containing its vertex classes, an
entity interior to one region inherits it, and boundary or interface entities lie
on the lowest B-Rep entity containing their vertex classes within the closure of
every adjacent class (ties broken by the centroid distance, otherwise ambiguous).

`propagate_association` carries a vertex association through an exact
`MeshLineage`: preserved vertices (B-Rep corners included) keep their class,
relocated vertices are re-projected, children inherit the class of the source
entity they were created on (edge children inherit the edge, face-interior
children the face) and are projected, swaps change no vertex class, and a collapse
is legal only when the kept vertex's class lies in the closure of the removed
vertex's class; an illegal collapse raises `AssociationPropagationError`.
Coordinates are not snapped: residuals (e.g. the sagitta of a split chord) are the
evidence. After provider remeshing with unknown lineage, `rederive_association`
classifies target boundary vertices only on the B-Rep classes (with closures) of
source boundary facets carrying the same facet organization (the patches, zones,
and labels Mmg references and Omega_h class IDs preserve), then projects them.
`BRepAssociationTransfer` binds a projection and policy for
`MeshAdaptationPolicy.association_transfer` and the Mmg/Omega_h providers: native
routes fix B-Rep corners, protect ambiguously classified edges (ambiguity rejects
the operation), separate cell, facet, and planar feature classes by B-Rep entity,
and certify the target with the propagated associations.

`curve_cell_mesh` creates Pk simplex (P2, P3) or Qk tensor geometry nodes in the
reference ordering of the discretization's Lagrange elements, shared between cells
by owning entity and position (independent of local orientation), classifies each
node through its owning mesh entity, and projects nodes on B-Rep entities of lower
dimension than the ambient space. Interior nodes relax through
`optimize_cell_geometry_coordinates`; the objective combines the Escobar-regularized
inverse mean-ratio distortion of the Jacobian relative to the straight-sided
element, sampled at the Bernstein control-point lattice of the determinant, a
displacement term, and the distance of constrained nodes from their tangent
spaces. Relaxation repairs locally: round `k` frees the nodes of the cells the
latest certified candidate does not prove valid and of `k` rings of node-sharing
cells around them, averages the distortion over the cells sharing a freed node,
and solves that coupled star with the native `NewtonTrustRegion` on nodal
displacements in units of the mean straight edge length, so the trust radius and
step tolerances do not depend on the model's length unit. Every other node keeps
its projected position, and no round runs once a candidate proves every cell
valid. Constrained nodes are re-projected after every round. A candidate is
accepted only when `certify_cell_geometry_validity` certifies every cell, global
embedding is certified, and every constrained residual is within
`residual_tolerance`. Supplying `source_result=` to `curve_cell_mesh` (or
`verify_curved_geometry`) additionally renews and requires any retained source
certification on the curved target; sampled node residuals cannot substitute for
source-fidelity or coverage evidence. A source-chart transition is accepted only
when its exact chart ancestry can be rebound. The initial CAD projection is
accepted on its own when valid; a relaxation whose minimization did not converge
cannot replace the accepted geometry unless
`HighOrderCurvingPolicy(accept_valid_nonconverged_relaxation=True)` permits it.

Preparation shares the straight-map normalization solve across sample points
only when their reference-gradient tables are bitwise identical. The complete
curved-map sample lattice and all acceptance checks remain unchanged; varying
tensor-cell gradients retain separate sample targets. An empty periodic request
does not build unused entity-owner and incidence tables.
Sampled diagnostics use bounded cell worksets while retaining every cell's
complete sample lattice and the original eager floating-point evaluation order.
They do not replace the independent whole-cell validity certificate.
Within one curving operation, computed validity artifacts bind the actual
geometry and mesh objects and allow unchanged parent maps to reuse their proofs.
These live artifacts are not serialized; restored certificates require
independent validation.
The initial straight-map projections are also retained separately from the
latest candidate's projections for that invocation. Rollback reuses them only
for the same source, entity classes and bitwise-identical queries, avoiding
repeated exact intersection-root isolation while preserving residuals and
returned evidence. These caches are not persisted or shared between operations.

Passing `prior_transition=` to `curve_cell_mesh` or `verify_curved_geometry`
binds the exact source result. A retained material reference produces an
edge-bound `CurvedGeometryEvidence.material_transition` with exact same-cell
reference charts and fresh endpoint coverage; a bare result never authors a
material reference.

`HighOrderCurvingResult.relaxation_statuses` records every relaxation's native
termination status and `accepted_round` names the accepted candidate (0 for the
projection). Cell validity and CAD residuals are certified for every candidate
that may be accepted; global embedding and source acceptance run on locally
valid candidates latest round first and stop at the first accepted one, which is
the candidate certifying every round would select. Without an accepted candidate
the result rolls back to the straight geometry with the last round's fully
certified evidence (`HighOrderCurvingStatus`,
including `ROLLED_BACK_NONCONVERGED`). `PeriodicCoupling` vertex pairs make target-side
high-order nodes the declared isometry of their source-side nodes
(`PeriodicCoupling.match_points` pairs the nodes). `verify_curved_geometry`
certifies an existing high-order geometry, such as a Gmsh high-order output,
without moving it.

Constrained nodes without a finite projection frame are pinned to their foot
during relaxation. Global embedding of curved maps (triangles in the plane,
tetrahedra and prisms in space) proves that neighbors meet only in their
declared shared stratum. Cells sharing a vertex or an edge are handled by exact
Bernstein subdivision (tensor triangle-times-line pieces for prisms), using
hull separation or stratum-residual cones. A quadratic parameterization can have
an exactly straight edge image: when its nonconstant coefficient vectors are
exactly collinear, a late fallback uses two independent exact planes through
that line. The parameterization is neither rounded nor replaced, and earlier
completed contact proofs retain their original witnesses.

For cells sharing a facet, an exact
affine glue places the second reference cell across the facet so that the union
is convex; a constant preconditioner then makes the glued map strictly monotone
at every (uniformly refined) Jacobian Bernstein control. Single-cell injectivity
uses the same preconditioner. A cheap exact refutation runs first: no
preconditioner exists when two controls have a singular convex combination
(floats propose the pair from negative real eigenvalues of `B^-1 A`, and an
exact determinant sign change decides it). Otherwise it is found by Kelley
cutting planes, which stop when the bound proves that none exists, when the
bound meets the attained margin, or when new cuts fall within the programs'
feasibility tolerance. Solid containment
casts exact rays along an unbounded dense sequence of dyadic directions until one
meets every face transversally away from trim edges; points on the solid boundary
stay unresolved, and every other point is decided after finitely many rays.

`curve_layer_core_construction(construction, layers, source_surface_charts, policy=...)`
builds a source-aware high-order mixed-cell map for a boundary-layer/core mesh.
Parametric sources retain exact chart ancestry and projection traces; adaptive
implicit sources require a source-bound fidelity query and root-chart witness.
Both routes certify the complete coordinate map, cell validity, global embedding,
and source fidelity. Missing or unresolved source evidence rolls back to the
straight construction; `require_layer_core_construction(result)` returns only a
fully accepted curved result and otherwise raises with the retained failure evidence.

## Polyhedral storage

Polyhedral topology uses packed incidence offsets/values. Exact-width
`PolyhedralBlock` groups coexist with standard cell blocks. Dense local worksets
are prepared from complete packed connectivity; padding and validity masks are
execution layout, not a caller-selected entry or byte ceiling. Structural,
index-representability, and real allocation failures remain explicit.

Restricted-power size and patch controls bind stable source entity IDs and
occurrence paths, not the PLC's internal facet or region row numbers.
Facet-scoped and region-scoped uniform size requirements are evaluated on the
actual output edges. Regional output sizing is not passed to the facet-only
tetrahedral clipping-carrier size field; the original request and its hard
compliance checks remain unchanged.

### Conforming Voronoi cells

`NativeMeshingOptions("plc_conforming_voronoi")` meshes a PLC solid with
Voronoi polyhedra for a uniform cell size h (the finest uniform control).
One native call places the seeds: interior seeds mirrored across the surface
by exterior ghost seeds, sector seeds about sharp edges (dihedral angle above
20 degrees) and corners, and a body-centered cubic lattice inside. Every cell
is the exact Voronoi cell of its seed in the diagram of all seeds, so cells
are closed and convex, and the boundary is formed by the bisector faces
towards the ghosts. A seed of a nearly cospherical configuration (adjacent
circumcenters within 2^-14 h) moves 2^-10 h off the other circumsphere before
the final diagram, so no cell carries near-degenerate edges or faces. The
route reports the signed volume error, a bound of its absolute value, whether
the boundary is exact, and the largest boundary vertex distance over h
(`voronoi:volume_error`, `voronoi:volume_error_bound`,
`voronoi:exact_boundary`, `voronoi:boundary_vertex_distance_over_size`). The
seeds lie on a dyadic grid and are a function of the input alone, so the mesh
is deterministic. With `prove=True` the kernel certifies closure, the local
Delaunay property of every interior seed's star and an upper bound on the
boundary distance (`voronoi:boundary_distance_bound_over_size`).

The certification contract follows the boundary. Mirrored pairs put it
exactly on axis-aligned facets; when every boundary vertex lies exactly on its
facet's plane, acceptance certifies exact `volume_plc` material coverage.
Otherwise the bisector boundary approximates the PLC, and acceptance follows
the `volume_plc_fidelity` schedule: in place of exact coverage, a certified
two-sided distance bound between the cell union's exterior surface and the
PLC's exterior facets (`certification.fidelity.mesh_to_source_upper` and
`source_to_mesh_upper`, from a distance-only `SourceBoundaryDistanceWitness`)
must lie within the request's `maximum_deviation`, or within h when the
request sets none; a tighter request refuses. A polyhedral fill without a
route still resolves to `plc_restricted_power`, which conforms exactly to
every facet.

### Mixed and polyhedral adaptation

`NATIVE_MIXED` adapts three-dimensional tetrahedron, prism, pyramid, and
hexahedron blocks with marked refinement and sibling coarsening. Its closure
matches shared face signatures across family interfaces while retaining
region and layer classes. The route carries exact cell-reference ancestry into
the finalized target geometry, including high-order coordinate maps, and
exposes `MixedCellContentTransfer` for conservative transfer of extensive
per-cell quantities.

Complete, unitless integer cell `MARKER` attributes follow exact cell ancestry.
Refinement inherits the parent's value; coarsening refuses siblings with
different values rather than averaging them. The paired `layer_index` and
`layer_column` markers retain source interval and source-column provenance,
including the `-1` core sentinel. A refined `MixedLayerColumns` grouping is a
separate adaptation constraint and does not redefine source-column identity.
Other attribute roles and incomplete marker scopes remain unsupported.
When a retained CAD boundary chart carries curve-edge ancestry, exact edge
lineage and rational interpolation rows retarget the curve intervals and
orientations; coarsening requires the child intervals to tile exactly.

Marked cells keep their preferred family refinement; face closure then chooses
neighbor templates that match the refined shared faces, so a marked cell is
never downgraded to a partial split to spare its neighbors. Every
family-preserving template is an affine sub-cell of its parent, and target
charts are the exact affine child-to-parent maps (pyramids included), composed
with the source coordinate map. Coarsening restores a parent only when every
sibling chart reconstructs one exact parent map. A source without acceptance
inputs yields a target without a certification; whole-cell validity of the
restricted map is still checked.
The shared exact affine reference-map computation also admits canonical
`simplex:3` tetrahedral cells when replaying original source strata.

Mixed descendants retain one original geometry/topology binding and exact
block-local target-to-root reference maps. Subsequent refinements compose those
maps; coarsening validates the complete child partition and restores a parent
root chart only when all siblings agree on its source cell, chart, and support.
Exact coordinate-source identity and coefficient banks remain bound across both
operations.
Starting a fresh hierarchy from an already restricted source requires its
independently bound root mesh; root vertex keys are evaluated through exact
charts, including nonaffine charts. Edge and face lineage uses the immediate
source or restored-parent reference partition, not straight chords in a
curved root chart.

Simplex coarsening of a piecewise-linear mesh keeps the restored parents affine
on their exact corners; refine/coarsen round trips through the bisection
hierarchy restore the original topology, coordinates, and global IDs exactly.
Adapting an already restricted (non-P1) map composes every target chart through
the source's retained root restriction, so restriction ancestry always names the
original root cells rather than an intermediate mesh. Non-P1 coarsening rebuilds
each restored parent's exact root chart from its children's root charts and the
inverse bisection maps; it refuses when the children name different root cells,
coordinate dofs, or charts.

Periodic mixed hierarchies retain canonical issued quotient keys, IDs, winding
occurrences and allocator high-watermarks rather than ancestor meshes. Retired
vertex root keys remain available to validate restored siblings. Two-round
refinement and coarsening restore the original quotient IDs while retaining
the current source-epoch binding.
Each hierarchy also retains its initial forest cells and their complete exact
charts into the independently bound geometry root, including when the first
adaptation starts from an already restricted source.

Cold restoration of a retained, changed mixed transition prepared without a
prior transition or material-reference seed uses independently recertified
source and target results, the original policy and marked request, the stored
geometry transition and hierarchy, and a trusted expected result ID. It
reconstructs the owners and reproves their root charts, complete sibling
partitions, lineage, interpolation and source associations without executing
the adaptation request again.

`NATIVE_POLYHEDRAL` selects one explicit operation: `PLANE_SPLIT`,
`AGGLOMERATE`, or `REGENERATE`. Plane splits and agglomerations retain exact
cell lineage; site regeneration uses its authored successor sites and does not
infer parents from site IDs. Every accepted operation retains a physical common
refinement and `UnstructuredConservativeRemapPlan`, so nonnested regeneration
uses actual source/target overlaps rather than invented ancestry. Material and
region assignments must remain unambiguous through those overlaps.


## Assemblies, distribution, and coupling

`MeshPart` retains a certified cell carrier, prepared tensor grid, point cloud,
or spline carrier. `MeshAssembly` organizes named parts without tessellating
compact carriers. Part identities include numerical geometry: moving a mesh
invalidates old distribution and coupling evidence even when topology is fixed.

`CellPartition` is the solver-neutral cell ownership contract. `MeshDistribution`
adds exact global IDs, owned rows, ghost residence, dependency routes, and
`MeshPartitionEvidence` (part weights, imbalance, edge cut, ghost replicas).
Its default ghosts are the `halo_width`-layer face-adjacency reach of each part,
found by breadth-first search over CSR cell adjacency and ordered by global ID.
`lower_finite_element` produces native FE phase/workset plans whose worksets
are padded to the largest part, never a parts-by-cells table;
`lower_finite_volume` produces a grid-revision-bound Cartesian FV decomposition.
The old FEM-specific partition class is removed, without an alias.

`prepare_mesh_distribution(part, policy=MeshPartitionPolicy(kind, parts))`
selects the ownership route with `MeshPartitionKind`:

- `MORTON` and `HILBERT` quantize cell centroids isotropically, order cells by
  curve code then global ID, and split the order into weighted contiguous
  ranges; every part is non-empty and, when attainable, part weights stay
  within one cell weight of the mean, so
  `imbalance <= 1 + parts * max_weight / total_weight`.
- `GRAPH` runs METIS k-way partitioning of the cell graph through its C ABI,
  loaded from `PHYDRAX_METIS_LIBRARY` or the platform loader path; absence
  raises `MetisUnavailableError` rather than substituting another partitioner.
- `PROVIDER` takes ownership computed by a provider such as Omega_h or ParMmg.

`prepare_distribution_transition(source, target_part, lineage, policy=...)`
moves a distribution onto an adapted revision of the same named part. Preserved
and refined cells keep their parent's owner, merged cells the majority owner,
and created cells the majority owner of owned face neighbors. When that
ownership exceeds `maximum_imbalance`, the target is repartitioned by the policy
route and parts are renamed to the source ranks they overlap most, minimizing
migration. `MeshDistributionTransition` holds the target distribution with
rebuilt ghosts, `send`/`receive` sparse relations over rank-ordered message
slots, migration counts and volume, and `transfer`, which moves cell data
exactly as the migration would. Global IDs are never renumbered.

Conformal and periodic overlays validate node bijections. Periodic vector
traces include the isometry's rotation. `ContactCoupling` is frozen node-to-node
normal contact; `ContactCoupling.search` pairs each target node with its exact
BVH nearest source node inside a capture radius. `OversetCoupling` remains an
explicit interpolation overlay with its exact algebraic transpose; interpolation
is not a conservative remap.

`prepare_overset_connectivity` performs source-bound hole cutting and complete
donor search over affine, mapped, and authored polyhedral cells. `PreparedFieldQuery`
routes retain every containing-cell candidate and fail closed on incomplete
inverse maps, ambiguity, or orphan receptors. `PreparedOversetFieldTransfer`
applies the selected FE/FV reconstruction and its exact transpose. For owner-local
fields, all registered part-owner processes call
`transfer.prepare_owner_local_exchange(coefficient_ids, execution_group)`
collectively. Each donor owner re-searches all receptor points in its own full
mapped/polyhedral cells; candidate failures are synchronized before sparse field
coefficients and transpose contributions follow the execution-group halo plan.
Owners with no field rows still participate in search with an empty, valid halo
partition, and each process supplies only its owned donor/receptor arrays.

Serial 3D parts of affine tetrahedra and trilinear hexahedra without a source
solid query assemble in one native meshcore call (`phx_mc_overset_assemble`)
when the library loads; the Python owner above is the path for 2D, polyhedral,
curved and solid-query parts and when meshcore is missing. The call classifies
each vertex against every other part's closed wall by exact ray parity (a
vertex in the corner tetrahedron of a nonplanar wall quad is wall contact, hence
a hole), cuts every cell that no exact separating plane proves clear of the
wall, grows `fringe_layers` receptor layers, and certifies each chosen donor
after construction: exact orientation signs for tetrahedra, a Krawczyk
enclosure of the trilinear inverse for hexahedra (a straddled face decided by
the exact side of its bilinear surface, and a receptor on a shared face, edge
or corner taken by the closed union of the cells around it). A float candidate
that fails is replaced by the next; a receptor without a certified donor is an
orphan with its status. `OversetPolicy(fringe_donors=True)` admits fringe cells
as donors where no active cell contains a receptor (serial only; such routes
stay packets, not explicit overlays). `prove=False` stops after construction
and the connectivity then reads donor coverage as unproved.

Moving connectivity consumes accepted, source-bound `MeshMotionAdvance` results
through `connectivity.moved_from_advances(...)`; it does not recertify arbitrary
vertex arrays or infer a curved coordinate-map update. The candidate rebuilds
blanking, donor search and field routes before `prepare_overset_motion_rebind`
stages its `CompositionRebind`. An incomplete/orphan candidate cannot publish,
and a rejected boundary leaves the accepted composition unchanged. Topology
changes retain their exact transition and caller-supplied field transports.

Conservative cell remapping is a separate physical-overlap operation:
`prepare_overset_conservative_remap(source, target)` requires complete exact
common-refinement coverage and exposes extensive/intensive actions and their
transposes. Curved endpoint maps require an explicit certified common-root
witness; no corner-linearization fallback is used. Failed coverage cannot be
applied or committed as accepted state.
`phydrax.solver.prepare_moving_overset_poisson_update(composition, previous,
advances, plans, "u")` performs serial two-dimensional composite P1 reanalysis
on the exact priority-owned physical partition, excluding protected cavities.
It couples current unknowns across inter-part boundaries with symmetric Nitsche
terms and a cut-dependent coercive penalty; physical boundary data is imposed
on the exterior and cavity boundaries. The result retains linear residual,
physical and interface numerical fluxes, and flux-balance evidence. The
qualification profiles independently integrate the manufactured solution and
boundary gradients and require decreasing L2, absolute QoI, and grouped
exterior/cavity flux errors under refinement at both motion epochs. Physical
inventory conservation is a separate overlap-remap operation, not a claim that
FE reanalysis itself is conservative remapping. Motion must keep FE topology
and DOF identity; an orphan fails before staging.
`PreparedMovingOversetPoissonUpdate.commit(accepted_boundary=...)` publishes
candidate connectivity, FE operators, and field states in one `CompositionRebind`;
a rejected boundary returns the original composition.
For owner-local assemblies, also pass `execution_group` and the accepted
`successor_assembly`. Each process holds only its owned cells plus their exact
face-neighbor halo for every part, and this completeness is checked
collectively. Each owner assembles P1 terms on its owned cells only. Owner-pair
routes refresh ghost rows and add contributions back into owner rows, and a
distributed PCG solves the owned free rows. Donor coefficients and receptor
values use the sparse owner-local exchange. Overlap evidence comes from
`prepare_owner_local_conservative_remap`. Commit synchronizes acceptance, so any
local rejection rolls the complete composition back. For topology-changing
local FE state, transfer the accepted state through
`FiniteElementTopologyTransaction.adapt_owner_local` before reanalysis; this
Poisson route requires unchanged P1 topology and DOF identity.

### Interface attachments

`MeshInterfaceAttachment(part, scope, association, geometry_entity_ids,
tolerance=..., region=...)` attaches exact entities of one named `MeshPart` to
declared authoritative geometry entities, for example the `BRepEntityId`
strings of one B-Rep edge or face. The scope may be a part-bound `MeshingScope`
or a `MeshPatch`, `MeshZone`, or `MeshLabel` certified on the part's carrier;
organization evidence is recorded in `organization_ids`. The witness is a
`GeometryAssociation` certified on the same carrier: every attached entity must
be resolved, unambiguous, classified on a declared entity within `tolerance`,
and every declared entity must be attached. An association of another carrier,
another entity set, or another geometry revision is refused; equal shapes or
names never substitute for it. The attachment does not classify anything
itself.

A sided attachment records which side of the authoritative oriented normal it
lies on. With `region=` (the cells of the attached side of a volume carrier),
every attached facet must bound exactly one region cell, and
`orientation = +1` means the region's outward normal equals the B-Rep face
normal (three dimensions) or the B-Rep edge tangent rotated clockwise,
`(t_y, -t_x)` (two dimensions); `-1` means it is opposed. A codimension-one
carrier (a surface mesh) declares instead with `carrier_side=InterfaceSide`
which side of its own cell orientation it represents. Without either, the
attachment is unsided. `require_current(part)` and
`MeshAssembly.require_attachment(attachment)` refuse a part whose revision
changed; moving or remeshing a part therefore requires a new attachment, while
redistributing its ownership does not. Attachments currently require a
certified cell carrier, since only cell results carry geometry associations.
See [Numerical interoperability](guides_numerical_interoperability.md#interface-bindings)
for the solver-level bindings that consume them.

## Learned proposals remain untrusted

Marking, size, metric, and coordinate proposals bind an exact certified source.
`project_mesh_proposal` applies deterministic bounds, protected-entity,
gradation, SPD, and displacement constraints. `prepare_mesh_proposal` invokes
trusted native refinement or optimization and returns a
`MeshProposalTransaction`. Safety audit and compliance are separate evidence;
rejection or rollback retains the accepted source.

Native marking, size, and metric proposals require one simplex block: T3
triangles (planar or embedded surfaces) or T4 tetrahedra (`tetrahedron` or the
native PLC `simplex:3` block). Positive marks execute native triangle or
tetrahedron bisection. Vertex sizes are clamped
and graded over the mesh edges, then executed as the isotropic metric
`I / h**2`; vertex metric tensors are symmetrized, projected SPD, bounded, and
graded. Both execute through `NATIVE_METRIC_2D`, `NATIVE_METRIC_SURFACE`, or
`NATIVE_METRIC_3D` toward the unit-mesh criterion; compliance reports any
unmet target rather than claiming it.
Mesh promotion does not implicitly transfer PDE fields: consume the exposed
transition/transfer through the solver topology transaction.

`MeshAdaptationObjective` supplies the physical stopping rule for h, p, geometry-
order, metric, and relocation alternatives. Its default `intent="meet-target"`
stops when the baseline already meets tolerance. Explicit `intent="improve"`
allows selection in that case but still requires a strictly improved candidate
within the same target tolerance. Intent participates in canonical objective
and decision identity; it is not implemented by inventing a tighter target.
Each candidate binds its source and target revisions, compiled layout,
geometry/topology certificates, and accepted state dispositions; the canonical
`solve_checked` result is a separate numerical admissibility gate.
`PhysicalErrorEvidence` sums field, geometry, algebraic, and transfer
contributions in the identified quantity's units without cancellation.
QoI targets require an explicit well-posedness certificate; a field L2 target
and a QoI verification tolerance are distinct scientific controls.
The objective chooses the lowest measured preparation, compilation,
adaptation, transfer, and reanalysis time among admissible candidates that
improve the baseline and meet tolerance. Time is a ranking cost, not a
wall-time, memory, or DOF admission ceiling. Before publication,
`decision.require_reanalysis` requires independent target-bound error evidence,
a successful checked solve, and matching `CompositionRebind` dispositions.
`FixedEpochDerivativeEvidence` binds geometry/PDE/transfer derivatives to stable
`ParameterId` and event identities; geometry-realization, topology, acceptance,
and branch-boundary events invalidate that fixed-route derivative.

`AbstractMeshProposer` is the neutral `DECISION` component slot
(`slot_semantic_id="phydrax.meshing.mesh-proposer"`). A proposer decides where
and how a mesh should adapt; it never produces a mesh. `LearnedMeshProposer`
maps one row per scoped entity to a marking score, vertex size, metric tensor,
or coordinate target. `propose(source, features)` requires a
`MeshProposalFeatures` value binding the exact source result and entity scope,
the feature owner, and ordered feature-column IDs. Raw feature arrays are
accepted only by differentiable `evaluate(features)` for training; same-shaped
rows cannot be replayed on another result revision. Proposal evaluation IDs bind
the feature record and model arrays. Native projection, safety audit, and
compliance only prepare a candidate; the adaptation objective still requires
the field transfer and fresh physical reanalysis before publication.
A model declaring ports binds through the proposer's `ports` and an
explicit `port_mapping`.

Topology proposals preserve revision-bound zones, patches, labels, and cell
regions through canonical lineage; the P1 vertex field transfer remains explicit
on the returned stencil. Implicit associations and boundary models transfer only
when `ImplicitAssociationTransfer` binds the exact retained profile or a
`NativeImplicitSource` with its authoring profile or adaptive discovery under
the matching source identity. Unsupported association families and source
attributes are refused rather than discarded.
Embedded-surface metric proposals use `NATIVE_METRIC_SURFACE` and require
source-bound charts or an exact implicit chart witness validated against its
original source query.

Supervised marking targets come from native estimators, reordered to the
proposal scope's sorted global IDs: `FiniteElementDWRIndicators.absolute` from
`phydrax.discretization.fem.local_dual_weighted_residual` for goal-oriented
finite-element refinement, and the `refine_mask` (or the per-channel
`indicators`) of the high-enthalpy AMR indicator evidence for
aerothermodynamic refinement. Size or metric targets are likewise native
projected fields; a learned proposer imitates them but is always re-certified.

## Native point-cloud reconstruction

`phydrax.geometry.reconstruct_surface_region` and
`phydrax.geometry.reconstruct_point_region` use Phydrax's native screened
Poisson finite-element solve, with an adaptive octree as the default
discretization. Missing normals are estimated by bounded-neighborhood PCA and
oriented by a minimum-spanning forest; callers may instead provide normals and
choose their orientation policy. `sample_spacing` sets the finest solve width.
This is a smoothed approximation and does not preserve features below that
resolution. The native solver uses this requested finest width without a caller-set
node quota or silent coarsening. Numerical nonconvergence, index-representation
failure, and actual allocator failure are reported with details in ReconstructionFailure.

The immutable `ReconstructionReport` records normal-orientation and solver
evidence, topology (including Euler characteristic), sampled two-sided
deviation, and sample-coverage evidence. A closed Poisson level set can extend
beyond the measured cloud: `repair_interpretation == "poisson_inferred_closure"`
marks unsupported output patches as model-inferred closure, not observed
surface. The `ReconstructionRobustness` policy (imported from
`phydrax.geometry.reconstruction`) with `incomplete_sampling="refuse"` rejects
a result while retaining the coverage evidence on `ReconstructionFailure`.
Coverage and deviation are sampled evidence, not continuous Hausdorff
certificates. `reconstruct_point_region` preserves the input digest and reports
ROI/voxel filtering; `reconstruct_lidar_region` also retains acquisition
lineage. Planar and DEM source construction uses native MeshCore predicates.
These native source routes do not import PyVista, Open3D, or Qhull.
The surface source of a reconstructed triangle complex is an exact
`MeshingDomain`: each triangle chart evaluates in barycentric form, so every chart
corner reproduces its authored vertex bit for bit, and shared corners are compared
with zero tolerance. `MeshingDomain.evaluate` evaluates all reconstructed
triangle charts of a query in one stacked call with the same arithmetic, so the
coordinates are unchanged.

A `ReconstructedTriangleBoundarySource` prepares the whole-domain boundary query
of its source's `MeshingDomain` once, at construction (`domain_query`), with the
domain's exact chart cover (`domain_cover`) and the proof that this cover is the
query's own physical triangles, or records why it cannot (`domain_refusal`).
Source-fidelity validation and certification reuse them after checking that the
source still reproduces the query's triangles and still retains a domain of the
same content (the domain is checked current), instead of recomputing the chart
cover of every source triangle on each validation. Certificates are unchanged.

## Native unsigned-distance surface envelopes

`SurfaceEnvelopeSource` binds a retained `ReconstructedGeometrySource` or an
authored `AuthoredTriangleSheet` to the
native surface-envelope operator inputs `offset`, `spacing`, and
`certificate_spacing`, plus an explicit original-source `maximum_deviation`.
These distances are physical lengths in the declared Cartesian coordinate
contract. Source construction executes the native operator and retains its
output, persistent entity lineage, and replayable bounds; if the requested
original-source deviation cannot be certified at those controls, construction
refuses instead of silently relaxing the bound.

The envelope owns a distinct derived source identity/revision and an exact
`PiecewiseLinearDomain`. The `surface_envelope_tetrahedral` route fills that
derived domain using an ordinary volume specification. Source-faithful
conforming recovery may subdivide envelope facets and protected edges to meet
the requested size and quality controls; it retains the original facet and
edge ancestry and proves the complete target boundary as exact source-chart
partitions. Correctly rounded target carriers are measured against those source
charts rather than treated as exact coincidences. The separate
`SurfaceEnvelopeDistanceWitness` composes this certified displacement with the
native original-source bounds and checks the requested `maximum_deviation`.
Unsigned distance does not establish the original surface's topology or solid
interior, and the route does not claim exact-volume equivalence to the original
reconstruction.

An `AuthoredTriangleSheet` accepts an imperfect, possibly open triangle sheet:
boundary edges and holes, unwelded cracks (bitwise-coincident duplicate
vertices), inconsistent winding, exact duplicate faces, and several
edge-connected components. Its topology repair is geometry-preserving: it welds
only bitwise-coincident vertices, removes only faces over an identical welded
vertex set, and orients each component by propagation from its first face, so
the repaired triangles are exactly the authored point set. Boundaries stay open.
The repair is reported as `report.repair_interpretation ==
"authored_sheet_topology_repair"` with exact counts on
`TriangleSheetRepairEvidence` (`welded_vertices`,
`removed_duplicate_triangles`, `flipped_triangles`, `boundary_edges`,
`components`, ...), and the envelope route republishes every count as a
`source_topology_repair:<name>` achieved compliance row. Degenerate triangles,
edges shared by more than two distinct triangles, and non-orientable components
refuse with a typed `MeshingFailure` at stage `topology_repair` naming the
authored triangle rows. The closed volume is the explicit envelope wrap, not a
repair claim: compliance reports the native deviation proof as
`source_envelope_input_to_envelope_upper` (every authored point lies within this
distance of the envelope surface) and `source_envelope_envelope_to_input_lower`
/ `_upper` (every envelope-surface point lies in this distance band from the
authored sheet). Original-source witnesses query the authored sheet itself, not
the envelope.

### Envelope remeshing certificate

The envelope surface is extracted by marching tetrahedra on the sampled
distance grid, which certifies that every point of every extracted triangle
lies in the band `bounds[2] <= d_source <= bounds[1]`; its triangles are grid
cuts, mostly needles and caps. `SurfaceEnvelopeSource` requires an explicit
`envelope_mode` (`SurfaceEnvelopeMode`). In `"remeshed"` mode it (like
`surface_envelope(..., remesh=True)`) remeshes that surface inside the same
band toward edge length `h = 2 * spacing` and a 30 degree minimum angle, drops
the tetrahedral carrier, and fills the remeshed surface afresh. In `"kernel"`
mode it keeps the marching-tetrahedra extraction: its skin is the envelope
surface and its tetrahedral carrier is the initial volume, which
`generate_plc_volume(carrier=...)` refines in place. The mode enters the
envelope, witness and reproduction identities, and a reproduction record binds
the kept carrier. Either mode meshes the sampled unsigned-distance envelope, not
the original surface. Compliance records the mode and the independent
input-to-envelope deviation.

Every remeshing edit (edge split, flip, collapse, vertex relocation) is admitted
only when each created triangle provably stays in the band and the surface stays
an embedded, consistently oriented closed 2-manifold:

- band: the source distance is 1-Lipschitz. Vertex values are enclosed through
  the covering cloud exactly as in the extraction certificate
  (`d_cloud - covering - arithmetic <= d_source <= d_cloud + arithmetic`), and
  a triangle whose every point lies within its certified free radius `R` of a
  corner has `d_source` in `[min L_i - R, max U_i + R]`, which must lie in the
  band;
- topology and embedding: link condition for collapses, no duplicate edge or
  face, orientation agreeing with the replaced patch, and exact
  triangle-triangle contact classification against every nearby triangle (only
  shared vertices and shared edges are legal contacts).

The passes run quality, regularization, quality. A quality edit must raise every
created quantized score above the replaced patch's worst score, so the multiset
of scores decreases. A regularization edit collapses an edge shorter than
`4/5 h` or flips an edge to strictly lower the squared valence deviation from
six, and never lowers the patch's worst score; (vertex count, valence energy)
decreases lexicographically. Every pass therefore terminates without iteration
caps. The band bounds and the interpolation error are unchanged; the
input-to-envelope bound (`bounds[0]`) is recomputed on the remeshed vertices.
`remesh_counters` reports splits, collapses, flips, relocations, and the
surviving triangles still below the quality target.

A triangle's quantized score is its shape (minimum angle over 30 degrees,
capped at 1) times its size (`4/3 h` over its longest edge, capped at 1) times a
source-relative fold factor. Each admission reports a certified source normal
cone per triangle: for the envelope, the directions from every source point
that can be nearest to some point of the triangle; for an implicit zero set,
the gradient enclosure over the triangle widened by the tilt the surface
tolerance allows. Two triangles sharing an edge may turn against each other by
up to the largest angle between normals of their two cones (the angle between
the axes plus both half-angles). A turn within that separation scores full, so
genuine creases the source has (an implicit CSG lens edge, an offset's concave
ridge) are kept; a turn beyond it is a fold the source does not have and lowers
the score by `(pi - turn) / (pi - allowed)`, so the quality pass removes it.
Without this factor a folded cluster of well-shaped envelope triangles scores
full, and two boundary triangles meeting at turn `t` bound every tetrahedron on
their edge to a dihedral angle of at most `pi - t`. Cones are computed only for
edges turning beyond the cheap lower bound of both cones' half-angles or closing
a convex wedge sharper than the minimum angle.

Near the source's medial axis an offset's cones open up and carry no
information, so the source-relative factor admits any turn there. The score
therefore also holds every convex edge (seen from the enclosed solid) to a
solid wedge `pi - turn` of at least the minimum angle, scoring
`(pi - turn) / minimum_angle` below it, unless the two cones force the sharper
wedge (the angle between their axes minus both half-angles is at least
`pi - minimum_angle`). On torus:1 a partial relocation had folded a valence-3
envelope vertex into a fin closing a 1.6 degree convex wedge inside the inner
offset tube (minor radius about `h`): every tetrahedron on that edge was bounded
to a 1.6 degree dihedral angle, and the volume stages kept 5 slivers that no
volume operation could improve while the envelope faces stay protected.

A quality edit for one triangle tries, in order: a split of an over-long longest
edge, flips of its edges, a collapse of its shortest edge, relocation of each
corner to its star centroid or its projection, relocation of each corner part
of the way toward its star centroid (1/2 down to 2^-10 of the move) or toward
its equilateral apex over the opposite edge (the full move down to 2^-10), and
a midpoint split. A full move that lifts the triangle can push another star
triangle below it where a shorter one does not; the reconstruction profiles'
last sub-target envelope triangles, inside a band with about `0.7 h` of slack,
were such local limits of the edit list, not limits of the source.

The remesher is a source-agnostic native substrate: the topology operations,
quality acceptance, and manifold and self-intersection checks are shared, and
the certified admission is a declared predicate kind. The offset band above is
the envelope's kind; another surface carrier supplies its own sound triangle
admission (for an implicit zero set, a certified distance to the zero set within
the declared surface tolerance).

## Additional optional backends

| Provider | Dependency | Supported execution boundary |
| --- | --- | --- |
| Mmg | Mmg 5.8 libraries plus the packaged persistent worker | Simplex metric, level-set, and Lagrangian adaptation through Mmg2D/MMGS/MMG3D with region/boundary references and field interpolation |
| fTetWild | `phydrax[meshing-ftetwild]` | Robust surface-to-tetrahedron generation; sampled boundary-envelope evidence |
| Poisson | `phydrax[meshing-poisson]` | Optional external Open3D screened-Poisson provider; native point-cloud source reconstruction does not depend on it |
| OpenVDB | Native `openvdb` Python binding; conda-forge provides it | Existing sparse voxel field to isosurface, with explicit background semantics |
| Omega_h | Omega_h, built either serially or with MPI, plus the packaged persistent worker | Simplex metric adaptation with class preservation, field transfer, ownership, and ghost residence |
| VoroCrust | Source-built mesher plus the packaged persistent extraction worker | Surface sampling and explicit face-defined Voronoi cells |
| TIOGA | MPI-enabled TIOGA plus the packaged persistent collective worker | Overset hole cutting, moving-part updates, and donor/receptor interpolation between affine cell parts |

fTetWild accepts one soft `UniformSizeControl` whose scope exactly matches the
complete requested source boundary. It rejects patch controls, region controls,
seeds, layers, periodic constraints, and local sizing rather than weakening or
inventing their semantics.

External topology-changing providers are nondifferentiable. Mmg and Omega_h
output IDs identify the new revision; unknown ancestry is not replaced with a
nearest-neighbor transfer. Only explicitly declared fields are transferred, each
with method evidence: Mmg locates every output vertex in the source simplices
and interpolates P1 barycentrically (projection outside the source is counted
and bounded), and Omega_h applies its own linear or conservative transfer with
integrals reported before and after. Omega_h output metrics are checked against
the input field's hard size and anisotropy bounds after provider gradation; a
violation rejects the provider result instead of widening those declarations.
fTetWild's boundary check samples vertices and centroids and is not a continuous
Hausdorff certificate. Poisson reconstruction does not invent CAD associations.
OpenVDB must know how inactive and out-of-domain voxels are extended.

Native provider worker sources ship with every distribution: under
`native/providers` in the source tree and source distribution, and inside the
installed package in a wheel. `native_provider_source_path(provider)` (from
`phydrax.meshing.providers`, for `"mmg"`, `"omega_h"`, `"tioga"`, or
`"vorocrust"`) returns the provider's standalone CMake project in either layout;
its sibling `common` directory holds the shared header-only protocol. Each
project builds one persistent worker executable against a separately installed
upstream library; importing `phydrax` neither compiles nor launches them. Build
and link each worker with the same C++ compiler and, where applicable, the same
MPI implementation as its upstream library. Install the executables into one
prefix and either put its `bin` directory on `PATH`, set the provider's worker
variable (`PHYDRAX_MMG_WORKER`, `PHYDRAX_OMEGA_H_WORKER`,
`PHYDRAX_TIOGA_WORKER`, `PHYDRAX_VOROCRUST_WORKER`), or pass the executable
explicitly. The build commands below resolve the source directory with:

```console
source_of() {
  python -c "import sys; from phydrax.meshing.providers import native_provider_source_path; print(native_provider_source_path(sys.argv[1]))" "$1"
}
```

A provider launches its worker lazily and reuses that process across calls
until `close()` (providers are context managers), a failure, or the worker
policy's call bound. The worker reports its exact runtime identity (library
release, commit, build options, MPI ranks) once at startup; no version process
is spawned per call. Arrays travel through a binary exchange directory: one
little-endian NPY file per array plus a canonical `manifest.json` listing name,
dtype, shape, and payload SHA-256, verified and memory-mapped on receipt.
Optional external workers use `NativeWorkerPolicy` for process isolation:
`operation_timeout_seconds`, `maximum_input_exchange_bytes`, and
`maximum_output_exchange_bytes` govern the external call, not native CAD or
meshing acceptance. Scientific requests carry no `MeshingLimits` quota.
Timeouts, exits, protocol violations, and native rejections surface as
`MeshingFailure` with the worker log tail; the raw worker evidence is kept on
`__cause__`.

For an installed Mmg 5.8 CMake package (shared libraries):

```console
cmake -S "$(source_of mmg)" -B build/phydrax-mmg \
  -DCMAKE_PREFIX_PATH=/path/to/mmg-install
cmake --build build/phydrax-mmg
cmake --install build/phydrax-mmg --prefix /path/to/phydrax-native
```

`MmgProvider` adapts a certified `CellMeshingResult`. Blocks and cell zones
become Mmg region references, facet patches and zones become boundary
references, and all of them are rebuilt by name on the adapted mesh; required
vertices/edges/faces and ridges are `MeshingScope` values on the source. An
exactly isotropic `MeshMetricField` is sent as scalar sizes, any other as a
tensor, and the evidence names the representation. `MmgLevelSet` discretizes a
vertex level set into interior/exterior labels per region and a contour patch.
`MmgLagrangianMotion` requires Mmg built with `-DUSE_ELAS=ON` against the ISCD
LinearElasticity library; without it the worker refuses with
`UNSUPPORTED_CAPABILITY`. Mmg's install records no runtime path to
LinearElasticity, so configure such an Mmg with
`-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON`. Mmg 5.8.0's `MMG2D_Set_vectorSols`
stores 2D vector solutions one vertex slot away from where its Lagrangian code
reads them; the worker writes the layout the motion code reads. Configure with
`-DPHYDRAX_MMG_WITH_PARMMG=ON` and ParMmg (plus its own Mmg install) on
`CMAKE_PREFIX_PATH` to build the collective `phydrax-parmmg-worker` for
tetrahedral remeshing under an MPI launcher. The worker imports ParMmg's CMake
package: the ParMmg 1.5.0 release installs none, so build ParMmg at upstream
commit `d2eddc5` (1.5.0 plus its package export) or later.

For an installed Omega_h CMake package:

```console
cmake -S "$(source_of omega_h)" -B build/phydrax-omega-h \
  -DCMAKE_CXX_COMPILER=/path/to/mpicxx \
  -DOmega_h_DIR=/path/to/omega-h/lib/cmake/Omega_h
cmake --build build/phydrax-omega-h
cmake --install build/phydrax-omega-h --prefix /path/to/phydrax-native
```

Use the MPI compiler wrapper as `CMAKE_CXX_COMPILER` when the installed Omega_h
was built with MPI. The Omega_h worker stays alive across calls, one MPI world
per rank count. Blocks, zones, patches, and labels on cell and facet dimensions
become Omega_h class IDs and are rebuilt by name after adaptation; other
boundaries are classified by `OmegaHOptions.feature_angle`. `OmegaHOptions`
passes AdaptOpts quality and length targets verbatim, and evidence reports the
achieved quality and metric edge-length extremes. `OmegaHField` declares LINEAR
vertex or CONSERVE cell-density transfer. Distributed runs return per-rank
`OmegaHPartition` ownership, ghost, and global-ID arrays validated without a
per-entity merge; `gather=True` also certifies the global carrier and a
`MeshDistribution`.

TIOGA must first be installed with its CMake package metadata and global node-ID
support. Its package publishes neither a release version nor its unique-ID
option, so the worker requires both explicitly:

```console
cmake -S /path/to/tioga -B /path/to/tioga-build \
  -DCMAKE_CXX_COMPILER=/path/to/mpicxx \
  -DCMAKE_INSTALL_PREFIX=/path/to/tioga-install \
  -DTIOGA_HAS_NODEGID=ON -DBUILD_SHARED_LIBS=ON
cmake --build /path/to/tioga-build
cmake --install /path/to/tioga-build
cmake -S "$(source_of tioga)" -B build/phydrax-tioga \
  -DCMAKE_PREFIX_PATH=/path/to/tioga-install \
  -DPHYDRAX_TIOGA_REVISION=<exact-release-or-git-commit> \
  -DPHYDRAX_TIOGA_ENABLE_UNIQUEID=<ON|OFF, matching TIOGA_ENABLE_UNIQUEID>
cmake --build build/phydrax-tioga
cmake --install build/phydrax-tioga --prefix /path/to/phydrax-native
```

The worker uses the MPI compiler wrapper recorded by the TIOGA package and
refuses a different one. TIOGA is BSD-3-Clause (relicensed upstream from
LGPL-2.1; see its COPYRIGHT). The worker links the caller-installed library and
reports its caller-supplied exact revision; Phydrax does not redistribute TIOGA.

VoroCrust does not install CMake package metadata. Build a serial CPU checkout,
then point the worker at that exact source and build tree:

```console
cmake -S /path/to/vorocrust -B /path/to/vorocrust-build \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DVOROCRUST_ENABLE_OPENMP=OFF \
  -DVOROCRUST_ENABLE_MPI=OFF -DVOROCRUST_ENABLE_EXODUS=OFF \
  -DVOROCRUST_TPL_ENABLE_KOKKOS=OFF \
  -DVOROCRUST_TPL_ENABLE_KOKKOSKERNELS=OFF \
  -DVOROCRUST_TPL_USE_LAPACK=OFF \
  -DVOROCRUST_TPL_BUILD_OPENBLAS=OFF
cmake --build /path/to/vorocrust-build --target vc_mesh libVCMesh
cmake -S "$(source_of vorocrust)" -B build/phydrax-vorocrust \
  -DVOROCRUST_SOURCE_DIR=/path/to/vorocrust \
  -DVOROCRUST_BUILD_DIR=/path/to/vorocrust-build \
  -DPHYDRAX_VOROCRUST_REVISION=<exact-release-or-git-commit>
cmake --build build/phydrax-vorocrust
cmake --install build/phydrax-vorocrust --prefix /path/to/phydrax-native
```

The worker refuses VoroCrust builds with optional MPI, Kokkos, LAPACK, or
Exodus linkage whose transitive build-tree dependencies cannot be reconstructed
safely. It detects and links OpenMP when the upstream build enabled it. Pass the
`vc_mesh` executable and optionally the `phydrax-vorocrust-worker` path to
`VoroCrustProvider`; `vc_mesh` runs once per call as a bounded subprocess and
extraction reuses the persistent worker. Its radius control is the backend
sphere-sizing bound, not a guaranteed edge length. No material identities are
inferred from seed colors. Before extraction, output is bounded per emitted
cell: each of the m interior cells is a convex polytope with at most n - 1
facets for n seeds, so Euler's formula bounds it by 2(n - 1) - 4 vertices and
6(n - 1) - 12 face-loop entries; exceeding the limits refuses the run.
VoroCrust packed vertex indices are treated as provider-declared identity and
are retained through polyhedron assembly. Distinct indices are never welded by
coordinate proximity; if their topology leaves an open cell, conversion refuses
instead of guessing aliases. Collapsed provider faces are reported in compliance.
Upstream VoroCrust exposes no bounded native output
allocator or callback. Runtime evidence therefore records native output
entity/connectivity preallocation as unenforced. Set
`VoroCrustOptions(require_native_output_preallocation=True)` only as a
fail-closed capability requirement; execution returns `UNSUPPORTED_CAPABILITY`
instead of pretending that preallocation was enforced.

TIOGA distributes complete named parts among MPI ranks and preserves part-local
ID namespaces. It does not partition one part or support curved/polyhedral donor
cells. `TiogaProvider.move` updates the coordinates of named moving parts in the
resident registration and reruns connectivity without restarting the worker; a
lost session or a superseded registration fails explicitly instead of
registering again. Runtime-specific MPI launcher flags belong in deployment
configuration, not mesh semantics.

Run native benchmarks with
`python -m tools.meshing_benchmarks --resolution 8 16`. Add
`--gmsh-semantic` to run real semantic Gmsh scaling at 2, 8, and 32 regions;
each result contains raw partition, plan, and execution samples plus ranges.
Use `--case <name>` for one scaling case: `cad-partition`, `planar-semantic`,
`layout-decode`, `planar-band`, `hybrid-slab`, `gmsh-semantic`,
`implicit-discovery`, `lbvh`, `overlap-pairs`, `incidence`, `supermesh`,
`remap`, `device-bisection`, `host-bisection`, `local-metric`, `optimization`,
`predicates`, `boundary-layer`, `high-order-certification`, `repartition`, or
`provider-worker`. The `device-bisection`, `host-bisection`, `local-metric`,
`optimization`, `predicates`, `boundary-layer`, `high-order-certification`, and
`repartition` cases report host preparation, lowering, compilation, cold and
warm execution, compiler temporary and output bytes, and retained bytes; a
host-only route is timed as host stages while its compiled consumer (transfer
application, quality or geometry evaluation) carries the compiler measurements.
Layout decode is explicit because its parser dependency is optional, and
`provider-worker` (cold launch versus persistent session) needs a real provider
worker; without one it returns a `missing-dependency` record.

For persistent native PLC refinement, use the actual authored B-Rep workflow:

```console
python tools/meshing_benchmarks.py --case native-brep-plc-refinement \
  --resolution 1 2 --repeats 1 --plc-target-size 0.35
```

Resolution controls the initial accepted surface capacity; the requested volume
size remains explicit. The case separates authoring/plan preparation, boundary
execution and acceptance, CAD-to-PLC scope translation, recovery, persistent
state preparation, refinement, snapshots, and evidence validation. Compare
matching environments and source fingerprints with no competing work.
`UNRESOLVED` refinement and its per-criterion records remain visible: passing
benchmark postconditions does not certify that the requested quality was attained.

Source-region validation uses an oriented-face index rather than a Cartesian
facet-by-tetrahedron scan. Non-relocation edits reuse the source geometry of
unchanged retained facets and segments; replacement geometry is validated before
commit, and relocation revalidates after moving vertices. Staged copies,
candidate incidence assembly, and whole-state audits remain host-topology work
needed by the current atomic edit boundary. The temporary index is sorted from
the current mutable topology; it introduces no scientific capacity limit, dense
numerical matrix, or device synchronization.

For exact global-contact certification, run:

```console
python tools/meshing_benchmarks.py --case global-embedding \
  --resolution 2 3 --repeats 1
```

Resolution is the Kuhn lattice's cells per axis. Mesh preparation, coordinate-map
preparation, local validity, and cold/warm global embedding are separate stages.
The contact proof is host-exact; compiler measurements are not applicable.
Exact separating-axis intervals either prove disjointness or reduce touching
tetrahedra to their complete supporting point, edge, or triangle intersections.
Positive-volume overlap retains the full exact clipping path.

The global case also compares a complete target validity proof with parent-assisted
proofs after moving one coordinate row. It checks complete certificate content,
not only matching IDs, and reports parent replay separately from reuse of a live
computed artifact. Host wall and process CPU times are separate observations.
The native-CAD and high-order cases report execution and source cell counts and
shares by proof depth; depth `-1` means unresolved. Depth zero does not distinguish
an affine proof from an interval or exact initial screen, and these shares are
not CPU percentages or measured cache-hit rates. When no cell is certified valid,
the high-order report retains the invalid/unresolved counts and reports a null
minimum certified determinant bound.

An uncontended Darwin arm64/CPU run on CPython 3.13.11, NumPy 2.5.4, JAX 0.12.0.1,
and Equinox 0.13.8 used x64 and disabled persistent JAX caching. One sample per
capacity gave the following warmed certification times; these are not
distributional performance estimates.

| Tetrahedra | Before (s) | Support-plane route (s) | Ratio |
| ---: | ---: | ---: | ---: |
| 48 | 4.9594 | 0.1962 | 25.27× |
| 162 | 33.7030 | 1.1440 | 29.46× |

Mesh, coordinate, validity, and global-embedding identities and retained-array
bytes were unchanged. The exact contact oracle matrix and an ordered-output
comparison against the previous implementation cover lower-dimensional contact,
volumetric overlap, degenerate refusal, and exact algebraic affine images.

The native qualification inventory is the canonical `NATIVE_SCENARIOS` tuple in
`tools.meshing_qualification.cli`, derived from the single
`NATIVE_CASE_REGISTRY`. `python -m tools.meshing_qualification --scenario
native-corpus` executes every registered native workflow and every mandatory
profile unconditionally. `tools/meshing_qualification/native_case_migration.json`
maps the recovered 13 source families and 114 profile identities to native
scenarios with source provenance, required features, independent oracles,
tolerances, and explicit failing gates; a target mapping is not a pass claim.
Each native record carries an explicit status and canonical scenario identity.
Missing meshcore, unsupported routes, or missing/extra/failed/skipped records
fail rather than disappearing into optional-provider comparisons.
Qualification emits JSON Lines entry and completed-result receipts for each
scenario and each profile matrix. Existing profile phase diagnostics remain
available; the CAD matrix also reports its named phase entries. Use
`--events PATH` for an explicit receipt file, or `--output PATH` to retain
receipts in `PATH.profiles.jsonl` beside the final result. Receipt files must be
fresh and distinct from the final output; one stream covers the entire run,
flushing and syncing each event before execution continues. Without either
option, events go to standard error and the final JSON stays on standard output.
A shared distributed FE result is labeled with its producing cold-continuation
scenario rather than being executed twice.
The profiles of `native-cad-profile-matrix`, `native-implicit-adaptation`,
`native-reconstruction`, and `native-hybrid-layer-matrix` are independent.
`--profile ID` (repeatable) runs only the named profiles of one such scenario,
in declared order, so separate processes can execute it concurrently. A run
that does not cover every declared profile lists its `selected_profiles` and
reports the status of those profiles only; the CAD, reconstruction, and
hybrid-layer matrices then report `mandatory_workflow_completion` as
incomplete, and the canonical installed validation refuses any record that
lists `selected_profiles`.
`--merge PATH` (repeatable, with the one `--scenario`) combines the final
outputs of such runs instead of executing: the profiles must not repeat and
the runs must share one runtime identity, and selections that together cover
every declared profile give the result of one complete run. Unknown profile
IDs and scenarios without profile selection fail.

Completed receipts survive a later profile failure or process interruption.
An entry without completion establishes only where execution began, not a
scientific pass or the cause of interruption. Receipts do not resume numerical
work or replace the canonical aggregate acceptance checks.

Optional comparisons are selected explicitly: `manifold`, `mmg`, `ftetwild`,
`gmsh`, `vorocrust`, `poisson`, `omega-h`, `gmsh-metric`,
`gmsh-boundary-layer`, `planar-bands`, or `cad-curving`. They report missing
provider dependencies as `missing-dependency` and never act as native fallbacks.
`python tools/check_native_dependency_isolation.py --python 3.13 --all-native`
installs matching wheels, verifies missing-meshcore refusal separately, and runs
every entry in the canonical native scenario registry outside the checkout with
optional geometry-engine imports rejected. Scenario result names must exactly
match that registry; absent, extra, failed, missing-dependency, and skipped
results fail the gate. See the [native CAD guide](guides_native_cad.md) for the
installed gate and source-fidelity contract.

The local Homebrew MPI launcher required the explicit deployment setting
`HWLOC_SYNTHETIC='pack:1 core:10 pu:1'` and launcher arguments
`--bind-to none --map-by slot` to avoid an upstream hardware-topology startup
crash. This is not injected by any provider.

The QA extra installs SciPy and CAD typing packages. Native interfaces missing
from upstream declarations use narrow, runtime-checked protocols: the CAD edge
downcast and OpenVDB module, grid, accessor, and NumPy polygon outputs are
explicitly typed. OpenVDB remains lazily loaded. These boundaries require no
type ignores or unchecked casts and are exercised against the real libraries.

## Provider prerequisites and feasibility

VoroCrust source is available at
[sandialabs/vorocrust-meshing](https://github.com/sandialabs/vorocrust-meshing).
Its upstream build defaults to OpenMP, while the one-thread command above
disables it. Leave OpenMP enabled only when the upstream library and worker use
the same OpenMP-capable compiler. On Apple Silicon, the shown route avoids
assuming that Apple Clang supplies an OpenMP runtime.

Prime is an extraction feasibility decision, not an implemented provider.
The documented [Part API](https://prime.docs.pyansys.com/version/stable/api/_autosummary/ansys.meshing.prime.Part.html)
exposes zone/topology queries, not a direct cell-connectivity array route.
The [FileIO API](https://prime.docs.pyansys.com/version/stable/api/_autosummary/ansys.meshing.prime.FileIO.html)
can export Fluent meshes, LS-DYNA, and MAPDL CDB, so file-mediated extraction is
feasible in principle but requires format-specific semantic auditing.
[Prime Server](https://prime.docs.pyansys.com/version/stable/getting_started/index.html)
requires a licensed matching Ansys installation on supported Windows/Linux
systems; installing the Python client alone does not supply the server.

## Source association transfer

Topology adaptation carries existing geometry associations only through an
explicit source-kind transfer. `BRepAssociationTransfer`,
`ImplicitAssociationTransfer`, `SurfaceAssociationTransfer`,
`MappedReferenceAssociationTransfer`, and `NativeLayerCoreAssociationTransfer`
each validate their own source authority;
`ComposedAssociationTransfer` combines disjoint source namespaces and assigns
joint class codes without merging source identities. A transfer never invents
a correspondence for an unclassified target.

`ImplicitAssociationTransfer` retains an exact `AnalyticImplicitProfile` or the
`NativeImplicitSource` bound to its authoring profile or typed adaptive
discovery. It keeps the analytic zero-set and interior-region strata distinct
across splits and collapses. Profile projection or the retained source-bound
boundary query verifies target zero-set classes; a carrier's exterior alone
does not establish implicit boundary identity. Native implicit binding retains
the source identity and discovery data rather than recovering semantics from
equal compiled geometry.

`SurfaceAssociationTransfer` carries occurrence-qualified source patches and
trim curves for a current `MeshingDomain` chart. Refined sheet cells retain
their source patch, and trim-edge descendants keep their source curve interval
and orientation from the exact vertex interpolation stencil. Boundary
selections, interfaces, and orientation repairs require their own explicit
remap and are refused rather than discarded.

`mapped_reference_associations` binds target cells to mapped root-cell IDs only
when the target geometry retains exact root restriction ancestry.
`MappedReferenceAssociationTransfer` propagates those identities through
lineage; physical coordinate proximity is not a substitute for root-chart
ancestry. For a mesh carrying several independent source authorities,
`ComposedAssociationTransfer` preserves each namespace in separate
`GeometryAssociation` rows. Field values remain the responsibility of the
accepted mesh transition and the field-specific transfer action.

For native mixed layer/core adaptation,
`phydrax.meshing.NativeLayerCoreAssociationTransfer` binds the actual
`NativeLayerCoreSource` and volume specification. It
replays source wall, layer, core, mapped-root and material strata from their
retained authorities; an output association table or coincident physical
coordinates are not source authority. Exact geometry ancestry and complete
partitions are required for refinement and coarsening. A conforming layer/core
result retains its independently checked root geometry once, with current
geometry restrictions composed back to that root.
For a conforming mapped root, that owner also retains the actual reference mesh,
reference coordinate map, and reference-cell material assignments. Its exact
PLC carrier, overlap stencils and reference-column evidence remain bound to
the original reference source, not to physical coordinates. Reconstruction
replays those reference proofs, the complete reference prism partition, and
the physical cell-map compositions, corner and periodic identifications and
physical layer controls against the original mapped source. The mapped root ID
and archive recipe include these retained operands; earlier mapped root IDs or
carrier-only records are not interchangeable. Unmapped root semantics remain
unchanged.

Mapped physical results do not relabel those reference stencils or column
certifications as physical evidence: their corresponding physical result fields
are empty only when the retained root and current endpoint are independently
reproved. For conforming caps, a dedicated current source-chart witness owns
cap facet-edge claims only after exact complete source-chart coverage and
actual layer/core interface incidence are established; other source
occurrences, material sides and partial supports remain distinct.
The additional mapped replay scales with the retained reference and physical
cell maps, their root-chart localization and the complete column/periodic
incidence; the unmapped root retains its existing stencil and partition work.
Within one live operation, mapped root-association replay may reuse a freshly
computed root proof only for the identical source, request, mesh, geometry and
root objects, and only when that proof also established exact equality of the
complete regenerated and retained root chart banks. Otherwise replay performs
its full independent map comparison. The operation-local proof is not an
archive or a certificate issued by an ID.
Reference-entity containment uses exact canonical vertex, segment, triangle,
convex quadrilateral and whole-cell predicates for the standard volume families,
rather than enumerating subsets and solving an exact system for every point.
The per-operation cache is bounded; other supported entity shapes retain the
general exact-hull decision. This optimization concerns reference cells only and
does not approximate curved physical facets.
Repeated reference affine charts are solved once per bounded, operation-local
cache entry keyed by the complete exact corner bank and cell family; every
declared full chart is still compared, including charts with identical corners.

CAD curve-lift validation also prepares exact rooted patch endpoints once per
patch within that validation operation. Each curve endpoint retains its own
source and chart checks; subsequent validations prepare fresh endpoint data,
including after source changes or restoration.
Prepared sources also retain the actual patch owner and reuse its host interval
program for repeated fallback surface boxes. Earlier exact and specialized
bounding routes, explicit overrides, rounding, and refusal order remain intact.

Source-edge matching prepares closed, outward-rounded spatial bounds through
the native BVH owner. Carrier incidence and exact whole-chart restrictions
still determine accepted source support. Unmapped affine edge/face overlays
use the same conservative screening principle; mapped or nonrepresentable
cases retain their exact reference path.

Nearest-wall column proofs prepare the wall once per operation. Indexed queries
use an upper distance bound derived from actual wall geometry, then retain the
exact rational nearest-point calculation for every possible co-nearest support.
Source triangle identities, ties, and degeneracy refusals remain unchanged;
bounds outside the finite spatial index retain exhaustive exact evaluation.

Source-facet support on a target edge may cover an exact target interval rather
than the whole edge. Conversely, an original source edge may cross a target
face without being a target edge. Such support retains its exact source
parameter interval, occurrence, material sides and orientation. The existing
`GeometryAssociation.target_reference_pieces` distinguishes exact reference
charts from `phydrax.geometry.SourceBoundaryImagePullback` records. An image
pullback represents the subset of the **complete target-face map** whose
physical image lies in the recorded exact polygon or segment; its physical
coordinates are not target reference coordinates. A validated
`phydrax.geometry.SourceBoundaryFaceImageWitness` binds each image piece, and
actual incident target materials are checked independently. Partial support
does not classify an entire target face as an edge.

`GeometryAssociation.validate_source_boundary_support` requires the original
`association_source` for a source-edge segment in a target face. When mapped
ancestry is bound through a retained layer/core root, also provide the actual
`layer_core_root_geometry`. These operands permit source occurrence, side,
parameter and full-map reproof; witness IDs or restored association rows alone
are not substitutes. Independently validated scoped queries retain cap and
same-material core-carrier authority without asserting that an internal carrier
is an exterior material boundary.

### Surface-chart field transfer

`prepare_surface_chart_deformation` binds exact source/target material charts,
constructs rational overlap pieces, and retains the endpoint validity, global
embedding, source-fidelity, and physical-measure evidence. Supply the source and
target `SurfaceChartWitness` values and complete boundary chart covers for the
same `MeshingDomain`; a chart transfer does not infer a correspondence from
coordinate proximity.

`prepare_surface_chart_compatible_transfer` builds a full degreewise map between
two `FiniteElementDeRhamComplex` realizations. It integrates the canonical
reference form functionals over the exact material pieces and applies the
source-to-target exterior pullback, including cell orientation and twisted-form
actions. The returned `ComplexMap` carries the primal H1, H(curl), twisted
surface H(div), and top-form actions. Its `commuting_defects` are observed
coefficientwise residuals; the preparation refuses a map whose residual exceeds
the requested numerical tolerance.

`prepare_surface_chart_field_transfer(..., semantics="h1")` selects the scalar
degree-zero action, while `semantics="dg"` selects the conservative material
top-form action. These are not the same as a raw coefficient transpose:
`complex_map.adjoint()` is the Hilbert adjoint under the endpoint Hodge
pairings, and `complex_map.map(k).transpose_mv(...)` is the algebraic dual
pullback.

For cell-average finite-volume densities,
`prepare_surface_chart_finite_volume_contents` integrates physical source area
over each material piece, divides transferred content by target cell measures,
and retains the volume-weighted Hilbert adjoint separately from the raw
transpose. Its endpoint finite-volume coordinates must bind the same cell IDs
and physical vertices as the prepared surface geometry.

Their unstructured finite-volume plans accept consistently oriented triangular
2-manifolds embedded in 3D and retain intrinsic cell areas, edge lengths, and
owner-outward tangent-plane conormals.

`prepare_sphere_chart_compatible_transfer` and
`prepare_sphere_chart_field_transfer` use the retained homogeneous
projective-reference matrices and their nonconstant Jacobians. They do not fit
an affine map to sphere-cell corner images.


## Structured meshing failure evidence

`MeshingFailure` retains one `MeshingFailureEvidence` record alongside its
existing category, provider, stage, entity, and location data. The record
contains canonical requested and achieved quantity pairs, the failure
checkpoint, logical findings, and a deterministic evidence ID. Construct a
`MeshingDiagnostic` with `MeshingDiagnostic.from_failure(failure)` to preserve
those quantities and the same evidence ID in a meshing trace.

## Owner-local initial generation

The private generation owners in `phydrax.meshing._distributed_planar_generation`
and `phydrax.meshing._distributed_generation` produce local construction rows
before collective acceptance. Planar tile and seam identities are determined by
the source, request, and tile schedule; graph partitioning assigns the tiles to
the current `ExecutionGroup`. Each owner triangulates only its tiles and
exchanges seam coordinates until the shared seam sets stop changing. Surface
patches are assigned through the native graph partitioner. Each round, incident
owners first union their shared source-curve samples through the curve steward
and then regenerate their local charts from that common set, which is the serial
chart fixed point; physical refinement runs once after the seams close, so the
owner-local charts equal the serial charts patch by patch. A refinement that
would split a shared source curve is refused with `UNSUPPORTED_COMBINATION`
rather than published without incident-owner agreement. These exchanges carry
seam data and ownership metadata, not a global
mesh or candidate table. Source and request identities must agree on every
group member.

`phydrax.meshing._distribution.prepare_owner_local_cell_shard(part_name,
source_id, source_revision, contract, block_name, cell_kind, rows, group)`
publishes a sharded owner-local view of an ordinary triangle or tetrahedron mesh.
Each rank passes only its owned rows as `OwnerLocalCellShardRows`: owned cell
IDs, their global vertex IDs and exact coordinates, and the global IDs of
intermediate entities in the owned closure.

- Face neighbors are paired through hash-sharded facet records, and their rows
  are requested from their owners.
- Vertex owners are elected as the minimum incident-cell owner.
- The returned rank-local `MeshAssembly` carries a non-serial
  `OwnerLocalCellGeometry`. It holds the owned cells plus their exact face halo,
  the owned face-neighbor graph, a bound owner directory, and a coordinate-map
  authority.
- Empty owners participate collectively and publish empty views.

`MeshDistribution.owner_local_cell_shard_rows(rank)` selects one rank's rows
from an authored serial distribution, for example in test preparation. The
serial adapter `owner_local_geometry_record` remains for single-process
consumers; multi-rank overset exchange refuses its serial views.

`phydrax.meshing._device_generation` prepares an oriented simplex seed,
evaluates a complete device candidate batch, resolves uncertain source
predicates together on the host, and publishes a new seed only after exact
orientation checks of every generated simplex. Layout capacities are initial
allocation hints and grow as required up to native index addressability. Surface
candidate coordinates and normals require one host source-geometry batch, so
that route is reported as hybrid host/device execution.

These generation records retain owner-local arrays and canonical IDs; they are
not globally assembled or certified `CellMeshingResult` values. The three-rank
CPU/Gloo acceptance cases in
`tests/integration/test_distributed_meshing_generation.py` exercise planar
holes, shared curves on a multi-patch sphere, and a tetrahedral cube. Run that
coordinator test with `pytest -n0` so pytest does not nest another worker pool.
It is same-host process evidence, not accelerator or multi-host qualification.

