# Changelog

## Unreleased

### Removed
- CAD and meshing now use Phydrax's native substrate exclusively. Removed the
  optional external CAD/meshing engines, bundled worker sources, and their
  install extras. `phydrax[meshcore]` remains the compiled native route.
  Reading supported mesh and CAD file formats does not require their vendors'
  modeling or meshing engines.

### Fixed
- Adaptive interval quadrature refuses out-of-support breakpoints before evaluation.
  Polynomial proof receipts bind their actual binary64 coordinates and coefficients;
  replay resource refusals are distinct from invalid witnesses.
- Rao–Blackwellized backward paths include the likelihood of the full observation
  suffix. Refused event-driven quantum trajectories return only reached states.
- Residual-graph solvers apply factor derivatives without storing dense local Gram
  matrices. `solve_schur_system` returns a `SchurSolveResult` with the full residual,
  native status and nested work. Refresh numeric inverse factors before reuse.
- Refuse scalar-index narrowing for ephemeris bodies and exact lattice remaps.
  Domain sampling reports bounded exhaustion and returns the physical points that
  passed the predicate. Mesh edge reconnection requires the matching rebuilt companion.
- LU singularity admission scales with the operator; iterative refinement no longer
  promotes a fatal fallback. Wide power-of-two exponents cannot alias to small shifts.
  Metal profiler deltas require matching trials and a responsive bounded meter.
- Laplace capacitance solves retain one `linear_result` with per-conductor status;
  coordinate tangent results additionally distinguish the parameter axis. Tensor
  conformation transport reuses a single factorization across tensor components.
- Gaussian-process time-derivative orders refuse narrowing overflow. Correlated
  ratio estimation preserves synchronous group covariance without a scan of all
  observations per block. Invalid catalytic segments cannot commit later changes.
- Compute symmetric interval PSD margins with outward rounding and qualify
  half-line polynomial matrix positivity by exact coefficient and Gram replay,
  not a decimal coefficient tolerance.
- Sparse derivative plans now account for whole scatter windows and coincident
  replacement writers; empty scans preserve carry dependencies.
- Normalize narrow signed indices before wrapping against a longer axis on
  the pinned JAX frontend. `take` in clip mode still does not wrap negatives.
- PC and conservative FCI no longer use an untested gap as an observed empty
  separator. PC withholds equivalence-class certification when the orientation
  evidence is incomplete.
- Preserve signed overflow in real cylindrical Bessel Y and its argument
  derivative. Evaluate large complex Hankel waves directly, including the
  principal cut limits, instead of subtracting unstable series.
- Angular-spectrum propagation preserves the relative phase of near-axis
  modes on long paths without changing the outgoing or evanescent convention.
- Periodic BVH nearest queries now prune certified one-image intervals
  without changing radius inclusion, stable-ID ties, or out-of-box behavior.
- Fast single-case atomistic image displacements contract with the cell once
  without gathering one lattice matrix per edge. Ordered reductions are unchanged.
- VTKHDF temporal readers reuse validated offset vectors and read bounded
  point and cell field slices rather than materializing every step for each read.
- Backport the CUDA driver attribute ABI correction to the Windows PJRT
  recipe and scaled complex arithmetic and singleton real FFT corrections to
  the Metal recipe. These corrections require rebuilt companions.
- Analytic ellipse and ellipsoid measures prepare their Gauss–Legendre tables
  on the host and materialize them only during evaluation. Importing unrelated
  scientific workflows no longer requests float64 quadrature on the Apple GPU.
- Scale-safe norms retain the input's real precision in eager batched
  reductions. The Metal companion remaps returned scalar outputs when the
  MLX compiler deduplicates constants, preserving callback execution.
- Restore native triangulation for alpha-shape membranes and pore-flow topology.
  PFV tetrahedron limits apply during insertion, including virtual walls and periodic images.
- Checkpoint retries retain staged commit times. Production outbox acknowledgments
  and terminal records become visible only after their exact snapshot commits.
- Bounded task executors preserve reservations under concurrent submissions;
  failed output writers release their byte budget and stop further publication.
- Accepted-step triggers now fire once on an exact-threshold plateau, and
  atomistic campaign execution refuses unfinished transaction phases.
- PIC streams enforce their byte budget on the published representation, and
  CCSDS KVN readers refuse malformed metadata transitions.
- CUDA installation fault qualification isolates the installation it mutates.
  Metal dependency builds verify cached installed outputs before reuse.
- Align the frozen base dependencies with the native mesh codecs: `meshio` is
  no longer installed by the root lock. Admit JAX-compatible libtpu patches
  while retaining the exact observed build in qualification evidence. Keep
  JAX Privacy pinned to the version admitted by its DP-SGD profile.
- Drop unused MkDocs plugins and depend directly on `griffelib` for API docs.
- Deliver the PNPL notice and applicable third-party texts with each distribution.
  Restore the upstream notices for the wavelet catalog and host SGP4 routines;
  keep dataset attributions with the fixtures rather than in the root `NOTICE`.
- Eliminated MSVC `C4805` warnings in `native/meshcore/src/metric_gradation.cpp`
  and all GCC 10.1 `aarch64` `std::pair<double, double>` psABI notes across
  `native/meshcore` (`cdt2d.cpp`, `cad_faces.cpp`, `metric_layer_grid.cpp`,
  `metric_layer_transaction.cpp`, `metric_scalar_field.cpp`, and native tests)
  with bitwise-identical outputs across Apple Clang 17, GCC 13.3, and MSVC 19.51
  (74/74 native CTest, zero warnings/notes/errors).

### Added
- Exact rational PSD witnesses, bounded primal and transpose sensitivity
  enclosures for dense real solves, and source-bound polynomial branch tracking
  across complete parameter intervals.
- Declared Noether charges with separate symmetry, equation and force balance
  contributions; a signed-curvature geodesic manifold differentiable through
  flat space; integral twisted cellular cohomology with torsion representatives.
- `AIMNet2Potential.evaluate_features` evaluates the requested embedding and
  charge observables on the short-range graph without running energy heads.
- `phydrax[sklearn-interop]` installs the supported scikit-learn converter
  dependency independently of the `qa` extra.
- Native certified surface mesh repair (`phydrax.geometry.surface.repair_surface_mesh`,
  `repair_surface_arrays`, `SurfaceRepairArrays`,
  `SurfaceRepairPolicy`, `SurfaceRepairResult`, `SurfaceRepairEvidence`,
  `SurfaceRepairError`, `SolidWindingRule`, `SurfaceRepairStatus`) backed by new
  `native/meshcore` C++20 kernels (`phx_mc_arrange_soup`,
  `phx_mc_arrangement_extract_solid`, `phx_mc_arrangement_boundary_edge_count`,
  `phx_mc_surface_weld_and_clean`,
  `phx_mc_surface_fill_holes`, `phx_mc_surface_orient_and_prune`,
  `phx_mc_surface_closure_audit`) and an opt-in
  `SurfaceImportPolicy.repair_policy` hook on `import_surface`:
  - Single-soup exact self-arrangement over Attene/Cherchi indirect predicates
    with exact 3D arrangement cell decomposition (degree-≤-9 indirect-predicate
    radial edge sorting), signed-multiplicity coplanar cancellation, exact
    symbolic-ray + Kirchhoff integer winding propagation (with automatic
    Van Oosterom–Strackee generalized winding fallback on non-cycle/open soups),
    and optional zero-displacement radial-wedge pinch splitting.
  - Opt-in displacement-bounded spatial vertex welding (strict `max_vertex_displacement <= weld_tolerance`
    with optional fold-over guard), T-junction edge splitting, exact collinearity
    and link-condition sliver/cap cleanup, pinch-safe Liepa `O(k^3)` minimum-dihedral
    DP hole filling with optional refinement/harmonic fairing and exact
    `refuse_illegal_contacts` cap-collision verification, nested-cavity /
    generalized-winding shell orientation, debris pruning, and optional certified
    `mesh_remesh`/`mesh_certify` polish with bounded Hausdorff deviation. All
    geometry-changing switches default to disabled; use
    `SurfaceRepairPolicy.watertight_solid(...)` for the canonical solid preset.
- Restricted-Delaunay implicit volume candidates defer local map validity
  and global embedding to acceptance instead of proving them during
  construction. Facet refinement and source checks that steer it remain.
- Native 3D metric relocation can use correctly rounded source carriers
  inside declared Cartesian facets and on exactly witnessed Cartesian seams.
  Derived seam primitives do not add live constraints. Relocation retains
  source stencils, stable identities, and the existing metric band.
- Native metric adaptation can retessellate single-region Cartesian boxes
  in graded scalar (refinement and coarsening) or aligned anisotropic fields.
  Scalar adaptation spaces the box seams in metric length, relaxes interior,
  face, and seam sites, and repairs edges and tetrahedra via local-first
  augmented-Lagrangian L-BFGS without widening the strict `[1/sqrt(2), sqrt(2)]`
  edge band. The transaction preserves wall identities and records exact
  transfer stencils and positive-volume cell ancestry.
  `TetraMetricEvidence.retriangulations` distinguishes it from local
  tetrahedral edits. The counter is always stored but contributes to the
  evidence fingerprint only when at least one retessellation committed.
  Scalar box coarsening, wider initial site spacing, and local-first repair
  can change scalar output meshes and their IDs. Lazy source-cell grid and
  scalar-field initialization, compact source-cell records, target-planes-first
  ancestry pruning, split core/local binding, and fast unchanged-box export
  preserve outputs and identities on existing routes. Eligible completed boxes
  reuse committed measurements instead of rebuilding the full edge census; for
  the same mesh this preserves every public metric evidence field and
  fingerprint.
- Native 2D planar metric adaptation (`NATIVE_METRIC_2D`) can retessellate
  unprotected single-region Cartesian rectangles in graded scalar fields
  (`phx_mc_metric_adapt_2d_box`) in one transaction while enforcing the strict
  `[1/sqrt(2), sqrt(2)]` metric edge band and recording exact source-bound
  transfer stencils and positive-area cell ancestry (both rounded and exact
  lifted). `LocalMetricEvidence.retriangulations` counts committed transactions
  and contributes to `evidence_id` only when positive, preserving unchanged
  local-only and no-op evidence identities. Newly retessellated planar boxes
  can change mesh and evidence IDs. Rebuild native clients for the added 2D
  metric box entry points (`phx_mc_metric_adapt_2d_box`, `_sizes`, `_export`,
  `_free`).
- `benchmarks/native_meshing.py` now registers the 2D graded circle row
  (`metric-2d-iso` at 100,000 nominal cells / 99,954 triangles) alongside the
  nine 3D graded metric rows under `--metric-inputs`. All ten rows in
  `benchmarks/native_meshing_ceilings.json` enforce `allowed_ratio = 1.0`
  against the faster of quiet single-threaded MMG 5.8.0 and serial Omega_h
  9.34.13 on byte-verified inputs, retiring the former 3.5x timing allowance on
  10,452-cell 3D coarsening.
- Planar CDT refinement can seed an exact source-admitted interior lattice
  when the size target implies enough work to amortize the preflight.
  Generated sites can change mesh identity;
  authored vertices, hole domains and constraint ancestry are retained.
- Quadratic geometry validity prepares one ordered sparse derivative stencil
  per bank without changing exact verdicts, bounds, or geometry.
- Tetrahedral ring reconnection rejects forbidden diagonals before searching
  their subpolygons. It retains the same admissible triangulations, tie order,
  quality arithmetic and edit evidence.
- Completed scalar tetrahedral refinement directs its bounded polishing
  sweeps to lower-quality stars before the worst-cell repairs. The strict
  edge band is unchanged; the selected edits and output identities can change.
- Native CAD solids with compatible hard whole-wall protection use the
  native construction and two-sided certificate, reporting the protected
  bound after proof. Newly admitted requests can change mesh identity.
- Native quadratic CAD certificates accept bound exact nodal maps with
  exact affine corners and a separate outward rounding budget. When
  needed, a certified interior chart correspondence tightens two-sided
  bounds without moving mesh nodes or changing the authored trim.
- Tetrahedral quality improvement probes a known violating cell first
  during relocation, rejecting failed trials sooner without changing
  accepted edits or quality evidence.
- Direct native CAD tetrahedral meshing can target an upper affine dihedral
  angle as well as the lower angle. Compliance counts cells still above the
  cap separately from acute rim exemptions. An active cap changes plan
  identity and may change the mesh. The default leaves the cap disabled.
- Direct native CAD P2/P3 can request sampled scaled-Jacobian and
  determinant-ratio targets without relaxing the size cap or moving the CAD
  wall. Shaped requests can change mesh identity. Exact validity and
  deferred source certification remain separate. Rebuild native clients
  for the CAD volume construction and export ABI changes.
- Tetrahedral metric adaptation returns the audited source unchanged without
  allocating edit state when the native strict unit-band check passes.
  Admission reuses its extrema directly in the zero-edit evidence.
- Native tetrahedral no-op admission checks exact orientation without a
  floating filter pass and measures cell quality in bounded worker chunks.
  Metric gradation avoids a redundant input eigensolve on admitted fields.
  The strict band, output metric, and evidence identities are unchanged.
- Native tetrahedral adaptation can improve metric shape through
  closed-cavity reconnections with in-band new edges. The shape sweep leaves
  vertices and constrained facets unchanged and retains source-cell
  ancestry. Newly reconnected meshes can have new cell and evidence IDs.
- After reaching the metric band through edits, interior relocation can
  improve mean shape by retransporting the exact source metric without
  moving boundary or protected vertices or introducing violations.
- Native adaptation's shape sweeps preserve stricter requested completion
  lengths as well as the unit band.
- Shallow Cartesian-wall relocation can begin with a wall-ring proposal.
  Its source witnesses and edit checks are unchanged. Adapted mesh and
  evidence IDs can change where the new proposal is accepted.
- Native metric edits reuse ordered edge lengths while both endpoint
  identities and carrier revisions remain unchanged. Trial coordinates
  and tensor measurements still use the original exact-input path.
- Native metric adaptation batches fixed-width entity keys and skips
  unused source-face lookup tables, preserving entity order and identities.
- Native adaptation skips uniform organization sorting and already aligned
  metric row joins. Scalar physical gradation skips queue construction when
  all edge growth bounds already hold, while retaining final evidence.
- Physical scalar gradation measures each undirected edge once with
  bounded scratch, retaining the same rounded violation evidence.
- Exact isotropic CPU metrics reuse the scalar spectrum for size-bound
  verification and scalar gradation without changing metric or evidence IDs.
- Scalar metric gradation gathers edge coordinates in bounded worksets and
  reconstructs exact isotropic diagonal tensors directly. Tetrahedral no-op
  admission checks exact orientation in bounded worker chunks.
- Scalar gradation can measure ordered edge lengths with native workers.
  Tetrahedral no-op admission retains exact metric-length extrema without
  storing the complete metric edge-length bank.
- Tetrahedral no-op admission checks indexed exact orientation and reduces
  ordered metric quality natively, reusing exact per-vertex determinant
  terms. Rebuild the native library for the added entry points.
- Exact isotropic CPU size bounds compile only the consumed spectral
  evidence; the general bound checks and rounding margins are unchanged.
- Unlayered hex-dominant walls let free patch vertices repair skewed faces
  next to fixed features under the existing validity and fidelity guards.
  This can change the mesh and evidence IDs.
- Hex repair reuses ordered local incidence and committed face geometry.
  Polyhedral publication checks explicit loop vertex repetition in
  bounded worksets without changing topology identities or defect order.
- Octree hex-dominant candidates can be certified with `.prove()` without
  reconstructing the mesh. Unproved execution still skips cell and source
  certification. Rebuild meshcore for the native verifier.
- Octree hex smoothing refreshes independent face geometry and cell
  centroids with configured native workers. Repair order and mesh geometry
  are unchanged. Rebuild meshcore for `phx_mc_hex_dominant_build`.
- Layered octree hex walls tilt smooth layer columns rigidly about their
  wall vertex to repair skewed faces between layer cells. A tilt keeps each
  layer cell at least the control's `minimum_thickness_fraction` of its
  thickness, which `phx_mc_hex_dominant_request` now carries as
  `layer_minimum_thickness_fraction` (in (0, 1]). This can change layered
  meshes and evidence IDs. Rebuild meshcore for the changed request.
- Tetrahedral adaptation resolves full-width source lineage by direct key
  lookup, preserving all parents for smaller or mixed-width supports.
- Native metric carrier searches round fixed projection coordinates once
  and reject inexact undeclared-chart candidates at the first inexact
  coordinate. Carrier resolution order, exactness, and stencils are unchanged.
- Native refinement prepares fixed-wall lattice exclusions and the initial
  Euclidean proposal bank in ordered worker chunks. Proposal order,
  insertion decisions, and output banks are unchanged.
- Conforming Voronoi meshes center their interior lattice in the source
  box. This can change newly constructed mesh and evidence IDs; site
  spacing, wall clearance, and exact certification are unchanged.
- Voronoi repair rounds check exact-rounded exterior vertices before
  publishing the complete geometry. Only the final round exports exact
  vertices and cell measures; repair decisions and output banks are unchanged.
- Native CAD face sizing shares the nearest-chord traversal between its
  size floor and fidelity budget. Boundary grading visits the lower-bound
  child first; size and fidelity criteria are unchanged.
- P2 and P3 curving place surface-owned nodes on spherical charts by
  blending unit directions before applying the chart's physical frame.
  Curve-owned placement and the affine mesh are unchanged. Newly constructed
  curved maps on spherical charts can have new geometry and certificate IDs.
- Native single-material CAD solids can construct cubic tetrahedral
  geometry. Deferred proof checks the actual degree-three map, including
  both directed CAD trace distances; cold archive restore replays the same
  proof. Certified radial shells avoid implicit facet elimination.
  Rebuild native clients for the CAD trace and volume export ABI changes.
- Quadratic CAD curving groups edge incidences with the native stable key
  sort and prepares the repair workset only when initial validity requires
  it. Edge numbering, coordinates, and validity decisions are unchanged.
- Native affine tetrahedron location validates and packs the search tree once
  per live locator. Warm batches reuse the checked preorder and share common
  descent across nearby queries. The prepared handle does not change the
  locator's PyTree, identity, tie ordering, or numerical evidence. C clients
  use `phx_mc_affine_tet_locator_prepare`, `phx_mc_affine_tet_locator_query`,
  and `phx_mc_affine_tet_locator_free`.
  Python preparation snapshots caller-owned mutable input banks before native
  validation and keeps one handle owner under shallow and deep copy.
- Large native 3D point sets prepare Hilbert keys and copy coordinates into
  insertion order on the existing workers. Box quantization, stable key
  ordering, duplicate resolution, and all exported triangulation banks are
  unchanged across worker counts.
- Medium native Delaunay and regular 3D point sets can insert in parallel
  columns. A finite nonconflicting boundary cell is accessed only by the
  region that owns its shared face. Region-local walk addresses do not
  depend on the worker; symbolic point IDs and canonical outputs are retained.
- Uniform fixed-wall PLC recovery can prepare interior body-centered cubic
  sites directly from the source wall, then triangulate the wall and sites
  together. It adopts that triangulation only when it already recovers every
  requested wall face, and runs the same refinement, quality, and proof
  gates. Accepted meshes have new interior cell and vertex identities,
  independent of worker count; the authored wall and source identities do
  not change.
- Native tetrahedral refinement uses the configured meshcore workers for
  independent feature-size queries, including those in CAD volume fills and
  on meshes below the parallel triangulation cutoff. Query traversal,
  refinement order, persistent IDs, and quality evidence do not depend on
  worker count. The C ABI entry `phx_mc_tet_mesh_refine_circumcenters`
  replaces `phx_mc_tet_mesh_refine` and requires a worker cap.
- Nonperiodic tetrahedral metric adaptation now runs native edits with exact
  source-carrier checks and exports lineage for the public proofs and field
  transfers. An edit that would exhaust a native or target ID allocator
  reports identifier overflow before it commits; publication also refuses
  IDs outside the signed 64-bit public range.
  When first-order relocation stalls at a short boundary spoke, a bounded
  tangential search can recover progress without relaxing the metric band,
  source-carrier checks, or exact cell validity.
- Added the `plc_octree_hex_dominant` route
  (`HEX_DOMINANT_POLYHEDRAL_TRANSITION`): an octree
  core refined to half size at the boundary with exact inside/outside, one
  projected wall layer snapped to feature edges and corners, smoothing with a
  non-orthogonality and skewness descent and local repair, optional wall
  layers along wall normals (never thinner than requested, deeper along
  feature-curve columns where that lowers skewness). Every cell is published
  as a polyhedron with OpenFOAM face semantics (a non-planar face is the fan
  from its exact vertex average; requests use
  `CellFamilyPolicy(required=("polyhedron",))`, and a `cell_shape` marker
  gives the hexahedron fraction by shape); `prove=True` certifies cell
  validity (every cell a star about both its centroid and its exact vertex
  average, which smoothing and repair maintain), the global embedding and the
  boundary fidelity (220 to 285 s on the 77k to 98k cell rows, process peak
  13 to 22 GB, against about 5 s for `prove=False`), the proof-only fidelity
  preparation built on the first proved execution. `plc_hex_dominant`
  remains the route for trilinear
  hexahedra. Publication builds polyhedral connectivity from packed native
  faces (also for conforming Voronoi) and maps each published face to its
  native face through the cell's own face list; smoothing reuses the face and
  centroid geometry it has computed and the final repair search stops scoring
  a move that cannot improve (about 25 % faster, identical meshes). New
  benchmark rows `hexdom-{sphere,quadric}-{L0,L2}` (ledger F8, cfMesh
  `cartesianMesh` ceilings, timed with `prove=False`): all four are faster
  than cfMesh with every quality field at least as good, and each row's mesh
  certifies with `prove=True`. At convex feature curves wall layers do not
  wrap the curve: each side's layers stop at a corner hexahedron column along
  the curve, a curve segment whose chord lies farther from the curve than any
  wall edge from its patch gains a midpoint on the exact curve, and patch
  vertices next to the curve slide along their patch (quadric with 2 layers:
  Hausdorff 2.83e-4 to 1.905e-4, maximum skewness 0.992 to 0.745). The
  benchmark's surface-to-mesh distance is exact (it searched only the 16
  nearest triangle centroids).
- Polyhedron faces that are not planar are certified as the fan of triangles
  from their exact vertex average (`polytope_face_triangles`,
  `polytope_face_routes`): validity, global embedding (degree routes with fan
  exterior faces, shared-face contact on the fan) and PLC fidelity use the
  same triangles, and folded fans, loops winding more than once and zero-area
  loops are refused. The native star proofs decide fan faces too (apex carried
  exactly), with results identical to the rational proof. Declared identity
  change: PLC fidelity triangulates planar exterior faces by ear clipping
  instead of a fan from the first vertex, so fidelity-route certificates (for
  example curved conforming Voronoi) change; witnesses name a fan exterior
  boundary only when one is present.
- Exact polyhedral contact proofs scale to hex-dominant meshes: face
  incidence is read once per mesh, each cell pair's shared stratum is
  prepared once with fan triangles cached, common corners of piece pairs are
  compared as interned integer ids, and tetrahedron boxes are precomputed
  (conforming Voronoi with about 1e4 cells certifies in 110 to 150 s;
  certificates of the 1e3 rows unchanged). A cell pair's declared stratum is
  a list of convex pieces: shared vertices, shared edges, convex shared faces,
  the exact triangles (ear-clipped or fanned) of other shared faces, and
  proved straight chains or convex face unions; a contact is declared only
  when one piece holds it. Pairs sharing a bent edge chain through a 2:1
  hanging vertex now certify, and a notch of a non-convex shared face filled
  differently by the two cells is refused.
- Exact contacts of star-decomposed polyhedral cells are proved natively
  (`phx_mc_polyhedral_declared_contacts`: interval filter with exact
  fallback, on cells whose corners are exact rationals) against the declared
  shared vertices, edges, convex faces and face fans; only pairs it does not
  prove run the rational contact pass, so certificate decisions and digests
  are unchanged. Polyhedral star tables are built once per connectivity and
  shared read-only by validity, quality and audit. Hex-dominant rows certify
  in 220 to 285 s instead of 1,220 to 1,500 s; conforming Voronoi with about
  1e4 cells in about 96 s.
- Native certification kernels (cell-map validity, polyhedral star validity
  and decomposition, declared contacts, welded topology) run on meshcore's
  deterministic worker pool: a `parallelism` argument (from Python, the
  existing `exact_kernel_parallelism()` control) splits cells and pairs into
  fixed chunks whose size does not depend on the worker count, and results
  are byte-identical for every worker count. `PHX_MC_THREAD_SANITIZE` builds
  meshcore and its tests with ThreadSanitizer.
- `delaunay_3d` / `regular_3d` (`phx_mc_delaunay_3d` / `phx_mc_regular_3d`)
  take a `parallelism` argument: from 16384 points, after a sequential
  prefix, points are inserted by grid regions in parallel on the native
  worker pool (a region commits a cavity only when it owns every neighboring
  cell; border points are deferred to passes on shifted grids), and cells are
  canonicalized in parallel. The canonical output is byte-identical for every
  parallelism and insertion order (the symbolic perturbation is ordered by
  input index). The sequential build reads each neighbor's cached conflict
  classification once and visits only the three boundary-face vertices
  when identifying buried vertices in a regular triangulation.
- Native CAD surface and solid construction prepare faces in bounded batches
  on the meshcore worker pool. They assemble faces and report failures in
  source order; shared curves and volume construction are unchanged.
- Native CAD can certify single-material nodal P2 tetrahedra eagerly or
  through the candidate's `prove()`. The proof binds the actual embedded map
  and both directed boundary distances, including polar slivers and shared
  trimmed traces. Archive restore recomputes it.
- Tetrahedral refinement screens the live complex after lattice seeding
  instead of maintaining a queue of cells that may be removed by later
  seeds. The first refinement round keeps its Hilbert and cell-ID order.
- Native interior tetrahedral insertion checks reciprocal cone edge directions
  and slot capacity before mutating the mesh or publishing fresh IDs.
- Planar legalization retains unchanged neighbor links, preserving
  connectivity, canonical ordering, and constraint ancestry.
- Small native planar Delaunay calls export canonical cells and duplicate
  mappings in one native call, using a bounded caller-owned buffer.
- Native CAD failures before volume recovery report the surface stage and
  retain every curve interval and face finding with per-entity counts.
- Native CAD retries blocked faces with bounded subdivision of shared source
  chords. First-pass findings remain separate from the final result, and
  requested sizing and fidelity limits are unchanged.
- Bounded CAD retries reuse chart meshes with unchanged incident curve samples
  and preserve source-order assembly against the refined shared curve bank.
- Hex-dominant size compliance measures volumes and wall areas from the
  published face fans, including warped walls and cells without an ordered
  corner list. Compliance and result identities reflect the corrected
  measurements; mesh geometry and topology are unchanged.
- `prepare_bvh` builds its MEDIAN, SAH and MORTON topologies in meshcore
  (`phx_mc_bvh_build`), deterministic and byte-identical to the NumPy
  builders, which remain the path without meshcore; building over 1e6
  tetrahedra takes 0.5 to 1.2 s instead of 5.4 to 8.3 s.
- Native conforming Voronoi meshing (`plc_conforming_voronoi`, opt-in; the
  restricted-power route stays the default polyhedral fill for PLCs): one
  native call places conforming seeds (interior seeds mirrored across the
  surface by exterior ghosts, sharp-edge sector and corner seeds, a
  body-centered cubic interior, on a dyadic grid, deterministic) and returns
  the exact Voronoi cells of the interior seeds (closed, convex, exact
  circumcenter vertices). Nearly cospherical configurations are resolved by
  mirror-preserving seed moves first and a lone move only when those fail.
  Certification follows the boundary: exact `volume_plc` coverage when every
  boundary vertex lies on its facet (axis-aligned planes stay exact),
  otherwise the new `volume_plc_fidelity` schedule certifies a two-sided
  distance bound against `maximum_deviation` (default the cell size) through a
  distance-only `SourceBoundaryDistanceWitness` that accepts PLC sources;
  global-embedding identities write exact shell volumes beyond Python's
  decimal limit in hex. New benchmark rows `voronoi-{sphere,cube,torus,
  steinmetz}` (ledger F14, public `execute(prove=False)`): 1.5-8.2x faster
  than VoroCrust with smaller boundary distance and volume error on every row
  (cube rows exact), convexity decided exactly.
- Native prism layers `phx_mc_prism_layers` (`_meshcore.prism_layers`) grow
  layers from a closed oriented triangle wall, one column per vertex, with
  fitted normals and curvature-corrected columns at sharp edges; every prism
  is certified valid by its nine exact Jacobian terms and the top layer is
  certified not to self-intersect or meet the wall, with local thinning where
  a certificate fails; the core is meshed by the fixed-boundary tetrahedral
  pipeline. `prepare_boundary_layers` uses it for closed, fully grown triangle
  walls without split ridges, obstacles or periodicity (`FAIL` /
  `REDUCE_THICKNESS`; other walls keep the existing construction): level
  heights are measured from the smooth surface the wall vertices sample (on
  CAD walls the source surface to the fit's accuracy; on a coarse cylinder the
  rim columns fall up to 2.7 % short), a sector fit whose normal leaves the
  cone of its face normals falls back to the flat normal, and
  `BoundaryLayerEvidence.maximum_level_deviations` reports each level's
  largest departure from the wall triangles. Declared change to layer geometry
  and identities on those walls. `phx_mc_certify_cell_maps` certifies P1
  prisms natively (same statuses, endpoints and digests as the rational
  proof), `phx_mc_polyhedral_mesh_entities` / `phx_mc_incidence_order` build
  tetrahedron, pyramid, prism and hexahedron `CellMesh` topology with the
  generic numbering, and `phx_mc_point_triangle_nearest_distances` supplies
  the layer thickness evidence. The F9 sphere at h 0.1 takes 0.26 s for the
  public call instead of 126 s. Benchmark rows `layers-sphere` /
  `layers-quadric` (ledger F9) time the public call plus the core, interleaved:
  0.257 / 1.000 / 0.189 / 0.738 s against Gmsh 0.293 s and cfMesh 1.755 /
  0.444 / 1.105 s, with full true-distance depth, no thinning and no inverted
  cells.
- Native `LocalIncidence::split_boundary_edge` splits a boundary edge lying in
  two hull facets at a new vertex (the edge star's halves and the four facet
  halves with source and orientation kept), and `LocalIncidence::relocate`
  moves facet and segment vertices, revalidating only the facets and segments
  through the vertex and the star's exact positivity; both match
  `apply_edit_batch` / `apply_relocation_edit` verdicts and states (randomized
  differential test on cubes with declared planes) at a per-edit cost that
  does not grow with the mesh. `apply_edit_batch` admits the split of an edge
  between two facets of one declared-plane group off the exact edge when the
  point's exact position lies on the plane and the four halves keep their
  faces' projected orientation, which proves they tile the two facets.
- Native exact cell validity `phx_mc_certify_cell_maps` for P1 tetrahedra and
  affine or trilinear hexahedra on exact dyadic coordinates, including
  wide significands in the coordinate bank's sparse storage, used by
  `certify_cell_geometry_validity`: it reproduces the rational proof's
  statuses, directed determinant endpoints, depths and map digests bit for
  bit, so certificate and audit identities are unchanged; the rational proof
  remains the only path without meshcore and for subdivision, expanded
  margins or out-of-range values. `certify_cell_mesh` on a 967k-tetrahedron
  cube takes 17 s instead of 79 s, on the 1e6-cell F13 hexahedral parts 43 s.
- Welded-topology audit counts (facet grouping, orientation, open boundary,
  collapsed and duplicate cells, vertex and edge star manifoldness) run in the
  native `phx_mc_welded_topology` kernel when meshcore is loaded, with results
  identical to the host route (a 68-case differential on adversarial meshes);
  on a 1e6-tetrahedron cube `certify_cell_mesh` takes 7.8 s instead of 13.1 s.
  The host route now groups equal padded row keys correctly when a column
  spans both the padding sentinel and vertex 0, and an out-of-range lookup
  raises `ValueError`.
- Host cell-quality dihedral angles and solid corner measures run in meshcore
  (`phx_mc_quality_dihedral_angles`, `phx_mc_quality_solid_corners`) in the
  host formulas' binary64 operation order, bit-identical to the NumPy path,
  which remains without meshcore. Audit patch-zone adjacency, organization
  entity-id checks and `resolve_mesh_scope_rows` search all scopes of an
  entity set at once instead of per patch. Certified icosphere L6 (703k
  cells) executes in 7.6-7.8 s instead of 8.1-8.5 s with one facet, and in
  19.6-20.3 s instead of 23.4-25.7 s with one facet per triangle (81,920
  facets); certificate, association and result identities are unchanged.
- Native `LocalIncidence::collapse_boundary` and `swap_boundary_edge` collapse
  a facet or segment vertex into a vertex on its carrier (in place or with a
  moved survivor) and swap an exactly coplanar boundary edge between two
  facets of one group, decided and committed on the cavity alone with the
  same verdict and state as `apply_edit_batch` on the same single operation
  (a randomized differential test, including boundary insertions in between)
  at a per-edit cost that does not grow with the mesh; both refuse periodic
  and implicit-bound meshes.
- Native overset assembly `phx_mc_overset_assemble` for 3D affine-tetrahedron
  and trilinear-hexahedron parts: exact hole parity against walls,
  conservative cut cells, fringe layers, and donors certified after
  construction (exact orientation for tetrahedra, a Krawczyk-enclosed
  trilinear inverse for hexahedra) with repair by the next candidate;
  receptors without a certified donor are reported as orphans.
  `prepare_overset_connectivity` uses it for serial 3D tetrahedral and
  hexahedral parts when meshcore loads (hexahedral walls now work; 2D,
  polyhedral, curved and solid-query parts keep the existing path) without
  preparing finite-element geometry (cell banks in bulk, donor measures from
  the kernel; `evidence_id` may change by round-off), with a new `prove=`
  argument (an unproved connectivity is refused by `registration()`) and
  `OversetPolicy(fringe_donors=...)`, which falls back to a fringe donor only
  when no active cell contains the receptor. Every route (native, Python,
  partitioned) refuses 3D affine-tetrahedron or trilinear-hexahedron parts
  whose audit did not certify every cell valid. New benchmark rows
  `overset-hex` and `overset-tet` (F13) time the public
  `prepare_overset_connectivity(prove=False)` on parts built beforehand under
  `OversetPolicy(fringe_layers=1, fringe_donors=True)` and report the
  certified time, the kernel time, an independent donor check and the orphan
  counts under the default donor rule (8 hex and 116 tetrahedral at 1e4): 0
  orphans, 0.009 / 0.038 / 0.30 s (hex) and 0.010 / 0.033 / 0.21 s (tet) at
  1e4 / 1e5 / 1e6 cells on a loaded machine, against TIOGA's one-rank call of
  0.26 / 0.43 / 1.42 and 0.053 / 0.49 / 0.90 s. The public call on the 1e4
  tetrahedral case took 72.9 s and left 116 orphans before.
- Native BVH point queries over the one packed `PackedBVH`
  (`phx_mc_bvh_query_nearest_triangles`, `phx_mc_bvh_query_signed_distance`,
  `phx_mc_bvh_query_winding`, `phx_mc_affine_tet_locator_query`).
  `TriangleBVH.query`, `nearest_faces`, `winding_number`,
  `fast_winding_number`, the new `signed_distance(points, sign=...)`
  (`SignedDistanceSign`: `"pseudonormal"` or `"winding_number"`) and
  affine-tetrahedron `PreparedSimplicialCellLocator.locate` run them for
  concrete float64 inputs when the library is present. Single-thread
  throughput on the ledger's F10 inputs at 1e5 / 1e6 queries: closest point
  212k / 250k q/s, signed distance 217k / 254k, fast winding number 945k /
  1.09M, point location in 930,942 tetrahedra 902k / 1.38M (libigl one
  thread: 96k / 92k, 85k / 90k, 588k / 574k, 810k / 794k). `TriangleBVH`
  prepares dipoles and angle-weighted feature pseudonormals once per
  embedding (construction and `refit`).
- Native CAD fidelity verifier `phx_mc_verify_cad_fidelity`: directed
  per-triangle distance bounds between a finished CAD surface mesh and its
  exact source (interior, trim lens, pole and knot-line terms), with lazily
  built exact coefficient enclosures and interval jets for every CAD node kind.
  Its rows count once an independent review of the proof is complete.
- Native quadratic CAD node placement `phx_mc_cad_quadratic_nodes`: one P2
  node per tetrahedral edge on its curve or face (curve midpoint parameters,
  face midpoint UV), interior edges at midpoints, validity by the exact
  quadratic tetrahedron check, harmonic repair then straightening of failing
  cells with records.
- `TetMesh3D.from_recovery` adopts a PLC recovery's native mesh
  (`PlcRecovery3D.native`, C API `phx_mc_tet_mesh_create_from_plc`): it takes
  the recovery's cell adjacency and, for a mesh that is its own source bank,
  skips the coverage proofs recovery already established; `validate=True`
  repeats every check. The state equals the array-built mesh. Mesh creation
  after recovery takes 0.089 s instead of 0.365 s on the 2.5 M-cell stuffed
  torus benchmark surface.
- `NativeMeshingPlan.execute(prove=False)` returns a `CellMeshingCandidate`
  (the constructed mesh, uncertified); `candidate.prove()` certifies exactly
  that mesh. `prove=True` (the default) certifies as before.
- Native exact affine tetrahedron validity (`phx_mc_tetrahedra_validity`):
  exact determinant and quality-margin signs with a rigorous determinant
  bound.
- Isosurface stuffing (`NativeIntervalProgram.stuff_tetrahedra(..., levels=,
  lipschitz=)`, `phx_mc_implicit_stuffing`) runs on a graded body-centered
  cubic lattice: the uniform lattice within one spacing of the zero set,
  coarsening up to `levels` times away from it for a field with the given
  Lipschitz bound, through conforming red-green transitions; zero levels gives
  the uniform lattice. A solid reaching the lattice padding outside the box is
  refused, and edge tables grow with the cut count.
- `PreparedStuffedImplicitVolume.construct()` returns
  `StuffedImplicitConstruction` arrays (points, tetrahedra, outward boundary
  faces, vertex and cell ids); `execute()` publishes the `CellMesh` and
  certifies as before. The first lattice spacing comes from the certified facet
  bound; the native fixed-boundary quality pass runs only when the stuffed
  cells miss the schedule, improving before refining. `CellMesh` tetrahedral
  topology and `TetMesh3D.arrays()` are faster on large meshes with identical
  results.
- Native CAD geometry bundle (S2-A of the native meshing plan): every surface,
  3D curve and p-curve of a `MeshingDomain` becomes a node of one native
  geometry graph (`_native_cad_bundle.cad_geometry_bundle`, cached by domain
  identity) evaluated by `phx_mc_cad_geometry_evaluate` /
  `_meshcore.cad_geometry_evaluate`: values, first and second derivatives,
  first fundamental form, unit normal and principal curvatures. Straight-line
  kinds are template programs generated from their JAX `evaluate`
  (`tools/generate_cad_geometry_programs.py`); B-spline and T-spline kinds,
  placements, offsets, swept, mapped and trimmed kinds and surface-surface
  intersections are native nodes with truncated-Taylor jets. The interval
  lowering gains `cosh`, `sinh` and constant-index `scatter-add`; the
  interval-program point executors are internal C++ functions over a
  caller-owned workspace. Plane, cylinder, cone, sphere and torus templates,
  revolutions of a line profile and placements of these evaluate through
  closed forms of the source formulas (within 4 ulp of the coordinate scale
  of the template programs); surface-surface intersection curves and their
  p-curves take two source chart corrections and Newton polishing to
  rounding level, falling back to the source's 64 corrections.
- Native meshing kernels (plan `docs/plans/native-meshing-kernels.md`):
  binary64 point and jet executors of interval programs
  (`evaluate_points`, `evaluate_jets`); an exact volume certificate
  (`phx_mc_verify_volume`: positive cells, paired interior faces and a
  boundary equal to the given surface certify a tiling of the solid); and
  isosurface stuffing of `{f <= 0}` on a body-centered cubic lattice
  (`NativeIntervalProgram.stuff_tetrahedra`), whose quadrilateral splits
  through the smallest identity keep neighboring stencils conforming. The
  benchmark `python -m benchmarks.native_meshing` times each kernel against
  the best measured reference tool.
- Native C entry `phx_mc_triangulate(dimension, count, points, weights, options,
  mesh)` builds the 2D or 3D Delaunay (weights null) or regular triangulation
  with options; `PHX_MC_TRIANGULATION_CANONICAL` requests the canonical cell
  rotation and order of `phx_mc_delaunay_2d/3d` and `phx_mc_regular_2d/3d`
  (which keep it). Without it the cells are the same set, positively
  oriented, in an unspecified deterministic order, without the cost of the
  sort.
- Exposed `phydrax.geometry.source_entity_id` and
  `phydrax.interchange.save_composition_archive` and
  `phydrax.interchange.load_composition_archive` for source identities and
  composition persistence.
- The native interval program evaluates the tangent (opcode 28, after the
  elementwise power), so a function that contains `tan` lowers to it instead
  of being refused by the native and batched routes. A tangent row encloses
  each input interval with the kernel of the elementwise interval entry, the
  same doubles, and returns the whole line for an interval that reaches a
  pole. Programs without a tangent are lowered exactly as before. A library
  built before this change does not advertise the opcode, and lowering such a
  function against it is refused as an unsupported operation.
- `MetricMeshAdaptation` accepts `accepted_minimum_length`, the smallest metric
  edge length a `NATIVE_METRIC_3D` request accepts as complete. Edit phases
  still target the unit band; only the completion criterion and the unmet-edge
  evidence use the declared bound. Default requests keep their identities and
  behavior, and other routes refuse a declared value. Archives of metric
  adaptation requests carry the new field and must be rewritten.
- `TetraMetricProposalError` exposes actual coupled-proposal solver failure,
  finite resource demand, policy, and source binding. Audited local
  infeasibility prunes only its local model; failed numerical points are never
  accepted or converted to global mesh infeasibility.
- Staged model-archive field reads can explicitly retain immutable shared array
  ownership. Admission then charges each authenticated owner once, including
  unselected column validation, without widening archive limits or weakening
  corruption checks. Mutable reads retain independent buffers and occurrence
  accounting; selected fields remain inputs, not restored scientific authority.
- Staged model-archive selection traverses declared record fields, registered
  named-tuple fields, and canonical nonnegative tuple indices. Full archive
  admission and unselected-column validation remain mandatory; positions do
  not replace scientific owner and dependency bindings.
- Reconstruction qualification exposes the actual prepared refinement alongside
  its accepted result and supports an optional host checkpoint after physical
  reanalysis, before topology-result construction. Checkpoints retain the
  candidate fields, existing prepared spaces, compiled problems, and genuine
  solve/check evidence; writer failures propagate without fabricating a commit.
  Field-bank archives alone do not restore native solve evidence after process
  loss. Ordinary callers retain the existing scientific archive limits.
- The `native-tspline-locality` benchmark measures actual local and full-tensor
  refinement of one exact source at shared knot coordinates. Both solve the
  same manufactured Poisson problem, with independent physical-error estimates
  and separate preparation, compiler, execution and retained-storage costs.
- Native T-spline intersections use exact local rational Bézier extraction,
  interval source bounds and Krawczyk-certified graph branches against planes,
  quadrics, NURBS and T-splines. Tangent and non-graph cases retain typed
  unresolved parameter evidence; certified intersection p-curves are available
  to native trimmed surface meshing.
- `CadImportPolicy.maximum_placement_deviation` admits a declared positive STEP
  placement-error bound. `BRepPlacementEvidence` records each occurrence's
  pose error against its outward local-solid extent, including translation.
- `CadExportPolicy(intersection_approximation=CadCurveFitPolicy(...))` fits
  intersection edges and p-curves only after continuous coupled distance,
  parameter, surface-lift, branch-topology and trim-separation proofs. Export
  records the resulting geometry-changing transformation loss.
- `MeshingFailureEvidence` carries requested and achieved quantities,
  checkpoint, logical findings and evidence identity through `MeshingFailure`
  into diagnostic trace records.
- Native polyhedral adaptation accepts `PolyhedralAdaptationRequest`, including
  a well-formed unchanged result when a restricting plane cuts no cell.
- `phydrax.meshing.PlcSearchBudget` and `PLC_SEARCH_BUDGET` expose the canonical
  declared search budget used by `NativeVolumeSchedule`, without requiring
  callers to import the private native binding module.
- `linear_elasticity_form` has a structural sparse lowering. Its residual
  kernel defines the isotropic stress once, and the sparse operator is that
  stress's exact Jacobian, assembled as coupled `(cells, d·n, d·n)` vector
  blocks in node-major `(node, component)` order. Constrained elasticity
  reaches `linear_system(storage="sparse")` and native sparse Cholesky instead
  of being densified, and the native TPMS specimen compression solves with
  sparse SPD Cholesky under a declared factor budget.
  `FiniteElementDiscretization.assemble_cell_operator` accepts
  `coupled_components=True` for coupled vector cell matrices; existing
  diffusion, mass and tensor-diffusion assemblies are bit-identical.
- Omega_h adaptation results (`MeshAdaptationRoute.OMEGA_H`) archive and restore
  without re-running Omega_h. `OmegaHAdaptationEvidence.record` keeps the
  worker's result record in canonical form and `OmegaHFieldEvidence.field_id`
  the source field identity, so restore recomputes every evidence, partition,
  classification, field and result identity from stored inputs; identities are
  unchanged. `OmegaHAdaptationEvidence` takes the record and the session values
  (`session_id`, `identity_id`, `sequence`, `peak_rss_bytes`), and
  `OmegaHFieldEvidence` takes its field's name, transfer, diffusion tolerance
  and `field_id` instead of the field.
- `certify_single_source_shell` certifies face pairs of coaxial straight
  revolutions whose shared rims are stored as exact full-turn `CircleCurve`
  edges, through `certify_revolution_rim_pair` when the retained-branch proof
  refuses: each rim circle is proved exactly (center on the axis, frame
  perpendicular to it, radius, full closed turn) and lifts exactly onto both
  faces with opposed shell uses. Revolution cylinders with planar radial caps
  get a rooted source shell.
- Implicit root charts (`implicit_surface`, `implicit_adaptive_tetrahedral`)
  for non-smooth sources without an analytic profile: ellipsoids, sharp CSG
  unions and other piecewise fields. `PreparedIntervalFunction.evaluate_branches`
  returns, from the enclosure's own evaluation, per-box proofs that the traced
  map is smooth (every branch decided) or continuous. Faces whose chart proof
  stays on proved-smooth boxes keep interval root charts. Faces that meet a
  crease take a certified root-witness distance bound, named
  `ImplicitRootChartEvidence.bound == "root_witness"`. Fidelity is the maximum
  over both kinds of face; coverage of crease faces stays unresolved. Host
  interval evaluation of a program with min/max now tracks value identities.
  A decided selection, or a selection between equal values, decides the
  comparisons of JAX's min/max derivative rules. A reduction's attaining count
  is at least one. Sharp-CSG gradient and Hessian enclosures therefore stay
  finite, which adaptive discovery of unions also relies on.
- `TrigonometricLevelSet` nodal TPMS sources with certified critical levels:
  `certify_trigonometric_critical_levels(table, value_resolution=...)` takes a
  declared cover resolution, and `TrigonometricCriticalLevels.separate(level)`
  refines only the boxes meeting a requested level until it is separated, a
  Krawczyk critical point or exact quarter-lattice critical value is proved, or
  binary64 resolution is reached; `TrigonometricSingularLevelError` carries
  that separation evidence.
- Periodic quotient discovery of trigonometric (TPMS) level sets through
  `discover_periodic_trigonometric_surface`, with quotient surface topology
  (components, Euler characteristic, genus) and `PeriodicLatticeMetrics`
  (enclosed solid fraction and porosity, measured area). The quotient region
  is filled as a certified periodic tetrahedral mesh whose paired cell-face
  caps are exact lattice translates (interior cap edges are authored PLC
  segments) and which adapts through the orbit-locked periodic metric owners.
- Finite lattice specimens: `construct_lattice_specimen_surface` and
  `mesh_lattice_specimen` clip a lattice region by a `Box`, full `Cylinder` or
  `Sphere` (`SpecimenEnvelope`) through the opt-in open-boundary discovery
  `discover_clipped_implicit_surface`. Creases are certified by
  `discover_parametric_chart_curve` on each envelope chart. Chart cells that
  fail the whole-cell tests are proved locally (subdivision edge root counts
  and a sign-definite directional derivative), so a near-tangency no longer
  raises the whole specimen's lattice level. A crease tangent to the envelope
  raises `LatticeSpecimenEventError` with the `tangency` evidence. Short
  implicit-face edges are collapsed onto existing vertices before the fill.
  The implicit-face fidelity bound is certified per triangle and is now
  always finite. The gradient-flow bound takes the better of the
  componentwise interval and a centered form about the triangle centroid as
  its gradient-norm lower bound; the componentwise interval alone contains
  zero wherever the normal turns across the box, which had left the bound
  infinite. A triangle it does not prove is split at its edge midpoints,
  only where the Taylor term still dominates. A triangle still unproved
  takes the root-witness bound (`e/√3` plus the vertex root distance).
  `TrigonometricLevelSet.thickness_distribution()` reports a sheet's measured
  chord-thickness distribution beside its certified minimum.
- Fixed: curvature edge proofs in chart crease discovery stop at a certified
  dip instead of bisecting it exponentially, which had hung the tangency test.
- Periodic cell homogenization: `PeriodicCellProblem` solves effective
  conductivity (three unit gradients) and linear elasticity (six unit Voigt
  strains) on a periodic tetrahedral quotient mesh. Unit cases are
  `PeriodicHomogenizationCase`s. P1 fluctuations live on the vertex orbits
  (`PeriodicSimplexSpace`); each connected component is gauged by one pinned
  DOF. The supernodal Cholesky is factored once for all cases.
  `PeriodicHomogenizationResult` carries Hill–Mandel audits, the energy-form
  and symmetry cross-checks, and a measured (not imposed) cubic-symmetry
  defect.
- Fixed-topology lattice design through `prepare_periodic_implicit_realization`.
  It takes the certified periodic fill, refuses a fill discovered from another
  source, and derives its projection root tolerance from the fill's recorded
  contour root-error bound.
  Level, sheet half-width and cell scale are `DesignState` parameters. The
  realization gives JAX sensitivities of the volume fraction and of the
  homogenized tensors (`PeriodicCellProblem.solve_realization`). A certified
  critical-gap exit, sign-pattern change, inverted cell or projection failure
  is a status event: it poisons derivatives, and
  `require_sensitivities()` raises `PeriodicImplicitRealizationEventError`.
- Lattice solid export: `export_lattice_solid` writes a certified specimen, or
  the closed boundary of one lifted periodic cell, as STL or 3MF through
  `export_surface` and returns a `LatticeSolidExport`. Solid export requires a
  closed, oriented 2-manifold certificate (`SurfaceValidityCertificate` from
  an audit requiring closed, outward-oriented components); a failure raises
  `SurfaceSolidCertificateError` with the audit. STL is declared lossy with
  respect to the source (`stl_lossy_with_respect_to_source`) and needs
  `allow_lossy=True`. `lattice_solid_surface` returns the exported
  `SurfaceModel` and its fidelity bounds.
- Native 3MF surface export (`SurfaceFileFormat.THREE_MF`, `.3mf`, catalog
  profile `3mf`, write only): one closed model object with bit-exact binary64
  coordinates, the 3MF unit, and source, provenance and certificate metadata,
  in a deterministic package that is decoded and compared before publication.
  Every 3MF write requires the closed, oriented 2-manifold certificate. The
  STL catalog profile now lists `source-and-solid-certificate` among its
  losses.
- The `native-tpms` meshing qualification scenario has five profiles:
  - a gyroid sheet cell (quotient topology, exact face pairing, the certified
    volume fraction against an independent quadrature, and homogenized
    conductivity with proved isotropy);
  - a Schwarz P network (fraction 1/2 proved by symmetry, network and
    complement components);
  - certified singular refusals for Schwarz P;
  - a diamond specimen clipped by a cylinder (creases and caps, a certified
    solid, elastic compression with a discrete energy bound and a patch test,
    and volume and porosity oracles);
  - an independent-process cold restore of a periodic cell.

  The change also adds `examples/native_tpms_lattice.py` and the
  phase-separated `benchmarks/tpms_lattice.py`.
- Registered T-spline CAD-to-analysis qualification now covers nonconstant
  weighted-field prolongation, fixed-route derivative oracles, manufactured
  surface Poisson analysis, and independent-process archive continuation.
- Explicitly absent native radius-edge targets through
  `NativeVolumeSchedule(radius_edge_bound=None)`, preserving numeric defaults,
  request identities, retained sizing and geometric validity checks.
- Native fixed closed-cap core sources with retained coordinate-frame,
  occurrence and internal-interface authority, plus source-bound automatic
  PLC power sites and certified regeneration publication.
- Selected periodic-power construction and compact resident source banks,
  with remote face witnesses checked during independent cold reattachment.
- Public native B-Rep archive save/load functions in `phydrax.interchange`
  and canonical native source constructors in `phydrax.meshing.providers`.
- Canonical candidate profiles for fourteen native CAD/meshing workflow
  families, including T-spline CAD-to-analysis, with explicit CPU/binary64
  support and required scientific, cold-restoration, and installed-native
  gates. Registration does not imply release or campaign completion.
- Source-bound quad cross-field requests drive validated native recombination,
  with distinct field-dependent topologies, feature/valence/quality checks, and
  independently reconstructed field-layout events on accepted results.
  `SurfaceMeshingSpec.cross_field` and
  `CellMeshingResult.surface_quad_field_event` intentionally change canonical
  request/result PyTrees, archive field sets, and fingerprints, including
  absent values; historical exact artifacts are not relabeled as current ones.
- Mesh adaptation objectives distinguish default `meet-target` stopping from
  explicit `improve` intent without changing the physical target or relaxing
  candidate feasibility, reanalysis, or strict-improvement requirements.
  Intent is included in canonical objective and decision identities.
- Prescribed-boundary rational B-spline surface bridges with exact parametric
  C1/C2 seam construction, sufficient global embedding and source separation
  proofs, and an explicit B-Rep-to-manifold second-geometry-jet binding.
- Owner-local finite-element material sites declare global cell, quadrature-rule,
  reference-site, and placement identity. Portable checkpoints retain committed
  and trial state, versions, ownership, and physical continuation inputs.
- Owner-local finite-volume continuation retains cell-addressed material,
  history, typed RNG, and clock banks across independent-process restoration
  and repartitioning. Accepted-only auxiliary updates preserve rejected state.
- Authored planar source translations for mesh motion, with independently
  constructed successor sources, coordinate-currentness checks, and rollback
  against the declared source revision.
- `SurfaceEnvelopeSource(envelope_mode=...)` selects the band-remeshed surface
  (`"remeshed"`) or the kernel's marching-tetrahedra surface and kept volume
  (`"kernel"`). `generate_plc_volume(carrier=...)` refines a kept volume in
  place. Envelope sources, their witnesses, open authored sheets and their
  queries now restore from native archives. The mode is part of envelope,
  witness and reproduction identities, so existing envelope IDs change.
- `MarkedMeshAdaptation(inherited_cell_markers=...)` carries named cell markers,
  including material markers, through exact bisection ancestry; unsupported
  routes and unknown markers are refused.
- Periodic bisection coarsening removes a vertex only together with all its
  lifted copies, and compatible de Rham transfers on 2D bisection coarsening use
  the exact coarsening partition.
- `NativeVolumeSchedule(shape_strength=...)` distinguishes gated (`HARD`, the
  default) from aimed (`SOFT`) radius-edge and dihedral targets. Soft targets
  refine identically and publish unmet rows as evidence. Validity, size,
  fidelity and coverage gates are unchanged, and hard schedule identities are
  preserved.
- Native PLC volume acceptance exempts quality rows proved forced by the authored
  input: dihedral rows at a ridge whose exact input angle is below the target,
  and radius-edge rows on cells whose face sits at an authored facet angle α
  with 1/(2·sin α) above the bound. Each exemption is reported with its exact
  input angle and achieved value; all other quality rows remain hard findings.
- Structured multiblock routes accept interface `PatchControl`s that select every
  source facet between one region pair, publishing the material-interface patch
  and refusing partial selections.
- Exact periodic vertex-interpolation stencils may carry `RadicalElement`
  weights for exact algebraic periodic carriers. Rational weights keep their
  existing payload and stencil identities; `RadicalElement` values are now
  immutable, and purely rational radicals canonicalize to `Fraction`.

### Changed
- CPU physical gradation of coordinate-diagonal anisotropic metrics solves
  the fixed point of each axis size instead of stopping sweeps at the edge
  tolerance. Changed entries and gradation evidence can differ; unchanged
  entries retain their bits. The bounded sweep still handles conflicts with
  the declared size or anisotropy limits.
- Graded tetrahedral adaptation benchmark ceilings bind MMG3D results to
  the regenerated source and target digests. The authenticated 10,452-cell
  coarsening row allows 3.5× its original construction time. Graded rows
  must now also beat MMG3D's worst-cell shape, separately from completion,
  orientation, mean shape, and metric band share.
- The MMG3D benchmark driver can compare a small graded tetrahedral
  fixture on shared inputs and report construction, certification, and
  edge refusal evidence separately from the original size ladder.
- Planar native meshing computes the same Hilbert insertion keys with
  grouped coordinate-bit transitions. Quantization, tie ordering, and
  triangulation outputs are unchanged.
- Native 3D boundary edits reuse exact source-facet coverage and rim
  indexes across edits of the same mesh. Witness, orientation, coverage,
  and rollback checks are unchanged.
- Tetrahedral metric adaptation commits an interior collapse into a moving
  free interior survivor through the cavity-local route instead of copying
  and auditing the whole mesh. The cavity is both vertex stars, and
  orientation is checked at the survivor's new carrier; verdicts and
  committed states match the batch route.
- Tetrahedral metric adaptation queues only relocation at a deeper
  relocation stage step, seeded by the endpoints of out-of-band edges. The
  in-band quality stages search within two vertex rings of those endpoints
  instead of the whole mesh. Band, orientation and stall checks are
  unchanged; adapted meshes and evidence IDs can change.
- For explicit scalar tetrahedral metrics, the first refinement pass sequence
  defers splits that would immediately create a short spoke. Unrestricted
  splitting remains available before stall. This changes edit order and can
  change target mesh, transfer and evidence identities.
- Hex-dominant smoothing omits derivative terms from faces and cells
  without a movable interior vertex in their stencil. Reduction order
  for movable vertices and all validity checks are unchanged.
- Hex-dominant smoothing screens independent cells in parallel before
  replaying the existing ordered rollbacks. Cells touched by a rollback
  are still rechecked on the changed geometry.
- Native metric relocation reuses stationary corner log determinants and
  stationary squared edge lengths within each search. Shape scoring reuses
  the orientation determinant and band spoke measurements when their
  direction agrees. Quality reduction order and accepted edits are unchanged.
- Explicit tetrahedral adaptation tries coarse-step tensor relocation
  and coupled short-edge repair before exhausting finer single-vertex
  steps. Coarse exhaustion cannot certify a stall. Edit order and
  adapted mesh identities can change; the band and embedding checks do not.
- The bounded tensor search uses fewer optimizer steps for short-edge
  cages and screens edges whose endpoint norms are both inside the
  inset band. The exhaustive budget and final edit checks are unchanged.
- After net refinement of a scalar tetrahedral metric, post-completion
  polish runs at most three topology sweeps and four interior mean-shape
  sweeps before the existing worst-cell repair. The incomplete-band search,
  coarsening, and tensor routes retain their limits and exact edit gates.
  Refined mesh and evidence identities can change.
- Native metric adaptation skips an unused shape measurement when a
  relocation strictly improves the edge band. Shape still decides
  equal-band moves and is still reported by the relocation proposal API.
- Scalar metric gradation skips the constrained spectrum solve when every
  log-eigenvalue shift is zero, retaining the rounded tensor and its
  edgewise gradation evidence.
- `NativeMeshingPlan.execute()` now returns an unproved mesh candidate.
  Where supported, `candidate.prove()` certifies that mesh later. Certified
  octree hex-dominant meshes and owner-local execution require
  `execute(prove=True)` up front.
- Native interval sine and cosine use a certified small-angle fast path.
  The trigonometric interval benchmark rises from 0.88 to 10.16 million boxes
  per second without loosening the enclosure. Endpoints with uncertain
  rounding and boxes outside the small-angle range use the original proof.
- Large native BVH query batches honor `PHX_MESHCORE_THREADS`. The same
  prepared tree is shared by all workers, and each output row retains its
  serial arithmetic and tie breaks. Queries no longer build pair-stream
  extent data. Rebuild meshcore with Phydrax for the updated query ABI.
- Native BVH point queries reject non-3D tree bounds and mismatched simplex
  counts before passing buffers to meshcore.
- Native affine CAD meshing certifies exact planar material regions with
  convex trims and a manifold exterior, including shared interfaces, labeled
  refinement, and archive replay. Certificates bind the actual coordinate
  map and per-triangle bounds; archives with the previous native CAD record
  fields are refused.
- Planar refinement reuses cavity point lookups and writes triangle slots
  with their final neighbors, preserving mesh output and constraint ancestry.
- Native 3D Delaunay and regular triangulation emit original input vertex IDs
  when collecting finite cells, avoiding a separate remapping pass. Output
  order and vertex maps are unchanged.
- Parallel 3D Delaunay and regular triangulation bin only vertices admitted
  through the current insertion window and reuse unused slot ranges in order.
  The million-point comparison is about 4–5% faster at four and eight workers
  with identical cell and vertex-map bytes.
- Parallel 3D Delaunay and regular triangulation reserve disjoint cavity
  stamp ranges per region, removing the atomic increment per insertion.
  Cone linking uses fixed corner indices and preserves canonical output.
- The 3D Delaunay builder avoids repeated cell and constraint checks only
  while it owns an unlabeled complex. Labeled and edited complexes retain
  their checks; exact predicates and canonical output are unchanged.
- Point-set triangulation exports only the cells and vertex map it returns.
  A million-point 3D run uses about 90 MB less peak resident memory on
  macOS. Constrained meshes still export their boundary and source records.
- Native point programs skip initializing workspace entries that the bytecode
  overwrites before reading. Entries read as seeds keep the same values and
  block order. The polynomial benchmark rises from about 252 to 303 million
  points per second with identical output. Interval and jet execution paths
  are unchanged.
- Supported affine CAD single solids certify the same native mesh produced
  with `prove=False`. Proofs cover chart partition, surface embedding,
  source-shell admissibility, CAD fidelity, and volume coverage. Certification,
  transfer, and restore verify the complete source-association bank, including
  material sides and residuals. Restore replays exact curve-split intervals and
  checks the represented coordinates. Multi-solid interfaces, protected
  features, unsupported source kinds, and layer/core requests keep their
  existing routes; quadratic CAD candidates are not admitted for proof.
- Native CAD solid certification admits regular conical frusta when the
  exact profile has nonzero axial rate and stays off its rotation axis
  throughout the certified chart. Apex and axis crossings remain refused.
- Native CAD certification proves both exact seam identifications and the
  rectangular trim homotopy of full-turn ring tori. Partial torus trims
  retain their existing proof path.
- Overset preparation places validated host arrays in bulk, avoiding eager
  JAX compilation for individual fields on the default device. Explicit mesh
  placement, donor evidence, and connectivity identities are unchanged. The
  10,000-cell tetrahedral benchmark's first construction call falls from
  123–133 ms to 49–52 ms on macOS; repeated calls remain about 7 ms.
- Native local boundary edits can validate a caller-supplied affine source
  stencil for a witness-free collapse survivor or relocated vertex. The
  stored coordinates must match the combination exactly and its nonzero
  support must belong to every required source group. Existing geometry
  checks still apply; invalid stencils leave the mesh unchanged.
- Tests: the layer/core mixed round-trip strata test runs in the normal suite
  again (447 s, 3.3 GB peak; it was deselected after exceeding 16 GB). The
  exact layer/core adaptation pipeline costs about 75 ms and 0.5 MB per cell,
  so the fixture uses a 0.12 core offset (1,280 cells, same topology classes)
  instead of the archived 0.03 ridge (20,480 cells); `_archived_ridge_source`
  takes `core_offset`, whose 0.03 default keeps the archived profile.
- Certified polyhedral meshes (`prove=True`): exact star validity and star
  decomposition of vertex-defined polyhedra run natively
  (`phx_mc_polyhedral_star_validity`, `phx_mc_polyhedral_star_decomposition`)
  on exact rational vertices (integer rows over each cell's common
  denominator, interval filter with exact big-integer fallback) with identical
  certificates, the Python proofs remaining for meshes without meshcore and
  undecided cells; domain-coverage source matching is screened by outward
  boxes and binary64 separation before the exact overlap test, and contained
  triangle overlaps are taken directly; coverage overlaps, shell measures and
  face triangulation are batched with identical results. Certified conforming
  Voronoi at ~1e3 cells: cube 18.9 s, sphere 27.0 s (from several minutes),
  certificates unchanged.
- Native prism layers on CAD walls are measured from the source surface:
  `phx_mc_prism_layers` takes optional per-corner source frames (unit normal
  into the layer domain, shape operator); a smooth sector framed at every
  corner takes its normal and curvature from them instead of the vertex fit.
  `brep_layer_core_source` evaluates the frames from the source patches
  (`inward_source_frames`; corners at singular chart points such as cap
  centers and poles carry none and are fitted) and passes them to
  `prepare_boundary_layers(..., source_frames=)`. Levels on a coarse CAD
  cylinder now lie within 1e-5 of the closed form, rims included (previously
  up to 2.7 % short); bare STL walls are unchanged. Declared representation
  change: `BoundaryLayerMesh` gains `source_frames` (validated, in
  `result_id`, archived; field order, PyTree structure and result ids change),
  and cold restore reproves the columns from the retained frames, so forged
  frames are refused.
- Size compliance judges the quantity each producing kernel bounds, declared
  once per route in `SIZE_COMPLIANCE_DECLARATIONS` (`phydrax/meshing/_sizing.py`,
  documented under "Size compliance" in the meshing guide). The native CAD
  solid route judges the p50/p95 circumradius of the scoped boundary triangles
  against h/sqrt(2), the chart kernel's bound (report rows
  `size:<control>:p50_circumradius` / `p95_circumradius`; CAD compliance report
  ids change); S3 / PLC volume boundary faces keep edge <= h; every other
  route's size statement is unchanged and recorded in the table. The
  `phx_mc_cad_mesh_solid` documentation states that the CAD volume passes h
  unchanged as the circumradius target.
- Fixed-boundary PLC recovery refuses a source triangle whose smallest-angle
  sine is below the 2^-22 relative-determinant floor before meshing
  (`UNRESOLVED` / `INVALID_FACET`, naming the triangle and its polygon, with
  the sine and the floor as failure evidence), since no cell on such a face can
  clear the floor. Tetrahedral improvement accepts an edit only if it lowers a
  stated residual (cells below the floor, then the mesh's lowest score and how
  many cells have it, then the total score deficit, then the cell count),
  which bounds the insertion/collapse churn on hostile fixed boundaries (a
  flat-seam sphere: 164 s -> about 18 s for refinement and improvement).
  Declared output change: improved meshes on several reference surfaces differ
  by at most a few tenths of a percent in cell count, with unchanged quality
  and unmet counts.
- Process-lifetime host caches keyed by open element degrees, orders,
  polygon arities, kinematic topologies, quadrature orders and trigonometric
  tables are bounded (the trigonometric table store is least-recently-used),
  and custom-JVP interval extensions are registered weakly, so evicted tables
  are released; results are unchanged.
- Planar Ruppert refinement ranks bad triangles in exact badness buckets with
  Triangle-style FIFO order inside a bucket, reuses split and flipped slots in
  place, writes cells directly in canonical order, sorts few spatial keys with
  a stable comparison sort, and Python reads native meshes through one fused
  copy (`phx_mc_mesh_shape`, `phx_mc_mesh_copy_all`). Declared output change:
  the ring 1e3 and 1e4 refinement rows (1,782 -> 1,758 and 10,170 -> 10,168
  cells, minimum angle 20.079 -> 20.112 and 23.877 degrees; guarantees
  unchanged); every other planar output is identical.
- Fixed-boundary tetrahedral refinement with a size field (CAD volumes,
  surface to tetrahedra) first fills the interior with the body-centered cubic
  lattice whose cells meet the circumradius bound (cube edge 4 * 0.98 * h /
  sqrt(5), turned off the axes, half a spacing clear of the boundary, only
  where the field is within 2 % of its minimum), then runs circumcenter
  refinement and improvement as before; every cell still has circumradius at
  most h. Seeding is skipped when the recovered mesh has a cell that is not
  measurably positive, the precondition of exact insertion. The CAD quadric at
  h = 0.02286 on Gmsh's surface gives 485,602 tets instead of 885,782 (0.69x
  Gmsh HXT) with 30 % fewer volume cycles. The surface-to-tetrahedra benchmark
  rows now request the mean surface edge h, the size HXT gets (it was
  1.75 * sqrt(3/8) * h). Declared output changes: the sphere, torus and CAD
  volume meshes and their fingerprints.
- Lattice seeds are located from their lattice neighbors instead of by one
  visibility walk from the previous seed, which stopped at the first
  constrained facet (or after 100,000 steps) and silently dropped interior
  seeds out of its line of sight. Seeds joined to their nearest BCC neighbors
  (0.866a apart, each at least 0.5a from every facet) form groups wholly
  inside one region or wholly outside; each seed walks from an inserted
  neighbor's star without re-entering a cell, a stuck walk tests every live
  cell, and a seed is dropped only when no cell holds it. On the restricted
  torus at facet edge 0.072 the walk had lost 1,959 of 6,503 interior seeds;
  that row falls from 96,223 to 77,989 cells and about 16 % fewer
  instructions, the 0.025 torus from 2,180,266 to 1,522,202 cells (26 % fewer
  instructions). Sphere, grid-torus and CAD counts change by at most 0.004 %
  (a seed on a cell face may now be located in the other cell holding it);
  declared output change.
- Lattice seeding lists its sites sparsely, cell by cell of the recovered
  mesh where the target qualifies, instead of in a dense table over the
  bounding box at the field's smallest size, so its memory and time follow
  the seeded volume: on a 100:1:1 bar the refine call's memory growth drops
  from about 190 MB to 9 MB, seeding on a graded cube from 0.51 s to 0.016 s,
  and a cube graded 0.002-0.02 no longer exhausts memory. Seed order is
  unchanged, so every output is byte-identical.
- Native planar triangulation: `Triangulation2D::edge_index` is written as
  selects with the same result as the scan, so Apple clang compiles it without
  branches; Ruppert refinement cycles drop 5-9 % on Apple clang, GCC is
  unchanged, and all planar and 2D Delaunay outputs are byte-identical.
- Surface remeshing coarsens a much finer input in stages before its size
  sweeps: stage sizes double from twice the input's mean edge while below 3/4
  of the target, each pass collapses short edges into an endpoint under the
  usual link, orientation, longest-edge and angle-floor checks, and valence
  flips restore the stars. It is faster and avoids the skinny stars of
  one-sweep coarsening; outputs change where the input is much finer than the
  target (no quality miss on the F7 rows; the zero-set remesh rows keep
  minimum angle at least 30.75 degrees and certify both ways).
- Surface remeshing against a mesh source is 17-40 % faster with identical
  output on the dense rows: own source vertices project onto themselves, the
  collapse link test walks one ring, valences are kept by every edit, the
  source grid uses cells of twice the mean triangle box and holds at most 16
  cells per triangle, and `nearest` stops once the best distance lies inside
  the scanned block. Zero-set certification also repairs once into 0.8 of the
  tolerance when the forward proof needed no repair but the tube bounds the
  zero set beyond the tolerance.
- The native CAD volume route keeps plans with patch or region controls,
  region or hole seeds, or protected features on the existing construction,
  and evaluates size compliance natively; PLC source refusals during volume
  recovery surface as `MeshingFailure` with the source reason; native boundary
  curve sampling has a per-curve budget
  (`NativeSurfaceSchedule.maximum_curve_samples`) and refuses unattainable
  chord deviations with `COMPLIANCE_FAILED` instead of running unboundedly.
- Native and JAX BVH point queries (closest point, signed distance, winding
  numbers, affine tetrahedron location) evaluate one fixed operation order
  (`phydrax._fixed_order`: products and roots kept separate, sums left to
  right, no fused multiply-add or reciprocal rewrites), so results are the
  same bit for bit natively, jitted, or eagerly without the native library,
  ties included. `PreparedSimplicialCellLocator` inverts affine tetrahedra
  exactly by signed-volume ratios on every path (zero iterations; about 5x
  faster). On the traced JAX path the fixed order costs about 22-31 % on
  nearest-face and closest-point queries and about 28 % on the fast winding
  number; other packed-BVH traversals are unchanged.
- Analytic implicit certification takes the profile-to-mesh bound from the
  native zero-set certificate (normal tube or possible-zero cover over the
  profile's boundary box, proof kind recorded) instead of a sampled uniform
  boundary cover, once per acceptance; surfaces it would repair are refused.
  `AnalyticImplicitProfile.boundary_cover`, the profile's `cover_radius` and
  `SourceBoundaryDistanceWitness.sample_count`/`cover_radius` are removed; the
  witness carries `reverse_tolerance`. Declared identity change for analytic
  profiles, distance witnesses, prepared restricted routes and the
  projection-degree proof. A tolerance-0.001 sphere certifies in 9 s (was
  261 s), tolerance 0.002 in 4.7 s (was 66 s).
- Layer-core column certification runs every column query of a bank through
  one prepared query tree and the shared `_bvh` overlap pair stream against a
  wall tree built once; candidates and certificates are unchanged. Native
  layer-core adaptation and certification no longer repeat exact work
  (template point keys, named facet orientation actions, periodic facet-trace
  key tables, per-term copies in polynomial composition, core-cap corners and
  coverage sums); identities and outputs are unchanged.
- Native meshing: `NativeMeshingPlan.execute(prove=False)` on B-Rep CAD
  volumes (no layer controls, bundle-supported geometry) constructs curves,
  faces and the fixed-boundary tetrahedra (geometry order 1 or 2) in one native
  `cad_mesh_solid` call and returns the unproved candidate built from the
  exported arrays (no achieved source deviation reported); `prove=True` still
  uses the Python CAD construction and certification. Until the native CAD
  verifiers are accepted, `prove()` on such a candidate refuses with
  `UNSUPPORTED_COMBINATION`. CAD volume plans prepare the proof-only boundary
  data (trim cover, chart roots) on the first proved execution; those refusals
  now surface there.
- Planar Ruppert refinement uses a pooled 4-ary spatial queue, an inlined
  binary64 diametral filter with exact fallback, direct adjacency updates in
  splits and flips, inlined per-star helpers and storage sized up front from
  the area bound; output unchanged.
- Benchmarks: an `improve-sphere` row times state creation plus improvement
  (radius-edge 2) on TetGen icosphere meshes of 17,274 / 142,911 / 1,163,771
  tetrahedra against MMG3D `-optim -nosurf`, with each size's minimum-dihedral
  target set to MMG3D's achieved minimum rounded up to 0.1 degrees (22.0 /
  19.3 / 19.8), and checks the result's quality itself (kept closed boundary,
  no inverted cells). `benchmarks/native_meshing_mmg3d.py` prepares the inputs
  and times MMG3D for interleaved comparison; the icosphere generator moves to
  `benchmarks/_meshing_surfaces.py`.
- Native PLC volumes build their tetrahedral topology from the native
  `phx_mc_tet_mesh_entities` (sorted unique edges and faces, cell routes, face
  edges, incidence orders); the tables are checked against the cells in linear
  time, so topology and all ids are unchanged, and generic `CellMesh`
  construction still needs no native library. `OrientedIncidence` accepts a
  checked `canonical_order`; lexicographic incidence sorting, duplicate-row
  checks, canonical entity ids, mesh-zone disjointness and per-row association
  identity serialization are faster with identical results. Certified
  icosphere `execute` (one-facet driver): level 6 10.7 s -> 8.0-8.4 s, level 5
  1.9 -> 1.5-1.7 s. PLC recovery lists the convex hull's triangles per vertex
  with a counting sort.
- Native fixed-boundary volume meshing has lower fixed costs with unchanged
  output: `TetMesh3D.from_recovery` adopts the recovered adjacency, segments
  and (for a Delaunay, self-covered recovery) cell orientation without proving
  them again (`validate=True` still re-proves them) and skips the
  declared-plane pass when nothing is declared; `TetMesh3D.arrays` fills every
  bank from one native buffer; protection radii and local feature sizes find
  facet segments through a per-vertex index and prune against the running
  radius.
- Native planar Delaunay is faster with byte-identical output: the
  constrained triangulation's initial Delaunay build runs on insertion-ordered
  point copies and relabels to input indices (cache-local walks), the BRIO key
  sort radix-sorts only the significant top bits, 2D canonical cell ordering
  is a counting sort of cell ids, and the insertion loop presizes its scratch
  and drops prefetches that measured as overhead.
- Native restricted implicit meshing has a lower fixed per-call cost with
  unchanged output: each lattice coordinate of the box tree is computed once
  for all levels, the box tree's interval evaluation runs in reused batches,
  the surface topology check groups edges instead of sorting them, and the
  boundary polish and sliver pass allocate less (about 13% fewer cycles on
  the implicit sphere and torus rows).
- Native CAD face smoothing searches for better vertex positions: below the
  kernel's angle-pass target a compass search raises the star's worst 3D
  angle (the fans at fixed curve vertices held the smallest angles), and an
  edge longer than the face metric's unit is shortened by a step toward its
  far end; every move keeps the chart star oriented and the kernel's metric
  circumradius bound. On the quadric (tol = kappa_max h^2 / 4, theta = 1) the
  minimum 3D angle and the mesh-to-surface distance beat Gmsh at the ledger's
  four sizes with the same triangle count. Face meshes change. The size
  guard evaluates the star's starting radius only when a move's radius
  passes `1/sqrt(2)`, stops at the first cell past its bound, and the
  long-edge step tests the shortening before the guard (identical meshes;
  the unit sphere at h = 0.2 drops from 16.3 to 7.9 ms).
- Native CAD face meshing sizes faces with one meaning of `h`: the face
  metric is `I/h^2` intersected with the request's curvature tensor
  `|II| / (4 theta tol)` (the kernel accepts metric circumradius
  `<= 1/sqrt(2)`, so linear interpolation error `<= theta tol`; where the
  curvature term does not bind the metric is exactly `I/h^2`). The C entry no
  longer meshes at `h/sqrt(2)`. Curves take each face's smallest size
  `min(h, sqrt(4 theta tol / |k|max))` (the request `h` within three sizes of
  a face pole, where fixed rings replace kernel points); pole rings use the
  same size; face flips judge Delaunay in the face metric where the curvature
  term binds; smoothing keeps the kernel's metric circumradius bound. Face
  and solid meshes change.
- Native CAD meshing budgets deviation separately for curve chords and adjacent
  face triangles. Face sizing grades from that tighter boundary budget back to
  the interior target. Stored chart circumradii are checked against the size
  limit with a derived coordinate-rounding allowance; an oversized face is
  reported as unresolved. If insertion is blocked, an edge flip may resolve
  it by reducing the pair's worst metric circumradius.
- Native CAD solids honor face-scoped `ProximitySizeControl` in the curve,
  face, and volume-boundary size targets. Compliance reports the estimated
  gaps as report-only. Without the control, the requested size is preserved.
  Solid construction also reports thin input regions and distinguishes
  dihedral misses forced by input rim wedges from unforced misses. Unforced
  misses make the result unresolved. These changes can alter curve, surface,
  and volume meshes and their identities.
- Native CAD surface meshing: every CAD face is meshed in its parameter chart
  by a frontal metric refinement kernel with a guarded worst-angle pass and
  assembled into one surface with shared curve discretizations, pole fans and
  explicit refusal records; chart refinement falls back to the midpoint of
  the longest unconstrained edge when both the frontal point and the
  circumcenter are refused as too close to a vertex. Chart meshes and face
  outputs change (no fingerprinted consumer yet).
- Native surface-to-tetrahedra is faster with identical output: insphere
  evaluates Shewchuk's stages B and C on stack expansions before the full
  expansion (`insphere_decision` reports the deciding stage and tests pin the
  stage B and C bounds); PLC recovery recognizes a source that conforms to the
  Delaunay triangulation of its points (every triangle a face, every edge row an
  edge, every cell positive) and only labels its faces, without bounding
  corners, reuses the preparation's sorted edge index, finds subfaces in a
  lowest-vertex table and classifies regions from them (falling back to the
  full classification, in order, on any conflict); the Delaunay build commits
  each cone in one pass; refinement looks up facet edges in a slot table,
  deduplicates feature lines by counting sort and queries feature sizes cell
  by cell; subface legalization keeps its edge map across flips and rechecks
  only edges a flip or split can have changed (two small fixed-boundary
  inputs: 422 s -> 4.7 s and more than 600 s -> 12.4 s).
- Analytic implicit certification is faster with identical identities:
  `AnalyticImplicitProfile.boundary_cover` checks each candidate count on its
  parameter diagonals before building the full grid (same first admissible
  count, bit-identical samples), and acceptance computes the analytic distance
  evidence once for witness validation, the fidelity certificate and the
  tubular coverage premise. A tolerance-0.002 sphere certifies in 66 s instead
  of 428 s.
- Planar constrained Delaunay refinement allocates and checks less per call
  and per insertion; refined meshes are unchanged.
- Analytic implicit profile volumes are meshed by restricted Delaunay
  refinement, surface first (`implicit_restricted_delaunay`,
  `phx_mc_implicit_restricted_delaunay`,
  `NativeIntervalProgram.restricted_tetrahedra`). Seeds come from the
  possible-zero cover of the interval program on the anchored dyadic lattice
  of adaptive discovery (`box_tree.hpp`), facets are refined to the certified
  facet bound, the interior in the same triangulation to radius-edge 2, and
  slivers are removed to 15 degrees; a separation bound makes termination a
  packing argument and a refused refinement is an `UNRESOLVED` construction
  failure. Isosurface stuffing (`implicit_stuffing`,
  `phx_mc_implicit_stuffing`, `stuff_tetrahedra`, `PreparedStuffed*`) is
  removed: on every implicit model the restricted route is 2-10x faster with
  4-9x fewer cells, and every model that certified before still certifies.
  Declared identity change: route literal, prepared fingerprints (facet edge
  and cell size instead of spacing and levels), and every analytic-profile
  volume's mesh, result and certification ids; the S3 `surface-to-tets-torus`
  benchmark inputs are the restricted torus surfaces of facet edge 0.072 and
  0.025.
- The certified PLC route is faster with identical mesh, certificate and
  result identities: host cell quality runs in cache-sized cell chunks on
  contiguous coordinate components (bitwise-identical values), simplex
  `CellMesh` topology takes its top incidence from the cell routes, PLC source
  associations take cell-to-edge/face rows from the simplicial connectivity
  once each routed row is checked to be the cell's face, size-control winners
  are selected for all samples at once (same refusals, first failing sample
  first), the audit's coincident-vertex search proposes pairs by a sorted
  first-axis sweep, and organization checks skip work already established.
  Certified icosphere (81,920 triangles) `execute`: 17.1 -> 10.3 s.
- Representation change (declared; ids, codecs, archives and pickles
  unchanged): `StaticRows`, the final tuple subclass held as one static PyTree
  leaf, moved from `phydrax.meshing._association` to `phydrax._strict`;
  `GeometryAssociation` row banks and `MeshingScope.unqualified_entity_ids`
  use it, and a scope without sides no longer re-derives its ID bank.
- Native periodic Delaunay triangulates directly on the flat torus: each point
  is one vertex, cells carry lattice offsets, walks and cavities run through
  the covering space, bootstrapped from the certified image triangulation of a
  BRIO sample and falling back to it whenever the quotient is not a valid
  triangulation of the torus. Filters run on rounded translates with a bound
  for their rounding; signs and the tie-breaking stay exact, so cells, keys and
  support bounds are unchanged. Declared identity change: `certified_margin`
  is now the least `initial_margin * 2^k` holding every published cell's
  circumball (same `required_margin` formula, facet closure), never larger
  than before, so `certified_periodic_margin`, periodic shell certificates and
  owner-local view ids can change, and stored archives with a larger margin
  must be regenerated. New `periodic-3d` benchmark row (CGAL Periodic_3).
- Native in-circle tests the floating filter cannot decide go through
  Shewchuk's adaptive stages (B, C, D) with a double-double estimate of the
  stage-B determinant in front; signs remain exact and every 2D Delaunay,
  regular, CDT and Ruppert output is byte-identical. Near-cocircular input is
  much faster (the published 206-point ring's undecided tests 583 ns -> 18 ns
  each); `test_predicates` checks every stage against the unfiltered
  expansion on 461,144 near-degenerate cases.
- Native zero-set remeshing collapses edges far below the collapse threshold
  onto an endpoint instead of a projected midpoint (no point jet per collapse
  when coarsening a fine input); new `surface-remesh-sphere-1e3` and
  `surface-remesh-sphere-1e5` benchmark rows (the MMGS sphere ladder).
- Native surface-to-tetrahedra is faster with identical output: a PLC
  recovery that needed no local edits, Steiner points or metric marks its
  cells as Delaunay, and refinement of the adopted mesh skips its initial flip
  pass while the mesh is unedited; interior insertions link cone cells across
  a dense table of local boundary-vertex indices; the segment index and
  improvement's source-edge set are hash containers and improvement's
  insertion cavities use the segment index instead of scanning the segment
  bank; recovery inserts its bounding corners into the untouched Delaunay
  triangulation without per-cell validation; first-round refinement proposals
  get batched Hilbert keys and a radix sort.
- Planar quality refinement processes bad triangles through a deterministic
  spatial bucket queue (`refine_queue.hpp`, one bucket where buckets do not
  pay) and constructs inserted points from a canonical vertex order. Declared
  identity change: refined planar meshes (points, triangles, segment and
  constraint ids, parents) and their triangulation fingerprints change,
  including the periodic-box cap triangulation; non-refining constrained
  Delaunay output is unchanged. Refined meshes are permutation-invariant on
  generic input; 1e6-point refinement runs about 2.2x faster, with minimum
  angles above Triangle's at equal input.
- CAD chart refinement uses the same queue (2x faster at 1e6 triangles; chart
  meshes change, no fingerprinted consumer yet), and curve discretization
  gives every representation span at least the ceiling of its metric length,
  keeping boundary segments within unit length in every adjacent face metric.
- Native zero-set surface remeshing constructs without per-edit proofs (a
  floating-point adapter with curvature sizing, projection on point jets and
  quality repair) and certifies afterwards: `zero_set_certify` proves the
  distance and transversality of every triangle where it can, keeps the
  carrier's own triangles at the carrier's bound where the proof fails next to
  a crease, certifies the surface embedded and closed, repairs refused
  triangles locally and returns the certified surface; the surface envelope
  remesh uses the same construction and band certification. The per-edit
  certified remesher is removed. New benchmark rows `surface-remesh-sphere`
  and `surface-remesh-torus` (MMGS) with independently measured angles and
  two-way distance.
- The native library builds with MSVC again: the exact integer insphere rows
  use the `wide_integer.hpp` helpers (native 128-bit arithmetic where the
  compiler has it, portable limbs otherwise, identical results), popcount is
  `std::popcount` and prefetch a portable hint.
- The PLC tetrahedral route adopts the native recovery through
  `TetMesh3D.from_recovery`; a kept conforming carrier is still constructed
  from its arrays. Identities unchanged.
- PLC route acceptance audit: `audit_cell_mesh(..., tetrahedral_degree=)`,
  selected by the `volume_plc` certification schedule, takes the checks the
  native tetrahedral degree theorem (`phx_mc_verify_tetrahedra`) implies from a
  global embedding certificate it decided certified: collapsed and duplicate
  cells, nonmanifold and inconsistently oriented facets and edges, open
  boundary, boundary self-intersection, vertex stars wherever each boundary
  vertex has one fan of boundary triangles, and zero measure / mean-ratio and
  at-least-2^294 aspect thresholds. Welded vertices, a pinched boundary vertex
  or other thresholds are evaluated as on every route. Declared identity
  change: `CellMeshAuditReport.tetrahedral_degree` (new static field) records
  the selection and enters `report_id`, so `volume_plc` audit, certification
  and result identities change; counts, issues and quality reports are
  unchanged.
- `GeometryAssociation` per-row static banks (`source_entity_ids`,
  `source_roles`, `source_occurrence_paths`, `source_region_sides`,
  `source_parameter_intervals`, `target_parameter_intervals`,
  `target_reference_pieces`, `source_parameter_points`) are validated immutable
  tuples held as one static PyTree leaf each, so construction no longer walks
  every row element. Accessors still return tuples (equal and hash-equal to
  plain tuples); association, organization and result identities, archives and
  pickles are unchanged.
- Faster with identical results: simplex `CellMesh` topology is assembled once
  (6.3 s -> 3.3 s at 636,257 tetrahedra), packed row ordering sorts uint64 keys
  by value, sorted unique rows and duplicate checks value-sort int64 keys, and
  patch-zone adjacency groups only the examined faces' incidences. Certified
  icosphere (81,920 triangles) `execute`: L4 1.30 -> 0.68 s, L5 5.12 -> 2.67
  s, L6 32.8 -> 17.2 s (single thread, loaded machine).
- Native point-set and weighted Delaunay are faster with identical cells:
  cone cells are linked through a dense directed-edge table before any
  topology write (a cavity whose boundary is not a closed surface is refused
  with the complex unchanged, and refinement reports it as a topology
  rejection), coordinates are stored in insertion order with input-index
  tie-breaking, cavity growth prefetches and avoids branches, the planar walk
  evaluates a step's three edge orientations at once and reuses cavity slots
  in release order (slot order, `vertex_triangle` and walk steps unchanged),
  Hilbert keys are computed in 32-point blocks, weighted 3D conflicts are
  decided by a static floating-point power-test filter before the exact
  fallback, and canonical cell ordering runs in linear time (radix sort on the
  first vertex, branch-free ranks within each group) for every caller, with
  byte-identical output. New benchmark row `regular-3d` (CGAL Regular_3).
  Quiet-machine acceptance against CGAL measured back to back at 1e3-1e6
  points: 2D 0.88-0.94x, 3D 0.87-0.92x, regular 3D 0.95-0.98x.
- Native CAD curve parameters: one shared parameter set per curve for every
  use and both seam copies, breakpoints from the curve representation only,
  size integration with curvature and gradation, degree-aware sampling and a
  sampled sag screen with bisection; final curve fidelity remains subject to
  certification.
- Native chart-metric refinement kernel for CAD faces: metric Bowyer-Watson
  cavities (metric in-circle at the candidate) with exact star-shaped validity,
  constrained boundaries that are never split, fixed regions and an admission
  callback for pole zones, and per-criterion diagnostics of refused insertions
  and unresolved triangles.
- Planar constrained Delaunay and refinement: output coordinates are moved
  instead of copied, cavity traversal storage is reused, stale heap entries
  are not rotated, and the ghost-slot indexing in `attach_to_hull` is fixed;
  new benchmark rows `cdt-2d` and `ruppert-2d` on the ledger's inputs.
- Native test: PLC contact pairs are refused in either kind order.
- Native surface-to-tetrahedra recovery and refinement are faster with
  identical output (contact pairs bucketed by cell without sorting, edge rows
  and closure read from edge-use runs, source-face indices built on first
  query, direct protection-radius row visits, reserved incidence lists,
  coplanar edge-sharing source triangles proved legal without the full
  intersection test, fewer divisions and square roots in refinement setup).
  Contact checking now also tests segment-triangle and point pairs that
  arrive in reverse kind order.
- PLC tetrahedral certification no longer runs per-row Python: audit
  association and patch-zone checks, piecewise-linear domain measures (exact
  integer arithmetic), source tables, size fields, scopes and association
  fingerprints are vectorized with unchanged identities. The certified
  81,920-triangle icosphere (636,257 cells) takes 32.8 s instead of 77.8 s.
- Native meshing decides clear Delaunay predicate cases (recovery, flips) in
  their inline floating stage, links cavity stars through a table sized to
  each cone, and finds edge cells in improvement by walking around the edge;
  output unchanged.
- PLC tetrahedral route: cell validity of affine tetrahedra is proved by the
  exact native kernel when the route selects it (`native_affine_tetrahedra`
  on `certify_cell_geometry_validity` and `CellValidityCertificate`, part of
  its identity when set; mapped PLC geometry keeps the rational proof, which
  never loads meshcore). Certificates with the flag get new identities, and
  stored validity certificates without the field no longer restore.
  PLC organization and certification are faster (packed-key row tables,
  vectorized `GeometryAssociation` row validation, an affine shortcut in
  `physical_plc_tetrahedra`, linear patch labeling): certified icosphere of
  20,480 triangles 12.9 s instead of 22.4 s.
- Native surface-to-tetrahedra on fixed boundaries is faster with unchanged
  output: unchecked carrier reads and no incidence maintenance in interior
  refinement, grid-indexed protection radii, a fixed-width exact integer
  insphere, hashed source-face lookups and sort-based planar polygon grouping
  in recovery, and an exact-plane shortcut for coverage partners that share a
  subject corner.
- PLC tetrahedral volumes are certified by exact native degree theorems
  (`phx_mc_verify_tetrahedra`, labeled `phx_mc_verify_volume`): positive
  cells, oppositely paired faces, an embedded edge-manifold boundary whose
  shells have winding 0 in front and 1 behind, and a boundary and region
  interfaces equal to the declared oriented triangles with matching labels.
  The global-embedding check and the coverage method `tetrahedral_degree` are
  selected by the `volume_plc` schedule only; other routes keep their proofs
  and never load the native library. Certificate identities for this route
  change; restoring re-runs the native verifier.
- Native tetrahedral improvement collapses an interior vertex onto a
  protected or boundary neighbor; the fixed boundary is reproduced exactly,
  which clears the last unmet cells of the 90,000-face grid torus.
- Fixed-boundary recovery, mesh-state creation and refinement setup are
  faster (incidence-list edge lookup, triangle polygons taken as-is, flat
  source face groups, exact shortcuts for sole-primitive faces and segment
  endpoints, acute-feature protection skipped for a fixed boundary), with
  identical output.
- Native tetrahedral mesh export is one pass: `TetMesh3D.arrays()` reads the
  live state straight into the output banks (no staged snapshot, no per-cell
  allocation, no identity hash lookups, no per-element Python). Cells, facets
  and segments come out in ascending identity order with their corners as
  vertex rows (`cell_vertex_rows`, `facet_vertex_rows`,
  `segment_vertex_rows`). Output is byte-identical; 2.47 M cells export in
  0.09 s instead of 2.48 s.
- Refinement drops every non-positive cavity cell in one pass while shrinking
  an insertion cavity, with unchanged results (grid torus of 90,000 triangles:
  3.5 s instead of 7.5 s).
- **Breaking:** an `AnalyticImplicitProfile` volume is meshed by isosurface
  stuffing instead of restricted Delaunay. The route literal
  `implicit_restricted_delaunay` is now `implicit_stuffing`,
  `PreparedRestrictedImplicitVolume` / `prepare_restricted_implicit_volume`
  are `PreparedStuffedImplicitVolume` / `prepare_stuffed_implicit_volume`, and
  the construction-independent boundary proof is renamed to what it proves:
  `phydrax.geometry.implicit._tubular_projection_coverage` with
  `TubularProjectionBoundaryWitness`,
  `TubularProjectionCoverageTransportWitness`,
  `TubularProjectionCoverageWitness`, `TubularProjectionCoverageProof`,
  `TubularProjectionCoverageUnavailable` and the
  `validate_tubular_projection_*` validators; check codes
  `restricted_*` are `projection_*`. The lattice spacing follows the chord
  rule from the profile's curvature bound; a lattice rejected by the exact
  volume certificate, the profile topology, the certified facet deviation or
  the size controls is repaired by a finer one. Meshes, cell counts, witness
  identities and stored results change; regenerate archives. The native
  restricted dual and ray kernels (`phx_mc_restricted_dual_3d`,
  `phx_mc_restricted_rays_3d`) and their bindings are removed.
- Analytic profile certification is sharper and faster with the same
  guarantees: `AnalyticImplicitProfile.triangle_distance_upper` bounds the
  distance over a triangle by the vertex interval values plus the Hessian
  bound `1 / (R - t)` at the triangle's own distance `t` times
  `diameter^2 / 6` (previously a fixed tube or the triangle's centroid ball);
  `boundary_distance` encloses distances with the certified interval field
  instead of per-point rational square roots; and the source-to-target
  direction bounds each cover sample by explicit points of its nearest
  triangles in vectorized binary64 with a proven rounding margin instead of
  an exact rational search.
- Native tetrahedral state creation checks that each constrained segment is a
  cell edge among its first endpoint's cells (a counting sort) instead of
  sorting every cell edge between segment endpoints; improvement indexes the
  constrained segments once, so a cavity edit's segment check no longer scans
  the segment bank; refinement takes a segment on a facet edge as lying on a
  constrained face without its edge star, finds the facets holding a segment
  among the facet corners at its apex, and indexes protected regions on the
  dense feature grid (the hash grid is gone). Same meshes on the six ledger
  rows and on the stuffed-torus rows of the native meshing benchmark, whose
  create + refine + improve takes 0.261 instead of 0.397 s (97,010 tets) and
  4.9 instead of 7.6 s (2,539,154 tets).
- Native tetrahedral refinement's sliver-aware placement tries up to six
  displaced points instead of three and keeps the best attempt's cavity
  instead of rebuilding it; Bowyer-Watson growth prefetches the neighbors of
  each accepted cell and decides clear insphere signs against a semi-static
  bound (largest coordinate differences and lift). Meshes change (slightly
  more refinement vertices, fewer slivers left to improvement); on the six
  ledger rows 0 unmet, minimum dihedral 15 degrees, radius-edge at most 1.61,
  boundary equal, and refine + improve 0.640 / 0.756 (torus / two cylinders
  L2) and 0.699 / 0.811 M tets/s (L3), up from 0.586 / 0.672 and 0.627 /
  0.750.
- Native tetrahedral refinement's local feature sizes register features on a
  dense grid by counting sort: a feature at most one cell wide once (with its
  box and corners, at its box's lower corner), a wider one in every cell it
  meets; each vertex starts from the facet edges opposite it. Same sizes and
  meshes on the six ledger rows; the precomputation takes 10.5 instead of 16
  ms on the torus L2 row and 55 instead of 81 ms on torus L3.
- Native tetrahedral refinement's Bowyer-Watson growth tests a neighbor's
  circumsphere once per cavity (a cell found outside keeps its own visit
  stamp) and decides clear insphere signs with the predicate's own floating
  stage inlined. Same meshes on the six ledger rows; L3 refinement 1.20 ->
  1.16 s (torus), 0.97 -> 0.95 s (two cylinders).
- Native tetrahedral refinement's interior cone commit takes each cavity
  boundary face with the cell beyond it and that cell's face (found during
  the star check) and the cavity's distinct boundary vertices, so it checks
  source witnesses once per vertex instead of per face corner, keeps its
  edge-pairing entries in one table, and writes each cone cell's region and
  outer label with the cell. Its local feature sizes measure only point
  features within the query radius and sample one edge per cell for the grid
  cell; improvement's first quality sweep reads each cell by slot and
  computes the dihedral target's sine once. Same meshes on the six ledger
  rows; L3 refine + improve about 3% faster.
- Native tetrahedral refinement's interior cavity keeps its walk and cavity
  marks in the cells' own visit stamps instead of two slot-sized banks,
  decides each cone cell's exact and binary64 positivity from one floating
  orientation stage (the exact predicate only within its error bound), and
  the complex writes a constraint ID only for a constrained face. Same meshes
  on the six ledger rows; L3 torus refinement about 2% faster.
- Native tetrahedral cells (`Tetrahedron`, shared by Delaunay/PLC
  construction, recovery and the tetrahedral mesh) carry their region and a
  per-face constrained flag in one 48-byte record; the complex keeps only the
  constraint IDs, read when a flag is set. Walks and cavities read one
  record per cell instead of three banks. Same triangulations, recoveries
  and meshes; L3 refinement 1.24 -> 1.20 s (torus), 1.06 -> 1.01 s (two
  cylinders); recovery unchanged (sphere 81,920 0.95 s, torus 90k 1.51 s).
- Native tetrahedral refinement scans acute input features over flat sorted
  incidence rows instead of ordered maps and sets of every boundary edge,
  screens a later round's candidate cells only when their turn comes (most
  die to earlier insertions of the round), and its constrained-Delaunay flip
  pass marks seed cells by slot instead of binary-searching their IDs. Same
  features, flips and meshes; L3 refinement 1.40 -> 1.24 s (torus),
  1.10 -> 1.06 s (two cylinders).
- Native tetrahedral refinement keeps its local-feature-size and protection
  grids as sorted flat cell ranges behind one open-addressing table instead
  of a hash map of vectors (same sizes and protected regions, same meshes);
  L3 refinement 1.41 -> 1.36 s (torus), 1.11 -> 1.09 s (two cylinders).
- Native tetrahedral refinement (`phx_mc_tet_mesh_refine`) sorts only its
  first round of proposals along the Hilbert curve: later rounds take the
  cells in the order the previous round's insertions created them, which is
  already curve order. The local feature size skips segments and facets
  whose boxes lie beyond the current bound (same sizes). Ledger L3 shapes at
  their Gmsh HXT element counts (now within 0.7% of them), refine + improve:
  sphere 1.17 + 0.20 s, torus 1.41 + 0.23 s, two cylinders 1.11 + 0.20 s.
  Refined meshes change.
- Native tetrahedral improvement (`phx_mc_tet_mesh_improve_quality`) screens
  each cell in closed form (no trigonometry or square roots: radius-edge,
  dihedral sines, relative determinant, orientation by the floating stage of
  orient3d, each with a relative margin of 1e-6) and fully measures a cell
  that clearly meets its targets only when an edit first reads it. The
  improved mesh is unchanged; on the ledger L3 shapes improvement takes
  0.19-0.22 s instead of 0.25-0.28 s.
- Native tetrahedral refinement (`phx_mc_tet_mesh_refine`) places points
  sliver-aware: when a cone cell that meets the radius-edge and size criteria
  (and so is never refined) would have a dihedral angle below 15 degrees, up
  to three points displaced by 0.3 circumradii from the circumcenter, inside
  the refined cell's circumball and under the same spacing guard, are tried
  and the best is inserted. Refinement then leaves about a third of the
  slivers, and improvement has that much less to do. Cells are screened
  against the criteria in closed form (cell_shape decides only cells within a
  relative 1e-6 of a limit), cone cells that clearly meet them are not
  revisited, a proposal is measured only when its turn comes (most die to
  earlier insertions of their round), the circumcenter's cavity is built once,
  and proposals are ordered on a 4096^3 Hilbert grid. Ledger L3 shapes at
  their Gmsh HXT element counts (one thread, refine + improve): sphere
  1.47 + 0.84 -> 1.29 + 0.25 s, torus 1.76 + 0.88 -> 1.58 + 0.28 s, two
  cylinders 1.36 + 0.81 -> 1.21 + 0.25 s, with 1-2% more cells; 0 unmet,
  minimum dihedral 15 degrees, radius-edge at most 1.9, boundary unchanged.
  Refined meshes and vertex counts change.
- Native tetrahedral refinement (`phx_mc_tet_mesh_refine`) measures each
  proposed cell once per round, records unmet cells from the proposed cells
  instead of a whole-mesh pass, decides clear cavity orientation tests by the
  predicate's floating stage inline, labels created cells on their own side,
  computes Hilbert keys without branches (same keys), and tests each face
  between two unchanged seed cells once in the constrained Delaunay flip
  pass (the test is symmetric). The hot `TetMesh` accessors are inline. On
  the ledger L3 shapes at their Gmsh HXT element counts (one thread):
  sphere 2.06 -> 1.66 s, torus 2.01 -> 1.80 s, two cylinders 1.68 -> 1.39 s;
  meshes may differ where the flip pass now flips from the other side.
- Native tetrahedral improvement (`phx_mc_tet_mesh_improve_quality`) measures
  every cell once and afterwards only the cells an accepted edit creates or
  moves, keeping each live cell's measurement: the vertex phase, the shape
  pass and the unmet records read only the cells that miss a target, instead
  of four whole-mesh quality passes and two snapshots. Its worklists are flat
  heaps (same order as before); a refused edge removal is not recomputed
  until a vertex it read changes; ring retriangulations skip triangles
  scoring below the ring's worst cell; edge valences walk around the edge.
  The whole-boundary retessellation is tried only on boundaries of at most
  256 faces (its embedding check is quadratic). On the two-cylinder ledger
  shape (846,031 cells after refinement, one thread) improvement takes
  0.80 s instead of 1.97 s with the same mesh.
- The native persistent tetrahedral state keeps cell, vertex, facet and
  segment identities in flat tables indexed by ID (a sparse map only for
  caller-chosen IDs far beyond the used range) and builds its adjacency by
  bucketing cell faces by their smallest vertex instead of ordered maps.
  `phx_mc_tet_mesh_create` on 1.16 M tetrahedra takes 0.23 s instead of 5.0 s
  (Apple M1 Max, one thread); its results, identities and refusals are
  unchanged. Snapshots skip lineage lookups when no lineage is recorded.
- Native tetrahedral refinement and improvement keep their vertex incidence
  as one incident cell and a degree per vertex, gathering stars by walking
  face adjacency (a scan only for a pinched vertex), instead of hashed
  vertex, edge and position tables. Results are unchanged; on the 184,213-cell
  icosphere refinement (level 4) refinement takes 4.7 s instead of 6.0 s and
  improvement 0.55 s instead of 0.98 s (one thread).
- Native PLC recovery locates region seeds by a visibility walk instead of
  scanning every cell, and refuses (INVALID_SEED) a seed on any marked face
  through it, whichever cell holds it; regions are unchanged otherwise.
- Native PLC source validation tests the overlapping pairs of a uniform
  grid of the source items' boxes (cells of the median item extent; the
  sweep along x remains for boxes that would fill more than eight cells per
  item) and decides most triangle pairs by one to six exact orientations
  (a shared edge with the fourth vertex off the plane, or a triangle
  strictly on one side of the other's plane) before the general exact
  intersection. Verdicts and the reported first intersecting pair are
  unchanged; on the icosphere of 327,680 triangles the validation takes a
  fifth of its former time.
- Native protection radii index their points, segments and triangles in
  flat bounding volume hierarchies whose leaves follow the Morton curve of
  the boxes, with node boxes built bottom up, and query the vertices along
  that curve. Radii are unchanged.
- Native closed-surface recovery (`phx_mc_plc3d_recover` and variants)
  recovers a missing source edge by flips before it splits the edge: the
  2-3 flips and edge removals around the cells the edge crosses that lower
  their number, up to three flips ahead (cf. TetGen's flipnm), then planar
  flips, then, under FIXED, an edge removal whose non-triangulable half is
  coned from one volume Steiner point. Split points, and with them the
  Steiner suppression of FIXED boundaries, become rare: the (u, v) grid
  tori of 10,000 and 90,000 triangles, whose cospherical rows made every
  split point's star span the torus hole, recover with no boundary split in
  0.28 s and 2.0 s instead of 0.72 s and 31 s, the torus of 1,000,000
  triangles in 22 s, each with a boundary equal to the input. Recovered
  meshes, their volume Steiner points and their suppression evidence can
  change; boundaries and regions do not.
- The exact stage of the native insphere predicate evaluates the determinant
  on integers (128-bit products, 384-bit sums) whenever the coordinates, or
  the exact differences, of the five points span at most 61 or 62 bits, and
  on expansions otherwise. Signs are unchanged; nearly cospherical inputs,
  where nearly every test is exact, triangulate 4 to 7 times faster (the
  vertices of an icosphere of 81,920 triangles: 1.68 s to 0.26 s).
- Native closed-surface recovery (`phx_mc_plc3d_recover` and variants) decides
  whether the exterior boundary is convex from the hull of the Delaunay
  triangulation of the source points instead of testing every point against
  every exterior triangle (the same answer; a triangle without a coplanar
  hull triangle is still decided by the full scan), and reuses that
  triangulation for recovery, extended by the scaffold corners when needed.
  The icosphere of 20,480 triangles recovers in 0.83 s instead of 3.06 s.
  Cell identities of recovered meshes may change; boundaries and regions do
  not.
- Native point-set Delaunay and regular triangulations run about 2.4x (3D)
  and 2.5x (2D) faster at 10^6 random points with the same cells: an
  unweighted insertion no longer sorts the cavity's boundary vertices or
  checks for removed vertices (no vertex of a Delaunay cavity can be removed;
  the check stays for weighted insertion and for insertion after local
  edits), deduplication and the BRIO/Hilbert order come from one radix sort
  of branch-free Hilbert keys, canonical output sorts by first vertex, and
  the expansion stages of the exact predicates run out of line. The
  insertion order and every output are unchanged.
- Native tetrahedral refinement (`phx_mc_tet_mesh_refine`) refines in rounds:
  the violating cells of a round propose their circumcenters, inserted in
  Hilbert order by a flat Bowyer-Watson cavity without per-insertion flips,
  hash tables or ancestry. The local feature size is precomputed per vertex
  and extended by the natural neighbors instead of scanning the boundary per
  insertion, and the spacing guard reads the cavity's vertices. A
  circumcenter beyond a fixed face is replaced once by the apex of the
  regular tetrahedron on that face. Refined meshes, vertex counts, unmet rows
  and identities change; regenerate stored results. Cells created by
  refinement carry no lineage. Icosphere level 4 at a fixed boundary:
  refinement 6.0 s -> 0.44 s, and after improvement (radius-edge 2, 15
  degrees) no unmet cell, as before.
- Native implicit requests with a tolerance-derived resolution now select a
  carrier using a certified second-order forward distance bound when the
  interval field is smooth, its gradient is nonzero in the certified tube, and
  the tube lies inside the declared domain. Carriers, meshes and identities
  can change; regenerate stored results. A surface result that retains the same
  discovery and first-order bound retains its previous fallback and identities. The
  volume route now rounds the first-order carrier bound outward instead of
  adding in round-to-nearest; this can increase it by one unit in the last
  place and change volume fingerprints and identities even on fallback.
  `source_fidelity_bound` is the forward association bound; the final
  two-directed source-fidelity certificate remains independently computed.
  On the qualification torus at tolerance 0.02, one preparation used 27,536
  scaffold triangles and 5.29 CPU seconds, versus the previously measured
  approximately 600 CPU seconds for the first-order preparation.
- Welded mesh audits accelerate vertex and edge star incidence lookups without
  changing topology findings or their order.
- Mapped-cell location uses specified binary64 residual norms, exact-rational
  least-squares proposals, and ordered periodic winding products. Root
  acceptance near tolerance boundaries and stored owner-local lifted
  coordinates and their fingerprints can change. Krawczyk preconditioner
  solves can still affect isolation status, SVD directions can affect
  tolerance-segment refusal witnesses, and condition diagnostics and the
  inverse-Jacobian calculation remain platform-dependent. Floating integer
  powers and runtime-width reference-coordinate sums and products are also not
  specified across platforms. Current production owner-local views are already
  lifted, so they do not exercise the unlifted winding-product path.
- Boundary-layer directions, heights, distances, and quantities derived from
  them now use specified binary64 operations, including a native distance
  kernel. In captured tests the visibility solve differed from the old inexact
  solver by up to 287 units in the last place at condition number 569; stored
  coordinates and thicknesses moved by at most 3 units except near zero, where
  a coordinate changed from -9.0e-19 to 6.2e-19. Layer mesh coordinates and
  their fingerprints can consequently change. Exact least-squares solutions
  that round to infinity are refused with a `ValueError` rather than an
  `OverflowError`.
- Native B-Rep projection batches safely regular deferred surface frames while
  preserving the specified binary64 results and scalar fallback behavior.
- Native geometry and meshing now share a single fixed-order binary64 dot,
  matrix product, and norm definition. On platforms whose BLAS fused or
  reordered these operations, rounding can change surface-association
  curve-edge residuals, Boolean intersection gap and chart data, projection
  results, placed geometry, and identities and meshes derived from them.
  Regenerate affected stored results.
  These reductions reject complex inputs instead of discarding imaginary parts.
  Small scalar reduction paths do not report floating-point underflow.
- CAD and standalone PLC volume meshing now order boundary edges and native
  source groups by model content rather than source names. Existing meshes,
  `complex_id`, and derived identities change once; regenerate stored results.
  For a given model, coordinates and connectivity no longer depend on source
  names through these volume-meshing orders. Two name-dependent orders remain
  in the surface provider: the root-chart tie-break when three bounding extrema
  coincide, and curve-query traversal.
- Certified native Boolean intersection curves now use platform-identical
  interval matrix products. On platforms whose BLAS fused or reordered those
  products, rounding changes stored `IntersectionCurve.contractions` and can
  change affected models' `geometry_id`, `model_id`, and `source_id`,
  association-graph revisions, and downstream results including meshes.
  Regenerate affected stored results. Observed for the two-cylinder
  intersection of the native CAD qualification profile: results changed on
  Linux aarch64 with OpenBLAS and were unchanged on macOS arm64 with
  Accelerate; other platforms and inputs are not characterized.
  Trigonometric level-set critical-level certificates also use these
  products: their stored root and unresolved boxes and value bounds, and
  identities derived from them, can change.
- Imported CAD, surface, and mesh sources now use a format prefix and the first
  16 hexadecimal digits of the source bytes' SHA-256 digest, not the file path.
  Imported model identities and identities derived from them change; stored
  results of imported models must be regenerated. Embedded Phydrax surface
  identities remain authoritative.
- `AdaptiveImplicitSurfacePolicy.relative_cell_diameter` now defaults to `None`.
  Native implicit meshing derives an unspecified diameter from request
  tolerances and uniform size controls, falling back to `0.001` only when
  there is no candidate. A policy that customizes other controls no longer
  silently forces the old `0.001` diameter. Direct discovery without a
  specification still resolves it to `0.001`; explicitly supplied diameters
  retain their previous meaning. Affected discoveries, carrier meshes,
  downstream results and their identities can change and should be regenerated.
  Options containing a default-constructed policy also have a different
  `options_id`; archived policy values retain their declared representation.
  On the measured first sphere, the reported discovery count pair and CPU
  times changed as follows (seconds):

  | Resolution | Discovery counts | Discovery CPU | Remesh CPU |
  | --- | ---: | ---: | ---: |
  | Baseline | 3,162,582 / 6,325,160 | 203.71 | 354.43 |
  | Tolerance-derived | 197,622 / 395,240 | 13.43 | 22.58 |

- Tetrahedral simplex mesh construction now derives entity levels and routes
  with batched integer operations while preserving mesh identities and ordering.
- Concrete cell-quality evaluations use specified host binary64 arithmetic
  without requiring meshcore. Stored quality diagnostics and their extrema can
  change in their last bits, including the ordering of equally poor cells.
  JAX-traced evaluations remain differentiable and may not bind as a supplied
  concrete audit evaluation. Metric interpolation remains device-dependent.
  Native CAD qualification volume summaries also accumulate cell measures in
  mesh block order, so their reported volumes and relative defects can change.
- Welded mesh audits use native batched exact triangle contacts when available,
  retaining the host route for unsupported contact rows and installations.
- Accelerated exact planar chart pair screening while preserving outward boxes,
  candidate order, and separation decisions.
- Restricted JAX to `>=0.12.0,<0.12.1` to match audited frontend source
  identities: JAX 0.12.1 rewrote the index narrowing repaired by Phydrax,
  including `_clamp_and_cast_index`, `NDIndexer.normalize_indices`, and
  `_normalize_index`; its changed source is not admitted by the guard.
- Reused operation-local interval programs across compatible orthogonal-cylinder
  measure charts without changing certified enclosure endpoints.
- Orthogonal-cylinder branch enclosure queries reuse bounded proofs for the same
  unchanged live curve and exact interval premises; returned bounds and identities
  are unchanged.
- Native CAD projection avoids discarded eager revolution-surface points for eligible batched rows.
- Sparse storage planning uses stable packed route keys when coordinates fit
  32 bits, preserving lexicographic order and coefficient reduction order.
- Mesh incidence composition uses bounded packed integer keys for sorted unique
  pairs, preserving exact incidence order and falling back for other inputs.
- Implicit reverse-fidelity searches use an optional native fixed-order
  face-proposal batch, falling back for unsupported or anomalous inputs.
- Implicit reverse-fidelity searches evaluate face-point proposals from contiguous
  monomial lanes, preserving their fixed binary64 operation order and bounds.
- Dynamic glued-face monotonicity checks rational Jacobian controls with exact
  integer signs before decoding, preserving findings and the alternative
  preconditioner route. Three alternating replays of 6,990 captured calls took
  11.6–15.6 seconds before and 6.6–8.8 seconds after on the measured machine.
- Contact Jacobian positivity decides Sylvester signs on scaled integer
  products without constructing rational minors, preserving exact decisions.
  Three alternating replays of 91,398 captured checks took 35.5–49.0 seconds
  before and 21.9–27.6 seconds after under load.
- Contact subdivision constructs quadratic tetrahedron Jacobian controls with
  common-scale integers, preserving exact control nets. Three alternating
  replays of 56,425 captured requests took 10.6–13.9 seconds before and
  3.0–3.7 seconds after on the measured machine.
- Contact subdivision composes quadratic rational root polynomials with
  common-scale integers, preserving exact results and coefficient order. In
  three alternating replays of 15,302 captured compositions, the original
  took 33.9–45.0 seconds and the integer path 11.9–15.4 seconds under load.
- Oriented boundary proofs reuse exact integer-scaled quadratic tetrahedron
  edge values for trace equality and face-image evidence, preserving findings
  and their order. On captured 147,231-cell qualification inputs, the median
  combined time of three alternating proof replays fell from 99.24 to 62.90
  seconds.
- Source-boundary chart witnesses validate reduced rational token pairs and
  chart degeneracy with integer arithmetic, preserving findings and identities.
  On one captured 60,992-row bank, three alternating exact-loop runs used
  1.275/0.153, 1.291/0.156, and 1.269/0.150 CPU seconds before/after.
- Source-fidelity interpolation recognizes exact rational affine surface maps
  and uses their identically zero residual without constructing per-chart
  rational polynomials. Bounds and findings are unchanged. On one captured
  13,443-row chart batch, three alternating general and affine-bound runs took
  8.19/0.044, 9.16/0.043, and 9.40/0.059 seconds, respectively.
- Straight high-order geometry reuses canonical nodal identity encodings while
  preserving source-map identities. Three paired larger-profile input replays
  saved 8.10, 8.58, and 19.81 seconds respectively on a shared machine.
- CAD plane-chart partition proofs batch exact area, coverage, and overlap
  decisions in meshcore, preserving the ordered findings. On two captured
  qualification patches, three alternating replays took 6.03–6.54 seconds
  before and 2.81–3.30 seconds after, including host packing.
  Reusing exact edge equations and checked inline separation predicates
  reduced the native portions of those patches in another three alternating
  replays from 2.41–2.55 to 0.81–1.29 seconds and from 1.71–2.20 to
  0.92–1.41 seconds, respectively; overflow still uses unbounded arithmetic.
  The native boundary also checks supplied screening boxes against every exact
  corner, rejecting non-enclosing boxes rather than accepting an unsound proof.
- Sphere and torus projection points, parameters, normals and tangents now use
  platform-identical representatives, changing projection `result_id`s while
  certified bounds, statuses, source identities and profile identities remain
  unchanged. Periodic projection accepts or refuses by certified distance
  bounds and decides boundary cases exactly. Adaptive discovery uses
  platform-identical cell diameters and initial levels. Exported periodic
  surfaces record a platform-identical certified root-distance upper bound;
  its last digits can change, causing a one-time change to `metadata_id` and
  `model_id`, without changing geometry or source identities.
- B-Rep edge projection prepares exact line and circle distance data and arc endpoint enclosures once per edge, preserving results and certified bounds.
- Torus projection prepares face-constant exact distance bounds once per
  projection operation without changing evidence or result identities.
- Native B-rep projection reuses a query-independent coarse trim chord plan
  only where it selects the original subdivision, preserving projection identity.
- Batched exact Bernstein conversion validates polynomial columns once, packs
  checked integer words directly, and reuses request-local control counts while
  preserving shared rational scales and item-local refusals.
- Native Bernstein conversion reuses simplex control-index rows within a worker
  when consecutive items have the same degree and dimension.
- Tetrahedral construction consumes represented edges when admitting segments,
  rejecting duplicates without a quadratic scan of prior segments.
- Tetrahedral construction indexes source-segment rows by group while
  retaining their exact witness-check order.
- Declared-plane validation uses outward-rounded projected boundary-edge boxes
  to limit exact interior-intersection checks without changing edge order.
- Declared-plane facet validation indexes outward-rounded exact projected
  source bounds, preserving the centroid proof and source-row order.
- Source-facet coverage indexes closed facet boxes once per construction group,
  preserving bank order and retaining every degenerate facet in its proof.
- Exact facet coverage reuses already sorted source-row spans, preserving the
  duplicate and chronology checks without sorting and copying them.
- Source-facet coverage skips provably disjoint nondegenerate triangles in its
  fast proof, retaining degenerate partners and the full arrangement fallback.
- Refinement reuses its live constrained-segment index when checking cavity
  edits, avoiding a full segment-bank scan for each candidate edge.
- Exact facet coverage evaluates its predicate proof directly on source banks;
  it materializes arrangement coordinates only when the proof is inconclusive.
- Construction reuses each source group's ordered coverage primitives across
  facets, retaining the exact predicate and fallback order.
- Tetrahedral mesh construction indexes source faces by group for its
  validation pass, avoiding repeated scans while retaining source order and
  exact coverage decisions.
- Welded surface intersection checks group exact orientation predicates and
  skip redundant shared-vertex edge tests without changing contact decisions.
- Welded topology audits group vertex and edge star lookups without changing
  manifold findings or their ordering.
- Source-chart interpolation prepares dyadic target combinations and coordinate
  endpoint enclosures in blocks, preserving exact cancellation and chart evidence.
- Mapped measures skip unused coordinate materialization and combine packed
  dyadic coordinates exactly, retaining per-row fallback for other coefficients.
- Boundary proofs reuse already evaluated exact facet lattice points within
  the bounded live proof, preserving findings and evidence identities.
- Embedding preparation reuses each simplex block's exact reference frame,
  avoiding repeated affine solves without changing cell charts or identities.
- Cell validity prepares dyadic source-coordinate endpoints and point-rounding
  bounds in blocks while retaining exact fallback and unchanged certificate bits.
- Live proof guards dispatch common concrete leaf types directly while retaining
  the same content framing and mutation checks.
- Intersection-curve projection can isolate simple stationary roots with
  outward interval bounds and exact endpoint signs, falling back to exact
  isolation. Its root identities may change; projection result identities
  change only through their output arrays.
- Global embedding contact passes reuse exact stratum root nets only for the
  same live cell and exact stratum and residual; the table is discarded when
  the proof returns. Contact decisions and witness identities are unchanged.
- Whole-scope native fidelity features reuse their operation's live primary
  query and witness, including across supported transitions. Strict subsets and
  restored or distinct witnesses retain independent validation; scientific
  identities and archive representations are unchanged.
- Curved profile turning and analytic cylinder chart-sheet selection use
  outward angle enclosures. Mixed conic and rational-spline profiles sum
  directed turn endpoints exactly. Ambiguous turning proofs are refused, so
  profile admission and chart coordinates can change near a turning boundary.
- Native interval execution avoids duplicate validation and batches torus
  source boxes and curve chord evaluations within each pass. Enclosure
  endpoints and per-item proof decisions remain unchanged.
- Curving passes its operation-local computed validity proof to certified
  acceptance without replaying it. Externally supplied certificates remain
  subject to revalidation; result and certificate identities are unchanged.
- Exact coordinate banks own immutable byte-backed integer arrays and reuse
  their framed content fingerprint per live bank; rebuilt banks revalidate and
  fingerprint independently. Scientific identities are unchanged.
- Live proof guards bind opaque exact-coordinate leaves to their canonical
  content as well as their live identity. On fingerprint cache misses, banks
  also validate their derived shape, sparse row offsets, and cached hash. This
  affects only in-process reuse; persisted scientific identities remain unchanged.
- CAD witness ancestry identities reuse the digest returned by the same
  live-PLC validation guard; rebuilt or mutated PLCs are revalidated.
- Exact univariate root isolation forms bisection points and interval-width
  comparisons with integer arithmetic, retaining the same rational intervals.
- Source preparations reuse immutable host copies of intersection-curve chart
  arrays for curve bounds while revalidating the source atlas on each query.
- Exact stratum Bernstein controls use bulk integer word-bank transfer, retaining
  the same exact controls, subdivision decisions, and proof evidence.
- Source preparation reuses exact patch and spline-span proofs only for the
  same unchanged live source. Rebuilt sources reprove their own content;
  per-target trim partitions and per-box interval bounds remain independent.
- Oriented boundary proofs batch exact integer evaluations of simplex facet
  traces and tetrahedron vertex links, without changing contact decisions,
  finding order, or evidence encodings.
- Native meshing, mesh certification, and high-order curving temporarily raise
  the young-generation collection threshold while retaining cyclic collection;
  prior collector settings and all scientific identities are preserved.
- Global embedding contact proofs batch exact integer cone-sign checks and
  reuse cell-local preparation within a proof. Per-pair direction proposals
  and traversal are retained; distinct cell objects no longer share
  residual-dependent subdivision state merely because their IDs agree.
- Native B-Rep projection reuses the selected intersection curve's fixed-shape
  tangent, while host trim fallback and surface-box validation avoid repeated
  eager dispatch. Trim realization and projection frame bits, and therefore
  `BRepProjectionResult.result_id`, can change; certification gates and source
  identities remain unchanged.
- Orthogonal-cylinder intersection projections and trim queries use
  batch-independent native interval realizations on supported fixed charts.
  Point and frame bits, and identities containing them, can change; unsupported
  charts retain their previous scalar route.
- Periodic face projection retains source-coedge seam points and the original
  carrier realization at periodic landmarks and their adjacent binary64 values.
- B-Rep normal and dihedral ranges, blend tangency bounds, and native-curve
  turning controls use outward interval inverse trigonometry and norm bounds.
  Stored angle endpoints and hard-control outcomes can consequently change.
- CAD source-chart, face-image, and geometry-association identities frame exact
  rational tables as bytes. These identities and dependent records change;
  restored records still revalidate their complete exact content.
- Domain coverage prepares exact coordinate maps on demand and combines shared
  rational coordinate bases with integer arithmetic. Supported nodal boundary
  carriers are read from the exact bank, with face maps built only when their
  proofs need them. Exact maps and coverage evidence retain their previous values.
- Mapped quality audits reuse exact block integrals when available, and
  embedding cell preparation reuses exact integer coordinate-basis plans.
  Stored measures, coordinate expressions and proof evidence are unchanged.
- Mapped injectivity projections and restricted-cell validity reuse prepared
  exact integer basis combinations; their witnesses and bounds are unchanged.
- Cell validity batches exact-coordinate rounding checks, retaining exact
  scalar fallback and the same recorded maximum error.
- Affine cell validity combines exact dyadic Jacobians and determinant bounds
  in blocks, with interval threshold screening and exact fallback.
- CAD source bounds, analytic surface derivatives, periodic offsets, and the
  quadratic tetrahedron screen execute supported interval programs in batches.
  Their directed endpoints and exact-arithmetic fallback remain unchanged.
- Mapped-cell image boxes, compatible chart screens, exact lens Jacobians, and
  determinant child restrictions now batch independent interval requests.
  Previously successful bounds and pair-screen fallbacks are unchanged.
  Zero-valued high-degree terms now canonicalize before simplex control
  preparation, so formerly refused or exact-fallback cases may certify by
  the interval route.
- Exact-coordinate interval endpoints verify binary64 proposals without
  unsigned shift overflow; inexact or out-of-range proposals use directed,
  saturating exact conversion.
- `NATIVE_METRIC_3D` vertex relocation off the periodic lift asks meshcore
  once per round which independent moves it refuses, instead of isolating
  them by repeated trial edits, and applies an admitted move in place: the
  native relocation check already runs on the unchanged mesh, so the commit
  writes only the moved vertices and no longer copies and audits the whole
  mesh or reads it back. Accepted meshes, edits and statuses are unchanged.
  `TetraMetricEvidence.implicit_refusals` now counts one refusal per refused
  move per round rather than one per trial edit, so the evidence identity of
  implicit-source adaptations changes. Periodic lifts keep the staged edit.
  Requires a meshcore build with `phx_mc_tet_mesh_probe_relocations` and
  `phx_mc_tet_mesh_apply_relocation`.
- Prepared interval functions can run a whole staged program for all boxes in
  one meshcore call (`execution="batched"`): per-box endpoints are those of the
  per-operation kernels and do not depend on how boxes are batched or on the
  worker count. The CAD mass-measure oracle and host point and Jacobian
  evaluation of analytic patches use it; a program with a primitive the native
  executor does not lower, or with a declared interval extension, keeps the
  host route. The host interval sum and power no longer let a box's signed
  zero or integer-exponent treatment depend on the other boxes of its batch.
- B-Rep projection, trim classification and patch frame evaluation run
  supported analytic patches through prepared interval programs on the host
  instead of one compiled call per point. The residual bound of a replaced
  projection point is an outward-rounded exact binary64 distance, and frame
  values that enter `BRepProjectionResult.result_id` and its status do not
  depend on how queries are batched.
- Surface interpolation error bounds are computed for all pending leaves at
  once in outward binary64 intervals, and surface chart certification bounds
  the target residual and endpoint norms of polynomial target charts by outward
  Bernstein enclosures. A row is accepted against the resulting lower bound of
  the exact budget; a row the interval cannot accept, and rational or
  unsupported target maps, take the exact composition as before. The stored
  `deviation_bounds`, `mesh_to_source_upper` and `source_to_mesh_upper` of a
  source fidelity certificate may be wider in their last digits.
- Embedding image boxes, source normal and Jacobian bounds and cell validity
  determinant thresholds are bounded by certified interval Bernstein
  restriction in meshcore instead of exact rational composition. A pair screen
  recomputes the exact image boxes of two cells whenever the interval excess
  could hide their separation, for periodic images too. Stored determinant
  bounds, subdivision depths and fidelity bounds may change in their last
  digits.
- Mapped-cell injectivity and stratum separation proofs run on exact integer
  kernels in meshcore, batched over the cells and nets of a proof step: the
  symmetric part, its leading principal minors and their Bernstein controls
  are formed in integers over a common denominator, and stratum control nets
  stay integer through bisection, sign checks and the fixed-glue positivity
  check. `MappedInjectivityWitness.principal_minor_controls` and
  `denominator_controls` record one SHA-256 digest per control set, taken over
  the primitive integer net of the exact controls, instead of one string per
  control. Radical coefficients and kernel range refusals keep the Python
  exact route, which produces the same digests. Mapped witness values,
  boundary-face evidence and the identities that include them change.
- Exact cell measures and coverage Jacobian integrals are computed by an
  integer kernel in meshcore from the determinant's Bernstein controls, and
  coverage takes the measures of a block directly from its shared basis and
  exact coordinate bank. Values, signs and exact flags are unchanged; a cell
  the kernel cannot take keeps the symbolic route.
- Exact trace equality on shared simplex faces, exact contact classification
  of boundary triangle pairs, the CAD chart partition and the partition check
  of fidelity witness validation evaluate their cross products, areas and
  lattice values in integers over common denominators. Interval screens,
  decisions, findings and their order are unchanged.
- Chart witness records validate rational chart tokens in integers and hash
  numeric tables as framed array bytes with fixed byte order, and
  `cell_geometry_id` hashes the exact coordinate bank as framed arrays of its
  canonical dyadic and sparse parts. Rational-valued radical entries are
  stored as the equal rational, so equal exact geometry has one identity
  however it was built, and non-canonical parts are refused at construction
  and restore. `SurfaceChartWitness.witness_id`,
  `SourceBoundaryChartWitness.witness_id`, `cell_geometry_id` and every
  identity composed from them change; `SourceBoundaryChartCover.cover_id` does
  not. Certificates and witnesses written before these changes do not restore.
- Source fidelity and domain coverage share one adaptive implicit root-chart
  map within a certification operation: fidelity deposits the live map it
  prepared and coverage accepts it only for the identical live mesh, geometry,
  source and witness with equal frame and controls and every needed piece
  proof; otherwise coverage prepares its own as before.
- A `NATIVE_METRIC_3D` collapse that may move its survivor screens the
  candidate survivor positions of one goal together before the per-position
  evaluation: a position whose spoke lengths do not decrease the objective
  is dropped at once, on the kernel values the per-position evaluation
  itself uses, which alone admits.
- `NATIVE_METRIC_3D` measures metric edge lengths, band violations,
  log-Euclidean means, cell quality and relative determinants with
  deterministic binary64 kernels of the native library instead of NumPy and
  LAPACK. The kernels use only correctly rounded `+ - * /` and `sqrt` in a
  written order, their own `exp` and `log` (within 4 and 6 ulp, with the
  error budgets at the code) and a cyclic Jacobi iteration for the 3x3
  eigenproblems, so the same input gives the same bits on every platform;
  recorded bit vectors are compared by the native tests on each compiler. The
  library checks the arithmetic it assumes (rounding to nearest even, no
  fused multiply-add, gradual underflow) when it is loaded and is refused
  where that differs. The measurements of `TetraMetricEvidence`
  (`minimum_metric_length`, `maximum_metric_length`,
  `minimum_metric_quality`, `maximum_region_volume_error`) are binary64
  values of these kernels; every acceptance that uses them is an exact
  comparison of those values, and validity is decided by exact predicates as
  before. Adapted meshes, edit digests and evidence identities of the native
  adaptation change. The JAX metric routines (`metric_edge_lengths`,
  `interpolate_mesh_metric`) keep their own arithmetic, whose values are not
  bit-identical across devices; the native adaptation reads none of them.
- `NATIVE_METRIC_3D` generates the floating-point goals of its edits with
  deterministic kernels of the native library as well: metric midpoints of
  split edges, the three goals of a collapse survivor (midpoint, half of it,
  and the center of the smallest metric ball of the merged link, by Welzl's
  recursion over a fixed integer permutation), the frame and projection of a
  boundary carrier, and the pulls of a relocation (spring forces, the
  least-squares step and gradients of the measured lengths, band tangents).
  They rest on a `log1p` kernel (within 7 ulp), a Cholesky factor, a
  minimum-norm solve of small symmetric systems on the Jacobi iteration and
  Gram-Schmidt, each in a written operation order; LAPACK, BLAS products and
  NumPy's `log1p`/`log2` no longer appear in the adaptation. Goals propose
  only: exact source points, exact predicates and the measured objective
  decide as before, but an edit may now pick a different carrier than before
  where the last bits of a goal mattered.
- The metric field gate of `NATIVE_METRIC_3D` is a deterministic native
  verdict with the tolerance it had (64 eps of the largest eigenvalue for the
  symmetry defect and the smallest eigenvalue), so a field at that tolerance
  is accepted or refused alike on every platform. A tensor with an entry
  above `2**778` is refused: its lengths could overflow over the exact
  coordinate domain. Periodic equivariance is checked as `M = A R A^T` of a
  member's metric with its representative's under the member's isometry `A`
  (whose transpose is its inverse), in a fixed operation order and without a
  matrix inverse. A metric length that is zero, infinite or not a number is no
  longer read as inside the band: an evaluation that meets one raises
  `FloatingPointError`.
- `NATIVE_METRIC_3D` searches the position of a collapse survivor in the
  native library: one call per collapse direction generates the goals, their
  exact dyadic carriers in the source (integer arithmetic over the exact
  source points), the carriers' tensors and spoke lengths, and admits a
  carrier by the band violations, the exact orientation predicate, the
  determinant floor and the cell quality. Carriers, verdicts and the order
  of the moves are those of the host search it replaces, which evaluated one
  carrier at a time; on the recorded sphere witness the proposals, including
  the survivors' tensors and quality gains, are bit-identical and the
  directed collapses take about a quarter of the time. Relocation proposals
  and the coupled route take the exact carriers of their goals from the same
  native search (the coupled route in its selected source cell); the host
  quantization and its caches are removed. A goal that is not finite is now
  reported by the native search as invalid input.
- The directed neighbors of a binary64 value in the native library
  (`next_up`, `next_down`) are taken on the bit pattern instead of through
  `std::nextafter`, and the smallest and largest of the three or four
  endpoint candidates of an interval operation in the zero-set admission are
  inline comparisons instead of `std::min` and `std::max` of a list. Every
  value is the one computed before: a native test holds the neighbors to
  `std::nextafter` on every class of value and on two million bit patterns.
  On Windows, where both were library calls, the recorded sphere adaptation
  takes about a tenth less time with identical coordinates, edits and
  evidence.
- The native exact carrier search runs on integers of at most 1,024 bits held
  inline. An operation whose result does not fit is detected and the query is
  repeated on the unbounded integers the search used before, so no value is
  truncated and the carriers are the same on either route. Barycentric
  weights are kept as integer numerators over one denominator, each partial
  sum is divided once for all 53 resolutions, and images are rounded from an
  integer quotient; the results are those of the definition, which the
  reference tests now also check on sources with common denominators of about
  300 and 1,500 bits and on subnormal coordinates. On the recorded sphere
  adaptation the coordinates, edits and evidence are identical and the
  adaptation takes about a tenth less time on Windows.
- The integer quotients of the native exact carrier search stop after eight
  correction steps and report an internal error instead of correcting without
  end. With correct integer arithmetic a quotient needs at most four (two on
  every carrier of the tests), so no result changes; the bound exists for a
  platform or build whose wide multiplication is wrong, where the search
  previously did not return.
- Certified surface remeshing does less bookkeeping for each edit and returns
  the same mesh. The faces at a vertex are collected into storage that is
  reused from one query to the next instead of a new array that grew an entry
  at a time, and the temporary store of moved points and appended triangles
  finds a resident page by direct index instead of through a hash table. No
  arithmetic, admission or order of edits changes. Coarsening the 6.3 million
  triangle carrier of the adaptive sphere profile to its 114 triangles takes
  about a fifth less time (397 to 307 seconds in one measured pair) with
  identical vertices, triangles, counters and distance bound.
- Certified surface remeshing validates that its carrier is closed. The
  zero-set and envelope remeshes declare a closed carrier, and before the
  first edit every edge must be held by exactly two triangles in opposite
  directions: a carrier with a border or a repeated triangle is refused with
  an invalid-input status instead of being remeshed. An edge of a closed
  carrier without a neighboring triangle during the remesh, which was skipped
  silently, is now reported as an internal error. Valid carriers return the
  same mesh as before.
- The spatial index of certified surface remeshing tightens itself while it
  is searched and returns the same candidates. A search that inspects a block
  of registered triangles computes the box of each live one, so it leaves the
  block with the union of those boxes, empty when every triangle of the block
  has been removed; later searches skip it. On the 6.3 million triangle
  carrier of the adaptive sphere profile a search examined 217 registered
  rows for 8 candidates, 60% of them removed triangles, and examines 93 with
  this change; the remesh takes about 3% less time (310 to 302 seconds, two
  alternating pairs) with identical vertices, triangles, counters and
  distance bound.
- The blocks of that index hold four registered triangles instead of eight. A
  search computes the box of every live triangle of a block it reaches, so
  smaller blocks cost more block boxes and save those computations: on the
  same carrier the remesh takes about 4% less time for about 50 MB more of
  memory (1,300 to 1,350 MB peak commit), with identical results. Blocks of
  two were not measurably faster and take another 100 MB.
- The spatial index of the surface remesher can be audited: with
  `RemeshTargets::audit_candidates`, every candidate query is compared with
  an exhaustive scan of the live triangles and a difference is
  `PHX_MC_INTERNAL_ERROR`. The native remesh tests run with it, so a block
  box that no longer bounds its live triangles fails them; before, such a
  fault passed every test because a missed candidate rarely changes a result
  on a smooth surface. The remesher's two native entries now return
  `PHX_MC_INTERNAL_ERROR` for an impossible internal state instead of letting
  the exception leave; their C callers already reported that status.
- Native kernels verify the floating-point mode once for each call instead of
  once for each interval program they execute. Every certified entry
  establishes round-to-nearest with gradual underflow and verifies it by
  arithmetic; a kernel reached from it, such as an interval program of a few
  rows, opened the same scope and repeated the verification, whose two
  subnormal operations are slow on common processors. A scope opened under a
  verified scope of the same thread, with no mode write in between, now relies
  on that verification; a mode write ends the reliance. No arithmetic changes.
  On the adaptive sphere profile, whose first adaptation has 1.19 million
  relocation candidates refused by the certified distance bound, that
  adaptation takes 12% less time on Windows (357 to 316 seconds) and the
  three surface remeshes 3% less, with identical coordinates, edits and
  evidence.
- The native wrappers no longer compare an index array against the native
  integer range when it already has the native dtype, where every value is in
  range by construction; arrays of any other integer dtype are checked and
  converted as before. A conversion of a small array takes 0.35 microseconds
  instead of 2 to 3, at every native call that passes indices or identifiers
  (four arrays for each of the 680,000 relocation probes of the adaptive
  sphere profile).
- The source normal cones of certified surface remeshing are outward-rounded
  bounds computed without the platform math library. For the zero-set
  admission the half-angle `asin(|r| / |g|) + asin(2 tolerance / altitude)`
  uses an upper bound of the gradient spread and of the longest edge, a lower
  bound of the gradient midpoint's length and of twice the area, quotients
  rounded up and the upper endpoint of the native elementary arcsine, plus
  2^-51 radians for the rounding of the stored axis. For the surface envelope
  the angle between the axis and each candidate direction and the spread
  `asin((R + c) / |v - p|)` are bounded from above the same way, and the
  floor of its cone, which must not exceed the half-angle, is rounded down.
  Before, lengths came from `std::hypot`, quotients were rounded to nearest
  and `std::asin` and `std::atan2` carried no error term, so a cone could be
  narrower than its statement by a few units in the last place and differ
  between platforms. A cone can now be wider by that much: adaptive implicit
  and envelope surface remeshing may refuse or accept an edit differently
  than before, once, on every platform. The envelope's candidate filters
  still measure lengths with `std::hypot`. The interval operations of the
  zero-set admission moved to one header that both admissions use; native
  tests check the norm and angle bounds against exact arithmetic and prove
  the zero-set floor from exact squares of the area and the longest edge.
- The native meshers measure a Euclidean length as the square root of the
  left-to-right sum of squares (binary64 products, sums and one square root)
  instead of `std::hypot`: the surface CDT's shell split, the radius-edge
  ratio and metric lengths of the volume refinement and improvement, and the
  lengths of the surface remeshing and of the surface envelope. The value is
  the same double on every platform; the three-argument `std::hypot` is not
  correctly rounded in about a third of the calls on Windows and Linux and a
  sixth on macOS, on different inputs, so the three platforms disagreed on
  the meshers' own arguments. Where `std::hypot` returned another double, a
  length changes in its last place, so a mesh whose refinement or
  improvement had a decision within one double of its threshold can change,
  once, on every platform. Nothing is rescaled: components outside about
  1e-154 to 1e154 overflow or underflow in their squares. The coordinate
  resolution of the volume refinement, a one-step length that is subnormal
  near zero, is computed as the step times the length of the transformed
  axis.
- The native meshers take their angles from kernels that give one double per
  input on every platform instead of from `std::acos`, `std::asin`,
  `std::atan2` and `std::sin`: the dihedral angles of the volume refinement
  and improvement, the minimum angle, turns and cone separations of the
  surface remeshing, the surface CDT's minimum-angle threshold and the
  radius of a protecting ball. Arcsine, arccosine and the angle between two
  vectors are computed with binary64 additions, multiplications, divisions
  and square roots in a fixed order (within 7, 5 and 7 units in the last
  place; at most 2 observed), and the two rarely evaluated sines are the
  lower endpoint of the native interval kernel's enclosure. The platform
  functions differ between Windows, Linux and macOS in up to an eighth of
  the meshers' own arguments. The cell size of the volume mesher's hash
  grid is a cube root by Newton's iteration instead of `std::cbrt`, and a
  power of two is formed with `std::ldexp` instead of `std::exp2`. A
  reported angle can change in its last places and a decision within that
  distance of its threshold can go the other way, once, on every platform.
  These values measure and propose; the bounds of the surface admissions
  come from the interval kernel. Host code reaches the same kernels through
  `phydrax._meshcore.angle_arcsine`, `angle_arccosine`, `angle_between`,
  `angle_sine` and `angle_cosine` (C entries `phx_mc_angle_*`), so an angle
  computed on the host and one computed in the library are the same double;
  `angle_arctangent2` is the four-quadrant form of `angle_between`, with the
  sign of its first argument and the zeros of IEEE 754.
- `NATIVE_METRIC_3D` searches the candidate positions of a relocated vertex
  in the native library. The host still builds the star of the vertex and
  its pulls; one native sequence per vertex then generates the goals with
  their dyadic backtracking, projects them onto the carrier hull, passes
  over repeated goals, screens them, takes the exact carriers of the mode,
  passes over repeated stencils, interpolates the tensor of a stencil and
  evaluates each carrier (band violations, determinants with their floor,
  cell quality). Each call returns the candidates of the next goal that has
  any, so a search still resumes across rounds until its star changes, and
  the sequence is the one the host generators produced: on the recorded
  sphere witness the proposals of the plain, deep and refining searches are
  bit-identical. For a periodic star the native candidates are filtered on
  the host by the exact locator of the current star, as before: there the
  native sequence holds candidates that are not proposed. The host goal
  generator, the batched float screen and their bounded-work batching are
  removed. One visible difference in failure: a goal whose screen meets a
  spoke without a finite metric length raises `FloatingPointError` when the
  search reaches that goal; before, it raised when the batch holding the
  goal was screened, which could be earlier than proposals of goals before
  it.
- The CAD profile matrix curves each mesh from the vertex association the
  native CAD route records while meshing instead of classifying every vertex
  geometrically again. A unit test holds the two routes to the same B-Rep
  class wherever geometric classification resolves a vertex.
- Global embedding certification of a connected volume mesh with one closed
  boundary shell now rests on the degree theorem: positive local Jacobians,
  exactly cancelling interior traces and an embedded shell make the map
  injective, so interior cell pairs are no longer proved one by one. A planar
  shell needs no cell-pair proof at all; a curved shell needs exact contact
  proofs only among the cells that own its facets, and only those cells owe a
  mapped-cell injectivity proof. The shell may have any genus. Meshes with
  cavities or several components keep the complete cell-pair proof.
  Certificate checks, witnesses and identities change accordingly.
- The same theorem now certifies a periodic volume mesh on a partial quotient
  (an exact translation group of rank below three) whose quotient is one
  connected complex with one connected boundary shell: exact contact proofs
  are owed only among the cells that own a shell facet, over every lattice
  image, and the certificate records `periodic_exterior_cell_contacts` and
  `periodic_global_degree_one_injectivity`. Quotients with several shells,
  such as a slab or a hollow column, keep the complete cell-pair proof. The
  periodic facet trace certificate is proved once per embedding proof on the
  certificate's own charts, two affine cells compare a shared facet at its
  frame corners, and quotient boundary classification counts incidences in
  grouped arrays.
- Straight triangle cells of a surface mesh in space are cleared by an
  outward-rounded binary64 screen before exact contact work: a pair is
  certified when its boxes are strictly separated, when one triangle's plane
  holds every non-shared corner of the other strictly on one side, or when a
  coordinate projection in which both triangles have certified nonzero area
  certifies the planar contact. Undecided pairs keep the exact rational route.
- Equality of the exact traces of two rational polynomial simplex cells on a
  shared edge or face is decided by their exact values on the principal
  lattice of the maps' degree on that stratum, which is unisolvent for the
  traces, instead of by composing both traces symbolically. Other cells keep
  the composed comparison.
- CAD source coverage and curving repeat less work, with unchanged decisions:
  chart coverage converts block connectivity once per block, prepares the
  overlap boxes and corner enclosures once per triangle bank instead of once
  per 64-row block, and skips that screen for banks of fewer than eight rows
  (one target row per root chart is the common case); exact straight-map
  evaluation shares one image per geometry node instead of one per cell; a
  mapped cell's contact chart reuses its prepared image bounds and is refused
  as soon as an edge midpoint leaves its corner chord; curved contact proofs
  keep each cell's exact Bernstein controls across pair worksets and prepare
  vertex-cone controls only for the cells whose pairs are stated; and the
  monotone-map preconditioner search returns a seed that already clears the
  exact check's rounding instead of solving cutting-plane programs for it.
- Proofs completed in this process are not repeated on the same live,
  unchanged operands: the CAD source shell proof (per chart bank and
  tolerance), source-fidelity witness validation (per mesh, coordinate map,
  source query and witness, including its partition findings), and the full
  replay of a restored CAD complex in
  `PiecewiseLinearComplex.from_stored_fields`. A copy, a rebuild or a changed
  array is still proved in full.
- Mixed prism/tetrahedron lifecycles repeat less exact work, with unchanged
  results: the agreement of the two cell charts on every shared facet is
  proved once per live mesh and coordinate map instead of in every
  `FiniteElementPlan` on them; the exact cell-local density projection
  (`nested_nodal_transfer` with density semantics) combines tabulated
  reference moments per cell instead of expanding and integrating every basis
  product, and cells with one reference map and a constant Jacobian share
  their projection; nested entity containment is computed once per reference
  placement; and exact chart rows already proved to include their cell are
  shared by content across reference-map witnesses.
- Native surface meshing, source-fidelity and chart proofs, and B-Rep
  projection evaluate in batches and prepare per-entity data once: line
  p-curve and source-curve points, trim-lens Jacobian bounds, chord and lens
  bounds, chart parameter boxes and interpolation bounds are evaluated per
  batch with one enclosure per row; identical trim partitions are computed
  once per source preparation; generic curve boxes reuse one prepared
  interval program; and per-face, per-edge and per-intersection-curve
  projection data is prepared once per projection call. A p-curve whose chart
  points are binary64 values keeps one scalar evaluation per parameter: a
  vectorized evaluation can round the last bit differently, and surface
  meshing compares a parameter's chart point exactly wherever it recurs.
- Tetrahedral metric relocation screens bounded batches across independent
  vertex stars, reuses source projections and incidence, and shares edge
  lengths, cell qualities, exact carrier locations, and band results.
- Exact geometric decisions are screened in binary64 before exact arithmetic,
  with unchanged results. The native zero-set band admission refuses a triangle
  as soon as its largest-residual point cannot be certified and reuses identical
  admissions. `MeshingDomainBoundarySource.boundary_distance` evaluates exact
  point-to-chart distances only for chart triangles that can attain its
  certified bounds. B-Rep classification and solid location stop at a face's
  certified carrier distance, and skip edge frames, once it exceeds the query
  radius.
- Native planar-facet recovery does work proportional to each planar polygon
  rather than to the whole complex on every pass, with unchanged output: it
  tests only faces around the polygon's own vertices, keeps a verified cover
  until a cell through it is removed, finds replaced subfaces through the
  source-triangle index, skips boundary edges whose closed projected boxes are
  disjoint from a face side, and decides clear ray sides without expansions.
- `python -m tools.meshing_qualification` accepts `--profile ID` to run selected
  profiles of the CAD profile, implicit adaptation, reconstruction, and
  hybrid-layer matrices and `--merge PATH` to combine such runs. A run that
  does not cover every profile lists its `selected_profiles`, never claims
  workflow completion, and is refused by the installed native validation;
  merged selections covering every profile equal one complete run. The CAD
  matrix solves its P2 diffusion system by Jacobi-preconditioned CG on the
  assembled sparse operator instead of the default solve; its residual and
  boundary gates are unchanged.
- Overset partitioning decides whether a piece and an obstacle overlap by an
  exact edge-separation test instead of constructing their exact clip, and
  screens candidate triangle pairs in binary64 first, with identical pieces
  and areas. `interiors_separated` now tests every edge of a convex polygon,
  not only three.
- Global embedding certification of straight triangle meshes in the plane
  clears neighboring cell pairs with an outward-rounded binary64 screen when
  their intersection provably lies in the hull of their exactly shared corners;
  only undecided pairs run the exact rational contact route. Findings and proof
  records are unchanged.
- Nonperiodic coupled relocation can resolve pair-only stalls with bounded
  neighbor patches selected from audited infeasibility evidence. The complete
  pair/carrier phase still runs first; source constraints, native admission,
  resource refusal, and the strict severity-multiset objective remain unchanged.
- Nonperiodic relocation returns to topology only after native-admitted collapse
  progress; speculative host proposals and native refusals no longer preempt its
  remaining workset. Directed collapse reuses invariant objective data and exact
  rejected numerical variants without changing source or native admission checks.
  Checkpoint-bound internal continuation preserves actual prior work and composes
  observed native refusal increments without changing fresh-run behavior.
- Compatible finite-element transfer reuses exact nested and partitioned
  reference moments in one bounded operation-local native host cache. Full
  mathematical keys and per-call scientific ownership checks preserve matrix,
  error, and exact/enclosed evidence; eviction only recomputes the result.
- Reverse implicit source coverage skips already evaluated box/face pairs when
  expanding candidate neighborhoods. It preserves enclosed distance bounds,
  subdivision radii, deterministic decisions, and failure semantics without
  retaining an unbounded pair cache.
- Reverse implicit coverage can certify smooth source boxes against exact
  affine faces using a centered zero-set constraint and proved triangle
  containment. Bounds may tighten without changing source geometry or
  fidelity tolerances; unproved cases retain point bounds and subdivision.
- Native tetrahedral metric adaptation can propose coupled endpoint and periodic
  orbit relocations after ordinary phases stall, preserving source-positive
  interpolation, actual metric progress, protection, and native admission.
  Per-attempt implicit-facet refusal evidence is ephemeral and never persisted.
  Relocation previews preserve checked-star cells, overlapping commits retain
  deterministic ancestry, and exact inverse preparation is reused within one
  unchanged search.
- Native dense quadratic programs use the declared primal-infeasibility
  tolerance for normalized-ray early stopping, matching the independent audit
  across ordinary and custom-derivative routes without changing policy defaults.
- Implicit root-chart and coverage-degree identities exclude recomputed
  diagnostic tightness and numerical proof-point choices. Exact bindings,
  requested claims, chart ancestry, route/status, and proved component count
  remain identity-bearing; all numerical proofs and refusal checks remain.
  Original checkpoints require explicit requalification and canonical rewrite,
  preserving physical fields and recording old-to-new provenance.
- Implicit source-chart certification bounds live face/piece proof worksets
  instead of materializing every pending continuation and interval query at once.
  Completed round replies are released before the next round. Mathematical
  refinement, output ordering, certificate identities, and refusal criteria are
  unchanged; the working-set bound does not truncate proofs or relax accuracy.
  Local injectivity neighborhoods reuse exact touching-box BVH queries instead
  of quadratic all-piece scans, with bounded query batches and original
  piece ordering for unchanged interval reductions and blocking decisions.
- Near-tolerance implicit root charts use a certified centered squared-distance
  enclosure when the ordinary interval remains undecided. The existing root
  differential preserves cancellation near stationary distance extrema, avoiding
  pathological subdivision without changing the source or requested tolerance.
  This stronger bound may change internal proof partitions; invalid, nonfinite,
  and binary64-unresolved cases retain explicit refusal.
- The required `archived-layer-core` material qualification declares a 256 MiB
  manifest allowance independently of its unchanged 4 GiB archive budget.
  Writer and cold reader use the same explicit profile policy; other profiles,
  all remaining admission checks, archive representation, and library defaults
  are unchanged.
- `SparseHodge.admission_policy` replaces the byte-only `admission_bytes`
  argument with the native complete-Cholesky policy. FE de Rham complexes expose
  it as `hodge_admission`, independently of assembly and Riesz solve resources.
  Ordering, symbolic work, factor capacity, and full numeric working-set limits
  are explicit; policies that shift, replace, or incompletely factor the metric
  are refused. Complete policy declarations now enter Hodge layout and native
  planning identities and are bound into layer/core cycle archives. Geometric
  FE realization identities remain independent of resource declarations.
  Restriction, refresh, and cold restoration preserve or validate the declaration.
- Native CAD, meshing and portable archive registration no longer require OCP
  in the base installation. OCCT comparisons use the explicit `cad-occt`
  extra; `meshing-gmsh` includes its CAD-validation dependency. Checked OCCT
  projection types still load the real provider on explicit access, while
  native-only imports and archive reconstruction leave it unloaded.
- Reconstruction qualification declares per-profile archive member limits and
  fingerprints the complete lifecycle resource plan. Cold readers refuse a
  mismatched policy before archive admission. The larger ellipsoid's measured
  archive uses its explicit member allowance; library defaults are unchanged.
- Unit-box hybrid qualification declares the measured Hodge admission budget
  across source/target degrees, twists and boundary conditions. Other profiles
  and the library's resource defaults are unchanged.
- The `SparseHodge` SPD admission decides positive definiteness with
  `admit_sparse_factorization_values`, which keeps only the pivot evidence
  (status, minimum pivot, replaced/rejected pivots, finiteness) instead of
  copying the whole factor through a JAX callback; decisions and evidence are
  identical. Its declared `admission_bytes` now bounds the factor plus the
  multifrontal workspace (`numeric_admission_bytes`) and refuses with
  `MemoryBudgetError("admission_bytes", …)` before numeric work, so a declared
  Hodge budget bounds the admission's real transient memory.
- Mesh adaptation resolves organization membership (patches, zones, labels) as
  sparse entity-to-scope pairs through `resolve_mesh_scope_rows` instead of a
  dense entities × scopes matrix, which on reconstructed PLCs (one patch per
  source triangle) cost +4.6 GB on the torus-1 reconstruction and tens of GB at
  the next scale. Cell, facet and edge classes are bit-identical. Reconstruction
  qualification profiles declare a refinement memory budget, and all-cell
  marked refinement refuses with `MemoryBudgetError("refinement_memory_bytes",
  estimate, budget)` before any adaptation work when its estimate exceeds it.
- Mixed coarsening indexes the shared faces by cell once per candidate search
  and looks the prior retired entities up in one batched key query per degree.
  Each accepted sibling record used to rescan every face and each prior
  retired entity recomputed the target's entity keys, which made coarsening
  quadratic in the number of records. Candidates, retired records and
  outcomes are bit-identical.
- `CellGeometrySpec.exact_coordinate_bank`, `_ExactCoordinateBankMap.exact_coordinates`
  and `_RetainedCoordinateBank.exact_coordinates` hold an immutable
  integer-dyadic `ExactCoordinateBank` (an int64 odd significand and int16
  exponent per entry, sparse tables for wider significands and `RadicalElement`
  values, a cached hash, rows built only when read) instead of per-entry
  `Fraction` tuples; `CellGeometrySpec.source_coordinates()` returns the bank
  when called without indices. Fingerprints, identities and archive bytes are
  unchanged and earlier archives restore. On the STEP external-combined curved
  geometry the bank drops from 132.6 MB in 3.2M objects to 9.8 MB.
- Layer/core adaptation and validation prove each repeated exact sub-proof once
  per unchanged live operand set (face-image fidelity, image face orientations,
  layer source replay, core edge images, source-edge face overlays and refined
  column certification); any copy, rebuild or changed content proves again.
  Curving distortion tables tabulate each distinct exact restricted chart once.
  Refine, coarsen and validation of the small layer box run 27% faster with
  bit-identical results.
- Geometry association identities hash exact content only.
  `GeometryAssociation.association_id` binds target IDs, source entity IDs,
  source dimensions and indices, roles, occurrence paths, region sides, status
  masks, exact parameters, pieces, orientations and lineage, but no longer the
  `residuals`: sampled chord and projection residuals, which libm, XLA and
  einsum round differently per platform, are stored evidence.
  `SurfaceSourceCharts.source_chart_id` hashes association identities instead
  of their arrays, and the CAD ancestry in `SourceBoundaryChartWitness.witness_id`
  and `MeshInterfaceAttachment.attachment_id` (whose `maximum_residual` is now
  evidence) no longer hash residuals. Restore verifies stored residuals with
  `GeometryAssociation.require_stored_residuals`: an exactly recomputed residual
  must equal its stored value, a sampled one must be finite and non-negative
  (`+inf` only on unresolved rows), and a forged one raises
  `AssociationResidualError` naming the target entity. Association,
  source-chart, CAD PLC, chart-witness, fidelity-certificate,
  certification-report, layer-source binding, result and model identities
  change once; earlier archives must be rewritten. Archives written on another
  platform now restore with the same identities.
- Native PLC recovery bounds its exhaustive Steiner-free suppression search
  (fill existence is NP-complete) by a declared `PlcSearchBudget` (states per
  recovery, counted bytes per search), a field of the recover request and of
  `NativeVolumeSchedule.plc_search_budget` (in `schedule_id` when not the
  default `PLC_SEARCH_BUDGET`). The search's memo of failed states holds 40
  bytes per expanded state instead of a copy of the closed-side set and
  expands the same states in the same order, so outputs are bit-identical;
  recovering the scale-2 torus reconstruction PLC peaks at 130 MB instead of
  407 MB. Power-of-two rounding of split parameters uses exact `ilogb`/`ldexp`
  instead of `log2`/`exp2`, which are not correctly rounded on every libm.
- A suppression search that exhausts its budget is inconclusive rather than
  final: recovery continues to a polynomial relocation-by-peeling pass and
  refuses `STEINER_SUPPRESSION` only if that also fails. `PlcSuppressionSearch`
  reports inconclusive and peeled points, and `PlcSuppressionRoute` records per
  point whether a search fill or peeling recovered it. Pinched and sliver
  wedges whose non-representable split point no search fill can remove now
  recover, so inputs a few ulp apart no longer split between recovery and
  refusal.
- Periodic tetrahedral metric adaptation collapses seam vertices: each paired
  cell-face cap is one planar source facet, and a collapse removes the whole
  lifted vertex orbit in one step (every copy collapses toward the same quotient
  vertex and no copy of a removed vertex survives). A survivor whose vertex
  orbit has a single lifted copy may move; the native mesh checks every
  surviving copy with exact deck images. On Schwarz P, out-of-range edges drop
  from 1031 to 642, all with typed reasons; quotient states are built in one
  sort and reused, so the first pass is about 18× faster. Non-periodic outputs
  are bit-identical.
- `phydrax.linalg` supernodal sparse Cholesky factors differentiate at every
  order. Solve tangents and cotangents reuse the prepared panels; factor-panel
  and minimum-pivot tangents solve the linearised identity
  `tril(dL Lᴴ + L dLᴴ) = dA` in one sweep over the stored panels, and higher
  orders reapply it, so one numeric factorization serves a whole nested
  derivative (first-order derivatives no longer refactor). Existing
  first-order outputs are bit-identical. Reverse mode through factor panels or
  the minimum pivot raises the new `SparseFactorDerivativeError` at trace time.
- Host interval enclosures of `exp`, `log`, `sin`, `cos`, `tan`, `atan`,
  `tanh`, `asin` and `acos` come from rigorous native elementary kernels
  without libm on both interval routes, so they are identical on every
  platform. Native interval programs decide comparisons, track extremum
  identities and report per-box branch evidence.
- de Rham complexes assemble with bounded block-geometry worksets and deferred
  Piola basis tables. The geometry workset is an explicit discretization input
  that de Rham takes from `hodge_resources.workspace_bytes`, Hodge admission is
  a declared budget, and `basis_tables` is a closed `FiniteElementBasisTables`
  selector.
- Dual-quad results restore by certifying the stored cross fields on the
  canonical interval owners instead of re-solving them, and stored quad fields
  and layouts are decided with generation's own acceptance.
- Dense fractional Gaussian paths are drawn through the principal square root
  of the grid covariance, so a key gives the same path with every LAPACK
  (eigenvector signs no longer enter). Law and realization IDs are unchanged;
  dense path values change for every key.
- JAX 0.12.0.1 is qualified for ordered collectives.
- Meshing qualification profiles declare their solve and archive budgets,
  which enter the plan identity and are checked by cold readers; SPD history
  solves use Cholesky. The reconstruction torus sampler evaluates `sin`/`cos`
  correctly rounded (with a proven refinement ceiling), so its samples are
  identical on every platform.
- `linear_elasticity_form` refuses non-scalar Lamé moduli with `ValueError`.
  Array-valued moduli never had a defined per-point meaning (they broadcast
  against the stress axes), so this states the existing scalar contract.
- Adaptive implicit history replay returns each attempt's tangency boxes and
  evaluates each streamed block in one batch (about 15× faster);
  `verify_discovery_history` reproduces the tangency-driven anchor schedule.
- Implicit sign coverage no longer has a pieces-per-side limit: facet pieces
  are exact dyadic halves refined only where they touch narrower band leaves.
  The band is resolved to the larger of the remaining tolerance and the
  source's target-level cell, so the reported band distance may exceed the
  tolerance when the target bound nearly uses it up.
- Periodic cell homogenization factors its SPD operator by the supernodal
  Cholesky with nested-dissection ordering instead of reverse Cuthill–McKee.
  `PeriodicCellProblem(..., factorization=...)` and
  `PeriodicSimplexOperatorPattern(..., factorization=...)` declare the Cholesky
  policy and its resource budget (the default keeps the library budget).
  The policy enters `pattern_id`, so pattern identities change.
- `SurfaceAuditReport.manifold` now also requires every vertex to join a
  single fan of triangles, so surfaces that touch only at a vertex are no longer
  reported as manifold. The non-manifold issue text names both conditions, so
  the identities of non-manifold reports change; manifold surfaces are
  unaffected.
- Tetrahedral metric collapses move their survivor only when every long spoke
  of the moved survivor keeps an exactly representable split; otherwise the
  collapse stays in place. The close-edge coarsening case completes again, the
  anisotropic Kuhn-box case completes in 30 passes instead of 46, and splits
  refused for having no representable point drop sharply; the layer and graded
  cases are unchanged.
- The tetrahedral metric relocation search evaluates goal backtracking, the
  band, orientation-floor and quality screens, and the band tangents in
  batches, and caches located source supports once per adaptation. Results are
  bit-identical; the relocation box tests run about 8× faster.
- Native model archives store equal arrays under different parents once: the
  first occurrence in canonical order is written and later equal arrays are
  content-keyed `shared` references, admitted only after a byte-equality check
  against the written payload. Readers refuse a repeated equal array, so each
  archive has one canonical form; archives written before this change are not
  read. Archive content, result and report identities are unchanged; a PLC
  volume result archive is 9.7% smaller and a torus implicit volume archive
  9.8% smaller.
- Model archives no longer persist wall-clock telemetry:
  `MeshAdaptationResult.elapsed_seconds` and `MmgSessionEvidence.elapsed_seconds`
  are `float | None`, archived as `None`, and restored results carry `None`. An
  archive that stores wall time is refused. Two runs of the same adaptation
  now archive to identical bytes; timing stays in run receipts and benchmarks.
- The model archive aggregate array-byte limit counts each stored owner once,
  as the element limit already did: an immutable physical owner when writing
  and an authenticated shared node when reading. Expanded per-occurrence
  readers (`read_model_archive`) still charge every occurrence; the limit value
  is unchanged. Restoring the torus implicit volume (281 MB stored, 2.25 GB
  logical) leaves 202 MB of distinct array buffers, because owner constructors
  reuse shared immutable arrays.
- Model archives store `MeshingScope.unqualified_entity_ids` as an int64 array
  column and `CellValidityCertificate.cell_map_digests` as a uint8 column of
  32-byte rows instead of manifest JSON lists, through the existing archive
  column records; archives written before this change are not read. Result
  and report identities are unchanged. Manifests shrink from 1.94 MB to 90 KB
  for a sphere implicit volume and from 20.9 MB to 91 KB for the torus implicit
  volume, which now archives (288 MB) and restores under `MODEL_ARCHIVE_LIMITS`.
- Krawczyk chart boxes for coaxial straight-profile revolution pairs pad the
  second surface's angle by a quarter of the chart width instead of a fixed
  `relative_resolution` margin, which had forced charts of about 1e-7 rad and
  hours per rim; a cylinder rim now certifies with 344 charts in about 9 s. The
  inclusion test, policy tolerances and refusals are unchanged; branch charts
  of these pairs differ.
- Native tetrahedral metric adaptation reuses host topology, metric and
  boundary tables per mesh snapshot, builds topology with NumPy grouping,
  caches replacement proposals until a commit touches their neighborhood,
  batches ring-triangulation evaluation, and evaluates relocation carrier
  quantization in exact integer arithmetic. Results are bit-identical; the
  torus epoch replay runs about 2× faster and graded box cases 1.5–2× faster.
  Periodic tetrahedral metric splits accept `simplex:3` blocks exactly like
  `tetrahedron` blocks.
- `CellMeshAuditReport` stores the `CellMeshAuditPolicy` that decided it, in
  place of the free-standing `policy_id` field; `policy_id` is now a property
  of the stored policy. `report_id` is unchanged because it already bound the
  policy identity. The audit report's PyTree and archive representation
  change: archives holding audit reports must be rewritten, with no
  compatibility reads. Restore rebuilds the stored policy and refuses one that
  does not reproduce its identity.
- Cell-quality identities are platform independent. `CellQualityReport.report_id`
  hashes only the mesh, the evaluation request, the gate thresholds and the
  exactly decided failing cell IDs of each gate; the sampled XLA quality arrays
  and float summaries remain unchanged diagnostics outside identity. The audit
  `minimum_measure`, `minimum_mean_ratio` and `maximum_aspect_ratio` gates are
  decided exactly on the binary64 coordinates (outward-rounded screen with an
  exact rational fallback; algebraic ideal corners for polygons) instead of on
  the sampled floats. `summarize_cell_quality` now takes the mesh and the gate
  thresholds: `summarize_cell_quality(mesh, evaluation, *, minimum_measure=0.0,
  minimum_mean_ratio=0.0, maximum_aspect_ratio=1e300)`. Quality report, audit,
  certification and meshing result identities change once; stored quality
  reports without the decided gate fields no longer restore.
- Balanced cut-cell and orthogonal-grid hexahedral admissions are decided
  exactly on the binary64 coordinates, so a stored cut map replays with the
  same decisions on every platform. The direct-dual topology check, the
  relocation trigger, the relocated-candidate check and the final whole-cell
  schedule (minimum corner scaled Jacobian, minimum corner mean ratio, maximum
  edge aspect ratio, positive corners and measure) use the outward-rounded
  screen with an exact rational fallback; the relocation trigger decides the
  64-eps chart margin on the exact degree-(2, 2, 2) Bernstein controls, and a
  relocated candidate must also keep that margin. Restoring a cut map no longer
  replays the relocation optimizer: when the exact trigger fires, the stored
  node images are evidence. Each movable node must be an exact convex
  combination of its authored source support, the result must pass the exact
  admission, and fixed nodes must equal the exact construction bit for bit, so a
  relocated result restores on every platform. The
  sampled XLA arrays stay diagnostics. The audit `geometry_corner_binding`
  issue certifies `|c - x| <= 2^-46 * scale` exactly for the bound geometry's
  exact corner image `c` (vertex-owned nodal coefficients, or the exact
  coordinate-map evaluation) instead of a float `allclose` on tabulated bases;
  elements without an exact corner image report `unsupported_geometry_element`.
  Identities change only where an exact decision differs from the former
  float decision.
- `AdaptiveImplicitSurfacePolicy.minimum_face_area` is removed. A contour
  triangle is degenerate only when its orientation cannot be certified against
  the root error bounds, so tiny valid corner-cut faces are no longer refused by
  a unit-dependent area floor. Adaptive implicit policy and option identities
  change intentionally, and archives storing the removed field no longer restore.
- Adaptive implicit volume carriers use an admission-limited zero-set remesh pass
  that centers vertices within the fidelity band before short-edge collapse, so
  carrier size statistics reach their requested window. Envelope, layer, design
  and CAD surface routes do not request the pass and keep their outputs.
- The adaptive implicit volume route reads a hard uniform size h as the
  restricted implicit volume did: the PLC fill refines to circumradius h, with
  no √6/4 edge-length conversion and no half-maximum radius cap. Compliance
  bounds every tetrahedron edge by the maximum size widened by the compliance
  tolerance on that maximum (2.25 h for the authored 1.5 h maximum), recorded as
  `maximum_cell_edge`. `generate_plc_volume` takes the route-declared, closed
  `size_convention` (`FillSizeConvention`: `"edge-length"` by default, or
  `"circumradius"`). A non-default convention joins the fill stage identity, so
  PLC outputs and identities are unchanged. Implicit volume results change
  once: the saved torus carrier fills with 1766 instead of 5956 cells, and the
  first metric epoch refines.
- The implicit qualification fidelity ladder no longer requires the exact
  volume error to fall strictly. The sagitta-centered carrier's error is a
  near-cancellation of outward and inward caps and is not monotone in the
  tolerance. Every level must instead hold the exact volume inside the certified
  enclosure V(r ± ε) at its certified mesh-to-source bound ε. Both ε and the
  enclosure width must strictly shrink, and receipts record them.
- Selected periodic-power construction avoids repeated exact work without
  changing its outputs. Exact power-vertex resolution checks the required plane
  equality before the global minimum scan and reuses already-admitted exact
  points. Neighbor candidates are screened in vectorized binary64 blocks with a
  proved rounding-error band, deciding every band pair exactly. Identical image,
  coordinate, neighbor-graph and carrier inputs are reused across support rounds.
  Mesh, topology and source-map identities are unchanged.
- Exact real-root isolation reuses one square-free factorization and Sturm
  sequence per polynomial, with integer Horner evaluation and sign-change
  splitting of single-root intervals, across tolerance refinements. Projection
  and intersection results are bit-identical; the STEP quadric curving prelude's
  association and first projection run several times faster.
- Live CAD PLCs, surface-source restriction proofs, source-fidelity witness
  validations and CAD curve-ancestry replays share one process-local proof
  ledger. A proof is reused only for the same live objects whose full content
  and exact scalar settings still match. Copies, rebuilds, in-place edits and
  archive restores replay every proof, and currentness is rechecked on every
  call. Exact spline source bases are cached by full exact content in a bounded
  128-entry table. A curved-quarter cold read drops from about 66 s to 43 s
  with identical IDs.
- Refining a PLC mesh whose boundary vertices are rounded source points keeps
  exactly nested refinement. A created boundary vertex keeps its nested
  binary64 carrier; its exact source point is the stencil combination of its
  parents' source points in their lowest shared chart (segment before
  triangle), at the nearest admissible binary64 parameters. The new required
  `PlcSourcePointWitness.vertex_deviations` bank records an outward-rounded
  bound on each carrier's distance to its source point (parent bounds weighted
  by the stencil, plus the carrier and parameter rounding), or is `None` when
  every carrier is correctly rounded. Coverage certification checks carriers
  against the bound and refuses an excess as `source_point_deviation`,
  reporting the measured distance and the bound. Unrefined meshes keep their
  witness and result IDs. Refined witnesses change ID where a created vertex
  needed a bound, since the bank is then part of the ID, and where a created
  vertex now takes its segment chart instead of a rounded triangle point.
  Archives store the bank, and restore refuses a changed one.

### Fixed
- Anisotropic tetrahedral adaptation can close short edges using coupled
  relocation after the ordinary search stalls. On a derived Cartesian
  seam, the two exact exterior planes are retained even without a segment
  witness. Exact carrier transport, strict metric lengths, and the full
  affected stars are validated before committing; result IDs can change.
- Scalar tetrahedral metric adaptation can improve low-shape cells with
  bounded joint relocation of their adjacent vertices. Proposals are
  rechecked after exact carrier selection and metric transport; every
  touched edge retains the metric band and the existing exact transaction
  validates orientation and boundary coverage. On bounded small meshes,
  shape polishing can improve the mean without falling below the retained
  worst-shape floor. Adapted geometry, interpolation stencils, and evidence
  IDs can change.
- Tetrahedral metric adaptation can split an axis-aligned hull edge when
  the source stencil and edge parameter round to the same interior point
  even if the exact split point is not representable. Exact facet
  coverage and metric checks still apply. Newly split meshes can have
  different connectivity and evidence IDs.
- Implicit carrier remeshing checks the projected source normals on both
  sides of a sharp input edge before freezing it. Poorly shaped carrier
  faces on smooth patches can be edited instead of surviving as false
  creases. Candidate identities can change; certification is unchanged.
- The zero-set certificate's cover-alone reverse proof runs once more, down
  to half the slack between the tolerance and the proved forward distance,
  when every refused leaf lies within one leaf diameter of the tolerance.
  Coarse surfaces of sharp CSG fields, such as an ellipsoid united with
  itself, now certify both ways. Proofs that already passed are unchanged.
- Linear prism coordinate proofs verify that the retained tabulator uses the
  canonical triangle coefficients and axial nodes before reusing a cached
  basis. Altered operands leave the cell unresolved. Canonical prisms build
  their execution shadow on the host with unchanged map digests.
- Native cell-map certification builds on MSVC x64 using the shared
  wide-integer arithmetic. Decimal certificate encoding and digests are
  unchanged.
- CAD fidelity verification uses regular pole charts for eligible sphere
  regions and planar disk centers. Pole bounds include the trim-lens charge
  on region-boundary chords, including chords whose endpoints have equal
  latitude but whose curve does not. The mesher grades pole and polar-trim
  rings by the chart bound and splits over-tolerance region-boundary edges;
  affected meshes and fidelity certificate identities can change.
- AT_MOST size compliance rows (CAD chart circumradius, S3 boundary edge)
  are decided exactly at ties. A unit box meshed at h = 0.5 meets
  R = h/sqrt(2) exactly, yet its float circumradius rounded above the float
  bound and was refused. `SizeComplianceDeclaration.exceeds` now takes the
  per-entity measures (`triangle_circumradius_measures`,
  `edge_length_measures`): an entity farther from t^2 than a proved
  forward error bound is decided in floats, otherwise exactly in the stored
  coordinates (R^2 = a^2 b^2 c^2 / (16 A^2), squared lengths) against
  t = sqrt(F) h (1 + rel) + abs, with `bound_factor_squared` exact (1/2 for
  the chart rows). The quantile's order statistics and interpolation weight
  are numpy's linear ones.
- The CUDA native loader no longer rewraps its own missing-dependency refusal
  as an invalid companion: `CudaNativeUnavailableError` (an `ImportError`) is
  re-raised as is.
- Zero-set certification repairs to 0.8 of the tolerance once a surface needs
  a repair, so the reverse proof has room (surfaces that need no repair are
  unchanged); a carrier witness box must pass the value program's guarded
  evaluation; interval box programs are not copyable and rebinding clears
  their continuity requirement.
- Restricted Delaunay meshing keeps every seed box on which a domain guard
  may fail (`phx_mc_implicit_restricted_delaunay` and
  `implicit_restricted_delaunay` take the value program's guards), so a
  real-power field no longer loses surface components; interval absolute value
  keeps an exact 0 lower end, so real powers of |x| no longer fail their base
  guard on boxes meeting a coordinate plane.
- Tetrahedral implicit sources gate every facet admission on the field's
  branch evidence: `phx_mc_tet_implicit_source` carries `value_events` and
  `TetMeshImplicitSource.value` is an `IntervalBranchProgram`, so an implicit
  facet whose box may hold a jump of f is refused instead of certified.
- Zero-set certification (`zero_set_certify`): every interval enclosure a
  triangle, tube or witness proof reads requires the value program's branch
  evidence to report f continuous on the box, and transversality requires f
  smooth there; the possible-zero cover keeps boxes where a guard (real-power
  domain flag) fails; the reverse proof refuses a domain that does not hold the
  surface, the tube proof stands only within the tolerance, and the implicit
  remesh route and layer wall gate on and report the reverse distance;
  `box_reach` no longer refuses boxes at mesh vertices; the cover refuses
  before its children exceed the box budget.
- Mapped cell location discharges an undecided inverse-root box beside an
  isolated root only when a Krawczyk check over the box and the root's
  enclosure isolates a single root; rootless boxes are bisected and each
  sub-box must be excluded or isolated, so a second tolerance root keeps the
  refusal. Points whose reference roots lie on dyadic bisection planes now
  locate instead of being refused as "inverse-root search is incomplete".
- Certified derivative bounds no longer miss kinks. Nested-JVP acceleration
  and Hessian enclosures differentiate `abs`, min/max and selections
  piecewise, so c(t) = (t, |t - 1/2|) was certified at about 1e-16 chord
  deviation against a true 1/2. Curve chord bounds and generic-map surface
  interpolation, adaptive interpolation and normal-turn bounds now use
  second-order bounds only where the carrier declares C1 or the point map's
  branch evidence (`evaluate_branches`) proves smoothness, a first-order
  Jacobian-spread bound (`binary64_first_order_interpolation_upper`) where it
  is only continuous, and refuse across possible jumps.
- Source-fidelity restore ships the outward hull of the stored and recomputed
  evidence (global and per-cell enclosures, implicit chart rows, and the chart
  cover, which carries its recomputed simplices with the larger bound) and
  refuses an adopted decision the hull does not support, so a stale
  certificate with an undersized stored bound is no longer re-certified.
  Implicit sign coverage is recomputed on restore from the hulled
  mesh-to-source bound; a bound that changes the leaf structure or reaches the
  tolerance is refused. Declared identity change: coverage certificate,
  bounded-homotopy witness, witnessed-boundary and implicit sign-coverage ids
  no longer hash platform-rounded distance bounds (they carry decisions,
  counts and exact leaf structure; the bounds stay validated evidence); degree,
  report and result ids that include them change.
- The surface certifiers refuse coordinates outside the exact predicates'
  domain before contact classification, and the surface-remesh benchmark rows
  run `zero_set_certify` in their untimed quality stage (a refusal or an
  unresolved result is a miss).
- The mesh-source distance certificate (`mesh_certify`) is rigorous (three
  independent reviews): coverage is decided with exact orientation tests,
  overlap vertices are decided exactly before any map is formed (an exactly
  empty overlap is 0), crossing parameters carry error enclosures, affine maps
  are formed only when the determinant's magnitude bound excludes zero and
  ill-conditioned maps refuse, rounding pads follow a written first-order
  derivation with a factor-two margin, and every non-finite value refuses. A
  surface certified both ways is returned when a later angle-only pass fails.
- `zero_set_certify` proves carried triangles by per-triangle witness boxes:
  `carrier_boxes` replaces the caller-declared `carrier_distance` (clean
  cutover); a triangle is carried only when its corners lie in its box and two
  box corners have value enclosures of opposite sign, at the box diagonal, and
  per-triangle carried flags are reported.
- Chart partition certificates refuse overlapping UV triangles (covering
  multiplicity above one) through the shared surface-contact enumeration,
  require consecutive chords of a trim use to join bitwise; the surface
  embedding verifier clears exactly coplanar pairs only on an exact separating
  line, checks its rounding-mode scope and refuses more than 2^32 points.
- Fixed spline source interpolation certificates at interior C0 knot lines:
  a chart triangle crossing a knot line of multiplicity at least the degree
  (rational: decided from knots and weights) is clipped exactly into smooth
  pieces whose vertex residuals are enclosed, instead of using one Hessian
  bound across the crease (which could certify 0 for a distance of 1).
  Possible discontinuities, non-triangular cells across such a line and
  T-spline Hessian bounds without a C1 certificate are refused. Declared
  identity change: fidelity certificate ids and cover ids can change where
  decisions change, and stored deformation records or certificates of charts
  crossing such knots must be regenerated.
- The native volume verifier, the PLC recovery contact grid and the surface
  certifier range-check grid quotients before converting them to integers: an
  accepted coordinate range near the exact-predicate limits previously made
  the cast undefined and could drop contact pairs from the embedding proof.
- Native code builds without GCC 13 flow-analysis warnings (confirmed with GCC
  13.3) and without GCC 16 `-Wall -Wextra` warnings: expansion copies, hull
  projection, implicit contour templates, interval simplex compositions,
  revolution jets and triangle clipping keep their invariants local; behavior
  unchanged.
- `test_predicates` places inputs just below and just above every filter and
  adaptive-stage error bound of the orientation and in-circle predicates, and
  a perturbed sliver sheet exercises fixed-boundary Steiner suppression, the
  search budget's accounting and peeling after an inconclusive search end to
  end (native and through `generate_plc_volume`).
- Fixed welded mesh audits reporting certain self-intersections for disjoint
  coplanar triangles when the floating-point normal cancels.
- Fixed the native CAD qualification intersection evidence reporting a p-curve
  residual that was zero by construction: `maximum_residuals_m.first_pcurve`
  and `.second_pcurve` now measure each patch lift against the declared analytic
  loop, as `.three_dimensional` does. Both reported values change.
- Implicit root charts form certified vector-norm bounds with outward-rounded
  squares and sums, and use directed norms for bracket starting steps and
  sign-coverage resolution. Chart evidence and coverage outcomes can change
  near a rounding threshold. Stored `LayerCurvingImplicitRootTrace.displacement_upper`
  values now enclose the exact represented root displacement plus root error;
  this correction changes `trace_id` and the enclosing source-evidence identity,
  but does not itself change root points, root errors, root-map identity or
  fidelity identity. Directed bracket starts can change root points and errors
  separately. Correctly rounded multiplication in place of floating-point
  squares can change live piece bracket and derivative bounds, which are not
  archived or directly hashed. Exact singular-circle contact now falls through
  to the exact comparison when interval endpoints tie.
- The default spectral topology and execution substrate used differently named
  single-device meshes, so arrays placed by both could not meet in one compiled
  call. The default spectral topology now uses the execution substrate's
  `device` axis; explicitly supplied topologies are unchanged. Default-topology
  spectral topology, physical and modal layout, execution, transform plan and
  preparation report, Maxwell plan, and prepared solver identities change;
  numerical and owner identities remain unchanged. Stored plans with the old
  default identity must be regenerated.
- Source preparations bind their cached artifacts to one live domain; rebuilt
  domains use a fresh preparation. Domain-owned host arrays now have immutable
  storage, so validated-domain reuse cannot be bypassed by enabling writes.
- The error bound that lets a filtered geometric predicate report a certain
  sign formed an integer power through the platform `pow` with no margin. It
  is built by repeated multiplication rounded upward on the host and the
  device route, so an input at the edge of the filter falls to the exact
  route.
- Certified bounds no longer rest on platform routines that are not correctly
  rounded. Cell validity thresholds scaled by vector norms use directed norm
  bounds; layer-curving source admission compares an upper bound of the exact
  residual with its tolerance; coverage roundoff allowances are rounded so
  that they cannot admit more than the exact allowance; planar profile loops
  are accepted only when an interval enclosure of the total turn isolates one
  full turn; the analytic cylinder chart takes its turn from an interval
  enclosure and refuses an ambiguous sheet. Stored determinant bounds,
  coverage tolerances, mapped normals and the identities that include them
  can change in their last digits, and inputs at a threshold can change from
  certified to unresolved.
- Simplicial locator Bernstein conversions use exact rational table
  preparation on nodes of one dyadic barycentric lattice and include the
  table-rounding error in their boxes; the previous table came from a
  floating-point solve whose error was not bounded. A conversion plan is
  admitted before it is built and refused with `MemoryBudgetError` beyond
  dimension 8, degree 16 on an axis, 128 rows of an exact simplex or prism
  system (triangles above degree 14, tetrahedra above degree 7) or 16 MiB.
  Locator tabulation error and custom degree metadata remain separate
  limitations. The unused numerical polynomial route of cell validity, which
  shared that table, is removed.
- The stratum subdivision cache of the embedding proof keyed its root and child
  pieces by cell id although each piece holds one cell object's geometry and
  residual controls, so a later distinct cell object with the same id could be
  proved from the earlier object's exact nets. Pieces are keyed by the live
  cell object and residual-dependent pieces are renewed for every subdivision
  proof. Canonical cell ids are unique within one mesh; rebuilt, restored and
  directly constructed proof objects were exposed.
- On x86-64 with FMA a `NewtonKrylov` step could be refused with
  `LINEAR_SOLVE_FAILED` although its linear solve had converged. The compiler
  evaluated the linear residual in two fused kernels and contracted only one
  into a fused multiply-add; when the residual was exactly zero in one copy
  and roundoff in the other, `scaled_norm` took its scale from one and its
  normalized coordinates from the other and returned a norm of one, which the
  solve reported as `RESIDUAL_TOO_LARGE`. `scaled_norm` now evaluates its
  vector once before taking the scale and the normalized coordinates.
- Reverse-mode differentiation of `solve_causal_recurrence` now refuses an
  unconverged trajectory. The convergence guard sat on the tangent
  right-hand side only, which a transposed solve does not execute, so
  `jax.grad` through a result with `MAXIMUM_STEPS_REACHED` returned a gradient
  instead of raising. The guard is now inside both the forward and the
  transposed implicit solve.
- Distributed PCG, GMRES, FGMRES, and MINRES rescale convergence norms by one
  scale agreed across the pairing's collective. A member-local scale made each
  shard-local member report a different, incorrect norm when their coordinate
  magnitudes differed. Global-array pairings and local solves are unchanged.
- Identical solve plans and templates no longer recompile and retain a new
  executable on every preparation. `PlannedPreconditionerSetup` compared its
  static builder construction by object identity, so each re-planned
  reduced-Newton correction gave `solve_native_conic_program` a new JIT key.
  The construction is now a cache of the planned content: equality and hashing
  use the cost and `content_id`, and flattening still carries it to preparation.
- `NativeHomogeneousConic(newton="reduced")` solves dense programs with zero
  and nonnegative cone blocks through the dense reduced quasi-definite KKT
  system, factored as a block LDLᵀ by two native Cholesky factorizations, with
  the regularization, refinement, correction, and acceptance gates of the
  sparse factorized route. Its compiled solve depends only on the program
  shape. Vacuous orthant rows (zero coefficients and right-hand side) stay out
  of the barrier and its degree, so zero-padded programs follow the iterates of
  the unpadded program. Its two retained block factors are admitted together
  against the factorization byte budget at preparation. Sparse programs and
  other cone blocks refuse it.
- Coupled tetrahedral relocation programs execute in power-of-two capacity
  classes. A local search compiled one native solver per sparsity pattern,
  about 3 s and 210 MB each, and re-analyzed every pattern. A program whose
  class the declared materialization, resource, and factorization limits admit
  is now embedded as bounded dense data and solved on the reduced dense route,
  so a search shares one compiled solve per class; larger programs keep the
  sparse per-structure factorization. Results, certificates, and ray audits
  are reported in original coordinates. On 40 captured sphere models every
  status, iteration count, and decision is unchanged and primal solutions
  agree to 1e-17; the replay drops from 186 s to 55 s and from 49 compiled
  solvers to 10.
- The native homogeneous conic iteration keeps its homogeneous scale strictly
  positive. A step limited by `tau` or `kappa` moved that scalar onto zero up
  to rounding, with an arbitrary sign. On infeasible programs, where `tau`
  tends to zero, that stalled the iteration until its step limit, left the
  proof to a second certificate program, or left the embedding's interior and
  raised from the barrier step. Such steps now stop at the fraction the cone
  steps use. Feasible solves that never reach that boundary are unchanged.
- Coupled relocation neighbor patches grow by every recorded blocking neighbor
  per round. The patch was re-solved after each single added vertex, one
  model per vertex of a closure that can reach the whole mesh, for every
  violating edge and again after every applied relocation. The closure is
  unchanged: a patch still ends only when a model records no blocker outside
  it, so a stall still means no relocation exists with the full patch. Which
  successful relocation is found can differ, and a resource refusal names a
  patch that holds every recorded blocker.
- Native zero-set triangle admission can certify a whole-triangle translated
  extrusion when the tolerance-wide gradient-flow bound is inconclusive.
  Uniform endpoint signs, a strict directional derivative, outward interval
  coordinates, and subdivision-rounding slack remain required. Distance bounds
  may be more conservative when the new proof stops subdivision earlier;
  outside-band geometry and reversed orientation remain refused.
- Reconstruction transfer and reanalysis consume explicit source coefficients
  and the owning form, so retained numerical fields can continue without a
  fabricated completed-solve object or a repeated source PDE solve.
- Committing a certified finite-element topology result no longer materializes
  every numerical and exact-reference PyTree leaf solely to detect transformed
  callbacks. Nested callback warnings, dynamic leaves, and promoted identities
  remain unchanged.
- Canonical model-content comparison accepts existing payloads admitted under
  larger archive policies instead of reapplying the generic archive size limits.
  Recipe, dtype and byte equality remain exact; external archive read/write
  admission limits are unchanged.
- Mixed adaptation archives restore a later refinement cycle after complete
  coarsening without requiring an unrelated layer-root owner. Restoration
  proves the returned root's retained cell identities and exact identity charts,
  then rechecks target coordinate maps, hierarchy, lineage and material classes.
  The original root geometry identity remains bound to the retained ancestry.
  Canonical coordinate-owner reconstruction rejects jointly forged ancestry
  labels and stale cached restriction or geometry-layout identities.
- The original larger-torus reconstruction profile declares 32 GiB for
  refinement, admitting its measured 674,928 children under the unchanged
  48 KiB-per-child estimate. Other profiles retain their prior declarations;
  solve budgets and scientific acceptance criteria are unchanged.
- The larger native reconstruction torus declares a 32,769-member archive
  limit, accommodating its measured pre-refinement capture while retaining
  the existing archive byte and solve budgets. Its refined accepted-state
  archive remains subject to the same admission checks.
- Native tetrahedral metric adaptation includes implicit-source gradient-tangent
  relocation proposals at the current carrier offset after the existing
  directions. Exact positive source stencils, source-hull restrictions,
  orientation, strict metric objective, and native zero-set admission remain
  unchanged; a conservative distance refusal does not exhaust these additional
  admissible directions.
- Finite-volume preparation and nested conservative remapping now use declared
  coordinate geometry rather than rounded carriers. Exact partition/embedding
  evidence, physical moment errors and material-side identity reach the consumer.
  Rational volume integration meets a relative budget without an absolute cutoff;
  remapping refuses prepared endpoint errors that exceed its existing coverage
  policy. Static closure reports its measured residual and preserves the admitted
  polyhedral producer bound. No volume normalization or overlap filtering is used.
- Native intersection tests no longer require incidental bitwise equality
  between symbolic moments and moments of rounded simplex carriers. Independent
  carrier volume/first-moment checks retain their original tolerances.
- The mixed layer/core source-strata test preserves witness-bound grouping
  across numeric mesh versions, uses finite per-case archive limits, and
  rebuilds optional source metadata through one shared warm/cold forgery helper.
  Its cold subprocess uses a case-specific 21,600-second deadline after measured
  restoration exceeded 900 seconds; library limits and global timeouts are unchanged.
- Legendre–Lobatto preparation now certifies binary64 node and weight rounding
  through native exact polynomial isolation, including rounding-boundary ties.
  Immutable host tables are reused; Gauss and Radau routes are unchanged.
  Corrected Lobatto rules and derived tensor-field identities are regenerated
  rather than retaining platform-dependent SciPy rounding. HP archive replay
  continues to require exact stored element identities.
- Adaptation keeps volume-region associations separate from geometric facet
  constraints. Interior region faces remain free in later metric epochs;
  declared lower-dimensional features, interfaces and protected scopes retain
  their constraints. This avoids false PWL representability refusals without
  rebasing exact geometry or relaxing source or metric admission.
- Layer/core lifecycle qualification sums per-material physical content accurately
  across highly refined meshes. The inventory check retains its original tolerance
  without mistaking sequential accumulation roundoff for failed conservation.
- Native tetrahedron moments-only intersections integrate exact symbolic
  construction coordinates rather than rounded physical vertices. Exact term
  contributions feed compensated binary64 sums, avoiding the thin-overlap
  error that caused a false finite-volume double-coverage refusal.
  Simplex-partition results instead integrate the actual emitted dyadic
  carriers, so their measures and first moments agree with their signed
  quadrature partition. Thin-carrier second moments use a reliability filter
  and exact rational fallback. Existing ABI and coverage tolerances are preserved;
  numerical measures may change, and the exact route has a higher kernel cost.
- Native tetrahedron quadratic moments integrate symbolic intersections directly.
  Second-moments-only common-refinement requests no longer require a representable
  rounded geometric fan. Actual simplex-partition requests still refuse positive
  intersections whose rounded carriers collapse.
- Scalar affine-P1 L2 transfer can assemble mixed mass from certified zeroth,
  first and second overlap moments with Cartesian measure. Canonical basis and
  physical-geometry checks, conservation, pullback and native solve evidence are
  retained. Higher-order fields and non-Cartesian measures still require their
  geometric quadrature data.
- File and resource-set publication preserve other publishers' staging entries
  on allocation collisions and after a committed staging name is reused.
- Battery immutable campaign records use durable cross-platform publication,
  including Windows directory flushing and no-follow namespace admission.
- ROCm confinement and battery atomic-output tests cover unprivileged Windows
  directory reparse links while retaining file-symlink coverage where available.
- Native tetrahedron intersection volumes and first moments integrate exact
  symbolic construction coordinates rather than rounded physical vertices.
  Exact term contributions feed compensated binary64 sums, avoiding the
  thin-overlap error that caused a false finite-volume double-coverage refusal.
  The ABI and coverage tolerances are unchanged; numerical measures may change,
  and the exact route has an explicit higher kernel cost.
- Layer transition archives validate retained coordinate provenance against
  the independently restored preceding endpoint. Standalone retained banks
  remain data rather than source authority: their coefficients, execution
  shadows and current scientific geometry are revalidated without requiring a
  historical authentication chain. Mapped layer-root checks remain unchanged.
- Common refinement certifies an interior centroid apex when no mesh-vertex
  cone partitions an otherwise admissible polyhedral cell. Star-shaped warped
  prism face fans in concave layer/core histories can therefore remap without
  changing finite-volume geometry or tolerances. Previously successful vertex
  decompositions are unchanged.
- Native parametric surface meshing conforms internal source-cell edges using
  shared exact parameter subdivisions, preventing hanging extraction vertices
  from creating undeclared contacts in locally refined T-spline meshes.
- Supported HP adaptation results now retain compact source-bound replay
  inputs for cold reconstruction. Restore rebuilds concrete field elements,
  worksets, interfaces and trace constraints, then replays conforming
  refinement or complete-sibling coarsening and verifies geometry, lineage,
  request identities and field transfer. Prepared source epochs and callbacks
  are not retained. HP result IDs and archive representation change; non-HP
  results are unchanged. Nonconforming exported cell meshes retain their
  explicit audit refusal.
- Bounded batched solver objectives reconstruct their parameter-lane pullback
  in the backward trace instead of retaining a batched tracer in a custom-VJP
  residual. Reverse differentiation now works when the last `lax.map` batch is
  partial; fixed-state cotangents and failed-case acceptance gates are unchanged.
- Native implicit surface metric adaptation preserves the declared half-period
  chart lift for regular cell corners through split, collapse, flip, relocation,
  and exact publication. Collapsed boundary corners remain explicit; uncertain
  candidate lifts are refused. Planar and other periodic adaptation paths retain
  their existing decisions, and final scientific certificates remain required.
- Nonperiodic tetrahedral metric relocation continues its finite source-candidate
  search after a native refusal instead of marking the vertex exhausted.
  Pending searches retain only local numerical data and survive speculative
  topology-phase returns that make no native mutation. Moved closed stars are
  invalidated before returning; accepted topology edits and periodic changes
  retain conservative whole-cache invalidation. Host and device execution share
  this schedule. Exact ancestry, metric improvement, native zero-set distance,
  and embedding checks remain required for every move.
- Adaptive implicit volume archives restore a shared query and domain only after
  comparing their complete stored discovery recipes and replaying discovery.
  Matching scoped fidelity owners retain their tighter tolerance for subsequent
  metric consumers; differing scientific inputs remain independently validated.
- A stalled implicit surface metric edit can relocate a free singleton-orbit
  vertex when the move strictly reduces the out-of-band edge count and passes
  the existing chart, orientation, and exact source-support admissions.
  Final metric measurement and scientific certification are unchanged.
- Native PLC suppression can peel a thin wedge along directions toward its
  incident cells when the existing inward-normal direction cannot fill it.
  Directions are tried lazily in deterministic cell order, without additional
  ray buffers; every replacement still passes exact orientation, facet
  preservation and cavity-coverage checks. This closes the perturbed
  lobed-sphere recovery refusal without changing successful earlier choices.
- Portable meshing archives register the canonical `PlcSearchBudget` value,
  preserving declared search limits and schedule identity through cold
  reconstruction of image and PLC sources.
- Native PLC suppression stops repeated cavity growth. It could grow a merged
  wedge cavity layer by layer and rewrap it without end on inputs a few ulp
  from ones that recover (the scale-2 torus reconstruction on every
  platform); growth now stops at the first exactly repeated obstruction state
  (the first unfilled wedge and its sorted open sides), which terminates because
  the state set is finite, and a last-resort pass cones or peels the remaining
  open pockets. Recoveries that never repeated a state are bit-identical, and
  the scale-1 torus input recovers in 3 s instead of 211 s.
- Common refinement of polyhedral cells decomposes each face on the same
  triangles finite-volume geometry integrates (planar faces fanned from their
  first vertex, warped faces from their vertex centroid). On warped faces the
  refinement previously fanned from the smallest vertex and described a
  different cell than the FV volume, so even an identity remap refused with
  "certified overlap measures exceed finite-volume cell volumes"; a face that
  FV rejects is now `INVALID_GEOMETRY`. The coverage tolerance, the ledger and
  FV geometry are unchanged.
- Paths that read exact interpolation-stencil weights no longer assume every
  weight is a `Fraction`: weights may be `Fraction | RadicalElement`, and a
  radical weight previously raised `AttributeError` (owner-local periodic
  adaptive transition identity) or leaked into rational-only results (periodic
  vertex-ancestry and orbit checks, trim-edge split parameters, mixed
  layer/core column certification). Each path converts weights through
  `rational_coefficient`: a rational-valued radical is used as its `Fraction`
  and an irrational weight is refused with `ValueError`. Fraction weights are
  unchanged, so fingerprints and archives are identical.
- `intersect_tetrahedra` decides its status and topology the same on every
  BLAS. Previously, rounded plane offsets `np.dot(n, o)` (errors up to 6e-8 at
  2**30) and the BLAS `ddot` accumulation order decided whether boundary
  corners were admitted. For the far-offset corner overlap:
  - Windows x86-64 OpenBLAS 0.3.34 (Haswell kernel, sequential, no FMA)
    returned `SUCCESS` with 2 of the 4 vertices and no faces;
  - Linux aarch64 OpenBLAS 0.3.34 (neoversev2 kernel, `fma(a2, b2, a0 b0) + a1 b1`)
    and the reassociated orders returned `UNCERTAIN_PREDICATE`.

  It now returns `SUCCESS` with the exact 4-vertex, 4-face polytope everywhere.

  A `SUCCESS` reports the exact polytope of the exact half-spaces of the
  binary64 vertices, the same half-spaces that decide status and volume:
  - vertices are the exactly feasible plane-triple points, merged by exact
    equality and reported correctly rounded;
  - faces are the exact incidences, ordered by exact orientation signs;
  - closure requires every directed edge once with its reverse, every vertex on
    a face, and Euler characteristic 2. An unclosed or out-of-range exact
    construction cannot occur for a positive volume, so it raises
    `RuntimeError`.

  Vertices are never merged after rounding, so distinct exact vertices can share
  a binary64 coordinate (a zero-length edge); `_pressure_patch` accepts that.

  A `ZERO_MEASURE_CONTACT` keeps the tolerance enumeration over the binary64
  `np.cross` face normals. Vertex admission, face membership and the normal
  orientation are exact residual decisions there: a fixed-order sum with a
  derived rounding bound, then rational arithmetic on the undecided rows.
  Plane-triple points are exact and reported correctly rounded. An uncertain
  plane-triple orientation or an unresolved contact enumeration returns
  `UNCERTAIN_PREDICATE`.

  Degeneracy and orientation of an input cell come from its exact determinant,
  so a decided cell is no longer `UNCERTAIN_PREDICATE` in filtered mode. The
  determinant is compared with the exact threshold
  `max(absolute, relative * max(scale**3, 1e-300))` on the binary64 tolerances
  and edge scale. The `SUCCESS` volume threshold is the same expression. No
  platform `pow` or rounding is involved. Dot products, norms and determinants
  in the module use the fixed order `(x0 + x1) + x2` instead of BLAS.

  On a 1387-pair corpus in 3 predicate modes:
  - status, volume and `volume_error` are unchanged wherever the old topology
    was a closed polytope, and so are the faces, up to renumbering;
  - the vertex coordinates change in 1809 of those 1854 rows, to the correctly
    rounded exact vertex. The old ones were LAPACK solves with rounded offsets:
    typically 2–64 ulps away, up to 19k ulps for an ill-conditioned plane
    triple, with `-0.0` (and once `-7.4e-17`) where the exact coordinate is
    `+0.0`. Near-coincident pairs also lose their tolerance merges, which
    moves coordinates by up to the coordinate tolerance;
  - all 662 old `SUCCESS` rows with unclosed topologies are closed `SUCCESS`
    rows now. These are 536 far-offset rows and 126 near-coincident rows (a cell
    and its translate by 1e-13 to 1e-8, at the coordinate tolerance);
  - 151 solid rows that were `UNCERTAIN_PREDICATE` are closed `SUCCESS` rows
    now: 14 far-offset rows, plus 137 filtered-mode rows with an uncertain
    plane-triple orientation. Their topology equals the exact-mode result.
- Native PLC recovery's Steiner-point suppression no longer loses a subface or
  a segment chain interval. Where a wedge meets a new subface from both sides,
  the cone fill from a cavity vertex on that subface could be accepted with
  every cone positive while filling straight across the subface, and recovery
  then refused `OUTSIDE_DOMAIN` at its final embedded-entity check, at any
  search budget. An apex must now carry every wall through it as a cone face,
  and a removal commits only when its proposal carries the merged chain interval
  and every new subface with its mark. Recoveries that never took that path are
  bit-identical.
- `guard_derivative_validity` holds at every derivative order. Its JVP rule
  returns the guarded primal and tangent, and the status-mode NaN scales are
  guarded values kept through reverse-mode linearization, so for an invalid
  result nested and mixed derivatives (forward or reverse, including `hessian`
  and third order) are NaN with `failure="status"` and refused at run time with
  `failure="error"` (whose reverse-mode refusal goes through an identity
  `custom_linear_solve`). Second derivatives whose first-order tangent was
  constant previously came back as a silent zero. First-order outputs on valid
  inputs remain bit-identical; higher-order results satisfy the analytic
  derivative contract, but signed-zero bits may differ between traces.
- Boundary-layer corner stretch no longer depends on how the platform rounds
  exact distance ties. When a column's probe distance is attained by two or
  more candidates (its foot on a wall vertex or edge, or on several triangles,
  as on every planar wall), the minimum is computed exactly on the binary64
  inputs and rounded once instead of being decided by float argmin/min. Planar
  columns now get a stretch of exactly 1 on every host, where some were
  `1 + 2⁻⁵²` on some hosts, so their layer meshes and identities can change.
  Columns without an exact tie keep bit-identical stretch values.
- `ImplicitPointProjectionPlan` second and higher derivatives were silently
  zero because the normal-gauge JVP returned a stop-gradient primal. They are
  now total derivatives along the normal-gauge level-set flow
  dx/dθ = −F_θ ∇F/|∇F|² for nested forward, reverse and mixed modes, checked
  against exact sphere and rotating-plane flows; first-order results are
  bit-identical.
- Adaptive implicit discovery resolves lattice-face tangencies ("hugs") on the
  lattice where they occur: a group of cells around the touched face with a
  strict gradient component, proved boundary arcs and contours forming one disk
  proves that the existing contours span the zero set there, and the tangency
  cell is resolved with a witness inside it. Resolutions are recorded in
  `AdaptiveImplicitScaffold.local_resolutions` and checked by polygon and
  history replay; only tangencies no group proves still re-anchor or remain
  unresolved events.
- Adaptive implicit discovery resolves constant-sign cells on a sharp CSG
  crease (union, intersection or difference), such as the seam of two
  overlapping spheres: a cell is resolved when the min/max branches prove the
  field strictly monotone along one axis, two corners have different extremal
  branches, and the cell has a witness; the decision is recorded in
  `local_resolutions` and checked by replay. A possible-zero cell proved free of
  the zero set keeps a witness (its centre with a certified distance bound), so
  every possible-zero box of the cover is witnessed. Root-scaffold fidelity and
  chart setup admit a cell without a strict gradient only when the field is
  non-smooth and its branch ledger does not prove the cell smooth; such faces
  are bounded by root witnesses.
- Periodic TPMS fills rebuild the fundamental-box boundary (caps and contour)
  with split, collapse and flip/relax passes graded away from short seam edges,
  and choose per axis the box offset where the surface meets the face most
  steeply; every vertex keeps its certified root and caps pair by exact
  coordinates. Schwarz P and gyroid network fills meet the HARD shape schedule
  with no bad cells (previously hundreds to thousands of slivers), HARD is the
  default for network fills, and the fixed-topology design window widens from
  about 1e-4 to ±0.131 in level. Sheet fills default to SOFT (HARD needs two to
  three edges across the sheet thickness). A periodic collapse whose new cell
  would join two lifted copies of one vertex orbit is rejected.
- Zero-set band admission no longer overflows the native stack: piece
  splitting uses an explicit work stack and refuses at binary64 resolution
  relative to the triangle's scale.
- High-order curving relaxation repairs locally: round `k` frees the nodes of
  the cells the latest certified candidate does not prove valid plus `k` rings
  of node-sharing cells, averages the distortion over the cells sharing a freed
  node, and solves that star with the native `NewtonTrustRegion` on nodal
  displacements in units of the mean straight edge length, so the trust radius
  and step tolerances do not depend on the model's length unit. Every other
  node keeps its projected position and no round runs once every cell is
  proved valid. Curving the external-combined STEP model, whose projection
  inverted a cap tetrahedron, now certifies in the first round.
- Layer source evidence carries over through complete mixed coarsening: a
  coarse wall chart is accepted when its coarsened child charts exactly
  partition it (contained, same orientation, no overlap, areas summing exactly)
  and agree with its affine source parameters, and the children share one layer
  column and source-wall identity. Coarsening previously failed with "no unique
  exact source-face/reference-map ancestor".
- Certification accepts layer wall faces of the authored wall association kind
  (B-Rep or surface), so layer/core meshing of a non-B-Rep surface domain no
  longer fails `association_source_witness: face_kind`.
- Endpoint replay in layer/core association transfer is reused: scoped fidelity
  inputs bind through their live query and witness and their exact tolerance.
  Previously nothing was recorded, so every validation replayed every endpoint.
- Certified source-fidelity bounds hold on every platform without libm or
  LAPACK: angles, cosines and tangent conditioners in source fidelity, domain
  and curve boundaries, analytic implicit profiles and implicit source charts
  are decided by the rigorous native elementary kernels or correctly rounded
  IEEE operations, including inputs one ulp around the cardinal angles where a
  libm result's last bit decided a bound.
- Certified geometric bounds use per-operation rounding and exact predicates
  throughout: B-Rep bounds and normal ranges (including conic-root revolution
  poles); exact candidate distances in B-Rep projection instead of a fixed
  epsilon filter, and certified distances for non-rational quadric frames;
  exact disjoint, contact and overlap decisions for tetrahedron intersections;
  exact distance, volume and area bounds in the geometry kernels; an exact
  constructed Lipschitz bound for neural implicits; exact Jacobian-determinant
  Bernstein coefficients for IGA certificates; underflow-aware discretization
  certificate budgets, including periodic transfers and polyhedral stars;
  flush-to-zero-safe outward steps for device certificates; and exact
  straight-trim joins for native surface pole rings.
- DXF import reads ellipse right-angle parameters as exact right angles and
  binds single right-angle ellipse ends to their exact axis points; spline ends
  are certified like conic ends at junctions, and profile B-spline ends may keep
  certified gaps to their vertices. Out-of-range Sturm chains are reported as
  certificate status, and unsupported curved profile loops are refused with a
  typed reason.
- Native curve quadrature terminates within a rigorous rounding bound.
- Structural sparse operators of vector-valued fields act on the field's
  `(dof, component)` space, so strong Dirichlet constraints on vector fields are
  eliminated sparsely instead of being refused.
- Implicit sign coverage absorbs a target/source disagreement component when
  each of its leaves is proved within the tolerance of the zero set, by its
  distance to a leaf of opposite certified sign, instead of reporting a
  violation; a component farther than the tolerance is still violated, and the
  absorbed distance is part of `distance_upper`.
- Implicit sign coverage certifies coarse targets whose boundary lies farther
  than the band resolution from a finely discovered zero set. The 0.01 m
  hidden-disconnected-components volume case now passes in 353 s at 4.8 GB.
  It previously failed `source_boundary_homotopy` after 2187 s at 10.3 GB on
  a target whose material is all within 0.0161 of the exact spheres
  (tolerance 0.02). The changes:
  - A leaf off the target band that may hold a zero is bounded by its
    farthest distance to a retained root witness, which encloses a zero. It
    is not refined toward the target. Before, it was halved down to the leaf
    floor, or left unbounded (unresolved) when it lay beyond the band
    resolution.
  - Absorption bounds each disagreeing leaf by its directed distance to the
    nearest opposite-sign leaf or its farthest distance to a root witness,
    halving it while the bound exceeds the tolerance. Before, the farthest
    pair distance included the opposite leaf's own extent: 0.051 against a
    true 0.012.
  - A violation names the sign of the leaves that stay farther than the
    tolerance.
- Adaptive implicit discovery no longer refines without end when the zero set
  touches or hugs a lattice face. Such a box is the new
  `AdaptiveImplicitBoxIssue.TANGENCY`: all its possible zeros are proved to lie
  within 2⁻⁸ of its width of one face. Discovery re-anchors to the first
  lattice in its fixed sequence whose exact planes avoid every tangency face
  found so far and never refines a tangency; a tangency left on the final
  lattice is reported as an unresolved tangency event. Anchors increase through
  a finite sequence and refinement is bounded by the root tolerance and
  binary64, so discovery terminates.
- Archives restore across operating systems. Source-fidelity certificates,
  source chart covers and source chart witnesses are identified by exact
  content only (`SourceFidelityCertificate.certificate_id`,
  `SourceBoundaryChartCover.cover_id`, and `SourceBoundaryChartWitness.witness_id`,
  which no longer hashes the CAD fidelity evidence carried in its CAD PLC);
  certified float bounds and cover corners, which libm, XLA and BLAS round
  differently per platform, are stored evidence. Restore recomputes each
  certificate and requires equal exact content, overlapping certified intervals,
  and claims derived exactly from the stored bounds; it keeps the stored bounds
  and the bound-limit decisions made at generation, and a mismatch raises
  `SourceFidelityReproofError` naming the bound and cell. Layer-core full-atlas
  replay keeps sampled chord residuals as stored evidence. Certificate, cover,
  witness, certification report, PLC, result and model identities change once;
  earlier archives must be rewritten.
- Source chart covers of meshing domains take their vertices from exact source
  data or the centers of certified enclosures instead of XLA surface
  evaluation, so cover vertices and bounds are identical on every platform;
  generic-carrier cover bounds include each vertex's distance to its exact
  source point. Stored cover simplices and bounds of meshing-domain results,
  and identities that hash them, change once.
- Implicit metric adaptation no longer fails with "Created implicit vertices
  require exact source-stratum support" when an implicit-only collapse, move or
  flip leaves a created vertex whose exact stencil spans no single source
  simplex, as in the offset-ring torus epoch. A created zero-set vertex then
  requires the validated target root-chart witness of a boundary face
  containing it and records no mesh parent; a created interior vertex takes its
  parent from the source-cell ancestry of its incident target cells. Vertices
  without either support are still refused.
- Native B-Rep solid location decides points exactly on a cylinder axis; a
  point on a hole axis or a revolved solid's axis is no longer reported
  unresolved.
- Native face projection resolves points on a cylinder's periodic seam whose
  rounded angle falls just inside the outward 2π chart bound: the undecidable
  trim uses the certified seam-edge closest point, so P2 curving no longer sees
  unbounded source residuals at such seams.
- B-Rep solid location certifies containment through trimmed torus faces with
  exact ray-torus crossings (isolated real roots of the exact quartic,
  certified trim containment, tangent rays refused in favor of the next exactly
  chosen direction).
- Owner-local periodic motion refuses a cumulative coordinate stencil with
  non-rational exact weights instead of building non-rational vertex
  coordinates.
- Restoring an accepted meshing result keeps the stored cell-quality samples and
  float summaries in its quality, audit and certification reports instead of
  replacing them with the restoring platform's XLA re-evaluation, which can
  differ by a few ulps across platforms. Restore still recomputes the exact
  quality identity and gate decisions and requires them to match, requires the
  stored samples to describe exactly the recomputed cells (structure, shapes,
  dtypes and cell IDs), and requires every stored copy of the quality report to
  hold the same evidence. Result, certification, audit and quality identities
  are unchanged.
- `HybridMimeticDiffusion` accepts polyhedral cells with warped faces, such as
  boundary-layer prisms whose side quadrilaterals are not planar; it previously
  refused them with "Hybrid geometry fails the affine first-moment identity".
  Each warped face contributes one trace facet per planar sub-triangle about
  its vertex centroid, the same triangles the finite-volume geometry uses for
  cell volumes, centroids and face area vectors, so the first-moment identity
  and affine reproduction are exact and neighboring cells share each facet with
  opposite orientation. Trace unknowns are indexed per facet (`facet_count`,
  `cell_facets` replacing `cell_faces`, `facet_faces`, `facet_centers`,
  `facet_shares`, `face_potentials`); boundary laws stay indexed by face.
  Porous Richards and transport plans, which need one unknown per face, refuse
  warped faces with an explicit error.
- On a non-POSIX host a native meshing provider worker is refused as
  `PROVIDER_UNAVAILABLE`: `NativeWorker` raises `NativeWorkerError` of kind
  `"unavailable"` instead of a bare `OSError` that escaped the provider's
  `MeshingFailure` boundary.
- Projector Monte Carlo sums the post-annihilation norm, the committed and
  initial populations, and the validator's population check in one ordered
  compensated order, so inactive capacity padding is an exact no-op: resource
  transport to larger group or support capacities stays bitwise and the
  validator reproduces committed populations exactly on every platform.
- The internal ordered `compensated_sum` takes a `where` mask of logical terms
  and chooses its sequential or 32-term blocked algorithm from their count, not
  the padded capacity: each lane is bitwise the unmasked sum of its selected
  terms, wherever the excluded entries sit. Projector Monte Carlo norms,
  populations and the validator pass their active masks, so transport across
  the 64-term boundary (for example 60 active terms at capacity 60, 70 or 128)
  stays bitwise. Unmasked reductions are unchanged.
- MPM transfer, momentum and angular-momentum gates and energy ledgers reduce
  padded streams over their logical terms: particle mass, momentum, kinetic,
  material, external-work and plastic sums pass the active particle mask,
  APIC affine and axisymmetric route sums the valid routes, contact and grid
  kinetic sums their active nodes, and block-sparse storage sums the valid
  storage slots. 60 active particles give the same bits at capacities 60, 70
  and 128, and block-sparse sums no longer depend on storage capacity. Dense
  storage sums are unchanged; unpadded runs keep their bits.
- Particle and SPH diagnostics reduce padded streams over their logical terms:
  exchange-ledger torque and relative power, Morris and artificial-viscosity
  dissipation, density-diffusion means and variance rates, barotropic and
  weakly compressible SPH mass, momentum, angular momentum, energy and power
  diagnostics, and masked production-qualification residuals pass their active
  particle or valid pair masks. Their bits no longer depend on particle or pair
  capacity (for example 60 active particles at capacity 60, 70 or 128);
  unpadded configurations, capacities of at most 64 and the default
  qualification mask keep their bits.
- The internal `compensated_sum_chunks` takes one `where` mask per chunk; each
  chunk follows the algorithm of its logical term count, and masked
  `compensated_sum` reduces through it with unchanged bits. Finite-volume stage
  and accepted conservation ledgers sum sources and net cell content over
  active cells and the boundary-outward stream over active boundary routes, so
  their sums no longer depend on inactive cell or route slots or on interleaved
  interior routes. All-active ledgers whose blocks hold at most 64 routes or
  only boundary routes keep their bits; unmasked reductions keep their programs.
- Particle-grid splat balance evidence sums the active, supported and dropped
  source totals and absolute totals over the active sources (`certified_sum`
  takes `where`), so they no longer depend on particle capacity or inactive slot
  positions.
- Mapped particle-grid splat deposits take an optional `target_valid` mask of
  logical storage slots, and block-sparse MPM storage passes its valid nodes, so
  splat target totals and absolute totals sum only logical slots. The balance
  tolerance and its roundoff-model gate count the routes of the active sources,
  the active sources and the logical target slots instead of the route,
  particle and storage capacities. Target totals and the tolerance no longer
  depend on block-sparse storage capacity, and the tolerance no longer depends
  on particle capacity (for example 60 active particles at capacity 60, 70 or
  128). Dense, fully active configurations keep their bits.
- Adaptive cubature sums the active cell estimates and errors through their
  activity mask, so the returned value, error estimate and termination decision
  no longer depend on `max_cells`; they previously could change when
  `max_cells` exceeded 64 while at most 64 cells were active.
- `RowGramLinearOperator` plans the canonical storage of a sparse factor from
  its concrete topology at construction, so its exact diagonal (and the
  matrix-free Jacobi preconditioner of Craig solves) works again for sparse
  operators built without a storage plan instead of refusing traced topology.
- Finite-element mass and stiffness operators assembled by the discretization's
  compiled program are rebound to their concrete topology on return, so sparse
  cost estimation and `linalg.solve` accept them again (for example the FEM-BEM
  volume-source mass operator).
- `assemble_masked_finite_element` rebinds the mass and stiffness operators
  leaving its compiled program to their concrete topology, keeping relation,
  coefficients, properties and operator IDs, so sparse cost estimation and
  `linalg.solve` accept them instead of refusing traced topology.
- MACE sources with residual-nonlinear interactions
  (`RealAgnosticResidualNonLinearInteractionBlock`) reconstruct natively: their
  scalar density normalization `alpha`/`beta` keeps its rank instead of becoming
  a one-element vector that the interaction refused.
- MACE provider RECORD verification compares the open handle and the path each
  with its own earlier `stat`, so unchanged provider files verify on Windows,
  whose handle and path queries report different `st_ctime` values; replaced,
  rewritten and touched files are still refused.
- A MACE source equivariant-linear weight vector of the wrong length is refused
  with the source contract error ("do not match the declared irreps") before it
  is split, instead of surfacing as a NumPy reshape error.
- Certified distance, chord, norm, frame and quality bounds round outward in
  directed binary64 arithmetic instead of padding round-to-nearest estimates:
  source distance sums, curve and surface chord, point and box bounds,
  implicit volume diameters, radius-edge and dihedral bounds, hexahedral frame
  norms and the exact lower bound of det^(2/3). The bounds no longer depend on
  libm accuracy or the platform's rounding of intermediate results.
- Implicit volume certification receives its embedding proof through one
  channel; computed surface acceptance no longer takes an unused embedding
  argument.
- T-spline basis identities bind only exact evidence, so a T-spline archive
  restores with the same identity on every platform. Condition numbers and other
  floating-point basis diagnostics are stored evidence, not identity.
- Archived algebraic periodic source charts restore in an independent process,
  and periodic vertex witnesses are transported through vertex reorders.
- DXF conic angles snap to exact right-angle multiples only for exact degree
  values. An ELLIPSE from parameter 0 to the binary64 value of 2π imports as a
  closed periodic carrier, and full-turn ellipses export with that DXF
  convention; other joins need a declared gap and report a transformed loss.
- Cut-fraction query balls provably contain their exact subboxes, with exactly
  rounded host radii and an isolated device sign test.
- `ThermalJuttnerDistribution` tail support and tail-mass bounds use a rational
  exponential enclosure and round the exact bound upward. The Markov cubature
  weak error bound and omitted-population certificates round their exact values
  upward, the latter certified on the host. Global-block fit evidence is
  measured on the published rounded polynomials and documented as sampled
  evidence, not a bound.
- Endpoint jets are rounded once from their exact rationals.
- Meshing qualification measures process resources on every operating system
  and writes LF-terminated records; the remap fixture draws its jitter with
  unfused NumPy operations, so its inputs are identical across platforms.
- Owner-local cell-geometry restore rebuilds archived graph-migration evidence
  and refuses an archive whose stored evidence identity does not match the
  recomputed one; a forged migration evidence identity previously survived
  restore.
- `MeshAdaptationRoute.DEVICE_METRIC_3D` runs the native tetrahedral metric
  phase schedule (one exact-checked split batch, then collapse, before flips and
  ring reconnection) through the shared native state loop instead of a private
  loop on the superseded schedule. Device and `NATIVE_METRIC_3D` targets now
  agree in vertex IDs, cell global IDs, connectivity and coordinates; device
  cell IDs were previously non-contiguous.
- Periodic native tetra states orient each quotient cell by the exact
  orientation of its representative lift. Sorted `simplex:3` connectivity rows
  previously produced reversed quotient cells, and native tetra creation refused
  them as invalid input.
- `MeshAdaptationResult` archives of native and device bisection and metric
  routes (`NATIVE_BISECTION`, `DEVICE_BISECTION`, `NATIVE_METRIC_2D`,
  `DEVICE_METRIC_2D`, `NATIVE_METRIC_3D`, `DEVICE_METRIC_3D`) now write and
  restore. Their evidence (`TetraMetricEvidence`, `DeviceTetraMetricEvidence`,
  `LocalMetricEvidence`, `DeviceMetricEvidence`, `BisectionEvidence`) and
  `BisectionHierarchy` have canonical archive registrations, and
  `MeshAdaptationResult.from_stored_fields` restores these routes from stored
  fields alone. It recertifies both endpoints and rebuilds lineage, stencil,
  geometry and mesh transition, P1 transfer, target metric, hierarchy and
  compliance through their owners. Change, status and transition kind are
  decided exactly from the evidence. Floating-point evidence is hashed as
  stored, and so is the prepared identity, because the result does not retain
  its request. `NATIVE_POLYHEDRAL` results restore too: the polyhedral
  hierarchy is rebuilt from its exact parent map, and the conservative remap
  over restored finite-volume plans keeps its overlap measures as stored. The
  exact coordinate source of an adapted polyhedral target now stores its
  parent map identity and vertex IDs, so restore recomputes its identity. A
  `MeshDistributionTransition` restores with its lineage routes and inherited
  ownership recomputed exactly; rebalanced ownership is kept as stored.
  `NATIVE_METRIC_SURFACE` results restore with their surface-metric outcome.
  Its local evidence is rebuilt, the status and counts are decided from it,
  the edit is reassembled against the restored lineage, the metric is rebound
  to the target vertices, and the chart witness must be the one the restored
  target certifies. `MMG` results restore as retained data; Mmg is never
  re-run. The unknown lineage is recomputed, and the Mmg evidence and the
  target's `AdapterReport` records are rebuilt by their constructors.
  Transitions carrying a `VolumeMaterialChain` restore with every epoch map
  revalidated: endpoints held only inside the chain are restored with their
  coverage recomputed (`DomainCoverageCertificate.from_restored_inputs`).
  `OMEGA_H` and `HP` results remain unregistered and are refused at write.
  Native mixed results still restore only through their layer/core replay
  inputs.
- `CellMeshingResult.from_stored_fields` restores results that carry adapter
  reports (provider targets such as Mmg and fTetWild). It rebuilds each
  `AdapterReport` and its losses, profiles, requirements, capabilities,
  waivers and stages by constructor, and requires the report identities to
  reproduce.
- The restricted-Delaunay implicit volume route (`implicit_restricted_delaunay`)
  no longer refuses its own acceptance with "A validated embedding cannot be
  combined with another in-hand proof". The route hands acceptance the
  validated embedding and that embedding's own certificate. This is one proof,
  so the validated embedding is used; any other in-hand embedding, premise or
  validity is still refused alongside it.
- Native implicit meshing results archive and restore. A `CellMeshingResult`
  whose certification is bound to a `NativeImplicitSource` was refused at
  write. The source now archives as its compiled geometry, sampling grid,
  adaptive discovery and authoring profile, and restore rebuilds each through
  its owner (the discovery recomputes its proof) and requires the source
  binding identity to reproduce. A restored certification also rebuilds each
  distinct owner once across its domain, fidelity query and feature source
  roles. An analytic-profile volume (restricted Delaunay) therefore keeps the
  profile as its own source query and no longer fails coverage with
  `analytic_source_identity` on restore.
- Certified results whose global embedding was proved by nested restriction
  (adapted refinements of certified sources) now archive. Restore recomputes
  the source validity and embedding over the restored source mesh and coordinate
  map, rebuilds the transition, and re-proves the nested-restriction embedding
  during acceptance.
- `CellMeshingResult.from_stored_fields` accepts an uncertified result
  (`certification` is `None`, as `certify_cell_mesh` without certification
  inputs produces, e.g. overset registration parts), so such results no longer
  write and then fail to restore. Restore re-audits the mesh under the audit
  policy stored in its audit report, default or custom, and requires the
  recomputed audit, quality and result identities to match.
- `brep_defeature` again certifies plane-pair fillet removal when the source's
  straight edges carry exact conic-root endpoints at the fillet contacts. An
  edge extended to the restored sharp corner now drops its stale endpoint roots
  at the coedge level as well as the edge level; the coedge check previously
  looked up edge indices in the vertex replacement map.
- A B-Rep Boolean no longer publishes a rounded angle as an exact conic
  endpoint parameter. When an endpoint moves onto a new circle or ellipse
  carrier, `parameter_exact` is kept only if the source endpoint already had it
  or exact evaluation of the carrier reproduces the endpoint point; otherwise it
  is `None` and the root keeps its outward enclosure. Exact line junction boxes
  at such a root use the exact quarter-turn phase when the enclosure contains
  one. B-Rep models now refuse a circle or ellipse endpoint whose
  `parameter_exact` does not reproduce its `point_exact`. Boolean results that
  moved such endpoints get new model and source identities.
- CAD volume meshing of an exact B-Rep sphere certifies its collapsed poles and
  periodic seam. Since sphere poles became rooted latitudes
  (`AffinePCurve(ConicRootLinePCurve)`), the CAD pole-lens and pole-fan
  incidence checks and the CAD chart vertex labels accepted only straight pole
  lines, so curve ancestry raised on the u = 0 seam at a pole apex. All three
  now also accept a rooted pole latitude under B-Rep authority, as the chart
  partition already did; the exact side, collinearity and range checks are
  unchanged. The B-Rep trim-sheet proof now covers a spherical revolution:
  each pole use must replay its exact full-interval collapse and name the
  latitude ±τ/4 exactly, seam latitudes come from their exact conic endpoint
  roots, and the full-turn sheet declares both pole quotients. The CAD sheet
  bounds a reference piece on such a use by those exact latitudes and its
  chord instead of an outward box that crossed the pole. Any sphere sheet that
  cannot be proved is still refused.
- Layer/core source-chart validation evaluates restricted and composed target
  maps on the geometry's exact coordinate bank when it has one. It previously
  evaluated them on the binary64 execution coordinates, so a child of a curved
  parent whose map node is non-binary (for example y = 7/160) carried that
  node's rounding and was 1 ulp from its exact source-chart image. With the
  exact 0.0 tolerance, renewal after the first mixed refinement of the
  `unit-box` layer/core lifecycle refused with "Target coordinate map is
  outside its exact source-chart tolerance." Mapped and adaptive-implicit
  traces use the same evaluation, and the tolerance is unchanged.
- `prepare_common_refinement` (and so `prepare_unstructured_conservative_remap`)
  accepts dimension-qualified cell kinds such as `simplex:3` and `tensor:3`
  whose reference vertex and entity order equals their standard family. It
  previously raised "Unsupported cell kind 'simplex:3'", which stopped the
  material history transition of the `archived-layer-core` lifecycle.
  Refinements of standard-kind meshes are unchanged, bit for bit.
- Mixed-kind finite-element meshes (blocks with different local DOF counts,
  such as hexahedra, pyramids and tetrahedra) run matrix-free cell actions
  through the same per-block quadrature and kernels as sparse structural
  assembly. They previously fell back to an executor with higher-order default
  rules, so on non-affine cells the sparse and matrix-free operators differed
  (relative ~3e-5) and the sparse system failed the affine patch test.
- `PlcAssociationTransfer` decides stratum membership exactly. A vertex lies in
  its named vertex, segment or facet only if its source-point chart is that
  stratum or one of its boundary strata, its carrier lies exactly in it, or the
  stratum meets the carrier's rounding box. The float facet distance with a
  slack scaled to the domain's bounding box is removed; it admitted any point
  within the slack and refused facet corners whose exact orientation is zero
  (measured 1.4e-14 to 3.6e-14 against a 1.42e-14 slack). Edge rows match
  their segment by vertex pair, and `propagate` checks target rows against the
  renewed source-point witness.
- Results certified with a `SurfaceEnvelopeDistanceWitness` restore from model
  archives again. Cold restore handed the stored witness, whose derived chart
  source and witness are archive recipes, to fidelity validation unrestored,
  and validation refused it; restore now rebuilds the witness through its
  owners before validating it.
- `phx.algebraic.krawczyk_certificate` no longer certifies boxes without a
  root. `I - Y [J]` was formed from two endpoint products, which is not an
  enclosure when the preconditioner has mixed signs, and nothing was rounded
  outward. The certificate now encloses `f(center)` and the Jacobian range
  exactly, splits interval products by sign with outward rounding of every
  binary64 operation, and tests the image against the exact rational box
  `[center - radius, center + radius]`. The reported image encloses the root.
  Non-finite coefficients are refused with `ValueError`.
- `phx.algebraic.smale_alpha_certificate` decides `alpha < (13 - 3 sqrt 17) / 4`
  exactly; it previously accepted points whose exact alpha exceeds the
  threshold. Derivatives are evaluated exactly at the binary64 point;
  outward-rounded binary64 bounds of beta and the gamma bound, from a verified
  linear solve, decide first against an exact bracket of the threshold, and
  the exact rational solve runs only when they straddle it. `beta`,
  `gamma_upper` and `alpha_upper` are binary64 upper bounds.
- Structural sparsity tracing no longer folds decisions that depend on backend
  floating-point behavior. Host-folded floating arithmetic (`pow`, `mul`, ...)
  and subnormal constants could select the opposite `where` branch from XLA,
  which flushes subnormals to zero, so the traced pattern missed runtime
  Jacobian entries. Integer and boolean arithmetic and exact normal floating
  data still fold. Floating `add`, `sub`, `mul`, `div`, `min`, `max` and
  conversions of constants now carry outward enclosures padded for
  multiply-add contraction, approximate device division and flush-to-zero, and
  a comparison or `searchsorted` folds only when the enclosures decide it.
  Other predicates keep both branches. Integer `div`/`rem` fold with `lax`
  truncation semantics, `bitcast_convert_type` reinterprets bits, and
  `reduce_precision` no longer passes unrounded constants through.
- Native meshcore C++ tests now build with GCC and MSVC: request designators
  follow declaration order, `std::minmax` results are compared component by
  component instead of through a C++23 heterogeneous pair comparison, and the
  surface-envelope test uses `std::numbers::pi` instead of POSIX `M_PI`.
- Native meshcore builds with MSVC. Exact wide-integer arithmetic uses
  standard C++ carry and 64×64→128-bit product helpers, with the compiler's
  exact wide multiply where available (`unsigned __int128`, `_umul128`,
  `__umulh`), and exact combinatorics cancel common factors instead of using
  128-bit intermediates; every exact value is unchanged.
- Native meshcore no longer uses `long double`. Affine-metric inverses and
  periodic excess sums are binary64 in the same operation order on every
  platform, so GCC on aarch64 now matches macOS and MSVC bit for bit.
- Native 3D refinement no longer reads an uninitialized circumcenter when a
  constrained facet's metric circumcircle is degenerate; the equatorial-ball
  test returns the same decision for every input.
- MSVC builds use `/fp:precise` and require MSVC 19.30 or newer, where it does
  not contract `a * b + c`; clang-cl builds forbid contraction explicitly.
- Host interval endpoints order signed zeros as IEEE 754-2019
  `minimum`/`maximum` (-0 below +0, first NaN wins) on every platform, so host
  and native enclosures and their fingerprints agree on x86-64 as on arm64.
- Native surface routes certify shared line-revolution seams, rims and poles
  exactly. The trace of each edge is matched as an exact harmonic-affine
  function; a collapsed pole curve is proved from exact zero radial
  coefficients. Shared spline trim edges are proved equal piece by piece from
  exact rational samples bounded by the trace degree. Corners of non-B-Rep
  surfaces reduce exact whole turns of a full-turn axis before comparison.
  Reconstructed triangle patches report exact outward-rounded parameter boxes.
- A refused curve endpoint box during native surface meshing raises a typed
  `MeshingFailure` that names the curve, instead of a raw `ValueError`.
- Adaptive implicit source-chart certification narrows each undecided piece's
  root interval with interval Newton before the tolerance test. Pieces near
  the tolerance band therefore certify or refuse as violated instead of
  subdividing without bound. A face is refused as straddling the tolerance only
  at binary64 resolution. Acceptance IDs change for faces that previously
  needed tolerance subdivision.
- Intersection-curve parameter enclosures for point queries stay inside the
  chart's surface region, so trimmed T-spline meshing no longer refuses a
  parameter box that crosses the patch domain by rounding.
- Native PLC refinement splits protected embedded segments that no facet
  carries, so encroached interior segments are refined instead of leaving
  unmet final quality.
- Native PLC Steiner suppression may enclose unconstrained volume Steiner points
  while merging a recovery wedge; source and boundary vertices remain protected.
  This removes an unresolved recovery on a reconstructed lobed sphere.
- Hierarchy coarsening reads retained root vertices through target vertex IDs,
  so periodic rebinding that reorders rows no longer loses exact endpoints, and
  periodic exact coordinate rows survive coarsening of algebraic meshes.
- Periodic region and feature controls bind the authored source entity sets
  rather than the provider's internally canonicalized rows.
- Exact algebraic periodic carrier publication places each cell in the
  fundamental domain by its exact centroid, removing nonmanifold publication of
  material carriers.
- Boundary-layer extrusion selects CAD solids by their canonical BRep occurrence
  identity rather than a literal occurrence string.
- Planar structured boundary anchoring leaves chart vertices without a source
  vertex unanchored while still requiring each source vertex to be claimed once
  along the oriented chain.
- Native surface-source and surface-root-atlas archive restoration rebuilds nested
  mesh and geometry records through their owners before reconstruction.
- Warped boundary-layer faces can certify declared wall contact through an exact
  tetrahedral control-hull intersection when plane separation is inconclusive,
  without approximating the bilinear face or admitting wall penetration.
- PLC source-face refinement inserts the new point before legalizing child
  faces, so exact predicates use its source coordinates instead of an artificial
  corner. This removes a deterministic two-flip cycle in material-cavity recovery.
- Curving rollback retains the initial exact-query projection cache rather than
  repeating source intersections after candidate evaluation; returned geometry,
  residual evidence and refusal status remain unchanged.
- Standalone native image qualification constructs its source manifest through
  the canonical artifact owner instead of importing another qualification tool.
  Installed native guards verify the actual loaded library belongs to the
  installed meshcore wheel, not merely a matching version string.
- Native exact quotient rounding canonicalizes exact zero to positive zero
  without changing negative nonzero underflow or zero-denominator refusal.
  Dependent execution-array and container fingerprints may change.
- Exact affine coordinate maps use canonical polynomial embedding charts after
  complete source-expression equality, removing false unresolved pyramid/prism
  vertex and edge contacts without replacing curved maps by corner surrogates.
- The public `execution.ExecutionGroup` retains its concrete static type,
  allowing native plan execution to distinguish serial results from
  distributed assemblies in source and installed-wheel consumer annotations.
- Combined FE/FV qualification and standalone distributed FE reporting share
  the same executed restart component when selected together, avoiding a
  duplicate full workflow without reusing prior-run acceptance.
- B-Rep adaptation replays complete CAD root, face, and edge ancestry before
  accepting mixed B-Rep/curve association tables. Every curve row is bound to
  its target edge and exact root interval partition; omitted, swapped,
  overlapping, or foreign ancestry is refused rather than silently dropped.
- Model row-recipe restoration releases its recursive visitor memo on success
  and refusal, preserving shared restored nodes without retaining scientific
  owners until cyclic garbage collection.
- Implicit qualification releases completed source-field and adaptation
  intermediates before the target physical solve.
- Native model artifacts admit up to 16 MiB of scientific manifest metadata
  while preserving their format, content identities, and existing array,
  container, dtype, shape, and nesting admission checks.
- Source-edge and affine edge/face replay use conservative prepared spatial
  bounds before their exact checks. Nearest-wall column proofs use indexed
  candidates while preserving exact co-nearest supports and source identities.
- CAD curve-lift validation reuses exact rooted patch endpoint preparation
  within one operation while retaining each endpoint's source and chart checks.
- Prepared CAD sources reuse host interval programs for repeated fallback
  surface boxes, retaining the actual patch owner and the original rounding,
  override, and refusal behavior.
- Curved-contact rational matrix products and symmetric-product principal
  minors use the canonical exact integer accumulator. Only final minor evidence
  is normalized to rational values; algebraic extensions retain exact arithmetic.
- Implicit chart residual evidence encloses absolute field magnitude on both
  sides of zero, rather than retaining a negative signed upper endpoint.
- Meshing benchmarks report source/execution proof-depth decision shares and
  full-versus-parent-assisted certificate parity with separate parent replay
  timings. All-invalid workloads retain their evidence without reducing an
  empty set of certified determinant bounds.
- Dense finite-element functionals retain the prepared reference quadrature
  separately from each field's physical points and weights. Coupled fields and
  custom cell residuals use the same rule, and functional geometry retains its
  actual block identity.
- Implicit polygon output staging uses explicitly released mapped numeric
  buffers, preserving final owning arrays and exact row order. Connected
  triangle complexes retain their canonical component labels without a
  redundant whole-face sort and relabel copy.
- Native mapped-core quality proposals prove the retained per-vertex size field
  over their exact reference cavities and preserve it during source rebind.
  Conforming boundary repair protects authored vertices and constrained facets.
- Native implicit carrier remeshing accepts validated int32 incidence without
  widening the source mesh and uses bounded file-backed scratch with explicit
  I/O failure status.
- Identical overall and scoped fidelity requests share the proof computed in
  their current certification operation. Distinct bounds, including signed
  zero, retain distinct certificates. Live surface handoffs also require exact
  control representations and unchanged scientific witness content; cold
  reconstruction still reproves inputs.
  Implicit cover-existence checks no longer allocate a whole-cover mask.
- Sparse Hodge admission uses native approximate-minimum-degree Cholesky and
  derives its factor-entry allowance from the existing factor-byte budget.
  Full factor-byte and symbolic-work checks remain enforced, and numerical
  Cholesky still rejects indefinite or singular metrics. Preparation ordering
  and plan identities intentionally change; generic sparse policy defaults do not.
- Material source association, reference authoring, deformation, overlap, and
  revalidation propagate explicit intermediate mapped-chart parents. Coverage
  reproof distinguishes the actual immediate parent from the authored material
  reference without retaining historical geometry in coordinate banks.
- Quadratic tetrahedral validity uses bounded outward-interval block screening
  of the original source and execution maps, with exact fallback for
  inconclusive cells. Screened cells can omit reusable map indices, so later
  parent-assisted proofs re-screen them; changed bounds and index availability
  can change certificate or containing artifact identities.
- Adaptive implicit volume carrier remeshing uses the declared hard
  whole-surface fidelity bound for new faces, limited by an analytic profile's
  established tube, and separately retains the original scaffold bound for
  untouched faces. The selected bound is included in carrier identity and
  achieved evidence. Foreign scopes and absent or zero bounds required for
  remeshing are refused; final additive fidelity, chart, and source-coverage
  proofs remain required.
- Polyhedral finite-volume face areas and face, cell and quadrature centroids use
  local coordinates to avoid cancellation on small translated cells while
  retaining the original affine first-moment and solver tolerances.
- Hybrid mimetic diffusion uses GMRES by default without asserting unproved
  self-adjoint or positive-definite properties for its matrix-free operator.
- Placed sphere boundary covers retain interval-certified source coordinates and
  derivatives using the sphere's binary coefficients and exact placement.
- Source trim covers prove mixed native-period and exact literal seam junctions
  on the same chart sheet, retaining the original source parameter intervals.
- Native B-Rep tessellation retains source-edge parameters in their original
  curve gauge rather than applying the normalized chart conversion twice.
- The planar thin-channel qualification uses a 0.02 m target and 0.03 m
  maximum consistent with its 0.02 m channel, retaining hard median-size
  compliance, the 25° minimum angle, and the authored source geometry.
- Native interval networks retain authored junction topology and all incident
  source-curve closures. Exact chart-bound endpoint replay rejects altered
  parameters, occurrences, and missing proof while preserving Kirchhoff assembly.
- Categorical image volume meshing retains one explicit global affine over the
  index-space PLC, including reflected orientation, exact source-point and
  region coverage evidence, and physical-metric native controls.
- Native surface-envelope fills use source-faithful conforming PLC subdivision,
  complete facet and protected-edge ancestry, and certified carrier-rounding
  displacement in the original-source fidelity proof.
- Mapped periodic embedding supports exactly translational isometry groups and
  proves disjoint curved-image contacts through exact Bernstein subdivision;
  unsupported nontranslational groups retain explicit unresolved evidence.
- Accepted-result restoration validates canonical semantic provenance without
  encoding its static payload twice. Native provenance premises preserve tuple,
  list, and signed-zero identity distinctions.
- Native PLC volume compliance evaluates final quality and retained size targets
  without modifying the mesh. Initial refinement and improvement records remain
  historical evidence, separate from generation-bound final residuals; native
  combined-size residuals remain diagnostic while individual hard controls
  are enforced with their own compliance policies.
- Composed PLC boundary carriers round once from their original exact source
  stencils. Read-only candidate evaluation rechecks orientation, quality, and
  retained size targets without rewriting historical native state or residuals.
- Material checkpoint reconstruction validates raw site and placement metadata
  against canonical identities and binds numerical contents at the checkpoint
  boundary without making dynamic material arrays static.
- Dynamics and solid-mechanics exports load their canonical owners lazily.
  Owner-local metadata collectives reuse bounded byte channels, prepared mapped
  queries traverse the host BVH, and empty periodic owners retain collective
  validation without unnecessary local bisection.
- Native torus volume bounds use an analytic longitude primitive with certified
  boundary integration for exact translated, oriented, and oblique frames.
- B-spline curve control-hull bounds require containment in the exact knot
  domain. Exact prepared placed-spline spans provide normal bounds for
  nonbinary placements without admitting unsupported non-spline sources.
- Native solid queries can restrict each point to an exact solid and occurrence;
  an empty selected occurrence path denotes the unplaced definition frame.
- Repartitioned overset receptors bind physical faces through stable scientific
  vertex identities and explicit owner/neighbor incidence, including periodic
  self-faces. Boundary, wall, and excluded scopes retain their declared meaning
  instead of reusing rank-local facet ordinals.
- Finite-volume rejection reports the final attempted retry while retaining the
  original accepted content and time-step state. Geometry preparation preserves
  triangle areas across different local batch lengths.
- Owner-local geometry restoration rebuilds executable archive dependencies
  before mathematical replay; periodic replica validation preserves declared
  vertex ownership rather than silently migrating it.
- Authored straight-line revolution walls and caps now have exact-source point,
  Jacobian, and Hessian interval programs, including affine placements and
  rational or radical profile coefficients. Retained axis coefficients preserve
  the existing carrier representation.
- Native closest-point projection covers regular orthogonal-cylinder intersection
  branches with exact stationary-root, sheet, and endpoint evidence. Trimmed
  straight cylinders retain certified distance bounds even when no nearest
  point or frame is proved.
- Boundary classification retains proved lower-dimensional entities without
  allowing unresolved higher-dimensional candidates to override them; unresolved
  candidates at the same or lower dimension still prevent a decision.
- Spline projection compares heterogeneous boundary and stationary-root metadata
  deterministically without rewriting the stored identity payloads.
- Exact univariate isolation uses a modular no-rational-root certificate to avoid
  unnecessary denominator-separation refinement; rational roots still require
  exact reconstruction and substitution.
- Native B-Rep classification shares source-bound trim enclosures within bounded
  query batches and excludes distant certified intersection-curve boxes without
  discarding unresolved nearby source geometry. Solid-location containment
  proofs are reused only within their current query batch.
- High-order CAD curving reports unavailable association or projection residuals
  as explicit rejected evidence instead of failing while constructing rollback.
- CAD surface fidelity compares exact oriented triangle-chain boundaries,
  including collinear subdivisions, before falling back to pairwise clipping;
  independent overlap and material-orientation checks remain in force.
- Curved-trim fidelity screens lens-to-chart candidates with outward-rounded
  boxes before the unchanged exact closed-contact test.
- CAD pole-fan chart incidence and curve lenses use exact B-Rep collapsed-side
  authority when one physical pole has multiple valid UV representatives.
- Independently derived exact plane trims validate their own chart junctions
  without requiring uncertain authored UV junctions to be exact.
- Native torus source covers and fidelity now bind exact direct and
  affine-placed coefficients in outward point and derivative interval programs,
  including nonbinary rational radii, rather than relying on rounded shadows.
- Tetrahedral metric relocation retains finer exact dyadic source carriers when
  coarse quantization misses a descending move, and reuses unchanged local
  geometry and exact source-location preparation across relocation batches.
- Array-tree fingerprints stream keyed leaves without retaining a flattened leaf
  bank. Iterative traversal keeps ancestry storage linear in tree depth and
  preserves canonical fingerprint bytes for deeply nested trees.
- Exact tensor archive encoding streams canonical decimal text into one UTF-8
  payload and row-offset array instead of retaining duplicate per-leaf string
  and byte banks. Canonical bytes, empty-container evidence, and type checks
  remain unchanged.
- Material surface deformation explicitly validates triangular chart arity when
  consuming generalized triangle/quadrilateral source records, preserving its
  triangle-only exact partition contract instead of discarding extra corners.
- Reduced sketch roots now pass full-system native stationarity as well as the
  original residual test; conflicting weighted constraints retain the native
  unreduced least-squares behavior.
- Sketch continuation binds the full retained source and independently replays
  its one-step archived solve checkpoint before accepting restored output.
- Directed major sketch arcs retain their exact conic source and endpoint roots
  rather than being refused by the half-turn `ProfileArc` restriction.
- Exact radical normalization recognizes word-sized prime residues with a
  deterministic 64-bit primality test without changing algebraic identities.
- Sketch root evidence resolves numerical rank through the shared linalg policy
  rather than a locally duplicated threshold.
- Sketch array-input annotations now match the existing host and device array
  conversion boundaries; the resulting compiler and sketch identities follow
  the current representation rather than prior hashes.
- Nonaffine retained-root embedding proofs now pass the routed local coefficient
  bank to the canonical cell-expression owner, preserving valid root ancestry
  instead of dropping it after an argument mismatch.
- Native rational tensor-surface quadrilaterals retain exact source controls,
  elevated extraction, affine knot-span restrictions, and source chart identities.
  Whole-cell rational injectivity and common-root contact are proved with exact
  denominator and projection controls. Hard size bounds use physical mapped-edge
  enclosures and hard surface angles use mapped corner tangents. Mapped audit
  measures retain their certified errors and exactness status.
- Scoped native surface fidelity validates the full target witness before
  filtering selected source occurrences, and uses exact rational spline corner
  bounds rather than widened numerical point boxes. Surface feature tolerances
  are applied per selected patch, with hard and soft obligations distinguished.
- Implicit mesh coarsening reuses exactly matched chart-row evidence from
  mathematically replayed ancestors, with operation-local proof handoffs and
  unchanged transition, coverage, and embedding checks.
- Staged native archive reads reject malformed column payloads and inconsistent
  local record identities even in unselected fields, before returning prerequisite
  data or replaying scientific proofs.
- Owner-local periodic FE topology transactions now rederive transfer stencils,
  lineage, and exact measures from paired current geometry before field/history
  transfer, refusing consistently rehashed false claims without changing accepted
  state. Distributed partition provenance uses canonical unversioned selectors.
- Host and compiled-device optimal-point metric collapse search between seed
  parameters for supported constant current vertex-ball tensors, with exact
  source geometry and metric bounds. Unsupported and nonconstant seed misses
  remain unresolved.
- Surface metric adaptation binds local UV edits to the authored exact chart
  bank and checks their canonical carriers before explicit source-face projection
  and chart-copy synchronization for publication.
- Surface metric publication remeasures the final projected and synchronized
  chart tensors on unprotected edges and continues the original local engine
  when an unmet publication differs from its local state.
- Surface relocation requests with edits disabled report an unmet unit-mesh
  criterion as stalled rather than complete.
- Compiled metric adaptation pauses on nonfinite or nonpositive measured
  lengths or nonfinite collapse scores, rolling back numerical-failure epochs
  and periodic orbit transactions without mutating the caller's state.
- Finite-element and finite-volume field queries now bind compiled geometry
  through the same content identity; default finite-volume simplex location uses
  the supported block's cell count.
- Installed native dependency-isolation qualification now derives its mandatory
  scenario names from the canonical registry, rejects missing, extra, failed,
  missing-dependency, and skipped results, and excludes warm bytecode while
  confirming qualification modules and Phydrax load from their isolated sources.
- `LayerNormRadialMLP` evaluates batched edge features under
  `NumericsConfig(rank_promotion="raise")`. Its biases and layer-normalization
  scales and shifts are broadcast over the feature lead axes explicitly; under
  that setting it previously refused every input with lead axes.
- UMA domain owner partials (`case_sums`) keep the dtype of the summed values:
  owned atom and species counts stay int32 with 64-bit JAX enabled, as the
  slab path's `case_atom_counts` does, instead of widening to int64.
- `convert_uma_checkpoint` no longer fails while forming its conversion
  identity: `UMASourceProvenance.to_record` serializes the read-only admitted
  declaration mapping as a plain object, so provenance records round-trip.
- `AIMNet2SourceProvenance.from_record` restores provenance whose `model_yaml`
  is the exact source text, including its trailing newline. It held the YAML to
  the stripped form of identifiers and refused records whose YAML ends in
  whitespace, as YAML documents do; it now applies the source admission rule
  (text that is not blank).
- `read_safetensors_tensors` refuses a tensor extent above
  `max_tensor_elements` as exceeding the tensor limits, as it refuses an
  element or byte count above them, rather than as malformed extents.
- Cell-geometry validity again caches its Bernstein interpolation plans per
  parameter domain and degree in the bounded host-table cache instead of
  re-solving the conversion operator on every certification.
- `posterior_problem_from_solver_objective` now refuses every derivative of a
  likelihood whose component declares no admitted derivative route, at trace
  time and in reverse mode as well as forward mode; reverse-mode gradients
  previously returned silent zeros.
- Exponential- and power-cone projections support reverse-mode
  differentiation: the symmetric bordered-KKT tangent solve is owned by a
  symmetric custom linear solve, so pullbacks (including
  `conic_primal_vjp`) reuse the native dense solve instead of transposing it.
- `PreparedFactorization.inverse_columns` accepts integer indices of any
  dtype under strict dtype promotion; validated indices are converted to the
  row-index dtype instead of being compared across integer widths.
- Exact Gaussian-process covariance assembly and its conditioned score
  derivative run under strict dtype promotion: the observation diagonal is
  placed by a select on row indices in the column-index dtype instead of
  comparing `int64` rows with `int32` columns and multiplying by a boolean
  mask.
- `guard_derivative_validity(..., failure="error")`, and every linear solve
  under `FailurePolicy("error")`, refuse invalid derivatives in reverse mode as
  well as forward mode. The check on the tangent was dropped when reverse
  mode transposed it, so gradients and pullbacks through an invalid result
  silently returned zeros; the transpose now applies the same check to the
  cotangent. Primal values and valid derivatives are unchanged.
- Derivatives through `guard_derivative_validity` run under strict dtype
  promotion again, so dense, PCG and MINRES solve derivatives of `float64`
  and `complex128` systems no longer raise `TypePromotionError`. The
  every-order guard added the shared dependency scalar (a `float32` zero when
  there are no dependencies) to the value's `float64` sum implicitly; the sum
  now converts the dependency to the value's real dtype explicitly. Values and
  derivatives under standard promotion are unchanged.
- UMA slab reductions (`case_reduce`) keep the dtype of the summed values:
  per-case `species_counts` stay int32 with 64-bit JAX enabled, matching the
  owner partials and `case_atom_counts`, instead of widening to int64.
- Implicit Newmark FE dynamics (`solve_finite_element_dynamics_step`) enforce
  the form's declared auxiliary veto by default: a step whose form auxiliary
  evaluation is not valid (successful and admissible, e.g. a CPFEM
  inadmissible-slip flag) is refused and rolled back, inside the Newton
  validity and in the step's acceptance, ANDed with any caller
  `admissibility_evaluator`. Previously only contact and static solves read
  the form auxiliary. `FiniteElementAdmissibilityEvidence` reports the veto as
  `form_valid`. Plan IDs change only for forms that declare an auxiliary
  evaluator; plans over forms without one keep their identity.

### Added
- Sketches retain directed circular-arc incidence, support exact arc profile
  lowering when represented endpoint radii agree, and provide explicitly
  witnessed dimension-edit continuation with rollback.
- Sketch root preparation propagates exact rational construction branches and
  reduces supported grounded distance-rigid clusters to their remaining angle.
  Accepted continuation exposes fixed-branch dimension JVP and VJP actions.
- Explicit certified B-Rep source repair produces a separately identified
  revision, bounded displacement, and source-to-target correspondence without
  changing lossless import or exact sewing semantics.
- Whole-solid CAD layer sweeps now retain an exterior cap with no core region
  when authored slabs exactly cover the controlled solid. Periodic layer/core
  source preparation carries the accepted orbit identity and bound source charts.
- Serial moving overset P1 Poisson updates use the exact physical partition
  bound to the accepted mesh, geometry, authored wall sources, and priority.
  Motion and cold registration replay rebuild that authority before the coupled
  solve and atomic composition rebind. Unproved cut ambiguity, orphans, stale
  partitions, incomplete overlap, and rejected boundaries fail closed.
- Add solver-aware mesh-adaptation objectives for physical error or QoI targets.
  Only candidates meeting the declared tolerance, route/state evidence, and
  canonical linear-solve check are eligible; measured route and reanalysis
  phases rank feasible actions. Independent target-bound physical reanalysis gates
  publication, and fixed-epoch derivatives invalidate at geometry, topology,
  acceptance, or branch events. No wall-time, memory, or DOF ceilings are imposed.
- Learned proposals now use `MeshProposalFeatures` with named columns, owner,
  source-result, and scope identity. Proposal evaluation IDs bind model arrays and
  feature values; same-shaped stale rows cannot cross result revisions. Learned
  coordinate proposals use the existing relocation and certification route.
- Distributed owner-local mesh views now retain scientific source/map payloads and
  data-only sharded owner banks; manifests carry canonical source/directory
  identities rather than lifecycle entries or witness graphs. Compact view,
  manifest, assembly, and field-support fingerprints intentionally use new
  identities, so cold restoration recomputes PyTree/container IDs.
- Local process supervision shares nonblocking group termination with the
  external runtime, preserving rank status and stderr when Darwin reports an
  exited leader's group as inaccessible. Live permission failures remain errors,
  and all rank groups are signaled before cleanup performs blocking waits.
- Native unequal-radius perpendicular-cylinder Booleans certify closed
  non-rational intersection branches through exact affine line-revolution
  interval views. Source charts and isolated roots remain Krawczyk-certified in
  their authored coordinates; immutable call-local pair preparations are reused
  across branch signs and node proofs. Bounded-root assembly placement continues
  to transform the stored numeric source realization separately from its root
  enclosure.
- Compiled finite-element accepted state now supports pure owner-local repartition
  through canonical DOF identity plans and keyed migration evidence. Identity
  plans retain the exact local cell/vertex owner rows they certify. Explicit
  zero-resident FE carriers bind their typed cell family and partition identity
  to the current global topology and geometry authority. Field, history,
  integrator, and replicated material state retain their typed roles; Periodic
  quotient plans rederive against actual source and target coordinate specs.
  Unsupported owner-local material banks are refused. One collective
  `CompositionRebind` publishes the target accepted state and restart payloads.
- Native tetrahedral improvement jointly targets radius-edge and minimum dihedral
  quality while keeping determinant validity and source facets/regions as hard
  constraints; final run status and per-criterion residuals, not the local search
  score, determine acceptance. Restricted analytic volumes now use fixed-boundary
  native improvement and rebind/replay source fidelity and projection-degree
  witnesses after topology edits.
- Balanced PLC cuts directly dualize simple clipped polyhedra; nonsimple stars
  or a negative sampled Jacobian in the direct dual select the exact shared
  tetrahedral template as a topology repair, never as positive admission.
  Source-aware root-support relocation targets per-cell schedule deficits and
  root-chart Jacobian Bernstein controls; the unchanged schedule, exact source
  charts, regions, coverage, and partition-of-unity weights remain independently
  checked. Pyramid nested charts retain original rational identity, normalize
  removable apex factors for unique C0 evaluation, and prove containment on the
  true pyramid domain.
- Owner-local finite-volume remap binds current accepted global compositions and
  rank-local geometry-transition endpoints, distinguishes average/content units
  and raw transpose/volume adjoint, refreshes target ghosts, and replays overlap
  evidence cold. Curved tetrahedral paths retain shared-root integration errors
  and exact coverage defects; source coverage is exchanged with owner-routed
  integration-error bounds. Exact typed root maps route to resident source or
  ancestor owners and return overlap contributions without requiring the target
  owner to hold root geometry. Common-root coverage honors the existing modes
  and always refuses exact overcoverage.
  Periodic clipping rebuilds convex shells from exact source/domain halfspaces
  and retains native and binary64 realization errors in coverage evidence.
- Add public owner-local distributed graph refinement over owned CSR rows and
  stable neighbor IDs, with sparse owner label exchange, deterministic conflict
  ordering, exact target/load feasibility, cut, and migration identities. The
  serial native partition remains the independent reference and retains its
  exact integer-weight representability limits.
- FormBasis now owns exact rational generator, functional-moment, and dual
  coefficient banks for simplex families and exact tensor-product dual banks.
  Binary64 execution tables are explicit projections with retained conversion
  errors; exact transfer and orientation actions reuse the canonical basis data.
- `ParameterSchema` now owns the canonical full-spec `schema_id` consumed by
  compiled-geometry query and analytic-profile identities. Their schema
  fingerprints regenerate from the shared schema payload; stale stored IDs are
  refused rather than preserved through a profile-specific helper.
- Native periodic owner-local generation accepts owned site shards and exact
  geometric ghosts, verifies ghost rows against the sharded owner directory,
  and canonicalizes site-weight/owner identity by semantic site ID. Owner-local
  uniform sizing binds the common fundamental-domain scope.
- Owner-local periodic Delaunay metric epochs refine and coarsen derived midpoint
  quotient orbits by exact keys, retain source interpolation stencils, cell
  lineage, and exact measure evidence. An explicit `GraphPartitionPlan` now
  partitions owned CSR rows before adaptation and migrates exact cell/vertex
  records by owner-pair exchange; target quotient face/volume/geometry authority
  is rebuilt and the migration evidence cold-replays. Cell-indexed state rows can
  use that evidence to produce an exact-content `CompositionTransport`.
  Ineligible fixed-site operations return a no-transition refusal so the source
  view remains authoritative.

- Accepted owner-local FV repartition is an explicit topology transaction.
  Native graph migration routes conservative content, effective volumes,
  physical activity, and explicitly keyed cell-state rows by stable IDs; the
  target runtime is freshly prepared and P0 ghosts are refreshed before exact
  state roots and global controls bind through `CompositionRebind`. Collective
  admission and rollback preserve empty owners and current partition authority
  across cold restart. The topology journal names sliding refresh and overset
  donor rebuild transitions explicitly.
- Portable model archives retain compact owner-local source/target views with
  their actual scientific source/map banks and data-only sharded directories,
  alongside callable-free solver/group inputs and full journal/control state.
  Fresh owner groups rederive current directory and geometry proofs; carriers
  and manifests do not retain CompositionEntry/receipt/witness graphs.

- Owner-local geometry views reconstruct one shared-vertex local mesh and its
  exact coordinate specification, with separate local mesh/topology/geometry
  identities and an explicit request `specification_id`, including for
  nonadaptive periodic power. Empty shards retain explicit absent geometry;
  authored source scope identity remains distinct from current target geometry.
- Owner-local periodic source identities keep authored source/revision/site IDs,
  lattice, axes, and weight schema separate from exact current site/weight
  content. Quotient topology roots exclude coordinates and measures; current
  geometry/part roots bind exact content, source-root/winding correspondence,
  quotient-face coverage, and raw binary64 bits (including signed zero). Fresh
  restore recomputes current content and face/CSR proofs from local shards.
- Periodic replay and repartition derive source, part, and candidate identities
  from the collectively revalidated exact site-content root. Lifecycle entry
  records are rebuilt from typed source data and remain transient at publication.
  Periodic graph partitioning uses positive int64 work units per owned cell;
  exact physical cell measures remain separate geometric evidence.
- Sharded owner-directory data retains only hash-sharded source/cell/vertex
  owner banks, shard records, and scientific source/group identities. Currentness
  is rebuilt collectively from local rows and owner exchanges; witness objects
  remain transient at lifecycle boundaries, not in carriers or manifests.
- Periodic power contexts, owner-local candidates, and cell-view IDs encode
  exact rational/algebraic coordinate and carrier banks through the canonical
  scalar payload. Stored identities regenerate; exact values are never rounded
  or stringified for identity.
- Native model archives rebuild supported Surface/Volume specifications through
  typed owner constructors, including exact background metric meshes and tensor
  banks. Owner-local periodic adaptive cold restore archives its current
  specification/plan, streams validated shard records to a changed group ID, and
  replays graph-migration evidence. Changed source/coverage premises are refused.
  TorusPatch and CircleCurve exact source coefficients remain bound through
  placed-carrier identities.
  Accepted FE restart archives bind owned coefficient rows to semantic DOF keys
  and retain explicitly laid-out history, material, and typed RNG state; cold
  restore validates the stored implementation rather than inferring by shape.
- Owner-local periodic assembly synchronizes strict block/view, part, and
  manifest construction failures before any process returns a local result.
- Derived simplicial field support prepares complete exterior projection worksets
  without independent face-entry or retained-byte allowances; shape, rank,
  coordinate-map, and point-location failure checks remain enforced.
- Surface audits and high-order surface realization no longer impose entity,
  degree, node-count, or evaluation-count quotas. Geometric agreement, positive
  order, finite metric thresholds, orientation, and chart-index checks remain.
  Policy/report structure and identities omit the removed capacity fields.
- Boundary-layer collision resolution no longer has a retry allowance. Thickness
  reduction tests the physical minimum, and cap pyramids continue reducing
  positive heights until certified or no representable progress remains.
  Wall coordinates, requested layer schedules, and collision checks are retained.
- Coordinate geometry captures immutable exact coefficient banks and proves the
  binary64 element-coefficient execution map independently from its mathematical
  source. Coordinate-bank rounding retains physical units; dimensionless element
  basis-coefficient rounding is reported separately. Exact polygon floor comparisons
  use proved interval filters before radical construction without changing margins.
- Mesh certificates use the canonical coordinate-map identity, including exact
  coefficients and source/restriction ancestry, for construction and cold
  revalidation. Certificate identities are regenerated rather than preserving
  the separate layout-and-array digest. Parametric layer evidence revalidates
  its authoritative chart frame and any frame declared by its source query.
- Nonlinear coordinate validity first compares outward Bernstein Jacobian bounds
  against the exact relative Hadamard margin. Inconclusive bounds retain the
  full polynomial proof; the sufficient filter does not relax the threshold.
  Source/execution comparison retains numerator and denominator-domain evidence,
  so canceled source poles cannot inherit an execution proof. Pyramid certificates
  also require unique exact apex continuations for all normalized Jacobian entries.
- Swept and layer-column coordinate bases lift profile variables into the full
  station domain. Boundary chart proofs retain parent-volume reference coordinates
  separately from two-dimensional face-local charts; PWL and mapped curve
  expressions retain consistent one-dimensional monomial exponents.
- BRep meshing domains retain exact native-period loop gauges, pole incidences,
  occurrence placements, and authoritative model identity. Source binding is
  verified from the BRep construction rather than floating trigonometric endpoint
  equality; curve chart endpoint order remains distinct from loop traversal.
- Missing continuous source-fidelity witnesses retain unresolved status and
  infinite directed deviation bounds with deterministic certificate identity,
  rather than failing while encoding the failure evidence.
- Exact mapped-cell embedding uses center-Jacobian preconditioning for monotone
  injectivity proofs and cycle-aligned tensor traces for shared quadrilateral
  facets. Curved edges use exact two-residual Bernstein cone separation; curved
  facets use exact rank-revealing implicit relations. Pyramid proofs retain true
  facet strata and admit collapsed-box controls only after exact constant apex
  continuations.
- Global embedding certificate identities encode exact radical projections,
  Bernstein controls, shell measures, and shared-contact normals through the
  canonical coefficient identity, stable across cold reconstruction.
- Nonperiodic 3-D mapped embeddings may use an exact global-degree-one
  injectivity proof when local Jacobians are positive, internal traces and
  orientations match exactly, all cell/edge/vertex links form one oriented
  manifold, and the complete exterior is one embedded polygonal sphere. A
  nonaffine planar facet is admitted only with exact whole-face planarity,
  strict straight-edge parameters, and a certified injective face map. Exact
  exterior triangle contacts, mismatched traces, and folded boundaries remain
  violations or unresolved.
- Nonmanifold link, facet-incidence, or shell-degree premises decline only the
  global-degree alternative; they do not poison a separate complete exact
  pairwise-contact proof. Exact mapped-trace mismatch and exterior self-contact
  remain violations.
- Nonaffine hexahedral and prism targets may prove a forward reference-chain
  embedding from exact target-to-parent chart expressions, strictly positive
  whole-cell chart Jacobians, exact internal traces, and a degree-one planar
  root boundary. Multi-parent targets require complete exact gluing of shared
  face/edge/vertex target identities, root and physical traces, and orientations.
  The current parent global-embedding certificate and exact target-to-parent
  physical-map composition are required; cold replay recomputes all premises.
- Native restricted-power vertices now use correctly rounded exact
  carrier/plane intersections, sharing the canonical exact scalar arithmetic
  with other native kernels instead of retaining sequential clipping error.
- Periodic native power cells now bind quotient vertices to exact source-bound
  carrier/power intersections, publish exact coordinate snapshots, and certify
  periodic convex-polyhedron contact instead of pooling rounded coordinates.
- Periodic image stencils now enumerate the complete radius-derived translation
  set; arbitrary image-count allowances no longer alter PeriodicCell identity.
- Native tetrahedral quality repair supports transactional fixed-boundary
  retriangulation with exact cavity-volume and source-region preservation.
  Parentless replacement cells retain explicit absent ancestry, and relocation
  invalidates stale vertex interpolation witnesses.
- Native surface envelopes use consistent pulling triangulations on clipped
  faces, exact closed-shell and apex-visibility checks, and source-bound handling
  of exact zero-level grid vertices.
- Native PLC recovery witnesses use one raw-row contract (`plc_edges` for
  segments, `input_triangles` for facets) and are translated by exact endpoint,
  entity, and occurrence identity into canonical persistent source banks. Original
  polygon-loop/explicit edges and requested curve features remain active 1D
  constraints; grouped coplanar facet diagonals remain facet-owned. The complete
  canonical edge identity bank supports raw witness mapping without promoting
  every carrier to a constraint. CAD results preserve dimension 1 only for
  authored BRep curves and map single-facet carrier seams to their source face.
  Recovery refuses incomplete mappings without carrier ABI arrays.
- Conforming PLC edge recovery exhausts every admissible local existing-vertex
  cavity choice before attempting an exact source-edge split. Candidate-face
  closure is reserved for fixed edges or conforming edges whose split is
  unavailable. Exact source witnesses, facet-region checks and transactional
  publication remain enforced.
- Hard PLC size refinement splits oversized source-boundary edges with exact
  source witnesses and transactional region/facet ancestry. Protected or
  unrepresentable boundary edges remain unresolved instead of passing compliance.
- Mesh adaptation carries exact Fraction source rows, including non-dyadic
  barycentric maps, alongside direct binary64 execution projections; duplicate
  source IDs are rejected. Periodic metric evidence uses quotient representatives,
  exact P1 restrictions remain authoritative, and conserved DG0 FE averages use
  certified physical overlap with measure and rollback evidence.
- Meshing scope annotations accept the existing array-convertible identifier
  inputs while preserving integer-vector validation and canonical ordering.
- Exact tetrahedral contact certification now uses separating-axis support planes
  to prove empty contact or reduce boundary contact to existing exact point,
  segment, and triangle predicates. Volumetric overlap keeps the full exact
  intersection route; source identities, contact points, and proof fingerprints
  are preserved.
- Corrected the native refinement FFI signature to include the final unmet-count
  output pointer. An isolated Python-to-native regression exercises all returned
  statuses and counts, including under the address sanitizer.
- Dimension-qualified simplex and tensor geometry retain their reference
  identities through family admission, quality evaluation, exact affine
  validity, and boundary auditing. Higher-order embedding keeps full coordinate
  DOF routes separate from vertex-incidence masks.
- Native T-spline surface generation splits UV triangles along exact intersected
  root-cell boundaries, including rational T-junction cuts, without forcing
  global tensor refinement. CAD, source-fidelity witnesses, and refined IGA
  retain one authoritative source.
- Persistent native tetrahedral edits index oriented source-face incidence and
  reuse admitted geometry when retained vertices do not move. Material-side
  conflicts, replacement source geometry, relocation, and atomic rollback remain
  checked. A phase-separated public B-Rep refinement benchmark preserves source,
  ancestry, state, and unmet-criterion evidence while scaling input capacity.
- Optional provider adapters restore Gmsh audit/remesh reporting and the TIOGA
  move signature. VoroCrust preserves provider vertex IDs and refuses unwelded
  cells instead of coordinate alias guessing; relative_merge_tolerance is removed.
- Material-following volume overlap now binds independently deformed endpoint
  Jacobians to one explicit reference declaration. Exact affine/rational clipping
  and certified triangular-partition slab paths remain fast paths; other
  certified injective curved charts use Bernstein image exclusion, parametric
  Krawczyk inclusion, and bounded unresolved-boundary integration. Unresolved
  finite-resolution coverage remains an explicit refusal.
- Native B-Rep tessellation reuses parametric surface generation and retains
  exact chart, root-mesh, and occurrence ancestry. It publishes only when
  continuous physical chord and oriented-normal bounds satisfy policy;
  unsupported or unresolved carriers refuse explicitly without changing source
  identity.
- Meshing requests may omit size controls when authored source discretization
  already supplies the required resolution; unsupported missing-resolution
  combinations are refused by their owning routes rather than requiring dummy
  sizing fields.
- Native point-cloud reconstruction no longer exposes `maximum_grid_nodes`.
  Requested spacing remains authoritative, and solver convergence, numerical
  stagnation, and actual allocation failures retain their own evidence.
- Adaptive implicit P1–P3 source charts now compose full target coordinate maps
  with interval-isolated, frame-bound local root graphs, certified normal and
  Jacobian/injectivity bounds, exact scaffold ancestry, and two-directed source
  fidelity. Global adaptive projection remains unresolved when closest-point
  uniqueness is not proved.
- Native B-spline and T-spline B-Rep projection isolates exact piece-local
  stationary roots, checks trim and piece boundaries, and compares competing
  minima without tessellation; unresolved roots remain explicit.
  Affine face and linear-extrusion queries reuse exact prepared LU factors.
  Krawczyk-certified neighborhoods recover roots at dyadic split boundaries;
  subsequent enclosures retain their uniqueness proof through floating-point
  rounding.
  Exact univariate root intervals no longer enumerate rational coefficient divisors.
- Native STEP, IGES, BRep-text, and DXF codecs preserve their supported
  source carriers and units through payload-validated parsing. Assembly
  definitions remain shared DAGs; optional OCCT projection resolves only
  structurally proven native occurrences and leaves numerical candidates
  explicitly unresolved.
- Native boundary-layer/core high-order curving builds full mixed-cell P2/P3 maps
  from exact parametric source charts, adaptive implicit root charts, or mapped
  reference-root charts. Parametric constraints are direct exact chart evaluations,
  not fabricated point-projection results; mapped lifts retain composed
  target-to-root maps and exact source-map derivatives. Source, frame, schedule,
  column, occurrence, and root ancestry remain bound to continuous fidelity,
  whole-cell Jacobian, and global-embedding evidence. Accepted transitions and
  cold restoration re-evaluate retained source authority; rejected candidates
  preserve the original construction and failure evidence.
- Exact layer source chart lifting uses retained exact Lagrange reference
  points and prepared algebraic-field solves, not their binary64 projections,
  so radical source parameters match the nodal coordinate basis. Explicit
  binary64 root-chart queries retain their exact dyadic semantics.
- Straight high-order geometry evaluates the exact piecewise-linear mesh map at
  canonical Lagrange reference nodes and keys shared DOFs by exact entity
  identity/orientation, not binary weight bits or coordinate welding. Exact
  coordinate banks remain separate from their binary64 execution shadows.
- Gmsh scoped B-Rep imports bind native exporter declarations to provider tags
  through source-directed OCC correspondence. Canonical owner/revision/path
  scopes resolve to those tags; reused definitions and nonidentity scoped
  placements refuse rather than infer identity.
- Native CAD qualification is organized as executable source/consumer scenarios,
  with a B-Rep workflow example and an installed-wheel engine-isolation gate.
- CAD exact rational and radical coefficients share a canonical, JSON-compatible
  identity encoding. Custom surface patches no longer inherit an unsupported
  C1 continuity claim from the abstract carrier.
- Exact affine determinant equality to the requested relative floor is invalid,
  not unresolved: acceptance requires a strictly positive margin.
- Native mesh artifact export is independent of external-reader entity limits;
  those limits remain enforced when importing untrusted artifacts.
- Accepted finite-element fields retain explicit field layouts through
  topology and restart transitions. Form layouts declare lifted versus
  periodic-quotient coefficients; exact topology maps and quotient descent
  proofs govern transfer instead of array-shape inference.
- Motion advances retain the exact accepted source mesh/result identity and
  coordinate-transition endpoints across accepted and rejected attempts; unsupported
  high-order maps are refused rather than flattened by a vertex-only proposal.
- Source-boundary chart transitions preserve exact rational reference and parameter
  banks through nested coarsening; polyhedral identity transitions retain actual
  face-triangle IDs and refuse unsupported ancestry rather than rounding or guessing.
- Eulerian volume-overlap maps and Lagrangian material-volume maps are now
  distinct owners. Material motion requires an explicitly authored accepted
  configuration/frame reference, exact cell-to-reference charts, independent
  positive source/target Jacobians, and current endpoint coverage; extensive
  content, physical density, and material scalar actions use distinct measures.
  Accepted `prior_transition` renewal continues only a validated material
  reference chain and does not normalize coverage gaps.
- Fixed-topology motion and high-order curving accept an explicit endpoint-bound
  `prior_transition` and retain a fresh one-edge Lagrangian material transition
  when that reference is present. Remesh keeps motion and topology-edit maps as
  distinct stages rather than conflating their source/target endpoints.
- Native PLC recovery classifies ghost-only facet incidence before accessing
  Euclidean coordinates, avoiding invalid infinity-vertex pointer arithmetic
  during planar boundary recovery.
- Scientific mesh acceptance retains independently renewable embedding,
  source-domain coverage, and continuous source-fidelity evidence. Source scopes
  distinguish reused CAD occurrences; exact cell-map restrictions can retain
  interior descendants without fabricating parent-vertex identities.
- Interval evaluation supports current public JAX graph types, custom-JVP
  primal graphs, structural stack/split/padding operations, and per-lane
  conditional bounds without replacing unresolved predicates with point values.
- Fixed-lattice implicit geometry no longer refuses routes based on caller
  lattice, crossing, topology, or intersection-pair quotas. Curve and surface
  self-intersection checks derive complete candidate sets from BVH overlap.

- Layer/core certification retains the original surface-chart bank, uses exact
  wall-to-volume-facet ancestry for global and hard scoped fidelity witnesses,
  and requires an explicit physical deviation tolerance rather than mesh size.
- Dual triangle-to-quad extraction retains exact source-edge interval fractions;
  native planar hard and soft curve/corner scopes are rebound to actual quad
  target edges/vertices, continuously measured without zero-error placeholders,
  while authored junction vertices remain bound through their stable source IDs.
- Exact mapped-reference ancestry proves whole degree-one tetrahedron, prism,
  and hexahedron target-chart inclusion in unique affine reference roots. It
  retains rationally represented degree-one chart controls, source root
  IDs/occurrences/regions, and composes original curved physical maps without
  inversion; crossing, outside, and ambiguous shared-boundary ownership is
  refused.
- Native reconstructed-surface preparation propagates exact chart parameters
  through refinement and binds output triangles to persistent source-facet keys.
  Reconstructed boundary queries return complete physical-radius covers with
  separate cover-radius and representative-error bounds for fidelity validation.
- AnalyticImplicitProfile is a strict non-trainable module. Its uncapped
  boundary_cover(maximum_radius) derives complete physical-radius samples; its
  domain identity binds source/state/schema/kernel/coordinate/region lineage,
  independent of cover policy. Analytic volume profiles enter native
  restricted-Delaunay tetrahedralization with revalidated coverage/fidelity
  witnesses. Native adaptive implicit-volume fills retain source-owned bounded
  region identity, material/patch controls, and chart witnesses tied to the
  original leaf/root-edge scaffold; the derived PLC remains only a carrier and
  never replaces source-domain authority. Label-field extraction supports
  identity-preserving multi-material tetrahedral fills alongside multi-region
  surfaces; surface-envelope tetrahedralization requires a reconstructed source.
- Native surface-envelope tetrahedralization wraps an explicit reconstructed
  MeshRegion, retains a distinct PWL envelope region, and fills that derived
  boundary through the native constrained-PLC volume schedule. Original-source
  unsigned-distance bounds remain independent, with exact cell/facet incidence;
  the route never infers the original solid interior.
- Native curve, planar, and trimmed-surface routes retain canonical source-scope
  and occurrence-bound chart/point witnesses for hard protected features, using
  continuous source intervals and authored point enclosures rather than sampled
  geometry or row-position identities.
- Parametric surface refinement no longer treats target size as source fidelity;
  default spacing follows requested patch sizes more closely, while explicit
  schedules and physical fidelity requests remain independent.
- Native B-Rep volume witnesses map generated exterior and interface facets,
  constrained edges, and retained source corners to canonical chart/occurrence
  ancestry and material-side cells; unsupported or ambiguous lineage refuses
  rather than inferring correspondence by proximity.
- Native B-Rep assembly identity uses a shared definition/use DAG with exact
  affine placements; occurrence expansion is lazy. Exact Boolean, partition,
  sewing, and supported offset/blend/defeature operations work from source
  carriers in memory, preserve source lineage, and publish true empty results
  instead of mesh surrogates. Fixed-topology maps keep exact source roots apart
  from current numeric curves, p-curves, trims, bounds, and triangle parameters.

- Native bisection, planar metric transitions, and fixed-topology motion renew
  retained source acceptance from exact lineage/reference maps; unsupported
  ancestry fails instead of dropping source claims. High-order curving now also
  requires certified global embedding and renews any supplied source report.
- Periodic bisection can bind a selected edge orbit and verifies its lifted
  endpoints, source-cell orbit, and winding in the staged target.

- Exact bisection coarsening composes source-boundary chart subpieces through
  child-to-parent reference simplex maps and preserves source chart, entity, and
  occurrence identities on the target facet.

- `partition_planar` now arranges arbitrary simple rational polygon loops from
  planar mesh regions or selected coplanar `PlanePatch` faces with straight
  source edges. Exact line intersections, holes, precedence, voids, curved-trim
  publication, and occurrence-bound split/deletion lineage stay in memory.

- Curved tetrahedral volume-material and label-free Eulerian overlap transfers
  use exact common-root intersections of retained affine reference charts with
  physical-Jacobian integration. Material maps revalidate source and target
  domain-coverage certificates; extensive/intensive actions retain physical
  denominators, sparse transposes, field JVPs, and visible coverage defects.
  unresolved rational integral bounds report binary64 reference resolution and
  residual error instead of using a subdivision-depth cap.
- Material cell association rows now propagate by exact global-ID lineage and
  require unanimous entity/region/occurrence contributors plus certified target
  region agreement; created or conflicting cells remain explicit refusals.
- Exact native B-Rep partitioning now dispatches rectilinear source cells and the
  exhaustive curved face-cell arrangement in memory, retaining source ancestry,
  deleted-source evidence and region precedence. `brep_offset` admits source-proven
  planar solids and regular exact single-chart spheres, ring tori, and aligned
  elliptic revolutions.
- Exact right-circular extrusions retain `CylinderPatch` walls and source-bound
  rational conic endpoint/p-curve definitions when their endpoint roots and
  complete curve-to-face lifts are proved; rounded angle arrays remain numeric
  realizations, never source authority.

- Native surface meshing now defaults to `NativeSurfaceSchedule(spacing_fraction=0.9)`;
  explicit schedules remain unchanged, and the fractional schedule scales resolved
  physical size controls without substituting for source-fidelity tolerances.

- Polygon point location now validates and ear-clips arbitrary simple loops with
  exact binary-rational predicates. Full-dimensional mapped polynomial and
  rational volumes retain per-cell exact-moment or certified-series error bounds;
  source realizations and unchanged-cell validity predecessors bind endpoint
  evidence to their full coordinate laws.
- Native restricted-power polyhedra now admit mapped PLCs only with a matching
  mapped-root boundary witness and validate source-bound protected-feature
  descendants. Added stretched mapped and periodic polyhedral FV measure cases.

### Breaking
- **Breaking:** `BoundaryAtlasPartition` removes the
  `maximum_quadrature_points` constructor/state field. `quadrature_order`
  selects the complete scientific rule, evaluated in bounded JAX chunks with
  lexicographic chunk accumulation and deterministic first-maximum seed ties.
  Chunk-local reduction changes floating-point grouping from one global sum;
  all chart points remain included.
- `BRepPartitionPolicy` now binds only region precedence; destination/overwrite and
  parallel flags are removed. `partition_brep` and `partition_planar` return
  in-memory native results and accept optional tessellation only. The 3D route
  admits exact rectilinear cells and curved face-cell arrangements; the planar
  route admits `PlanarMeshRegion` loops, including rectangular holes. Unsupported
  exact source families terminate unresolved, and export remains separate.
- `BRepEntityId` now requires explicit `source_id` and `source_revision`; canonical
  B-Rep keys use `brep_entity_id(source_id, source_revision, dimension, index, *,
  occurrence_path=())` and no longer accept revision-only identities.
- `BRepProjectionResult.occurrence_paths` is row-aligned; `()` explicitly denotes
  definition-only geometry. The path-table/occurrence-index encoding is removed.
- Internal exact-line source carriers and `BRepGeometry.vertex_exact_points` retain
  rational source endpoints independently from their float JAX realization and
  bind them into B-Rep source geometry identity.
- Replace `MiniBatchKMeans` with EMA mini-batch k-means (Bessa et al., 2026):
  per-cluster moving masses and sums, scaling-law `batch_size` and
  `initial_step` (`batch_law`), cosine step decay, `revival="split"` of
  clusters with low moving removal cost (`revival_threshold`), and exact
  closing means from the final pass. `epochs`, `tolerance` (0.1),
  `accumulation` and `workspace_bytes` replace `batch_size=32`,
  `max_iterations`, `empty_policy` and with-replacement batch draws. A typed
  `jax.random.key` is required, the method id is `ema-mini-batch-k-means`, and
  a fit whose closing gain exceeds `tolerance` reports `ML_NONCONVERGED`.
- `ClusterDiagnostics` gains a `minibatch` evidence leaf, `None` for every
  recipe except `MiniBatchKMeans`; recreate diagnostic templates and archives.
- `KMeans` gains static `accumulation` and `workspace_bytes` (64 MiB) fields,
  changing recipe identity. Hard k-means, spectral clustering and spectral
  bi/co-clustering assign with the blocked exact nearest-center search and sum
  clusters on `phydrax.sparse`; with the default `"fast"` accumulation, reruns
  on parallel backends are bitwise identical only under `"deterministic"` or
  `"compensated"`.
- `"random"` cluster initialization draws distinct rows without replacement,
  randomized initializations derive addressed per-case keys and refuse legacy
  `jax.random.PRNGKey` keys; seeds drawn from a given key change.
- Preserve scalar array rank in callable identities: a scalar and a one-element
  vector no longer share an identity. Typed PRNG keys bind their logical shape,
  implementation and word data. Recreate affected prepared artifacts and
  checkpoint templates; previous scalar-array identities are not retained.
- Bind domain and stage checkpoints to topology-independent scientific and
  Hamiltonian revision identities, not caller labels or model weights alone.
  Records missing the scientific identities refuse; recreate their templates.
- Make `evaluate` the sole bias-form and history-plan evaluation API, returning
  `BiasFormEvaluation` or `AtomisticBiasHistoryEvaluation` with geometric
  validity. Hamiltonian term energy entry points remain unchanged.
- Build distribution-distillation generators from authenticated equilibrium
  samples and bounded in-scan configuration capture. `AtomisticGeneratorState`,
  `AtomisticGeneratorMixture` and `atomistic_generator_source` replace
  caller-declared generator densities and record-to-sample correspondence.
  Labeling and Boltzmann-source construction require a bounded structure-store
  writer rather than retaining a complete labeled dataset in memory.
- Bind generation revisions to condition-source values, transforms and species
  predictors. Opaque callbacks require declared semantic and numeric identities;
  hidden numerical captures refuse, including integer tables and typed keys.
- Record per-atom enantiomer provenance in crystal stores and bind packing
  recipes to volume-preserving metric relaxation and two-sided volume admission.
  Recreate affected stores, recipes and continuation templates.
- Carry atomistic material, program, runtime and prepared-binding digests as
  lossless dynamic `IdentityWords`. Host IDs remain full digests; compiled
  comparisons propagate binding failures without specializing on each revision.
  Layout fingerprints retain algorithm selectors, exact rational metadata and
  numerical leaf shapes. Recreate prepared runtimes and checkpoint templates
  for this cutover.
- Image graph layouts outward-round their candidate-search radius in the
  coordinate dtype so closed neighbor selectors retain exact-cutoff routes.
  Physical cutoffs are unchanged; reprepare image layouts for the corrected
  search and certificate identities.
- External atomistic evaluations declare either a canonical digest binding or an
  external label, never infer one from the spelling of the other. Native
  providers remain callable under an outer JIT; mismatched external labels refuse
  before invoking their evaluator.
- Replace single-model dynamics restarts with complete learned-term bindings.
  `write_atomistic_restart` derives the executed models; `sources` and `licenses`
  are keyed by term name. `read_atomistic_restart_models` restores artifacts and
  terms with their conditions, default-use evidence, optional absence, keys and
  observable requests. The singular reader and redundant `model=` argument are removed.
- Native AIMNet2 and conservative UMA declare piecewise coordinate and mixed
  parameter-HVP response through the existing Hessian substrate. Explicit
  almost-everywhere policy is required; unresolved internal conditions remain
  evidence, not a blanket smoothness claim. Frozen UMA merges expose coordinate
  response only. Model artifacts cover native PaiNN, NequIP, AIMNet2 and UMA
  families with owning restoration validation.
- Require an explicit `r4r2` buffer for native TS dispersion. No elemental
  dispersion table is bundled; AIMNet2 source conversion retains the source
  artifact's buffer, and direct native stages supply their complete
  `TSDispersionPotential` through `stage_values`.
- Split Wiener and composite stochastic realization identity into static law and
  dynamic key/path data. Host realization and coupling digests remain unchanged;
  traced code cannot request host digests. Recreate serialized PyTree templates.
  Reverse diffusion now prepares key-independent solver structure once, then
  accepts dynamic realizations and score contexts.
- Atomistic sampler initialization receives its lane-admission mask. Periodic
  reverse-SDE and probability-flow samplers use one stable compiled admission
  path with bounded chunks, explicit conditions and no vacant-lane score work.
  Generation checkpoints bind declared support profiles and retain complete
  pending-publication state; those profiles do not claim scientific release.
- Replace atomistic `graph_energy` with typed
  `evaluate_graph(AtomisticGraphInputs, request)` and `AtomisticModelOutputs`.
  Bound graphs retain their current coordinates; case/atom conditions carry
  explicit scientific ports, units, default-use and validity evidence.
  Direct energy and force evaluation accept dynamic conditioning, and host
  prediction provenance includes its values. Recreate bound graph and
  prediction PyTree templates rather than reusing their previous field layouts.
- Bind atomistic Hamiltonians to an explicit `AtomisticNeighborhoodBundlePlan`
  or prepared bundle. Physical minimum-image pairs, directed image graphs,
  interaction-site pairs and other declared roles have independent cutoffs,
  capacities, selection and failure evidence. Evaluation consumes one bundle
  state rather than a separate physical neighborhood and graph cache.
  Control scales bind to exact term identities. Force-group ledgers distinguish
  evaluated field producers from terms contributing to the requested scalar.
  Reprepare programs and recreate state/checkpoint templates for the new layout.
- Remove eagerly retained all-site pair arrays and `dense_neighborhood` from
  `PreparedAtomisticCoordinateMap`. Site-pair resources now belong to the
  neighborhood bundle; a complete finite pair source requires an explicit bound.
- Particle-mesh Ewald and LJ-PME own their grid through one term-owned
  `ReciprocalMeshPlan`/`PreparedReciprocalMesh` (grid, spline degree, modulus,
  Nyquist convention, frame, channel chunk, budget). PME term identities bind
  the mesh plan and its prepared identity binds the prepared mesh instead of a
  separate splat; LJ-PME keeps its linear-CIC, continuous-sinc, anchor-relative
  definition and binds its prepared mesh. Canonical reciprocal term IDs change;
  reprepare programs and recreate checkpoints bound to them.
- Separate the distributed checkpoint writer slot from the physical source.
  `publish_process_checkpoint(..., writer_index=None)` names the group-local
  `process-{slot}` artifact and the shard `process_index`, while required
  shard metadata `source_process_index` records the process that held the
  snapshot. Physical layout fingerprints are unchanged; shard records without
  `source_process_index` are refused rather than inferred.
- `RobotAdaptation` now carries the source-neutral `model`, `report`, and
  `evidence` contracts. Native plans, frames, laws, and name maps live on
  `NativeRobotModel`; prepare them through `adaptation.model.prepare()`.
  URDF collision, motor, damping, and stop policies now lower to executable
  native owners rather than a parallel adaptation-only representation.
- Contact searches now return catalogue-bound canonical epochs with dynamic
  geometry binding and explicit coverage/exhaustion evidence. Route keys use
  bounded canonical feature ranks without changing original scientific IDs.
  Replace old compiled batches and recreate contact histories after cutover.
- Contact cone programs now own a response operator and an explicit dimensional
  `ContactCertificatePolicy`; dense and local-block responses are explicit
  constructions. Generic `ContactManifoldState` replaces the rod-only history.
  Fixed-branch derivatives require bounded native rank evidence and exact
  numerical binding; frictionless Coulomb boundaries do not admit unqualified
  friction derivatives.
- Maximal rigid diagnostics now expose method-aware `rank` evidence instead of
  ambiguous scalar rank/condition aliases. The general dense-SVD audit remains
  the default; an inconclusive forest certificate never claims rank deficiency.
- Reprepare reduced-articulation execution artifacts: static execution-address
  tuples now contain Python integers, not NumPy/JAX scalars. Scientific body and
  joint ID payloads are unchanged, but the static PyTree representation changes.
- Articulated path bounds now accumulate ancestry work per body rather than
  materializing vertex-by-edge products. Constant-rotation paths retain exact
  prismatic cancellation through native-FK endpoint hulls. Reprepare geometry
  and compiled artifacts: removal of the static per-vertex ancestry lists
  changes prepared representation, not scientific geometry IDs.
- `PreparedArticulatedContactStep` stores its articulation and collision
  geometry once. With contact routes, `participant`, `articulation` and
  `geometry` all read the scene's participant, so an update made through
  `scene` reaches prediction, mass, route kinematics, trajectories and search
  together. Contact-free steps keep a sole private articulation. The
  constructor and the public read attributes are unchanged. The prepared
  PyTree is not: it drops the separate articulation, geometry and participant
  subtrees and renames the articulation field. Reprepare steps and plants and
  rebuild their compiled, partitioned, tangent and checkpointed array PyTrees,
  and select step leaves through the public attributes (for example
  `eqx.tree_at(lambda step: step.articulation, ...)`). Step, program,
  catalogue, geometry and articulation IDs are unchanged.
- `ControlProblem` retains a complete runtime state for `PlantControlDynamics`.
  Selected sampling-MPC replays retain complete plant histories; explicit model
  realizations require `select_realization(index)` before restoring a state.
  History budgets cover the entire retained realization ensemble.
- `PreparedRobotEnvironment` runs any complete-state `AbstractDiscretePlant`,
  including the native articulated plant and autonomous plants (`action=None`).
  It accepts an optional identity-bound `control_codec` for vector actions.
  Invalid source cases propose from the plant reset fallback. Rewards keep the
  task reward dtype. `RobotEnvironmentTransition` adds
  `reset_successful`/`reset_status`. Environment provenance now binds the codec
  and resolved horizons, so environment IDs and transition PyTrees change.
  Recreate environment states.
- Replace CUDA environment major-only plugin facts with individual
  `CudaPluginInstallation` records in `CudaEnvironmentFacts.plugins`; remove
  `plugin_majors`. Compiler-bound atomistic targets now include `compiler_id`.
  Reprepare affected execution artifacts instead of relabeling old identities.
- Add native Windows CUDA 13 packaging, source-pinned PJRT/kernel preparation,
  DLL ownership/admission, and cuDSS/AmgX/QUDA companion portability. Native
  compilation and Windows GPU qualification remain required release gates.
  Unsupported compiler/provider/topology requests refuse explicitly.
- Add Windows process-tree ownership, host-memory evidence, and NTFS held-handle
  publication. Missing measurements and failed namespace synchronization remain
  failures or unavailable evidence, never plausible zero values or receipts.
- Keep Windows CUDA bootstrap failures sticky across repeated JAX operations;
  authenticate actual hook code rather than following arbitrary wrappers.
  Resolve extension roots by full path, retain inspection causes, and reject
  actual import ambiguities or foreign CUDA families without rejecting unrelated
  extension basenames.
- Expose execution-owned device scopes and detached frontend patch identity
  through the canonical public facades. SQLite service paths retain ancestor
  handles for the connection lifetime. Checkpoint generation publication uses
  hard links without adding a Linux rename-flags requirement.
- Move exact scalar GP execution to native prepared factors and solve evidence.
  `ExactGaussianProcessFactor.factorization` replaces its raw `cholesky` field;
  retained storage includes covariance, factor, and evidence. Likelihood states
  now carry exact execution and optional conditioning policies. These change
  PyTree and fingerprint representations: reprepare existing artifacts.
  Exact model-likelihood gradients use bounded, checkpointed score contractions;
  `prepare_gaussian_process_mean` provides lean, bounded changing-query prediction
  for exact, finite-feature, and FITC factors. Optional native condition-target
  covariance regularization reports diagonal-normalized, tolerance-aware evidence
  and is never silently applied to unsupported inference routes.
- Install an explicitly fingerprinted, source-guarded correction for premature
  narrowing of wide indexing addresses, without tightening the JAX version range.
  Import Phydrax before JAX numerical tracing/backend initialization; unknown or
  conflicting frontend implementations are refused. Compiler-bound artifacts
  and qualification evidence must be reprepared with the patch identity.
  ROCm gather/scatter lowerings also preserve wide bounds. The shared indexing
  source changes Metal companion build identities; rebuild rather than relabel
  existing companion artifacts.
- Make molecular integral representation an explicit `MolecularIntegralPlan`;
  replace parallel Hartree–Fock `factorized_eri`/`direct_jk` constructor paths
  and prevent response, correlation, or forces from silently switching a DF
  reference to exact ERIs.
- Require an explicit `PreparedSlicedContraction` binding for sliced execution.
  Prepared executor, derivative-lowering, spectral transpose, and distributed
  owner representations have new execution identities; reprepare affected
  artifacts rather than relabeling old checkpoints.
- Separate explicit collective staging from invocation. Live leases accept only
  owned `CollectiveProgram` artifacts with admitted transformed schedules,
  not arbitrary callbacks or opaque compiled executables.
- Require the lockstep CUDA companion on Linux aarch64 as well as x86-64.
  CUDA intent without a JAX plugin is now an error on both supported Linux
  architectures. A missing ARM companion wheel no longer yields a JAX-only
  CUDA-extra install.
- Require JAX 0.12 and update the matched JAXlib/CUDA-plugin lock and native
  companion build requirements. Upstream x86-64 wheels require AVX2/FMA.
  Compiler-derived executable identities may change; reprepare affected
  execution artifacts rather than relabeling their identities. Historical
  JAX 0.11.2 GPU/MPI qualification does not qualify the new stack.
- Pin the CUDA 13 extra and native companion build to JAX/JAXlib 0.12.0.
  Ordered site collectives now verify the exact upstream private dispatch
  implementation and record its observed identity; a same-version modified
  implementation refuses before staging or ticket admission.
- Require CPython 3.13 (`>=3.13,<3.14`) for Phydrax, `phydrax-meshcore`, and
  `phydrax-cuda13`; Python 3.12 and the free-threaded build are unsupported.
  Require s2fft 1.5, whose stable-ABI extension loads on 3.13 (the 1.4 wheels
  ship a CPython 3.12-only extension). Create a new environment. Identities
  derived from plain-function code hash interpreter bytecode and generally
  differ from 3.12; checkpoints bound to them are refused with the existing
  identity-mismatch errors and must be reprepared. Array archives and portable
  ML and atomistic model artifacts written under 3.12 restore unchanged.
- Enforce the existing no-copy DLPack contract: unshareable host buffers are
  refused instead of copied. Host inference refuses declared output dtypes that
  the active JAX precision configuration would silently narrow.
- `SpectralTranspose` now takes `(source, target, topology)` and derives its
  redistribution from declared layouts. Remove explicit mesh/split/concatenation
  constructor arguments. The canonical pencil schedule uses one full-mesh
  exchange per direction and reserves packing workspace; its execution identities
  change while numerical and physical/modal layout identities remain unchanged.
  Reprepare execution artifacts; exact PSATD/PIC checkpoints tied to the previous
  pencil schedule are refused rather than relabeled.
- Remove CUDA 12 support, its installation extra, native companion, marker,
  build/distribution paths, and benchmark artifacts. CUDA 13 is the only
  supported CUDA major; use `phydrax[cuda13]` with an R580+ driver or the CPU-only
  install. Build and wheel-qualification CLIs no longer accept `--major`.
  Retain marker 13 as explicit installed intent and foreign-major diagnostics.
  H100 qualification requires inspected sm90 device code.
- Resource-inventory discovery, including `ExecutionRuntime.current()`, is now
  collective across distributed processes so allocator capacities and execution
  identities agree. Every rank must call it in the same collective sequence;
  use `sample_host_memory` and `sample_device_memory` for rank-local observations.
- Multi-process Linux resource discovery now includes collectively observed
  kernel boot identities. This changes multi-process inventory and execution-group
  identities so resource admission can verify host ownership; single-process
  identities and process-local memory observations remain unchanged.
- Reduced PIC transfer identities now include deterministic accumulation and
  stencil-route/particle-slot ordering; old reduced-transfer checkpoint identities
  are not reused.
- Rename provider `spineax-cudss` to `cudss` and lattice provider `pyquda` to
  `quda`, with no compatibility aliases. Rename `SpineaxBackend`,
  `SPINEAX_CAPABILITIES`, and `spineax_availability` to `CudssBackend`,
  `CUDSS_CAPABILITIES`, and `cudss_availability`; rename `pyquda_availability`
  to `quda_availability`.
- Add positive `SparseLDLT.factor_cache_capacity` (default 8) and
  `AmgXPolicy.hierarchy_cache_capacity` (default 2), intentionally changing
  policy and plan identities.

- **Breaking:** `OverlapSearchLimits`, candidate/memory/time options, limit
  statuses/aliases, `OverlapQueryResult`, and result memory/time counters are
  removed. Builder/index IDs use `target_global_ids`/`target_local_ids`; queries
  and results use `source_global_ids`/`source_local_ids` and target ID fields,
  with duplicate ID spellings removed. Host AABB queries exhaust prepared BVHs
  in bounded traversal blocks and return the complete deterministic candidate
  set. Malformed bounds/IDs still report `INVALID_BOUNDS`; tolerance is retained
  and allocation failures are no longer translated into quota statuses.

### Added
- Add exhaustive n-ary triangle-surface arrangements and volumetric Booleans
  using native meshcore predicates, with source-face ancestry. Arrangements
  accept embedded open sheets; Booleans refuse non-solid operands rather than
  repairing them. These operate on supplied meshes, not exact CAD source entities.
- Add `MiniBatchClusterEvidence`, `MiniBatchBatchLaw` and `ClusterRevival` to
  `phydrax.ml.clustering`, plus the `clustering_minibatch_qualification` and
  `clustering_minibatch_performance` benchmark drivers with an independent
  NumPy reference of EMA mini-batch k-means.
- Add `polar_rotation3` with explicit frame and derivative-operator admission
  evidence. Its native Sylvester solve keeps rotation derivatives finite at
  repeated positive singular values without materializing a derivative matrix.
- Preserve complete accepted dynamics continuations across campaign observation
  and label stages, including controllers, force caches, time, counters and RNG
  state. `AtomisticContinuationPolicy.RESTART` explicitly admits an integrator
  or ensemble change; the default continuation policy refuses such changes.
- Add `AtomisticDrawConfigurationCapture(max_bytes=...)` to native multistate
  segments and checkpoints. Captured positions, image counts, species and cells
  bind the exact configurations used for admitted distribution objectives.
- Add segmented sparse dot, multiply, matvec and scaled RMS actions with
  explicit support, numerical regularity and prepared-execution reuse.
- Add native FIRE/FIRE2 and trust-scaled L-BFGS local relaxation with
  independent group/site controls, accepted-state evidence and shared native
  secant history.
- Add distributed atomistic reciprocal work through
  `AtomisticReciprocalDistributionPlan` for PME, Ewald, multipole, LJ-PME,
  FourierD3 and latent Ewald definitions. Bounded patches route to slab owners
  or, with `schedule="pencil"`, to an owner-region pencil grid
  (`SpectralMeshTopology.owner_region`) on the same ownership axis, using one
  canonical full-mesh transpose. `ReciprocalDistributionReport` records owner
  coordinates and devices, physical/modal layout IDs and the exact collective
  order; slab and pencil plans have distinct identities. The replicated mesh
  remains an explicitly named bounded comparison, not a distributed FFT.
- Add domain terms `AtomisticDomainLennardJonesPMETerm` and
  `AtomisticDomainFourierD3Term` on halo and graph-partition strategies with
  either FFT schedule. LJ-PME requires interaction sites proven to be an
  identity image of the particles; virtual sites are refused. Native
  `FourierD3Potential` evaluates modified coordination, signed-factor
  reciprocal dispersion including `k = 0`, and coefficient-dependent self energy
  with no real-space fallback.
- Add execution-group generation through `AtomisticGenerationPlacement`.
  Targets and attempt budgets are global quotas over proposal ordinals,
  extended cumulatively. Only the authority publishes to the sink, and every
  participant commits the same `AtomisticGenerationReceipt` prefix into a
  receipt digest; reconciliation commits an already published prefix without
  republication. Placed checkpoints are one global commit of the replicated
  bank, cursor and digest plus participant lane blocks under group-local writer
  slots; restore requires the same stream profile and placement, and changed
  placement is refused.
- Add stage x domain campaigns (`AtomisticDomainCampaignPlan`) that run native
  domain dynamics on explicit child execution groups with one resident per
  stage, bounded packet transport, backpressure parking and semantic task keys.
  Complete-state checkpoints restore bitwise on the publishing topology;
  `migrate` continues on a changed topology within roundoff. Add data x domain
  training (`AtomisticTrainingDistributionPlan(..., domain=...)`) on a
  `(data, owner)` mesh: numerators and supports reduce before normalization,
  empty support is inert, and parameter cotangents reduce once over each axis.
- Add `ImageTilePolicy`, `TiledImageRouteSearch` and the bundle policy
  `AtomisticTiledImageSearch`: an exact bounded reference that counts routes in
  one tiled pass and recomputes and emits them in a second, with stored routes,
  overflow subsets and evidence equal to the dense reference. Workspace is one
  tile; work remains all-pairs, and graph-partition domains refuse it.
- Add portable crystal packing recipes. `write_crystal_packing_recipe` and
  `read_crystal_packing_recipe` persist one pickle-free archive of every
  constructor input and replay it through the owning constructors, refusing any
  byte difference; replay is exact only in the writing numerical profile.
  Admitted inputs remain host restoration witnesses on their owners, while the
  compiled `AsymmetricUnitLayout` carries only numerical layout leaves. Vacant
  relief lanes carry reference-cell metric coefficients and stay out of
  differentiated contacts.
- Add adaptive biasing force (`AtomisticABFPlan`, `PreparedABF`,
  `AtomisticABFForcePort`, `abf_profile`). Samples carry native
  `ABFLinearSolveEvidence` for the Gram and Fixman solves. Bin edges are
  precomputed in the coordinate dtype; an exact interior edge belongs to the
  right bin, and `maximum` is out of range.
- New distributed reciprocal, domain-term, generation, campaign and training
  process checks run on one host with forced CPU devices. They are functional
  evidence only, not accelerator, multi-host, released-profile or pretrained
  parity qualification.
- Add reusable articulated mass preparation with configuration-bound factors,
  true-dual vector and multiple-RHS actions, failure evidence, and derivatives.
- Fuse admitted articulated inertia, factor-substitution and reverse-force
  sweeps into coarse Mosaic GPU kernels. Share inverse-dynamics motion and
  geometry while preserving independent physical columns, reference
  derivatives, mixed-dtype rounding, and all numerical certificates.
- Fuse scalar-joint pose, velocity, pullback and directional-motion traversals
  while retaining the original quaternion and symbolic-zero derivative
  semantics. Reuse zero-rate geometry in mass preparation and preserve
  independent failure evidence.
- Separate compiled CUDA forward-query result storage from private work, with
  projection pruning and explicit computation/binding/batching ownership.
  Retained caller results remain immutable; forwarded numerical leaves are
  not copied or made static. Rebuild compiled artifacts for the new native
  primitive identities.
- Select Mosaic architecture from the actual compilation target under scoped
  device placement, and make spatial-inertia broadcasting explicit under
  strict JAX rank-promotion policy.
- Add a complete fixed-base articulated plant for scalar-joint trees,
  sphere/capsule contacts with static planes, stateless motors and damping, and
  coupled unilateral stops. It certifies the actual lifted trajectory, physical
  endpoint contact law, momentum and energy ledger, and commits only complete
  requested intervals. Native capsule support retains both endpoint witnesses.
- Add optional host-only compiled-MuJoCo adaptation and same-model smooth
  qualification. Transforming MuJoCo contact or limits into native hard laws
  requires explicit loss accounting; cross-law trajectories are not parity
  claims. Native execution has no external simulator runtime dependency.
- Add opt-in verified forest rank bounds, complete-state control rollout and
  replay, and phase-separated robotics/contact/rank qualification drivers with
  explicit resource refusal and compiler/storage evidence.
- Refuse inherited CPU-LAPACK Metal custom calls during native compilation,
  including unreachable branches, while preserving explicit host callbacks.
  Add exact-width Boolean/integer XOR reductions and low-rank lineage support
  through the existing bounded reduction kernels.
- Implement read-only Metal optimized-program inspection with checked PJRT
  size/fill semantics and cached module text. Preserve the executed module,
  adapt single-device Shardy annotations for reporting, and normalize admitted
  MHLO custom-call names at the interchange boundary without widening admission.
  New companion source/build identities require rebuilt, qualified artifacts.
- Restore reverse-mode QP and MPC sensitivities by keeping the implicit KKT
  tangent action linear in its right-hand side. Matrix rank/finiteness still
  control derivative validity; irregular systems retain poisoned derivatives.
- Keep optional PySCF and MJX typing independent of installed extras and refuse
  authenticated MPI channel admission on hosts without Linux peer credentials.
- Extend explicit construction dtype through measure-aware attention, its
  operator-model family, sample geometry, and latent tensor grids. Preserve
  selected geometry precision through reconstruction without casting caller
  values or changing omitted-dtype construction.
- Stabilize saturated and empty-support attention higher derivatives. Preserve
  fused XLA forward execution while differentiating the bounded native
  reference; cuDNN retains its existing provider derivative route.
- Add a CPU-only scientific TPU lowering preflight with independent numerical
  checks and explicitly transformed derivative programs. Required exports and
  expected callback refusals are reported separately; successful preflight is
  neither complete export coverage nor TPU compilation/hardware qualification.
- Require phase-separated compiled-region resource evidence in installed
  accelerator qualification, including the Poisson PINN training update.
  Bind records to the observed runtime and qualification invocation; preserve
  unavailable allocator counters instead of substituting zeros.
- Add the `rocm10` extra for standard CPython 3.13 and matched
  JAX/JAXlib/AMD plugin 0.12.0, with packaged ROCm 10.1.0 userspace and
  `gfx942`, `gfx950`, and `gfx1250` payloads targeting the MI300/MI350 families
  and published MI400/CDNA 5 architecture. MI400 coverage is provisional, not
  blanket SKU or hardware qualification. Native library and compiler
  setup is automatic; a compatible AMD kernel driver remains a prerequisite.
  Add device-inert environment assessment, explicit runtime observation,
  configuration admission, and per-device installed-wheel qualification.
- Record normalized accelerator identity, ROCm package provenance, and runtime
  overrides in benchmark evidence. Benchmark environment identities change;
  serialized resource inventories and their identities remain unchanged.
  Distributed substrate smoke runs can require exact vendor and device counts.
- Retain the original external-SDK ROCm 10.1.0 four-MI300X evidence:
  20 scientific cases and the advertised example pass on each device;
  17 workflow scenarios cover process layouts, spectral, native-JAX MACE,
  reduced PIC, and native-JAX FMM capacity sweeps, with five physical
  restart/refusal cases. These records preserve their original source and
  installation identities, not bundled-runtime or MI350X qualification.
- Add optional cuTENSOR/cuTensorNet prepared tensor implementations and bounded
  cuTensorNet path planning without changing ordinary `ein.contract` or native
  defaults. Preserve dynamic operands, explicit precision/workspace/cache
  contracts, native-owned derivatives, and host-only checkpoint orchestration.
- Add optional cuEST density-fitted RHF through native Gaussian, SCF, typed
  energy/force, and PES owners, with explicit bound geometry and same-definition
  analytic first nuclear forces. The proprietary C runtime is a separate
  checksum-pinned optional wheel, not a mandatory core CUDA dependency.
- Extend cuDSS with explicit local-memory, single-process MG, and same-host
  MGMN contracts. Add site-bound cuDecomp direct-slab transposes, owned ordered
  collective leases, exact MPI-instance provenance, and authenticated bounded
  MPI process supervision. These are candidate profiles, not automatic
  hardware, multi-host, RDMA, or release qualification.
- Add fail-closed physical CUDA peer/collective campaigns and optional
  installed-wheel provider profiles. Qualification requires actual device
  ownership and complete numerical/precision/lifecycle evidence; skips,
  missing records, incorrect finite results, and timeouts cannot pass.
- Require a complete directed direct-peer capability matrix plus changed-content
  CUDA/JAX copies. Add a vendor-free tiny-buffer destination-consumer/readback
  gate with forced-copy and explicit host controls; host staging cannot qualify
  a failed peer path.
- Add a genuinely local eight-device 2×2×2 cochain PIC workflow and bounded
  scaling cases with every owner populated, face/edge/corner migration,
  conservation, rollback, and restart evidence.
- Enforce one MPI shared-memory domain in the native collective lease. Propagate
  all cuTENSOR/cuTensorNet teardown failures. If cuEST's owning device cannot be
  selected or its stream cannot be drained, abandon its device resources without
  invoking vendor destructors and retain native memory charges not proven freed.
- Restore the tracked, compiler-free cuEST runtime-wheel recipe and retain its
  archive, binary, license, platform, CUDA-major, source-release, and package
  provenance in `phydrax_cuest/build.json`.
- Qualify the current x86-64 stack on eight NVLink-connected A100-SXM4-80GB
  devices: all-pair direct transport and destination-consumer gates, every
  1/2/4/8-device JAX process layout, installed core/optional providers,
  cuDSS MG/MGMN, cuDecomp, compiled/distributed MACE, spectral/LES, PIC
  including genuine 2×2×2 locality, FMM, tensor derivatives/slices, and cuEST
  matched-DF energy/forces pass. Retain aarch64 publication and multi-host/RDMA
  as explicit nonclaims.
- Retire every cuDSS MG descendant memo by its authoritative host partition
  while preserving per-ID, per-device retirement for ordinary cuDSS factors.
  Failed mutation no longer leaves a conflicting live device-group reservation.
  Synchronous MG phases drain all provider-owned work on every reserved device
  before returning buffers or admitting teardown.
  Resident reads validate the supplied structure but no longer rebind a
  factorized descriptor to transient CSR storage.
- Solve the largest nonsingular projected FGMRES prefix when the next Arnoldi
  pivot is singular. Exact eigendirections now produce finite mathematical
  solve derivatives while true residual and breakdown evidence remain
  authoritative.
- Check explicit spectral topology availability against its selected JAX
  backend rather than the process default; an explicit CPU mesh remains valid
  when CUDA is the default.
- Keep the explicitly selected wheel's hash authoritative when a wheelhouse
  contains an older artifact with the same filename.
- Report opaque custom-call arithmetic and traffic as unknown, retaining raw
  XLA estimates separately from known executable buffer sizes. Prepare native
  sparse topology before tracing cuDSS benchmark execution.
- Isolate AmgX memory-manager pools, allocation bookkeeping, and thread streams
  by the current CUDA device. Independent solves no longer borrow the first
  GPU's allocations; retain refresh, reverse-order reuse, and owning-device
  shutdown coverage.
- Preserve failed process supervision and unknown exit statuses in substrate
  qualification even when every rank emitted a successful numerical record.
- Add `phydrax[cpu]`, requesting `jax[cpu]>=0.12.0,<0.13` while preserving the
  base installation's JAX dependency and existing runtime backend selection.
- Add upstream-backed `oneapi` and `tpu` extras, pure environment diagnostics,
  explicit accelerator admission, candidate workload profiles, and installed
  qualification tooling. oneAPI uses the experimental JAX 0.12.0 / JAXlib and
  plugin 0.11.2 stack; TPU uses JAX/JAXlib 0.12.0 and libtpu 0.0.50. No Intel or
  TPU hardware qualification or performance claim is implied.
- Bind Intel identity to `oneapi`, remove unsupported Intel MPI claims, and
  separate TPU float32 Pallas leaf support from CUDA-only FMM fragments.
  Preserve existing x64 and `highest` defaults while documenting TPU's
  backend-specific dot precision.
- Share the full-width gather-fill correction across upstream accelerator
  integration and the independently packaged Metal plugin, without replacing
  JAX numerical callables or losing the high bits of scatter cotangent indices.
- Enable native CUDA companion builds on Linux aarch64 with SHA256-pinned
  NVIDIA SBSA support archives, native ARM64 containers, and architecture-aware
  ELF/manylinux audits. Retain single-GB10 installed-wheel numerical and
  lifecycle qualification for cuDSS, AmgX, and QUDA.
- Admit GB10 compute capability 12.1 for compiled MACE coupling after
  float32/float64 deterministic/compensated forward and derivative qualification.
  Extend coefficient-inclusive second-order and float32 FMM derivative coverage;
  other unqualified architectures remain refused.
  Retain runtime identities, installed-wheel evidence, and phase-separated
  FMM/MACE benchmark agreement in `benchmarks/spark_qualification.json`;
  single-device correctness does not imply general acceleration.
- Preserve optional JAX plugin namespace discovery in Metal's host inspection
  without an environment-dependent unresolved-import suppression.
- Add the wheel-only `metal` extra and pinned `phydrax-metal` companion for
  standard CPython 3.13, JAX/JAXlib 0.12.0, and Darwin arm64. The native runtime
  identifies as `mps`, preserves exact 64-bit indices with x64 enabled, and
  refuses unsupported float64/complex128 instead of narrowing. Source, patch,
  asset, toolchain, build, and installed-wheel qualification identities remain
  explicit; catalog profiles are candidates, not release or speedup claims.
- Retain initial local M1 Max installed-wheel qualification and same-precision scaling
  evidence in `benchmarks/m1_max_qualification.json`: 151 mandatory cases and
  the Poisson example pass. A width-256 Poisson PINN records a 1.64× median
  training-update speedup with unchanged accuracy gates; tested iterative,
  spectral, sparse, neighbor, and MACE workloads remain CPU-favored. The wider
  PINN's failed agreement checks remain explicit nonclaims.
- Optimize admitted Metal ordinary reductions, singleton scatter windows,
  bounded pure indexed regions, and staged float32 weighted O(3) contractions.
  Parallel ordinary reduction trees may change rounding; explicitly ordered
  and compensated scientific event sequences remain unchanged.
- Preserve full-width fill-gather bounds in Metal's platform-specific JAX
  lowering, including scatter cotangents. Fix MLX multi-output kernel signatures
  with input metadata and retain ordered callback tokens through native cases.
- Retain optimized M1 Max evidence in `benchmarks/m1_max_optimization.json`:
  293 installed-wheel cases pass; long ordinary sums and streamed MACE improve,
  and the width-256 PINN records a 2.34× median-update advantage over CPU.
  CPU-favored cases, measured regressions, and failed width-1024 agreement remain
  explicit rather than becoming blanket acceleration claims.
- Add explicit construction dtype to `Linear`, `MLP`, and `HyperRectangle`.
  Float32 construction preserves wide integer support under x64-on execution;
  omitted dtype retains existing initialization and geometry defaults.
- Add explicit dynamic coefficient dtype to native and imported symmetric
  contraction bases, propagated from MACE compute precision. Float32 bases have
  distinct representation fingerprints and separately recorded storage-rounding
  evidence; float64 remains the default. Host SVD/rank and O(3) certification
  no longer allocate floating arrays on the selected JAX device.
- Add opt-in measure/particle/atomistic mass accumulation dtype while preserving
  float64 defaults. Copies, batching, optimization, and export retain the selected
  precision; overflow remains a failed numerical contract.
- Preserve float32 clocks for single-precision `DifferentialProblem` states and
  saved array-valued differential histories. Other solution owners retain their
  prior float64 normalization; interval validation uses the effective clock.
- Add pure Metal environment assessment and explicit runtime observation through
  `phydrax.backends`, with companion/JAX identity, asset-integrity, conflicting
  plugin, and source-binding refusal evidence. Host-only inspection remains
  device-inert; an unprobed successful assessment is not hardware qualification.
- Defer backend and solver facade imports through canonical symbol owners so
  metadata inspection and first temporal use do not initialize unrelated
  numerical providers or finite-element coefficients.
- Defer the DEM barrier's zero-time array conversion until evaluation, removing
  an unrelated float64 allocation during scientific module imports. Its
  configured scalar precision and explicit array dtypes are unchanged.
- Keep sparse failure-derivative links and Fourier phase construction in their
  declared numerical precision, including strict real/complex promotion.
- Prepare native SiLU normalization through host-only Hermite data, preserving
  its float64 value without allocating float64 arrays on the selected device.
- Normalize explicit casts of real literals and bounded, fully constant scalar
  setup graphs before Metal device-type admission, without admitting runtime
  float64 arithmetic. Preserve BF16 callback payloads and strided results, and
  refuse unsupported element types without aborting the compiler process.
- Admit compiled MACE coupling on B200 (compute capability 10.0), with real-device
  float32/float64 deterministic/compensated forward, all-operand and coefficient
  derivatives, second-order derivatives, compiler resource evidence, and
  resource/derivative-order refusal coverage; native-JAX execution and existing
  precision policies are unchanged.
- Admit B300 compute capability 10.3 for compiled MACE coupling on Python 3.13
  and JAX 0.12 after real-device float32/float64 deterministic/compensated
  forward, operand/coefficient derivative, second-order, compiler-resource,
  and resource/derivative-order refusal qualification. Preserve the explicit
  architecture set, GB10 admission, and scientific precision policies.
  Retain single-device sm103 installed-wheel qualification, scientific/restart
  checks, and phase-separated bounded benchmarks in
  `benchmarks/b300_qualification.json`; no general acceleration or multi-GPU
  qualification is implied.
- The `cuda13` installation extra with JAX's CUDA plugin, NVIDIA wheels, an
  installed-intent CUDA-major marker, and the lockstep wheel-only
  `phydrax-cuda13` companion on Linux x86-64 and aarch64, including cuDSS, AmgX, and QUDA.
- Device-resident, jittable AmgX and QUDA through public JAX FFI. AmgX uses
  dDDI with explicit float32-promotion evidence, per-RHS native diagnostics,
  and in-place native coefficient refresh while returning independent
  preparations.
- Declared per-plan native cache capacities, exact rebuild evidence, and
  `phydrax.backends.cuda_native_resources()` snapshots of loaded components
  and native memo partitions. cuDSS and AmgX no longer require explicit release:
  release retires memo entries early, and released preparations remain usable
  by rebuilding from their operands.
- `ProviderConfig.library_paths` settings `cuda_cudss`, `cuda_amgx`, and
  `cuda_quda`, with `PHYDRAX_CUDA_CUDSS_LIBRARY`, `PHYDRAX_CUDA_AMGX_LIBRARY`,
  and `PHYDRAX_CUDA_QUDA_LIBRARY` development overrides.
- CUDA issue codes `unsupported-cuda-major`, `companion-missing`, `companion-invalid`,
  `companion-version-mismatch`, `companion-major-mismatch`, and
  `native-dependency-missing`.
- `phydrax.backends.cuda_environment()` and pure `assess_cuda_environment()`,
  with `CudaEnvironmentReport`, `CudaEnvironmentIssue`, `CudaEnvironmentFacts`,
  `MappedCudaLibrary`, `CudaIssueCode`, and `CudaIssueSeverity`.
- `BackendAvailability.environment_issues` (a new field, which changes the
  `BackendAvailability` PyTree structure) and pre-import CUDA-major refusal for
  user-provided mpi4jax native dependencies.
- Admit the compiled MACE coupling route on A100 (sm 8.0), with real-device
  float32/float64 forward, all-operand derivative, mixed-derivative, resource,
  and derivative-order refusal coverage. Other unqualified Ampere variants
  remain refused.
- `tools/qualify_cuda_wheels.py --required-gpus N` requires successful per-case
  evidence for every selected device, including concurrent device-local cuDSS,
  serialized AmgX, independent-process QUDA, and normal/hostile teardown.
  Missing, skipped, or partial hardware coverage fails qualification.
- Generalize fail-closed CUDA-aware MPI qualification to explicit rank counts,
  with ring sendrecv, operation-specific derivatives/refusals, communicator
  lifecycle checks, complete per-rank evidence, bounded message-size sweeps,
  and separate CUDA-profiler capture regions.
- Qualify the pinned CUDA 13 MPI stack on two A100s. Large exchanges use
  CUDA IPC without captured host copies; SUM still stages internally.
- Retain four-H100 CUDA 13 evidence for all-device native-provider lifecycle,
  compiled MACE/FMM correctness, two/four-rank CUDA-aware MPI, and 1/2/4-GPU
  spectral, native-JAX MACE, and reduced-PIC scaling. Exercise 1×4, 2×2,
  and 4×1 process/device layouts, including four-rank slab/pencil transforms
  and checkpoint publication. The explicit non-NVLS, single-host profile,
  native-artifact scope, profiler warnings, and phase-separated measurements
  are recorded in `benchmarks/h100_qualification.json`; no multi-host or
  RDMA claim is made.
- Add explicit forward accumulation policies to sparse `route_reduce` and
  `linear_apply`, and the matching ordered route gather to `gather_routes`.
  Fast remains the default; deterministic and compensated sum/mean actions
  reuse native ordered reductions without new model fields, topology sorting,
  or dense materialization.

### Removed
- Spineax, pyamgx, PyQUDA, and CuPy provider paths and dependencies in favor
  of the owned CUDA companions.
- **Breaking:** the `cudss` extra. Use `phydrax[cuda13]`
  for native cuDSS on Linux x86-64.

### Fixed
- k-means++ applied its all-zero-score fallback per point, so seeds changed with
  data units; it now applies per case and keeps a running nearest-seed distance
  instead of re-measuring every chosen seed.
- Clustering fits and `HardClusterModel` predictions no longer form complete
  sample-by-center-by-feature differences; assignment streams bounded exact
  top-k tiles and `distances_to_centers` streams row chunks within a 64 MiB
  default workspace.
- `blocked_top_k` admits rectangular tiles with metric-specific pair budgets
  (Gram metrics are no longer charged for pair features), merges stable per-tile
  candidates instead of sorting whole tiles, and translates Euclidean data by a
  snapped support origin so offset coordinates keep their exact neighbors.
- `KMedoids` parses its metric with the shared selector, recipes store parsed
  selectors, and case-bound neighbor and cluster queries name missing case axes.
- `tools/ml_benchmarks.py` creates typed keys and fits dense PCA without a key.
- Separate crystal packing law identities from allocation and family-slot
  placement. Checkpoints and recipes bind the actual executable preparation;
  regenerate older resource-contaminated packing identities and continuations.
- Apply one host-only outward sizing policy to periodic image stencils and image
  searches at floating-point integer boundaries. Preserve exact cutoffs and
  runtime completeness checks, and admit candidate/workspace budgets before
  materializing reference shifts.
- Preserve physical units on integer training conditions without casting their
  values or permitting implicit unit conversion.
- Register native latent Ewald artifact components and validate reconstructed
  definitions, resource bindings, modes, units and identities for MACELES.
  Explicit mode preparation admits counts before allocation. Restoration binds
  decoded array shapes before bounded canonical row checks, so inflated resource
  declarations cannot expand small artifacts into unbounded host allocations.
- Keep periodic MACELES Hessian and mixed parameter/HVP training traceable by
  naming its mode-sphere locus parametrically. Reciprocal spacing remains
  dynamic; reprepare derivative-admission objects using the former numeric
  condition identifiers.
- Give single-case native model fit benchmarks explicit label-unit objective
  scales, without weakening degenerate-scale refusal in the training API.
  Record JAX tracing errors as failures with full tracebacks.
- Extend native model benchmark controls to declared local cutoffs without
  changing default model identities or seeded trainable values. Keep MACELES
  reciprocal spacing and AIMNet2 correction radii separate from that axis.
- Qualify long-range workflows through full native MD, explicit worksets with
  current per-item cells, and connected learned charge fields. Preserve solver,
  capacity, padding, dependency, refresh and rollback evidence.
- Add independent bounded point/Gaussian multipole and stationary-polarization
  references with joint energy, force and strain convergence, explicit self and
  background conventions, and analytic controls. Do not substitute native
  comparisons for independent scientific references.
- Retain complete host/device memory evidence in native model and dispersion
  benchmark records instead of discarding allocator observations. Model fit and
  merge workflows also report their explicitly scoped sampled memory.
- Fix numeric argument admission in the native dispersion benchmark CLI using
  the canonical scalar validators; keep selector parsing with its typing owner.
- Preserve infinite neighborhood certificate bounds in strict JSON benchmark
  evidence without changing native certification or failure flags.
- Measure interacting relaxation fixtures and retain per-task campaign stage
  outcomes, reasons and work. Distinguish terminal throughput from successful
  label throughput.
- Retain timed generation admission outcomes separately from stream outcomes,
  and preserve distillation qualification decisions before promotion.
- Require accepted training updates and explicit FFT error gates in distributed
  benchmark success. Preserve failed numerical evidence in strict JSON and expose
  checkpoint member budgets for publication-only measurement and exact restore.
- Store distributed checkpoint shard inventories in bounded, authenticated
  repository chunks instead of oversized metadata values. Byte, count and
  nesting admission precede decoding; generic metadata security ceilings remain
  unchanged. Republish retired metadata-embedded checkpoints: process and global
  manifest identities, and descendant lineage, change in this clean cutover.
- Preserve exact packet transposes by dropping excluded rows outside the packet
  buffer instead of overlapping writes in a disposable sentinel row.
- Enumerate complete column-basis sublattices rather than transposed Hermite
  forms. Regenerate previously cached non-diagonal sublattice lists.
- Test 3D polar orientation on its scale-free orthogonal factor, so raw
  determinant underflow does not reject a proper, well-conditioned frame.
- Preserve uncommitted local arrays in in-memory domain checkpoint restore,
  including auxiliary sections and typed keys. Restored cell data can participate
  in distributed continuation without an unintended single-device commitment.
- Evaluate and publish relaxation results at their saved accepted positions and
  cell. Re-realizing a nonlinear chart outside its compiled step could change
  rounding and invalidate the exact neighborhood binding of a converged result.
- Differentiate rigid crystal cell-strain transport through the native polar
  rotation and SO(3) logarithm, including the zero-strain anchor. Invalid trial
  frames propagate failed realization evidence instead of host exceptions.
- Preserve constraint binding's capacity/scientific reason bits through a global
  domain rebuild. A halo, directory or row-migration overflow remains eligible
  for capacity retry, with the accepted state rolled back exactly.
- Use native nearest-image geometry for dynamic virtual sites instead of
  componentwise fractional rounding. Preserve transverse coordinates in
  lower-rank lattices, parent force pullbacks with cached fractions, and current
  cell-vector derivatives. Re-prime virtual-site force caches produced by the
  former dynamic realization before continuing a trajectory.
- Publish the native NEB climbing image from reaction-path campaign stages,
  not an independently selected higher-energy fixed endpoint. Refused dynamics
  admissions retain their accepted continuation and RNG evidence without
  reading a nonexistent live lane.
- Retain below-threshold ABF statistics without unnecessary force reprimes.
  Correct the constrained Fixman contribution for the declared canonical rigid
  measure. Periodic profiles wrap their interpolation domain and integrate
  through matrix-free native PCG with true-residual convergence evidence, avoiding
  a componentwise stopping test that cannot admit a zero-valued gauge node.
  History insertion ranks and persisted deposition counters accumulate in their
  declared int32 dtype, preserving the initialized checkpoint leaf contracts.
- Apply force-only ABF biases through native pullback actions instead of a dense
  CV-by-coordinate Jacobian. Mixed CV/coordinate dtypes use bounded basis
  actions, preserving coordinate precision and finite large cotangents.
- Restore migrated domain controllers, ledgers, conditions and replicated data
  as device leaves with the template's commitment and placement. Eager
  diagnostics work immediately after migration, before another dynamics step.
- Activate declared native field contracts for domain, crystal and keyed-model
  containers without changing their field layouts or existing count widths.
- Declare model output/evidence snapshots and bound learned-free-energy
  committees as intentionally frozen for parameter discovery, while retaining
  dynamic numerical leaves and coordinate differentiation.
- Route configuration observations and placement scopes through their canonical
  owner. The public accelerator example stages inputs on its explicitly chosen
  device; qualification collects frontend identity in the same process without
  private example imports or per-step transfers.
- Honor `--json` when auditing checked signature guards.
- Evaluate frozen walker-owned bias histories using each thermodynamic row's
  declared owner, not the replica column. Canonical sampling qualification
  refuses force ports even for a one-state table.
- Stop an entirely unsupported training epoch at its boundary without advancing
  optimizer, schedule or EMA state. Persist the consecutive unsupported-window
  count so interrupted training makes the same termination decision.
- Preserve campaign visit keys through admission-time capacity transfers.
  Distillation promotion transfers full terminal walkers and authenticates the
  exact committed label successor when resuming between transaction phases.
  Replay restore distinguishes the archive owner's authenticated array inventory
  from its application manifest, retaining scalar labels and rejecting foreign
  application fields instead of refusing every otherwise canonical archive.
- Convert crystal coordinates at deformation-chart unit boundaries, retain the
  actual enantiomer in equivalence and ranking, and retract deviatoric relief
  steps to the pre-step volume before applying declared compression.
- Attribute dynamics failures to the boundary that failed: a resource-overflow
  force evaluation does not manufacture independent thermostat or strain
  failures that block its admitted capacity retry.
- Restore local array commitment from the checkpoint template and publish local
  replicated state through its owning execution group. Replication preserves
  typed-key implementations and diagnostic NaNs without numerical equality
  probes or a host transfer.
- Propagate value bounds through `min`/`max` in structural sparse traces, so
  indices clamped by the wide-index correction or by user code keep their
  bounded gather/scatter patterns; unbounded operands remain conservative.
- Preserve Krylov breakdown enum semantics in distributed smoke gates and owner
  polarization: certified happy breakdown is not a Boolean failure. Retain
  genuine breakdown and nonconvergence refusals. Directory registration overflow
  remains capacity evidence; missing IDs are scientific evidence only after
  complete registration, without masking a proven absence behind query overflow.
  Retain failed PIC physics and reference checks and require successful
  scientific terminal records.
- Preserve direct `jax.linear_transpose` for streaming APIC moments, including
  grid and metadata actions and output-specific symbolic zeros. This restores
  MPM contact force pullbacks without reading unused nonfinite metadata or
  changing the native primal kernel.
- Stream admitted Cartesian APIC moments through native CUDA lanes with explicit
  tail-safe indexing and output-specific accumulation. Retain native reference
  derivatives and generic fallbacks, and share compile-target Mosaic admission
  with compensated reductions. Moment sums
  use route order rather than the reference reduction tree, within the existing
  numerical tolerance contract.
- Lower native small-matrix solve/refinement and APIC transfer algebra to bounded
  elementwise operations rather than generic batched contractions. Keep native
  conditioning, failure evidence, masks, axisymmetric and volumetric corrections,
  and JAX derivatives. Consumer compilation can eliminate unused transfer
  outputs. Floating-point rounding and refinement acceptance can differ from
  GEMM execution; numerical tolerances and reported refinement decisions remain
  authoritative. The existing solver API is unchanged.
- Execute the shared ordered compensated recurrence and its common derivative
  routes inside native CUDA kernels rather than launching a kernel per scan
  iteration. Preserve block-32 expansion, chunk order, seeded high/correction
  arithmetic, complex components, and nonfinite behavior; CPU and other
  platforms retain the reference execution. Compiler identities now identify
  the owned reduction primitives explicitly; reprepare compiler-bound artifacts.
  No alternate scientific reduction policy is introduced.
- Solve dependent or zero SCF DIIS histories through native constrained
  minimum-norm least squares, retaining rank, residual, and affine-constraint
  evidence instead of adding jitter or silently disabling acceleration.
- Preserve accumulation precision for empty sliced residual schedules and
  ordered host reduction. Retain failed native scratch-release charges and
  propagate cleanup errors instead of reporting reclaimed resources.
- Reject vendor memory estimates as certified allocation bounds, and require
  an actual alternate mapped CUDA SONAME before labeling a library-path
  qualification hostile.
- Retire partially mutated cuDSS factors and AmgX hierarchies after failed
  numeric refresh, preserving original immutable preparations and partition
  rebuild evidence. Drain queued native work before returning failed-call
  buffer ownership. Real AmgX zero-pivot and controlled post-refactor cuDSS
  failure regressions cover recovery without masking the original error.
- Keep configuration-test subprocesses on CPU instead of clearing the parent's
  platform selection and implicitly reserving GPU memory in parallel workers.
  The bootstrap partial-commit scenario explicitly retains its unset-platform
  starting state while hiding CUDA devices.
- `AxisArray` now has a structural representation (array structure and axis
  layout) instead of one embedding its object address. Functional discretization
  bundle IDs, which fingerprint term representations, were therefore
  process-dependent and functional training checkpoints could not resume in a
  new process. They are now deterministic; identities derived from those
  representations change, and earlier address-derived checkpoints are refused.
- The exponential Taylor threshold generator emits the repository's canonical
  import spacing, so regeneration reproduces the committed table byte for byte.
- Admit stock JAX high-level NumPy operations in compiler identities and
  structural sparse derivatives without discarding their custom derivative
  semantics. Complex `sign` now retains its nonzero structural dependencies;
  polynomial argument and coefficient dependencies remain broadcast-aware.
- Include high-level operation and polynomial lowering work in coupled-lane
  resource estimates, and refuse opaque high-level programs at lane/export
  admission. Preserve precision rewriting with unhashable JAX literal operands.
- Update domain-conditional dead-code elimination and high-level lowering to
  JAX's current call protocol, preserving compiled batched derivatives.
- Accept JAX scalar dtype constructors at dtype-specification boundaries
  through `DTypeLike`, without changing stored dtypes or numerical defaults.
- Preserve per-case acceptance gating for shared solver-objective losses under
  vectorization, avoiding repeated shared cotangents without enabling a global
  AD implementation switch.
- Evaluate smooth first-order azimuthal PIC axis derivatives through their
  Cartesian limits. Undefined higher-angular-order and nested on-axis
  derivatives remain invalid rather than receiving an arbitrary finite value;
  requested nonfinite field gradients invalidate the field sample.
- Honor deterministic and compensated accumulation throughout Cartesian FMM
  P2M and the L2L/L2P ownership transposes. Ordered strength derivatives no
  longer use unordered duplicate-index GPU additions; B200 float32/float64
  JAX and compiled-Pallas replay checks pass. Reuse existing leaf/child topology
  without adding prepared fields or changing plan identities; preserve the
  fast route. The phase-separated FMM benchmark uses the same L2P owner.
- Construct the MACE execution benchmark's one-interaction model with its
  canonical linear readout instead of an invalid nonlinear-readout width.
- Select requested distributed MACE device subsets independently of the total
  visible count, and admit prime-count PIC benchmark campaigns with exact
  decompositions and jointly divisible fixed scientific workloads.
- Preserve ordered GPU derivatives through streamed gathers and shared-prefix
  product graphs. Owner-local MACE force return reuses prepared native sparse
  reductions, while symmetric basis projections explicitly select ordered
  accumulation. Bitwise continuation requires ordered component policies;
  fast execution retains its nondeterministic arithmetic semantics.
- Make ordered graph execution reproducible through global atomistic
  derivatives. Under a deterministic or compensated `streamed` plan, each
  `AtomisticGraphTopology` prepares validated `geometry_relations` once, so
  position and cell gathers, MACE case-energy totals, streamed receiver
  epilogues (species-conditioned weights), and MACE species embeddings
  accumulate in fixed order. Fast plans keep their vectorized gathers and
  unordered GPU additions with `geometry_relations=None`. Ordered topologies
  gain derived in-memory relation leaves; no persisted payload or identity
  changes.
  The periodic MACE dynamics example selects deterministic accumulation for
  its exact restart.
- Document atomistic bitwise continuation preconditions. Restored training and
  dynamics states are exact; in-process continuation is bitwise under ordered
  accumulation, and fresh-process continuation on GPUs also needs the same
  device type, runtime versions, and a fixed compiler profile with XLA
  autotuning disabled, because autotuning selects kernels per process. Exact
  restart tests select ordered plans, and their fresh-process GPU scenarios
  re-execute in an isolated pytest process with `--xla_gpu_autotune_level=0`.
  No default compiler flag, receipt field, or restart identity changes.
- Compile the complete PIC locality probe through one stable entry point,
  reusing it across block coordinates without removing species, face,
  full-capacity, exact-zero, or refusal checks.
- Preserve explicit `UCX_MEMTYPE_CACHE` intent in CUDA-aware MPI qualification
  and include it in benchmark environment identities. No cache policy is
  selected automatically. Mean qualification permits only dtype-bounded
  division roundoff; transport, dtype, placement, and shape checks remain strict.
- Admit concurrent POSIX repository constructors when another rank creates a
  missing root directory first. Reinspect the resulting path and retain
  symlink and non-directory refusal; five-rank checkpoint publication no longer
  aborts on this directory-creation race.
- Include `NCCL_P2P_DISABLE` in benchmark environment identities and distributed
  substrate smoke reports so peer-enabled and host-staged transport evidence
  cannot share an environment fingerprint. Document the four-RTX-PRO-6000
  host's independently reproduced PCIe peer-copy corruption, the required
  host-level repair, and the limited explicit non-P2P smoke result; GPU
  visibility is not multi-GPU qualification.
- Remove the remaining CUDA 12 dependency claim from the AmgX benchmark adapter
  and align the atomistic API guide with the architecture-specific CUDA
  admission and compiled correctness evidence.
- Bind halo reference checks to their selected devices and add real four-device
  halo, spectral pencil/slab, block-AMR, and native-JAX MACE reference coverage.
- Include the explicit `NCCL_NVLS_ENABLE` setting in benchmark environment
  identities. The four-H100 deployment selects non-NVLS collectives explicitly;
  default multicast initialization remains a host-level configuration failure,
  not a silently accepted fallback.
- Report full release architecture coverage only when every release SASS/PTX
  target is present; an sm90-only companion no longer claims full coverage.
- Snapshot replicated checkpoint leaves with one local replica through JAX's
  public local-data API. This avoids JAX 0.11.2's globally sharded self-view
  failure during four-process publication while preserving canonical ownership,
  replica numbering, payloads, and checkpoint layout identities.
- Use native deterministic reductions for reduced PIC deposition and honor the
  declared accumulation policy for cochain current. Default same-topology GPU
  restarts retain bitwise continuation without compiler determinism overrides;
  explicitly fast accumulation retains its documented nondeterministic semantics.
  Failed native reduced deposits invalidate their array payloads rather than
  exposing a usable partial result.
- Give the pinned AmgX implementation per-device cuBLAS and cuSPARSE handles.
  Preparing independent solves on two GPUs no longer reuses the first GPU's
  library handles on the second device.
- Assemble distributed resource inventories from each GPU owner's allocator
  capacity so every process derives the same inventory and execution-group
  identity. Memory samples remain process-local evidence; single-process
  identities and the canonical payload format are unchanged.
- Bind local distributed benchmark workers to explicit disjoint GPU sets and
  distinguish shared-GPU MPI checks from physical two-GPU transport.
- Reuse the MPI send buffer as the default read-only receive shape/dtype
  placeholder. This removes an unnecessary zero allocation and restores
  mpi4jax's supported same-shape sendrecv VJP.
- Refuse Morton dual-tree capacities, expanded/seed frontiers, and conservative
  cumulative counters outside signed int32 before allocation, rather than
  failing during tracing or silently wrapping traversal evidence.
- Bound distributed spectral benchmark reference data and changed-input buffers,
  generate campaign inputs shard-locally, and record numerical gates and
  process-local memory evidence. Distinguish physical accelerator campaigns
  from CPU/lane functional checks in spectral and MACE records.
  The spectral driver exposes the native plan budget through `--maximum-bytes`
  and samples memory again after validation.
- Remove the shared benchmark array walker's self-referential closure. Completed
  repeat results now release immediately instead of retaining device allocations
  until cyclic garbage collection, which inflated memory and latency samples.
- Store distributed block-AMR slot identities as Python integers rather than
  NumPy scalars, avoiding static-array warnings without changing numerical
  leaves or byte-based layout/restart identities.
- Correct the distributed Wave-AMR checkpoint workflow to transition the saved
  accepted state and start a new checkpoint chain when execution ownership
  changes. Preserve scientific transition diagnostics separately; reject
  cross-owner parents and foreign analysis/numeric restore ownership.
- Type-check mpmath's genuinely context-generated scalar classes at their
  dynamic provider boundary and remove obsolete NumPy-stub suppressions.
- `GaussConstraintNetwork` stores its static `incidence_pattern` as Python
  integers instead of NumPy scalars, which equinox treated as arrays set as
  static and warned about; network identities and PyTree structure are unchanged.
- `PETScLinearPlan` stores its static `operator_pattern` and
  `preconditioner_pattern` as Python integers instead of NumPy scalars, which
  equinox warned about as arrays set as static; plan identities are unchanged.
- `ConicProgram` bound-role indices and `PreparedConicSensitivity` index fields
  are stored as Python integers instead of NumPy scalars (equinox warned about
  arrays set as static); sensitivity preparation reuses the program's indices
  instead of recomputing them. Structure identities are unchanged.
- One-step checkpointed scans (and one-step replay blocks) apply their body once
  instead of emitting a loop, so differentiated single-tile streamed relations,
  such as the periodic MACE water export, no longer start output and derivative
  tapes from merged constant buffers that the IREE aliasing audit refuses.
  Multi-step differentiated scans remain refused under iree-base-compiler 3.11.
  Block-AMR cut-cell tests that need the supermesh now skip at the optional
  meshcore provider boundary.
- Vectorized `PackedBVH` nearest-item and leaf-candidate traversals (used by
  `bvh_nearest_items`, `point_select_leaf_items`, and their geometry, field-query,
  splatting, and optics consumers) no longer materialize the whole tree, item
  boxes, and IDs once per query lane; a batched `lax.cond` inside the traversal
  loop was broadcasting every closed-over array to the lane count.
- `UniformFMMPlan` with `short_range_scale` and `execution_backend="pallas"` now
  executes the split near-field kernel in Pallas (CUDA libdevice `erfc`) instead of
  silently evaluating it in JAX; compiled CPU, TPU, and ROCm Pallas execution is
  refused explicitly.
- `MortonPlaneSchedulePlan.refresh` and `MortonPointHierarchyPlan.refresh` report
  `refitted` only when they actually reuse topology without sorting or rebuilding;
  previously both built a complete candidate before comparing it.
- Failed Cartesian FMM evaluations (stream, schedule, interaction, or resource
  failure) return invalidated payloads and derivatives instead of usable zeros.
- Memory-pattern auditing now uses deterministic AST findings and exact justified
  symbol/rule dispositions, rejecting stale or duplicate exceptions. The aggregate
  memory-scaling ratchet recomputes recorded ratio gates in matching environments.
  Integrated records now include native MPC retention, grouped interior-point
  actions, and sparse reactor preparation; missing historical baseline provenance
  stays explicitly non-compared.
  Budget-derived defaults now gate only same-run above-budget comparisons and
  retain separate verified fitting-route evidence.
  GP fitting-route coverage reports the observed compiler-byte relationship rather
  than pinning incidental historical allocation differences.
- Replace dense derivative intermediates in SSM invariance, ADM geometry,
  geometric/stochastic divergence, horizontal brackets, monopole diagonals,
  probabilistic ODE sensitivities, and SING support checks with exact bounded actions.
  Native exact-state divergence no longer unrolls a state-sized Python loop.
- Replace quadratic ensemble voting, cardinal-anchor equality, and polygon
  repeated-vertex workspaces with exact sort-based counting and comparisons.
  Preserve vote tie-breaking and duplicate-validation behavior.
- Bound DEM multicontact and wall-feature pair workspace with byte-admitted row
  tiles, preserving source reduction order, classifications, and plan identities.
- Prepare reactor diffusion and fission operators directly from sparse stencils
  and cell-local group blocks, preserving canonical coordinates and identities.
- Apply reusable native factorization solves to conditional-independence kernels,
  periodic lattice coordinates/image reach, and metric-orthonormal bases without
  inverse-by-identity intermediates.
- Admit Krawczyk dense certification workspace before Jacobian evaluation with a
  64 MiB default ceiling and returned byte-estimate/limit evidence; scientific
  certificate identity is unchanged.
- Accumulate optical transport failure weight in scan carry without retaining
  per-interaction history, preserving identity-addressed random sampling.
- Stream array payload hashes and canonical list/hex identities, provider RECORD
  verification, MACE fixture publication, and marker-flow artifact hashing without
  whole-buffer copies; preserve existing digests and source stability checks.
- Canonical array archives stream with bounded scratch and second-pass source
  verification, preserving archive bytes, collection identities, and checkpoint
  digests. Lifecycle NPZ exports and authorized support snapshots stage on disk.
- NumPy resource decoding admits the complete NPZ inventory before loading members
  individually and returns immutable resource-backed NPY views. Distributed
  checkpoint restoration uses bounded disk-spilling spools
  and read-only host shards.
- Array fingerprints and prepared execution-workset identities retain canonical
  bytes while avoiding whole-array serialization and repeated bucket scans.
  Atomistic evaluations reuse grouped host identity leaves; runtime file hashing
  streams content while retaining mutation refusal.
- Dynamic host preparation caches enforce measured logical-byte ceilings and
  deterministic LRU eviction, including FEM tables; oversized values are not
  retained. Trainable-role metadata uses weak class keys, and Virasoro descendant
  admission precedes partition enumeration. Scientific identities are unchanged.
- Direct and near-Keplerian gravity, quadratic ringdown, and finite-frequency
  Kubo response derive default tiles from validated workspace budgets. Fitting
  problems execute the parallel action directly; larger problems retain exact
  bounded execution, with explicit chunk overrides and recorded route identity.
- London/PTV capacities reject booleans and fractional truncation; failed London
  inductance solves expose native status through explicit refusals, including at
  cable bridges. Seeded PTV trajectory identity excludes execution capacities.
- Match operator-workspace benchmark gates by full problem capacity, keep default
  and smoke campaigns aligned with committed baselines, and support isolated
  smoke outputs for every memory driver on the discretization branch.
- Reuse guarded fixed-grid DAE numerical preparation with mandatory fresh retries
  and combined work evidence; bind changed runtime argument contexts before the
  temporal scan and avoid eager adaptive numerical refresh.
- Reject nonfinite Clarabel inputs before provider execution while preserving
  `NONFINITE_INPUT` and independent valid batch cases.
- Bound iterative GP covariance actions and action-whitened variational kernel
  products by the computation workspace policy. Budget-admitted full blocks use
  direct dense products; iterative actions retain the kernel once per resolve
  and Gauss–Seidel gathers retained columns directly, while above-budget problems
  keep exact tiled actions.
- Make matrix-free RKHS correction use exact blocked functional Gram actions,
  direct diagonals, and bounded identity-defect certification with failure evidence.
- Reuse one native Cholesky factor for covariance precision and log-determinant;
  robust distances use solve actions, and invalid factors cannot report valid geometry.
- Rank-deficient generalized constraints admit certified minimum-norm least-squares
  lifts even when individual identity right-hand sides lie outside their range;
  aggregate stationarity and all generalized-inverse certificates remain required.
- Prepare compatible spline incidence, traces, and local-support quadrature Gram
  actions without global dense matrices; preserve realization and operator IDs.
- Assemble only requested finite-element mass or stiffness tensors; paired assembly
  continues sharing geometry evaluation.
- Prepare sparse structured multigrid transfers and fixed-width SBP rows without
  quadratic host temporaries; certify conservation and complete SBP identities.
- Stream Fourier split-form pairs with linear retained storage and bounded chunks,
  preserving interaction ordering and conservation/entropy evidence.
- Reuse certified native banded factors for B-spline field reconstruction and
  transpose/adjoint derivatives; bound banded LU compilation with counted loops.
- Evaluate diffusion-factor Kolmogorov drift terms with one exact JVP rather than
  materializing observable Jacobians.
- Enumerate polynomial multiindices only after combinatorial admission and execute
  product graphs with adjacent-level working storage.
- Bound implicit least-squares and fixed-rank pseudoinverse derivative workspace
  without changing stationarity, complex tangents, rank admission, or failure evidence.
- Reuse prepared sparse factors across supported multi-RHS solves and evaluate
  Cholesky determinants directly from factors, including invalid-factor evidence.
- Bound selected-block gathering and constraint right-inverse certificates without
  parent densification or target-space-square identity/projector buffers.
- Path-potential refusal coverage follows the checked-signature `TypeError`
  contract for surrogate actions; only normalized stochastic actions remain
  eligible for free-energy calculations.
- Float32 Airy central-series accumulation uses widened working precision to
  prevent cancellation loss near the negative central/asymptotic boundary,
  while preserving float32 outputs and the existing derivative contracts.
- Sparse Gram metric rebinding and derivative-plan numeric refresh preserve
  host-prepared route topology, canonical nonzero counts, gather layouts, and
  cost metadata under JIT, fixing cochain metric scans and compiled sparse
  Newton refresh without changing numerical admission or derivative guards.
- Adaptive MAC rollout refusal coverage follows the checked method contract:
  SBDF2 is rejected as a non-`AbstractFixedStepMethod` with otherwise valid
  controller/policy inputs; the superseded unreachable special-case is removed.
- Signed point transfers certify the reduced conservation operator's rank and
  retained spectrum within native materialization bounds, restoring audited
  quadratic-quadrature incompatibility witnesses while uncertified residuals
  remain unresolved.
- PIC Gauss-bound and Coulomb-energy regressions use the canonical diagonal
  Hodge accessor after the native exterior-calculus cutover, preserving their
  physical bounds and field-reference tolerances.
- Cubical spline-Whitney chains integrate every strictly positive endpoint
  interval, including roundoff-sized knot slivers; exhausted segment capacity
  reports incomplete paths instead of discarding their nonzero contributions.
  Prescribed-charge Cherenkov runs no longer falsely report failed deposition.
- Reacting-flow regressions distinguish exact source-process invariants from
  roundoff in SSPRK transport and conservative-content reconstruction introduced
  by the coupled finite-volume runtime (`c46ef0dd5`) and balance-law source
  adapter (`06c97db0b`). Composed endpoint checks use eight dtype epsilons with
  zero absolute tolerance; source energy/species invariants and rollback to
  the initialized authoritative state remain bit-exact.
- Modified Cam-Clay preserves its elastic/plastic branch boundary under mapped
  differentiation, preventing discarded singular plastic-root adjoints from
  contaminating elastic reverse-mode tangents; root refusal evidence is unchanged.
- Dynamic MAC production incompatibility coverage supplies valid wall statistics
  to reach the scientific refusal after checked nominal argument validation.
- Signed-Hermitian spectral roundtrip regressions use dtype-relative machine
  precision, correctly admitting a one-ulp float32 scaling roundtrip.
- Polynomial-image analysis budgets dense SVD column materialization and both
  singular-mode certification actions, avoiding false resource refusal on small
  Jacobians without changing declared memory or design-entry limits.
- Target-matrix mesh shape energies retain small positive distortion near ideal
  two- and three-dimensional cells, preventing cancellation-induced Armijo
  failures after untangling while preserving convergence and validity guards.
- Finance trade/position refusal coverage matches the checked-signature
  diagnostics while preserving the unresolved-definition/resolved-position
  type distinction.
- IREE alias admission follows in-place result provenance and counts consumers
  of allocation origins before mutation, admitting a singly owned scan tape
  read after completion. Shared loop-carried splats, returned input aliases, and
  barrier hazards still refuse; lattice-Boltzmann forward/VJP exports now
  execute with numerical reference coverage.
- Vmapped checkpointed FGMRES backward replay preserves fixed operator operands
  in inactive restart-cycle lanes by keeping the outer cycle gate scalar under
  batching. Per-lane work, whole-batch inactive skipping, and bounded step/cycle
  rematerialization remain intact; learned coupled-interface accelerator
  gradients no longer replay zero finite-element geometry.
- Bubble-cloud FMM coupling uses native matrix-free PCG with true-residual
  confirmation instead of accepting Lineax CG recurrence termination; declared
  tolerances and iteration budgets are unchanged. Prepared linear-solver identity
  intentionally records the native PCG route.
- SPH density-diffusion variance evidence reduces the dynamic active mask on
  device and excludes inactive density slots, remaining valid in compiled
  fixed-step rollouts without host tracer conversion.
- Structural sparse differentiation handles JAX's input-independent `empty`
  allocation primitive without claiming backend-dependent contents are
  constants or introducing false dependencies; absent direct-collocation
  constraint blocks and zero-sized battery collocation blocks now compile.
- Structural control-flow tracing consumes current JAX scan input-tree metadata
  and unified nested-program constants instead of removed parameter names and
  closed-program wrappers. While-loop condition and body captures bind to their
  own lanes, preserving Jacobian sparsity in battery direct collocation.
- Meshfree moment-obstruction regression coverage requests native SVD rank
  certification explicitly; adaptation documentation distinguishes certified
  infeasibility from unresolved approximate-null Krylov evidence.
- Mean-field planner refusal coverage follows the checked nominal signature's
  diagnostic while retaining the explicit externality requirement.
- Thermal/isothermal battery transport regression comparisons scale the
  separator's cancellation-roundoff floor by summed electrolyte transport
  magnitudes instead of applying a relative-only tolerance near zero.
- Chemical-species refusal coverage expects `TypeError` for noninteger charge
  dtypes, matching the catalog's intentional wrong-kind contract correction;
  fractional charges remain rejected without conversion or truncation.
- Residual-penalty source refusal coverage now matches the checked-signature
  diagnostic introduced by nominal-boundary migration; invalid integration
  plans still raise `TypeError` rather than bypassing typed sources.
- Function linear operators detach duplicate numerical constants from converted
  JAX programs while retaining them as dynamic Equinox leaves; frozen spectral
  closures and progressive MAC controls pass the unchanged hidden-state audit,
  and callable updates preserve forward/transpose actions and operator IDs.
- Learned meshfree metric projections prepare bounded rank and retained-spectrum
  certificates for native implicit cotangents, restoring weighted-projector
  gradients and training without weakening fail-closed pseudoinverse audits.
- Lattice-Boltzmann geometry snapshots own a detached host mask before device
  conversion, so caller mutations cannot invalidate frozen classification.
- Rigid-MPM detailed steps validate trial geometry before P2G and pass splat
  routes through conditional operands, preserving recoverable failed-step
  rollback without tracing an inactive scatter's geometry refusal.
- The tetrahedral VOF rejection regression supplies a valid gradient object,
  retaining geometry-first scientific validation under checked nominal signatures.
- Identity conservative-remap regressions measure conservation against the
  source-content roundoff scale instead of requiring exact floating-point zero.
- Cubical spline-Whitney chains use the grid's nodal coordinates and exact
  declared upper faces rather than cumulative-width reconstructions, preserving
  closed-face current deposition and continuity without relaxing boundary checks.
- Randomized moment objectives recognize independent, unbiased Monte Carlo and
  scrambled-QMC product replicate means; deterministic or unscrambled product
  factors still refuse unbiased losses rather than claiming an iid sampling law.
- Gravothermal SIDM conservation regression tolerances scale extensive energy
  balance defects by thermal energy instead of imposing an absolute unit-sized
  roundoff threshold; physical energy diagnostics and acceptance are unchanged.
- Taylor chains lower admitted scalar divergence in one dimension as the
  coordinate derivative without vector-component indexing; multidimensional
  scalar divergence remains refused. Quadrilateral field-view tests and
  reconstruction documentation now exercise the native default point locator.
- Dense fractional Gaussian regression coverage checks exact seeded replay and
  independent analytic covariance instead of a platform-specific byte hash of
  LAPACK-based samples; realization and coupling identifier pins remain intact.
- Native LSMR and minimum-norm witness audits explicitly cast real
  normalization and recurrence scalars to their vector dtype, preserving
  complex Bloch seam projections under strict JAX dtype promotion.
- Finite-element sparse assembly keeps traced DOF routes on device, allowing
  prepared mass actions inside mixed-method coupling scans without NumPy
  tracer conversion. Namespace and grouped-derivative refusal tests now reflect
  the public periodic certificate and explicit-coordinate-axis contract.
- Spineax cuDSS numeric-refresh implicit matrix derivatives, batched prepared
  transpose/adjoint solves, batched factor resource bounds, and refinement-step
  diagnostics.
- Automatically selected CUDA SparseQR prepares numerically and enforces the
  same 32-bit CSR index contract as explicitly selected CUDA QR. Because the native
  call raises on singular systems instead of returning failure status, automatic
  planning selects it only under `FailurePolicy("error")`; the default status policy
  selects a status-capable Krylov route. CUDA SparseQR declares complex support.
- Default `DenseSVD()` resolves to the QR driver on CUDA, where divide-and-conquer
  is unsupported, and keeps divide-and-conquer elsewhere (CPU plan identity is
  unchanged); explicit divide-and-conquer on CUDA is refused at planning.
  Randomized SVD lifting and orthogonality evidence use full float32 precision.
- Rectangular dense SVDs with aspect ratio at least 2:1 are QR-reduced before the
  economy decomposition, so CUDA no longer allocates a long-dimension square
  scratch factor beyond the admitted workspace; dense-SVD resource estimates
  include that scratch, and pseudoinverse construction and certification products
  use full float32 precision.
- `BiCGStab` runs on the native Krylov substrate instead of Lineax (backend
  provenance and plan identities change). It confirms true-residual convergence
  of the alpha half-step before stabilization, so exact half-step convergence no
  longer produces `0/0`, and counts every executed operator action.
- Spineax cuDSS and AmgX availability require a JAX CUDA device; the structured
  IPM refusal of Spineax cuDSS states that it applies to convex problems too.
- Eager accelerated MACE coupling checks the platform of its operands rather than
  the default backend.
- Linux host memory samples read current RSS and its high-water mark from one
  `/proc/self/status` snapshot (`procfs_status`); the approximate Linux high-water
  mark is no longer reported as a phase peak upper bound. Live-array device memory
  is counted through each requested PJRT client and attributed by actual device,
  so CPU samples in an accelerator process no longer mix in GPU buffers.
- NVIDIA CUDA is identified from the loaded JAX runtime, so CUDA clients reporting
  the generic `"gpu"` platform are admitted and ROCm devices are no longer admitted
  to CUDA-only routes (accelerated MACE coupling, CUDA sparse QR, Spineax cuDSS,
  Pallas spatial kernels). Discovered resource inventories now report the device
  vendor, so vendor-constrained resource requests can match real accelerators.
- Accelerated MACE coupling admits the explicit CUDA architecture set {9.0, 12.0}
  instead of every compute capability at or above 9.0.
- Compiled Pallas spatial norms and pair accelerations pad coordinates and blocks
  to powers of two, so three-dimensional Morton queries, radius relations, particle
  neighborhoods, and the particle-FMM near field compile on GPUs. Complete compiled
  `UniformFMMPlan` evaluation (fields, signed strength refreshes, strength JVP/VJP,
  and reverse-mode position/mass derivatives) is regression-tested on CUDA in
  float32 and float64 against the JAX backend and direct references.
- AmgX: the default policy uses an aggregation selector the provider registers;
  float32 systems are promoted at the pyamgx double-precision boundary; provider
  iteration counts and status reach the result and set failure status; refreshed
  and released hierarchies no longer free native pools still used by live ones;
  capabilities no longer claim JAX transformations.
- Lattice kernel providers share one links-and-geometry contract: gauge action and
  force take canonical links, explicit block geometry/boundary flags, and owned
  output masks instead of precomputed plaquettes and staples (native provider and
  distributed QCD consumers migrated). `create_lattice_provider()` constructs
  executable PyQUDA (CUDA; gauge action/force and Wilson/clover Dirac actions,
  adjoints, and blocks; DLPack interchange eagerly, host-staged under `jit`), GPT/Grid
  (CPU; the same operations in complex64/complex128), and Qlat (CPU; complex128
  gauge action/force only, since Qlat exposes no Wilson Dirac primitive) adapters.
  Availability reports an external provider only when its adapter can execute,
  and PyQUDA no longer claims operation-specific JVPs.
- `Mpi4JaxCollectiveProvider(gpu_direct=...)` must agree with the process-global
  `MPI4JAX_USE_CUDA_MPI` setting, and CUDA-direct transport requires CUDA-aware MPI;
  the transport route is part of `provider_id`. Two-rank GPU collectives are
  qualified for both device-buffer (CUDA-aware OpenMPI) and host-staged routes;
  device-buffer dispatch is not a CUDA IPC or GPUDirect RDMA claim.
- `FunctionalPrecisionPolicy` evidence no longer reports unobserved compute and
  accumulation dtypes.
- Resolving `phydrax.atomistic.interchange.NativeASECalculator` or
  `NativeASECalculatorPlan` without ASE installed raises `ImportError`, like other
  optional-provider exports, instead of the conversion-boundary `AdapterError`.
- Exact first-order Hermitian matrix-function and isotropic spectral-map
  derivatives at repeated spectra; differentiable cardiovascular inverse growth
  and relativistic tetrad derivative evidence.
- Transposable `VectorLocalRootPlan` implicit derivatives and actual Newton-update
  counts; preserved constant auxiliary arrays, float0-safe sensitivities, and
  rematerialized prepared linearizations.
- Drucker–Prager confinement/dilation signs and p–q coefficients, and
  repeated-spectrum J2, Drucker–Prager, and fracture tangents.
- Viscous FLIP incremental pressure correction, cancellation-aware backward-error
  scaling, and viscosity-independent physical pressure support.
- Strict dtype/rank promotion in Newton initialization, analytic sphere queries,
  Morton addressing, FEM simplex facet frames/parameterization, and neo-Hookean tangents.
- Tolerance-admitted roundoff-negative eigenvalues of PSD inputs again yield finite
  `hermitian_sqrt` values while derivative certification stays invalid at singular
  spectra; AT2 split tangents at mixed-sign confluent strains are uncertified.
- Drucker–Prager rejects negative plastic history and misshaped histories; Drucker–
  Prager, J2, and Modified Cam-Clay certify algorithmic tangents only on strict
  scale-relative return branches.
- μ(I) MPM history is the 15-entry relative-deformation form (packed elastic
  metric and previous total deformation), avoiding O(γ⁴) plastic-metric conditioning
  in long steady shear; adds stress-consistent prestress initialization.
- Frozen-geometry axisymmetric B-bar routes carry no position derivatives; split
  MPM predictors account nodal-force and stress-increment work in the energy ledger
  and fold grid-constraint failures into their status.
- Double-point MPM rejects pressure components without a datum
  (`pressure_datum_supported`), solves the mixed pressure with symmetry-certified
  MINRES, and reports `PREDICTOR_FAILED` separately from material failure.
- Monolithic contact promotes accepted FEM material trials and participant
  counters at commit; potential-merit line searches require descent; domain-invalid
  trials report recoverable domain failure; CCD fails closed on degenerate
  primitives; affine-body inversion margins scale with reference volume; empty
  sweep-and-prune primitive sets return complete empty candidate evidence.
- Viscous FLIP refuses embedded solid geometry at compilation until cut-cell
  viscous wall constraints are supported.
- MPM–grain level-set damping cannot produce tensile forces; Gidaspow and
  Huilin–Gidaspow Reynolds caps cover every contributing fit; volume-fraction
  immersed-boundary coupling rejects runtime DEM mass inconsistent with the
  declared solid density and scaled shape volume.
- Strict int/bool promotion in prepared root refresh and explicit reactive-insertion
  attempt-index dtype.
- Exact integer powers in finite-difference, semidiscrete, and spectral PDE
  evaluators lower through one native integer-power path, so JVPs at a zero state
  are finite and exact (including complex spectral states and exponent zero);
  non-integer exponents keep their previous lowering.
- Strict dtype and rank promotion: `Linear` broadcasts random-weight-factorization
  scales and biases explicitly over batched inputs; finite-volume scalar and
  cell-diagonal diffusion coefficients expand to tensors with explicit cell axes;
  the Fourier/sine/cosine modal derivative multiplier carries its wavenumber
  scale in the coefficient dtype. Numerical values are unchanged.
- Bounded `AntiAliasedConvND` (and therefore bounded CNO/UNO) extends only field
  values oddly for `"dirichlet_sine"` axes; source masks and physical quadrature
  reflect evenly instead of producing negative measure.
- Finite-element actions that consume several coefficients sharing one layout
  (for example SIPG diffusivity and Dirichlet data) execute again: workset
  signatures and kernel bindings now agree on the canonical set of coefficient
  layouts. Identities of actions without repeated layouts are unchanged.
- The API reference documents functions wrapped by `eqx.filter_custom_jvp` or
  `eqx.filter_custom_vjp` (such as `phydrax.nonlinear.implicit_root_output`) from
  their source definitions; forced inspection previously aliased them to a
  nonexistent Equinox member and failed the strict documentation build.
- `tools/incompressible_spectral_benchmarks.py` reads the periodic
  `advective_energy_rate` diagnostic instead of a nonexistent attribute that a
  type-checker suppression had hidden; the emitted invariant key is renamed
  accordingly.
- `resize_fourier_axis` converts its real transfer weights to the coefficient
  dtype explicitly, so Fourier resampling and padded dealiasing run under strict
  dtype promotion. Results, compiled argument bytes, and temporaries are unchanged.
- ETDRK-family fixed-step methods (plain, LES- and Courant-guarded, OU-forced,
  dynamic-LES production, distributed LES) extract the real part of the
  state-dtype time and step explicitly, so complex modal states no longer emit a
  `ComplexWarning`. Results and compiled storage are unchanged.
- `HeliumGasModel.initial_state` and `FiniteElementDiscretization.axis_dof_mask`
  no longer carry `checked` decorators whose static-only signatures enforced no
  input contract; their owners' shape, radius, and field-name validation is
  unchanged.
- Bordered block assembly now distinguishes resolved structural coupling from
  dimension-scaled floating-point JVP roundoff under an explicit, default-zero
  policy. It records maximum absolute/relative omitted coupling, the roundoff
  limit, exactness and acceptance. Resolved off-band coupling still refuses.
- `VectorLocalRootPlan.solve_with_diagnostics` can retain a terminal auxiliary
  PyTree from the same root-point residual evaluation while keeping Newton and
  implicit differentiation residual-only.
- Dense self-adjoint standard eigenproblems in an explicitly Euclidean pairing
  bypass identity-metric reduction/backsolves, reuse the native ascending order
  for a complete smallest-algebraic spectrum, and identify the density kernel
  with the spectral operator. Non-Euclidean/generalized routes retain metric
  preparation; all routes retain residual, orthogonality, normalization, status,
  resource, provenance and Fréchet derivative evidence.
- Composite least squares can consume an owner-supplied canonical
  `PreparedLinearization` at the current parameters and arguments. Dynamic
  provider arrays remain visible; changed compiler/PyTree preparation identities
  require fresh receipts. Default generic preparation is unchanged.
- Composite least-squares execution separates its native iterative recurrence
  from exact final-point evidence/result construction. The public solver composes
  both unchanged; qualification can compile the two lifecycle phases separately
  without host synchronization inside iterations or duplicating the final model
  in the recurrent executable.
- `GeneralizedGaussNewton` accepts an explicit native `MaterializationPolicy`
  for bounded exact current-point curvature. Damping trials reuse its matrix
  while preserving signed scalar Hessians, MINRES, Armijo, failure evidence,
  and physical derivative-work counts. The default remains matrix-free; the
  opted-in route has distinct provenance and intentionally changes operator,
  PyTree/compiler representation, and reduction order.
- Native block-factorization preconditioners retain only prepared pivot/Schur
  actions and form-required dynamic couplings, not unused Schur setup graphs.
  The user-approved action-only representation changes default/generated and
  whole-prepared/PyTree/runtime/persistence identities; old prepared field
  inventories require fresh current constructors rather than compatibility
  restores. Explicitly declared action IDs retain their existing meaning.
  Factor preparation, application order, scientific provenance, native failures,
  and properties are preserved; setup-only storage remains charged during
  preparation instead of as retained execution state.
- Distributed spectral execution now requires an explicit scientific owner, one
  `SpectralPrecisionPolicy`, and exact admitted payload shapes. Separate numerical,
  execution, and owner-bound plan identities cover transform semantics, ordered
  executable transpose stages, topology/layout, payload, and FFT resources. FFT
  arithmetic and reductions honor their declared precision roles and refuse
  unsupported active-JAX dtypes; topology availability is process-qualified, channel
  plans require Fourier--Chebyshev--Fourier, and rank-one slab plans are refused.
  FFT reports now own only logical transform storage/workspace/liveness and
  algorithmic collective traffic; LES, PSATD/PIC, and mixed-cosmology workflows and
  checkpoints own their own resources. LES admits only scalar/vector/tensor payloads,
  PSATD derives its exhaustive exact payload widths from configured callsites, and
  mixed cosmology admits scalar payloads. Exact LES and PSATD/PIC restarts retain
  execution identity, while topology-neutral mixed checkpoints bind owner plus
  numerical schema. The old raw dtype and caller-supplied FFT
  stage/checkpoint/closure-resource constructor arguments have been removed.
- Streamed deterministic and compensated reductions preserve reverse-mode
  curvature at valid zero events, and failed evaluations invalidate derivatives
  through message-only parameters and array-bearing callbacks. Callback leaves
  are included in cotangent admission.
- Graph message passing excludes masked padding receivers from numerical
  admission and does not consume unused global payloads.
- Runtime atomistic topology binds exact route and schedule content; image
  geometry follows its discovery lattice and refuses uncertified cell changes.
  Capacity retry preserves independent thermodynamic and other rejections.
- Distributed ownership validates logical row addresses and global epochs,
  honors replicated partition specifications, rejects incomplete stencils, and
  refuses checkpoint publication that would launder stale topology ownership.
- Source coupling imports refuse complex values before real conversion, and
  SU(2)/native symmetric-basis construction checks legality and workspace
  admission before allocating dense mathematical data.
- Provider conversion bounds irreps expansion and edge/image topology before
  construction or discovery. ASE commits cache identity only after successful
  preparation. IREE validates reflected input/output ABI and HAL element types
  before decoding buffers, including scalar inputs and frozen output contracts.
- Energy/force/stress loss uses the declared reduction precision under strict
  dtype promotion; force masks must explicitly match their Cartesian layout.
- Sparse grouped sums retain coordinate, parameter, and mixed derivatives for
  valid zero-valued events and cancelling seeded subtotals. Primal zero-event
  no-ops and uncollapsed compensated correction state are preserved; structural
  padding remains derivative-inert.
- Atomistic derivative failure poisoning preserves each carrier's precision
  under float64 energy accumulation and float32 coordinate differentiation.
  Image cell-key reductions retain their declared int32 address space under
  strict dtype promotion.
- Tabulated radial evaluation preserves the admitted one-sided derivative at
  the lower support bound instead of inheriting the half-slope of clipping.
- Accelerated MACE coupling executes every nonzero entry of the executed
  coefficient tables, including admitted imported residuals where the native
  coupling is zero: `MACEEdgeCouplingSpec` now takes the `O3TensorProduct` and
  lowers its `coefficient_support`, so kernel structure, coefficient counts,
  declared resources and `spec_id` change with the support (native supports
  keep their previous structure). Tables mutated outside their recorded
  support are refused in-graph instead of truncated. Multi-slot tangents of the
  receiver, source and coefficient kernels stream every slot's lane events
  through one seeded accumulator, so compensated mixed derivatives keep
  cancelling residuals instead of collapsing per-slot subtotals; seeded
  tangent binds transpose and coefficient partials keep each program's
  correction.
- MACE validation, preparation publication, and radial table freshness rebuild
  every executed fixed Bessel, cutoff, Agnesi, harmonic, ZBL, and coupling
  field from the stored arrays instead of trusting recorded identities, so a
  changed prefactor or ZBL exponent is refused. Float32 Bessel bases now
  identify their realized prefactor, which changes float32 radial and MACE
  architecture identities without an alias. Radial tables admit atom-type ID
  `0` and refuse out-of-domain species indices instead of wrapping or clipping
  them onto another species pair.
- IREE host inference reads owned outputs through the public HAL buffer
  protocol, avoiding the mapped-array reference leak in runtime 3.11.
- Native i-PI boundaries now convert row-stored cells, Bohr/Hartree units, and
  configurational virial explicitly; tensile stress is not a wire virial.
  Required unavailable virial is refused rather than replaced with zero.
- Atomistic training restarts publish the model and continuation as one atomic
  bundle with a digest receipt. Failed publication preserves the prior bundle;
  obsolete receipt-free directory layouts are refused.
- `PreparedLinearSolve` and `LinearSolveProvenance` validate Python, NumPy, and
  concrete JAX numeric versions on the host and keep them concrete inside
  traces, so default and other constant version metadata stage no host
  callbacks and prepared native solves export with `jax.export`. Invalid
  constant versions now raise `ValueError` at construction, including inside a
  trace; traced versions keep their runtime refusals with unchanged messages.
- Image neighborhood searches refuse a singular or non-finite runtime cell even
  when no particle is active, and charge `maximum_candidate_slots` before
  enumerating a radius- or condition-sized particle stencil. `PeriodicCell`
  enumerates the complete physical image stencil without an image-count quota.
  Wrap counts, route shifts, representation offsets
  and image-Verlet counts outside the symmetric int32 range now set the new
  scientific `ParticleImageRelationEvidence.representation_overflow` (or
  refuse at relation construction) instead of saturating or wrapping into a
  wrong translation. `ParticleImageNeighborhoodState` gains
  `reference_positions`, re-expressed with its routes and wrap counts by
  `with_representation_offsets`; array fingerprints of image neighborhood
  states and evidence change accordingly, without a compatibility alias.
- `SparseCoordinateOperator` with an empty route set preserves zero-dimensional and
  rectangular output shapes in forward, transpose, and adjoint actions, restoring
  relative-boundary cochain harmonic preprocessing and certificates.
- Frequency- and time-domain geophysical EM plans install their native
  preconditioner into a default solve policy whose `preconditioning` is `None`.
- Structured diffusion reshapes tensor-identity coefficients explicitly instead of
  relying on rank promotion.
- Implicit root derivative setups (`tangent_linear_setup`/`adjoint_linear_setup`)
  rebase coordinates only for incompatible state/residual spaces, like
  `linear_setup`, so sparse operators keep the canonical storage that sparse
  factorization preconditioner builders require in derivative solves.
- Linear-solve binding stops problem arrays while keeping host sparse topology and
  storage plans concrete, so jitted Newton solves with an explicit sparse Jacobian
  and a sparse-factorization preconditioner builder no longer report falsely
  changed relation routes.
- Prepared sparse factorizations support `solve(..., adjoint=True)`, sparse
  factor preconditioners expose `apply_adjoint`, and implicit Krylov cotangent
  solves use that transpose action instead of the primal action. Reverse-mode
  derivatives of factor-preconditioned GMRES solves on nonsymmetric operators no
  longer stagnate into fail-closed NaN; preconditioners without an adjoint and
  certified self-adjoint actions keep the prior behavior.
- Sparse LU, ILU, and incomplete-Cholesky preconditioner builders retain their
  host symbolic factorization plan in planned setups and refresh exactly that
  plan during numeric binding, so host-prepared templates bind operators whose
  topology and storage plans are traced (for example, a prepared plan passed to
  `eqx.filter_jit`); a genuinely changed route pattern still raises.
- Sparse factorization plans reject numeric dtype changes before allocation, so
  retained factor/preconditioner byte evidence cannot be bypassed by binding
  wider values; unmatched planned preconditioner content prepares afresh while
  matching corrupt payloads and changed routes still fail. Sparse LU also handles
  valid lower-triangular patterns whose upper update window is empty.
- Shortest-path host Dijkstra admits projected work and peak host bytes before
  entering `jax.pure_callback`, and source bounds are checked in the caller's
  original integer dtype before safe int32 narrowing. Fixed single-source roots
  and descendants no longer inherit irrelevant incoming-cycle margin; seismic
  travel-time results preserve field status, reachability, and Bellman/dual
  certificate evidence.
- Cartesian raster cell-field conversion qualifies exactly its two represented
  horizontal dimensions; absent, depth-positive-down, or otherwise unrelated
  vertical metadata no longer rejects a valid north/east pixel grid.
- Randomized shortest paths require mathematical linear differentiation,
  normalize arbitrary finite positive affinities in log space without row-sum
  overflow, refuse nested AD beyond their declared first-order implicit contract,
  and admit aggregate seed work plus peak/aggregate host-callback byte evidence
  before execution.

### Added
- Native `phydrax.config`: typed Python-first resolution of frozen configuration
  records (defaults, declared and native environment inputs, values, and
  data-only dotted overrides) with canonical content IDs and field origins;
  process-wide `configure` for runtime, logging, and provider settings with
  refusal of backend-bound changes after initialization and per-field evidence of
  partial application; thread-local numerical `context`; child-process
  `environment` projection; and backend-inert `snapshot`. Records persist with
  tagged union values, explicit nominal kinds, and enum name/value payloads, and
  restore losslessly; `FieldOrigin.environment_keys` names every contributing
  variable. Bootstrap timeouts project as `PHYDRAX_HEARTBEAT_TIMEOUT_SECONDS` and
  `PHYDRAX_INITIALIZATION_TIMEOUT_SECONDS`. `phydrax/_jax_config.py` is the sole
  JAX configuration owner, enforced by lint and an alias-aware static audit of
  sources, embedded scripts, and documentation fences.
- Reusable prepared Morton sources (`MortonSourcePlan`, `PreparedMortonSources`,
  `MortonSourceTransition`): one canonical sort serves any number of target
  batches and kNN, radius, and shell queries; `refresh` skips the sort when the
  previous order remains canonical.
- Exact BVH point queries on a capacity-fixed MEDIAN hierarchy built in JAX on the
  device (`BVHSourcePlan`, `PreparedBVHSources`, `BVHNeighborQueryPlan`,
  `BVHNeighborQueryResult`, `BVHNeighborQueryEvidence`, `BVHNeighborQueryStatus`),
  admissible for clustered and coincident clouds; periodic axes use exact but weak
  zero lower bounds.
- `phydrax.graph.query_neighbors`, `batched_knn_query_graph`, and
  `batched_knn_graph` accept BVH plans and prepared Morton/BVH source artifacts
  (unbatched or stacked) with their matching plan.
- `UniformFMMPlan.refresh_structure` and `UniformFMMStructureTransition`: certified
  geometry refit of the FMM topology with atomic rejection, rebuilding when the
  order changes, a retained far pair fails the opening criterion, or a cutoff plan
  moves.
- `MortonPlaneInteractionPlan.recheck` and an optional `frontier_widths` ladder for
  width-adaptive dual-tree refinement with order and refusal identical to
  full-width traversal.
- Streamed Cartesian FMM near and far execution through `phydrax.sparse`, and the
  Pallas leaf-pair fragment kernel `phydrax.backends.spatial_leaf_pair_fragment`
  with a JAX-reference custom JVP.
- `translation_route="rotation"` (`TranslationRoute3D`) for
  `LaplaceMultipolePlan3D`: native rotate-to-axis M2M/M2L/L2L through order 8 with
  exact axial and zero-shift derivatives.
- `StreamedRelationPlan.prepare(..., capacity_bounded=True)` for schedules whose
  static extents must not depend on concrete topology.
- Reusable linear-workspace `ChebyshevDifferentiationAction`, explicit
  `LondonSolvePolicy`, and synthetic PTV occlusion capacity controls.
- Exact refittable `SegmentBVH` with deterministic two-neighbor queries and
  explicit `auto`/`bvh`/`dense` execution and dense-workspace admission.
- Explicit bounded target chunking for direct layer potentials, retaining parallel
  defaults and reporting target policy and logical workspace evidence.
- Exact byte-admitted dense, action-scan, and checkpointed causal adjoints, with
  recurrent-NN and causal HMC policy forwarding and route evidence.
- Explicit bounded periodic DAE regularity probe batches with ordered certificates.
- Byte-admitted batched and low-memory reverse/checkpointed iLQR linearization
  policies with route provenance.
- Streaming inverse-residual certificates with bounded multi-RHS workspace,
  all-direction rank admission, and conservative condition bounds.
- Native certified banded and block-banded spectral/singular-value enclosures,
  condition bounds, and rank-threshold certificates without densification, with
  traceable convergence, interval-pivot, and attainable-rounding-floor evidence.
- Shared principal-Hencky multiplicative constitutive updates, prestress
  initialization (`PrestressedMaterialState`), and `FiniteStrainConstitutiveModel`
  FEM adaptation; Drucker–Prager apex, mean-tension cutoff, and corner returns.
- Canonical Mohr–Coulomb face/edge/apex returns with cohesion hardening and
  consistent tangents; objective hypoelastic NorSand with Lode dependence,
  prestress/OCR initialization, implicit returns, and attributed NorSand4AI
  dense-curve comparisons with explicit workbook-parity limitations.
- B-bar/F-bar explicit and implicit MPM locking control, separate physical and
  assumed deformation histories, prepared implicit residuals, and full-ring
  axisymmetric MPM with hoop forces, reflected B-splines, ring-weighted B-bar,
  and fixed ring-averaged uGIMP.
- MPM mechanical-load boundary quadrature and spring-free Lysmer–Kuhlemeyer
  absorption with transactional impulse/work/dissipation ledgers.
- Unified compliant DEM for spheres, clumps, superquadrics, convex and level-set
  shapes: tensor center-of-mass inertia, keyed component routes, atomic overflow
  refusal, common-point moments, physical half-area two-sided quadrature,
  per-area contact laws, certified posed signed-field queries, mass-property
  error evidence, stable-ID packing, and atomic force/moment-balanced MPM–grain contact.
- Eight interphase drag correlations with bulk/particle distinctions,
  superficial-Reynolds conventions, branch/admission/derivative evidence, and
  reactive-transaction rejection propagation.
- Differentiable μ(I) rheology with partial regularization and well-posedness
  diagnostics, bounded dense viscous FLIP, and finite-strain elastic–viscoplastic
  μ(I) MPM with disconnection resets, implicit derivatives, and relaxation evidence.
- Cartesian saturated double-point MPM/FLIP with frozen same-attempt predictor
  finalization, solid-assignment porosity, implicit drag, exact mixed pressure
  adjoints, phase masks, effective pore-pressure stress, and atomic rollback.
- Fixed-capacity volume-fraction immersed-boundary MAC/compliant-DEM coupling
  with certified cut-fraction enclosures, external-fluid force/torque/work
  ledgers, one-projection atomic steps, and a distinct candidate support tuple.
- Heterogeneous monolithic implicit contact with residual/JVP Newton–GMRES,
  FEM/MPM/IGA/rod participants, affine bodies, solution JVP/VJP sensitivities,
  CCD/domain step safety, atomic transactions, and paired potential/step-limit
  hooks in native nonlinear problems.
- Bounded geomechanics qualification campaigns with independent equation
  references, causal campaign evidence, full-solver Terzaghi, explicit gaps,
  and candidate-only (nonapproval) status.
- `phydrax.nonlinear.AitkenRelaxation` provides bounded Irons–Tuck relaxation for
  `FixedPointIteration` (and therefore native partitioned coupling) and for
  complete functional Schwarz sweeps, with safeguard retentions reported through
  `acceleration_restarts` and checkpointed relaxation history.
- `compile_finite_difference_residual` compiles stationary native
  finite-difference residuals with explicit equation-to-field targets, runtime
  Dirichlet elimination, field-identified reduced layouts, Jacobian/transpose
  actions, and exact affine `linear_system` construction.
- `CNO` and `UNO` accept `activation=None` and `use_bias=False`; with
  `coordinate_embedding=False` they are linear in input values for fixed masks
  and quadrature. Default configurations keep their recipe and artifact
  identities.
- Resolution-dependent spectral vanishing viscosity for isotropic periodic boxes:
  `SpectralVanishingViscosityPlan` prepares λ_n = −ε_K|k|^(2s)Q(|n|/m_K) with
  ε_K = εK^(1−2s), m_K = m₀K^θ and `tadmor_step` or `exponential_highpass` kernels.
  Prepared evidence reports the resolved scaling, active modes, maximum decay
  rate, scaling admissibility, and an explicit convergence nonclaim. Periodic
  incompressible flow (`compile_periodic_incompressible_flow(...,
  spectral_viscosity=...)`) and `BarotropicBetaPlane` integrate it exactly in the
  ETDRK diagonal, keep it separate from molecular viscosity in stage rates,
  diagnostics, budgets and turbulence statistics, and refuse it with LES closures.
  When it is absent, compilation, linear-operator, nonlinear, drift, bundle, and
  method identities are unchanged; turbulence-statistics identities change (see
  Changed).
- `CourantGuardedETDRKMethod` and `PeriodicAdvectiveCourantRestriction` reject
  ETDRK4 DNS steps above a declared Courant number (at most 2√2/π, the frozen
  uniform-advection RK4 reference) without claiming nonlinear stability.
  Production accepts it; OU and constant-power adapter forcing refuse it.
- Exact periodic increment moments: second-order moments at every lattice
  displacement, sphere/ball-averaged radial moments from prepared Bessel kernels,
  longitudinal-cube and energy-flux third moments from degree-2 dealiased
  cross-spectra, and a bounded native-grid estimator for general orders.
- `PeriodicPowerLawFieldPlan` samples Hermitian power-law Fourier fields
  (normal or uniform laws, complex-exponential or tensor-trigonometric bases,
  optional Leray projection) with member-addressed randomness and exact nested
  retained-band restriction via `RetainedBandRestrictionPlan`, a prepared
  jit-safe gather owner.
- Periodic flow initial measures (Taylor–Green, displaced shear layers, vortex
  patch, piecewise-constant vorticity, mollified sinusoidal vortex sheet,
  power-law velocity) with explicit mean neutralization, projection and
  quadrature evidence, planar 3D embedding with resolution-independent coupling
  identity, `restrict_periodic_flow_initial_state`, and strict
  `PeriodicLerayProjector.velocity_from_vorticity`/`vorticity_from_velocity`.
- `FixedStepEnsemblePlan` executes padded member chunks of one fixed-step problem
  under a single compiled program with per-member status, weighted reductions,
  and compiler-memory admission covering unpadding and evidence.
- `phydrax.execution.MemoryBudgetError` is the typed refusal for work whose
  admitted bytes exceed a declared cap; the new statistical-flow owners raise it.
- Coupled-ensemble evidence for statistical solutions: identity-bound
  `PeriodicFlowEnsembleResult` campaigns, componentwise empirical Wasserstein
  diagnostics, sliced joint-marginal distances, paired coupling upper bounds,
  jackknifed structure-function scaling evidence, the
  `periodic-spectral-vanishing-viscosity` and `periodic-statistical-solution`
  qualification routes, a leakage-safe `periodic_flow_operator_dataset`
  adapter, and the statistical incompressible-flow guide.
- `phydrax.graph.EffectiveResistancePlan`: grounded-solve effective resistance
  between fixed query nodes of canonical undirected conductance graphs (parallel
  conductors allowed). Each connected component is grounded at its minimum-index
  root, so the reduced system is SPD by construction; cross-component pairs are
  `+inf` with `connected=False`; invalid conductances branch to
  `INVALID_CONDUCTANCE` without solving a substituted system. Prepared native PCG
  templates are refreshed per call; RHS blocks use the stricter logical primal or
  derivative byte estimate, with retained output and disaggregated evidence.
  Compiler/XLA temporaries remain post-lowering benchmark evidence rather than a
  planning guarantee. Per-column solve evidence is retained, and gradients with
  respect to conductances use the native implicit solve.
- `phydrax.graph.SketchedEffectiveResistancePlan`: Spielman--Srivastava
  Rademacher resistance embeddings with a caller-chosen sketch dimension,
  row-addressed typed-key signs (block-size invariant), the same grounding,
  component, conductance, and byte-budget contracts.
- `phydrax.discretization.finite_volume.StructuredFaceConductancePlan`: two-point
  face conductances `k_face * A / d` over the active cells of a structured grid as a
  canonical edge relation; coefficients are conductivity integrated over omitted
  dimensions (sheet conductance in 2-D), isotropic or per-axis diagonal.
- `phydrax.interchange.geospatial_cell_field` and `GeospatialCellField`: qualified
  pixel-registered Cartesian rasters become increasing-coordinate tensor grids with
  validity masks and exact raster/tensor reorientation.
- `phydrax.combinatorial.ShortestPathFieldPlan`: multi-source nonnegative-cost
  distance fields with an acyclic minimum-hop predecessor forest, inherited path
  margins, Bellman/dual/tightness certificates, and a forest adjoint returning a
  deterministic Clarke subgradient at ties. Methods are an explicit host Dijkstra
  provider (`jax.pure_callback`, recorded host synchronization, with work and peak
  host-byte admission) and a work-budgeted device relaxation reference.
- `phydrax.graph.RandomizedShortestPathPlan`: directed randomized-shortest-path
  free energies, expected costs, and their symmetrized distances between fixed
  query nodes. Each absorbing target solves the soft Bellman equation for the free
  energy with native Newton (Jacobian = transient generator of the optimal walk)
  instead of a partition-function linear system, so accuracy holds across
  hundreds of decades of path weight; small temperatures use an exact
  `log1p`/`expm1` row form. Newton starts from the minimum of the augmented
  shortest path and the Jensen hitting-cost bound (both provable upper bounds),
  and one exact Newton correction at the root carries first-order implicit
  derivatives with respect to affinities, costs, and inverse temperature under a
  mathematical linear policy. `maximum_derivative_order=1` is immutable evidence;
  nested AD fails closed instead of returning an incomplete Hessian. Unreachable
  pairs are `+inf`, failed targets NaN with per-target nonlinear and linear
  evidence, and inadmissible inputs never enter a solve.
- Source ledger records the inspected landscape-connectivity reference.
  `benchmarks/rsp_free_energy_gate.py` positively qualifies the shipped route
  (90-digit references with exact normalization, Jacobian conditioning, limits,
  grid scaling, differentiation) and retains the naive, augmented-potential, and
  physical-cost-scaled partition-function routes as negative controls: they fail
  through conditioning or normwise loss of underflowing partition values.
- Retained effective-resistance, shortest-path, and RSP benchmark records carry
  canonical source/build, exact-driver, and evidence-field identities plus their
  complete invocation, import-resolution, environment, policy, provider, and
  resource configuration; shortest-path scaling writes finite JSON atomically in
  canonical workload order.
- Prepared bounded streamed relation execution, seeded reductions, fragment
  replay, receiver epilogues, resource admission, and failure evidence. PaiNN,
  NequIP, selected graph operators, and meshfree constitutive/conservation
  consumers use the same canonical owner.
- Multi-image periodic atomistic routes, nonzero self images, triclinic and
  partial periodicity, certified Verlet reuse under wrapping and cell
  deformation, and transactional same-attempt capacity replacement.
- General real O(3) representations and tensor-product paths, sparse symmetric
  product graphs, exact Bessel/cutoff radial execution, and distinct qualified
  tabulated radial preparation. Cartesian low-degree consumers retain their
  declared semantics; new coupling/preparation identities are canonical.
- Native standard MACE construction and training, invariant single-interaction
  readouts, source-faithful residual/density/head/scale/ZBL handling, and one
  fixed-topology energy/force/stress derivative boundary. Stress conventions
  distinguish full periodic volume from partial-PBC embedding volume.
- Trusted, bounded source conversion and pickle-free native model artifacts
  with registered scientific reconstruction. Safe state-dict storage metadata
  is checked before provider allocation; trusted full-object checkpoints
  require explicit trust and are not memory or security sandboxes.
- Owner-local multilayer MACE with intermediate feature halos and reverse
  force/cell returns, migration/restart, architecture-specialized Pallas Mosaic
  GPU coupling and admitted mixed derivatives, and explicit unsupported-target
  refusal. CPU interpretation and forced-device proofs do not qualify GPU or
  multi-host performance.
- Native ASE calculation, periodic E/F/S dynamics, i-PI inference, and frozen
  native-JAX IREE export with lifecycle certificate/status refusal. Double
  precision host export admits an explicit system-library executable format.
  Capability profiles remain unreleased candidates; checkpoint licenses and
  independent release authorization remain separate prerequisites.
- `phydrax.typing.checked` checks a function's annotated arguments against their
  input contracts: nominal runtime classes, callables, and Phydrax tensor and
  metadata forms, in declaration order and one dimension `Scope` per call, after
  Python's own binding errors. Selectors, conversion inputs, scalars,
  containers, and protocols stay static-only and remain with their owner;
  values are forwarded unchanged and returns are not checked. Constructors and
  methods across the package now declare argument kinds once in their
  signatures instead of restating them in `isinstance` guards; module-level
  scientific functions keep their guards because their code is
  content-addressed. Argument-kind errors now name the function and argument
  and are raised before the body's own validation.
  `tools/audit_contract_candidates.py --signatures` reports guards that a
  checked signature has made redundant.
  The weak signature registry releases discarded dynamic owner types and
  wrapped functions instead of retaining them through cached plans.
- Meshfree examples use the canonical public discretization, coupling, and
  metric facades rather than private implementation imports.
- `PosteriorProblem` retains numerical state in prediction, observation-variance,
  observation-sampling, and Gauss–Newton residual callbacks as dynamic PyTree
  leaves. Array-bearing bound methods no longer trigger a static-array warning,
  and updated callback data remains visible under compiled evaluation and
  differentiation.
  This corrects the callback PyTree partition and intentionally changes the
  whole-problem numeric fingerprint, including problems whose optional callbacks
  are `None`; prior whole-problem fingerprints are not compatibility aliases.
- Native single-device complex128 projector quantum Monte Carlo: packed rank-free
  configuration addresses, prepared sparse outgoing columns, probability-corrected
  raw-route sampling, adaptive semistochastic application, and complete signed
  annihilation before late threshold compression.
- Frozen positive guide similarities with original physical metrics, joint
  correlated projected/replica ratios with denominator refusal, explicit
  finite-history population-control assumptions, and transactional checkpoint,
  continuation, and same-draw resource-only replay. These bounded candidate
  workflows are not generic sign-cure or unbiased stationary-energy claims.
- Native compact multiword key grouping and seeded deterministic/compensated
  signed reduction, preserving existing scalar consumers; explicit lifecycle
  archive limits support the complete retained projector statistical records.
- Certified native Taylor derivative contractions: normalized multi-input curves,
  exact integer-partition and signed-binomial certificates, bounded deterministic
  and prime-based planning, shared schedules, live parameter/direction gradients,
  nominal result contracts, and explicit regularity/resource/precision refusal.
- Ordered derivative paths and native whole-path ownership through pointwise
  binding; high-order deterministic/randomized PDE compilation, compact signed
  term populations, bounded heterogeneous dispatch, and Gaussian bilaplacian
  realizations without dense derivative tensors or probe-by-coordinate storage.
- Sampling-design evidence through randomized residual/moment objectives:
  finite-population correction, exact singleton handling, unknown uncertainty,
  valid independent-group products, and refusal of biased adaptive/self-fitted
  integration laws in unbiased loss modes. Existing deterministic defaults and
  native HVP/probe streams remain unchanged.
- Runnable high-order solver example and capacity-controlled, phase-separated
  contraction/PDE benchmark drivers with compiler and logical-memory evidence.
- First-class enforced periodic constraints. `phydrax.domain.PeriodicIdentification`
  glues the lower (source) and upper (target) faces of one Cartesian coordinate;
  `physical_boundary` returns the unidentified faces as exact
  `CoordinateFace`/`FixedStart`/`FixedEnd` components, and `CoordinateFace(axis,
  side)` selects exact Cartesian faces with exact mass, normals, tangential
  coordinate grids, reduced fixed quadrature (point value on zero-dimensional
  faces), and transfinite-interpolation Dirichlet walls.
  `phydrax.conditions.Periodic` states
  one transported trace relation `T[u](upper) - Gamma S[u](lower) = g` (periodic,
  antiperiodic, Bloch, affine jump, coordinate jets, or `JetAction` fluxes) as a
  soft residual or a certified linear condition.
  `phydrax.enforcement.prepare_periodic_projection` realizes the declarations
  through an explicit route: `"analytic"` (continuum equality of every declared
  jet through an exact centered Bernoulli endpoint lift), `"coefficient"`
  (equality in a supplied finite linear representation via
  `CoefficientElimination`, with exact `periodic_trace_row` spectral seam rows),
  or `"construction"` (structural periodicity of a model carrying a
  `PeriodicInputCertificate`). Evidence reports route, scope, endpoint rank and
  conditioning, required derivative regularity, bounded endpoint work, and the
  wall/initial contracts the compiled projection preserves. Finite observations
  (`InteriorAnchors`) on a periodic field are refused rather than claimed
  preserved; the seam is never matched by sampled endpoint collocation.
- `RealizationAdmission` and `AbstractFieldRealization.admission`: every field
  realization publishes its read, write, established, and preserved sets; the
  enforcement compiler refuses compositions that may break a periodic seam.
- `examples/enforced_periodic_constraints.py` and the phase-separated
  `benchmarks/periodic_enforcement.py` campaign.
- Prepared meshfree approximation in `phydrax.discretization.meshfree`: bounded
  certified neighborhoods, batched GMLS/PHS-RBF-FD, enforced stencil admission,
  sparse point-cloud elliptic solves, explicit hyperviscosity, and native
  meshfree Galerkin hierarchy preparation.
- Conservative graph metric preparation, intrinsic surface approximation,
  extensive moving-surface IMEX execution, tangential shifting, deterministic
  resampling, measured conservative/positive epoch transfers, capacity maps,
  and native bulk–surface exchange publication.
- Declared meshfree point transfers (`PointTransferPlan`, `PointTransferRequest`):
  conservative-signed, conservative-positive, and joint
  conservative/constant/moment routes (optionally nonnegative) solved as minimum
  changes with native `MinimumNormProblem` or sparse conic programs, with host
  audits, measure-obstruction witnesses, certified left-null/Farkas
  infeasibility, and unresolved-provider status. Signed requests eliminate each
  target's constant/moment rows exactly (native batched pseudoinverse) so the
  Krylov solve carries only conservation rows; evidence reports the Lebesgue
  constant, and `lebesgue_bound` refuses amplifying transfers
  (`AMPLIFICATION_EXCEEDED`); `linear_policy`/`conic_policy` pass through
  `from_stencils`. `SurfaceTransferPlan` now only prepares tangent-frame moments
  and takes a `PointTransferRequest`; `SurfaceTransferMode`,
  `SurfaceTransferEvidence`, and `PreparedSurfaceTransfer` are removed in favor
  of `PreparedPointTransfer`.
- Meshfree epoch transactions (`stage_meshfree_epoch`, `commit_meshfree_epoch`)
  over `phx.lifecycle` compositions: every epoch-bound artifact is reprepared and
  every live history remapped by its own route, or the source composition is
  returned unchanged. `surface_event_epoch` consumes committed multiregion
  split/merge/pinch lineage; `SurfaceResamplingResult` records sample lineage
  (`source_indices`, `inserted_probes`, `removed_sources`) instead of counts.
- Support-epoch restart from a fresh process: an `ArtifactCheckpointStore`
  restore through a migration relation commits a `CheckpointMigrationRecord`
  (receipt plus transported source state, i.e. the held epoch anchor) with its
  `restart-lineage` snapshot and carries it in every later snapshot;
  `migration_lineage()` reads it unbound and `terminal_record` exposes the
  committed terminal. `resume_support_epochs` replays the lineage from epoch 0
  (refusing a mismatched inventory with `StaleRuntimeCheckpointError`) and
  returns the current `SupportEpochChain`. `examples/meshfree_production_epochs.py`
  is a killable multi-epoch driver.
- `TopologyEpochTransition.pullback` (coordinate dual) and `adjoint` (Hilbert)
  replace `transpose`; results report `value_derivative_available` for values
  through the frozen transfer.
- Mixed-method meshfree coupling: `PointBoundaryCharts` (2-D chart boundary
  authority with exact-transpose value traces), `MeshfreeTraceComponent` and
  `MeshfreeBoundaryTrace` (chart-authorized coupling boundaries of point Poisson
  and block-system owners, including traction-ghost owners with per-component
  cloud and ghost blocks; measure-scaled residual-reaction conormal flux;
  scalar/vector law certificates and flux observations evaluate reactions at
  the complete owner state, retaining cross-component columns and adjoints),
  block fields and nonlinear `MeshfreeReaction` on `MeshfreeComponent`,
  `FiniteVolumeComponent`/`FiniteVolumeCapacity`, and `VectorTransmissionLaw`,
  `VectorTransmissionSide`, `VectorTransmissionCertificate`,
  `VectorTransmissionEvidence`, and `VectorInterfaceResultants` (per-component
  mortar, traction balance, interface force and dual-pairing power).
  `CoupledTransientSolution.derivative_valid` admits derivatives only at an
  accepted solution. BREAKING: `SurfaceExchangeLaw(bulk, surface, query,
  surface_component, normals, flux, *, deposition)` takes measures from the
  surface component; `relocate_at_epoch`, `SurfaceDeposition`, and
  `SurfaceEpochRelocation` are added.
- Certified local constitutive edge laws, feature-coverage evidence, MODEL-bound
  implicit nonlinear solves/training, and phase-separated meshfree qualification
  drivers. Numerical implementation and scientific release remain distinct;
  meshfree profiles are unreleased candidates.
- Separate fluid–structure energy qualification on the unchanged manufactured
  problem at 578/968/1250/2178 total cloud points. The coarse-grid cancellation
  and failed coarse campaign remain recorded; no order threshold or resource
  limit is relaxed. The 3-D adaptive equal-work failure and unavailable hardware,
  derivative-certificate resources, independent review, and release gates remain
  explicit qualification boundaries.
- Moving-surface examples retain cochain, measure, and reference-coordinate
  arrays as dynamic callable leaves and use a stable compiled step with dynamic
  numerical step sizes. Their callback PyTrees and operator/law/plan identities
  intentionally change; old prepared plans/checkpoints are not compatibility
  aliases. Benchmark derivatives reuse primal tracing, and per-method
  concentration errors use the evolved measures with native success and
  conservation evidence retained.
- Audit fixes bind rectangular rank certificates to complete numeric operator
  and pairing revisions, remove RHS-amplitude dependence from MINRES/Craig
  stopping evidence, distinguish finite-ball exclusion from global range
  incompatibility, and require resolved minimum-norm derivative actions.
  Dense-SVD solution derivatives use economy-factor actions rather than square
  complements or a materialized pseudoinverse merely for application.
- Weak meshfree trace owners retain integrated natural rows and volume
  capacity/reaction weights, publish verified two-sided floating modes, and keep
  the pressure gauge when component-owned traction is only tangential.
  Lagrangian projection binds current authoritative volumes; transactional
  pressure policies must return failure status.
- Motion and durable restart fixes reject unsupported normal-only authoritative
  charts, bind level-set gradient floors and complete epoch anchors to identity,
  retain the source runtime on refused remaps, admit lineage bytes before
  encoding, and transport every retained ownership-migrated output without
  changing event identity or delivery state. Array-bearing migration and
  projector restorers now keep their bound numerical state as dynamic leaves;
  relation/container PyTree fingerprints intentionally change.
- Benchmark/qualification evidence binds effective sweeps, transitive helper
  and oracle sources, and actual forced-child runtime identity. Partial
  measurements, reservations, and complete failures survive failed repeats;
  post-execution refusal stays distinct from pre-admission refusal. Adaptive
  reference extensions obey the declared point ceiling. Historical records keep
  their recorded source identities rather than being relabeled after this audit.
- Native bounded sparse row-rank profiles and projected coarse pseudoinverse
  preconditioning. Sparse homogeneous conic directions use an explicitly selected
  factorized or matrix-free Newton route and terminate against original-coordinate
  KKT/complementarity and certificate evidence.
- Clean meshfree API cutover: local stencil policies/functionals replace the old
  stencil wrapper, `PointDiffusionOperator` replaces dense dissipative matrices,
  and `PointCloudPoissonPlan` replaces the dense Poisson helper. Unused point
  conormal/distribution metadata and compatibility names are removed.
- Negative-offset positive transforms are refused when they cannot certify
  input-convex constitutive potentials.
- Native randomized leading SVD with explicit typed keys, refresh-addressed sketches
  and independent audits, bounded QR refinement, original-operator residuals,
  approximation/leading-subspace certificates, and global rank uncertainty.
- Compact first-order singular projector and retained-covariance responses, including
  repeated retained clusters, rectangular null complements, moving Hilbert metrics,
  and fixed-sketch randomized algorithm differentiation. Weighted PCA/POD,
  incremental covariance merges, and operator POD share the native owner.
- Operation-specific ML derivative admission with resolved numerical evidence.
  Stopped fit basis representatives remain independently trainable; projection
  responses and current-basis encoder/decoder behavior remain distinct.
- Shared correctness fixes retain native form/proxy identities in execution
  worksets and keep immutable spline-span route metadata off device/static array
  leaves.
- Workset identity retains bound recursive custom-JVP declarations without
  enumerating symbolic-zero masks, includes imported helper bindings, and
  rejects unowned custom-JVP subclass behavior.
- Native exterior calculus in `phydrax.exterior`: explicit form degree, twist, fiber,
  and proxy semantics; shared exterior algebra; de Rham integration, Whitney chains,
  induced boundary traces, numerical form products, and coefficient systems.
- Paired `HilbertComplex` and `ComplexMap` substrates, compound matrices with
  singular-minor derivatives, prepared Hodge decomposition, harmonic evidence,
  coordinate weak forms, mixed Hodge–Laplace recipes, and auxiliary-space solvers.
- Compatible finite-element form families and reconstruction, public spline complexes,
  Fourier and spherical complexes, and canonical AMR transfer evidence.
- Forms-aware PDE validation, serialization, tokens, and smooth/discrete lowering,
  with executable Hodge–Laplace, cavity, learned-Hodge, and solenoidal-field examples.
- Phase-separated exterior, cochain, FE, Maxwell, spectral, spline, MAC, and PIC
  benchmarks with compiler-memory and retained-state evidence.
- Nuclear-fuel performance application `phydrax.applications.nuclear_fuel`
  (`docs/guides_nuclear_fuel.md`, `docs/nuclear_fuel_sources.md`). The capability
  is candidate-unreleased: its verification is synthetic and numerical, and IFPE
  data rights and an independent locked evaluation remain release gates.
  - Rod model: UO₂ pellets in stress-relief-annealed Zircaloy-4 cladding under
    PWR conditions, as layered-radial or axisymmetric RZ finite elements, with
    finite-strain thermomechanics, frictionless or Coulomb pellet-cladding
    contact, mechanistic fission gas (intragranular diffusion, grain-face
    bubbles, grain growth, microcracking, HBS pore moments, passive Kr/Xe
    tracers), helium transport on spherical shells, communicating free volume
    and rod pressure, and cladding corrosion and hydrogen pickup.
  - Inputs: `PelletSpecification`, `CladdingSpecification`, `RodSpecification`,
    `FuelRodSpecification`, `IrradiationHistory`, and the coolant boundaries
    `PrescribedWallTemperature`, `SingleChannelCoolant`, and
    `CoupledChannelCoolant` (through
    `phydrax.applications.thermofluids.LiquidChannelHeatBalance`).
  - `FuelModelBundle` with a required `applicability`
    (`"strict-source-support"` or `"equation-reproduction"`) and closure records
    carrying their sources: `HeliumSource`, `RelocationHistory`,
    `BoreEmissivity`, `PlenumTemperatureClosure`, `EnergyDeposition`, and
    optional `CoulombFriction`. Strict source support refuses construction while
    the relocation-history and plenum-temperature closures have no source.
  - Workflow: `admit_fuel_rod`, `prepare_fuel_rod`, and `FuelRodSimulation` on
    the production runtime (exact history breakpoints, adaptive steps with
    retries, durable checkpoints, restart). `FuelRodResult` returns accepted
    states and one `FuelStepEvidence` per attempt (`FuelStepStatus`, solver,
    physics, and balance records, `FuelSourceSupport`).
    `FuelNumericalExecution` shares one compiled step across structurally
    identical rods.
  - Each step is partitioned implicit backward Euler: bounded fixed-point
    coupling of the gas and thermomechanical blocks, then endpoint
    certification of the scaled coupled residual with the gas recomputed at the
    endpoint, the same system the implicit sensitivities linearize.
  - Inference: `FuelObservationPlan` sensors, fixed-grid replay and forward
    sensitivities (`FuelSensitivityPlan`), calibration
    (`prepare_fuel_least_squares` with `FuelSignalJacobianActions` or a bounded
    `FuelDenseSignalJacobian`, and `prepare_fuel_posterior`), identifiability
    reports, and `FuelEnsemblePlan`.
  - Qualification: `nuclear_fuel_profiles`, `nuclear_fuel_execution_profile`,
    and the `nuclear-fuel.release-matrix` closure in `phydrax.qualification`;
    `tools/nuclear_fuel_qualification.py` runs the V1–V15 numerical cases with
    deliberate-fault detection and the supplemental `contact-coolant` case;
    `benchmarks/nuclear_fuel_performance.py` measures capacity scaling; the
    examples `nuclear_fuel_base_irradiation.py` and
    `nuclear_fuel_calibration.py` use synthetic inputs.
- `phydrax.linalg.MaterializationPolicy.require(entries, dtype)` refuses a dense
  allocation beyond the policy's entry or byte limit with
  `LinearCapabilityError`; `materialize`, bordered solves, and control
  linearization use it.
- `phydrax.nonlinear.fischer_burmeister_map(value, operator_value, bounds,
  derivative_policy=...)` evaluates the box Fischer–Burmeister complementarity
  residual used by the variational-inequality solvers.
- Native `phydrax.nonlinear.implicit_root_output` attaches coupled endpoint/output
  derivatives to an existing primal receipt without solving again or replacing
  its values. History and physical inputs remain active; forward/transpose native
  preparation is reused, and failed roots or derivative solves refuse explicitly.
- Native stored-linearization and callable-operator transformation boundaries
  use named dynamic applications so debug labeling does not stringify complete
  stored Jaxprs. One-tape, lazy-transpose, numerical/status/effect semantics
  remain; callback/compiler identities intentionally change and old executable
  templates are not reused.
- Native implicit-root shape preparation names its converted residual
  application instead of pretty-printing the complete Jaxpr for debug metadata.
  Original JAX shape/refusal, dynamic capture, auxiliary derivative, higher-order
  differentiation, and ordered-effect contracts remain unchanged.
- Native `FunctionLinearOperator` avoids duplicate conversion and shape tracing
  for an explicitly identical forward/transpose callable on one space owner.
  Distinct actions and space owners retain independent validation; dynamic
  captures, ordered application effects, and derivative semantics remain.
- Native generic operator block actions avoid size-one batching for a single
  coordinate column while preserving the column axis, fused routes,
  multicolumn execution, pairings, dynamic captures, and ordered effects.
- Native implicit linear derivative solves avoid singleton outer batching and
  full right-hand-side zero embedding for one independent lane. Canonical
  shapes, mathematical derivatives, preconditioning, tolerance/status/effect
  contracts, empty inputs, and multibatch/multicolumn routing remain.
- Learned atomistic deployment recipes/providers and conditioned finite-volume
  components explicitly freeze embedded models and reconstructions while keeping
  numerical arrays dynamic and existing revision, force/stress, and binding
  semantics intact.
- Public meshfree conservation problems expose the constitutive law's native
  parameter roles without selecting geometry, loads, boundary data, or binding
  declarations. Residual references and prepared execution templates remain
  explicitly fixed; declared runtime parameter coordinates are unchanged.
- Native `TruncatedNormal` supports broadcast batch parameters and per-member
  support validation so independent vector-leaf priors need no private density
  implementation.
- Shared substrate support for explicit cylindrical/spherical coordinate
  measures, axisymmetric mechanics, correlation validity, IAPWS liquid water,
  declared helium production, and conservative through-flow channel heat
  balances. Adaptive production step control retains its continuation state.
- Native retries expose one canonical `attempt_executed` mask and zero-mask
  unused capacity after the first success or terminal model failure. Per-attempt
  evidence, the selected refusal/acceptance receipt, and production-observer
  failures remain distinct; retries cannot turn a terminal exit into success.
  Nonzero retry capacity uses one numerical scan body including the first
  attempt, avoiding duplicate whole-model compiler graphs. Zero-capacity host
  execution, transactional state, native receipts, and ordered effects remain.
- Native compact banded bordered solves and bounded matrix-free local/block
  preconditioner preparation retain factor reuse, transpose/adjoint actions,
  derivative and failure evidence. Failed preparation cannot become successful
  merely because the right-hand side is zero.
- Guarded native differentiation preserves JAX's partial-evaluation cache
  identity and outlined call boundaries through rematerialization, nested
  batching, and ordered effects without evaluating refused physical branches.
- Native guarded calls delegate dead-code elimination to JAX's effect-preserving
  closed-call owner. Unused dynamic operands and saved derivative outputs can be
  pruned without hiding arrays, changing primitive identity, suppressing selected
  scientific errors, or discarding ordered effects when all outputs are unused.
- Native pure guard reference batching keeps declared shared numerical operands
  unmapped instead of broadcasting and reference-indexing every leaf. Mapped
  operands retain inactive-lane protection; shared-parameter derivatives, empty
  branches, selected scientific refusal, and ordered effects remain intact.
- Numerical interoperability across methods and pipelines
  (`docs/guides_numerical_interoperability.md`). Existing scientific owners
  stay authoritative; prepared bindings connect them.
  - Interface bindings: `phydrax.meshing.MeshInterfaceAttachment`
    (certified `GeometryAssociation` witness and B-Rep normal side),
    `MeshAssembly.require_attachment`, `GeometryAssociation.target_rows`,
    `SubdomainCover.revision`, and `phydrax.solver.coupling.InterfaceBinding`,
    `InterfaceEndpoint`, `InterfaceSource`, `PairedSupportAttachment`,
    `SheetViewAttachment`, `InterfaceIncidence`, `EmbeddedMeaning` for
    two-sided, junction, overlap and embedded incidences with revision,
    orientation and witness checks.
  - Prepared field queries and side actions: `PreparedFieldQuery`
    (`PreparedFieldReconstruction.prepare_query`), `PreparedTraceAction`,
    `PreparedFluxAction`, `SideActionDescriptor`, `SideGatherRoute`,
    `BoundaryImposition`, `PreparedNonlinearFaceTrace`, with providers for
    FE/SEM, explicit polygon H1, VEM (exact edge traces versus labeled
    projected interiors), IGA (`iga.prepare_isogeometric_field_reconstruction`,
    public-layout side traces), FD/SBP (`SBPGridNorm`, `SBPClosureEvidence`,
    `SBPNormKind`, `SBPNormLayout`), global spectral (`SpectralFaceRoute`),
    finite volumes (cell-average and face-state representations) and point
    clouds; boundary trace-space capabilities `BoundaryTraceSpaceCapability`
    and `CauchyTraceCapability` for 2-D/3-D scalar Galerkin, RWG and
    Buffa–Christiansen spaces.
  - Native 2-D Laplace Galerkin boundary operator on closed straight-panel
    polygons: `ClosedPolygonalCurve2D`, `prepare_scalar_laplace_galerkin_2d`
    (weak V and K, P1/DP0 trace spaces, exterior relation, per-class
    singular quadrature evidence), `prepare_exterior_laplace_dirichlet_2d`,
    `solve_exterior_laplace_dirichlet_2d`,
    `prepare_boundary_trace_projection_2d`.
  - Spatial coupled problems in `phydrax.solver.coupling`:
    `CoupledProblemPlan`, `prepare_coupled_problem`,
    `PreparedCoupledProblem`, `solve_coupled_problem`, `CoupledSolution`
    (original component residuals and interface defects certified; native,
    accepted and derivative validity reported separately);
    `VariationalComponent`, `GalerkinBoundaryComponent` (declared
    `far_field="bounded"|"decaying"`), `ReducedComponent`,
    `ScalarLaplaceFEMBEMComponent`, `ElasticityFEMBEMComponent`;
    `ScalarTransmissionLaw` with `MatchingElimination`, `MortarImposition`
    and `NitscheImposition` (certified trace-inverse constants via
    `certify_trace_inverse`, `CompiledFiniteElementProblem.prepare_pointwise_flux`
    and `certify_flux_stability`); `BoundaryIntegralTransmissionLaw`
    (bordered Johnson–Nédélec); `ConservativeFluxLaw`, `IntegralPortLaw`,
    `FieldTransferLaw`, `MonotoneInterfaceConductance`; exact 2-D common
    refinement `prepare_interface_quadrature`; coupled kernel detection
    through law-owned unknowns with `CoupledGauge`.
  - Spectral-element, virtual-element and boundary-element transmission in
    one coupled solve (`examples/sem_vem_bem_transmission.py`) with FE,
    polygon and IGA substitutions under the same law.
  - Parameters, observations and derivatives: `ParameterBinding`,
    `RuntimeInput`, `FieldPointObservation`, `FieldBoundaryObservation`,
    `FieldFluxObservation`, `PreparedCoupledProblem.bind_arguments` and
    `derivative_capability`, `phydrax.OwnerDerivativeCapability`; exact RHS,
    boundary-data and coefficient derivative routes for the 3-D scalar and
    elasticity FEM–BEM products and the 2-D exterior solve.
  - Temporal coupling: `CouplingMeasurement` inventory functionals,
    `CouplingTemporalConversion`, native participants
    `FixedStepCouplingParticipant`, `DAECouplingParticipant`,
    `SteadyResponseCouplingParticipant`, `PartitionedCouplingDeclaration`,
    `lower_partitioned_coupling`, `CouplingStatus.UNRELIABLE_ERROR_ESTIMATE`,
    `FixedPointProblem(evaluation_work=True)` and
    `NonlinearResult.evaluation_work`; host execution for FMI participants
    (`prepare_host_coupling`, `advance_host_coupling_window`,
    `solve_host_coupling`, FMI2 `FMICouplingBinding`,
    `FMICouplingParticipant`, `FMIVariableBinding`, `FMIUnit`,
    `fmi_unit_definition`).
  - Block coordinates and transient systems: `BlockSelection`,
    `CoordinateBlock`, `BlockRestrictionLinearOperator`,
    `BlockProlongationLinearOperator`, `MappedBlockLinearOperator`,
    `select_block_operator`, `assemble_block_operator`,
    `phydrax.solver.DAECoordinateAdapter`, exact static condensation and
    coupled transient problems.
  - Consumers: `prepare_coupled_transition`, `PreparedCoupledTransition`,
    `CoupledObservationPort`, `phydrax.stochastic.CoupledTransitionKernel`,
    `phydrax.optim.StateDesignComponentAdmission`.
  - Lifecycle: `phydrax.lifecycle` composition rebind transaction
    (`Composition`, `CompositionEntry`, `CompositionTransport`,
    `CompositionRebind`, `commit_composition_rebind`) with owner hooks for
    FE, FV, topology epochs, coupling, restart, distribution, training and
    worksets; `PreparedPlateauBorder.reprepare_after_events`,
    `multiregion_topology_epoch`.
  - Execution: bounded coupled lane worksets (`CoupledExecutionPolicy`,
    `PreparedCoupledExecution`, `LaneWorkset`, `LaneWorksetEstimate`);
    PIC capability records (`PICFieldSolverCapability`,
    `PICCapabilityRecord`, `PICFieldSolverCapabilities`),
    `pic_distribution_support`, `hand_off_pic_state`.
  - Declared implicit derivative route
    `LinearDerivativeSolvePolicy(route="primal-factors")`
    (`DerivativeSolveRoute`): tangent and adjoint solves reuse the primal
    DenseLU/DenseCholesky factors with residual acceptance; the default
    `"krylov"` route is unchanged.
  - Measurement noise: `restrict_observation_covariance`,
    `MeasurementNoiseModel`, `MeasurementWhitening`.
  - Qualification runner `tools/numerical_interoperability_qualification.py`
    and benchmark `benchmarks/numerical_interoperability.py`.
  - Examples: `numerical_interface_binding`, `prepared_field_observations`,
    `exterior_laplace_galerkin`, `coupled_scalar_regions`,
    `nitsche_transmission`, `sem_vem_bem_transmission`,
    `coupled_inverse_problem`, `coupled_learned_interface`,
    `mixed_method_time_coupling`, `named_block_dae`,
    `coupled_transient_fields`, `coupled_control`,
    `coupled_data_assimilation`, `coupled_rom_swap`,
    `hybrid_pinn_classical`, `adaptive_fe_fv_rebind`,
    `foam_junction_rebind`, `fmi_host_coupling`, `coupled_lane_worksets`,
    `pic_field_solver_substitution`, `pic_field_handoff`.
- Full-wave FEL `phydrax.applications.accelerator.fel.FELFullWavePlan`
  (`FELFullWaveBeam`, `FELFullWaveSeed`, `FELFullWaveTracks`,
  `FELFullWaveHuygens`, `FELFullWaveResult`, `FELFullWaveLedger`,
  `FELFullWaveEvidence`, `FELFullWaveFrameEvidence`, `FELFullWaveStatus`,
  `PreparedFELFullWave`): boosted-frame staggered PSATD PIC with a gather-only
  undulator, PML-open boost axis, a B5 antenna seed boosted onto the grid,
  A1 track radiation or boosted Huygens far fields, and a lab ledger of beam,
  grid-field, PML-escaped, and antenna-injected energy. Seeded small-signal
  gain matches `FELPlan` within 5 % (+3.6 %), spontaneous Huygens spectra match
  A1 times the track's spline deposit factor within 6 %, prebunched emission
  matches KMR within 3 % and scales as `(I J₁(a))²`, and the boosted run
  matches a lab-frame PIC run within 5 %. Example
  `examples/free_electron_laser_full_wave.py`, benchmark
  `benchmarks/fel_full_wave.py`.
- Cartesian PSATD drives the B5 `SampledPlaneCurrentAntennaPlan`:
  `SpectralMaxwellPlan(..., antennas=(...))` prepares each plan as
  `phydrax.solver.maxwell.spectral.PreparedSpectralPlaneAntenna`, electric
  and magnetic TFSF sheet currents (with the convective terms of a sheet
  moving along its normal) on a band-limited normal delta, flat to a quarter of
  the Nyquist wavenumber and empty above half of it. Declared sheet charges live
  in `SpectralMaxwellState.antenna_charge`/`antenna_magnetic_charge`;
  `SpectralMaxwellDiagnostics.antenna_work` is each antenna's work on the
  field. `BoostedFramePlan.boost_antenna` output now seeds boosted PSATD runs
  (stationary on the Galilean grid). The exact propagators
  (`exact_interval`, `window_integral`, `apply_source`) take a magnetic
  current, and `SpectralOperators.magnetic_charge_field` inverts `∇⁺·B`.
  Measured: one-way ratio below `1e-12`, antenna work equal to the injected
  energy to `3e-14`, β = −0.9 Doppler centroid within `6e-5`, Gaussian waist
  within `0.6%` and Gouy phase within `5e-3` rad, and a γ_b = 2 LWFA seeded by
  a boosted antenna within `0.3%` of the lab gain with no NCI rejection.
- Pinned external provider oracles for the radiation routes, placed next to
  the route each one checks. Each adapter builds its input deck from a Phydrax
  plan and runs a caller-pinned executable through `run_pinned_command` with
  byte-capped file artifacts. Output comes back in plan units through the
  plan's `ElectromagneticScaleContract`. Each result reports the provider
  version, executable and output digests, the license, and an `AdapterReport`
  of declared losses. Configurations outside the supported subset are refused
  before the provider runs.
  - SRW: `run_srw`, `srw_input`, `read_srw_output`, `SRWProvider`,
    `SRWFieldMapSource`, `SRWFieldRepresentation`, `SRWFieldSpectrum`, and
    `SRWSpectrumResult` (`phydrax.electromagnetics`). SRW computes
    single-electron spectra from A1 trajectories or X1a field maps, returned
    in the A1 convention.
  - UFGC and Symphony: `run_ufgc`, `ufgc_input`, `read_ufgc_output`,
    `UFGCProvider`, `UFGCCoefficients`, `UFGCResult`, `run_symphony`,
    `symphony_input`, `read_symphony_output`, `SymphonyProvider`,
    `SymphonyCoefficients`, and `SymphonyResult`. They compute C2 emission and
    absorption coefficients. Both codes are GPL, so each runs only through a
    pinned interpreter plus a digest-pinned library or module.
  - WarpX, Smilei, and PIConGPU (`phydrax.solver`): `PICOracleScenario`,
    `PICOracleCode`, `pic_oracle_case`, `PICOracleCase`, `PICOracleSpecies`,
    `PICOracleSpectralSolver`, `PICOracleFields`, `PICOracleResult`,
    `WarpXProvider`, `warpx_input`, `run_warpx`, `read_pic_oracle_openpmd`,
    `SmileiProvider`, `smilei_input`, `run_smilei`, `read_smilei_fields`,
    `PIConGPUProvider`, `picongpu_input`, `run_picongpu`, `PICOracleTrack`,
    `PICOracleTrackResult`, `run_warpx_track`, `read_pic_oracle_track`,
    `PICOracleLaser`, `PICOracleWakefieldCase`, `pic_oracle_wakefield_case`,
    `PICOracleModalFields`, `PICOracleWakefieldResult`,
    `warpx_preroll_steps`, `run_warpx_wakefield`, and `read_warpx_wakefield`.
    Each scenario is derived from the plan passed in:
    - `periodic-yee-plasma` (WarpX, Smilei, PIConGPU) and
      `periodic-psatd-plasma` (WarpX) come from the fully periodic
      `ElectromagneticPICPlan`.
    - `single-particle-radiation` (WarpX) takes one recorded particle in a
      uniform static external field. Its track enters through the openPMD
      particle reader as a `ChargedTrajectory` for A1.
    - `laser-wakefield-stage` (WarpX RZ PSATD) comes from the
      quasi-cylindrical P3 plan. Its mode-resolved fields enter through the
      openPMD `thetaMode` reader.

    WarpX and PIConGPU fields are imported through the openPMD mesh reader.
    PIConGPU runs through a pinned per-setup build driver.
  - Puffin: `run_puffin`, `puffin_input`, `read_puffin_power`,
    `PuffinProvider`, `PuffinGaussianSeed`, and `PuffinResult`
    (`phydrax.applications.accelerator.fel`). Puffin runs the 1-D
    unaveraged FEL against `FELTimeDependentPlan`.
  - elegant: `run_elegant_csr`, `elegant_csr_input`, `elegant_csr_bunch`,
    `ElegantCSRProvider`, and `ElegantCSRResult`
    (`phydrax.applications.accelerator`). elegant runs `CSRCSBEND`/`CSRDRIFT`
    tracking against the X4 1-D models.
  - Geant4 through geant4_pybind: `run_geant4_shower`,
    `geant4_shower_input`, `read_geant4_shower`, `Geant4ShowerResult`,
    `run_geant4_cherenkov`, `geant4_cherenkov_input`,
    `read_geant4_cherenkov`, `Geant4CherenkovResult`, `run_geant4_optical`,
    `geant4_optical_input`, `read_geant4_optical`, `Geant4OpticalResult`,
    `Geant4Provider`, and `Geant4ElectromagneticPhysics`
    (`phydrax.applications.detector`). Geant4 computes M1 shower depth
    profiles, M2 Cherenkov yield, cone, and polarization, and M2 transport of
    optical photons through planar polished UNIFIED stacks with absorption and
    Rayleigh scattering. In Geant4 11.4.p01 the in-plane polarization
    component changes sign at every dielectric crossing. The adapter reports
    this as a declared loss and does not correct it.

  New interchange catalog formats: `sdds` (binary elegant particle files,
  read and write), `puffin-integrated`, and `smilei-fields` (both read-only).
  openPMD `fileBased` series now accept the zero-padded `%0<N>T` iteration
  placeholder that WarpX and PIConGPU write; exactly one placeholder is
  required. The `thetaMode` mesh reader also accepts `axisLabels`
  `("z", "r")` (WarpX RZ) and transposes those records to `[mode, r, z]`.
  Every tiny reference output under `tests/data/providers/` was
  produced by the real provider, and its provenance is recorded next to it.
  Validated releases, licenses, and environment variables are listed in
  `docs/guides_charged_particle_radiation.md#external-provider-oracles`.
- Cross-route consistency release matrix for charged-particle radiation.
  `tests/integration/test_radiation_cross_route.py` compares independent
  routes on shared scenarios at two or more resolutions. Each tolerance is set
  from a measured error coefficient. The rows are: PIC-tracked electron
  through `PICTrackRecorder` and A1 against A1 on the exact helix (A1 ↔ P);
  one axisymmetric TM pulse on the cochain, Cartesian-PSATD, and
  quasi-cylindrical field solvers against the closed form (P1 ↔ P2 ↔ P3);
  nonlinear-Compton energy loss against classical Landau–Lifshitz as `χ → 0`
  (Q1 ↔ Q2); thermal cyclotron harmonic emissivity against Jüttner-averaged A1
  helices (C2 ↔ A1); and Cherenkov photon yield against the moving-charge
  Poynting flux over `ħω` (M2 ↔ B2). The A1 ↔ B1, B2 ↔ B4, X4 steady ↔
  retarded-mesh and X5 ↔ X6 rows reference their milestone tests. The new
  candidate profile `radiation.cross-route-release-matrix`
  (`phydrax.qualification`) names every row's test node IDs as required gates
  and depends on the member route profiles. New candidate profiles:
  `electromagnetics.cold-plasma-dielectric`, `accelerator.wake-impedance`,
  `accelerator.space-charge-igf`, and
  `optics.transport.optical-photon-transport`. The guide section is
  `docs/guides_charged_particle_radiation.md#cross-route-release-matrix`.
- Relativistic self-field initialization for electromagnetic PIC.
  `ElectromagneticPICPlan.initialize(..., self_fields="relativistic-per-species",
  drifts=None)` gives every species drifting along a grid axis (explicit drift or
  the mean velocity of its active particles) the lab-frame field of its
  rest-frame Coulomb field: `−∇·(ε(∇⊥ + γ⁻² ê∥∂∥)φ) = ρ` with the native PCG
  path, `E = −(∇⊥φ + γ⁻² ê∥∂∥φ)`, `B = d(βφ/c) = β × E/c`, superposed over
  species. New optional field-solver protocol `PICRelativisticSelfFields`
  (implemented by `CochainMaxwellPICFieldSolver`) returns
  `PICRelativisticFieldResult` with the Gauss residual and `|∇·B|` (zero by
  construction). A γ = 10 Gaussian bunch matches the boosted analytic field to
  1.8% at 32³ with `B = β × E/c` to 3.5%, and radiates 1.4% of the energy
  through surrounding planes that a static `B = 0` start radiates.
- Lorentz-boosted-frame PIC. `phydrax.solver.BoostedFramePlan(frame,
  lab_domain)` binds a pure boost `LorentzFrame` along one grid axis to a lab
  `phydrax.geometry.Box`: exact event, field, and proper-velocity transforms;
  `boost_particles` (lab-resting plasma becomes density `γ_b n` drifting at
  `−v_b`, beams get the velocity addition and a ballistic drift onto the
  boosted slice); `boost_external_field` (`BoostedExternalField`, gather-only,
  never deposited; a boosted static undulator is a sub-luminal magnetic-type
  field); `boost_antenna` (moving `SampledPlaneCurrentAntennaPlan`).
  `prepare(pic, *, snapshots, nci_...)` returns `PreparedBoostedFrame` over a
  Galilean (comoving with the boosted plasma) or standard
  `PreparedSpectralMaxwell`: lab vacuum fields (lasers) sampled on the initial
  slice and Gauss-projected, a mandatory high-`|k|` NCI guard that rejects
  steps, back-transformed lab field and particle snapshots
  (`BoostedSnapshotPlan`) in a bounded ring, lab-frame track conversion with
  per-lane lab times for trajectory radiation (`lab_trajectory`), boosted
  Huygens far fields relabeled into the lab only on standard grids with zero
  surface current in vacuum (`lab_far_field`), and a `"boosted-frame"` restart
  component. Refusals: rotated or oblique frames, non-comoving Galilean
  velocities, grids short of the contracted lab domain, unboosted external
  fields, recorders streaming boosted-frame radiation, non-vacuum media,
  overflowing snapshot rings, plasma on a standard grid, vacuum fields over
  particles. Qualification candidate `pic.boosted-frame`; example
  `examples/boosted_frame_lwfa.py`; benchmark `benchmarks/boosted_frame.py`.
- Open, dispersive, and magnetized self-consistent electromagnetic PIC.
  `CochainMaxwellPICFieldSolver` accepts bounded axes, CPML absorbers,
  PEC/PMC/impedance boundaries, and every linear passive medium (lossy
  conductors, Lorentz–Drude electric and magnetic poles, magnetized cold
  plasma); nonlinear or active media and an electrostatic permittivity that
  differs from the medium's instantaneous response are refused. Grounded
  (Dirichlet) initialization puts the induced wall charge on the fixed
  vertices. New optional protocols `PICEnergyAccounting` (`PICFieldEnergy`
  split into electric, leapfrog-corrected magnetic, and medium energy plus the
  source-free loss power) and `PICOpenDomain` (periodic/bounded axes, box, and
  per-species wall inset of the spline stencil). `PICEnergyLedger` gains
  `material`, `dissipated` (trapezoidal conduction, pole damping, collision,
  impedance, and CPML loss), and `exited`; `ElectromagneticPICDiagnostics`
  gains `exit` (`PICExitLedger`: absorbed charge, mass, kinetic energy),
  `medium_charge`, and `charge_ledger_defect`;
  `ElectromagneticPICPlan.synchronized_energy` returns a `PICEnergySnapshot`
  at the state's integer time. `PICBoundaryKind.PERIODIC` marks periodic
  particle axes; particle faces are validated against the field box.
  `PreparedCompatibleMaxwell.leapfrog_energy` and `loss_power` (moved from the
  prescribed-charge runtime). Qualification candidate
  `pic.dispersive-self-consistent`; example
  `examples/dispersive_pic_cherenkov.py`.
- Quasi-cylindrical spectral PIC. `QuasiCylindricalMaxwellPlan` on a
  `phydrax.discretization.pic.QuasiCylindricalGrid` advances azimuthal modes
  `m = 0, …, M` whose circular components are transformed by
  `phydrax.discretization.SharedGridHankelPlan` (orders `m − 1, m, m + 1` on
  one k-grid from the zeros of `J_m`, pseudoinverse analysis with rank and
  residual evidence) into the Cartesian-equivalent spectrum, so the P2
  standard, Galilean, and averaged-Galilean PSATD propagators apply exactly
  (constant-J; `"update-with-rho"` or `"spectral-correction"`,
  `"vay-deposition"` refused). `AzimuthalTransferPlan` deposits and gathers
  modes with `e^{−imθ}` weights (×2 for `m > 0`), mirror folding, and
  near-axis-corrected volumes for shapes 1–3. The prepared solver is a PIC
  field solver with `PICSpectralSymbol`, `PICHuygensSampling` (closed
  cylinders, standard variant, no antennas), `PICWindowShift` along `z` with
  a spectral Gauss projection, `PICGalileanGrid`, `PICRestartState`, and
  `PICGaussProjection`; `RadialDampingPlan` absorbs in an outer radial layer
  without touching the divergences, and `QuasiCylindricalAntennaPlan` injects
  per-mode one-way sheet currents with declared sheet charges
  (`phydrax.optics.wave.pulse_envelope_quasi_cylindrical_antenna` builds it
  from a `PulseEnvelopeField`). `fbpic_laser_wakefield` runs a pinned
  external FBPIC interpreter (`FBPICProvider`) as a laser-wakefield oracle;
  the on-axis wake matches FBPIC 0.27.0 to 5% relative `L²`. Benchmark
  `benchmarks/quasi_cylindrical_pic.py`.
- Distributed explicit electromagnetic PIC and lifecycle restart.
  `DistributedPICFieldSolver(base, mesh, guard_cells=, particle_margin=,
  identity_tiles=)` runs the periodic 3-D cochain, reduced 1-D/2-D, or
  Cartesian PSATD solver over a static block decomposition of the leading grid
  axes on a one- to three-axis device mesh (slabs, pencils, blocks;
  `phydrax.discretization.pic.PICDomainDecomposition`) aligned with per-device
  particle slot blocks; per-device deposits are halo-accumulated axis by axis
  through one plane-level `DistributedHaloPlan` per decomposed axis (a uniform
  mean-current mode is summed), gathers read owned cells plus guards exchanged
  axis by axis (edge and corner guards included), and preparation refuses
  guards narrower than the transfer footprint or non-window-local deposits
  (the continuity-projected reduced 2-D current is not window-local).
  Global-FFT PSATD runs its slab or pencil transforms on the PIC mesh;
  local-guarded PSATD (Kirchen et al. 2020) runs per device with the plan's
  guard cells exchanged through the halo substrate and local finite-order
  transforms of each device's subdomains (Vay deposition or update-with-ρ),
  with `PreparedSpectralMaxwell.guard_truncation(dt)` as stencil-truncation
  evidence; `PreparedSpectralMaxwell.guarded_update`/`complete_advance` and
  `SpectralLocalUpdate` split the PSATD step into its device-local update and
  its evidence. It shares its base solver's identity, implements
  `PICGaussProjection` through its base, and reports `PICDistributedEvidence`
  (`distributed=True`, mesh shape, spectral guards; cochain Maxwell
  capabilities with `distributed` and `spatial_distribution`).
  `DistributedElectromagneticPICPlan` initializes with caller-order
  identities, installs a `DistributedPICExecutor`
  (`ElectromagneticPICPlan.executor`, a new `AbstractPICParticleExecutor`
  hook that also exchanges particles before the population stage;
  `ElectromagneticPICDiagnostics.exchange`), and migrates particles with their
  slot-aligned process state through fixed-capacity `ppermute` packets to every
  mesh neighbor including diagonals (`PICMigrationPlan`,
  `PICMigrationEvidence`, `PICSlotGroup`), rejecting the whole step on any
  packet, reach, or slot overflow (`PICRejectionReason.MIGRATION`).
  Creation-stage, population-stage, stateful, and charge-redistributing
  processes implement the new `PICDistributedProcess` protocol
  (`PICProcessStatePartition`, `PICProcessBank`) — the QED cascade with
  polarization, particle merging and splitting, field and impact ionization —
  and run per device; they allocate through `allocate_particles`
  (`PICProcessContext.allocator`, `AbstractPICParticleAllocator`), and the
  distributed `PICIdentityAllocator` gives created particles
  decomposition-independent identities without communication (per-call
  identity reservations striped by identity tile), so `N`-device cascades and
  resampling reproduce one-device identities, lineage, and counts bitwise. The
  ionization plans' `apply` gain an optional `allocator` keyword. The previous
  refusals of local-guarded PSATD and of creation, stateful, and
  charge-redistributing processes are removed. `PICRestartPlan` composes the
  per-component restart leaves (species with identities, field with absorber
  and material memory, boundary ledger, recorders, process states, field
  history, moving-window epoch, auxiliary `PICRestartState` owners) into a
  `PICRestartManifest` published and restored through lifecycle
  addressable-shard checkpoints: same-topology restarts continue bitwise; a
  different mesh repartitions particles, slot-aligned process state, and
  process banks exactly and is a `"tolerance"` restart admitted by
  `TopologyRestartPolicy`. Benchmark `benchmarks/pic_distributed.py` covers
  slabs, blocks, and local-guarded PSATD. Candidate qualification profile
  `pic.distributed`.
- Polarization- and spin-resolved strong-field QED. `QEDPolarizationModel`
  (`"unpolarized"`, `"photon-polarized"`, `"spin-and-photon-polarized"`) on
  `NonlinearComptonPlan` and `NonlinearBreitWheelerPlan` selects the Seipt–King
  LCFA rates in the spin-quantization-axis scheme: `QEDTable(..., polarization=
  "positive" | "negative")` (`QEDTablePolarization`) tabulates the polarized
  components whose average is the unpolarized table; `channel_spectrum` exposes
  the four spin/photon channels of each process; leptons carry identity-keyed
  rest-frame polarization vectors (`QEDSpinState`) with spin-flip sampling and
  the no-emission evolution, reproducing Sokolov–Ternov polarization
  (`8/(5√3)`); photons carry linear Stokes parameters rotated to the local
  field basis, weighting pair creation and evolving by vacuum dichroism, and
  pairs are created with sampled spins. `QEDCascadeState` gains `polarization`
  (`QEDPolarizationState`, `None` when unpolarized) with escaped Stokes
  histograms; `QEDCascadeProcess` gains `magnetic_moment_anomaly`
  (`ELECTRON_MAGNETIC_MOMENT_ANOMALY`, CODATA 2022), `polarization_reference`
  and `polarize`. `RelativisticPushPlan.precess` integrates
  Thomas–Bargmann–Michel–Telegdi precession consistently with the Boris, Vay
  and Higuera–Cary pushes. `PICProcessContext` gains `pusher`,
  `step_start_proper_velocity` and `grid_velocity`.
  `phydrax.special.synchrotron_h(x) = x K_{1/3}(x)`. `tools/qed_tables.py`
  builds and verifies all six tables. Qualification candidate
  `pic.polarized-qed`. The unpolarized model keeps its arithmetic, fingerprints
  and random streams; polarized tables, plans and processes carry their
  polarization in their fingerprints.
- Creation-stage PIC processes run on Galilean field grids: the refusal of a
  nonzero `PICGalileanGrid.grid_velocity` is lifted, and the QED cascade drifts
  its photons at `c k̂ − v_grid` in grid coordinates.
- Frequency-domain moving charges in media. `phydrax.electromagnetics`
  `UniformMotionFieldPlan` (with `UniformMotionMedium`, `UniformMotionField`,
  `UniformMotionEvidence`, `UniformMotionGeometry`) evaluates the exact
  `exp(-iωt)` field of a point (`K₀`, `K₁` of `sρ`) or line (`exp(−s|η|)`) charge
  in uniform motion through a homogeneous isotropic dispersive passive medium,
  with the passive branch `Im k_ρ ≥ 0` (outgoing `H⁽¹⁾` above the Cherenkov
  threshold, reversed phase in lossless negative-index media) and the radial
  spectral energy flux. `phydrax.solver.maxwell` `MaxwellMovingChargePlan`
  integrates `q v̂ exp(iωs/v)` exactly on Whitney edge and node forms (discrete
  continuity to roundoff; periodic paths require `ωL/v ∈ 2πℤ`), and
  `FrequencyMovingChargePlan` solves `SourceFormulation`
  `"total-field"`/`"scattered-field"` (analytic incident field of a declared
  homogeneous background; contrast and conductor surfaces radiate) with the
  Krylov or sparse-direct `FrequencyMaxwellOperator`, stretched coordinates, and
  `MaxwellBoundaryPlan` conductors, reporting `FrequencyMovingChargeEvidence`
  (branch, `γβλ` bound-field reach vs absorber clearance, continuity, source
  distance, open endpoints, convergence). `fourier_modal.MovingLineChargeSource`
  (Bloch wavevector `(ω/v) d̂ + k_⊥ ê_⊥`), `moving_line_charge_excitation`, and
  `MovingPointChargeQuadrature`/`MovingPointChargeIntegral` (point charges by
  cosine-mapped Gauss–Kronrod `k_⊥` panels with `Γ = √(ω²/(β²γ²c²) + k_⊥²)`
  truncation and Kronrod–Gauss evidence). Validated against Frank–Tamm, the
  2-D line-charge Cherenkov flux, below-threshold nulls, Ginzburg–Frank
  transition radiation, the Smith–Purcell relation, and published SI
  Smith–Purcell energies (Szczepkowicz, Schächter & England 2020). Examples
  `examples/maxwell_cherenkov_frequency_domain.py` and
  `examples/smith_purcell_fourier_modal.py`; qualification candidate
  `electromagnetics.frequency-moving-charge`.
- Strong-field QED Monte Carlo and cascades in PIC
  (`phydrax.discretization.pic`): `QEDTable` (host-prepared, fingerprinted
  nonlinear Compton `K(χ)`/`P(χ, ξ)` and Breit–Wheeler `T(χ_γ)`/`P(χ_γ, ξ)`
  from the F5 synchrotron kernels with quadrature, interpolation, monotone-CDF
  and truncation evidence), `NonlinearComptonPlan` (`QEDEmissionModel`
  `"lcfa"`/`"improved-lcfa"` after Di Piazza et al. 2019; optical-depth Monte
  Carlo with a per-particle event-probability cap and bounded adaptive
  subcycling; identity-addressed `(step, id_hi, id_lo, event)` randomness;
  declared `QEDConservation` with the `O(m²c⁴/ε)` defect handed to the field),
  `NonlinearBreitWheelerPlan`, `QEDPhotonSpeciesPlan` (ballistic photon bank
  with F6 identities, escape box and polar-angle × energy histograms), and
  `QEDCascadeProcess` (creation-stage process: Compton emission then pair
  creation into electron/positron species with lineage before drift and
  deposit; atomic capacity refusal; occupancy merge requests; per-event LCFA
  validity, infrared, one-step trident and photon splitting flags in
  `QEDEventFlag`/`QEDCascadeEvidence`). `tools/qed_tables.py` generates,
  records and bitwise-verifies table sets. Guide
  `docs/guides_strong_field_qed.md`, example `examples/pic_qed_cascade.py`,
  benchmark `benchmarks/pic_qed_cascade.py`, qualification candidate
  `pic.qed-cascade`.
- PIC process capabilities: the `"creation"` process stage (after momentum
  processes, before the drift, with pointwise charge preservation verified by
  redeposition), stateful processes (`AbstractPICProcess.stateful`,
  `initialize_state`, `shift_frame`, `PICProcessContext.state`,
  `PICProcessResult.state`, restart components `process/{index}`), field
  probes (`PICFieldProbe`, `PICFieldProbeSample`, `field_probe`), and
  `PICProcessRadiation.field_exchange_energy`/`created_rest_energy`.
  `ParticleMergePlan(minimum_occupancy=...)` gates merging on a species'
  occupancy (the QED merge trigger).
- Prescribed moving charges in compatible Maxwell media
  (`phydrax.solver.maxwell`): `PrescribedChargeTrajectory` (positions on the
  uniform Maxwell step grid), `PrescribedChargeCurrentSourcePlan` (certified
  electric support so Huygens boxes admit it), `PrescribedChargeMaxwellPlan`,
  `solve_prescribed_charge_maxwell`, `PrescribedChargeMaxwellResult`,
  `PrescribedChargeEvidence`, `PrescribedChargeStatus`. Coincident-neutral
  start (static compensating charge, zero initial field), freeze after the last
  sample or a boundary exit, one `lax.scan` with continuity, Gauss (against the
  prescribed charge), magnetic, support-leak, and exit evidence and a power
  ledger of leapfrog energy, source work, and the runtime's semi-discrete
  losses. Any linear runtime: dispersive, lossy, heterogeneous, magnetized
  plasma, negative-index, CPML, PEC/PMC/impedance. Qualification candidates
  `electromagnetics.moving-charge-cherenkov`, `-transition`, `-smith-purcell`.
  Example `examples/cherenkov_prescribed_charge.py` (CFL ≤ 0.45), benchmark
  `benchmarks/prescribed_charge_maxwell.py` (`--cfl`, default 0.225); both
  close the CPML power ledger. Checked against B2b's
  `FrequencyMovingChargePlan`: Cherenkov and Smith–Purcell Bloch harmonics
  (fields and spectral Poynting per order) agree at second order in Δt, the
  time-domain Smith–Purcell orders obey `λ = (d/n)(1/β − cos θ)` on the Yee
  branch, and slit diffraction radiation matches the scattered-field
  reference and the Kazantsev–Surdutovich two-edge limit.
- `ChargeConservingCurrentPlan` supports nonperiodic axes: paths are clipped at
  the closed box and `PICCurrentDepositResult` gains `deposited_end` and
  `boundary_exit`; the continuity success scale includes the `ε|ρ|/Δt`
  roundoff floor. Spline orders refuse stencils beyond an open face.
- `MaxwellBoundaryPlan(kind, support=mask)` applies PEC/PMC/impedance to an
  explicit interior entity mask (conductor plates, gratings, screens); Huygens
  boxes refuse boundary-constrained surface entities.
- Compatible Maxwell tracks every non-curl magnetic forcing (source magnetic
  currents, CPML stretching, magnetic conductivity) as declared magnetic charge,
  so full-3-D CPML and magnetically conductive runs elide the global magnetic
  projection (previously the per-half-step projection solve failed); only PMC
  still projects. Both magnetic half kicks and the electric kick now see
  boundary-constrained fields, making PEC/PMC leapfrog runs exactly
  energy-conserving. `ConductiveMaxwellConstitutivePlan` no longer reports
  `magnetic_closedness_preserving=False`.
- Cartesian PSATD/Galilean spectral PIC field solver
  (`phydrax.solver.maxwell.spectral`): `SpectralMaxwellPlan` on a periodic
  uniform 3-D bridge prepares `PreparedSpectralMaxwell`, an
  `AbstractPreparedPICFieldSolver` for `ElectromagneticPICPlan` with the exact
  φ-function propagator (`variant` standard/galilean/averaged-galilean,
  `time_dependency` constant-j/linear-j/multi-j, `charge_conservation`
  spectral-correction/vay-deposition/update-with-rho, infinite- or finite-order
  `stencil` on collocated or staggered `grid`, `decomposition` global-fft or
  local-guarded), the two-step split-field `SpectralPMLPlan`,
  `SpectralHuygensBoxPlan` far-field sampling, and the NCI monitor
  `SpectralNCIMonitorPlan` with the Godfrey–Vay–Haber linear reference
  `godfrey_vay_growth_rate`. Incompatible combinations are refused at
  construction. New core protocol `phydrax.solver.PICGalileanGrid`: particle
  positions are grid coordinates, the PIC runtime drifts them by
  `(v − v_grid)Δt` and samples external fields at the lab position. Guide
  `docs/guides_spectral_pic.md`, benchmark `benchmarks/spectral_maxwell.py`.
- Time-dependent averaged free-electron laser
  (`phydrax.applications.accelerator.fel`): `FELTimeDependentPlan` composes an
  `FELPlan` and couples its slices through slippage inside the Strang sequence
  `T S(Δz/2) F(Δz) S(Δz/2) T` with `F = D X`; `FELSlippageRoute`
  `"commensurate"` (exact integer rolls, non-integer step slips refused) or
  `"spectral"` (exact Fourier phase ramp), `FELWindowBoundary` `"periodic"`
  (infinitely long beam; reduces to `FELPlan` for a uniform beam) or `"open"`
  with head padding, exit-energy ledger, and padding evidence. SASE starts from
  identity-addressed Fawley shot noise of `I Δζ/(ec)` electrons per slice;
  `FELPulseSeed` seeds from optics `PulseEnvelopeField`s on exact slots with an
  exact carrier ramp; `FELPrebunching` runs `FELModulator` energy modulation and
  `SymplecticMapPlan` chicanes for HGHG/EEHG; per-slice X2 wakes and X3 space
  charge (`FELSpaceCharge`). `FELTimeDependentResult` reports temporal power,
  pulse energy, per-slice bunching, `FELSpectrum` (spectral energy, spikes,
  coherence time, bandwidth), `FELTimeDependentLedger`, and
  `FELTimeDependentEvidence`; `FELStatus` gains `WINDOW_TRUNCATED`,
  `SEED_UNREPRESENTED`, `SPACE_CHARGE_REFUSED`, and `SLIPPAGE_UNRESOLVED`. Pinned Genesis 1.3 version 4
  oracle `run_genesis4`/`genesis4_input`/`Genesis4GaussianSeed`/`Genesis4Result`.
  `SpaceChargeIGFPlan.evaluate` returns the traceable `SpaceChargeIGFKick`
  arrays (used by `kick`), and uniform splat stencils take their spacing from
  the prepared coordinates so both run under `jit`. Qualification candidate
  `accelerator.fel-time-dependent`, example
  `examples/free_electron_laser_time_dependent.py`, benchmark
  `benchmarks/fel_time_dependent.py`.
- Coherent synchrotron radiation (`phydrax.applications.accelerator`):
  `CSRPlan(model, lattice, scale, grid, ...)` with `CSRModel =
  Literal["1d-steady", "1d-transient-shielded", "3d-steady-igf",
  "3d-retarded-mesh"]` on a planar drift/arc `CSRLattice` with pole faces:
  the Saldin–Derbenev steady wake with a cell-integrated kernel; the exact
  retarded 1-D line-charge model of Mayes and Hoffstaetter with entrance and
  exit transients, previous elements, density history (bunch compression), and
  parallel-plate image series with half-weighted truncation evidence; the
  steady 3-D Green functions (the Cai–Ding 2020 longitudinal potential and
  closed-form exact-Lorentz transverse potentials, which give the residual
  centripetal force `−2qλ/(4πε₀ρ)` of both 3-D routes) integrated over cells
  and convolved on the doubled grid; and a retarded 3-D mesh of the
  smooth deposited density over its history. Retarded times use the native
  bracketed `scalar_root`; the straight-line space-charge field is subtracted
  pairwise. `CSRState` (bounded density ring and per-particle potential memory
  so `−ΔqΦ` telescopes), `CSRWake`, `CSRKickResult`, `CSREvidence`
  (`CSRStatus` refusals and Derbenev/steady-length validity bits),
  `CSRResources`/`CSRResourceEstimate`/`CSRResourceError`, and split-step
  tracking `CSRTrackingPlan`/`track_csr`/`CSRTrackingResult`. Pinned external
  oracles `ocelot_csr_tracking`/`OcelotCSRProvider` and
  `pycsr3d_longitudinal_wake`/`PyCSR3DProvider`. Qualification candidates
  `accelerator.csr-1d` and `accelerator.csr-3d`; example
  `examples/csr_chicane.py`; benchmark `benchmarks/csr_models.py`.
- `FreeSpaceConvolutionPlan("tabulated", grid, kernel_table=...)`
  (`phydrax.operators`): caller-supplied kernels at every on-grid displacement
  for Green functions without reflection symmetry, with trailing component
  axes; existing kernel plan identities are unchanged.
- Radiation reaction (`phydrax.discretization.pic`): `RadiationReactionPlan(model,
  scale, physical_charge, physical_mass, *, tables, maximum_chi, minimum_gamma,
  maximum_relative_step_loss, minimum_scale_separation)` with models
  `landau-lifshitz-reduced`, `landau-lifshitz` (field gradients from the
  order-one gather plus staggered-history time derivatives),
  `quantum-corrected-landau-lifshitz` and `stochastic-fokker-planck` (Niel et al.
  2018, identity-addressed Wiener increments); `RadiationReactionTables` (`g(χ)`,
  `h(χ)` from `phydrax.special` synchrotron kernels), `RadiationReactionResult`
  (radiated energy, χ, critical frequency, scale separation, Fokker–Planck drift
  and diffusion), `RadiationReactionFlag`, and the momentum-stage
  `RadiationReactionProcess` claiming `subgrid-reaction` ownership. PIC core:
  `PICEnergyLedger.radiated`, `PICRejectionReason.RADIATION_OWNERSHIP`,
  `PICProcessRadiation` on `PICProcessLedger.radiation`, `PICProcessContext`
  field gradients/time derivatives and grid cutoff, `AbstractPICProcess.
  requires_field_derivatives` and `validate_run`, and
  `phydrax.solver.PICFieldHistory` in `ElectromagneticPICState.field_history`
  (restart component `field-history`, shifted by moving windows). Detector
  `ChargedPropagationPlan(radiation_reaction=, radiation_key=)` with
  `ChargedPropagationResult.radiated_energy_history` and
  `radiation_flags_history`. Qualification candidate `pic.radiation-reaction`;
  example `examples/pic_radiation_reaction.py`; benchmark
  `benchmarks/pic_radiation_reaction.py`.
- Plasma rays and mode-resolved polarized transfer: `phydrax.optics.geometric`
  `DispersionRayPlan(hamiltonian, step_size, step_count, method=)` integrates
  rays of any `AbstractDispersionHamiltonian` with the implicit-midpoint
  symplectic scheme (midpoint solved by `VectorLocalRootPlan`, Cayley tangent
  map) or, for `AbstractSeparableDispersionHamiltonian`, kick–drift–kick;
  `DispersionRayResult`/`DispersionRayEvidence` report Hamiltonian drift,
  symplectic residual, root convergence, refractive-index extremes and
  per-ray `DispersionRayStatus` (launch, support, resonance, qualifying
  cutoff). `ColdPlasmaProfile` and `ColdPlasmaHamiltonian` trace one cold-plasma
  mode (Stix quartic in Cartesian form, normalized to the group light path,
  mode fixed at launch by the `PlasmaWaveMode` label);
  `ColdPlasmaHamiltonian.sample_path` returns a `ColdPlasmaRayPath` with the
  ray refractive index `n_r²`, mode Stokes vectors and Faraday rotation in a
  parallel-transported basis, mode-coupling parameter and quasi-transverse
  flags. `phydrax.applications.radiation_transport.PlasmaRayTransferPlan`
  transports `S/n_r²` in the weak (independent modes) or strong (coupled
  Stokes) mode-coupling limit (`ModeCouplingLimit`,
  `PlasmaRayTransferResult`, `PlasmaRayTransferStatus`) on the canonical
  `PolarizedRadiativeTransferPlan`, and
  `magnetobremsstrahlung_path_coefficients` composes `MagnetobremsstrahlungPlan`
  per segment into `PlasmaPathCoefficients`. Candidate qualification
  `electromagnetics.plasma-rays`; example `examples/plasma_ray_transfer.py`.
- PIC shapes, filters, binning, and numerical-Cherenkov guard:
  `PICParticleCochainTransferPlan(bridge, *, shape_order=1|2|3)`
  (`PICShapeOrder`) selects spline-Whitney transfer; orders two and three
  deposit degree-`p` B-spline charge, gather edge/face components with degree
  `p − 1` along spanned axes, and `ChargeConservingCurrentPlan` integrates the
  spline-Whitney path integrals exactly (knot-lattice splitting plus
  `⌈3p/2⌉`-point Gauss–Legendre) with continuity to roundoff, reduced through
  `phydrax.sparse` in canonical cell-binned order so the current is invariant
  to particle slot order. Order one is numerically unchanged.
  `TensorBSplineSplatAssignment` accepts per-axis degree tuples.
  `phydrax.solver.PICFilterPlan` (binomial passes plus compensation) acts
  identically on charge, current, and the gather field through the new
  optional `PICTensorLayout` solver capability (cochain and reduced solvers),
  commutes with the divergence on periodic axes, mirrors with component parity
  at nonperiodic walls, and reports `PICFilterContinuityReport` (interior and
  wall-normal commutation defects, Gauss-initialization residual) in
  `ElectromagneticPICPlan.filter_reports`.
  `phydrax.discretization.pic.PICCellBinningPlan`/`PICCellBins` give
  bounded-work cell-sorted binning in canonical `(cell, identity)` order.
  `phydrax.solver.PICCherenkovGuard` (`ElectromagneticPICPlan(...,
  cherenkov_guards=...)`) enforces a B3 `CherenkovRegimePlan`: numerical-only
  emission is refused at construction and steps off the audited step size or
  drift speed are rejected with `PICRejectionReason.NUMERICAL_CHERENKOV`.
- openPMD meshes and PIC output (`phydrax.interchange`): `OpenPMDMeshRecord`
  and `OpenPMDMeshIteration` carry the openPMD 1.1.0 `E`, `B`, `J`, and `rho`
  mesh records in `cartesian` and `thetaMode` (`m=<M>;imag=+`, `2M - 1` mode
  planes) geometry with per-component staggering `position` and record
  `timeOffset`, in the units of a bound `ElectromagneticScaleContract`
  (`unitSI`, `gridUnitSI`, `timeUnitSI`, `unitDimension` checked).
  `read_openpmd_meshes_hdf5(resource, OpenPMDMeshImportPolicy(iteration,
  records=), scale=)` preflights the whole HDF5 tree and decoded-byte budget
  before any payload read, canonicalizes Cartesian axes to `x, y, z` (C or F
  `dataOrder`), and refuses with `OpenPMDMeshError`; `write_openpmd_meshes_hdf5`
  publishes one iteration exclusively as a `fileBased` series member.
  `OpenPMDPICLayout(plan, scale, particle_masses)`,
  `write_openpmd_pic_state`, and `read_openpmd_pic_state` export and rebuild
  `ElectromagneticPICState` for the cochain and reduced field solvers (fields
  with solver staggering, `J` and momenta at `timeOffset -dt/2`, particles in
  identity order with `parentId` lineage, wall charge from `rho`); slot
  bookkeeping, charge-transition history, boundary ledgers, and recorder
  states are declared losses. `OpenPMDPICStreamWriter` is the bounded per-step
  output component: atomic exclusive publication per due iteration, with
  iteration-count and total-byte budgets refused before publishing.
  ADIOS2 BP4 is an optional provider route through a pinned openPMD-api
  `openpmd-pipe` (`OpenPMDADIOS2Provider`, `convert_openpmd_hdf5_to_adios2`,
  `read_openpmd_adios2`, and the writer's `provider=`). Catalog format
  `openpmd-mesh`. The shared openPMD base gains `fileBased` root metadata and
  shared constant-component, identity, and ED-PIC weighting helpers, which
  the particle-track adapter now uses.
- Macroparticle resampling as PIC population processes
  (`phydrax.discretization.pic`): `ParticleMergePlan(method="vranic-momentum-cell")`
  merges packets of one charge state in spherical momentum cells of crowded
  cells (`maximum_per_cell`) into exact pairs conserving charge, mass,
  momentum, energy, and the charge dipole (Vranic et al. 2015);
  `ParticleSplitPlan` splits the heaviest particles of sparse cells
  (`minimum_per_cell`) into `2d` axis-pair children. Both bin through
  `PICCellBinningPlan`, order packets, reductions, and identity assignment by
  cell and global identity (slot-order invariant), give products fresh
  identities with the lowest merged or the split particle as parent, refuse
  events beyond free capacity or allocation width with counted evidence, and
  report `ParticleResamplingEvidence` (conservation defects, momentum and
  spatial second-moment distortion, occupancy before/after,
  `ParticleResamplingStatus`). New optional field-solver capability
  `PICGaussProjection` (`PICGaussProjectionResult`, route
  `"cochain-poisson"`/`"spectral-poisson"`) is implemented by the cochain,
  reduced, and tetrahedral PIC solvers; processes declaring
  `AbstractPICProcess.redistributes_charge` make `ElectromagneticPICPlan`
  Gauss-project the field onto the redeposited charge after the population
  stage, reported as `ElectromagneticPICDiagnostics.gauss_projection` with
  divergence before/after. `PICProcessResult.evidence` carries process
  evidence to `ElectromagneticPICDiagnostics.process_evidence`. Example
  `examples/pic_resampling.py`.
- Time-independent averaged free-electron laser
  (`phydrax.applications.accelerator.fel`): `FELUndulatorLattice` of
  `FELUndulatorSegment`s wrapping X1a `InsertionDeviceField`s (stepwise taper,
  natural and smooth focusing, thin break quadrupoles and phase shifters);
  `FELBeamSlices` and `FELLoading` quiet-start beamlets (`M ≥ 2h_max`) with
  identity-addressed Fawley shot noise; `FELPlan.solve` integrates the KMR
  period-averaged equations with harmonic `[JJ]_h` coupling
  (`undulator_coupling_factors`) by a Strang split of exact betatron motion,
  optics angular-spectrum diffraction (or a one-dimensional field), and an RK4
  source kick; `FELResult` reports power, bunching, harmonic frequencies and
  far field, `FELGainEvidence` (fitted gain length, saturation, Pierce/1-D/Ming
  Xie `fel_scaling_estimate`), an `FELEnergyLedger`, and `FELStatus` evidence.
  X2 longitudinal wakes apply per slice through `FELWakeLoss`. Qualification
  candidate `accelerator.fel-averaged`, guide `guides_free_electron_lasers.md`,
  example `examples/free_electron_laser_averaged.py`, benchmark
  `benchmarks/fel_averaged.py`.
- Identity-addressed PIC particle tracks (`phydrax.discretization.pic`):
  `PICTrackRecorder` implements the PIC recorder protocol for declared
  `(id_hi, id_lo)` identities per species, located among active slots every
  accepted step, so tracks survive slot permutation/migration, reused slots
  never continue a previous occupant, and births/deaths toggle lane activity
  with per-lane first/last step, activation count, parent lineage,
  duplicate-identity and charge/mass-transition evidence and per-sample slot
  and incarnation provenance (`PICTrackRecorderState`). Samples carry the
  time-centered proper velocity `(u^{k−1/2} + u^{k+1/2})/2` at `x^k` (one step
  behind the run); reduced 1-D/2-D runs drift unresolved coordinates with
  `u/γ`. `AbstractPICRecorder` gains `validate_run(species, relativity)`
  (called by `ElectromagneticPICPlan` at construction; the track recorder
  refuses other species plans or pusher relativity) and
  `shift_frame(state, axis, distance)` (called by `PICMovingWindowPlan.shift`;
  the track recorder accumulates the window offset so moving-window tracks
  stay in the lab frame). `PICTrackBuffer` is a fixed-capacity ring with
  `TrackOverflowPolicy` `"refuse"`/`"keep-latest"` and `dropped_samples`;
  `to_charged_trajectory(state, scale)` returns a `ChargedTrajectory` whose
  charge × multiplicity is the macrocharge. An optional
  `PreparedTrajectoryRadiation` streams every sample into the far-field
  accumulator inside the run, with or without stored tracks
  (`finalize_radiation`); the recorder state is a restart component.
- Storage-ring radiation (`phydrax.applications.accelerator`):
  `RingLattice` of `RingElement` drifts, quadrupoles, combined-function
  sector bends, and thin RF cavities repeated over a periodic cell;
  `RingRadiationPlan` solves the periodic first-order optics and integrates
  the radiation integrals `I₁…I₅` (Gauss–Kronrod on exact in-bend optics),
  giving the damping partition, damping times, `U₀`, and the equilibrium
  emittance and energy spread in the bound `ElectromagneticScaleContract`;
  unstable optics, open rings, `J_x ≤ 0`/`J_s ≤ 0`, sub-ultrarelativistic
  references, and quantum parameters above the classical limit raise
  `RingOpticsError`. `SynchrotronPhotonSpectrum` samples the classical
  photon-number spectrum `F(ξ)/ξ` from `phydrax.special.synchrotron_f`.
  `RadiativeRingTrackingPlan`/`track_radiative_ring` track an
  `AcceleratorBunch` with `"none"`, `"classical"` (mean loss), or
  `"stochastic"` (particle-identity-addressed Poisson photon emission)
  radiation, thin RF at the synchronous phase, bounded memory, and
  per-turn moment, emittance, energy-ledger, overflow, and loss evidence.
  Example `examples/storage_ring_radiation.py`; candidate qualification
  profile `accelerator.ring-radiation`.
- One-way plane antennas (`phydrax.solver.maxwell`):
  `SampledPlaneCurrentAntennaPlan` launches sampled tangential rest-frame
  envelopes `Re[A(τ) e^{−iω₀τ}]` from an electric node-plane sheet
  `K = s â × H'` and a magnetic sheet `K_m = −s â × E'` half a cell upstream
  (total-field/scattered-field placement), implementing the prepared Maxwell
  source contract. `beta` moves the sheet along its normal in the vacuum of a
  declared `ElectromagneticScaleContract` as a smoothed moving TFSF boundary:
  quadratic B-spline weights over the three nearest node planes, one exact
  lattice pair per plane driven by the Lorentz-transformed incident fields at
  each event's rest-frame retarded time (`phydrax.boost_event`), plus the
  convective currents `−D ∂Θ/∂t`, `−B ∂Θ/∂t` of the moving boundary (Doppler
  factor `γ(1 + sβ)`; backward leakage second order in the cell size: 7.9e-4 at
  24 and 1.1e-4 at 48 cells per wavelength for `β = 0.2`).
  `SampledPlaneAntennaEvidence` reports aperture support, emitted carrier and
  resolution, Lorentz factor, active window, touched planes, and the magnetic
  sheet's discrete divergence (its declared surface magnetic charge).
  `MaxwellAntennaWorkObserverPlan` streams the work the sheets do on the field.
  Optics adapters `phydrax.optics.wave.pulse_envelope_antenna`,
  `openpmd_laser_envelope_antenna`, and `sample_focused_gaussian_pulse_envelope`
  (paraxial Gaussian sampled upstream of its waist). The prepared source
  contract gains `validate_runtime(prepared)`, called for every source by
  `PreparedCompatibleMaxwell`; antennas refuse media other than the declared
  homogeneous medium and CPML on their support, and Huygens boxes refuse
  antennas reaching their surface. Candidate capability
  `electromagnetics.one-way-antenna`. Example
  `examples/maxwell_antenna_gaussian_beam.py`.
- Maxwell media and discrete-dispersion audit (`phydrax.solver.maxwell`):
  `MaxwellLorentzPoles` (spatial `(poles, entities)` strengths with masked
  energy/dissipation), magnetic Lorentz poles (magnetization ADE) on
  `LorentzDrudeMaxwellConstitutivePlan`,
  `MagnetizedColdPlasmaMaxwellConstitutivePlan` (multi-species
  `J̇ = ε₀ωₚ²E + J×ω_c − νJ` on vertex-collocated currents with exact
  exponential gyration, `MagnetizedColdPlasmaState`),
  `CompatibleMaxwellDispersionAudit` (exact one-step Bloch map of the executed
  update in a `MaxwellMaterialRegion`, `MaxwellDispersionResult`, cyclotron
  resonance shift), and `CherenkovRegimePlan`/`CherenkovRegimeEvidence`
  (physical versus numerical Cherenkov resonance). Candidate capability
  `electromagnetics.discrete-dispersion-audit`.
- Maxwell frequency response (`phydrax.solver.maxwell`): every constitutive law
  implements `frequency_response(ω)` (`AbstractMaxwellFrequencyResponse`,
  `DiagonalMaxwellFrequencyResponse`, `InstantaneousMaxwellFrequencyResponse`,
  `MagnetizedColdPlasmaFrequencyResponse`) and declares `auxiliary_degrees`.
  `FrequencyMaxwellOperator(..., stretching=MaxwellCPMLPlan)` applies CFS
  coordinate stretching on the CPML profile, with
  `power_ledger` → `FrequencyMaxwellPowerLedger` (source, material, and
  absorbed power).
- PIC field-solver protocol (`phydrax.solver`): `AbstractPreparedPICFieldSolver`
  with core `deposit`, `advance`, and `gather(derivative_order)` (order one
  returns exact forward-mode spatial gradients of the solver's interpolant);
  the deposit↔Gauss pairing is verified numerically when a PIC plan is
  prepared (`ElectromagneticPICPlan.pairing_defect`). Optional capability
  protocols `PICSpectralSymbol`, `PICHuygensSampling`, `PICMultiDeposit`,
  `PICWindowShift`, `PICRestartState`; prescribed fields through the core
  `ExternalFieldSource`. Implementations `CochainMaxwellPICFieldSolver`,
  `ReducedMaxwellPICFieldSolver`, `UnstructuredMaxwellPICFieldSolver`.
  `PICPrecisionPolicy`, `AbstractPICFieldFilter`, `PICRestartCheckpoint`
  (per-component restart with owner-identity admission), `PICWindowInjection`.
- PIC species and processes (`phydrax.discretization.pic`): `PICSpeciesPlan`
  (runtime population with persistent identities and charge model),
  `AbstractPICProcess` with `"momentum"`/`"population"` stages and
  `PICProcessLedger`, `AbstractPICRecorder`, `RadiationOwnership`;
  `collisions.CoulombCollisionProcess`, `collisions.BackgroundCollisionProcess`,
  `ionization.FieldIonizationProcess`, `ionization.ImpactIonizationProcess`;
  `PICRejectionReason.PROCESS`. PIC qualification provider
  `phydrax.solver._pic_qualification` (electrostatic, cochain electromagnetic,
  and pusher gates) called by `tools/pic_qualification.py`.
- Magnetobremsstrahlung (`phydrax.electromagnetics`):
  `MagnetobremsstrahlungPlan` gives mode-resolved emission and absorption of a
  gyrotropic population into both `ColdPlasmaDielectric` modes from `n_σ(ω, θ)`
  and the mode polarization, with an exact `"harmonic-sum"` route (harmonic set
  from the resonance ellipse/hyperbola ∩ momentum support, including `s ≤ 0`)
  and an exact-Bessel `"continuous-harmonic"` route; explicit status for
  evanescent modes, the resonance cone, harmonic capacity and anomalous
  Doppler; Stokes emission and a propagation matrix with the cold-plasma
  Faraday terms. Distributions `AbstractGyrotropicDistribution`,
  `ThermalJuttnerDistribution`, `PowerLawDistribution`, `KappaDistribution`,
  `TabulatedGyrotropicDistribution`. `ThermalFreeFreeModel` (Born thermal Gaunt
  factor, `born_thermal_gaunt`) and `GrayMeanOpacities` Planck/Rosseland means;
  `FaradayCoefficients.mode_stokes`. Qualification candidate
  `electromagnetics.magnetobremsstrahlung`; example
  `examples/magnetobremsstrahlung_emission.py`.
- Optical photons from charged steps (`phydrax.optics.transport`):
  `ChargedOpticalSteps` (straight steps, speed linear in path, start times,
  optical medium, deposit, charge number, multiplicity, parent identity,
  completeness) built by `charged_steps_from_transport` from
  `ChargedParticleTransportPlan` step banks or by
  `charged_steps_from_trajectory` from `ChargedTrajectory` lanes.
  `CherenkovEmission` samples the dispersive Frank–Tamm spectrum on declared
  wavelength nodes, the emission speed by exact inverse CDF above threshold,
  the cone `cos θ = 1 / (β n(λ))` at the local speed, and polarization along
  `p × (p × v)`; `ScintillationEmission` applies yield, Birks quenching,
  rise/decay time components, and tabulated emission spectra.
  `OpticalPhotonSourcePlan` and `emit_optical_photons` draw Poisson counts
  keyed by parent identity, step, and ordinal into one fixed-capacity
  `OpticalPhotonEmission` bank (launch with `ExplicitPhotonSource`) with
  consecutive photon identities, parent lineage, per-parent count and energy
  ledgers, and `OpticalEmissionStatus` flags that refuse the whole bank
  atomically. `phydrax.equations.cherenkov_step_spectral_yield` is the single
  dispersive Frank–Tamm owner, exact along linear-speed steps. Candidate
  profile `optics.transport.charged-step-optical-sources`; example
  `examples/cherenkov_water_detector.py`.
- Kinetic plasma dielectric (`phydrax.electromagnetics`):
  `KineticPlasmaDielectric` gives the hot magnetized susceptibility of
  drifting bi-Maxwellian species with `Z = i√π·wofz` on Landau's contour for
  every `Im ω` and the causal `sgn(k∥)` continuation, exact `k∥ = 0`
  (Bernstein) and `k⊥ = 0` limits, first-omitted-harmonic truncation
  evidence, and a weakly relativistic Shkarofsky model (lowest Larmor order,
  `F_q(z, a)` from closed forms in `Z` continued from `Im ω > 0`).
  `KineticDispersionProblem` solves the electromagnetic or electrostatic
  dispersion relation for complex `ω` with `VectorLocalRootPlan` along a
  wavenumber path with secant branch continuation and per-point
  convergence, conditioning and branch-jump status.
  `RelativisticWeakGrowthPlan` integrates the relativistic anti-Hermitian
  susceptibility of an arbitrary `AbstractGyrotropicDistribution` over the
  resonance ellipse for the weak growth of `ColdPlasmaDielectric` modes, with
  `LossConeDistribution`, `RingDistribution` and `HorseshoeDistribution`
  maser drivers. Candidate qualification `electromagnetics.kinetic-dispersion`;
  example `examples/kinetic_plasma_dispersion.py`.
- Accelerator field maps and insertion devices
  (`phydrax.applications.accelerator`): exact-vacuum analytic
  `InsertionDeviceField` (planar/helical undulators and wigglers with matched
  tanh terminations and `resonance(scale, γ)` giving `K`, the on-axis
  fundamental, and the critical frequency), `DipoleBendField` with analytic
  fringes, `TabulatedFieldMap` on the native multilinear gather with reported
  interpolation-error estimates, and `FieldMapBeamline` binding one
  `ElectromagneticScaleContract`. `FieldMapTrackingPlan`/`track_field_map`
  convert a bunch between entrance/exit planes and lab time per
  `AcceleratorConvention`, push with `RelativisticPushPlan`, and return the
  exit bunch, a per-lane lab-time `ChargedTrajectory` for trajectory
  radiation, and field-support/exit-orbit evidence; apertures beyond an
  analytic model's support and lanes leaving field support are refused.
  Core capability `phydrax.discretization.pic.ExternalFieldSource`
  (`external_fields(positions, times) -> ExternalFieldSample`) is implemented by
  every element. Example `examples/undulator_radiation.py`; candidate
  qualification profile `accelerator.insertion-device-radiation`.
- openPMD particle tracks (`phydrax.interchange`):
  `read_openpmd_particle_tracks_hdf5(resource, OpenPMDParticleTrackImportPolicy(
  OpenPMDParticleTrackSelection(species, iterations=, identities=)), scale=)`
  follows one openPMD 1.1.0 species through an increasing iteration range and
  returns a `ChargedTrajectory` (lanes in ascending `uint64` id order, split into
  `(hi, lo)` words; weighting as multiplicity; momentum/mass as proper velocity
  through ED-PIC `macroWeighted`/`weightingPower`), the per-lane rest masses, and
  an `AdapterReport`. `unitSI` and `unitDimension` convert through the bound
  `ElectromagneticScaleContract.unit_si_map()`. Missing or repeated ids,
  nonmonotonic times, per-particle charge/mass/weighting changes, truncated
  records, unit-dimension mismatches, and resource overflow are refused with
  `OpenPMDParticleTrackError` before any payload read where the check is
  structural. `write_openpmd_particle_tracks_hdf5` encodes shared-time,
  fully active lanes in scale units (declared loss for `proper_accelerations`).
  Catalog format `openpmd-particle-tracks`; no openPMD-api dependency.
- Detector tracks as radiation lanes:
  `phydrax.applications.detector.charged_trajectory(plan, tracks, result,
  scale)` returns a `ChargedTrajectory` from one constant-field propagation.
  It prepends the initial sample at time 0 and uses row-major
  `(event_id, track_id)` lane identities. Charges are per-particle charges in
  `scale.charge_unit` with multiplicity one, and proper velocities are
  `u = p c²/E₀`. It refuses a pusher relativity scale whose units or exact speed
  of light differ from `scale`, and refuses non-float64 kinematics.
  `ChargedPropagationResult` gains `active_history`, which records whether each
  step committed a state of an existing track. A constant-field helix radiates
  its cyclotron line at `|q|B/(γm)`.
- Electromagnetic shower matter-process closure: optional governed XCOM
  nuclear/electron-field Bethe--Heitler pair channels now create typed
  electron/positron daughters in fixed-capacity shower stacks;
  charged-particle bremsstrahlung selects the unchanged bounded diagnostic
  route, an independent screened Bethe--Heitler/Tsai spectrum, or
  `SeltzerBergerBremsstrahlungTable`, with optional LPM and Ter–Mikaelian
  suppression. Public reference kernels cover Møller/Bhabha delta-ray
  kinematics, positron annihilation in flight, fluorescence/Auger relaxation,
  and the Longo--Sestili shower profile. `FoilStackTransitionRadiationPlan`
  implements Garibian/Cherry formation-zone interference with absorption;
  `ChargedStepRadiationPlan` consumes M1a step banks for foil transition
  radiation and Frank--Tamm Cherenkov yields with atomic capacity refusal and
  an energy ledger. `tools/import_nist_seltzer_berger.py` imports only
  caller-supplied SHA-256-pinned NIST rows; no NIST data are fabricated or
  bundled. NIST XCOM/ESTAR/Seltzer--Berger data are documented as United
  States public domain under 17 U.S.C. § 105, while Geant4 remains a separately
  pinned provider-only oracle.
- Near-zone Liénard–Wiechert fields (`phydrax.electromagnetics`):
  `LienardWiechertFieldPlan(scale, *, history, exclusion_radius,
  interpolation, resources)` and `PreparedLienardWiechertField.evaluate(
  trajectory, observer_events[O, 4])` return the electric, magnetic,
  velocity-field, and acceleration-field parts of point charges at any
  distance, plus retarded times `[O, P]`. The monotone retarded condition is
  located by a fixed `⌈log₂(T − 1)⌉` index bisection and solved on the Hermite
  segment (`"hermite-cubic"` or `"hermite-quintic"`) by the native TOMS748
  `scalar_root`, differentiated implicitly through `lax.custom_root`; `κ`
  uses the cancellation-free form. `history="refuse"` or
  `"inertial-extrapolation"` decides retarded times before the window; later
  retarded times, nonmonotone or superluminal samples, and superluminal
  interpolants are unsupported (NaN, never zero). `LienardWiechertEvidence`
  reports per-observer and per-pair `LienardWiechertStatus` bits, support,
  resolution, derivative-valid masks, excluded and absent (inactive) charge,
  retardation factor, observer-time root residual, Lorentz-consistency
  mismatch, and the resource estimate; execution runs in bounded
  observer×particle chunks refused above `LienardWiechertResources` limits
  (`LienardWiechertResourceError`). Candidate profile
  `electromagnetics.near-zone-lienard-wiechert`,
  `examples/lienard_wiechert_near_field.py`,
  `benchmarks/lienard_wiechert_fields.py`, and guide/API sections.
- Vacuum trajectory radiation (`phydrax.electromagnetics`):
  `TrajectoryRadiationPlan(scale, observers, angular_frequencies, *, coherence,
  route, emission, form_factor, bunch_sigma, observer_time_window,
  quadrature_order, resources)` computes far-field spectra of sampled
  `ChargedTrajectory` lanes (float64 per-lane times, positions, proper
  velocities and optional accelerations, charges, multiplicities, activity,
  `(hi, lo)` identities; float32 refused) for `RadiationObserverPlan`
  directions with the `exp(-iωt)` convention and `d²W/(dω dΩ) = ε₀c|rẼ|²/π`,
  prefactors from `ElectromagneticScaleContract`, and the stable retardation
  factor `(1/γ² + |n×β|²)/(1 + n·β)`. Routes `"segment-exact"`,
  `"segment-hermite"` (fourth order), and `"node-gridded"` (batched Type-3
  NUFFT with a reported absolute floor); coherence `"coherent"`,
  `"incoherent"`, `"gaussian-form-factor"`, `"tabulated-form-factor"`; results
  carry field spectra, coherency, Stokes (`U = 2Re(R1R2*)`, `V = -2Im(R1R2*)`)
  and `TrajectoryRadiationEvidence` (`TrajectoryRadiationStatus` bits,
  `resolved`, `derivative_valid`, retardation/phase/amplitude/window-edge
  metrics, gridded floor, resource estimate). Execution is bounded by
  `TrajectoryRadiationResources` (`TrajectoryRadiationResourceError`);
  `PreparedTrajectoryRadiation` offers `evaluate`, streaming
  `initialize`/`accumulate`/`finalize` equal to offline evaluation, and the
  coherent observer-time `waveform`. Candidate profile
  `electromagnetics.vacuum-trajectory-radiation`,
  `tools/electromagnetic_radiation_qualification.py`,
  `benchmarks/trajectory_radiation.py`,
  `examples/trajectory_cyclotron_synchrotron_radiation.py`, the
  charged-particle radiation guide, `docs/api/electromagnetics.md` (which now
  also documents `MaxwellFrequencySystem`/`MaxwellFrequencyResult` in place of
  the module dump in the advanced omniphysics page), and the electromagnetic
  radiation source ledger.
- Maxwell Huygens surfaces and far fields (`phydrax.solver.maxwell`): phasors
  follow `exp(-iωt)`. `MaxwellSpectralAcquisition(angular_frequencies, *, sign:
  FourierExponentSign, measure: MaxwellSpectralMeasure, start_time, stop_time)`
  owns every spectral observer's convention; `"time-integral"` applies the
  trapezoid rule over consecutive in-window samples (carrying the previous
  payload and time in `DFTObserverState`) and `"sample-mean"` reproduces the
  former windowed DFT mean. `DFTObserverPlan(probe, acquisition)` replaces
  `DFTObserverPlan(probe, angular_frequencies, *, start_time, stop_time)`;
  callers pass `sign="negative", measure="sample-mean"` for the former values.
  Observers gain `validate_runtime(prepared)`, called by
  `PreparedCompatibleMaxwell`. `MaxwellHuygensBoxPlan(bridge, lower_nodes,
  upper_nodes, acquisition, exterior)` samples a closed `full_3d` box at
  surface-cell centers (tangential `E` from edge circulations, `H` from the four
  straddling faces, both through `SparseLinearMap` gathers) and refuses CPML
  overlap, sources on the surface, dynamic PIC currents, and any constitutive
  law other than the declared lossless `HomogeneousMaxwellExterior`.
  `MaxwellHuygensSurfacePlan(hodge, faces, acquisition, exterior)` does the same
  on closed oriented interior tetrahedral face sets with Whitney
  reconstruction; `MaxwellHuygensSampler` is the capability protocol.
  `MaxwellFarFieldPlan(directions, reference_axis, exterior).evaluate(phasors)`
  returns `MaxwellFarFieldResult` with `field_spectrum[F, D, 2]` on
  `(θ̂, φ̂)`, coherency, Stokes (`U = 2 Re(F_θ F_φ*)`, `V = −2 Im(F_θ F_φ*)`),
  and one-sided `spectral_energy = εc|F|²/π`; `spectral_poynting_energy`
  integrates `(1/π) Re ∫ (Ẽ × H̃*)·n̂ dS`. Signs are fixed by a Hertzian-dipole
  test (pattern, absolute energy, grid convergence, nested boxes, Poynting
  balance). `MaxwellNearToFarPlan` is removed. `TetrahedralMaxwellHodge` now
  records `vertices`, `tetrahedra`, `permittivity`, and `inverse_permeability`,
  and its Whitney assembly uses the correct barycentric gradients `J⁻¹`
  (previously `J⁻ᵀ`, which mis-weighted the edge and face mass matrices on
  cells with non-symmetric Jacobians); unstructured Maxwell results change on
  such meshes. Candidate capability `electromagnetics.maxwell-far-field`.
  Example `examples/maxwell_dipole_far_field.py`, benchmark
  `benchmarks/maxwell_far_field.py`.
- `phydrax.electromagnetics.ColdPlasmaDielectric(scale, *, densities,
  charge_numbers, mass_ratios, magnetic_field, collision_frequencies,
  continuation_steps, polarization_tolerance)`: cold magnetized multi-species
  plasma bound to an `ElectromagneticScaleContract`. `stix_parameters` and
  `dielectric_tensor` return Stix `S`, `D`, `P`, `R`, `L` (complex with
  collisions, `Im n² > 0` absorbing); `refractive_indices(ω, θ)` returns both
  roots of `A n⁴ − B n² + C = 0` in a `ColdPlasmaWaveResult` with branch
  identity (`PlasmaWaveMode` `RIGHT`/`LEFT` by continuation from `θ = 0`,
  `ORDINARY`/`EXTRAORDINARY` from `θ = π/2`, certified by continuing the
  pole-free discriminant root with reported separation and per-step turn),
  unit polarization vectors, `K = iE_x/E_y`, longitudinal components, QL/QT
  discriminant terms, and `ColdPlasmaWaveStatus` bits for evanescent,
  resonant, degenerate, ambiguous, and polarization-undefined roots.
  `characteristic_frequencies` returns every zero of `R`, `L`, `P`, `S` with
  residuals, `resonance_cone` returns `tan²θ_res = −P/S`, and
  `faraday_coefficients` returns Faraday rotation and conversion per unit
  length (`FaradayCoefficients`) from the two mode indices and polarizations.
  Angular frequencies and angles must be float64. See
  `docs/guides_plasma_waves_and_emission.md` and
  `examples/cold_plasma_waves.py`.
- Optical photon Monte Carlo: `phydrax.optics.transport` is one spectral,
  polarized owner. `OpticalMonteCarloPlan(surfaces, medium, *, relativity,
  maximum_interactions, variance_reduction, surface_model, detector_response,
  branch_capacity, photon_batch_size, ...)`, `prepare_optical_monte_carlo`, and
  `simulate_optical_photons(prepared, source, key)` transport
  `OpticalPhotonState` packets carrying position, direction, a transverse axis
  with a unit complex Jones vector on `(e1, direction × e1)`, vacuum
  wavelength, time (`n · distance / c` from the bound
  `RelativityScaleContract`), weight, and a persistent `(id_hi, id_lo)`
  identity allocated consecutively by `launch_optical_photons(...,
  first_identity=...)` with the particle-population reserved-identity rule.
  Scattering and interfaces rotate the Jones vector into the scattering-plane
  and `(s, p)` frames; `maximum_polarization_defect` reports unit-norm and
  transversality. Variance reduction is the explicit
  `OpticalVarianceReduction(interface_branching=Literal["stochastic",
  "expected-split"], roulette_threshold, roulette_survival_probability)`.
  Media, surfaces, detectors, and sources are the `OpticalMedium`,
  `OpticalSurfaceModel`, `OpticalDetectorResponse`, and `OpticalPhotonSource`
  protocols; the tissue configuration implements them with
  `TissueOpticalMedium` (`mu_a`, `mu_s`, Henyey–Greenstein `g`, real `n`),
  `ScalarFresnelSurfaceModel`, `UnitDetectorResponse`, and
  `ExplicitPhotonSource`. Guide `docs/guides_optical_photon_transport.md`,
  example `examples/optical_tissue_reflectance.py`; tests reproduce the MCML
  van de Hulst slab and Giovanelli semi-infinite references.
  `TissueTransportPlan`, `TissueTransportCoefficients`,
  `PreparedTissueTransport`, `TissueTransportResult`, `TissueTransportStatus`,
  `TissueTransportTallies`, `prepare_tissue_transport`, and
  `simulate_tissue_transport` are removed with `optics/transport/_tissue.py`.
  Tissue outputs are re-baselined: random draws are now `derive_key(root,
  SampleAddress(purpose), interaction, id_hi, id_lo, branch)` on the photon
  identity instead of `fold_in` chains on caller `photon_ids`, so per-photon
  histories and finite-sample tallies for a given seed differ from earlier
  releases while their expectations are unchanged; keys must be typed JAX
  keys.
- Spectral optical media (`phydrax.optics.transport`):
  `SpectralOpticalMedium(wavelengths, refractive_indices, absorption_lengths,
  *, rayleigh, henyey_greenstein, mie, wavelength_shifter)` tabulates media on
  one vacuum-wavelength grid with native piecewise-linear interpolation of
  inverse lengths and refuses wavelengths outside the grid.
  `RayleighScattering` samples the polarized dipole law (Cardano polar
  inverse, exact Stokes-conditioned azimuth, Jones `(S1 J_s, S2 J_p)`);
  `HenyeyGreensteinScattering` is the scalar specialization shared with
  `TissueOpticalMedium`; `MieParticles` prepares Lorenz–Mie series per node
  (Wiscombe `N_stop`, Lentz-started downward `D_n(m x)`, Riccati–Bessel
  recurrences, complex `m = n + iκ`) with exact inverse-CDF angular tables,
  runtime `S1`/`S2` at the sampled angle, and `MieTableEvidence` (truncation
  share, Lentz lengths, table normalization/asymmetry residuals, refusal above
  `table_tolerance`); `WavelengthShifter` re-emits isotropically and
  unpolarized with a quantum yield, an exact piecewise-linear emission
  spectrum, and an exponential or delta delay. `lorenz_mie(size_parameter,
  relative_index, cosines)` returns `LorenzMieResult` efficiencies,
  amplitudes, coefficients, and evidence; tests reproduce the Wiscombe MIEV0
  cases. The `OpticalMedium` protocol gains `spectral_support`, and
  `OpticalScatteringSample` gains post-event `wavelengths` and `delays`;
  unsupported lanes stop with `OpticalTransportStatus.SPECTRAL_SUPPORT_EXCEEDED`
  and their weight reported as truncated. Example
  `examples/optical_spectral_media.py`.
- Optical surfaces and photodetection (`phydrax.optics.transport`):
  `UnifiedSurfaceModel(finishes, *, sigma_alpha, specular_spike,
  specular_lobe, backscatter, reflectivity, facet_attempts)` with the
  `OpticalSurfaceFinish = Literal["polished", "ground",
  "polished-front-painted", "ground-front-painted"]` selector is the polarized
  Fresnel boundary (complex `(s, p)` amplitudes of the refractive-interface
  owner applied to the Jones vector, so total-internal-reflection phase and
  ellipticity are carried) and the Geant4 UNIFIED rough surface (Gaussian
  micro-facet tilt, spike/lobe/backscatter/Lambertian branches, front paints,
  surface absorption). `OpticalPhotodetector`, `PhotodetectionPlan`, and
  `detect_optical_arrivals` apply QE(λ), collection efficiency, transit time
  and Gaussian transit-time spread, a gamma single-photoelectron charge, and
  Poisson dark counts to the transport's new `OpticalDetectorArrivals` and
  return the detector `SensitiveHitBank` consumed by `digitize_sensitive_hits`
  (`PhotodetectionResult`, per-event `PhotodetectionStatus`). Protocol
  cutover: `OpticalSurfaceModel.interact(hit, keys)` receives identity-keyed
  per-lane keys and gains `validate_surfaces(surfaces)` (called by
  `OpticalMonteCarloPlan`); `OpticalSurfaceHit` gains `frame_axes` and
  `surface_ids`; `OpticalSurfaceInteraction` gains `reflected_axes` and
  `transmitted_axes`, and `reflectance + transmittance < 1` is now absorbed
  at the surface instead of forced into transmission. `OpticalMonteCarloPlan`
  gains `detector_arrival_capacity`, `OpticalTransportResult` gains
  `detector_arrivals`, and `OpticalTransportStatus` gains
  `DETECTOR_ARRIVAL_CAPACITY_EXHAUSTED`. Tests cover Maxwell boundary
  conditions, the Born–Wolf TIR phase, reciprocity, facet and branch
  statistics, binomial/Poisson/TTS/SPE moments, a light guide, and a
  Lambertian cavity. Example `examples/optical_light_guide_photodetection.py`.
- `phydrax.operators.FreeSpaceConvolutionPlan(kernel, grid, *, softening,
  gradient)`: one Hockney doubled-grid FFT substrate for open-boundary
  convolutions on bounded uniform cell grids with `FreeSpaceKernel =
  Literal["coulomb-igf", "newton-igf", "newton-softened", "biot-savart"]`. The
  `*-igf` kernels are the cell-integrated Green functions of Qiang, Lidia,
  Ryne, and Limborg-Deprey (2006) in closed form; `gradient=True` prepares
  derivative kernels under the same sampling rule so fields are convolved, not
  finite-differenced. `FreeSpaceVortexFFTPlan` and
  `IsolatedCartesianGravityPlan` now own only their scientific semantics over
  this substrate; their duplicated Hockney code is deleted.
  `FreeSpaceVortexFFTPlan` now applies the cell measure to
  `vorticity_density` (its velocity was previously the convolution of the raw
  cell values), takes `velocity_gradient` at construction instead of in
  `evaluate`, and convolves the analytic Biot–Savart kernel derivatives for
  `velocity_gradient` instead of differentiating the padded velocity
  spectrally. Isolated gravity potentials are unchanged.
- `phydrax.applications.accelerator.SpaceChargeIGFPlan(scale, grid, *,
  capacity, maximum_rest_frame_speed)`: native rest-frame space charge.
  `kick(bunch, step_length)` boosts proper velocities with
  `boost_proper_velocity`, deposits macro-charge with multilinear assignment in
  centroid-relative rest-frame coordinates, solves the open-boundary Poisson
  equation with the integrated Coulomb kernel and its integrated gradient,
  back-transforms the field with `boost_fields`, and applies the exact lab
  three-momentum increment `Δ(pc) = q(E + v × B)Δs/β_z`. `SpaceChargeIGFResult`
  reports rest and lab fields, deposited charge, per-particle support, the
  maximum rest-frame speed, and `accepted`. The provider route
  `SpaceChargeKickPlan`/`apply_space_charge_kick` remains distinct.
- Accelerator wakes and impedance replace `LongitudinalWakePlan`,
  `LongitudinalWakeResult`, and `apply_longitudinal_wake` (removed; callers use
  `apply_wake`). `WakeFunctionPlan(kind, zeta_samples, wake_values, *, units,
  causality_convention)` tabulates a causal wake in SI (`WakeKind =
  Literal["longitudinal", "dipolar-x", "dipolar-y", "quadrupolar-x",
  "quadrupolar-y"]`, units `"V/C"`/`"V/C/m"` checked against the kind,
  transverse tables vanishing at zero). `apply_wake(plan, bunch, scale, *,
  bin_count, arrival_time, memory)` binds an `ElectromagneticScaleContract`,
  bins by `zeta` per `AcceleratorConvention`, convolves causally with the
  half-weighted self term, kicks `delta` per physical particle or
  `px/p0`/`py/p0` with source (dipolar) or witness (quadrupolar) offsets, and
  reports bunch energy change, loss factor, causality defect, table truncation,
  and history sufficiency. `WakeMemoryState`/`record_passage` hold a bounded
  ring of passages for multi-bunch/multi-turn wakes inside `lax.scan`.
  `wake_impedance` and `wake_from_impedance` map `W ↔ Z` with the
  `exp(−iωt)` convention through the gridded Type-3 nonuniform Fourier
  transform. `ResonatorWake(R, Q, f_r, *, kind, scale)` gives closed-form
  wakes, impedance, and `loss_factor = ω_r R_s/(2Q)`;
  `ResistiveWallWake(radius, conductivity, length, *, scale)` evaluates Bane–Sands
  short-range wakes with the classical long-range forms beyond `50 s₀`.
- Electromagnetic showers: `phydrax.solver.EMShowerPlan` couples
  `PhotonTransportPlan` and `ChargedParticleTransportPlan` on one voxel
  geometry over bounded generation rounds with fixed-capacity
  `ShowerParticleBatch` launches, identity-ordered compaction of secondaries,
  exact 64-bit child identities `p * stride + e + 1`, atomic capacity/identity
  refusal, and an `EMShowerResult` whose ledger closes
  `primary = deposited + escaped + truncated + stack_remainder` and reports
  photon↔charged transfers, per-generation counts, and every transport result
  and launch batch. `SecondaryStackSpec`/`SecondaryParticleStack` attach
  fixed-capacity per-history secondary stacks: `PhotonTransportPlan(...,
  electron_stack=...)` records photoelectrons (K-shell Sauter angular
  distribution) and Compton recoil electrons (Klein–Nishina kinematics) and
  reports `secondary_electron_energy`; `ChargedParticleTransportPlan(...,
  photon_stack=...)` turns bremsstrahlung tallies into recorded secondary
  photons (leading-order Tsai angle). A full stack reports
  `SECONDARY_CAPACITY_EXHAUSTED` and tallies the refused secondary as
  truncated. `ChargedParticleTransportPlan(..., step_bank_capacity=...)`
  records a `ChargedStepBank` (pre/post position, pre/post `beta`, deposit,
  material, `unrecorded_count`). `PhotonTransportPlan(...,
  compton_kinematics=...)` selects `"free-electron"` or
  `"impulse-approximation"` Doppler broadening from the optional per-material
  `compton_profile_j0` of `RadiationCrossSectionLibrary`. New
  `phydrax.equations` samplers: `sample_sauter_cosine`,
  `compton_electron_cosine`, `sample_compton_profile_momentum`,
  `doppler_scattered_energy`, `sample_bremsstrahlung_photon`. A history keeps
  its first failure status; event/step capacity is reported only for
  otherwise healthy histories. Example `examples/em_shower_slab.py`.
- Photon and charged transport histories are now addressed by persistent
  `(id_hi, id_lo)` identity words through `SampleAddress`/`derive_key`:
  `simulate(..., identities=(hi, lo))` replaces `history_ids=`, results carry
  `id_hi`/`id_lo` instead of `history_ids`, and keys must be typed
  `jax.random.key` values. Random streams, plan IDs (`random_addressing`,
  `step_bank_capacity`, `compton_kinematics`), and consequently sampled
  outcomes change. `PlanarXRayDetectorResult` carries
  `transport_id_hi`/`transport_id_lo`, and sensitive-hit `event_ids` pack both
  words as `int64`.
- `phydrax.special.synchrotron_f(x) = x ∫ₓ^∞ K_{5/3}(t) dt` and
  `phydrax.special.synchrotron_g(x) = x K_{2/3}(x)` for float64 `x >= 0`:
  small-`x` series, twelve log-`x` Chebyshev panels on `[0.25, 64)`, and
  asymptotic series, with analytic all-order custom JVPs from the closed Bessel
  recurrence system. `tools/synchrotron_function_tables.py` regenerates the
  committed table module reproducibly from 30-digit mpmath quadrature and
  records the uniform relative-error bound `3.6e-15`.
- Nonuniform Fourier transforms gain a `"gridded"` Type-1/2 route: the
  exponential-of-semicircle kernel (Barnett, Magland, af Klinteberg 2019) with
  twofold oversampling, width and `beta` chosen from the requested
  `tolerance` split over axes, an FFT, and deconvolution by the kernel Fourier
  transform evaluated with Gauss–Legendre quadrature. The new
  `NonuniformFourierType3Plan` shares the kernel and a gridded Type-2 inner
  transform, and reports a per-target `supported` mask for its declared
  source and target boxes. Gridded preparation reports
  `NonuniformFourierGridEvidence` (requested tolerance, kernel width, fine
  grid, grid bytes, chunk stencil entries), refuses grids above
  `maximum_grid_points` with `NonuniformFourierResourceError`, and refuses a
  tolerance the prepared dtype cannot resolve. `PreparedNonuniformFourier` now
  requires an explicit real `dtype`.
- `phydrax.ElectromagneticScaleContract` composes `RelativityScaleContract` with exact
  `elementary_charge`, `electron_mass`, `vacuum_permittivity`, a charge unit, and
  `constant_set_id`. `si()` gives CODATA 2022 values (`"codata-2022"`). It also
  provides exact `vacuum_permeability`, `vacuum_impedance`, `fine_structure`,
  `classical_electron_radius`, and `schwinger_field`, plus `code_units(...)`, which
  requires every constant explicitly. `unit_si_map()` returns openPMD `unitSI` and
  `unitDimension` pairs. The contract has a canonical `scale_id` fingerprint and
  round-trips through `to_dict`/`from_dict`.
- Core special relativity in `phydrax`: `FourMomentum`, `minkowski_dot`,
  `lower_four_vector`, `MINKOWSKI_METRIC`, and `LorentzFrame` move from
  `phydrax.applications.relativistic_scattering` (re-exports removed; import them
  from `phydrax`). New traced `boost_matrix`, `boost_event`,
  `boost_proper_velocity`, `boost_fields` (`F' = Λ F Λᵀ`), `boost_wavevector`
  (Doppler and aberration), and `transform_spectral_energy` with
  `LorentzSpectralTransform` evidence, which refuses media and truncated
  emission (`SpectralEmissionCompleteness`). `LorentzFrame.boost`, hadronization
  two-body decays, and `BMSFrameTransformation` now use `boost_matrix` /
  `boost_wavevector`; `BMSFrameTransformation.lorentz_matrix` is removed.
- Persistent particle identity: `ParticlePopulationState` adds `id_hi`/`id_lo`
  (`uint32` words of a 64-bit global ID), `parent_hi`/`parent_lo` lineage with a
  `has_parent` mask, and the `next_id_hi`/`next_id_lo` population counter.
  Identity survives deactivation, slot reuse, and slot permutation. Each creating
  event numbers its particles consecutively in request order (slot order for
  `initialize` and `update_particle_population`, ascending event ID for
  `allocate`). New `ParticleAllocationRequest(..., parents=(hi, lo))`,
  `assign_particle_identities`, and `ParticlePopulationStatus.IDENTITY_EXHAUSTED`.
  Field- and impact-ionization electrons record the ionized ion as parent. FLIP
  split children record their cell's receiver as parent. `derive_key` now folds each
  index as one exact `uint32` word. It refuses host integers outside `[0, 2**32)`,
  booleans, non-integer dtypes, and non-scalar indices, so particle keys
  `derive_key(root, address, step, id_hi, id_lo, event)` follow the particle rather
  than its slot.
- Bounded on-disk provider artifacts: `run_pinned_command(..., artifacts=
  PinnedFileOutputs(destination, requests, maximum_total_bytes))` declares file
  outputs as `PinnedFileRequest(path, maximum_bytes)`. After a successful command,
  every declared file is checked against its own cap and the shared total cap. The
  whole set is then exclusively published under the caller-owned destination and
  returned as `PinnedFileArtifact` (location, size, SHA-256, envelope) through
  `PinnedRunResult.file_artifacts` / `file_artifact(path)`; the run evidence records
  each digest. A missing or oversize file, or a destination collision, refuses the
  whole set, publishes nothing, and raises `ExternalRuntimeError`. A failed command
  publishes nothing. File artifacts do not pass through memory, so provider output
  can exceed `max_output_bytes`.
- `phydrax.interchange._openpmd_base` is the shared openPMD HDF5 owner.
  Per-profile standard revisions pin openPMD 1.1.0 for meshes and particles and the
  2.0.0 LaserEnvelope draft at commit `0957997`. Root validation reads 1.x
  extension bitmasks (ED-PIC) and 2.0 extension names, and refuses other standard
  versions as unsupported. It also provides iteration time and `timeUnitSI`, record
  units (`unitSI`/`unitDimension` via `OpenPMDUnit.to_si`/`from_si`),
  revision-dependent grid units (1.1.0 scalar `gridUnitSI`, 2.0 per-axis
  `gridUnitSI` + `gridUnitDimension`), and a bounded structural preflight: depth,
  node, attribute, and decoded-byte budgets, no link aliases, soft/external links,
  or unadmitted filters, and no payload read. The LaserEnvelope adapter now uses
  it: stored code units are converted through `unitSI` and `gridUnitSI`, and
  unsupported-semantic classification uses `OpenPMDUnsupportedError` instead of
  message matching.
- Credible structured two-phase flow: `MACBalancedCapillaryOperator`,
  `StructuredPLICPlan`, `HeightFunctionCurvaturePlan`, reduced-gravity and
  variable-viscosity support, absolute-pressure/interface-geometry accessors,
  the public `alpha_bound_tolerance` admission rule, conservation/work
  evidence, the `advanced_rising_bubble.py` workflow, and Hysing qualification
  tooling.
- `phydrax.bubble_dynamics` with clean, coated, thermal, compressible,
  viscoelastic, dissolving, pinned-surface, cloud, retarded-coupling,
  Bjerknes-force, and far-field-emission routes; public examples cover acoustic
  bubbles, contrast-agent inversion, surface nanobubbles, and bubble clouds.
  `phydrax.equations.NobleAbelStiffenedGasMaterial` supplies the complete
  thermodynamic-material contract used by bubble gas laws.
- Bubble population and acoustic media support:
  `PrinceBlanchCoalescenceKernel`, `LehrCoalescenceKernel`,
  `LuoSvendsenBreakageKernel`, `BubblyMediumDispersionPlan`,
  `solve_bubbly_medium_dispersion`, and `wood_sound_speed`.
- Manifold thin-film transport in `phydrax.interfacial_transport`: prepared
  DDG film surfaces; DLVO disjoining-pressure and black-film equilibria;
  conservative lubrication; symmetric surfactant, Marangoni, and plug-flow
  dynamics; open/wall boundaries; and fixed-topology moving-surface and
  multiregion sheet-slot transfer with explicit status and ledger evidence.
- Single-film optical appearance through
  `phydrax.optics.wave.ThinFilmInterferencePlan`,
  `phydrax.rendering.SpectralColorimetryPlan`,
  `ThinFilmAppearancePlan`, and support-aware `thin_film_surface_colors`.
  `phydrax.artifacts` exposes the existing fail-closed
  `ExternalArtifactPolicy`/`admit_external_artifact` boundary required for
  hash-verified external illuminants. Runnable thin-film and foam-iridescence
  examples retain rejected samples as NaN with owner status instead of
  fabricating colors.
- `phydrax.threshold_dynamics` with periodic Fourier, sparse-label, and mesh
  heat actions; exact/bounded label volumes; gas-diffusive coarsening; and
  explicit energy, extinction, capacity, and rollback evidence. Label states
  bind ordered material, route, preparation, and site identities; uniform
  pair coefficients remain structured without quadratic materialization;
  nonuniform coefficient storage is resource-admitted; sparse exactness uses
  distinct periodic residues and rollback evidence retains current/candidate
  overflow; mesh heat evidence preserves native provenance, convergence, work,
  and storage diagnostics. The shared `InterfaceTensionMatrix`/
  `InterfaceMobilityMatrix` contracts and native `CapacitatedAuctionPlan` use
  stable label identity and certified assignment gaps.
- Resolved bubbly-flow identity, gas-compartment thermodynamics, mixed MAC
  projection, multi-marker transport, drainage-gated coalescence, variable
  surface tension/Marangoni forcing, and evidence-only reduced/resolved
  exchange records in `phydrax.applications.two_phase_flow`.
- N-color color-gradient lattice Boltzmann flow with ordered component IDs,
  pairwise tension/recoloring, `ColorGradientInterfacialFields`, and
  antisymmetric `NearContactRepulsionPlan` work and momentum evidence.
- `phydrax.geometry.multiregion_surface` and
  `phydrax.applications.foams`: labeled non-manifold surfaces, exact validation,
  conservative sparse transfers, volume-constrained equilibrium, transactional
  remeshing/T1/pinch/merge/split events, overdamped and SHAKE/RATTLE dynamics,
  deterministic rupture, circulation-slot vortex air, and Plateau-border
  drainage.
- `phydrax.applications.soap_film_tunnel` for gravity-driven planar film flow
  with meshcore-constrained geometry, open/wire boundaries, film-Mach and
  conservation evidence, cylinder-wake references, and Strouhal uncertainty.
- Cross-track transactions: hard-label-to-multiregion surface extraction,
  biomembrane remeshing through the shared surface-event owner, conservative
  rupture-to-border transfer, support-aware foam rendering, and explicit
  reduced/resolved bubble request and failure records.
- Meshing workflow examples `adaptive_bisection_heat.py`,
  `anisotropic_metric_adaptation.py`, `ale_conservative_remesh.py`,
  `cad_high_order_curving.py`, `boundary_layer_core_mesh.py`, and
  `delaunay_voronoi.py`, linked from the new Workflows section of the meshing
  guide, whose code blocks now run as one sequence. `tools/meshing_qualification.py`
  adds the `bisection`, `device-adaptation`, `metric-adaptation`, `gmsh-metric`,
  `supermesh`, `remap-p1`, `cad-curving`, `boundary-layer`,
  `gmsh-boundary-layer`, `predicates`, `triangulation`, `distribution`,
  `forest-amr`, `omega-h`, and `omega-h-distributed` scenarios (source/target
  identities, `QualificationRuntimeIdentity` with the meshcore build, quality
  before/after, conservation and transfer properties, resources, and explicit
  missing-dependency records); `tools/meshing_benchmarks.py` adds the
  `host-bisection`, `local-metric`, `optimization`, `predicates`,
  `boundary-layer`, `high-order-certification`, `provider-worker`, and
  `repartition` cases.
- Boundary layers: `phydrax.meshing.BoundaryLayerControl` binds a `LayerSchedule`
  to a wall scope with an explicit `BoundaryLayerRoute` (`EXACT_SWEEP`,
  `CAD_EXTRUSION`, `ADVANCING`, `PROVIDER`), `BoundaryLayerCollisionPolicy`
  (`FAIL`, `TERMINATE_LOCALLY`, `REDUCE_THICKNESS`, `MERGE`), and
  `BoundaryLayerCornerPolicy` (`FAN`, `SMOOTH`, `REJECT`).
  `prepare_boundary_layers` grows native advancing layers from triangle or
  quadrilateral walls: dihedral ridge/corner classification, visibility-optimal
  column directions (simplex QP through `phydrax.optim`), fan columns and corner
  patches at convex features, stretch-bounded concave corners, curvature and
  BVH-nearest medial proximity limits, weighted Laplacian smoothing, pyramid and
  tetrahedron termination templates, transition pyramids on quadrilateral caps,
  and per-layer Bernstein validity plus exact-predicate intersection
  certification; failures carry the offending wall vertices and locations.
  `BoundaryLayerMesh` exposes the certified cells, the exact cap, and
  `BoundaryLayerEvidence` (thickness measured as exact wall distance; the
  `layer_active` mask marks requested layers carried by at least one surviving
  column, and layers carried by none report NaN thicknesses and growth rates).
  `GmshProvider.fill_boundary_layer_core` fills the core with the cap and outer
  boundary fixed (bitwise node and exact face-conformity checks) and returns
  `boundary-layer`/`core` zones with `wall`, `layer-core-interface`, and `outer`
  patches. `GmshProvider` realizes ADVANCING and PROVIDER (boundary-layer
  extrusion) controls around closed BRep walls, lowers planar PROVIDER controls to
  a Gmsh `BoundaryLayer` field with measured first-layer thickness, growth, and
  layer-count compliance (`SurfaceMeshingSpec.layer_controls`), and
  `prepare_boundary_layer_extrusion` partitions exact CAD extrusions of planar
  walls into an `EXACT_SWEEP` slab (`BoundaryLayerExtrusion`).
- Device adaptive simplex epochs: `phydrax.discretization.MaskedSimplexMesh`
  (capacity-bucketed simplex layout with activity masks and packed sibling
  half-facets) and `AdaptiveSimplexState` with module-level compiled
  `refine_adaptive_simplex` / `coarsen_adaptive_simplex` (conformity closure in
  one `while_loop`, prefix-sum ID issue, FILTERED_DEVICE child validity) keyed
  by the static `AdaptiveSimplexLayout` of an `AdaptiveSimplexPolicy` bucket.
  Status flags accumulate in `AdaptiveSimplexState.status_flags` /
  `DeviceMetricState.status_flags`: a failed call (capacity, closure bound,
  protected conflict, invalid geometry) rolls every array back but records its
  terminal flags, every later call on that state is refused on device
  (collectively on parts), and the commits raise the mapped `MeshingFailure`
  (RESOURCE_EXHAUSTED, INVALID_SPECIFICATION, QUALITY_REJECTED) instead of
  committing a failed epoch as unchanged. `NEEDS_HOST_RESOLUTION` is resolved at
  commit by exact host orientation of every committed cell, which rejects the
  epoch unless all cells are certified positive; pass-limited coarsening commits
  as PASS_LIMIT. A source-preserving request whose operations were all rejected,
  stalled, or pass-limited keeps that status rather than becoming the converged
  UNCHANGED status.
  `phydrax.meshing.prepare_adaptive_simplex` / `commit_adaptive_simplex` bind a
  certified source to the device and commit one `MeshAdaptationResult` with one
  transfer; the new `MeshAdaptationRoute.DEVICE_BISECTION` commits the meshes,
  lineage, and hierarchy of `NATIVE_BISECTION` byte for byte, and
  `DEVICE_METRIC_2D` runs the planar metric passes on device.
  Device metric capacity overflow restores the exact accepted arrays, grows
  the static workspace at a host barrier, and retries the same operation.
  `partition_adaptive_simplex`, `refine_adaptive_simplex_parts`, and
  `commit_partitioned_adaptive_simplex` retain owner-local meshes, exact
  interpolation/lineage, measures, ownership and execution state without
  assembling a global candidate. Periodic commits require an exact quotient
  and whole-orbit closure witness. `MeshAdaptationPolicy` gains
  `device_policy`, and its `predicate_mode` defaults to EXACT for host routes
  and FILTERED_DEVICE for device routes. Host and device bisection share one set
  of Maubach templates.
- Masked solver routes on `MaskedSimplexMesh`: `MaskedFiniteElementPlan`,
  `assemble_masked_finite_element` (P1 mass/stiffness with pinned identity rows on
  inactive DOFs), `constrain_masked_dofs`, `evaluate_masked_fv_geometry`,
  `masked_fv_flux_divergence`, and `evaluate_masked_fv_conservation` (capacity-route
  stage ledger); compiled identity is the layout signature, never the active count.
- Galerkin L2 projection of a scalar Lagrange field between non-matching triangle
  or tetrahedron meshes. `phydrax.discretization.prepare_l2_projection_target`
  prepares the `PreparedL2ProjectionTarget` once per target field: the exact target
  mass, its reverse Cuthill-McKee symbolic Cholesky plan and numeric factor (status
  and pivot diagnostics), a condition estimate, and the target DOF measures.
  `prepare_l2_projection_transfer(source, prepared_target, refinement, field_name=...)`
  assembles only the exact mixed mass on the overlap simplices of a
  `PreparedCommonRefinement` and forms the `FiniteElementL2Projection` primal
  (`M_T^{-1} B`, pullback `B^T M_T^{-1}`, payload axes as one multi-right-hand-side
  block); one target artifact serves every source field and refinement.
  `refresh_l2_projection_target` refactors moved target geometry with an unchanged
  DOF structure through the native sparse factorization refresh, reusing the
  symbolic plan and the module-level compiled factorization, condition, and
  target-solve kernels. Prepared target and projection constructors are
  preparation-owned, preventing same-shape masses, factors, or mixed operators
  from being recombined without their scientific binding. Constant/linear
  preservation and conservation are claimed from the certified coverage. The
  `remap` benchmark case warms the original action before its refresh snapshot,
  then reports cold and refreshed target preparation, both first and warmed
  actions, actual refresh compilations, factor and plan bytes, and retained
  mixed-mass bytes.
  `FiniteElementTopologyTransfer.primal` now accepts any unbatched linear operator
  (claims certified through actions, positivity only from sparse coefficients,
  `action_condition` scaling), and `apply`/`pullback` carry payload axes as one
  column block.
- Fixed-topology mesh motion selects an explicit `FiniteElementMeshMotionRoute`
  through `FiniteElementMeshMotionPolicy(route=...)`: `HARMONIC` (graph Laplacian),
  `LINEAR_ELASTICITY` (matrix-free finite-element elasticity with Jacobian stiffening
  `E = (J_max / J)**chi`), `WINSLOW` (inverse harmonic map with an inversion barrier,
  implicit Newton–Krylov), `MMPDE` (Huang–Russell moving-mesh PDE equilibrium for a
  monitor, SER pseudo-transient continuation with relaxation time `tau`), and
  `PRESCRIBED`. `FiniteElementMotionExtension` owns the prepared route and returns
  `FiniteElementMotionExtensionResult` with native solver status; every route is
  differentiable in the boundary displacement and MMPDE monitor parameters.
  `FiniteElementMeshMotionPlan.realize(..., monitor=...)` drives MMPDE and
  `certify(coordinates)` returns the host-epoch Bernstein certificate.
- `MotionValidityPlan`, `MotionValidityPolicy`, `MotionValidityEvidence`, and
  `MotionValidityStatus` are the single traced accept/reject owner of fixed-topology
  motion (signed corner Jacobians of every standard cell kind, finiteness,
  displacement). FE mesh motion, `FixedConnectivityMotionPlan`, and
  `VariablePatchGeometryPlan` consume it; `FiniteElementGeometryEvidence` is removed
  and `FiniteElementMeshMotionPolicy` takes `validity=MotionValidityPolicy(...)`.
- `FixedConnectivityMotionPlan` and `VariablePatchGeometryPlan` take
  `motion_policy`/`monitor`: non-prescribed routes move only the boundary through the
  supplied map and extend it with the shared motion route, keeping mesh velocity an
  exact time JVP so the GCL holds by construction.
- `MeshMotionMonitor`, `MeshMotionMonitorPolicy`, `MeshMotionAssessment`,
  `MeshMotionDecision`, `MeshMotionAdvance`, and `advance_mesh_motion` assess moved
  meshes (certified Jacobian ratio, quality degradation, displacement, boundary
  residual), relocate/untangle through `optimize_cell_mesh`, and escalate to a
  `MetricMeshAdaptation` whose transition feeds the solver transaction.
- Target-matrix mesh optimization supports prism, pyramid, and polygon corner frames
  and polyhedral face-centroid star simplices; metric-alignment targets use each
  corner's ideal-cell frame.
- Riemannian mesh metrics are owned by `phydrax/meshing/_metric.py`
  (`MeshMetricField` moved from sizing). `MeshMetricField` certifies its declared
  size and anisotropy bounds at construction on the `verify_dense_properties`
  spectrum (dtype-epsilon, condition-scaled roundoff only; violations raise) and
  carries no gradation bound: requested gradation belongs to
  `MetricGradationPolicy` or provider options (`MmgOptions.gradation` is Mmg's
  hgrad with or without a metric), and `size_field_metric(field, scope)` takes no
  gradation. `normalize_mesh_metric(metric, *, policy,
  adjacency, coordinates, vertex_volumes)` takes an explicit
  `MetricNormalizationPolicy` (size and anisotropy bounds, target complexity
  `sum_i V_i sqrt(det M_i)` met by the native bracketed root, gradation, and
  opt-in symmetrization/indefinite projection of untrusted `MeshMetricSamples`)
  and returns `MetricNormalizationEvidence` with every clamp and repair count.
  `grade_mesh_metric` enforces edge-length-aware physical or metric-space growth
  by an exact minimum-first relaxation (scalar) or Alauzet grow-and-intersect
  sweeps (anisotropic). `MetricGradationStatus` distinguishes convergence,
  hard-bound conflict, and sweep exhaustion; success additionally requires the
  a-posteriori maximum violation to meet tolerance, and
  `MetricGradationError` withholds an executable field on failure. Added
  `combine_mesh_metrics` (canonical simultaneous-reduction intersection
  returning `MetricCombinationResult`, whose field exists only when
  `MetricCombinationEvidence` reports no hard-bound conflict and whose
  permutation-independent identity uses canonically sorted input IDs),
  `interpolate_mesh_metric`, `metric_edge_lengths`, and `lp_metric_from_hessian`
  (Loseille-Alauzet `L^p` metric with explicit indefinite/zero Hessian
  handling). All spectral and SPD decisions use `phydrax.linalg`; adaptation
  requests, `BackgroundMetricControl`, and the Mmg and Omega_h plans accept only
  a certified `MeshMetricField`.
- `phydrax.discretization.fem` adds superconvergent patch recovery for P1/P2
  Lagrange fields on simplices: `prepare_gradient_recovery` (fixed-capacity vertex
  patches, two-ring enlargement of singular or ill-conditioned fits, one batched
  patch factorization), `recover_gradient`, `recover_hessian` (recovery of the
  recovered gradient, symmetric part with asymmetry evidence),
  `recovery_error_estimate` (Zienkiewicz-Zhu indicators), and
  `dual_weighted_residual_indicators` (enriched adjoint solved through
  `phydrax.linalg.solve_adjoint`), with `FiniteElementRecoveryEvidence`.
- Native meshing core `phydrax-meshcore` (`native/meshcore`, C++20 plain C ABI
  loaded through `phydrax._meshcore`, optional extra `phydrax[meshcore]` or
  `PHYDRAX_MESHCORE_LIBRARY`): Shewchuk adaptive exact predicates with
  index-ordered symbolic perturbation, exactly classified convex polygon,
  tetrahedron, and halfspace clipping moments, and exact Delaunay, regular, and
  constrained Delaunay (Ruppert/Chew) triangulations. `phydrax.geometry` adds
  `orient2d`/`orient3d`/`incircle`/`insphere` with `PredicateMode` (`FILTERED`,
  `FILTERED_DEVICE`, `EXACT`), `DelaunayTriangulation`,
  `ConstrainedDelaunayTriangulation`, `VoronoiDiagram`, `PowerDiagram`,
  `DiagramCells`, and `TriangulationEvidence`; `GeometryPrecisionPolicy` gains
  `predicate_mode`. Convex-polygon and tetrahedron intersections drop their
  extended-precision stages and the polygon `tolerance` argument: orientation
  decisions go through the policy's predicates (exact with meshcore, otherwise
  unresolved signs return `UNCERTAIN_PREDICATE`), `PredicateEvidence` reports
  the predicate mode and counts, and polygon areas are correctly rounded.
  `phydrax-meshcore` is released in lockstep with phydrax (`phydrax[meshcore]`
  pins the identical version); the loader reports a library of another release
  or one missing a bound C ABI symbol as `MeshcoreUnavailableError`. No C++
  exception crosses the C ABI (a refused allocation is `CAPACITY_EXCEEDED`, a
  rejected argument `INVALID_ARGUMENT`, anything else `INTERNAL_ERROR`) and
  counts whose row offsets overflow are `INVALID_ARGUMENT`; CTest covers
  allocator failure and runs under ASan/UBSan with `-DPHX_MC_SANITIZE=ON`.
- `phydrax.geometry.prepare_common_refinement` certifies the common refinement
  (supermesh) of two `CellMesh` instances of any 2D/3D block mix: convex pieces
  or exactly certified vertex cones per cell, float64 BVH broad phase, batched
  meshcore clipping, and CSR rows grouped by target cell with overlap measures,
  first moments, optional second moments and exact simplex partitions, certified
  cell measures, and global IDs (`PreparedCommonRefinement`). Failures are
  statuses, never repairs (`CommonRefinementStatus`: invalid geometry,
  uncertain predicates, native failures, double coverage, coverage gaps against
  `CommonRefinementCoverage`, resource refusal under `CommonRefinementPolicy`
  candidate/accepted-pair/memory limits), with `CommonRefinementEvidence`.
  meshcore adds `polygon_intersection_simplices` and
  `tetrahedron_intersection_simplices` (C entry points
  `phx_mc_*_intersection_simplices`), which return the moment fans as exact
  simplex partitions. `tools/meshing_benchmarks.py --case supermesh` scales the
  build with the cell count.
- Implicit, OpenVDB, Poisson, and Manifold surface providers: `ImplicitMeshingPlan.execute`
  runs in process and publishes `result.geometry.coordinates` as the JAX
  realization, so result observables differentiate with respect to design
  parameters along the fixed route; `discover_implicit_surface` is vectorized
  (batched lattice field, one-program ITP root isolation, 256-configuration
  dual-cell tables, batched QEF small solves, one batched orientation gradient)
  and takes self-intersection candidates from BVH overlap of reachable dual-cell
  boxes instead of all face pairs; implicit fingerprints hash array bytes.
  `ManifoldProvider.execute(operands, operation, *, vertex_properties=...)` performs
  n-ary booleans and publishes transferred vertex properties per face corner
  with barycentric transfer evidence. `OpenVDBProvider` ingests voxel bricks in
  bulk and offers `OpenVDBLevelSetRebuild`. `PoissonReconstructionSpec` adds
  `density_trim_quantile`, `threads`, and `boundary` (`PoissonBoundaryCondition`),
  and results publish per-vertex sample density. The benchmark case
  `implicit-discovery` scales discovery with lattice resolution.
- Added the machine-learning interoperability qualification runner
  `tools/ml_interoperability_qualification.py`. It runs the scenarios of the 24
  gates in `tests/integration/test_ml_interoperability_qualification.py` (all gates
  or a `--gate` subset, optionally in parallel) and binds each gate's outcome into
  one content-addressed `phydrax.qualification` record chain: support tuple,
  zero-unqualified-scenario criterion, campaign start, raw observation, campaign
  observation, and evidence, validated for causality. The report uses a logical
  clock, so an unchanged build, environment, and outcome set reproduce it byte for
  byte.
- Completed the machine-learning interoperability gates. G4 drives continuous and
  fixed-step discrete dynamics from one bound learned vector field and trains a
  `NeuralFeedbackPolicy` through a differentiable rollout whose gradient matches
  finite differences. G5 exposes a neural operator's proposal and the native
  Newton correction of a finite-element problem as field views. G9 feeds one
  learned face closure the finite-element facet traces of a field view and refuses
  a field with a mismatched port. The new G21 shows DEM and reactive CFD-DEM replay
  mismatches invalidating cotangents while preserving the primal and the forward
  replay evidence.
- Added the guide `docs/guides_ml_interoperability.md`: array roles, explicit
  freeze, model state, lanes, intrinsic execution contracts versus bound authority,
  ports, regularity, precision, randomness, objective admission, proposals versus
  authoritative results, external tiers, and the qualification gates.
- Added solver objectives in `phydrax.solver`: `SolverObjective` (implicit
  solution maps), `RolloutObjective` (unrolled rollouts), and
  `AlgorithmicWorkObjective` (fixed-work solver iterations with the
  `algorithmic_work_loss` residual-reduction loss and a precision-aware stopped
  floor), all built on `AbstractSolverObjective`. Each holds the trained component
  as a separate PARAMETER child and binds it into a fixed prepared solve per
  evaluation, with a frozen realization, declared route and objective kind, an
  explicit `AcceptedResultPolicy`, and failure reduction into support and
  rejection counts. `SolverObjectiveEvaluation` reports value, support, primal
  status, derivative evidence, and binding identity.
- Added `train_components(tree, objectives, optimizer=..., steps=..., key=...)`,
  which trains components through solver objectives on the one accepted-update
  training kernel with the `FunctionalSolver.solve` optimizer union and optional
  checkpoint resume; mixed-authority trees need one compatible objective per
  authority group. It returns `ComponentTrainingResult`.
- Added `phydrax.uq.posterior_problem_from_solver_objective`, a fail-closed
  residual-valued posterior over a component's parameters for EKI and
  distribution-evolution consumers; derivative-free and gradient consumers are
  never switched silently.
- Added fixed-trip native Krylov: `DifferentiationPolicy("algorithmic")` on native
  PCG, projected PCG, GMRES, and FGMRES runs the same gated steps in static-length
  scans. Gram-Schmidt and Givens loops run the static restart length with
  exact-zero masks, each FGMRES restart cycle and Arnoldi step is a checkpoint
  unit, and PCG uses square-root block checkpointing, so reverse mode
  differentiates the executed iteration across restart boundaries. Iterates,
  iteration counts, and status match the unchanged early-exit route used by every
  other mode. Benchmark: `benchmarks/linalg_fixed_trip_krylov.py`.
- Added initial-guess providers: the ACCELERATOR slot
  `phydrax.linalg.AbstractInitialGuessProvider` with `HistoryInitialGuess`,
  `LearnedInitialGuess`, and one `InitialGuessDiagnostics` type.
  `solve(..., initial_guess=provider)` compares the proposal's true residual with
  the native zero guess on device, keeps the zero guess unless the proposal is
  finite and strictly better, stops the selected guess, and reports
  `LinearSolveResult.initial_guess`. `phydrax.nonlinear.select_initial_state`
  applies the same rule to nonlinear initial states with domain validity.
- Added `phydrax.nonlinear.implicit_fixed_point_result`: stopped Picard/Anderson
  primal iterations, a custom root on `g(x, theta) - x`, required tangent and
  adjoint policies for `I - dg/dx`, C1 and branch-margin admission of mapping
  components, and no switch to Newton.
- Added `phydrax.continuation.accepted_point_sensitivity`, the implicit derivative
  of one accepted branch point with its continuation coordinate fixed.
- Added differentiable receding-horizon MPC:
  `phydrax.control.prepare_receding_horizon_mpc_sensitivity` runs the audited
  `RecedingHorizonMPC.solve` with cold-started dense windows, prepares one
  `PreparedQPSensitivity` per window, and composes them through the exact affine
  state handoffs into `PreparedMPCSensitivity` with `jvp`/`vjp` over
  `LinearQuadraticControlProblem`-shaped tangents. Only dense compilations with
  zero solver regularization and no warm start are admitted (`DensePrimalDualQP`
  active-set or barrier KKT, or `MPAXraPDHG(unroll=True)` algorithmic), and the
  complete derivative is refused unless every window is valid, OPTIMAL, and
  regular.
- Added `phydrax.control.prepare_control_linearization`, a matrix-free
  `PreparedControlLinearization` whose `[A B]` and `[C D]` Jacobians are
  `JacobianLinearOperator` values, and
  `phydrax.control.linear_quadratic_problem_from_discrete_dynamics`, which
  linearizes a Euclidean discrete transition along an operating trajectory into a
  `LinearQuadraticControlProblem` and refuses failed transitions.
- Added arbitrary-normal finite-volume face closures: the neutral
  `AbstractFaceClosurePlan` slot, `ArbitraryNormalFaceClosurePlan` evaluated with a
  `FaceFluxContext` (unit normal, positive face measure, grid-normal velocity,
  Cartesian axis, geometry and frame identity), and the optional construction-certified
  `SymmetrizedFaceClosure`. Structured, mapped, block-AMR, triangle, unstructured,
  moving, and overset owners apply one closure at every face site; a learned closure
  trains inside the prepared dynamics as the only parameter lane. Euler,
  compressible Navier--Stokes, and homogeneous-mixture gas systems implement the
  explicit `AbstractNormalFrameSystem` capability used by face-normal-frame closures.
- Added `LearnedStepCorrection`, a learned accepted-step transform: a model
  proposes a correction of the native fixed-step candidate, native checks
  (finiteness, support, declared conservation invariants, lower bounds, and a
  stability bound relative to the native increment) admit it as one
  transaction, and a rejected proposal keeps the native candidate with
  `LearnedStepCorrectionReason` bits in the new `transform_admissibility`
  evidence of fixed-step results, rollouts, and solutions. It never retries,
  never uses the coarse residual as an accuracy certificate, and trains
  through checkpointed fixed-step rollouts with frozen admission decisions.
- Added `MODEL`-authority constitutive slots `AbstractConstitutiveModel` and
  `phydrax.equations.fem.AbstractLocalImplicitMaterial`. `ConstitutiveModel` and
  `LocalImplicitMaterial` are their fixed analytic implementations;
  `LearnedConstitutiveModel` and `LearnedLocalImplicitMaterial` hold a learned
  model child bound to the slot with unit-carrying ports, admit only models with
  classical `C^1` regularity, deterministic randomness, and a declared precision
  contract, return per-site admissibility headers, and poison derivatives
  (including the exact-JVP consistent tangent) at invalid sites.
  `MaterialIntegrationPlan` accepts any constitutive slot implementation and is
  neutral, so learned laws train through implicit mechanics.
  `AbstractTransportClosure`, `AbstractMPMConstitutivePlan`, and
  `AbstractImplicitMPMConstitutivePlan` are neutral `MODEL` slots.
- Frozen learned providers gain an explicit trainable counterpart:
  `LearnedClosureBindingPlan.as_trainable_binding()` returns a
  `TrainableLearnedClosureBinding`, and
  `LearnedChemicalTransitionPlan.as_trainable_binding()` returns a
  `TrainableLearnedChemicalTransitionPlan`; both keep the artifact's ABI,
  schema, normalizer, manifests, and identities, and never modify the artifact.
  The artifacts are now `ExplicitFreeze` holders. `PreparedSpectralDriftHook`
  holds its binding (constructor takes the binding instead of a predictor and
  `binding_id`), and a conservative-face `ArbitraryNormalFaceClosurePlan` holds
  its binding as the correction child, so in either deployment a frozen
  predictor stays fixed and a trainable one trains.
- Solver, state-space, control, and meshing extension points are now owner
  component slots. `AbstractPreconditioner` and `AbstractNonlinearUpdate` are
  neutral `ACCELERATOR` slots whose composites (precision cast, multigrid
  levels, subspace-correction terms, block factorizations) keep learned
  children PARAMETER; `AbstractTransitionKernel` and `AbstractObservationModel`
  are `MODEL` slots; `AbstractControlParameterization` and the new
  `phydrax.meshing.AbstractMeshProposer` are `DECISION` slots.
  `FunctionNonlinearUpdate` is the canonical callable and learned update: models
  in its callable module are bound to the update slot
  (`component_contracts()`), its capabilities derive from their execution and
  derivative contracts, and success still requires a finite proposal that the
  original problem accepts. Added `phydrax.stochastic.ModelObservationLocation`
  (learned observation location with unchanged ensemble-transform numerics),
  `phydrax.control.NeuralFeedbackPolicy` (learned state feedback).
- `phydrax.meshing.LearnedMeshProposer` supports source-bound named feature
  columns and learned marking, size, metric, and coordinate proposals; all remain
  untrusted until the native candidate, transfer, and independent physical gates.
- Added discrete field views: `PreparedFieldReconstruction` owns exact
  coordinate evaluation, support geometry, value port, regularity, evidenced
  maximum derivative order, trace policy, pointwise query evidence, and the
  exact coefficient transpose; `DiscreteFieldFunctionView` binds coefficients to
  an explicit equivalent `GeometryDomain` and exposes `as_domain_function()`
  (an exact derivative rule that refuses unsupported orders and invalid queries)
  and side-bound `trace(points, side=..., cell_ids=...)`. Finite-element fields
  are evaluated from native tabulation and DOF routes at arbitrary points located
  by `PreparedSimplicialCellLocator` (which now reports every containing cell and
  accepts cell masks) or an explicit `AbstractCellLocator`; `C^0` facet
  gradients require an owner, neighbor, or average trace. Sums with other fields
  require matching value ports (units, frame, axes). FE point interpolation moved
  to its own module and gained arbitrary component shapes and exact physical
  derivatives.
- Added `TensorSpectralDiscretization.evaluate` and `derivative_at` for
  arbitrary-point canonical synthesis (prepared normalization, sign, and mode
  ordering; periodic wrapping; out-of-box queries fail) and
  `prepare_spectral_field_reconstruction` for smooth spectral field views.
- Added `NeuralImplicitRegion`: a certified neural implicit region whose weights
  live in the geometry `DesignState`, with explicit bounds, negative-inside sign
  margins, constructed or declared Lipschitz and evaluation-error bounds,
  discovered topology identity (`ImplicitRegionTopology`), normals only for
  evidenced `C^1` networks with gradient margins, and `recertify` that rejects
  topology changes. Geometry domains remain FIXED.
- Added model execution contracts (`ModelExecutionContract`,
  `ExecutionCapabilities`, `ComponentPrecisionContract`, `RandomnessContract`)
  separate from bound component contracts (`AbstractComponentSlot`,
  `ComponentContract`, `ComponentBinding`). Network, fitted ML, Trefftz,
  layer-potential, and Equinox-wrapped families declare regularity from their
  layers and activations; learned chemistry, learned stress, MHD closures, and
  learned transitions return admissibility headers and derivative contracts.
- Added one canonical derivative vocabulary at the package root: derivative
  surfaces, gradient levels, routes, regularity with polynomial-degree algebra,
  `DerivativeContract` meet/compose/admission, branch-differentiation policies,
  objective kinds, component authorities, capability evidence requirements, and
  construction certificates.
- Added semantic value ports (`ValuePort`, `ModelPorts`, `PortMapping`,
  `resolve_port_mapping`) with derived views for ML schemas, operator fields and
  queries, dynamics state/input layouts, domains, discrete field spaces,
  geophysical fields, and closure schemas.
- Linear solve results and temporal differentiation evidence report canonical
  derivative contracts; input-convex networks emit a construction certificate.
- Added native quantum Hall workflows spanning Haldane, Kane--Mele, and
  Hofstadter lattices; Chern, time-reversal Z2, ribbon, and Bott topology;
  matrix-free projected-sphere pseudopotential spectra and gaps; monopole-sphere
  Landau-level-mixing VMC; conserved-charge cylinder DMRG; periodic-lead
  multi-terminal transport; and finite-width Coulomb form factors.
- Added a native resource-bounded scaled-Taylor exponential action with
  operator-only plan/prepare/refresh reuse, fixed-capacity differentiable
  execution, explicit norm and truncation evidence, and matrix-free augmented
  exponential/phi combinations for affine and semilinear evolution.
- Added a three-dimensional compressible kinetic production surface with
  positive guided D3Q39, entropic D3Q343, filtered thermal D3Q33, full-range
  quasi-equilibrium Prandtl closure, safeguarded entropy roots, explicit KBC
  variants, integral-frame remapping, population-axis partitioning, bounded
  worksets and storage policies, AMR/mapped/moving-geometry contracts,
  species/radiation/ablation coupling, checkpoints, IREE export, VTK output,
  and bounded rendering/video adapters.
- Added `ArtifactBindingIdentity`, the one binding identity of a frozen or
  published model: its `SemanticProvenance`, the `NumericRevision` of its
  dynamic content, and its `ExecutableSignature`, recorded together. Functional
  checkpoints, operator training checkpoints, and native operator artifacts
  record it at publication and recompute it on load, failing closed on any
  mismatch; `ScientificArtifactEnvelope` and lifecycle `ModelManifest` accept
  it whole. `ExecutableSignature(static_callables=...)` and
  `PoolExecutionSignature(static_callables=...)` identify callables compiled into
  an executable through `callable_payload`, so statically held weights are part
  of the executable while dynamic weights change only the numeric revision
  (qualification gate G22).
- Plugin registration is public once at the root: `OperatorArchitectureCodec`,
  `register_operator_architecture_codec`, `operator_architecture_codec`,
  `operator_architecture_codec_for`, `register_artifact_value`,
  `artifact_value`, and `artifact_value_id`. Lookups are exact type or object
  identity with no base-class, name, or entry-point fallback.
- External model tiers: every external invocation is admitted against declared
  `ExecutionCapabilities` before it runs (host-only refuses jit/vmap/grad/jvp/vjp)
  at `ExternalOperatorAdapter` (now requiring capabilities and an
  `ArtifactBindingIdentity`), `OperatorExecutionPlan` (a compiled strategy
  requires jit), `OperatorContextModel`, `IREEExecutable`, and the new
  `phydrax.export.HostInferenceAdapter` and `load_onnx` (`phydrax[onnx-inference]`,
  optional DLPack transport). `phydrax.nn.models.FunctionalJAXAdapter` holds
  PARAMETER and MODEL_STATE lanes with an explicit inference mode; the
  `EquinoxModel` `StateIndex` error names it. Staged external adjoints
  `ExternalPrimalStage`/`ExternalAdjointAction` refuse replay mismatches;
  `DAFoamAdjointAction` adds `DAFoamDesignVariableKind`, canonical ordering,
  shape-preserving totals, and `replay_id`; providers without an adjoint report
  derivative-free alternatives (gates G6, G7, G13).
- Added the `phydrax.graph.facet_adjacency` bridge (`FacetAdjacency`): finite-volume
  owner/neighbor cells and finite-element interior facets become an
  `EdgeRelation` with a shared topology ID and `GraphIR.from_edge_relation`.

### Changed
- `import phydrax` is lazy and device-inert: it applies the process configuration
  and joins a launcher-requested process set without discovering devices, and
  subpackages load on first use. Hub package facades defer their re-exports, so
  every public subpackage imports directly without import cycles; deferred loads,
  including nested facades, run under the process-wide numerical settings and
  default device, never a caller's scope; cold artifact restore loads built-in
  registrations on demand. An explicit `JAX_ENABLE_X64=0` is now respected
  (Phydrax still enables x64 otherwise), and `JAX_NUM_CPU_DEVICES` selects forced
  CPU topology.
- Exact dtype forms keep their declared width: JAX forms such as `Float64` follow
  the effective x64 setting when checked or converted, including after
  `config.configure` or inside `config.context`, and NumPy host forms such as
  `HostFloat64` always require their exact width.
- Breaking: `MortonNeighborQueryPlan`, `MortonRadiusRelationPlan`, and
  `MortonRadiusShellWitnessPlan` are constructed from a `MortonSourcePlan`, and
  their `query`/`certify` methods accept only `PreparedMortonSources` from that
  plan; raw source points and source mask/ID arguments are removed, and query plan
  identities change. `MortonPlaneScheduleState.point_order` and
  `MortonPointHierarchyState.point_order` are `PreparedMortonSources`; the embedded
  `encoding` is removed in favor of live `points` and storage-order
  `sorted_coordinates`.
- `PreparedUniformFMMStructure` holds prepared streamed near/far relations instead
  of point-pair routes and relation execution states; Cartesian FMM plan, structure,
  and interaction-plan identities change. Accepted far pairs are appended to fixed
  capacity buffers instead of concatenated per refinement step.
- `LaplaceMultipolePlan3D` identities include the translation route, and resource
  evidence includes translation table and workspace bytes.
- Omitted `LinearDerivativeSolvePolicy` tolerances resolve from the coordinate
  dtype (relative `max(1e-8, 10 * eps)`, absolute `1e-10`), so float32 implicit
  derivatives, including Spineax cuDSS matrix-value JVPs/VJPs, no longer fail
  float64-scale residual checks and return NaN. Float64 effective defaults and
  explicit tolerances are unchanged; solve provenance reports the effective
  derivative tolerances, and default policy and plan identities change.
- `AdjointLinearOperator` preserves positive-definite and semidefinite claims, so
  certified SPD systems remain admissible to PCG adjoint solves.
- Direct primal solves are no longer charged derivative-only Krylov basis bytes
  per right-hand side; implicit derivative solves enforce that budget for their
  actual right-hand-side count when they execute.
- Process startup sets the default matmul precision to `"highest"` unless
  `JAX_DEFAULT_MATMUL_PRECISION` is set or the process already selected one, so
  float32 contractions no longer default to TF32 on NVIDIA GPUs;
  `config.snapshot().matmul_precision` reports it. Contractions traced without an
  explicit precision now carry `Precision.HIGHEST` in their jaxprs.
  `FunctionalPrecisionPolicy()` defaults to `"highest"`; `"default"` still selects
  JAX's backend default explicitly.
- Bound exact gravity target rows and quadratic-ringdown time batches with explicit
  chunk controls; replace dense FEL wake products with exact FFT convolution.
- Use linear-workspace Limber tails, finite-width Coulomb recurrences, polymer
  contour-lag accumulation, stable contact key ranges, and streamed scenario
  assignment; evaluate only requested AAD curvature diagonals. Coulomb result
  fingerprints may change at roundoff; physical-input identities remain unchanged.
- Prepare London/Pearl sparse local actions and reusable curvature evidence;
  admit dense KKT storage by bytes and dimension or use native matrix-free solves.
  London and PTV execution policies intentionally participate in plan identity,
  separately from physical PTV trajectory identity.
- Bound mapped-defect differentiation and Newton workspace with Chebyshev actions
  and Newton–Krylov, use sparse radial Jacobians, and refuse full spectra above
  declared budgets while preserving solver and stability evidence.
- Tile exact periodic Ewald pair/translation sums and differentiated forces/stress;
  default Kubo to budget-derived frequency tiles with direct parallel evaluation
  when they fit, preserving both optical poles and sum-rule evidence. Ewald
  policies enter plan identity; Kubo execution evidence has a separate policy identity.
- Geometry queries stream polygon validity and ray parity, reuse prepared segment
  hierarchies and refitted triangle BVHs, and consume selected closest geometry
  rather than full pair tables. BRep winding retains its measured dense route.
- Interface distance metrics derive both default tiles from validated
  `interface_workspace_bytes` (2 MiB); full-fit pairs use the dense computation
  without tile loops, while explicit positive source/target caps remain selectable.
- Exact graph radius/kNN candidates and line-graph endpoint joins avoid dense
  rejection tables while preserving radius boundaries, ties, and edge order.
  Graph queries derive source/target tiles from `query_workspace_bytes` (4 MiB),
  using a whole-axis parallel sort when the pair workspace fits. Graph-transfer,
  regional-processor, and geometry-architecture defaults inherit this policy;
  budgets and optional tile fields intentionally change static model identities.
- Balanced and unbalanced Sinkhorn default to `block_size="auto"` under a
  validated 128 MiB `sinkhorn_workspace_bytes` policy. Full-fit cost/kernel work
  uses the dense route; explicit integer tiles and `None` (dense) remain available.
  Provenance records the executed tile (`None` for dense) and workspace policy.
- Automatic non-float32 measure-aware attention admits dense scores under an
  8 MiB `attention_workspace_bytes` budget and derives bounded source tiles above
  it. Float32 fused and explicit dense/tile selections remain available;
  attention wrappers and architectures inherit automatic optional tile defaults.
- Process-memory compression uses axis slicing and local Kraus contractions
  rather than expanded Kronecker selectors, preserving failure and leakage evidence.
- Exact ML neighbors, KDE, and density clustering derive tiles from positive
  `workspace_bytes` budgets (4 MiB by default); small admitted cases use one tile.
- Spectral clustering defaults to certified matrix-free `RestartedLanczos`;
  explicit `DenseEigh` is budget-admitted. Spectral recipe identities and
  `ClusterDiagnostics` archive templates change to retain eigenvalue, residual,
  and method evidence; unresolved eigenspaces report invalid/nonconverged results.
- Polygon, planar-segment, and fixed-topology BRep persistence templates now carry
  prepared query hierarchies; source model and revision identities are unchanged.
- Cut-cochain transfers use budgeted component SVD actions with one global relative
  singular cutoff; map IDs hash transfer inputs and solver policy instead of dense
  outputs. Connected components retain quadratic factor storage up to the budget.
- Prepared spline, structured transfer, Fourier split-form, and field-reconstruction
  persistence templates use sparse/local-support representations and must be
  recreated. Input/configuration and documented operator IDs remain unchanged;
  Fourier certificate-derived IDs may change at roundoff.
- Direct layer-potential plan and report identities include explicit target policy
  and workspace metadata; recreate persistence templates with their new fields.
- Residual-graph curvature is a deterministic factor-local operator, with
  operator damping and matrix-free Schur/LSMR solves; dense materialization is
  explicit and byte-admitted. Curvature persistence leaves intentionally change.
- Structured optimization and KKT sensitivity use sparse derivative actions and
  prepared matrix-free linearizations, with explicit bounded dense-SVD selection
  and retained rank, condition, convergence, and refusal evidence.
- Filter interior-point trial derivatives use selectable bounded batches, while
  rejected trials retain value-only evaluation and accepted derivative reuse.
- MPC compiles sparse by default; differentiable and dense-method MPC requires
  explicit bounded dense compilation. MPC and iLQR policy identities record the
  selected representation, route, and admission budgets.
- MAC segmented shadowing defaults to workspace-admitted `auto`: dense SVD within
  the existing 512 MiB ceiling, exact block-banded QR least squares above it.
  Explicit routes retain their behavior; plan identity records policy/budget and
  result identity/evidence records the resolved route. Banded rank admission
  reuses certified singular lower bounds without weakening threshold certificates.
- Private nonlinear open-loop game stationarity uses multiplier-weighted VJPs;
  qualification derivatives use owner controls and active rows while preserving
  case parallelism and KKT certificates.
- Structured Laplace stores diagonal or low-rank precision state and applies
  covariance and sampling scales without dense reconstruction. Full curvature
  remains dense; structured result archive leaves and their fingerprints change.
- Fixed and adaptive stochastic spectral actions use bounded probe batches and
  absolute-index keyed addressing. Historical keyed samples intentionally change;
  samples are invariant to execution batch size and requested probe capacity.
- Batched matrix-function `auto` uses actions; explicit `dense` execution requires
  workspace admission. Resolvents solve RHS blocks directly, and repeated-spectrum
  eigenspace derivatives use confluent divided differences.
- `MaterializationPolicy.max_workspace_bytes` defaults to 64 MiB and participates
  in solve, eigen, SVD, constraint, multigrid, preconditioner, convex, Galerkin, and
  dense-local bordered identities. Existing policy-derived identities change,
  including Anderson fixed-point method IDs that embed their linear policy.
  Randomized SVD construction/audit sketches and default eigen start/repair draws
  are addressed by plan identity, so their samples change with this payload.
- PDE parameters record their value representation in the canonical problem IR;
  problem hashes and finite-difference compilation IDs change accordingly, and
  the pinned finite-difference dynamics compilation IDs are updated.
- Breaking constitutive cutover: J2, Drucker–Prager, and Mohr–Coulomb histories
  store six packed `C_p⁻¹` entries plus hardening (width 7). Canonical finite-strain
  MCC replaces simplified MCC: `ModifiedCamClayParameters(mu0, alpha0, M, lambda,
  kappa)` uses raw slopes, stress-based initialization, and width-9 history
  (`C_p⁻¹`, `p_c`, `p0`, `e0`).
- Breaking evidence cutover: `GeneralizedNewtonianLaw.viscosity` returns
  `GeneralizedNewtonianEvaluation`, not an array; `HermitianFunctionResult`
  includes `derivative_valid`. Spectrum diagnostics are nondifferentiable and
  precision evidence is static metadata.
- Contact geometry callbacks are dynamic PyTree leaves, intentionally changing
  representation and fingerprints; array-bearing callbacks are not static.
- `OperatorCorrectionBinding.binding_id` fingerprints the numerical contents of
  its residual and correction transfers; previous binding identities are not
  retained.
- CNO and UNO derive their operator contract from their `ConvolutionSupportPlan`:
  bounded plans admit nonperiodic uniform axes in `fit_operator` and contract
  validation, while periodic plans keep the registered contract unchanged.
- `SchwarzDecompositionTraining(relaxation=...)` accepts `AitkenRelaxation`;
  `FunctionalDecompositionState` and its checkpoints carry the Aitken increment and
  relaxation (absent for fixed relaxation). Aitken requires one shared trace
  quantity, validates finite bounds, and retains the previous relaxation on a
  non-finite candidate.
- Equation compilers share one exact field-dependence analysis: field-free
  subexpressions have degree zero (including non-integer powers of coefficients),
  `u**0` is affine, and field-dependent exponents or unknown field-dependent
  operations are nonlinear rather than misclassified as field-free.
- Periodic production turbulence statistics include spectral-viscosity
  dissipation shells, totals, and the numerical-dissipation fraction. The
  streamed statistics vector grows from 6 shell arrays plus 51 scalars to 7 shell
  arrays plus 54 scalars, so production plan, runtime, and manifest identities
  change and checkpoints written before this change are refused at restore.
  `IncompressibleSpectralDiagnostics` and `BetaPlaneBudgets` gain always-present
  spectral-viscosity terms.
- Finite-volume `"harmonic"` face interpolation is now the distance-weighted
  series transmissibility `(h_l + h_r) k_l k_r / (h_l k_r + h_r k_l)`, so face
  flux is exact across piecewise-constant coefficients on nonuniform axes; values
  on uniform axes are unchanged up to rounding. Periodic wrap faces use the wrap
  center distance. `ConservativeDiffusionPlan` and every consumer of
  `FaceCoefficientPlan` change numerically on nonuniform grids with coefficient
  jumps.
- `PDEParameter` stores explicit canonical representation metadata (defaulting to
  scalar for one component and vector otherwise), so one-component vectors are
  representable in 1-D divergence contracts. PDE IR parameter records and
  canonical hashes change; prior payloads without `representation` are refused
  rather than inferred during restore.
- `TravelTimeGraphPlan.solve` runs on `ShortestPathFieldPlan` (host Dijkstra with
  a device forest adjoint) instead of a fixed V−1-sweep relaxation; the local loop
  and `iteration_count` are removed. Fixed source margins remain `+inf`, descendants
  ignore irrelevant incoming cycles at that root, and exact competing paths report
  zero inherited margin. `TravelTimeResult` now retains field status, reachability,
  Bellman residual, and dual residual; `derivative_available` follows certified
  field regularity.
- Implicit derivatives of certified Euclidean SPD `PCG` plans solve their tangent
  and cotangent systems with native PCG, reusing the primal preconditioner, instead
  of restarted GMRES. Independent true-residual acceptance and fail-closed
  derivative behavior are unchanged; other square-system routes keep GMRES.
- Implicit Krylov derivatives of `LinearSystem` solves apply the stopped primal
  operator to each derivative column (cotangents through its VJP transpose)
  instead of embedding every column in the full right-hand-side block. Memory and
  operator work for k right-hand sides drop from O(k²) to O(k) block columns; on a
  128×128 grounded Laplacian with 32 columns, backward compiler temporaries fall
  from 1.49 GB to 128 MB and time by about 10×. Least-squares stationarity keeps
  block embedding.
- `phydrax.special.dawsn` evaluates real arguments with
  `jax.scipy.special.dawsn`, public since JAX 0.11.0, instead of a vendored copy
  of the same Cody--Paciorek--Thacher kernel. Finite values and derivatives are
  unchanged; Phydrax retains dtype promotion, the signed-zero limits at infinity
  with zero derivative, and the complex continuation. `wofz` keeps its own
  kernel because the JAX implementation forms an overflowing exponential in the
  discarded upper-half-plane branch.
- Point Poisson's dissipative example now explicitly binds native point-primary
  tensor axes, `SBPDerivativePlan(interior_order=2)` and `SBPGridNorm`, rather
  than using an unstable constrained degree-one GMLS derivative. The new
  `prepare_tensor_point_sbp` bridge checks actual native grid/family ownership,
  explicit cloud grid-row IDs, geometry, volume norm and signed face cubature.
  Passing generic constrained SBP identities no longer authorizes global
  continuum stability; algebraic values and native residual/status evidence
  remain available. Q2 support now declares native tensor SBP method/geometry
  identity. Historical unstable q1 artifacts remain failed; measured errors,
  original-load diagnostics and source corrections are preserved.
- Dissipative point Poisson uses actual weak natural-boundary equations:
  Neumann/Robin nodes retain volume loads, boundary flux loads use declared
  measures, and Robin coefficients contribute to the stiffness. Explicit
  `sbp=PointSBPDerivatives` binds admitted full derivative/quadrature evidence
  to `PointDiffusionOperator` and `PointCloudPoissonPlan`. The result's
  `continuum_consistent` distinguishes an authorized stable native realization
  from raw algebraic convergence, including generic constrained SBP. Prepared SBP values
  now bind cloud/revision identity, so stale same-shaped clouds are refused.
  Weak side/interface/periodic-seam row replacement is refused; the explicit
  collocated interface and periodic realizations remain available. The SBP
  fields and consistency evidence change prepared PyTree/fingerprint structure.
- Complete the participant-evidence cutover in cardiovascular FSI consumers
  and the square implicit-root call in GCRODR. Example reports now declare their
  actual field types and validate retained evidence instead of hiding states
  behind `dict[str, object]`.
- `solve_sparse_triangular` executes the level schedule that
  `analyze_sparse_triangular` computes. It runs one sequential step per block
  of same-level rows instead of one per row. `SparseTriangularAnalysis` gains
  `level_schedule` and `transpose_level_schedule`: rows ordered by level, then
  index, and packed into fixed-width blocks. The analysis picks the block width
  from a static cost model. One step's gather is capped at 65,536 entries per
  right-hand side, and padded slots at twice the row count. Single-row blocks
  always meet both caps, so the schedule never refuses. Each row still reduces
  its CSR entries in column order. Single-right-hand-side solutions are
  bitwise equal to the row-sequential route. With four right-hand sides at
  n = 64k, the batched entry sum differs by at most 1.7e-16 relative.
  Reverse-mode derivatives accumulate cotangents in a different but
  deterministic order (4e-16). On a 13-neighbor 2-D cloud with about 500 levels
  per 16k rows, one lower solve at n = 4k/16k/64k takes 0.49/2.5/6.1 ms instead
  of 0.82/29/93 ms. Gauss-Seidel, ILU/IC, and sparse LU/Cholesky factor solves
  inherit the speedup. Gauss-Seidel and sparse-factorization storage estimates
  include the schedule arrays.
- `SparseCoordinateOperator` built from host topology prepares a fixed-width,
  output-major row-gather layout per apply direction: by target for `mv` and by
  source for `transpose_mv` and `adjoint_mv`. Each output sums its routes
  sequentially in route order with a loop-carried accumulation, which is
  deterministic on every backend. On CPU the scalar results are bitwise equal
  to the previous scatter. Complex and matrix-fiber applies differ at roundoff.
  A direction whose widest row would pad past twice its routes plus outputs,
  or a relation built from traced indices, keeps the route scatter. Resident
  storage includes the layout. For a CSR-ordered operator with 1e5/1e6
  entries, `mv` drops from 0.50/4.1 ms to 0.20/1.8 ms, and `transpose_mv`
  stays at parity (0.25/1.6 ms). With fully shuffled route order, `mv` at 1e6
  entries is about 1.2x slower (1.4 to 1.7 ms) because the coefficient gather
  is random. The operator PyTree gains the two layout leaves; `operator_id` is
  unchanged.
- Eager `phydrax.linalg.solve` with a native Krylov or block-Krylov provider
  runs everything after preparation, including the implicit-derivative rule,
  through one stable module-level compiled entry with prepared arrays and
  right-hand sides as dynamic arguments. Repeated solves, numeric refreshes with
  unchanged structure, and repeated derivatives no longer re-trace and recompile
  the Krylov loops: a warm 300×500 min-norm LSMR solve drops from 5 s to 0.02 s
  and its right-hand-side gradient from 9 s to 0.04 s, with bitwise-identical
  results.
- `SparseLinearMap` and `SparseCoordinateOperator` count their coalesced
  canonical entries from the host relation at construction and keep the count
  as static structure. Planning and `estimate_operator_action_cost` no longer
  rebuild canonical storage (unchanged byte counts) and work when a prepared
  sparse operator is a `jax.jit` argument. Operator identity, cost estimation,
  and canonical storage refuse traced relations with a `ValueError` naming the
  missing host topology instead of a tracer conversion error.
- Meshfree elasticity is solved by an auxiliary-space preconditioner by default.
  `MeshfreeElasticityPlan(preconditioner=MeshfreeElasticityPreconditioner)`
  defaults to `"auxiliary"` in 2-D and 3-D (`"multigrid"` in 1-D, `"ilu"`
  selectable). `meshfree_auxiliary_stiffness` assembles the SPD linear-simplex
  stiffness of the same coefficient on a qhull Delaunay triangulation of the
  cloud, screened by the new `phydrax.geometry.SimplexQualitySubcomplex`
  (`minimum_quality=0.1`; slivers below that normalized volume-length ratio are
  excluded unless needed for point coverage or facet connectivity, reported as
  `MeshfreeAuxiliaryStiffness.quality: SimplexQualityEvidence`).
  `meshfree_auxiliary_builder` composes a damped-Jacobi (relaxation 0.45)
  meshfree hierarchy on lumped-mass-scaled interior rows with an exact
  elimination of the trace rows
  (`PointBlockSystemPlan(auxiliary=MeshfreeNearNullspace(...))`). Default 3-D
  traction elasticity needs 49/60 GMRES iterations at 1000/8000 points (166
  unscreened at 8000); preparation at 3-D 8000 points fell from 14313 s to
  857 s and the warm solve from 138 s to 8 s. Roller plates converge in 71, 85
  and 124 GMRES iterations at 289, 1024 and 4096 points; collocated multigrid
  and ILU are refused from 1024 points.
- `MultiplicativeSubspaceCorrectionPreconditioner` skips the zero-correction
  operator action of its first term, and subspace-correction builders no
  longer assemble the local Galerkin block of a term whose local solver is
  already prepared (its cost estimate no longer counts that unassembled block).
  `collocation_stability_assessment(..., restart=)` sets the iterative
  shift-invert GMRES restart; default block systems pass their own budgeted
  restart `min(200, n)`.
- Traction and Robin rows of `MeshfreeElasticityPlan` and
  `MeshfreeHyperelasticPlan` use boundary ghosts by default
  (`traction_route: MeshfreeTractionRoute = "ghost"`).
  `PointBlockSystemPlan(ghosts=PreparedPointGhostLayer)` keeps the PDE at every
  free point and places each component's condition, divided by the ghost offset,
  in the row of a ghost unknown. At a corner between two traction faces the
  shared ghost lies on the bisector of the components' declared normals
  (`PointGhostLayerEvidence.direction`, `component_normals`), and cancelling
  normals are refused. Results publish `ghost_values` /
  `ghost_displacement` and `ghost_extension_defect`.
  `PointBlockSystemPlan` now runs the square-collocation spectral assessment
  (`stability`, default `"require-assessment"`). Square traction collocation
  (`traction_route="square"`) is refused there: a jittered 9×9 patch has 4 of
  its 16 nearest eigenvalues with `Re < 0`. The ghost route admits it.
  `MeshfreeHyperelasticPlan.residual`/`linearize` take the `(unknown_count, d)`
  equation unknowns, and `extend` fills ghosts from the extension law.
- `DelaunayTriangulation(provider=TriangulationProvider)` adds `"qhull"` (scipy)
  beside `"meshcore"`. `TriangulationEvidence.meshcore_identity` is renamed
  `provider_identity`, and `provider` is recorded. Planar reconstruction uses the
  canonical owner.
- Periodic Cartesian covers attach a `PeriodicIdentification` to their wrap
  pairings and emit a one-patch self-seam for an undivided periodic axis.
  `PairedSupport` admits equal patch IDs only for an identified periodic seam,
  audits the identification shift, and exposes `source_side`, `target_side`, and
  `self_seam`; self-seams are excluded from `SubdomainCover.adjacency` and atlas
  edges, and physical two-sided interface bindings refuse them.
- Smooth forms carry explicit twist and an always-present coefficient axis.
  Metric Hodge stars no longer require an orientation; converting between twisted
  and untwisted forms requires an explicitly declared orientation.
- Cochain Hodges are dynamic diagonal or sparse metric operators. Relative complexes
  restrict both differentials and pairings before inversion, and numerical refresh
  reuses admitted sparse structure and stable binding identities.
- Graph cochain payloads lower the canonical discretization; spectral and harmonic
  algorithms use native linear algebra. Operator-learning field payloads persist
  canonical form identity and reject obsolete cochain specifications.
- Native Adam defaults use a single explicit-dtype Optax boundary; callers supplying
  their own external optimizer retain their provider contract.
- The integrate conversion's time unit is declared once on
  `CouplingGraph(time_unit=...)` / `PartitionedCouplingDeclaration(time_unit=...)`.
- `AbstractCouplingLaw.prepare` receives `interface_owners`; law runtime
  inputs are declared through `runtime_inputs` and must be parameter-bound.
- `CouplingPort` physical ports use `measurement=CouplingMeasurement`;
  `measure`, `measure_unit` and `temporal_transfer` are removed. Conservative
  transfers are certified by `L_target P = L_source`; ledgers carry one row
  per component (`CouplingState.budget_row_ids`); the cell-average-only
  restriction is gone. Endpoint/waveform conversions must be declared on
  `CouplingExchange(temporal=...)`.
- `MeasurementComparisonResult` reports `noise_model`, `whitening`, a
  factor-backed `whitened_residual`, `quadratic`, `logdet_covariance`,
  `log_likelihood`, `active_value_count` and `active_set_consistent`;
  `standardized_residual` is removed. Data without uncertainty compare as
  unquantified; `MeasurementComparisonPlan(reference_scale=...)` declares
  least-squares weighting; correlated covariances must be declared on the
  active values.
- `DistributedPICFieldSolver(...)` is replaced by
  `distribute_pic_field_solver(...)`, which publishes exactly the protocols
  its configuration supports.
- `SideRepresentation` adds `cell-average` and `face-state`;
  `PreparedIsogeometricDiscretization.prepare_side_trace` acts on the public
  control layout.
- `FactorizedVirtualElementOperator.materialize_buckets` is replaced by
  `local_tensors`.
- `FunctionalSolver.solve(optim=...)` is annotated to accept Phydrax
  least-squares and scalar iterative methods.
- Non-selector aliases introduced in this release use canonical Python 3.12
  `type` statements. Closed `Literal` selectors retain runtime
  `typing.TypeAlias` values so `typing.get_args` remains the canonical source
  of members; the selector and structural-contract audits now recognize both
  syntaxes. CSR and PSATD preparation are split into validation,
  geometry/execution, and kernel phases, and distributed PIC no longer
  constructs a fresh inner `jax.jit` wrapper on each map call.
- `SpectralHuygensBoxPlan` samples each tangential `E` component at its own
  staggered edge points (no interpolation) and interpolates the paired `H`
  across the face with the fourth-order stencil `(−1, 9, 9, −1)/16`: the
  Hertzian-dipole far-field error drops from 4.6 % to 1.5 % at nine cells per
  wavelength. Huygens boxes must stay two cells clear of a PML, and the `J = 0`
  check watches the tangential face edges and the normal edges crossing
  them. `PreparedSpectralHuygensBox` takes a `current_gather`.
- The PSATD PML keeps the Gauss law: the divergence its split-field damping
  creates is booked as `SpectralMaxwellState.absorber_charge`/
  `absorber_magnetic_charge`, supported in
  `PreparedSpectralMaxwell.absorber_support` (the layers dilated by the stencil
  half-width for finite order; for infinite order the global divergence is
  confined to the layers by a static curl-free correction). The spectral
  constraints are full-grid residuals against the Gauss plus declared absorber
  and antenna charges (no interior mask), and `project_gauss` keeps the
  declared charges. Before, the interior Gauss residual grew by spectral
  leakage of the layers' divergence (to `3e-3` of the charge density in 300
  steps) and failed PIC constraint tolerances; it now stays below `1e-13`,
  with the reflection unchanged. Infinite-order PMLs need a layer at least two
  cells thick.
- `SampledPlaneCurrentAntennaPlan` no longer requires a nonperiodic normal
  axis; the compatible (cochain) preparation refuses one.
- `PICFieldAdvance.charge` is the start Gauss charge moved by the step's
  current alone; the PIC particle↔field charge check is incremental, so
  induced wall, conduction, plasma, and CPML charge the field holds is not a
  defect, and the deposit↔Gauss pairing uses the current-driven charge.
- `PICOpenBoundaryPlan.apply` requires `kinetic_energy=(start, end)`; an
  absorbed particle records the energy interpolated to its hit fraction
  (relativistic `(γ − 1)mc²` from the PIC runtime).
- `ownership="diagnostic-only"` is refused for electromagnetic PIC: the
  self-consistent field solver claims the resolved radiation.
- Reduced Maxwell nonperiodic axes use the skew-adjoint zero-pad difference
  pair (lower wall reads zero, forward difference reads zero beyond the last
  cell) in curl, divergence, and charge; the reduced 2-D charge follows the
  Gauss charge of the stepped field. Reduced 2-D PIC with bounded axes pairs
  to roundoff, initializes and projects through the per-axis eigenbasis of the
  reduced Poisson operator, and `ReducedPICTransferPlan` projects 2-D currents
  with that operator (`laplacian_bases`).
- Time-dependent FEL space charge is evaluated from the current particles at
  every step as the kick `K(Δz)` at the center of the Strang step (replacing
  the constant per-slice rate computed once at the entrance).
  `FELSpaceCharge(bunch=None, *, transverse, harmonics=0, radial_extent=0.0,
  radial_cells=100, azimuthal_modes=0, transverse_tolerance=1e-2)` combines
  intra-slice harmonic longitudinal space charge (the Genesis 1.3 version 4
  short-range model in the mean-motion frame `γ_z = γ_r/√(1 + a_w²)`: a radial
  finite-volume solve for the grid model, the uniform-disk reduction
  `1 − 2I₁K₁` for the one-dimensional model) with the X3 bunch-scale field
  (every particle at its slice center, boosted with `γ_z`; open windows,
  capacity slices × particles). The X3 transverse kick (∝ 1/γ_z²) is applied
  or omitted by the `FELTransverseSpaceCharge` selector; its accumulated
  ratio to the entrance rms `u⊥` is reported, and an omitted kick above
  tolerance raises the new `FELStatus.TRANSVERSE_SPACE_CHARGE_OMITTED`.
  `FELTimeDependentResult.space_charge_rate` is replaced by
  `space_charge_gain[z, s]`; `FELTimeDependentEvidence` gains
  `space_charge_cells_per_sigma` and `transverse_space_charge_ratio`.
  `run_genesis4` maps longitudinal space charge onto Genesis `&efield`.
- `SpaceChargeIGFPlan.kick`/`evaluate` take `frame_lorentz_factor` (a
  quasi-static frame other than the bunch reference) and refuse bunches whose
  rest-frame rms size falls below `minimum_cells_per_sigma` (default 3) grid
  cells on any axis; `SpaceChargeIGFResult`/`SpaceChargeIGFKick` report
  `cells_per_sigma` and `resolved`.
- `FrequencyMaxwellOperator` takes `boundaries=` (`MaxwellBoundaryPlan`,
  including `support` masks: perfect-conductor identity rows, zeroed PMC `H`,
  impedance conduction `YE`) and `solve(method=...)` with
  `FrequencyMaxwellSolveMethod` `"krylov"` (GMRES, default) or `"direct"`
  (exact sparse assembly by structural coloring of the curl-curl pattern,
  reusable `sparse_coloring()`, native sparse LU). `FrequencyMaxwellPowerLedger`
  gains `boundary_power`; the Hermitian eigen path refuses perfect-conductor and
  impedance boundaries.
- `ElectromagneticPICState` gains the required trailing `processes` tuple of
  process states (`ElectromagneticPICPlan.initialize_process_states`); the
  moving window shifts it and openPMD import restarts it (declared adapter
  loss). `PICEnergyLedger` gains trailing `created_rest_energy` and
  `field_exchange`, and its `defect` is
  `total + radiated + created_rest_energy − field_exchange − previous_total`.
  `PICProcessStage` gains `"creation"`.
- Compatible Maxwell tracks declared source magnetic charge: source magnetic
  currents (Huygens, mode, antenna sheets) carry physical surface divergence,
  so `MaxwellAuxiliaryState` gains `magnetic_charge` on the magnetic-divergence
  cochain, advanced with the `B` half kicks (`∂q_m/∂t = −d(M)`);
  `PreparedCompatibleMaxwell.pack(..., magnetic_charge=None)` and
  `magnetic_charge_count` expose it. The magnetic Gauss law is `d(B) = q_m`:
  `magnetic_constraint(state)` and the diagnostics report `d(B) − q_m`, and the
  minimum-norm projection (still run for non-preserving materials, boundaries,
  or CPML) targets `d(B) = q_m`. Sources no longer carry
  `magnetic_closedness_preserving` (removed from the prepared source contract,
  `PreparedMaxwellSource`, `MaxwellPairedCurrentSourcePlan`,
  `MaxwellHuygensSourcePlan`, and `PreparedPICMaxwellCurrentSource`), so source
  magnetic currents never trigger the global projection; a fully 3-D antenna beam
  on a 48×48×64 grid runs projection-free with the declared-charge defect at
  roundoff. Runtimes with an elided projection no longer prepare the
  minimum-norm solver: under the automatic policy `pack` checks that the initial
  flux matches its declared charge (a traced error otherwise; use the `"project"`
  mode to project a non-closed initial flux) instead of projecting it.
- `RelativityScaleContract.si()` now declares ħ as exact SI h/(2π), stored as a
  40-significant-digit rational (`1.054571817646156391262428003302280744723e-34`,
  float64-correctly rounded) instead of the truncated `1.054571817e-34`. SI ħ,
  α (now CODATA 2022 α⁻¹ = 137.035999177(21) within 1σ; previously ~4σ off),
  Schwinger field and every ħ-derived quantity shift by ~6.1e-10 relative, and
  the SI relativity/electromagnetic `scale_id` fingerprints (and any artifact
  fingerprint embedding them) change.
- `PICEnergyLedger` gains `radiated` (after `magnetic_field`) and its `defect`
  is `total + radiated − previous_total`; `ElectromagneticPICState` gains the
  required trailing `field_history`; `ChargedPropagationResult` gains
  `radiated_energy_history` and `radiation_flags_history`, and the
  `ChargedPropagationPlan` identity includes its radiation reaction.
- Graded-index rays are the isotropic specialization of dispersion rays:
  `RefractiveIndexHamiltonian(field)` (`H = ½(|p|² − n²)`) and
  `GradedIndexRayPlan` (now a `StrictModule` binding it to kick–drift–kick).
  `GradedIndexRayState`, `GradedIndexRayEvidence`, `GradedIndexRayResult` and
  `PreparedGradedIndexRay` are replaced by `DispersionRayState`,
  `DispersionRayEvidence` (`field_covered` → `medium_covered`, plus root,
  index and status evidence), `DispersionRayResult` and
  `PreparedDispersionRay`; `CurvedSchlierenPlan` takes a
  `PreparedDispersionRay` and checks the Hamiltonian's coordinate frame.
  Geometric and optical lengths integrate `|∂H/∂p|` and `p·∂H/∂p`, which
  differ from the previous `n`-based trapezoid by the Hamiltonian drift;
  graded-index plan identities change. `RayFanPlan` is a `StrictModule`.
- PIC filter protocol: `AbstractPICFieldFilter` operations take the prepared
  solver (`filter_charge(solver, charge)`, `filter_current(solver, current)`,
  `filter_field(solver, field)`), and `validate_solver` is replaced by
  `continuity_report(solver) -> PICFilterContinuityReport`.
  `PICParticleCochainTransferPlan` replaces its `assignment` argument with
  `shape_order`; transfer and current plan identities include the shape order.
- `SymplecticMapPlan` checks symplecticity with the form of its
  `AcceleratorConvention`: `δ` is conjugate to the positive-early longitudinal
  coordinate, so `"positive-late"` maps with dispersion carry the opposite
  longitudinal sign, and conventions without a `"positive-late"`/`"positive-early"`
  sign or the canonical momentum normalization are refused. Field-map
  tracking and wake kicks share the same convention validation.
- `LorentzDrudeMaxwellConstitutivePlan(electric_poles, /, *, magnetic_poles,
  permittivity_infinity, permeability_infinity)` takes `MaxwellLorentzPoles`
  (the positional frequency/damping/strength arrays and the `permeability`
  keyword are removed); `DispersiveMaxwellState` gains `magnetization` and
  `magnetization_velocity`; `drude_maxwell_constitutive` accepts spatial plasma
  frequencies and takes `permeability_infinity`. Plan fingerprints include
  the strengths.
- `FrequencyMaxwellOperator` takes a `StructuredCochainBridge` or cochain,
  uses the law's `frequency_response`, requires `ω > 0`, and no longer takes
  `material_state`; `dissipated_power` is replaced by `power_ledger`.
  Lorentz–Drude, magnetic-loss conductive, and linear-gain laws now support
  the frequency domain; the Hermitian eigen path refuses stretched, lossy, or
  dispersive responses.
- `MaxwellCPMLPlan.prepare(bridge, layout, wave_speed)`: the CPML profile uses
  `σ_max = (m + 1) c ln(1/R) / (2 L)` with the physical layer thickness `L` and
  the runtime's wave-speed bound `c`. The old per-cell `σ_max` ignored grid
  spacing and wave speed, so time-domain CPML results and term fingerprints change.
- `energy_rate` of dispersive constitutive laws is the rate of the complete
  stored energy, so `power_balance_residual` closes with material dissipation.
- `ElectromagneticPICPlan(solver, *, species, processes, boundaries, recorders,
  filters, ownership, precision, ...)` is the single explicit electromagnetic
  PIC runtime over any PIC field solver, with species as
  `ParticlePopulationState` + persistent identities. It replaces the old
  cochain-only constructor, `ReducedElectromagneticPICPlan`/`State`/`Result`
  and `UnstructuredElectromagneticPICPlan`/`State`/`Result`.
  `ElectromagneticPICState` carries `species`, `field`, `boundaries`,
  `wall_charge`, `recorders`; `ElectromagneticPICDiagnostics.particle_maxwell_charge_defect`
  is renamed `particle_field_charge_defect` and gains `process_charge_defect`,
  `processes`, `field_successful`, `process_successful`. The cochain example is
  bitwise unchanged. `PICMovingWindowPlan(pic, axis)` shifts through
  `PICWindowShift` and operates on `ElectromagneticPICState`.
  `ChargeConservingCurrentPlan.deposit` accepts runtime `macrocharge` and
  `active_mask`. `SemiImplicitPICPlan` (ECSIM) remains a separate runtime.
- `tools/pic_qualification.py` report: `boris_speed_defect` is renamed
  `pusher_speed_defect` (worst over every `RelativisticPusher`); adds
  `electromagnetic_continuity_defect`, `particle_field_charge_defect`,
  `gauss_defect`, `deposit_gauss_pairing_defect`.
- Thermal synchrotron moved to `phydrax.electromagnetics`:
  `ThermalSynchrotronModel`, `ThermalSynchrotronCoefficients`,
  `ThermalSynchrotronDomain`, `ThermalSynchrotronEvidence`,
  `ThermalSynchrotronReferenceEvidence` and `ThermalSynchrotronUnitContract` are
  no longer exported by `phydrax.applications.astrophysics`; the model and unit
  contract bind the CODATA 2022 SI `ElectromagneticScaleContract` instead of a
  `RelativityScaleContract` (model and unit fingerprints change; values are
  unchanged). `invariant_synchrotron_coefficients`/`InvariantSynchrotronCoefficients`
  are renamed `invariant_emission_coefficients`/`InvariantEmissionCoefficients`
  and also accept SI `ThermalFreeFreeCoefficients`. Both gain `gray_means`.
- `ThermalBremsstrahlungGrayOpacityPlan` and `ThermalSynchrotronGrayOpacityPlan`
  (`phydrax.applications.compact_objects`) bind an `ElectromagneticScaleContract`
  and compute Planck and Rosseland means of the spectral free–free and MNY96
  coefficients; `emission_prefactor`, `rosseland_ratio`, `radiation_constant`
  and the temperature-window arguments are removed and qualification is the
  spectral support of every mean.
- The PIC pusher is now a relativistic pusher family: `RelativisticBorisPlan` is
  replaced by `RelativisticPushPlan(relativity, method=...)` with
  `RelativisticPusher = Literal["boris", "vay", "higuera-cary"]`, and
  `BorisPushResult` is renamed `RelativisticPushResult` (same fields). The speed
  of light comes from the plan's `RelativityScaleContract`; callers holding an
  `ElectromagneticScaleContract` pass its `relativity`. `"vay"` (Vay 2008) and
  `"higuera-cary"` (Higuera–Cary 2017) keep the E×B drift exact at any γ, and
  Higuera–Cary preserves phase-space volume; `"boris"` is numerically
  unchanged. `phydrax.discretization.pic.PIC_CODE_RELATIVITY` declares the c = 1
  code-unit scale used by electrostatic, electromagnetic, reduced, and
  unstructured PIC plans and by `ChargedPropagationPlan` when no pusher is
  supplied. `ChargedPropagationPlan` takes `pusher=` instead of
  `speed_of_light=`. Pusher and dependent plan fingerprints change.
- Documentation capability boundaries corrected: the particle-in-cell guide now
  states that the full 3-D `ElectromagneticPICPlan` requires every axis periodic
  and therefore cannot carry CPML (`PreparedMaxwellCPML` rejects CPML on periodic
  axes); the advanced particle-grid guide restricts electromagnetic-PIC CPML
  support to reduced 1-D/2-D PIC; the accelerator guide documents
  `LongitudinalWakePlan` as a prescribed, unitless binned-convolution research
  primitive rather than qualified wakefield support.
- Private electromagnetic constants now come from
  `ElectromagneticScaleContract.si()` (CODATA 2022), so several numeric results change
  slightly:
  - Vacuum permittivity changes from 8.8541878128e-12 to 8.8541878188e-12 F/m
    (relative change 6.8e-10). This affects chemistry optical response, SBS, optics
    wave nonlinear/material polarization, geophysical layered EM,
    `semiconductor.VACUUM_PERMITTIVITY_SI` and materials, GR microphysics, and quantum
    Hall Coulomb energies.
  - Vacuum permeability is now 1/(ε₀c²) = 1.25663706127e-6 H/m. It was previously
    4π×10⁻⁷ in `electrical_machines.VACUUM_PERMEABILITY` and
    `geophysics.VACUUM_PERMEABILITY_H_M` (potential fields), and 1.25663706212e-6 in
    layered/magnetotelluric geophysics and London superconductivity.
    `tokamak.DEFAULT_VACUUM_PERMEABILITY_H_M` keeps its value but is now derived.
  - Electron mass in the optics-wave plasma material response changes from the
    CODATA 2018 value 9.1093837015e-31 kg to 9.1093837139e-31 kg. Photon and
    charged-particle transport use an electron rest energy of 510998.95069 eV, derived
    as mₑc²/e, instead of 510998.95 eV.
  - Any fingerprint that records these values changes. This includes geophysical
    layered-earth defaults and the optics-wave plasma response `electron_mass`.
- The energy-specific external runner is now generic: `run_energy_command` →
  `run_pinned_command`, `EnergyRunResult` → `PinnedRunResult` (new
  `file_artifacts` field), `EnergyOutput` → `PinnedOutput`, `EnergyRuntimeError`
  → `ExternalRuntimeError`, and `pin_energy_executable` → `pin_executable`. Every
  caller (backends, interchange adapters, applications, rendering, tools, tests,
  guides) is migrated. Run and output envelopes now use the artifact kinds
  `pinned-command-run`/`pinned-command-output`, so run artifact IDs change.
- Two-phase VOF now advances geometric Weymouth--Yue PLIC transport,
  mass-consistent momentum, implicit variational viscosity, balanced
  capillary/gravity forcing, and variable-density projection in that order.
  Structured PLIC reports exact facet centroids, and height functions use a
  bounded primary-facet quadratic fallback with explicit
  support/rank/condition/resource evidence. Pressure, curvature, Courant,
  capillary-step, viscosity, gravity, surface-energy, and work diagnostics
  reach the consumer.
- `ColorGradientLBMMethod`, state, runtime parameters, diagnostics, and
  initialization now use an ordered static set of two or more components;
  binary flow is the two-component case of the same pairwise API.
- `CoupledBulkSurfaceTransport` now advances extensive amounts on sparse
  topology, and surface plug flow composes `ConservationIMEXMethod`.
  `SurfaceMeshMotion` uses the exact finite-step dual-area GCL and rejects
  inadmissible motion or Courant violations transactionally.
- Sparse factorization stores factor structure rather than padded elimination
  schedules, derives numeric update targets at runtime, and charges actual
  retained and transient work. Film Newton solves use the declared accurate
  inexact-Newton tolerance rather than a stalled Eisenstat--Walker forcing cap.
- `SHAKERATTLEPlan` is a static plan whose masses and constraint callbacks bind
  in `prepare`; every migrated consumer receives rank, condition, projection
  work, and rollback evidence through `ConstrainedMechanicsEvidence`.
- `BiomembranePlan` declares remesh region/species identity and capacity, and
  `PreparedBiomembrane.propose_remesh` now accepts canonical shared
  `EdgeSplitProposal`, `EdgeCollapseProposal`, and `EdgeFlipProposal`
  transactions with sparse vertex and face transfers.
- New bubble, film, threshold, color-gradient, multiregion, foam, optics,
  rendering, and soap-film-tunnel qualification profiles are registered as
  unreleased candidates. Passing a campaign does not independently authorize
  release.
- Candidate-profile registration now uses canonical package owners:
  `phydrax.discretization.lattice_boltzmann` owns color-gradient profiles,
  multiregion geometry owns geometry/extraction/remeshing/topology profiles and
  foam mechanics owns only `foams.*` profiles.
- Plug-flow evidence identifies the terminal nonlinear stage explicitly;
  threshold label states/evidence expose their complete contract fields, and
  two-phase checkpoints bind the bubbly parameter-realization identity.
- Python support now targets 3.12 (`>=3.12,<3.13`). Runtime, optional, test,
  QA, and Python build dependency floors target the newest jointly resolvable
  stable releases, with ceilings at the next compatible release boundary. Both
  uv locks are refreshed.
- The accidentally reintroduced `chex` and `coordax` runtime requirements are
  removed; their former roles remain owned by native substrates.
- JAX 0.11 execution uses its final-style JAXPR and transpose contracts without
  the removed pxla primitive registry. OCP 8 collection and TopoDS downcast
  APIs replace their removed predecessors, and benchmark named arrays import
  `AxisArray` directly from the native axis substrate.
- Public runtime type aliases use Python 3.12 `type` statements, so Griffe 2
  resolves their package-owned identities without chasing `typing` internals.
- Static typing is restored across package, test, example, and qualification
  surfaces under NumPy 2.5 and JAX 0.11. Seventy-one obsolete suppressions are
  removed, and host metadata, dtype, optional-value, and provider boundaries
  now carry explicit contracts without changing numerical or evidence semantics.
- `SweptLayerControl` and `LayerTerminationPolicy` are replaced by
  `BoundaryLayerControl(wall, schedule, route=EXACT_SWEEP, volume_scope=...,
  cap_scope=...)`; `VolumeMeshingSpec.layer_controls` accepts
  `BoundaryLayerControl` values only.
- Polygon cells are certified without assuming star-shapedness: a planar polygon
  is `CERTIFIED_VALID` iff its vertices are finite and distinct, every edge
  clears the scale-aware floor, its boundary is simple, it is counterclockwise,
  and its area clears the determinant floor;
  embedded polygons must lie within the new
  `CellValidityPolicy.relative_planarity_tolerance` of their Newell plane and be
  simple in projection. `CellGeometrySpec.affine` binds polygon blocks to
  `CellVertexGeometryElement`. `phydrax.geometry` adds
  `segment_intersections_2d` (`SegmentIntersectionStatus`/`Result`) and
  `polygon_simplicity_2d` (`PolygonSimplicityStatus`/`Result`, bounded BVH edge
  broad phase with candidate-capacity evidence); the predicate owner moves to
  the private top-level `phydrax._geometry_predicates`.
  `CellMeshAuditPolicy.self_intersection` now defaults to `REJECT`,
  `maximum_intersection_candidates` bounds streamed polygon and triangle
  candidates, polygon loops are ear-clipped exactly for the self-intersection
  check, and `CellMeshAuditReport` reports `evaluated_checks` and
  `skipped_checks`.
- Automatic finite-volume remap consumes the canonical common refinement:
  `prepare_unstructured_conservative_remap(source, target, *, provenance, policy)`
  returns `PreparedUnstructuredConservativeRemap` (refinement, its
  `CommonRefinementStatus`/evidence, reason, and a plan only on success),
  replacing `build_unstructured_conservative_remap`, its private AABB/clipping
  loops, Mapping/attribute limit parsing, and
  `UnstructuredConservativeRemapBuildResult`/`Evidence`/`Status`.
  New bound-preserving second-order remap `UnstructuredSecondOrderRemapPlan`
  (vertex-stencil least-squares gradients as a sparse map, exact overlap
  first-moment integration, Barth-Jespersen `UnstructuredRemapLimiter`, bounded
  global conservation restoration, `UnstructuredSecondOrderRemapResult` evidence).
  Topology-event transactions take `remap_policy` instead of
  `remap_tolerance`/`remap_limits` and report `automatic_remap`.
- External meshing providers run as persistent native library-API workers
  (`native/providers/{mmg,omega_h,tioga,vorocrust}`, moved out of
  `phydrax/meshing/providers/native`; shared protocol headers in
  `native/providers/common`; wheels install them as `phydrax/native/providers`
  and `phydrax.meshing.providers.native_provider_source_path(provider)` locates
  them in either layout). Arrays travel through a binary, checksummed,
  memory-mappable exchange directory (`phydrax._external_exchange`: one NPY file
  per array plus a canonical manifest of name, dtype, shape, and payload
  SHA-256). `phydrax._external_runtime.NativeWorker` keeps one bounded worker
  process per provider session (reuse across calls, `close()`/context manager,
  per-call wall time, exchange byte bounds, address-space or peak-RSS memory
  limits, call-count lifetime) and records the worker's exact runtime identity
  once at startup; failures surface as `MeshingFailure` with the worker log tail
  and raw evidence on `__cause__`. No provider spawns a version process per call.
  Worker calls, `close`, and `abort` are serialized by a reentrant lock, and a
  provider's session creation, replacement, calls, and close by another taken
  first, so concurrent callers share one session safely. Collective workers
  (ParMmg, Omega_h, TIOGA) run every local parse, allocation, provider phase,
  extraction, and output stage through the same ordered rank agreement before
  the next collective call, so one rank's failure reaches every peer as the
  lowest failing rank's error instead of mismatching collectives.
- Mmg runs only through its library worker (the pymmg/medit executable route and
  the `meshing-mmg` extra are removed). `MmgProvider.adapt(source:
  CellMeshingResult, ...)` returns `MmgAdaptationResult`: multi-block/multi-zone
  region and facet-patch references are retained by name, required entities and
  ridges are honored, isotropic metrics travel as scalar sizes and others as
  tensors, `MmgLevelSet` discretizes level sets, `MmgLagrangianMotion` moves
  meshes when Mmg is built with ELAS (otherwise refused), declared vertex fields
  are P1-interpolated with `MmgFieldTransfer` evidence, and
  `-DPHYDRAX_MMG_WITH_PARMMG=ON` builds a collective ParMmg worker (ParMmg with
  its CMake package export: upstream `d2eddc5` or later; the 1.5.0 release
  installs none).
- Omega_h: `OmegaHProvider.execute(source: CellMeshingResult, metric, *, options,
  fields, ranks, gather, limits)` preserves blocks, zones, patches, and labels as
  Omega_h class IDs, passes `OmegaHOptions` AdaptOpts targets verbatim, transfers
  declared `OmegaHField`s (LINEAR vertex, CONSERVE cell) with integral evidence,
  and rejects an output metric outside the input field's hard size or anisotropy
  bounds instead of widening them. It returns vectorized per-rank
  `OmegaHPartition` ownership, ghost, and global-ID arrays; the global carrier
  and `MeshDistribution` are assembled only for serial runs or `gather=True`.
  `OmegaHProvider(timeout=)` is removed (use `MeshingLimits.maximum_wall_seconds`).
- TIOGA runs as a persistent collective worker: `TiogaProvider.move(previous,
  coordinates)` updates moving parts in the resident `TiogaRegistration` without
  restarting, donor records are parsed vectorized from CSR arrays,
  `TiogaOptions.timeout_seconds` is removed, and the license metadata is
  BSD-3-Clause. VoroCrust extraction is a persistent worker returning binary
  arrays assembled with NumPy and a vectorized alias merge; `VoroCrustProvider`'s
  second argument is the optional `worker`, preflight bounds are per emitted
  polytope, and `relative_merge_tolerance` defaults to 1e-9.
- Worker executables are located through `PHYDRAX_MMG_WORKER`,
  `PHYDRAX_OMEGA_H_WORKER`, `PHYDRAX_TIOGA_WORKER`, and
  `PHYDRAX_VOROCRUST_WORKER` (replacing `PHYDRAX_OMEGA_H_EXECUTABLE`,
  `PHYDRAX_TIOGA_EXECUTABLE`, and the VoroCrust extractor path).
- Mesh coordinate optimization runs through `phydrax.optim.minimize`
  (`ProjectedLBFGS` default, `NewtonTrustRegion` optional) on one stable compiled
  route with fixed vertices eliminated (bit-identical) and coordinate boxes
  enforced by projection. `TargetMatrixOptimizationPlan` selects a
  `MeshQualityObjective` (generalized Knupp shape, shape plus size, metric
  alignment, or the Gram-determinant energy) on triangle, tetrahedron,
  quadrilateral, and hexahedron corners and takes `coordinate_bounds`,
  `termination`, `method`, and `MeshUntanglingPolicy` instead of step-size and
  projection callbacks. Inverted input runs explicit Escobar untangling accepted
  only at zero inversions with a passing audit; failures return unmodified
  coordinates with a `MeshOptimizationStatus`, and `MeshOptimizationResult`
  carries the native `MinimizationResult`. `optimize_cell_geometry_coordinates`
  uses the same route and returns `CellGeometryOptimizationResult`
  (`optimizer_status`, `converged`).
- Mesh optimization no longer reports non-convergence as optimized: `OPTIMIZED`
  requires a converged native minimization, a valid (inversion-free, audited)
  non-converged iterate is `NONCONVERGED` and not accepted by default, and
  `TargetMatrixOptimizationPlan(accept_valid_nonconverged=True)` explicitly
  commits it as `VALID_NONCONVERGED`. `MeshOptimizationResult.accepted` is true
  exactly for `OPTIMIZED` and `VALID_NONCONVERGED`, the only statuses carrying a
  certified `result`. Untangling stages follow the same rule
  (`MeshUntanglingEvidence.optimizer_statuses`, `converged`). Mesh-motion
  relocation (bounded by `MeshMotionMonitorPolicy.relocation_termination`) fails
  on non-convergence unless
  `MeshMotionMonitorPolicy(accept_valid_nonconverged_relocation=True)`, and a
  non-converged curving relaxation cannot replace the accepted geometry unless
  `HighOrderCurvingPolicy(accept_valid_nonconverged_relaxation=True)`;
  `HighOrderCurvingResult` records `relaxation_statuses` and `accepted_round`, and
  a refused valid candidate rolls back as `ROLLED_BACK_NONCONVERGED`.
- Size resolution measures proximity gaps with exact BVH nearest queries
  (`normals` replaces supplied gap samples), grades hard growth limits by edge
  length through the metric owner, records the gradation evidence in
  `SizeResolutionReport`, binds `ResolvedSizeField.sample_entity_ids`, and
  compiles fields into metric constraints with `size_field_metric`. Mesh
  proposals project sizes and metrics through the metric owner and expose
  `MeshProposalProjection.metric_evidence`.
- Cell incidence construction is vectorized: polygonal, tetrahedral, hexahedral,
  mixed standard-block, and face-loop polyhedral connectivity, cell-block
  duplicate checks, hexahedral face tensor permutations, and `TriangleTopology`
  half-edge twins, boundary loops, face components, and vertex incidence use
  sorted canonical keys and array passes instead of per-cell Python loops.
  `OrientedIncidence` and `EntitySet` check uniqueness with sorted row keys
  instead of `np.unique` over rows. Entity ordering, global IDs, orientation
  signs, topology IDs, and the first reported defect are unchanged. `CellMesh`
  builds tetrahedral and hexahedral connectivity once, and
  `CellMesh.with_coordinates` reuses the prepared connectivity and topology. The
  unused `hexahedral_cell_complex` helper is removed. The benchmark case
  `incidence` scales construction with the cell count.
- The uniform full-depth `SparseLevelOctree`/`SparseLevelOctreePlan`/
  `SparseLevelOctreeEvidence` layout is replaced by the adaptive linear octree
  `AdaptiveOctreePlan(address_plan, leaf_capacity=..., balanced=False,
  separation_padding=0.0, u_capacity=..., v_capacity=..., w_capacity=...,
  x_capacity=...).prepare(points) -> AdaptiveOctree` in
  `phydrax.discretization.spatial`. Host preparation subdivides Morton-sorted
  points level by level until leaves hold at most `leaf_capacity` points,
  optionally enforces 2:1 leaf balance, and stores only the refined nodes and
  their child blocks (empty siblings are leaves, so `locate` finds the leaf of
  any domain point) with parent, child span, point span, level, and cell
  geometry. Adaptive-FMM U/V/W/X lists are target-major `EdgeRelation` routes
  with row offsets, bounded capacities, and `overflow`/`required_routes`
  evidence; `separation_padding` keeps one cell of clearance for displaced
  sources. `LaplaceMultipolePlan3D`, the radial Helmholtz plans, and
  `VortexFMMPlan` with `execution="level_octree"` now prepare this tree over
  the reference sources (leaf capacity `source_leaf_occupancy`/`leaf_capacity`),
  locate targets at evaluation, add X-list P2L and W-list M2P routes, and report
  `p2l_count`/`m2p_count`. `far_local` and `prepare_laplace_qbx_far_local_3d`
  return far-only local expansions centered at the requested target centers.
- Packed BVHs have one host construction entry point, `prepare_bvh(bbox_min,
  bbox_max, policy=BVHBuildPolicy(kind, leaf_size, sah_bins), dtype=...)`, with
  `BVHBuildKind.MEDIAN` (level-synchronous median splits), `MORTON` (Karras radix
  tree over sorted 30- or 63-bit Morton codes of box centers), and `SAH` (binned
  surface-area heuristic); ties are ordered by item index and narrower storage
  dtypes round bounds outward. `build_packed_bvh` and `build_point_bvh` are
  removed (points use `prepare_bvh(points, points)`). `PackedBVH` is level-ordered,
  stores its item boxes, and `refit_packed_bvh_bounds(bvh, item_min, item_max)`
  returns the refitted hierarchy with one vectorized, differentiable update per
  level (`reduce_packed_bvh_nodes` exposes the level sweep). New queries:
  `bvh_nearest_items` (exact k nearest items), `bvh_hierarchical_sum`
  (Barnes-Hut style cut sums), `bvh_overlap_pairs` (JAX simultaneous traversal
  with pair capacity, int64 `count`, and `overflow`), and `bvh_overlap_pairs_host` /
  `bvh_overlap_pair_blocks` (complete exact host pairs, sorted or in bounded
  blocks). `query_host_aabb_overlaps` uses the host pair search instead of an
  all-pairs loop, with unchanged statuses, limits, and ordering, and
  `HostAabbOverlapBvh` carries its prepared `packed_bvh`. `TriangleBVH` takes a
  `BVHBuildPolicy`, uses `max_depth + 2` traversal stacks, and adds `refit`,
  `nearest_faces`, exact `winding_number` (hierarchical closing fans), and the
  approximate `fast_winding_number` (Barill et al. dipoles), both returning a
  `WindingNumberResult` with its `WindingNumberRoute`. `MeshRegion` distance,
  closest-point, and inside queries refit that hierarchy instead of forming
  query-by-face arrays, and `triangle_query_evidence(points, selected_triangles,
  closest_points, second_distance_squared)` takes the two nearest distances
  rather than dense per-face closest points. Benchmark cases `lbvh` and
  `overlap-pairs` scale construction, refit, kNN, and pair search.
- `MortonNeighborQueryPlan` and `MortonRadiusRelationPlan` prune with coarse
  Morton cells instead of a plane schedule: sources are sorted once by Morton
  code, each target visits its cell's `3^d` stencil at an adaptive level, and
  distances run only over a fixed `maximum_candidates` buffer in bounded target
  chunks (`target_chunk_size`), so no target-by-source product is formed. k-NN
  selections are certified against the visited region and retry once at a
  coarser level. Results carry a per-target `status`
  (`MortonNeighborQueryStatus`); evidence reports `complete`, `sources_valid`,
  `overflow_rows`, and `uncertified_rows` instead of plane-node counts. Radius
  results expose `logical_cell_slots`, `cell_counts`, and `cell_offsets`. The
  `maximum_nodes`, `maximum_leaf_occupancy`, `coarsening_factor`, and
  `target_top_nodes` options are removed from these plans,
  `DistributedMortonNeighborQueryPlan`, and `MortonTreeParticleNeighborhoodPlan`
  (which gain `maximum_candidates`); `PeriodicFoFFinderPlan` replaces
  `morton_maximum_nodes` and `morton_leaf_occupancy` with
  `morton_maximum_candidates`.
- `DDGOperators` accumulates cotangent edge weights over the triangle topology's
  half-edge-to-edge map instead of a dense face-corner-by-edge match.
  `phydrax.graph.mesh_cotangent_weights` and `mesh_to_cotangent_graph` now take
  their edge weights and lumped vertex masses from `DDGOperators` on a validated
  `TriangleMesh`, so degenerate faces, duplicate faces, and non-manifold edges
  raise `ValueError` instead of silently receiving zero cotangent weight.
- The dense control linearizations `linearize_discrete_dynamics`,
  `linearize_differential_dynamics`, and `linearize_control_dynamics` are built
  from `PreparedLinearization` and `JacobianLinearOperator` and require a
  `materialization: MaterializationPolicy` that bounds each dense Jacobian family
  over the whole case batch. A failed discrete transition now yields NaN matrices
  instead of a finite zero Jacobian.
- The native dense QP interior-point kernel, its independent audit, and the
  active-set KKT tangent solve are compiled once per static program layout, so
  repeated solves and sensitivities at fixed structure (such as MPC windows of one
  topology) no longer retrace and recompile.
- Removed `LinearSolveHistory`, `LinearSolveHistoryPolicy`, `solve_with_history`,
  `HistoryLinearSolveResult`, `LinearInitialGuessDiagnostics`, and
  `LinearInitialGuessStrategy`. Use `HistoryInitialGuess(operator, family_id,
  strategy=...)` as a solve `initial_guess`; `at_time(t)` sets the extrapolation
  target, and the unused reorthogonalization control is gone.
- `phydrax.lifecycle.NumericRevision` is removed; `phydrax.NumericRevision` is the
  one numeric-content identity. Lifecycle ancestry is the new
  `lifecycle.RevisionLineage`, which references canonical semantic and revision
  IDs plus a label, metadata, and one parent lineage. Lineage archives store the
  revision's numeric content and recompute it on open; archives with the old
  numeric-revision record are refused. ROM models and archives, IGA compatible
  qualification and transfer plans, Fourier-modal revisions, and atomistic label
  sets use canonical revisions (`fourier_modal_numeric_revision` drops `label`,
  `qualify_compatible_complex` recomputes the complex revision,
  `ReducedBasisArtifact` drops `numeric_revision`, and IGA transfer plans record
  `source_content_id`/`target_content_id`).
- Atomistic potential identity derives from the current PARAMETER lane:
  `atomistic_potential_revision` replaces `checkpoint_atomistic_potential`, and
  `parameter_state_tree`, the patched `parameter_state_id`/`potential_id` fields,
  and `AtomisticProvenance.parameter_state_id`/`potential_id` are removed
  (provenance records `potential_revision_id`).
- `ExecutionWorksetCheckpoint` and `restore_execution_workset_checkpoint` require
  the `numeric_revisions` bound into the items and refuse a restore under other
  revisions. Operator training checkpoints require declared array roles and take
  `static_callables`.
- `OperatorArchitectureCodec` and `register_operator_architecture_codec` are no
  longer re-exported from `phydrax.nn.operator.training`.
- Phydrax-native fixed-topology message passing (MeshGraphNet, attention,
  kernel and neural operators, equivariant, relational, hypergraph, simplicial,
  DEC harmonic projection, cluster pooling, GCN/SAGE/GIN, `MessagePassing`)
  gathers and reduces over sparse `EdgeRelation` routes with inert masked
  routes; the jraph-compatible family keeps segment aggregators.
  `GraphKernelIntegral` and `GraphNeuralOperator` take `reduction=` instead of
  `aggregate_fn`, and `MessagePassing.aggregate` is removed.
- `DAFoamTotalDerivative.values` is a read-only array in the design variable's
  shape, and `run_dafoam` request identity includes design shapes.
- Every native trainer (functional solvers including KFAC, evolution, windows,
  decomposition, variational Monte Carlo and Calabi-Yau; operator fitting;
  discrete, variational, and neural-CDE identification; kinetic rollout
  closures; atomistic and free-energy fitting; flows, variational inference,
  sparse GPs, buffered state space, targeted maps, SING, PGM; Stefan and
  learned PIV) runs through one accepted-update training kernel. Attempts end
  accepted, rule-rejected (only rule-authorized state commits), or nonfinite
  (full rollback); unsuccessful and nonfinite updates are never committed.
  Parameters train only under objectives their component authority admits.
- Training and execution random keys use semantic sample addresses; training
  checkpoints persist the kernel state and previous checkpoint formats fail
  closed. `FunctionalUpdateKernel`, `training_key`, and `TrainingController`
  key handling are removed.
- Numerical flux plans, face reconstructions, and slope limiters are neutral
  `DISCRETIZATION` component slots. Mapped structured finite volumes admit any
  arbitrary-normal flux (including HLLC and the all-speed fluxes) and refuse
  axis-only fluxes at preparation; face closures now apply on mapped geometry.
- `ConservativeFaceClosurePlan` and its Cartesian-axis correction ABI are replaced
  by `ArbitraryNormalFaceClosurePlan`; corrections receive a `FaceFluxContext`
  instead of an axis. `LearnedClosureBindingPlan.bind_conservative_faces` verifies the
  predictor's `conservative_face_numeric_revision` before binding.
- The conservation-source callable type `SourceFunction` has one owner shared by the
  structured, block-AMR, triangle, unstructured, and SBP dynamics.
- `FieldCertificate` owns the Lipschitz upper bound, evaluation-error bound, and
  topology identity; `ExactSDFEnclosureCertificate` carries only its field
  certificate and requires those bounds on it.
- `PreparedFiniteElementPointInterpolation` and
  `prepare_finite_element_point_interpolation` live in the FE point-evaluation
  module; rigid attachments check their nodal vector-field layout themselves.
  `InterpolationTransposeEvidence` is exported from `phydrax.discretization`
  only.
- Models with intrinsic ports require an explicit `PortMapping` at
  `Domain.Model`, model systems, operator context/execution plans, geophysical
  bindings, and learned-stress bindings. Operator output name maps are replaced
  by port mappings; fitted ML schemas can be built from owner ports.
- Derivative planning admits field regularity before tracing: proven
  degeneracy (for example a ReLU network with linear output under a Laplacian)
  is rejected, and `FunctionalSolver(regularity_policy=...)` declares whether
  almost-everywhere and undeclared regularity are admitted.
- Nonlinear precision policies compose declared component error floors,
  excluding accelerators, and reject unreachable tolerances. Implicit roots
  and Newton preparation admit component randomness only when deterministic,
  in inference state, or bound to a `FrozenRealization`.
- Trainability is declared, not inferred from dtype. Arrays carry an
  `ArrayRole` (parameter, fixed, model state) from field declarations
  (`parameter_field`, `fixed_field`, `model_state_field`), `ParameterOwner`
  model bases, and terminal `NonTrainableState`/`ExplicitFreeze` markers.
  Every training entry runs `require_parameter_roles`, which rejects
  unclassified arrays, parameters hidden under a fixed ancestor, and callables
  capturing undeclared arrays. `partition_parameters` returns parameter,
  model-state, and fixed lanes; `partition_trainable`, `combine_trainable`,
  and the trainable-leaf predicates are removed.
- Learned-component slot bases (numerical fluxes, reconstructions, limiters,
  face closures, step and stage transforms, transport and MPM constitutive
  plans) and their method/dynamics containers are neutral; built-in analytic
  leaves remain fixed. Frozen artifacts (`FrozenModel`, `TrainedOperator`,
  operator correction bindings) are explicit freezes. Operator batches,
  context sources, normalizers, scalers, and fitted ML statistics are fixed.
- Accepted-step and SSP stage transforms are `DISCRETIZATION` component
  slots, and discrete model rollout transitions are a `MODEL` component slot;
  built-in transitions are fixed. Fixed-step methods validate every direct
  accepted-step transform result centrally (structure, dtype, scalar
  evidence), and a failed transform can no longer change the candidate.
  Learned DAE defects enter through the residual and the existing implicit
  and adaptive acceptance lifecycle; `DAESolvePolicy` stays a fixed policy.
- `ParameterSubspace` selections are role declarations; worksets and
  ensembles map lanes through a declared `LaneLayout`, independent of roles.
  `FunctionalSolver.partition_functions` returns three lanes.
- `EquinoxModel` rejects stateful Equinox modules.
- ML fitting uses the canonical derivative vocabulary: `FitResult` exposes
  `derivative_contract`, `derivative_admission`, `require_derivative`, and model
  ports; `fit(..., derivative_request=...)` replaces the ML gradient request.
  The ML-specific gradient contract types are removed.
- Fitted ML executables retain feature/target schemas (with optional physical
  dimensions) and ports. Native ML artifacts persist the canonical contract,
  schemas, ports, and semantic/numeric/executable identity; `load_ml_model`
  returns the bound executable and previous artifact records fail closed.
- Scientific artifact evidence uses `DerivativeContract`; the local
  differentiation contract and `DerivativeAvailability` are removed.
- Branch sensitivity, conservation, spectral, particle, reconstruction, and
  filter differentiation policies are unified as
  `BranchDifferentiationPolicy`; each owner accepts its supported subset.
  `HybridSensitivityMode` and the owner-specific policy types are removed.
  Fingerprints that hashed the previous policy spellings change.
- Public API inventory now follows canonical access paths rather than private
  implementation module names, traverses without a depth cutoff, and includes
  explicitly supported lazy scientific leaves. Documentation directives,
  examples, and capability declarations now fail closed when they reference a
  private or undeclared path.
- Added the supported `StrictModule` extension import and public diagnostics
  module; completed explicit HFSS, Geant4 detector, discrete-velocity, and
  multiwavelet exports; removed the unintended `ein.get_symbol` re-export.
- Replaced required ModePy nodal preparation, Matfree least-squares and low-rank
  routes, Polars CSV ingestion, TensorBoard scalar writing, ASDEX structural
  tracing, Evosax distribution search, SymPy exact algebra, and FlowJAX density
  models with Phydrax-native substrates. Triangle import and planar boundary
  extraction no longer require Trimesh or Shapely; PyVista, ArviZ, and Manifold
  are explicit optional providers. Build123d was replaced by the directly
  consumed no-VTK OCCT binding.
- Matrix-function results now expose portable status, nested diagnostics, and
  typed method/operator/plan provenance. Affine, activation, and semilinear
  exponential updates share one augmented action rather than constructing
  independent exponential and phi projections.
- Blockwise model bindings now declare their output layout
  (`dependency_axes`, `dependency_subset`, or `axis_array`). Output axes come
  from that declaration, the vmap schedule, or coordinate dependencies; array
  sizes only validate a declaration and never establish axis identity.
- Domain-backed integration targets accept a `DomainFunction` or a constant.
  A raw callable now raises `TypeError` naming `domain.Function(*labels)(f)`;
  raw-callable engines (mapped, breakpoint, external, adaptive callable) keep
  their callable interface.
- Callable identities in residual relaxation, cochain residuals,
  astrodynamics and GR events, Maxwell sources, probabilistic ODE drifts,
  variational Monte Carlo, and robot environments use the canonical
  callable payload. Opaque callables require explicit semantic and numeric
  identifiers; `repr`, source-location, and type-name identities are removed.
- Triangle and unstructured finite-volume methods accept any
  arbitrary-normal numerical flux; moving and overset unstructured routes
  require the new `AbstractArbitraryNormalALENumericalFluxPlan`.

### Removed
- `phydrax.logging.enable`, `disable`, and `is_enabled`: use
  `config.configure(config.LoggingConfig(enabled=...))` and
  `config.logging_enabled()`. `phydrax.execution.RuntimeBootstrap`, `initialize`,
  and `initialize_from_environment`: use `config.RuntimeBootstrap`,
  `config.configure(config.RuntimeConfig(bootstrap=...))` or launcher settings,
  and `execution.runtime_info()`. No aliases remain.
- Dense CSR `line_table` and lattice `origin_differences` retained leaves, and
  London `hessian`, `factorization`, and `current_basis` state; preparations and
  persisted PyTree structures use bounded actions instead, without aliases.
- Polygon's retained `intersection_pairs` leaf and implicit unbounded `None`
  graph-query tile selections; graph and NN operator callers use positive integers.
- Duplicate CSR leaves in host sparse prepared state and the duplicate upper
  Cholesky factor in nuisance plans; their persistence leaf structures change.
- Breaking DEM cutover: `SoftSphereDEMMethodPlan` and
  `PreparedSoftSphereDEMDynamics` are replaced by `CompliantDEMMethodPlan` and
  `PreparedCompliantDEMDynamics`. `SuperquadricDEMPlan`,
  `PreparedSuperquadricDEMDynamics`, `SuperquadricDEMState`,
  `SuperquadricDEMEvaluation`, `SuperquadricDEMStepResult`, and
  `SuperquadricWallResponse` are removed in favor of unified compliant DEM
  shape, state, evaluation, and wall-contact surfaces, without aliases.
- `StokesDragPlan`, `AbstractHydrodynamicClosurePlan`, and
  `HydrodynamicClosureResult` are replaced by `InterphaseDragLawPlan`,
  `AbstractInterphaseDragLaw`, and `InterphaseDragEvaluation`.
- Breaking contact cutover: `FiniteElementContactDynamicsPlan`,
  `FiniteElementContactEquilibriumPlan`, `PreparedFiniteElementContactStep`,
  `FiniteElementContactResult`, and `FiniteElementContactEquilibriumResult`
  are replaced by `MonolithicContactPlan`, `PreparedMonolithicContactStep`,
  `PreparedMonolithicContactEquilibrium`, and `MonolithicContactResult`.
  `ContactDynamicsState`/`ContactEnergyLedger` move to monolithic state/result
  evidence; `ContactSensitivityArguments`/`ContactDynamicsSensitivityArguments`
  and `contact_{dynamics,equilibrium}_solution_{jvp,vjp}` are removed for
  `monolithic_contact_solution_jvp`/`monolithic_contact_solution_vjp`.
  `prepare_finite_element_contact_{dynamics,equilibrium,step}` and
  `solve_finite_element_contact_{equilibrium,step}` are replaced by participant
  factories and `prepare_monolithic_contact_{equilibrium,step}`/
  `solve_monolithic_contact_{equilibrium,step}`, without wrappers.
  `CoulombInterfaceResponse`, `coulomb_interface_response`,
  `AxisymmetricInterfaceGeometry`, and `axisymmetric_interface_geometry`
  are removed; contact geometry and laws belong to participant/route contracts.
- Unused `GeomechanicalFailureEvidence`, `NonlocalSofteningPlan` parameters
  `characteristic_length`/`minimum_modulus`, and legacy MPM constitutive helpers.
- `AitkenTracePlan`, `AitkenTraceState`, and `aitken_relax_trace_state`; use
  `phydrax.nonlinear.AitkenRelaxation` with `SchwarzDecompositionTraining` or
  `FixedPointIteration`.
- Duplicate exterior-basis tables, graph cochain calculus/spectral/harmonic carriers,
  diagonal-only cochain metric state, specialized RT/BDM/Nédélec factories, compatible
  tensor and spline Piola/transfer shims, and redundant gauge path implementations.
- Orphaned adaptive-campaign runner/profiler references to unavailable drivers.
  Typed JSONL scientific analysis and promotion-evidence contracts remain supported.
- Removed `TwoPhaseImplicitViscosity`, `TwoPhaseViscousResult`, the local
  two-phase viscosity module, obsolete total-energy/limiter/body residual
  fields, and the unused `MultiphaseFLIPPlan.surface_tension` argument.
- Removed the rolled-stencil `thin_film_pressure`, dense
  `transfer_surface_content`/`surface_transfer_balance`,
  `CoupledBulkSurfaceTransport.create`, its dense generator matrices, and
  `SurfaceTransportResult.positivity_preserving`; moving-surface transport now
  exposes candidate/accepted state and an explicit status.
- Removed color-gradient LBM red/blue state, density, mass, defect,
  scalar-tension, and scalar-contact-angle fields; component and canonical-pair
  arrays are now the only API.
- Removed `BiomembraneRemeshOperation`, the forwarding
  `propose_split`/`propose_collapse`/`propose_flip` methods, local remesh and
  triangle-intersection implementations, and dense remesh transfer matrices.

### Fixed
- `MeshfreeHyperelasticPlan` no longer refuses loads from a few hundred points:
  its Newton–Krylov systems were right-preconditioned by a frozen ILU of the
  reference tangent, whose GMRES stagnated (the first Newton step reduced the
  residual by under 5 % at 289 points), so every increment ended in residual
  stagnation. The plan now takes the `MeshfreeElasticityPlan` `preconditioner`
  routes (default `"auxiliary"`) through the block owner's prepared
  reference-tangent preconditioner, and solves each Newton system to a
  constant `1e-6` forcing: two or three quadratically convergent Newton steps
  per increment on 169 to 2401 points. The `restart` argument is removed; the
  block owner's Krylov policy owns it.
- Conservative cell-centered tensor diffusion averages the tangential cell
  gradients of cross terms arithmetically. The previous use of the coefficient
  interpolation (harmonic by default) made the operator nonlinear in the state
  and its `jax.linear_transpose`-based transpose invalid; anisotropic-tensor
  results change accordingly.
- Periodic enforcement groups aliases of one coordinate into one constraint
  system, binds fixed targets and complete fiber/support identity, and preserves
  committed lifecycle coordinates on rejected attempts. Affine wall preservation
  checks the complete boundary operator. Construction evidence follows current
  input packing, regularity, randomness, and fixed lattice data rather than stale
  model metadata.
- Periodic endpoint work budgets count every requested source/target jet.
  Endpoint polynomials and spectral rows reject invalid orders and unrepresentable
  preparation/evaluation precision. Native right-inverse preparation preserves
  failed solve status and uses bounded canonical probes instead of an unbudgeted
  identity allocation; strict complex pseudoinverse and regularized SVD routes
  preserve their declared precision.
- Periodic geometric identities include transverse support and custom-ID
  revisions. Point seams have no fictitious sampling dimension; face grids,
  point validation, and fixed quadrature preserve their physical support.
- Tetrahedral H(div) reference-face routing and nonvacuous shared-normal continuity.
- Physical magnetic-flux gathering in passive and dispersive PIC media.
- Large-prime cup-product accumulation and topology identity checks, repeated
  cellular-sheaf attaching occurrences, and point-cloud topology fingerprints.
- Sparse topology admission under compile-time evaluation, reusable traced sparse
  storage, native complex strict-dtype solves, batched tiny linear algebra, and
  generalized eigensolver dependent-direction handling.
- Scientific FE trace identity for selected boundary closures, form spectral lifting,
  full-Gram spectral normalization, and low-precision Adam bias correction.
- High-dimensional cubic tensor-form duality uses stable separable interval
  preparation instead of an ill-conditioned multidimensional monomial solve.
  Piola mapping reuses factors across basis and fiber right-hand sides.
- Full-coordinate FE differential/Laplacian actions and compact relative PIC
  Poisson projection preserve principal metric restriction and physical charge.
- Native restarted Krylov solves retain unused iteration budget after a projected
  convergence nomination fails the actual residual check.
- IAS15 prepares real Jacobi–Radau stages rather than depending on complex-valued
  polynomial-root storage. Real orbital recurrences retain their declared dtype.
- Compiler evidence no longer claims estimates are unavailable when official cost
  and memory analysis supplied them.
- Newton implicit roots no longer fail with a `lax.cond` pytree mismatch in
  DAE replay and large-offset BDF increments.
- `DAEContinuation` carries the modified-Newton refresh triggers, so
  continued adaptive windows reproduce uninterrupted runs.
- Default simplicial point location no longer reports `LOCATION_FAILED` for
  interior points of small FE meshes (BVH point queries test item boxes).
- Field algebra between a discrete field view and a `DomainFunction` under
  `jit` no longer converts traced domain bounds.
- B-Rep projection bounding boxes work with OCP 8 (`CornerMin`/`CornerMax`).
- `prepare_scalar_calderon_3d` gives its P1 space its own identity (complex
  kernels no longer crash); Buffa–Christiansen barycentric refinement uses
  the correct midpoint vertex indices.
- The VEM sparse realization no longer runs host validation inside jitted
  paths.
- Partitioned fixed-point windows replay the Gauss–Seidel sweep in their
  final certification evaluation; adaptive windows without a reliable error
  estimate no longer report success.
- `TopologyEpochTransition.composition_transport` tolerances scale with the
  transported magnitudes.
- Coupled certificates (component rows, law defects, 2-D exterior
  compatibility, transient rows) scale by uncancelled term magnitudes, so
  exact states whose owner terms cancel are accepted.
- The Riesz-identified coupled `LinearSystem` and lane actions publish the
  exact coordinate transpose `M^{-T}`.
- Interface bindings are audited against each law side's trace sites and
  normals; interface quadrature enforces a per-facet tiling; matching
  elimination refuses or imposes strong crosspoints; certified trace-inverse
  constants refuse flux/energy pencils whose kernels disagree.
- Coupled derivatives refuse raw runtime arguments that no parameter binding
  supplies and solver-argument declarations that structurally enter the
  operator; `refuse_derivative_dependencies` refuses every derivative order;
  FEM–BEM results guard every derivative-bearing output.
- Lane worksets certify custom differentiation rules and host callbacks in
  their executable signatures and refuse uncertified higher-order
  derivatives; `solve_coupled_problem` defaults to DenseLU with
  `route="primal-factors"` when a dense plan fits.
- Partitioned coupling: exact waveform integration, steady-response
  checkpoints, native step-index continuation, conservative certification of
  dimension-changing transfers, scale-aware ledger tolerances, exact host
  window grids, per-participant host rollback, and FMI time-unit checks.
- Lifecycle refreshes cannot rebind state onto new structure; topology epoch
  transitions honor owner-certified conservation bounds; exchange transports
  verify epoch provenance.
- Curved simplicial cells use certified Bernstein bounds for BVH pruning;
  prepared queries keep native complex coefficient dtypes and publish a
  realified operator for real-output complex reconstructions.
- `PhysicalPODPlan` decides its rank above a relative numerical-rank floor of
  the method of snapshots.
- Observation ports respect validity masks and transient capacity terms;
  dense-precision covariance restriction is symmetrized; the coupled
  transition kernel's log density uses an exact triangular factor.
- `solve_factored_matrix_equation` certifies the Frobenius residual on the
  QR-reduced low-rank core instead of a squared Gram trace, so exact
  low-rank ADI solutions are no longer reported as
  `RESIDUAL_TOLERANCE_NOT_MET`.
- The strict documentation build collects the API reference by static analysis
  instead of importing Phydrax, so a clean strict build takes about 2 minutes
  instead of about 17. Lazily exported facade names bind to their static
  definitions through the checked public API manifest; `Name = Other` exports
  document `Other`; Equinox module classes show their generated or inherited
  constructor signatures. Module pages list every public export, and classes
  list their methods, properties, class constants, enum members, and fields
  (undocumented members inherit base docstrings; undocumented fields appear in
  the constructor signature), instead of runtime dunder attributes carrying
  builtin `frozenset`/`str` docstrings.
- The PIC deposit↔Gauss preparation certificate no longer divides numerical
  roundoff by an almost-zero charge change when a high-capacity periodic probe
  uniformly fills the grid. It subtracts the same charge-scaled roundoff floor
  used by runtime continuity evidence; a 512-slot probe on 64 cells now certifies
  at roundoff while deliberately nonconserving deposits are still refused.
- Public radiation documentation and the QED cascade example now import bounded
  resources and `StrictModule` from public facades. Generated external-provider
  scripts use explicit NumPy dtypes, and the Geant4 electromagnetic constructor
  is selected by a fail-closed exhaustive branch instead of dynamic attribute
  lookup.
- Axis domains, axis materialization, tensor-grid bounds, and broadcasted
  coordinates request JAX's canonical available real precision rather than
  forcing unavailable float64 values. x64-disabled executions now remain
  float32 without precision-truncation warnings. Cherenkov regime preparation
  also validates and caches continuum permeability once instead of synchronizing
  once per frequency during evaluation.
- The rank-deficient height-function fallback regression evaluated a
  `StructuredPLICReconstruction` of one volume-fraction field against a
  different `alpha`, so the reconstruction's Youngs-supported mixed cells fell
  outside the query's interface band and `CurvatureEvidence` correctly refused
  the inconsistent interface delta before any fallback evidence was produced.
  The regression now reconstructs the same diffuse plane it evaluates: with
  every primary facet the fallback fit has full rank, and with only one column
  of collinear facets it reports rank one and `UNDERRESOLVED`.
- Sparse LU/Cholesky symbolic factorization took an active `MaterializationPolicy`,
  a dense-materialization permission, as its factor ceilings: `max_entries`
  capped factor nonzeros, `max_bytes` capped retained bytes, and
  `4 · max_entries` capped symbolic work. A matrix-free Krylov solve that forbids
  dense materialization (`max_entries=1, max_bytes=16`) therefore refused its own
  sparse ILU preconditioner ("factor_bytes requires 6499, exceeding limit 16"),
  breaking the semiconductor small-signal, sensitivity, and circuit operating-point
  solves. The default `MaterializationPolicy` of every solve also silently halved
  the sparse factor's own nonzero ceiling. `prepare_sparse_factorization` and
  `factorize_sparse` no longer take `materialization=`; fill is bounded by the
  `SparseFactorizationPolicy` ceilings, and a solve plan charges the retained
  factor to `SolveResourcePolicy.preconditioner_bytes`, refusing above it.
- `phydrax.linalg.evaluate_pfaffian` no longer reports skew matrices whose
  largest entry exceeds `1 / finfo.tiny` (2^1022 in float64, 2^126 in float32)
  as singular. XLA lowers the internal normalization by that scale to a
  multiplication by its reciprocal, which is subnormal and flushed to zero on
  CPU, zeroing every pivot. The normalization scale is now capped at
  `1 / finfo.tiny`, so normalized entries stay below 4; values, signs, log
  magnitudes, and derivatives are unchanged for all other inputs.
- `jax.linearize` and `prepare_linearization` of vmapped implicit roots no
  longer raise `NotImplementedError` for `jax._src.hijax.VmapOf`. JAX 0.11's
  `lax.custom_root` batches into a HiJAX primitive without a linearization rule,
  which broke implicit MPM plane-stress steps and semiconductor equilibrium
  Newton Jacobians/sparse derivative plans. Package roots (plane stress,
  semiconductor thermodynamics, moist adjustment, Liénard–Wiechert retardation,
  FEM local materials, local root plans, nonlinear/optim implicit results,
  linalg implicit solves, hybrid events) now use a Phydrax custom-JVP
  implicit-function rule with the same values and derivative contract;
  `jax.lax.custom_root` is a banned API.
- `CompatibleMaxwell1DPlan`/`CompatibleMaxwell2DPlan.stable_dt` and the
  high-order TENO `TENOQualification` residuals and `passed` flag are host
  Python scalars. They were NumPy scalars in static fields, so every
  construction warned "A JAX array is being set as static" (NumPy scalars are
  array leaves to Equinox). Values and fingerprints are unchanged.
- Spectral Huygens boxes on `grid="collocated"` are refused. The collocated
  half-cell spectral centering of deposited edge currents leaves current on
  every node along each current's axis, so no surface is current-free, and
  far fields depended on the source's sub-cell position (a 20–50 % dipole
  error that did not converge). The old `J = 0` check inspected only the edge
  current. This caused the full-wave FEL's Huygens/A1 drop to 0.76 after a
  half-cell origin shift.
- Compiled quadratic/cubic spline PIC steps rejected every step for
  CONTINUITY on larger periodic grids (e.g. 24×24×12, 48×48×24) when particles
  sat exactly on spline knots: XLA recomputed the normalized coordinate of
  `_uniform_axis_stencil` per fusion, so a knot particle's support base and its
  weights came from different roundings and its charge shifted by one vertex.
  The coordinate is now materialized once. The electromagnetic PIC continuity
  and particle↔field charge gates are relative to the new
  `PICFieldDeposit.continuity_scale` (unsigned charge-rate magnitude, reported
  as `ElectromagneticPICDiagnostics.continuity_scale`) with tolerance
  `max(continuity_tolerance, 64 ε)` instead of an absolute `1e-9`;
  `ChargeConservingCurrentPlan` drops its dimensional `max(1, ·)` floor and
  reports `PICCurrentDepositResult.continuity_scale`.
- The PIC deposit↔Gauss pairing check runs one module-level compiled probe per
  species instead of eager op-by-op dispatch. Plan preparation over an already
  prepared solver: 32×16×16 PSATD 9.8 s → 1.5 s, 24×24×12 quadratic Yee
  5.5 s → 1.6 s; cold first build including compilation 29.6 s → 9.3 s and
  16.8 s → 10.7 s.
- Compatible Maxwell current↔medium coupling is second order. The Lorentz–Drude
  and magnetic-pole ADE advanced with the pre-constraint `D`/`B`, so PEC (PMC)
  walls drove a spurious O(Δt) wall polarization every step; conduction and
  impedance-wall currents were sampled at the kick start (forward Euler) and
  magnetic conduction at `H_n` and `H_{n+½}`, leaving an O(Δt) endpoint term
  `−(Δt/4)σ(|E_N|² − |E_0|²)` against the trapezoidal loss ledger. Media now
  advance with the boundary-constrained fluxes, and conduction uses the
  predictor-midpoint field (magnetic conduction the trapezoid of the two half
  kicks). PIC energy ledgers now fall 4.0× per Δt halving for Lorentz–Drude
  (was 2.74 → 2.45 → 2.25), negative-index (2.89 → 2.33), magnetized plasma, and
  conductors (2.09 → 2.02); prescribed-charge ledgers 4.0× for conductors (was
  4.5 → 3.6 → 3.2) and impedance walls. Updates without dispersive media,
  conduction, or impedance walls are bitwise unchanged.
- `CochainElectrostaticPlan` solves with native PCG by default and certifies a
  relative residual. Lineax CG stops on an elementwise max-norm test while the
  linear runtime certifies the Hodge 2-norm residual, so non-neutral charge on
  bounded 3-D grids of 12³ and more returned `RESIDUAL_TOO_LARGE` (32³: 2.5e-9
  against a 1e-10 threshold). `tolerance` is now relative to the Hodge norm of
  the assembled right-hand side (charge plus Neumann source minus the Dirichlet
  lift, floored at the runtime's roundoff level) with no absolute term, in both
  the linear policy and the plan's own `converged` check: with SI permittivities
  the Dirichlet-driven right-hand side is ~1e-10, so an absolute tolerance
  accepted PCG after a few iterations and the semiconductor detector weighting
  potential came out `[1, 0.667, 0.333, 0, …]` instead of `1 − x/L`. The lift
  now carries Dirichlet values on fixed vertices only (free-vertex values are
  not constraints and would cancel the right-hand side to roundoff).
- `examples/dispersive_pic_cherenkov.py` evidence is consistent: quadratic
  shapes (order-one Whitney gathers jump at each face the beam crosses, a
  first-order self-field work defect that left the ledger 23% open), runs at
  `Δt` and `Δt/2` whose ledgers fall 4.45× within the Richardson second-order
  bound, and compares the first-harmonic cone (43.26°) with the dispersion
  audit's discrete cone at the same `Δt` (43.10°) as well as the continuum
  (42.50°).
- `NonlinearComptonPlan` optical-depth Monte Carlo is an unbiased renewal
  process: after a crossing, the next target is a fresh draw minus the
  overshoot, and a second crossing in one subcycle stays pending instead of
  being discarded. Before this fix the emission rate and radiated energy were
  biased low by `(1 − e^{−p})/p` (−4.9 % at the default
  `maximum_event_probability = 0.1`), including for the polarized and spin
  models. `NonlinearBreitWheelerPlan` carries the overshoot the same way after
  a refused draw.
- Order-one cochain PIC gathers E and B with the lowest-order Whitney forms
  (degree zero along the entity's own axes) instead of multilinear
  interpolation between entity midpoints, so the gathered field does exactly
  the work of the charge-conserving current; `TensorBSplineSplatAssignment`
  admits per-axis degree zero.
- `phydrax.sparse` structural sparsity detection
  (`compile_sparse_jacobian(..., compiler="auto")`) shared one const/bound state
  across every invocation of a nested jaxpr. JAX binds one jaxpr object for
  repeated calls of a function (every `jnp.where` shares `_where`), so an index
  array resolved at one call site was read back as the static index of another
  call whose index was unknown, and gathers/scatters there produced a wrong
  pattern. The Maxwell curl-curl operator (Equinox bounds checks in the
  codifferential) lost most entries: the assembled operator had relative error ~1.
  Every nested jaxpr invocation (`jit`, custom JVP/VJP calls, `cond` branches,
  `while`/`scan` bodies) now owns its scope, seeded only from its captured
  constants and actual arguments, and publishes known results to the call site;
  `cond` with a statically known index traces only the taken branch, and
  `reduce_or`/`reduce_and`/`reduce_xor`/`unvmap_any`/`unvmap_max` propagate known
  values. Statically passing `eqx.error_if` checks therefore keep checked indices
  exact instead of dense. The scatter position map is vectorized.
  `FrequencyMaxwellOperator(...).solve(method="direct")` now uses the traced
  pattern; its explicit incidence-product pattern (and the diagonal-Hodge
  restriction it imposed) is removed.
- Host `SparseLU` (`provider="auto"`/`"scipy-superlu"`) estimated its factor as
  the dense `n²` bound (1.4 GB for 9k complex unknowns), so the default
  `SolveResourcePolicy` refused realistic grids. Planning now owns the column
  ordering through `analyze_sparse_lu` (approximate minimum degree of `AᵀA` from
  the rows of `A`, column elimination tree, Gilbert–Ng–Peyton column counts),
  bounds `nnz(L + U)` by George–Ng's `2 nnz(chol((AQ)ᵀ(AQ)))` for every pivot
  sequence, and SuperLU factors `A[:, Q]` with its natural ordering. On 2-D/3-D
  Laplacians and curl-curl operators the bound is 1.7–2.1× the executed fill and
  the owned ordering's fill is 0.85–1.07× SuperLU's COLAMD. The plan carries
  `LinearSolvePlan.sparse_lu_analysis` (`SparseLUSymbolicAnalysis`), and the
  factorization budget still refuses above the symbolic bound. The moving-charge
  tests and the frequency-domain Cherenkov example no longer raise the budget.
- Fourier-modal Maxwell layers composed a mixed `[E_left, H_right] ↦ [E_right,
  H_left]` boundary relation, and reconstructed interior and interface fields by
  inverting its `H_right ↦ H_left` block. That block decays like the evanescent
  transmission, and the mixed relation has poles at sub-slab cavity resonances.
  Metallic and perfect-conductor-like patterned layers, even under plane-wave
  excitation, and dielectric gratings at ≥15 harmonics under the moving-charge
  Bloch wavevector `ω/v` (condition number 4.5·10¹⁵) therefore failed with
  "Linear solve failed". `BoundaryRelation` is now the power-wave scattering
  relation `s11, s12, s21, s22`, with `f, g = (e ± Jh)/2`. It is contractive for
  passive slabs and composed by the Redheffer star product.
  `AffineBoundaryRelation` carries `forward_source`/`backward_source`.
  Solve-time boundary fields and `fields_in_layer` close each plane from both
  sides with prefix and suffix relations; continuous layers retain
  `segment_suffix_boundaries`. The shared dense solve is compiled once per
  shape, which makes a 41-harmonic solve about 0.4 s instead of 20–40 s.
- `VectorFourierFactorizationPlan` applied the inverse rule to the component
  tangent to the interfaces and Laurent's rule to the normal one, the reverse of
  Li's rules. Lamellar TE and TM efficiencies therefore did not converge to the
  correct values. It now uses `⟦1/ε⟧⁻¹ + (⟦ε⟧ − ⟦1/ε⟧⁻¹)⟦t tᴴ⟧`. A metallic
  lamellar grating (index 0.22 + 6.71i) now reproduces the Lalanne–Hugonin (2000)
  inverse-rule efficiencies to 10⁻⁵ at 21, 41, and 81 harmonics, and a lossless
  ε = −10⁴ grating conserves energy to 10⁻⁹. The silica Smith–Purcell grating
  converges by 21 harmonics (21 versus 61 agree to 3·10⁻⁵). Its point-charge
  energy is 0.8 % below Szczepkowicz–Schächter–England (2020), and its line-charge
  up/down split matches the cochain frequency-domain solver.
- Integrated-Green-function field kernels (`FreeSpaceConvolutionPlan`
  `"coulomb-igf"`/`"newton-igf"` with `gradient=True`, used by
  `SpaceChargeIGFPlan`) were the cell average of `∇g`, the exact field of a
  cell-constant density: it has no self-cell field and drops the near-zone
  field of the density gradient inside a cell. On cells longer than the
  source is wide (relativistic rest frames) that zone carries most of `E_z`:
  a Gaussian bunch at four cells per σ on every axis read `E_z` 9 % low at
  aspect ratio 10, 42 % at 100, and 62 % at 1000, converging only
  logarithmically. The kernels are now `[P(m + ½e_a) − P(m − ½e_a)]/h_a`, the
  exact field of the density linear between sites along the derivative axis
  (the multilinear deposit) and cell-constant across it, equal to direct
  integration of that density to 10⁻⁹ at aspect ratios 1–1000 and
  second-order accurate (1–4 % at four cells per σ) at any aspect ratio.
- The time-domain CFS-CPML of `CompatibleMaxwellPlan` and the reduced 1-D/2-D
  Maxwell blocks read their convolution memories half a step off the kick's
  time level (the electric kick used `ψ(t_{n+1})`, the opening magnetic half
  kick `ψ(t_n + Δt/2)`), a first-order error that made normal-incidence
  reflection proportional to `Δt` (1.3e-3 at CFL 0.9 for a 15-cell layer
  calibrated to 1e-4) and kept the prescribed-charge CPML power ledger from
  converging. Each memory now advances by two exponential half-step
  recursions per step and every kick reads it at its own time level; the same
  layer reflects 4.4e-5 independent of `Δt`, and the CPML ledger converges at
  second order (relative defect 8.5e-3, 2.0e-3, 4.9e-4 as `Δt` halves).
  `PreparedMaxwellCPML.bind_coefficients(step_size)` binds the half-step
  recursion of one leapfrog step, and `apply_magnetic_start`/`apply_magnetic_end`
  replace `apply_magnetic` (`PreparedReducedMaxwellCPML` likewise replaces
  `apply` with `apply_electric`/`apply_magnetic_start`/`apply_magnetic_end`).
  The reduced CPML now takes its profile from the shared calibration
  `σ_max = (m + 1) c ln(1/R) / (2d)` (it ignored wave speed and spacing and
  was twice as strong) and grades electric memories at nodes rather than cell
  centers, which lowers its reflection from 1.4e-2 to 3.6e-4 for a 15-cell
  layer; `PreparedReducedMaxwellCPML` takes the grid spacing and wave speed.
- Complex `phydrax.special.kv`/`kve` were a pure power-series connection
  formula (relative error ~1e-9 at `|z| = 0.5`, 0.7 at `|z| = 10`, 1e8 at
  `|z| = 20`; 1e6 at `|z| = 40` on the imaginary axis). For `Re z >= 0`
  (including the imaginary axis), `|Re v| <= 128.5`, and `|Im v| <= 1`, they
  now use Temme's series (`|z| <= 2`) or Temme's CF2 continued fraction in
  Steed form, then masked upward order recurrence, all with fixed trip counts;
  `kve` is computed directly in scaled form instead of `exp(z) * kv`, and the
  argument JVP uses `K_v' = (v/z) K_v - K_{v+1}`. Relative error against
  mpmath is below 2e-15 over `|z| in [1e-3, 200]`, `|arg z| <= pi/2`. The real
  `kv`/`kve` order derivatives, which route through this continuation, inherit
  the accuracy. Left-half-plane arguments keep the previous series.
- Strict dtype promotion failures: native restarted GMRES and the Arnoldi
  orthogonality check compared `int64` index ranges with `int32` step counts
  (reached by dense `VectorLocalRootPlan` tangent solves above dimension three
  and by `PolarizedRadiativeTransferPlan` matrix-exponential actions).
- `ParticlePopulationPlan.allocate` sorted invalid requests with an `int64`
  sentinel cast into the request's `int32` event-ID dtype (wrapping to `-1`,
  so padding rows came first), and unused request rows scattered back into
  slot 0, erasing an allocation made there; event IDs now widen before
  sorting and only allocated rows write.
- Lorentz–Drude ADE damping was applied twice per half step (effective `2γ`);
  the oscillator half step is now a symmetric kick-drift-kick with
  Crank–Nicolson damping and matches the continuum `ε(ω)` to second order.
- `tools/pic_qualification.py --smoke` crashed on the missing
  `ElectrostaticPICDiagnostics.continuity_defect`; the diagnostics now report the
  integrated continuity residual `|Σ ⋆0(ρ_{n+1} − ρ_n)|/Δt`.
- Tetrahedral electromagnetic PIC passed Whitney edge flow directly as Maxwell
  current; charge and current now enter Maxwell through the inverse Hodge stars
  with the physical sign, so Maxwell's Gauss charge follows the deposited
  charge. The reduced 1-D Maxwell Gauss/charge divergence gives the nonperiodic
  lower wall zero flux, matching the PIC continuity operator; reduced 2-D fields
  with a nonperiodic axis (not paired) are refused by the pairing check.
- Corrected structured VOF capillarity, pressure accumulation, density
  averaging, PLIC offset residuals, height-function fallback support, and
  continuation dtypes; the force now produces the intended pressure jump and
  restoring dynamics without post-transport volume-fraction clipping.
- Native PCG and ProjectedPCG convergence now requires the true residual;
  recurrence-residual hits trigger confirmation and residual replacement rather
  than accepting a drifted Krylov residual.
- Film Newton convergence no longer stalls on large drainage steps because its
  inner forcing matches the declared linear tolerance. Sparse ILU/IC dropping
  also preserves the x64 loop-carry dtype and avoids full-pattern marker
  allocation per pivot.
- Exact finite topology predicates no longer leave already separated triangle
  pairs unresolved; zero-energy biomembrane remesh candidates use a finite
  execution-dtype scale instead of producing `0/0` evidence.
- Langmuir surfactant updates and inflows now reject capacity crossings,
  nonpositive tension, and nonfinite states atomically; constant-tension
  vertex forces also cancel exactly in the momentum ledger.
- Bubble-cloud FMM overlap candidates now cover the complete declared contact
  support, while resolved bubbly-flow and foam dynamics roll failed retries,
  pressure solves, CCD steps, and event passes back without committing
  compartment, ledger, topology, or lineage changes. Active multiregion face
  normals are unit normals, and event lineage records parentless created faces
  explicitly.
- Batched native PCG confirms nominated true residuals with one shared action
  stream, and compartment pressure lanes use one multi-right-hand-side solve
  while preserving scalar projection and derivative semantics.
- Vortex-sheet curvature preparation now stores a bounded edge relation instead
  of a vertex-by-region materialization, with exact retained-byte evidence and
  fail-closed relation-capacity admission.
- Capacitated-assignment canonicalization rejects out-of-range integer slots
  before int32 narrowing, and audit residuals use overflow-safe saturation so
  large deficits, including exactly `2**32`, cannot wrap to feasible zero.
- Sparse LU/Cholesky symbolic fill enforces incremental factor-nnz,
  retained-byte, and symbolic-work ceilings before dictionaries grow; factor
  builders honor active materialization ceilings with observed/limit evidence,
  and sparse solve status gives `NONFINITE` precedence over `ZERO_PIVOT`.
- Incompressible foam dynamics and foam equilibrium now prepare a bounded
  topology-first volume-constraint basis with explicit rank-action/byte
  evidence and resource refusal. Compartment-gas dynamics records a canonical
  not-applicable zero-work basis status and retains only its matrix-free volume
  pressure operator. Open boundary-boundary film interiors use the same
  tangential quotient as closed flat films, preserving the catenoid equilibrium
  route under current JAX.
- `phydrax.meshing.evaluate_cell_quality` of hexahedra, prisms, and pyramids
  can be first evaluated under `jax.jit`/`eqx.filter_jit`: the cached exact
  measure quadrature holds host NumPy nodal gradients instead of converting a
  JAX tabulation, which raised `TracerArrayConversionError` inside a trace.
- Simplex Lagrange elements of order 3 and higher (`lagrange_element` on
  triangles and tetrahedra, `SimplexNodalFamily.finite_element`) order edge DOFs
  along their reference edge direction, so `FiniteElementDofMap` routes every
  shared-edge DOF to one physical node on arbitrarily oriented meshes;
  previously edges such as the triangle's `(2, 0)` edge were listed in reverse.
- `PreparedHelmholtzMultipole3D.p2l` pairs the outgoing Hankel radial factor with
  `conj(Y)` as its documented local convention states; it previously also
  conjugated the Hankel factor.
- Derivative admission refuses every request on a `STOPPED` route, including
  hard-tree fits and meets of differing routes; differentiated regularity keeps
  the conditions it was admitted under.
- Solver-objective gradients, ML influence functions, particle Fisher and
  genealogical scores, and neural implicit design states differentiate only the
  declared parameter lane; influence solves use native linear algebra and report
  rank, conditioning, and per-sample status. Linear-Gaussian priors, transition
  parameterizations, and observation models declare their roles.
- Training preflight rejects functions that read array-valued module globals
  and hidden arrays beneath plain fixed state; only explicit freezes authorize
  hidden artifact state, and such functions no longer receive a stateless
  identity. Trainable provider bindings require a parameter leaf; lane layouts
  are canonically ordered.
- Training checkpoints bind the digest of every lane and cursor; objective
  callables may hold only fixed arrays; zero-support objectives commit no
  model-state transition.
- Relative component error floors require a declared residual scale before a
  nonlinear tolerance can be certified. Batched QP sensitivity reports
  regularity per case, and MPC sensitivity refusals name the failing case and
  window.
- Models that declare ports must be bound with owner ports: feedback policies,
  observation locations, step corrections, mesh proposers, rollout transitions,
  and other learned slots derive them from their layouts. Model execution
  contracts can record declared capabilities, which satisfy only
  declaration-level requirements.
- Discrete field transposes and duality evidence refuse invalid query routes;
  external operator adapters derive their binding from the manifest; blockwise
  dependency subsets are validated against declared dependencies.
- The public API manifest discovers lazily exported submodules by module spec,
  so it no longer depends on import history; it now lists 22 previously omitted
  public modules.
- Neural implicit geometry reports sampled sign and topology evidence only and
  no longer claims certified topology or reliable sign; its design state holds
  parameter leaves only.
- The environment now matches the declared `equinox==0.13.8` pin. Declared
  `eqx.AbstractVar` fields are enforced as abstract, strict modules no longer
  carry an undeclared initialization flag in their pytree state, and domain
  geometries no longer declare phantom `adf` fields; `error_if` failures now
  surface as `EquinoxRuntimeError` in eager and compiled calls.
- JAX dtype promotion that the style refactor changed from weak `float` to
  strong `float64` again preserves single-precision and complex-single inputs.
- Frozen-dict leaves are addressed by mapping key in pytree paths; empty
  frozen dicts keep their layout through structural updates.
- Corrected latent defects across finite-volume, finite-element, IGA, DEM,
  compatible systems, Bayesian quadrature, circuit small-signal convention,
  dense classification, tribology saturation, native LSMR stopping, variational
  inequality and higher-order root linear budgets, filter IPM budgets,
  optimistix integration, ArviZ export, property verification tolerances,
  multigrid coarse precision, chaos RQA validity, unitary propagation tangents,
  graph value enforcement, operator benchmark primary sources, broken pairwise
  iteration, and the `imageio.v3` import; stale tests and benchmark evidence
  were updated to the current contracts.
- Discrete-velocity pull offsets are integers, and the learned-energy and IREE
  export evidence is regenerated against current artifacts.
- The training-boundary check for hidden arrays inspects dataclass fields and
  declared slots.
- Composite derivative rules no longer hold copies of their operand fields.
  Arithmetic expressions, transposes, gated and weighted boundary blends,
  interior anchor corrections, ragged time-series ansätze and corrections,
  trajectory signals, discrete field views, fiber projections, and frozen
  correction fields now derive their rule on demand from their evaluator's own
  operands (`DomainFunction.derivative_rule` returns the explicit rule, else the
  evaluator-derived one; the stored rule is `explicit_derivative_rule`).
  Derivatives therefore use the current parameters after a training update
  instead of stale construction-time copies, each parameter is a single visible
  leaf, and such fields pass `require_parameter_roles`.
- `eqx.AbstractVar[...]` / `eqx.AbstractClassVar[...]` declarations on strict
  modules are now actually abstract. Under `from __future__ import annotations`
  Equinox silently treated them as concrete dataclass fields, so abstract
  attributes were never enforced and every subclass implementing one with a
  property carried a phantom field that broke flatten/unflatten round trips
  (filter specs, parameter subspaces). Four concrete classes that never
  implemented a declared attribute now do: `IntegrationAxisSpec.n`,
  `FeasibleParameterization.scope`, `PreparedGeneralForceFieldTerm.force_group`,
  and `ChemicalJumpProcess.process_id`.
- Strict modules no longer store a freeze flag in their instance dictionary.
  Equinox flattened it as wrapper metadata, so every unflattened copy gained
  `__name__`/`__qualname__` set to a sentinel and `eqx.filter_jit` of
  `eqx.filter_vmap(module)` failed with "__name__ must be set to a string
  object". Deleting a strict module attribute still raises.
- Mapped finite-volume dynamics and wave-propagation plans now refuse a face
  closure at preparation instead of silently ignoring it.
- DEM and reactive checkpointed replay VJPs invalidate the returned cotangent
  when the replay does not match; the primal and replay evidence are kept.
- Implicit root differentiation checks the nonlinear method's capability even
  when explicit tangent and adjoint policies are supplied.
- Hardened the quantum Hall, compressible kinetic, and scaled-Taylor additions:
  scientific owner identities and charge rosters now fail closed, transport and
  SCBA retain native solve status, finite-support means require convex-support
  evidence, kinetic remap/AMR/geometry operations expose truthful transactions,
  and exact-norm Taylor actions enforce their forward truncation bound.
- Geometry domains now preserve exact, estimated, and unknown mass evidence,
  reject scalar-to-diagonal coercion outside one dimension, and distinguish
  interior from boundary-measure capabilities. Von Mises stress now requires
  an explicit convention outside its 2D/3D physical envelope.
- Corrected rectangular rank-deficient pseudoinverse derivatives; certified
  mathematical linear and nonlinear solution-map derivatives against primal
  and tangent residuals; made regular QP sensitivities bidirectional and
  fail-closed at weak or singular active sets; made derivative planning
  preserve mixed variables and reserve Jet for explicit requests; added a
  native Pallas pair-acceleration JVP, explicit ML gradient admission, and
  shared invalid-derivative guards for finite diagnostic fallbacks.
- Preserved tiny Gegenbauer parameters through the first recurrence step by
  avoiding cancellation in the `2*alpha` coefficient. The isolated `z=1`
  polylogarithm branch was removed from its differentiated contract; callers
  use `zeta` for that value identity instead of receiving a false finite
  argument derivative or zero higher derivative. Polylogarithm primals and
  custom JVPs now compute only required quantities and select bounded
  streaming or term-axis series routes from static shape.
- Benchmark runtime fingerprints now record `NPROC`, the worker-count input
  consumed by XLA's CPU thread-pool sizing.

### Added
- Added `phydrax.typing`, a closed structural contract language shared by static
  checkers and runtime boundaries. Nominal `Dim`/`VariadicDim` size variables,
  `AnyDim`, `AnyShape`, `Scalar`, and `Broadcast[D]` build JAX tensor forms
  (`Float64[ComponentDim]`, statically `jax.Array`) and host forms
  (`HostFloat64[ComponentDim]`, statically a dtype-carrying NumPy array);
  `Size[D]`, `Identifier`, `Identifiers[D]`, `PRNGKey` (typed keys only),
  `Literal` selectors, `Enum`s, optionals, unions, and fixed tuples complete the
  grammar. `Scope` binds dimensions with provenance and union rollback; `parse`
  validates and canonicalizes selector literals; `as_array` and `as_host_array`
  convert once under an explicit casting policy; `validate` checks every
  contract field of a module. Checks read only kind, rank, extent, and dtype
  metadata: they add no JAX operations and synchronize nothing. See the typing
  guide.
- The Phydrax wheel ships the PEP 561 `py.typed` marker, so type checkers use its
  inline annotations. `python -m tools.check_installed_typing` builds the wheel,
  installs it for Python 3.12 and checks consumer fixtures against the pinned ty.
- `tools/audit_host_sync.py` reports `bool`/`int`/`float`/`numpy.asarray`/
  `numpy.array`/`jax.device_get` calls in package code, classified as static-shape
  reads, host preparation, explicit safe points, external-provider code, output
  observation, bodies of JAX-transformed functions (resolved by lexical scope),
  or unclassified.
- `SamplingMPCRealizations` and `SamplingMPCPlan` opt into structural contracts:
  their weights, support masks, and model counts share one nominal model axis.
  `tools/audit_contract_candidates.py` ranks strict modules whose static metadata
  a contract could state.
- Private validation helpers that were behaviorally identical copies of shared
  host validators (canonical and normalized identifiers, finite positive floats,
  positive and nonnegative integers) were replaced by the shared owners in
  `phydrax._validation`; accepted values, exception categories, and messages are
  unchanged.
- Closed selectors across the package are declared once as `TypeAlias`
  `Literal` aliases and validated with `phydrax.typing.parse`: duplicated option
  tables and inline membership checks were removed, equality chains over a whole
  alias became exhaustive `match` statements, and constructors store the
  canonical literal (for example a `numpy.str_` selector is stored as `str`).
  Unsupported selector values still raise `ValueError`; non-string selector
  values now raise `TypeError`, and selector error messages name the parameter.
  `tools/audit_selectors.py` reports remaining duplication.
- Domain geometry annotations use `phydrax.typing` forms with nominal point and
  spatial dimensions; `GeometryTransitionResult` opts into structural contracts.
  jaxtyping dtype and shape forms are refused by lint in package code.
- PRNG key parameters and fields are annotated with `phydrax.typing.PRNGKey`, the
  typed scalar key; seeded internal draws in Lyapunov, covariant-vector, and chaos
  analysis, Riemannian density flows, multistart optimization, process
  tomography, and stochastic immersed forcing create typed keys with
  `jax.random.key`, producing the same random streams. Modules that store a key
  (training kernel state and keys, stochastic, differential-evolution, control,
  design, and MAP search results, evolution-strategy payloads and rules, adaptive
  integrands, and functional-decomposition problems) opt into structural
  contracts, so their stored key must be one typed scalar key; legacy
  `uint32[2]` keys raise `TypeError`. `jaxtyping.Key` and
  `jaxtyping.PRNGKeyArray` are refused by lint in package code.
- Package code imports `Array` from `jax` and `ArrayLike` from `jax.typing`, their
  canonical owners; importing them from `jaxtyping` is refused by lint.
- Strict modules that declare `__strict_contract__ = True` (inherited by
  subclasses) check their `phydrax.typing` field contracts, read-only, after
  Equinox construction and `__check_init__`; `phydrax.typing.validate` checks an
  opted-in module and the opted-in modules it contains. Model array-recipe
  restores and operator artifact models are validated once after complete
  reconstruction, and fitted ML schema binding uses `equinox.tree_at` instead of
  raw object reconstruction. `ChemicalComponentCatalog` opts in.
- `ChemicalComponentCatalog` declares its stored fields with `phydrax.typing`
  forms and checks name counts and array extents through one binding scope; its
  accepted inputs, identity, and exception categories are unchanged.
- Battery OED criteria, generic experiment-design criteria, and axis
  discretization bases and primary entities are parsed against their `Literal`
  aliases, removing duplicated option tuples; non-string selector values now
  raise `TypeError`, unsupported selector strings still raise `ValueError`.
- Added a common file-resource substrate with descriptor-safe resident and
  seekable admission, bounded resource sets and external archives,
  crash-consistent file and bundle publication, strict document/NumPy/HDF5
  preflight, deterministic format capability introspection, lifecycle-backed
  finite-element persistence, canonical material-point and replay archives,
  and staged validation for mesh, surface, imaging, deployment, and domain
  interchange routes.
- Added dimension-generic balls, orthotopes, straight extrusions,
  arbitrary-ambient low-dimensional simplices, codimension-one boundary frames,
  bounded ND cochains, cell-list neighborhoods, interpolation, wavelet/Fourier
  resource policies, and explicit planar curl operators.
- Added planar modified-Helmholtz, Stokes, elasticity, and periodic spectral
  boundary kernels; topology-generic compact U(1); native PIC qualification;
  bounded spatial DFN lanes; ND effective-mass/Poisson confinement; planar
  implicit-curve discovery; and oriented 3D crack-surface/front quadrature.
- Added 21 exact fixed-topology omniphysics candidate tuples spanning spatial
  materials and manufacturing, conservative population and interface transport,
  coupled electrohydrodynamics, smart and chemo-mechanics, EHL and thermal
  systems, membranes, catalysis, optomechanics, acoustics, electrochemistry, and
  equation-oriented processes. Added full engineering application workflows,
  pinned source and license records, independent controls, three refinement
  campaigns, analytic application validations, and exact runtime-provider
  evidence. Implementation closure is separate from release: retained evidence
  covers one float64 `jax-cpu-arm64` host and explicitly does not qualify
  distributed execution, experimental validity, legal approval, or release.
- Replaced the disconnected Metrix Gaussian/RDP sketches and private
  Riemannian optimizer with a first-class research `phydrax.privacy` control
  plane. Privacy units, adjacency and trust assumptions, Google DP Accounting
  event composition, provider-coupled JAX Privacy DP-SGD, restricted exact
  resume, public-safe certificates, operator-artifact binding, release-root
  budget ledgers, qualification nonclaims, focused tests, and an end-to-end
  benchmark now share one fail-closed contract. The current JAX PRNG profile is
  explicitly not public-release authorized.
- Added a native prepared Pfaffian lifecycle with signed-log, skew,
  singularity, resource, refresh, and differentiation evidence; factor-owned
  LU determinant evaluation; fixed-capacity exact determinant/Pfaffian
  low-rank update sequences; paired-fermion Pfaffian-Jastrow amplitudes; and
  exact local targets for Pfaffian-Jastrow and periodic determinant VMC.
  Markov targets now distinguish same-target cache refresh from intentional
  numeric rebinding, allowing parameter updates and checkpoint restoration to
  reconstruct caches without stale state. Supersymmetric lattice Pfaffian
  evidence now consumes the native factorization.
- Added an optional application-owned W&B training sink with bounded typed scalar
  and lifecycle delivery, coordinator-safe iteration sessions, and fail-open
  provider errors. Functional gradient, Evosax, and KFAC runs now expose the same
  checkpoint-aware session boundary without automatic authentication, network
  setup, or artifact upload.
- Completed semantic axis-key alignment and unified axis contraction ownership;
  promoted local implicit roots into the nonlinear substrate; added request-driven
  dense matrix property verification, canonical validation and PyTree algebra,
  transactional commit and balance-ledger carriers, qualification runtime identity,
  and prepared affine linear interval evolution.
- Closed the bounded computational-frontier program across matrix-irrep quantum
  sectors, mixed/spinning and certified conformal bootstrap, Pfaffian and
  fermionic-BFSS supersymmetric workflows, harmonic/global Calabi–Yau geometry,
  nonlinear spherical Einstein–scalar AdS, many-body and matrix fuzzy spaces,
  native SM/MSSM spectra with SLHA2 semantics, general defects and multimode
  envelopes, and native nonzero-spin/finite-complex spin foams. Added shared
  claim/resource/archive contracts, validated decimal intervals, ordered limit
  studies, exact regression controls, qualification evidence, benchmarks, and
  explicit permanent scientific nonclaims. Defect potentials and projective
  variety families reuse the canonical sparse-polynomial system introduced
  below rather than defining a second support representation.
- Added canonical sparse polynomial systems with exact multigrading and scaling-
  symmetry analysis, isolated-root and positive-dimensional provider evidence,
  fixed-mode AC power-flow enumeration, polynomial-image implicitization,
  restricted exact symbolic operations, moment/SOS compilation, quotient-
  algebra roots, equivariant polynomial bases, symmetric tensor decomposition,
  and prepared G1 multi-patch spline constraints. Optional Julia and Macaulay2
  execution remains explicitly pinned, bounded, host-only, and fail-closed.
- Added a research-only medical-radiation spine: shared radiation quantities and
  units, multi-reference/uncertainty-bearing medical images, strict read-only
  DICOM CT/NM/PET/RT profiles, source-pinned diagnostic-photon material data,
  HU calibration and deterministic material-basis spectral CT, artifact-only
  external radiation score profiles, native time-activity/S-value internal
  dosimetry, and exact deterministic/stochastic circulating-blood dose. All
  capability profiles remain unreleased pending their named scientific gates.
- Added the full relativistic dark-sector profile lattice: explicit unit/tetrad
  contracts, stress-energy particle transfer, scalar/vector/tensor weak-field PM,
  Einstein--Vlasov Z4c coupling, durable semantically unbounded event epochs,
  immutable runtime matrix-element adaptation, model-specific dark showers,
  hadronization, bound states and decay cascades, Bose/Pauli quantum kinetics,
  rights-qualified thermal/HTL/LPM rates, coherent density-matrix and off-shell
  Kadanoff--Baym/Wigner transport, packet/M1/VET/hierarchy dark radiation, and one
  fully coupled stress-energy runtime with distributed checkpoint, observables,
  inference, claim and source-rights evidence.
- Closed the production polymer-physics surface with immutable primitive-path
  snapshots, native and Z1+ entanglement routes, uncertainty-bearing estimators,
  particle/tube/slip-spring/GLaMM reptation, matrix-operator RPY and confined FIB
  hydrodynamics, lubrication and complete stress contributions, evolving
  Lees–Edwards and Kraynik–Reinelt cells, peculiar-momentum SLLOD, driven-work
  and LAOS analysis, exact support admission, composite replay checkpoints,
  qualification gates, bounded smokes, and performance benchmarks.
- Added a conservative general-relativistic radiation-MHD suite: standalone
  boundary-aware gray and multigroup M1 transport, implicit four-force GRRMHD,
  dynamic Z4c coupling, neutrino lepton exchange, resistive and force-free
  transitions, physical opacity/photon-number and electron/pair plasma evolution,
  VET/discrete-ordinates/Monte-Carlo closures, polarized feedback, ingoing-Kerr
  torus/fast-light products, AMR/distribution/restart/production integration, and
  qualification tests, examples, and benchmark evidence.
- Added native reacting-flow closure: governed transport properties, constrained
  equilibrium and jumps, CEMA, conservative spatial low-Mach SDC/projection,
  synchronized AMR chemistry, ALE/source/scheduling ledgers, learned
  stoichiometric transitions with exact fallback, campaigns, smoke, and benchmark.
- Added native radiation-transport closure: governed cross sections and spectra,
  voxel photon KERMA with event export, diagnostic detector workflow, slab
  multigroup discrete ordinates, charged condensed histories, hybrid IMC/DDMC,
  correlated-k/polarized experiments, campaigns, smoke, and benchmark.
- Added scale-explicit superconductivity ownership and candidates for planar
  London/Pearl, local-U(1) GL/TDGL, equilibrium Riccati quasiclassics, retarded
  spectroscopy, cable current-sharing/quench/protection, and evidence-only
  fidelity bridges, while preserving existing BdG support coordinates.
- Added bounded finite-group character sectors for canonical quantum lattices,
  including explicit monomial site/local actions, fermionic permutation signs,
  complete group closure, normalized orbit embeddings, exact invariance and
  Hermiticity audits, fixed reduced routes, archive support, qualification
  evidence, and construction/compilation/steady-action benchmarks.
- Added typed four-scalar conformal data and crossing-basis gauges,
  general-dimensional finite global-block recursion with truncation and Casimir
  evidence, exact-decimal polynomial matrix programs, finite sampled PSD
  audits, and a bounded pinned SDPB preprocessing/solver path with exact summary
  parsing, functional reconstruction, independent audit, qualification, and
  benchmark evidence.
- Added a regulated two-dimensional twisted N=(2,2) SYM production path:
  invertible real coordinates for independent complex links, a minimal
  pseudofermion Dirac protocol, antisymmetric geometric Kähler–Dirac action,
  exact `M†M + mu² I` regulator construction, bounded structural spectral
  interval, generated quarter-power rational pseudofermions, nested RHMC,
  tiny-volume Pfaffian/Ward/phase-overlap evidence, qualification, and
  preparation/trajectory benchmarks.
- Added independent Calabi–Yau metric qualification with disjoint sample
  ancestry, weighted held-out residual distributions, ESS, batch uncertainty,
  positivity/chart/pivot evidence, optional explicit Ricci audits, and evidence-
  bound frozen artifacts. Added transverse fixed-support complex-structure
  families, provenance-gated sampled Weil–Petersson/Yukawa integrals, general
  matrix-valued Chern-character forms, sampled characteristic-number evidence,
  qualification, and evidence-cost benchmarks.
- Added a source-clean conformal Einstein–AdS reference surface: the complete
  four-dimensional vacuum metric-conformal zero-quantity ledger, analytic
  constant-curvature AdS control, explicit generalized-wave/conformal gauge,
  timelike boundary and corner audits, a fixed-background reflecting conformal
  scalar runtime with normal-mode/energy evidence, conformally coupled scalar
  stress, provenance-bound scalar and holographic stress observables,
  qualification, source ledger, and benchmarks. This is not nonlinear
  dynamical AdS gravity or automatic holographic renormalization.
- Added exact finite SU(2) coupled-sector compilation with Condon–Shortley
  transforms, projector and operator-invariance evidence, plus a bounded
  two-particle lowest-Landau-level fuzzy-sphere application with explicit
  exchange statistics, complete pair-spin pseudopotentials, rotational
  evidence, labeled spectra, qualification, docs, and flux-scaling benchmarks.
- Added bounded two-dimensional Virasoro references: caller-derived
  second-order BPZ hypergeometric blocks with explicit branch/source and
  series-tail/nome evidence, plus exact `c=1/2` Ising four-spin identity and
  energy blocks with channel-summed crossing qualification. These APIs do not
  claim generic Virasoro recursion or a continuum 2D bootstrap.
- Added particle-spectrum semantics with explicit perturbative profiles,
  independent numerical/physical/provider/warning statuses, unit-bearing
  observables and running trajectories; bounded strict SLHA parsing and
  preservation; pinned external calculator execution; and a native log-scale
  RK4/Newton boundary-value workflow with analytic qualification and resolution
  benchmarks. No model-specific supersymmetric loop corrections are inferred.
- Added a bounded stationary double-well kink solve with analytic profile,
  energy, sector and stability evidence, plus scalar-envelope GNLSE response
  and propagation with explicit beta/loss, Kerr, optional causal Raman and
  self-steepening, fixed interaction-picture RK4, adaptive step doubling,
  spectral/refinement/work evidence, qualification, docs, and benchmarks.
- Added explicitly research-only quantum-geometry controls: expanded finite
  SU(2)/BF identities, fixed-graph Gauss-invariant spin-network bases and area
  values, complete finite-cutoff Lorentzian EPRL semantic admission, a pinned
  external process protocol, and the native analytic zero-spin SL(2,C) B4
  booster with quadrature/tail evidence, qualification, docs, and benchmarks.
- Closed bounded dark-matter production profiles with signed scientific claims,
  typed output/restart contracts, correlated mixed-component initial conditions,
  shared and distributed wave/particle/gas gravity, periodic finite-difference and
  pure-complex distributed AMR wave evolution, contact and isolated-wave profiles,
  differential/anisotropic, unequal-weight, frequent and spherical gravothermal SIDM,
  reversible multistate reactions with dark-radiation accounting, and native
  observables/inference. Every profile carries explicit support, capacity,
  conservation, rollback, provenance, distribution and differentiation evidence;
  automatic regime conversion, relativistic reactions, resolved 2-to-n radiation,
  and wave/Hamilton--Jacobi representation switching remain fail-closed nonclaims.
- Added an end-to-end polymer-physics stack: energy-shifted WCA and generic FENE
  atomistics, Kremer–Grest qualification, polymer conformation/scattering and
  equilibrium-rheology evidence, constant-mobility Brownian and discrete-FDT GLE
  runtimes, live chromatin–atomistic coupling, native isotropic PRISM with four
  closures and continuation, periodic linear/branched SCFT with implicit
  derivatives/cell/symmetry continuation, bounded partial-saddle and
  complex-Langevin FTS, deterministic material recipes and stable-ID topology
  lowering, admitted construction adapters, nonperiodic and explicit-winding
  periodic reaction epochs, network observables, cross-representation theory
  vectors, candidate qualification campaigns, smokes, benchmarks, and guides.
- Added a coupled phase-field multiphysics closure with a single ownership
  graph and total energy/entropy/conservation ledger; thermodynamically
  consistent nonisothermal grand-potential phases; calibrated anti-trapping
  transport; prefix-stable transactional nucleation; coherent small- and
  finite-strain mechanics; power-canceling Model-H flow; fixed-charge and
  fixed-voltage dielectric coupling; electrochemical flux, Maxwell stress, and
  Joule heat; power-adjoint transfers; coupled fixed-step/checkpoint identities;
  exact profiles; PFHub-style qualification; and compiled flagship performance
  evidence. Duplicate storage, incomplete exchange ownership, failed event
  inventory, Gauss-law defects, incompressibility defects, or global ledger
  failure reject atomically.
- Closed the extended phase-field production surface with registered
  discrete-gradient potentials, complete energy/work/source ledgers,
  heterogeneous FE blocks, wetting and imposed boundary fluxes, periodic H1
  constraints, anisotropic Onsager mobility, dense grand-potential evolution,
  fixed-capacity active phase IDs, accepted hp/AMR epochs, replayable spatial
  Wiener forcing, distributed ownership and checkpoint identities, exact
  candidate support profiles, integrated qualification, and compiled
  performance evidence. Unsupported potential laws, capacity overflow,
  inconsistent periodicity, failed transfers, and invalid physical ledgers now
  reject explicitly without state repair.
- Replaced the aspirational profile-based ROM facade and truth-backed online
  evaluation with content-bound physical basis artifacts, shared case partitions,
  explicit trial/test reductions, reduced-only affine online assembly, native
  fidelity and archive integration, physical-norm audit, scoped coercive
  certification, restricted polynomial operator inference, full-residual
  Galerkin/LSPG references, and distinct DEIM, GNAT, and ECSW hyperreduction
  contracts. Gravitational-wave ROQ now consumes a role-explicit basis directly,
  and cardiovascular truth cohorts retain their canonical operator targets rather
  than a parallel ROM truth payload.
- Closed the ROM production-and-beyond capability graph with governed maturity
  declarations, resource/admission/cost contracts, portable deployment bundles,
  physical vector-space POD and snapshot manifests, rectangular and transient
  projection, trace-qualified lifts, SCM/greedy/primal-dual evidence, selected
  residual plans and thin GNAT, fixed-reference geometry atlases, quadratic and
  coordinate-conditioned charts, sensor-history estimation and assimilation,
  spectral-submanifold identification, balanced and rational control reduction,
  symplectic and port-Hamiltonian projection, and immutable active-learning,
  enrichment, distributed-basis, and out-of-core correlation artifacts.
- Added conservative phase-change physics: analytic solid/liquid enthalpy
  inversion with implicit MAC mushy resistance, binary-alloy enthalpy/solute
  coupling, bounded Antoine saturation curves, homogeneous-equilibrium
  barotropic cavitation, pressure- and heat-driven two-material VOF transfer,
  conservative thermal diffusion, moved-stage PLIC reconstruction, and
  phase-aware overset fluxes with explicit conservation, admissibility,
  failure, and derivative-event evidence.
- Added a fail-closed micro/nanoflow capability stack: shared model-admission
  evidence; cell-local NTC DSMC with distinct VHS/VSS scattering, accepted-pair
  chemistry, physical walls/reservoirs, moments, and conservative continuum
  exchange; first-order continuum slip/jump/thermal-creep walls; one-way
  finite-radius particle transport; MAC-native PNP and resolved/thin-EDL
  electroosmosis; hydraulic DAE components; accepted-step atomistic nanoflow
  observers and immutable closure artifacts; and an end-to-end candidate DLD
  workflow with exact circular-post geometry, LBM flow admission, outlet metrics,
  empirical screening, and robustness evidence.
- Added the condensed-matter production-evidence layer without an umbrella physics
  capability: concrete immutable array archives now retain canonical periodic
  family/pencil/spectrum/IFC/DMFT, direct quantum-sector and TPQ/response, and
  semiconductor detector results against matching caller-prepared structure and
  exact source/profile/unit provenance. Added maturity-neutral owner/application-leaf
  profiles and disjoint campaigns for every implemented periodic, lattice/phonon,
  Green/embedding, quantum, spectroscopy, magnetic-resonance, semiconductor,
  soft-matter, and bounded frontier slice; an exact derived baseline ledger plus
  a separate frontier inventory; a public end-to-end smoke example; and a
  failure-preserving qualification/benchmark orchestrator. No release
  index, authority key, signed evidence, or capacity claim is shipped.
- Replaced compile-per-step phase-field helpers with prepared convex-split
  Allen–Cahn and mixed Cahn–Hilliard finite-element methods, one canonical
  binary free-energy model, interface-resolution admission, physical
  energy/dissipation and cumulative-mass gates, exact failed-step rollback,
  fixed-step production/checkpoint composition, scientific qualification, and
  compiled performance evidence. The qualified profile is closed, float64,
  single-device P1 triangles on one fixed homogeneous cell block; wetting,
  imposed boundary work, periodic constraints, AMR, multiphase thermodynamics,
  and distributed execution remain explicit nonclaims.
- Replaced the array-only replica and free-energy surface with phase-space-bound
  thermodynamic state tables, closed atomistic operator schedules, fixed-capacity
  kernel-qualified replica-exchange and SAMS segments, atomic continuation
  checkpoints, canonical controlled Hamiltonians, authenticated dense and sparse
  reduced-potential/work/derivative datasets, covariance-qualified FEP/BAR/TI/MBAR,
  pairwise sparse and full network inference, native switching execution, and explicit
  neutral solvation, binding, separated-topology, and mapped-relative
  protocol contrasts. The former endpoint-only alchemy, scalar alchemical term,
  anonymous work/energy estimators, and replica-state APIs were removed.
- Added bounded periodic wave-dark-matter Schrödinger--Poisson evolution,
  cosmologically normalized rare elastic SIDM, path-batched jump/guard composition,
  manifest-qualified terrestrial and solar dark-matter transport, continuum-plus-line
  indirect yields, species-resolved exotic energy deposition, stable halo lineage,
  rights-checked cosmology interchange, and exact-grid external matter-power products
  with explicit support, conservation, failure, differentiation, and provenance
  evidence.
- Added fixed-shape scalar Lanczos/Jacobi and matrix-valued block-Jacobi
  continued-fraction evaluation over complex shift families. Scalar forms retain
  explicit terminal-resolvent closure, lane-local truncation evidence, bound
  projection provenance, and shift/tail differentiation. Matrix fractions
  preserve explicit noncommutative upper/lower coupling order, accept terminal
  self-energies, isolate singular/nonfinite shifts, and report per-level inverse
  evidence.
- Added a native evidence-bounded laser-domain stack: coupled four-dimensional
  paraxial resonator closure and Gaussian-mode lowering, passive geometric-ray
  volume attenuation with per-medium/surface deposition ledgers, explicit
  finite/periodic pulse-time spaces and slowly varying electric-field envelopes,
  exact envelope/carrier-field bridging, direct different-grid Fresnel
  propagation, a bounded HDF5 profile for the pinned upcoming openPMD
  LaserEnvelope draft, passive bidirectional coupled-mode scattering, frozen
  semiconductor gain/index response, reduced deterministic and replayable
  stochastic traveling-wave laser dynamics with Fabry-Perot and distributed-
  grating threshold modes, certified finite-radius Bessel-zero Hankel
  transforms, scalar axisymmetric carrier-resolved propagation, and causal
  Raman, multiphoton-ionization, and Drude-current responses. Full transient
  drift-diffusion/laser coupling, nonzero cylindrical azimuthal order,
  magnetized long-pulse plasma, and laser-processing CFD remain explicit
  nonclaims.
- Added provider-complete HEP production profiles with bounded particle-event
  truth and signed-weight accounting, LHEF/HepMC/ROOT-profile interchange,
  native two-body hard-event generation, collision pileup composition, typed
  detector transport/hit/digit/tracking records, cell-explicit calorimeter
  response and sparse flow-matching fast simulation, collider analysis and
  likelihood primitives, accelerator beamline/collective contracts, and
  finite-density B/Q/S lattice, canonical, reweighting, HRG, critical-provider,
  and qualified equation-of-state tables. Native and external capabilities,
  derivative validity, overflow, support, provenance, and scientific nonclaims
  remain explicit.
- Extended HEP beyond the reference production slice with authoritative ragged
  host events and bounded packing evidence, operational conditions/exposure,
  process normalization and systematic-source semantics, shared governed
  binned/unbinned statistics, Awkward-ready columnar and framework contexts,
  native reference/fuzzy jets, calibration/vertex/particle-flow reconstruction,
  offline event-building/trigger/buffer replay, collider-theory/EFT prediction,
  ring optics/tracking and wakes, QCD transport and heavy-ion evidence,
  neutrino oscillation/rate workflows, coherent flavor mixing, clean-room
  trapped-particle phase-transition bubbles, fixed-target/LLP acceptance,
  distributed workload snapshots, and preservation bundles. Live controls,
  official experiment certification, and provider-owned production engines
  remain structurally external.
- Added dense fixed-rank TRG and HOTRG for uniform square-lattice partition
  tensors, including positive-semidefinite pair-weight lowering, exact
  plan/prepare/refresh identities, static resource admission, terminal
  partition accounting, local truncation and precision evidence, an Onsager
  qualification campaign, a compiled benchmark, and a runnable Ising example.
- Closed the production block-AMR geometry and execution seam with a canonical
  bucketed hierarchy/resource preflight, deterministic fill-aware patch
  clustering, high-order mapped metrics, explicit nonconforming mortar geometry
  and conservative fluxes, piecewise-linear two- and three-dimensional
  multivalued cut components, certified adaptive implicit sampling, polyhedral
  finite-volume lowering, physical common-refinement transfer, component-aware
  small-cell redistribution, unstructured viscous fluxes, disconnected-nullspace
  diffusion, moving swept-volume/content transactions with bounded multi-event
  localization, cut-complex cochains, commuting topology transfer and
  reflux-curl, finite executable signature caching, process-local live
  execution-group sharding, explicit derivative modes, and
  topology-reconstructing portable checkpoint/output artifacts.
- Added production-and-frontier QFT closure across improved compact-gauge
  actions and updates, lattice fermions and RHMC, distributed QCD ownership,
  observables, archives and continuum studies, Hamiltonian gauge sectors,
  fermionic Fock algebra, thermal DLR/Green-function and diagrammatic EFT
  workflows, relativistic scattering and VEGAS events, Gaussian/atomic and
  semiclassical QED, variable-sector VMC, exact learned and complex-weight
  methods, functional RG and nonequilibrium fields, supersymmetric lattice
  references, anyonic tensor categories, conformal bootstrap, and
  curved-spacetime QFT. Optional external lattice providers remain explicit
  availability probes when their packages are absent.
- Added explicit streaming three-term multi-shift Lanczos execution for
  self-adjoint shifted families below a certified spectral lower bound, with
  direct original-system residuals, conditional/certified forward-error
  evidence, complete resource accounting, and retained-projection execution as
  the default. Rational actions now propagate solve-error bounds through
  distinct pseudofermion refresh/action/force/acceptance policies and RHMC
  results; checked square solves expose `StabilityLowerBound` forward-error
  bounds. Streaming intentionally excludes preconditioning, warm starts,
  Arnoldi, nonreal shifts, and recurrence differentiation.
- Added physically certified scaled root systems with conservative stopping-limit
  conversion, matrix-free setup/adjoint propagation, complex-state support, and
  content identities; corrected Type-I/II Anderson damping, Hermitian secants,
  direct regularized Type-II least squares, bounded histories, initial fixed-point
  success, and exact work evidence; added explicit fixed-point-to-root conversion
  and independently certified singular/scaled root qualification cases. The former
  `PreparedScaledRoot` and `prepare_scaled_root` surface is replaced by
  `ScaledRootSystem` and `scale_root`.
- Added prepared native RA34PW2 solves and immutable record-once scheduled replay
  with exact accepted-step provenance, checkpoint-policy evidence, fail-closed
  weighted-RMS adequacy, and explicit schedule refresh.
- Corrected adaptive RA34PW2 error control to scale the componentwise embedded
  defect before weighted-RMS reduction. The unified `solve_rosenbrock` now owns
  fixed and explicitly requested adaptive execution; the separate adaptive entry
  point was removed.
- Added a finite lattice-field platform with cochain scalar `phi4` actions,
  exact local action caches, topology-native compact U(1), ordered non-Abelian
  boundary paths, matrix U(N)/SU(N) gauge links, Wilson actions, flat-torus
  and product-Haar Hamiltonian Monte Carlo, raw correlated-observable
  diagnostics, exact finite Z2 Gauss sectors, compact prefix-square MPOs, and
  open Schwinger-chain local/MPO/background-flux lowerings. The
  `CompactU1GaugeMeasure` constructor now consumes one canonical
  `CellComplexTopology` instead of duplicate dense incidence arrays.
- Added physical CAD revision and association identities, explicit B-Rep and
  planar partition results, generic region and patch controls, scheduled swept
  layers, planar-band evidence, coordinate-bound CAD persistence, and layout
  interchange/process-stack boundaries. Meshing providers now consume explicit
  topology-derived scopes; Gmsh coordinates belong to the B-Rep source, and
  fTetWild rejects unsupported patch controls.
- Added compact Morton execution planes, exact stable-ID k-nearest and radius
  queries, a Morton particle-neighborhood realization, deterministic
  capacity-evidenced FoF alternatives, distributed exact top-k merging, and an
  explicit Pallas distance kernel with native differentiation.
- Generalized the free-space Cartesian particle FMM through order seven with
  power-of-two coefficient scaling, capacity-evidenced Morton dual traversal,
  exact near completion, deterministic or compensated reductions, a
  whole-operator rematerializing VJP, and an explicit Pallas near-pair kernel.
- Added fixed-envelope bipartite Morton plane traversal and optional plane-dual
  spherical Laplace, Helmholtz, modified-Helmholtz, and vortex FMM execution;
  preserved layer/QBX far-field adapters; added wave-resolution route limits,
  high-order TreePM short-range Cartesian FMM, and an explicit
  capacity-evidenced screened-radius Ewald real-space route.
- Added native gravitational-wave inference with canonical one-sided detector
  spectra, interferometer response, declared waveform providers, normalized
  network likelihoods, physical parameter plans, nested-sampling preparation,
  phase/distance/time/calibration marginalization and joint reconstruction,
  exact-qualified relative binning, empirical-interpolation reduced-order
  quadrature, multibanding, posterior reweighting, hierarchical population and
  selection terms, simulation-based calibration, portable result context,
  bounded Bilby JSON import, an executable recovery example, qualification,
  and smoke/standard benchmark scenarios.
- Added normalized aligned-spin numerical-relativity polynomial-EIM mode artifacts
  with strict support/frame identities, caller-asserted content provenance, explicit
  unauthenticated/unqualified status, native spin-minus-two synthesis, geometric-to-SI
  evaluation, and nonprecessing mode symmetry; canonical one-sided PSD-weighted
  fixed-time overlaps and discrete phase/time-maximized matches; and a bounded
  UIB2016v2 aligned-binary remnant mass/spin fit. External JaxNRSur/Ripple runtimes,
  model HDF5, PSD/QNM tables, and phenomenological waveform coefficients remain
  unbundled and unclaimed.
- Added a layered black-hole closure across exact charted geometry and snapshot-bound
  ADM exchange; stationary/extended thermodynamics; angular perturbations and fixed-
  substep Schwarzschild Riccati/log-amplitude radial matching with generic
  $V/f=z^2W(z)$ order-12 infinity recurrence (finite Regge--Wheeler coefficients and
  recursive exact-rational Zerilli coefficients), independently gated Chebyshev ODE
  residuals, and strict axial/polar isospectral QNM regression; real scattering/
  superradiance and exact-state-bound Hawking spectra
  and bounded evaporation; accretion, plasma and first-order self-force; relativistic
  EOS/GRHD and periodic all-active GRMHD/CT, force-free, resistive and gray-M1 systems;
  bounded GR rays, typed polarized ray paths, exact chart/path/snapshot-bound midpoint
  sampling, MNY96 Stokes-I/K2 evidence with reference-unqualified polarization/Faraday,
  Jy images/interferometry and fixed-branch
  inference; Z4c/coupling; separately typed MOTS/apparent, isolated/dynamical and
  Hamilton-evolved offline event horizons; corrected characteristic Psi4 and
  harmonic-exactness BMS products; formulation-aware fixed-capacity block AMR; typed
  distributed restart; committed output/checkpoint receipts; complete artifact rights;
  resolver-evidenced production limits; exact runtime-manifest-bound qualification
  profiles; synthetic examples/benchmarks; focused guides and curated API pages.
  Technical evidence does not imply observational validity, a released production
  profile, external rights, or PNPL deployment authorization.
- Expanded the computational-chemistry candidate surface to general Gaussian
  shells/integrals, RHF/UHF/ROHF/GHF and moving-grid DFT response, bounded
  post-HF and representation-correct excited manifolds, vibronic/anharmonic
  spectroscopy, internal-coordinate reaction workflows, multipolar adaptive
  QM/MM, periodic Ewald/FFTDF/GDF/spin SCF, phonons/QHA/transport, and GW/BSE.
- Kept released chemistry support tuples narrow while adding separate candidate
  support dependencies and leakage-controlled qualification campaigns.
- Replaced paired tensor Gauss--Legendre adaptive cubature with native
  Genz--Malik and nested tensor Gauss--Kronrod rules, integrand-directed
  refinement, parent/children consistency errors, compensated signed
  reductions, strict point batching, physical axis breakpoints, and mixed
  scalar/`HyperRectangle` target support. `AdaptiveCubaturePlan` now takes one
  rule whose dimension owns the flattened coordinate layout; the former
  integer-first `low_rule`/`high_rule` constructor is removed.
- Extended the experimental learned total-energy D2V path with a
  pressure-consistent analytic particle stress, explicit learned support,
  portable frozen-model artifacts, atomic fixed-step D2V17 spatial transport,
  coupled population boundaries and force-work sources, leakage-safe physical
  rollout training and checkpoints, finite-volume-owned hybrid shock
  transactions, ordered multi-output DVM export, conservative D2V37 departure
  transport, and isolated matched-thermal research primitives. Exact energy,
  particle stress, learned constitutive flux, boundary/source ledgers, and
  failure rollback remain separately evidenced; no entropy theorem or
  paper-equivalent production shock claim is made.
- Added finite-molecule computational chemistry with explicit electronic state,
  model-chemistry, provider, property, and unit identities; loss-audited
  QCSchema, ASE, PySCF, and QCEngine boundaries; shared potential-energy
  surfaces; host-gradient geometry optimization; molecular Hessians, projected
  normal modes, RRHO thermochemistry, IR line strengths, lifecycle archives,
  atomistic Born--Oppenheimer adapters, qualification, and benchmarks.
- Added fixed-recipe selective reliability with pure dense OOF assembly,
  empirical-mass tie-block risk curves and weighted midranks, group-safe paired
  locked-test loss inference, and direct scalar interval diagnostics.
- Added inspectable temporal differentiation evidence; split composite,
  pushforward, and checkpointed pullback routes for Diffrax-backed evolution;
  matrix-free state and argument Jacobian actions; local derivative
  certification; argument-native shadowing problems; segmented JAX NILSS;
  discrete NILSAS with stored or recomputed adjoints and flow-neutral
  constraints; generic shadowing qualification; and sensitivity benchmarks.
- Added native fixed-capacity Cartesian block AMR with atomic host topology
  compilation, conservative epoch transition, source-classified FillPatch,
  block finite-volume ledgers, N-level SSPRK scheduling, composite scalar
  diffusion, exact-transpose packed distribution, fixed-epoch AD boundaries,
  and canonical stable-block checkpoint/HDF5-XDMF integration through the
  existing finite-volume lifecycle. Qualification remains limited to exact
  captured profiles and does not claim general AMR or external-library parity.
- Extended block AMR with sparse ancestry transfers, finite variable-patch
  shape buckets, bounded canonical node/edge/face/cell complexes, exact signed
  entity gather/scatter and commuting transfers, traceable mapped/ALE metrics,
  two-dimensional apertured embedded geometry, accepted-boundary moving-body
  topology transactions, and explicit variable-patch placement/restart.
- Added native orthonormal scalar spherical Legendre and angular/Cartesian
  spherical-harmonic evaluation with pole-safe derivatives, stable Cartesian
  normalization, lane-local zero/nonfinite refusal, and table-free evaluation
  of spherical spectral coefficients at runtime Cartesian directions.
- Added frame-explicit spin-weighted spherical point evaluation, regular and
  irregular solid harmonics, and matrix-free solid-harmonic synthesis over the
  canonical spherical mode layout.
- Added generalized integer-degree Gegenbauer values, modes-last Vandermonde
  evaluation, parameter derivatives, and private prepared quadrature,
  differentiation, and basis-connection resources.
- Added differentiated Riemann and Hurwitz zeta functions, principal complex
  dilogarithm and Spence functions, and a bounded general-order polylogarithm
  contract that refuses unsupported lanes.
- Added complete prepared three-dimensional Laplace, outgoing Helmholtz, and
  modified-Helmholtz multipole pipelines with all hierarchical passes, exact
  near completion, capacity/truncation evidence, and layer/QBX adapters.
- Added shared private spherical-Bessel sequences, migrated the cosmology
  radial table, and removed the geophysical digital-Hankel dependency on
  direct JAX fixed-order Bessel evaluation without adding public aliases.
- Added a prepared affine-simplex geometry map, scaled tiny-matrix determinant,
  side-specific interpolation fills, and one shared exact affine-Gaussian
  interval discretization kernel.
- Added native axis arrays and layout plans, native wavelet and orthogonal-polynomial
  kernels, native structured curvature, prepared finite Fourier transforms, and
  explicit active-set and barrier-KKT quadratic-program sensitivities.
- Added a bootstrap-safe distributed execution substrate with provider-neutral
  resource policies and plans, process-symmetric JAX execution groups,
  process-local batching, grouped worksets, ownership-aware distributed PCG,
  addressable-shard checkpoint/restart, cooperative failure scopes, ranked
  Slurm/Kubernetes launch, optional rank-local MPI collectives, and
  qualification-gated vendor profiles.
- Added a native causal-inference substrate with role-free observations and study
  designs; distinct DAG, ADMG, MAG, PDAG, CPDAG, and PAG semantics; randomized,
  adjustment, and finite general-ID/IDC functionals; exact finite and structural
  causal models with immutable interventions and abductive counterfactuals;
  cross-fitted g-computation/IPW/AIPW with fail-closed overlap and uncertainty;
  Fisher-Z, G², kernel CI, PC-Stable, conservative FCI, and bounded
  equivalence-class GES discovery; causal UQ experiment selection, conditional
  qualification, portable results, examples, documentation, and benchmarks.
- Added fixed-capacity active-key worklists, prepared target-grouped relation
  execution, virtual tensor index spaces, and sparse block topologies. Particle
  cell lists now store occupied cells only; sparse voxels and AMR metadata
  reuse canonical key grouping; Gaussian rasterization has a tile-major
  realization; and compact LBM, explicit/implicit/multifield MPM, phase-field,
  and transactional FLIP paths preserve logical IDs, capacity evidence, and
  branchwise differentiation.
- Added a default-silent Loguru event substrate with privacy-bounded text and
  canonical JSONL sinks, context-local correlation, structured training and
  provider/runtime events, explicit host/JAX telemetry snapshots, and
  process-safe sink ownership. Functional solver file logging now uses
  process-level `phydrax.logging` sinks and `log_every` defaults to zero.
- Added a transform-safe iteration execution substrate with bounded pure observers,
  typed domain records, explicit device stop rules, deterministic host sessions,
  capability-checked terminal/output/step/attempt/inner-iteration granularity, and
  checkpointed host cursors across production and training lifecycles.
- Added experimental PyTree-native conflict-free optimizer-update alignment
  with exact small active sets, canonical dual-QP fallback, real/complex cone
  evidence, and checkpointed gradient--update mismatch statistics across
  standard-Optax functional and neural-operator training.
- Added native functional domain decomposition with exact multidimensional,
  nonuniform, and periodic Cartesian topology; mapped-cover evidence; sparse
  partition-of-unity and side-aware broken fields; typed local references; physical
  value/flux/transmission, mortar, Nitsche, and augmented interface coupling; joint,
  persistent block, colored, relaxed trace-state, generalized, and bounded-staleness
  Schwarz training; arbitrary staged and V/F-cycle correction hierarchies; local
  Riesz residual norms; dense, KFAC, and matrix-free local curvature; transactional
  h refinement/coarsening and trainable positive-width partitions; explicit device
  placement and POU/Schwarz collectives; hybrid participants; restart; and
  content-identified deployment artifacts.
- Added multimodal acquisition collections, clock calibration, time-dependent
  frame routing, and bounded sample selection across external measurements.
- Added Hamiltonian graded-index rays with tangent-flow and caustic evidence,
  coherent thin-screen/multislice/Helmholtz Schlieren, matched CT projectors and
  reconstruction, and complex Cartesian/non-Cartesian MRI encoding.
- Added time-resolved surface, atmospheric, multipath, and stochastic LiDAR
  waveforms; bounded E57 and ROS admission; weather/FMCW radar profiles; and
  calibrated sonar waveform/beamforming/XTF contracts.
- Added task-bound neural-operator residual preconditioning, operator-informed
  Galerkin coarse-space lowering, immutable on-policy residual corpora, and a
  deterministic original-residual benchmark. Learned actions retain explicit
  field-transfer, resource, provenance, and FGMRES-only reliability contracts.
- Added a governed nuclear substrate with stable nuclide identities, processed-data
  provenance, canonical energy groups, material compositions, typed multigroup
  sources/fluxes, conservative fusion reactions, and fixed-network activation.
- Added axisymmetric tokamak conventions, bounded EQDSK and scoped IMAS
  interchange, nested flux-surface geometry, implicit core/current transport,
  fixed/free-boundary equilibrium, active/passive circuit coupling, transactional
  plants, shot governance, and fusion-to-activation workflows.
- Added scoped one-dimensional multigroup reactor diffusion, criticality, delayed
  neutron kinetics, candidate qualification profiles, synthetic qualification,
  examples, and performance benchmarks. All scientific profiles remain unreleased.
- Added a modality-neutral measurement substrate for physical quantities,
  sample supports, validity, uncertainty, acquisition identity, governed
  provenance, derivation lineage, and compatible observed/predicted comparison.
- Added generic scientific image supports and cameras, exact dynamic-surface
  rendering, LiDAR scan/point/range operators, and differentiable straight-ray
  Schlieren, knife-edge, and background-oriented image formation.
- Promoted camera, image-sampling, Gaussian raster, and photometric operators
  from velocimetry to their general imaging and rendering owners.
- Added production aerothermodynamics contracts and exact profiles spanning ionized
  multitemperature gas, per-reaction thermal control, implicit thermochemical source
  solves, ambipolar/electrostatic plasma coupling, and non-LTE multigroup radiation.
- Added persistent gas--surface chemistry, catalytic/plasma wall exchange, porous
  material response, conjugate heating, fixed-connectivity recession, and conservative
  gas/material topology remap.
- Added a native fixed-capacity DSMC substrate with VSS/VHS collisions, internal-mode
  relaxation, bounded chemistry, gas--surface exchange, production stepping, and
  fixed/dynamic continuum--DSMC coupling.
- Added named SST/DDES/IDDES closures, multicomponent DG admissibility filtering,
  high-enthalpy AMR/ALE evidence, distributed ownership ledgers, rights-bound
  validation campaigns, qualification tooling, and performance benchmarks.
- Added rights-checked medical-image assets with exact RAS/LPS, units, time,
  labels, tensors, NIfTI interchange, and audited image/mesh transfer.
- Added semantic compartment extraction and real multi-surface fTetWild meshing
  with exclusive cell zones and certified internal interfaces.
- Added metric networks, conservative embedded measure transfer, coupled
  3D–1D–0D transport, complete tetrahedral BDM₂/DG₁ Stokes with normal-flow and
  resistance constraints, CSF/PVS flow preparation, image-space inversion,
  identifiability evidence, and neurofluid workflows.
- Added exact-system high-speed flow composition: canonical mixture-safe viscous
  finite volume, diffusive source ledgers, physical wall capabilities, reconstructed
  surface loads and heat flux, normal/oblique-shock and expansion references, mapped
  airfoil grids, fixed-lift roots, buffet spectra/shock tracking, and rights-bound
  operator datasets.
- Added complete SA-neg-noft2 transport, explicit wall-distance and wall contracts,
  two-temperature neutral-gas states with thermal-mode energy, coupled fixed-work
  chemistry/relaxation, and hysteretic gradient-length Knudsen evidence.
- Added separate low-fidelity transonic small-disturbance and subsonic panel pressure
  policies. Neither route is presented as viscous, reacting, or supersonic CFD.
- Added leakage-controlled `ScientificCampaign` membership and
  unit/aggregation-exact `ScientificClaimProfile` evaluation, plus four narrow
  biophysical candidate profiles that remain explicitly unreleased.
- Added offline MegaScale/Tsuboyama protein-stability admission, grouped
  baseline and environment predictors, covariance-aware double-mutant challenge,
  and a fixed-construct periodic internal-coordinate decoder with unfiltered
  geometry evidence.
- Added source-pinned strand-displacement raw-trace admission, independent
  reporter calibration, effective-versus-mechanistic locked comparison,
  externally mapped conditional RNA ensembles, finite-support reweighting and
  thermodynamic closure, and content-addressed experimental design plans.
- Added zero-preserving timed radiation histories and plasmid-gel assessment,
  plus four-channel single-cell pulse/chase admission, identifiability, and
  held-out assessment. Repository application lanes report failed or
  inconclusive scientific gates without turning synthetic controls into
  experimental qualification; prospective qualification requires new
  acquisition after a frozen plan.
- Added a finance substrate with immutable point-in-time market and contract
  semantics, distinct physical/pricing/stress laws, curve and model calibration,
  analytic and stochastic valuation, econometrics, portfolio risk, credit/XVA,
  execution control, martingale transport, replay, archive, and qualification.
- Added accepted fixed-realization state-response pullbacks, blockwise physical and
  transpose evidence, all-at-once final recertification, heterogeneous multipoint
  state/design composition, simulation-anchored target matching, and frozen
  latent-to-physical state-design parameterization with mandatory final reanalysis.
- Added exact finite-outcome expected-information design with immutable log-space
  belief updates and bounded enumeration, plus correlated constrained noisy
  two/three-objective batch Bayesian optimization with pending-aware hypervolume.
- Added finite-horizon MAC/Boussinesq thermofluid material topology design and
  linear planar magnetostatic machine design with independently assembled torque,
  conservation, topology, bounds, and final-physics evidence.
- Added source- and executable-pinned XFOIL, DAFoam, HFSS Eigenmode/EPR/Q3D, and
  Fun4All/Geant4 detector-design adapters. External convergence, geometry/mode,
  derivative, dependency, correction, and artifact identities fail closed.
- Added native multi-fidelity SciML workflows with acyclic target-aware model
  hierarchies, sparse heterogeneous observations, leakage-safe physical-case
  splits, portable corpus archives, coupled fidelity MLMC, autoregressive
  Gaussian processes, target-information-per-cost acquisition, field correction
  operators, and fallback-free ROM evaluators.
- Added native staged multi-fidelity PINNs over `FunctionalSolver`: target-aware
  grouped split requirements, fixed heterogeneous observation penalties,
  frozen-parent additive and parent-conditioned corrections, continuous field
  transfers, target-owned replacement parameters, target-only evaluation
  evidence, and checkpoint-bound stage identities. Composed fidelity neural
  fields explicitly refuse KFAC until they expose an affine curvature layout.
- Added provenance-safe closure/operator deployment, conflict-free objective
  gradients, solver-interleaved periodic and MAC learning transitions,
  validation-driven native-Krylov refinement, terminal-physics flow matching,
  and conservative learned particle exchange bindings.
- Added a full-gated `CfCCell` with explicit elapsed-event semantics, packed
  physical-time execution, context-preserving recurrent stacks, fail-closed
  timed causal dispatch, and capacity-controlled irregular-event qualification.
- Added native heterogeneous neural-network execution with linear-storage cable
  solves, numerical event-time sensitivities, physical point neurons, bounded
  delayed routing, lifetime-safe plasticity, artificial recurrent spiking cells,
  population-code fitting, delayed regional dynamics, persistent BOLD
  observations, and bounded SONATA semantic interchange.
- Added explicit geospatial, vertical, time, borehole, and planetary coordinate
  contracts; pinned offline PROJ execution; and bounded SEG-Y 1/2, miniSEED 3, SAC,
  StationXML, raster, electrical, EM, potential-field, geodetic, and LAS adapters.
- Added 3D finite-patch, complete-electrode, singularity-subtracted point-electrode,
  line-current, and 2.5D DC resistivity; passive spectral/time-domain IP; borehole,
  marine, and mixed-dimensional casing workflows.
- Added free-space and spherical-harmonic gravity/magnetics, terrain/trend/continuation
  processing, constant/variable-density acoustic and isotropic/anisotropic elastic
  waves, CPML/free surfaces, spectral-element/AMR backends, FWI, RTM, traveltime,
  earthquake-source, surface-wave, ambient-noise, and HVSR workflows.
- Added layered, 3D tetrahedral H(curl), MT, implicit TDEM, and passive dispersive
  full-wave GPR electromagnetics, plus H(curl), shifted-Helmholtz, and true
  constrained-pressure-residual preconditioner composition.
- Added conservative multiphase component/energy flow, phase appearance,
  hysteresis/dynamic capillarity, freeze/thaw, vapor/atmosphere exchange,
  unstructured shallow water, wells, high-ionic-strength chemistry, monolithic
  reaction transport, and 3D/2D/1D/0D fracture networks.
- Added mixed Biot poromechanics, damage/contact/rate-state fault mechanics,
  earthquake cycles, GNSS/InSAR/tilt/strain observations, spherical geodynamics,
  calibrated petrophysics/geology, joint MAP/ensemble/pCN/time-lapse workflows,
  scalable covariance/prior/design actions, distributed halos, topology epochs,
  exact restart/resource refusal, and governed external-oracle/field qualification.
- Added native balanced power studies with separate physical/control contracts,
  sparse AC power flow, AC/DC optimization, explicit dynamic-machine and fault
  models, and bounded power-case interchange.
- Added reduced building energy models, explicit environmental boundaries,
  geometry/radiation enrichment, EPW forcing, native HVAC control, identifiable
  calibration, and held-out prediction.
- Added unit-aware carrier dispatch, independent storage capacities and physical
  chronology, investments/scenarios, and original-model conservation replay.
  Shared quantity-aware intervals compose the existing units and series substrates.
- Added oriented thermal capacitances, conductors, heat-conversion laws, material
  mixing, and provider-backed fluid heat exchange through native acausal DAEs.
- Added pinned host-only energy execution, FMI co-simulation and HELICS sessions,
  real external-reference routes, and cross-domain workflows with lifecycle
  archives and scenario-scoped qualification evidence.
- Added focused protein-folding, nucleic-acid-biophysics, and radiation-biophysics
  applications, plus exact single-cell transcript scenarios under systems biology;
  no broad bioinformatics namespace or duplicate simulation engines.
- Added explicit protein chemistry/force-field binding, joint thermodynamic and
  kinetic observation inference, paired-state enthalpy estimation, conditional
  rotamer free energies, rights-bound coordinate proposals, mixed Cartesian/rigid
  mechanics, and transactional co-translational activation.
- Added directed nucleotide identity, base-frame/eRMSD/torsion observations,
  chemical-mapping inference and reconstruction, rigid nucleotide model families,
  reversible secondary-structure CTMCs, and native electronic-site execution.
- Added source-pinned external radiation ledgers, mapped direct/indirect lesions,
  topology-aware clusters, explicit yield normalization, and staged calibration
  with held-out uncertainty and separate likelihood-rank evidence.
- Added a neutral loss-aware PDB record reader, identity-validated rigid site-load
  bindings, conditional rigid velocity heat baths, material insertion epochs, and
  event-exact CTMC hitting/absorption analysis. Scientific parameter, data, rights,
  and calibration gates remain explicit.
- Added a bounded semiconductor model family: named extensive carrier/energy/trap
  state layouts; aligned Boltzmann/Fermi–Dirac band thermodynamics; incomplete
  ionization; generalized Scharfetter–Gummel heterojunction transport; explicit
  sheet/dipole/thermionic interfaces; local high-field, electrothermal,
  carrier-energy, impact-ionization, WKB tunneling, and dynamic-trap ledgers.
  Added effective-mass Schrödinger–Poisson and density-gradient confinement,
  selected-source coherent transport with analytic semi-infinite leads and bound
  poles, conserving optical-phonon SCBA, refinable lead-memory transients,
  screened quantum response/noise, and explicit quantum/classical reservoir
  matching. Added leakage-safe correlated calibration campaigns, held-out
  prediction, provenance/rights archives, fail-closed empirical qualification,
  classical/quantum regressions, guides, API references, and benchmarks. No
  named-foundry calibration is claimed without authorized measurements.
- Corrected shared electrokinetic Poisson/Gauss and charge-continuity conventions
  across PNP, Maxwell, and PIC; stabilized Bernoulli differentiation at equilibrium.
  Sparse numeric factor refresh now preserves prepared route coalescing inside
  JAX loops, natural continuation preserves declared corrector spaces, and circuit
  operating-point solves honor declared residual scales.
- Added native geophysical quantity/storage bindings, explicit model calendars
  and interval support, pressure-coordinate measures, and intrinsic spherical
  tangent gradient/divergence/curl and Helmholtz wind inversion.
- Added deterministic gas-reservoir/multilayer-energy-balance climate scenarios,
  equilibrium-paired compressible dry columns/slices, conservative moist columns,
  and a fixed-step hydrostatic global spectral reference with explicit physical
  approximation, budget, rejection, and restart contracts.
- Added physically typed interval-integral coupling, slab/hydrostatic/Boussinesq
  ocean adapters, optional CF NetCDF/Zarr/GRIB interchange, native semantic
  archives, operator forecast/closure adapters, weighted climate diagnostics,
  and native ensemble-filter observation preparation.
- Repaired IMEX custom validators, zero-diagonal/zero-step derivatives and complex
  state promotion. Removed metadata-only balance-law integration-mode labels;
  finite updates remain process-owned and accepted source/transport/coupling
  inventory accounting is retained transactionally across retries and restart.
- Added forward and higher derivatives for fixed recursive spherical transforms,
  preserved shared geometry during native operator minibatch collation, and
  restored structured dynamics shapes for prescribed finite-volume advancement.
- Added independently checked balanced atmospheric references and dimensional
  energy/torque diagnostics; conservative gray column radiation; state-dependent
  wet-surface heat and water exchange; explicit conservative spectral water
  limiting with measured redistribution; and a restartable finite-rate moist
  column with cloud, rain, snow, sedimentation, and unresolved-mechanics evidence.
- Replaced phasewise anomaly contraction with a joint simplex/spectral
  projection that preserves the represented total-water field, measures
  phase adjustment against physical conversion, and closes moist enthalpy.
  Added energy-neutral angular-momentum projection, bounded TOA/surface flux
  preconditioning, and exact sequential checkpoint spinup segments. Raw
  corrections, lifetime intervention, stationary samples, and the distinct
  deterministic near-fixed-equilibrium gate remain explicit.
- Added paired conservative vapor/energy flux learning across declared resolution,
  interval, regime, and forcing supports, plus bounded physical-column calibration,
  identifiability analysis, held-out intervention scoring, and local experiment
  design. Synthetic qualifications remain explicitly separate from Earth-system
  validation and operational forecast skill.
- Added solver-neutral meshing specifications, revision-bound scopes, physical
  coordinate contracts, audits, quality metrics, staged provider results,
  interchange, topology lineage, and constrained fixed-topology optimization.
  Promoted reference-cell and coordinate geometry ownership to discretization;
  Gmsh construction now lives in `phydrax.meshing` rather than FEM.
- Added real optional Gmsh, Mmg, fTetWild, Manifold, Poisson, OpenVDB,
  VoroCrust, Omega_h, and TIOGA provider paths, including periodic/high-order
  CAD meshing, qualified straight layer sweeps, polyhedral output, and MPI
  adaptation/overset ownership evidence.
- Added compact mesh assemblies, shared `CellPartition` distribution lowering,
  conformal/periodic/contact/overset overlays, and safety-projected learned
  proposals with audited transactional acceptance.
- Added a source-pinned Potvin--Fuglevand 2017 sustained-isometric skeletal
  motor-unit population with exact quantity semantics, trainable numeric parameters,
  explicit central/peripheral fatigue mechanisms, hard-branch differentiation
  evidence, transactional rollback, a generic discrete-dynamics view, qualification,
  examples, documentation, and scaling benchmarks.
- Expanded the skeletal-muscle platform with source-named stochastic motor-unit
  discharge/twitch force, macroscopic fatigue/recovery, physical force calibration,
  complete Shorten fast-twitch cellular kinetics, structured moving-geometry
  one-dimensional fibers, sparse endplate territories, De Groote--Fregly
  explicit/implicit musculotendon dynamics, bounded analytic routes with
  three-dimensional lateral-cylinder wrapping, GASAM, prescribed-stress
  Heidlauf--Röhrle, and pinned idealized Almonacid muscle--aponeurosis continuum
  routes, physical fiber-current and ideal cylindrical-conductor EMG observations,
  feline spindle proprioception, Uchida--Umberger energetics, conservative retained
  heat with scalar heterogeneous Pennes fields, multimodal UQ, causal exact surrogate
  replay, immutable external-model interchange, and deterministic execution
  worksets/checkpoints. Each route retains one force owner and explicit
  source/data/hardware gates; numerical source equivalence is not biological or
  anatomical validation.
- Added a mathematically differentiable JAX-CPU sparse LU provider and a
  single-right-hand-side Krylov path that avoids unsupported batching of
  provider-backed preconditioner actions.
- Made high-order simplex nodal tabulation JAX-traceable through an equivalent
  Bernstein modal basis, enabling Taylor--Hood mixed finite-element closure
  conversion without NumPy tracer conversion.
- Added provenance-complete LES equations and production owners: static and dynamic
  periodic Fourier/MAC compilation; transactional dynamic ETDRK and projected MAC
  stepping; guarded static ETDRK and frozen MAC IMEX/SBDF2; enforced channel SBDF2
  stability with optional equilibrium-traction walls; accepted-step stochastic MAC
  inflow; static, buoyant, periodic-dynamic, and true-no-slip low-Re KSGS; learned
  stress Fourier/MAC divergence backends; device-resident distributed slab/pencil
  full-flow ETDRK/SSPRK production; pressure-stepped tetrahedral low-Mach restart
  continuation with conservative face-work KSGS production and explicit enthalpy
  thermalization; neglected or transported-SGS-energy Favre gas flow; fixed immersed
  MAC IMEX/SBDF2 ledgers; and collision-local LBM Smagorinsky. The public cutover
  removes `SmagorinskyLESClosure` and `MACStepRestriction` in favor of prepared LES
  plans and `MACLESStepRestriction`. `PeriodicModalTurbulenceStatisticsPlan` now
  binds compiled static or dynamic dynamics, and `PeriodicSpectralProductionPlan`
  takes `(dynamics, method, statistics, case, ...)` with an
  initial-condition-bound `PeriodicSpectralProductionCase`. Qualification outputs
  use the generic evidence spine, remain unsigned/unreleased candidates, and retain
  external base-profile release dependencies.
- Added a native optics platform spanning fixed-shape ray intersections,
  Snell/Fresnel interfaces, planar camera stacks, sequential/paraxial and bounded
  non-sequential tracing, sampled angular-spectrum propagation, thin and coherent
  field actions, dispersion laws, Maxwell/pupil adapters, differential Gaussian
  beamlets, pupil/PSF/OTF/MTF analysis, atmospheric and statistical-AO models,
  carrier-resolved nonlinear propagation, tissue radiative transport,
  fixed-frequency guided electromagnetic and elastic modes, SBS overlaps, and an
  optional host-only OpticStudio adapter. The Fourier-modal Maxwell boundary was
  hardened simultaneously with outward reference distances, directional periodic
  bases, physical unit-flux normalization, independent terminal-power auditing,
  and segment-aware continuous-layer dense fields.
- Added `phydrax.units`, an exact rational dimension algebra and immutable
  multiplicative unit catalog for explicit host-boundary conversion, coherent
  domain constants, content-addressed provenance, and raw-array prepared
  execution.
- Released the first public `phydrax.applications.battery` surface for the exact
  passive-sign, prescribed-current/rest lumped thermal ECM support tuple, with
  fixed positive R/C and capacity parameters, bounded OCV and entropic laws,
  native ODE execution, fail-closed status/termination and conservation
  ledgers, an external-evidence release-profile builder, generic trusted-index
  admission, a deterministic simulation plus generic scalar-optimization
  example, and guide/API documentation. This release makes no hysteresis, fade,
  circuit, multi-cell, pack, full-order electrochemistry, safety, lifetime,
  fast-charge, regulatory, or commercial-readiness claim.
- Added `phydrax.series`, a coordinate-neutral ordered-series substrate with
  shared or per-series masked supports, node- and edge-aligned numerical
  PyTrees, lazy reset-safe pair views, and explicit reconstruction policies;
  canonical trajectory data, sampled dynamics and state-space inputs,
  trajectory signals, and scalar cosmology histories now compose it without
  erasing their domain-specific validity or provenance contracts.
- Added reset-safe VAMP/VAC/TICA and Markov-state kinetics, exact full-batch
  variational encoders and model-backed collective variables, gauge-aligned
  learned free-energy biases, immutable atomistic learning campaigns,
  non-element molecular coarse beads with fixed-map force matching, and exact
  targeted free-energy maps with FlowJAX and alchemical endpoint adapters.
- Added the native rigid and soft robotics platform: explicit-root bounded URDF
  adaptation; four-space state geometry and true-dual mechanics; complete atomic
  plant, codec, checkpoint, and replay contracts; spatial native rods; PCS/GVS
  basis, reconstruction, materials, reduced dynamics, and integrators; atomic
  contact-free tendon and circular-capsule plane/self-contact plants; capstan,
  pressure, intrinsic-strain, variable-stiffness, and affine-magnetic actuator
  evaluators; continuum IK, observations, calibration, fixed-mode co-design, and
  sampling MPC; floating and fixed-topology rigid–soft composition; fixed-mesh
  FEM and fixed-topology MPM profiles; and an MJX-JAX complete-state plant gated
  by an exact 3.12.x provider pair and closed feature manifest. Added
  self-contained tendon/contact examples and a deterministic soft-rod benchmark
  matrix with evidence, residual, work, and storage reporting. Support claims
  remain limited to each exact declared capability tuple and runtime evidence.
- Added first-class surfel discretizations with stable point ownership,
  validated oriented tangent footprints, physical surface quadrature,
  boundary-atlas and simplicial materialization, Morton primitive bounds,
  bounded ray queries, and confidence-aware local sparse-voxel projection.
- Added deterministic explicit lowest-order H1 elements on conformingly
  segmented star-shaped polygons, with transported witness-fan condensation,
  exact trace and affine-reproduction evidence, component-aware constraints,
  reconstruction, differentiable geometry refresh, and capability-selected
  dense matrix-free local functional execution.
- Added the canonical `phydrax.applications.cardiovascular` platform with
  explicit, duplicate-free anatomy, electrophysiology, mechanics, circulation,
  hemodynamics, observations, and personalization facades; cross-domain
  quantity/case, fixed-capacity execution, checkpoint/replay, distributed
  reference, and fail-closed G0--G7 release contracts; harmonic cardiac
  coordinates and ventricular microstructure; phenomenological and physical
  monodomain, bidomain, eikonal, Purkinje/pacing, regional, and named cellular
  electrophysiology routes; passive/active mechanics, electromechanics,
  sarcomere, growth, and unloading workflows; 0D/1D circulation, coronary,
  valve, device, oxygen, fixed-wall flow, ALE/immersed FSI, and leaflet routes;
  observation, multimodal likelihood, inverse/design, cohort, surrogate
  refusal, learning, and native reanalysis contracts; public generic ownership
  for tensor diffusion, bounded array archives, and lifecycle support-bundle
  authorization; a hard-failing public end-to-end example, focused
  cross-domain integration tests, complete guide/API navigation, and bounded
  qualification/benchmark indexes. All supported claims remain limited to the
  exact declared research and engineering support tuple: no clinical,
  diagnostic, treatment, regulated-device, regulatory, or commercial-readiness
  claim is made.
- Added canonical Morton addressing, fixed-capacity sparse point hierarchies,
  traversed Barnes--Hut gravity, sparse occupied-level Cartesian and vortex
  FMM, brick-backed sparse voxel fields and qualified geometry sampling,
  atomic balanced dyadic adaptation with conservative field transfer, and
  explicit coarse/fine finite-volume lowering.
- Added `phydrax.signal` with explicit-axis differentiable windows and framing,
  finite direct/FFT convolution, causal FIR state, raw and aligned polyphase
  rate conversion, fixed-capacity causal streaming resampling, periodic Fourier
  resampling, and public fixed discrete wavelet transforms.
- Added research-tier conditional-affine chemical transitions with exact
  directional mass-action certification, inverse-free exponential/phi actions,
  reaction-shared positive rate correction, stoichiometric extent
  reconstruction, staged operator losses, portable artifacts, and explicit
  local `DiscreteSystem` deployment without clipping or hidden fallback.
- Added native order-two radial Laguerre, Fourier--Laguerre, Wigner, and
  Wigner--Laguerre transforms with physical `r**2 dr` normalization, together
  with resource-bounded exact directional ball wavelets and immutable ragged
  multiresolution coefficients.
- Added `phydrax.ein` as the package-wide optimized contraction boundary with
  native named JAX rearrangement, reduction, and repetition.
- Added log-stable numerator/support gradient accumulation shared by operator,
  discrete-dynamics, and standard-Optax functional training. Operator case
  measures now remain exact across weighted, masked, uneven, lazy, and sharded
  microbatches; optimizer, target, reporting, and checkpoint state advance only
  at accepted positive-support update boundaries.
- Added `phydrax.control.games` finite-horizon affine linear-quadratic
  full-state feedback Nash policies with explicit player control ownership,
  per-player quadratic values, case batching, differentiable nonsymmetric
  dense-LU solves, diagnostic-only rank SVDs, and independent curvature,
  stationarity, Bellman, conditioning, linear-status, and causal-failure
  evidence without regularization, pseudoinverses, clipping, or fallback.
- Added deterministic nonlinear game evaluation, physical/dimensionless nominal
  Nash residuals, exact-cost local quadratic policy suggestions, and
  residual-globalized finite-horizon iLQ with fixed-capacity plan/prepare/refresh
  execution and local nominal-stationarity evidence.
- Added explicit player-local, player-owned-coupled, and shared game-constraint
  ownership; sampled feasibility and multiplier layouts; convex open-loop
  variational equilibria with common shared multipliers; generic open-loop GNEs
  with player-specific shared-multiplier copies and optional bounded unilateral
  best-response audits; private nonlinear open-loop KKT; and fixed-active-set
  feedback quasi-Nash local models.
- Added prepared-noise stochastic feedback rollout, empirical-risk and paired-policy
  evidence, exact additive- and multiplicative-noise LQ control and feedback-Nash
  games, centralized observation-before-action Gaussian-belief LQG, and frozen-policy
  fitted Bellman evaluation with a BSDE bridge that keeps physical actions separate
  from martingale integrands.
- Added single-agent and player-owned open-loop stochastic-maximum-principle
  residual evidence, bounded one-dimensional HJB and zero-sum HJBI references,
  branch-explicit coupled-HJB policy iteration, and frozen-training/disjoint-holdout
  policy-game SAA with local empirical stationarity and cluster provenance.
- Added supplied frozen-law response evaluation, independently induced-law MFG
  fixed-point candidates, finite-scenario conditional common-noise MFG candidates,
  constrained individual/aggregate-generic/aggregate-variational MFG KKT evidence,
  finite-population continuation with complete numerical and simultaneous
  statistical deviation bounds, and MFC planner stationarity with explicit
  analytic or finite-particle measure-externality evidence.
- Added finite-state common-information pure-prescription Bayesian backward
  induction and an exact finite-state, finite-population empirical-law-lattice
  master-equation reference with Bellman, action-minimum, simplex, and discrete
  neighbor-transfer evidence.
- Added runnable nonlinear feedback, constrained open-loop, open-loop VE,
  stochastic feedback, additive LQG game, HJBI reference, mean-field fixed-point,
  and finite-state common-information examples. Each new game/control family
  retains its exact solution concept and does not silently repair inputs or fall
  back to a universal combined solver.
- Added qualified circuit-QED mode reduction and device assembly, one-to-one
  dressed-state tracking, sampled I/Q controls, leakage-aware gate metrics,
  exact-state local product formulas with reversible gradients, and exact
  heterogeneous MPO lowering without dense-Hamiltonian fallbacks.
- Added content-identified homogeneous Helmholtz thermodynamics with canonical
  component/phase-occurrence identity, explicit gas reference pressure,
  ideal-mixture calorics, Peng--Robinson residual properties and exhaustive
  roots, ideal-gas Gibbs equilibrium, tangent-plane stability, fixed two-phase
  TP flash, and frozen-composition homogeneous-mixture Euler flow.
- Added typed thermofluid components lowered to the acausal DAE substrate,
  immutable compressor maps/design calibration, role-specific spectral
  radiation coefficients and conservative matter exchange, and physical
  molecular-velocity kinetics with positive discrete Maxwellians, BGK,
  Shakhov, Maxwell walls, kinetic-breakdown evidence, and deterministic
  synthetic correction.
- Added a native real spectral-neuron layer with explicit ordered-eigenvalue
  selection, exact coordinate monotonicity constraints, fresh-initialization
  eigengap evidence, and invariant cluster-aware inspection.
- Added content-identified local quantum observables, lower-only Pauli-rotation
  program templates, grouped dense expectations, exact parameter-shift
  Jacobians, dense circuit feature models, fidelity kernels, variational binary
  classification, and native IQP/data-reuploading benchmark workloads without
  external quantum-framework dependencies or hidden normalization.
- Added native advanced-biophysics capability families: exact fixed-capacity
  path-space sampling and rare-event analysis; differentiable cable
  electrophysiology; dynamic particle relations and active biopolymers;
  Helfrich membranes and vertex tissues with transactional topology epochs;
  residual-gated polarizable and alchemical atomistics; compartmental systems
  biology with assertion provenance; and experiment-facing biophysical
  observation and qualification models.
- Added fixed-capacity open-boundary tensor-network completion with shared
  precision-aware SVD evidence, canonical QR sweeps, MPO construction/algebra,
  MPS action and compression, reusable bra–MPO–ket environments, network-native
  MPO Frobenius/Hermiticity diagnostics, capacity-bounded dense materialization,
  prepared two-site DMRG with truncation-aware Galerkin convergence, and
  one-site projector-splitting matrix-product TDVP.
- Added representation-specific MPS and locally purified `QuantumProgram`
  plan/prepare/refresh execution with template-state structure contracts,
  explicit nearest-neighbor routes, fixed bond and purification capacities,
  CP/PSD construction evidence, and observable norm, trace, and truncation
  loss without hidden SWAPs or normalization.
- Added immutable ordinary labeled-contraction structures with explicit output
  ordering, native contraction path/resource planning, fixed-signature
  prepare/refresh execution, precision provenance, and concrete prepared MPS
  and MPO inner-product consumers.
- Added static Abelian U(1), Z_n, and product-charge tensor layouts with
  oriented fixed-capacity legs, immutable tuple-block storage, separate MPS/MPO
  representations, blockwise environments and canonicalization,
  symmetry-preserving TEBD, and deterministic global cross-sector truncation
  evidence without fermionic or non-Abelian overclaims.
- Added the production tensor-network envelope: exact support tuples, conservative
  resource admission, execution manifests, bounded pickle-free archives,
  accepted-boundary checkpoint/replay, cancellation supervision, redacted
  telemetry, release qualification, and strict interchange/provenance records.
- Added production finite-chain methods with prepared environments, local/string
  MPO construction, variational compression, reduced/correlation/entanglement
  observables, projected-residual and variance-qualified finite DMRG, prepared
  one-/two-site finite TDVP, thermal purification, excited-state/response
  workflows, injective uniform states, VUMPS, and uniform tangent response.
- Added domain-neutral tensor trains with TT-SVD/rounding error bounds, tensorized
  grids and quantics, bounded deterministic TT-cross, structured Cartesian
  operators, ALS/AMEn solves, weighted completion, block eigenproblems, and an
  explicit tensor-train neural linear layer.
- Added canonical quantum instruments and experiments with exact branches,
  addressed replayable shots and feed-forward, route/decomposition ledgers,
  fixed-grid controls, MPO/LPDO Lindbladian workflows, Stinespring process
  learning/digital twins, and bounded service/interchange records.
- Added arbitrary-incidence tensor-network topology with traces, hyperedges and
  scalar nodes; inspectable deterministic schedules, full live-memory admission,
  exact slicing/checkpoints/reverse execution, placement and multi-device slice
  execution, finite PEPS/PEPO, boundary-MPS, CTMRG, simple/full updates, exact
  tree messages, loopy BP, circuit topology, and binary MERA.
- Added production Abelian block planning/algebra/solvers/open systems, explicit
  fermion grading and mode-order/Jordan-Wigner routes, and a separate SU(2)
  representation-category layer with deterministic CG/6j/F moves,
  multiplet-complete truncation, reduced MPS/MPO, DMRG, and TDVP.
- Added certified exact/bounded sharp-geometry realization with compatible
  MAC/FLIP/VOF coupling, explicit fixed-step and host-inspection adapters, and
  bounded nonconservative MacCormack transport for periodic passive tracers.
- Added a stateful functional-training runtime with canonical measure-weighted
  residual roots, named residual blocks, finite-width empirical neural tangent
  operators and diagnostics, pseudo-transient and causal residual transforms,
  gradient-norm and NTK-trace balancing, gradient alignment evidence, fixed
  evaluation selection, exact checkpoint/resume, named-axis sharding, physical
  time-window orchestration, and exact nonlinear defect correction.
- Added a Phydrax-native SOAP optimizer with resource-bounded per-axis Shampoo
  covariances, Adam moments in adaptive orthogonal bases, periodic QR refresh,
  independent moment/preconditioner dtypes, decoupled weight decay, JIT-safe
  mixed precision, and exact functional-training checkpoint state.
- Closed FVS-01–FVS-06 with mapped periodic viscous seam evidence, globally
  conservative multiblock positivity, explicit MAC continuation/checkpoint restore,
  canonical polyhedral finite-volume geometry, stage-refreshed moving WLSQ and
  fixed-combinatorics remap derivatives, arbitrary-normal/content-form entropy,
  mapped/ALE shallow-water balance, equilibrium WENO-Z/open/geostrophic routes,
  multilayer/Exner physics, shoreline event evidence, and LPP-resolved sub-float32
  storage.
- Added bounded stochastic capability families: multiplicative and affine-Hausdorff
  SING with explicit surrogate/audit semantics; finite coupled SPDE and
  particle/sparse-grid/separated Fokker–Planck approximations; represented-positive
  normalized densities and replayable stochastic boundaries; intrinsic Stratonovich
  and fixed-route rough preparation; finite-degree Wiener-signature certification
  with error/refinement evidence; finite GW/assignment/Gaussian-component/learned
  optimal transport; prepared finite diffusion bridges; and measure-explicit
  Riemannian/injective/conditional/eventful/hybrid/trajectory/finite-field flow laws.
  These additions do not claim infinite-dimensional execution, generic
  high-dimensional density solution, global GW/Monge optimality, exact mixture W2,
  continuum bridge exactness, path-space density, or densities for
  surjective/noninvertible routes.
- Added static leading-batch dense and shared-pattern sparse factorization artifacts,
  batched dense matrix-function and stochastic actions, explicit
  cross-dtype/complex sparse derivative and dual/Riesz/cotangent Hessian contracts,
  and threshold-certified bounded numerical inertia; Spineax zero-inertia remains
  unqualified.
- Added bounded public-JAX precision rewrite and finite-workload selection evidence,
  scalar FP8 and portable OCP-style MXFP8/MXFP6/MXFP4 formats with exact payload
  accounting, portable block-scaled contraction, deterministic local optimizer-state
  compression only (without communication or collectives), and complete complex
  parameter/optimizer/typed-RNG/auxiliary/checkpoint interchange.
- APP-01 added fixed-capacity single-pair close-encounter regularization with
  KS/Sundman evidence and rollback; clean-cutover
  `TLEPropagationPlan`/`TLEPropagationResult` with static near/deep SDP4 resonance
  routes; self-generated scalar Einstein–Boltzmann
  CDM/baryon/photon-polarization/massless-relic evolution with cold+baryon/total and
  unlensed TT/TE/EE products; and checksum-verified offline
  leap/EOP/gravity/ephemeris/IAU assets. Removed `Sgp4Plan`/`Sgp4Result` and the
  duplicate `EinsteinBoltzmannPlan`/`NativeBoltzmannResult` path.
- APP-02 added polar-cap/tripolar/equiangular-cubed-sphere hydrostatic mosaics,
  `TEOS10GSW75EOS`, explicit wet/dry epoch and saltation evidence, fixed/adaptive
  `ExternalModeSubcyclePolicy` schedules, and passive `TrajectoryData`
  lowering/advection. Replaced `split_substeps` and migrated continuation
  initialization to include the prepared ocean.
- APP-03 retains PR #235 as canonical for
  capillarity/wave/rigid/hydroelastic/two-phase/PLIC/contact-angle/graph-rezone, and
  adds explicit VOF wet/dry/moving-contact/surface-piercing/body-contact/breaking/
  overturning event evidence plus conservative two-phase remesh epochs.
- APP-04 and bio-specific APP-05 remain intentionally superseded by PR #232;
  bioinformatics stays removed and generic learned artifacts remain SNM-owned.
- Added held-out calibrated MC-dropout intervals; explicit frozen residual-noise
  mappings; proper/improper complex Gaussian observation laws; SWAG/SVGP state;
  overlap-gated Flow-NUTS evidence; structured kinetic actions; scheduled
  SGHMC/pSGLD; audited factor/operator minibatches; bounded nested plans; dense-exact
  causal HMC mass; and buffered particle-boundary evidence.
- Added bounded finite-atlas preparation and regular-level-set/immersion evidence;
  post-processing Gaussian and private Riemannian SGD; native complex optimizer
  leaves; fixed-rank density strata and explicit rank transitions; fixed-root
  Calabi–Yau moduli with mechanically gated non-proof certificates; exact bounded
  point-cloud/multiparameter/zigzag/cup/sheaf/spectral-page topology;
  coordinate-metric Clifford and nonassociative/G2/algebra-matrix families;
  finite-chart divisors, operator-specific analytic networks, and gauge transport;
  principal complex special-function continuation with Bessel order derivatives;
  and certified-tail compact homogeneous kernels with non-PD geodesic radial gating.
- K3/quintic trained checkpoints remain explicitly excluded qualification assets:
  existing constructors/solve/freeze/evaluate APIs ship no checkpoint, downloader,
  registry, format, or schema.
- Added bounded MPC-01–MPC-05 particle/mechanics closures: `CellMesh`
  barycentric/compact splats and conservative epochs; conserved wet DEM barrier
  reservoirs with periodic-envelope/stress evidence; fixed-budget LBVH, nonmatching
  tetrahedral hydroelastic patches, and Reynolds-film VI contact; equilibrium
  wall-vortex injection, uncertainty-bounded load recovery, solver-owned
  hybrid-event replay, and Helmholtz compressible augmentation; and atomic
  runtime-capacity SPH emission with exact source ledgers.
- Expanded spectral and structured linear execution with real JAX-mesh
  full-complex slab/pencil FFTs, horizontal-partitioned channel actions,
  resource-bounded layout/transposition evidence, partition-aware Thomas/SPIKE/PCR
  line solves, and invariant-extruded multiblock PCG whose block-direct factors are
  preconditioners rather than global direct solves. Line partition algebra remains
  in-process unless a higher-level communication owner is supplied; multi-host launch
  and scaling evidence are not inferred.
- Added generalized MAC pressure and control: frozen
  `-D(beta G_h p)` actions with Robin lifts and geometry epochs; exact
  transform/hybrid direct eligibility; PCG for symmetric positive actions; FGMRES for
  stabilized nonsymmetric traction; separate collective distributed projection; and
  prescribed-pressure-gradient, bulk-velocity, and frozen-density mass-flux
  method-stage response control with rank, conditioning, resource, residual, and
  atomic rollback evidence.
- Added exact candidate ownership for prescribed-marker, free-rigid,
  fixed-topology-sharp, deformable/contact, LBM-body, and resolved CFD–DEM immersed
  regimes. Two-phase runtime admission binds existing owners, support tuples, ranks,
  resources, derivative scope, motion/topology/geometry epochs, distributed
  reductions, gap state, sharp measures, and load provenance without route fallback.
- Added smooth, finite-volume, all-speed, shock-resolving, and slow-growth
  compressible-flow application policy over the canonical all-species homogeneous
  Helmholtz gas state. Added canonical mixture Navier–Stokes transport, normal
  characteristics, entropy evidence, full-species forcing/budgets/Favre statistics,
  relative-Mach all-speed HLL, and pressure-sensor/admissibility generic-HLL fallback.
  DGSEM/BR1, nodal-DG/LDG, structured/mapped WENO-Z/TENO/MP5, and Peng–Robinson
  phase-equilibrium ownership remain distinct. Temporal and modeled-spatial slow
  growth freeze one baseflow snapshot per parent step and retain
  `claims_spatial_dns=false`.
- Added reacting-flow mixture-averaged and bounded dense Stefan–Maxwell transport,
  fixed-schedule Strang and iterative-trapezoidal chemistry with atomic rollback,
  full-species reactive statistics/closure targets, and a separate low-Mach divergence
  constraint over the canonical component/schema/Helmholtz/mechanism/Euler owners.
  Chemical sources preserve full chemical total energy with a zero energy RHS; heat
  release is diagnostic. Cantera import/reference is an explicit host-only,
  non-differentiable, feature-gated boundary with explicit gas standard pressure.
- Added LBM nondimensional operating envelopes, per-device resource preflight,
  exact deployment compatibility, C0/C1/C2/C3 and conjugate-thermal unsigned
  candidate profiles, and passive sensible-energy CHT with equal-and-opposite
  interface heat rates and rollback. Profile evaluation does not set `released=true`,
  and host/device declarations do not by themselves establish multi-host execution.
- Added closure-data state/trajectory identity, symbolic filters and conservative
  alignment, deterministic target lineage, complete content-addressed chunk coverage,
  leakage-safe partitioning, train-only normalizer provenance, and artifact-bound
  conservative-face/spectral-drift deployment. Invalid spectral drift returns an
  explicit typed zero-drift fallback record rather than changing behavior invisibly.
- Added finite exact QL/CE2 and GQL/GCE2 statistical dynamics, independent-real
  barotropic beta-plane cumulant coordinates, dense/factor covariance evidence,
  bounded segmented NILSS, continuation, logical shard layouts, and semantic-preserving
  restart redistribution. Logical shard helpers are in-process array algebra, not a
  multi-device statistical solver.
- Added platform closure for exact support/evidence matrices and unreleased
  candidates, resolved run identities, pure forward configuration migration,
  transactional POSIX/conditional-object repositories, direct range-based
  topology restart, durable reference-service orchestration, Slurm/Kubernetes and
  identity provider boundaries, support bundles, process-local secret handles, and
  explicit signing/trust rotation. Asymmetric JWT/X.509 and Ed25519 require optional
  cryptography; no entry claims signed candidate evidence or universal certification.
- Added declared-incidence acausal DAE structural reduction; bounded DAE
  reset/consistency/regularity/manifold stages; generalized-pencil/Hopf
  continuation; prepared case-axis iLQR; Radau/multiphase/complementarity/
  stochastic/manifold transcription audits; continuous-path and finite-box
  optimality certificates; typed adaptive stochastic-delay interpolation;
  archived-primal delay backsolve adjoints; exact exponential/certified-tail memory;
  canonical hybrid event tape/replay/log-Jacobians; and fixed-capacity whole-solve
  segment evidence.
- Completed QPV-01–QPV-08 with positive-regulator finite-slice real-time paths;
  canonical adaptive/source/geometry evidence; periodic/U(1)/exchange measures;
  root HMC, chunks, proposal adaptation, and incremental caches; adaptive/symmetric
  and finite-subspace Cayley TDVP; resource-admitted
  electronic/periodic/no-pair/stochastic-trace routes; PR #236 canonical
  `QuantumProgram` measurement, bounded control, and tensor execution; canonical
  finite CPTP maps/integration; and finite
  Fock/HEOM/compression/steady-state/identifiability certificates. All claims are
  finite, truncation-aware, and fail closed.
- Wave C added revision-checked affine CAD-to-FEM meshing and prepared FE cell maps;
  root rank-r `PeriodicCell` and face-defined `PolyhedralConnectivity` with
  polynomial three-dimensional VEM consumers and hp adaptation; Laplace DP0
  three-dimensional kernel-independent FMM/H/H² with exact prepared near blocks;
  continuous-P1/DP0 scalar Calderón, stable dual spaces, mortar traces, nonmatching
  FEM–BEM, screen-junction, modified-Helmholtz, and displacement-discontinuity
  products; bounded finite-image periodic Maxwell and rank-two periodic free-surface
  products; fixed-history elasticity/Maxwell FEM–BEM CQ node-family controllers;
  fixed-topology nonlinear/viscous-potential and second-order QTF products; bounded
  contact/fracture operator lifecycle; and epoch-bound prepared capacitance with
  explicit topology transitions, fixed-epoch coordinate JVPs, and a
  rank/shape-certified stable dual Calderón preconditioner. These claims do not cross
  epoch or pair-class changes and do not extend outside certified shape-regular dual
  families.
- Added optimization/search/calibration capabilities: sparse public `ConicProgram`
  with native-device and sparse Clarabel routes; bounded CVXPY and explicit MPAX
  representations; public finite top-k/Pareto/adaptive reducers; bounded
  mixed-integer convex search; mixed/Pareto differential evolution with guarded
  validity; covariant/interval/group/subset calibration contracts; weighted
  PAV/typed ordering; relaxed Bernoulli/top-k; inverse-logit evidence; and prepared
  CSG continuation. Added direct `SparseStorage`-to-BCOO MPAX sparse lowering for
  zero/nonnegative cones; matrix-free conic JVP/VJP through
  `JacobianLinearOperator` with matching verified `StabilityLowerBound` and
  selected-projection `ConicGeneralizedDerivativePolicy` evidence; canonical
  conic exact/interval/group relative-entropy calibration; KFAC logical
  block-axis/kind/complex-Cartesian/sharing metadata and structured layout
  lowering; and a clean cutover from the legacy private finite reducer, with
  control, UQ, and tool callers migrated to the public surface.
  KKT inertia now consumes canonical `linalg.InertiaEvidence`.
- Closed CID-01–CID-12 with typed affine trace enforcement, signed adaptive
  populations, lazy ragged pooling, bounded breakpoint discovery, N-D adaptive
  cubature, adaptive Smolyak integration/interpolation, typed probability reference
  transports, GTA-evidenced nonuniform scaled cubature, matrix-free Type-1 scattered
  Fourier fitting, mixed Fourier/Chebyshev/Legendre reconstruction, trainable
  B-spline banks, and certified rational/trainable KAN topology transitions.
- Expanded bounded GP/BQ/coreset capabilities with rational/separable state-space GPs
  (SHO, stable CARMA, sums, repeated/derivative/spatial rows, exact associative
  covariance filtering, and certified Bernoulli/Poisson Laplace sites);
  fixed-capacity iterative and UQI action-space computation-aware inference;
  finite-coordinate signature-path functionals; mixed constrained q-batch Bayesian
  optimization with native GP fitting; exact interval/finite-measure/finite-feature
  kernel means and sequential BQ; and native operator-case/query, trajectory-block,
  and empirical-cubature adapters.
- EPC-01–EPC-04 added bianisotropic/patterned-port continuous-z Fourier modal
  execution with TO-PML, finite-aperture fields, and harmonic epochs; nonperiodic
  reduced PIC/Maxwell, curved FE location, and finite-phase/ALE FLIP; integer-ratio
  multilevel LBM AMR, prepared replay, and forward-VJP IREE; and fixed-capacity
  higher-order/adaptive coupling waveforms, windows, and topology epochs.
- Fixed-capacity per-collocation Diffrax quadrature now participates in the canonical
  `IntegrationPlan`/`materialize`/`reduce` lifecycle with solver-identity and failure
  evidence.
- SNM-01–SNM-17 added arbitrary-query wavelets and directional scattering, point
  O(d) CNO, multi-source frames and coefficient flows, checksummed first-party
  FNO/DeepONet weights, complete recurrence/rollout, boundary-aware masked CNO/UNO,
  replayable Galerkin/characteristics, attention replacement/anchors, modal
  discovery/recovery, generalized residual layouts, transformed complex alias-aware
  low rank, constrained polyconvex/Onsager wrappers, CID collocation with typed
  integral rewrite and target/causal workflows, and soft/learned-cutpoint ordinal
  classification. Tier promotion remains excluded.
- Added deterministic dense local quantum programs with explicit mixed-dimensional
  Hilbert layouts, ordered local unitary and Kraus contractions, CP-by-construction
  and trace-preservation evidence, resource-bounded plan/prepare/refresh execution,
  physicality diagnostics, and fixed-schema JIT, batching, and gradient contracts.
- Added prepared harmonic-balance planning, resource evidence, numeric refresh,
  and provenance around the existing Fourier-collocation circuit residual and
  matrix-free native nonlinear solve.
- Closed the single-process production high-order conservation surface with
  normal-first boundary capabilities, typed boundary traces, method-neutral
  stage ledgers, generalized operator programs, affine/weight-adjusted/exact
  mass strategies, arbitrary-order prism/pyramid references, transformed
  periodicity, generalized SBP entropy flux differencing, entropy-compatible
  mortars and boundary contracts, generic entropy-diffusion viscous DG,
  shape-generic filtering, conservative subcell/correction ledgers, hp/ALE/GCL,
  IMEX/LTS, resource and sensitivity evidence, durable run transactions, and
  byte-bounded exactly-once output.
- Added beyond-core reacting multispecies flow, ideal-MHD and shallow-water
  entropy pairs, LES/RANS and wall closures, CAD curvature adaptation,
  conservative sliding/cut-cell/overset coupling, and frozen-event reverse-time
  topology adjoints. MPI and distributed execution remain intentionally outside
  this closure.
- Added high-order conservation completion with physical DGSEM boundaries,
  conservative SSP-stage entropy filtering, tensor LDG Navier–Stokes, stable
  simplex and hybrid references, exact-mass nodal DG, mixed 2-D/3-D mortars,
  high-order mesh import, cost-aware distributed phases, runtime checkpoints,
  exact-time schedules, streaming triggers, and bounded asynchronous publication.
- Added advanced hydrodynamics with corrected graph-stage timing, pressure/reference
  semantics, unified mapped kinetic and boundary ownership, truthful work ledgers,
  variational surface tension, coherent wave forcing/absorption, vertical rezoning,
  shoreline handoff events, submerged rigid/modal coupling, and a separate
  conservative incompressible two-phase VOF/CLSVOF product with variable-density
  projection, capillarity, moving-body forcing, topology evidence, restart, output,
  qualification, examples, and benchmarks.
- Added executable geometry-state validity, exact analytic extrusion and revolution,
  dense host-discovered fixed-topology implicit surfaces with normal-gauge projection
  and regularized native QEF realization, and graph-harmonic finite-element mesh
  motion with signed-Jacobian evidence, safe rejected-trial fallback, qualification,
  examples, benchmarks, and explicit topology-refresh boundaries.
- Added prepared periodic Fourier-shell statistics with continuum FFT normalization,
  Hermitian mode accounting, DC/Nyquist/final-edge policies, measured one-epoch matter
  power, auto/cross spectra, phase-sensitive spectral discrepancy, Parseval evidence,
  and inverse particle-field realization through existing splat, covariance,
  optimization, and sensitivity substrates.
- Added fixed-topology one-phase free-surface ALE hydrodynamics with graph
  geometry, extensive mapped momentum/scalars, conservative kinematic GCL,
  nonorthogonal mapped Hodge, mixed pressure projection, strongly coupled
  second-order stepping, accepted work ledgers, strict restart/output,
  qualification, examples, and benchmarks.
- Added hydrostatic primitive-equation ocean modeling with prognostic free surface,
  extensive layer transports and tracer inventories, implicit and split-explicit
  external modes, z-star and partial-cell geometry, freshwater volume sources,
  Flather/radiation boundaries, conservative wetting/drying, beta-plane and bounded
  latitude-longitude metrics, checked vertical implicit mixing, nonlinear seawater
  thermodynamics, Ri/KPP-like/TKE/Redi-GM closures, accepted ledgers, restart/output,
  qualification scenarios, examples, and benchmarks.
- Extended marker-flow coupling from the fixed uniform baseline to a shared
  stage-inverse KKT contract with explicit route state, physical-boundary correction,
  rank/condition gates, multiple regularized kernels, deterministic/compensated
  transpose reduction, variable-density and SPD variable-viscosity stages, nonuniform
  and mapped transfer, accepted-time rigid backward-Euler/midpoint, monolithic FE
  Newmark, native joint/contact adapters, resolved-subtraction lubrication, composite
  AMR impulse reflux, distributed single-owner transfer, conservative marker topology
  epochs, divergence-free projected transfer, sharp cut-cell and immersed-interface
  families, moving sharp epochs, fluctuating inertial and overdamped FIB methods,
  complete checkpoint/replay/output/runtime records, canonical examples, qualification,
  and scaling benchmarks. Advanced mapped, AMR, distributed, contact, sharp, and
  stochastic families retain explicit case-specific qualification gates rather than a
  blanket production claim.
- Added an authoritative surface and boundary-integral platform with checked
  linear solves, scalar Calderón formulations, periodic scalar kernels,
  FEM–BEM coupling, finite-depth potential-flow hydrodynamics, adaptive and
  block execution, portable archives, static elasticity and Stokes kernels,
  convolution quadrature, RWG Maxwell support, and fail-closed commercial
  qualification evidence.
- Reconciled cosmology, astrodynamics, and astrophysical-observation foundations:
  dimensional scales, artifacts and derivative capabilities, labeled observation/
  covariance/likelihood algebra, direct and hierarchical particle gravity, KDK
  transactions, ratio-two AMR mechanics, and event replay now have core owners.
  Domain applications retain comoving/canonical/scale-factor, physical epoch/frame/
  encounter, and instrument-specific semantics. Removed the astrodynamics nominal FMM
  and TreePM names that did not implement those algorithms.
- Added bounded maximal native cosmology profiles: fixed-layout thermodynamics/scalar
  transfer/line-of-sight algebra, global S3 manifold/KDK/harmonic Poisson/particle
  transfer, typed multi-release survey composition, deterministic FoF/unbinding/M200m/
  substructure/merger products, dynamic replayable stochastic stellar feedback,
  two-level ratio-two AMR, a shared Morton particle octree, isolated Barnes--Hut,
  uniform Cartesian FMM, and BH-short-range single-device TreePM. Each profile records
  explicit unsupported physics, topology, approximation, capacity, distribution, and
  communication boundaries.
- Added experimental granular micro--macro completion: fitted finite-volume
  capillary bridges with analytic energy and fit margins, radius-derived contact
  envelopes, conserved film/bridge inventory and exposed-area evaporation,
  balance-audited particle and interaction-segment continuum fields, sparse
  multilevel polydisperse neighborhoods, and dense-authority deforming periodic
  DEM cells with mixed stress/strain control and cell-work rollback.
- Added commercial Material Point Method closure contracts: exact claim tuples and
  executable support decisions, intended-use and G0--G7 release evidence, durable
  atomic checkpoint generations, HDF5/XDMF/VTK output, host-side supervision and
  observability, PIC/FLIP/blended/APIC transfer and independent advection, affine and
  post-advection MUSL, vector-root anisotropic plane stress, non-associated
  Drucker--Prager and Mohr--Coulomb plus Modified Cam-Clay, typed porothermal fields,
  simultaneous K-way contact with essential constraints and shared rigid reactions,
  topology-aware moving-domain and compact implicit actions, deterministic execution
  and capacity certificates, distributed ownership/global transactions, conservative
  particle lifecycle and ratio-two AMR, and evidence-tagged branchwise, event-aware,
  generalized, surrogate, stochastic, or nondifferentiable derivative products.
- Added full nonlinear solid-mechanics closure: canonical finite-strain laws,
  safeguarded plane stress, mixed incompressibility, conservative and follower
  loads, transactional continuation, physical bifurcation/selection, current-
  geometry contact, sharp and diffuse fracture, state-certified topology
  optimization, and parameter-measure-aware amortized operator learning.
- Added explicit state/adjoint acceptance evidence, prepared neural-field
  stationarity and virtual-work roots, separate physical static/dynamic
  stability contracts, and accepted-state continuation checkpoints/replay.
- Added three-dimensional Cartesian rigid-lid Boussinesq ocean process modeling
  with linear temperature-salinity reference physics, weighted-skew f-plane
  Coriolis, directional scalar diffusion, conservative surface scalar fluxes,
  impermeable surface stress, coupled fail-closed SSPRK3, accepted budgets,
  strict restart/output archives, qualification scenarios, examples, and
  benchmarks. Hardened coupled MAC scalar CFL, boundary-stage propagation,
  buoyancy exchange evidence, and rotation/stratification step restrictions.
- Added native fixed-topology partitioned multiphysics coupling with exact typed
  participant ports, direct and paired field transfers, deterministic SCC plans,
  explicit Jacobi/Gauss–Seidel sweeps, physically certified implicit interface
  roots, atomic rollback, fixed-window replay, fixed-grid waveform/subcycling
  contracts, resource and work evidence, and explicit algorithmic or implicit
  differentiation semantics.
- Added the fail-closed `iga.tensor` R1 isogeometric foundation for regular
  untrimmed full-dimensional 1D/2D/3D polynomial and NURBS maps; anisotropic and
  independent geometry/field grids; direct-tensor and extracted-Bernstein
  realizations; explicit common integration overlays; self-periodic traces;
  h-, p-, and k-refinement transfer; scalar, vector, and mixed H1 fields; linear
  elasticity, thermoelasticity, and generalized eigenspaces; fixed-topology
  differentiable numeric refresh; and immutable native restart lineage. Added
  exact allow-listed support tuples, deterministic per-case qualification
  manifests, an unreleased capability-profile producer, public examples,
  S1 migration fixtures, and record-only performance producers. Sampled map
  evidence remains neither a global injectivity certificate nor BRep/CAD
  support, and no capability is released without separately signed gate evidence.
- Added the representation-independent `phydrax.variational` functional substrate,
  DomainFunction bindings, and prepared-local value/first-variation/Hessian
  execution for coupled finite-element and isogeometric potentials.
- Unified `IntegralFunctional`, `VariationalEigenspace`, and
  `InvariantSubspaceResidual` on typed integration sources; fixed randomized
  objectives now require explicit realizations.
- Added `LocalFunctionalAction`, `finite_element_form_from_functional`, and
  `compile_finite_element_functional` alongside representation-bound
  `CellEnergyAction` and `FiniteElementFunctional` adapters.
- Routed the portable Neo-Hookean functional, DomainFunction operators,
  finite elements, and material points through the canonical finite-strain law.
- Closed remaining advanced-cosmology boundaries with projected canonical physical
  state, content-addressed products/artifacts, dependency-aware derivatives, shared
  observation/covariance likelihood algebra, concrete pinned precision-process
  wrappers, one-loop SPT, calibrated 200m halo/galaxy foundations, release-locked
  survey likelihood contracts, primordial H/He microphysics, local-curvature evidence,
  low-resolution CMB sky/TOD/mapmaking, periodic Ewald qualification, snapshots, and
  distributed-PM feasibility. Native full Boltzmann/CMB parity, global curved N-body,
  generic surveys, stochastic feedback, and production tree gravity remain explicit
  non-goals rather than fallbacks.
- Added a common chemical species and phase schema, NASA and polynomial species
  thermodynamics, prepared deterministic and stochastic mechanisms, native stiff
  reactors, extended rate laws, YAML interchange, and calibration coordinates;
  added compatible Poisson--Nernst--Planck transport, reactive electrodes,
  electrohydrodynamic and multiphase electrolyte coupling; and added compact
  Q-tensor Landau--de Gennes, Beris--Edwards, anchoring, active, chiral,
  electrostatic, and electrolytic liquid-crystal dynamics.
- Added one fixed-capacity runtime particle-population authority with activity,
  mass, incarnation-safe slot reuse, deterministic allocation/deactivation, DEM
  lifecycle migration, and runtime particle-splat masks.
- Added advanced PIC capabilities: integer charge states, conservative binary and
  background collisions, impact/field ionization, 1D3V/2D3V compatible Maxwell,
  reduced PIC current projection, open particle ledgers, CPML compatibility,
  integer moving windows, affine simplicial electrostatic/Whitney-current PIC,
  conductor KKT coupling, unstructured electromagnetic PIC, and matrix-free
  semi-implicit particle response with bounded Gauss correction.
- Added advanced FLIP capabilities: deterministic fixed-pool reseeding, particle
  level-set and ghost-fluid geometry, sharp capillary pressure jumps, moving-solid
  cut-cell and particle collision ledgers, free-surface viscous measures,
  variational symmetric-strain viscosity, and two-phase one-velocity FLIP.
- Added fixed-geometry 3D Laplace DP0 surface Galerkin capacitance solves with
  explicit weak/strong maps, bounded singular and near-pair quadrature,
  nonmaterializable blocked actions, immutable conductor selections, physical
  charge integration, and reuse of the existing direct and QBX layer evaluators.
- Added fixed-capacity two- and three-dimensional vortex methods with
  Gaussian free-space direct fields, periodic vortex-in-cell inversion,
  conservative particle-strength exchange, classic stretching, regularized
  filaments, steady and unsteady lifting surfaces, rigid polygonal vortex
  panels, boundary-sheet transfer, conservative remeshing, explicit rVPM and
  relaxation operators, nonlinear polar closure, fixed-tree acceleration,
  actuator/rigid/stochastic/learned workflows, qualification evidence, and
  fixed-topology differentiation contracts.
- Closed the native vortex capability boundaries with typed source/target and
  capability contracts, dynamic-core formulations, periodic Ewald and
  free-space FFT authorities, corrected P3M, hierarchical 2-D/3-D FMM,
  transactional populations and epoch replay, shared ring/sheet wakes,
  multi-surface lifting and complete loads, native 2-D/3-D panels, no-slip and
  immersed wall coupling, rigid/flexible FSI, rotor/actuator/control/acoustic
  workflows, stochastic ensembles, constrained learned reconstruction and
  assimilation, portable checkpoints/exports, and explicit sharding evidence.
- Added fixed-topology material-measure immersed-boundary coupling on uniform
  unit-density MAC grids: local cubic B-spline marker routes, force/torque/work
  certificates, exact prescribed pressure-plus-marker projection, IMEX-Euler and
  SBDF2 execution, explicitly separate penalty CFD–DEM, generic free rigid-body
  coupling, fixed FE marker H/H* maps, synchronized deformable coupling, and
  fixed-routing implicit sensitivities. Variable density, mapped/AMR/distributed
  markers, remeshing, contact extensions, fluctuating hydrodynamics,
  divergence-free interpolation, and sharp-interface changes remain unsupported.
- Added field-valued logarithmic compressible Neo-Hookean reference energy,
  line-search-safe nonfinite integral propagation, and an experimental matched
  neural-variational/finite-element hyperelastic qualification.
- Added advanced cosmology contracts: curved/CPL FLRW geometry and distances,
  realization-safe semantic transfer/power products, process-isolated linear-theory
  interoperation, neutrino component algebra, model-card power corrections,
  adiabatic gas--particle shared gravity, analytic halo foundations, Limber/RSD
  predictions, canonical CMB spectra, and bounded periodic force qualification.
  Periodic LPT/PM remains flat-only; calibrated external spectra and production
  distributed gravity remain explicit provider/qualification boundaries.
- Closed the declared astronomy capability boundaries with exact astronomical time
  instants and routes, IERS Earth orientation, compiled frame graphs, pinned
  artifacts and Chebyshev ephemerides, CCSDS/TLE products, high-fidelity force and
  light-time models, adaptive Gauss--Radau IAS15, analytical/DSST propagation,
  bounded event and maneuver schedules, encounter and hierarchical gravity,
  coupled variable-mass vehicles, tracking/variational/orbit-determination/mission
  products, calibrated WCS imaging, surveys, radiative transfer, waveform and
  exoplanet operators, native early-universe/Boltzmann/nonlinear cosmology, and
  compact-object EOS/TOV models. Provider discovery, network access, external data
  redistribution, and smooth-gradient claims across discrete topology remain
  intentionally excluded.
- Extended Material Point Method with explicit USF/USL-minus/MUSL schedules,
  fixed-capacity adaptive realization and scheduled replay, constitutive capability
  and algorithmic-tangent contracts, isotropic plane stress, multiplicative
  finite-strain J2 plasticity, uGIMP/cpGIMP/CPDI/CPDI2 particle domains, rigid and
  two-field Coulomb contact, material/velocity-field identity state, active-block
  semantics, compact block storage, dense matrix-free implicit roots, AT2 diffuse
  fracture, and separate field-partition/CPIC sharp-fracture paths. Each family
  carries transactional rollback, branch/topology evidence, qualification artifacts,
  compatibility limits, and explicit differentiation semantics.
- Added one- and two-dimensional Cartesian wet/dry shallow-water finite volumes with
  exact dry-state semantics, prepared static bathymetry, Chen--Noelle hydrostatic HLL
  face contributions, equilibrium-aware MUSCL reconstruction, SSPRK-stage conservative
  positivity, accepted one-sided bed-integral evidence, f/beta-plane Coriolis forcing,
  renderer-neutral observables, output support, qualification cases, and benchmarks.
  Removed the unqualified one-dimensional shallow-water f-wave path.
- Added native experimental velocimetry with mask-aware multipass and ensemble
  PIV, explicit peak/validation/replacement evidence, calibrated physical
  conversion, pinhole/distorted/refractive camera rigs, robust calibration and
  triangulation, conflict-free multi-view particle reconstruction, streaming and
  globally refined PTV tracks, frozen-association smoothing, radiometric
  particle-image formation, residual-image Lagrangian refinement, deterministic
  synthetic qualification, optional learned dense displacement, canonical
  archives, and explicit-loss ecosystem adapters.
- Added fixed-population compatible particle-in-cell dynamics over stable charged
  particle supports: measure-aware endpoint charge, physical cochain E/B gather,
  matrix-free compatible electrostatics, relativistic Boris stepping, periodic
  cubical-Whitney trajectory current with discrete-continuity evidence, and
  transactional coupling to the existing compatible Maxwell runtime.
- Added constant-density fixed-population free-surface FLIP over prepared
  particle splats and MAC grids: cell and staggered-face mass/momentum transfer,
  runtime atmospheric pressure projection, bounded velocity extrapolation,
  explicit PIC/FLIP grid-delta blending, problem compilation, fixed-step
  rollback, and complete transfer/projection/energy evidence.
- Added `phydrax.circuit`: block-valued typed wave ports, dense and matrix-free
  hierarchical scattering, grounded dense/sparse MNA, causal implicit element laws,
  native DAE/DC/continuation/descriptor analysis, rational macromodels, periodic
  analysis, correlated noise, metrology/de-embedding, field/electrothermal coupling,
  SPICE and restricted behavioral interchange, certified learned dissipative laws,
  Touchstone I/O, and thin native optimization/UQ adapters.
- Generalized compatible time-domain Maxwell to explicit full-3D, TEz, and TMz
  cochain roles; added resource-preflighted final-state runs, sparse magnetic
  constraint projection with proved elision, boundary-packed CPML, prepared paired
  electric/magnetic sources and mode ports, harmonic-defect evidence, scalar
  geometry material assembly, and independent case batching.
- Added sparse metric-aware conic density filtering with explicit fixed-region
  semantics, finite-beta tanh projection, differentiable composed transforms, and
  separate forward-only hard thresholding.
- Added explicit cosmological length/mass/time scales, parameter-differentiable flat
  FLRW backgrounds, native first/second Lagrangian growth, immutable expansion/growth
  and linear-power products, state-ready 1LPT/2LPT, and transactional periodic
  scale-factor particle-mesh rollout. The cosmological path reuses the existing
  particle discretization, splat, self-gravity, and typed PM force evaluation;
  synchronized baryon/particle orchestration remains distinct from physical coupling.
- Added `phydrax.applications.astrodynamics`: explicit scale, two-part epoch, and
  frame contexts; Cartesian and modified-equinoctial states; bounded universal
  Kepler propagation with implicit JVP; fixed-capacity multi-revolution Lambert
  branches; pure force composition; adaptive and symplectic propagation; hybrid
  orbital events; provenance-bearing time/frame/ephemeris products; third-body and
  J2--J4 gravity; direct and nearly-Keplerian N-body dynamics; CR3BP; rigid
  spacecraft, finite-burn, reaction-wheel, and orbit-measurement contracts; and
  host-only coordinate, SPICE, and SGP4 adapters. No provider discovery, data
  download, close-encounter regularization, DSST, or adaptive IAS15 is implied.
- Added native astrophysical observation operators for observer projection,
  polynomial limb-darkened circular occultation, photon-counting bandpasses,
  transit count likelihood composition, binned and image responses,
  frequency-domain detector likelihoods, ordered ray transfer, and static complex
  field sequences. Contacts, event/branch selection, provider loading, and capacity
  changes remain explicit non-smooth boundaries.
- Added provenance-bearing CMB angular-power tables with explicit `Cl`/`Dl`
  conversion and fixed response-window Gaussian likelihood composition. Spectrum
  generation and experiment data remain external.
- Consolidated kinetic multiphysics around one thermodynamic closure for energy,
  variational derivative, symmetric stress, and explicit force representation.
  Added auditable kinetic field/stage manifests, exact portable checkpoints,
  production prepared sharding, signed-distance geometry-to-link compilation,
  parabolic and Womersley targets, collision-aware ratio-two AMR transfer with
  half-time interface data, and graduated scientific qualification evidence.
- Added enhanced conforming scalar virtual elements of qualified degree one
  through three on arbitrary-arity polygonal cell blocks, including certified
  H1/L2 projectors, explicit stabilization, functional trace constraints,
  matrix-free and sparse execution, fixed-topology geometry differentiation,
  projected reconstruction, mass-matrix DAEs, and generalized eigenproblems.
- Added static three-dimensional fixed, ball, and hinge rigid-body graphs with
  globally coupled mass-metric SO(3) pose projection, full velocity KKT projection,
  implicit root derivatives, physical position/velocity residual certification,
  multiplier warm starts, and fail-closed candidate/accepted transitions. Contact,
  friction, compliance, motors, dynamic topology, two-dimensional joints, and PBD
  compatibility remain outside this contract.
- Extended constrained mechanics with native planar fixed/ball joints, dimension-aware
  prismatic and distance joints, canonical stable row/coordinate layouts, physical
  compliant/dissipative laws, bounded effort motors and servos, unilateral joint
  limits, hard velocity restitution, exact planar/spatial Coulomb-cone impulses,
  irreversible joint breakage, and fixed-capacity topology transactions. Added
  transactional implicit Newmark volumetric FEM, mixed pressure gauges,
  rigid--deformable attachment KKT operators, objective two-/three-dimensional
  Cosserat rods and triangular membrane/bending shells. Replaced the partial
  particle-local deformable-contact routes and 2-D penalty workflow with
  exact-map collision surfaces, dense/sweep-and-prune candidate epochs,
  area-weighted physical barrier contact, conservative inclusion CCD, T3/T4
  inversion limits, static and transactional Newmark solves, lagged Coulomb
  friction, fixed-route sensitivities, and direct rod/shell collision-surface
  adapters. Explicit rigid--MPM weld/penalty/impulse coupling retains separate
  branch, rank, energy, route, and rollback certificates.
- Extended the contact substrate with an ordered guarantee lattice,
  roundoff-directed certified swept-AABB CCD, cached and fully compiled
  fixed-shape candidate filters, per-vertex separation, nonlinear/independent
  participant kinematics, rigid/articulated/point/MPM adapters, high-order
  proxy error inflation, implicit geometry, cubic and rigid sweep trajectories,
  closed-surface geometric-contact filters, deterministic triangle-overlap
  mortar quadrature, equal-pressure tetrahedral patch extraction, distributed
  route ownership/halo exchange, and remeshing state transfer. Added composable
  material-pair closure with barrier/geometric/compliant/adhesive normal laws,
  static/dynamic, anisotropic, and rate-state friction, irreversible
  wear/cohesive evolution, smooth force assembly, hard Coulomb-cone impact,
  projected, SAP, semismooth, and primal-dual cone solvers, rolling/spinning
  resistance, mortar, one-sided/unbiased Nitsche, mesh tying,
  cross-discretization coupling, hydroelastic patches, periodic/homogenized
  rough contact, thermal/electrical/mass flux, lubrication, contact-graph
  preconditioning, and fixed-branch closure/cone/mortar derivatives.
- Added epochal particle-capacity growth with stable structured interaction
  identities, transactional state migration, fixed-pool insertion and fragmentation
  retries, segmented replay, and transition pullbacks. Added multidimensional
  body-frame particle interiors, conservative unstructured transport, local
  coarse/fine AMR, boundary-face exchange, and native sparse implicit conversion.
  Added feature-certified superquadric triangle-wall contact with canonical shared
  feature ownership, wall histories, reactions, wear observables, and explicit
  feature curvature. Added matrix-free monolithic fluid-particle Newton coupling
  with momentum, heat, species, reaction, contact/radiative sources, route
  certificates, block preconditioning, atomic rollback, and implicit sensitivity.
- Added native atomistic dynamics with complete unit identities,
  position-independent prepared systems, stable-ID molecular topology and pair
  exceptions, composable classical/learned scalar-energy programs, dense and
  triclinic cell/Verlet execution, momentum-form NVE and BAOAB NVT,
  SHAKE/RATTLE constraints, stress, direct Ewald and B-spline PME, isotropic
  NPT moves, bounded replayable trajectories, exact checkpoints, hybrid and
  RESPA composition, Born–Oppenheimer provider boundaries, ring polymers with
  PILE, and variance-constrained semi-grand transitions. Dense graph resources
  are now explicit execution-plan identity rather than learned architecture identity.
- Extended the atomistic runtime with interaction-site coordinate maps and virtual-site
  force pullback; native force-field bundles, terms, policies, SETTLE, and OpenMM/OpenFF/
  ParmEd adapters; typed frames, H5MD/XYZ reporting, rerun, MDAnalysis, i-PI, and PACKMOL
  boundaries; collective variables, static/adaptive biases, replica exchange, FEP/TI/BAR/
  MBAR; committee uncertainty and deterministic acquisition; advanced thermostats,
  anisotropic pressure control, rigid and Brownian dynamics; polarization, multipoles,
  implicit solvent, advanced quantum-nuclear estimators; walls, manifold constraints,
  active/DPD and EAM/SW/Tersoff models; and distributed atomistic execution.
- Added fixed-capacity explicit Material Point Method dynamics for plane-strain and
  three-dimensional Neo-Hookean solids: nodal quadratic B-splines, matched APIC
  transfer, first-Piola reference-volume forces, transactional USL updates,
  support-halo and prescribed-velocity boundaries, acoustic/advective/force step
  evidence, full/step/block replay, final/checkpoint/trajectory retention, and
  piecewise-versus-frozen gradient reports. Corrected logarithmic Neo-Hookean
  parameter naming so its volumetric coefficient is Lamé lambda, with an explicit
  physical shear/bulk constructor.
- Added bounded and periodic unit-density MAC incompressible dynamics with static
  no-slip wall closure, face-dual velocity coordinates, symmetry-preserving momentum
  transport, conservative explicit viscosity, transform-or-iterative stage
  projection, fixed-step SSPRK composition, short-horizon differentiation, step
  restrictions, and complete constraint and kinetic-energy diagnostics. Hardened
  singular transform solves so masked pressure nullspaces retain finite reverse-mode
  derivatives.
- Extended the MAC flow substrate with dynamic no-slip/free-slip/inflow/pressure/open
  boundary closures, named conservative scalars and Boussinesq exchange, iterative,
  transform, hybrid-line and IMEX/SBDF2 viscous solves, conservative variable-density
  face momentum, dual-measure resolved IB–DEM coupling, transactional adaptivity and
  replay, short-horizon and least-squares-shadowing sensitivities, explicit sharded
  pressure CG, compatible mapped/ALE geometry, and conservative nondifferentiable
  remesh epochs. Every path exposes its mass, momentum, energy, residual, topology,
  differentiation, resource, and fail-closed acceptance evidence.
- Added exact fixed-temporal finite-volume replay with full, step, or block
  rematerialization; transactional balance-law source composition and persistence;
  periodic Newtonian and particle-mesh gravity; replayable Hermitian spectral
  Ornstein--Uhlenbeck forcing; implicitly differentiated tabulated cooling;
  conservative trainable face closures; and periodic Cartesian constrained MHD with
  integrated cochain face fluxes, edge circulations, coupled stage positivity, and
  HLLD-to-HLL fallback evidence.
- Added bounded adaptive balance-law realization with process-aware step limits,
  transactional retry rollback, fixed-capacity decision journals, and exact scheduled
  replay of accepted temporal meshes. Added global OU realizations whose innovations
  obey the OU semigroup under interval subdivision, including antithetic coupling.
- Unified ordinary finite-volume and constrained-MHD source composition behind one
  prepared balance-law transport contract. Gravity, cooling, and OU forcing now compose
  with face-flux MHD under the same adaptive realization, scheduled replay, rollback,
  component-ownership checks, and portable checkpoint semantics.
- Added dimension-generic constrained-MHD layouts, primitive PLM/WENO/TENO/MP5
  reconstruction, HLL-UCT, accepted face/edge integral ledgers, physical boundary
  policies, dual-energy and CTU support, non-ideal and AMR cochain operators, bounded
  gravity, exact cooling coordinates, modal forcing, thermochemistry, radiation
  moments, cosmological workflows, field inference, and structure-preserving closures.
- Added fixed-rank randomized Nyström preconditioning with auditable sketch and
  refresh evidence; Diffrax-backed neural Galerkin evolution over fixed physical
  field metrics with rectangular or Gram tangent solves and saved-node audits;
  backward Diffrax characteristic tracing with macro-step neural projection; and
  mass-preserving fixed-support residual-attention collocation with explicit ESS,
  KFAC, and controlled-policy contracts.
- Added native athermal lattice-Boltzmann flow on uniform isotropic cell grids:
  certified D2Q9/D3Q19 velocity sets, BGK/TRT collision with collision-coupled
  Guo forcing, periodic and frozen halfway-wall link routing, fixed tangential
  moving walls, explicit physical/lattice scaling and precision evidence,
  fail-closed fixed-step integration, differentiable runtime controls, and a
  memory-bounded generic fixed-step rollout with final/checkpoint/trajectory
  retention.
- Expanded kinetic methods with D3Q27, prepared moment bases and advanced collision
  families, staged open/curved/moving-wall ownership, explicit local implicit forcing,
  geometry epochs and conservative transfers, multiblock and ratio-2 refinement
  contracts, color-gradient/free-energy/thermal/species/reactive distributions,
  certified D2V17 and off-lattice D2V37 smooth-compressible methods, fixed FV/kinetic
  interfaces, sharded and AA/fused execution, block reverse replay, and a forward-only
  stable-tuple IREE export contract. Advanced paths report capability, conservation,
  realizability, equivalence, and qualification evidence without extending the
  qualified low-Mach baseline by implication.
- Added reciprocal-lattice harmonic discretization with true one-dimensional and
  oblique two-dimensional periodicity, selected FFT analysis/synthesis,
  pairwise-difference material convolution, translation covariance, resource
  preflight, and Gamma-containing Brillouin-zone rules.
- Added `phydrax.solver.maxwell.fourier_modal`: full-tensor periodic finite layers,
  homogeneous ports, differentiable boundary-field cascade propagation, direct,
  inverse, and local-frame Fourier factorization, a nondifferentiable modal reference
  backend, stable scattering composition, named electric/magnetic current planes,
  multi-RHS and Brillouin source semantics, interior field reconstruction,
  diffraction-order far fields, explicit refresh, convergence, resource, diagnostic,
  status, and provenance contracts.
- Extended native low-rank adaptation with rank-stabilized scaling, exact
  adapter-artifact reconstruction, and composition with frozen random-weight
  factorization coordinates.
- Added field-certificate-aware geometry-to-material rasterization for
  Fourier-modal Maxwell, with sharp and differentiable compact-Heaviside paths,
  fixed subpixel sampling, fill-fraction evidence, and material identities.
- Added certified finite-box Method of Moving Asymptotes, constrained
  reduced-adjoint state/design optimization, sparse physical-radius density
  filtering, SIMP compliance topology optimization, and independent
  reference-discretization reanalysis.
- Added native force-density structural design for tension, compression, and
  mixed-sign pin-jointed systems with sparse coordinate or orthonormal affine
  restraints, reciprocal GraphIR conversion, stable external IDs, prepared
  linear/nonlinear refresh, weighted-Laplacian Newton preconditioning, fixed,
  line, self-weight, traction, follower-pressure, and pneumatic load laws with a
  component ledger, mathematical solution derivatives, reduced and structured
  force/support/load design, pure geometry/force observables, same-topology
  batches, per-graph evidence, mechanism/self-stress spectra, supplied-rigidity
  tangent stability, and continuation bridges.
- Added member-network constitutive verification over force-density topology:
  stress-free reference states, exact tension-only cable active sets,
  corotational frame and discrete-rod bending, surface hinges, local and global
  buckling, nonlinear continuation bridges, prestress fabrication/actuation
  evidence, staged construction replay, continuous and catalog sizing, and
  explicit certified/failed/incomplete structural verdicts.
- Added advanced structural evidence: generalized coordinate channels, explicit
  section-orientation fields, semirigid connections and nonlinear supports,
  extensible catenaries, cable/saddle contact, warping beam and bracing energy,
  fiber-section plasticity transactions, imperfections, collapse and dynamics,
  thin-walled GBT/finite-strip/shell-submodel evidence, exact precedence
  branch-and-bound, standards clauses, reliability, calibration, evidence
  acquisition, and immutable structural-twin snapshots.
- Added pickle-free StableHLO/IREE inference export with matched optional
  compiler/runtime versions, in-process compilation and loading, exact
  shape/dtype ABI checks, checksummed manifests, and native parity evidence.
- Added full-rank Euclidean VP/VE score diffusion with structured diagonal Gaussian
  laws, exact perturbation marginals, weighted denoising score matching, replayable
  reverse-time SDE sampling, probability-flow composition, per-realization Diffrax
  initial states, and memory-linear diagonal Wiener coefficients. Replaced the
  flow-specific `FlowMatchingPolicy` with shared `UniformTimeSamplingPolicy`.
- Extended generative transport with stable array/PyTree/complex event coordinates,
  block-operator Wiener noise, full and Hausdorff Gaussian factor laws,
  matrix/state-dependent Itô reversal, exactness-labeled guidance, discrete Gaussian
  and categorical diffusion, coefficient-space field/path diffusion, intrinsic
  manifold and complex diffusion, latent/graph/atomistic compositions, persistent
  energy training, normalized autoregressive laws, and sample-only adversarial
  objectives. Every family retains explicit measure, geometry, approximation, and
  density capabilities rather than sharing a universal model facade.
- Generalized matrix-free quantum local actions through
  `AbstractLocalQuantumOperator` and evidence-rich `LocalOperatorEstimate`, with
  a clean migration of discrete VMC/TDVP while preserving the connected-action
  algorithm. Added finite nonperiodic Born--Oppenheimer
  `ElectronicCoulombHamiltonian`, validated Bohr/Hartree reference conversion,
  exact and chunked-exact coordinate kinetic traces, singularity statuses without
  distance clipping, replayable electronic walkers, an exactly corrected
  state-dependent proposal, and a full-generalized-determinant
  `phydrax.nn.quantum.FermiNet` with same-spin antisymmetry, sparsity-aware
  scaled log envelopes, higher-order-correct zero/subnormal signed products,
  polynomial singular-term determinant derivatives, coefficient-aware
  nonzero-product mixture shifts with coefficient- and singularity-reactivation
  fallbacks, a positive physical decay floor, and determinant mixtures
  differentiable at zero coefficients, under an explicit four-electron ceiling.
  Electronic VMC
  folds local statuses into validity and reuses persistent chains, matrix-free
  score/Gram stochastic reconfiguration, training lifecycle, linear solves,
  diagnostics, statuses, and checkpoints. Added H/He/H₂ tests,
  documentation, and a fixed multi-seed benchmark campaign with predeclared
  statistical/chemical gates and provenance; periodic, relativistic, and
  stochastic-trace electrons remain unsupported.
- Added exact scalar temporal Matérn-3/2 and Matérn-5/2 Gaussian processes
  through content-addressed continuous state-space compilation, origin-shifted
  stable irregular train/query schedules, exact missing/query masks, bounded
  stationary long-gap discretization, sequential square-root filtering and
  reverse-scan RTS smoothing,
  dense-parity parameter gradients, active-observation marginal likelihoods,
  linear-storage predictive marginals, explicit compute precision,
  prepared/evaluated identity and failure provenance, portable result export,
  and complete retained-storage scaling benchmarks.
- Added integration-native fixed-design Bayesian quadrature for normalized scalar
  Gaussian targets with analytic squared-exponential kernel means, optional
  kernel scaling, content-bound Gaussian targets, separate observation noise and
  solve regularization, true evaluation-stage dtype placement, scale-normalized
  prepared `phydrax.linalg` conditioning, reusable PyTree/field reductions,
  overflow-stable analytic means, posterior-SD diagnostics, dtype-aware variance
  validity, explicit target/contraction/solve/resource failure boundaries, and
  an analytic Gaussian benchmark against IID and
  randomized QMC. The posterior SD is explicitly model uncertainty, not a
  deterministic or frequentist error bound.
- Added `phydrax.atomistic` and `phydrax.nn.atomistic.PaiNNPotential` for finite
  nonperiodic molecular research: scale-identified atomic structures and padded
  batches reuse material-particle identities and `GraphIR`; resource-guarded
  case-isolated dense neighborhoods fail closed without truncation; invariant
  energies yield conservative forces with typed status, diagnostics, precision,
  and provenance; energy-only, force-only, and joint training retain fitted
  training-only normalization, selection, restart, and complete histories; and
  local-NPZ rMD17 parsing/splitting plus a fingerprinted multi-seed benchmark
  tool require explicit data provenance. Periodic execution, stress, long-range
  electrostatics, direct-force heads, ASE integration, and molecular-dynamics
  stability claims remain outside this capability.
- Added labeled nonintrusive polynomial chaos for independent scalar Uniform and
  Normal inputs: preflight-guarded graded total-degree multiindices and
  sample-by-feature projection storage, stable normalized Legendre/Hermite tensor
  bases, content-addressed measure-honoring product-integration projection, diagnosed
  exact/least-squares regression with complete solver-policy identity, immutable
  array/Field/PyTree expansions, coefficient moments and first/total Sobol effects,
  portable fit evidence, and a matched-model-call benchmark campaign.
- Added resource-planned `O3TensorProductPlan`/`O3TensorProduct` layers and a
  drop-in `phydrax.nn.atomistic.NequIPPotential`. Independently derived
  Cartesian Clebsch–Gordan maps cover legal scalar/pseudoscalar,
  vector/pseudovector, and symmetric-traceless tensor/pseudotensor paths through
  degree two with per-instruction radial weights, masked finite-molecule
  aggregation, species-conditioned self connections, parity-safe gates, and the
  existing conservative prediction/training contracts. The rMD17 campaign now
  records matched PaiNN-versus-NequIP seeds, errors, equivariance defects,
  timing, memory, parameters, neighborhood work, gates, summaries, and
  provenance. High-degree irreps, MACE/symmetric contraction, periodic systems,
  stress, long range, and molecular-dynamics claims remain out of scope.
- Added experimental two- and three-dimensional soft-sphere DEM with rigid
  translational/angular state, collision-free stable pair keys, persistent
  Cundall--Strack contact history, linear spring--dashpot and Hertz--Mindlin
  contact families, exact-signed-distance barriers, dense/cell-list execution,
  structured fail-closed fixed stepping, contact qualification, an executable
  settling example, and dense/cell performance evidence.
- Added source-resolved accepted-step DEM energy/work ledgers, explicit rejection
  reasons, qualification artifacts, certified Verlet caching, fused/reference
  pair reductions, radius-class filtering, replay/checkpointed VJPs, sharp and
  smooth sensitivity contracts, inverse/UQ qualification, and transverse
  hybrid-event saltation.
- Added compositional normal/cohesion/tangential/rotational DEM contact history,
  elastic rolling–torsional resistance, finite-range DMT cohesion, conservative
  capillary bridge lifecycle, near-contact lubrication, bilinear elasto-plastic
  normal response, elastic half-space multicontact correction, and conservative
  contact heat exchange.
- Added prescribed force/torque servo barriers, certified analytic contact
  curvature, curved Hertz walls, facet traction/work/heat observables, Finnie
  wear accumulation and geometry commits, SO(2)/SO(3) rigid bodies, immutable
  sphere-clump templates, triangle walls, elastic/damageable bond graphs,
  fixed-pool topology events, convex SAT contact, certified sphere-to-implicit
  contact, and support-map superquadric contact and dynamics.
- Added conservative slab/cylindrical/spherical internal shell meshes, typed
  species/phase/element thermochemistry, polynomial heat-capacity inversion,
  heat/species transport, stoichiometric Arrhenius networks, evaporation,
  shrinking-core conversion, reference Rosenbrock and structured tridiagonal
  solvers, morphology, fragmentation, radiation, and process operations.
- Added conservative particle-grid transfer, unresolved Stokes CFD–DEM,
  work-adjoint resolved immersed-boundary coupling, reactive continuum heat and
  species exchange, atomic Strang/iterated reactive CFD–DEM windows, generic
  hybrid-event sensitivity, replay/checkpointed VJPs, UQ, compositional support
  claims, executable examples, qualification campaigns, and performance evidence.
- Generalized fixed-step problems and solutions to mixed-dtype array PyTrees
  while preserving the existing array-valued SSPRK contract.
- Added all-coordinate tensor spectral PDE residual compilation with explicit
  full-closure versus retained-projection semantics, polynomial closure
  dealiasing, exactness and resource evidence, physical quadrature norms,
  external hard-condition contracts, and targetless operator fitting through
  `SpectralPDEResidualLoss`.
- Added native high-order quadrilateral/hexahedral finite elements with explicit
  nodal representations, GLL reference actions, dense and sum-factorized
  workset kernels, mapped cell/facet metrics, high-order CG/DG routing,
  mass-policy-aware rates, tensor SBP and periodic mapped DGSEM conservation,
  p-multigrid, Schwarz/FDM and auxiliary preconditioning, two-sided mortars,
  fixed-capacity hp transactions, and backend-neutral distributed ownership.
- Added operational nonconforming tensor-hp epochs with stable refinement forests,
  isotropic quad/hex h-refinement and coarsening, 2:1 closure, anisotropic p
  buckets, curved parent-map inheritance, H1 master-trace constraints, asymmetric
  DG mortar worksets, role-correct h/p transfers, atomic solver transactions,
  adaptive indicators and budgets, hp condensation/multigrid, inherited
  partition ownership, and certified entropy-compatible DGSEM mortars.
- Completed the single-host spectral-hp stack with native epoch compilation,
  anisotropic h and geometry-order adaptation, robust viscous/shock/ALE policies,
  tensor de Rham complexes, simplex/prism/pyramid references, nonlinear hp
  solvers, CAD/unfitted geometry, frozen-schedule adjoints, semantic caches,
  high-order output/import adapters, and complete public examples and guidance.
- Added implicit tensor-modal neural fields with Hermitian real-field projection,
  explicit modal input scaling and resource bounds, optional positive exponential
  decay and prepared-basis modulation, masked modal observations, and direct
  residual training against compiled coefficient-resident spectral dynamics.
- Added native low-rank adaptation for exact real `Linear` weight paths,
  factor-only `ParameterSubspace` training through `fit_operator` and Optax
  `FunctionalSolver`, safe scan fallback, explicit KFAC rejection, pure dense
  deployment merging, and checksum-validated adapter artifacts bound to the
  complete base model content and structure.
- Added deterministic fixed-step learned discrete systems with lazy
  mask/reset/control-aware trajectory windows, supervised, reference-branch,
  and residual rollout objectives, evidence-weighted gradient accumulation,
  exact update-boundary resume, and full/prefix/chunk causal equivalence.
- Added task-bound recurrent neural-operator training with one pipeline-safe
  physical state route, named future targets, supervised and residual rollout
  losses, route-aware deployed continuation, and instance-authoritative
  pointwise/finite/global/unknown dependency-support evidence.
- Added advanced computational topology: exact cellular and filtered maps,
  induced maps and cone audits, extended and temporal field topology, diagram
  features and certified matching, rational and integral class algebra,
  harmonic-period constraints, exact Morse cancellation, structured cubical
  analysis, local homology, certified implicit covers, and Conley homology
  index-pair workflows.
- Added `phydrax.pgm`: immutable finite-discrete factor graphs over native
  bipartite `GraphIR` topology; dense, sparse-enumerated, structured, and open
  capability-declared kernels; explicit precision/resource evidence; directed linear
  forest propagation; synchronous, Gauss--Seidel, accelerated, and qualified implicit
  loopy BP; same-topology and heterogeneous graph batches; bounded variable
  elimination, junction trees, normalized laws, smooth dual MAP bounds, and
  perturb-and-MAP estimates; systematic/random/block/tempered/qualified-cluster
  sampling with online reducers; persistent CD/SML, pseudolikelihood, Bethe, and exact
  EM objectives; and pickle-free graph/BP/Gibbs checkpoints. Added general PyTree
  conditional update programs under `phydrax.sampling.conditional` and factor-graph
  reverse denoising, adaptive mixing control, and hybrid embeddings under
  `phydrax.transport.discrete`.
- Added `phydrax.topology`: compact active subcomplexes and relative pairs,
  exact prime-field homology with cycle/cocycle representatives, exact rational
  Betti dimensions, explicit cell-vertex supports, lower/upper-star filtrations,
  ordinary and induced-relative persistent homology, natural and fixed-capacity
  diagrams, frozen-order endpoint derivatives, fail-closed resource evidence,
  and exact-nullity validation of metric cochain harmonic kernels.
- Added explicit bounded, periodic, half-line, and real-line spectral domains;
  endpoint-correct tensor measures; canonical modal transfers; rational
  Chebyshev line and half-line bases; linear trace constraints; exact periodic
  Hilbert transforms; physical modal-tail diagnostics; homogeneous
  cross-resolution eigen and eigenspace evidence; pairing-aware resolvent scans;
  and original-residual-certified polynomial eigenproblems.
- Added a native linear-combinatorial substrate with separate logical decisions
  and objective features, content-addressed plans, deterministic ties, portable
  statuses, and independent certificates. Added exact streamed finite,
  fixed-cardinality, primal-dual Hungarian assignment, and signed-cost DAG path
  oracles, plus explicit one-extra-solve blackbox surrogate pullbacks.
- Added a method-neutral structured nonlinear optimization spine with
  topology/numeric prepare-refresh lifecycles, exact sparse Jacobian and
  Lagrangian-Hessian reuse, portable primal/dual warm starts, independently
  certified native and Ipopt results, a unified dense/matrix-free/sparse
  `PrimalDualInteriorPoint`, truthful provider-backed KKT preparation, fixed-width
  root and structured-solve pools, generic PyTree/state-design/multiple-shooting
  compilers, fixed-active sensitivities and continuation, and optional
  Spineax/cuDSS sparse LDLT with numerical refactorization, reported inertia,
  and explicit resource release.
- Added an end-to-end free-boundary SciML substrate: differentiable compact
  Heaviside/delta and coarea calculus; level-set phase, normal, curvature,
  velocity, and Eikonal operators; discontinuity-aware coordinate lifts;
  implicit phase/interface functionals; Stefan, jump, kinematic,
  Gibbs--Thomson, Young--Laplace, and traction conditions; causal time slabs
  and narrow-band adaptive collocation.
- Added explicit-front, implicit-level-set, reference-map, and relaxed
  probabilistic Stefan workflows with common collocation, optimization, and
  representation comparison. Added free-boundary operator contracts,
  Jacobian/pullback/GCL evidence, VOF/PLIC and SPH adapters, and
  residual-controlled hybrid rollouts.
- Added interface predictive uncertainty, residual/diversity acquisition,
  bounded test-time context adaptation, phase geometry and masked interface
  distance evidence, plus exact Stefan, Mullins--Sekerka, topology-event,
  Hysing bubble, Turek--Hron FSI, obstacle, fracture, and
  trajectory-disjoint OOD benchmark contracts.
- Added certified variational eigenspaces across continuous, learned-operator,
  factorized high-dimensional, and discrete quantum workflows: basis-invariant
  block Rayleigh objectives, native reduced Ritz extraction and full-space
  residuals, learned trial-space warm starts, product-factor bilinear assembly
  without global tensor materialization, and mixture-sampled multi-state VMC
  with overlap/Hamiltonian evidence, span conditioning, Ritz modes, stochastic
  reconfiguration, and explicit failure statuses.
  Added a self-adjoint strong-form `InvariantSubspaceResidual` for neural trial
  fields, with projected reduced operators, basis-invariant residual Grams,
  generalized positive metrics, complex/vector pairings, continuous residual
  modes, absolute/relative residual evidence, and explicit rejection of
  collapsed, indefinite, or non-Hermitian trial systems.
- Added JAX-native direct collocation for explicit controlled systems and
  input-aware state-shaped DAEs, with fixed/nonuniform or optimized-duration
  meshes, backward-Euler and midpoint transcription, interval controls, shared
  optimized parameter spaces, bound-form path and trajectory constraints,
  physical scaling, exact sparse Jacobians and optional Lagrangian Hessians,
  explicitly selected native-dense or low-level sparse-Ipopt execution,
  independent KKT recertification, typed decisions/layouts/results, and
  non-certifying off-grid defect audits.
- Hardened direct collocation with canonical typed sparse-Ipopt evidence,
  callback/conversion counts, exact status mapping, topology-valid warm starts,
  optional `cyipopt` packaging, exact/limited-memory qualification artifacts,
  per-interval off-grid evidence, explicit nested h-refinement and primal
  transfer, controlled-DAE input policies and causal replay, and a fingerprinted
  eight-family graduation/regression campaign.
- Added a first-class material-particle discretization with stable physical IDs,
  static active selections, physical mass measures, explicit precision/execution
  policies, periodic pair geometry, budgeted canonical dense neighborhoods,
  fail-closed fixed-capacity cell-list neighborhoods, exact solver-relation
  `GraphIR` views, and equal/opposite pair accumulation. Added normalized
  Wendland C2 and cubic-spline SPH kernels, a Tait barotropic energy closure,
  conservative fixed-h summation-density SPH, complete conservation and step
  diagnostics, and native separable-Hamiltonian compilation through
  `StormerVerlet`.
- Added first-order weakly compressible SPH with explicit summation- and
  continuity-density state layouts, pair-once continuity and conservative
  pressure operators, symmetric Morris physical viscosity, external
  acceleration power accounting, SSPRK33/SSPRK54 lowering, complete
  energy/dissipation diagnostics, periodic shear qualification, and dense versus
  cell-list scaling evidence.
- Added particle assemblies and bipartite relations, fixed-step programs and
  accepted-step transforms, geometry-derived wall particles, free-surface
  detection and atmospheric pressure policies, first-order kernel correction,
  delta-SPH diffusion, Monaghan artificial viscosity, Shepard density
  renormalization, transport velocity, adaptive smoothing length and grad-h,
  reciprocal multiphase WCSPH, and fail-closed IISPH/DFSPH projection steps with
  explicit residual and work evidence.
- Added explicit experimental/qualified/production/certified particle-method
  maturity, evidence-backed claims, dimensionless original density/divergence
  residuals, pressure and boundary constraint diagnostics, and a production gate
  that separates finite execution from numerical qualification.
- Added native multi-population cell execution, specialized batched 1D--3D
  local solves, safeguarded adaptive-h roots, production boundary and interface
  geometry evidence, stateful stabilization controls, assembled projection
  oracles and complementarity diagnostics, reference halo/migration semantics,
  benchmark registries, qualification artifacts, support matrices, and replay
  packets for commercial particle-method hardening.
- Added experimental measure-aware particle-grid splatting with multilinear
  and degree-one through degree-three tensor B-spline assignments over nodal,
  cell, face, and edge layouts; extensive content and density outputs; weighted
  intensive reconstruction; adjoint grid gather; route gradients and moments;
  periodic and explicit reject/drop boundaries; piecewise or frozen geometry
  differentiation; static resource budgets; precision evidence; and
  fast/deterministic/compensated accumulation with independent balance,
  partition, reproduction, and gradient diagnostics.
- Made the finite-element local-action/workset program authoritative for scalar
  and product-space residuals; replaced split mixed subproblems with one compiled
  problem; added executable SIPG/Nitsche/nullspace handling, conservative upwind
  facets, Darcy, Maxwell, generated lowest-order primal HDG, and Taylor-Hood
  forms; connected high-order cell-local simplex/tensor and hexahedron Q1
  execution; and bound smoothed-elasticity actions to the same form program.
  Added accepted field/material/topology transactions, deterministic local T3
  marking/refinement/coarsening and transfer data, local DWR indicators, and
  executable phase-field, CPFEM, persistent-pair contact, fracture, and fixed-
  crack XFEM application workflows. Distributed execution remains out of scope.
- Added accepted linear-solve histories, exact FEM diagonal data, pairing-aware
  p-transfer roles and p-level planning, collocated tensor-product actions,
  staged DG traces, explicit quadrature evidence, one-ring patch and low-order
  auxiliary preconditioners, an incompressible pressure-correction workflow, and
  conservative multirate DG traces. The execution and preconditioning design is
  informed by libParanumal and its published high-order solver algorithms while
  remaining Phydrax-native.
- Added first-class exact-sampling round-sphere spectral discretizations with
  explicit S2FFT mode layouts, physical area measures, matrix-free
  Laplace--Beltrami actions, complete-degree real eigenbases and spatial noise,
  radius-aware addition-theorem kernels, resource/precision provenance, and one
  shared prepared-space contract for SFNO.
- Added native computation-aware scalar Gaussian processes with fixed, normalized
  block-sparse, and pseudo-input action policies; bounded sparse kernel-action
  contraction; reusable projected factors and low-storage conditioners; diagonal
  prediction; a full-data ELBO; numerical/resource diagnostics; and exact,
  conservative-covariance, differentiation, and scaling qualification gates.
- Added JAX-native static nested slice sampling over `PosteriorProblem` with
  weighted posterior quadrature, stochastic evidence-shrinkage uncertainty,
  insertion-rank and constrained-kernel diagnostics, semantic replay keys,
  portable checkpoints/results, and predictive integration.
- Added exact mathematical complex parameter interchange for dense and low-rank
  holomorphic layers, HMLPs, polynomial and constrained frame coefficients,
  meromorphic coefficients, and trainable pole locations while retaining real
  Cartesian trainable leaves, destination dtype/sharding, and affine membership
  evidence.
- Generalized representation-preserving holomorphic constraints around reusable
  real-coordinate frames, target-independent functional operators, batched
  minimum-norm lifts, coupled outputs, and target-specific affine maps. Added
  exact nonlinear cardinal projection plus named Goursat and plane-elasticity
  boundary functionals with explicit gauge and nullspace evidence.
- Added query-holomorphic DeepONet trunks with fixed or source-dependent hard
  targets, analytic conditional jets, and real harmonic operator adapters.
- Added exact finite Fourier circle traces, explicit contour/period functionals,
  fixed-pole meromorphic frames with domain-clearance evidence, and reduced
  variable-projection fitting for trainable pole locations.
- Added several-complex-variable multi-indices, analytic multijets for
  polynomial frames, holomorphic MLPs, and product potentials, pluriharmonic
  real-field wrappers, and metric-invariant holomorphic Kähler gauges.
- Replaced the scalar triangular P1 vertical slice with a shared computational
  cell mesh and generic fitted finite-element substrate: triangle P1/P2,
  quadrilateral Q1, tetrahedron P1, global DOF maps, fixed-topology geometry
  differentiation, dual-space weak residuals, affine Dirichlet constraints,
  compensated functionals, sparse affine lowering, and native linear,
  nonlinear, and DAE adapters.
- Completed the fitted finite-element runtime contracts with dynamic geometry
  and coefficient refresh, component and mixed `BlockSpace` fields, selected
  cell/exterior/interior domains with native rules, user residual/energy/
  bilinear/facet kernels, execution and accumulation policies, sparse lifecycle,
  lagged and adjoint operator factories, nullspace-aware linear solves, dynamic
  DAE/second-order/eigen adapters, curved coordinate elements, P0/RT0/Nedelec0,
  local/HDG condensation, material transactions and checkpoints, hierarchy/error
  evidence, embedded/enriched bases, partitioned DOFs, halo semantics, and FE IO.
- Added shared twofold compensated conservation accounting across structured,
  triangle, unstructured, spectral, and SBP conservation diagnostics, plus
  finite-volume ledgers, remap, overset/sliding, multiblock, small-cell, and
  diffusion certificates. Spectral diagnostics now honor their declared reduction
  dtype before accumulation.
- Reworked generic continuation around exact terminal coordinates, complete
  `phydrax.nonlinear` correctors, prepared Newton/trust-region reuse, explicit
  state/residual geometry, canonical real-coordinate maps for complex, algebra, and
  constrained spectral states, tangent predictors, full bordered tangents, curvature
  rejection, full-augmented event localization, execution-coordinate stability, and
  geometry-aware bifurcation evidence and normal forms.
- Added independently selectable tangent and adjoint linear policies for exact
  implicit root derivatives, plus prepared lagged-linear nonlinear updates that
  refresh structure-preserving operators, retain complete failure evidence, and
  certify every accepted root against the original physical residual.
- Added coefficient-resident global Fourier, sine, cosine, Chebyshev, Legendre,
  constrained, and mixed tensor spectral spaces; explicit padding/filter dealiasing;
  modal PDE and periodic conservation lowering; entropy diagnostics;
  conjugacy-preserving modal spatial noise; internal-linalg Galerkin, boundary-lift,
  and generalized tau formulations; and diagonal ETDRK2/4 integration with shared
  stable phi-three matrix actions.
- Added dealiased periodic incompressible Fourier dynamics, Hermitian real analysis
  coordinates, tensor spectral symmetry actions, primitive Fourier--Chebyshev--Fourier
  channel Stokes solves with pressure-gradient or bulk-flux control, fixed-step
  channel SBDF2 integration, shared-runtime periodic/Floquet analysis, relative
  invariant residuals, bounded evolution observation, portable spectral state
  artifacts, recurrence seeding, and finite-horizon edge tracking.
- Hardened incompressible spectral workflows around one shared flow problem,
  semidiscrete energy-balance diagnostics, constraint-valid channel initialization,
  fail-closed SBDF2 histories, and reproducible qualification artifacts. Added
  structured periodic compact first/second derivatives and staggered interpolation
  without dense line solves; periodic diagonal-norm SBP flux differencing with a
  reusable symmetric entropy-conservative Euler volume flux; and a geometry/solver
  split for structured MAC pressure projection with exact transform and refreshed
  variable-coefficient linalg routes.
- Added explicit real/imaginary Diffrax state packing for complex ODE, split, CDE,
  and stochastic paths. Public states remain complex; temporal evidence records the
  doubled real backend shape, dtype, tolerance geometry, and policy, while native and
  reject strategies remain explicit.
- Added exact finite real algebra specifications for real, complex, quaternion,
  octonion, Cayley--Dickson, and multicomplex families; three-valued law evidence,
  resource-bounded sparse/dense products, shared real-coordinate maps, algebra-valued
  spaces and operators, Diffrax algebra state policies, and unit complex/quaternion
  state geometries.
- Added exact and numerical commutator, Jordan-product, and associator operations;
  explicit left/right regular-action operators; resource-bounded algebra derivation
  spaces; and an octonion-derived G2 bridge with local metric, torsion, Ricci, and
  infinitesimal invariance diagnostics.
- Added canonical-complex holomorphic construction dependencies, spectrally
  initialized low-rank complex-affine layers, per-layer factorized
  `HolomorphicMLP` plans, certified independent branch bundles, same-coordinate
  holomorphic product potentials with exact Taylor-convolution jets, multiplicative
  gauge diagnostics, and a deterministic separability benchmark.
- Expanded compatible electromagnetics around conservative electric-displacement and
  magnetic-flux cochains: canonical structured/unstructured calculus, diagonal and
  metric-Hermitian constitutive maps, conductivity, Lorentz/Drude ADEs, Kerr/Pockels,
  gyrotropy, active/saturable gain, PEC/PMC/impedance/interface policies, periodic and
  Bloch calculus, electromagnetic CPML, probes/DFT/energy/Poynting observers, modal and
  near-to-far outputs, time/frequency/reversible adjoints, tetrahedral Whitney Hodge
  assembly, distribution metadata, and complete energy/constraint/CFL evidence.
- Added certified point-cloud differential functionals and dissipative Poisson
  execution, sixth/eighth-order smooth-exact TENO, explicit stabilization filters,
  cochain multirate scheduling, a backend-neutral lowered operator program with JAX
  and NumPy parity, neutral data interchange schemas, and runtime-integration
  guardrails for external research packages.
- Added public callable adaptive interval and triangle engines that reuse
  `AdaptiveQuadraturePlan`, `AdaptiveTrianglePlan`, `IntegrationPrecisionPolicy`,
  `IntegrationEstimate`, bounded partitions, statuses, and error-kind diagnostics.
  Specialized evaluators can now keep singularity classification and correction
  orchestration separate without duplicating the adaptive refinement subsystem.
- Expanded boundary layers with an explicit representation/discretization/evaluator
  split, global-error-aware adaptive near/self panel evaluation, declared corner
  topology and Kress/dyadic partitions, outgoing 2D Helmholtz kernels and explicit
  Brakhage--Werner CFIE assembly reports, target-associated 2D local expansions,
  triangular 3D surface panels, and a corrected near/far direct backend contract.
- Added target-centered Duffy self integration for 3D surface layers, coefficient-
  quadrature 3D QBX with continuous signed-distance clearance, outgoing 3D
  Helmholtz fields, and explicit Duffy-based 3D CFIE assembly reports. The
  reference near/far backend remains explicitly direct; no FMM claim is attached.
- Split the analytic sphere boundary atlas into two trimmed reference triangles,
  preserving full-sphere measure under triangular 3D panel quadrature and sampling.
- Added a fixed-topology Laplace multipole treecode reference with truncation
  estimates and direct/multipole work accounting; the production FMM path and
  global QBX coupling are recorded separately below.
- Added genuine 2D Laplace M2M/M2L/L2L translations and global QBX/FMM coupling
  with prepared target associations, continuous expansion clearance, separate FMM
  truncation, coefficient-quadrature, and local expansion error evidence.
- Added a metric-dependent Clifford algebra substrate with canonical blade layouts,
  sparse/dense prepared geometric, exterior, and contraction products, involutions,
  resource evidence, differential-form bridges, finite and standalone metric
  isometries, outermorphism actions, and exhaustive algebra-automorphism audits.
- Added flat constant-metric Dirac operators and exact-rational monogenic polynomial
  Trefftz fields with analytic partial derivatives, algebraic trial certificates,
  boundary-only linear fitting, and independent Dirac residual audits.
- Added complete-grade Clifford neural representations, grade-wise equivariant
  linear and geometric-product layers, Euclidean invariant gating, operator field
  schemas, sampled equivariance evidence, and non-promoted differential-context
  benchmark scenarios for incompressible flow, entropy-aware Euler, and Maxwell
  fields.
- Added likelihood-backed binary and multiclass empirical classification terms
  with encoded target schemas, case masks, positive statistical sample weights,
  posterior-compatible raw log probabilities, classification diagnostics, and a
  gathered categorical hard-label kernel that avoids one-hot target allocation.
- Expanded classification with posterior-compatible independent multilabel and
  fixed-threshold ordinal likelihoods; soft-target and focal objectives; explicit
  target-event masks; differentiable sigmoid/softmax/expectation field transforms;
  Dice, Jaccard, and Tversky overlap scores; and dense-grid, regular/irregular
  trajectory, graph-entity, and neural-operator classification. Structured terms
  retain geometry masks and physical measures, operator schemas use canonical
  JSON-safe ordered class names, and zero-weight objectives bypass evaluation.

- Added explicit convex entropy pairs with Euler mathematical-entropy factories,
  entropy-variable and flux compatibility validation, relative-entropy diagnostics,
  and volume-weighted structured/mapped finite-volume entropy evidence. Compiler
  integration rejects viscous, triangle, and modern unstructured pair diagnostics
  until those contributions have separate certified contracts.
- Promoted `h5py>=3.16.0` to a core dependency so finite-volume checkpoint and
  restart persistence is available in the default installation.
- Added domain-aware Legendre geometry with explicit primal/dual supports,
  conjugate and Fenchel--Young operations, representative validation, and direct
  dual translations. Added fixed-step mirror descent over mixed trainable
  PyTrees, including FunctionalSolver diagnostics and documented
  exponential-family KL and simplex exponentiated-gradient identities.
- Added a sequential Gaussian-process MAP initializer for expensive bounded posterior
  objectives. The UQ-owned search normalizes unconstrained positions, treats surrogate
  noise in raw negative-log-density units, records complete evaluated-point and
  fallback evidence, composes with state-space global/local MAP and Laplace workflows,
  and preserves the existing differential-evolution result contract.

- Added regular, first-order conic primal JVP/VJP operators over audited
  `ConicProgram` executions, with cached dense projection-KKT Jacobians,
  native-bound cotangents, projection/linear regularity evidence, and exact
  numeric binding. Added real scaled-triangle PSD, exponential, and standard
  power cones with JAX-native primal/dual projections and direct Clarabel
  mappings. Fixed versus interval bounds now participate in conic structure
  identity.
- Added certified finite Trefftz trial spaces for nD harmonic,
  polyharmonic-Almansi, and homogeneous Helmholtz fields, with deterministic
  exact-rational harmonic bases, resource preflight, sampled PDE audits,
  enforcement safety, provenance, and direct fixed-boundary least-squares
  fitting.

- Added real-parameter complex affine layers, polynomial and exponential
  holomorphic potentials, certified 2D harmonic, biharmonic, and plane-elastic
  representations, plus prepared 2D Laplace single/double boundary layers and
  an interior Dirichlet boundary-integral solve. Holomorphic coverage and parameter
  linearity propagate into physical certificates, distinguishing linear finite
  subspaces from nonlinear finite parametric families. Layer fields retain algebraic
  PDE exactness off singular support; continuous-boundary target admissibility is
  validated before residual audits, while target-clearance and panel/trace/BC
  approximation evidence remain separate.
- Added a single-device unstructured finite-volume stack over canonical cell complexes:
  triangle, quadrilateral, mixed polygonal, and affine tetrahedral geometry; stable
  topology/geometry/global identities; normal Rusanov-HLL-HLLC fluxes; general
  cell-polynomial and CWENO/WENO-Z reconstruction; explicit viscous triangle closure;
  shared SSPRK positivity/retry; matrix-free backward Euler; momentum-weighted
  Rhie--Chow pressure correction; schema-versioned mesh, case, checkpoint, HDF5/XDMF,
  and VTK persistence; fixed-connectivity GCL diagnostics and conservative remap;
  polygonal embedded-boundary clipping and PLIC/VOF transport; fixed-capacity two-level
  AMR; conservative overset interpolation; and accepted-step periodic sliding overlap.
  Tetrahedral reconstruction/dynamics qualification is degree-one affine only; degree-two
  k-exact and WENO qualification remains limited to the tested 2-D geometries.

- Added explicit stage flux-rate and accepted content-integral ledgers, conservative
  content state, epoch/event transactions, automatic certified AABB/polygon/tetra
  remap artifacts, embedded small-cell stabilization, two-material EOS/system
  foundations, capillarity/contact-angle evidence, and fail-closed rejection of
  unintegrated two-material PLIC runtime coupling.

- Added native-precision open-system campaign records, integrity-checked
  artifacts, semantic-variate replay evidence, fail-closed promotion policies,
  frozen campaign-matrix tooling, and cross-campaign graduation with permanent
  unsupported-claim provenance.

- Replaced Boolean archive qualification with exact campaign
  deserialization and reproduction, added derived physicality/capacity gates,
  adaptive preconditioned HEOM, eventful multi-event MPS jumps, analytic Padé
  residues, direct-memory Choi certification, active-memory refit, and separate
  neural projection-audit semantics.
  Campaign orchestration and graduation now live under developer tooling rather
  than the public solver API.

- Added connected VMC neural trajectory execution, seeded disjoint process
  tomography designs, count-aware held-out refit evidence, and pre-fit/post-fit
  recovery gates for sequential-process and causal-memory campaigns.

- Added fail-closed open-system evidence with quantified approximation
  thresholds, exact pseudomode initial states, process initial-state
  physicality, semantic trajectory keys, fixed-step probability guards,
  Gaussian convention checks, versioned artifact tooling, generic jump-solver
  adapters, certified local Kraus preparation, BDF HEOM diagnostics, and causal
  process simulation.

- Hardened open-system workflows with shared scalar-root event refinement,
  semantic trajectory checkpoints, environment MPS contractions,
  nonnormalizing TEBD, LPDO Strang evolution, scaled/implicit HEOM, matched
  spin-boson evidence, causal process tomography, and neural no-jump TDVP.

- Added event-driven quantum jumps, MPS canonicalization and TEBD, MPS jump
  trajectories, locally purified Kraus evolution, HEOM continuation,
  non-Markovian cross-representation diagnostics, adaptive Fock continuation,
  fermionic Gaussian dynamics, process-comb causality, and neural jump
  projection.

- General nonlinear root families with certified scalar bracketing,
  safeguarded Newton/Halley, chord and limited-memory Broyden, DF-SANE,
  pseudo-transient continuation, vector Halley, capability-selected and robust
  attempt graphs, Type-I/II Anderson, Steffensen acceleration, exact nested work
  budgets, scaling, mixed precision, batched small-system kernels, explicit
  sharding semantics, and first/second-order solution maps.
- Block residual/factor graphs with robust losses, manifold parameter blocks,
  route and Schur planning, traditional/subspace dogleg, dogbox,
  trust-reflective bounds, variable projection, POUNDERS, and incremental
  add/remove/relinearization evidence; plus BOBYQA, COBYQA, deterministic
  multistart, and independently recertified SciPy, NLopt, Ipopt, and Ceres
  boundaries.
- Scaled constrained models, SQP BFGS/SR1/exact Hessian choices, a native filter
  interior-point method with restoration, KKT inertia/null/range planning, fixed
  active-set and barrier sensitivities, frozen peer/corpus manifests,
  cross-family performance-profile campaigns, and solver graduation/regression
  gates.
- Authoritative physical optimization certificates now demote false-success
  POUNDERS and interior-point exits; condensed interior-point KKT systems reuse
  one factorization across predictor/corrector right-hand sides. Root
  polyalgorithms reuse residual and prepared Newton evidence across attempts.
  Residual-graph plans now execute dense, LSMR, or Schur routes with block-local
  robust curvature and explicit clipping evidence. Nonlinear comparisons keep
  backend claims separate from mathematics, enforce frozen runner identity and
  initial fingerprints, record cold/warm/steady phases in flat JSON, and form
  family-compatible performance profiles.
- Added Gaussian bosonic Lindblad dynamics, quantum-jump ensembles, adaptive
  bosonic Fock spaces, pseudomode/reaction-coordinate embeddings, HEOM,
  memory-kernel and TCL evolution, tensor-network states and truncation
  evidence, and process-tensor MPO contracts.
- Unified nonlinear and optimization model/direction/certificate precision,
  routed dense root, interpolation, Schur, KKT, and sensitivity systems through
  `phydrax.linalg`, and retained nested execution evidence. Added temporal,
  integration, geometry, and Hermitian precision to Gaussian, trajectory, HEOM,
  memory-kernel, Fock, and process-tensor paths, plus an explicit
  `TensorNetworkPrecisionPolicy` for storage, contraction, factorization,
  accumulation, certification, and output roles.

- Added projective-line Calabi–Yau campaign preparation, residue and induced
  hypersurface geometry, positivity-globalized Kähler-potential solving,
  Hermitian spectral/Sylvester infrastructure, faithful Bures density geometry,
  SLD quantum Fisher actions, mixed-state tomography, fixed-rank/Uhlmann
  primitives, and finite-dimensional Lindblad channel evolution.

- Estimator-aware `RandomizedMomentPenalty` with U-statistic,
  independent-product, and explicit plug-in modes; deterministic causal
  convolution and Caputo field-operator provenance; integral/nonlocal physics
  guidance; and an accuracy, bias, and performance benchmark campaign.
- Added end-to-end weighted geometric diffusion semantics, right-trivialized
  unitary propagation, abelian metric-DEC gauge fields, matrix-free Fisher and
  Hessian operators, geodesic manifold flow matching, explicit atlas covers and
  patch integration, CP^n Fubini–Study references, Dolbeault/Chern/Berry
  calculus, projective hypersurfaces, Kähler-potential Monge–Ampère operators,
  and Ricci-flat Kähler optimization composition.
- Expanded `phydrax.metrix` with immersion validation and Riemannian map
  geometry; correct tensor-density covariant derivatives; weighted metric
  measures and intrinsic hypersurface normals; exact and numerical endpoint
  geodesics with Fréchet statistics and transport/flow-matching adapters;
  complex-projective, unitary, special-unitary, and Hermitian-positive-definite
  manifolds; real-coordinate almost-complex, Hermitian, Kähler, atlas, and local
  SU(n) diagnostics; Hessian and exponential-family information geometry;
  vector-bundle gauge curvature; metric cochain Hodge assembly; anisotropic
  horizontal cometrics; and fixed-step Störmer–Verlet integration.

- Capability-checked temporal integration with complete Diffrax configuration
  provenance; additive KenCarp/Sil3 IMEX; native SSPRK3/SSPRK54, endpoint theta,
  variable-step BDF1--BDF5, matrix-free RA34PW2 Rosenbrock-W, generalized-alpha,
  fixed-ratio partitioned RK2/RK3, and one- through three-stage Gauss--Legendre
  implicit RK with collocation dense output.
- `phydrax.transport.continuous` endpoint couplings, linear probability
  interpolants, status-preserving continuous sampling, exact Euclidean continuous-flow
  densities, and uncertainty-bearing Hutchinson density estimates; plus
  `FlowMatchingTerm` and fixed-query quadrature-aware operator velocity metrics.

- Prepared finite nonlinear updates with typed application status, hard work
  controls, refreshable plans, additive/multiplicative/residual-optimal
  composition, Armijo Richardson and typed NGMRES outer methods, FAS/Picard/Newton
  updates, nonlinear Schwarz/Gauss--Seidel decomposition, and ASPIN with
  independently certified physical roots.
- Strict box-preserving semismooth variational inequalities with prepared
  topology-preserving refresh; matrix-free Steihaug--Toint quadratic trust
  regions; large-scale unconstrained and bounded Newton trust-region methods;
  and bound-aware Gauss--Newton and Levenberg--Marquardt residual optimization.
- Positive certified Xiao--Gimbutas, Lebedev, periodic, radial, and Duffy
  cubature with content identity and bounded storage; measure-matched fixed
  Gauss--Hermite expectations; geometry-owned native disk, circle, ball,
  sphere, and triangle-surface maps; mixed product plans; and static-capacity
  differentiable adaptive triangle refinement with explicit paired-rule error,
  partition, evaluation-budget, and terminal-status evidence.
- Positive total-degree standard-normal cubature through degree five, including
  grouped probability-product lowering; static-capacity Markov cubature for weak
  Itô and Stratonovich law propagation; positive polynomial recombination with
  frozen-support continuous derivatives; signature-certified piecewise-linear
  Wiener controls; weighted-measure result interoperability; explicit resource,
  moment, rank, positivity, and terminal-status diagnostics; and a compiled
  accuracy/performance benchmark harness.
- Cross-domain executable precision contracts with strict content-addressed
  request, resolution, nested evidence, and resource-assumption records.
  Finite differences separate coefficient, field, accumulation, certification,
  communication, checkpoint, AMR, distributed-halo, multigrid, and adjoint
  placement. Structured finite volume separates state, reconstruction, flux,
  conservative reduction/decision, output, and checkpoint precision across
  dynamics, SSPRK runtime, AMR, rollouts, HDF5, and restart. Integration
  separates evaluation, accumulation, decision, and output precision across
  fixed, mapped, adaptive, stochastic, product, weighted, MLMC, atlas,
  Riemannian, and projective execution. Neural operators retain master
  parameters, transient compute views, scoped matmul/FFT precision, dynamic
  loss-scale state, and persisted effective evidence. Spatial noise, SPDE
  composition, predictive summaries, bootstrap particles, native
  GMRES/FGMRES basis storage, Jacobi preconditioning, nonlinear Newton and
  globalization decisions, native/SSP temporal integration, flow-matching and
  manifold reductions, Hermitian spectra/Sylvester solves, quantum tomography,
  Calabi--Yau campaigns, randomized estimator objectives, and experimental
  standard-Optax `FunctionalSolver` contractions expose matching policies and
  evidence. Information geometry composes geometry precision with the linear
  runtime instead of raw dense solves. Precision-sensitive persistence formats
  reject incompatible contracts and retain effective evidence. The precision
  benchmark reports accuracy, storage, runtime, and evidence across FD, finite
  volume, integration, linear, nonlinear, temporal, geometry, Hermitian,
  operator, and UQ domains.
- `phydrax.discretization`: canonical entity/topology/support, finite-measure,
  DOF/field-space, plan/preparation, transfer, bundle, hierarchy, temporal, tensor,
  spectral, metric-cochain, conforming P1 finite-element, and conservative
  first-order finite-volume contracts. Strong, variational, and conservation
  compilers now retain complete discretization provenance; adaptive DAE results add
  their realized accepted-step mesh.
- Shared normalized proposals and fixed-kernel persistent Metropolis--Hastings chains
  with semantic key addressing, exact asymmetric Hastings correction, chain-preserving
  transition evidence, target refresh after parameter changes, and direct lowering to
  correlated `WeightedSampleTarget` measures that never claim IID uncertainty.
- Pairing-aware `EmpiricalGramLinearOperator` geometry with normalized nonnegative
  weights, sample centering, masking through zero weights, damping, rank/ESS evidence,
  complex adjoint/transpose actions, existing linear-runtime interoperability, and a
  single numerical implementation reused by UQ empirical Fisher actions.
- Discrete variational Monte Carlo with stable log-magnitude/unit-phase amplitudes,
  explicit real/holomorphic/nonholomorphic parameter modes, fixed-capacity connected
  operators, matrix-free local energies, persistent walkers, centered score geometry,
  damped SR updates, frozen-model final evaluation, complete status histories,
  documentation, tests, and compile/steady-state/storage benchmarks. JaQMC, jQMC, and
  Quantax are acknowledged as design references; this implementation is independent
  and Phydrax-native.
- Frozen-chain VMC diagnostics now report rank-normalized R-hat and bulk/tail ESS;
  pickle-free checkpoints preserve exact model/walker/key continuation; finite signed
  permutation groups provide validated symmetry-sector amplitude projection; and
  fixed-step real/imaginary-time TDVP reuses the same persistent sampling and
  pairing-aware score geometry. The scale benchmark now profiles sampler, connected
  local-energy, geometry, solve, storage, and end-to-end costs for periodic 8/12/16-site
  transverse-field Ising chains. Masked nonfinite feature and connection payloads are
  selected to safe values before Gram or local-energy multiplication.

- Industrial structured finite differences: exact point/interval entity layouts;
  masked variable-width Fornberg banks with consistency, adjoint, conservation, and
  stability evidence; manufactured convergence studies; stage-cached dynamic
  Dirichlet/Neumann/Robin and conforming interface programs; conservative scalar,
  diagonal, and tensor diffusion/advection lowering; diagonal-norm SBP orders
  2/4/6/8 with compatible second derivatives and SAT coupling; discrete-curl mapped
  geometry; oriented conforming and 2:1 multiblock mortars; geometric multigrid with
  Jacobi, red-black, and line smoothers; compact interior kernels, fused CSE pipelines,
  and multidimensional collective halos; WENO-Z/TENO/MP5, characteristic and
  multispecies Euler, ideal MHD, unsplit multidimensional fluxes, positivity, and
  entropy policies; entity-aware AMR halo/transfer/subcycling/reflux/regrid/migration;
  portable checkpoints, exact discrete adjoints, resource/precision preflight,
  structured cochains, and compatible Maxwell, MHD induction, elasticity,
  variable-density projection, poroelasticity, and thermoelasticity. Certified
  FFT/DCT/DST direct solves and directional split-field acoustic PML remain integrated
  with the same provenance.
- Structured finite volume now binds cell-average and directional face spaces directly
  to tensor support; supports uniform/nonuniform Cartesian and stationary mapped
  geometry, typed physical boundaries, piecewise-constant/MUSCL/WENO-Z/TENO/MP5 and
  characteristic reconstruction, Rusanov/HLL/HLLC/Roe and entropy fluxes, normal and
  transverse wave propagation, hydrostatic wet/dry shallow water, multidimensional
  split/unsplit execution, Euler/multispecies/MHD systems, positivity and
  differentiability policies, conservative diffusion and compressible viscous fluxes,
  MAC pressure projection, matrix-free linearization, conforming/nested multiblock
  fluxes, and fixed-capacity AMR synchronization with integrated reflux.
- Structured finite-volume runtime hardening adds immutable ideal/stiffened-gas
  materials and constant/Sutherland/Prandtl transport closures; material-owned viscous
  and mapped-viscous fluxes; slip, no-slip thermal, supersonic, characteristic, and
  far-field boundaries; one prepared halo authority; Einfeldt-HLL fallback blending;
  bounded SSPRK retry/status runtime; versioned case, precision, checksum checkpoint,
  optional HDF5/XDMF output, differentiable scan/rematerialization rollout, quantitative
  verification contracts and CLI, and NamedSharding decomposition with scaling
  benchmarks.



- `phydrax.weighting` exact and quadratically reconciled relative-entropy moment
  calibration for dense, sparse, and matrix-free feature actions, with affine-rank
  reduction, audited convergence/regularity evidence, warm starts, and implicit
  target/prior derivatives. The mathematical formulation follows Barratt, Angeris,
  and Boyd's *Optimal Representative Sample Weighting*; the public `cvxgrp/rsw`
  and Apache-2.0 `andytimm/rswjax` packages are acknowledged as design
  inspiration, while this implementation is independent and Phydrax-native.
- Finite-measure calibration in `phydrax.integration`, shared calibration/coreset
  lowering, and ordered transformation diagnostics that preserve physical mass,
  masks, named axes, ancestry, support validity, execution keys, and provenance
  while invalidating inapplicable inherited integration-error bounds.
- Dense/sparse exact/soft calibration benchmarks with separate setup, first
  compilation, steady-state, cold-nearby, and warm-nearby timing and numerical
  evidence.
- Newton--Krylov now passes its adaptive forcing tolerance into each inner linear
  solve, so forcing policy changes actual Krylov work under eager and compiled
  execution.

- Learned function frames with masked, quadrature- and channel-metric-aware
  projection, explicit rank and residual evidence, reusable source encodings,
  arbitrary-query reconstruction, frozen inference, portable artifacts, and a
  research-tier operator benchmark composition.
- Scalar Tikhonov damping for dense SVD least-squares solves and a direct
  weighted least-squares path that reuses one factorization for coefficients,
  rank diagnostics, residuals, and differentiation.
- Native SING natural-gradient variational smoothing for additive-noise latent
  SDEs, with Gaussian information-chain algebra, deterministic and fixed-sample
  Gaussian expectations, irregular masked schedules, per-case backtracking,
  coherent posterior paths, fixed-posterior ELBO gradients, portable archives,
  diagnostics, tests, documentation, benchmarks, and explicit numerical status.
- Certified causal nonlinear recurrence with associative temporal linear solves,
  exact implicit adjoints, dense and quasi-Newton linearizations, and ELK-style
  Levenberg--Marquardt damping; plus opt-in recurrent-layer and fixed-trajectory HMC
  consumers with explicit convergence and fallback diagnostics.
- Normalized mean-field and FlowJAX reverse-KL variational inference with deterministic
  checkpoint replay, full-path Gaussian Markov state-space VI, reusable amortized
  encoders, and inverse-inclusion-weighted buffered target windows.
- Normalized latent-path and parameterized state-space density contracts that preserve
  the existing prior, transition, observation, schedule, mask, physical-time, and
  exogenous-input model hierarchy.
- JAX-compiled bootstrap particle filtering, retained initial genealogy, complete-model
  `O(TN)` genealogical scores, replaceable SG-MCMC gradient estimators, and
  complete-sequence particle-driven SGLD/SGNHT.
- `phydrax.nonlinear` contracts for algebraic systems, Newton line-search and
  trust-region roots, nonlinear GMRES and preconditioning, fixed-point acceleration,
  full-approximation multigrid cycles, variational inequalities, semismooth
  complementarity solves, and implicit root derivatives with explicit failure status.
- Native regular index-one differential-algebraic systems with explicit structural
  roles and scales, consistent initialization contracts, prepared fixed/adaptive
  BDF1--BDF5 integration, guarded cross-step numerical reuse, segmented continuation,
  local regularity evidence, frozen accepted-grid JVP/VJP replay with bounded
  checkpoint memory, status-rich trajectory evidence, semidiscrete implicit PDE
  compilation, and canonical identification adapters.
- Reusable nonlinear Newton preparation/refresh/solve lifecycles, adaptive
  Eisenstat--Walker forcing, explicit Jacobian refresh policies, hard aggregate
  inner-linear work budgets, and physical-root certification for transformed
  nonlinear preconditioners.
- Dynamic per-invocation controls for prepared native Krylov solves, plus
  capability-checked mixed-precision dense LU with pre-factorization condition
  screening, high-precision residual certification, iterative refinement, and
  requested/effective precision evidence.
- Matrix-free low-rank ADI lifecycles for factored continuous Lyapunov equations,
  including fixed-capacity factors, rank/truncation evidence, per-shift convergence,
  exact low-rank residual certification, numeric refresh, and factor-versus-dense
  storage accounting.
- Typed nonlinear optimization with matrix-free Newton--Krylov and trust regions,
  nonlinear conjugate gradients and strong-Wolfe search, Gauss--Newton,
  Levenberg--Marquardt, deterministic finite-difference least squares, proximal
  gradient/Newton methods and built-in functionals, filter/SOC SQP, primal--dual
  predictor--corrector KKT solves, state/design adjoints, stochastic risks and
  decomposition, explicit Optimistix interoperation, and `FunctionalSolver`
  integration.
- Canonical linear and quadratic programs with native variable bounds, typed solve and
  differentiation policies, reusable plan/prepare/bind/refresh lifecycles, explicit
  warm starts, independently audited KKT and infeasibility/recession certificates,
  portable status, and complete numeric provenance.
- Public zero, nonnegative, second-order, rotated second-order, and product-cone
  programs, with optional MPAX 0.2.4 LP/QP and Clarabel 0.11.1 conic execution behind
  lazy provider lifecycles and original-coordinate audits.
- Dense/structural-sparse linear-control compilation, reusable numeric refresh,
  explicit receding-horizon warm-start shifting, and affine stage/terminal SOCP
  constraints.
- Reproducible LP/QP/SOCP advanced-solver cases and independent certificates, plus
  control-horizon campaigns for sparse storage and cold-versus-warm MPC evidence.
- `phydrax.continuation` contracts for generic parameterized residual curves,
  arbitrary physical-parameter PyTrees, natural and pseudo-arclength
  predictor/corrector methods, reusable bordered solves, adaptive rejection,
  event localization, dense and Krylov stability evidence, explicit branch switching,
  fold/Hopf/pitchfork extended systems and certificates, normal forms, homotopies, and
  metric-aware root deflation.
- Standard and generalized nonsymmetric eigenproblem lifecycles with dense Schur/QZ
  and native restarted-Arnoldi/Krylov--Schur methods, standard, shift-invert, and
  Cayley transforms, homogeneous finite/infinite classification, paired left/right
  eigenvectors, residual and conditioning evidence, resource accounting, and
  isolated-eigenvalue derivatives.
- Lazy optional PETSc KSP/SNES, SLEPc EPS, PyAMGCL, and NVIDIA AmgX backends with
  dependency-free package import, explicit capability probes and lifecycle plans,
  sparse or matrix-free execution contracts, independently verified residual/status
  evidence, numeric refresh, transfer accounting, and explicit GPU/collective release.
- Canonical sparse triangular analysis and numeric solve, provider-neutral sparse
  factorization plans, incomplete Cholesky/ILU/ILUT preconditioner builders, and
  explicit sparse-provider availability/capability inspection.
- Array-backed finite axes and lazy Cartesian products, exact streaming exhaustive reduction, deterministic finite MAP screening, exact finite control-catalog search, portable MAP candidate archives, and a dense-oracle benchmark harness; independently implemented with [Brutax](https://github.com/michael-0brien/brutax) acknowledged as design inspiration.
- Typed preconditioner builders, prepared actions, planning costs, refresh provenance, and materialization-aware resource rejection.
- Additive and multiplicative subspace correction, Chebyshev smoothing, block factorization, and immutable multigrid hierarchy preparation.
- Native fixed-capacity BlockGMRES and BlockCG with explicit right-hand-side layouts, shared-subspace diagnostics, and block-aware differentiation.
- Immutable GCRO-DR recycling state with explicit reuse and rebuild policy.
- Standard and generalized Hermitian eigensolve plans with LOBPCG and thick-restarted Lanczos, residual/status diagnostics, refresh, and isolated-eigenvalue differentiation.
- Exact Galerkin and smoothed-aggregation hierarchy builders, deterministic diagnostics, transfer reuse, and optional PyAMG conversion.
- Exact diagonal and uniform local-block assembly, local block operators and factorizations, block-Jacobi preparation, and native Kronecker-sum direct solves.
- Policy-bounded canonical sparse assembly plans with reusable prepare/refresh recipes for sparse algebraic operator graphs.
- Deduplicated resident operator-state and per-right-hand-side action-workspace estimates, propagated into solve candidate costs.
- Symbolic `LinearSolveTemplate` planning with separate numeric binding, scoped kernel and spectral-interval certificates, and quotient-space `ProjectedPCG`.
- Bounded dense standard/generalized Hermitian eigensolves and pairing-aware singular-value decompositions with plan/prepare/refresh lifecycles and restricted scalar differentiation.
- Arbitrary-base `BasePlusLowRankLinearOperator` Woodbury solves with reusable base state, correction conditioning, resources, status, and provenance.
- Two-sided equilibration, iterative refinement, and resilient solve lifecycles that verify residuals in the original coordinates.
- Explicit structure compilation for diagonal, permutation, tridiagonal, triangular, banded, DCT-diagonal, and FFT-diagonal operators, including refresh-safe transform-diagonal operators.
- Numerically bound reusable Arnoldi/Lanczos projections, shared-basis shifted solve families, and partial-fraction rational matrix-function actions.
- Adaptive fixed-capacity stochastic trace and log-determinant estimation with separate statistical and projection-error evidence.
- General dense real/complex Schur eigensolves, nonnormal spectral observables, Riesz spectral subspaces, and first-order projector derivatives.
- Generalized, Sylvester, and continuous/discrete Lyapunov matrix-equation lifecycles built on the shared linear runtime.
- An advanced JSON benchmark harness covering Krylov reuse, shifted/rational actions, matrix equations, spectral projectors, low-rank updates, resilience, and adaptive spectral estimation.
- A schema-validated advanced-solver benchmark package with deterministic problem
  generators, independent original and refreshed certificates, explicit setup/
  compilation/preparation/solve/differentiation/refresh/verification and transfer
  accounting, reproducible JSON comparison, and lazy Phydrax, JAX, Lineax, Optimistix,
  SciPy, PyAMG, AMGCL, PETSc, and SLEPc adapters.
- Reusable full self-adjoint spectra with exact cluster-safe projector,
  density-kernel, and Loewner spectral-function derivatives for standard and
  generalized real or complex problems.
- Native batched dense Hermitian eigensolves and batched self-adjoint spectral
  calculus with per-member diagnostics, status, provenance, and batch-scaled
  resource accounting.

### Changed
- The pinned ty and complete-annotation gate cover every first-party Python file
  in `phydrax`, tests, tools, examples, benchmarks, and `mkdocstrings_setup.py`.
  Selector auditing resolves imported `Literal` aliases, rejects discarded
  selector parses, and reaches zero duplicated validation tables or dispatches.
  Typing-introduced internal narrowing checks remain active under optimized Python
  and raise explicit internal-invariant errors instead of relying on `assert`.
- Randomized PDE compilation validates `loss_mode` against the shared
  `RandomizedResidualLossMode` alias; uncertainty-source lists in predictive fields,
  variance decomposition orders, and process retention are parsed against
  `UncertaintySource` (the `UNCERTAINTY_SOURCES` tuple is removed); and
  `phydrax.domain` exports `RaggedSeriesWindowSampling`.
- The supported precision dtype names (`RealPrecisionDType`,
  `ComplexPrecisionDType`, `ScalarPrecisionDType`, `precision_dtype_name`,
  `real_precision_dtype_name`, `complex_precision_dtype`) have one dependency-free
  owner that also classifies dtypes by exact dtype or category; `phydrax.precision`
  exports them unchanged. Precision dtype arguments are typed as `DTypeLike`.
- Static checkers now type every `StrictModule` construction through the concrete
  class's generated or custom `__init__`. The runtime metaclass `__call__`, which
  still performs the abstract/final refusal and the freeze transition, is hidden
  from checkers because its `-> Any` signature erased every constructor call.
  Concrete modules that inherit an abstract owner's custom constructor declare a
  checker-only `__init__` alias, matching Equinox's runtime constructor choice.
- Typing is gated by the pinned ty `0.0.84` through `tools/check_typing.py`
  (`report`, `check`). ty analyzes Python 3.12 semantics, ignores the dataclass
  field-order rule that does not apply to Equinox constructors, types optional
  providers as `Any` at their import boundary, and honors only `ty: ignore[rule]`
  suppressions. The package is ty-clean, and every function, method, and nested
  helper annotates all parameters and its return type, as enforced by the pinned
  Ruff `0.16.9` `ANN` rules; `check` fails on any diagnostic. Non-ty checker
  comments (`type: ignore` and similar) were removed and are rejected.
- Package annotations were corrected throughout: constructor inputs that are
  converted with `jnp.asarray` or `numpy.asarray` accept array-like values, fields
  and parameters formerly typed `object` carry their real types, bare `Callable`
  and untruthful `Any` were replaced by parameterized callables, protocols, and
  type variables, closed selectors use their `Literal` aliases, and loop carries
  are typed. Runtime behavior is unchanged except for the fixes listed below.
- Removed additional scaling bottlenecks across bounded BVH traversal,
  filtered execution worksets, sparse conic control and particle transport,
  block-local contact, matrix-free DFN Newton updates, reduced-space
  functional RG, bounded tree split evaluation, direct 3-D panel influence,
  streamed hydroelastic transfer, cached belief-propagation cavities,
  multi-RHS electromagnetic solves, and prepared atomistic neighbor slots.
- Replaced the under-specified generic astrophysics frequency-response and
  detector-network helpers with the canonical gravitational-wave data,
  response, waveform, and likelihood contracts; Welch PSD estimation now
  supports Tukey windows and bias-corrected median averaging.
- Reworked performance-critical numerical paths around stable compiled entry
  points, homogeneous vectorization, bounded BVH and local-stencil routing,
  neighborhood-backed many-body potentials, genuinely sparse control programs,
  batched particle and inference solves, device recurrences, direct panel and
  Choi assembly, reusable tensor environments, and linear-memory Hawkes
  likelihood evaluation.
- Routed contracted coordinate derivatives through exact JVP actions, reused
  prepared primal/JVP/VJP linearizations, preserved matrix-free hydrodynamic
  and manifold solves through `phydrax.linalg`, and moved package contractions
  and runtime interpolation behind their native substrate boundaries.
- Added supplied exact, Gauss--Newton, and approximate Hessian actions to
  `MinimizationProblem`, and centralized Gaussian moment conditioning and
  weighted effective-sample-size reductions.
- Restored implicit scalar and least-squares differentiation after iteration
  runtimes began returning lifecycle evidence alongside their accepted run.
- Replaced training and finite-search callbacks and fixed-step diagnostic callbacks
  with explicit iteration plans, sinks, and separate host control. Native Krylov,
  Newton, scalar optimization, fixed-step, Markov, Hamiltonian, continuation, and
  functional-decomposition execution now expose owner-typed iteration evidence;
  delegated backends report only faithfully available terminal or saved-output data.
- Compressible case identity now binds the exact physical system, including transport
  and auxiliary state. Equation-owned diffusion replaces the legacy `D + 2`
  material-only FV path, and viscous conservation diagnostics include total
  `inviscid - diffusive` boundary flux plus gradient-coupled sources.
- Reacting flow now uses `ThermochemistryProcessPlan` through
  `PreparedBalanceLawRuntime`. Removed the duplicate `ReactiveStrangPlan` and
  `ReactiveIMEXPlan` state machines and the incomplete algebraic SA/SST turbulence
  closures without compatibility aliases.
- Scientific candidate and analytical evidence now leaves campaign-start and
  campaign-observation bindings explicitly empty until approved criteria,
  resolved execution, and raw observations pass the shared causality validator.
- Removed the nonfunctional ROM `MultifidelityControlVariateProfile` and
  `MultifidelityMLMCProfile` declarations and their unused nested truth-sample
  fields. Control variates and MLMC now remain with integration, while ROMs enter
  fidelity workflows only through executable reduced evaluations.
- Multilevel Monte Carlo plans now distinguish a finest-level estimand from a
  continuum-limit estimand. Limit claims require either three refinement levels
  or an explicit terminal bias bound; result evidence records the chosen
  estimand.
- Reference manifests can retain unknown uncertainty as `None`; quantitative
  qualification consumers explicitly require known uncertainty instead of treating
  missing metadata as a zero-error reference.
- Fixed-support PGM preparation now supports runtime numeric factor tables for
  exact and implicit-BP inference without host value checks inside JIT.
- Physical scale, atomistic, electrophysiology, cardiovascular,
  skeletal-muscle, PDE, and neural-operator contracts now share canonical
  dimension and unit definitions.
  Unit-bearing content IDs and serialized payloads are intentionally replaced;
  ambiguous legacy float-dimension and ID-only unit artifacts are rejected.
- Periodic Fourier resampling is now owned by `phydrax.signal` with trailing-axis
  defaults and explicit spatial axes for channel-last neural operators. Removed
  the `_interpolation.fourier_resample` and
  `phydrax.nn.operator.architectures.spectral_resample` exposure paths without
  compatibility aliases.
- Replaced the independent multispecies and reacting-Euler thermodynamic
  conventions with `HomogeneousMixtureEulerSystem` and full chemical-energy
  conservation. Removed the legacy reacting-flow classes without aliases.
- Consolidated scalar absorption-emission transfer under `RayTransferPlan`,
  made polarized propagation valid for singular operators, and replaced the
  overclaimed gray flux-limited API with explicit linear diffusion using
  separate transport-extinction and absorption coefficients.
- Replaced the legacy isotropic plane-stress MPM, mixed volumetric-constraint,
  contact workflow, sharp-fracture workflow, and compliance-only topology APIs
  with their explicit clean-cutover contracts. No deprecated aliases remain.
- Neo-Hookean field stress operators now name Lamé's first parameter `lambda_`
  instead of incorrectly describing the same coefficient as bulk modulus
  `kappa`; the old keyword is removed in one clean cutover.
- Neural-operator autoregression now requires a task-bound physical state route
  and the deployed normalization/constraint pipeline. The raw callable/advance
  rollout, standalone autoregressive loss, and teacher-forcing schedule were
  removed in one clean cutover.
- CNO and UNO now have periodic-Fourier semantics: circular measure-aware local
  convolution, endpoint-exclusive sine/cosine coordinate features, periodic
  uniform axes, and new semantic architecture identities. Nonperiodic and
  legacy artifact routes are rejected rather than reinterpreted.
- Benchmark tooling now shares one synchronized PyTree timing runtime, normalized
  software/hardware fingerprints, raw duration distributions, official XLA
  cost/memory evidence, atomic artifact writes, and environment-checked bootstrap
  comparisons. Operator reports separate lowering, compilation, first execution,
  and steady samples and no longer relabel process allocator high-water state as
  operation-local peak memory.
- Compatible Maxwell state now stores electric displacement `D`, magnetic flux `B`,
  charge, material/boundary auxiliary state, and observer state. `E` and `H` are
  constitutive outputs. Construction uses `CompatibleMaxwellPlan(...).prepare()` and
  `PreparedCompatibleMaxwell`; the scalar-only direct `CompatibleMaxwellDynamics`
  path and E/B-primary state were removed.
- `MomentPenalty` now rejects resampled stochastic integration rather than
  silently optimizing a variance-biased squared estimate. `time_convolution`
  now accepts a deterministic `IntervalRule`; randomized QMC and importance
  modes were removed from the field-valued operator.
  Caputo field operators now use direct deterministic Gauss--Jacobi or
  Gauss--Legendre evaluation for both supported order intervals; stochastic
  sampler and endpoint-regularization arguments were removed.
- Finite-volume ownership is now structured and face-first. The triangular generic
  `FiniteVolumePlan`, system-specific reconstruction dynamics, and the
  `phydrax.discretization.reconstruction` owner were removed. Physical conservation
  systems now live in `phydrax.equations`, conservative face operators live in
  `phydrax.discretization.finite_volume`, time advancement lives in `phydrax.solver`,
  and `FDAMRSubcyclingPlan` is now `ConservativeAMRSubcyclingPlan`.

- Orthogonal-polynomial evaluation and Gaussian rule construction now pass through
  one private convention boundary. Hermite and Laguerre KAN identity/default
  initialization now represent the intended affine map, standard-normal Hermite
  rules own their probability normalization, invalid Legendre rule kinds fail
  explicitly, and functional collocation reuses canonical Chebyshev--Lobatto data.
- Numerical axis specifications, tensor/spectral methods, temporal path slicing,
  spatial-noise bases, cochain field semantics, and Laplacian spectral bases now have
  one canonical owner. Old `phydrax.domain`, `phydrax.solver`, `phydrax.operators`,
  `phydrax.graph`, and `phydrax.metrix` aliases were removed rather than deprecated:
  use `phydrax.discretization`, and use `phydrax.stochastic.SpatialNoiseBasis` for
  spatial stochastic forcing. `StochasticCouplingPlan` now owns a generic
  `DiscretizationHierarchy`.

- Spectral representations now split reusable `ModalTransform` objects from
  operator-specific `OperatorSpectrum` values. `SpectralDecomposition` pairs them
  where one API needs both, while `TransformDiagonalRepresentation` supports
  finite-difference, pseudospectral, graph, manifold, and covariance modal symbols.
- DeepONet now accepts generalized coordinate-evaluated basis trunks, exposes
  explicit output-bias control, and preserves existing pointwise and POD
  behavior while supporting projection branches and frozen nested models.
- Associative Gaussian-chain primitives now live in the lower-level linear-algebra
  implementation while their existing `phydrax.uq` public names remain unchanged.
- Nonlinear algebraic systems now have one public owner, `phydrax.nonlinear`, and
  generic continuation/bifurcation workflows have one public owner,
  `phydrax.continuation`; obsolete optimization and dynamics-analysis continuation
  exports were removed rather than retained as aliases.

- Linear solve planning now treats preconditioning as an explicit prepared subsystem with compatibility, memory, workspace, and setup-action budgets.
- Nonlinear optimizer runtimes now keep callable refresh structure static, preserve
  float32 and accepted-state carries under JIT, distinguish all-nonfinite globalization
  failures, reject unenforceable adapter evaluation budgets, and aggregate nested
  refresh and derivative diagnostics without negative sentinel arithmetic.
- Operator property evidence is propagated conservatively through preconditioners, block solvers, eigensolvers, and multigrid construction.
- RHS-width, GCRO-DR extraction, and multigrid setup/reuse resources are now rejected and reported before numerical work, including transformed prepared solves and dependency-invalidated hierarchy refreshes.
- Galerkin and smoothed-aggregation hierarchies now retain sparse assembly recipes and refresh coarse coefficients without rebuilding symbolic routes or silently densifying downstream levels.
- The linear benchmark harnesses now cover block-Jacobi preparation, sparse assembly planning/refresh/action, structured Kronecker-sum solves, and the advanced reusable and higher-operator lifecycles against dense, exact, finite-difference, or invariant references.
- The advanced-solver benchmark now provides algorithmically matched explicit-dense
  Newton-LU and matrix-free Newton-GMRES root cases for Phydrax and Optimistix, plus a
  semilinear sparse-PDE case covering Phydrax sparse-Jacobian preparation, symbolic
  reuse, numeric refresh, and native Jacobi-preconditioned PCG. It separately measures
  compiled root solves, implicit-root derivative compilation/execution, numeric
  refresh, refreshed solves, and refreshed verification; campaigns preserve float64
  inputs and canonical problem identities across adapters.
- Tensor contractions across the package, tests, benchmarks, and tools now consistently use `phydrax.ein.contract` instead of direct `jax.numpy.einsum` calls.
- Closure-converted matrix-free SVD, eigensolve, spectral-projector, density-kernel, and spectral-function derivatives now support filtered JVP, reverse mode, and JIT.
- Named truncated-normal initializers now produce their conventional target variance, while rectangular orthogonal initialization avoids max-dimension square samples.
- `phydrax.nn.layers.inference_mode` now switches every inference-aware Equinox or Phydrax leaf in mixed model trees.

### Fixed
- Failed `phydrax.typing.parse` and conversion operations roll back every dimension
  binding introduced into a shared `Scope`, while preserving bindings established
  by earlier successful operations.
- Imported closed selectors are parsed and stored canonically across the package;
  equal NumPy/Python selector scalars now produce identical scientific identities,
  and wrong-kind selectors raise `TypeError`. Operator classification losses also
  store the canonical common reduction selectors returned by `parse`.
- The certified implicit adjoint of Neural Galerkin evolution works with the default
  rectangular tangent formulation. `NeuralTangentSolvePolicy` gains
  `adjoint_linear_policy` for the self-adjoint damped normal system; it defaults to
  the Gram policy, or for the rectangular formulation to PCG with positive damping
  and MINRES without damping, instead of reusing the least-squares policy.
- Factor-graph numerical execution accepts graphs, prepared belief-propagation and
  Gibbs plans, elimination/junction plans, and normalized laws as traced arguments.
  `DiscreteFactorGraph` owns immutable host topology for shape/routing decisions
  alongside fixed device routes; elimination no longer duplicates that topology,
  forest decoding stores scope positions at preparation, and Gibbs, MAP,
  pseudolikelihood, causal enumeration and discrete reverse kernels no longer
  convert traced structure or data to Python/NumPy. Same-structure numeric parameter
  refreshes reuse compiled programs. Invalid assignments remain outside support;
  invalid evidence and reverse observations raise `equinox.EquinoxRuntimeError` in
  eager and compiled execution.
- Durable service restoration and the Kubernetes scheduler check stored JSON types
  exactly: missing fields, wrong kinds, unsupported literals, and non-integer
  counts raise `IntegrityError` instead of being coerced or split.
- Reduced-order-model capability declarations name their maturity
  (`internal`, `experimental`, `candidate`, ...) instead of storing the enumeration
  integer; the capability inventory is regenerated.
- `MACPressureOperatorSpec`, its reports and results, and
  `TwistedSYMCoordinateEvidence` store their coefficient and coordinate
  fingerprints as canonical fingerprint strings instead of mutable dictionaries in
  static fields.
- `NILSASPlan` stores the canonical memory-mode literal, so an equal NumPy string
  yields the same plan.
- Defects exposed by the complete static typing pass are fixed, each with a
  regression test:
  - Calls to attributes or keywords that do not exist now use the owning API:
    semiconductor confinement mode counting and multi-block tetrahedral face
    scopes; IGA solid, rod, and shell certificate gates (`accepted`); vector
    convolution-quadrature transpose and adjoint actions; unstructured shallow-water snapshots; distributed periodic
    LES production results; dark-sector packet-radiation frames; particle-physics
    provider records; ROM execution requirements; PSE and vortex-diffusion
    periodic boxes; panel doublet fields; Sinkhorn ordering; dyadic finite-volume
    runtimes and positivity limiting; fixed-design and non-Gaussian Bayesian
    quadrature refusals; finite-feature kernel means; spectral dealiasing and
    eigen-resolution refusals; collective-variable cell checks; and the KAN,
    DEM-batch, SPH multiphase, and particle-morphology refusals.
  - Operator-property evidence is declared with its recognized kinds in the
    neural-Galerkin certified backsolve, self-adjoint Krylov stability
    analysis, defect scattering, and multi-asset correlation factors.
  - Implicit interface and phase penalties integrate the squared residual
    function; residual-penalty quadratic reduction and variational boundary
    normals honor their contracts; point-jet and linear-reduction actions and
    narrow-band interface collocation use their default keys.
  - Finite-element tensor paths build shape tuples correctly (collocated
    pairwise flux, sum-factorized tensor diffusion), cross-block facets without
    prepared references validate, and constrained `value_and_residual` uses the
    constraint map of the compiled problem.
  - Restored Kalman and particle-filter checkpoints hold `int32` step indices;
    lidar waveform plans, ensemble reweighting, and two-puncture tuning report
    array-valued evidence; linear-refinement plateaus and thermal dark-rate
    qualification record Python booleans; numerical-relativity AMR transfer
    identities are hashable strings.
  - Least-squares dogleg and POUNDERS steps accept `termination=None`;
    Lennard-Jones PME terms and directed-graph terms without a cutoff are refused
    at preparation; rational spectral axes refuse arbitrary-point synthesis;
    finite-density domains require a temperature pair; dense conic sensitivity
    refuses sparse tangents; GPR refuses envelope-free current sources; affine
    enforcement refuses cross-field point jets without a certified lifting;
    Pennes thermal and cardiovascular high-order geometry refuse unsupported
    meshes and elements with their contract errors; NPZ archive export refuses a
    payload named `allow_pickle`; adaptive boundary targets refuse combined
    fields without self-correction; cardiovascular supports request the
    displacement value; implicit-curve evidence stores the projection evidence;
    Gmsh surface and non-semantic volume runs bind their zones before auditing;
    projected semismooth VI steps use the prepared Jacobian coordinates;
    Fresnel axes without quadrature weights use the grid-point measure;
    two-site tensor-network gates refuse scalars with the shape error;
    battery reference consensus reports missing uncertainty coverage; and
    strand-displacement workbooks skip rows without sample cells.
- Canonical identifier validation raises `TypeError` for a value that is not a
  string and keeps `ValueError` for empty or whitespace-padded strings. This
  applies to every constructor that validates identifiers through the shared
  identifier contract, including admissibility headers, discrete field views,
  finite-volume geometry protocols, facet adjacency, BEM array archives, privacy
  definitions, and qualification runtime identities.
- `ChemicalComponentCatalog` raises `TypeError` for non-integer `charges`,
  matching `element_composition`; the charge shape is still checked first.
- `VortexFlexibleCouplingPlan.step` no longer passes the unsupported `t0`/`t1`
  keywords to `SecondOrderDifferentialProblem`, which made every flexible
  structural step raise `TypeError`; the two-node `TimeGrid` remains the sole
  owner of the step interval.
- `PreparedScalarFastProvider3D.as_linear_operator` no longer passes the
  unsupported `adjoint_action` keyword to `FunctionLinearOperator`, which made the
  conversion raise `TypeError`; the adjoint is derived from the transpose action
  and the space pairings.
- Polynomial eigensolves over `BlockSpace`, `DualSpace`, `TensorProductSpace`,
  and `AxisArraySpace` sources no longer fail with `AttributeError`: residual
  norms use the space's own `inner` instead of a `pairing` that only array and
  PyTree spaces carry.
- IGA `prepare_tensor_transfer` no longer raises `AttributeError` on every call;
  it reads the stencil's `indices`.
- `DifferentialAlgebraicSystem.trial_valid` passes JAX arrays for time, state,
  and state rate to the `DAETrialValidity` callback, as its contract declares,
  also when time is a Python scalar.
- Quantum Hall `charge_gap` no longer raises `AttributeError`; it reads each
  `HaldaneSpherePlan`'s `twice_monopole_flux`.
- Ensemble reweighting reports the non-finite-whitening dual objective as a JAX
  array of the dual dtype instead of the Python float `inf`.
- Restored packaged standalone CMake build/install contracts for the Omega_h,
  TIOGA, and VoroCrust bridges, including exact external revision reporting and
  usable installed runtime linkage; corrected TIOGA's provider license metadata.
- Reduced ROM evaluations now compute QoIs from the reduced state and declared
  QoI vector instead of copying a supplied truth QoI into the ROM result.
- Acausal structural matching now prefers assignments that avoid unnecessary
  differentiation, preserving index-one physical flow/state equations instead of
  differentiating algebraic connections selected by lexical matching.
- Native Krylov norm evaluation now preserves finite reverse derivatives through
  zero happy-breakdown residuals without perturbing positive norms.
- OpenMM import preserves multiple Fourier components on each unique topological
  torsion using native series potentials, including native serialization and
  OpenMM energy/force round-trip export.
- Atomistic wrapped/unwrapped coordinate contexts retain bonded force and curvature
  derivatives instead of freezing supplied coordinate representations.
- Pairing-aware SVD uses operator-norm backward-error certification, avoiding false
  failures on numerically accurate null singular modes without relaxing tolerances.
- Implicit BP removes the fixed inner linear absolute-tolerance floor so tighter
  requested nonlinear convergence can be attained with native failure evidence.
- Native implicit DAE stages and bordered event roots now solve in increment
  coordinates, preserving small Newton corrections and accurately solved rates
  on large physical state offsets across fixed/adaptive execution and replay.
  Adaptive stage stopping is capped by the outer residual and constraint
  certificates, and higher-order steps preserve BDF ratio bounds without
  stranding order-one tails at output boundaries.
- Circuit ECM ledgers use nonuniform piecewise-quadratic saved-sample quadrature
  without crossing held-current jumps. Adaptive circuit execution is restored
  without weakening scientific acceptance limits.
- Real-coordinate Diffrax execution packs structured PyTree vector-field outputs
  before entering the array backend instead of coercing the public state container.
- Neo-Hookean finite-element forms now derive their residual from cell energy
  and support explicit two-dimensional plane strain as well as three-dimensional
  kinematics.
- Causal interval clustering now uses the Jacobian of the original reference
  coordinate, and zero-duration convolution and Caputo evaluations return exact
  zeros without evaluating singular kernels.
- Spectral, cochain, point-cloud, Maxwell, finite-volume, Clifford, and entropy
  contracts now preserve numeric identity and dtype, validate selectors and evidence,
  use exact Hodge pairings, apply directional CPML forcing, and fail closed when an
  advertised decomposition or eigenproblem is unsupported.
- Open-system solvers now enforce complete positivity and physical process evidence,
  preserve tensor precision and canonical gauges, process every event up to explicit
  capacity, align comparison time grids, propagate truncation failures, and mint
  verified campaigns only through provenance-bound artifact reproduction.
- Conic projections and sensitivities now classify canonical bounds, respect
  materialization budgets, avoid overflow in symmetric/fixed-bound arithmetic, and
  robustly handle low-precision PSD, exponential, and power-cone edge cases through
  the Phydrax linear-algebra substrate.
- Classification now preserves scalar and batch axes, validates vocabularies, labels,
  focal policies, masks, and operator semantics, excludes zero-support observations,
  and uses stable ordinal tails and positive-class binary overlap.
- Layer-potential QBX/FMM paths now use target normals and declared source reference
  triangles, share polynomial density reconstruction, propagate quadrature failures,
  report bounded omitted tails, bind source provenance, and route dense solves through
  `phydrax.linalg`. Bounded GP MAP maps avoid overflow, use disjoint design streams,
  and report source-bound, correctly normalized benchmark timings.
- Incompressible spectral workflows now bind every callable identity, preflight
  Hermitian-coordinate, recurrence, and channel-factor resources, compose reflected
  translations correctly, preserve linear-algebra precision, certify autonomous-flow
  neutral multipliers, latch bounded-observer failures, and verify spectral artifact
  content fingerprints on read.

- Masked BSDE and deep-splitting losses now sanitize inactive residuals before
  nonlinear reductions, Flower sanitizes masked source and normalization state,
  and ragged-series pooling selects inactive latent values before reduction.
- 3D tetrahedral metric adaptation now has separate serial-reference and
  device-candidate routes. The device route evaluates full SPD edge metrics,
  orders conflict-free split cavities deterministically, resolves exact child
  predicates on the owning host before mutation, and rolls back rejected
  provisional edits with route evidence.
- Supported batched interval jaxprs now lower to the native meshcore executor,
  including polynomial, trigonometric, square-root, and derivative programs.
  Explicit native selection refuses unsupported primitives; auto execution
  retains the independent host enclosure interpreter for unsupported graphs.
- Material-map field dispatch now selects material content, Eulerian overlap,
  nested/Piola, and nonconservative actions per accepted field. Multi-edit
  material chains use a reusable exponent-scaled sparse action and explicit
  policy-bounded CSR views; exact rational coordinate lifts and mapped remap
  evidence retain their parent and coverage witnesses.

- Mesh adaptation now carries analytic implicit zero-set, trimmed-surface
  patch/coedge, and mapped-reference root identities through source-kind
  association transfers. Disjoint namespaces compose without conflating source
  IDs, and normalized implicit sources retain the authoring profile required to
  verify target boundary classes.
