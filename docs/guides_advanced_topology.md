# Advanced computational topology

This guide extends the exact finite-complex substrate with maps, derived algebra,
field topology, metric class frames, temporal diagnostics, and certification-aware
geometry and dynamics.

## Functorial topology

`CellularChainMap` uses column chains and validates
`boundary_target @ F == F @ boundary_source` exactly over the integers. A
`CellularPairMap` additionally proves that the relative subcomplex maps into the
target relative subcomplex and constructs the quotient map. `FilteredCellularChainMap`
adds an explicit nonnegative filtration shift.

Induced homology and cohomology coordinates require named cycle/cocycle bases.
Cohomology is contravariant; its coordinate matrix is not generally the transpose of
the homology matrix. Mapping-cone acyclicity is always qualified by its coefficient
field.

## Field topology and extended persistence

`FieldTopologyPlan` binds one compact complex, explicit cell-vertex support, threshold
axis, coefficient field, and lower/superlevel convention. A snapshot is exact for the
declared finite filtration. A series requires one fixed topology and compact layout;
changing meshes require exact maps rather than a vineyard label.

`compute_extended_persistence` builds one finite sublevel-to-relative module and
decomposes its induced maps. It returns ordinary, relative, extended-positive, and
extended-negative components separately. Components retain raw node and field
coordinates; plotting conventions remain downstream.

## Diagram calculus

Packed diagrams support Betti curves, total persistence, and persistence images in
JAX. A frozen pairing exposes local endpoint derivatives only while the complete order
remains valid.

Persistence-specific Wasserstein assignment augments each diagram with its own
diagonal copies and uses the native certified Hungarian solver. Bottleneck distance
uses thresholded perfect matching; it is not a Hungarian sum-cost objective. Essential
bars only match compatible essential bars.

`FrozenTopologyTerm` evaluates a scalar model field on declared vertex points, pushes
it through a prepared star filtration, and returns ordering validity and margin in its
term diagnostics. Pairing refresh remains an outer host operation.

## Scalable and temporal paths

`compute_persistent_cohomology` returns the field-equivalent interval decomposition
and exact terminal cocycles. `compute_h0_persistence_union_find` is the specialized H0
path. `cancel_unit_pair` performs exact integral elementary cancellation and validates
the resulting chain complex. Structured cubical persistence reuses the canonical
`StructuredCochainBridge`; it does not invent a foreign cube indexing scheme.

A vineyard is a fixed-layout sequence of exact persistence snapshots with stable
creator-cell lineage. `compute_zigzag_topology` validates insert/remove closure and
returns exact homology after every operation. It does not mislabel a Betti history as a
full zigzag interval decomposition.

## PDE topology

Exact rational representatives label the free homology classes. A
`HarmonicClassFrame` realizes those labels as metric harmonic cochains and normalizes
their period matrix. `HarmonicConstraint` declares prescribed, free, gauge, or
deflated period policy; the topology layer never chooses the physical policy.

`HodgeSubspaceTracking` compares common-space metric projectors and principal angles.
Different meshes must first be transferred to one declared common complex and metric.

## Integral homology

Integral homology uses chain-compatible Smith transformations: incoming boundaries
are expressed in an exact kernel basis before torsion invariant factors are computed.
It never infers torsion from selected finite fields.

## Integral cellular cohomology with twisted restrictions

Give `compute_integral_sheaf_cohomology` a `CellComplexTopology`, a rank for
each cell slot, and one `IntegralSheafRestriction(upper_degree, slot, matrix)`
per active attaching occurrence. The input matrices map lower to upper stalk
bases and are unmodded integers. The cochain differential applies each
occurrence's sign before adding repeated attachments. Inactive routes and cells
do not contribute.

On the one-vertex circle, the edge has two attaching occurrences with signs
`-1` and `+1`. With rank-one stalks and both restrictions equal to `1`, the
coboundary vanishes and both `H⁰` and `H¹` are `ℤ`. Replacing the second
restriction by `-1` gives sign monodromy. The signed coboundary is `[-2]`,
so `H⁰ = 0` and `H¹ = ℤ/2`. The cocycle `1` in the edge's original fiber
coordinate is not a coboundary; its double is the coboundary of `-1` in the
vertex's fiber coordinate. `examples/advanced_topology.py` constructs this case.

Each degree returns coordinates `(cell_id, fiber_index)`, free generators first,
and torsion generators in invariant-factor order. A finite-order cocycle includes
its exact order and a preimage of its multiple in the preceding degree's
coordinates. `verify_integral_sheaf_cohomology` replays the unimodular transforms
and checks the result against the original occurrences, including restrictions
that cancel in the assembled map. Nonzero consecutive composition or resource
refusal gives no mathematical claim.

This host calculation is for the declared finite cellular system of **free**
integral stalks. It does not cover arbitrary finite-site descent or torsion
stalks, and does not assume that all cellular systems are locally constant.
It neither lifts a reduced `CellularSheaf` over a prime field nor uses
`phydrax.exterior.CoefficientSystem`'s numerical twisted Laplacian.

## Certified claims

`CertifiedImplicitCover` consumes externally established interval value and gradient
bounds. `CertifiedImplicitTopology` binds those bounds to a finite topology and an
explicit theorem identifier. Failure to establish regularity leaves certification
false.

`CellMapEnclosure` is an outer multivalued cell map with a declared index pair.
`compute_conley_homology_index` computes relative homology only after isolation
evidence succeeds. For discrete maps this is the homology index; a full Conley index
map additionally requires an induced index endomorphism.

## Bounded advanced families

Point-cloud preparation now constructs canonical face-closed Vietoris--Rips,
Cech, and alpha complexes under explicit dimension/simplex/predicate capacities;
ambiguous distance, enclosing-ball, or empty-circumsphere predicates fail.
`FinitePersistenceModule` provides finite-poset Hilbert dimensions, declared rank
queries, presentations, and fibered one-parameter diagrams. It deliberately has
no multiparameter barcode field. `compute_zigzag_intervals` performs exact
finite-field type-A interval decomposition for mixed forward/backward maps and
checks reconstruction of every node dimension and adjacent-map rank.

Cup products require an explicit `CellDiagonalApproximation`. `CellularSheaf` requires
every stalk and restriction map. `FilteredChainComplex`/`FilteredBicomplex`
validate boundary-square/anticommutation before finite
`SpectralSequenceResult` pages are formed. Convergence and unresolved extension
evidence remain explicit.

The exterior cutover supplies real canonical builders:
`alexander_whitney_diagonal(topology, support)` for face-closed simplices and
`serre_diagonal(cubical)` for product cells. `cup_product` requires both operand
topology ids and reduces each multiplication mod p before int64 scatter.
`CellularSheaf` restrictions bind each incidence occurrence, so repeated faces
on a one-vertex circle do not overwrite one another.

Numerical spectra, cohomology checks and harmonic period frames belong to
`phydrax.exterior`, with native linalg eigen/solve evidence and exact topology
generators. Metric pairing never changes the exact combinatorial identity.

