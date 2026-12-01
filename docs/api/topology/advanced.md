# Advanced topology

## Exact matrices and maps

::: phydrax.topology.ExactIntegerCOO

::: phydrax.topology.ExactChainComplex

::: phydrax.topology.CellularChainMap

::: phydrax.topology.CellularPairMap

::: phydrax.topology.FilteredCellularChainMap

::: phydrax.topology.CellularChainContraction

::: phydrax.topology.compute_induced_topology_map

::: phydrax.topology.compute_mapping_cone_homology

## Field and extended persistence

::: phydrax.topology.FieldTopologyPlan

::: phydrax.topology.FieldTopologySnapshot

::: phydrax.topology.FieldTopologySeries

::: phydrax.topology.compute_extended_persistence

::: phydrax.topology.PersistentCohomologyResult

## Features and distances

::: phydrax.topology.PersistenceFeaturePolicy

::: phydrax.topology.persistence_image

::: phydrax.topology.diagram_wasserstein_distance

::: phydrax.topology.diagram_bottleneck_distance

::: phydrax.terms.FrozenTopologyTerm

::: phydrax.uq.TopologyEnsembleSummary

## Reduction and temporal topology

::: phydrax.topology.cancel_unit_pair

::: phydrax.topology.compute_structured_cubical_persistence

::: phydrax.topology.compute_vineyard

::: phydrax.topology.compute_zigzag_topology

## PDE, geometry, and dynamics

::: phydrax.topology.compute_rational_homology_basis

::: phydrax.exterior.HarmonicClassFrame

::: phydrax.solver.HarmonicConstraint

::: phydrax.exterior.HodgeSubspaceTracking

::: phydrax.topology.MergeTree

::: phydrax.topology.compute_cell_local_homology

::: phydrax.geometry.CertifiedImplicitCover

::: phydrax.dynamics.CellMapEnclosure

::: phydrax.dynamics.compute_conley_homology_index

## Integral homology

::: phydrax.topology.IntegralHomologyResult

::: phydrax.topology.compute_integral_homology

## Integral cellular cohomology

Restrictions over `ℤ` map lower to upper free stalks and are addressed by
incidence degree and active occurrence slot, not by cell pair. For the signed
one-vertex circle with incidence signs `(-1, +1)` and restrictions `(1, -1)`,
the degree-one class of `1` has order two: its double is the coboundary of `-1`
in degree zero. The replay API verifies exact order from the Smith quotient
coordinates as well as the original-coordinate identities.

This finite cellular computation is distinct from arbitrary site descent,
prime-field `CellularSheaf`, and the numerical twisted Laplacian modeled by
`phydrax.exterior.CoefficientSystem`. Invalid compositions and resource refusals
do not produce cohomology results.

::: phydrax.topology.IntegralSheafRestriction

::: phydrax.topology.IntegralSheafGenerator

::: phydrax.topology.IntegralSheafCohomologyDegree

::: phydrax.topology.IntegralSheafCohomologyResult

::: phydrax.topology.compute_integral_sheaf_cohomology

::: phydrax.topology.verify_integral_sheaf_cohomology

## Exact cochain products

`alexander_whitney_diagonal(topology, support, /)` and
`serre_diagonal(cubical, /)` construct canonical oriented diagonals for simplicial
and tensor-product cell complexes. Repeated periodic attaching occurrences retain
their multiplicity. `cup_product` requires both operand topology identities to
match the diagonal and reduces every product mod p before int64 accumulation.
Sheaf restrictions are keyed by incidence occurrence, not only cell pair.

::: phydrax.topology.alexander_whitney_diagonal

::: phydrax.topology.serre_diagonal
