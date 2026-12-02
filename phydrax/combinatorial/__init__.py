#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from ._assignment import AssignmentDecision, BipartiteAssignmentSpace, HungarianAssignment
from ._blackbox import (
    blackbox_solution,
    BlackboxInterpolation,
    BlackboxPullbackResult,
    estimate_blackbox_pullback,
)
from ._capacitated_auction import (
    CapacitatedAssignmentDecision,
    CapacitatedAssignmentSpace,
    CapacitatedAuction,
    CapacitatedAuctionEvidence,
    CapacitatedAuctionPlan,
    CapacitatedAuctionResult,
    EpsilonScale,
    PreparedCapacitatedAuction,
)
from ._cardinality import (
    CardinalityDecision,
    CardinalitySpace,
    StableCardinalityOracle,
)
from ._contiguous_partition import (
    ContiguousPartitionDecision,
    ContiguousPartitionSpace,
    ExactContiguousPartition,
    HybridRidingPeaks,
)
from ._explicit import ExhaustiveLinearOracle, ExplicitDecision, ExplicitDecisionSpace
from ._method import (
    AbstractBoundableLinearCombinatorialMethod,
    AbstractLinearCombinatorialMethod,
    CombinatorialPlan,
    plan_combinatorial,
    solve_combinatorial,
    solve_restricted_combinatorial,
)
from ._min_cost_flow import (
    CapacitatedFlowSpace,
    CycleCancelingMinCostFlow,
    FlowDecision,
)
from ._orthogonality_pairing import (
    EntityDim,
    IncrementalGramState,
    initialize_incremental_gram,
    OrthogonalityPairingPlan,
    OrthogonalityPairingResult,
    OrthogonalityScoringMode,
    PackedGramDim,
    unpack_gram_matrix,
    update_dirty_rows,
)
from ._problem import AbstractCombinatorialSpace, LinearCombinatorialProblem
from ._relaxation import (
    PerturbationEstimatorKind,
    PerturbationNoiseKind,
    perturbed_combinatorial_solution,
    PerturbedCombinatorialPolicy,
    SinkhornAssignmentPlan,
    SinkhornAssignmentResult,
    SinkhornDifferentiationMode,
    solve_sinkhorn_assignment,
)
from ._restriction import (
    AbstractBoundableCombinatorialSpace,
    audit_combinatorial_restriction,
    BoundedCombinatorialExecution,
    CombinatorialFeatureRestriction,
)
from ._set_packing import (
    BranchAndBoundSetPacking,
    GreedySetPacking,
    SetPackingDecision,
    SetPackingSpace,
)
from ._shortest_path import DAGShortestPath, PathDecision, ShortestPathSpace
from ._shortest_path_field import (
    ShortestPathFieldMethod,
    ShortestPathFieldPlan,
    ShortestPathFieldResult,
    ShortestPathFieldStatus,
)
from ._types import (
    combinatorial_status_message,
    CombinatorialCertificate,
    CombinatorialCertification,
    CombinatorialFeasibility,
    CombinatorialMethodCapabilities,
    CombinatorialProvenance,
    CombinatorialResult,
    CombinatorialStatus,
)


__all__ = [
    "AbstractBoundableCombinatorialSpace",
    "AbstractBoundableLinearCombinatorialMethod",
    "AbstractCombinatorialSpace",
    "AbstractLinearCombinatorialMethod",
    "AssignmentDecision",
    "BipartiteAssignmentSpace",
    "BranchAndBoundSetPacking",
    "BlackboxInterpolation",
    "BoundedCombinatorialExecution",
    "BlackboxPullbackResult",
    "CapacitatedAssignmentDecision",
    "CapacitatedAssignmentSpace",
    "CapacitatedAuction",
    "CapacitatedAuctionEvidence",
    "CapacitatedAuctionPlan",
    "CapacitatedAuctionResult",
    "CapacitatedFlowSpace",
    "ExhaustiveLinearOracle",
    "ExplicitDecision",
    "ExplicitDecisionSpace",
    "EpsilonScale",
    "CardinalityDecision",
    "CardinalitySpace",
    "CycleCancelingMinCostFlow",
    "StableCardinalityOracle",
    "FlowDecision",
    "GreedySetPacking",
    "HungarianAssignment",
    "DAGShortestPath",
    "PathDecision",
    "ShortestPathSpace",
    "ShortestPathFieldMethod",
    "ShortestPathFieldPlan",
    "ShortestPathFieldResult",
    "ShortestPathFieldStatus",
    "SetPackingDecision",
    "SetPackingSpace",
    "CombinatorialCertificate",
    "CombinatorialCertification",
    "CombinatorialFeasibility",
    "CombinatorialMethodCapabilities",
    "CombinatorialFeatureRestriction",
    "CombinatorialPlan",
    "CombinatorialProvenance",
    "CombinatorialResult",
    "CombinatorialStatus",
    "PreparedCapacitatedAuction",
    "LinearCombinatorialProblem",
    "audit_combinatorial_restriction",
    "blackbox_solution",
    "estimate_blackbox_pullback",
    "combinatorial_status_message",
    "plan_combinatorial",
    "solve_combinatorial",
    "solve_restricted_combinatorial",
    "ContiguousPartitionDecision",
    "ContiguousPartitionSpace",
    "EntityDim",
    "ExactContiguousPartition",
    "HybridRidingPeaks",
    "IncrementalGramState",
    "OrthogonalityPairingPlan",
    "OrthogonalityPairingResult",
    "OrthogonalityScoringMode",
    "PackedGramDim",
    "PerturbationEstimatorKind",
    "PerturbationNoiseKind",
    "PerturbedCombinatorialPolicy",
    "SinkhornAssignmentPlan",
    "SinkhornAssignmentResult",
    "SinkhornDifferentiationMode",
    "initialize_incremental_gram",
    "perturbed_combinatorial_solution",
    "solve_sinkhorn_assignment",
    "unpack_gram_matrix",
    "update_dirty_rows",
]
