#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# ruff: noqa: F401

"""Commercially auditable material-point methods and runtime contracts."""

from ._boundary import PrescribedGridVelocityPlan, PrescribedGridVelocityResult
from ._commercial import (
    MPMClaimOutcome,
    MPMClaimTuple,
    MPMCommercialFailure,
    MPMDerivativeEvidence,
    MPMDerivativeKind,
    MPMEventJournal,
    MPMIntendedUse,
    MPMOperationalStatus,
    MPMReleaseEvidenceBundle,
    MPMReleaseGate,
    MPMReleaseGateEvidence,
    MPMRunProvenance,
    MPMSupportDecision,
    MPMSupportMatrix,
    MPMTopologyJournal,
)
from ._contact import (
    AbstractMPMFrictionPlan,
    MPMGridConstraintResult,
    RigidMPMContactPlan,
    SharpCoulombMPMFrictionPlan,
    SmoothCoulombMPMFrictionPlan,
)
from ._contact_kway import (
    apply_rigid_actor_reactions,
    KWayMPMContactPlan,
    MPMContactGraph,
    MPMKWayContactResult,
    MPMRigidActorState,
)
from ._derivatives import (
    branchwise_gradient,
    generalized_contact_derivative,
    locate_event,
    MPMEventLocalizationResult,
    MPMGradientResult,
    nondifferentiable_result,
    saltation_action,
    smooth_surrogate_gradient,
    stochastic_derivative_estimate,
)
from ._distributed import (
    boundary_halo_mask,
    distributed_global_transaction,
    distributed_p2g_reduce,
    exchange_block_halo,
    exchange_halo_first,
    migrate_particles,
    MPMDistributedEvidence,
    MPMDistributedPlan,
    MPMDistributedTransaction,
    MPMHaloFirstExchangeResult,
    MPMParticleMigration,
    MPMShardCheckpointManifest,
    particle_owners,
)
from ._domain import MPMParticleDomainPlan
from ._dynamics import ExternalMPMAcceleration, PreparedMPMDynamics
from ._execution import (
    deterministic_global_sum,
    fused_contact_projection,
    fused_route_reduction,
    MPMCapacityCertificate,
    MPMDeterminismMode,
    MPMExecutionPlan,
    MPMKernelRealization,
)
from ._fields import (
    MPMMaterialBank,
    MPMMaterialBankEntry,
    MPMMaterialBankState,
    MPMNodalFieldPlan,
)
from ._fracture import (
    CPICCompatibilityState,
    CPICFracturePlan,
    MPMFieldPartitionFracturePlan,
    MPMFractureTopologyState,
)
from ._geometry import MPMGeometryKind, MPMGeometryPlan
from ._geotech_workflows import (
    AdhesiveMPMContactPlan,
    AdhesiveMPMContactResult,
    BasalFrictionField,
    CundallDynamicRelaxationPlan,
    CundallRelaxationResult,
    geostatic_k0_state,
    GeostaticK0State,
    KelvinVoigtBoundaryPlan,
    KelvinVoigtBoundaryResult,
    MaterialInducedBoundaryFrictionPlan,
    MovingWindowGridOffsetPlan,
    MovingWindowGridState,
    MovingWindowUpdateResult,
    StagedConstructionResult,
    StagedExcavationConstructionPlan,
)
from ._lifecycle_amr import (
    MPMAMRPlan,
    MPMAMRTopologyJournal,
    MPMCapacityBucketPlan,
    MPMLifecycleEvidence,
    MPMLifecycleResult,
    MPMLifecycleState,
    MPMPageTablePlan,
    MPMPageTableState,
    MPMParticleLifecyclePlan,
)
from ._loads import (
    LysmerKuhlemeyerDashpot,
    MPMBoundaryLoadResult,
    MPMBoundaryState,
    MPMDashpotResult,
    PreparedMPMBoundaryLoad,
)
from ._method import ExplicitMPMMethodPlan, MPMResourcePolicy
from ._moments_native import (
    block_arena_scatter,
    compute_block_bucket_keys,
    streaming_moments,
)
from ._multifield_dynamics import multifield_step_detailed
from ._qualification_commercial import (
    assess_release,
    MPMCommercialProfile,
    MPMCommercialProfileKind,
    MPMIndependentReview,
    MPMReleaseAssessment,
    MPMStandardsTrace,
    MPMStandardsTraceabilityMatrix,
)
from ._rigid_coupling import (
    PreparedRigidMPMCoupling,
    RigidMPMConstraintPayload,
    RigidMPMCouplingEvaluation,
    RigidMPMCouplingMode,
    RigidMPMCouplingPlan,
    RigidMPMCouplingState,
    RigidMPMCouplingStepResult,
    RigidMPMRouteCacheCertificate,
)
from ._schedule import (
    AbstractExplicitMPMSchedule,
    AffineMUSLMPMSchedule,
    FusedG2P2GMPMSchedule,
    FusedG2P2GResult,
    MUSLMPMSchedule,
    PostAdvectionMUSLMPMSchedule,
    USFMPMSchedule,
    USLMPMSchedule,
)
from ._spatial_dem_coupling import (
    SpatialMPMDEMCandidatePairs,
    SpatialMPMDEMContactHistory,
    SpatialMPMDEMCouplingPlan,
    SpatialMPMDEMEvaluation,
    SpatialMPMDEMSubcycleResult,
)
from ._storage import (
    AbstractMPMNodalStoragePlan,
    BlockSparseMPMNodalStoragePlan,
    BlockSparseMPMStorageState,
    BoxFaceBoundaryKind,
    DenseMPMNodalStoragePlan,
    SparseBoxBoundaryPlan,
)
from ._total_lagrangian import (
    ExternalTLMPMAcceleration,
    PreparedTotalLagrangianMPM,
    PreparedTotalLagrangianResidual,
    singular_value_cfl,
    TotalLagrangianConservationLedger,
    TotalLagrangianMPMPlan,
    TotalLagrangianMPMState,
    TotalLagrangianMPMStepResult,
)
from ._transfer import APICGatherResult, build_apic_route_payload, gather_apic
from ._types import (
    MPMDiagnostics,
    MPMEnergyLedger,
    MPMGridState,
    MPMLimitingProcess,
    MPMParticleState,
    MPMPredictorResult,
    MPMPreparationEvidence,
    MPMRejectionReason,
    MPMRunStatus,
    MPMRuntimeState,
    MPMScheduleEvidence,
    MPMStepRestriction,
    MPMStepResult,
    MPMTransferEvidence,
)
from ._velocity_transfer import (
    AbstractMPMAdvectionPlan,
    AbstractMPMVelocityTransferPlan,
    AFLIPTransferPlan,
    APICTransferPlan,
    apply_velocity_transfer,
    ASFLIPTransferPlan,
    FLIPTransferPlan,
    MidpointAdvectionPlan,
    MPMVelocityTransferResult,
    PICAdvectionPlan,
    PICFLIPTransferPlan,
    PICTransferPlan,
    TransferredVelocityAdvectionPlan,
)
from ._volumetric import (
    MPMVolumetricStabilizationKind,
    MPMVolumetricStabilizationPlan,
)


__all__ = [name for name in globals() if not name.startswith("_")]
