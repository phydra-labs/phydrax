# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for TGS stepping, whitened Schur PGS, PCM, multi-DOF laws, and tendons."""

from __future__ import annotations

from typing import assert_type

from jax import Array

from phydrax.applications.contact import (
    ArticulatedContactSource,
    ArticulatedPassOrder,
    compute_active_slab_scales,
    ConstrainedMassWhitenedContactResponse,
    ContactManifoldState,
    GeometricPCMReductionPolicy,
    GeometricPCMUpdateResult,
    PGSStageSchedule,
    PreparedTGSArticulatedStep,
    TemporalGaussSeidelPolicy,
    TGSArticulatedStepResult,
    TongeActiveSlabPolicy,
    update_geometric_pcm_manifold,
)
from phydrax.applications.robotics import FixedBodyRoutePlan
from phydrax.discretization.particle import (
    AngularLimitKind,
    ConstrainedMassWhitenedRows,
    D6JointLimitPlan,
    DriveEnvelopeClampResult,
    FixedTendonPlan,
    JointDrivePerformanceEnvelope,
    MassWhitenedRows,
    MimicCouplingBoxRows,
    MimicJointCouplingPlan,
    MultiDOFDriveBoxRows,
    MultiDOFDriveKind,
    MultiDOFJointDrivePlan,
    MultiDOFJointLimitRows,
    prepare_mimic_coupling_rows,
    PreparedBilateralConstraints,
    PreparedD6JointLimits,
    PreparedFixedTendon,
    PreparedLiftedJointCoordinates,
    PreparedMultiDOFJointDrives,
    PreparedReducedArticulation,
    PreparedSparseArticulatedMass,
    PreparedSpatialTendon,
    PreparedSwingConeLimits,
    PreparedSwingPyramidLimits,
    SpatialTendonPlan,
    SwingConeLimitPlan,
    SwingPyramidLimitPlan,
    TendonConstraintRows,
    TendonWrapPlan,
    whiten_bilateral_schur_rows,
)


def tgs_whitened_pgs_and_pcm_contracts(
    articulation: PreparedReducedArticulation,
    coordinates: PreparedLiftedJointCoordinates,
    source: ArticulatedContactSource,
    sparse_mass: PreparedSparseArticulatedMass,
    bilateral: PreparedBilateralConstraints,
    rows: MassWhitenedRows,
    mimics: MimicJointCouplingPlan,
    manifold_state: ContactManifoldState,
    arr: Array,
    mask: Array,
) -> None:
    slab_policy = TongeActiveSlabPolicy(enable_dynamic_mass_splitting=True, max_slabs=8)
    assert_type(slab_policy, TongeActiveSlabPolicy)

    schedule = PGSStageSchedule.articulation_contact_last(4, 8)
    assert_type(schedule, PGSStageSchedule)
    assert_type(compute_active_slab_scales(arr, arr, mask, max_slabs=8), Array)

    tgs_policy = TemporalGaussSeidelPolicy(
        substeps=6,
        velocity_iterations=2,
        enable_speculative_ccd=True,
        enable_bounce_lookahead=True,
        pass_order="articulation-contact-last",
        active_slab_policy=slab_policy,
    )
    assert_type(tgs_policy, TemporalGaussSeidelPolicy)
    assert_type(tgs_policy.pass_order, ArticulatedPassOrder)

    tgs_step = PreparedTGSArticulatedStep(articulation, coordinates, tgs_policy)
    assert_type(tgs_step, PreparedTGSArticulatedStep)
    step_result = tgs_step.step(source, arr, arr, arr)
    assert_type(step_result, TGSArticulatedStepResult)

    constrained_rows = whiten_bilateral_schur_rows(rows, bilateral)
    assert_type(constrained_rows, ConstrainedMassWhitenedRows)
    constrained_response = ConstrainedMassWhitenedContactResponse(constrained_rows)
    assert_type(constrained_response, ConstrainedMassWhitenedContactResponse)
    assert_type(constrained_response.diagonal_blocks(), Array)

    mimic_rows = prepare_mimic_coupling_rows(articulation, sparse_mass, mimics, arr, arr)
    assert_type(mimic_rows, MimicCouplingBoxRows)

    pcm_policy = GeometricPCMReductionPolicy(
        drift_eviction_factor=1.0,
        normal_cluster_cos=0.95,
        max_clusters=4,
        max_points_per_cluster=4,
    )
    assert_type(pcm_policy, GeometricPCMReductionPolicy)
    pcm_result = update_geometric_pcm_manifold(
        manifold_state,
        arr,
        arr,
        arr,
        mask,
        arr,
        arr,
        arr,
        policy=pcm_policy,
    )
    assert_type(pcm_result, GeometricPCMUpdateResult)

    # Deliberate static contract rejections.
    TemporalGaussSeidelPolicy(pass_order="invalid-order")  # ty: ignore[invalid-argument-type]
    TemporalGaussSeidelPolicy(active_slab_policy=pcm_policy)  # ty: ignore[invalid-argument-type]
    PreparedTGSArticulatedStep(articulation, coordinates, slab_policy)  # ty: ignore[invalid-argument-type]
    ConstrainedMassWhitenedContactResponse(rows)  # ty: ignore[invalid-argument-type]
    update_geometric_pcm_manifold(
        manifold_state,
        arr,
        arr,
        arr,
        mask,
        arr,
        arr,
        arr,
        policy=slab_policy,  # ty: ignore[invalid-argument-type]
    )


def multidof_laws_and_tendon_contracts(
    articulation: PreparedReducedArticulation,
    sparse_mass: PreparedSparseArticulatedMass,
    route_plan: FixedBodyRoutePlan,
    joint_ids: Array,
    arr: Array,
) -> None:
    cone_plan = SwingConeLimitPlan(joint_ids, arr, arr)
    assert_type(cone_plan, SwingConeLimitPlan)
    prepared_cone = cone_plan.prepare(articulation)
    assert_type(prepared_cone, PreparedSwingConeLimits)
    assert_type(prepared_cone.evaluate(arr), MultiDOFJointLimitRows)

    pyramid_plan = SwingPyramidLimitPlan(joint_ids, arr, arr, arr, arr)
    assert_type(pyramid_plan, SwingPyramidLimitPlan)
    prepared_pyramid = pyramid_plan.prepare(articulation)
    assert_type(prepared_pyramid, PreparedSwingPyramidLimits)
    assert_type(prepared_pyramid.evaluate(arr), MultiDOFJointLimitRows)

    d6_plan = D6JointLimitPlan(
        joint_ids,
        linear_lower=arr,
        linear_upper=arr,
        angular_limit_kind="swing-cone",
        swing_y_limit=arr,
        swing_z_limit=arr,
    )
    assert_type(d6_plan, D6JointLimitPlan)
    assert_type(d6_plan.angular_limit_kind, AngularLimitKind)
    prepared_d6 = d6_plan.prepare(articulation)
    assert_type(prepared_d6, PreparedD6JointLimits)
    assert_type(prepared_d6.evaluate(arr), MultiDOFJointLimitRows)

    envelope = JointDrivePerformanceEnvelope(
        max_effort=25.0,
        max_actuator_velocity=8.0,
        velocity_dependent_resistance=0.2,
        speed_effort_gradient=1.5,
    )
    assert_type(envelope, JointDrivePerformanceEnvelope)
    assert_type(
        envelope.clamp_impulse(arr, arr, arr, arr, arr),
        DriveEnvelopeClampResult,
    )

    drive_plan = MultiDOFJointDrivePlan(
        joint_ids,
        angular_stiffness=120.0,
        angular_damping=8.0,
        drive_kind="slerp",
        mode="box-constrained",
        performance_envelope=envelope,
    )
    assert_type(drive_plan, MultiDOFJointDrivePlan)
    assert_type(drive_plan.drive_kind, MultiDOFDriveKind)
    prepared_drive = drive_plan.prepare(articulation)
    assert_type(prepared_drive, PreparedMultiDOFJointDrives)
    assert_type(
        prepared_drive.box_constraint_rows(arr, arr, arr),
        MultiDOFDriveBoxRows,
    )

    fixed_tendon = FixedTendonPlan([0, 2], joint_ids, arr, stiffness=80.0)
    assert_type(fixed_tendon, FixedTendonPlan)
    prepared_fixed = fixed_tendon.prepare(articulation)
    assert_type(prepared_fixed, PreparedFixedTendon)
    assert_type(prepared_fixed.whiten(sparse_mass), MassWhitenedRows)
    assert_type(
        prepared_fixed.constraint_rows(arr, arr, arr, sparse_mass),
        TendonConstraintRows,
    )

    wraps = TendonWrapPlan([0], [1], ["sphere"], arr, arr)
    spatial_tendon = SpatialTendonPlan(route_plan, wraps=wraps, stiffness=60.0)
    assert_type(spatial_tendon, SpatialTendonPlan)
    prepared_spatial = spatial_tendon.prepare(articulation, arr)
    assert_type(prepared_spatial, PreparedSpatialTendon)
    assert_type(
        prepared_spatial.constraint_rows(arr, arr, arr, sparse_mass),
        TendonConstraintRows,
    )

    # Deliberate static contract rejections.
    D6JointLimitPlan(joint_ids, angular_limit_kind="ellipsoid")  # ty: ignore[invalid-argument-type]
    MultiDOFJointDrivePlan(joint_ids, drive_kind="euler")  # ty: ignore[invalid-argument-type]
    MultiDOFJointDrivePlan(joint_ids, performance_envelope=cone_plan)  # ty: ignore[invalid-argument-type]
    SpatialTendonPlan(fixed_tendon)  # ty: ignore[invalid-argument-type]
    TendonWrapPlan([0], [1], ["capsule"], arr, arr)  # ty: ignore[invalid-argument-type]
