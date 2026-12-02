# Copyright © 2026 PHYDRA, Inc. All rights reserved.
"""Native robotics contracts: models, plant/control state, contact and rank evidence."""

from collections.abc import Callable, Mapping
from typing import Any, assert_type

from jax import Array

from phydrax.applications.contact import (
    AbstractFactoredContactResponse,
    AnyContactConeSolverPlan,
    ArticulatedActuationMode,
    ArticulatedContactAdmissibility,
    ArticulatedContactEnergyLedger,
    ArticulatedContactSource,
    ArticulatedContactStepBinding,
    ArticulatedContactStepJVP,
    ArticulatedContactStepPolicy,
    ArticulatedContactStepResult,
    ArticulatedContactStepVJP,
    ArticulatedPassOrder,
    build_coplanar_friction_patches,
    certify_contact_cone_impulse,
    classify_contact_cone_branches,
    contact_cone_fixed_branch_admitted,
    contact_cone_fixed_branch_residual,
    contact_cone_solution_jvp,
    contact_cone_solution_vjp,
    ContactBlockLayout,
    ContactColoringPlan,
    ContactConeBranch,
    ContactConeCertificate,
    ContactConeFixedBranch,
    ContactConeJVP,
    ContactConeProgram,
    ContactConeResult,
    ContactConeTangent,
    ContactConeVJP,
    ContactFrameTransport,
    ContactFrictionPatchPolicy,
    ContactFrictionPatchResult,
    ContactManifoldObservation,
    ContactManifoldPolicy,
    ContactManifoldState,
    ContactManifoldTransition,
    fix_contact_cone_branch,
    kelvin_voigt_contact_compliance,
    MassWhitenedContactResponse,
    MatrixFreePGSContactSolverPlan,
    pgs_whitened_sweep,
    PGSLocalSolverKind,
    PGSSweepOrder,
    prepare_contact_cone_sensitivity,
    PreparedArticulatedContactStep,
    PreparedContactConeSensitivity,
    PreparedTGSArticulatedStep,
    PreparedVelocityArticulatedStep,
    SAPContactSolverPlan,
    SAPRestartMode,
    se3_midpoint_relative_displacement,
    solve_bilateral_block_subproblem,
    solve_box_block_subproblem,
    solve_contact_cone,
    solve_contact_pgs,
    solve_coulomb_2d_disk_subproblem,
    solve_coulomb_3d_block_subproblem,
    solve_elliptic_cone_block_subproblem,
    TemporalGaussSeidelPolicy,
    TGSArticulatedStepResult,
    update_contact_manifold,
    VelocityArticulatedStepResult,
    VelocityLevelArticulatedStepPolicy,
    VelocityLevelArticulatedStepStatus,
    VelocityStepEvidence,
)
from phydrax.applications.robotics import (
    adapt_mujoco_model,
    analyze_rollout_health,
    articulated_workset_signature,
    ArticulatedPlantCommand,
    ArticulatedPlantControlView,
    ArticulatedPlantObservation,
    ArticulatedPlantParameters,
    ArticulatedPlantRefreshResult,
    ArticulatedPlantState,
    ArticulatedPlantStepPolicy,
    ArticulatedPlantStepResult,
    compare_aligned_trajectories,
    DeformableAttachmentFrameBinding,
    diagnose_initial_model_health,
    diagnose_timestep_scaling,
    ElectromechanicalJointMotorPlan,
    ElectromechanicalMotorEvaluation,
    ElectromechanicalMotorStepResult,
    graft_rigid_payload,
    HeterogeneousArticulatedWorksetPlan,
    HeterogeneousWorksetMember,
    HeterogeneousWorksetResetResult,
    HeterogeneousWorksetStepResult,
    InitialModelHealthReport,
    mount_spinner_rotor,
    MujocoJointStopTransformation,
    MujocoMeshCollisionPolicy,
    MujocoModelEvidence,
    MujocoNativeContactTransformation,
    MultiDOFLimitPlan,
    NativeArticulatedPlantPlan,
    NativeRobotModel,
    ovphysx_availability,
    OVPhysXDeviceKind,
    OVPhysXDLPackTransferPolicy,
    OVPhysXOracleAdapter,
    OVPhysXStepEvidence,
    OVPhysXTrajectoryComparison,
    parse_urdf_text,
    pool_execution_signature,
    prepare_articulated_plant,
    PreparedArticulatedLinkPlantPort,
    PreparedArticulatedPlant,
    PreparedElectromechanicalJointMotors,
    PreparedHeterogeneousArticulatedWorkset,
    PreparedNativeRobotModel,
    PreparedPlantContactStep,
    PreparedRobotEnvironment,
    PreparedXPBDDeformablePlantPort,
    RobotAdaptation,
    RobotContactMaterialTable,
    RolloutHealthPolicy,
    RolloutHealthReport,
    SynchronizedStepPolicy,
    TimestepScalingReport,
    URDFCollisionPolicy,
    URDFFormatEvidence,
    URDFMeshCollisionPolicy,
    URDFTransmissionEvidence,
    URDFTransmissionPolicy,
    XPBDSoftPlant,
)
from phydrax.applications.solid_mechanics import PreparedXPBDTetrahedral
from phydrax.backends import BackendAvailability
from phydrax.circuit import CoupledInductancePlan, PreparedCoupledInductance
from phydrax.control import (
    AbstractControlParameterization,
    PlantControlDynamics,
    PlantControlHistory,
    SamplingMPCRealizations,
)
from phydrax.discretization.contact import (
    AdmissiblePathEvidence,
    AdmissiblePathPlan,
    ArticulatedCollisionGeometry,
    ArticulatedContactTrajectory,
    ArticulatedLiftedPath,
    certify_admissible_path,
    ContactCandidateEpoch,
    ContactCapacityWatermarks,
    ContactFeatureCatalogue,
    ContactParticipantScene,
    ContactPathEnclosure,
    ContactPathMidpointBound,
    ContactRouteKeySchema,
    ContactStencilKind,
    ContactStencilLayout,
)
from phydrax.discretization.fem import DeformableAttachmentAnchorSpec
from phydrax.discretization.particle import (
    ActiveBodyMobilityResult,
    ArticulatedInverseMassOperator,
    ArticulatedMassActionResult,
    ArticulatedMassAdjointEvidence,
    ArticulatedMassPolicy,
    ArticulatedMassProductResult,
    ArticulatedSparseTopology,
    ArticulationRootMotion,
    BilateralRecoveryResult,
    BilateralSchurEvidence,
    BilateralSchurPolicy,
    cayley_gyroscopic_velocity_update,
    CayleyGyroscopicResult,
    ConstrainedArticulatedInverseMassOperator,
    D6JointSetPlan,
    D6RotationMode,
    extract_active_body_mobility,
    ImplicitJointDrivePlan,
    JointArmaturePlan,
    JointDriveBoxRows,
    JointDriveMode,
    JointFrictionPlan,
    JointVelocityLimitPlan,
    LiftedJointCoordinateState,
    LiftedJointCoordinateUpdate,
    MassWhitenedRows,
    MimicJointCouplingPlan,
    prepare_articulated_mass,
    prepare_bilateral_constraints,
    prepare_sparse_articulated_mass,
    PreparedArticulatedMass,
    PreparedBilateralConstraints,
    PreparedImplicitJointDrives,
    PreparedJointArmature,
    PreparedJointFriction,
    PreparedJointVelocityLimits,
    PreparedLiftedJointCoordinates,
    PreparedReducedArticulation,
    PreparedRigidJointGraph,
    PreparedSparseArticulatedMass,
    recover_bilateral_impulses,
    reduced_forward_dynamics,
    reduced_joint_reaction_wrenches,
    ReducedArticulationPlan,
    ReducedForwardDynamicsResult,
    RigidBodyGyroscopicMode,
    RigidConstraintDiagnostics,
    RigidConstraintRankAudit,
    RigidConstraintRankEvidence,
    SparseArticulatedInverseMassOperator,
    SwingConeLimitPlan,
    whiten_constraint_rows,
)
from phydrax.dynamics import (
    ControlVectorCodec,
    PlantParameters,
    PlantRuntimeState,
    PlantStateVectorCodec,
    PlantStepContext,
    PlantStepResult,
    TimeGrid,
)
from phydrax.linalg import (
    BlockForestRankCertificate,
    BlockForestTopology,
    certify_block_forest_rank,
    FunctionLinearOperator,
    prepare_block_forest,
    PreparedBlockForest,
    RectangularRankCertificate,
    refresh_block_forest,
)
from phydrax.linalg.svd import SVDSolvePolicy
from phydrax.typing import PRNGKey


def articulated_mass(
    articulation: PreparedReducedArticulation,
    configuration: Array,
    effort: Array,
    efforts: Array,
) -> None:
    mass = prepare_articulated_mass(
        articulation, configuration, policy=ArticulatedMassPolicy(maximum_rhs=8)
    )
    assert_type(mass, PreparedArticulatedMass)
    assert_type(mass.inverse_mass_operator, ArticulatedInverseMassOperator)
    assert_type(mass.is_current(articulation, configuration), Array)
    assert_type(
        mass.apply_inverse(articulation, configuration, efforts, rhs_axis=1),
        ArticulatedMassActionResult,
    )
    assert_type(
        mass.apply_mass(articulation, configuration, effort),
        ArticulatedMassProductResult,
    )
    assert_type(mass.adjoint_evidence(effort, effort), ArticulatedMassAdjointEvidence)
    mass.apply_inverse(articulation, configuration, efforts, rhs_axis="columns")  # ty: ignore[invalid-argument-type]
    ArticulatedMassPolicy(maximum_rhs=8.0)  # ty: ignore[invalid-argument-type]


def native_model(
    model: NativeRobotModel,
    configuration: Array,
    velocity: Array,
    step: Array,
    winding: LiftedJointCoordinateState,
) -> None:
    prepared = model.prepare(maximum_turns=64)
    assert_type(prepared, PreparedNativeRobotModel)
    assert_type(prepared.collision, ArticulatedCollisionGeometry | None)
    assert_type(
        prepared.coordinates.advance(configuration, winding, velocity, step),
        LiftedJointCoordinateUpdate,
    )
    stops = prepared.stops
    if stops is not None:
        assert_type(stops.jacobian_operator(), FunctionLinearOperator)


def source_adaptation(
    urdf: str, compiled: object, materials: RobotContactMaterialTable
) -> NativeRobotModel:
    urdf_adaptation = parse_urdf_text(
        urdf, root_policy="fixed_world", joint_stops="native-unilateral-stops"
    )
    assert_type(urdf_adaptation, RobotAdaptation[URDFFormatEvidence])
    assert_type(urdf_adaptation.evidence, URDFFormatEvidence)
    parse_urdf_text(urdf, root_policy="fixed_world", joint_stops="hard-stops")  # ty: ignore[invalid-argument-type]
    urdf_adaptation.articulation  # ty: ignore[unresolved-attribute]
    mujoco_adaptation = adapt_mujoco_model(
        compiled,
        contact=MujocoNativeContactTransformation(
            materials, "declared native hard contact", default_material_id=0
        ),
        joint_stops=MujocoJointStopTransformation("declared native hard stops"),
    )
    assert_type(mujoco_adaptation, RobotAdaptation[MujocoModelEvidence])
    assert_type(mujoco_adaptation.evidence, MujocoModelEvidence)
    MujocoJointStopTransformation()  # ty: ignore[missing-argument]
    return mujoco_adaptation.model


def native_plant(
    model: PreparedNativeRobotModel,
    policy: ArticulatedContactStepPolicy,
    gravity: Array,
    command: Array,
    context: PlantStepContext,
    state: PlantRuntimeState,
) -> PreparedArticulatedPlant:
    plan = NativeArticulatedPlantPlan(
        policy,
        gravity=gravity,
        actuation_mode=ArticulatedActuationMode.MAPPED_MOTORS,
        case_ndim=1,
    )
    NativeArticulatedPlantPlan(policy, gravity=gravity, actuation_mode="mapped-motors")  # ty: ignore[invalid-argument-type]
    NativeArticulatedPlantPlan(
        policy,
        gravity=gravity,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
        search_backend="bvh",  # ty: ignore[invalid-argument-type]
    )
    plant = prepare_articulated_plant(model, plan)
    assert_type(plant, PreparedArticulatedPlant)
    assert_type(plant.actuation_mode, ArticulatedActuationMode)
    parameters = plant.bind_parameters()
    assert_type(parameters, PlantParameters)
    assert_type(
        plant.step(context, state, ArticulatedPlantCommand(command), parameters),
        PlantStepResult,
    )
    assert_type(plant.observe(state), ArticulatedPlantObservation)
    assert_type(plant.refresh(state), ArticulatedPlantRefreshResult)
    assert_type(plant.control_view(state), ArticulatedPlantControlView)
    return plant


def complete_state_control(
    plant: PreparedArticulatedPlant,
    states: PlantStateVectorCodec,
    commands: ControlVectorCodec,
    grid: TimeGrid,
    initial: PlantRuntimeState,
    parameterization: AbstractControlParameterization,
    coefficients: Array,
) -> PlantRuntimeState:
    bound = plant.bind_parameters()
    dynamics = PlantControlDynamics(
        plant, states, commands, parameters=bound, retention="full"
    )
    PlantControlDynamics(plant, states, commands)  # ty: ignore[missing-argument]
    PlantControlDynamics(plant, states, commands, parameters=bound, retention="all")  # ty: ignore[invalid-argument-type]
    trajectory = dynamics.rollout(
        grid, initial, parameterization, coefficients, problem_id="native-rollout"
    )
    history = trajectory.plant_history
    assert_type(history, PlantControlHistory | None)
    assert history is not None
    assert_type(history.final_state, PlantRuntimeState)
    assert_type(history.realization_count, int | None)
    if history.realization_count is not None:
        selected = history.select_realization(0)
        assert_type(selected, PlantControlHistory)
        return selected.state_at(1)
    history.select_realization("heavy")  # ty: ignore[invalid-argument-type]
    return history.state_at(1)


def articulated_step(
    step: PreparedArticulatedContactStep,
    configuration: Array,
    winding: Array,
    velocity: Array,
    actuation: Array,
    gravity: Array,
    duration: Array,
) -> ArticulatedContactSource:
    source = step.initial_source(configuration, winding, velocity)
    assert_type(source, ArticulatedContactSource)
    assert_type(step.admissibility(source), ArticulatedContactAdmissibility)
    result = step.step(source, duration, actuation, gravity)
    assert_type(result, ArticulatedContactStepResult)
    assert_type(result.ledger, ArticulatedContactEnergyLedger)
    assert_type(result.fixed_branch_candidate, Array)
    assert_type(result.binding, ArticulatedContactStepBinding)
    result.derivative_admitted  # ty: ignore[unresolved-attribute]
    tangent = step.step_jvp(
        result, actuation, gravity, (None, configuration, velocity, actuation, gravity)
    )
    assert_type(tangent, ArticulatedContactStepJVP)
    assert_type(tangent.coupled_regular, Array)
    assert_type(tangent.coupled_regularity, RectangularRankCertificate | None)
    tangent.velocity_regular  # ty: ignore[unresolved-attribute]
    cotangent = step.step_vjp(
        result,
        actuation,
        gravity,
        (configuration, velocity, winding),
        friction_cotangent=False,
    )
    assert_type(cotangent, ArticulatedContactStepVJP)
    assert_type(cotangent.step_cotangent, PreparedArticulatedContactStep)
    assert_type(cotangent.friction_cotangent, bool)
    return result.accepted


def operator_cone(
    program: ContactConeProgram,
    result: ContactConeResult,
    impulse: Array,
    direction: Array,
    admissible: Array,
    regularity: SVDSolvePolicy,
) -> None:
    assert_type(ContactBlockLayout.mixed(2, (1, 2), family_count=3), ContactBlockLayout)
    ContactBlockLayout.mixed(2, (1, 2))  # ty: ignore[missing-argument]
    certificate = certify_contact_cone_impulse(program, impulse)
    assert_type(certificate, ContactConeCertificate)
    assert_type(
        classify_contact_cone_branches(program, impulse, certificate),
        tuple[Array, Array],
    )
    sensitivity = prepare_contact_cone_sensitivity(program, result, regularity=regularity)
    assert_type(sensitivity, PreparedContactConeSensitivity)
    assert_type(sensitivity.regularity, RectangularRankCertificate | None)
    assert_type(sensitivity.jacobian_regular, Array)
    assert_type(sensitivity.fixed_branch, ContactConeFixedBranch)
    prepare_contact_cone_sensitivity(program, result, margin_factor=2.0)  # ty: ignore[unknown-argument]
    sensitivity.qualified  # ty: ignore[unresolved-attribute]
    sensitivity.branch  # ty: ignore[unresolved-attribute]
    fixed = fix_contact_cone_branch(program, result)
    assert_type(fixed, ContactConeFixedBranch)
    assert_type(
        contact_cone_fixed_branch_residual(fixed, impulse, direction, admissible), Array
    )
    assert_type(
        contact_cone_fixed_branch_admitted(
            program, fixed, margin_factor=1.0, friction_derivative=False
        ),
        Array,
    )
    contact_cone_fixed_branch_admitted(program, fixed, margin_factor=1.0)  # ty: ignore[missing-argument]
    tangent = ContactConeTangent(program, free_velocity=direction)
    assert_type(
        contact_cone_solution_jvp(
            program,
            result,
            tangent,
            sensitivity=sensitivity,
            geometry_admissible=admissible,
            margin_factor=2.0,
        ),
        ContactConeJVP,
    )
    vjp = contact_cone_solution_vjp(
        program, result, impulse, sensitivity=sensitivity, friction_cotangent=False
    )
    assert_type(vjp, ContactConeVJP)
    assert_type(vjp.cotangent.static_friction, Array | None)
    frictionless: ContactConeBranch = ContactConeBranch.FRICTIONLESS_BOUNDARY
    assert_type(int(frictionless), int)
    contact_cone_solution_jvp(program, result, direction)  # ty: ignore[invalid-argument-type]
    program.effective_mass  # ty: ignore[unresolved-attribute]


def model_realizations(parameters: Array) -> SamplingMPCRealizations:
    realizations = SamplingMPCRealizations(
        parameters,
        ("nominal", "heavy"),
        posterior_id="payload-posterior",
        campaign_id="native-arm",
        policy="resample",
    )
    assert_type(realizations.realization_ids, tuple[str, ...])
    SamplingMPCRealizations(
        parameters,
        ("nominal",),
        posterior_id="p",
        campaign_id="c",
        policy="random",  # ty: ignore[invalid-argument-type]
    )
    return realizations


def mechanical_history(observation: ContactManifoldObservation) -> ContactManifoldState:
    state = ContactManifoldState.empty(8, catalogue_id=observation.catalogue_id)
    transition = update_contact_manifold(
        state, observation, policy=ContactManifoldPolicy(retention_steps=3)
    )
    assert_type(transition, ContactManifoldTransition)
    update_contact_manifold(state, observation)  # ty: ignore[missing-argument]
    assert_type(transition.rollback(), ContactManifoldState)
    return transition.commit()


def routes_and_paths(
    participants: Array,
    kinds: Array,
    features: Array,
    scene: ContactParticipantScene,
    epoch: ContactCandidateEpoch,
    geometry: ArticulatedCollisionGeometry,
    articulation: PreparedReducedArticulation,
    configuration: Array,
    velocity: Array,
    step: Array,
) -> AdmissiblePathEvidence:
    schema = ContactRouteKeySchema(ContactFeatureCatalogue(participants, kinds, features))
    keys = schema.encode(kinds, features, features, kinds)
    assert_type(keys, Array)
    assert_type(schema.decode(keys), tuple[Array, Array, Array, Array])
    ContactStencilLayout(schema, ContactStencilKind.EDGE_PLANE, 4, witness_slot_count=2)
    trajectory = ArticulatedContactTrajectory(
        geometry, ArticulatedLiftedPath(articulation, configuration, velocity, step)
    )
    assert_type(
        trajectory.interval_bounds(0.0, 0.5),
        tuple[ContactPathEnclosure, ContactPathMidpointBound],
    )
    plan = AdmissiblePathPlan(1.0e-9, maximum_intervals=1024)
    AdmissiblePathPlan(gap_floor=1.0e-9)  # ty: ignore[positional-only-parameter-as-kwarg]
    evidence = certify_admissible_path(plan, scene, epoch, trajectory)
    assert_type(evidence.successful, Array)
    return evidence


def rank_evidence(
    diagnostics: RigidConstraintDiagnostics,
    parents: Array,
    rows: Array,
    child_blocks: Array,
    parent_blocks: Array,
) -> None:
    RigidConstraintRankAudit("certified-forest", workspace_bytes=1 << 20)
    RigidConstraintRankAudit("forest")  # ty: ignore[invalid-argument-type]
    assert_type(diagnostics.rank, RigidConstraintRankEvidence)
    assert_type(diagnostics.rank.certificate, BlockForestRankCertificate | None)
    diagnostics.constraint_rank  # ty: ignore[unresolved-attribute]
    topology = BlockForestTopology(parents, rows, column_width=6)
    prepared = prepare_block_forest(topology, child_blocks, parent_blocks)
    assert_type(prepared, PreparedBlockForest)
    assert_type(
        refresh_block_forest(prepared, child_blocks, parent_blocks), PreparedBlockForest
    )
    assert_type(
        certify_block_forest_rank(prepared, relative_cutoff=1.0e-10),
        BlockForestRankCertificate,
    )
    certify_block_forest_rank(prepared)  # ty: ignore[missing-argument]


def wave_4a_robotics_extensions(
    model: NativeRobotModel,
    prepared: PreparedNativeRobotModel,
    articulation: PreparedReducedArticulation,
    inductance_plan: CoupledInductancePlan,
    prepared_inductance: PreparedCoupledInductance,
    configuration: Array,
    velocity: Array,
    effort: Array,
    gravity: Array,
    armature: Array,
    joint_ids: Array,
    torque_constant: Array,
    gear_ratio: Array,
    current_a: Array,
    voltage_v: Array,
    inertia_3x3: Array,
) -> tuple[
    RobotAdaptation[URDFFormatEvidence],
    NativeRobotModel,
    ElectromechanicalMotorStepResult,
    ReducedForwardDynamicsResult,
]:
    policy: URDFTransmissionPolicy = "parse"
    urdf_adapted = parse_urdf_text(
        "<robot name='arm'/>",
        root_policy="fixed_world",
        transmissions=policy,
        actuator_rotor_inertias={"motor_1": 1.0e-4},
    )
    assert_type(urdf_adapted, RobotAdaptation[URDFFormatEvidence])
    assert_type(urdf_adapted.evidence.transmissions, tuple[URDFTransmissionEvidence, ...])
    assert_type(urdf_adapted.evidence.transmission_policy, URDFTransmissionPolicy)
    parse_urdf_text(
        "<robot name='arm'/>",
        root_policy="fixed_world",
        transmissions="ignore",  # ty: ignore[invalid-argument-type]
    )

    grafted = graft_rigid_payload(
        model,
        parent_frame="tool0",
        payload_name="magnet_holder",
        mass_kg=0.25,
        com_in_frame_m=(0.0, 0.0, 0.05),
        inertia_about_com_kg_m2=inertia_3x3,
    )
    assert_type(grafted, NativeRobotModel)
    graft_rigid_payload(
        configuration,  # ty: ignore[invalid-argument-type]
        parent_frame="tool0",
        payload_name="magnet_holder",
        mass_kg=0.25,
        com_in_frame_m=(0.0, 0.0, 0.05),
        inertia_about_com_kg_m2=inertia_3x3,
    )

    with_spinner = mount_spinner_rotor(
        grafted,
        parent_frame="tool0",
        spinner_name="permanent_magnet_spinner",
        spin_axis_in_frame=(0.0, 0.0, 1.0),
        rotor_mass_kg=0.1,
        rotor_inertia_about_com_kg_m2=inertia_3x3,
        max_spin_rate_rad_s=100.0,
    )
    assert_type(with_spinner, NativeRobotModel)
    mount_spinner_rotor(
        configuration,  # ty: ignore[invalid-argument-type]
        parent_frame="tool0",
        spinner_name="permanent_magnet_spinner",
        spin_axis_in_frame=(0.0, 0.0, 1.0),
        rotor_mass_kg=0.1,
        rotor_inertia_about_com_kg_m2=inertia_3x3,
    )

    assert_type(prepared.prepared_armature, PreparedJointArmature | None)
    assert_type(
        prepared.forward_dynamics(configuration, velocity, effort, gravity),
        ReducedForwardDynamicsResult,
    )
    fwd = reduced_forward_dynamics(
        articulation,
        configuration,
        velocity,
        effort,
        gravity,
        diagonal_augmentation=armature,
    )
    assert_type(fwd, ReducedForwardDynamicsResult)

    motor_plan = ElectromechanicalJointMotorPlan(
        joint_ids,
        inductance_plan,
        torque_constant_nm_per_a=torque_constant,
        gear_ratio=gear_ratio,
    )
    ElectromechanicalJointMotorPlan(
        joint_ids,
        prepared_inductance,
        torque_constant_nm_per_a=torque_constant,
    )
    ElectromechanicalJointMotorPlan(
        joint_ids,
        configuration,  # ty: ignore[invalid-argument-type]
        torque_constant_nm_per_a=torque_constant,
    )
    prepared_motors = motor_plan.prepare(articulation)
    assert_type(prepared_motors, PreparedElectromechanicalJointMotors)
    motor_plan.prepare(configuration)  # ty: ignore[invalid-argument-type]

    step_result = prepared_motors.step_dynamic(current_a, voltage_v, velocity, 1.0e-3)
    assert_type(step_result, ElectromechanicalMotorStepResult)
    quasi_result = prepared_motors.evaluate_quasistatic(voltage_v, velocity)
    assert_type(quasi_result, ElectromechanicalMotorEvaluation)
    return urdf_adapted, with_spinner, step_result, fwd


def wave1_gyroscopic_and_pgs(
    angular_velocity: Array,
    inertia: Array,
    step_size: Array,
    program: ContactConeProgram,
    blocks_3x3: Array,
    blocks_2x2: Array,
    rhs: Array,
    mu: Array,
    adhesion: Array,
    lower: Array,
    upper: Array,
    mask: Array,
    rows: MassWhitenedRows,
    left_bodies: Array,
    right_bodies: Array,
) -> None:
    gyro_mode: RigidBodyGyroscopicMode = "cayley"
    bad_gyro: RigidBodyGyroscopicMode = "implicit-midpoint"  # ty: ignore[invalid-assignment]
    del gyro_mode, bad_gyro
    gyro = cayley_gyroscopic_velocity_update(angular_velocity, inertia, step_size)
    assert_type(gyro, CayleyGyroscopicResult)
    assert_type(gyro.angular_velocity, Array)
    assert_type(gyro.successful, Array)
    cayley_gyroscopic_velocity_update(
        angular_velocity,
        inertia,
        step_size,
        iterations="3",  # ty: ignore[invalid-argument-type]
    )

    compliance_bias = kelvin_voigt_contact_compliance(rhs, mu, adhesion, step_size)
    assert_type(compliance_bias, tuple[Array, Array])
    kelvin_voigt_contact_compliance(rhs, mu, adhesion)  # ty: ignore[missing-argument]

    restart_mode: SAPRestartMode = "gradient-adaptive"
    sap = SAPContactSolverPlan(restart=restart_mode)
    assert_type(sap.restart, SAPRestartMode)
    SAPContactSolverPlan(restart="adaptive")  # ty: ignore[invalid-argument-type]

    local_kind: PGSLocalSolverKind = "coupled-3d"
    sweep_order: PGSSweepOrder = "symmetric-gauss-seidel"
    pgs_plan = MatrixFreePGSContactSolverPlan(
        maximum_iterations=32,
        local_solver=local_kind,
        sweep_order=sweep_order,
    )
    assert_type(pgs_plan, MatrixFreePGSContactSolverPlan)
    assert_type(pgs_plan.local_solver, PGSLocalSolverKind)
    assert_type(pgs_plan.sweep_order, PGSSweepOrder)
    MatrixFreePGSContactSolverPlan(local_solver="jacobi")  # ty: ignore[invalid-argument-type]
    MatrixFreePGSContactSolverPlan(sweep_order="random")  # ty: ignore[invalid-argument-type]

    solver_union: AnyContactConeSolverPlan = pgs_plan
    assert_type(solve_contact_cone(program, solver=solver_union), ContactConeResult)
    solve_contact_cone(program, solver="pgs")  # ty: ignore[invalid-argument-type]

    coloring = ContactColoringPlan.from_body_pairs(left_bodies, right_bodies, mask)
    assert_type(coloring, ContactColoringPlan)
    assert_type(coloring.color_count, int)
    assert_type(
        solve_contact_pgs(program, solver=pgs_plan, coloring=coloring),
        ContactConeResult,
    )
    solve_contact_pgs(program, solver=sap)  # ty: ignore[invalid-argument-type]

    whitened_response = MassWhitenedContactResponse(rows)
    factored: AbstractFactoredContactResponse = whitened_response
    assert_type(whitened_response, MassWhitenedContactResponse)
    assert_type(factored.diagonal_blocks(), Array)
    MassWhitenedContactResponse(blocks_3x3)  # ty: ignore[invalid-argument-type]

    assert_type(solve_coulomb_2d_disk_subproblem(blocks_2x2, rhs, mu), Array)
    assert_type(solve_coulomb_3d_block_subproblem(blocks_3x3, rhs, mu, adhesion), Array)
    assert_type(
        solve_elliptic_cone_block_subproblem(blocks_3x3, rhs, mu, adhesion, mask),
        Array,
    )
    assert_type(solve_bilateral_block_subproblem(blocks_3x3, rhs, mask), Array)
    assert_type(solve_box_block_subproblem(blocks_3x3, rhs, lower, upper, mask), Array)
    solve_coulomb_2d_disk_subproblem(blocks_2x2, rhs)  # ty: ignore[missing-argument]


def wave2_articulation_laws_sparse_bilateral(
    articulation: PreparedReducedArticulation,
    prepared_mass: PreparedArticulatedMass,
    loop_graph: PreparedRigidJointGraph,
    joint_ids: Array,
    left_ids: Array,
    right_ids: Array,
    anchors: Array,
    values: Array,
    configuration: Array,
    velocity: Array,
    acceleration: Array,
    gravity: Array,
    step_size: Array,
    body_indices: Array,
    local_jacobians: Array,
) -> None:
    root_motion: ArticulationRootMotion = "free"
    plan = ReducedArticulationPlan(
        0,
        joint_ids,
        left_ids,
        right_ids,
        root_motion=root_motion,
    )
    assert_type(plan.root_motions, tuple[ArticulationRootMotion, ...])
    ReducedArticulationPlan(0, joint_ids, left_ids, right_ids, root_motion="planar")  # ty: ignore[invalid-argument-type]

    rot_mode: D6RotationMode = "spherical"
    d6_plan = D6JointSetPlan(
        joint_ids,
        left_ids,
        right_ids,
        anchors,
        translation_mask=(True, False, True),
        rotation_mode=rot_mode,
    )
    assert_type(d6_plan, D6JointSetPlan)
    assert_type(d6_plan.rotation_mode, D6RotationMode)
    D6JointSetPlan(joint_ids, left_ids, right_ids, anchors, rotation_mode="quaternion")  # ty: ignore[invalid-argument-type]

    mimics = MimicJointCouplingPlan(left_ids, right_ids, values)
    assert_type(mimics, MimicJointCouplingPlan)

    armature_plan = JointArmaturePlan(values, joint_ids=joint_ids)
    prepared_armature = armature_plan.prepare(articulation)
    assert_type(prepared_armature, PreparedJointArmature)
    assert_type(prepared_armature.diagonal_augmentation(), Array)

    drive_mode: JointDriveMode = "box-constrained"
    drive_plan = ImplicitJointDrivePlan(joint_ids, values, values, mode=drive_mode)
    prepared_drives = drive_plan.prepare(articulation)
    assert_type(prepared_drives, PreparedImplicitJointDrives)
    assert_type(
        prepared_drives.box_constraint_rows(
            configuration, velocity, values, values, step_size
        ),
        JointDriveBoxRows,
    )
    ImplicitJointDrivePlan(joint_ids, values, values, mode="explicit")  # ty: ignore[invalid-argument-type]

    friction_plan = JointFrictionPlan(joint_ids, values)
    prepared_friction = friction_plan.prepare(articulation)
    assert_type(prepared_friction, PreparedJointFriction)
    assert_type(prepared_friction.impulse_bounds(step_size), tuple[Array, Array])

    vel_limit_plan = JointVelocityLimitPlan(joint_ids, -values, values)
    prepared_vel_limits = vel_limit_plan.prepare(articulation)
    assert_type(prepared_vel_limits, PreparedJointVelocityLimits)
    assert_type(prepared_vel_limits.velocity_gaps(velocity), Array)

    mobility = extract_active_body_mobility(
        prepared_mass, articulation, configuration, body_indices
    )
    assert_type(mobility, ActiveBodyMobilityResult)
    assert_type(mobility.mobility, Array)
    extract_active_body_mobility(articulation, articulation, configuration, body_indices)  # ty: ignore[invalid-argument-type]

    wrenches = reduced_joint_reaction_wrenches(
        articulation, configuration, velocity, acceleration, gravity
    )
    assert_type(wrenches, Array)

    topology = ArticulatedSparseTopology.from_articulation(articulation)
    assert_type(topology, ArticulatedSparseTopology)
    sparse_mass = prepare_sparse_articulated_mass(
        articulation, configuration, topology=topology
    )
    assert_type(sparse_mass, PreparedSparseArticulatedMass)
    assert_type(sparse_mass.inverse_mass_operator, SparseArticulatedInverseMassOperator)
    assert_type(sparse_mass.is_current(configuration), Array)
    whitened = whiten_constraint_rows(sparse_mass, left_ids, right_ids, local_jacobians)
    assert_type(whitened, MassWhitenedRows)
    whitened_gen = whiten_constraint_rows(
        sparse_mass, left_ids, right_ids, generalized_jacobians=local_jacobians
    )
    assert_type(whitened_gen, MassWhitenedRows)
    whiten_constraint_rows(prepared_mass, left_ids, right_ids, local_jacobians)  # ty: ignore[invalid-argument-type]

    schur_policy = BilateralSchurPolicy(max_bilateral_rows=32)
    assert_type(schur_policy, BilateralSchurPolicy)
    bilateral = prepare_bilateral_constraints(
        articulation,
        sparse_mass,
        configuration,
        velocity,
        step_size,
        loop_graph=loop_graph,
        mimics=mimics,
        policy=schur_policy,
    )
    assert_type(bilateral, PreparedBilateralConstraints)
    assert_type(bilateral.evidence, BilateralSchurEvidence)
    assert_type(bilateral.evidence.ill_conditioned, Array)
    assert_type(
        bilateral.constrained_inverse_mass_operator,
        ConstrainedArticulatedInverseMassOperator,
    )
    recovery = recover_bilateral_impulses(bilateral, velocity, acceleration)
    assert_type(recovery, BilateralRecoveryResult)
    assert_type(recovery.impulses, Array)
    recover_bilateral_impulses(sparse_mass, velocity, acceleration)  # ty: ignore[invalid-argument-type]


def contact_manifold_patch_and_velocity_step_contracts(
    epoch: ContactCandidateEpoch,
    poses: Array,
    points: Array,
    normals: Array,
    tangent_basis: Array,
    weights: Array,
    valid: Array,
    body_pairs: Array,
    articulation: PreparedReducedArticulation,
    coordinates: PreparedLiftedJointCoordinates,
    source: ArticulatedContactSource,
    actuation: Array,
    gravity: Array,
    step_size: Array,
) -> None:
    watermarks = epoch.watermarks
    assert_type(watermarks, ContactCapacityWatermarks)
    assert_type(watermarks.maximum_utilization, Array)

    manifold_policy = ContactManifoldPolicy(
        frame_transport=ContactFrameTransport.SE3_ANCHORED,
        anchor_stiffness=1.0e4,
    )
    assert_type(manifold_policy.frame_transport, ContactFrameTransport)
    se3_disp = se3_midpoint_relative_displacement(
        poses, poses, poses, poses, points, normals, tangent_basis, valid
    )
    assert_type(se3_disp, tuple[Array, Array])
    se3_midpoint_relative_displacement(
        poses, poses, poses, poses, points, normals, tangent_basis
    )  # ty: ignore[missing-argument]

    patch_policy = ContactFrictionPatchPolicy(max_patches=16)
    assert_type(patch_policy, ContactFrictionPatchPolicy)
    patches = build_coplanar_friction_patches(
        patch_policy, body_pairs, points, normals, weights, valid
    )
    assert_type(patches, ContactFrictionPatchResult)
    assert_type(patches.patch_margin, Array)
    build_coplanar_friction_patches(
        manifold_policy,  # ty: ignore[invalid-argument-type]
        body_pairs,
        points,
        normals,
        weights,
        valid,
    )

    vel_policy = VelocityLevelArticulatedStepPolicy(
        friction_patches=patch_policy,
        manifold=manifold_policy,
        gyroscopic_mode="cayley",
    )
    assert_type(vel_policy, VelocityLevelArticulatedStepPolicy)
    assert_type(vel_policy.gyroscopic_mode, RigidBodyGyroscopicMode)
    VelocityLevelArticulatedStepPolicy(gyroscopic_mode="rk4")  # ty: ignore[invalid-argument-type]
    vel_step = PreparedVelocityArticulatedStep(articulation, coordinates, vel_policy)
    assert_type(vel_step, PreparedVelocityArticulatedStep)
    vel_result = vel_step.step(source, actuation, gravity, step_size)
    assert_type(vel_result, VelocityArticulatedStepResult)
    assert_type(vel_result.evidence, VelocityStepEvidence)
    assert_type(vel_result.evidence.positive_contact_work, Array)
    box_mixed_branch: ContactConeBranch = ContactConeBranch.BOX_MIXED
    assert_type(int(box_mixed_branch), int)
    vel_status: VelocityLevelArticulatedStepStatus = (
        VelocityLevelArticulatedStepStatus.SUCCESS
    )
    assert_type(int(vel_status), int)

    step_policy_union: ArticulatedPlantStepPolicy = vel_policy
    prepared_step_union: PreparedPlantContactStep = vel_step
    step_result_union: ArticulatedPlantStepResult = vel_result
    del step_policy_union, prepared_step_union, step_result_union


def articulated_workset_contracts(
    plant: PreparedArticulatedPlant,
    env: PreparedRobotEnvironment,
    vel_step: PreparedVelocityArticulatedStep,
    root_key: PRNGKey,
    gravity: Array,
    weights: Array,
    step_size: Array,
) -> None:
    plant_params = ArticulatedPlantParameters(
        gravity,
        body_mass_scale=weights,
        static_friction_scale=step_size,
    )
    assert_type(plant_params, ArticulatedPlantParameters)

    plant_sig = pool_execution_signature(plant)
    assert_type(plant_sig.signature_id, str)
    workset_sig = articulated_workset_signature(env)
    assert_type(workset_sig.signature_id, str)
    pool_execution_signature(env)  # ty: ignore[invalid-argument-type]

    member = HeterogeneousWorksetMember("robot-a", plant, world_count=1)
    assert_type(member, HeterogeneousWorksetMember)
    workset_plan = HeterogeneousArticulatedWorksetPlan((member,))
    assert_type(workset_plan, HeterogeneousArticulatedWorksetPlan)
    workset = workset_plan.prepare()
    assert_type(workset, PreparedHeterogeneousArticulatedWorkset)
    reset_res = workset.reset(root_key)
    assert_type(reset_res, HeterogeneousWorksetResetResult)
    step_res = workset.step(reset_res.states, step_size=0.01)
    assert_type(step_res, HeterogeneousWorksetStepResult)
    HeterogeneousWorksetMember("robot-a", vel_step)  # ty: ignore[invalid-argument-type]


def robot_model_and_rollout_health_contracts(
    plant: PreparedArticulatedPlant,
    runtime_state: PlantRuntimeState,
    env: PreparedRobotEnvironment,
    vel_result: VelocityArticulatedStepResult,
) -> None:
    health_policy = RolloutHealthPolicy(capacity_utilization_warning=0.8)
    assert_type(health_policy, RolloutHealthPolicy)
    init_health = diagnose_initial_model_health(
        plant, runtime_state, policy=health_policy
    )
    assert_type(init_health, InitialModelHealthReport)
    assert_type(init_health.healthy, Array)
    diagnose_initial_model_health(env)  # ty: ignore[invalid-argument-type]

    rollout_health = analyze_rollout_health(
        (vel_result,), step_size=0.01, policy=health_policy
    )
    assert_type(rollout_health, RolloutHealthReport)
    assert_type(rollout_health.warnings, tuple[str, ...])
    analyze_rollout_health((vel_result,))  # ty: ignore[missing-argument]


def robot_timestep_scaling_contract(
    plant: PreparedArticulatedPlant,
    runtime_state: PlantRuntimeState,
    command_fn: Callable[[Array, int], ArticulatedPlantCommand | None],
    parameters: PlantParameters,
) -> None:
    scaling = diagnose_timestep_scaling(
        plant,
        runtime_state,
        command_fn,
        parameters,
        duration=0.02,
        step_sizes=(0.01, 0.005),
    )
    assert_type(scaling, TimestepScalingReport)
    assert_type(scaling.estimated_order, Array)
    diagnose_timestep_scaling(plant, runtime_state, command_fn, parameters, duration=0.02)  # ty: ignore[missing-argument]


def whitened_contact_sweep_contract(
    z_values: Array,
    z_dofs: Array,
    z_mask: Array,
    diag_blocks: Array,
    free_vel: Array,
    compliance: Array,
    friction: Array,
    adhesion: Array,
    initial_impulse: Array,
    valid: Array,
) -> None:

    pgs_out = pgs_whitened_sweep(
        z_values,
        z_dofs,
        z_mask,
        diag_blocks,
        free_vel,
        compliance,
        friction,
        adhesion,
        valid,
        initial_impulse,
        dof_count=6,
    )
    assert_type(pgs_out, tuple[Array, Array])
    pgs_whitened_sweep(
        z_values,
        z_dofs,
        z_mask,
        diag_blocks,
        free_vel,
        compliance,
        friction,
        adhesion,
        valid,
        initial_impulse,
    )  # ty: ignore[missing-argument]


def native_contact_adapter_material_and_limit_contracts(
    model: NativeRobotModel, joint_ids: Array, values: Array, pairs: Array
) -> None:
    materials = RobotContactMaterialTable(
        pairs,
        values,
        values,
        torsional_friction=values,
        rolling_friction=values,
    )
    assert_type(materials, RobotContactMaterialTable)
    RobotContactMaterialTable(pairs, values, values, spinning_friction=values)  # ty: ignore[unknown-argument]

    urdf_mesh_policy: URDFMeshCollisionPolicy = "subgrid-sdf"
    urdf_collision = URDFCollisionPolicy(
        materials, {"base": 0}, mesh_collision=urdf_mesh_policy
    )
    assert_type(urdf_collision.mesh_collision, URDFMeshCollisionPolicy)
    URDFCollisionPolicy(materials, {"base": 0}, mesh_collision="triangle-soup")  # ty: ignore[invalid-argument-type]

    mj_mesh_policy: MujocoMeshCollisionPolicy = "convex-hull"
    mj_contact = MujocoNativeContactTransformation(
        materials,
        "declared native hard contact",
        default_material_id=0,
        mesh_collision=mj_mesh_policy,
    )
    assert_type(mj_contact.mesh_collision, MujocoMeshCollisionPolicy)
    MujocoNativeContactTransformation(
        materials,
        "declared native hard contact",
        mesh_collision="triangle-soup",  # ty: ignore[invalid-argument-type]
    )

    cone_limit = SwingConeLimitPlan(joint_ids, values, values)
    multidof_limit: MultiDOFLimitPlan = cone_limit
    assert_type(multidof_limit, SwingConeLimitPlan)
    assert_type(model.multidof_limits, MultiDOFLimitPlan | None)
    bad_multidof_limit: MultiDOFLimitPlan = materials  # ty: ignore[invalid-assignment]
    del bad_multidof_limit


def articulated_tgs_contact_step_contract(
    articulation: PreparedReducedArticulation,
    coordinates: PreparedLiftedJointCoordinates,
    source: ArticulatedContactSource,
    plant_state: ArticulatedPlantState,
    values: Array,
) -> None:
    pass_order: ArticulatedPassOrder = "articulation-contact-last"
    tgs_policy = TemporalGaussSeidelPolicy(
        substeps=4,
        velocity_iterations=2,
        enable_speculative_ccd=True,
        enable_torsional_friction=True,
        pass_order=pass_order,
    )
    assert_type(tgs_policy, TemporalGaussSeidelPolicy)
    assert_type(tgs_policy.pass_order, ArticulatedPassOrder)
    TemporalGaussSeidelPolicy(pass_order="contacts-middle")  # ty: ignore[invalid-argument-type]

    tgs_plant_policy: ArticulatedPlantStepPolicy = tgs_policy
    del tgs_plant_policy
    tgs_plan = NativeArticulatedPlantPlan(
        tgs_policy,
        gravity=values,
        actuation_mode=ArticulatedActuationMode.AUTONOMOUS,
    )
    assert_type(tgs_plan, NativeArticulatedPlantPlan)
    tgs_step = PreparedTGSArticulatedStep(articulation, coordinates, tgs_policy)
    tgs_result = tgs_step.step(source, values, values, values)
    assert_type(tgs_result, TGSArticulatedStepResult)
    assert_type(plant_state.motor_currents, Array | None)


def synchronized_xpbd_and_link_port_contracts(
    plant: PreparedArticulatedPlant,
    xpbd_solver: PreparedXPBDTetrahedral,
    anchor: DeformableAttachmentAnchorSpec,
    sync_policy: SynchronizedStepPolicy,
    rest_positions: Array,
    values: Array,
) -> None:
    xpbd_plant = XPBDSoftPlant(xpbd_solver, contact_friction=0.4)
    assert_type(xpbd_plant, XPBDSoftPlant)
    XPBDSoftPlant(plant)  # ty: ignore[invalid-argument-type]

    frame_binding = DeformableAttachmentFrameBinding("tip", anchor, rest_positions)
    assert_type(frame_binding, DeformableAttachmentFrameBinding)
    DeformableAttachmentFrameBinding("tip", values, rest_positions)  # ty: ignore[invalid-argument-type]

    xpbd_port = PreparedXPBDDeformablePlantPort(xpbd_plant, sync_policy, (frame_binding,))
    assert_type(xpbd_port, PreparedXPBDDeformablePlantPort)
    PreparedXPBDDeformablePlantPort(plant, sync_policy, (frame_binding,))  # ty: ignore[invalid-argument-type]

    link_port = PreparedArticulatedLinkPlantPort(plant, sync_policy, {"ee": 0})
    assert_type(link_port, PreparedArticulatedLinkPlantPort)
    PreparedArticulatedLinkPlantPort(xpbd_plant, sync_policy, {"ee": 0})  # ty: ignore[invalid-argument-type]


def ovphysx_transfer_oracle_and_trajectory_comparison_contracts(
    step_runner: Callable[[float, Mapping[str, Array] | None], Mapping[str, Any]],
    read_runner: Callable[[], Mapping[str, Any]],
    traj: Mapping[str, Array],
) -> None:
    avail = ovphysx_availability()
    assert_type(avail, BackendAvailability)
    dev_kind: OVPhysXDeviceKind = "cpu"
    transfer_policy = OVPhysXDLPackTransferPolicy(device=dev_kind)
    assert_type(transfer_policy, OVPhysXDLPackTransferPolicy)
    OVPhysXDLPackTransferPolicy(device="tpu")  # ty: ignore[invalid-argument-type]

    oracle = OVPhysXOracleAdapter(
        step_runner=step_runner,
        read_runner=read_runner,
        field_shapes={"positions": (2, 3)},
        object_names=("finger_a", "finger_b"),
        stage_id="grasp-stage",
        provider_version="0.1.0",
        transfer_policy=transfer_policy,
    )
    assert_type(oracle, OVPhysXOracleAdapter)
    step_out = oracle.step(dt=0.01)
    assert_type(step_out, tuple[dict[str, Array], OVPhysXStepEvidence])
    OVPhysXOracleAdapter(
        step_runner=step_runner,
        read_runner=read_runner,
        field_shapes={"positions": (2, 3)},
        object_names=("finger_a",),
        stage_id="grasp-stage",
        provider_version="0.1.0",
        transfer_policy="dlpack",  # ty: ignore[invalid-argument-type]
    )

    comparison = compare_aligned_trajectories(
        traj,
        traj,
        law_equivalent=True,
        abs_tol=1.0e-4,
        rel_tol=1.0e-3,
    )
    assert_type(comparison, OVPhysXTrajectoryComparison)
