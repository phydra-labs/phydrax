# Copyright © 2026 PHYDRA, Inc. All rights reserved.
"""Microrobotics multiphysics assembly, actuation rigs, stepping, and control."""

from typing import assert_type

from jax import Array

from phydrax.applications.contact import ImplicitConfinementContactPlan
from phydrax.applications.microrobotics import (
    analyze_step_out,
    ArmMagnetTrackingController,
    ArmMagnetTrackingResult,
    MagneticPhaseRegime,
    MagneticResponsePlan,
    MagneticSource,
    make_womersley_background_velocity,
    MicrorobotBodySpec,
    MicrorobotCommand,
    MicrorobotEnvironmentSpec,
    MicrorobotPlantAdapter,
    MicrorobotPlantParameters,
    MicrorobotRolloutResult,
    MicrorobotSimulationPlan,
    MicrorobotState,
    MicrorobotStepResult,
    MicrorobotValidityThresholds,
    MountedPermanentMagnet,
    ObservationSource,
    observe_magnetic_phase,
    PhaseTrackingObservation,
    PreparedMicrorobotStepper,
    PreparedRoboticMagnetRig,
    RoboticMagnetRigPlan,
    StepOutAnalysis,
    StepOutAvoidanceController,
    StepOutGovernorCommand,
    WomersleyBackgroundVelocity,
)
from phydrax.applications.robotics import NativeRobotModel, PreparedNativeRobotModel
from phydrax.discretization.particle import (
    PreparedRigidBodySet,
    ReducedForwardDynamicsResult,
    RigidBodyKinematics,
    RigidBodyLoad,
    RigidImplicitResistanceStepPlan,
)
from phydrax.dynamics import PlantParameters
from phydrax.electromagnetics import (
    AbstractMagneticFieldProvider,
    FinitePermanentMagnetFieldProvider,
    MagneticFieldSample,
    PermanentMagnetResponsePlan,
)
from phydrax.equations import (
    WomersleyVelocityParameters,
    WomersleyVelocityProfilePlan,
)
from phydrax.geometry import CompiledGeometry
from phydrax.materials import MaterialRecord
from phydrax.solver import AbstractHydrodynamicResistancePlan


def assembly_and_rigs(
    geometry: CompiledGeometry,
    vessel: CompiledGeometry,
    material: MaterialRecord,
    magnetic_response: MagneticResponsePlan,
    bodies: PreparedRigidBodySet,
    womersley_plan: WomersleyVelocityProfilePlan,
    womersley_params: WomersleyVelocityParameters,
    robot: NativeRobotModel,
    prepared_robot: PreparedNativeRobotModel,
    magnet: MountedPermanentMagnet,
    q_arm: Array,
    v_arm: Array,
    effort: Array,
    gravity: Array,
    target_pos: Array,
    swimmer_wrench_6: Array,
    positions: Array,
) -> tuple[MicrorobotBodySpec, MicrorobotEnvironmentSpec, PreparedRoboticMagnetRig]:
    body_spec = MicrorobotBodySpec(
        geometry,
        material,
        magnetic_response,
        bodies=bodies,
        reference_length_m=1.0e-4,
    )
    assert_type(body_spec, MicrorobotBodySpec)
    MicrorobotBodySpec(
        positions,  # ty: ignore[invalid-argument-type]
        material,
        magnetic_response,
    )
    MicrorobotBodySpec(
        geometry,
        positions,  # ty: ignore[invalid-argument-type]
        magnetic_response,
    )
    MicrorobotBodySpec(
        geometry,
        material,
        positions,  # ty: ignore[invalid-argument-type]
    )

    bg_vel = make_womersley_background_velocity(womersley_plan, womersley_params)
    assert_type(bg_vel, WomersleyBackgroundVelocity)
    assert_type(bg_vel(target_pos[0], target_pos), Array)
    make_womersley_background_velocity(
        positions,  # ty: ignore[invalid-argument-type]
        womersley_params,
    )

    env_spec = MicrorobotEnvironmentSpec(
        material,
        vessel=vessel,
        background_velocity_fn=bg_vel,
        gravity=(0.0, 0.0, -9.81),
    )
    assert_type(env_spec, MicrorobotEnvironmentSpec)
    MicrorobotEnvironmentSpec(positions)  # ty: ignore[invalid-argument-type]

    rig_plan = RoboticMagnetRigPlan(robot, "magnet_tip", magnet)
    assert_type(rig_plan, RoboticMagnetRigPlan)
    RoboticMagnetRigPlan(prepared_robot, "magnet_tip", magnet)
    RoboticMagnetRigPlan(
        positions,  # ty: ignore[invalid-argument-type]
        "magnet_tip",
        magnet,
    )
    RoboticMagnetRigPlan(
        robot,
        "magnet_tip",
        positions,  # ty: ignore[invalid-argument-type]
    )

    rig = rig_plan.prepare()
    assert_type(rig, PreparedRoboticMagnetRig)
    assert_type(rig.magnet_world_pose(q_arm), tuple[Array, Array, Array])
    assert_type(
        rig.evaluate_field_at_target(q_arm, target_pos, include_hessian=True),
        MagneticFieldSample,
    )
    assert_type(
        rig.arm_magnetic_field_jacobian(q_arm, target_pos),
        tuple[Array, Array],
    )
    assert_type(
        rig.reciprocal_arm_load(q_arm, target_pos, swimmer_wrench_6),
        RigidBodyLoad,
    )
    assert_type(
        rig.arm_forward_dynamics(
            q_arm, v_arm, effort, gravity, target_pos, swimmer_wrench_6
        ),
        ReducedForwardDynamicsResult,
    )
    return body_spec, env_spec, rig


def stepping_and_rollouts(
    body_spec: MicrorobotBodySpec,
    env_spec: MicrorobotEnvironmentSpec,
    hydro: AbstractHydrodynamicResistancePlan,
    magnetic_source: MagneticSource,
    provider: AbstractMagneticFieldProvider,
    rigid_stepper: RigidImplicitResistanceStepPlan,
    confinement: ImplicitConfinementContactPlan,
    kinematics: RigidBodyKinematics,
    orientation: Array,
    moment_body: Array,
    field_vector: Array,
    geometry: CompiledGeometry,
    positions: Array,
) -> tuple[PreparedMicrorobotStepper, MicrorobotStepResult, MicrorobotRolloutResult]:
    thresholds = MicrorobotValidityThresholds(
        max_reynolds_number=0.1,
        min_wall_gap_over_spacing=0.5,
        min_dipole_near_field_ratio=1.5,
    )
    assert_type(thresholds, MicrorobotValidityThresholds)

    sim_plan = MicrorobotSimulationPlan(
        body_spec,
        env_spec,
        hydro,
        magnetic_source,
        rigid_stepper=rigid_stepper,
        confinement_contact=confinement,
        validity_thresholds=thresholds,
    )
    assert_type(sim_plan, MicrorobotSimulationPlan)
    MicrorobotSimulationPlan(body_spec, env_spec, hydro, provider)
    MicrorobotSimulationPlan(
        positions,  # ty: ignore[invalid-argument-type]
        env_spec,
        hydro,
        magnetic_source,
    )
    MicrorobotSimulationPlan(
        body_spec,
        env_spec,
        positions,  # ty: ignore[invalid-argument-type]
        magnetic_source,
    )

    stepper = sim_plan.prepare()
    assert_type(stepper, PreparedMicrorobotStepper)

    state = MicrorobotState(0.0, kinematics, field_phase=0.0)
    assert_type(state, MicrorobotState)
    assert_type(stepper.initial_state(), MicrorobotState)
    MicrorobotState(0.0, positions)  # ty: ignore[invalid-argument-type]

    cmd = MicrorobotCommand(field_amplitude_t=0.01, field_frequency_hz=5.0)
    assert_type(cmd, MicrorobotCommand)

    step_res = stepper.step(state, cmd, 1.0e-3, body_geometry=geometry)
    assert_type(step_res, MicrorobotStepResult)
    stepper.step(positions, cmd, 1.0e-3)  # ty: ignore[invalid-argument-type]
    stepper.step(state, positions, 1.0e-3)  # ty: ignore[invalid-argument-type]

    rollout_res = stepper.rollout(
        state,
        cmd,
        1.0e-3,
        8,
        checkpointed=True,
        checkpoint_block_size=4,
    )
    assert_type(rollout_res, MicrorobotRolloutResult)
    stepper.rollout(positions, cmd, 1.0e-3, 8)  # ty: ignore[invalid-argument-type]

    regime: MagneticPhaseRegime = "permanent"
    phase_obs = observe_magnetic_phase(
        orientation, moment_body, field_vector, regime=regime
    )
    assert_type(phase_obs, PhaseTrackingObservation)
    observe_magnetic_phase(
        orientation,
        moment_body,
        field_vector,
        regime="superparamagnetic",
    )
    observe_magnetic_phase(
        orientation,
        moment_body,
        field_vector,
        regime="ferromagnetic",  # ty: ignore[invalid-argument-type]
    )
    return stepper, step_res, rollout_res


def control_and_plant(
    resistance_6x6: Array,
    magnetic_response: PermanentMagnetResponsePlan,
    phase_obs: PhaseTrackingObservation,
    rig: PreparedRoboticMagnetRig,
    stepper: PreparedMicrorobotStepper,
    state: MicrorobotState,
    cmd: MicrorobotCommand,
    q_arm: Array,
    target_pos: Array,
    desired_axis: Array,
    positions: Array,
) -> tuple[
    StepOutAnalysis,
    StepOutGovernorCommand,
    ArmMagnetTrackingResult,
    MicrorobotPlantAdapter,
]:
    analysis = analyze_step_out(
        resistance_6x6,
        magnetic_response,
        0.01,
        spin_axis=(1.0, 0.0, 0.0),
    )
    assert_type(analysis, StepOutAnalysis)
    analyze_step_out(
        resistance_6x6,
        positions,  # ty: ignore[invalid-argument-type]
        0.01,
    )

    governor = StepOutAvoidanceController(
        analysis.step_out_frequency_hz,
        safety_margin=0.85,
        max_field_amplitude_t=0.02,
    )
    assert_type(governor, StepOutAvoidanceController)
    gov_cmd = governor.compute_command(12.0, phase_obs, desired_amplitude_t=0.01)
    assert_type(gov_cmd, StepOutGovernorCommand)
    governor.compute_command(
        12.0,
        positions,  # ty: ignore[invalid-argument-type]
        desired_amplitude_t=0.01,
    )

    obs_src: ObservationSource = "ground-truth"
    arm_ctrl = ArmMagnetTrackingController(rig, observation_source=obs_src)
    assert_type(arm_ctrl, ArmMagnetTrackingController)
    ArmMagnetTrackingController(rig, observation_source="estimated-imaging")
    ArmMagnetTrackingController(
        rig,
        observation_source="oracle",  # ty: ignore[invalid-argument-type]
    )
    ArmMagnetTrackingController(
        positions,  # ty: ignore[invalid-argument-type]
        observation_source="ground-truth",
    )

    track_res = arm_ctrl.track(q_arm, target_pos, desired_axis)
    assert_type(track_res, ArmMagnetTrackingResult)

    plant = MicrorobotPlantAdapter(stepper, initial_state=state, command_template=cmd)
    assert_type(plant, MicrorobotPlantAdapter)
    MicrorobotPlantAdapter(positions)  # ty: ignore[invalid-argument-type]
    params = MicrorobotPlantParameters((0.0, 0.0, -9.81))
    assert_type(params, MicrorobotPlantParameters)
    bound_params = plant.bind_parameters(params)
    assert_type(bound_params, PlantParameters)

    # Confirm concrete FinitePermanentMagnetFieldProvider satisfies MountedPermanentMagnet.
    finite_magnet = FinitePermanentMagnetFieldProvider("cylinder", 1.2, (0.015, 0.03))
    finite_rig_plan = RoboticMagnetRigPlan(rig.robot, "magnet_tip", finite_magnet)
    assert_type(finite_rig_plan, RoboticMagnetRigPlan)
    return analysis, gov_cmd, track_res, plant
