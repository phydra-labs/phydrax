# Copyright © 2026 PHYDRA, Inc. All rights reserved.

"""Public typing contracts for differentiable 6-DOF ground vehicle subsystems."""

from __future__ import annotations

from typing import assert_type

from jax import Array

from phydrax.applications.ground_vehicles import (
    AckermannAxleSpec,
    AckermannSteeringPlan,
    ChassisSpec,
    DifferentialParameters,
    DrivetrainPlan,
    DrivetrainState,
    DrivetrainStepResult,
    GroundVehicleCommand,
    GroundVehicleEvidence,
    GroundVehiclePlan,
    GroundVehicleState,
    GroundVehicleStepResult,
    MichiganTireParameters,
    MichiganTirePlan,
    PlanarRoadSurface,
    PreparedAckermannSteering,
    PreparedDrivetrain,
    PreparedGroundVehiclePlant,
    PreparedMichiganTire,
    PreparedSuspension,
    SteeringEvaluation,
    SuspensionEvaluation,
    SuspensionParameters,
    SuspensionPlan,
    SuspensionState,
    TireForceEvaluation,
    WheelGeometrySpec,
)


def ground_vehicles_contracts(
    vec3: Array,
    rot3: Array,
    vec4: Array,
    mat43: Array,
    scalar: Array,
    susp_state: SuspensionState,
    drive_state: DrivetrainState,
    chassis: ChassisSpec,
    wheels: WheelGeometrySpec,
) -> None:
    tire_plan = MichiganTirePlan(MichiganTireParameters())
    assert_type(tire_plan, MichiganTirePlan)
    prepared_tire = tire_plan.prepare()
    assert_type(prepared_tire, PreparedMichiganTire)
    assert_type(
        prepared_tire.evaluate_forces(vec4, vec4, vec4, vec4, vec4, vec4),
        TireForceEvaluation,
    )

    susp_params = SuspensionParameters(
        stiffness=vec4,
        damping=vec4,
        max_travel=vec4,
        sprung_mass=vec4,
    )
    susp_plan = SuspensionPlan(susp_params)
    assert_type(susp_plan, SuspensionPlan)
    prepared_susp = susp_plan.prepare()
    assert_type(prepared_susp, PreparedSuspension)
    road = PlanarRoadSurface()
    assert_type(
        prepared_susp.evaluate(
            susp_state,
            vec3,
            rot3,
            vec3,
            vec3,
            mat43,
            mat43,
            vec4,
            vec4,
            road,
            vec3,
            scalar,
        ),
        SuspensionEvaluation,
    )

    drive_plan = DrivetrainPlan(differential=DifferentialParameters(kind="limited-slip"))
    assert_type(drive_plan, DrivetrainPlan)
    prepared_drive = drive_plan.prepare()
    assert_type(prepared_drive, PreparedDrivetrain)
    assert_type(
        prepared_drive.step(
            drive_state,
            0.5,
            vec4,
            0.0,
            -1,
            vec4,
            vec4,
            vec4,
            vec4,
            0.01,
        ),
        DrivetrainStepResult,
    )

    steer_plan = AckermannSteeringPlan(
        4,
        ackermann_axles=(AckermannAxleSpec(0, 1, track_width=1.5, wheelbase=2.8),),
    )
    assert_type(steer_plan, AckermannSteeringPlan)
    prepared_steer = steer_plan.prepare()
    assert_type(prepared_steer, PreparedAckermannSteering)
    assert_type(prepared_steer.evaluate(0.2, 12.0), SteeringEvaluation)

    composed_plan = GroundVehiclePlan(
        chassis=chassis,
        wheels=wheels,
        tire=tire_plan,
        suspension=susp_plan,
        drivetrain=drive_plan,
        steering=steer_plan,
        road_surface=road,
    )
    assert_type(composed_plan, GroundVehiclePlan)

    sedan_plan = GroundVehiclePlan.passenger_sedan(differential_kind="open")
    assert_type(sedan_plan, GroundVehiclePlan)
    plant = sedan_plan.prepare()
    assert_type(plant, PreparedGroundVehiclePlant)

    state = plant.initial_state()
    assert_type(state, GroundVehicleState)
    command = GroundVehicleCommand(throttle=0.4, brake=0.0, steer=0.1)
    assert_type(command, GroundVehicleCommand)
    step_result = plant.step_vehicle(state, command, 0.02)
    assert_type(step_result, GroundVehicleStepResult)
    assert_type(step_result.accepted_state, GroundVehicleState)
    assert_type(step_result.evidence, GroundVehicleEvidence)

    # Deliberate static contract rejections.
    DifferentialParameters(kind="torsen")  # ty: ignore[invalid-argument-type]
    GroundVehiclePlan.passenger_sedan(differential_kind="spool")  # ty: ignore[invalid-argument-type]
    MichiganTirePlan(susp_params)  # ty: ignore[invalid-argument-type]
    SuspensionPlan(tire_plan)  # ty: ignore[invalid-argument-type]
    plant.step_vehicle(drive_state, command, 0.02)  # ty: ignore[invalid-argument-type]
    plant.step_vehicle(state, susp_state, 0.02)  # ty: ignore[invalid-argument-type]
