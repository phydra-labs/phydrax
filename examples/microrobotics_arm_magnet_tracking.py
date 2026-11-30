#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""URDF-parsed robot arm with reflected armature tracking a helical microrobot."""

from __future__ import annotations

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.applications.microrobotics import (
    ArmMagnetTrackingController,
    ArmMagnetTrackingResult,
    MicrorobotBodySpec,
    MicrorobotCommand,
    MicrorobotEnvironmentSpec,
    MicrorobotSimulationPlan,
    MicrorobotState,
    MicrorobotStepResult,
    PreparedMicrorobotStepper,
    PreparedRoboticMagnetRig,
    RoboticMagnetRigPlan,
)
from phydrax.applications.robotics import (
    parse_urdf_text,
    RobotAdaptation,
    URDFFormatEvidence,
    URDFJointMotor,
)
from phydrax.discretization.particle import RigidImplicitResistanceStepPlan
from phydrax.electromagnetics import (
    FinitePermanentMagnetFieldProvider,
    PermanentMagnetResponsePlan,
)
from phydrax.geometry import HelicalScrew, SurfaceQuadraturePlan
from phydrax.materials import MaterialConstant, MaterialRecord
from phydrax.solver import MRSHydrodynamicResistancePlan
from phydrax.units import KILOGRAM_PER_CUBIC_METER, PASCAL_SECOND


_MAGNET_ARM_URDF = """
<robot name="magnetic_gantry_wrist">
  <link name="base">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="10.0"/>
      <inertia ixx="1.0" ixy="0" ixz="0" iyy="1.0" iyz="0" izz="1.0"/>
    </inertial>
  </link>
  <link name="stage_x">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="1.2"/>
      <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/>
    </inertial>
  </link>
  <link name="stage_y">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="1.0"/>
      <inertia ixx="0.04" ixy="0" ixz="0" iyy="0.04" iyz="0" izz="0.04"/>
    </inertial>
  </link>
  <link name="stage_z">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="0.8"/>
      <inertia ixx="0.03" ixy="0" ixz="0" iyy="0.03" iyz="0" izz="0.03"/>
    </inertial>
  </link>
  <link name="wrist_yaw">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="0.4"/>
      <inertia ixx="0.015" ixy="0" ixz="0" iyy="0.015" iyz="0" izz="0.015"/>
    </inertial>
  </link>
  <link name="wrist_pitch">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="0.35"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>

  <joint name="tx" type="prismatic">
    <parent link="base"/><child link="stage_x"/>
    <origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-0.3" upper="0.3" effort="80" velocity="2"/>
    <dynamics damping="0.1"/>
  </joint>
  <joint name="ty" type="prismatic">
    <parent link="stage_x"/><child link="stage_y"/>
    <origin xyz="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-0.3" upper="0.3" effort="80" velocity="2"/>
    <dynamics damping="0.1"/>
  </joint>
  <joint name="tz" type="prismatic">
    <parent link="stage_y"/><child link="stage_z"/>
    <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-0.3" upper="0.3" effort="80" velocity="2"/>
    <dynamics damping="0.1"/>
  </joint>
  <joint name="yaw" type="revolute">
    <parent link="stage_z"/><child link="wrist_yaw"/>
    <origin xyz="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="20" velocity="6"/>
    <dynamics damping="0.02"/>
  </joint>
  <joint name="pitch" type="revolute">
    <parent link="wrist_yaw"/><child link="wrist_pitch"/>
    <origin xyz="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-1.57" upper="1.57" effort="20" velocity="6"/>
    <dynamics damping="0.02"/>
  </joint>

  <transmission name="tx_drive">
    <type>transmission_interface/SimpleTransmission</type>
    <joint name="tx"/>
    <actuator name="tx_motor"><mechanicalReduction>20</mechanicalReduction></actuator>
  </transmission>
  <transmission name="ty_drive">
    <type>transmission_interface/SimpleTransmission</type>
    <joint name="ty"/>
    <actuator name="ty_motor"><mechanicalReduction>20</mechanicalReduction></actuator>
  </transmission>
  <transmission name="tz_drive">
    <type>transmission_interface/SimpleTransmission</type>
    <joint name="tz"/>
    <actuator name="tz_motor"><mechanicalReduction>25</mechanicalReduction></actuator>
  </transmission>
  <transmission name="yaw_drive">
    <type>transmission_interface/SimpleTransmission</type>
    <joint name="yaw"/>
    <actuator name="yaw_motor"><mechanicalReduction>50</mechanicalReduction></actuator>
  </transmission>
  <transmission name="pitch_drive">
    <type>transmission_interface/SimpleTransmission</type>
    <joint name="pitch"/>
    <actuator name="pitch_motor"><mechanicalReduction>50</mechanicalReduction></actuator>
  </transmission>
</robot>
"""


def _make_material(
    material_id: str,
    density_kg_m3: float,
    *,
    viscosity_pa_s: float | None = None,
) -> MaterialRecord:
    properties: dict[str, MaterialConstant] = {
        "density": MaterialConstant(
            density_kg_m3,
            KILOGRAM_PER_CUBIC_METER,
            source_id=f"{material_id}-density",
        )
    }
    if viscosity_pa_s is not None:
        properties["dynamic_viscosity"] = MaterialConstant(
            viscosity_pa_s,
            PASCAL_SECOND,
            source_id=f"{material_id}-viscosity",
        )
    return MaterialRecord.create(
        material_id,
        "2026.1",
        {"bulk": 1.0},
        source_ids=(f"{material_id}-spec",),
        properties=properties,
    )


def _build_arm_rig() -> tuple[
    RobotAdaptation[URDFFormatEvidence],
    PreparedRoboticMagnetRig,
    ArmMagnetTrackingController,
]:
    adaptation = parse_urdf_text(
        _MAGNET_ARM_URDF,
        root_policy="fixed_world",
        transmissions="parse",
        actuator_rotor_inertias={
            "tx_motor": 1.0e-4,
            "ty_motor": 1.0e-4,
            "tz_motor": 1.2e-4,
            "yaw_motor": 5.0e-5,
            "pitch_motor": 5.0e-5,
        },
        motors=(
            URDFJointMotor("m_tx", "tx", gear=1.0),
            URDFJointMotor("m_ty", "ty", gear=1.0),
            URDFJointMotor("m_tz", "tz", gear=1.0),
            URDFJointMotor("m_yaw", "yaw", gear=1.0),
            URDFJointMotor("m_pitch", "pitch", gear=1.0),
        ),
    )
    if not adaptation.report.valid:
        raise RuntimeError(f"URDF adaptation failed: {adaptation.report.status}")

    cylinder_magnet = FinitePermanentMagnetFieldProvider(
        "cylinder",
        1.2,
        (0.015, 0.03),
        dipole_axis_body=(1.0, 0.0, 0.0),
    )
    rig = RoboticMagnetRigPlan(
        adaptation.model,
        "wrist_pitch",
        cylinder_magnet,
    ).prepare()
    controller = ArmMagnetTrackingController(
        rig,
        observation_source="ground-truth",
        standoff_distance_m=0.07,
        standoff_direction=(0.0, 0.0, 1.0),
        iterations=12,
        position_tolerance_m=1.0e-4,
        alignment_tolerance_rad=1.0e-2,
    )
    return adaptation, rig, controller


def _build_swimmer_stepper(
    rig: PreparedRoboticMagnetRig,
    init_pos: Array,
    q_arm: Array,
) -> PreparedMicrorobotStepper:
    screw = HelicalScrew(
        radius=3.0e-4,
        length=1.4e-3,
        normalized_wavenumber=0.8,
        modulation=0.25,
        starts=3,
        feature_id="tracked_helical_swimmer",
    ).compile()
    surface_disc = SurfaceQuadraturePlan(
        3.5e-4,
        mode="parametric-rings",
        contact_group_count=8,
    ).prepare(screw)
    viscosity_pa_s = 1.0e-2
    hydro = MRSHydrodynamicResistancePlan(screw, surface_disc, viscosity=viscosity_pa_s)

    # Align the permanent dipole with the initial field at the swimmer so tracking
    # begins inside the synchronous low-Re regime (Re << 0.1, phase lag < pi/2).
    b0 = rig.evaluate_field_at_target(q_arm, init_pos).field_t[0]
    b0_unit = b0 / jnp.linalg.norm(b0)
    moment_mag_a_m2 = 1.5e-8

    body_spec = MicrorobotBodySpec(
        screw,
        _make_material("swimmer-resin", 5000.0),
        PermanentMagnetResponsePlan(moment_body_a_m2=moment_mag_a_m2 * b0_unit),
    )
    environment = MicrorobotEnvironmentSpec(
        _make_material("blood-analog", 1050.0, viscosity_pa_s=viscosity_pa_s)
    )
    return MicrorobotSimulationPlan(
        body_spec,
        environment,
        hydro,
        rig,
        rigid_stepper=RigidImplicitResistanceStepPlan(body_spec.bodies),
        surface_spacing_m=3.5e-4,
    ).prepare()


def _run_tracking_loop(
    rig: PreparedRoboticMagnetRig,
    controller: ArmMagnetTrackingController,
    stepper: PreparedMicrorobotStepper,
    init_state: MicrorobotState,
    q_arm_init: Array,
    *,
    dt_s: float,
    num_steps: int,
) -> dict[str, object]:
    dtype = jnp.float64
    slot = rig.mount_body_slot
    v_zero = jnp.zeros((rig.robot.articulation.nv,), dtype=dtype)
    effort_zero = jnp.zeros((rig.robot.articulation.nv,), dtype=dtype)
    gravity_zero = jnp.zeros((3,), dtype=dtype)

    @jax.jit
    def track_and_step(
        curr_state: MicrorobotState,
        curr_q: Array,
        desired_axis: Array,
    ) -> tuple[ArmMagnetTrackingResult, MicrorobotStepResult]:
        swimmer_pos = curr_state.kinematics.position[0]
        tracking = controller.track(curr_q, swimmer_pos, desired_axis)
        step_res = stepper.step(
            curr_state,
            MicrorobotCommand(arm_configuration=tracking.arm_configuration),
            dt_s,
        )
        return tracking, step_res

    @jax.jit
    def aba_reaction_shift(
        q_val: Array,
        target_pos: Array,
        swimmer_wrench_6: Array,
    ) -> tuple[Array, Array]:
        fk = rig.robot.articulation.forward_kinematics(q_val)
        x_body_com = fk.bodies.position[slot]
        dyn_loaded = rig.arm_forward_dynamics(
            q_val, v_zero, effort_zero, gravity_zero, target_pos, swimmer_wrench_6
        )
        dyn_free = rig.robot.forward_dynamics(q_val, v_zero, effort_zero, gravity_zero)
        shift = jnp.linalg.norm(dyn_loaded.acceleration - dyn_free.acceleration)
        return x_body_com, shift

    state = init_state
    q_arm = q_arm_init
    max_pos_err = 0.0
    max_align_err = 0.0
    max_linear_mom_res = 0.0
    max_angular_mom_res = 0.0
    last_reciprocal_force = np.zeros((3,), dtype=np.float64)
    last_reciprocal_torque = np.zeros((3,), dtype=np.float64)
    last_accel_shift = 0.0
    all_converged = True
    last_diagnostics: list[str] = []
    last_within_regime = True

    for step_idx in range(num_steps):
        angle = 0.15 * float(step_idx)
        desired_axis = jnp.asarray([math.cos(angle), math.sin(angle), 0.15], dtype=dtype)
        swimmer_pos = state.kinematics.position[0]
        tracking, step_res = track_and_step(state, q_arm, desired_axis)
        q_arm = tracking.arm_configuration
        all_converged = all_converged and bool(np.asarray(tracking.converged))
        max_pos_err = max(max_pos_err, float(np.asarray(tracking.position_error_m)))
        max_align_err = max(
            max_align_err, float(np.asarray(tracking.alignment_error_rad))
        )

        state = step_res.state
        last_within_regime = bool(np.asarray(step_res.validity.all_within_regime))
        last_diagnostics = [diag.message for diag in step_res.validity.to_diagnostics()]

        if step_res.reciprocal_arm_load is None:
            raise RuntimeError(
                "Expected reciprocal_arm_load for PreparedRoboticMagnetRig"
            )
        f_sw = step_res.magnetic_wrench.force_n[0]
        t_sw = step_res.magnetic_wrench.torque_nm[0]
        f_arm = step_res.reciprocal_arm_load.force[slot]
        t_arm_com = step_res.reciprocal_arm_load.torque[slot]

        sw_wrench_6 = jnp.concatenate((f_sw, t_sw), axis=0)
        x_body_com, accel_shift = aba_reaction_shift(q_arm, swimmer_pos, sw_wrench_6)
        lin_res = float(np.asarray(jnp.linalg.norm(f_sw + f_arm)))
        ang_res = float(
            np.asarray(
                jnp.linalg.norm(
                    t_sw
                    + jnp.cross(swimmer_pos, f_sw)
                    + t_arm_com
                    + jnp.cross(x_body_com, f_arm)
                )
            )
        )
        max_linear_mom_res = max(max_linear_mom_res, lin_res)
        max_angular_mom_res = max(max_angular_mom_res, ang_res)
        last_reciprocal_force = np.asarray(f_arm, dtype=np.float64)
        last_reciprocal_torque = np.asarray(t_arm_com, dtype=np.float64)
        last_accel_shift = float(np.asarray(accel_shift))

    return {
        "reciprocal_reaction": {
            "aba_acceleration_shift_norm": last_accel_shift,
            "link_force_n": last_reciprocal_force.tolist(),
            "link_torque_com_nm": last_reciprocal_torque.tolist(),
            "max_angular_momentum_residual_nm": max_angular_mom_res,
            "max_linear_momentum_residual_n": max_linear_mom_res,
        },
        "tracking": {
            "all_converged": all_converged,
            "max_alignment_error_rad": max_align_err,
            "max_position_error_m": max_pos_err,
            "observation_source": controller.observation_source,
            "steps": num_steps,
        },
        "validity": {
            "all_within_regime": last_within_regime,
            "diagnostic_messages": last_diagnostics,
        },
    }


def main() -> None:
    """Parse URDF arm, mount finite cylinder magnet, track swimmer, verify reaction."""
    dtype = jnp.float64
    adaptation, rig, controller = _build_arm_rig()
    init_pos = jnp.asarray([0.01, 0.005, 0.0], dtype=dtype)
    q_arm = jnp.asarray([0.01, 0.005, 0.07, 0.0, 0.0], dtype=dtype)
    stepper = _build_swimmer_stepper(rig, init_pos, q_arm)
    state = stepper.initial_state(position=init_pos)
    metrics = _run_tracking_loop(
        rig, controller, stepper, state, q_arm, dt_s=5.0e-3, num_steps=4
    )
    reflected_armature = {
        tx.joint: float(tx.reflected_armature_kg_m2)
        for tx in adaptation.evidence.transmissions
    }
    summary = {
        "arm_urdf": {
            "mount_frame": rig.mount_frame,
            "nq": rig.robot.articulation.nq,
            "reflected_armature_kg_m2": reflected_armature,
            "transmission_policy": adaptation.evidence.transmission_policy,
        },
        **metrics,
    }
    print(json.dumps(summary, allow_nan=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
