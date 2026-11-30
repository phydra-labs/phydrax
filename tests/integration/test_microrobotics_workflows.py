#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""End-to-end multiphysics integration workflows for ``applications.microrobotics``."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax.applications as applications
from phydrax._physical import DimensionalScaleContract
from phydrax.applications import microrobotics
from phydrax.applications.contact import ImplicitConfinementContactPlan
from phydrax.applications.microrobotics import (
    analyze_step_out,
    ArmMagnetTrackingController,
    make_womersley_background_velocity,
    MicrorobotBodySpec,
    MicrorobotCommand,
    MicrorobotEnvironmentSpec,
    MicrorobotPlantAdapter,
    MicrorobotPlantParameters,
    MicrorobotSimulationPlan,
    MicrorobotState,
    MicrorobotValidityThresholds,
    observe_magnetic_phase,
    RoboticMagnetRigPlan,
    StepOutAvoidanceController,
)
from phydrax.applications.microrobotics._step import (
    _observe_body_magnetic_phase,
    _prepare_rollout_commands,
)
from phydrax.applications.robotics import (
    lower_native_robot_tree,
    mount_spinner_rotor,
    NativeRobotModel,
    NativeTreeJoint,
    RobotFramePlan,
    RobotNameIDMap,
)
from phydrax.applications.solid_mechanics._rod_advanced_actuation import (
    MagneticRodActuationPlan,
)
from phydrax.applications.solid_mechanics._rod_dynamics import prepare_rod, RodPlan
from phydrax.applications.solid_mechanics._rod_floating import (
    floating_reduced_rod_forward_dynamics,
    FloatingReducedRodDirectLoad,
    FloatingReducedRodPlan,
    FloatingReducedRodState,
    prepare_floating_reduced_rod,
)
from phydrax.applications.solid_mechanics._rod_reduced_basis import RodStrainBasisPlan
from phydrax.applications.solid_mechanics._rod_reduction import ReducedRodPlan
from phydrax.discretization.contact import (
    ContinuousSupportConfinementWitnessPlan,
    VesselConfinementGeometry,
)
from phydrax.discretization.particle import (
    JointArmaturePlan,
    RigidBodyKinematics,
    RigidImplicitResistanceStepPlan,
    ScalarJointDampingPlan,
)
from phydrax.dynamics import PlantStepContext
from phydrax.electromagnetics import (
    EMNSFieldProvider,
    FinitePermanentMagnetFieldProvider,
    PermanentMagnetResponsePlan,
    SuperparamagneticResponsePlan,
    UniformWaveformMagneticFieldProvider,
    UniformWaveformState,
)
from phydrax.equations._lattice_boltzmann_profiles import (
    WomersleyVelocityParameters,
    WomersleyVelocityProfilePlan,
)
from phydrax.geometry import (
    HelicalScrew,
    ParameterId,
    Sphere,
    SurfaceQuadraturePlan,
    VesselLumen,
)
from phydrax.materials import MaterialConstant, MaterialRecord, PropertyValidityRange
from phydrax.phoresis import magnetophoretic_force_from_provider
from phydrax.qualification._application_portfolio import _PORTFOLIO_PATTERNS
from phydrax.solver import (
    AnalyticalStokesResistancePlan,
    MRSHydrodynamicResistancePlan,
    ResistiveForceTheoryPlan,
)
from phydrax.units import (
    KELVIN,
    KILOGRAM_PER_CUBIC_METER,
    KILOPASCAL,
    METER,
    PASCAL_SECOND,
)


def _make_material(
    material_id: str,
    density_kg_m3: float,
    *,
    viscosity_pa_s: float | None = None,
    validity: PropertyValidityRange | None = None,
) -> MaterialRecord:
    props: dict[str, MaterialConstant] = {
        "density": MaterialConstant(
            density_kg_m3,
            KILOGRAM_PER_CUBIC_METER,
            source_id=f"{material_id}-density",
        )
    }
    if viscosity_pa_s is not None:
        props["dynamic_viscosity"] = MaterialConstant(
            viscosity_pa_s,
            PASCAL_SECOND,
            source_id=f"{material_id}-viscosity",
        )
    return MaterialRecord.create(
        material_id,
        "2026.1",
        {"bulk": 1.0},
        source_ids=(f"{material_id}-spec",),
        properties=props,
        validity=validity,
    )


def _make_gantry_wrist_robot_with_spinner() -> NativeRobotModel:
    """3-axis prismatic gantry + 2-axis revolute wrist + spinning magnet rotor."""
    body_names = RobotNameIDMap(
        ("base", "stage_x", "stage_y", "stage_z", "wrist_pitch", "wrist_yaw")
    )
    masses = np.asarray([10.0, 1.2, 1.0, 0.8, 0.3, 0.4], dtype=np.float64)
    inertias = np.stack(
        (
            np.eye(3, dtype=np.float64),
            0.05 * np.eye(3, dtype=np.float64),
            0.04 * np.eye(3, dtype=np.float64),
            0.03 * np.eye(3, dtype=np.float64),
            0.010 * np.eye(3, dtype=np.float64),
            0.015 * np.eye(3, dtype=np.float64),
        ),
        axis=0,
    )
    positions = np.zeros((6, 3), dtype=np.float64)
    orientations = np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (6, 1))
    joints = (
        NativeTreeJoint("tx", "prismatic", "base", "stage_x", axis=(1.0, 0.0, 0.0)),
        NativeTreeJoint("ty", "prismatic", "stage_x", "stage_y", axis=(0.0, 1.0, 0.0)),
        NativeTreeJoint("tz", "prismatic", "stage_y", "stage_z", axis=(0.0, 0.0, 1.0)),
        NativeTreeJoint("yaw", "hinge", "stage_z", "wrist_yaw", axis=(0.0, 0.0, 1.0)),
        NativeTreeJoint(
            "pitch", "hinge", "wrist_yaw", "wrist_pitch", axis=(0.0, 1.0, 0.0)
        ),
    )
    frames = RobotFramePlan(
        RobotNameIDMap(("rotor_mount",)),
        np.asarray([int(body_names.id_for_name("wrist_pitch"))], dtype=np.int64),
        np.asarray([[0.0, 0.0, 0.0]], dtype=np.float64),
        np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    joint_names = RobotNameIDMap(("pitch", "tx", "ty", "tz", "yaw"))
    damping = ScalarJointDampingPlan(
        np.asarray([int(joint_names.id_for_name("yaw"))], dtype=np.int64),
        np.asarray([0.02], dtype=np.float64),
    )
    armature = JointArmaturePlan(
        np.asarray([0.01, 0.05, 0.05, 0.05, 0.01], dtype=np.float64),
        joint_ids=np.asarray(
            [
                int(joint_names.id_for_name("pitch")),
                int(joint_names.id_for_name("tx")),
                int(joint_names.id_for_name("ty")),
                int(joint_names.id_for_name("tz")),
                int(joint_names.id_for_name("yaw")),
            ],
            dtype=np.int64,
        ),
    )
    arm = lower_native_robot_tree(
        "magnetic-gantry-arm",
        body_names,
        masses,
        inertias,
        positions,
        orientations,
        "base",
        joints,
        DimensionalScaleContract.si(),
        frames,
        damping=damping,
        armature=armature,
    )
    return mount_spinner_rotor(
        arm,
        parent_frame="rotor_mount",
        spinner_name="magnet_spinner",
        spin_axis_in_frame=(0.0, 0.0, 1.0),
        rotor_mass_kg=0.25,
        rotor_inertia_about_com_kg_m2=np.diag([0.004, 0.004, 0.006]),
        com_offset_in_frame_m=(0.0, 0.0, 0.015),
        max_spin_rate_rad_s=200.0,
        damping=0.001,
        effort_limit=2.0,
        extra_frames=(("magnet_tip", (0.0, 0.0, 0.01), (1.0, 0.0, 0.0, 0.0)),),
    )


def test_microrobotics_package_and_portfolio_registration() -> None:
    """Deferred package export and robotics portfolio registration are wired."""
    assert applications.microrobotics is microrobotics
    assert "microrobotics" in applications.__all__
    assert "microrobotics" in _PORTFOLIO_PATTERNS["robotics"]


@pytest.mark.strict_jax
def test_workflow1_helical_screw_step_out_and_checkpointed_grad() -> None:
    """Workflow 1A/1C: Helical screw step-out, governor, and checkpointed grad wrt nu."""
    dtype = jnp.float64
    screw = HelicalScrew(
        radius=3.5e-5,
        length=1.8e-4,
        normalized_wavenumber=1.2,
        modulation=0.25,
        starts=3,
        center=(0.0, 0.0, 0.0),
        orientation=(1.0, 0.0, 0.0, 0.0),
        feature_id="helical_swimmer",
    ).compile()
    body_mat = _make_material("ndfeb-resin", 5200.0)
    fluid_validity = PropertyValidityRange(
        {"temperature": (280.0, 330.0, KELVIN)},
        source_id="blood-analog-range",
        exceedance="refuse",
    )
    fluid_mat = _make_material(
        "blood-analog",
        1050.0,
        viscosity_pa_s=1.0e-2,
        validity=fluid_validity,
    )

    # Out-of-range temperature must be refused by MicrorobotEnvironmentSpec.
    with pytest.raises(ValueError, match="outside declared validity range"):
        MicrorobotEnvironmentSpec(fluid_mat, temperature_k=360.0)

    # Align body dipole with B(phase=0) so synchronous locking starts cleanly.
    waveform = UniformWaveformMagneticFieldProvider("rotating", axis=(1.0, 0.0, 0.0))
    b0 = 0.01
    b_init = waveform.evaluate(
        jnp.zeros((1, 3), dtype=dtype),
        UniformWaveformState(
            amplitude_t=jnp.asarray(b0, dtype=dtype),
            phase_rad=jnp.asarray(0.0, dtype=dtype),
            frequency_hz=jnp.asarray(0.0, dtype=dtype),
        ),
        jnp.asarray(0.0, dtype=dtype),
    ).field_t[0]
    b_unit = b_init / jnp.linalg.norm(b_init)

    surface_disc = SurfaceQuadraturePlan(
        3.0e-5,
        mode="parametric-rings",
        contact_group_count=8,
    ).prepare(screw)
    hydro = MRSHydrodynamicResistancePlan(screw, surface_disc, viscosity=1.0e-2)
    res0 = hydro.evaluate((0.0, 0.0, 0.0), jnp.eye(3, dtype=dtype))
    assert bool(res0.is_spd)

    # Choose dipole magnitude so analytical step-out frequency is ~10 Hz.
    target_f_so = 10.0
    r_tt = res0.resistance_6x6[:3, :3]
    r_tr = res0.resistance_6x6[:3, 3:]
    r_rr = res0.resistance_6x6[3:, 3:]
    schur_xx = float((r_rr - r_tr.T @ jnp.linalg.solve(r_tt, r_tr))[0, 0])
    moment_mag = (2.0 * math.pi * target_f_so * schur_xx) / b0

    mag_response = PermanentMagnetResponsePlan(moment_body_a_m2=moment_mag * b_unit)
    body_spec = MicrorobotBodySpec(screw, body_mat, mag_response)
    expected_mass = 5200.0 * float(screw.mass_properties().volume)
    np.testing.assert_allclose(float(body_spec.body_mass_kg), expected_mass, rtol=1.0e-12)

    vessel = VesselLumen(
        "straight-cylinder",
        radius=2.0e-4,
        length=4.0e-3,
        axis=(1.0, 0.0, 0.0),
        center=(0.0, 0.0, 0.0),
    ).compile()
    quiescent_env = MicrorobotEnvironmentSpec(fluid_mat, vessel=vessel)
    rigid_stepper = RigidImplicitResistanceStepPlan(body_spec.bodies)

    # Analytical step-out analysis vs numerical rollout below and above f_so.
    analysis = analyze_step_out(
        res0.resistance_6x6,
        mag_response,
        b0,
        spin_axis=(1.0, 0.0, 0.0),
        frequencies_hz=jnp.asarray([4.0, 10.0, 25.0], dtype=dtype),
    )
    f_so = float(analysis.step_out_frequency_hz)
    np.testing.assert_allclose(f_so, target_f_so, rtol=1.0e-6)
    assert float(analysis.forward_speeds_m_s[1]) > float(analysis.forward_speeds_m_s[0])
    assert float(analysis.forward_speeds_m_s[2]) < float(analysis.forward_speeds_m_s[1])

    stepper_q = MicrorobotSimulationPlan(
        body_spec,
        quiescent_env,
        hydro,
        waveform,
        rigid_stepper=rigid_stepper,
        surface_spacing_m=3.0e-5,
    ).prepare()

    init_kin = RigidBodyKinematics(
        jnp.zeros((1, 3), dtype=dtype),
        jnp.zeros((1, 3), dtype=dtype),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=dtype),
        jnp.zeros((1, 3), dtype=dtype),
    )
    init_state = MicrorobotState(jnp.asarray(0.0, dtype=dtype), init_kin)

    rollout_40 = jax.jit(lambda st, cmd, dt_val: stepper_q.rollout(st, cmd, dt_val, 40))

    # Synchronous drive at 0.4 * f_so = 4 Hz
    f_sync = 0.4 * f_so
    cmd_sync = MicrorobotCommand(
        field_amplitude_t=jnp.asarray(b0, dtype=dtype),
        field_frequency_hz=jnp.asarray(f_sync, dtype=dtype),
    )
    roll_sync = rollout_40(init_state, cmd_sync, jnp.asarray(4.0e-3, dtype=dtype))
    assert not bool(jnp.any(roll_sync.stepped_out))
    assert bool(roll_sync.validity.all_within_regime)
    omega_sync_num = float(jnp.mean(roll_sync.angular_velocities[-12:, 0]))
    vx_sync_num = float(jnp.mean(roll_sync.velocities[-12:, 0]))
    omega_sync_expected = 2.0 * math.pi * f_sync
    # Theoretical axial speed from chiral coupling: v = -R_TT^-1 R_TR omega_x
    expected_vx = float(-jnp.linalg.solve(r_tt, r_tr[:, 0])[0] * omega_sync_expected)
    np.testing.assert_allclose(omega_sync_num, omega_sync_expected, rtol=5.0e-2)
    np.testing.assert_allclose(vx_sync_num, expected_vx, rtol=5.0e-2)
    assert abs(vx_sync_num) > 0.0

    # Over-speed drive at 2.5 * f_so = 25 Hz: steps out, drops below synchronous speed!
    f_over = 2.5 * f_so
    cmd_over = MicrorobotCommand(
        field_amplitude_t=jnp.asarray(b0, dtype=dtype),
        field_frequency_hz=jnp.asarray(f_over, dtype=dtype),
    )
    roll_over = rollout_40(init_state, cmd_over, jnp.asarray(3.0e-3, dtype=dtype))
    assert bool(jnp.any(roll_over.stepped_out))
    omega_over_num = float(jnp.mean(roll_over.angular_velocities[-20:, 0]))
    assert omega_over_num < 0.6 * (2.0 * math.pi * f_over)
    assert not bool(roll_over.validity.all_within_regime)
    watch_map = {w.spec.watch_id: w for w in roll_over.validity.watches}
    assert not bool(watch_map["stepped_out"].within_regime)

    # Step-out avoidance controller throttles over-speed back into synchronous band.
    governor = StepOutAvoidanceController(f_so, safety_margin=0.8)
    over_step = stepper_q.step(roll_over.final_state, cmd_over, 3.0e-3)
    gov_cmd = governor.compute_command(
        f_over,
        over_step.phase_observation,
        desired_amplitude_t=b0,
    )
    assert bool(gov_cmd.throttled)
    assert float(gov_cmd.frequency_hz) <= 0.8 * f_so + 1.0e-12

    # Exact jax.grad through checkpointed rollout wrt helical screw wavenumber nu
    # (live body_geometry override requires overdamped regime; inertial-implicit fails closed).
    nu_param_id = ParameterId("helical_swimmer", "normalized_wavenumber")
    with pytest.raises(ValueError, match="overdamped"):
        stepper_q.step(
            init_state,
            cmd_sync,
            4.0e-3,
            body_geometry=screw.with_parameters(
                {nu_param_id: jnp.asarray(1.2, dtype=dtype)}
            ),
        )

    overdamped_stepper = MicrorobotSimulationPlan(
        body_spec,
        quiescent_env,
        hydro,
        waveform,
        rigid_stepper=RigidImplicitResistanceStepPlan(
            body_spec.bodies, regime="overdamped"
        ),
        surface_spacing_m=3.0e-5,
    ).prepare()

    @jax.jit
    def swim_displacement_vs_nu(nu_val: Array) -> Array:
        live_screw = screw.with_parameters({nu_param_id: nu_val})
        traj = overdamped_stepper.rollout(
            init_state,
            cmd_sync,
            4.0e-3,
            8,
            checkpointed=True,
            checkpoint_block_size=4,
            body_geometry=live_screw,
        )
        return traj.final_state.kinematics.position[0, 0]

    nu0 = jnp.asarray(1.2, dtype=dtype)
    grad_nu = float(jax.grad(swim_displacement_vs_nu)(nu0))
    eps = 1.0e-4
    fd_nu = float(
        swim_displacement_vs_nu(jnp.asarray(1.2 + eps, dtype=dtype))
        - swim_displacement_vs_nu(jnp.asarray(1.2 - eps, dtype=dtype))
    ) / (2.0 * eps)
    assert math.isfinite(grad_nu) and abs(fd_nu) > 1.0e-12
    np.testing.assert_allclose(grad_nu, fd_nu, rtol=1.0e-4, atol=1.0e-14)


def test_workflow1_womersley_pulsatile_flow_and_confinement() -> None:
    """Workflow 1B: Helical screw in Womersley pulsatile flow with wall confinement."""
    dtype = jnp.float64
    screw = HelicalScrew(
        radius=3.5e-5,
        length=1.8e-4,
        normalized_wavenumber=1.2,
        modulation=0.25,
        starts=3,
        center=(0.0, 0.0, 0.0),
        orientation=(1.0, 0.0, 0.0, 0.0),
        feature_id="helical_womersley",
    ).compile()
    body_mat = _make_material("ndfeb-resin", 5200.0)
    fluid_mat = _make_material("blood-analog", 1050.0, viscosity_pa_s=1.0e-2)
    waveform = UniformWaveformMagneticFieldProvider("rotating", axis=(1.0, 0.0, 0.0))
    mag_response = PermanentMagnetResponsePlan(moment_body_a_m2=(0.0, 2.0e-10, 0.0))
    body_spec = MicrorobotBodySpec(screw, body_mat, mag_response)

    vessel = VesselLumen(
        "straight-cylinder",
        radius=2.0e-4,
        length=4.0e-3,
        axis=(1.0, 0.0, 0.0),
        center=(0.0, 0.0, 0.0),
    ).compile()
    womersley_plan = WomersleyVelocityProfilePlan(3, 0)
    womersley_params = WomersleyVelocityParameters(
        jnp.zeros((3,), dtype=dtype),
        2.0e-4,
        2.0 * math.pi * 1.0,
        1.5,
        5.0e-5,
    )
    womersley_fn = make_womersley_background_velocity(womersley_plan, womersley_params)
    pulsatile_env = MicrorobotEnvironmentSpec(
        fluid_mat,
        vessel=vessel,
        background_velocity_fn=womersley_fn,
    )

    surface_disc = SurfaceQuadraturePlan(
        3.0e-5,
        mode="parametric-rings",
        contact_group_count=8,
    ).prepare(screw)
    hydro = MRSHydrodynamicResistancePlan(screw, surface_disc, viscosity=1.0e-2)
    vessel_conf = VesselConfinementGeometry(vessel)
    witness = ContinuousSupportConfinementWitnessPlan(
        screw,
        surface_disc,
        vessel_conf,
        margin_m=0.0,
        activation_distance_m=2.0e-6,
    )
    confinement = ImplicitConfinementContactPlan(
        witness,
        law="inelastic-cone",
        position_projection_passes=2,
        pgs_iterations=25,
    )
    rigid_stepper = RigidImplicitResistanceStepPlan(body_spec.bodies)
    stepper_w = MicrorobotSimulationPlan(
        body_spec,
        pulsatile_env,
        hydro,
        waveform,
        rigid_stepper=rigid_stepper,
        confinement_contact=confinement,
        surface_spacing_m=3.0e-5,
    ).prepare()

    near_wall_kin = RigidBodyKinematics(
        jnp.asarray([[0.0, 1.4e-4, 0.0]], dtype=dtype),
        jnp.zeros((1, 3), dtype=dtype),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=dtype),
        jnp.zeros((1, 3), dtype=dtype),
    )
    near_wall_state = MicrorobotState(jnp.asarray(0.0, dtype=dtype), near_wall_kin)
    cmd = MicrorobotCommand(
        field_amplitude_t=jnp.asarray(0.01, dtype=dtype),
        field_frequency_hz=jnp.asarray(4.0, dtype=dtype),
    )
    roll_w = stepper_w.rollout(near_wall_state, cmd, 4.0e-3, 10)
    assert bool(jnp.all(roll_w.min_gaps_m >= -1.0e-6))
    assert float(jnp.max(jnp.abs(roll_w.velocities[:, 0]))) > 1.0e-6
    expected_watches = {
        "max_reynolds_number",
        "min_wall_gap_over_spacing",
        "max_phase_lag_rad",
        "stepped_out",
        "field_cancellation_ratio",
        "dipole_near_field_ratio",
        "contact_touching",
        "contact_unconverged",
        "resistance_min_eigenvalue",
    }
    assert {w.spec.watch_id for w in roll_w.validity.watches} == expected_watches
    assert bool(roll_w.validity.all_within_regime)
    assert roll_w.validity.to_diagnostics() == ()

    # Pushing closer to the wall triggers min_wall_gap_over_spacing diagnostic.
    tight_kin = RigidBodyKinematics(
        jnp.asarray([[0.0, 1.54e-4, 0.0]], dtype=dtype),
        jnp.zeros((1, 3), dtype=dtype),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=dtype),
        jnp.zeros((1, 3), dtype=dtype),
    )
    tight_res = stepper_w.step(
        MicrorobotState(jnp.asarray(0.0, dtype=dtype), tight_kin), cmd, 4.0e-3
    )
    assert not bool(tight_res.validity.all_within_regime)
    assert any(
        "min_wall_gap_over_spacing" in diag.message
        for diag in tight_res.validity.to_diagnostics()
    )


@pytest.mark.strict_jax
def test_workflow2_robot_arm_spinner_magnet_tracking_and_reciprocal_load() -> None:
    """Workflow 2: Robot arm + spinner + finite cylinder magnet -> helical swimmer."""
    dtype = jnp.float64
    robot_model = _make_gantry_wrist_robot_with_spinner()
    cylinder_magnet = FinitePermanentMagnetFieldProvider(
        "cylinder",
        1.2,
        (0.015, 0.03),
        dipole_axis_body=(1.0, 0.0, 0.0),
    )
    rig = RoboticMagnetRigPlan(
        robot_model,
        "magnet_tip",
        cylinder_magnet,
    ).prepare()

    q0 = jnp.asarray([0.02, -0.01, 0.08, 0.2, -0.15, 0.4], dtype=dtype)
    target_pos = jnp.asarray([0.01, 0.005, 0.0], dtype=dtype)

    # Verify Maxwell vacuum invariants (div B == 0, curl B == 0) from finite cylinder.
    sample = rig.evaluate_field_at_target(q0, target_pos)
    grad_b = sample.gradient_t_per_m[0]
    div_b = float(jnp.trace(grad_b))
    curl_b = grad_b - grad_b.T
    b_scale = float(jnp.linalg.norm(grad_b))
    assert b_scale > 1.0e-4
    assert abs(div_b) <= 1.0e-5 * b_scale
    assert float(jnp.max(jnp.abs(curl_b))) <= 1.0e-5 * b_scale

    # Verify exact arm_magnetic_field_jacobian against central finite differences.
    eval_field_jit = jax.jit(lambda q: rig.evaluate_field_at_target(q, target_pos))
    db_dq, dgrad_dq = jax.jit(lambda q: rig.arm_magnetic_field_jacobian(q, target_pos))(
        q0
    )
    nq = rig.robot.articulation.nq
    assert db_dq.shape == (3, nq)
    assert dgrad_dq.shape == (3, 3, nq)
    eps = 1.0e-6
    for idx in range(nq):
        dq = jnp.zeros((nq,), dtype=dtype).at[idx].set(eps)
        sp = eval_field_jit(q0 + dq)
        sm = eval_field_jit(q0 - dq)
        fd_b = (sp.field_t[0] - sm.field_t[0]) / (2.0 * eps)
        fd_g = (sp.gradient_t_per_m[0] - sm.gradient_t_per_m[0]) / (2.0 * eps)
        np.testing.assert_allclose(db_dq[:, idx], fd_b, rtol=1.0e-5, atol=1.0e-9)
        np.testing.assert_allclose(dgrad_dq[:, :, idx], fd_g, rtol=1.0e-5, atol=1.0e-8)

    # Operational-space tracking with explicit observation_source provenance.
    ctrl_gt = ArmMagnetTrackingController(
        rig,
        observation_source="ground-truth",
        standoff_distance_m=0.07,
        standoff_direction=(0.0, 0.0, 1.0),
        iterations=25,
        position_tolerance_m=1.0e-4,
        alignment_tolerance_rad=1.0e-2,
    )
    ctrl_img = ArmMagnetTrackingController(
        rig,
        observation_source="estimated-imaging",
        standoff_distance_m=0.07,
        standoff_direction=(0.0, 0.0, 1.0),
        iterations=25,
        position_tolerance_m=1.0e-4,
        alignment_tolerance_rad=1.0e-2,
    )
    assert ctrl_gt.controller_id != ctrl_img.controller_id

    desired_axis = jnp.asarray([0.6, 0.8, 0.0], dtype=dtype)
    q_seed = jnp.asarray([0.0, 0.0, 0.06, 0.1, 0.05, 0.1], dtype=dtype)
    track_gt = ctrl_gt.track(q_seed, target_pos, desired_axis)
    track_img = ctrl_img.track(
        q_seed,
        target_pos + jnp.asarray([2.0e-4, -1.0e-4, 0.0], dtype=dtype),
        desired_axis,
    )
    assert track_gt.observation_source == "ground-truth"
    assert track_img.observation_source == "estimated-imaging"
    assert bool(track_gt.converged)
    assert float(track_gt.position_error_m) < 1.0e-4
    assert float(track_gt.alignment_error_rad) < 1.0e-2

    # Coupled swimmer step + exact Newton's 3rd law reciprocal load on arm joints.
    screw = HelicalScrew(
        radius=3.0e-4,
        length=1.4e-3,
        normalized_wavenumber=0.6,
        modulation=0.25,
        starts=3,
    ).compile()
    body_mat = _make_material("swimmer-mat", 5000.0)
    fluid_mat = _make_material("water-mat", 1000.0, viscosity_pa_s=2.0e-3)
    mag_resp = PermanentMagnetResponsePlan(moment_body_a_m2=(0.0, 1.0e-4, 0.0))
    body_spec = MicrorobotBodySpec(screw, body_mat, mag_resp)
    env_spec = MicrorobotEnvironmentSpec(fluid_mat)
    hydro = AnalyticalStokesResistancePlan("sphere", viscosity=2.0e-3, radius=4.0e-4)
    rigid_stepper = RigidImplicitResistanceStepPlan(body_spec.bodies)

    stepper = MicrorobotSimulationPlan(
        body_spec,
        env_spec,
        hydro,
        rig,
        rigid_stepper=rigid_stepper,
    ).prepare()
    state0 = MicrorobotState(
        jnp.asarray(0.0, dtype=dtype),
        RigidBodyKinematics(
            target_pos[None, :],
            jnp.zeros((1, 3), dtype=dtype),
            jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=dtype),
            jnp.zeros((1, 3), dtype=dtype),
        ),
    )
    q_tracked = track_gt.arm_configuration
    step_res = stepper.step(
        state0,
        MicrorobotCommand(arm_configuration=q_tracked),
        1.0e-3,
    )
    assert step_res.reciprocal_arm_load is not None
    f_sw = step_res.magnetic_wrench.force_n[0]
    t_sw = step_res.magnetic_wrench.torque_nm[0]
    f_arm_all = step_res.reciprocal_arm_load.force
    t_arm_all = step_res.reciprocal_arm_load.torque
    slot = rig.mount_body_slot
    f_arm = f_arm_all[slot]
    t_arm_com = t_arm_all[slot]

    # Exact linear and total angular momentum conservation about world origin.
    fk = rig.robot.articulation.forward_kinematics(q_tracked)
    x_body_com = fk.bodies.position[slot]
    np.testing.assert_allclose(f_sw + f_arm, 0.0, atol=1.0e-15)
    total_torque_origin = (
        t_sw + jnp.cross(target_pos, f_sw) + t_arm_com + jnp.cross(x_body_com, f_arm)
    )
    np.testing.assert_allclose(total_torque_origin, 0.0, atol=1.0e-15)

    # Reciprocal magnetic load genuinely shifts joint accelerations via ABA.
    v_arm = jnp.zeros((rig.robot.articulation.nv,), dtype=dtype)
    effort = jnp.zeros((rig.robot.articulation.nv,), dtype=dtype)
    gravity = jnp.zeros((3,), dtype=dtype)
    sw_wrench_6 = jnp.concatenate((f_sw, t_sw), axis=0)
    dyn_loaded = rig.arm_forward_dynamics(
        q_tracked, v_arm, effort, gravity, target_pos, sw_wrench_6
    )
    dyn_free = rig.robot.forward_dynamics(q_tracked, v_arm, effort, gravity)
    assert bool(dyn_loaded.successful) and bool(dyn_free.successful)
    assert (
        float(jnp.linalg.norm(dyn_loaded.acceleration - dyn_free.acceleration)) > 1.0e-9
    )

    # ValidityReport.to_diagnostics emits structured diagnostics on regime exceedance.
    tight_thresholds = MicrorobotValidityThresholds(min_dipole_near_field_ratio=10.0)
    tight_stepper = MicrorobotSimulationPlan(
        body_spec,
        env_spec,
        hydro,
        rig,
        rigid_stepper=rigid_stepper,
        validity_thresholds=tight_thresholds,
    ).prepare()
    tight_res = tight_stepper.step(
        state0,
        MicrorobotCommand(arm_configuration=q_tracked),
        1.0e-3,
    )
    assert not bool(tight_res.validity.all_within_regime)
    diagnostics = tight_res.validity.to_diagnostics()
    assert any("dipole_near_field_ratio" in diag.message for diag in diagnostics)


def test_workflow3_flexible_magnetic_cosserat_catheter_rft_and_vessel_confinement() -> (
    None
):
    """Workflow 3: Flexible floating magnetic Cosserat rod + EMNS + RFT + vessel lumen."""
    dtype = jnp.float64
    # 2-segment (3-node) spatial Cosserat catheter centerline along +x inside vessel.
    rod = prepare_rod(
        RodPlan(
            jnp.asarray(((0, 1), (1, 2)), dtype=jnp.int32),
            jnp.asarray(
                ((-0.05, 0.0, 0.0), (0.0, 0.0, 0.0), (0.05, 0.0, 0.0)),
                dtype=dtype,
            ),
            jnp.broadcast_to(jnp.eye(3, dtype=dtype), (2, 3, 3)),
            jnp.asarray((0.01, 0.01, 0.01), dtype=dtype),
            jnp.broadcast_to(1.0e-4 * jnp.eye(3, dtype=dtype), (2, 3, 3)),
            jnp.broadcast_to(
                jnp.diag(jnp.asarray((80.0, 50.0, 40.0), dtype=dtype)),
                (2, 3, 3),
            ),
            jnp.broadcast_to(
                jnp.diag(jnp.asarray((7.0, 8.0, 9.0), dtype=dtype)),
                (1, 3, 3),
            ),
        )
    )
    basis = RodStrainBasisPlan.shifted_legendre(
        0,
        dimension=3,
        component_scales=jnp.ones((6,), dtype=dtype),
    )
    floating = prepare_floating_reduced_rod(
        rod, FloatingReducedRodPlan(ReducedRodPlan(basis))
    )

    # Regular solid harmonic EMNS with field + gradient channels.
    coeffs = jnp.zeros((2, 8), dtype=dtype)
    coeffs = coeffs.at[0, 1].set(0.05)
    coeffs = coeffs.at[0, 3].set(0.15)
    coeffs = coeffs.at[1, 0].set(0.04)
    coeffs = coeffs.at[1, 4].set(0.12)
    emns = EMNSFieldProvider(
        "regular-solid-harmonic",
        declared_roi_bounds=(
            jnp.full((3,), -0.5, dtype=dtype),
            jnp.full((3,), 0.5, dtype=dtype),
        ),
        harmonic_coeffs=coeffs,
        maximum_degree=2,
        reference_radius_m=1.0,
        calibration_id="catheter-emns",
    )
    seg_dipoles = jnp.asarray(
        ((0.03, 0.0, 0.0), (0.02, 0.01, 0.0)),
        dtype=dtype,
    )
    mag_act = MagneticRodActuationPlan(emns, seg_dipoles).prepare(floating)

    base_pose = jnp.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=dtype)
    q = floating.reduction.reference_coefficients
    base_twist = jnp.asarray([0.02, 0.01, 0.0, 0.0, 0.0, 0.05], dtype=dtype)
    q_dot = jnp.zeros_like(q)
    flt_state = FloatingReducedRodState(base_pose, q, base_twist, q_dot)
    currents = jnp.asarray([1.5, -0.8], dtype=dtype)

    mag_eval = mag_act.evaluate(flt_state, currents)
    assert bool(mag_eval.valid)
    assert mag_eval.reduced_effort is not None
    assert mag_eval.reduced_virtual_work_residual is not None
    assert float(mag_eval.native_virtual_work_residual) == pytest.approx(0.0, abs=1.0e-12)
    assert float(mag_eval.reduced_virtual_work_residual) == pytest.approx(
        0.0, abs=1.0e-12
    )

    direct_mag = mag_act.direct_load(mag_eval)
    assert isinstance(direct_mag, FloatingReducedRodDirectLoad)
    fwd = floating_reduced_rod_forward_dynamics(
        floating, flt_state, direct_loads=(direct_mag,)
    )
    assert bool(fwd.valid)
    assert float(jnp.linalg.norm(fwd.acceleration)) > 0.0

    # Distributed RFT hydrodynamic drag density is strictly dissipative on moving rod.
    seg_pts = jnp.asarray(((-0.025, 0.0, 0.0), (0.025, 0.0, 0.0)), dtype=dtype)
    seg_tans = jnp.broadcast_to(jnp.asarray((1.0, 0.0, 0.0), dtype=dtype), (2, 3))
    ds_weights = jnp.full((2,), 0.05, dtype=dtype)
    rft = ResistiveForceTheoryPlan(0.004, 0.008, seg_pts, seg_tans, ds_weights)
    seg_vels = jnp.asarray(
        ((0.02, 0.005, 0.0), (0.02, 0.015, 0.0)),
        dtype=dtype,
    )
    f_drag = rft.distributed_drag_density(seg_pts, seg_tans, seg_vels)
    drag_power = float(jnp.sum(ds_weights * jnp.sum(seg_vels * f_drag, axis=-1)))
    assert drag_power < 0.0

    # Vessel confinement clearance certifies all rod nodes stay strictly inside lumen.
    vessel = VesselLumen(
        "straight-cylinder",
        radius=2.0e-2,
        length=0.25,
        axis=(1.0, 0.0, 0.0),
        center=(0.0, 0.0, 0.0),
    ).compile()
    vessel_conf = VesselConfinementGeometry(vessel)
    node_clearances = vessel_conf.clearance(rod.plan.rest_positions)
    assert bool(jnp.all(node_clearances > 1.5e-2))


@pytest.mark.strict_jax
def test_workflow4_superparamagnetic_bead_pulling_matches_magnetophoresis() -> None:
    """Workflow 4: Superparamagnetic bead pulling in vessel matches magnetophoresis."""
    dtype = jnp.float64
    bead_radius = 5.0e-5
    bead_geom = Sphere((0.0, 0.0, 0.0), bead_radius).compile()
    bead_vol = float(bead_geom.mass_properties().volume)
    bead_mat = _make_material("spion-bead", 2500.0)
    fluid_mat = _make_material("pbs-buffer", 1000.0, viscosity_pa_s=1.0e-3)

    # Isotropic superparamagnetic sphere in linear weak-field regime:
    # chi_eff = chi0 / (1 + chi0 / 3).
    chi0 = 1.5
    chi_eff = chi0 / (1.0 + chi0 / 3.0)
    spm = SuperparamagneticResponsePlan(
        volume_m3=jnp.asarray(bead_vol, dtype=dtype),
        law="langevin",
        saturation_magnetization_a_per_m=jnp.asarray(4.0e5, dtype=dtype),
        initial_susceptibility=jnp.asarray(chi0, dtype=dtype),
        demagnetization_factors=jnp.asarray(
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0), dtype=dtype
        ),
    )
    body_spec = MicrorobotBodySpec(bead_geom, bead_mat, spm)

    vessel = VesselLumen(
        "straight-cylinder",
        radius=4.0e-4,
        length=1.0e-2,
        axis=(1.0, 0.0, 0.0),
        center=(0.0, 0.0, 0.0),
    ).compile()
    env_spec = MicrorobotEnvironmentSpec(fluid_mat, vessel=vessel)
    hydro = AnalyticalStokesResistancePlan("sphere", viscosity=1.0e-3, radius=bead_radius)
    rigid_stepper = RigidImplicitResistanceStepPlan(body_spec.bodies)

    surface_disc = SurfaceQuadraturePlan(
        3.5e-5, mode="parametric-rings", contact_group_count=8
    ).prepare(bead_geom)
    vessel_conf = VesselConfinementGeometry(vessel)
    witness = ContinuousSupportConfinementWitnessPlan(
        bead_geom,
        surface_disc,
        vessel_conf,
        margin_m=0.0,
        activation_distance_m=1.0e-5,
    )
    confinement = ImplicitConfinementContactPlan(
        witness,
        law="inelastic-cone",
        position_projection_passes=2,
        pgs_iterations=25,
    )

    # Weak-field EMNS with uniform field + quadrupole gradient -> nonzero grad(|B|^2).
    coeffs = jnp.zeros((2, 8), dtype=dtype)
    coeffs = coeffs.at[0, 1].set(2.0e-4)  # uniform B_z
    coeffs = coeffs.at[0, 3].set(5.0e-2)  # quadrupole gradient
    coeffs = coeffs.at[1, 0].set(1.5e-4)  # uniform B_y
    coeffs = coeffs.at[1, 4].set(4.0e-2)
    emns = EMNSFieldProvider(
        "regular-solid-harmonic",
        declared_roi_bounds=(
            jnp.full((3,), -0.05, dtype=dtype),
            jnp.full((3,), 0.05, dtype=dtype),
        ),
        harmonic_coeffs=coeffs,
        maximum_degree=2,
        reference_radius_m=1.0,
        calibration_id="bead-pull-emns",
    )

    stepper = MicrorobotSimulationPlan(
        body_spec,
        env_spec,
        hydro,
        emns,
        rigid_stepper=rigid_stepper,
        confinement_contact=confinement,
        surface_spacing_m=3.5e-5,
    ).prepare()

    pos0 = jnp.asarray([1.0e-4, 2.5e-4, 0.0], dtype=dtype)
    state0 = MicrorobotState(
        jnp.asarray(0.0, dtype=dtype),
        RigidBodyKinematics(
            pos0[None, :],
            jnp.zeros((1, 3), dtype=dtype),
            jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=dtype),
            jnp.zeros((1, 3), dtype=dtype),
        ),
    )
    currents = jnp.asarray([1.0, 0.6], dtype=dtype)
    cmd = MicrorobotCommand(coil_currents=currents)
    step_res = stepper.step(state0, cmd, 1.0e-3)

    # Exact cross-check against provider-backed magnetophoresis force law.
    phoresis_force, _ = magnetophoretic_force_from_provider(
        emns, pos0, currents, bead_vol, chi_eff
    )
    f_spm = step_res.magnetic_wrench.force_n[0]
    t_spm = step_res.magnetic_wrench.torque_nm[0]
    assert float(jnp.linalg.norm(phoresis_force)) > 1.0e-14
    np.testing.assert_allclose(f_spm, phoresis_force, rtol=1.0e-3, atol=1.0e-22)
    np.testing.assert_allclose(t_spm, 0.0, atol=1.0e-22)

    # Bead accelerates along grad(|B|^2) and stays confined inside vessel over rollout.
    assert float(jnp.dot(step_res.state.kinematics.velocity[0], phoresis_force)) > 0.0
    roll = stepper.rollout(state0, cmd, 5.0e-3, 15)
    assert bool(jnp.all(roll.min_gaps_m >= -1.0e-7))
    assert bool(roll.validity.admissibility.globally_eligible)


@pytest.mark.strict_jax
def test_workflow5_microrobot_plant_adapter_lifecycle_and_gradients() -> None:
    """Workflow 5: MicrorobotPlantAdapter reset/step/checkpoint/verify/grad."""
    dtype = jnp.float64
    radius = 1.0e-4
    sphere = Sphere((0.0, 0.0, 0.0), radius).compile()
    body_mat = _make_material("bead-plant", 4000.0)
    fluid_mat = _make_material("fluid-plant", 1000.0, viscosity_pa_s=5.0e-3)
    mag_resp = PermanentMagnetResponsePlan(moment_body_a_m2=(0.0, 1.0e-8, 0.0))
    body_spec = MicrorobotBodySpec(sphere, body_mat, mag_resp)
    env_spec = MicrorobotEnvironmentSpec(fluid_mat)
    hydro = AnalyticalStokesResistancePlan("sphere", viscosity=5.0e-3, radius=radius)
    waveform = UniformWaveformMagneticFieldProvider("rotating", axis=(1.0, 0.0, 0.0))
    rigid_stepper = RigidImplicitResistanceStepPlan(body_spec.bodies)
    stepper = MicrorobotSimulationPlan(
        body_spec,
        env_spec,
        hydro,
        waveform,
        rigid_stepper=rigid_stepper,
    ).prepare()

    init_state = MicrorobotState(
        jnp.asarray(0.0, dtype=dtype),
        RigidBodyKinematics(
            jnp.zeros((1, 3), dtype=dtype),
            jnp.zeros((1, 3), dtype=dtype),
            jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=dtype),
            jnp.zeros((1, 3), dtype=dtype),
        ),
    )
    plant = MicrorobotPlantAdapter(stepper, initial_state=init_state)
    params = plant.bind_parameters(MicrorobotPlantParameters((0.0, 0.0, -9.81)))
    key = jr.key(7)

    reset_res = plant.reset(key, params, initial_time=jnp.asarray(0.0, dtype=dtype))
    assert bool(reset_res.successful)
    assert float(reset_res.accepted_state.time) == 0.0

    dt = jnp.asarray(2.0e-3, dtype=dtype)
    ctx = PlantStepContext(
        jnp.asarray(0.0, dtype=dtype),
        dt,
        jnp.asarray(0, dtype=jnp.int32),
    )
    cmd = MicrorobotCommand(
        field_amplitude_t=jnp.asarray(0.02, dtype=dtype),
        field_frequency_hz=jnp.asarray(5.0, dtype=dtype),
    )
    step_res = plant.step(ctx, reset_res.accepted_state, cmd, params)
    assert bool(step_res.successful)
    assert float(step_res.accepted_state.time) == pytest.approx(2.0e-3, abs=1.0e-15)

    # Checkpoint / verify / restore contract round-trip.
    ckpt = plant.checkpoint(step_res.accepted_state)
    assert plant.verify_checkpoint(ckpt)
    restored = plant.restore(ckpt)
    assert plant.state_digest(restored) == ckpt.digest

    # End-to-end differentiability through AbstractDiscretePlant.step wrt command.
    def omega_x_of_amplitude(amp: Array) -> Array:
        c = MicrorobotCommand(
            field_amplitude_t=amp,
            field_frequency_hz=jnp.asarray(5.0, dtype=dtype),
        )
        out = plant.step(ctx, reset_res.accepted_state, c, params)
        return out.accepted_state.payload.kinematics.angular_velocity[0, 0]

    grad_amp = float(jax.grad(omega_x_of_amplitude)(jnp.asarray(0.02, dtype=dtype)))
    eps = 1.0e-5
    fd_amp = float(
        omega_x_of_amplitude(jnp.asarray(0.02 + eps, dtype=dtype))
        - omega_x_of_amplitude(jnp.asarray(0.02 - eps, dtype=dtype))
    ) / (2.0 * eps)
    assert math.isfinite(grad_amp)
    np.testing.assert_allclose(grad_amp, fd_amp, rtol=1.0e-5, atol=1.0e-12)


@pytest.mark.strict_jax
def test_environment_validity_unit_conversion_and_state_fingerprint() -> None:
    """C5: Non-SI validity units convert & fail closed; T/p enter spec_id."""
    kpa_validity = PropertyValidityRange(
        {"pressure": (50.0, 200.0, KILOPASCAL)},
        source_id="kpa-pressure-range",
        exceedance="refuse",
    )
    kpa_fluid = _make_material(
        "kpa-fluid", 1000.0, viscosity_pa_s=1.0e-3, validity=kpa_validity
    )

    # 101325 Pa = 101.325 kPa is inside [50, 200] kPa.
    env_ok = MicrorobotEnvironmentSpec(
        kpa_fluid, temperature_k=310.15, pressure_pa=101325.0
    )
    assert float(env_ok.pressure_pa) == pytest.approx(101325.0)

    # 1e9 Pa = 1e6 kPa must be refused rather than silently bypassed due to unit != PASCAL.
    with pytest.raises(ValueError, match="outside declared validity range"):
        MicrorobotEnvironmentSpec(kpa_fluid, pressure_pa=1.0e9)

    # Incompatible dimension on a known variable fails closed with ValueError.
    bad_unit_validity = PropertyValidityRange(
        {"pressure": (0.0, 10.0, METER)},
        source_id="bad-pressure-unit",
        exceedance="refuse",
    )
    bad_fluid = _make_material(
        "bad-unit-fluid", 1000.0, viscosity_pa_s=1.0e-3, validity=bad_unit_validity
    )
    with pytest.raises(ValueError, match="dimension"):
        MicrorobotEnvironmentSpec(bad_fluid, pressure_pa=101325.0)

    # Distinct operating temperatures and pressures produce distinct spec_ids.
    env_cool = MicrorobotEnvironmentSpec(
        kpa_fluid, temperature_k=293.15, pressure_pa=101325.0
    )
    env_high_p = MicrorobotEnvironmentSpec(
        kpa_fluid, temperature_k=310.15, pressure_pa=150000.0
    )
    assert env_cool.spec_id != env_ok.spec_id
    assert env_high_p.spec_id != env_ok.spec_id


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("radius_m", [5.0e-6, 1.0e-5], ids=["5um", "10um"])
def test_analyze_step_out_microscale_primal_and_reverse_ad(
    dtype: jnp.dtype,
    radius_m: float,
) -> None:
    """C2: SI-scale 5 um / 10 um step-out primal (~5066 Hz) and AD are accurate & finite."""
    mu = 1.0e-3
    r_tt = 6.0 * math.pi * mu * radius_m
    r_rr = 8.0 * math.pi * mu * (radius_m**3)
    r_tr = 0.08 * math.pi * mu * (radius_m**2)
    r_base = jnp.zeros((6, 6), dtype=dtype)
    r_base = r_base.at[0, 0].set(r_tt).at[1, 1].set(r_tt).at[2, 2].set(r_tt)
    r_base = r_base.at[3, 3].set(r_rr).at[4, 4].set(1.2 * r_rr).at[5, 5].set(1.2 * r_rr)
    r_base = r_base.at[0, 3].set(r_tr).at[3, 0].set(r_tr)

    # Scale moment with a^3 so f_so = m_perp * B0 / (2 * pi * r_spin_eff) ~ 5066 Hz.
    scale_vol = (radius_m / 5.0e-6) ** 3
    m_perp = 1.0e-11 * scale_vol
    m_par = 2.0e-12 * scale_vol
    b0 = jnp.asarray(0.01, dtype=dtype)
    freqs = jnp.asarray([0.0, 2000.0, 6000.0], dtype=dtype)

    mag_transverse = PermanentMagnetResponsePlan(
        moment_body_a_m2=jnp.asarray((0.0, m_perp, 0.0), dtype=dtype)
    )
    mag_tilted = PermanentMagnetResponsePlan(
        moment_body_a_m2=jnp.asarray((m_par, m_perp, 0.0), dtype=dtype)
    )

    out = analyze_step_out(
        r_base, mag_transverse, b0, spin_axis=(1.0, 0.0, 0.0), frequencies_hz=freqs
    )
    r_spin_expected = r_rr - (r_tr * r_tr) / r_tt
    expected_f_so = (m_perp * 0.01) / (2.0 * math.pi * r_spin_expected)
    assert 5000.0 < expected_f_so < 5200.0
    np.testing.assert_allclose(
        float(out.step_out_frequency_hz),
        expected_f_so,
        rtol=1.0e-5 if dtype == jnp.float32 else 1.0e-12,
    )

    # Reverse-mode AD wrt resistance_6x6 and field_amplitude_t is finite for both
    # purely transverse (m_par == 0) and tilted (m_par != 0) dipoles.
    def f_so_of_r_and_b(r_in: Array, b_in: Array) -> Array:
        return analyze_step_out(
            r_in, mag_transverse, b_in, spin_axis=(1.0, 0.0, 0.0), frequencies_hz=freqs
        ).step_out_frequency_hz

    def wobble_sum_of_r_and_b(r_in: Array, b_in: Array) -> Array:
        return jnp.sum(
            analyze_step_out(
                r_in, mag_tilted, b_in, spin_axis=(1.0, 0.0, 0.0), frequencies_hz=freqs
            ).wobble_angles_rad
        )

    def wobble_transverse_of_r(r_in: Array) -> Array:
        return jnp.sum(
            analyze_step_out(
                r_in, mag_transverse, b0, spin_axis=(1.0, 0.0, 0.0), frequencies_hz=freqs
            ).wobble_angles_rad
        )

    grad_r_fso, grad_b_fso = jax.grad(f_so_of_r_and_b, argnums=(0, 1))(r_base, b0)
    grad_r_wob, grad_b_wob = jax.grad(wobble_sum_of_r_and_b, argnums=(0, 1))(r_base, b0)
    grad_r_wob_t = jax.grad(wobble_transverse_of_r)(r_base)

    assert bool(jnp.all(jnp.isfinite(grad_r_fso)))
    assert bool(jnp.isfinite(grad_b_fso))
    np.testing.assert_allclose(
        float(grad_b_fso),
        expected_f_so / 0.01,
        rtol=1.0e-4 if dtype == jnp.float32 else 1.0e-10,
    )
    assert bool(jnp.all(jnp.isfinite(grad_r_wob)))
    assert bool(jnp.isfinite(grad_b_wob))
    assert bool(jnp.all(jnp.isfinite(grad_r_wob_t)))


@pytest.mark.strict_jax
def test_governor_cap_phase_float32_oblate_spm_and_plant_rollback() -> None:
    """C3, C6, M12, M13, M14, M15: Governor cap, float32 phase, oblate SPM, contact watch, rollback."""
    # C3: float32 SI-scale permanent dipole opposite to B reports phase_error ~ pi, stepped_out=True.
    obs_f32 = observe_magnetic_phase(
        jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float32),
        jnp.asarray((0.0, 2.0e-10, 0.0), dtype=jnp.float32),
        jnp.asarray((0.0, -0.01, 0.0), dtype=jnp.float32),
        regime="permanent",
    )
    np.testing.assert_allclose(float(obs_f32.phase_error_rad), math.pi, rtol=1.0e-5)
    np.testing.assert_allclose(float(obs_f32.cos_phase_error), -1.0, atol=1.0e-6)
    assert bool(obs_f32.stepped_out)

    # C6: StepOutAvoidanceController strictly caps amplitude_t at max_field_amplitude_t.
    governor = StepOutAvoidanceController(
        jnp.asarray(20.0, dtype=jnp.float32),
        safety_margin=0.85,
        max_field_amplitude_t=0.015,
    )
    cmd_capped = governor.compute_command(
        jnp.asarray(10.0, dtype=jnp.float32),
        obs_f32,
        desired_amplitude_t=jnp.asarray(0.05, dtype=jnp.float32),
    )
    assert float(cmd_capped.amplitude_t) == pytest.approx(0.015, abs=1.0e-7)

    # M14: Oblate SPM easy plane (N_x == N_y < N_z) reports zero phase error in xy plane.
    oblate = SuperparamagneticResponsePlan(
        volume_m3=jnp.asarray(1.0e-15, dtype=jnp.float64),
        law="langevin",
        saturation_magnetization_a_per_m=jnp.asarray(4.0e5, dtype=jnp.float64),
        initial_susceptibility=jnp.asarray(2.0, dtype=jnp.float64),
        demagnetization_factors=jnp.asarray((0.2, 0.2, 0.6), dtype=jnp.float64),
    )
    id_q = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    for b_in_plane in (
        (0.01, 0.0, 0.0),
        (0.0, 0.01, 0.0),
        (0.006, -0.008, 0.0),
    ):
        obs_plane = _observe_body_magnetic_phase(
            oblate, id_q, jnp.asarray(b_in_plane, dtype=jnp.float64)
        )
        np.testing.assert_allclose(float(obs_plane.phase_error_rad), 0.0, atol=1.0e-14)
        np.testing.assert_allclose(float(obs_plane.cos_phase_error), 1.0, atol=1.0e-14)
        assert not bool(obs_plane.stepped_out)
    obs_hard = _observe_body_magnetic_phase(
        oblate, id_q, jnp.asarray((0.0, 0.0, 0.01), dtype=jnp.float64)
    )
    np.testing.assert_allclose(
        float(obs_hard.phase_error_rad), 0.5 * math.pi, atol=1.0e-14
    )
    assert bool(obs_hard.stepped_out)

    # M15: Partially batched command with 0-D leaf raises ValueError (never IndexError).
    mixed_cmd = MicrorobotCommand(
        actuation=jnp.ones((4, 3), dtype=jnp.float64),
        field_amplitude_t=jnp.asarray(0.01, dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="ndim >= 1"):
        _prepare_rollout_commands(mixed_cmd, 4)

    # M12 & M13: Contact touching watch fires advisory while staying globally_eligible,
    # and MicrorobotPlantAdapter rolls back accepted_payload on failed step.
    dtype = jnp.float64
    radius = 5.0e-5
    sphere = Sphere((0.0, 0.0, 0.0), radius).compile()
    body_spec = MicrorobotBodySpec(
        sphere,
        _make_material("bead-m12", 2500.0),
        PermanentMagnetResponsePlan(moment_body_a_m2=(0.0, 1.0e-9, 0.0)),
    )
    vessel = VesselLumen(
        "straight-cylinder",
        radius=2.0e-4,
        length=4.0e-3,
        axis=(1.0, 0.0, 0.0),
        center=(0.0, 0.0, 0.0),
    ).compile()
    env_spec = MicrorobotEnvironmentSpec(
        _make_material("fluid-m12", 1000.0, viscosity_pa_s=2.0e-3),
        vessel=vessel,
    )
    hydro = AnalyticalStokesResistancePlan("sphere", viscosity=2.0e-3, radius=radius)
    waveform = UniformWaveformMagneticFieldProvider("rotating", axis=(1.0, 0.0, 0.0))
    surface_disc = SurfaceQuadraturePlan(
        3.5e-5, mode="parametric-rings", contact_group_count=8
    ).prepare(sphere)
    witness = ContinuousSupportConfinementWitnessPlan(
        sphere,
        surface_disc,
        VesselConfinementGeometry(vessel),
        margin_m=0.0,
        activation_distance_m=2.0e-5,
    )
    confinement = ImplicitConfinementContactPlan(
        witness,
        law="inelastic-cone",
        position_projection_passes=2,
        pgs_iterations=25,
    )
    stepper = MicrorobotSimulationPlan(
        body_spec,
        env_spec,
        hydro,
        waveform,
        rigid_stepper=RigidImplicitResistanceStepPlan(body_spec.bodies),
        confinement_contact=confinement,
        surface_spacing_m=3.5e-5,
    ).prepare()

    # Push bead straight into wall with external force so contact engages (touching == True).
    wall_state = MicrorobotState(
        jnp.asarray(0.0, dtype=dtype),
        RigidBodyKinematics(
            jnp.asarray([[0.0, 1.49e-4, 0.0]], dtype=dtype),
            jnp.zeros((1, 3), dtype=dtype),
            jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=dtype),
            jnp.zeros((1, 3), dtype=dtype),
        ),
    )
    push_cmd = MicrorobotCommand(
        field_amplitude_t=jnp.asarray(0.0, dtype=dtype),
        field_frequency_hz=jnp.asarray(0.0, dtype=dtype),
        external_wrench_6=jnp.asarray([0.0, 1.0e-7, 0.0, 0.0, 0.0, 0.0], dtype=dtype),
    )
    touch_res = stepper.step(wall_state, push_cmd, 5.0e-3)
    assert touch_res.confinement_contact is not None
    assert bool(touch_res.confinement_contact.touching)
    assert bool(touch_res.validity.admissibility.globally_eligible)
    touch_watch = {w.spec.watch_id: w for w in touch_res.validity.watches}[
        "contact_touching"
    ]
    assert not bool(touch_watch.within_regime)
    touch_diags = touch_res.validity.to_diagnostics()
    assert any(
        d.code == "regime-watch.contact_touching" and d.severity == "info"
        for d in touch_diags
    )

    # M12: Failed plant step (NaN field amplitude) rolls back accepted_payload to source.
    plant = MicrorobotPlantAdapter(stepper, initial_state=wall_state)
    params = plant.bind_parameters(MicrorobotPlantParameters((0.0, 0.0, 0.0)))
    ctx = PlantStepContext(
        jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(2.0e-3, dtype=dtype),
        jnp.asarray(0, dtype=jnp.int32),
    )
    bad_cmd = MicrorobotCommand(
        field_amplitude_t=jnp.asarray(jnp.nan, dtype=dtype),
        field_frequency_hz=jnp.asarray(1.0, dtype=dtype),
    )
    proposal = plant.propose_step(ctx, wall_state, bad_cmd, params.values, jr.key(0))
    assert not bool(proposal.successful)
    np.testing.assert_array_equal(
        np.asarray(proposal.accepted_payload.time), np.asarray(wall_state.time)
    )
    np.testing.assert_array_equal(
        np.asarray(proposal.accepted_payload.kinematics.position),
        np.asarray(wall_state.kinematics.position),
    )
