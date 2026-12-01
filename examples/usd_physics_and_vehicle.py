#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""OpenUSD Physics interchange and differentiable 6-DOF ground vehicle rollout.

Part 1 demonstrates zero-dependency ``.usda`` OpenUSD Physics admission under an
explicit ``trusted_root``, lossless lowering to ``NativeRobotModel``, atomic
round-trip serialization via ``write_usd_physics``, and ``OmniPhysicsDeformable``
lowering to ``XPBDTetrahedralPlan``.

Part 2 composes a differentiable 6-DOF ``GroundVehiclePlan`` with combined-slip
Michigan tires, anti-roll suspension, coupled implicit limited-slip drivetrain,
and Ackermann steering, then executes an acceleration-and-cornering maneuver, a
15-degree sticky-tire incline hold, and reverse-mode ``jax.grad`` parameter
sensitivities verified against central finite differences.
"""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.applications.ground_vehicles import (
    AckermannAxleSpec,
    AckermannSteeringPlan,
    AntiRollBarSpec,
    AutoboxParameters,
    ChassisSpec,
    ClutchParameters,
    DifferentialParameters,
    DrivetrainPlan,
    EngineParameters,
    GearboxParameters,
    GroundVehicleCommand,
    GroundVehiclePlan,
    GroundVehicleState,
    MichiganTireParameters,
    MichiganTirePlan,
    PlanarRoadSurface,
    PreparedGroundVehiclePlant,
    StickyTireParameters,
    SuspensionParameters,
    SuspensionPlan,
    WheelGeometrySpec,
)
from phydrax.applications.robotics import (
    NativeRobotModel,
    PreparedNativeRobotModel,
    RobotAdaptation,
)
from phydrax.applications.solid_mechanics import (
    PreparedXPBDTetrahedral,
    XPBDTetrahedralPlan,
)
from phydrax.interchange import (
    adapt_usd_physics_deformable,
    adapt_usd_physics_robot,
    AdapterStatus,
    read_usd_physics,
    require_lossless,
    usd_physics_document_from_robot,
    usd_pxr_availability,
    UsdPhysicsPolicy,
    UsdPhysicsSourceEvidence,
    write_usd_physics,
)


_DEFORMABLE_USDA = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "World"
{
    def Xform "Materials"
    {
        def Material "SoftGel" (
            prepend apiSchemas = ["OmniPhysicsDeformableMaterialAPI"]
        )
        {
            float omniphysics:youngsModulus = 50000.0
            float omniphysics:poissonsRatio = 0.35
            float omniphysics:density = 1100.0
            float omniphysics:damping = 0.02
            float omniphysics:dynamicFriction = 0.25
        }
    }
    def PhysicsScene "PhysicsScene"
    {
        vector3f physics:gravityDirection = (0.0, 0.0, -1.0)
        float physics:gravityMagnitude = 9.81
    }
    def TetMesh "SoftTet" (
        prepend apiSchemas = ["OmniPhysicsDeformableBodyAPI", "OmniPhysicsVolumeDeformableSimAPI"]
    )
    {
        point3f[] points = [(0.0, 0.0, 1.0), (0.4, 0.0, 1.0), (0.0, 0.4, 1.0), (0.0, 0.0, 1.4)]
        int4[] tetVertexIndices = [(0, 1, 2, 3)]
        rel material:binding:physics = </World/Materials/SoftGel>
        def Mesh "SkinnedMesh"
        {
            point3f[] points = [(0.1, 0.1, 1.1)]
        }
    }
}
"""


def _run_usd_physics_robot_roundtrip(fixture_path: Path) -> dict[str, object]:
    """Read, lower, round-trip, and re-read the synthetic USD Physics pendulum."""
    pxr_status = usd_pxr_availability()
    read_policy = UsdPhysicsPolicy(
        trusted_root=fixture_path.parent,
        require_lossless=True,
    )
    read_result = read_usd_physics(fixture_path, policy=read_policy)
    require_lossless(read_result.report)

    adaptation: RobotAdaptation[UsdPhysicsSourceEvidence] = adapt_usd_physics_robot(
        fixture_path, policy=read_policy
    )
    require_lossless(adaptation.report)

    model: NativeRobotModel = adaptation.model
    prepared: PreparedNativeRobotModel = model.prepare()
    q0 = prepared.articulation.zero_configuration()
    fk = prepared.articulation.forward_kinematics(q0)
    if not bool(fk.successful) or not bool(fk.finite):
        raise RuntimeError("Forward kinematics failed on lowered USD robot model.")

    exported_doc = usd_physics_document_from_robot(
        model,
        gravity=read_result.document.scene.gravity_vector,
        up_axis=read_result.document.up_axis,
        meters_per_unit=read_result.document.meters_per_unit,
    )
    with tempfile.TemporaryDirectory(prefix="phydrax_usd_roundtrip_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        out_path = tmp_root / "pendulum_roundtrip.usda"
        written = write_usd_physics(
            exported_doc,
            out_path,
            policy=UsdPhysicsPolicy(require_lossless=True),
            format_kind="usda",
            mode="exclusive",
        )
        require_lossless(written.report)
        if written.receipt is None:
            raise RuntimeError("Expected a durable PublicationReceipt on file write.")
        reread = read_usd_physics(
            out_path,
            policy=UsdPhysicsPolicy(trusted_root=tmp_root, require_lossless=True),
        )
        require_lossless(reread.report)
        receipt_sha = written.receipt.content_sha256

    bob_idx = model.body_names.id_for_name("PendulumBob")
    bob_pos = np.asarray(fk.bodies.position[bob_idx], dtype=np.float64)
    return {
        "pxr_binary_backend_available": pxr_status.available,
        "read_status": read_result.report.status.name,
        "adapt_status": adaptation.report.status.name,
        "roundtrip_status": reread.report.status.name,
        "body_names": list(model.body_names.names),
        "joint_count": len(read_result.document.joints),
        "roundtrip_body_count": len(reread.document.bodies),
        "roundtrip_joint_count": len(reread.document.joints),
        "published_sha256_prefix": receipt_sha[:16],
        "pendulum_bob_fk_position_m": [float(v) for v in bob_pos],
    }


def _run_usd_physics_deformable_lowering() -> dict[str, object]:
    """Lower an OmniPhysicsDeformable tetrahedral mesh and step XPBD dynamics."""
    policy = UsdPhysicsPolicy(require_lossless=True)
    adapted = adapt_usd_physics_deformable(_DEFORMABLE_USDA, policy=policy)
    require_lossless(adapted.report)

    tet_plan: XPBDTetrahedralPlan = adapted.tetrahedral_plan("SoftTet")
    prepared_tet: PreparedXPBDTetrahedral = tet_plan.prepare()
    state = prepared_tet.initial_state()
    gravity = jnp.asarray((0.0, 0.0, -9.81), dtype=jnp.float64)
    initial_z = float(jnp.mean(state.positions[:, 2]))
    inverted_total = 0
    for _ in range(5):
        state, ev = prepared_tet.step(state, 2.0e-3, external_acceleration=gravity)
        if not bool(ev.finite):
            raise RuntimeError("Non-finite XPBD tetrahedral state encountered.")
        inverted_total += int(ev.inverted_element_count)

    _, skin_plan = adapted.tetrahedral_skinning[0]
    skinned_positions = skin_plan.prepare().evaluate(state.positions)
    final_z = float(jnp.mean(state.positions[:, 2]))
    return {
        "status": adapted.report.status.name,
        "tetrahedral_body_count": len(adapted.tetrahedral_plans),
        "vertex_count": tet_plan.rest_positions.shape[0],
        "element_count": tet_plan.elements.shape[0],
        "centroid_z_drop_m": initial_z - final_z,
        "inverted_elements": inverted_total,
        "skinned_point_z_m": float(skinned_positions[0, 2]),
    }


def _build_differentiable_vehicle_plan() -> GroundVehiclePlan:
    """Construct a 4-wheel differentiable vehicle from explicit subsystem plans."""
    wheelbase = 2.8
    track_width = 1.5
    half_l = 0.5 * wheelbase
    half_w = 0.5 * track_width
    wheel_radius = 0.34
    mass = 1500.0

    chassis = ChassisSpec(
        mass=mass,
        inertia_body=(
            (0.38 * mass, 0.0, 0.0),
            (0.0, 1.6 * mass, 0.0),
            (0.0, 0.0, 1.75 * mass),
        ),
        drag_area=0.65,
    )
    wheels = WheelGeometrySpec(
        attachment_positions=(
            (half_l, half_w, -0.05),
            (half_l, -half_w, -0.05),
            (-half_l, half_w, -0.05),
            (-half_l, -half_w, -0.05),
        ),
        radii=(wheel_radius,) * 4,
        masses=(20.0,) * 4,
        mois=(1.2,) * 4,
        damping_rates=(0.25,) * 4,
        max_brake_torques=(3200.0, 3200.0, 2400.0, 2400.0),
    )
    tire = MichiganTirePlan(
        parameters=MichiganTireParameters(
            longitudinal_stiffness=24000.0,
            lateral_stiffness_y=42000.0,
            lateral_stiffness_x=2.0,
            camber_stiffness=1500.0,
            rest_load=4000.0,
        ),
        sticky=StickyTireParameters(
            threshold_speed_long=0.3,
            threshold_time_long=0.02,
            threshold_speed_lat=0.3,
            threshold_time_lat=0.02,
            damping_long=2.0e7,
            damping_lat=2.0e7,
        ),
    )
    suspension = SuspensionPlan(
        SuspensionParameters(
            stiffness=(28000.0,) * 4,
            damping=(3500.0,) * 4,
            max_travel=(0.28,) * 4,
            sprung_mass=(0.25 * mass,) * 4,
        ),
        anti_roll_bars=(
            AntiRollBarSpec(0, 1, 8000.0),
            AntiRollBarSpec(2, 3, 8000.0),
        ),
        limit_expansion_velocity=True,
    )
    drivetrain = DrivetrainPlan(
        engine=EngineParameters(peak_torque=450.0, idle_omega=80.0, max_omega=620.0),
        clutch=ClutchParameters(strength=15.0),
        gearbox=GearboxParameters(),
        autobox=AutoboxParameters(enabled=False),
        differential=DifferentialParameters(
            kind="limited-slip",
            torque_ratios=(0.25, 0.25, 0.25, 0.25),
            speed_weights=(0.25, 0.25, 0.25, 0.25),
            locked_pairs=((0, 1), (2, 3)),
        ),
    )
    steering = AckermannSteeringPlan(
        4,
        max_steer_angle=0.52,
        ackermann_axles=(
            AckermannAxleSpec(
                0,
                1,
                track_width=track_width,
                wheelbase=wheelbase,
                ackermann_strength=1.0,
                steer_scale=1.0,
            ),
        ),
    )
    return GroundVehiclePlan(
        chassis=chassis,
        wheels=wheels,
        tire=tire,
        suspension=suspension,
        drivetrain=drivetrain,
        steering=steering,
        road_surface=PlanarRoadSurface(surface_friction=1.0),
        substeps=2,
    )


def _run_acceleration_and_cornering(
    plant: PreparedGroundVehiclePlant,
) -> dict[str, float]:
    """Accelerate in a straight line, then corner under Ackermann steering."""
    dt = jnp.asarray(0.02, dtype=jnp.float64)
    v0 = 3.0
    w0 = v0 / 0.34
    state0 = plant.initial_state(
        linear_velocity=(v0, 0.0, 0.0),
        wheel_omega=(w0,) * 4,
        engine_omega=200.0,
        gear=2,
    )
    accel_cmd = GroundVehicleCommand(
        throttle=0.65, brake=0.0, steer=0.0, clutch=0.0, gear_command=2
    )
    turn_cmd = GroundVehicleCommand(
        throttle=0.25, brake=0.0, steer=0.35, clutch=0.0, gear_command=2
    )

    @jax.jit
    def _rollout(
        init_state: GroundVehicleState,
    ) -> tuple[GroundVehicleState, Array, Array, Array]:
        def _step_accel(
            state: GroundVehicleState, _unused: None
        ) -> tuple[GroundVehicleState, tuple[Array, Array, Array]]:
            res = plant.step_vehicle(state, accel_cmd, dt)
            return res.accepted_state, (
                res.successful,
                jnp.max(res.evidence.tire.friction_circle_utilization),
                res.evidence.drivetrain.torque_conservation_residual,
            )

        def _step_turn(
            state: GroundVehicleState, _unused: None
        ) -> tuple[GroundVehicleState, tuple[Array, Array, Array]]:
            res = plant.step_vehicle(state, turn_cmd, dt)
            return res.accepted_state, (
                res.successful,
                jnp.max(res.evidence.tire.friction_circle_utilization),
                res.evidence.drivetrain.torque_conservation_residual,
            )

        mid_state, (ok_a, util_a, res_a) = jax.lax.scan(
            _step_accel, init_state, None, length=25
        )
        end_state, (ok_t, util_t, res_t) = jax.lax.scan(
            _step_turn, mid_state, None, length=35
        )
        all_ok = jnp.all(ok_a) & jnp.all(ok_t)
        peak_util = jnp.maximum(jnp.max(util_a), jnp.max(util_t))
        max_torque_res = jnp.maximum(jnp.max(res_a), jnp.max(res_t))
        return end_state, all_ok, peak_util, max_torque_res

    final_state, all_ok, peak_util, max_torque_res = _rollout(state0)
    if not bool(all_ok):
        raise RuntimeError("Acceleration and cornering rollout failed a step.")

    final_speed = float(jnp.linalg.norm(final_state.linear_velocity[:2]))
    return {
        "final_x_m": float(final_state.position[0]),
        "final_y_m": float(final_state.position[1]),
        "final_planar_speed_mps": final_speed,
        "final_yaw_rate_radps": float(final_state.angular_velocity[2]),
        "peak_friction_circle_utilization": float(peak_util),
        "max_drivetrain_torque_residual_nm": float(max_torque_res),
    }


def _run_sticky_tire_incline_hold(
    plant: PreparedGroundVehiclePlant,
) -> dict[str, float | bool]:
    """Hold the parked vehicle stationary on a 15-degree incline via sticky tires."""
    theta = math.radians(15.0)
    incline = PlanarRoadSurface.from_incline(theta, surface_friction=1.0)
    half_pitch = -0.5 * theta
    q_incline = jnp.asarray(
        (math.cos(half_pitch), 0.0, math.sin(half_pitch), 0.0), dtype=jnp.float64
    )
    g_n = 9.80665 * math.cos(theta)
    eq_jounce = (1500.0 * 0.25 * g_n) / 28000.0
    height_normal = (0.28 + 0.34 - eq_jounce) + 0.05
    normal_vec = np.asarray((-math.sin(theta), 0.0, math.cos(theta)), dtype=np.float64)
    p0 = jnp.asarray(height_normal * normal_vec, dtype=jnp.float64)
    t_uphill = jnp.asarray((math.cos(theta), 0.0, math.sin(theta)), dtype=jnp.float64)

    state0 = plant.initial_state(
        position=p0,
        orientation=q_incline,
        linear_velocity=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.0),
        wheel_omega=(0.0, 0.0, 0.0, 0.0),
        road_surface=incline,
    )
    brake_cmd = GroundVehicleCommand(throttle=0.0, brake=1.0, steer=0.0, clutch=1.0)
    dt = jnp.asarray(0.02, dtype=jnp.float64)

    @jax.jit
    def _hold(init_state: GroundVehicleState) -> tuple[GroundVehicleState, Array, Array]:
        def _step(
            state: GroundVehicleState, _unused: None
        ) -> tuple[GroundVehicleState, tuple[Array, Array]]:
            res = plant.step_vehicle(state, brake_cmd, dt, road_surface=incline)
            next_s = res.accepted_state
            v_patch = next_s.linear_velocity[None, :] + jnp.cross(
                next_s.angular_velocity[None, :],
                res.evidence.suspension.contact_point_world - next_s.position[None, :],
            )
            patch_long = jnp.max(jnp.abs(jnp.sum(v_patch * t_uphill[None, :], axis=-1)))
            return next_s, (res.successful, patch_long)

        final_s, (oks, patch_speeds) = jax.lax.scan(_step, init_state, None, length=40)
        return final_s, jnp.all(oks), jnp.max(patch_speeds)

    final_state, all_ok, max_patch_speed = _hold(state0)
    if not bool(all_ok):
        raise RuntimeError("Sticky-tire incline hold failed a step.")

    uphill_disp = float(jnp.sum((final_state.position - p0) * t_uphill))
    uphill_vel = float(jnp.sum(final_state.linear_velocity * t_uphill))
    return {
        "incline_deg": 15.0,
        "all_wheels_sticky_long": bool(jnp.all(final_state.sticky_tire.active_long)),
        "all_wheels_sticky_lat": bool(jnp.all(final_state.sticky_tire.active_lat)),
        "along_grade_displacement_m": uphill_disp,
        "final_along_grade_speed_mps": uphill_vel,
        "max_contact_patch_slip_mps": float(max_patch_speed),
    }


def _run_vehicle_gradient_sensitivity(
    plant: PreparedGroundVehiclePlant,
) -> dict[str, float]:
    """Compute jax.grad sensitivities of braking distance w.r.t. tire & suspension."""
    dt = jnp.asarray(0.02, dtype=jnp.float64)
    v_init = 14.0
    brake_init = plant.initial_state(
        linear_velocity=(v_init, 0.0, 0.0),
        wheel_omega=(v_init / 0.34,) * 4,
        engine_omega=240.0,
        gear=3,
    )
    brake_cmd = GroundVehicleCommand(
        throttle=0.0, brake=0.22, steer=0.0, clutch=1.0, gear_command=3
    )

    @jax.jit
    def _braking_x(long_stiff: Array, susp_damp: Array) -> Array:
        params = eqx.tree_at(
            lambda p: (p.tire.longitudinal_stiffness, p.suspension.damping),
            plant.default_parameters,
            (long_stiff, jnp.broadcast_to(susp_damp, (4,))),
        )

        def _scan_step(
            state: GroundVehicleState, _unused: None
        ) -> tuple[GroundVehicleState, None]:
            return (
                plant.step_vehicle(
                    state, brake_cmd, dt, parameters=params
                ).accepted_state,
                None,
            )

        final_state, _ = jax.lax.scan(_scan_step, brake_init, None, length=12)
        return final_state.position[0]

    k0 = jnp.asarray(24000.0, dtype=jnp.float64)
    c0 = jnp.asarray(3500.0, dtype=jnp.float64)
    grad_k, grad_c = jax.jit(jax.grad(_braking_x, argnums=(0, 1)))(k0, c0)

    eps_k = jnp.asarray(10.0, dtype=jnp.float64)
    fd_k = (_braking_x(k0 + eps_k, c0) - _braking_x(k0 - eps_k, c0)) / (
        jnp.asarray(2.0, dtype=jnp.float64) * eps_k
    )
    eps_c = jnp.asarray(5.0, dtype=jnp.float64)
    fd_c = (_braking_x(k0, c0 + eps_c) - _braking_x(k0, c0 - eps_c)) / (
        jnp.asarray(2.0, dtype=jnp.float64) * eps_c
    )

    gk_val = float(grad_k)
    gc_val = float(grad_c)
    fdk_val = float(fd_k)
    fdc_val = float(fd_c)
    rel_err_k = abs(gk_val - fdk_val) / max(abs(fdk_val), 1.0e-12)
    rel_err_c = abs(gc_val - fdc_val) / max(abs(fdc_val), 1.0e-12)
    if not (math.isfinite(gk_val) and math.isfinite(gc_val)):
        raise RuntimeError("Non-finite vehicle sensitivity gradient encountered.")
    return {
        "d_braking_x_d_longitudinal_stiffness": gk_val,
        "fd_d_braking_x_d_longitudinal_stiffness": fdk_val,
        "longitudinal_stiffness_rel_err": rel_err_k,
        "d_braking_x_d_suspension_damping": gc_val,
        "fd_d_braking_x_d_suspension_damping": fdc_val,
        "suspension_damping_rel_err": rel_err_c,
    }


def main() -> None:
    fixture_path = (
        Path(__file__).resolve().parents[1]
        / "tests"
        / "fixtures"
        / "usd_physics"
        / "pendulum_freefall.usda"
    )
    robot_summary = _run_usd_physics_robot_roundtrip(fixture_path)
    if robot_summary["read_status"] != AdapterStatus.LOSSLESS.name:
        raise RuntimeError("Expected lossless OpenUSD Physics robot read.")

    deformable_summary = _run_usd_physics_deformable_lowering()

    vehicle_plan = _build_differentiable_vehicle_plan()
    vehicle_plant = vehicle_plan.prepare()
    maneuver_summary = _run_acceleration_and_cornering(vehicle_plant)
    incline_summary = _run_sticky_tire_incline_hold(vehicle_plant)
    grad_summary = _run_vehicle_gradient_sensitivity(vehicle_plant)

    summary = {
        "part1_usd_physics_robot": robot_summary,
        "part1_usd_physics_deformable": deformable_summary,
        "part2_vehicle_accel_cornering": maneuver_summary,
        "part2_vehicle_sticky_incline": incline_summary,
        "part2_vehicle_grad_sensitivity": grad_summary,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
