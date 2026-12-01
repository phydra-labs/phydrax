#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for differentiable 6-DOF ground vehicle dynamics."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._admissibility import collect_switches
from phydrax._interpolation._spline_table import SplineAxisSpec, SplineTablePlan
from phydrax.applications.ground_vehicles import (
    AckermannAxleSpec,
    AckermannSteeringPlan,
    AntiRollBarSpec,
    AutoboxParameters,
    ChassisSpec,
    ClutchParameters,
    DifferentialKind,
    DifferentialParameters,
    DrivetrainPlan,
    DrivetrainState,
    EngineParameters,
    GearboxParameters,
    GroundVehicleCommand,
    GroundVehiclePlan,
    GroundVehicleState,
    HeightFieldRoadSurface,
    michigan_force_smoothing,
    michigan_moment_smoothing,
    MichiganTireParameters,
    MichiganTirePlan,
    PlanarRoadSurface,
    PreparedGroundVehiclePlant,
    StickyTireParameters,
    StickyTireState,
    SuspensionParameters,
    SuspensionPlan,
    SuspensionState,
    WheelGeometrySpec,
)
from phydrax.dynamics._plant import PlantStepContext


pytestmark = pytest.mark.strict_jax


# ---------------------------------------------------------------------------
# 1. Combined-slip Michigan tire model & friction circle
# ---------------------------------------------------------------------------


def test_michigan_tire_smoothing_and_combined_slip_friction_circle() -> None:
    """Verify F_bar/M_bar polynomials, friction-circle bound, and zero-slip exact slopes."""
    k_vals = jnp.asarray((0.0, 0.75, 1.5, 3.0, 5.0), dtype=jnp.float64)
    f_bar = michigan_force_smoothing(k_vals)
    m_bar = michigan_moment_smoothing(k_vals)

    np.testing.assert_allclose(float(f_bar[0]), 0.0, atol=1.0e-14)
    np.testing.assert_allclose(float(f_bar[3]), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(float(f_bar[4]), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(float(m_bar[0]), 0.0, atol=1.0e-14)
    np.testing.assert_allclose(float(m_bar[1]), 0.75 * (1.0 - 0.25) ** 3, rtol=1.0e-12)
    np.testing.assert_allclose(float(m_bar[3]), 0.0, atol=1.0e-14)
    np.testing.assert_allclose(float(m_bar[4]), 0.0, atol=1.0e-14)

    params = MichiganTireParameters(
        longitudinal_stiffness=28000.0,
        lateral_stiffness_y=42000.0,
        lateral_stiffness_x=2.0,
        camber_stiffness=1500.0,
        rest_load=4000.0,
        pneumatic_trail=0.045,
    )
    tire = MichiganTirePlan(params).prepare()

    long_slips = jnp.linspace(-2.0, 2.0, 17, dtype=jnp.float64)
    lat_slips = jnp.linspace(-1.2, 1.2, 13, dtype=jnp.float64)
    cambers = jnp.asarray((-0.12, 0.0, 0.12), dtype=jnp.float64)
    kk, aa, gg = jnp.meshgrid(long_slips, lat_slips, cambers, indexing="ij")
    loads = jnp.full(kk.shape, 4500.0, dtype=jnp.float64)
    frictions = jnp.full(kk.shape, 0.95, dtype=jnp.float64)
    radii = jnp.full(kk.shape, 0.34, dtype=jnp.float64)

    with collect_switches() as records:
        ev = tire.evaluate_forces(kk, aa, gg, loads, frictions, radii)

    assert len(records) > 0
    assert bool(jnp.all(jnp.isfinite(ev.longitudinal_force)))
    assert bool(jnp.all(jnp.isfinite(ev.lateral_force)))
    assert bool(jnp.all(jnp.isfinite(ev.aligning_moment)))
    assert bool(ev.validity.admissibility.globally_eligible)

    planar_mag = jnp.sqrt(
        ev.longitudinal_force * ev.longitudinal_force
        + ev.lateral_force * ev.lateral_force
    )
    cap = ev.effective_friction * ev.filtered_load
    assert bool(jnp.all(planar_mag <= cap * (1.0 + 1.0e-12)))
    assert bool(jnp.all(ev.friction_circle_utilization <= 1.0 + 1.0e-12))

    # Exact zero-slip analytic slopes via JAX grad (no 0/0 NaN or deadzone).
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    rest_f = jnp.asarray(4000.0, dtype=jnp.float64)
    mu_one = jnp.asarray(1.0, dtype=jnp.float64)
    rad = jnp.asarray(0.34, dtype=jnp.float64)

    def _f_long(k: Array) -> Array:
        return tire.evaluate_forces(k, zero, zero, rest_f, mu_one, rad).longitudinal_force

    def _f_lat(a: Array) -> Array:
        return tire.evaluate_forces(zero, a, zero, rest_f, mu_one, rad).lateral_force

    dk = jax.grad(_f_long)(zero)
    da = jax.grad(_f_lat)(zero)
    assert bool(jnp.isfinite(dk)) and bool(jnp.isfinite(da))
    np.testing.assert_allclose(float(dk), 28000.0, rtol=1.0e-6)
    # At rest_load with load_filter, filtered_norm_load scales lat_stiff smoothly.
    filt_load = float(
        tire.evaluate_forces(zero, zero, zero, rest_f, mu_one, rad).filtered_load
    )
    expected_c_alpha = 42000.0 * float(
        michigan_force_smoothing(
            jnp.asarray(3.0 * (filt_load / 4000.0) / 2.0, dtype=jnp.float64)
        )
    )
    np.testing.assert_allclose(float(da), -expected_c_alpha, rtol=1.0e-6)


# ---------------------------------------------------------------------------
# 2. Sticky-tire hold on 15-degree incline without 1/v oscillation or NaN
# ---------------------------------------------------------------------------


def test_sticky_tire_holds_stationary_on_15_deg_incline() -> None:
    """Verify sticky-tire velocity constraint holds vehicle still on 15 deg grade."""
    theta = math.radians(15.0)
    incline = PlanarRoadSurface.from_incline(theta, surface_friction=1.0)
    plan = GroundVehiclePlan.passenger_sedan(
        differential_kind="open",
        road_surface=incline,
        substeps=4,
        sticky_parameters=StickyTireParameters(
            threshold_speed_long=0.3,
            threshold_time_long=0.02,
            threshold_speed_lat=0.3,
            threshold_time_lat=0.02,
            damping_long=2.0e7,
            damping_lat=2.0e7,
        ),
    )
    plant = plan.prepare()

    # Pitch chassis by -15 deg about +Y so +X points uphill and +Z aligns with road normal.
    half_pitch = -0.5 * theta
    q_incline = jnp.asarray(
        (math.cos(half_pitch), 0.0, math.sin(half_pitch), 0.0), dtype=jnp.float64
    )
    # Place COM along road normal at static equilibrium height above the plane at origin.
    g_n = 9.80665 * math.cos(theta)
    eq_jounce = (1500.0 * 0.25 * g_n) / 28000.0
    attach_z = -0.05
    height_normal = (0.28 + 0.34 - eq_jounce) - attach_z
    n_vec = np.asarray((-math.sin(theta), 0.0, math.cos(theta)), dtype=np.float64)
    p0 = jnp.asarray(height_normal * n_vec, dtype=jnp.float64)

    state = plant.initial_state(
        position=p0,
        orientation=q_incline,
        linear_velocity=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.0),
        wheel_omega=(0.0, 0.0, 0.0, 0.0),
    )
    brake_cmd = GroundVehicleCommand(throttle=0.0, brake=1.0, steer=0.0, clutch=1.0)
    dt = jnp.asarray(0.02, dtype=jnp.float64)
    step_fn = jax.jit(lambda s: plant.step_vehicle(s, brake_cmd, dt))

    t_uphill = jnp.asarray((math.cos(theta), 0.0, math.sin(theta)), dtype=jnp.float64)
    speeds: list[float] = []
    max_patch_speed = 0.0
    for _ in range(50):
        res = step_fn(state)
        assert bool(res.successful)
        state = res.accepted_state
        v_along = float(jnp.sum(state.linear_velocity * t_uphill))
        assert math.isfinite(v_along)
        speeds.append(v_along)
        v_patch = state.linear_velocity[None, :] + jnp.cross(
            state.angular_velocity[None, :],
            res.evidence.suspension.contact_point_world - state.position[None, :],
        )
        patch_long = float(
            jnp.max(jnp.abs(jnp.sum(v_patch * t_uphill[None, :], axis=-1)))
        )
        max_patch_speed = max(max_patch_speed, patch_long)

    disp_along = float(jnp.sum((state.position - p0) * t_uphill))
    assert bool(jnp.all(state.sticky_tire.active_long))
    assert bool(jnp.all(state.sticky_tire.active_lat))
    # Contact patches remain pinned (< 0.1 mm/s) while elastic suspension pitch settles COM ~5 mm.
    assert max_patch_speed < 1.0e-4
    assert abs(disp_along) < 1.0e-2
    assert max(abs(v) for v in speeds) < 0.05
    assert abs(speeds[-1]) < 1.0e-3

    # On slick ice (mu = 0.1 < tan(15 deg) ~= 0.268), Coulomb cone clamps and car slides.
    ice_incline = PlanarRoadSurface.from_incline(theta, surface_friction=0.1)
    ice_state = plant.initial_state(
        position=p0,
        orientation=q_incline,
        linear_velocity=(0.0, 0.0, 0.0),
        angular_velocity=(0.0, 0.0, 0.0),
        wheel_omega=(0.0, 0.0, 0.0, 0.0),
        road_surface=ice_incline,
    )
    for _ in range(30):
        ice_res = plant.step_vehicle(ice_state, brake_cmd, dt, road_surface=ice_incline)
        assert bool(ice_res.successful)
        ice_state = ice_res.accepted_state
    ice_disp = float(jnp.sum((ice_state.position - p0) * t_uphill))
    assert ice_disp < -0.15


# ---------------------------------------------------------------------------
# 3. Coupled drivetrain torque conservation across all 6 differential kinds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "diff_kind",
    ["direct", "open", "limited-slip", "locked", "multi-wheel", "tracked-tank"],
    ids=["direct", "open", "limited-slip", "locked", "multi-wheel", "tracked-tank"],
)
def test_drivetrain_exact_torque_conservation_all_differentials(
    diff_kind: DifferentialKind,
) -> None:
    """Verify coupled engine-clutch-differential solve and exact torque conservation."""
    if diff_kind == "multi-wheel":
        n_wheels = 6
        ratios = (0.15, 0.15, 0.2, 0.2, 0.15, 0.15)
        locked_pairs: tuple[tuple[int, int], ...] = ()
        track_groups: tuple[tuple[int, ...], ...] = ()
        init_omega = (12.0, 14.0, 11.0, 15.0, 13.0, 10.0)
        tire_torques = (-80.0, -30.0, -60.0, -45.0, -90.0, -25.0)
        radii = (0.35,) * 6
    elif diff_kind == "tracked-tank":
        n_wheels = 4
        ratios = (0.25, 0.25, 0.25, 0.25)
        locked_pairs = ()
        track_groups = ((0, 2), (1, 3))
        init_omega = (10.0, 8.0, 12.0, 6.0)
        tire_torques = (-95.0, -40.0, -20.0, -70.0)
        # Distinct sprocket/roadwheel radii on each track to test belt-speed constraint.
        radii = (0.30, 0.30, 0.45, 0.45)
    else:
        n_wheels = 4
        ratios = (0.25, 0.25, 0.25, 0.25)
        locked_pairs = ((0, 1), (2, 3))
        track_groups = ()
        # Large left/right speed asymmetry triggers limited-slip locking.
        init_omega = (24.0, 12.0, 18.0, 10.0)
        tire_torques = (-120.0, -20.0, -85.0, -35.0)
        radii = (0.34, 0.34, 0.34, 0.34)

    diff = DifferentialParameters(
        kind=diff_kind,
        torque_ratios=ratios,
        speed_weights=ratios,
        locked_pairs=locked_pairs,
        track_wheel_groups=track_groups,
        lsd_bias_ratio=1.3,
        lsd_target_ratio=1.15,
        lsd_lock_rate=50.0,
        lsd_compliance=0.0,
    )
    plan = DrivetrainPlan(
        engine=EngineParameters(
            peak_torque=480.0, idle_omega=60.0, max_omega=650.0, moi=0.4
        ),
        clutch=ClutchParameters(strength=15.0),
        gearbox=GearboxParameters(),
        autobox=AutoboxParameters(enabled=False),
        differential=diff,
    )
    drivetrain = plan.prepare()
    state = DrivetrainState.initial(
        n_wheels, wheel_omega=init_omega, engine_omega=280.0, gear=2
    )
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    mois = jnp.full((n_wheels,), 1.25, dtype=jnp.float64)
    damping = jnp.full((n_wheels,), 0.2, dtype=jnp.float64)
    radii_arr = jnp.asarray(radii, dtype=jnp.float64)
    tire_arr = jnp.asarray(tire_torques, dtype=jnp.float64)
    brakes = jnp.zeros((n_wheels,), dtype=jnp.float64)

    res = drivetrain.step(
        state,
        0.75,
        brakes,
        0.0,
        2,
        tire_arr,
        mois,
        damping,
        radii_arr,
        dt,
        tank_thrust=(1.0, 1.0),
    )

    assert bool(res.linear_solve_successful)
    assert bool(res.validity.admissibility.globally_eligible)
    assert float(res.torque_conservation_residual) < 1.0e-10

    # Independent verification directly from updated angular velocities.
    w_new = res.state.wheel_omega
    w_old = state.wheel_omega
    wheel_lhs = mois * (w_new - w_old) / dt + damping * w_new - tire_arr
    if diff_kind == "direct":
        np.testing.assert_allclose(wheel_lhs, res.wheel_drive_torques, atol=1.0e-10)
    else:
        eng_new = res.state.engine_omega
        eng_old = state.engine_omega
        eng_damp = 0.75 * drivetrain.engine.damping_full_throttle + (
            0.25 * drivetrain.engine.damping_zero_throttle_clutch_engaged
        )
        eng_lhs = (
            drivetrain.engine.moi * (eng_new - eng_old) / dt
            + eng_damp * eng_new
            - res.engine_drive_torque
        )
        np.testing.assert_allclose(float(eng_lhs), float(res.clutch_torque), atol=1.0e-10)
        np.testing.assert_allclose(wheel_lhs, res.wheel_drive_torques, atol=1.0e-10)

        if diff_kind == "locked":
            np.testing.assert_allclose(float(w_new[0]), float(w_new[1]), atol=1.0e-12)
            np.testing.assert_allclose(float(w_new[2]), float(w_new[3]), atol=1.0e-12)
            np.testing.assert_allclose(
                float(jnp.sum(res.differential_constraint_torques)), 0.0, atol=1.0e-11
            )
        elif diff_kind == "limited-slip":
            # Front/rear ratios started at 2.0 and 1.8 (> 1.3 bias) and must tighten.
            assert float(w_new[0] / w_new[1]) < 1.6
            assert float(w_new[2] / w_new[3]) < 1.4
            np.testing.assert_allclose(
                float(jnp.sum(res.differential_constraint_torques)), 0.0, atol=1.0e-11
            )
        elif diff_kind == "tracked-tank":
            # Exact equal linear belt speed R_0 * omega_0 == R_2 * omega_2 on both tracks.
            np.testing.assert_allclose(
                float(radii_arr[0] * w_new[0]),
                float(radii_arr[2] * w_new[2]),
                atol=1.0e-12,
            )
            np.testing.assert_allclose(
                float(radii_arr[1] * w_new[1]),
                float(radii_arr[3] * w_new[3]),
                atol=1.0e-12,
            )
            # Neutral-steer differential thrust (-1, +1) drives tracks in opposite directions.
            pivot = drivetrain.step(
                DrivetrainState.initial(
                    n_wheels, wheel_omega=0.0, engine_omega=300.0, gear=2
                ),
                0.8,
                brakes,
                0.0,
                2,
                jnp.zeros((n_wheels,), dtype=jnp.float64),
                mois,
                damping,
                radii_arr,
                dt,
                tank_thrust=(-1.0, 1.0),
            )
            assert bool(pivot.linear_solve_successful)
            assert float(pivot.torque_conservation_residual) < 1.0e-11
            assert float(pivot.state.wheel_omega[0]) < -0.5
            assert float(pivot.state.wheel_omega[1]) > 0.5


# ---------------------------------------------------------------------------
# 4. Ackermann steering zero-slip turning radius & speed gain
# ---------------------------------------------------------------------------


def test_ackermann_steering_exact_zero_slip_turning_radius() -> None:
    """Verify exact Ackermann cotangent identity, speed-gain spline, and circular turn."""
    wheelbase = 2.8
    track = 1.5
    steer_plan = AckermannSteeringPlan(
        4,
        max_steer_angle=0.5,
        ackermann_axles=(
            AckermannAxleSpec(
                0,
                1,
                track_width=track,
                wheelbase=wheelbase,
                ackermann_strength=1.0,
                steer_scale=1.0,
            ),
        ),
    )
    steering = steer_plan.prepare()

    ev_left = steering.evaluate(0.6, 0.0)
    delta_l = float(ev_left.wheel_steer_angles[0])
    delta_r = float(ev_left.wheel_steer_angles[1])
    delta_center = float(ev_left.axle_center_angle)

    assert delta_l > delta_center > delta_r > 0.0
    assert float(ev_left.wheel_steer_angles[2]) == 0.0
    assert float(ev_left.wheel_steer_angles[3]) == 0.0

    cot_diff = (1.0 / math.tan(delta_r)) - (1.0 / math.tan(delta_l))
    np.testing.assert_allclose(cot_diff, track / wheelbase, rtol=1.0e-12, atol=1.0e-12)
    expected_radius = wheelbase / math.tan(delta_center)
    np.testing.assert_allclose(
        float(ev_left.turning_radius), expected_radius, rtol=1.0e-12
    )

    # Opposite turn symmetry.
    ev_right = steering.evaluate(-0.6, 0.0)
    np.testing.assert_allclose(
        float(ev_right.wheel_steer_angles[0]), -delta_r, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        float(ev_right.wheel_steer_angles[1]), -delta_l, rtol=1.0e-12
    )

    # Speed-dependent gain reduces steer angle at highway speed.
    ev_fast = steering.evaluate(0.6, 35.0)
    assert float(ev_fast.speed_gain) < float(ev_left.speed_gain)
    assert abs(float(ev_fast.axle_center_angle)) < abs(delta_center)

    # Low-speed dynamic steady turn matches kinematic Ackermann turning radius.
    plan = GroundVehiclePlan.passenger_sedan(
        differential_kind="open",
        substeps=4,
        wheelbase=wheelbase,
        track_width=track,
        max_steer_angle=0.5,
        tire_parameters=MichiganTireParameters(
            longitudinal_stiffness=50000.0,
            lateral_stiffness_y=85000.0,
            lateral_stiffness_x=2.0,
            rest_load=4000.0,
        ),
    )
    plant = plan.prepare()
    v_target = 4.0
    state = plant.initial_state(
        linear_velocity=(v_target, 0.0, 0.0),
        wheel_omega=(v_target / 0.34,) * 4,
        engine_omega=150.0,
        gear=2,
    )
    cmd = GroundVehicleCommand(
        throttle=0.08, brake=0.0, steer=0.5, clutch=0.0, gear_command=2
    )
    dt = jnp.asarray(0.02, dtype=jnp.float64)
    step_fn = jax.jit(lambda s: plant.step_vehicle(s, cmd, dt))

    last_ev = None
    for _ in range(120):
        res = step_fn(state)
        assert bool(res.successful)
        state = res.accepted_state
        last_ev = res.evidence

    assert last_ev is not None
    speed = float(jnp.linalg.norm(state.linear_velocity[:2]))
    yaw_rate = float(state.angular_velocity[2])
    assert yaw_rate > 0.1
    observed_radius = speed / yaw_rate
    kinematic_radius = float(last_ev.steering.turning_radius)
    # Tire slip adds mild understeer (< 20% deviation from zero-slip kinematic radius).
    np.testing.assert_allclose(observed_radius, kinematic_radius, rtol=0.20)


# ---------------------------------------------------------------------------
# 5. Airborne droop velocity clamp, compliance LUTs, & heightfield road
# ---------------------------------------------------------------------------


def test_airborne_droop_velocity_clamp_and_heightfield_surface() -> None:
    """Verify droop velocity limiter over a sudden drop and HeightFieldRoadSurface normals."""

    # Step-down cliff callable: flat z = 0 for x < 1.0, deep drop z = -5.0 for x >= 1.0.
    def cliff_surface(
        origins: Array, directions: Array, max_distances: Array
    ) -> tuple[Array, Array, Array, Array, Array]:
        dtype = origins.dtype
        n_w = origins.shape[0]
        on_ledge = origins[:, 0] < jnp.asarray(1.0, dtype=dtype)
        z_ground = jnp.where(
            on_ledge, jnp.asarray(0.0, dtype=dtype), jnp.asarray(-5.0, dtype=dtype)
        )
        dz = directions[:, 2]
        dist = (z_ground - origins[:, 2]) / dz
        hit = (dz < jnp.asarray(-1.0e-9, dtype=dtype)) & (dist <= max_distances)
        d_out = jnp.where(hit, dist, max_distances)
        pt = origins + d_out[:, None] * directions
        normal = jnp.broadcast_to(
            jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)[None, :], (n_w, 3)
        )
        friction = jnp.ones((n_w,), dtype=dtype)
        return hit, d_out, pt, normal, friction

    # Build non-trivial jounce-indexed camber compliance LUT via SplineTablePlan.
    r_knots = np.asarray((0.0, 0.5, 1.0), dtype=np.float64)
    camber_vals = np.asarray(
        (
            (0.02, -0.02, 0.01, -0.01),
            (0.0, 0.0, 0.0, 0.0),
            (-0.04, 0.04, -0.03, 0.03),
        ),
        dtype=np.float64,
    )
    camber_table = SplineTablePlan(
        (SplineAxisSpec(r_knots, scheme="linear"),), camber_vals
    )
    susp_params = SuspensionParameters(
        stiffness=(25000.0,) * 4,
        damping=(3000.0,) * 4,
        max_travel=(0.30,) * 4,
        sprung_mass=(375.0,) * 4,
    )
    susp_limited = SuspensionPlan(
        susp_params,
        anti_roll_bars=(AntiRollBarSpec(0, 1, 6000.0),),
        camber_table=camber_table,
        limit_expansion_velocity=True,
    ).prepare()
    susp_unlimited = SuspensionPlan(
        susp_params,
        camber_table=camber_table,
        limit_expansion_velocity=False,
    ).prepare()

    attach = jnp.asarray(
        (
            (1.4, 0.75, -0.05),
            (1.4, -0.75, -0.05),
            (-1.4, 0.75, -0.05),
            (-1.4, -0.75, -0.05),
        ),
        dtype=jnp.float64,
    )
    travel_dirs = jnp.broadcast_to(
        jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float64)[None, :], (4, 3)
    )
    radii = jnp.full((4,), 0.34, dtype=jnp.float64)
    masses = jnp.full((4,), 20.0, dtype=jnp.float64)
    gravity = jnp.asarray((0.0, 0.0, -9.80665), dtype=jnp.float64)
    rot = jnp.eye(3, dtype=jnp.float64)
    vel = jnp.asarray((12.0, 0.0, 0.0), dtype=jnp.float64)
    ang = jnp.zeros((3,), dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    # Front wheels (x = 0.2 + 1.4 = 1.6 > 1.0) just drove off the cliff; rear still on ledge.
    pos = jnp.asarray((0.2, 0.0, 0.50), dtype=jnp.float64)
    prev = SuspensionState(
        jounce=jnp.full((4,), 0.19, dtype=jnp.float64),
        jounce_speed=jnp.zeros((4,), dtype=jnp.float64),
        separation=jnp.zeros((4,), dtype=jnp.float64),
        grounded=jnp.ones((4,), dtype=jnp.bool_),
    )
    ev_lim = susp_limited.evaluate(
        prev,
        pos,
        rot,
        vel,
        ang,
        attach,
        travel_dirs,
        radii,
        masses,
        cliff_surface,
        gravity,
        dt,
    )
    ev_unlim = susp_unlimited.evaluate(
        prev,
        pos,
        rot,
        vel,
        ang,
        attach,
        travel_dirs,
        radii,
        masses,
        cliff_surface,
        gravity,
        dt,
    )

    # Without limiter, front wheels snap instantly to jounce == 0.
    np.testing.assert_allclose(np.asarray(ev_unlim.state.jounce[:2]), 0.0, atol=1.0e-12)
    # With droop velocity limiter, front wheels expand smoothly while airborne (grounded == False).
    assert bool(jnp.all(ev_lim.airborne_clamped[:2]))
    assert bool(jnp.all(~ev_lim.state.grounded[:2]))
    assert bool(jnp.all(ev_lim.normal_force[:2] == 0.0))
    assert float(ev_lim.state.jounce[0]) > 0.10
    assert float(ev_lim.state.jounce[0]) < 0.19
    assert float(ev_lim.state.jounce_speed[0]) < 0.0
    # Rear wheels remain grounded with nonzero normal force and compliance camber active.
    assert bool(jnp.all(ev_lim.state.grounded[2:]))
    assert bool(jnp.all(ev_lim.normal_force[2:] > 1000.0))
    assert abs(float(ev_lim.compliance.camber[2])) > 0.0

    # Verify HeightFieldRoadSurface analytic normal on a sloped plane z(x, y) = 0.2*x - 0.1*y.
    xs = np.linspace(-10.0, 10.0, 9, dtype=np.float64)
    ys = np.linspace(-10.0, 10.0, 9, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = 0.2 * xx - 0.1 * yy
    hf_plan = SplineTablePlan(
        (
            SplineAxisSpec(xs, scheme="cubic-natural"),
            SplineAxisSpec(ys, scheme="cubic-natural"),
        ),
        zz,
    )
    hf_surface = HeightFieldRoadSurface(hf_plan, surface_friction=0.85)
    origins = jnp.asarray(((1.5, -2.0, 1.0), (-3.0, 4.0, 1.0)), dtype=jnp.float64)
    dirs = jnp.asarray(((0.0, 0.0, -1.0), (0.0, 0.0, -1.0)), dtype=jnp.float64)
    max_d = jnp.asarray((5.0, 5.0), dtype=jnp.float64)
    hit, dist, pt, normal, mu = hf_surface.query_ray(origins, dirs, max_d)
    assert bool(jnp.all(hit))
    expected_n = np.asarray((-0.2, 0.1, 1.0), dtype=np.float64)
    expected_n = expected_n / np.linalg.norm(expected_n)
    np.testing.assert_allclose(
        np.asarray(normal[0]), expected_n, rtol=1.0e-10, atol=1.0e-10
    )
    np.testing.assert_allclose(float(pt[0, 2]), 0.2 * 1.5 - 0.1 * (-2.0), atol=1.0e-10)
    np.testing.assert_allclose(np.asarray(mu), 0.85, atol=1.0e-12)


# ---------------------------------------------------------------------------
# 6. JVP / VJP sensitivity w.r.t. tire stiffness, suspension damping, gear ratios
# ---------------------------------------------------------------------------


def test_jvp_and_vjp_sensitivity_braking_and_gearing() -> None:
    """Verify exact JVP/VJP gradients of braking distance and acceleration w.r.t. physics params."""
    plan = GroundVehiclePlan.passenger_sedan(
        differential_kind="open",
        substeps=2,
        tire_parameters=MichiganTireParameters(
            longitudinal_stiffness=18000.0,
            lateral_stiffness_y=38000.0,
            rest_load=4000.0,
        ),
        suspension_damping=3200.0,
    )
    plant = plan.prepare()
    dt = jnp.asarray(0.02, dtype=jnp.float64)

    # Moderate braking rollout from 16 m/s: tires stay unsaturated so stiffness & pitch damping matter.
    brake_init = plant.initial_state(
        linear_velocity=(16.0, 0.0, 0.0),
        wheel_omega=(16.0 / 0.34,) * 4,
        engine_omega=240.0,
        gear=3,
    )
    brake_cmd = GroundVehicleCommand(
        throttle=0.0, brake=0.22, steer=0.0, clutch=1.0, gear_command=3
    )

    @jax.jit
    def braking_distance(long_stiff: Array, susp_damp: Array) -> Array:
        params = eqx.tree_at(
            lambda p: (p.tire.longitudinal_stiffness, p.suspension.damping),
            plant.default_parameters,
            (long_stiff, jnp.broadcast_to(susp_damp, (4,))),
        )

        def _scan_step(
            s: GroundVehicleState, _x: None
        ) -> tuple[GroundVehicleState, None]:
            return plant.step_vehicle(
                s, brake_cmd, dt, parameters=params
            ).accepted_state, None

        final_state, _ = jax.lax.scan(_scan_step, brake_init, None, length=15)
        return final_state.position[0]

    k0 = jnp.asarray(18000.0, dtype=jnp.float64)
    c0 = jnp.asarray(3200.0, dtype=jnp.float64)

    g_k, g_c = jax.jit(jax.grad(braking_distance, argnums=(0, 1)))(k0, c0)
    _, jvp_k = jax.jit(
        lambda k: jax.jvp(
            lambda x: braking_distance(x, c0),
            (k,),
            (jnp.asarray(1.0, dtype=jnp.float64),),
        )
    )(k0)
    _, jvp_c = jax.jit(
        lambda c: jax.jvp(
            lambda x: braking_distance(k0, x),
            (c,),
            (jnp.asarray(1.0, dtype=jnp.float64),),
        )
    )(c0)

    assert bool(jnp.isfinite(g_k)) and bool(jnp.isfinite(g_c))
    np.testing.assert_allclose(float(g_k), float(jvp_k), rtol=1.0e-9, atol=1.0e-12)
    np.testing.assert_allclose(float(g_c), float(jvp_c), rtol=1.0e-9, atol=1.0e-12)

    eps_k = jnp.asarray(10.0, dtype=jnp.float64)
    fd_k = (braking_distance(k0 + eps_k, c0) - braking_distance(k0 - eps_k, c0)) / (
        jnp.asarray(2.0, dtype=jnp.float64) * eps_k
    )
    eps_c = jnp.asarray(5.0, dtype=jnp.float64)
    fd_c = (braking_distance(k0, c0 + eps_c) - braking_distance(k0, c0 - eps_c)) / (
        jnp.asarray(2.0, dtype=jnp.float64) * eps_c
    )
    # Stiffer longitudinal tires generate stronger braking force -> shorter braking distance.
    assert float(g_k) < 0.0
    assert abs(float(g_c)) > 0.0
    np.testing.assert_allclose(float(g_k), float(fd_k), rtol=1.0e-3)
    np.testing.assert_allclose(float(g_c), float(fd_c), rtol=1.0e-3)

    # Acceleration sensitivity w.r.t. 1st gear ratio.
    accel_init = plant.initial_state(
        linear_velocity=(2.0, 0.0, 0.0),
        wheel_omega=(2.0 / 0.34,) * 4,
        engine_omega=220.0,
        gear=2,
    )
    accel_cmd = GroundVehicleCommand(
        throttle=0.7, brake=0.0, steer=0.0, clutch=0.0, gear_command=2
    )

    @jax.jit
    def accel_speed(first_gear_ratio: Array) -> Array:
        new_ratios = plant.default_parameters.gear_ratios.at[2].set(first_gear_ratio)
        params = eqx.tree_at(
            lambda p: p.gear_ratios, plant.default_parameters, new_ratios
        )

        def _scan_step(
            s: GroundVehicleState, _x: None
        ) -> tuple[GroundVehicleState, None]:
            return plant.step_vehicle(
                s, accel_cmd, dt, parameters=params
            ).accepted_state, None

        final_state, _ = jax.lax.scan(_scan_step, accel_init, None, length=10)
        return final_state.linear_velocity[0]

    g1 = jnp.asarray(3.6, dtype=jnp.float64)
    grad_g1 = jax.jit(jax.grad(accel_speed))(g1)
    _, jvp_g1 = jax.jit(
        lambda g: jax.jvp(accel_speed, (g,), (jnp.asarray(1.0, dtype=jnp.float64),))
    )(g1)
    eps_g = jnp.asarray(1.0e-3, dtype=jnp.float64)
    fd_g1 = (accel_speed(g1 + eps_g) - accel_speed(g1 - eps_g)) / (
        jnp.asarray(2.0, dtype=jnp.float64) * eps_g
    )
    assert bool(jnp.isfinite(grad_g1)) and float(grad_g1) > 0.0
    np.testing.assert_allclose(float(grad_g1), float(jvp_g1), rtol=1.0e-9, atol=1.0e-12)
    np.testing.assert_allclose(float(grad_g1), float(fd_g1), rtol=1.0e-3)


# ---------------------------------------------------------------------------
# 7. Atomic rollback on NaN/invalid command, AbstractDiscretePlant, and vmap
# ---------------------------------------------------------------------------


def test_atomic_rollback_discrete_plant_and_vmap_batching() -> None:
    """Verify atomic rollback on NaN/invalid command, AbstractDiscretePlant, and vmap."""
    plant = GroundVehiclePlan.passenger_sedan(
        differential_kind="open", substeps=2
    ).prepare()
    bound = plant.bind_parameters()
    key = jax.random.key(42)

    reset_res = plant.reset(key, bound, initial_time=jnp.asarray(0.0, dtype=jnp.float64))
    assert bool(reset_res.successful)
    rt_state = reset_res.accepted_state

    # Valid AbstractDiscretePlant step + checkpoint/restore roundtrip.
    good_cmd = GroundVehicleCommand(
        throttle=0.5, brake=0.0, steer=0.1, clutch=0.0, gear_command=2
    )
    ctx0 = PlantStepContext(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(0.02, dtype=jnp.float64),
        jnp.asarray(0, dtype=jnp.int32),
    )
    step_res = plant.step(ctx0, rt_state, good_cmd, bound)
    assert bool(step_res.successful)
    assert int(step_res.status) == 0
    advanced = step_res.accepted_state
    assert float(advanced.payload.linear_velocity[0]) > 0.0

    ckpt = plant.checkpoint(advanced)
    assert plant.verify_checkpoint(ckpt)
    restored = plant.restore(ckpt)
    np.testing.assert_array_equal(
        np.asarray(restored.payload.position), np.asarray(advanced.payload.position)
    )

    # NaN command -> atomic rollback via AbstractDiscretePlant.step.
    nan_cmd = GroundVehicleCommand(
        throttle=jnp.asarray(jnp.nan, dtype=jnp.float64),
        brake=0.0,
        steer=0.0,
        clutch=0.0,
        gear_command=2,
    )
    ctx1 = PlantStepContext(
        jnp.asarray(0.02, dtype=jnp.float64),
        jnp.asarray(0.04, dtype=jnp.float64),
        jnp.asarray(1, dtype=jnp.int32),
    )
    nan_res = plant.step(ctx1, advanced, nan_cmd, bound)
    assert not bool(nan_res.successful)
    assert int(nan_res.status) != 0
    for acc_leaf, prev_leaf in zip(
        jax.tree.leaves(nan_res.accepted_state.payload),
        jax.tree.leaves(advanced.payload),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(acc_leaf), np.asarray(prev_leaf))
    assert float(nan_res.accepted_state.time) == float(advanced.time)
    assert int(nan_res.accepted_state.step_index) == int(advanced.step_index)

    # Out-of-range finite command -> atomic rollback via direct step_vehicle.
    bad_range_cmd = GroundVehicleCommand(
        throttle=2.5, brake=-0.1, steer=0.0, clutch=0.0, gear_command=2
    )
    direct_res = plant.step_vehicle(
        advanced.payload, bad_range_cmd, jnp.asarray(0.02, dtype=jnp.float64)
    )
    assert not bool(direct_res.successful)
    assert int(direct_res.status) == -2
    for acc_leaf, prev_leaf in zip(
        jax.tree.leaves(direct_res.accepted_state),
        jax.tree.leaves(advanced.payload),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(acc_leaf), np.asarray(prev_leaf))

    # vmap batching over throttle and symmetric steer commands inside jit.
    throttles = jnp.asarray((0.0, 0.3, 0.6, 0.9), dtype=jnp.float64)
    steers = jnp.asarray((-0.3, 0.0, 0.3), dtype=jnp.float64)
    dt_val = jnp.asarray(0.02, dtype=jnp.float64)
    v_roll = 8.0
    w_roll = v_roll / 0.34
    g_eff = float(
        plant.default_parameters.gear_ratios[2] * plant.default_parameters.final_ratio
    )
    roll_state = plant.initial_state(
        linear_velocity=(v_roll, 0.0, 0.0),
        wheel_omega=(w_roll,) * 4,
        engine_omega=g_eff * w_roll,
        gear=2,
    )

    @jax.jit
    def batched_throttle(th: Array) -> tuple[Array, Array]:
        def one_case(t_i: Array) -> tuple[Array, Array]:
            c = GroundVehicleCommand(
                throttle=t_i, brake=0.0, steer=0.0, clutch=0.0, gear_command=2
            )
            r = plant.step_vehicle(roll_state, c, dt_val)
            return r.successful, r.accepted_state.linear_velocity[0]

        return jax.vmap(one_case)(th)

    @jax.jit
    def batched_steer(st: Array) -> tuple[Array, Array]:
        def one_case(s_i: Array) -> tuple[Array, Array]:
            c = GroundVehicleCommand(
                throttle=0.2, brake=0.0, steer=s_i, clutch=0.0, gear_command=2
            )
            r = plant.step_vehicle(roll_state, c, dt_val)
            return r.successful, r.accepted_state.angular_velocity[2]

        return jax.vmap(one_case)(st)

    ok_th, vx_batch = batched_throttle(throttles)
    assert bool(jnp.all(ok_th))
    assert bool(jnp.all(jnp.diff(vx_batch) > 0.0))

    ok_st, yaw_batch = batched_steer(steers)
    assert bool(jnp.all(ok_st))
    np.testing.assert_allclose(float(yaw_batch[1]), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(float(yaw_batch[0]), -float(yaw_batch[2]), rtol=1.0e-12)
    assert float(yaw_batch[2]) > 0.0


def test_autobox_upshift_bump_stop_and_anti_roll_bar() -> None:
    """Verify automatic gearbox upshift, bump-stop unilateral contact, and anti-roll torque."""
    # Autobox initiates upshift from gear 2 to gear 3 when engine speed exceeds up_ratio.
    dt_plan = DrivetrainPlan(
        engine=EngineParameters(peak_torque=450.0, idle_omega=80.0, max_omega=600.0),
        clutch=ClutchParameters(strength=12.0),
        gearbox=GearboxParameters(switch_time=0.05),
        autobox=AutoboxParameters(latency=0.05, enabled=True),
        differential=DifferentialParameters(kind="open"),
    ).prepare()
    st = DrivetrainState.initial(4, wheel_omega=45.0, engine_omega=560.0, gear=2)
    mois = jnp.full((4,), 1.2, dtype=jnp.float64)
    damping = jnp.full((4,), 0.2, dtype=jnp.float64)
    radii = jnp.full((4,), 0.34, dtype=jnp.float64)
    zeros = jnp.zeros((4,), dtype=jnp.float64)
    dt = jnp.asarray(0.03, dtype=jnp.float64)

    for _ in range(4):
        step_res = dt_plan.step(st, 0.8, zeros, 0.0, -1, zeros, mois, damping, radii, dt)
        assert bool(step_res.linear_solve_successful)
        st = step_res.state
    assert int(st.current_gear) == 3

    # Bump-stop unilateral force + anti-roll restoring torque under chassis roll & bottom-out.
    susp_params = SuspensionParameters(
        stiffness=(25000.0,) * 4,
        damping=(3000.0,) * 4,
        max_travel=(0.25,) * 4,
        sprung_mass=(375.0,) * 4,
        bump_stop_stiffness=(250000.0,) * 4,
        bump_stop_damping=(6000.0,) * 4,
        bump_stop_restitution=(0.1,) * 4,
    )
    susp = SuspensionPlan(
        susp_params,
        anti_roll_bars=(AntiRollBarSpec(0, 1, 10000.0), AntiRollBarSpec(2, 3, 10000.0)),
    ).prepare()
    attach = jnp.asarray(
        (
            (1.4, 0.75, -0.05),
            (1.4, -0.75, -0.05),
            (-1.4, 0.75, -0.05),
            (-1.4, -0.75, -0.05),
        ),
        dtype=jnp.float64,
    )
    dirs = jnp.broadcast_to(
        jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float64)[None, :], (4, 3)
    )
    # Roll left (+X rotation by -0.08 rad lowers left wheels y=+0.75) and lower COM to hit bump stop.
    roll = -0.08
    c_r, s_r = math.cos(roll), math.sin(roll)
    rot_roll = jnp.asarray(
        ((1.0, 0.0, 0.0), (0.0, c_r, -s_r), (0.0, s_r, c_r)), dtype=jnp.float64
    )
    prev = SuspensionState(
        jounce=jnp.full((4,), 0.20, dtype=jnp.float64),
        jounce_speed=jnp.zeros((4,), dtype=jnp.float64),
        separation=jnp.zeros((4,), dtype=jnp.float64),
        grounded=jnp.ones((4,), dtype=jnp.bool_),
    )
    ev = susp.evaluate(
        prev,
        jnp.asarray((0.0, 0.0, 0.40), dtype=jnp.float64),
        rot_roll,
        jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        attach,
        dirs,
        radii,
        jnp.full((4,), 20.0, dtype=jnp.float64),
        PlanarRoadSurface(),
        jnp.asarray((0.0, 0.0, -9.80665), dtype=jnp.float64),
        jnp.asarray(0.01, dtype=jnp.float64),
    )
    # Left wheels (0, 2) bottomed out into bump stops -> unilateral limit active & bump force > 0.
    assert bool(ev.bump_stop_constraints.active[0])
    assert bool(ev.bump_stop_constraints.active[2])
    assert float(ev.bump_stop_force[0]) > 0.0
    # Left jounce > right jounce -> anti-roll torque opposes negative roll (positive +X torque).
    assert float(ev.state.jounce[0]) > float(ev.state.jounce[1])
    assert float(ev.anti_roll_torque_world[0]) > 0.0


# ---------------------------------------------------------------------------
# 8. Regression tests: sticky dwell=0, LSD launch/unilateral, plan_id,
#    anti-roll airborne pitch, droop continuity & heightfield normal,
#    Ackermann > pi/2 guard, direct-drive release & plant invariants
# ---------------------------------------------------------------------------


def test_sticky_tire_zero_dwell_threshold_gates_on_low_speed() -> None:
    """Verify threshold_time=0 never locks wheels at highway speed or lateral slide."""
    tire = MichiganTirePlan(
        sticky=StickyTireParameters(
            threshold_speed_long=0.3,
            threshold_time_long=0.0,
            threshold_speed_lat=0.3,
            threshold_time_lat=0.0,
        )
    ).prepare()
    zeros = StickyTireState.zeros(4, dtype=jnp.dtype(jnp.float64))
    radii = jnp.full((4,), 0.34, dtype=jnp.float64)
    loads = jnp.full((4,), 4000.0, dtype=jnp.float64)
    mu = jnp.full((4,), 1.0, dtype=jnp.float64)
    no_input = jnp.zeros((4,), dtype=jnp.bool_)
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    # Highway speed (50 m/s): must NOT engage longitudinal or lateral sticky constraints.
    v_highway = jnp.full((4,), 50.0, dtype=jnp.float64)
    w_highway = v_highway / radii
    s_highway = tire.update_sticky_state(
        zeros,
        v_highway,
        jnp.zeros((4,), dtype=jnp.float64),
        w_highway,
        radii,
        loads,
        mu,
        is_drive_applied=no_input,
        is_brake_applied=no_input,
        dt=dt,
    )
    assert not bool(jnp.any(s_highway.active_long))
    assert not bool(jnp.any(s_highway.active_lat))

    # Zero longitudinal speed but fast lateral slide (8 m/s): long engages, lat MUST NOT.
    s_slide = tire.update_sticky_state(
        zeros,
        jnp.zeros((4,), dtype=jnp.float64),
        jnp.full((4,), 8.0, dtype=jnp.float64),
        jnp.zeros((4,), dtype=jnp.float64),
        radii,
        loads,
        mu,
        is_drive_applied=no_input,
        is_brake_applied=no_input,
        dt=dt,
    )
    assert bool(jnp.all(s_slide.active_long))
    assert not bool(jnp.any(s_slide.active_lat))

    # Fully stopped (v_long == 0, v_lat == 0): both engage immediately when threshold_time == 0.
    s_stopped = tire.update_sticky_state(
        zeros,
        jnp.zeros((4,), dtype=jnp.float64),
        jnp.zeros((4,), dtype=jnp.float64),
        jnp.zeros((4,), dtype=jnp.float64),
        radii,
        loads,
        mu,
        is_drive_applied=no_input,
        is_brake_applied=no_input,
        dt=dt,
    )
    assert bool(jnp.all(s_stopped.active_long))
    assert bool(jnp.all(s_stopped.active_lat))


def test_lsd_stationary_wheel_launch_and_unilateral_torque_direction() -> None:
    """Verify LSD activates on 0-vs-100 rad/s launch and never reverses torque on brake."""
    diff = DifferentialParameters(
        kind="limited-slip",
        torque_ratios=(0.25, 0.25, 0.25, 0.25),
        speed_weights=(0.25, 0.25, 0.25, 0.25),
        locked_pairs=((0, 1), (2, 3)),
        lsd_bias_ratio=1.3,
        lsd_target_ratio=1.2,
        lsd_lock_rate=10.0,
        lsd_compliance=0.0,
    )
    drivetrain = DrivetrainPlan(
        engine=EngineParameters(peak_torque=450.0, idle_omega=60.0, max_omega=650.0),
        clutch=ClutchParameters(strength=12.0),
        gearbox=GearboxParameters(),
        autobox=AutoboxParameters(enabled=False),
        differential=diff,
    ).prepare()

    mois = jnp.full((4,), 1.25, dtype=jnp.float64)
    damping = jnp.full((4,), 0.2, dtype=jnp.float64)
    radii = jnp.full((4,), 0.34, dtype=jnp.float64)
    zeros = jnp.zeros((4,), dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    # 1. Stationary-wheel launch: wheel 0 spins at 100 rad/s on ice, wheel 1 stationary (0 rad/s).
    launch_state = DrivetrainState.initial(
        4, wheel_omega=(100.0, 0.0, 0.0, 0.0), engine_omega=280.0, gear=2
    )
    launch_res = jax.jit(
        lambda s: drivetrain.step(
            s,
            0.8,
            zeros,
            0.0,
            2,
            jnp.asarray((0.0, -150.0, 0.0, 0.0), dtype=jnp.float64),
            mois,
            damping,
            radii,
            dt,
        )
    )(launch_state)
    assert bool(launch_res.linear_solve_successful)
    assert float(launch_res.torque_conservation_residual) < 1.0e-10
    # LSD retards spinning wheel 0 and transfers positive torque to stationary wheel 1.
    assert float(launch_res.differential_constraint_torques[0]) < -100.0
    assert float(launch_res.differential_constraint_torques[1]) > 100.0
    assert float(launch_res.state.wheel_omega[1]) > 1.0
    np.testing.assert_allclose(
        float(
            launch_res.differential_constraint_torques[0]
            + launch_res.differential_constraint_torques[1]
        ),
        0.0,
        atol=1.0e-11,
    )

    # Reverse stationary-wheel launch (-100 vs 0 rad/s): transfers negative torque to wheel 1.
    rev_state = DrivetrainState.initial(
        4, wheel_omega=(-100.0, 0.0, 0.0, 0.0), engine_omega=200.0, gear=0
    )
    rev_res = drivetrain.step(
        rev_state, 0.5, zeros, 0.0, 0, zeros, mois, damping, radii, dt
    )
    assert bool(rev_res.linear_solve_successful)
    assert float(rev_res.torque_conservation_residual) < 1.0e-10
    assert float(rev_res.differential_constraint_torques[0]) > 100.0
    assert float(rev_res.differential_constraint_torques[1]) < -100.0
    assert float(rev_res.state.wheel_omega[1]) < -1.0

    # 2. Unilateral direction: faster wheel (24 rad/s) brakes hard below rho_target * 12 rad/s.
    # LSD must drop rather than transferring torque from the slower wheel to the braked faster wheel.
    brake_state = DrivetrainState.initial(
        4, wheel_omega=(24.0, 12.0, 12.0, 12.0), engine_omega=220.0, gear=2
    )
    heavy_left_brake = jnp.asarray((3500.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    brake_res = drivetrain.step(
        brake_state,
        0.0,
        heavy_left_brake,
        1.0,
        2,
        zeros,
        mois,
        damping,
        radii,
        jnp.asarray(0.02, dtype=jnp.float64),
    )
    assert bool(brake_res.linear_solve_successful)
    assert float(brake_res.torque_conservation_residual) < 1.0e-10
    np.testing.assert_allclose(
        np.asarray(brake_res.differential_constraint_torques[:2]),
        0.0,
        atol=1.0e-12,
    )


def test_drivetrain_plan_id_sensitive_to_static_lsd_gearbox_and_autobox_fields() -> None:
    """Verify DrivetrainPlan.plan_id hashes all static LSD, gearbox, and autobox fields."""
    base_diff = DifferentialParameters(
        kind="limited-slip",
        locked_pairs=((0, 1), (2, 3)),
        lsd_bias_ratio=1.3,
        lsd_target_ratio=1.2,
        lsd_lock_rate=10.0,
        lsd_compliance=0.0,
    )
    base_gb = GearboxParameters(neutral_gear_index=1, switch_time=0.15)
    base_ab = AutoboxParameters(latency=0.5, enabled=True)

    plans = [
        DrivetrainPlan(gearbox=base_gb, autobox=base_ab, differential=base_diff),
        DrivetrainPlan(
            gearbox=base_gb,
            autobox=base_ab,
            differential=DifferentialParameters(
                kind="limited-slip",
                locked_pairs=((0, 1), (2, 3)),
                lsd_bias_ratio=1.6,
                lsd_target_ratio=1.2,
                lsd_lock_rate=10.0,
                lsd_compliance=0.0,
            ),
        ),
        DrivetrainPlan(
            gearbox=base_gb,
            autobox=base_ab,
            differential=DifferentialParameters(
                kind="limited-slip",
                locked_pairs=((0, 1), (2, 3)),
                lsd_bias_ratio=1.3,
                lsd_target_ratio=1.1,
                lsd_lock_rate=10.0,
                lsd_compliance=0.0,
            ),
        ),
        DrivetrainPlan(
            gearbox=base_gb,
            autobox=base_ab,
            differential=DifferentialParameters(
                kind="limited-slip",
                locked_pairs=((0, 1), (2, 3)),
                lsd_bias_ratio=1.3,
                lsd_target_ratio=1.2,
                lsd_lock_rate=25.0,
                lsd_compliance=0.0,
            ),
        ),
        DrivetrainPlan(
            gearbox=base_gb,
            autobox=base_ab,
            differential=DifferentialParameters(
                kind="limited-slip",
                locked_pairs=((0, 1), (2, 3)),
                lsd_bias_ratio=1.3,
                lsd_target_ratio=1.2,
                lsd_lock_rate=10.0,
                lsd_compliance=0.05,
            ),
        ),
        DrivetrainPlan(
            gearbox=GearboxParameters(neutral_gear_index=1, switch_time=0.30),
            autobox=base_ab,
            differential=base_diff,
        ),
        DrivetrainPlan(
            gearbox=GearboxParameters(neutral_gear_index=0, switch_time=0.15),
            autobox=base_ab,
            differential=base_diff,
        ),
        DrivetrainPlan(
            gearbox=base_gb,
            autobox=AutoboxParameters(latency=0.5, enabled=False),
            differential=base_diff,
        ),
        DrivetrainPlan(
            gearbox=base_gb,
            autobox=AutoboxParameters(latency=1.0, enabled=True),
            differential=base_diff,
        ),
    ]
    ids = [p.plan_id for p in plans]
    assert len(set(ids)) == len(plans)


def test_anti_roll_bar_zero_phantom_pitch_when_one_wheel_airborne() -> None:
    """Verify an anti-roll bar injects zero torque when either wheel on its axle is airborne."""

    def left_ledge_surface(
        origins: Array, directions: Array, max_distances: Array
    ) -> tuple[Array, Array, Array, Array, Array]:
        dtype = origins.dtype
        n_w = origins.shape[0]
        on_ledge = origins[:, 1] >= jnp.asarray(0.0, dtype=dtype)
        z_ground = jnp.where(
            on_ledge, jnp.asarray(0.0, dtype=dtype), jnp.asarray(-5.0, dtype=dtype)
        )
        dz = directions[:, 2]
        dist = (z_ground - origins[:, 2]) / dz
        hit = (dz < jnp.asarray(-1.0e-9, dtype=dtype)) & (dist <= max_distances)
        d_out = jnp.where(hit, dist, max_distances)
        pt = origins + d_out[:, None] * directions
        normal = jnp.broadcast_to(
            jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)[None, :], (n_w, 3)
        )
        return hit, d_out, pt, normal, jnp.ones((n_w,), dtype=dtype)

    susp = SuspensionPlan(
        SuspensionParameters(
            stiffness=(25000.0,) * 4,
            damping=(3000.0,) * 4,
            max_travel=(0.30,) * 4,
            sprung_mass=(375.0,) * 4,
        ),
        anti_roll_bars=(AntiRollBarSpec(0, 1, 10000.0), AntiRollBarSpec(2, 3, 10000.0)),
        limit_expansion_velocity=False,
    ).prepare()
    attach = jnp.asarray(
        (
            (1.4, 0.75, -0.05),
            (1.4, -0.75, -0.05),
            (-1.4, 0.75, -0.05),
            (-1.4, -0.75, -0.05),
        ),
        dtype=jnp.float64,
    )
    dirs = jnp.broadcast_to(
        jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float64)[None, :], (4, 3)
    )
    prev = SuspensionState.zeros(4, dtype=jnp.dtype(jnp.float64))
    ev = susp.evaluate(
        prev,
        jnp.asarray((0.0, 0.0, 0.50), dtype=jnp.float64),
        jnp.eye(3, dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        attach,
        dirs,
        jnp.full((4,), 0.34, dtype=jnp.float64),
        jnp.full((4,), 20.0, dtype=jnp.float64),
        left_ledge_surface,
        jnp.asarray((0.0, 0.0, -9.80665), dtype=jnp.float64),
        jnp.asarray(0.01, dtype=jnp.float64),
    )
    assert bool(ev.state.grounded[0]) and bool(ev.state.grounded[2])
    assert not bool(ev.state.grounded[1]) and not bool(ev.state.grounded[3])
    np.testing.assert_allclose(np.asarray(ev.anti_roll_torque_world), 0.0, atol=1.0e-14)


def test_droop_continuity_airborne_gravity_and_curved_heightfield_normal() -> None:
    """Verify airborne droop gravity boost, C0 limiter continuity, and converged HF normal."""
    susp = SuspensionPlan(
        SuspensionParameters(
            stiffness=(20000.0,) * 4,
            damping=(2500.0,) * 4,
            max_travel=(0.30,) * 4,
            sprung_mass=(375.0,) * 4,
        ),
        limit_expansion_velocity=True,
    ).prepare()
    attach = jnp.asarray(
        (
            (1.4, 0.75, 0.0),
            (1.4, -0.75, 0.0),
            (-1.4, 0.75, 0.0),
            (-1.4, -0.75, 0.0),
        ),
        dtype=jnp.float64,
    )
    dirs = jnp.broadcast_to(
        jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float64)[None, :], (4, 3)
    )
    radii = jnp.full((4,), 0.34, dtype=jnp.float64)
    masses = jnp.full((4,), 20.0, dtype=jnp.float64)
    gravity = jnp.asarray((0.0, 0.0, -9.80665), dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    prev = SuspensionState(
        jounce=jnp.full((4,), 0.15, dtype=jnp.float64),
        jounce_speed=jnp.zeros((4,), dtype=jnp.float64),
        separation=jnp.zeros((4,), dtype=jnp.float64),
        grounded=jnp.ones((4,), dtype=jnp.bool_),
    )

    # Expected v_max = (0.15 * 20000 / 20) * 0.01 + 9.80665 * 0.01 = 1.5980665 m/s.
    v_max_expected = (0.15 * 20000.0 / 20.0) * 0.01 + 9.80665 * 0.01

    # Airborne wheels (road far below at z = -10) receive gravity boost in droop expansion speed.
    ev_air = susp.evaluate(
        prev,
        jnp.asarray((0.0, 0.0, 0.50), dtype=jnp.float64),
        jnp.eye(3, dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        attach,
        dirs,
        radii,
        masses,
        PlanarRoadSurface(point=(0.0, 0.0, -10.0)),
        gravity,
        dt,
    )
    assert bool(jnp.all(ev_air.airborne_clamped))
    np.testing.assert_allclose(
        float(ev_air.state.jounce_speed[0]), -v_max_expected, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        float(ev_air.state.jounce[0]), 0.15 - v_max_expected * 0.01, rtol=1.0e-12
    )

    # C0 continuity across jounce_speed == -v_max_expected on a grounded surface.
    # For flat z = 0, raw_jounce = max_travel + radius - pos_z = 0.64 - pos_z.
    j_crit = 0.15 - v_max_expected * 0.01
    eps_j = 1.0e-6
    ev_above = susp.evaluate(
        prev,
        jnp.asarray((0.0, 0.0, 0.64 - (j_crit + eps_j)), dtype=jnp.float64),
        jnp.eye(3, dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        attach,
        dirs,
        radii,
        masses,
        PlanarRoadSurface(),
        gravity,
        dt,
    )
    ev_below = susp.evaluate(
        prev,
        jnp.asarray((0.0, 0.0, 0.64 - (j_crit - eps_j)), dtype=jnp.float64),
        jnp.eye(3, dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        jnp.zeros((3,), dtype=jnp.float64),
        attach,
        dirs,
        radii,
        masses,
        PlanarRoadSurface(),
        gravity,
        dt,
    )
    assert not bool(ev_above.airborne_clamped[0])
    assert bool(ev_below.airborne_clamped[0])
    np.testing.assert_allclose(
        float(ev_above.state.jounce_speed[0]),
        float(ev_below.state.jounce_speed[0]),
        atol=2.0e-4,
    )
    np.testing.assert_allclose(
        float(ev_above.state.jounce[0]), float(ev_below.state.jounce[0]), atol=2.0e-6
    )

    # Curved quadratic HeightFieldRoadSurface with strongly tilted ray:
    # surface normal must match the analytic gradient at the converged contact point pt_final.
    xs = np.linspace(-10.0, 10.0, 21, dtype=np.float64)
    ys = np.linspace(-10.0, 10.0, 21, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    zz = 0.08 * xx * xx + 0.05 * yy * yy
    hf_surface = HeightFieldRoadSurface(
        SplineTablePlan(
            (
                SplineAxisSpec(xs, scheme="cubic-natural"),
                SplineAxisSpec(ys, scheme="cubic-natural"),
            ),
            zz,
        )
    )
    raw_dir = np.asarray((0.6, -0.4, -0.7), dtype=np.float64)
    unit_dir = raw_dir / np.linalg.norm(raw_dir)
    hit, _, pt, normal, _ = hf_surface.query_ray(
        jnp.asarray(((0.0, 0.0, 3.0),), dtype=jnp.float64),
        jnp.asarray((unit_dir,), dtype=jnp.float64),
        jnp.asarray((10.0,), dtype=jnp.float64),
    )
    assert bool(hit[0])
    px, py, pz = float(pt[0, 0]), float(pt[0, 1]), float(pt[0, 2])
    assert abs(pz - (0.08 * px * px + 0.05 * py * py)) < 1.0e-3
    n_exact = np.asarray((-0.16 * px, -0.10 * py, 1.0), dtype=np.float64)
    n_exact = n_exact / np.linalg.norm(n_exact)
    np.testing.assert_allclose(np.asarray(normal[0]), n_exact, atol=1.0e-4)


def test_ackermann_steering_rejects_angles_above_pi_over_2_and_excess_speed_gain() -> (
    None
):
    """Verify AckermannSteeringPlan refuses steer_scale*max_angle >= 0.48*pi and high speed gain."""
    with pytest.raises(ValueError, match="0.48\\*pi"):
        AckermannSteeringPlan(
            4,
            max_steer_angle=0.7,
            ackermann_axles=(
                AckermannAxleSpec(0, 1, track_width=1.5, wheelbase=2.8, steer_scale=3.0),
            ),
        )

    high_gain_table = SplineTablePlan(
        (SplineAxisSpec(np.asarray((0.0, 20.0), dtype=np.float64), scheme="linear"),),
        np.asarray((2.0, 1.0), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="0.48\\*pi"):
        AckermannSteeringPlan(
            4,
            max_steer_angle=0.8,
            ackermann_axles=(
                AckermannAxleSpec(0, 1, track_width=1.5, wheelbase=2.8, steer_scale=1.0),
            ),
            speed_gain_table=high_gain_table,
        )


def test_plant_direct_drive_sticky_release_road_identity_elevation_and_substep_admissibility() -> (
    None
):
    """Verify direct-drive sticky release, road_surface plant_id, elevated init, and substep rollback."""
    # 1. Direct-drive vehicle with zero torque_ratios releases sticky tires cleanly on throttle.
    base_plan = GroundVehiclePlan.passenger_sedan(
        differential_kind="direct",
        sticky_parameters=StickyTireParameters(
            threshold_speed_long=0.3,
            threshold_time_long=0.0,
            threshold_speed_lat=0.3,
            threshold_time_lat=0.0,
        ),
        substeps=2,
    )
    direct_dt = DrivetrainPlan(
        engine=base_plan.drivetrain.engine,
        clutch=base_plan.drivetrain.clutch,
        gearbox=base_plan.drivetrain.gearbox,
        autobox=AutoboxParameters(enabled=False),
        differential=DifferentialParameters(
            kind="direct",
            torque_ratios=(0.0, 0.0, 0.0, 0.0),
            direct_drive_max_torques=(800.0, 800.0, 800.0, 800.0),
        ),
    )
    direct_plant = GroundVehiclePlan(
        chassis=base_plan.chassis,
        wheels=base_plan.wheels,
        tire=base_plan.tire,
        suspension=base_plan.suspension,
        drivetrain=direct_dt,
        steering=base_plan.steering,
        substeps=2,
    ).prepare()
    dt = jnp.asarray(0.02, dtype=jnp.float64)
    s_rest = direct_plant.initial_state()
    r_hold = direct_plant.step_vehicle(
        s_rest,
        GroundVehicleCommand(throttle=0.0, brake=0.0, clutch=1.0, gear_command=2),
        dt,
    )
    assert bool(r_hold.successful)
    assert bool(jnp.all(r_hold.accepted_state.sticky_tire.active_long))

    r_launch = direct_plant.step_vehicle(
        r_hold.accepted_state,
        GroundVehicleCommand(throttle=0.8, brake=0.0, clutch=1.0, gear_command=2),
        dt,
    )
    assert bool(r_launch.successful)
    assert not bool(jnp.any(r_launch.accepted_state.sticky_tire.active_long))
    assert float(r_launch.accepted_state.linear_velocity[0]) > 0.02

    # 2. PreparedGroundVehiclePlant plant_id & numeric_revision include road_surface identity.
    dry_road = PlanarRoadSurface(surface_friction=1.0)
    wet_road = PlanarRoadSurface(surface_friction=0.35)
    plant_dry = PreparedGroundVehiclePlant(
        chassis=direct_plant.chassis,
        wheels=direct_plant.wheels,
        tire=direct_plant.tire,
        suspension=direct_plant.suspension,
        drivetrain=direct_plant.drivetrain,
        steering=direct_plant.steering,
        road_surface=dry_road,
        default_parameters=direct_plant.default_parameters,
        initial_template=direct_plant.initial_template,
        substeps=2,
    )
    plant_wet = PreparedGroundVehiclePlant(
        chassis=direct_plant.chassis,
        wheels=direct_plant.wheels,
        tire=direct_plant.tire,
        suspension=direct_plant.suspension,
        drivetrain=direct_plant.drivetrain,
        steering=direct_plant.steering,
        road_surface=wet_road,
        default_parameters=direct_plant.default_parameters,
        initial_template=direct_plant.initial_template,
        substeps=2,
    )
    assert plant_dry.plant_id != plant_wet.plant_id
    assert (
        plant_dry.numeric_revision.revision_id != plant_wet.numeric_revision.revision_id
    )

    # 3. initial_state(position=None) queries road_surface elevation at (0, 0).
    elevated_plant = GroundVehiclePlan.passenger_sedan(
        road_surface=PlanarRoadSurface(point=(0.0, 0.0, 25.0)), substeps=2
    ).prepare()
    elev_state = elevated_plant.initial_state()
    assert 25.0 < float(elev_state.position[2]) < 26.5
    assert bool(jnp.all(elev_state.suspension.grounded))
    assert bool(jnp.all(elev_state.suspension.jounce > 0.05))

    xs = np.linspace(-10.0, 10.0, 5, dtype=np.float64)
    ys = np.linspace(-10.0, 10.0, 5, dtype=np.float64)
    depressed_hf = HeightFieldRoadSurface(
        SplineTablePlan(
            (SplineAxisSpec(xs, scheme="linear"), SplineAxisSpec(ys, scheme="linear")),
            np.full((5, 5), -12.0, dtype=np.float64),
        )
    )
    dep_state = elevated_plant.initial_state(road_surface=depressed_hf)
    assert -12.0 < float(dep_state.position[2]) < -10.5
    assert bool(jnp.all(dep_state.suspension.grounded))

    # 4. Intermediate substep admissibility failure is accumulated and triggers atomic rollback.
    def transient_bad_friction_strip(
        origins: Array, directions: Array, max_distances: Array
    ) -> tuple[Array, Array, Array, Array, Array]:
        dtype = origins.dtype
        n_w = origins.shape[0]
        dz = directions[:, 2]
        dist = -origins[:, 2] / dz
        hit = (dz < jnp.asarray(-1.0e-9, dtype=dtype)) & (dist <= max_distances)
        d_out = jnp.where(hit, dist, max_distances)
        pt = origins + d_out[:, None] * directions
        normal = jnp.broadcast_to(
            jnp.asarray((0.0, 0.0, 1.0), dtype=dtype)[None, :], (n_w, 3)
        )
        # Negative friction only on a narrow strip around front wheel initial x (~1.4 m):
        # substep 0 sees mu=-1.0 (inadmissible), while substeps 1..3 have passed onto mu=1.0.
        in_bad_strip = (pt[:, 0] >= jnp.asarray(1.35, dtype=dtype)) & (
            pt[:, 0] < jnp.asarray(1.44, dtype=dtype)
        )
        mu = jnp.where(
            in_bad_strip, jnp.asarray(-1.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype)
        )
        return hit, d_out, pt, normal, mu

    substep_plant = GroundVehiclePlan.passenger_sedan(substeps=4).prepare()
    v_run = 15.0
    s_run = substep_plant.initial_state(
        linear_velocity=(v_run, 0.0, 0.0),
        wheel_omega=(v_run / 0.34,) * 4,
        engine_omega=240.0,
        gear=3,
    )
    res_strip = substep_plant.step_vehicle(
        s_run,
        GroundVehicleCommand(
            throttle=0.2, brake=0.0, steer=0.0, clutch=0.0, gear_command=3
        ),
        jnp.asarray(0.02, dtype=jnp.float64),
        road_surface=transient_bad_friction_strip,
    )
    assert not bool(res_strip.successful)
    assert int(res_strip.status) == 1
    assert not bool(res_strip.evidence.validity.admissibility.globally_eligible)
    for acc_leaf, prev_leaf in zip(
        jax.tree.leaves(res_strip.accepted_state),
        jax.tree.leaves(s_run),
        strict=True,
    ):
        np.testing.assert_array_equal(np.asarray(acc_leaf), np.asarray(prev_leaf))
    # Verify ChassisSpec / WheelGeometrySpec types remain importable and consistent.
    assert isinstance(substep_plant.chassis, ChassisSpec)
    assert isinstance(substep_plant.wheels, WheelGeometrySpec)
