#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._admissibility import AdmissibilityReason
from phydrax.applications.contact import build_delassus_operator
from phydrax.discretization.particle import (
    ParticleSetPlan,
    PreparedRigidBodySet,
    quaternion_rotation_matrix,
    rigid_body_kick_drift_kick,
    rigid_body_world_inertia,
    RigidBodyKinematics,
    RigidBodyLoad,
    RigidBodySetPlan,
    RigidHydrodynamicRegime,
    RigidImplicitComplianceOperator,
    RigidImplicitReason,
    RigidImplicitResistanceStepPlan,
    RigidImplicitStepResult,
)
from phydrax.linalg import ArraySpace, DenseLinearOperator, DualSpace


def _make_bodies(
    masses: np.ndarray,
    inertia: np.ndarray,
    *,
    fixed_mask: np.ndarray | None = None,
    dtype: np.dtype = np.dtype(np.float64),
) -> PreparedRigidBodySet:
    count = masses.shape[0]
    particles = ParticleSetPlan(
        np.arange(count, dtype=np.int64),
        masses.astype(dtype),
        ambient_dimension=3,
    ).prepare()
    plan = RigidBodySetPlan(
        np.zeros((count,), dtype=np.int32),
        inertia.astype(dtype),
        fixed_mask=fixed_mask,
    )
    return plan.prepare(particles)


def _chiral_spd_resistance(dtype: np.dtype = np.dtype(np.float64)) -> Array:
    """Symmetric positive-definite 6x6 chiral resistance with R_TR != 0."""
    matrix = np.array(
        [
            [6.0, 0.2, -0.1, 0.15, 0.0, 0.05],
            [0.2, 5.5, 0.15, 0.0, 0.12, -0.04],
            [-0.1, 0.15, 7.0, 0.05, -0.04, 1.4],
            [0.15, 0.0, 0.05, 4.0, 0.1, -0.08],
            [0.0, 0.12, -0.04, 0.1, 4.2, 0.06],
            [0.05, -0.04, 1.4, -0.08, 0.06, 5.0],
        ],
        dtype=dtype,
    )
    return jnp.asarray(matrix, dtype=dtype)


def _two_body_coupled_resistance(dtype: np.dtype = np.dtype(np.float64)) -> Array:
    """Symmetric positive-definite 12x12 grand resistance with cross-body coupling."""
    r0 = np.asarray(_chiral_spd_resistance(dtype))
    r1 = np.diag(np.array([8.0, 7.5, 9.0, 5.0, 5.5, 6.0], dtype=dtype))
    coupling = np.zeros((6, 6), dtype=dtype)
    coupling[0, 0] = -0.8
    coupling[1, 1] = -0.5
    coupling[2, 2] = -0.9
    coupling[2, 5] = 0.25
    coupling[5, 2] = 0.25
    coupling[3, 3] = -0.3
    coupling[5, 5] = -0.4
    grand = np.block([[r0, coupling], [coupling.T, r1]])
    return jnp.asarray(grand, dtype=dtype)


@pytest.mark.strict_jax
def test_stiff_implicit_stability_and_exponential_relaxation() -> None:
    mass = 1.0
    inertia_scalar = 0.4
    r_tt = 100.0
    r_rr = 40.0
    tau_relax = mass / r_tt  # 0.01 s
    stiff_dt = 1000.0 * tau_relax  # 10.0 s; explicit KDK diverges by ~1000x/step

    bodies = _make_bodies(
        np.array([mass], dtype=np.float64),
        (inertia_scalar * np.eye(3, dtype=np.float64))[None, :, :],
    )
    resistance = jnp.diag(
        jnp.asarray([r_tt, r_tt, r_tt, r_rr, r_rr, r_rr], dtype=jnp.float64)
    )
    v0 = jnp.asarray([[2.5, -1.2, 0.8]], dtype=jnp.float64)
    w0 = jnp.asarray([[-0.6, 1.4, 0.9]], dtype=jnp.float64)
    kin0 = bodies.kinematics(
        jnp.zeros((1, 3), dtype=jnp.float64),
        v0,
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        w0,
    )
    load = bodies.load(
        jnp.asarray([[15.0, -5.0, 8.0]], dtype=jnp.float64),
        jnp.asarray([[2.0, -1.6, 4.0]], dtype=jnp.float64),
    )

    plan = RigidImplicitResistanceStepPlan(bodies, regime="inertial-implicit")
    result = plan.step(kin0, resistance, stiff_dt, external_load=load)

    assert isinstance(result, RigidImplicitStepResult)
    assert bool(result.successful)
    assert bool(result.finite)
    assert bool(result.admissibility.globally_eligible)
    assert result.thermal_twist is None
    assert float(result.linear_residual_norm) < 1.0e-12

    # Exact backward-Euler relaxation at dt = 1000 * tau:
    v_inf = load.force / r_tt
    w_inf = load.torque / r_rr
    v_expected = v_inf + (v0 - v_inf) / (1.0 + stiff_dt / tau_relax)
    w_expected = w_inf + (w0 - w_inf) / (1.0 + stiff_dt / tau_relax)
    np.testing.assert_allclose(
        np.asarray(result.kinematics.velocity),
        np.asarray(v_expected),
        rtol=1.0e-13,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        np.asarray(result.kinematics.angular_velocity),
        np.asarray(w_expected),
        rtol=1.0e-13,
        atol=1.0e-14,
    )

    # Planted control: explicit KDK with same stiff drag explodes at dt = 1000 * tau.
    def drag_load(
        _time: Array, state: RigidBodyKinematics, _args: object
    ) -> RigidBodyLoad:
        return RigidBodyLoad(
            load.force - r_tt * state.velocity,
            load.torque - r_rr * state.angular_velocity,
        )

    explicit = rigid_body_kick_drift_kick(
        bodies,
        kin0,
        drag_load(jnp.asarray(0.0, dtype=jnp.float64), kin0, None),
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(stiff_dt, dtype=jnp.float64),
        drag_load,
        None,
    )
    assert float(jnp.linalg.norm(explicit.kinematics.velocity)) > 1.0e5

    # Fine-step rollout converges to analytic exponential relaxation.
    horizon = 0.02
    substeps = 1000
    sub_dt = horizon / substeps

    def scan_step(
        state: RigidBodyKinematics, _: None
    ) -> tuple[RigidBodyKinematics, None]:
        step_res = plan.step(state, resistance, sub_dt, external_load=load)
        return step_res.kinematics, None

    final_kin, _ = jax.jit(lambda s: jax.lax.scan(scan_step, s, length=substeps))(kin0)
    decay = np.exp(-horizon / tau_relax)
    v_analytic = np.asarray(v_inf) + (np.asarray(v0) - np.asarray(v_inf)) * decay
    w_analytic = np.asarray(w_inf) + (np.asarray(w0) - np.asarray(w_inf)) * decay
    np.testing.assert_allclose(
        np.asarray(final_kin.velocity), v_analytic, rtol=5.0e-3, atol=5.0e-4
    )
    np.testing.assert_allclose(
        np.asarray(final_kin.angular_velocity), w_analytic, rtol=5.0e-3, atol=5.0e-4
    )


@pytest.mark.strict_jax
def test_si_microrobot_equilibrated_solve_succeeds() -> None:
    """Real SI 10-micron microrobot (R_TT/R_RR ~ 1e10) solves cleanly."""
    radius = 1.0e-5
    density = 2000.0
    viscosity = 1.0e-3
    mass = (4.0 / 3.0) * np.pi * radius**3 * density
    inertia_s = 0.4 * mass * radius**2
    r_tt = 6.0 * np.pi * viscosity * radius
    r_rr = 8.0 * np.pi * viscosity * radius**3

    bodies = _make_bodies(
        np.array([mass], dtype=np.float64),
        (inertia_s * np.eye(3, dtype=np.float64))[None, :, :],
    )
    resistance = jnp.diag(
        jnp.asarray([r_tt, r_tt, r_tt, r_rr, r_rr, r_rr], dtype=jnp.float64)
    )
    kin0 = bodies.kinematics(
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    load = bodies.load(
        jnp.asarray([[1.0e-12, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0, 1.0e-17]], dtype=jnp.float64),
    )
    dt = 1.0e-2

    for regime in ("inertial-implicit", "overdamped"):
        regime_typed: RigidHydrodynamicRegime = regime
        plan = RigidImplicitResistanceStepPlan(bodies, regime=regime_typed)
        res = plan.step(kin0, resistance, dt, external_load=load)
        assert bool(res.successful)
        assert bool(res.admissibility.globally_eligible)
        np.testing.assert_allclose(
            float(res.kinematics.velocity[0, 0]),
            1.0e-12 / (mass / dt + r_tt if regime == "inertial-implicit" else r_tt),
            rtol=1.0e-12,
        )
        np.testing.assert_allclose(
            float(res.kinematics.angular_velocity[0, 2]),
            1.0e-17 / (inertia_s / dt + r_rr if regime == "inertial-implicit" else r_rr),
            rtol=1.0e-12,
        )


@pytest.mark.strict_jax
def test_float32_velocity_delta_eliminates_phase_lag_rounding_drift() -> None:
    """MIME-ANO-113: rotating torque with |tau| / |(I/dt) omega| ~ 1e-4 in float32."""
    dt = 1.0e-4
    steps = 1000
    r_rr = 1.3
    inertia_val = 0.7
    omega_drive = 1.7
    dipole_mag = 2.8  # equilibrium |tau| = r_rr * omega_drive = 2.21; |(I/dt) w| = 1.19e4
    delta_eq = float(np.arcsin(r_rr * omega_drive / dipole_mag))

    def run_rotating_dipole(dtype: np.dtype) -> tuple[float, Array]:
        bodies = _make_bodies(
            np.array([1.0], dtype=dtype),
            (inertia_val * np.eye(3, dtype=dtype))[None, :, :],
            dtype=dtype,
        )
        resistance = jnp.diag(
            jnp.asarray([r_rr, r_rr, r_rr, r_rr, r_rr, r_rr], dtype=dtype)
        )
        q0 = jnp.asarray(
            [[np.cos(-0.5 * delta_eq), 0.0, 0.0, np.sin(-0.5 * delta_eq)]],
            dtype=dtype,
        )
        kin0 = RigidBodyKinematics(
            jnp.zeros((1, 3), dtype=dtype),
            jnp.zeros((1, 3), dtype=dtype),
            q0,
            jnp.asarray([[0.0, 0.0, omega_drive]], dtype=dtype),
        )
        plan = RigidImplicitResistanceStepPlan(bodies, regime="inertial-implicit")
        dt_arr = jnp.asarray(dt, dtype=dtype)
        drive_arr = jnp.asarray(omega_drive, dtype=dtype)
        m_body = jnp.asarray([dipole_mag, 0.0, 0.0], dtype=dtype)
        zero_scalar = jnp.zeros((), dtype=dtype)
        zero_force = jnp.zeros((1, 3), dtype=dtype)

        def step_fn(
            state: RigidBodyKinematics, index: Array
        ) -> tuple[RigidBodyKinematics, None]:
            t = index.astype(dtype) * dt_arr
            field = jnp.stack(
                (jnp.cos(drive_arr * t), jnp.sin(drive_arr * t), zero_scalar)
            )
            rot = quaternion_rotation_matrix(state.orientation)[0]
            m_world = rot @ m_body
            torque = jnp.cross(m_world, field)[None, :]
            out = plan.step(
                state,
                resistance,
                dt_arr,
                external_load=RigidBodyLoad(zero_force, torque),
            )
            return out.kinematics, None

        final_kin, _ = jax.jit(
            lambda s: jax.lax.scan(step_fn, s, jnp.arange(steps, dtype=jnp.int32))
        )(kin0)
        rot_end = quaternion_rotation_matrix(final_kin.orientation)[0]
        angle_end = float(np.arctan2(float(rot_end[1, 0]), float(rot_end[0, 0])))
        return angle_end, final_kin.angular_velocity[0]

    angle_f32, omega_f32 = run_rotating_dipole(np.dtype(np.float32))
    angle_f64, omega_f64 = run_rotating_dipole(np.dtype(np.float64))

    assert omega_f32.dtype == jnp.float32
    assert omega_f64.dtype == jnp.float64

    # Velocity-delta in float32 matches float64 without phase-lag or speed drift.
    phase_err_delta = abs(angle_f32 - angle_f64)
    speed_err_delta = abs(float(omega_f32[2]) - float(omega_f64[2]))
    assert phase_err_delta < 5.0e-6
    assert speed_err_delta < 2.0e-7

    # Planted control: naive (I/dt) omega + tau RHS suffers float32 rounding bias.
    dt_f32 = jnp.asarray(dt, dtype=jnp.float32)
    inv_dt_f32 = jnp.asarray(1.0, dtype=jnp.float32) / dt_f32
    i_f32 = jnp.asarray(inertia_val, dtype=jnp.float32)
    r_f32 = jnp.asarray(r_rr, dtype=jnp.float32)
    drive_f32 = jnp.asarray(omega_drive, dtype=jnp.float32)
    m_f32 = jnp.asarray(dipole_mag, dtype=jnp.float32)

    def naive_step(
        carry: tuple[Array, Array], index: Array
    ) -> tuple[tuple[Array, Array], None]:
        angle, omega_z = carry
        t = index.astype(jnp.float32) * dt_f32
        tau_z = m_f32 * jnp.sin(drive_f32 * t - angle)
        rhs = (i_f32 * inv_dt_f32) * omega_z + tau_z
        next_omega = rhs / (i_f32 * inv_dt_f32 + r_f32)
        next_angle = angle + dt_f32 * next_omega
        return (next_angle, next_omega), None

    (_, naive_omega_z), _ = jax.jit(
        lambda init: jax.lax.scan(naive_step, init, jnp.arange(steps, dtype=jnp.int32))
    )(
        (
            jnp.asarray(-delta_eq, dtype=jnp.float32),
            jnp.asarray(omega_drive, dtype=jnp.float32),
        )
    )
    speed_err_naive = abs(float(naive_omega_z) - float(omega_f64[2]))
    assert speed_err_naive > 10.0 * speed_err_delta


@pytest.mark.strict_jax
def test_asymmetric_body_midpoint_gyroscopic_energy_stability() -> None:
    """MIME-ANO-129: midpoint gyroscopic Jacobian prevents monotonic energy growth."""
    inertia_diag = np.diag(np.array([1.0, 2.0, 3.0], dtype=np.float64))
    bodies = _make_bodies(
        np.array([1.0], dtype=np.float64),
        inertia_diag[None, :, :],
    )
    resistance = jnp.zeros((6, 6), dtype=jnp.float64)
    kin0 = bodies.kinematics(
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.7, 1.1, 0.5]], dtype=jnp.float64),
    )
    dt = 0.05
    steps = 200

    def rotational_energy(state: RigidBodyKinematics) -> Array:
        world_inertia, _ = rigid_body_world_inertia(bodies, state.orientation)
        omega = state.angular_velocity[0]
        return jnp.asarray(0.5, dtype=jnp.float64) * (omega @ (world_inertia[0] @ omega))

    def rollout(use_midpoint: bool) -> tuple[Array, Array]:
        plan = RigidImplicitResistanceStepPlan(
            bodies,
            regime="inertial-implicit",
            use_midpoint_gyroscopic=use_midpoint,
        )

        def body_fn(
            state: RigidBodyKinematics, _: None
        ) -> tuple[RigidBodyKinematics, tuple[Array, Array]]:
            res = plan.step(state, resistance, dt)
            next_state = res.kinematics
            energy = rotational_energy(next_state)
            q_norm = jnp.linalg.norm(next_state.orientation[0])
            return next_state, (energy, q_norm)

        _, (energies, norms) = jax.jit(lambda s: jax.lax.scan(body_fn, s, length=steps))(
            kin0
        )
        return energies, norms

    e0 = float(rotational_energy(kin0))
    energies_mid, norms_mid = rollout(True)
    energies_exp, _ = rollout(False)

    rel_drift_mid = np.abs(np.asarray(energies_mid) - e0) / e0
    rel_drift_exp = (np.asarray(energies_exp) - e0) / e0

    # Midpoint gyroscopic remains tightly bounded over 200 tumbling steps.
    assert float(np.max(rel_drift_mid)) < 5.0e-3
    np.testing.assert_allclose(np.asarray(norms_mid), 1.0, rtol=0.0, atol=1.0e-13)

    # Planted control (explicit gyroscopic) grows monotonically at O(dt) per horizon.
    diffs_exp = np.diff(np.asarray(energies_exp))
    assert bool(np.all(diffs_exp >= -1.0e-14))
    assert float(rel_drift_exp[-1]) > 0.1
    assert float(np.max(rel_drift_mid)) < 0.05 * float(rel_drift_exp[-1])


@pytest.mark.strict_jax
def test_overdamped_massless_convergence_and_chiral_screw_propulsion() -> None:
    """Inertial-implicit converges to overdamped as M -> 0; chiral helix translates."""
    grand_r = _two_body_coupled_resistance()
    kin0_pos = jnp.asarray([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=jnp.float64)
    kin0_quat = jnp.asarray(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64
    )
    load = RigidBodyLoad(
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0, 2.5], [0.0, 0.0, 0.0]], dtype=jnp.float64),
    )
    dt = 0.5

    # Exact overdamped solve for coupled 12x12 chiral system under PURE axial torque.
    bodies_ref = _make_bodies(
        np.array([1.0, 1.0], dtype=np.float64),
        np.broadcast_to(np.eye(3, dtype=np.float64), (2, 3, 3)).copy(),
    )
    kin0 = bodies_ref.kinematics(
        kin0_pos,
        jnp.zeros((2, 3), dtype=jnp.float64),
        kin0_quat,
        jnp.zeros((2, 3), dtype=jnp.float64),
    )
    overdamped_plan = RigidImplicitResistanceStepPlan(bodies_ref, regime="overdamped")
    overdamped_res = overdamped_plan.step(kin0, grand_r, dt, external_load=load)

    assert bool(overdamped_res.successful)
    assert overdamped_res.effective_operator.shape == (12, 12)
    assert float(overdamped_res.linear_residual_norm) < 1.0e-13

    rhs_flat = jnp.concatenate((load.force, load.torque), axis=-1).reshape((12,))
    expected_twist = jnp.linalg.solve(grand_r, rhs_flat).reshape((2, 6))
    got_twist = jnp.concatenate(
        (overdamped_res.kinematics.velocity, overdamped_res.kinematics.angular_velocity),
        axis=-1,
    )
    np.testing.assert_allclose(
        np.asarray(got_twist), np.asarray(expected_twist), rtol=1.0e-13, atol=1.0e-14
    )

    # Pure axial torque on chiral body 0 induces nonzero axial translation (R_TR != 0)
    # AND nonzero motion on hydrodynamically coupled body 1.
    assert abs(float(overdamped_res.kinematics.velocity[0, 2])) > 0.05
    assert abs(float(overdamped_res.kinematics.position[0, 2])) > 0.02
    assert float(jnp.linalg.norm(overdamped_res.kinematics.velocity[1])) > 1.0e-3

    # Exact Stokes force/torque balance: W_hydro + W_ext = 0.
    np.testing.assert_allclose(
        np.asarray(overdamped_res.hydrodynamic_wrench.force + load.force),
        0.0,
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        np.asarray(overdamped_res.hydrodynamic_wrench.torque + load.torque),
        0.0,
        atol=1.0e-13,
    )

    # M -> 0 convergence: inertial-implicit with tiny mass/inertia matches overdamped.
    tiny_bodies = _make_bodies(
        np.array([1.0e-9, 1.0e-9], dtype=np.float64),
        np.broadcast_to(1.0e-9 * np.eye(3, dtype=np.float64), (2, 3, 3)).copy(),
    )
    tiny_kin0 = tiny_bodies.kinematics(
        kin0_pos,
        jnp.asarray([[0.3, -0.2, 0.1], [-0.1, 0.4, 0.2]], dtype=jnp.float64),
        kin0_quat,
        jnp.asarray([[0.2, 0.1, -0.3], [0.0, -0.2, 0.1]], dtype=jnp.float64),
    )
    inertial_plan = RigidImplicitResistanceStepPlan(
        tiny_bodies, regime="inertial-implicit"
    )
    inertial_res = inertial_plan.step(tiny_kin0, grand_r, dt, external_load=load)
    assert bool(inertial_res.successful)
    np.testing.assert_allclose(
        np.asarray(inertial_res.kinematics.velocity),
        np.asarray(overdamped_res.kinematics.velocity),
        rtol=1.0e-7,
        atol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(inertial_res.kinematics.angular_velocity),
        np.asarray(overdamped_res.kinematics.angular_velocity),
        rtol=1.0e-7,
        atol=1.0e-8,
    )
    np.testing.assert_allclose(
        np.asarray(inertial_res.kinematics.position),
        np.asarray(overdamped_res.kinematics.position),
        rtol=1.0e-7,
        atol=1.0e-8,
    )


@pytest.mark.strict_jax
def test_block_diagonal_and_fixed_body_masking() -> None:
    """Block-diagonal (N, 6, 6) matches coupled (6N, 6N), and fixed bodies stay frozen."""
    r0 = _chiral_spd_resistance()
    r1 = jnp.diag(jnp.asarray([4.0, 5.0, 6.0, 2.0, 3.0, 4.0], dtype=jnp.float64))
    r_blocks = jnp.stack((r0, r1), axis=0)
    zero6 = jnp.zeros((6, 6), dtype=jnp.float64)
    r_coupled = jnp.block([[r0, zero6], [zero6, r1]])

    bodies = _make_bodies(
        np.array([1.2, 0.8], dtype=np.float64),
        np.stack(
            (np.diag([0.5, 0.8, 1.1]), np.diag([0.4, 0.4, 0.6])),
            axis=0,
        ),
        fixed_mask=np.array([False, True], dtype=np.bool_),
    )
    kin0 = bodies.kinematics(
        jnp.asarray([[0.1, 0.2, 0.3], [1.0, -2.0, 3.0]], dtype=jnp.float64),
        jnp.asarray([[0.5, -0.3, 0.2], [9.0, 9.0, 9.0]], dtype=jnp.float64),
        jnp.asarray(
            [[1.0, 0.0, 0.0, 0.0], [np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0]],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0.2, 0.4, -0.1], [5.0, 5.0, 5.0]], dtype=jnp.float64),
    )
    load = bodies.load(
        jnp.asarray([[1.5, -0.7, 2.0], [10.0, 10.0, 10.0]], dtype=jnp.float64),
        jnp.asarray([[0.3, -0.2, 0.8], [10.0, 10.0, 10.0]], dtype=jnp.float64),
    )
    bg = jnp.asarray([0.1, -0.2, 0.3, 0.05, -0.05, 0.1], dtype=jnp.float64)
    dt = 0.25

    for regime in ("inertial-implicit", "overdamped"):
        regime_typed: RigidHydrodynamicRegime = regime
        plan = RigidImplicitResistanceStepPlan(bodies, regime=regime_typed)
        res_block = plan.step(
            kin0, r_blocks, dt, external_load=load, background_wrench=bg
        )
        res_coupled = plan.step(
            kin0, r_coupled, dt, external_load=load, background_wrench=bg
        )
        assert bool(res_block.successful) and bool(res_coupled.successful)
        assert res_block.effective_operator.shape == (2, 6, 6)
        assert res_coupled.effective_operator.shape == (12, 12)
        for leaf_b, leaf_c in zip(
            jax.tree.leaves(res_block.kinematics),
            jax.tree.leaves(res_coupled.kinematics),
            strict=True,
        ):
            np.testing.assert_allclose(
                np.asarray(leaf_b), np.asarray(leaf_c), rtol=1.0e-13, atol=1.0e-14
            )
        # Fixed body 1 retains zero velocity and exact initial pose.
        np.testing.assert_array_equal(
            np.asarray(res_block.kinematics.position[1]),
            np.asarray(kin0.position[1]),
        )
        np.testing.assert_array_equal(
            np.asarray(res_block.kinematics.orientation[1]),
            np.asarray(kin0.orientation[1]),
        )
        np.testing.assert_array_equal(
            np.asarray(res_block.kinematics.velocity[1]),
            np.zeros((3,), dtype=np.float64),
        )
        np.testing.assert_array_equal(
            np.asarray(res_block.kinematics.angular_velocity[1]),
            np.zeros((3,), dtype=np.float64),
        )

        # Compliance operator on block-diagonal (N, 6, 6) matches coupled (6N, 6N)
        # and projects fixed body DOFs to exact zero.
        op_block = plan.effective_compliance_operator(kin0, r_blocks, dt)
        op_coupled = plan.effective_compliance_operator(kin0, r_coupled, dt)
        probe = jnp.linspace(-0.7, 1.3, 12, dtype=jnp.float64)
        mv_block = op_block.mv(probe)
        mv_coupled = op_coupled.mv(probe)
        tmv_block = op_block.transpose_mv(probe)
        tmv_coupled = op_coupled.transpose_mv(probe)
        np.testing.assert_allclose(
            np.asarray(mv_block), np.asarray(mv_coupled), rtol=1.0e-13, atol=1.0e-14
        )
        np.testing.assert_allclose(
            np.asarray(tmv_block), np.asarray(tmv_coupled), rtol=1.0e-13, atol=1.0e-14
        )
        np.testing.assert_array_equal(
            np.asarray(mv_block[6:]), np.zeros((6,), dtype=np.float64)
        )
        np.testing.assert_array_equal(
            np.asarray(tmv_block[6:]), np.zeros((6,), dtype=np.float64)
        )


@pytest.mark.strict_jax
def test_brownian_fluctuation_dissipation_and_rfd_thermal_drift() -> None:
    """6-DOF Brownian covariance matches 2 k_B T dt R^{-1}; RFD matches div(R^{-1})."""
    bodies = _make_bodies(
        np.array([1.0], dtype=np.float64),
        np.eye(3, dtype=np.float64)[None, :, :],
    )
    kin0 = bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 2.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    resistance = _chiral_spd_resistance()
    kbt = 0.25
    dt = 0.04
    plan = RigidImplicitResistanceStepPlan(
        bodies,
        regime="overdamped",
        thermal_energy_j=kbt,
    )

    sample_count = 16384
    keys = jax.random.split(jax.random.key(2026), sample_count)

    @jax.jit
    def sample_displacements(batch_keys: Array) -> Array:
        def one_sample(k: Array) -> Array:
            res = plan.step(kin0, resistance, dt, key=k)
            assert res.thermal_twist is not None
            return jnp.asarray(dt, dtype=jnp.float64) * res.thermal_twist[0]

        return jax.vmap(one_sample)(batch_keys)

    displacements = np.asarray(sample_displacements(keys))
    empirical_mean = np.mean(displacements, axis=0)
    empirical_cov = (displacements.T @ displacements) / sample_count
    expected_cov = 2.0 * kbt * dt * np.linalg.inv(np.asarray(resistance))

    # Mean vanishes and full 6x6 covariance (including T-R coupling) matches FDT.
    assert float(np.max(np.abs(empirical_mean))) < 6.0e-3
    np.testing.assert_allclose(empirical_cov, expected_cov, rtol=0.06, atol=2.0e-4)

    # Mobility M_zz(z) = (1 + alpha * z) / r0 -> div M = (0, 0, alpha/r0, 0, 0, 0).
    r0_val = 2.0
    alpha_val = 0.5
    rfd_kbt = 1.0
    rfd_dt = 4.0

    def wall_resistance(state: RigidBodyKinematics) -> Array:
        z = state.position[0, 2]
        r_zz = jnp.asarray(r0_val, dtype=jnp.float64) / (
            jnp.asarray(1.0, dtype=jnp.float64)
            + jnp.asarray(alpha_val, dtype=jnp.float64) * z
        )
        diag = jnp.stack(
            (
                jnp.asarray(r0_val, dtype=jnp.float64),
                jnp.asarray(r0_val, dtype=jnp.float64),
                r_zz,
                jnp.asarray(4.0, dtype=jnp.float64),
                jnp.asarray(4.0, dtype=jnp.float64),
                jnp.asarray(4.0, dtype=jnp.float64),
            )
        )
        return jnp.diag(diag)

    rfd_plan = RigidImplicitResistanceStepPlan(
        bodies,
        regime="overdamped",
        thermal_energy_j=rfd_kbt,
        rfd_step=1.0e-5,
    )
    r_at_kin0 = wall_resistance(kin0)
    rfd_keys = jax.random.split(jax.random.key(99), 8192)

    @jax.jit
    def sample_rfd_twists(batch_keys: Array) -> Array:
        def one_sample(k: Array) -> Array:
            res = rfd_plan.step(
                kin0, r_at_kin0, rfd_dt, key=k, resistance_fn=wall_resistance
            )
            assert res.thermal_twist is not None
            return res.thermal_twist[0]

        return jax.vmap(one_sample)(batch_keys)

    rfd_twists = np.asarray(sample_rfd_twists(rfd_keys))
    # E[v_th + v_rfd] = k_B T div(R^{-1}) = (0, 0, 0.25, 0, 0, 0) (~45 sigma SNR).
    mean_drift = np.mean(rfd_twists, axis=0)
    expected_drift = np.array(
        [0.0, 0.0, rfd_kbt * alpha_val / r0_val, 0.0, 0.0, 0.0], dtype=np.float64
    )
    np.testing.assert_allclose(mean_drift, expected_drift, rtol=0.1, atol=0.025)

    # Inertial-implicit thermal_twist matches overdamped Brownian FDT as M -> 0.
    tiny_bodies = _make_bodies(
        np.array([1.0e-9], dtype=np.float64),
        (1.0e-9 * np.eye(3, dtype=np.float64))[None, :, :],
    )
    tiny_kin = tiny_bodies.kinematics(
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    inertial_th_plan = RigidImplicitResistanceStepPlan(
        tiny_bodies, regime="inertial-implicit", thermal_energy_j=kbt
    )
    overdamped_th_plan = RigidImplicitResistanceStepPlan(
        tiny_bodies, regime="overdamped", thermal_energy_j=kbt
    )
    k_match = jax.random.key(77)
    res_in_th = inertial_th_plan.step(tiny_kin, resistance, dt, key=k_match)
    res_ov_th = overdamped_th_plan.step(tiny_kin, resistance, dt, key=k_match)
    assert bool(res_in_th.successful) and bool(res_ov_th.successful)
    assert res_in_th.thermal_twist is not None and res_ov_th.thermal_twist is not None
    np.testing.assert_allclose(
        np.asarray(res_in_th.thermal_twist),
        np.asarray(res_ov_th.thermal_twist),
        rtol=1.0e-6,
        atol=1.0e-7,
    )


@pytest.mark.strict_jax
def test_effective_compliance_operator_accuracy_delassus_and_differentiability() -> None:
    """Compliance operator matches A_eff^{-1}, couples with Delassus, and supports AD."""
    bodies = _make_bodies(
        np.array([1.5, 2.2], dtype=np.float64),
        np.stack(
            (np.diag([0.8, 1.3, 2.1]), np.diag([1.1, 0.7, 1.6])),
            axis=0,
        ),
    )
    kin0 = bodies.kinematics(
        jnp.asarray([[0.2, -0.3, 0.4], [1.4, 0.5, -0.2]], dtype=jnp.float64),
        jnp.asarray([[0.3, 0.1, -0.2], [-0.4, 0.2, 0.5]], dtype=jnp.float64),
        jnp.asarray(
            [[0.9, 0.2, -0.3, 0.2449489742783178], [0.8, -0.4, 0.2, 0.4]],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0.8, -0.6, 1.1], [-0.5, 0.9, -0.7]], dtype=jnp.float64),
    )
    grand_r = _two_body_coupled_resistance()
    dt = 0.15
    wrench_vec = jnp.linspace(-1.2, 1.8, 12, dtype=jnp.float64)
    dual_probe = jnp.linspace(0.7, -0.9, 12, dtype=jnp.float64)

    for regime in ("inertial-implicit", "overdamped"):
        regime_typed: RigidHydrodynamicRegime = regime
        plan = RigidImplicitResistanceStepPlan(bodies, regime=regime_typed)
        compliance = plan.effective_compliance_operator(kin0, grand_r, dt)
        assert isinstance(compliance, RigidImplicitComplianceOperator)
        assert bool(compliance.successful)
        assert compliance.batch_shape == ()
        assert compliance.target == ArraySpace((12,), dtype=jnp.float64)
        assert compliance.source == DualSpace(compliance.target)

        step_res = plan.step(kin0, grand_r, dt)
        a_eff = step_res.effective_operator
        assert a_eff.shape == (12, 12)

        # Forward action matches explicit inverse solve to < 1e-13.
        mv_got = compliance.mv(wrench_vec)
        mv_ref = jnp.linalg.solve(a_eff, wrench_vec)
        np.testing.assert_allclose(
            np.asarray(mv_got), np.asarray(mv_ref), rtol=1.0e-13, atol=1.0e-13
        )

        # Transpose action matches explicit solve (A_eff is non-symmetric in inertial).
        tmv_got = compliance.transpose_mv(dual_probe)
        tmv_ref = jnp.linalg.solve(a_eff.T, dual_probe)
        np.testing.assert_allclose(
            np.asarray(tmv_got), np.asarray(tmv_ref), rtol=1.0e-13, atol=1.0e-13
        )
        np.testing.assert_allclose(
            float(dual_probe @ mv_got),
            float(tmv_got @ wrench_vec),
            rtol=1.0e-13,
            atol=1.0e-13,
        )

        # Direct coupling with phydrax.applications.contact.build_delassus_operator.
        contact_jac = jnp.asarray(
            np.sin(np.arange(36, dtype=np.float64).reshape((3, 12)) + 0.3),
            dtype=jnp.float64,
        )
        vel_op = DenseLinearOperator(
            contact_jac,
            source=compliance.target,
            target=ArraySpace((3,), dtype=jnp.float64),
        )
        delassus = build_delassus_operator(vel_op, compliance)
        impulse = jnp.asarray([0.4, -0.2, 0.9], dtype=jnp.float64)
        delassus_got = jnp.asarray(delassus.mv(impulse))
        delassus_ref = contact_jac @ jnp.linalg.solve(a_eff, contact_jac.T @ impulse)
        np.testing.assert_allclose(
            np.asarray(delassus_got),
            np.asarray(delassus_ref),
            rtol=1.0e-13,
            atol=1.0e-13,
        )

    # Differentiability via jax.grad and jax.jvp wrt resistance, load, and kinematics.
    inertial_plan = RigidImplicitResistanceStepPlan(bodies, regime="inertial-implicit")
    load0 = bodies.load(
        jnp.asarray([[1.0, -0.5, 0.8], [-0.3, 0.7, -0.4]], dtype=jnp.float64),
        jnp.asarray([[0.2, 0.4, -0.3], [0.5, -0.2, 0.6]], dtype=jnp.float64),
    )

    def compliance_objective(
        r_mat: Array,
        state: RigidBodyKinematics,
        wrench: Array,
    ) -> Array:
        op = inertial_plan.effective_compliance_operator(state, r_mat, dt)
        return jnp.sum(dual_probe * op.mv(wrench))

    grad_r, grad_kin, grad_w = jax.grad(compliance_objective, argnums=(0, 1, 2))(
        grand_r, kin0, wrench_vec
    )
    assert bool(jnp.all(jnp.isfinite(grad_r)))
    assert bool(jnp.all(jnp.isfinite(grad_w)))
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree.leaves(grad_kin))

    # Verify JVP and VJP against central finite differences.
    eps = 1.0e-6
    dr = jnp.asarray(
        np.cos(np.arange(144, dtype=np.float64).reshape((12, 12))), dtype=jnp.float64
    )
    dr = jnp.asarray(0.5, dtype=jnp.float64) * (dr + dr.T)
    dw = jnp.linspace(0.3, -0.5, 12, dtype=jnp.float64)
    dkin = RigidBodyKinematics(
        jnp.zeros_like(kin0.position),
        jnp.zeros_like(kin0.velocity),
        jnp.asarray(
            [[0.05, -0.02, 0.03, 0.01], [-0.04, 0.03, 0.02, -0.01]], dtype=jnp.float64
        ),
        jnp.asarray([[0.1, -0.2, 0.15], [-0.05, 0.12, -0.08]], dtype=jnp.float64),
    )
    _, jvp_val = jax.jvp(
        compliance_objective,
        (grand_r, kin0, wrench_vec),
        (dr, dkin, dw),
    )
    fd_plus = compliance_objective(
        grand_r + eps * dr,
        jax.tree.map(lambda x, dx: x + eps * dx, kin0, dkin),
        wrench_vec + eps * dw,
    )
    fd_minus = compliance_objective(
        grand_r - eps * dr,
        jax.tree.map(lambda x, dx: x - eps * dx, kin0, dkin),
        wrench_vec - eps * dw,
    )
    fd_val = (fd_plus - fd_minus) / (2.0 * eps)
    np.testing.assert_allclose(float(jvp_val), float(fd_val), rtol=1.0e-6, atol=1.0e-7)

    # Also check jax.grad on full step() wrt resistance, external_load, and kinematics.
    def step_objective(
        r_mat: Array, ext: RigidBodyLoad, state: RigidBodyKinematics
    ) -> Array:
        res = inertial_plan.step(state, r_mat, dt, external_load=ext)
        rot = quaternion_rotation_matrix(res.kinematics.orientation)
        return (
            jnp.sum(res.kinematics.position * res.kinematics.position)
            + jnp.sum(res.kinematics.velocity * res.kinematics.velocity)
            + jnp.sum(res.kinematics.angular_velocity * res.kinematics.angular_velocity)
            + jnp.sum(rot[:, 0, 2])
        )

    g_r, g_load, g_kin = jax.grad(step_objective, argnums=(0, 1, 2))(grand_r, load0, kin0)
    dload = RigidBodyLoad(
        jnp.asarray([[0.1, -0.2, 0.3], [-0.1, 0.05, 0.2]], dtype=jnp.float64),
        jnp.asarray([[-0.05, 0.15, -0.1], [0.2, -0.1, 0.05]], dtype=jnp.float64),
    )
    vjp_dir = (
        jnp.sum(g_r * dr)
        + jnp.sum(g_load.force * dload.force)
        + jnp.sum(g_load.torque * dload.torque)
        + sum(
            jnp.sum(g * d)
            for g, d in zip(jax.tree.leaves(g_kin), jax.tree.leaves(dkin), strict=True)
        )
    )
    step_fd = (
        step_objective(
            grand_r + eps * dr,
            RigidBodyLoad(
                load0.force + eps * dload.force, load0.torque + eps * dload.torque
            ),
            jax.tree.map(lambda x, dx: x + eps * dx, kin0, dkin),
        )
        - step_objective(
            grand_r - eps * dr,
            RigidBodyLoad(
                load0.force - eps * dload.force, load0.torque - eps * dload.torque
            ),
            jax.tree.map(lambda x, dx: x - eps * dx, kin0, dkin),
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(float(vjp_dir), float(step_fd), rtol=1.0e-6, atol=1.0e-7)


@pytest.mark.strict_jax
def test_refusals_non_spd_missing_key_and_atomic_rollback() -> None:
    """Invalid step sizes, non-SPD resistance, missing key, and NaN loads fail closed."""
    bodies = _make_bodies(
        np.array([1.0], dtype=np.float64),
        np.eye(3, dtype=np.float64)[None, :, :],
    )
    kin0 = bodies.kinematics(
        jnp.asarray([[0.25, -0.5, 0.75]], dtype=jnp.float64),
        jnp.asarray([[0.1, -0.2, 0.3]], dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.05, 0.1, -0.15]], dtype=jnp.float64),
    )
    spd_r = _chiral_spd_resistance()
    overdamped = RigidImplicitResistanceStepPlan(bodies, regime="overdamped")
    inertial = RigidImplicitResistanceStepPlan(bodies, regime="inertial-implicit")

    # 1. Negative / zero step size refused on concrete host calls.
    with pytest.raises(ValueError, match="positive"):
        inertial.step(kin0, spd_r, -0.1)
    with pytest.raises(ValueError, match="positive"):
        overdamped.step(kin0, spd_r, 0.0)
    with pytest.raises(ValueError, match="positive"):
        inertial.effective_compliance_operator(kin0, spd_r, -1.0)

    # Traced non-positive step size under jit rolls back with NONPOSITIVE_STEP_SIZE.
    jit_neg = jax.jit(lambda dt_in: inertial.step(kin0, spd_r, dt_in))(
        jnp.asarray(-0.2, dtype=jnp.float64)
    )
    assert not bool(jit_neg.successful)
    assert not bool(jit_neg.admissibility.globally_eligible)
    assert bool(
        int(jit_neg.admissibility.reason_bits)
        & int(RigidImplicitReason.NONPOSITIVE_STEP_SIZE)
    )
    for got, orig in zip(
        jax.tree.leaves(jit_neg.kinematics), jax.tree.leaves(kin0), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(orig))

    # 2. Non-SPD resistance in overdamped mode reports SPD failure + rollback.
    indefinite_r = jnp.diag(
        jnp.asarray([2.0, -1.0, 2.0, 2.0, 2.0, 2.0], dtype=jnp.float64)
    )
    res_indef = overdamped.step(kin0, indefinite_r, 0.1)
    assert not bool(res_indef.successful)
    assert not bool(res_indef.admissibility.globally_eligible)
    assert bool(
        int(res_indef.admissibility.reason_bits)
        & int(RigidImplicitReason.RESISTANCE_NOT_SPD)
    )
    for got, orig in zip(
        jax.tree.leaves(res_indef.kinematics), jax.tree.leaves(kin0), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(orig))

    asymmetric_r = spd_r.at[0, 1].add(jnp.asarray(1.5, dtype=jnp.float64))
    res_asym = overdamped.step(kin0, asymmetric_r, 0.1)
    assert not bool(res_asym.successful)
    assert not bool(res_asym.admissibility.globally_eligible)
    assert bool(
        int(res_asym.admissibility.reason_bits)
        & int(RigidImplicitReason.RESISTANCE_NOT_SPD)
    )
    for got, orig in zip(
        jax.tree.leaves(res_asym.kinematics), jax.tree.leaves(kin0), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(orig))

    # 3. Missing PRNGKey when thermal_energy_j > 0 and legacy uint32[2] key refused.
    thermal_plan = RigidImplicitResistanceStepPlan(
        bodies, regime="overdamped", thermal_energy_j=1.0e-20
    )
    with pytest.raises(ValueError, match="PRNGKey"):
        thermal_plan.step(kin0, spd_r, 0.1)
    legacy_key = jax.random.PRNGKey(0)
    with pytest.raises(TypeError):
        thermal_plan.step(kin0, spd_r, 0.1, key=legacy_key)

    # 4. Atomic rollback on NaN external load.
    nan_load = bodies.load(
        jnp.asarray([[jnp.nan, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    res_nan = inertial.step(kin0, spd_r, 0.1, external_load=nan_load)
    assert not bool(res_nan.successful)
    assert not bool(res_nan.finite)
    assert not bool(res_nan.admissibility.globally_eligible)
    assert bool(
        int(res_nan.admissibility.reason_bits) & int(AdmissibilityReason.NONFINITE)
    )
    for got, orig in zip(
        jax.tree.leaves(res_nan.kinematics), jax.tree.leaves(kin0), strict=True
    ):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(orig))
    np.testing.assert_array_equal(
        np.asarray(res_nan.delta_twist), np.zeros((1, 6), dtype=np.float64)
    )

    # 5. Constructor validation: invalid regime, negative thermal energy, 2D bodies.
    with pytest.raises(ValueError):
        RigidImplicitResistanceStepPlan(
            bodies,
            regime="invalid-regime",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="nonnegative"):
        RigidImplicitResistanceStepPlan(bodies, thermal_energy_j=-1.0)
    with pytest.raises(ValueError, match="positive"):
        RigidImplicitResistanceStepPlan(bodies, rfd_step=0.0)

    particles_2d = ParticleSetPlan(
        np.arange(1, dtype=np.int64),
        np.array([1.0], dtype=np.float64),
        ambient_dimension=2,
    ).prepare()
    bodies_2d = RigidBodySetPlan(
        np.zeros((1,), dtype=np.int32),
        np.array([1.0], dtype=np.float64),
    ).prepare(particles_2d)
    with pytest.raises(ValueError, match="3-D"):
        RigidImplicitResistanceStepPlan(bodies_2d)


@pytest.mark.strict_jax
def test_mrs_resistance_integration_zero_load_ad_and_inertial_rfd_refusal() -> None:
    import phydrax.geometry as geom
    from phydrax.solver import MRSHydrodynamicResistancePlan

    # C6: Default MRS separated-quadrature resistance (with tiny discretization
    # asymmetry ~1e-5 <= symmetry_tolerance=1e-2) works seamlessly in overdamped
    # and Brownian steps, and routes through DenseLU without dropping upper triangle.
    radius = 10.0e-6
    mu = 1.0e-3
    sphere = geom.Capsule(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, radius, feature_id="mrs_ri_sphere"
    ).compile()
    disc = geom.SurfaceQuadraturePlan(
        0.55 * radius,
        mode="separated-quadrature",
        quadrature_refinement=2,
        chunk_size=32,
    ).prepare(sphere)
    mrs_plan = MRSHydrodynamicResistancePlan(sphere, disc, viscosity=mu)
    mrs_res = mrs_plan.evaluate(
        jnp.zeros((3,), dtype=jnp.float64), jnp.eye(3, dtype=jnp.float64)
    )
    assert bool(mrs_res.is_spd)

    mass = (4.0 / 3.0) * np.pi * (radius**3) * 2000.0
    inertia = 0.4 * mass * (radius**2)
    bodies = _make_bodies(
        np.array([mass], dtype=np.float64),
        (inertia * np.eye(3, dtype=np.float64))[None, :, :],
    )
    kin0 = bodies.kinematics(
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    load = bodies.load(
        jnp.asarray([[1.0e-12, -0.5e-12, 0.2e-12]], dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0, 1.0e-17]], dtype=jnp.float64),
    )
    od_plan = RigidImplicitResistanceStepPlan(
        bodies, regime="overdamped", thermal_energy_j=4.11e-21
    )
    step_res = od_plan.step(
        kin0,
        mrs_res.resistance_6x6,
        1.0e-3,
        external_load=load,
        key=jax.random.key(42),
    )
    assert bool(step_res.successful)
    assert bool(step_res.admissibility.globally_eligible)
    assert float(step_res.linear_residual_norm) < 1.0e-14

    # Verify slightly asymmetric SPD matrix solves exact A v = W (not truncated L L^T!)
    r_asym = _chiral_spd_resistance().at[0, 1].add(jnp.asarray(1.0e-3, dtype=jnp.float64))
    det_plan = RigidImplicitResistanceStepPlan(bodies, regime="overdamped")
    rhs_load = bodies.load(
        jnp.asarray([[1.0, 2.0, -0.5]], dtype=jnp.float64),
        jnp.asarray([[0.1, -0.2, 0.3]], dtype=jnp.float64),
    )
    res_lu = det_plan.step(kin0, r_asym, 0.1, external_load=rhs_load)
    assert bool(res_lu.successful)
    v_got = jnp.concatenate(
        (res_lu.kinematics.velocity[0], res_lu.kinematics.angular_velocity[0])
    )
    w_expected = jnp.concatenate((rhs_load.force[0], rhs_load.torque[0]))
    np.testing.assert_allclose(
        np.asarray(r_asym @ v_got), np.asarray(w_expected), rtol=1.0e-12, atol=1.0e-12
    )

    # H1: Zero-load AD through linear_residual_norm and kinematics stays finite
    r_spd = _chiral_spd_resistance()
    for regime_name in ("inertial-implicit", "overdamped"):
        reg_typed: RigidHydrodynamicRegime = regime_name
        p_ad = RigidImplicitResistanceStepPlan(bodies, regime=reg_typed)

        def _zero_load_loss(
            f_vec: Array, plan_ref: RigidImplicitResistanceStepPlan = p_ad
        ) -> Array:
            ld = bodies.load(f_vec[None, :], jnp.zeros((1, 3), dtype=jnp.float64))
            out = plan_ref.step(kin0, r_spd, 0.05, external_load=ld)
            return jnp.sum(out.kinematics.position**2) + out.linear_residual_norm

        g_zero = jax.grad(_zero_load_loss)(jnp.zeros((3,), dtype=jnp.float64))
        assert bool(jnp.all(jnp.isfinite(g_zero)))

    # M4: resistance_fn is refused explicitly in inertial-implicit mode
    inertial_plan = RigidImplicitResistanceStepPlan(bodies, regime="inertial-implicit")
    with pytest.raises(ValueError, match="overdamped"):
        inertial_plan.step(
            kin0,
            r_spd,
            0.05,
            resistance_fn=lambda _k: r_spd,
        )
