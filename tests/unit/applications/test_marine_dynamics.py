#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for nonlinear spectral ocean waves and 6-DOF seakeeping."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.applications.marine_dynamics import (
    JONSWAPWaveSpectrum,
    MarineFrequencySystem,
    MitsuyasuGodaSpreading,
    NonlinearOceanSurfacePlan,
    OceanWaveTileSpec,
    RigidBodySeakeepingPlan,
)


def _independent_sharma_dean_direct_second_order(
    kx: np.ndarray,
    ky: np.ndarray,
    amp: np.ndarray,
    active: np.ndarray,
    domain_length_m: float,
    water_depth_m: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent O(N^4) NumPy oracle for Sharma–Dean (1981) 2nd-order bound waves."""
    n = kx.shape[0]
    coords = np.arange(n, dtype=np.float64) * (domain_length_m / n)
    gx, gy = np.meshgrid(coords, coords, indexing="ij")
    idx = np.flatnonzero(active.reshape(-1))
    kx_a = kx.reshape(-1)[idx]
    ky_a = ky.reshape(-1)[idx]
    a_a = amp.reshape(-1)[idx]
    m_count = idx.size
    eta2_sum = np.zeros((n, n), dtype=np.float64)
    eta2_diff = np.zeros((n, n), dtype=np.float64)
    # Precompute exp(i k_m · x) for each active mode m.
    basis = np.exp(
        1j * (kx_a[:, None, None] * gx[None, :, :] + ky_a[:, None, None] * gy[None, :, :])
    )

    def _kernel(k1: tuple[float, float], k2: tuple[float, float], sign: float) -> float:
        km = math.hypot(k1[0], k1[1])
        kn = math.hypot(k2[0], k2[1])
        rm = km if water_depth_m is None else km * math.tanh(km * water_depth_m)
        rn = kn if water_depth_m is None else kn * math.tanh(kn * water_depth_m)
        srm, srn = math.sqrt(rm), math.sqrt(rn)
        dot = k1[0] * k2[0] + k1[1] * k2[1]
        kp = math.hypot(k1[0] + sign * k2[0], k1[1] + sign * k2[1])
        rp = kp if water_depth_m is None else kp * math.tanh(kp * water_depth_m)
        ss = srm + sign * srn
        num = ss * (srn * (km**2 - rm**2) + sign * srm * (kn**2 - rn**2)) + 2.0 * (
            ss**2
        ) * (dot - sign * rm * rn)
        den = (ss**2) - rp
        d_val = 0.0 if abs(den) <= 1.0e-12 else num / den
        return 0.5 * ((d_val - (dot - sign * rm * rn)) / (srm * srn) + (rm + rn))

    for m in range(m_count):
        k1 = (float(kx_a[m]), float(ky_a[m]))
        am = a_a[m]
        bm = basis[m]
        for j in range(m_count):
            k2 = (float(kx_a[j]), float(ky_a[j]))
            aj = a_a[j]
            bj = basis[j]
            kp = _kernel(k1, k2, +1.0)
            km = _kernel(k1, k2, -1.0)
            eta2_sum += 0.5 * kp * np.real(am * aj * bm * bj)
            eta2_diff += 0.5 * km * np.real(am * np.conj(aj) * bm * np.conj(bj))
    return eta2_sum, eta2_diff


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("hs", "tp", "gamma"),
    [
        pytest.param(2.0, 8.0, 1.0, id="pierson-moskowitz"),
        pytest.param(3.5, 10.0, 3.3, id="standard-jonswap"),
        pytest.param(5.0, 12.0, 6.0, id="sharp-jonswap"),
    ],
)
def test_jonswap_spectrum_integrates_to_target_variance(
    hs: float, tp: float, gamma: float
) -> None:
    spectrum = JONSWAPWaveSpectrum(hs, tp, gamma=gamma)
    omega_p = spectrum.peak_angular_frequency_rad_s
    # Independent composite trapezoid integration on fine non-uniform grid up to 30*omega_p.
    grid = np.concatenate(
        (
            np.linspace(0.1 * omega_p, 3.0 * omega_p, 8_000),
            np.linspace(3.0 * omega_p, 30.0 * omega_p, 8_000)[1:],
        )
    )
    vals = np.asarray(spectrum.spectral_density(jnp.asarray(grid, dtype=jnp.float64)))
    integral = float(np.trapezoid(vals, grid))
    target = (hs / 4.0) ** 2
    assert np.isclose(integral, target, rtol=1.0e-5, atol=0.0)
    # Nonpositive frequencies evaluate to zero with finite zero gradient.
    val_zero, grad_zero = jax.value_and_grad(spectrum.spectral_density)(
        jnp.asarray(0.0, dtype=jnp.float64)
    )
    assert float(val_zero) == 0.0
    assert float(grad_zero) == 0.0


@pytest.mark.strict_jax
def test_jonswap_low_frequency_tail_has_zero_density_and_gradient() -> None:
    spectrum = JONSWAPWaveSpectrum(1.0, 10.0)
    frequencies = jnp.asarray([-1.0e-100, 0.0, 1.0e-100], dtype=jnp.float64)
    values, derivative = jax.jit(jax.vmap(jax.value_and_grad(spectrum.spectral_density)))(
        frequencies
    )
    np.testing.assert_array_equal(values, np.zeros(3))
    np.testing.assert_array_equal(derivative, np.zeros(3))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("mean_dir", "omega_ratio"),
    [
        pytest.param(0.0, 1.0, id="peak-zero"),
        pytest.param(math.pi * 0.85, 0.7, id="low-freq-near-seam"),
        pytest.param(-1.2, 2.2, id="high-freq-oblique"),
    ],
)
def test_mitsuyasu_goda_spreading_integrates_to_unity(
    mean_dir: float, omega_ratio: float
) -> None:
    omega_p = 2.0 * math.pi / 10.0
    spreading = MitsuyasuGodaSpreading(
        mean_direction_rad=mean_dir,
        peak_spreading_exponent=15.0,
        peak_angular_frequency_rad_s=omega_p,
    )
    theta = jnp.linspace(-math.pi, math.pi, 4097, dtype=jnp.float64)[:-1]
    dtheta = (2.0 * math.pi) / 4096
    omega = jnp.asarray(omega_ratio * omega_p, dtype=jnp.float64)
    density = np.asarray(spreading.directional_density(theta, omega))
    assert np.all(density >= 0.0)
    assert np.isclose(float(np.sum(density) * dtheta), 1.0, rtol=1.0e-10, atol=1.0e-12)


@pytest.mark.strict_jax
def test_choppy_newton_inversion_residual_and_fold_over_detection() -> None:
    spectrum = JONSWAPWaveSpectrum(1.2, 9.0, gamma=3.3)
    spreading = MitsuyasuGodaSpreading(
        mean_direction_rad=0.25,
        peak_spreading_exponent=12.0,
        peak_angular_frequency_rad_s=spectrum.peak_angular_frequency_rad_s,
    )
    # Multi-tile incommensurate cascade (L0 = 120 m, L1 = 29.37 m).
    plan_gentle = NonlinearOceanSurfacePlan(
        spectrum,
        spreading,
        (
            OceanWaveTileSpec(
                120.0, 16, min_wavenumber_rad_m=0.0, max_wavenumber_rad_m=0.35
            ),
            OceanWaveTileSpec(29.37, 16, min_wavenumber_rad_m=0.35),
        ),
        choppiness=0.4,
        newton_iterations=6,
    )
    prepared_gentle = plan_gentle.prepare(jax.random.key(11))
    lin = prepared_gentle.evaluate_linear(1.5)
    choppy = prepared_gentle.evaluate_choppy_eulerian(1.5)
    assert lin.elevation_m.shape == (16, 16)
    assert choppy.elevation_m.shape == (16, 16)
    assert float(choppy.max_newton_residual_m) < 1.0e-10
    assert not bool(choppy.fold_over_detected)
    assert int(choppy.fold_over_count) == 0
    assert float(choppy.min_jacobian_determinant) > 0.0

    # Steep high-choppiness sea state induces Lagrangian fold-over (J <= 0).
    steep_spec = JONSWAPWaveSpectrum(8.0, 6.0, gamma=3.3)
    steep_plan = NonlinearOceanSurfacePlan(
        steep_spec,
        spreading,
        (OceanWaveTileSpec(40.0, 16),),
        choppiness=2.5,
        newton_iterations=6,
    )
    prepared_steep = steep_plan.prepare(jax.random.key(19))
    steep_choppy = prepared_steep.evaluate_choppy_eulerian(0.0)
    assert bool(steep_choppy.fold_over_detected)
    assert int(steep_choppy.fold_over_count) > 0
    assert float(steep_choppy.min_jacobian_determinant) <= 0.0
    assert bool(jnp.all(jnp.isfinite(steep_choppy.elevation_m)))


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "water_depth_m",
    [
        pytest.param(None, id="deep-water"),
        pytest.param(18.0, id="finite-depth-18m"),
    ],
)
def test_nystrom_second_order_bound_waves_match_direct_o_n4_oracle(
    water_depth_m: float | None,
) -> None:
    spectrum = JONSWAPWaveSpectrum(2.5, 9.0, gamma=3.3)
    spreading = MitsuyasuGodaSpreading(
        mean_direction_rad=0.3,
        peak_spreading_exponent=10.0,
        peak_angular_frequency_rad_s=spectrum.peak_angular_frequency_rad_s,
    )
    n = 8
    length = 80.0
    plan = NonlinearOceanSurfacePlan(
        spectrum,
        spreading,
        (OceanWaveTileSpec(length, n),),
        water_depth_m=water_depth_m,
    )
    prepared = plan.prepare(jax.random.key(42))
    tile = prepared.tiles[0]
    t = 2.3
    amp_t = np.asarray(
        tile.amplitude_spectrum
        * jax.lax.complex(jnp.cos(tile.omega * t), -jnp.sin(tile.omega * t))
    )
    exact_sum, exact_diff = _independent_sharma_dean_direct_second_order(
        np.asarray(tile.kx),
        np.asarray(tile.ky),
        amp_t,
        np.asarray(tile.active_mask),
        length,
        water_depth_m,
    )
    exact_bound = exact_sum + exact_diff

    # Full-rank factorization on N=8 (63 active modes) matches exact O(N^4) sum to ~1e-12.
    full_bound = prepared.prepare_second_order_bound_waves(
        rank=63, num_landmarks=63, tile_index=0
    )
    full_eval = prepared.evaluate_second_order(full_bound, t)
    assert full_bound.eigen_status == 0
    np.testing.assert_allclose(
        full_eval.sum_bound_elevation_m, exact_sum, rtol=1.0e-11, atol=1.0e-12
    )
    np.testing.assert_allclose(
        full_eval.diff_bound_elevation_m, exact_diff, rtol=1.0e-11, atol=1.0e-12
    )
    np.testing.assert_allclose(
        full_eval.bound_elevation_m, exact_bound, rtol=1.0e-11, atol=1.0e-12
    )

    # Low-rank Nyström approximation converges cleanly as rank increases.
    low_r4 = prepared.evaluate_second_order(
        prepared.prepare_second_order_bound_waves(rank=4, num_landmarks=24), t
    )
    low_r16 = prepared.evaluate_second_order(
        prepared.prepare_second_order_bound_waves(rank=16, num_landmarks=32), t
    )
    err_r4 = float(np.linalg.norm(np.asarray(low_r4.bound_elevation_m) - exact_bound))
    err_r16 = float(np.linalg.norm(np.asarray(low_r16.bound_elevation_m) - exact_bound))
    exact_norm = float(np.linalg.norm(exact_bound))
    assert err_r16 < err_r4
    assert err_r16 / exact_norm < 0.05


@pytest.mark.strict_jax
def test_rigid_body_seakeeping_expm_energy_and_differentiability() -> None:
    # Undamped 6-DOF oscillator preserves mechanical energy exactly.
    mass = np.diag([100.0, 120.0, 80.0, 25.0, 30.0, 40.0])
    zero_damp = np.zeros((6, 6), dtype=np.float64)
    stiff = np.diag([400.0, 480.0, 720.0, 100.0, 120.0, 160.0])
    undamped = RigidBodySeakeepingPlan(mass, zero_damp, stiff)
    q0 = jnp.asarray([0.5, -0.2, 0.3, 0.05, -0.04, 0.02], dtype=jnp.float64)
    v0 = jnp.asarray([0.1, 0.0, -0.15, 0.0, 0.02, -0.01], dtype=jnp.float64)
    e0 = float(undamped.mechanical_energy(q0, v0))
    traj = undamped.integrate(q0, v0, 0.05, 80)
    assert bool(traj.all_successful)
    np.testing.assert_allclose(traj.mechanical_energy_j, e0, rtol=1.0e-11, atol=1.0e-12)
    # Exact analytical heave mode: ω = sqrt(720 / 80) = 3.0 rad/s.
    t_arr = np.asarray(traj.times_s)
    exact_heave = 0.3 * np.cos(3.0 * t_arr) - (0.15 / 3.0) * np.sin(3.0 * t_arr)
    np.testing.assert_allclose(
        traj.positions[:, 2], exact_heave, rtol=1.0e-11, atol=1.0e-12
    )

    # Damped free decay decreases mechanical energy monotonically.
    damp = np.diag([40.0, 45.0, 60.0, 10.0, 11.0, 14.0])
    damped = RigidBodySeakeepingPlan(mass, damp, stiff)
    decay = damped.integrate(q0, v0, 0.05, 40)
    assert bool(decay.all_successful)
    assert bool(jnp.all(jnp.diff(decay.mechanical_energy_j) <= 1.0e-12))

    # Differentiability of single step wrt initial position under strict_jax.
    f_amp = jnp.asarray([100.0, 0.0, 200.0, 0.0, 20.0, 0.0], dtype=jnp.float64)

    def _loss(q_in: jax.Array) -> jax.Array:
        step_res = damped.step(q_in, v0, 0.05, forcing_n=f_amp)
        return jnp.sum(step_res.position**2)

    grad_val = jax.grad(_loss)(q0)
    eps = 1.0e-6
    fd = np.zeros(6, dtype=np.float64)
    for idx in range(6):
        e = jnp.zeros(6, dtype=jnp.float64).at[idx].set(eps)
        fd[idx] = (float(_loss(q0 + e)) - float(_loss(q0 - e))) / (2.0 * eps)
    np.testing.assert_allclose(grad_val, fd, rtol=1.0e-6, atol=1.0e-7)


@pytest.mark.strict_jax
def test_seakeeping_linearization_at_rest_and_constant_forcing() -> None:
    mass = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    zero = jnp.zeros((6,), dtype=jnp.float64)
    matrix_zero = np.zeros((6, 6))
    plan = RigidBodySeakeepingPlan(mass, matrix_zero, matrix_zero)
    dt = jnp.asarray(0.25, dtype=jnp.float64)
    force = jnp.arange(1.0, 7.0, dtype=jnp.float64)

    def advance(v: jax.Array, f: jax.Array) -> jax.Array:
        step = plan.step(zero, v, dt, forcing_n=f)
        return jnp.concatenate((step.position, step.velocity))

    derivative = jax.jit(jax.jacrev(advance, argnums=(0, 1)))(zero, zero)
    identity = np.eye(6)
    accel = np.diag(1.0 / np.diag(mass))
    np.testing.assert_allclose(derivative[0], np.concatenate((0.25 * identity, identity)))
    np.testing.assert_allclose(
        derivative[1], np.concatenate((0.03125 * accel, 0.25 * accel))
    )
    state = plan.step(zero, zero, dt, forcing_n=force)
    assert bool(state.successful)
    np.testing.assert_allclose(state.position, 0.03125)
    np.testing.assert_allclose(state.velocity, 0.25)


def test_rigid_body_seakeeping_composes_with_marine_frequency_system() -> None:
    # Composition with MarineFrequencySystem & steady-state harmonic RAO agreement.
    mass = np.diag([100.0, 120.0, 80.0, 25.0, 30.0, 40.0])
    stiff = np.diag([400.0, 480.0, 720.0, 100.0, 120.0, 160.0])
    omega_drive = 1.5
    added = np.diag([20.0, 20.0, 40.0, 5.0, 5.0, 10.0])[None, :, :]
    rad_damp = np.diag([30.0, 35.0, 50.0, 8.0, 9.0, 12.0])[None, :, :]
    struct_damp = np.diag([10.0, 10.0, 10.0, 2.0, 2.0, 2.0])
    pto_damp = np.zeros((6, 6), dtype=np.float64)
    freq_sys = MarineFrequencySystem.create(
        np.asarray([omega_drive], dtype=np.float64),
        mass,
        struct_damp,
        stiff,
        added,
        rad_damp,
        pto_damp,
    )
    seakeeping = RigidBodySeakeepingPlan.from_marine_frequency_system(
        freq_sys, frequency_index=0
    )
    f_amp = np.asarray([100.0, 0.0, 200.0, 0.0, 20.0, 0.0], dtype=np.float64)
    freq_res = freq_sys.solve(f_amp[None, :].astype(np.complex128))
    assert bool(freq_res.successful[0])
    rao_expected = np.asarray(freq_res.response_amplitude[0])

    # Verify exact steady-state harmonic trajectory invariance against MarineFrequencySystem RAO.
    dt = 0.01
    n_steps = 400
    q_ss0 = np.real(rao_expected)
    v_ss0 = np.real(1j * omega_drive * rao_expected)
    t_mid = (np.arange(n_steps, dtype=np.float64) + 0.5) * dt
    forces = np.cos(omega_drive * t_mid)[:, None] * f_amp[None, :]
    forced = seakeeping.integrate(
        q_ss0,
        v_ss0,
        dt,
        n_steps,
        forcing_history_n=forces,
    )
    assert bool(forced.all_successful)
    t_all = np.asarray(forced.times_s)
    q_all = np.asarray(forced.positions)
    expected_all = np.real(
        rao_expected[None, :] * np.exp(1j * omega_drive * t_all[:, None])
    )
    np.testing.assert_allclose(q_all, expected_all, rtol=1.0e-3, atol=1.0e-4)
