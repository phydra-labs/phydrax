#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX verification of calibrated eMNS models, actuation allocation, and RL circuits."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.circuit import CoupledInductancePlan
from phydrax.electromagnetics import (
    AffineCoilFieldProvider,
    allocate_emns_currents,
    emns_field_actuation_matrix,
    emns_wrench_actuation_matrix,
    EMNSCircuitDynamicsPlan,
    EMNSCurrentAllocationPlan,
    EMNSFieldProvider,
    MagnetostaticStatus,
    MovingMagnetState,
    pack_symmetric_traceless_gradient,
    PermanentMagnetResponsePlan,
    PointDipoleMagneticFieldProvider,
    VACUUM_PERMEABILITY_SI,
)


pytestmark = pytest.mark.strict_jax


def _octomag_mpem_provider(
    *,
    validated_envelope: tuple[tuple[float, float, float], tuple[float, float, float]]
    | None = (
        (-0.02, -0.02, -0.02),
        (0.02, 0.02, 0.02),
    ),
) -> EMNSFieldProvider:
    """Build a well-conditioned 8-coil OctoMag-style padded MPEM provider."""
    # Upper 4 coils at elevation +35 deg, lower 4 coils at -35 deg rotated by 45 deg.
    radius = 0.12
    positions = np.zeros((8, 2, 3), dtype=np.float64)
    directions = np.zeros((8, 2, 3), dtype=np.float64)
    b_coeffs = np.zeros((8, 2, 3), dtype=np.float64)
    for k in range(8):
        ring = 0 if k < 4 else 1
        az = (k % 4) * (0.5 * math.pi) + (0.25 * math.pi if ring == 1 else 0.0)
        el = math.radians(35.0 if ring == 0 else -35.0)
        u = np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
            dtype=np.float64,
        )
        # Active source 0: primary coil pole; source 1: secondary multipole on even coils, padded on odd.
        positions[k, 0] = radius * u
        directions[k, 0] = -u
        b_coeffs[k, 0, 0] = -1.5e-5  # dipole term
        b_coeffs[k, 0, 1] = 2.0e-7  # quadrupole term
        b_coeffs[k, 0, 2] = -3.0e-9  # octupole term
        if k % 2 == 0:
            positions[k, 1] = (radius + 0.03) * u
            directions[k, 1] = -u
            b_coeffs[k, 1, 0] = -4.0e-6
    return EMNSFieldProvider(
        "mpem-multipole",
        declared_roi_bounds=((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)),
        validated_envelope_bounds=validated_envelope,
        source_positions_m=positions,
        source_directions=directions,
        b_coeffs=b_coeffs,
        coil_count=8,
        padding_position_m=1.0e3,
        calibration_id="octomag-mpem-test",
    )


def _regular_harmonic_emns_provider() -> EMNSFieldProvider:
    """Build an 8-coil regular solid-harmonic eMNS with full 8-DOF field+gradient span."""
    max_deg = 3
    mode_count = (max_deg + 1) ** 2 - 1  # 3 (l=1) + 5 (l=2) + 7 (l=3) = 15
    coeffs = np.zeros((8, mode_count), dtype=np.float64)
    # Leading 8x8 block spans all l=1 (3) and l=2 (5) modes cleanly, plus small l=3 terms.
    for k in range(8):
        coeffs[k, k] = 0.015 if k < 3 else 0.008
        coeffs[k, 8 + (k % 7)] = 0.001 * (1.0 if k % 2 == 0 else -1.0)
    return EMNSFieldProvider(
        "regular-solid-harmonic",
        declared_roi_bounds=((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)),
        validated_envelope_bounds=((-0.025, -0.025, -0.025), (0.025, 0.025, 0.025)),
        harmonic_coeffs=coeffs,
        maximum_degree=max_deg,
        expansion_center_m=(0.0, 0.0, 0.0),
        reference_radius_m=0.05,
        calibration_id="octomag-rsh-test",
    )


def test_mpem_multipole_matches_point_dipole_and_satisfies_maxwell() -> None:
    # Single dipole source: grad(P_1(u) / r^2) = -(3 (d . r_hat) r_hat - d) / r^3.
    m_mag = 0.4
    b1 = -(VACUUM_PERMEABILITY_SI / (4.0 * math.pi)) * m_mag
    src_pos = np.array([0.08, -0.05, 0.06], dtype=np.float64)
    src_dir = np.array([0.3, -0.5, 0.8], dtype=np.float64)
    src_dir /= float(np.linalg.norm(src_dir))
    mpem = EMNSFieldProvider(
        "mpem-multipole",
        declared_roi_bounds=((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)),
        source_positions_m=src_pos[None, None, :],
        source_directions=src_dir[None, None, :],
        b_coeffs=np.array([[[b1]]], dtype=np.float64),
        coil_count=1,
        calibration_id="single-dipole-mpem",
    )
    dipole = PointDipoleMagneticFieldProvider(m_mag * src_dir, minimum_radius_m=0.005)
    pts = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.01, -0.02, 0.015], [-0.015, 0.01, -0.01]], dtype=jnp.float64
    )
    s_mpem = mpem.evaluate(
        pts, jnp.asarray([1.0], dtype=jnp.float64), include_hessian=True
    )
    s_dip = dipole.evaluate(pts, MovingMagnetState(src_pos), include_hessian=True)
    np.testing.assert_allclose(s_mpem.field_t, s_dip.field_t, rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(
        s_mpem.gradient_t_per_m, s_dip.gradient_t_per_m, rtol=1.0e-12, atol=1.0e-14
    )
    assert s_mpem.hessian_t_per_m2 is not None and s_dip.hessian_t_per_m2 is not None
    np.testing.assert_allclose(
        s_mpem.hessian_t_per_m2, s_dip.hessian_t_per_m2, rtol=1.0e-11, atol=1.0e-12
    )
    np.testing.assert_allclose(s_mpem.divergence_residual, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(s_mpem.curl_residual, 0.0, atol=1.0e-14)
    assert s_mpem.field_cancellation_ratio is not None
    np.testing.assert_allclose(s_mpem.field_cancellation_ratio, 1.0, atol=1.0e-14)


def test_emns_roi_vs_validated_envelope_and_regular_solid_harmonics() -> None:
    for provider in (_octomag_mpem_provider(), _regular_harmonic_emns_provider()):
        currents = jnp.asarray(
            [1.0, -0.5, 0.8, 0.3, -1.2, 0.6, -0.4, 0.9], dtype=jnp.float64
        )
        pts = jnp.asarray(
            [
                [0.005, -0.004, 0.006],  # inside both ROI and validated envelope
                [0.035, 0.0, 0.0],  # inside ROI, outside validated envelope
                [0.07, 0.0, 0.0],  # outside both ROI and validated envelope
            ],
            dtype=jnp.float64,
        )
        sample = provider.evaluate(pts, currents, include_hessian=True)
        assert sample.hessian_t_per_m2 is not None
        assert bool(jnp.all(jnp.isfinite(sample.hessian_t_per_m2)))
        np.testing.assert_allclose(sample.divergence_residual, 0.0, atol=1.0e-13)
        np.testing.assert_allclose(sample.curl_residual, 0.0, atol=1.0e-13)

        assert int(sample.status_bits[0]) == int(MagnetostaticStatus.OK)
        assert bool(sample.admissibility.eligible[0])

        bits_1 = int(sample.status_bits[1])
        assert bits_1 & int(MagnetostaticStatus.OUTSIDE_VALIDATED_ENVELOPE)
        assert not (bits_1 & int(MagnetostaticStatus.OUTSIDE_ROI))
        assert not bool(sample.admissibility.eligible[1])

        bits_2 = int(sample.status_bits[2])
        assert bits_2 & int(MagnetostaticStatus.OUTSIDE_ROI)
        assert bits_2 & int(MagnetostaticStatus.OUTSIDE_VALIDATED_ENVELOPE)
        assert not bool(sample.admissibility.eligible[2])

        # Zero currents must not cause 0/0 NaN in field_cancellation_ratio.
        s_zero = provider.evaluate(pts[:1], jnp.zeros((8,), dtype=jnp.float64))
        assert s_zero.field_cancellation_ratio is not None
        np.testing.assert_allclose(s_zero.field_cancellation_ratio, 1.0, atol=1.0e-15)
        assert bool(s_zero.admissibility.globally_eligible)


def test_emns_synthetic_ill_conditioned_field_cancellation_ratio() -> None:
    # Two opposing virtual dipoles at the same location with near-exact cancellation:
    # B_1 = +B, B_2 = -(1 - delta) B -> ratio = delta / (2 - delta) ~ 5e-14.
    # In float64, eps / ratio ~ 2.22e-16 / 5e-14 ~ 4.4e-3 > 1e-4 -> ILL_CONDITIONED_CANCELLATION!
    delta = 1.0e-13
    pos = np.array([[[0.0, 0.0, 0.1]], [[0.0, 0.0, 0.1]]], dtype=np.float64)
    dirs = np.array([[[0.0, 0.0, 1.0]], [[0.0, 0.0, 1.0]]], dtype=np.float64)
    coeffs = np.array([[[1.0e-4]], [[1.0e-4]]], dtype=np.float64)
    provider = EMNSFieldProvider(
        "mpem-multipole",
        declared_roi_bounds=((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)),
        source_positions_m=pos,
        source_directions=dirs,
        b_coeffs=coeffs,
        coil_count=2,
        relative_error_budget=1.0e-4,
        calibration_id="synthetic-cancel",
    )
    pt = jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64)
    s_bad = provider.evaluate(pt, jnp.asarray([1.0, -(1.0 - delta)], dtype=jnp.float64))
    assert s_bad.field_cancellation_ratio is not None
    expected_ratio = delta / (2.0 - delta)
    np.testing.assert_allclose(
        s_bad.field_cancellation_ratio[0], expected_ratio, rtol=1.0e-2, atol=1.0e-16
    )
    assert int(s_bad.status_bits[0]) & int(
        MagnetostaticStatus.ILL_CONDITIONED_CANCELLATION
    )
    assert not bool(s_bad.admissibility.eligible[0])

    # Well-conditioned parallel currents have ratio == 1 and OK status.
    s_good = provider.evaluate(pt, jnp.asarray([1.0, 1.0], dtype=jnp.float64))
    assert s_good.field_cancellation_ratio is not None
    np.testing.assert_allclose(s_good.field_cancellation_ratio[0], 1.0, atol=1.0e-15)
    assert int(s_good.status_bits[0]) == int(MagnetostaticStatus.OK)
    assert bool(s_good.admissibility.eligible[0])

    # Float32 triggers cancellation much earlier (eps_f32 ~ 1.19e-7, ratio ~ 5e-4 -> eps/ratio > 1e-4).
    provider_f32 = EMNSFieldProvider(
        "mpem-multipole",
        declared_roi_bounds=(
            jnp.asarray([-0.05, -0.05, -0.05], dtype=jnp.float32),
            jnp.asarray([0.05, 0.05, 0.05], dtype=jnp.float32),
        ),
        source_positions_m=jnp.asarray(pos, dtype=jnp.float32),
        source_directions=jnp.asarray(dirs, dtype=jnp.float32),
        b_coeffs=jnp.asarray(coeffs, dtype=jnp.float32),
        coil_count=2,
        relative_error_budget=1.0e-4,
        calibration_id="synthetic-cancel-f32",
    )
    s_f32 = provider_f32.evaluate(
        jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float32),
        jnp.asarray([1.0, -(1.0 - 5.0e-4)], dtype=jnp.float32),
    )
    assert int(s_f32.status_bits[0]) & int(
        MagnetostaticStatus.ILL_CONDITIONED_CANCELLATION
    )


def test_emns_field_and_wrench_actuation_matrices_exact_and_differentiable() -> None:
    provider = _octomag_mpem_provider()
    pos = jnp.asarray([0.008, -0.006, 0.005], dtype=jnp.float64)
    currents = jnp.asarray([1.2, -0.7, 0.4, 2.1, -1.5, 0.9, -0.3, 1.1], dtype=jnp.float64)
    dipole = jnp.asarray([0.002, -0.001, 0.004], dtype=jnp.float64)

    a_field = emns_field_actuation_matrix(provider, pos)
    a_wrench = emns_wrench_actuation_matrix(provider, pos, dipole)
    assert a_field.shape == (8, 8)
    assert a_wrench.shape == (6, 8)

    sample = provider.evaluate(pos[None, :], currents)
    bg5_direct = jnp.concatenate(
        (sample.field_t[0], pack_symmetric_traceless_gradient(sample.gradient_t_per_m[0]))
    )
    np.testing.assert_allclose(a_field @ currents, bg5_direct, rtol=1.0e-13, atol=1.0e-15)

    # Wrench matrix matches PermanentMagnetResponsePlan exactly.
    pm_eval = PermanentMagnetResponsePlan(dipole).evaluate(
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), sample
    )
    wrench_direct = jnp.concatenate((pm_eval.force_n[0], pm_eval.torque_nm[0]))
    np.testing.assert_allclose(
        a_wrench @ currents, wrench_direct, rtol=1.0e-13, atol=1.0e-15
    )

    # Physical 5-DOF theorem: dipole wrench matrix has rank <= 5 (6th singular value == 0).
    sv = jnp.linalg.svd(a_wrench, compute_uv=False)
    assert float(sv[4]) > 1.0e-10
    assert float(sv[5]) < 1.0e-14 * float(sv[0])

    # Differentiability w.r.t. position_m.
    jac_pos = jax.jacfwd(lambda p: emns_field_actuation_matrix(provider, p))(pos)
    assert jac_pos.shape == (8, 8, 3)
    assert bool(jnp.all(jnp.isfinite(jac_pos)))

    # Also works on AffineCoilFieldProvider.
    b0 = jnp.eye(3, dtype=jnp.float64) * 0.01
    g0 = jnp.zeros((3, 3, 3), dtype=jnp.float64)
    aff = AffineCoilFieldProvider(
        b0,
        g0,
        (0.0, 0.0, 0.0),
        position_bounds=((-0.1, -0.1, -0.1), (0.1, 0.1, 0.1)),
        calibration_id="aff-mat",
    )
    a_aff = emns_field_actuation_matrix(aff, pos)
    np.testing.assert_allclose(a_aff[:3, :], 0.01 * np.eye(3), atol=1.0e-15)


def test_allocate_emns_currents_svd_cholesky_wrench_and_constraints() -> None:
    provider = _regular_harmonic_emns_provider()
    pos = jnp.asarray([0.005, -0.003, 0.004], dtype=jnp.float64)
    target_bg5 = jnp.asarray(
        [0.01, -0.008, 0.012, 0.05, -0.02, 0.03, -0.04, 0.01], dtype=jnp.float64
    )

    # 1. Unconstrained DenseSVD and DenseCholesky agree closely.
    plan_svd = EMNSCurrentAllocationPlan(damping=1.0e-5, solver_method="dense-svd")
    plan_chol = EMNSCurrentAllocationPlan(damping=1.0e-5, solver_method="dense-cholesky")
    res_svd = allocate_emns_currents(plan_svd, provider, pos, target_bg5)
    res_chol = allocate_emns_currents(plan_chol, provider, pos, target_bg5)
    np.testing.assert_allclose(
        res_svd.currents_a, res_chol.currents_a, rtol=1.0e-8, atol=1.0e-10
    )
    assert float(res_svd.residual_norm) < 1.0e-6
    assert not bool(res_svd.saturated)
    assert float(res_svd.manipulability) > 0.0
    assert math.isfinite(float(res_svd.condition_number))
    assert bool(res_svd.admissibility.globally_eligible)

    # 2. 6D wrench allocation (5-DOF controllable subspace).
    dipole = jnp.asarray([0.0, 0.0, 0.005], dtype=jnp.float64)
    # Feasible torque perpendicular to dipole (tau_z == 0).
    target_wrench = jnp.asarray(
        [1.0e-4, -0.8e-4, 1.2e-4, 2.0e-5, -1.5e-5, 0.0], dtype=jnp.float64
    )
    res_wrench = allocate_emns_currents(
        plan_svd, provider, pos, target_wrench, dipole_world_a_m2=dipole
    )
    assert res_wrench.singular_values.shape == (6,)
    assert float(res_wrench.singular_values[5]) < 1.0e-13
    assert float(res_wrench.manipulability) > 0.0
    assert math.isfinite(float(res_wrench.condition_number))
    assert float(res_wrench.residual_norm) < 1.0e-5

    # 3. Box + slew + power-norm constrained allocation.
    prev_i = jnp.zeros((8,), dtype=jnp.float64)
    plan_constrained = EMNSCurrentAllocationPlan(
        damping=1.0e-5,
        current_bounds_a=(-0.8, 0.8),
        max_slew_rate_a_per_s=50.0,
        max_power_norm_a=1.2,
        projection_iterations=60,
    )
    res_con = allocate_emns_currents(
        plan_constrained,
        provider,
        pos,
        target_bg5 * 20.0,
        previous_currents_a=prev_i,
        dt_s=0.01,  # slew limit = 0.5 A < box limit 0.8 A; unconstrained ~1.63 A / norm 2.38 A
    )
    assert bool(res_con.saturated)
    assert bool(jnp.all(jnp.abs(res_con.currents_a) <= 0.5 + 1.0e-9))
    assert float(jnp.linalg.norm(res_con.currents_a)) <= 1.2 + 1.0e-9
    assert bool(res_con.admissibility.globally_eligible)

    # 4. End-to-end differentiability w.r.t. target_vector.
    jac_target = jax.jacfwd(
        lambda t: allocate_emns_currents(plan_svd, provider, pos, t).currents_a
    )(target_bg5)
    assert jac_target.shape == (8, 8)
    assert bool(jnp.all(jnp.isfinite(jac_target)))


def test_emns_circuit_dynamics_plan_composes_coupled_inductance() -> None:
    provider = _regular_harmonic_emns_provider()
    # Symmetric positive-definite mutual inductance L (8x8) and diagonal resistance R (8x8).
    idx = np.arange(8, dtype=np.float64)
    mutual = 0.002 * np.exp(-0.5 * np.abs(idx[:, None] - idx[None, :]))
    inductance = 0.015 * np.eye(8, dtype=np.float64) + mutual
    resistance = 1.5 * np.eye(8, dtype=np.float64)
    circuit = CoupledInductancePlan(
        inductance_h=inductance,
        resistance_ohm=resistance,
        winding_ids=tuple(f"coil_{k}" for k in range(8)),
    ).prepare()

    dynamics = EMNSCircuitDynamicsPlan(
        provider,
        circuit,
        voltage_bounds=(-24.0, 24.0),
        current_bounds=(-10.0, 10.0),
    )
    i0 = jnp.linspace(0.5, -0.5, 8, dtype=jnp.float64)
    v_cmd = jnp.asarray([12.0, -30.0, 5.0, 0.0, 8.0, -6.0, 4.0, 35.0], dtype=jnp.float64)
    dt = 2.0e-3
    pos = jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64)

    step = dynamics.step(i0, v_cmd, dt, positions_m=pos)
    assert bool(step.voltage_saturated)
    assert not bool(step.current_saturated)
    np.testing.assert_allclose(step.applied_voltage_v, jnp.clip(v_cmd, -24.0, 24.0))
    # Exact implicit-Euler equation (L + dt R) I_{k+1} = L I_k + dt V_applied.
    lhs = (inductance + dt * resistance) @ np.asarray(step.current_a)
    rhs = inductance @ np.asarray(i0) + dt * np.asarray(step.applied_voltage_v)
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-12, atol=1.0e-14)
    assert bool(step.circuit_step.successful)
    assert abs(float(step.circuit_step.ledger.closure_residual_j)) < 1.0e-12
    assert step.field_sample is not None
    expected_field = provider.evaluate(pos, step.current_a).field_t
    np.testing.assert_allclose(step.field_sample.field_t, expected_field, atol=1.0e-15)
    assert bool(step.admissibility.globally_eligible)

    # Current-bound violation clamps output and flags admissibility ineligible.
    step_over = dynamics.step(
        jnp.full((8,), 9.9, dtype=jnp.float64),
        jnp.full((8,), 24.0, dtype=jnp.float64),
        0.05,
    )
    assert bool(step_over.current_saturated)
    assert bool(jnp.all(step_over.current_a <= 10.0 + 1.0e-15))
    assert not bool(step_over.admissibility.globally_eligible)


def test_allocate_emns_currents_nonuniform_weights_power_ball_kkt_optimum() -> None:
    """C3 regression: whitened Dykstra+FISTA achieves exact KKT optimum under non-uniform weights."""
    # 2 coils with B_x = I_0 + I_1, target B_x = 10, R = diag(1, 100), ||R^(1/2) I||_2 <= 1.0.
    b0 = jnp.asarray([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64)
    g0 = jnp.zeros((2, 3, 3), dtype=jnp.float64)
    provider = AffineCoilFieldProvider(
        b0,
        g0,
        (0.0, 0.0, 0.0),
        position_bounds=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
        calibration_id="kkt-2coil",
    )
    weights = jnp.asarray([1.0, 100.0], dtype=jnp.float64)
    plan = EMNSCurrentAllocationPlan(
        damping=1.0e-8,
        current_weights=weights,
        max_power_norm_a=1.0,
        projection_iterations=80,
    )
    target = jnp.asarray([10.0, 0.0, 0.0], dtype=jnp.float64)
    res = allocate_emns_currents(
        plan, provider, jnp.zeros((3,), dtype=jnp.float64), target
    )
    expected_i = np.array([1.0, 0.01], dtype=np.float64) / math.sqrt(1.01)
    np.testing.assert_allclose(res.currents_a, expected_i, atol=1.0e-4, rtol=1.0e-4)
    np.testing.assert_allclose(
        res.achieved_target[0], math.sqrt(1.01), atol=1.0e-4, rtol=1.0e-4
    )
    weighted_norm = float(jnp.linalg.norm(jnp.sqrt(weights) * res.currents_a))
    assert weighted_norm <= 1.0 + 1.0e-9
    assert bool(res.saturated)
    assert bool(res.admissibility.globally_eligible)

    # Also test box + non-uniform power ball jointly on 3 coils / 3D field target.
    b0_3 = jnp.asarray(
        [[1.0, 0.2, 0.0], [0.5, 1.0, 0.1], [0.0, 0.3, 1.0]], dtype=jnp.float64
    )
    prov_3 = AffineCoilFieldProvider(
        b0_3,
        jnp.zeros((3, 3, 3), dtype=jnp.float64),
        (0.0, 0.0, 0.0),
        position_bounds=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
        calibration_id="kkt-3coil",
    )
    r3 = jnp.asarray([1.0, 9.0, 25.0], dtype=jnp.float64)
    plan_3 = EMNSCurrentAllocationPlan(
        damping=1.0e-4,
        current_weights=r3,
        current_bounds_a=(-0.6, 0.6),
        max_power_norm_a=1.0,
        projection_iterations=120,
    )
    tgt_3 = jnp.asarray([5.0, 4.0, 3.0], dtype=jnp.float64)
    res_3 = allocate_emns_currents(
        plan_3, prov_3, jnp.zeros((3,), dtype=jnp.float64), tgt_3
    )
    i_opt = np.asarray(res_3.currents_a, dtype=np.float64)
    assert np.all(np.abs(i_opt) <= 0.6 + 1.0e-9)
    assert float(np.linalg.norm(np.sqrt(np.asarray(r3)) * i_opt)) <= 1.0 + 1.0e-9
    # Verify first-order KKT optimality: <grad f(I*), I - I*> >= 0 for feasible corners/samples.
    a3 = np.asarray(b0_3.T, dtype=np.float64)
    grad_opt = a3.T @ (a3 @ i_opt - np.asarray(tgt_3)) + (1.0e-4**2) * (
        np.asarray(r3) * i_opt
    )
    rng = np.random.default_rng(7)
    for _ in range(50):
        cand = rng.uniform(-0.6, 0.6, size=(3,))
        wn = float(np.linalg.norm(np.sqrt(np.asarray(r3)) * cand))
        if wn > 1.0:
            cand = cand / wn
        assert float(np.dot(grad_opt, cand - i_opt)) >= -1.0e-4


def test_emns_singular_source_reverse_and_forward_ad_nan_consistency() -> None:
    """C9 regression: MPEM reverse-mode grad w.r.t. currents/positions emits NaN at pole."""
    pos = jnp.asarray([[[0.0, 0.0, 0.1]]], dtype=jnp.float64)
    dirs = jnp.asarray([[[0.0, 0.0, 1.0]]], dtype=jnp.float64)
    coeffs = jnp.asarray([[[1.0e-4]]], dtype=jnp.float64)
    mpem = EMNSFieldProvider(
        "mpem-multipole",
        declared_roi_bounds=((-0.2, -0.2, -0.2), (0.2, 0.2, 0.2)),
        source_positions_m=pos,
        source_directions=dirs,
        b_coeffs=coeffs,
        coil_count=1,
        minimum_source_distance_m=1.0e-3,
        calibration_id="mpem-sing-ad",
    )
    sing_pt = jnp.asarray([[0.0, 0.0, 0.1 + 1.0e-4]], dtype=jnp.float64)
    valid_pt = jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64)
    curr0 = jnp.asarray([1.5], dtype=jnp.float64)

    def bz_sing(curr: jax.Array) -> jax.Array:
        return mpem.evaluate(sing_pt, curr).field_t[0, 2]

    def bz_valid(curr: jax.Array) -> jax.Array:
        return mpem.evaluate(valid_pt, curr).field_t[0, 2]

    _, jvp_s = jax.jvp(bz_sing, (curr0,), (jnp.asarray([1.0], dtype=jnp.float64),))
    grad_s = jax.grad(bz_sing)(curr0)
    assert bool(jnp.isnan(jvp_s))
    assert bool(jnp.all(jnp.isnan(grad_s)))
    assert bool(jnp.all(jnp.isfinite(jax.grad(bz_valid)(curr0))))


def test_emns_provider_id_allocation_plan_id_and_tracer_safe_circuit_init() -> None:
    """H1 & M6 regressions: IDs hash array contents and circuit plan init is tracer-safe."""
    pos = np.array([[[0.0, 0.0, 0.1]]], dtype=np.float64)
    dirs = np.array([[[0.0, 0.0, 1.0]]], dtype=np.float64)
    coeffs = np.array([[[1.0e-4]]], dtype=np.float64)
    roi = ((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05))

    p1 = EMNSFieldProvider(
        "mpem-multipole",
        declared_roi_bounds=roi,
        source_positions_m=pos,
        source_directions=dirs,
        b_coeffs=coeffs,
    )
    p2 = EMNSFieldProvider(
        "mpem-multipole",
        declared_roi_bounds=roi,
        source_positions_m=pos + 0.01,
        source_directions=dirs,
        b_coeffs=coeffs,
    )
    p3 = EMNSFieldProvider(
        "mpem-multipole",
        declared_roi_bounds=((-0.06, -0.06, -0.06), (0.06, 0.06, 0.06)),
        source_positions_m=pos,
        source_directions=dirs,
        b_coeffs=coeffs,
    )
    assert len({p1.provider_id, p2.provider_id, p3.provider_id}) == 3

    rsh_a = EMNSFieldProvider(
        "regular-solid-harmonic",
        declared_roi_bounds=roi,
        harmonic_coeffs=np.ones((2, 3), dtype=np.float64),
        maximum_degree=1,
    )
    rsh_b = EMNSFieldProvider(
        "regular-solid-harmonic",
        declared_roi_bounds=roi,
        harmonic_coeffs=2.0 * np.ones((2, 3), dtype=np.float64),
        maximum_degree=1,
    )
    assert rsh_a.provider_id != rsh_b.provider_id

    alloc_a = EMNSCurrentAllocationPlan(
        target_weights=[1.0, 1.0, 1.0],
        current_weights=[1.0, 2.0],
        current_bounds_a=(-5.0, 5.0),
    )
    alloc_b = EMNSCurrentAllocationPlan(
        target_weights=[1.0, 2.0, 1.0],
        current_weights=[1.0, 2.0],
        current_bounds_a=(-5.0, 5.0),
    )
    alloc_c = EMNSCurrentAllocationPlan(
        target_weights=[1.0, 1.0, 1.0],
        current_weights=[1.0, 4.0],
        current_bounds_a=(-5.0, 5.0),
    )
    alloc_d = EMNSCurrentAllocationPlan(
        target_weights=[1.0, 1.0, 1.0],
        current_weights=[1.0, 2.0],
        current_bounds_a=(-8.0, 8.0),
    )
    assert len({alloc_a.plan_id, alloc_b.plan_id, alloc_c.plan_id, alloc_d.plan_id}) == 4

    # M6: tracer-safe EMNSCircuitDynamicsPlan construction under jax.jit.
    circuit = CoupledInductancePlan(
        inductance_h=np.eye(2, dtype=np.float64) * 0.01,
        resistance_ohm=np.eye(2, dtype=np.float64) * 1.0,
        winding_ids=("c0", "c1"),
    ).prepare()

    @jax.jit
    def step_with_traced_bounds(v_limit: jax.Array) -> jax.Array:
        dyn = EMNSCircuitDynamicsPlan(
            rsh_a,
            circuit,
            voltage_bounds=(-v_limit, v_limit),
            current_bounds=(-10.0, 10.0),
        )
        return dyn.step(
            jnp.zeros((2,), dtype=jnp.float64),
            jnp.asarray([100.0, -100.0], dtype=jnp.float64),
            1.0e-3,
        ).applied_voltage_v

    v_out = step_with_traced_bounds(jnp.asarray(12.0, dtype=jnp.float64))
    np.testing.assert_allclose(v_out, np.array([12.0, -12.0]), atol=1.0e-14)
