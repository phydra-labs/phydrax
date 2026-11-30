#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX verification of magnetic body responses, demagnetization, and dipole swarms."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.electromagnetics import (
    AffineCoilFieldProvider,
    DipoleDipoleInteractionPlan,
    ellipsoid_demagnetization_factors,
    MagnetizationLaw,
    MagnetostaticStatus,
    MovingMagnetState,
    PermanentMagnetResponsePlan,
    PointDipoleMagneticFieldProvider,
    SuperparamagneticResponsePlan,
    UniformWaveformMagneticFieldProvider,
    UniformWaveformState,
    VACUUM_PERMEABILITY_SI,
)


pytestmark = pytest.mark.strict_jax


def _quat_y(angle_rad: float | jax.Array) -> jax.Array:
    half = 0.5 * jnp.asarray(angle_rad, dtype=jnp.float64)
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    return jnp.stack((jnp.cos(half), zero, jnp.sin(half), zero), axis=-1)


def test_ellipsoid_demagnetization_factors_sphere_prolate_oblate_triaxial_ad() -> None:
    # 1. Exact sphere across 12 orders of magnitude in scale.
    for radius in (1.0e-9, 5.0e-6, 1.0, 1.0e3):
        n_sphere = ellipsoid_demagnetization_factors(
            jnp.asarray([radius, radius, radius], dtype=jnp.float64)
        )
        np.testing.assert_allclose(
            n_sphere, np.full(3, 1.0 / 3.0), rtol=1.0e-14, atol=1.0e-15
        )

    # 2. Prolate spheroid (a = b < c) exact closed-form Osborn (1945) oracle.
    a, c = 1.0e-5, 4.0e-5
    k = c / a
    ecc = math.sqrt(1.0 - 1.0 / (k * k))
    nc_prolate = (
        (1.0 - ecc * ecc)
        / (2.0 * ecc**3)
        * (math.log((1.0 + ecc) / (1.0 - ecc)) - 2.0 * ecc)
    )
    na_prolate = 0.5 * (1.0 - nc_prolate)
    n_prolate = ellipsoid_demagnetization_factors(
        jnp.asarray([a, a, c], dtype=jnp.float64)
    )
    np.testing.assert_allclose(
        n_prolate,
        np.array([na_prolate, na_prolate, nc_prolate]),
        rtol=1.0e-13,
        atol=1.0e-15,
    )

    # 3. Oblate spheroid (a = b > c) exact closed-form Osborn (1945) oracle.
    a_ob, c_ob = 5.0e-5, 1.0e-5
    k_ob = a_ob / c_ob
    xi = math.sqrt(k_ob * k_ob - 1.0)
    nc_oblate = (k_ob * k_ob / xi**3) * (xi - math.atan(xi))
    na_oblate = 0.5 * (1.0 - nc_oblate)
    n_oblate = ellipsoid_demagnetization_factors(
        jnp.asarray([a_ob, a_ob, c_ob], dtype=jnp.float64)
    )
    np.testing.assert_allclose(
        n_oblate,
        np.array([na_oblate, na_oblate, nc_oblate]),
        rtol=1.0e-13,
        atol=1.0e-15,
    )

    # 4. General triaxial ellipsoid: sum(N) == 1, ordering, and AD vs central FD.
    axes = jnp.asarray([5.0e-5, 2.5e-5, 1.0e-5], dtype=jnp.float64)
    n_tri = ellipsoid_demagnetization_factors(axes)
    np.testing.assert_allclose(float(jnp.sum(n_tri)), 1.0, atol=1.0e-15)
    assert float(n_tri[0]) < float(n_tri[1]) < float(n_tri[2])

    jac_ad = jax.jacfwd(ellipsoid_demagnetization_factors)(axes)
    eps = 1.0e-9
    for col in range(3):
        shift = jnp.zeros((3,), dtype=jnp.float64).at[col].set(eps)
        fd = (
            ellipsoid_demagnetization_factors(axes + shift)
            - ellipsoid_demagnetization_factors(axes - shift)
        ) / (2.0 * eps)
        np.testing.assert_allclose(jac_ad[:, col], fd, rtol=1.0e-6, atol=1.0e-9)


def test_permanent_magnet_response_conservative_force_and_reciprocal_reaction() -> None:
    m_src = jnp.asarray([0.1, -0.05, 0.2], dtype=jnp.float64)
    m_body = jnp.asarray([0.003, 0.001, -0.002], dtype=jnp.float64)
    src_provider = PointDipoleMagneticFieldProvider(m_src, minimum_radius_m=0.005)
    src_state = MovingMagnetState(
        position_m=jnp.asarray([0.01, -0.02, 0.005], dtype=jnp.float64),
        orientation_quat=jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64),
    )
    body_pos = jnp.asarray([0.04, 0.03, 0.06], dtype=jnp.float64)
    body_quat = _quat_y(0.7)

    plan = PermanentMagnetResponsePlan(m_body)
    sample = src_provider.evaluate(body_pos[None, :], src_state)
    src_pos = src_provider.source_positions(src_state)
    assert src_pos is not None
    res = plan.evaluate(
        body_quat,
        sample,
        body_position_m=body_pos,
        source_position_m=src_pos,
    )
    assert bool(res.converged[0])
    assert bool(res.admissibility.globally_eligible)

    # Conservative force: F == -grad_x(zeeman_energy_j).
    def zeeman_at(x: jax.Array) -> jax.Array:
        return plan.evaluate(
            body_quat, src_provider.evaluate(x[None, :], src_state)
        ).zeeman_energy_j[0]

    np.testing.assert_allclose(
        res.force_n[0], -jax.grad(zeeman_at)(body_pos), rtol=1.0e-13, atol=1.0e-15
    )

    # Exact reciprocal action-reaction: F_body + F_src == 0 and total angular momentum conserved.
    assert res.reaction_torque_about_source_nm is not None
    np.testing.assert_allclose(
        res.force_n[0] + res.reaction_force_n[0], 0.0, atol=1.0e-15
    )
    total_ang_mom_rate = (
        res.torque_nm[0]
        + jnp.cross(body_pos, res.force_n[0])
        + res.reaction_torque_about_source_nm[0]
        + jnp.cross(src_pos, res.reaction_force_n[0])
    )
    np.testing.assert_allclose(total_ang_mom_rate, 0.0, atol=1.0e-15)


@pytest.mark.parametrize(
    "law",
    ["langevin", "frohlich-kennelly", "linear-saturated"],
    ids=["langevin", "frohlich-kennelly", "linear-saturated"],
)
def test_superparamagnetic_no_half_factor_and_planted_error_control(
    law: MagnetizationLaw,
) -> None:
    """Verify F = (grad B)^T m_world == +grad(coenergy) with planted-error control."""
    # Non-uniform curl/div-free dipole field across weak, intermediate, and strong magnitudes.
    dipole_src = PointDipoleMagneticFieldProvider(
        jnp.asarray([0.0, 0.0, 2.0], dtype=jnp.float64), minimum_radius_m=0.005
    )
    src_state = MovingMagnetState((0.0, 0.0, 0.0))

    volume = 1.0e-12  # ~100 um sphere
    m_sat = 4.0e5  # A/m (magnetite-like)
    chi0 = 6.0

    # Test BOTH isotropic sphere AND anisotropic prolate spheroid!
    demag_cases = (
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        tuple(float(v) for v in ellipsoid_demagnetization_factors((1.0, 1.0, 3.0))),
    )
    quat = _quat_y(0.55)
    for demag in demag_cases:
        plan = SuperparamagneticResponsePlan(
            volume,
            law,
            saturation_magnetization_a_per_m=m_sat,
            initial_susceptibility=chi0,
            demagnetization_factors=demag,
        )
        # Test linear regime (farther from dipole) and saturating/nonlinear regime (closer).
        for pos in (
            jnp.asarray([0.03, -0.02, 0.05], dtype=jnp.float64),
            jnp.asarray([0.006, -0.004, 0.010], dtype=jnp.float64),
        ):
            sample = dipole_src.evaluate(pos[None, :], src_state)
            res = plan.evaluate(quat, sample)
            assert bool(res.converged[0])
            assert bool(res.admissibility.globally_eligible)

            # Force equals exact +grad_x(coenergy_j) == -grad_x(zeeman_energy_j).
            def coenergy_at(x: jax.Array) -> jax.Array:
                return plan.evaluate(
                    quat, dipole_src.evaluate(x[None, :], src_state)
                ).coenergy_j[0]

            grad_coenergy = jax.grad(coenergy_at)(pos)
            np.testing.assert_allclose(
                res.force_n[0], grad_coenergy, rtol=1.0e-10, atol=1.0e-18
            )
            # Verify F == (grad B)^T m_world directly.
            expected_f = sample.gradient_t_per_m[0].T @ res.moment_world_a_m2[0]
            np.testing.assert_allclose(
                res.force_n[0], expected_f, rtol=1.0e-13, atol=1.0e-20
            )

            # Planted-error control: a buggy 0.5*(grad B)^T m factor MUST fail the energy gradient check!
            buggy_half_force = 0.5 * expected_f
            rel_err_buggy = float(
                jnp.linalg.norm(buggy_half_force - grad_coenergy)
                / jnp.linalg.norm(grad_coenergy)
            )
            assert rel_err_buggy > 0.45


def test_superparamagnetic_anisotropic_sin_2theta_torque_and_implicit_ad() -> None:
    volume = 2.0e-12
    m_sat = 4.5e5
    chi0 = 8.0
    demag = ellipsoid_demagnetization_factors(
        jnp.asarray([1.0, 1.0, 4.0], dtype=jnp.float64)
    )
    nx, nz = float(demag[0]), float(demag[2])
    assert nx > nz

    # 1. Exact Abbott sin(2 theta) torque in linear regime.
    b_weak = 1.0e-3  # 1 mT -> H ~ 796 A/m << M_s / chi0 ~ 5.6e4 A/m (deep linear regime)
    uni = UniformWaveformMagneticFieldProvider("constant", axis=(0.0, 0.0, 1.0))
    sample_weak = uni.evaluate(
        jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
        UniformWaveformState(b_weak),
    )
    plan_lin = SuperparamagneticResponsePlan(
        volume,
        "linear-saturated",
        saturation_magnetization_a_per_m=m_sat,
        initial_susceptibility=chi0,
        demagnetization_factors=demag,
    )
    coeff = (
        volume
        * b_weak
        * b_weak
        / (2.0 * VACUUM_PERMEABILITY_SI)
        * (chi0 * chi0 * (nx - nz))
        / ((1.0 + chi0 * nx) * (1.0 + chi0 * nz))
    )
    for theta in (0.0, 0.3, math.pi / 4.0, 1.1, math.pi / 2.0):
        # Rotating the body by +theta around +y tilts its body z-axis toward +x.
        # Restoring torque pulls body z-axis back toward B along +z -> negative y torque!
        res = plan_lin.evaluate(_quat_y(theta), sample_weak)
        expected_tau_y = -coeff * math.sin(2.0 * theta)
        np.testing.assert_allclose(
            res.torque_nm[0],
            np.array([0.0, expected_tau_y, 0.0]),
            rtol=1.0e-12,
            atol=1.0e-22,
        )

    # 2. Nonlinear saturating Langevin & Frohlich-Kennelly via VectorLocalRootPlan:
    #    Check torque == +d(coenergy)/d(theta) (restoring sign) AND forward + reverse implicit AD!
    b_strong = 0.25  # 250 mT -> strong nonlinear saturation regime
    sample_strong = uni.evaluate(
        jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
        UniformWaveformState(b_strong),
    )
    for law in ("langevin", "frohlich-kennelly"):
        plan_nl = SuperparamagneticResponsePlan(
            volume,
            law,
            saturation_magnetization_a_per_m=m_sat,
            initial_susceptibility=chi0,
            demagnetization_factors=demag,
        )
        theta0 = jnp.asarray(0.65, dtype=jnp.float64)
        res_nl = plan_nl.evaluate(_quat_y(theta0), sample_strong)
        assert bool(res_nl.converged[0])
        assert float(res_nl.residual_norm[0]) < 1.0e-11
        # Exact thermodynamic torque relation: tau_y = d(coenergy)/d(theta_y).
        dco_dtheta = jax.grad(
            lambda th: plan_nl.evaluate(_quat_y(th), sample_strong).coenergy_j[0]
        )(theta0)
        np.testing.assert_allclose(
            res_nl.torque_nm[0, 1], dco_dtheta, rtol=1.0e-10, atol=1.0e-20
        )

        # Forward (jacfwd) and reverse (jacrev) implicit AD w.r.t. B vector vs central FD!
        def moment_of_b(b_vec: jax.Array) -> jax.Array:
            aff = AffineCoilFieldProvider(
                jnp.eye(3, dtype=jnp.float64),
                jnp.zeros((3, 3, 3), dtype=jnp.float64),
                (0.0, 0.0, 0.0),
                position_bounds=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
                calibration_id="probe",
            )
            samp = aff.evaluate(jnp.zeros((1, 3), dtype=jnp.float64), b_vec)
            return plan_nl.evaluate(_quat_y(theta0), samp).moment_world_a_m2[0]

        b_probe = jnp.asarray([0.08, -0.05, 0.22], dtype=jnp.float64)
        jac_fwd = jax.jacfwd(moment_of_b)(b_probe)
        jac_rev = jax.jacrev(moment_of_b)(b_probe)
        np.testing.assert_allclose(jac_fwd, jac_rev, rtol=1.0e-11, atol=1.0e-15)
        eps = 1.0e-6
        for col in range(3):
            shift = jnp.zeros((3,), dtype=jnp.float64).at[col].set(eps)
            fd = (moment_of_b(b_probe + shift) - moment_of_b(b_probe - shift)) / (
                2.0 * eps
            )
            np.testing.assert_allclose(jac_fwd[:, col], fd, rtol=1.0e-6, atol=1.0e-14)


@pytest.mark.parametrize(
    "law",
    ["langevin", "frohlich-kennelly", "linear-saturated"],
    ids=["langevin", "frohlich-kennelly", "linear-saturated"],
)
def test_superparamagnetic_zero_field_safe_ad(law: MagnetizationLaw) -> None:
    """Differentiation at exact B = 0 must stay finite and match exact initial susceptibility."""
    volume = 1.0e-12
    m_sat = 4.0e5
    chi0 = 5.0
    aff = AffineCoilFieldProvider(
        jnp.eye(3, dtype=jnp.float64),
        jnp.zeros((3, 3, 3), dtype=jnp.float64),
        (0.0, 0.0, 0.0),
        position_bounds=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
        calibration_id="zero-probe",
    )
    b_zero = jnp.zeros((3,), dtype=jnp.float64)
    id_quat = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)

    for demag in (
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (0.42, 0.42, 0.16),
    ):
        plan = SuperparamagneticResponsePlan(
            volume,
            law,
            saturation_magnetization_a_per_m=m_sat,
            initial_susceptibility=chi0,
            demagnetization_factors=demag,
        )

        def moment_fn(b_vec: jax.Array) -> jax.Array:
            samp = aff.evaluate(jnp.zeros((1, 3), dtype=jnp.float64), b_vec)
            return plan.evaluate(id_quat, samp).moment_world_a_m2[0]

        m0 = moment_fn(b_zero)
        np.testing.assert_allclose(m0, 0.0, atol=1.0e-15)
        jac_fwd = jax.jacfwd(moment_fn)(b_zero)
        jac_rev = jax.jacrev(moment_fn)(b_zero)
        assert bool(jnp.all(jnp.isfinite(jac_fwd)))
        assert bool(jnp.all(jnp.isfinite(jac_rev)))
        expected_diag = np.array(
            [volume / VACUUM_PERMEABILITY_SI * chi0 / (1.0 + chi0 * n_i) for n_i in demag]
        )
        np.testing.assert_allclose(
            jac_fwd, np.diag(expected_diag), rtol=1.0e-11, atol=1.0e-15
        )
        np.testing.assert_allclose(
            jac_rev, np.diag(expected_diag), rtol=1.0e-11, atol=1.0e-15
        )


def test_dipole_dipole_oracles_conservation_sparse_and_near_field_guard() -> None:
    plan = DipoleDipoleInteractionPlan(minimum_separation_m=0.005, max_dense_bodies=8)
    k = VACUUM_PERMEABILITY_SI / (4.0 * math.pi)
    r = 0.02
    m1, m2 = 0.003, 0.005

    # 1. Coaxial aligned dipoles: attractive F_z = -6 k m1 m2 / r^4 on upper dipole.
    pos_coax = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, r]], dtype=jnp.float64)
    mom_coax = jnp.asarray([[0.0, 0.0, m1], [0.0, 0.0, m2]], dtype=jnp.float64)
    ev_coax = plan.evaluate(pos_coax, mom_coax)
    np.testing.assert_allclose(
        ev_coax.energy_j, -2.0 * k * m1 * m2 / r**3, rtol=1.0e-13, atol=1.0e-20
    )
    np.testing.assert_allclose(
        ev_coax.forces_n[1],
        np.array([0.0, 0.0, -6.0 * k * m1 * m2 / r**4]),
        rtol=1.0e-13,
        atol=1.0e-20,
    )
    np.testing.assert_allclose(ev_coax.torques_nm, 0.0, atol=1.0e-20)

    # 2. Side-by-side aligned dipoles: repulsive F_x = +3 k m1 m2 / r^4.
    pos_side = jnp.asarray([[0.0, 0.0, 0.0], [r, 0.0, 0.0]], dtype=jnp.float64)
    ev_side = plan.evaluate(pos_side, mom_coax)
    np.testing.assert_allclose(
        ev_side.forces_n[1],
        np.array([3.0 * k * m1 * m2 / r**4, 0.0, 0.0]),
        rtol=1.0e-13,
        atol=1.0e-20,
    )

    # 3. 6-body 3D swarm: exact conservation of sum(F_i) == 0, sum(tau_i + x_i x F_i) == 0, F_i == -grad U!
    rng = np.random.default_rng(2026)
    pos_swarm = jnp.asarray(rng.uniform(-0.05, 0.05, size=(6, 3)), dtype=jnp.float64)
    # Shift along a grid offset so pairwise distances exceed minimum_separation_m.
    offsets = np.arange(6, dtype=np.float64)[:, None] * np.array([[0.025, 0.015, -0.01]])
    pos_swarm = pos_swarm * 0.1 + jnp.asarray(offsets)
    mom_swarm = jnp.asarray(rng.normal(0.0, 0.004, size=(6, 3)), dtype=jnp.float64)
    ev_swarm = plan.evaluate(pos_swarm, mom_swarm)
    assert bool(ev_swarm.admissibility.globally_eligible)
    np.testing.assert_allclose(jnp.sum(ev_swarm.forces_n, axis=0), 0.0, atol=1.0e-15)
    total_torque = jnp.sum(
        ev_swarm.torques_nm + jnp.cross(pos_swarm, ev_swarm.forces_n), axis=0
    )
    np.testing.assert_allclose(total_torque, 0.0, atol=1.0e-15)
    grad_u = jax.grad(lambda p: plan.evaluate(p, mom_swarm).energy_j)(pos_swarm)
    np.testing.assert_allclose(ev_swarm.forces_n, -grad_u, rtol=1.0e-12, atol=1.0e-18)

    # Dense matches explicit full upper-triangular pair_indices exactly.
    i_idx, j_idx = np.triu_indices(6, k=1)
    pairs_full = np.column_stack((i_idx, j_idx)).astype(np.int32)
    ev_sparse = plan.evaluate(pos_swarm, mom_swarm, pair_indices=pairs_full)
    np.testing.assert_allclose(
        ev_sparse.energy_j, ev_swarm.energy_j, rtol=1.0e-14, atol=1.0e-20
    )
    np.testing.assert_allclose(
        ev_sparse.forces_n, ev_swarm.forces_n, rtol=1.0e-14, atol=1.0e-20
    )
    np.testing.assert_allclose(
        ev_sparse.torques_nm, ev_swarm.torques_nm, rtol=1.0e-14, atol=1.0e-20
    )

    # 4. Bounded dense refusal above max_dense_bodies, admitted with explicit pair_indices.
    pos_large = jnp.asarray(
        np.column_stack((np.arange(10, dtype=np.float64) * 0.02, np.zeros((10, 2)))),
        dtype=jnp.float64,
    )
    mom_large = jnp.ones((10, 3), dtype=jnp.float64) * 0.001
    with pytest.raises(ValueError, match="max_dense_bodies"):
        plan.evaluate(pos_large, mom_large)
    chain_pairs = np.column_stack((np.arange(9), np.arange(1, 10))).astype(np.int32)
    ev_chain = plan.evaluate(pos_large, mom_large, pair_indices=chain_pairs)
    np.testing.assert_allclose(jnp.sum(ev_chain.forces_n, axis=0), 0.0, atol=1.0e-15)

    # 5. Near-field separation guard: body 0 & 1 colliding, body 2 well-separated.
    pos_col = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [0.05, 0.02, -0.01]], dtype=jnp.float64
    )
    mom_col = jnp.asarray(
        [[0.0, 0.0, 0.002], [0.0, 0.0, 0.002], [0.001, 0.002, 0.0]], dtype=jnp.float64
    )
    ev_col = plan.evaluate(pos_col, mom_col)
    assert bool(jnp.all(jnp.isfinite(ev_col.forces_n)))
    assert int(ev_col.status_bits[0]) == int(MagnetostaticStatus.SINGULAR_NEAR_FIELD)
    assert int(ev_col.status_bits[1]) == int(MagnetostaticStatus.SINGULAR_NEAR_FIELD)
    assert int(ev_col.status_bits[2]) == int(MagnetostaticStatus.OK)
    assert not bool(ev_col.admissibility.eligible[0])
    assert not bool(ev_col.admissibility.eligible[1])
    assert bool(ev_col.admissibility.eligible[2])
    # Slope is poisoned on colliding bodies (and total energy), while forward-mode Jacobian
    # of well-separated body 2 stays completely finite and exact!
    g_force0 = jax.grad(lambda p: plan.evaluate(p, mom_col).forces_n[0, 0])(pos_col)
    g_energy = jax.grad(lambda p: plan.evaluate(p, mom_col).energy_j)(pos_col)
    assert bool(jnp.all(jnp.isnan(g_force0[0])))
    assert bool(jnp.all(jnp.isnan(g_energy)))
    jac_f = jax.jacfwd(lambda p: plan.evaluate(p, mom_col).forces_n)(pos_col)
    assert bool(jnp.all(jnp.isnan(jac_f[0, :, 0, :])))
    assert bool(jnp.all(jnp.isnan(jac_f[1, :, 1, :])))
    assert bool(jnp.all(jnp.isfinite(jac_f[2])))
