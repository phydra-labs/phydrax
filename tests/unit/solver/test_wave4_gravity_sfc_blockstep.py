#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Wave 4 tests: Dehnen MAC, Marcello TCO, Price-Monaghan softening, CoM drift,
anisotropic Hilbert SFC, Cornerstone octree + LET, 8x8 supercluster P2P,
Bedorf et al. (2014) warp-BFS traversal, and static-capacity-ladder block timestepping.
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization.spatial import (
    AnisotropicHilbertAddressPlan,
    CornerstoneOctreePlan,
    decode_hilbert_keys,
    dehnen_mac_admissible,
    DehnenErrorBoundMACPlan,
    encode_hilbert_keys,
    FocusedOctreeLETPlan,
    morton_encode_integer,
    MortonAddressPlan,
    MortonPlaneInteractionState,
    SFCCurve,
    SuperclusterPairKernelPlan,
    WarpBFSTreeTraversalPlan,
)
from phydrax.discretization.spatial._plane_schedule import (
    MortonPlaneSchedulePlan,
    MortonPlaneScheduleState,
)
from phydrax.solver import (
    apply_marcello_tco_correction,
    BarnesHutGravityPlan,
    build_capacity_ladder,
    CartesianExpansionSpace,
    CartesianFMMOperators,
    cubic_spline_softening_kernel,
    drift_multipole_moments,
    drift_prepared_octree,
    evaluate_com_cartesian_fmm_tco,
    evaluate_dehnen_fmm,
    marcello_tco_pair_force,
    NewtonianPairKernel,
    ParticleOctreePlan3D,
    price_monaghan_adaptive_softening_force,
    scatter_pair_max,
    solve_adaptive_softening_lengths,
    StaticCapacityLadderBlockStepperPlan,
    tco_angular_momentum_correction,
    UniformFMMPlan,
)


def _clustered_points(count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Eight separated 3-D clusters with varying masses for adaptive gravity tests."""
    rng = np.random.default_rng(seed)
    corners = np.asarray(
        [[a, b, c] for a in (0.2, 0.8) for b in (0.2, 0.8) for c in (0.2, 0.8)],
        dtype=np.float64,
    )
    cluster_ids = np.arange(count) % 8
    centers = corners[cluster_ids]
    positions = np.clip(centers + 0.04 * rng.normal(size=(count, 3)), 0.02, 0.98)
    # Vary cluster mass scales across orders of magnitude so adaptive MAC saves M2L work.
    cluster_weights = np.asarray(
        [10.0, 0.2, 0.5, 4.0, 0.1, 2.0, 0.3, 1.5], dtype=np.float64
    )
    masses = cluster_weights[cluster_ids] * rng.uniform(0.7, 1.3, size=count)
    return positions, masses


def _direct_gravity(
    positions: np.ndarray,
    masses: np.ndarray,
    *,
    gravity: float = 1.0,
    softening: float = 0.01,
) -> np.ndarray:
    kernel = NewtonianPairKernel(gravity, softening=softening)
    return np.asarray(
        kernel.acceleration(
            jnp.asarray(positions, dtype=jnp.float64),
            jnp.asarray(positions, dtype=jnp.float64),
            jnp.asarray(masses, dtype=jnp.float64),
            exclude_diagonal=True,
        )
    )


def _pair_coverage(
    schedule: MortonPlaneScheduleState,
    interactions: MortonPlaneInteractionState,
) -> np.ndarray:
    count = schedule.point_order.sorted_active.size
    coverage = np.zeros((count, count), dtype=np.int32)
    for relation in (interactions.far, interactions.near):
        for route in np.flatnonzero(np.asarray(relation.valid)):
            src = int(relation.source_indices[route])
            tgt = int(relation.target_indices[route])
            s0 = int(schedule.node_item_starts[src])
            sc = int(schedule.node_item_counts[src])
            t0 = int(schedule.node_item_starts[tgt])
            tc = int(schedule.node_item_counts[tgt])
            coverage[t0 : t0 + tc, s0 : s0 + sc] += 1
    return coverage


# ---------------------------------------------------------------------------
# 1. Dehnen (2014) Acceleration-Adaptive Error-Bound MAC
# ---------------------------------------------------------------------------


def test_dehnen_mac_respects_error_tolerances_and_reduces_m2l_count() -> None:
    positions, masses = _clustered_points(128, seed=101)
    ref_accel = _direct_gravity(positions, masses, gravity=1.0, softening=0.01)
    ref_norm = np.linalg.norm(ref_accel, axis=-1)
    box = (1.0, 1.0, 1.0)
    plan = UniformFMMPlan(
        1.0,
        CartesianExpansionSpace(4),
        softening=0.01,
        opening_angle=0.4,
        maximum_leaf_occupancy=8,
        coarsening_factor=2,
        target_top_nodes=1,
    )
    # Step 0 fallback (no previous acceleration) uses geometric opening angle.
    step0 = evaluate_dehnen_fmm(
        plan,
        positions,
        masses,
        box_size=box,
        depth=8,
        tolerance=1.0e-3,
        previous_accelerations=None,
        theta_max=0.8,
        fallback_opening_angle=0.5,
    )
    assert bool(step0.successful)
    assert step0.fmm_evidence is not None
    assert int(step0.fmm_evidence.m2l_count) > 0

    errors: dict[float, float] = {}
    m2l_counts: dict[float, int] = {}
    for eps in (1.0e-2, 1.0e-3, 1.0e-4):
        result = evaluate_dehnen_fmm(
            plan,
            positions,
            masses,
            box_size=box,
            depth=8,
            tolerance=eps,
            previous_accelerations=step0.acceleration,
            theta_max=0.8,
            safety_factor=1.0,
        )
        assert bool(result.successful)
        assert result.fmm_evidence is not None
        diff_norm = np.linalg.norm(np.asarray(result.acceleration) - ref_accel, axis=-1)
        rel_err = float(np.max(diff_norm / ref_norm))
        assert rel_err <= eps, f"Dehnen MAC relative error {rel_err} exceeded eps={eps}"
        errors[eps] = rel_err
        m2l_counts[eps] = int(result.fmm_evidence.m2l_count)

    assert errors[1.0e-4] < errors[1.0e-3] < errors[1.0e-2]

    # Compare against fixed geometric UniformFMMPlan calibrated to achieve <= 1e-3 error.
    geom_plan = UniformFMMPlan(
        1.0,
        CartesianExpansionSpace(4),
        softening=0.01,
        opening_angle=0.45,
        maximum_leaf_occupancy=8,
        coarsening_factor=2,
        target_top_nodes=1,
    )
    geom_tree = ParticleOctreePlan3D(box, 8, target_leaf_occupancy=8).prepare(
        positions, masses
    )
    geom_res = geom_plan.evaluate(geom_tree)
    assert bool(geom_res.successful)
    assert geom_res.fmm_evidence is not None
    assert m2l_counts[1.0e-3] < int(geom_res.fmm_evidence.m2l_count)


def test_dehnen_mac_symmetric_mode_exact_symmetry_and_coverage() -> None:
    positions, masses = _clustered_points(32, seed=102)
    schedule_plan = MortonPlaneSchedulePlan(
        MortonAddressPlan((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 8),
        32,
        maximum_leaf_occupancy=4,
        coarsening_factor=2,
        target_top_nodes=1,
    )
    schedule = schedule_plan.build(jnp.asarray(positions, dtype=jnp.float64))
    n_nodes = schedule_plan.node_capacity
    powers = jnp.ones((n_nodes, 4), dtype=jnp.float64) * 1.0e-3
    powers = powers.at[:, 0].set(1.0)
    a_min = jnp.full((n_nodes,), 10.0, dtype=jnp.float64)

    mac_plan = DehnenErrorBoundMACPlan(
        schedule_plan,
        expansion_order=3,
        tolerance=1.0e-2,
        theta_max=0.75,
        queue_capacity=256,
        far_capacity=256,
        near_capacity=256,
        symmetric=True,
    )
    interactions = mac_plan.build(
        schedule,
        source_multipole_powers=powers,
        target_min_acceleration=a_min,
    )
    assert bool(interactions.evidence.successful)
    np.testing.assert_array_equal(_pair_coverage(schedule, interactions), 1)
    far_valid = np.asarray(interactions.far.valid)
    far_pairs = set(
        zip(
            np.asarray(interactions.far.source_indices)[far_valid].tolist(),
            np.asarray(interactions.far.target_indices)[far_valid].tolist(),
            strict=True,
        )
    )
    assert len(far_pairs) > 0
    for src, tgt in far_pairs:
        assert (tgt, src) in far_pairs


@pytest.mark.strict_jax
def test_dehnen_mac_admissible_validation_and_step0_fallback() -> None:
    src_c = jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64)
    tgt_c = jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64)
    rad = jnp.asarray([0.2], dtype=jnp.float64)
    powers = jnp.asarray([[1.0, 0.0, 0.01, 0.001]], dtype=jnp.float64)
    adm_fallback, _, ratio = dehnen_mac_admissible(
        src_c,
        tgt_c,
        rad,
        rad,
        powers,
        None,
        expansion_order=3,
        tolerance=1.0e-3,
        theta_max=0.7,
        fallback_opening_angle=0.5,
    )
    assert bool(adm_fallback[0])
    np.testing.assert_allclose(ratio[0], 0.4, rtol=1.0e-12)

    with pytest.raises(ValueError, match="invalid"):
        dehnen_mac_admissible(
            src_c,
            tgt_c,
            rad,
            rad,
            powers,
            None,
            expansion_order=3,
            tolerance=-1.0e-3,
        )


# ---------------------------------------------------------------------------
# 2. Marcello (2017) Octupole Torque-Correction Operator (TCO)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_marcello_tco_pair_force_exact_antisymmetry() -> None:
    rng = np.random.default_rng(201)
    exp3 = CartesianExpansionSpace(3)
    ops = CartesianFMMOperators(exp3, 1.0, 0.02)
    pos_a = rng.normal(loc=[0.1, 0.2, 0.1], scale=0.05, size=(12, 3))
    pos_b = rng.normal(loc=[0.8, 0.7, 0.6], scale=0.06, size=(15, 3))
    mass_a = rng.uniform(0.5, 2.0, size=12)
    mass_b = rng.uniform(0.5, 2.0, size=15)
    com_a = np.sum(mass_a[:, None] * pos_a, axis=0) / np.sum(mass_a)
    com_b = np.sum(mass_b[:, None] * pos_b, axis=0) / np.sum(mass_b)
    m_a = ops.p2m(pos_a, mass_a, com_a, scale=0.125)
    m_b = ops.p2m(pos_b, mass_b, com_b, scale=0.125)
    f_b_from_a = marcello_tco_pair_force(
        m_a, m_b, com_a, com_b, exp3, 1.0, 0.02, scale_a=0.125, scale_b=0.125
    )
    f_a_from_b = marcello_tco_pair_force(
        m_b, m_a, com_b, com_a, exp3, 1.0, 0.02, scale_a=0.125, scale_b=0.125
    )
    assert float(jnp.linalg.norm(f_b_from_a)) > 1.0e-8
    np.testing.assert_allclose(f_b_from_a + f_a_from_b, 0.0, atol=1.0e-14)


@pytest.mark.strict_jax
def test_marcello_analytical_octupole_tco_restores_exact_momentum_and_torque() -> None:
    rng = np.random.default_rng(202)
    # 8 strongly asymmetric 3-D cells with unequal populations and masses.
    cell_centers = np.asarray(
        [
            [0.12, 0.15, 0.18],
            [0.82, 0.14, 0.21],
            [0.17, 0.85, 0.19],
            [0.88, 0.81, 0.24],
            [0.19, 0.22, 0.83],
            [0.79, 0.25, 0.87],
            [0.23, 0.78, 0.84],
            [0.85, 0.86, 0.81],
        ],
        dtype=np.float64,
    )
    pos_list: list[np.ndarray] = []
    mass_list: list[np.ndarray] = []
    cell_list: list[np.ndarray] = []
    for c_idx in range(8):
        n_c = 6 + (c_idx % 4)
        # Elongated anisotropic clusters produce large quadrupole/octupole moments.
        pts = cell_centers[c_idx] + rng.normal(scale=[0.06, 0.03, 0.02], size=(n_c, 3))
        pos_list.append(pts)
        mass_list.append(rng.uniform(0.5, 3.0, size=n_c))
        cell_list.append(np.full((n_c,), c_idx, dtype=np.int32))
    positions = np.concatenate(pos_list, axis=0)
    masses = np.concatenate(mass_list, axis=0)
    masses = masses / np.sum(masses)
    cells = np.concatenate(cell_list, axis=0)

    uncorrected = evaluate_com_cartesian_fmm_tco(
        positions,
        masses,
        cells,
        8,
        expansion_order=3,
        gravitational_constant=1.0,
        softening=0.01,
        opening_angle=0.55,
        apply_tco=False,
    )
    corrected = evaluate_com_cartesian_fmm_tco(
        positions,
        masses,
        cells,
        8,
        expansion_order=3,
        gravitational_constant=1.0,
        softening=0.01,
        opening_angle=0.55,
        apply_tco=True,
    )
    assert bool(corrected.successful)
    # Without TCO, octupole FMM violates angular momentum conservation visibly.
    raw_torque_err = float(jnp.linalg.norm(uncorrected.corrected_net_torque))
    assert raw_torque_err > 1.0e-8
    # With PURE analytical Marcello (2017) pairwise TCO (NO global projection!),
    # BOTH net force AND net torque vanish to machine precision!
    tco_force_err = float(jnp.linalg.norm(corrected.corrected_net_force))
    tco_torque_err = float(jnp.linalg.norm(corrected.corrected_net_torque))
    assert tco_force_err < 1.0e-13
    assert tco_torque_err < 1.0e-13
    assert tco_torque_err < 1.0e-6 * raw_torque_err


def test_tco_angular_momentum_correction_on_uniform_fmm_cluster() -> None:
    positions, masses = _clustered_points(64, seed=203)
    masses = masses / np.sum(masses)
    box = (1.0, 1.0, 1.0)
    tree = ParticleOctreePlan3D(box, 6, target_leaf_occupancy=8).prepare(
        positions, masses
    )
    fmm = UniformFMMPlan(
        1.0,
        CartesianExpansionSpace(3),
        softening=0.01,
        opening_angle=0.5,
        maximum_leaf_occupancy=8,
        coarsening_factor=2,
        target_top_nodes=1,
    )
    fmm_res = fmm.evaluate(tree)
    assert bool(fmm_res.successful)

    tco_res = apply_marcello_tco_correction(positions, masses, fmm_res.acceleration)
    assert bool(tco_res.successful)
    assert float(jnp.linalg.norm(tco_res.corrected_net_force)) < 1.0e-13
    assert float(jnp.linalg.norm(tco_res.corrected_net_torque)) < 1.0e-13
    # Direct tco_angular_momentum_correction is an exact no-op on already-conserving forces.
    reapplied = tco_angular_momentum_correction(positions, masses, tco_res.acceleration)
    np.testing.assert_allclose(
        reapplied.acceleration, tco_res.acceleration, rtol=1.0e-13, atol=1.0e-13
    )


# ---------------------------------------------------------------------------
# 3. Multi-Softening & Price-Monaghan (2007) Adaptive zeta_i Softening
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_price_monaghan_exact_variational_gradient_and_momentum() -> None:
    rng = np.random.default_rng(301)
    positions = jnp.asarray(rng.uniform(-0.8, 0.8, size=(12, 3)), dtype=jnp.float64)
    masses = jnp.asarray(rng.uniform(0.5, 2.0, size=(12,)), dtype=jnp.float64)
    h, _, dh_drho, omega = solve_adaptive_softening_lengths(
        positions, masses, eta=1.05, max_iterations=40
    )
    res = price_monaghan_adaptive_softening_force(
        positions,
        masses,
        h,
        gravitational_constant=1.5,
        dh_drho=dh_drho,
        omega=omega,
        include_zeta=True,
    )
    assert bool(res.successful)
    assert float(jnp.linalg.norm(res.net_force)) < 1.0e-13
    forces = masses[:, None] * res.acceleration
    torque = jnp.sum(jnp.cross(positions, forces), axis=0)
    assert float(jnp.linalg.norm(torque)) < 1.0e-13
    assert float(jnp.max(jnp.abs(res.zeta))) > 1.0e-5

    # Verify exact variational identity: m_i * a_i == -d Phi_tot(x, h(x)) / d x_i
    # via exact JAX automatic differentiation through the self-consistent h(x) solver!
    def total_energy_fn(pos: jax.Array) -> jax.Array:
        h_x, _, _, _ = solve_adaptive_softening_lengths(
            pos, masses, eta=1.05, initial_h=h, max_iterations=60
        )
        return price_monaghan_adaptive_softening_force(
            pos,
            masses,
            h_x,
            gravitational_constant=1.5,
            include_zeta=False,
        ).potential_energy

    exact_var_forces = -jax.grad(total_energy_fn)(positions)
    np.testing.assert_allclose(forces, exact_var_forces, rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.strict_jax
def test_price_monaghan_zeta_conserves_energy_on_varying_h_orbit() -> None:
    """Eccentric 2-body orbit deep inside dynamically varying softening lengths h_i(r)."""
    # For 2 equal-mass bodies, eta = 0.78 solves pi * eta^3 - 1 = 0.4908 in (0, 1),
    # so h_i(r) = r / q* tracks separation r continuously with q* ~ 0.73 < 2!
    eta = 0.78
    gravity = 1.0
    masses = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    pos0 = jnp.asarray([[-0.6, 0.0, 0.0], [0.6, 0.0, 0.0]], dtype=jnp.float64)
    vel0 = jnp.asarray([[0.0, -0.45, 0.0], [0.0, 0.45, 0.0]], dtype=jnp.float64)

    # 4th-order Yoshida symplectic composition isolates exact Hamiltonian conservation
    # from O(dt^2) time-discretization oscillation.
    cbrt2 = 2.0 ** (1.0 / 3.0)
    w1 = 1.0 / (2.0 - cbrt2)
    w0 = -cbrt2 / (2.0 - cbrt2)
    sub_dts = (w1, w0, w1)

    def rollout(include_zeta: bool) -> tuple[float, float, float]:
        dt = 0.01
        n_steps = 200

        def eval_state(
            pos: jax.Array, h_guess: jax.Array
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            h, _, dh_drho, omega = solve_adaptive_softening_lengths(
                pos, masses, eta=eta, initial_h=h_guess, max_iterations=40
            )
            res = price_monaghan_adaptive_softening_force(
                pos,
                masses,
                h,
                gravitational_constant=gravity,
                dh_drho=dh_drho,
                omega=omega,
                include_zeta=include_zeta,
            )
            return res.acceleration, res.potential_energy, h, res.net_force

        h_init = jnp.asarray([1.6, 1.6], dtype=jnp.float64)
        a0, u0, h0, _ = eval_state(pos0, h_init)
        k0 = 0.5 * jnp.sum(masses[:, None] * vel0**2)
        e0 = float(k0 + u0)

        def body(
            _: jax.Array,
            state: tuple[
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
                jax.Array,
            ],
        ) -> tuple[
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
            jax.Array,
        ]:
            p, v, a, h_cur, max_de, max_nf, h_span = state
            u_next = jnp.asarray(0.0, dtype=jnp.float64)
            nf_next = jnp.zeros((3,), dtype=jnp.float64)
            for w_sub in sub_dts:
                h_sub = w_sub * dt
                v_half = v + 0.5 * h_sub * a
                p = p + h_sub * v_half
                a, u_next, h_cur, nf_next = eval_state(p, h_cur)
                v = v_half + 0.5 * h_sub * a
            e_next = 0.5 * jnp.sum(masses[:, None] * v**2) + u_next
            de = jnp.abs(e_next - e0) / jnp.abs(e0)
            return (
                p,
                v,
                a,
                h_cur,
                jnp.maximum(max_de, de),
                jnp.maximum(max_nf, jnp.linalg.norm(nf_next)),
                jnp.maximum(h_span, jnp.abs(h_cur[0] - h0[0]) / h0[0]),
            )

        init = (
            pos0,
            vel0,
            a0,
            h0,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
        )
        final = jax.jit(lambda s: jax.lax.fori_loop(0, n_steps, body, s))(init)
        return float(final[4]), float(final[5]), float(final[6])

    rel_de_zeta, max_nf_zeta, h_variation = rollout(include_zeta=True)
    rel_de_naive, max_nf_naive, _ = rollout(include_zeta=False)
    # Softening length genuinely varies substantially over the eccentric orbit.
    assert h_variation > 0.25
    # Exact Newton-3 linear momentum conservation in both runs.
    assert max_nf_zeta < 1.0e-14
    assert max_nf_naive < 1.0e-14
    # Price-Monaghan zeta_i achieves < 1e-6 energy conservation while naive fails dramatically!
    assert rel_de_zeta < 1.0e-6
    assert rel_de_naive > 1.0e-2
    assert rel_de_zeta < 1.0e-4 * rel_de_naive


@pytest.mark.strict_jax
def test_multi_softening_distinct_static_h_and_kernel_continuity() -> None:
    # Verify C^1 continuity of cubic-spline softening kernel at q = 1 and q = 2.
    h = 0.5
    eps = 1.0e-9
    for q_knot in (1.0, 2.0):
        r_l = h * (q_knot - eps)
        r_r = h * (q_knot + eps)
        phi_l, f_l, dh_l = cubic_spline_softening_kernel(r_l, h)
        phi_r, f_r, dh_r = cubic_spline_softening_kernel(r_r, h)
        np.testing.assert_allclose(phi_l, phi_r, atol=1.0e-7)
        np.testing.assert_allclose(f_l, f_r, atol=1.0e-6)
        np.testing.assert_allclose(dh_l, dh_r, atol=1.0e-6)

    # Distinct static softening lengths h_i != h_j conserve momentum & exact gradient.
    pos = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.25, 0.1, -0.05], [-0.2, 0.3, 0.15]], dtype=jnp.float64
    )
    masses = jnp.asarray([1.0, 2.0, 0.7], dtype=jnp.float64)
    h_vec = jnp.asarray([0.15, 0.45, 0.30], dtype=jnp.float64)
    res = price_monaghan_adaptive_softening_force(pos, masses, h_vec, include_zeta=False)
    assert bool(res.successful)
    assert float(jnp.linalg.norm(res.net_force)) < 1.0e-14
    grad_u = jax.grad(
        lambda x: (
            price_monaghan_adaptive_softening_force(
                x, masses, h_vec, include_zeta=False
            ).potential_energy
        )
    )(pos)
    np.testing.assert_allclose(
        masses[:, None] * res.acceleration, -grad_u, rtol=1.0e-12, atol=1.0e-13
    )


# ---------------------------------------------------------------------------
# 4. Center-of-Mass Multipole Drift Across Lazy-Rebuild Steps
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_drift_multipole_moments_exact_steiner_and_cartesian_taylor_shift() -> None:
    rng = np.random.default_rng(401)
    pos = rng.normal(loc=[0.3, 0.4, 0.5], scale=0.05, size=(10, 3))
    masses = rng.uniform(0.5, 2.0, size=10)
    center = np.asarray([0.25, 0.35, 0.45], dtype=np.float64)
    v_com = np.asarray([0.2, -0.15, 0.1], dtype=np.float64)
    dt = 0.25
    shift = v_com * dt

    exp3 = CartesianExpansionSpace(3)
    ops = CartesianFMMOperators(exp3, 1.0, 0.01)
    scale = 0.5
    m0 = ops.p2m(pos, masses, center, scale=scale)
    m_exact_shifted = ops.p2m(pos + shift[None, :], masses, center, scale=scale)

    rel0 = pos - center[None, :]
    dip0 = np.sum(masses[:, None] * rel0, axis=0)
    quad0 = np.sum(
        masses[:, None, None]
        * (
            3.0 * rel0[:, :, None] * rel0[:, None, :]
            - np.sum(rel0**2, axis=-1)[:, None, None] * np.eye(3)
        ),
        axis=0,
    )
    rel1 = (pos + shift[None, :]) - center[None, :]
    dip1_exact = np.sum(masses[:, None] * rel1, axis=0)
    quad1_exact = np.sum(
        masses[:, None, None]
        * (
            3.0 * rel1[:, :, None] * rel1[:, None, :]
            - np.sum(rel1**2, axis=-1)[:, None, None] * np.eye(3)
        ),
        axis=0,
    )

    drifted = drift_multipole_moments(
        jnp.asarray([np.sum(masses)], dtype=jnp.float64),
        jnp.asarray([center], dtype=jnp.float64),
        jnp.asarray([v_com], dtype=jnp.float64),
        dt,
        dipole=jnp.asarray([dip0], dtype=jnp.float64),
        quadrupole=jnp.asarray([quad0], dtype=jnp.float64),
        shift_center=False,
        expansion=exp3,
        multipole_coefficients=m0[None, :],
        node_scales=jnp.asarray([scale], dtype=jnp.float64),
    )
    assert bool(drifted.successful)
    assert drifted.multipole_coefficients is not None
    np.testing.assert_allclose(drifted.dipole[0], dip1_exact, rtol=1.0e-13, atol=1.0e-13)
    np.testing.assert_allclose(
        drifted.quadrupole[0], quad1_exact, rtol=1.0e-13, atol=1.0e-13
    )
    np.testing.assert_allclose(
        drifted.multipole_coefficients[0], m_exact_shifted, rtol=1.0e-13, atol=1.0e-13
    )


def test_com_multipole_drift_slashes_lazy_rebuild_force_error() -> None:
    positions, masses = _clustered_points(64, seed=402)
    rng = np.random.default_rng(403)
    # Assign distinct cluster drift velocities + small internal velocity dispersion.
    cluster_ids = np.arange(64) % 8
    cluster_vels = rng.uniform(-0.8, 0.8, size=(8, 3))
    velocities = cluster_vels[cluster_ids] + 0.03 * rng.normal(size=(64, 3))
    dt = 0.05

    octree_plan = ParticleOctreePlan3D((1.0, 1.0, 1.0), 6, target_leaf_occupancy=2)
    tree0 = octree_plan.prepare(positions, masses)
    bh = BarnesHutGravityPlan(1.0, softening=0.01, opening_angle=0.5, use_quadrupole=True)

    # Undrifted lazy step: particles move, stored multipole CoMs & quadrupoles stay frozen!
    new_positions = positions + dt * velocities
    stale_tree = eqx.tree_at(
        lambda t: t.positions, tree0, jnp.asarray(new_positions, dtype=jnp.float64)
    )
    drifted_tree = drift_prepared_octree(tree0, velocities, dt)

    stale_res = bh.evaluate(stale_tree)
    drifted_res = bh.evaluate(drifted_tree)
    ref_accel = _direct_gravity(new_positions, masses, gravity=1.0, softening=0.01)

    stale_err = float(
        np.linalg.norm(np.asarray(stale_res.acceleration) - ref_accel)
        / np.linalg.norm(ref_accel)
    )
    drifted_err = float(
        np.linalg.norm(np.asarray(drifted_res.acceleration) - ref_accel)
        / np.linalg.norm(ref_accel)
    )
    assert bool(drifted_res.successful)
    assert int(drifted_res.evidence.accepted_leaf_interactions) > 0
    # Drifted multipoles slash force error dramatically compared to undrifted static multipoles!
    assert drifted_err < 0.05 * stale_err
    assert drifted_err < 2.0e-3


# ---------------------------------------------------------------------------
# 5. Anisotropic Hilbert SFC
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "axis_bits",
    [(4, 2), (3, 3), (3, 3, 3), (4, 2, 1), (3, 2, 2)],
    ids=[
        "2d-aniso-4-2",
        "2d-iso-3-3",
        "3d-iso-3-3-3",
        "3d-aniso-4-2-1",
        "3d-aniso-3-2-2",
    ],
)
@pytest.mark.strict_jax
def test_anisotropic_hilbert_exhaustive_bijectivity(axis_bits: tuple[int, ...]) -> None:
    grids = np.meshgrid(
        *[np.arange(1 << b, dtype=np.int64) for b in axis_bits], indexing="ij"
    )
    coords = np.stack([g.reshape(-1) for g in grids], axis=-1)
    keys = jax.jit(lambda q: encode_hilbert_keys(q, axis_bits))(jnp.asarray(coords))
    decoded = jax.jit(lambda k: decode_hilbert_keys(k, axis_bits))(keys)
    np.testing.assert_array_equal(np.asarray(decoded), coords)
    # Exact bijection onto [0, 2**sum(axis_bits)).
    keys_np = np.asarray(keys)
    expected_count = 1 << sum(axis_bits)
    assert keys_np.size == expected_count
    np.testing.assert_array_equal(
        np.sort(keys_np), np.arange(expected_count, dtype=np.uint64)
    )
    # Isotropic Hilbert curve has exact face-adjacency (L1 step == 1) for every consecutive pair.
    if len(set(axis_bits)) == 1:
        order = np.argsort(keys_np)
        ordered_coords = coords[order]
        l1_steps = np.sum(np.abs(np.diff(ordered_coords, axis=0)), axis=-1)
        np.testing.assert_array_equal(l1_steps, 1)


@pytest.mark.strict_jax
def test_anisotropic_hilbert_address_plan_8_2_1_box_and_locality_vs_morton() -> None:
    plan_aniso = AnisotropicHilbertAddressPlan(
        (0.0, 0.0, 0.0), (8.0, 2.0, 1.0), max_bits_per_axis=8
    )
    assert plan_aniso.axis_bits == (8, 6, 5)
    assert plan_aniso.total_bits == 19

    rng = np.random.default_rng(501)
    pts_aniso = np.column_stack(
        [
            rng.uniform(0.01, 7.99, size=256),
            rng.uniform(0.01, 1.99, size=256),
            rng.uniform(0.01, 0.99, size=256),
        ]
    )
    enc = jax.jit(plan_aniso.encode_hilbert_keys)(
        jnp.asarray(pts_aniso, dtype=jnp.float64)
    )
    assert bool(enc.successful)
    dec = jax.jit(plan_aniso.decode_hilbert_keys)(enc.keys)
    np.testing.assert_array_equal(np.asarray(dec), np.asarray(enc.integer_coordinates))

    # Compare 3-D spatial locality of Hilbert vs Morton on a 16x16x16 grid (depth=4).
    depth = 4
    g = np.meshgrid(
        np.arange(1 << depth, dtype=np.int64),
        np.arange(1 << depth, dtype=np.int64),
        np.arange(1 << depth, dtype=np.int64),
        indexing="ij",
    )
    grid_coords = np.stack([a.reshape(-1) for a in g], axis=-1)
    hilbert_keys = np.asarray(encode_hilbert_keys(grid_coords, (depth, depth, depth)))
    morton_keys = np.asarray(morton_encode_integer(jnp.asarray(grid_coords), depth))

    # 1. Average Euclidean step along curve order.
    h_ordered = grid_coords[np.argsort(hilbert_keys)]
    m_ordered = grid_coords[np.argsort(morton_keys)]
    h_mean_step = float(np.mean(np.linalg.norm(np.diff(h_ordered, axis=0), axis=-1)))
    m_mean_step = float(np.mean(np.linalg.norm(np.diff(m_ordered, axis=0), axis=-1)))
    assert h_mean_step == pytest.approx(1.0, abs=1.0e-12)
    assert h_mean_step < m_mean_step

    # 2. Geometric-mean, median, and p90 SFC key jumps across face-adjacent 3-D neighbors.
    h_cube = hilbert_keys.reshape((16, 16, 16)).astype(np.int64)
    m_cube = morton_keys.reshape((16, 16, 16)).astype(np.int64)
    h_jumps = np.concatenate([np.abs(np.diff(h_cube, axis=a)).ravel() for a in range(3)])
    m_jumps = np.concatenate([np.abs(np.diff(m_cube, axis=a)).ravel() for a in range(3)])
    assert float(np.median(h_jumps)) < float(np.median(m_jumps))
    assert float(np.mean(np.log1p(h_jumps))) < float(np.mean(np.log1p(m_jumps)))
    assert float(np.percentile(h_jumps, 90)) < float(np.percentile(m_jumps, 90))


# ---------------------------------------------------------------------------
# 6. Cornerstone Pointer-Free Octree & FocusedOctreeLETPlan
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("curve", ["hilbert", "morton"])
@pytest.mark.strict_jax
def test_cornerstone_octree_coverage_conservation_and_jit(curve: SFCCurve) -> None:
    positions, masses = _clustered_points(120, seed=601)
    plan = CornerstoneOctreePlan(
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        max_depth=6,
        bucket_size=6,
        max_leaves=256,
        max_nodes=512,
        curve=curve,
    )
    tree = jax.jit(plan.build)(jnp.asarray(positions, dtype=jnp.float64))
    assert bool(tree.evidence.successful)
    n_leaves = int(tree.n_leaves)
    assert n_leaves > 8
    # Exact particle-count conservation.
    assert int(jnp.sum(tree.counts)) == 120
    # Non-overlapping sorted SFC coverage [0, 2^(3*max_depth)].
    codes = np.asarray(tree.tree_codes[: n_leaves + 1])
    assert int(codes[0]) == 0
    assert int(codes[n_leaves]) == 1 << (3 * 6)
    assert np.all(codes[1:] > codes[:-1])
    # locate() maps every particle into its containing leaf interval.
    located = np.asarray(tree.locate(tree.sorted_codes))
    sorted_c = np.asarray(tree.sorted_codes)
    assert np.all(sorted_c >= codes[located])
    assert np.all(sorted_c < codes[located + 1])
    # Exact binary-search internal_span matches root span.
    ls, le, ps, pe = tree.internal_span(tree.node_code_starts[0], tree.node_code_ends[0])
    assert int(ls) == 0 and int(le) == n_leaves
    assert int(ps) == 0 and int(pe) == 120
    # Multipoles conserve total mass and exact root CoM.
    multipoles = jax.jit(plan.compute_multipoles)(
        tree, jnp.asarray(masses, dtype=jnp.float64)
    )
    np.testing.assert_allclose(multipoles.node_mass[0], np.sum(masses), rtol=1.0e-13)
    exact_com = np.sum(masses[:, None] * positions, axis=0) / np.sum(masses)
    np.testing.assert_allclose(multipoles.node_center_of_mass[0], exact_com, rtol=1.0e-13)


@pytest.mark.parametrize("num_ranks", [2, 4])
@pytest.mark.strict_jax
def test_focused_octree_let_exact_gravity_parity_across_ranks(num_ranks: int) -> None:
    positions, masses = _clustered_points(96, seed=602)
    tree_plan = CornerstoneOctreePlan(
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        max_depth=5,
        bucket_size=6,
        max_leaves=192,
        max_nodes=384,
        curve="hilbert",
    )
    tree = tree_plan.build(jnp.asarray(positions, dtype=jnp.float64))
    multipoles = tree_plan.compute_multipoles(
        tree, jnp.asarray(masses, dtype=jnp.float64)
    )
    assert bool(tree.evidence.successful)

    theta = 0.55
    let_plan = FocusedOctreeLETPlan(num_ranks, opening_angle=theta)
    let_state = jax.jit(let_plan.build)(tree, multipoles)
    assert bool(let_state.evidence.successful)
    # Focused LET must prune remote subtrees strictly below global active node count.
    assert float(let_state.evidence.compression_ratio) < 1.0
    assert bool(jnp.all(let_state.evidence.peer_node_counts > 0))

    global_acc = tree_plan.evaluate_reference_gravity(
        tree,
        multipoles,
        gravitational_constant=1.0,
        softening=0.01,
        opening_angle=theta,
        use_quadrupole=True,
    )
    focused_acc = let_plan.evaluate_focused_gravity(
        let_state,
        tree_plan,
        tree,
        multipoles,
        gravitational_constant=1.0,
        softening=0.01,
        use_quadrupole=True,
    )
    np.testing.assert_allclose(focused_acc, global_acc, rtol=1.0e-12, atol=1.0e-12)


# ---------------------------------------------------------------------------
# 7. Supercluster 8x8 Tiled P2P & Bedorf et al. (2014) Warp-BFS Traversal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cutoff", [None, 0.45], ids=["full-p2p", "cutoff-culled"])
@pytest.mark.strict_jax
def test_supercluster_8x8_p2p_exact_parity(cutoff: float | None) -> None:
    # Non-multiple of 8 (N = 75) exercises tile padding and unpacking.
    positions, masses = _clustered_points(75, seed=701)
    # SFC-sort particles before packing into 8x8 superclusters.
    hilbert = AnisotropicHilbertAddressPlan(
        (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), max_bits_per_axis=6
    )
    enc = hilbert.encode(positions)
    perm = jnp.argsort(enc.keys).astype(jnp.int32)

    sc_plan = SuperclusterPairKernelPlan(
        cluster_size=8,
        gravitational_constant=1.25,
        softening=0.015,
        cutoff=cutoff,
    )
    sc_res = jax.jit(lambda p, m, o: sc_plan.evaluate(p, m, permutation=o))(
        jnp.asarray(positions, dtype=jnp.float64),
        jnp.asarray(masses, dtype=jnp.float64),
        perm,
    )
    assert bool(sc_res.successful)
    assert not bool(sc_res.pair_overflow)
    if cutoff is not None:
        assert int(sc_res.culled_cluster_pairs) > 0

    ref_kernel = NewtonianPairKernel(1.25, softening=0.015, cutoff=cutoff)
    ref_acc = ref_kernel.acceleration(
        jnp.asarray(positions, dtype=jnp.float64),
        jnp.asarray(positions, dtype=jnp.float64),
        jnp.asarray(masses, dtype=jnp.float64),
        exclude_diagonal=True,
    )
    np.testing.assert_allclose(sc_res.acceleration, ref_acc, rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.parametrize("use_quadrupole", [False, True], ids=["monopole", "quadrupole"])
@pytest.mark.strict_jax
def test_warp_bfs_tree_traversal_exact_parity_and_overflow_refusal(
    use_quadrupole: bool,
) -> None:
    positions, masses = _clustered_points(96, seed=702)
    tree_plan = CornerstoneOctreePlan(
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        max_depth=5,
        bucket_size=6,
        max_leaves=192,
        max_nodes=384,
        curve="hilbert",
    )
    tree = tree_plan.build(jnp.asarray(positions, dtype=jnp.float64))
    multipoles = tree_plan.compute_multipoles(
        tree, jnp.asarray(masses, dtype=jnp.float64)
    )
    assert bool(tree.evidence.successful)

    bfs_plan = WarpBFSTreeTraversalPlan(
        gravitational_constant=1.0,
        softening=0.01,
        opening_angle=0.5,
        use_quadrupole=use_quadrupole,
        frontier_capacity=128,
        warp_size=16,
    )
    bfs_res = jax.jit(bfs_plan.evaluate)(tree, multipoles)
    assert bool(bfs_res.successful)
    assert not bool(bfs_res.evidence.frontier_overflow)
    assert int(bfs_res.evidence.m2p_interactions) > 0
    assert int(bfs_res.evidence.p2p_interactions) > 0

    ref_acc = tree_plan.evaluate_reference_gravity(
        tree,
        multipoles,
        gravitational_constant=1.0,
        softening=0.01,
        opening_angle=0.5,
        use_quadrupole=use_quadrupole,
    )
    np.testing.assert_allclose(bfs_res.acceleration, ref_acc, rtol=1.0e-12, atol=1.0e-12)

    # Verify tiny frontier capacity fails closed cleanly.
    overflow_plan = WarpBFSTreeTraversalPlan(
        gravitational_constant=1.0,
        softening=0.01,
        opening_angle=0.5,
        use_quadrupole=use_quadrupole,
        frontier_capacity=1,
        warp_size=16,
    )
    ov_res = overflow_plan.evaluate(tree, multipoles)
    assert bool(ov_res.evidence.frontier_overflow)
    assert not bool(ov_res.successful)


# ---------------------------------------------------------------------------
# 8. StaticCapacityLadderBlockStepperPlan & Durier-Dalla Vecchia Wake-Up Limiter
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_block_stepper_power_of_two_schedule_and_logarithmic_capacity_ladder() -> None:
    n_particles = 256
    dt_max = 0.16
    max_bins = 5
    plan = StaticCapacityLadderBlockStepperPlan(
        n_particles, dt_max, max_bins=max_bins, max_bin_gap=2, min_ladder_capacity=16
    )
    # Ladder size is strictly O(log N): (16, 32, 64, 128, 256).
    assert plan.capacity_ladder == (16, 32, 64, 128, 256)
    assert len(plan.capacity_ladder) <= math.ceil(math.log2(n_particles)) + 1
    assert (
        len(build_capacity_ladder(1024, min_capacity=16))
        <= math.ceil(math.log2(1024)) + 1
    )

    # Assign a realistic hierarchy: mostly slow particles, few fast particles.
    requested_dt = np.full((n_particles,), dt_max, dtype=np.float64)
    requested_dt[:80] = dt_max / 1.9  # bin 1
    requested_dt[:30] = dt_max / 3.9  # bin 2
    requested_dt[:10] = dt_max / 7.9  # bin 3
    requested_dt[:4] = dt_max / 15.9  # bin 4
    bins = plan.assign_bins(jnp.asarray(requested_dt, dtype=jnp.float64))
    expected_bins = np.zeros((n_particles,), dtype=np.int32)
    expected_bins[:80] = 1
    expected_bins[:30] = 2
    expected_bins[:10] = 3
    expected_bins[:4] = 4
    np.testing.assert_array_equal(np.asarray(bins), expected_bins)

    # Constant acceleration field verifies exact KDK trajectory and exact 2**bin kick count.
    g_vec = jnp.asarray([0.5, -1.25, 0.75], dtype=jnp.float64)
    pos0 = jnp.zeros((n_particles, 3), dtype=jnp.float64)
    vel0 = jnp.broadcast_to(
        jnp.asarray([1.0, -0.5, 0.25], dtype=jnp.float64), (n_particles, 3)
    )
    acc0 = jnp.broadcast_to(g_vec, (n_particles, 3))

    def subset_accel(
        _positions: jax.Array, packed_idx: jax.Array, slot_valid: jax.Array
    ) -> jax.Array:
        return jnp.where(slot_valid[:, None], g_vec[None, :], 0.0)

    jitted_step = jax.jit(lambda p, v, a, b: plan.step_macro(p, v, a, b, subset_accel))
    res = jitted_step(pos0, vel0, acc0, bins)
    assert bool(res.successful)
    # Every particle in bin b executes EXACTLY 2**b kicks!
    np.testing.assert_array_equal(np.asarray(res.kick_counts), 1 << expected_bins)
    # Exact analytical ballistic positions and velocities at t = dt_max.
    np.testing.assert_allclose(
        res.positions,
        pos0 + dt_max * vel0 + 0.5 * (dt_max**2) * acc0,
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        res.velocities, vel0 + dt_max * acc0, rtol=1.0e-13, atol=1.0e-13
    )
    # Static ladder bucket telemetry: <= len(ladder) buckets, much cheaper than dense evaluation.
    assert int(res.unique_buckets_used) <= len(plan.capacity_ladder)
    assert int(res.total_padded_evaluations) < n_particles * plan.substep_count
    assert int(res.total_active_evaluations) == int(np.sum(1 << expected_bins))


@pytest.mark.strict_jax
def test_durier_dalla_vecchia_wakeup_limiter_and_kick_rewind() -> None:
    n_particles = 12
    dt_max = 0.64
    plan = StaticCapacityLadderBlockStepperPlan(
        n_particles, dt_max, max_bins=7, max_bin_gap=2, min_ladder_capacity=4
    )
    # Shocked fast particle 0 (bin 6) adjacent to a chain of slow ambient particles (bin 0).
    bins = jnp.zeros((n_particles,), dtype=jnp.int32).at[0].set(6)
    pair_i = jnp.arange(n_particles - 1, dtype=jnp.int32)
    pair_j = pair_i + 1
    # Verify scatter_pair_max directly.
    nbr_max = scatter_pair_max(bins, pair_i, pair_j)
    assert int(nbr_max[1]) == 6

    rng = np.random.default_rng(801)
    vel = jnp.asarray(rng.normal(size=(n_particles, 3)), dtype=jnp.float64)
    accel = jnp.asarray(rng.normal(size=(n_particles, 3)), dtype=jnp.float64)
    # Particle 0 is currently active; ambient particles 1..11 are asleep mid-step.
    step_active = jnp.zeros((n_particles,), dtype=jnp.bool_).at[0].set(True)

    wake = jax.jit(
        lambda b, v, a: plan.enforce_wakeup_limiter(
            b, v, a, pair_i, pair_j, step_active_mask=step_active
        )
    )(bins, vel, accel)
    assert bool(wake.successful)
    assert bool(wake.smoothness_satisfied)
    assert int(wake.max_observed_bin_gap) <= 2
    # Chain from bin 6 with max_bin_gap=2 propagates [6, 4, 2, 0, 0, ...]!
    expected_bins = np.asarray([6, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int32)
    np.testing.assert_array_equal(np.asarray(wake.bins), expected_bins)
    # Particles 1 and 2 were woken up; particle 0 was already active; 3..11 unchanged.
    expected_woken = np.zeros((n_particles,), dtype=np.bool_)
    expected_woken[[1, 2]] = True
    np.testing.assert_array_equal(np.asarray(wake.woken_mask), expected_woken)

    # Exact Durier-Dalla Vecchia symplectic kick-rewind & re-kick velocity formula:
    # v_wake = v_i + 0.5 * (dt_new - dt_old) * a_i
    dt_old = dt_max / (2.0 ** np.asarray(bins))
    dt_new = dt_max / (2.0**expected_bins)
    expected_vel = np.asarray(vel) + np.where(
        expected_woken[:, None],
        0.5 * (dt_new - dt_old)[:, None] * np.asarray(accel),
        0.0,
    )
    np.testing.assert_allclose(wake.velocities, expected_vel, rtol=1.0e-14, atol=1.0e-14)

    # Mid-step wake-up with elapsed_time preserves exact 2nd-order KDK free-fall!
    # Ambient particle 1 started at t=0 with v_start, received opening kick +0.5*dt_old*a,
    # drifted for t_elapsed = 0.08, and now wakes up immediately (0.08 >= dt_new=0.04).
    t_elapsed = jnp.full((n_particles,), 0.08, dtype=jnp.float64)
    v_start = jnp.asarray(rng.normal(size=(n_particles, 3)), dtype=jnp.float64)
    x_start = jnp.asarray(rng.normal(size=(n_particles, 3)), dtype=jnp.float64)
    v_mid_old = v_start + 0.5 * jnp.asarray(dt_old)[:, None] * accel
    x_drifted_old = x_start + t_elapsed[:, None] * v_mid_old

    wake_mid = plan.enforce_wakeup_limiter(
        bins,
        v_mid_old,
        accel,
        pair_i,
        pair_j,
        step_active_mask=step_active,
        elapsed_time=t_elapsed,
    )
    assert bool(wake_mid.successful)
    assert bool(wake_mid.immediate_active_mask[1])
    # Closing with +0.5 * t_elapsed * a recovers exact velocity v_start + t_elapsed * a!
    v_closed_1 = wake_mid.velocities[1] + 0.5 * t_elapsed[1] * accel[1]
    x_corrected_1 = x_drifted_old[1] + wake_mid.drift_correction[1]
    np.testing.assert_allclose(
        v_closed_1, v_start[1] + t_elapsed[1] * accel[1], rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        x_corrected_1,
        x_start[1] + t_elapsed[1] * v_start[1] + 0.5 * (t_elapsed[1] ** 2) * accel[1],
        rtol=1.0e-14,
        atol=1.0e-14,
    )


# ---------------------------------------------------------------------------
# 9. Audited Regressions: Focused LET Straddling Leaves, Zero Softening,
#    Empty-Tick Skipping, Zero-Gap Wake-Up Chain, Drift Bounds, Cutoff & AD
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_focused_octree_let_includes_straddling_leaf_remote_particles() -> None:
    rng = np.random.default_rng(901)
    pos = jnp.asarray(rng.uniform(0.05, 0.95, size=(20, 2)), dtype=jnp.float64)
    masses = jnp.ones((20,), dtype=jnp.float64)
    tree_plan = CornerstoneOctreePlan(
        (0.0, 0.0),
        (1.0, 1.0),
        max_depth=5,
        bucket_size=12,
        max_leaves=64,
        max_nodes=128,
        curve="hilbert",
    )
    tree = tree_plan.build(pos)
    multipoles = tree_plan.compute_multipoles(tree, masses)
    assert bool(tree.evidence.successful)

    let_plan = FocusedOctreeLETPlan(2, opening_angle=0.5)
    let_state = let_plan.build(tree, multipoles)
    ranks = np.asarray(let_state.particle_ranks)
    storage_to_logical = np.asarray(tree.storage_to_logical)
    starts = np.asarray(tree.node_particle_starts)
    ends = np.asarray(tree.node_particle_ends)
    is_leaf = np.asarray(tree.node_is_leaf)
    active_nodes = np.asarray(tree.node_active)
    focused = np.asarray(let_state.focused_node_mask)
    remote_mask = np.asarray(let_state.remote_particle_mask)

    straddling_found = False
    for rank in range(2):
        # Never mark own particles as remote.
        assert not np.any(remote_mask[rank] & (ranks == rank))
        # Every remote particle in any focused leaf (including straddling local leaves)
        # MUST be present in remote_particle_mask[rank].
        for node in range(tree_plan.max_nodes):
            if not (active_nodes[node] and is_leaf[node] and focused[rank, node]):
                continue
            pts_in_leaf = storage_to_logical[starts[node] : ends[node]]
            leaf_ranks = set(int(ranks[p]) for p in pts_in_leaf)
            if len(leaf_ranks) > 1:
                straddling_found = True
            for p in pts_in_leaf:
                if ranks[p] != rank:
                    assert bool(remote_mask[rank, p])
    assert straddling_found


@pytest.mark.strict_jax
def test_cornerstone_reference_gravity_zero_softening_finite_and_ad_safe() -> None:
    positions, masses = _clustered_points(24, seed=902)
    pos = jnp.asarray(positions, dtype=jnp.float64)
    m = jnp.asarray(masses, dtype=jnp.float64)
    tree_plan = CornerstoneOctreePlan(
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        max_depth=4,
        bucket_size=4,
        max_leaves=64,
        max_nodes=128,
        curve="hilbert",
    )
    tree = tree_plan.build(pos)

    def energy_proxy(mass_vec: jax.Array) -> jax.Array:
        mp = tree_plan.compute_multipoles(tree, mass_vec)
        acc = tree_plan.evaluate_reference_gravity(
            tree,
            mp,
            gravitational_constant=1.0,
            softening=0.0,
            opening_angle=0.5,
            use_quadrupole=True,
        )
        return jnp.sum(acc * acc)

    val, grad_m = jax.value_and_grad(energy_proxy)(m)
    assert bool(jnp.isfinite(val)) and float(val) > 0.0
    assert bool(jnp.all(jnp.isfinite(grad_m)))

    with pytest.raises(ValueError, match="softening"):
        tree_plan.evaluate_reference_gravity(
            tree, tree_plan.compute_multipoles(tree, m), softening=-0.1
        )


@pytest.mark.strict_jax
def test_block_stepper_skips_empty_ticks_and_zero_gap_chain() -> None:
    n_particles = 32
    dt_max = 0.16
    plan = StaticCapacityLadderBlockStepperPlan(
        n_particles, dt_max, max_bins=5, max_bin_gap=2, min_ladder_capacity=16
    )
    pos0 = jnp.zeros((n_particles, 3), dtype=jnp.float64)
    vel0 = jnp.ones((n_particles, 3), dtype=jnp.float64)
    g_vec = jnp.asarray([0.25, -0.5, 0.75], dtype=jnp.float64)
    acc0 = jnp.broadcast_to(g_vec, (n_particles, 3))
    # All particles in bin 0 -> only 1 of 16 ticks has closing particles.
    bins = jnp.zeros((n_particles,), dtype=jnp.int32)

    invocations = 0

    def count_call() -> None:
        nonlocal invocations
        invocations += 1

    def subset_accel(
        _positions: jax.Array, _packed_idx: jax.Array, slot_valid: jax.Array
    ) -> jax.Array:
        jax.debug.callback(count_call)
        return jnp.where(slot_valid[:, None], g_vec[None, :], 0.0)

    res = jax.jit(lambda p, v, a, b: plan.step_macro(p, v, a, b, subset_accel))(
        pos0, vel0, acc0, bins
    )
    jax.block_until_ready(res.positions)
    assert bool(res.successful)
    assert invocations == 1
    assert int(res.total_active_evaluations) == n_particles
    np.testing.assert_allclose(
        res.positions,
        pos0 + dt_max * vel0 + 0.5 * (dt_max**2) * acc0,
        rtol=1.0e-13,
        atol=1.0e-13,
    )

    # max_bin_gap == 0 must propagate across a chain longer than max_bins!
    chain_len = 12
    plan_zero_gap = StaticCapacityLadderBlockStepperPlan(
        chain_len, dt_max, max_bins=5, max_bin_gap=0, min_ladder_capacity=4
    )
    chain_bins = jnp.zeros((chain_len,), dtype=jnp.int32).at[0].set(4)
    pair_i = jnp.arange(chain_len - 1, dtype=jnp.int32)
    pair_j = pair_i + 1
    wake = plan_zero_gap.enforce_wakeup_limiter(
        chain_bins,
        jnp.zeros((chain_len, 3), dtype=jnp.float64),
        jnp.zeros((chain_len, 3), dtype=jnp.float64),
        pair_i,
        pair_j,
    )
    assert bool(wake.successful)
    assert bool(wake.smoothness_satisfied)
    assert int(wake.max_observed_bin_gap) == 0
    np.testing.assert_array_equal(
        np.asarray(wake.bins), np.full((chain_len,), 4, dtype=np.int32)
    )


def test_drift_prepared_octree_updates_leaf_bounds_and_preserves_rigid_shift() -> None:
    positions, masses = _clustered_points(48, seed=903)
    pos = jnp.asarray(positions, dtype=jnp.float64)
    m = jnp.asarray(masses, dtype=jnp.float64)
    tree_plan = ParticleOctreePlan3D((1.0, 1.0, 1.0), 3, target_leaf_occupancy=8)
    tree0 = tree_plan.prepare(pos, m)

    # 1) Rigid translation shifts leaf_centers without inflating leaf_half_size.
    rigid_vel = jnp.broadcast_to(
        jnp.asarray([0.2, -0.15, 0.1], dtype=jnp.float64), pos.shape
    )
    dt = 0.25
    tree_rigid = drift_prepared_octree(tree0, rigid_vel, dt)
    np.testing.assert_allclose(
        np.asarray(tree_rigid.leaf_half_size),
        np.asarray(tree0.leaf_half_size),
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    active_leaves = np.asarray(tree0.hierarchy.node_active & (tree0.leaf_mass > 0.0))
    np.testing.assert_allclose(
        np.asarray(tree_rigid.leaf_centers)[active_leaves],
        np.asarray(tree0.leaf_centers)[active_leaves]
        + dt * np.asarray([0.2, -0.15, 0.1]),
        rtol=1.0e-13,
        atol=1.0e-13,
    )

    # 2) Strong diverging velocity expands leaf_half_size & hierarchy.node_half_widths
    #    so every drifted particle stays enclosed within its containing leaf box.
    expand_vel = 5.0 * (pos - 0.5)
    tree_exp = drift_prepared_octree(tree0, expand_vel, dt)
    assert float(jnp.max(tree_exp.leaf_half_size - tree0.leaf_half_size)) > 0.05
    np.testing.assert_allclose(
        np.asarray(tree_exp.hierarchy.node_half_widths),
        np.asarray(tree_exp.leaf_half_size),
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    h = tree_exp.hierarchy
    sorted_pos = np.asarray(tree_exp.positions[h.storage_to_logical])
    leaf_slots = np.asarray(h.sorted_point_leaf_slots)
    centers = np.asarray(tree_exp.leaf_centers)
    half_sizes = np.asarray(tree_exp.leaf_half_size)
    for slot in range(pos.shape[0]):
        if bool(h.sorted_active[slot]):
            leaf = int(leaf_slots[slot])
            offset = np.abs(sorted_pos[slot] - centers[leaf])
            assert np.all(offset <= half_sizes[leaf] + 1.0e-13)


def test_dehnen_fmm_honors_short_range_cutoff_and_sqrt0_ad() -> None:
    positions, masses = _clustered_points(48, seed=904)
    pos = jnp.asarray(positions, dtype=jnp.float64)
    m = jnp.asarray(masses, dtype=jnp.float64)

    plan_full = UniformFMMPlan(
        1.0,
        CartesianExpansionSpace(3),
        softening=0.02,
        opening_angle=0.5,
        maximum_leaf_occupancy=8,
    )
    plan_cut = UniformFMMPlan(
        1.0,
        CartesianExpansionSpace(3),
        softening=0.02,
        opening_angle=0.5,
        maximum_leaf_occupancy=8,
        short_range_scale=0.1,
        short_range_cutoff=0.25,
    )
    res_full = evaluate_dehnen_fmm(
        plan_full, pos, m, box_size=(1.0, 1.0, 1.0), depth=2, tolerance=1.0e-3
    )
    res_cut = evaluate_dehnen_fmm(
        plan_cut, pos, m, box_size=(1.0, 1.0, 1.0), depth=2, tolerance=1.0e-3
    )
    assert bool(res_full.successful) and bool(res_cut.successful)
    # Cutoff must cull distant pairs (strictly fewer far + direct interactions).
    total_full = int(res_full.evidence.accepted_leaf_interactions) + int(
        res_full.evidence.direct_particle_interactions
    )
    total_cut = int(res_cut.evidence.accepted_leaf_interactions) + int(
        res_cut.evidence.direct_particle_interactions
    )
    assert total_cut < total_full

    # Zero-mass evaluate_dehnen_fmm: maximum_acceleration sqrt(0) must be AD-safe.
    zero_m = jnp.zeros_like(m)
    grad_m = jax.grad(
        lambda mv: (
            evaluate_dehnen_fmm(
                plan_full, pos, mv, box_size=(1.0, 1.0, 1.0), depth=2, tolerance=1.0e-3
            ).evidence.maximum_acceleration
        )
    )(zero_m)
    assert bool(jnp.all(jnp.isfinite(grad_m)))

    # Self-pair dehnen_mac_admissible (center_distance == 0): AD-safe (no sqrt(0) NaN).
    c = jnp.asarray([[0.5, 0.5, 0.5]], dtype=jnp.float64)
    rad = jnp.asarray([0.0], dtype=jnp.float64)
    powers = jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64)

    def mac_probe(target_c: jax.Array) -> jax.Array:
        _, err, ratio = dehnen_mac_admissible(
            c, target_c, rad, rad, powers, None, expansion_order=2, tolerance=1.0e-3
        )
        return jnp.sum(err) + jnp.sum(ratio)

    grad_c = jax.grad(mac_probe)(c)
    assert bool(jnp.all(jnp.isfinite(grad_c)))
