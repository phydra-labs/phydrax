#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for matrix-free block-PGS, local cone kernels, and extended contact laws."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.applications.contact._articulated import (
    apply_articulated_contact_impulse,
    build_delassus_operator,
    build_mixed_contact_velocity_operator,
    contact_duality_evidence,
    prepare_articulated_contact,
    solve_articulated_contact,
)
from phydrax.applications.contact._closure_sensitivity import (
    contact_cone_solution_jvp,
    contact_cone_solution_vjp,
    ContactConeTangent,
)
from phydrax.applications.contact._cone import (
    certify_contact_cone_impulse,
    classify_contact_cone_branches,
    component_scales,
    contact_cone_result_is_certified,
    contact_cone_space,
    ContactBlockIdentity,
    ContactBlockLaw,
    ContactBlockLayout,
    ContactCertificatePolicy,
    ContactConeBranch,
    ContactConeProgram,
    ContactConeSolverPlan,
    dense_contact_response,
    kelvin_voigt_contact_compliance,
    local_block_contact_response,
    solve_contact_cone,
)
from phydrax.applications.contact._cone_advanced import (
    PrimalDualContactSolverPlan,
    SAPContactSolverPlan,
    SemismoothContactSolverPlan,
    solve_contact_primal_dual,
    solve_contact_sap,
    solve_contact_semismooth,
)
from phydrax.applications.contact._cone_pgs import (
    AbstractFactoredContactResponse,
    ContactColoringPlan,
    MatrixFreePGSContactSolverPlan,
    PGSSweepOrder,
    solve_bilateral_block_subproblem,
    solve_box_block_subproblem,
    solve_contact_pgs,
    solve_coulomb_2d_disk_subproblem,
    solve_coulomb_3d_block_subproblem,
    solve_elliptic_cone_block_subproblem,
)
from phydrax.applications.contact._impact import assemble_contact_impulses
from phydrax.applications.contact._preconditioner import (
    apply_contact_block_preconditioner,
    ContactBlockPreconditionerPlan,
    ContactGraphPlan,
)
from phydrax.linalg import (
    AbstractVectorSpace,
    ArraySpace,
    DenseLinearOperator,
    DualSpace,
    FunctionLinearOperator,
    OperatorCapabilities,
    OperatorProperties,
)
from phydrax.linalg.svd import SVDSolvePolicy
from phydrax.typing import PyTree


_REF_SOLVER = ContactConeSolverPlan(
    maximum_iterations=4000,
    absolute_tolerance=1.0e-13,
    relative_tolerance=0.0,
)


def _policy(
    *,
    reference: Any = 1.0,
    impulse: Any = 1.0e-8,
    law: Any = 1.0e-8,
    slip: Any = 1.0e-8,
    work: Any = 1.0e-8,
    characteristic_length: Any = 1.0,
    names: tuple[str, ...] = ("contact",),
) -> ContactCertificatePolicy:
    return ContactCertificatePolicy(
        names,
        reference_velocity=reference,
        impulse_tolerance=impulse,
        law_velocity_tolerance=law,
        slip_speed_tolerance=slip,
        complementarity_work_tolerance=work,
        friction_work_tolerance=work,
        characteristic_length=characteristic_length,
    )


def _dense_program(
    matrix: np.ndarray,
    free: np.ndarray,
    *,
    layout: ContactBlockLayout | None = None,
    policy: ContactCertificatePolicy | None = None,
    dynamic_friction: Any = 0.0,
    static_friction: Any | None = None,
    compliance: Any = 0.0,
    normal_bias: Any = 0.0,
    adhesion: Any = 0.0,
    box_lower: Any = -np.inf,
    box_upper: Any = np.inf,
    torsional_friction: Any = 0.0,
    rolling_friction: Any = 0.0,
    valid: Any | None = None,
    program_id: str = "pgs-laws-test",
) -> ContactConeProgram:
    free_arr = jnp.asarray(free, dtype=jnp.float64)
    count, width = free_arr.shape
    policy_ = _policy() if policy is None else policy
    layout_ = (
        ContactBlockLayout.coulomb(count, width, family_count=policy_.family_count)
        if layout is None
        else layout
    )
    space = contact_cone_space(count, width, jnp.float64)
    return ContactConeProgram(
        dense_contact_response(jnp.asarray(matrix, dtype=jnp.float64), space),
        free_arr,
        compliance,
        dynamic_friction,
        jnp.arange(count, dtype=jnp.int64),
        jnp.ones((count,), dtype=jnp.bool_)
        if valid is None
        else jnp.asarray(valid, dtype=jnp.bool_),
        layout_,
        policy_,
        program_id,
        static_friction=static_friction,
        normal_bias=normal_bias,
        adhesion=adhesion,
        box_lower=box_lower,
        box_upper=box_upper,
        torsional_friction=torsional_friction,
        rolling_friction=rolling_friction,
    )


# ---------------------------------------------------------------------------
# Independent KKT oracles (NumPy host references)
# ---------------------------------------------------------------------------


def _assert_disk_kkt(
    G: np.ndarray,
    b: np.ndarray,
    radius: float,
    t: np.ndarray,
    *,
    tol: float = 1.0e-11,
) -> None:
    """Verify exact KKT optimality of ``min_{||t|| <= r} 0.5 t^T G t + b^T t``."""

    assert np.all(np.isfinite(t))
    t_norm = float(np.linalg.norm(t))
    assert t_norm <= radius + tol
    if radius <= 0.0:
        assert t_norm <= tol
        return
    grad = G @ t + b
    if t_norm < radius - 1.0e-9 * max(1.0, radius):
        assert float(np.linalg.norm(grad)) <= tol
        return
    nu = max(0.0, -float(np.dot(t, grad)) / max(float(np.dot(t, t)), 1.0e-30))
    assert nu >= -tol
    scale = max(1.0, float(np.linalg.norm(G, ord=2)) * t_norm)
    assert float(np.linalg.norm(grad + nu * t)) <= tol * scale
    assert abs(nu * (radius - t_norm)) <= tol * max(1.0, nu * radius)


def _assert_coulomb_3d_kkt(
    G: np.ndarray,
    b: np.ndarray,
    mu: float,
    adhesion: float,
    p: np.ndarray,
    *,
    tol: float = 1.0e-10,
) -> None:
    """Verify exact 3D Signorini-Coulomb + adhesion KKT optimality."""

    assert np.all(np.isfinite(p))
    w = G @ p + b
    pn_shifted = float(p[0]) + adhesion
    assert pn_shifted >= -tol
    assert float(w[0]) >= -tol
    assert abs(pn_shifted * float(w[0])) <= tol * max(
        1.0, abs(pn_shifted), abs(float(w[0]))
    )
    pt = p[1:3]
    wt = w[1:3]
    pt_norm = float(np.linalg.norm(pt))
    wt_norm = float(np.linalg.norm(wt))
    limit = mu * max(pn_shifted, 0.0)
    assert pt_norm <= limit + tol
    if pn_shifted <= tol:
        assert pt_norm <= tol
    elif mu <= 0.0:
        assert pt_norm <= tol
    elif wt_norm > 1.0e-9:
        expected_pt = -limit * wt / wt_norm
        assert float(np.linalg.norm(pt - expected_pt)) <= tol * max(1.0, limit)
    else:
        assert wt_norm <= tol * max(1.0, float(np.linalg.norm(b)))


def _assert_elliptic_kkt(
    G: np.ndarray,
    b: np.ndarray,
    mu_vec: np.ndarray,
    adhesion: float,
    p: np.ndarray,
    *,
    tol: float = 1.0e-9,
) -> None:
    """Verify exact elliptic friction cone maximum-dissipation KKT optimality."""

    assert np.all(np.isfinite(p))
    w = G @ p + b
    pn_shifted = float(p[0]) + adhesion
    assert pn_shifted >= -tol
    assert float(w[0]) >= -tol
    assert abs(pn_shifted * float(w[0])) <= tol * max(
        1.0, abs(pn_shifted), abs(float(w[0]))
    )
    pf = p[1:]
    wf = w[1:]
    active = mu_vec > 0.0
    assert np.all(np.abs(pf[~active]) <= tol)
    if not np.any(active):
        return
    ellip_norm = float(np.linalg.norm(pf[active] / mu_vec[active]))
    assert ellip_norm <= max(pn_shifted, 0.0) + tol
    dw = mu_vec * wf
    dw_norm = float(np.linalg.norm(dw))
    if pn_shifted <= tol:
        assert float(np.linalg.norm(pf)) <= tol
    elif dw_norm > 1.0e-9:
        expected_pf = -(pn_shifted / dw_norm) * (mu_vec**2) * wf
        assert float(np.linalg.norm(pf - expected_pf)) <= tol * max(
            1.0, float(np.linalg.norm(expected_pf))
        )
    else:
        assert float(np.linalg.norm(wf[active])) <= tol


def _assert_box_kkt(
    G: np.ndarray,
    b: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    p: np.ndarray,
    *,
    tol: float = 1.0e-10,
) -> None:
    """Verify exact box-constrained QP KKT optimality."""

    assert np.all(np.isfinite(p))
    grad = G @ p + b
    for k in range(p.shape[0]):
        if np.isfinite(lower[k]):
            assert p[k] >= lower[k] - tol
        if np.isfinite(upper[k]):
            assert p[k] <= upper[k] + tol
        at_lo = np.isfinite(lower[k]) and abs(p[k] - lower[k]) <= tol
        at_hi = np.isfinite(upper[k]) and abs(p[k] - upper[k]) <= tol
        if at_lo and not at_hi:
            assert grad[k] >= -tol
        elif at_hi and not at_lo:
            assert grad[k] <= tol
        elif not at_lo and not at_hi:
            assert abs(grad[k]) <= tol


def _rotated_2x2(l1: float, l2: float, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    rot = np.asarray(((c, -s), (s, c)), dtype=np.float64)
    return rot @ np.diag((l1, l2)) @ rot.T


# ---------------------------------------------------------------------------
# 1. 2x2 eigenbasis anisotropic Coulomb disk solver
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("G_np", "b_np", "radius", "reg"),
    (
        pytest.param(
            _rotated_2x2(4.0, 1.5, 0.45),
            np.asarray((0.3, -0.2), dtype=np.float64),
            2.0,
            0.0,
            id="strictly-interior",
        ),
        pytest.param(
            _rotated_2x2(3.0, 0.8, 0.7),
            np.asarray((2.5, -1.7), dtype=np.float64),
            0.6,
            0.0,
            id="boundary-moderate-anisotropy",
        ),
        pytest.param(
            _rotated_2x2(1.0, 1.0e-6, 0.63),
            np.asarray((5.0, -3.2), dtype=np.float64),
            0.75,
            0.0,
            id="boundary-anisotropic-1e6",
        ),
        pytest.param(
            _rotated_2x2(1.0e6, 1.0, 0.63),
            np.asarray((5.0, -3.2), dtype=np.float64),
            0.75,
            0.0,
            id="boundary-anisotropic-1e6-large-scale",
        ),
        pytest.param(
            _rotated_2x2(2.5, 0.0, 0.4),
            np.asarray((1.2, -0.9), dtype=np.float64),
            0.5,
            1.0e-12,
            id="rank1-singular",
        ),
        pytest.param(
            np.zeros((2, 2), dtype=np.float64),
            np.asarray((3.0, -4.0), dtype=np.float64),
            2.5,
            1.0e-12,
            id="zero-matrix",
        ),
        pytest.param(
            np.diag((3.0, 3.0)),
            np.asarray((4.0, -3.0), dtype=np.float64),
            0.8,
            0.0,
            id="isotropic-diagonal-boundary",
        ),
        pytest.param(
            np.diag((3.0, 3.0)),
            np.asarray((0.6, -0.3), dtype=np.float64),
            1.0,
            0.0,
            id="isotropic-diagonal-interior",
        ),
        pytest.param(
            _rotated_2x2(5.0, 2.0, 0.3),
            np.asarray((1.0, 2.0), dtype=np.float64),
            0.0,
            0.0,
            id="zero-radius",
        ),
        pytest.param(
            _rotated_2x2(5.0, 2.0, 0.3),
            np.asarray((0.0, 0.0), dtype=np.float64),
            1.2,
            0.0,
            id="zero-rhs",
        ),
    ),
)
def test_coulomb_2d_disk_subproblem_exact_kkt(
    G_np: np.ndarray, b_np: np.ndarray, radius: float, reg: float
) -> None:
    G_reg = G_np + reg * np.eye(2, dtype=np.float64)
    sol = solve_coulomb_2d_disk_subproblem(
        jnp.asarray(G_np, dtype=jnp.float64),
        jnp.asarray(b_np, dtype=jnp.float64),
        jnp.asarray(radius, dtype=jnp.float64),
        regularization=reg,
        newton_iterations=12,
    )
    sol_np = np.asarray(sol, dtype=np.float64)
    _assert_disk_kkt(G_reg, b_np, radius, sol_np, tol=1.0e-11)
    if np.all(G_np == 0.0) and radius > 0.0:
        expected = -radius * b_np / np.linalg.norm(b_np)
        np.testing.assert_allclose(sol_np, expected, atol=1.0e-11)


@pytest.mark.strict_jax
def test_coulomb_2d_disk_kkt_oracle_catches_deliberate_faults() -> None:
    G = _rotated_2x2(1.0e3, 1.0, 0.63)
    b = np.asarray((2.0, -1.5), dtype=np.float64)
    radius = 0.5
    t = np.asarray(
        solve_coulomb_2d_disk_subproblem(
            jnp.asarray(G),
            jnp.asarray(b),
            jnp.asarray(radius),
            regularization=0.0,
            newton_iterations=12,
        ),
        dtype=np.float64,
    )
    _assert_disk_kkt(G, b, radius, t, tol=1.0e-11)
    # Fault 1: radially shrunk interior point fails boundary stationarity
    with pytest.raises(AssertionError):
        _assert_disk_kkt(G, b, radius, 0.9 * t, tol=1.0e-11)
    # Fault 2: slightly rotated boundary point fails normal-cone alignment
    rot = np.asarray(((np.cos(0.05), -np.sin(0.05)), (np.sin(0.05), np.cos(0.05))))
    with pytest.raises(AssertionError):
        _assert_disk_kkt(G, b, radius, rot @ t, tol=1.0e-11)


@pytest.mark.strict_jax
def test_coulomb_2d_disk_subproblem_batched_jit_parity() -> None:
    G_batch = jnp.stack(
        (
            jnp.asarray(_rotated_2x2(1.0e4, 1.0, 0.5)),
            jnp.zeros((2, 2), dtype=jnp.float64),
            jnp.eye(2, dtype=jnp.float64),
        )
    )
    b_batch = jnp.asarray(((2.0, -1.0), (3.0, -4.0), (0.1, -0.1)), dtype=jnp.float64)
    r_batch = jnp.asarray((0.4, 2.5, 1.0), dtype=jnp.float64)
    eager = solve_coulomb_2d_disk_subproblem(G_batch, b_batch, r_batch)
    compiled = jax.jit(solve_coulomb_2d_disk_subproblem)(G_batch, b_batch, r_batch)
    np.testing.assert_allclose(compiled, eager, atol=1.0e-14)


# ---------------------------------------------------------------------------
# 2. 3x3 coupled Coulomb, elliptic CONDIM4/CONDIM6, bilateral, box, precond
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("G_np", "b_np", "mu", "adhesion"),
    (
        pytest.param(
            np.eye(3, dtype=np.float64),
            np.asarray((0.8, 0.2, -0.3), dtype=np.float64),
            0.5,
            0.0,
            id="separating",
        ),
        pytest.param(
            np.asarray(
                ((2.0, 0.2, -0.1), (0.2, 1.5, 0.1), (-0.1, 0.1, 1.2)),
                dtype=np.float64,
            ),
            np.asarray((-1.5, 0.15, -0.1), dtype=np.float64),
            0.6,
            0.0,
            id="sticking",
        ),
        pytest.param(
            np.asarray(
                ((2.0, 0.2, -0.1), (0.2, 1.5, 0.1), (-0.1, 0.1, 1.2)),
                dtype=np.float64,
            ),
            np.asarray((-1.0, 2.2, -1.5), dtype=np.float64),
            0.35,
            0.0,
            id="sliding",
        ),
        pytest.param(
            # Strong off-diagonal normal-tangent coupling (wedging sticks)
            np.asarray(
                ((1.0, 0.75, 0.0), (0.75, 1.0, 0.0), (0.0, 0.0, 1.0)),
                dtype=np.float64,
            ),
            np.asarray((-1.0, 0.5, 0.0), dtype=np.float64),
            1.4,
            0.0,
            id="painleve-coupled-wedging",
        ),
        pytest.param(
            # Strong off-diagonal normal-tangent coupling (coupled sliding)
            np.asarray(
                ((1.0, 0.8, -0.2), (0.8, 1.2, 0.1), (-0.2, 0.1, 1.1)),
                dtype=np.float64,
            ),
            np.asarray((-1.0, 2.5, -1.2), dtype=np.float64),
            0.4,
            0.0,
            id="painleve-coupled-sliding",
        ),
        pytest.param(
            # Positive adhesion tensile hold (0 < b_n < G_nn * a_max)
            np.asarray(
                ((2.0, 0.1, 0.0), (0.1, 1.5, 0.0), (0.0, 0.0, 1.5)),
                dtype=np.float64,
            ),
            np.asarray((0.4, 0.9, -0.6), dtype=np.float64),
            0.5,
            0.6,
            id="adhesion-tensile-hold-sliding",
        ),
        pytest.param(
            # Positive adhesion breakaway (b_n > G_nn * a_max)
            np.asarray(
                ((2.0, 0.1, 0.0), (0.1, 1.5, 0.0), (0.0, 0.0, 1.5)),
                dtype=np.float64,
            ),
            np.asarray((1.6, 0.9, -0.6), dtype=np.float64),
            0.5,
            0.5,
            id="adhesion-breakaway",
        ),
        pytest.param(
            # Compressive contact with positive adhesion expands friction cone
            np.asarray(
                ((1.5, 0.15, -0.05), (0.15, 1.2, 0.05), (-0.05, 0.05, 1.0)),
                dtype=np.float64,
            ),
            np.asarray((-1.2, 2.0, -0.8), dtype=np.float64),
            0.4,
            0.5,
            id="adhesion-compressive-expanded-cone",
        ),
    ),
)
def test_coulomb_3d_block_subproblem_kkt_and_adhesion(
    G_np: np.ndarray, b_np: np.ndarray, mu: float, adhesion: float
) -> None:
    reg = 1.0e-12
    sol = solve_coulomb_3d_block_subproblem(
        jnp.asarray(G_np, dtype=jnp.float64),
        jnp.asarray(b_np, dtype=jnp.float64),
        jnp.asarray(mu, dtype=jnp.float64),
        jnp.asarray(adhesion, dtype=jnp.float64),
        regularization=reg,
        newton_iterations=16,
    )
    sol_np = np.asarray(sol, dtype=np.float64)
    _assert_coulomb_3d_kkt(
        G_np + reg * np.eye(3, dtype=np.float64),
        b_np,
        mu,
        adhesion,
        sol_np,
        tol=1.0e-9,
    )
    if b_np[0] - G_np[0, 0] * adhesion > 0.0:
        np.testing.assert_allclose(sol_np, (-adhesion, 0.0, 0.0), atol=1.0e-12)
    elif b_np[0] > 0.0 and adhesion > 0.0:
        assert -adhesion < float(sol_np[0]) < 0.0


@pytest.mark.strict_jax
def test_elliptic_condim4_spinning_cylinder_and_condim6_rolling_sphere_kkt() -> None:
    # CONDIM4: spinning cylinder (normal + 2 tangents + spin torque)
    G4 = np.asarray(
        (
            (2.0, 0.15, -0.05, 0.04),
            (0.15, 1.6, 0.1, -0.02),
            (-0.05, 0.1, 1.4, 0.03),
            (0.04, -0.02, 0.03, 0.8),
        ),
        dtype=np.float64,
    )
    mu4 = np.asarray((0.5, 0.5, 0.08), dtype=np.float64)
    mask4 = jnp.ones((4,), dtype=jnp.bool_)
    for b4 in (
        np.asarray((-1.2, 0.1, -0.08, 0.02), dtype=np.float64),  # sticking
        np.asarray((-1.2, 1.8, -1.1, 0.9), dtype=np.float64),  # sliding
    ):
        p4 = np.asarray(
            solve_elliptic_cone_block_subproblem(
                jnp.asarray(G4),
                jnp.asarray(b4),
                jnp.asarray(mu4),
                jnp.asarray(0.15, dtype=jnp.float64),
                mask4,
                regularization=1.0e-12,
                iterations=18,
            ),
            dtype=np.float64,
        )
        _assert_elliptic_kkt(
            G4 + 1.0e-12 * np.eye(4, dtype=np.float64), b4, mu4, 0.15, p4, tol=1.0e-8
        )

    # CONDIM6: rolling + spinning sphere (normal + 2 tangents + spin + 2 roll)
    base6 = np.asarray(
        (
            (2.2, 0.1, -0.08, 0.02, 0.03, -0.01),
            (0.1, 1.7, 0.05, -0.01, 0.04, 0.02),
            (-0.08, 0.05, 1.5, 0.02, -0.01, 0.03),
            (0.02, -0.01, 0.02, 0.9, 0.01, -0.02),
            (0.03, 0.04, -0.01, 0.01, 0.7, 0.02),
            (-0.01, 0.02, 0.03, -0.02, 0.02, 0.65),
        ),
        dtype=np.float64,
    )
    mu6 = np.asarray((0.45, 0.45, 0.07, 0.04, 0.04), dtype=np.float64)
    mask6 = jnp.ones((6,), dtype=jnp.bool_)
    b6_slide = np.asarray((-1.5, 1.6, -0.9, 0.8, -0.6, 0.5), dtype=np.float64)
    p6 = np.asarray(
        solve_elliptic_cone_block_subproblem(
            jnp.asarray(base6),
            jnp.asarray(b6_slide),
            jnp.asarray(mu6),
            jnp.asarray(0.2, dtype=jnp.float64),
            mask6,
            regularization=1.0e-12,
            iterations=18,
        ),
        dtype=np.float64,
    )
    _assert_elliptic_kkt(
        base6 + 1.0e-12 * np.eye(6, dtype=np.float64),
        b6_slide,
        mu6,
        0.2,
        p6,
        tol=1.0e-8,
    )
    # Deliberate-fault check: scaling friction impulse outside ellipsoid must fail oracle
    with pytest.raises(AssertionError):
        bad_p6 = p6.copy()
        bad_p6[1:] *= 1.15
        _assert_elliptic_kkt(
            base6 + 1.0e-12 * np.eye(6, dtype=np.float64),
            b6_slide,
            mu6,
            0.2,
            bad_p6,
            tol=1.0e-8,
        )


@pytest.mark.strict_jax
def test_condim6_si_unit_rescaling_invariance() -> None:
    """Scaling m -> 1000 mm and kg -> 1000 g preserves dimensionless CONDIM6 physics."""

    alpha = 1000.0  # length scale factor (m -> mm)
    beta = 1000.0  # mass scale factor (kg -> g)
    l_ref = 0.05
    W_base = np.asarray(
        (
            (1.8, 0.08, -0.05, 0.02, 0.01, -0.02),
            (0.08, 1.5, 0.04, -0.01, 0.02, 0.01),
            (-0.05, 0.04, 1.4, 0.01, -0.01, 0.02),
            (0.02, -0.01, 0.01, 40.0, 0.5, -0.3),
            (0.01, 0.02, -0.01, 0.5, 35.0, 0.2),
            (-0.02, 0.01, 0.02, -0.3, 0.2, 32.0),
        ),
        dtype=np.float64,
    )
    v_base = np.asarray(((-1.2, 1.4, -0.8, 6.0, -4.0, 3.0),), dtype=np.float64)
    layout = ContactBlockLayout(
        (int(ContactBlockLaw.COULOMB_SPATIAL),),
        (int(ContactBlockIdentity.CONTACT_ROUTE),),
        ((True,) * 6,),
        (0,),
        family_count=1,
    )
    base_program = _dense_program(
        W_base,
        v_base,
        layout=layout,
        policy=_policy(characteristic_length=l_ref),
        dynamic_friction=0.4,
        torsional_friction=0.06,
        rolling_friction=0.03,
        adhesion=0.1,
        program_id="condim6-si-base",
    )
    # Build rescaled Delassus W_scaled = diag(v_scale) W_base diag(p_scale^{-1})
    v_scale = np.asarray((alpha, alpha, alpha, 1.0, 1.0, 1.0), dtype=np.float64)
    p_scale = np.asarray(
        (
            beta * alpha,
            beta * alpha,
            beta * alpha,
            beta * alpha**2,
            beta * alpha**2,
            beta * alpha**2,
        ),
        dtype=np.float64,
    )
    W_scaled = (v_scale[:, None] * W_base) / p_scale[None, :]
    scaled_program = _dense_program(
        W_scaled,
        v_base * v_scale[None, :],
        layout=layout,
        policy=_policy(
            reference=alpha,
            impulse=1.0e-8 * beta * alpha,
            law=1.0e-8 * alpha,
            slip=1.0e-8 * alpha,
            work=1.0e-8 * beta * alpha**2,
            characteristic_length=l_ref * alpha,
        ),
        dynamic_friction=0.4,
        torsional_friction=0.06 * alpha,
        rolling_friction=0.03 * alpha,
        adhesion=0.1 * beta * alpha,
        program_id="condim6-si-scaled",
    )

    pgs_plan = MatrixFreePGSContactSolverPlan(
        maximum_iterations=200, tolerance=1.0e-6, regularization=0.0
    )
    res_base = solve_contact_pgs(base_program, solver=pgs_plan)
    res_scaled = solve_contact_pgs(scaled_program, solver=pgs_plan)

    assert bool(res_base.successful) and bool(res_scaled.successful)
    np.testing.assert_allclose(
        res_scaled.impulse[0], res_base.impulse[0] * p_scale, rtol=1.0e-8, atol=1.0e-9
    )
    # Dimensionless scaled impulse p / S scales uniformly by beta * alpha^2 across all 6 DOFs
    scaled_x_base = res_base.impulse / component_scales(base_program)
    scaled_x_rescaled = res_scaled.impulse / component_scales(scaled_program)
    np.testing.assert_allclose(
        scaled_x_rescaled, (beta * alpha**2) * scaled_x_base, rtol=1.0e-8, atol=1.0e-9
    )
    cert_base = res_base.evidence.certificate
    cert_scaled = res_scaled.evidence.certificate
    np.testing.assert_allclose(
        cert_scaled.law_slip_speed / cert_scaled.slip_speed_tolerance,
        cert_base.law_slip_speed / cert_base.slip_speed_tolerance,
        rtol=1.0e-7,
    )


@pytest.mark.strict_jax
def test_bilateral_and_box_block_subproblems_kkt() -> None:
    G = np.asarray(
        (
            (3.0, 0.4, -0.2, 0.1),
            (0.4, 2.2, 0.3, -0.1),
            (-0.2, 0.3, 1.8, 0.2),
            (0.1, -0.1, 0.2, 2.5),
        ),
        dtype=np.float64,
    )
    b = np.asarray((1.5, -2.0, 0.7, -3.1), dtype=np.float64)
    partial_mask = jnp.asarray((True, True, False, True), dtype=jnp.bool_)
    p_bil = np.asarray(
        solve_bilateral_block_subproblem(
            jnp.asarray(G), jnp.asarray(b), partial_mask, regularization=0.0
        ),
        dtype=np.float64,
    )
    assert p_bil[2] == 0.0
    active_idx = np.asarray((0, 1, 3))
    expected_bil = np.linalg.solve(G[np.ix_(active_idx, active_idx)], -b[active_idx])
    np.testing.assert_allclose(p_bil[active_idx], expected_bil, atol=1.0e-12)

    # Box QP with mixed lower, interior, upper, and one-sided infinite bounds
    lower = np.asarray((-0.2, -np.inf, -0.5, -1.0), dtype=np.float64)
    upper = np.asarray((0.5, 0.4, np.inf, 0.6), dtype=np.float64)
    p_box = np.asarray(
        solve_box_block_subproblem(
            jnp.asarray(G),
            jnp.asarray(b),
            jnp.asarray(lower),
            jnp.asarray(upper),
            jnp.ones((4,), dtype=jnp.bool_),
            regularization=0.0,
            iterations=20,
        ),
        dtype=np.float64,
    )
    _assert_box_kkt(G, b, lower, upper, p_box, tol=1.0e-10)
    # Width-1 exact box clipping
    p_box1 = np.asarray(
        solve_box_block_subproblem(
            jnp.asarray(((2.0,),), dtype=jnp.float64),
            jnp.asarray((-5.0,), dtype=jnp.float64),
            jnp.asarray((-1.0,), dtype=jnp.float64),
            jnp.asarray((1.5,), dtype=jnp.float64),
            jnp.asarray((True,), dtype=jnp.bool_),
            regularization=0.0,
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(p_box1, (1.5,), atol=1.0e-14)


@pytest.mark.strict_jax
def test_contact_block_preconditioner_plan_supports_width_6() -> None:
    plan6 = ContactBlockPreconditionerPlan(6, regularization=1.0e-10)
    assert plan6.solve_plan is None
    assert plan6.local_dimension == 6
    a = np.asarray(
        (
            (3.0, 0.2, 0.0, 0.1, 0.0, 0.0),
            (0.2, 2.5, 0.1, 0.0, 0.1, 0.0),
            (0.0, 0.1, 2.0, 0.0, 0.0, 0.1),
            (0.1, 0.0, 0.0, 1.8, 0.2, 0.0),
            (0.0, 0.1, 0.0, 0.2, 1.6, 0.1),
            (0.0, 0.0, 0.1, 0.0, 0.1, 1.5),
        ),
        dtype=np.float64,
    )
    blocks = jnp.stack((jnp.asarray(a), jnp.asarray(2.0 * a)))
    rhs = jnp.asarray(
        ((1.0, -2.0, 0.5, 0.3, -0.4, 0.8), (-0.5, 1.0, 2.0, -1.0, 0.2, 0.6)),
        dtype=jnp.float64,
    )
    res = apply_contact_block_preconditioner(plan6, blocks, rhs)
    assert bool(res.successful)
    expected0 = np.linalg.solve(a + 1.0e-10 * np.eye(6), np.asarray(rhs[0]))
    expected1 = np.linalg.solve(2.0 * a + 1.0e-10 * np.eye(6), np.asarray(rhs[1]))
    np.testing.assert_allclose(res.value[0], expected0, atol=1.0e-10)
    np.testing.assert_allclose(res.value[1], expected1, atol=1.0e-10)

    # Empty batch (0, 6, 6) succeeds cleanly
    empty_res = apply_contact_block_preconditioner(
        plan6,
        jnp.empty((0, 6, 6), dtype=jnp.float64),
        jnp.empty((0, 6), dtype=jnp.float64),
    )
    assert bool(empty_res.successful)
    assert empty_res.value.shape == (0, 6)


# ---------------------------------------------------------------------------
# 3. Matrix-Free Block-PGS, Factored Response, and Graph Coloring
# ---------------------------------------------------------------------------


class _SimpleFactoredStackResponse(AbstractFactoredContactResponse):
    """Factored ``W = J M^-1 J^T`` maintaining per-body velocity increments ``dv``."""

    jacobian: Array  # (contacts, width, dofs)
    inv_mass: Array  # (dofs,)
    source: AbstractVectorSpace = eqx.field(static=True)
    target: AbstractVectorSpace = eqx.field(static=True)
    properties: OperatorProperties = eqx.field(static=True)
    capabilities: OperatorCapabilities = eqx.field(static=True)
    batch_shape: tuple[int, ...] = eqx.field(static=True)
    operator_id: str = eqx.field(static=True)

    def __init__(self, jacobian: Array, inv_mass: Array, /) -> None:
        count, width, _ = jacobian.shape
        space = contact_cone_space(count, width, jacobian.dtype)
        self.jacobian = jacobian
        self.inv_mass = inv_mass
        self.source = DualSpace(space)
        self.target = space
        self.properties = OperatorProperties(
            self_adjoint=True, evidence={"self_adjoint": "construction"}
        )
        self.capabilities = OperatorCapabilities(
            transpose=True, adjoint=True, materialize=True
        )
        self.batch_shape = ()
        self.operator_id = "test-factored-stack-response"

    def mv(self, vector: PyTree[Any], /) -> Array:
        imp = jnp.asarray(vector, dtype=self.jacobian.dtype)
        gen = jnp.einsum("cwd,cw->d", self.jacobian, imp)
        dv = self.inv_mass * gen
        return jnp.einsum("cwd,d->cw", self.jacobian, dv)

    def transpose_mv(self, vector: PyTree[Any], /) -> Array:
        return self.mv(vector)

    def adjoint_mv(self, vector: PyTree[Any], /) -> Array:
        return self.mv(vector)

    def _materialize(self, /) -> Array:
        count, width, dofs = self.jacobian.shape
        flat_j = self.jacobian.reshape((count * width, dofs))
        return (flat_j * self.inv_mass[None, :]) @ flat_j.T

    def diagonal_blocks(self, /) -> Array:
        scaled = self.jacobian * self.inv_mass[None, None, :]
        return jnp.einsum("cid,cjd->cij", scaled, self.jacobian)

    def initial_state(self, impulse: Array, /) -> Array:
        gen = jnp.einsum("cwd,cw->d", self.jacobian, impulse)
        return self.inv_mass * gen

    def block_velocity(self, state: PyTree[Array], block_index: Array, /) -> Array:
        dv = jnp.asarray(state, dtype=self.jacobian.dtype)
        return self.jacobian[block_index] @ dv

    def update_state(
        self,
        state: PyTree[Array],
        block_index: Array,
        impulse_delta: Array,
        /,
    ) -> Array:
        dv = jnp.asarray(state, dtype=self.jacobian.dtype)
        gen_delta = self.jacobian[block_index].T @ impulse_delta
        return dv + self.inv_mass * gen_delta


def _stack_jacobian_and_mass() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """3-body vertical stack on static ground (body 0) with 3 contacts (width 3)."""

    # Mobile bodies 1, 2, 3 -> 9 translational DOFs (3 per body), static body 0
    inv_mass = np.asarray(
        (1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25), dtype=np.float64
    )
    J = np.zeros((3, 3, 9), dtype=np.float64)
    # Contact 0: body 1 vs static ground 0
    J[0, :, 0:3] = np.eye(3, dtype=np.float64)
    # Contact 1: body 2 vs body 1
    J[1, :, 3:6] = np.eye(3, dtype=np.float64)
    J[1, :, 0:3] = -np.eye(3, dtype=np.float64)
    # Contact 2: body 3 vs body 2
    J[2, :, 6:9] = np.eye(3, dtype=np.float64)
    J[2, :, 3:6] = -np.eye(3, dtype=np.float64)
    J_flat = J.reshape((9, 9))
    W = J_flat @ np.diag(inv_mass) @ J_flat.T
    left = np.asarray((1, 2, 3), dtype=np.int64)
    right = np.asarray((0, 1, 2), dtype=np.int64)
    return J, inv_mass, W, np.stack((left, right), axis=-1)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "sweep_order",
    (
        pytest.param("gauss-seidel", id="gauss-seidel"),
        pytest.param("symmetric-gauss-seidel", id="symmetric-gauss-seidel"),
        pytest.param("colored", id="colored"),
    ),
)
def test_pgs_sweep_orders_and_factored_response_match_reference(
    sweep_order: PGSSweepOrder,
) -> None:
    J, inv_mass, W, pairs = _stack_jacobian_and_mass()
    free = np.asarray(
        ((-1.2, 0.2, -0.1), (-0.8, 1.5, -0.3), (-0.5, -0.2, 0.1)),
        dtype=np.float64,
    )
    dense_prog = _dense_program(
        W,
        free,
        dynamic_friction=(0.35, 0.25, 0.4),
        static_friction=(0.55, 0.25, 0.6),
        program_id=f"stack-pgs-{sweep_order}",
    )
    coloring = ContactColoringPlan.from_body_pairs(
        pairs[:, 0], pairs[:, 1], np.ones((3,), dtype=np.bool_), static_body_ids=(0,)
    )
    ref_cone = solve_contact_cone(dense_prog, solver=_REF_SOLVER)
    assert bool(ref_cone.successful)

    pgs_plan = MatrixFreePGSContactSolverPlan(
        maximum_iterations=600,
        tolerance=1.0e-10,
        sweep_order=sweep_order,
        regularization=0.0,
    )
    dense_pgs = solve_contact_pgs(dense_prog, solver=pgs_plan, coloring=coloring)
    assert bool(dense_pgs.successful)
    assert bool(contact_cone_result_is_certified(dense_prog, dense_pgs))
    np.testing.assert_allclose(dense_pgs.impulse, ref_cone.impulse, atol=1.0e-8)

    factored_op = _SimpleFactoredStackResponse(jnp.asarray(J), jnp.asarray(inv_mass))
    factored_prog = eqx.tree_at(lambda p: p.response, dense_prog, factored_op)
    factored_pgs = solve_contact_pgs(factored_prog, solver=pgs_plan, coloring=coloring)
    assert bool(factored_pgs.successful)
    np.testing.assert_allclose(factored_pgs.impulse, ref_cone.impulse, atol=1.0e-8)


@pytest.mark.strict_jax
def test_pgs_parity_on_clustered_patch_and_mixed_laws_program() -> None:
    # Clustered 4-contact patch on one rigid body (strongly coupled 12x12 Delassus)
    rng = np.random.default_rng(17)
    A = rng.normal(size=(12, 12))
    W_patch = A.T @ A / 12.0 + 0.5 * np.eye(12, dtype=np.float64)
    free_patch = np.asarray(
        (
            (-1.0, 0.3, -0.1),
            (-0.9, 1.4, 0.2),
            (-1.1, -0.2, 0.15),
            (-0.7, 0.8, -0.9),
        ),
        dtype=np.float64,
    )
    patch_prog = _dense_program(
        W_patch,
        free_patch,
        dynamic_friction=0.35,
        program_id="clustered-patch",
    )
    ref_ss = solve_contact_semismooth(
        patch_prog,
        solver=SemismoothContactSolverPlan(maximum_iterations=80, tolerance=1.0e-11),
    )
    pgs_res = solve_contact_pgs(
        patch_prog,
        solver=MatrixFreePGSContactSolverPlan(
            maximum_iterations=800,
            tolerance=1.0e-11,
            sweep_order="symmetric-gauss-seidel",
        ),
    )
    assert bool(ref_ss.successful) and bool(pgs_res.successful)
    np.testing.assert_allclose(pgs_res.impulse, ref_ss.impulse, atol=1.0e-7)

    # Mixed COULOMB + NORMAL_ONLY + BILATERAL + BOX coupled program (4 blocks x width 3)
    B = rng.normal(size=(12, 12))
    W_mixed = B.T @ B / 20.0 + 1.2 * np.eye(12, dtype=np.float64)
    layout = ContactBlockLayout(
        (
            int(ContactBlockLaw.COULOMB),
            int(ContactBlockLaw.NORMAL_ONLY),
            int(ContactBlockLaw.BILATERAL),
            int(ContactBlockLaw.BOX),
        ),
        (
            int(ContactBlockIdentity.CONTACT_ROUTE),
            int(ContactBlockIdentity.JOINT_STOP),
            int(ContactBlockIdentity.BILATERAL_CONSTRAINT),
            int(ContactBlockIdentity.JOINT_DRIVE),
        ),
        (
            (True, True, True),
            (True, False, False),
            (True, True, False),
            (True, True, True),
        ),
        (0, 0, 0, 0),
        family_count=1,
    )
    free_mixed = np.asarray(
        (
            (-1.2, 0.9, -0.4),
            (-0.8, 0.0, 0.0),
            (0.6, -0.5, 0.0),
            (1.5, -0.2, -1.8),
        ),
        dtype=np.float64,
    )
    box_lo = np.full((4, 3), -np.inf, dtype=np.float64)
    box_hi = np.full((4, 3), np.inf, dtype=np.float64)
    box_lo[3] = (-0.5, -0.8, -0.4)
    box_hi[3] = (0.5, 0.8, 0.4)
    mixed_prog = _dense_program(
        W_mixed,
        free_mixed,
        layout=layout,
        dynamic_friction=(0.3, 0.0, 0.0, 0.0),
        box_lower=box_lo,
        box_upper=box_hi,
        program_id="mixed-four-laws",
    )
    ref_mixed = solve_contact_cone(mixed_prog, solver=_REF_SOLVER)
    pgs_mixed = solve_contact_pgs(
        mixed_prog,
        solver=MatrixFreePGSContactSolverPlan(maximum_iterations=800, tolerance=1.0e-11),
    )
    assert bool(ref_mixed.successful) and bool(pgs_mixed.successful)
    np.testing.assert_allclose(pgs_mixed.impulse, ref_mixed.impulse, atol=1.0e-7)
    assert int(pgs_mixed.branch[1]) == int(ContactConeBranch.NORMAL_ACTIVE)
    assert int(pgs_mixed.branch[2]) == int(ContactConeBranch.BILATERAL_ACTIVE)
    assert pgs_mixed.impulse[1, 1] == 0.0 and pgs_mixed.impulse[1, 2] == 0.0
    assert pgs_mixed.impulse[2, 2] == 0.0


@pytest.mark.strict_jax
def test_contact_coloring_plan_invariants_determinism_and_static_bodies() -> None:
    # 5 mobile bodies (1..5) touching static ground (0) -> 0 conflicts -> 1 color!
    ground_plan = ContactColoringPlan.from_body_pairs(
        (1, 2, 3, 4, 5),
        (0, 0, 0, 0, 0),
        (True,) * 5,
        static_body_ids=(0,),
    )
    assert ground_plan.color_count == 1
    np.testing.assert_array_equal(ground_plan.block_order, np.arange(5, dtype=np.int32))

    # Chain + triangle with invalid entries: verify zero conflicts per color & determinism
    left = np.asarray((1, 2, 3, 1, 2, 4, 5), dtype=np.int64)
    right = np.asarray((2, 3, 1, 0, 4, 5, 0), dtype=np.int64)
    valid = np.asarray((True, True, True, True, True, False, True), dtype=np.bool_)
    plan_a = ContactColoringPlan.from_body_pairs(left, right, valid, static_body_ids=(0,))
    plan_b = ContactColoringPlan.from_body_pairs(left, right, valid, static_body_ids=(0,))
    assert plan_a.coloring_id == plan_b.coloring_id
    np.testing.assert_array_equal(plan_a.block_order, plan_b.block_order)
    order = np.asarray(plan_a.block_order, dtype=np.int32)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(left), dtype=np.int32))
    for c in range(plan_a.color_count):
        start, stop = plan_a.color_offsets[c], plan_a.color_offsets[c + 1]
        seen_bodies: set[int] = set()
        for idx in order[start:stop]:
            if not valid[idx]:
                continue
            for bid in (int(left[idx]), int(right[idx])):
                if bid > 0:
                    assert bid not in seen_bodies
                    seen_bodies.add(bid)

    # Empty & all-invalid handling
    empty = ContactColoringPlan.from_body_pairs(
        np.empty((0,), dtype=np.int64),
        np.empty((0,), dtype=np.int64),
        np.empty((0,), dtype=np.bool_),
    )
    assert empty.color_count == 0
    assert empty.block_order.shape == (0,)
    all_invalid = ContactColoringPlan.from_body_pairs(
        (1, 1, 1), (2, 2, 2), (False, False, False)
    )
    assert all_invalid.color_count == 1
    np.testing.assert_array_equal(
        np.sort(np.asarray(all_invalid.block_order)), np.arange(3, dtype=np.int32)
    )


# ---------------------------------------------------------------------------
# 4. Adaptive Restart SAP & Primal-Dual
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_adaptive_restart_sap_converges_faster_on_high_mass_ratio_stack() -> None:
    # Heavy body (m=5, inv_m=0.2) resting on light body (m=0.5, inv_m=2.0) on ground
    inv_mass = np.asarray((2.0, 2.0, 2.0, 0.2, 0.2, 0.2), dtype=np.float64)
    J = np.zeros((2, 3, 6), dtype=np.float64)
    J[0, :, 0:3] = np.eye(3, dtype=np.float64)
    J[1, :, 3:6] = np.eye(3, dtype=np.float64)
    J[1, :, 0:3] = -np.eye(3, dtype=np.float64)
    J_flat = J.reshape((6, 6))
    W = J_flat @ np.diag(inv_mass) @ J_flat.T
    free = np.asarray(((-1.0, 0.8, -0.3), (-0.4, -0.6, 0.2)), dtype=np.float64)
    program = _dense_program(
        W,
        free,
        dynamic_friction=(0.3, 0.4),
        program_id="high-mass-ratio-sap",
    )
    none_res = solve_contact_sap(
        program,
        solver=SAPContactSolverPlan(
            maximum_iterations=2500, tolerance=1.0e-10, restart="none"
        ),
    )
    grad_res = solve_contact_sap(
        program,
        solver=SAPContactSolverPlan(
            maximum_iterations=2500, tolerance=1.0e-10, restart="gradient-adaptive"
        ),
    )
    cos_res = solve_contact_sap(
        program,
        solver=SAPContactSolverPlan(
            maximum_iterations=2500, tolerance=1.0e-10, restart="cosine-damped"
        ),
    )
    assert bool(none_res.successful)
    assert bool(grad_res.successful)
    assert bool(cos_res.successful)
    assert bool(contact_cone_result_is_certified(program, grad_res))
    assert bool(contact_cone_result_is_certified(program, cos_res))
    np.testing.assert_allclose(grad_res.impulse, none_res.impulse, atol=1.0e-7)
    np.testing.assert_allclose(cos_res.impulse, none_res.impulse, atol=1.0e-7)
    assert int(grad_res.evidence.iterations) < int(none_res.evidence.iterations)
    assert int(cos_res.evidence.iterations) < int(none_res.evidence.iterations)


@pytest.mark.strict_jax
def test_primal_dual_supports_adhesion_and_box_and_refuses_unsupported_laws() -> None:
    layout = ContactBlockLayout(
        (int(ContactBlockLaw.COULOMB), int(ContactBlockLaw.BOX)),
        (
            int(ContactBlockIdentity.CONTACT_ROUTE),
            int(ContactBlockIdentity.JOINT_DRIVE),
        ),
        ((True, True), (True, True)),
        (0, 0),
        family_count=1,
    )
    W = np.asarray(
        (
            (2.0, 0.1, 0.2, 0.0),
            (0.1, 1.5, 0.0, 0.1),
            (0.2, 0.0, 1.8, 0.15),
            (0.0, 0.1, 0.15, 1.4),
        ),
        dtype=np.float64,
    )
    # Sticking Coulomb with positive adhesion coupled to an active lower-pinned BOX block
    free = np.asarray(((-0.8, 0.15), (1.2, -0.3)), dtype=np.float64)
    box_lo = np.asarray(((-np.inf, -np.inf), (-0.4, -0.5)), dtype=np.float64)
    box_hi = np.asarray(((np.inf, np.inf), (0.6, 0.5)), dtype=np.float64)
    program = _dense_program(
        W,
        free,
        layout=layout,
        policy=_policy(impulse=1.0e-4, law=1.0e-4, slip=1.0e-4, work=1.0e-4),
        dynamic_friction=(0.4, 0.0),
        adhesion=(0.3, 0.0),
        box_lower=box_lo,
        box_upper=box_hi,
        program_id="primal-dual-adhesion-box",
    )
    ref = solve_contact_cone(program, solver=_REF_SOLVER)
    pd = solve_contact_primal_dual(
        program,
        solver=PrimalDualContactSolverPlan(outer_iterations=8, tolerance=1.0e-6),
    )
    assert bool(ref.successful) and bool(pd.successful)
    np.testing.assert_allclose(pd.impulse, ref.impulse, atol=1.0e-4)

    # Fail closed on BILATERAL, COULOMB_TORSIONAL, and COULOMB_SPATIAL
    for bad_law, width in (
        (ContactBlockLaw.BILATERAL, 2),
        (ContactBlockLaw.COULOMB_TORSIONAL, 4),
        (ContactBlockLaw.COULOMB_SPATIAL, 6),
    ):
        bad_layout = ContactBlockLayout(
            (int(bad_law),),
            (int(ContactBlockIdentity.CONTACT_ROUTE),),
            ((True,) * width,),
            (0,),
            family_count=1,
        )
        bad_prog = _dense_program(
            np.eye(width, dtype=np.float64),
            np.full((1, width), -0.5, dtype=np.float64),
            layout=bad_layout,
            dynamic_friction=0.3,
            torsional_friction=0.1,
            rolling_friction=0.05,
            program_id=f"pd-refuse-{bad_law.name.lower()}",
        )
        refused = solve_contact_primal_dual(bad_prog)
        assert not bool(refused.successful)
        np.testing.assert_array_equal(refused.impulse, 0.0)


# ---------------------------------------------------------------------------
# 5. Gap-gated Kelvin-Voigt compliance
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_kelvin_voigt_contact_compliance_gap_gating_and_hard_limit() -> None:
    h = 0.01
    k = 1.0e4
    c = 1.0e5

    # Open gap with large damping -> c_eff == 0 (zero suction!)
    comp_open, bias_open = kelvin_voigt_contact_compliance(0.05, k, c, h)
    np.testing.assert_allclose(comp_open, 1.0 / (h * h * k), rtol=1.0e-12)
    np.testing.assert_allclose(bias_open, 0.05 / h, rtol=1.0e-12)
    # Solve open-gap contact with receding velocity -> strictly zero impulse (no suction)
    open_prog = _dense_program(
        np.eye(1, dtype=np.float64),
        np.asarray(((0.2,),), dtype=np.float64),
        compliance=jnp.asarray(((comp_open,),)),
        normal_bias=jnp.asarray((bias_open,)),
        program_id="kv-open-no-suction",
    )
    open_res = solve_contact_cone(open_prog, solver=_REF_SOLVER)
    assert bool(open_res.successful)
    np.testing.assert_array_equal(open_res.impulse, 0.0)

    # Closed / penetrating gap -> exact implicit Kelvin-Voigt spring-dashpot
    gap = -0.02
    comp_closed, bias_closed = kelvin_voigt_contact_compliance(gap, k, c, h)
    expected_comp = 1.0 / (h * (h * k + c))
    expected_bias = (k / (h * k + c)) * gap
    np.testing.assert_allclose(comp_closed, expected_comp, rtol=1.0e-12)
    np.testing.assert_allclose(bias_closed, expected_bias, rtol=1.0e-12)
    # Verify exact implicit force relation: p / h = -k (gap + h v_post) - c v_post
    closed_prog = _dense_program(
        np.asarray(((0.5,),), dtype=np.float64),
        np.asarray(((-0.3,),), dtype=np.float64),
        compliance=jnp.asarray(((comp_closed,),)),
        normal_bias=jnp.asarray((bias_closed,)),
        program_id="kv-closed-implicit",
    )
    closed_res = solve_contact_cone(closed_prog, solver=_REF_SOLVER)
    assert bool(closed_res.successful)
    v_post = float(closed_res.post_relative_velocity[0, 0])
    force = float(closed_res.impulse[0, 0]) / h
    expected_force = -k * (gap + h * v_post) - c * v_post
    np.testing.assert_allclose(force, expected_force, rtol=1.0e-9)

    # Hard contact limit (k = c = 0) -> C_n = 0, b_n = gap / h
    comp_hard, bias_hard = kelvin_voigt_contact_compliance(
        jnp.asarray((-0.01, 0.02), dtype=jnp.float64),
        0.0,
        0.0,
        h,
        active_mask=jnp.asarray((True, False), dtype=jnp.bool_),
    )
    np.testing.assert_array_equal(comp_hard, (0.0, 0.0))
    np.testing.assert_allclose(bias_hard, (-0.01 / h, 0.0), atol=1.0e-14)


# ---------------------------------------------------------------------------
# 6. Articulated contact dispatch, mixed operator generalization, _impact guard
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_build_mixed_contact_velocity_operator_arbitrary_width_and_extras() -> None:
    tangent = ArraySpace((4,), dtype=jnp.float64)
    c_mat = jnp.asarray(
        (
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
        ),
        dtype=jnp.float64,
    )
    s_mat = jnp.asarray(((0.0, 0.0, 0.0, 1.0),), dtype=jnp.float64)
    extra_mat = jnp.asarray(
        (
            (0.5, -0.5, 0.0, 0.0),
            (0.0, 0.0, 0.5, 0.5),
            (1.0, 0.0, 0.0, -1.0),
            (0.0, 1.0, -1.0, 0.0),
        ),
        dtype=jnp.float64,
    )
    contact_op = FunctionLinearOperator(
        lambda v: (c_mat @ v).reshape((1, 3)),
        source=tangent,
        target=ArraySpace((1, 3), dtype=jnp.float64),
        transpose_action=lambda p: c_mat.T @ p.reshape((3,)),
        operator_id="mixed-test-contact",
    )
    stop_op = DenseLinearOperator(
        s_mat,
        source=tangent,
        target=ArraySpace((1,), dtype=jnp.float64),
        operator_id="mixed-test-stop",
    )
    extra_op = FunctionLinearOperator(
        lambda v: (extra_mat @ v).reshape((1, 4)),
        source=tangent,
        target=ArraySpace((1, 4), dtype=jnp.float64),
        transpose_action=lambda p: extra_mat.T @ p.reshape((4,)),
        operator_id="mixed-test-extra",
    )
    mixed = build_mixed_contact_velocity_operator(
        contact_op, stop_op, width=6, extra_operators=((extra_op, 4),)
    )
    assert isinstance(mixed.target, ArraySpace)
    assert mixed.target.shape == (3, 6)
    vel = jnp.asarray((1.0, -2.0, 0.5, 1.5), dtype=jnp.float64)
    imp = jnp.arange(18, dtype=jnp.float64).reshape((3, 6)) * 0.1
    duality = contact_duality_evidence(mixed, vel, imp)
    assert bool(duality.valid)
    out = mixed.mv(vel)
    np.testing.assert_array_equal(out[0, 3:], 0.0)
    np.testing.assert_array_equal(out[1, 1:], 0.0)
    np.testing.assert_array_equal(out[2, 4:], 0.0)
    with pytest.raises(ValueError, match="1..6"):
        build_mixed_contact_velocity_operator(contact_op, stop_op, width=7)


@pytest.mark.strict_jax
def test_articulated_contact_pgs_dispatch_and_impact_width_guard() -> None:
    import phydrax as phx

    robot_plan = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((0,), dtype=jnp.int64),
        ambient_dimension=2,
        allow_isolated_vertices=True,
        participant_ids=0,
        body_ids=0,
        material_ids=0,
        pair_policy=phx.discretization.ContactPairPolicy(
            1, allowed_participant_pairs=jnp.asarray(((0, 1),), dtype=jnp.int64)
        ),
    )
    ground_plan = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((1, 2), dtype=jnp.int64),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
        participant_ids=1,
        body_ids=1,
        material_ids=0,
        static_mask=True,
        pair_policy=phx.discretization.ContactPairPolicy(
            2, allowed_participant_pairs=jnp.asarray(((0, 1),), dtype=jnp.int64)
        ),
    )
    cfg_space = ArraySpace((1,), dtype=np.float64)
    tan_space = ArraySpace((2,), dtype=np.float64)
    participant = phx.applications.contact.make_articulated_contact_participant(
        robot_plan,
        cfg_space,
        lambda q: jnp.stack((jnp.asarray(0.0, dtype=q.dtype), q[0]))[None, :],
        tangent_space=tan_space,
        velocity_action=lambda _q, v: jnp.stack((jnp.asarray(0.0, dtype=v.dtype), v[0]))[
            None, :
        ],
        effort_pullback_action=lambda _q, f: jnp.asarray((f[0, 1], 0.0), dtype=f.dtype),
        participant_id="pgs-articulated-robot",
    )
    ground_space = ArraySpace((0,), dtype=np.float64)
    ground = phx.discretization.FunctionContactParticipant(
        ground_plan,
        ground_space,
        lambda s: jnp.asarray(((-1.0, 0.0), (1.0, 0.0)), dtype=s.dtype),
        tangent_space=ground_space,
        participant_id="pgs-articulated-ground",
    )
    cfg = jnp.asarray((0.05,), dtype=jnp.float64)
    free = jnp.asarray((-1.0, 0.25), dtype=jnp.float64)
    scene = phx.discretization.ContactParticipantScene((participant, ground))
    g_state = ground_space.zeros()
    world_pos = scene.positions((cfg, g_state))
    world_vel = scene.velocities((cfg, g_state), (free, g_state))
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=1,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
    )
    kinematics = phx.discretization.evaluate_contact_kinematics(
        scene,
        search.build(scene, world_pos),
        world_pos,
        world_vel,
        0.01,
        rest_positions=world_pos,
        activation_distance=0.1,
    )
    materials = phx.applications.contact.ContactMaterialPairTable.uniform(
        normal_stiffness=1.0,
        static_friction=0.3,
        dynamic_friction=0.3,
        restitution=0.0,
    )
    inv_mass = DenseLinearOperator(
        jnp.asarray(((0.5, 0.0), (0.0, 0.5)), dtype=jnp.float64),
        source=DualSpace(tan_space),
        target=tan_space,
    )
    prepared = prepare_articulated_contact(
        participant,
        cfg,
        free,
        kinematics,
        materials,
        inv_mass,
        certificate=_policy(),
    )
    res_pg = solve_articulated_contact(prepared)
    res_pgs = solve_articulated_contact(
        prepared, solver=MatrixFreePGSContactSolverPlan(tolerance=1.0e-11)
    )
    assert bool(res_pg.evidence.successful) and bool(res_pgs.evidence.successful)
    np.testing.assert_allclose(res_pgs.impulse, res_pg.impulse, atol=1.0e-10)
    np.testing.assert_allclose(res_pgs.post_velocity, res_pg.post_velocity, atol=1.0e-10)

    # assemble_contact_impulses refuses CONDIM4 / CONDIM6 impulses cleanly
    for bad_width, bad_law in (
        (4, ContactBlockLaw.COULOMB_TORSIONAL),
        (6, ContactBlockLaw.COULOMB_SPATIAL),
    ):
        bad_layout = ContactBlockLayout(
            (int(bad_law),),
            (int(ContactBlockIdentity.CONTACT_ROUTE),),
            ((True,) * bad_width,),
            (0,),
            family_count=1,
        )
        bad_prog = ContactConeProgram(
            local_block_contact_response(
                jnp.eye(bad_width, dtype=jnp.float64)[None, :, :]
            ),
            jnp.full((1, bad_width), -0.5, dtype=jnp.float64),
            0.0,
            0.3,
            jnp.asarray((0,), dtype=jnp.int64),
            jnp.asarray((True,)),
            bad_layout,
            _policy(),
            f"impact-guard-width-{bad_width}",
            torsional_friction=0.05,
            rolling_friction=0.02,
        )
        bad_cone_res = solve_contact_pgs(bad_prog)
        with pytest.raises(ValueError, match="translational impulse width"):
            assemble_contact_impulses(kinematics, bad_cone_res, world_pos, 0.01)


@pytest.mark.strict_jax
def test_apply_articulated_contact_impulse_uses_component_velocity_tolerances() -> None:
    """CONDIM4 angular velocity check uses ``slip_speed_tolerance / characteristic_length``."""

    tangent = ArraySpace((4,), dtype=jnp.float64)
    vel_op = FunctionLinearOperator(
        lambda v: v[None, :],
        source=tangent,
        target=ArraySpace((1, 4), dtype=jnp.float64),
        transpose_action=lambda p: p[0],
        operator_id="condim4-vel-op",
    )
    inv_mass = DenseLinearOperator(
        jnp.eye(4, dtype=jnp.float64),
        source=DualSpace(tangent),
        target=tangent,
        operator_id="condim4-inv-mass",
    )
    layout = ContactBlockLayout(
        (int(ContactBlockLaw.COULOMB_TORSIONAL),),
        (int(ContactBlockIdentity.CONTACT_ROUTE),),
        ((True, True, True, True),),
        (0,),
        family_count=1,
    )
    policy = _policy(
        characteristic_length=0.01,
        impulse=1.0e-8,
        law=1.0e-8,
        slip=1.0e-8,
        work=1.0e-8,
    )
    free = jnp.asarray((-1.0, 0.2, -0.1, 0.5), dtype=jnp.float64)
    program = ContactConeProgram(
        build_delassus_operator(vel_op, inv_mass),
        free[None, :],
        0.0,
        0.4,
        jnp.asarray((0,), dtype=jnp.int64),
        jnp.asarray((True,)),
        layout,
        policy,
        "condim4-articulated-tol",
        torsional_friction=0.05,
    )
    cone_res = solve_contact_pgs(
        program, solver=MatrixFreePGSContactSolverPlan(tolerance=1.0e-10)
    )
    assert bool(cone_res.successful)
    from phydrax.applications.contact._articulated import (
        ArticulatedContactPreparationEvidence,
        PreparedArticulatedContact,
    )

    prep_ev = ArticulatedContactPreparationEvidence(
        kinematics_successful=jnp.asarray(True),
        participant_routes_complete=jnp.asarray(True),
        material_law_complete=jnp.asarray(True),
        velocity_residual=jnp.asarray(0.0, dtype=jnp.float64),
        velocity_scale=jnp.asarray(1.0, dtype=jnp.float64),
        velocity_consistent=jnp.asarray(True),
        mass_successful=jnp.asarray(True),
        response_probe_adjoint_residual=jnp.asarray(0.0, dtype=jnp.float64),
        response_probe_scale=jnp.asarray(1.0, dtype=jnp.float64),
        response_probe_adjoint_consistent=jnp.asarray(True),
        response_probe_nonnegative=jnp.asarray(True),
        finite=jnp.asarray(True),
        successful=jnp.asarray(True),
        participant_id="synthetic-condim4",
        kinematics_id="synthetic-kin",
        mass_hypothesis="explicit-dense-matrix",
    )
    prepared = PreparedArticulatedContact(
        vel_op, inv_mass, program, free, prep_ev, "synthetic-condim4-prepared"
    )
    applied = apply_articulated_contact_impulse(prepared, cone_res)
    assert bool(applied.evidence.successful)
    # Angular discrepancy 5e-7 rad/s exceeds slip_tol (1e-8) but is below slip_tol / L_ref (1e-6)
    perturbed_post = cone_res.post_relative_velocity.at[0, 3].add(5.0e-7)
    perturbed_res = eqx.tree_at(
        lambda r: r.post_relative_velocity, cone_res, perturbed_post
    )
    applied_ang = apply_articulated_contact_impulse(prepared, perturbed_res)
    assert bool(applied_ang.evidence.physical_velocity_valid)
    assert bool(applied_ang.evidence.successful)
    cert = certify_contact_cone_impulse(program, applied.impulse)
    assert bool(cert.successful)


# ---------------------------------------------------------------------------
# 7. Audit regression suite (C4, C5, M5, H6, H1, H8, H9, H5, M3, L3)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_pgs_proximal_regularization_has_zero_fixed_point_bias() -> None:
    """Proximal PGS regularization stabilizes updates without biasing fixed points (C4)."""

    # Dense coupled 2-contact Coulomb system + factored response + block-diagonal path
    inv_mass = jnp.asarray((1.0, 1.0, 1.0, 0.5, 0.5, 0.5), dtype=jnp.float64)
    J = np.zeros((2, 3, 6), dtype=np.float64)
    J[0, :, 0:3] = np.eye(3, dtype=np.float64)
    J[1, :, 3:6] = np.eye(3, dtype=np.float64)
    J[1, :, 0:3] = -np.eye(3, dtype=np.float64)
    J_jax = jnp.asarray(J, dtype=jnp.float64)
    W_dense = (J.reshape((6, 6)) * np.asarray(inv_mass)[None, :]) @ J.reshape((6, 6)).T
    free = np.asarray(((-1.2, 0.9, -0.4), (-0.7, -0.5, 0.3)), dtype=np.float64)

    dense_program = _dense_program(
        W_dense,
        free,
        dynamic_friction=(0.35, 0.45),
        program_id="pgs-proximal-dense",
    )
    ref = solve_contact_cone(dense_program, solver=_REF_SOLVER)
    assert bool(ref.successful)

    # Large proximal regularization (0.5) must converge to the exact unregularized fixed point
    dense_reg = solve_contact_pgs(
        dense_program,
        solver=MatrixFreePGSContactSolverPlan(
            maximum_iterations=600,
            tolerance=1.0e-11,
            regularization=0.5,
            sweep_order="symmetric-gauss-seidel",
        ),
    )
    assert bool(dense_reg.successful)
    assert bool(contact_cone_result_is_certified(dense_program, dense_reg))
    np.testing.assert_allclose(dense_reg.impulse, ref.impulse, atol=1.0e-8)

    # Factored response with colored sweep and large proximal regularization
    factored_op = _SimpleFactoredStackResponse(J_jax, inv_mass)
    coloring = ContactColoringPlan.from_body_pairs((1, 1), (0, 2), (True, True))
    factored_program = ContactConeProgram(
        factored_op,
        jnp.asarray(free, dtype=jnp.float64),
        0.0,
        jnp.asarray((0.35, 0.45), dtype=jnp.float64),
        jnp.asarray((0, 1), dtype=jnp.int64),
        jnp.asarray((True, True), dtype=jnp.bool_),
        dense_program.layout,
        dense_program.certificate,
        "pgs-proximal-factored",
    )
    factored_reg = solve_contact_pgs(
        factored_program,
        solver=MatrixFreePGSContactSolverPlan(
            maximum_iterations=600,
            tolerance=1.0e-11,
            regularization=0.5,
            sweep_order="colored",
        ),
        coloring=coloring,
    )
    assert bool(factored_reg.successful)
    np.testing.assert_allclose(factored_reg.impulse, ref.impulse, atol=1.0e-8)

    # Block-diagonal response path with large proximal regularization
    diag_blocks = jnp.stack(
        (
            jnp.asarray(
                ((2.0, 0.1, -0.05), (0.1, 1.5, 0.08), (-0.05, 0.08, 1.3)),
                dtype=jnp.float64,
            ),
            jnp.asarray(
                ((1.8, -0.05, 0.04), (-0.05, 1.2, 0.02), (0.04, 0.02, 1.1)),
                dtype=jnp.float64,
            ),
        )
    )
    local_prog = ContactConeProgram(
        local_block_contact_response(diag_blocks),
        jnp.asarray(free, dtype=jnp.float64),
        0.0,
        jnp.asarray((0.35, 0.45), dtype=jnp.float64),
        jnp.asarray((0, 1), dtype=jnp.int64),
        jnp.asarray((True, True), dtype=jnp.bool_),
        dense_program.layout,
        dense_program.certificate,
        "pgs-proximal-local",
    )
    local_ref = solve_contact_pgs(
        local_prog,
        solver=MatrixFreePGSContactSolverPlan(
            maximum_iterations=200, tolerance=1.0e-12, regularization=0.0
        ),
    )
    local_reg = solve_contact_pgs(
        local_prog,
        solver=MatrixFreePGSContactSolverPlan(
            maximum_iterations=400, tolerance=1.0e-11, regularization=0.5
        ),
    )
    assert bool(local_ref.successful) and bool(local_reg.successful)
    np.testing.assert_allclose(local_reg.impulse, local_ref.impulse, atol=1.0e-8)


@pytest.mark.strict_jax
def test_local_subproblem_gradients_finite_at_degenerate_points_and_zero_diag_box() -> (
    None
):
    """Subproblem AD has zero NaNs at b=0/separating/sticking/diagonal G; zero-diag box safe (C5, M5)."""

    # 1. 2D disk: diagonal G, isotropic G, b = 0, and r = 0
    for g2 in (
        jnp.asarray(((2.0, 0.0), (0.0, 2.0)), dtype=jnp.float64),
        jnp.asarray(((1.5, 0.0), (0.0, 3.0)), dtype=jnp.float64),
    ):
        for b2 in (
            jnp.asarray((0.0, 0.0), dtype=jnp.float64),
            jnp.asarray((0.3, 0.0), dtype=jnp.float64),
            jnp.asarray((2.5, -1.5), dtype=jnp.float64),
        ):
            for r in (0.0, 0.5):
                g_grad, b_grad = jax.grad(
                    lambda g_val, b_val: jnp.sum(
                        solve_coulomb_2d_disk_subproblem(
                            g_val,
                            b_val,
                            jnp.asarray(r, dtype=jnp.float64),
                            regularization=0.0,
                        )
                    ),
                    argnums=(0, 1),
                )(g2, b2)
                assert bool(jnp.all(jnp.isfinite(g_grad)))
                assert bool(jnp.all(jnp.isfinite(b_grad)))

    # 2. 3D Coulomb block: b = 0, separating, sticking, sliding on diagonal G
    g3_diag = jnp.diag(jnp.asarray((2.0, 1.5, 1.5), dtype=jnp.float64))
    for b3 in (
        jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
        jnp.asarray((0.8, 0.0, 0.0), dtype=jnp.float64),  # separating
        jnp.asarray((-1.0, 0.05, 0.0), dtype=jnp.float64),  # sticking
        jnp.asarray((-1.0, 2.0, -1.5), dtype=jnp.float64),  # sliding
    ):
        g_grad3, b_grad3 = jax.grad(
            lambda g_val, b_val: jnp.sum(
                solve_coulomb_3d_block_subproblem(
                    g_val,
                    b_val,
                    jnp.asarray(0.4, dtype=jnp.float64),
                    jnp.asarray(0.0, dtype=jnp.float64),
                    regularization=0.0,
                )
            ),
            argnums=(0, 1),
        )(g3_diag, b3)
        assert bool(jnp.all(jnp.isfinite(g_grad3)))
        assert bool(jnp.all(jnp.isfinite(b_grad3)))

    # 3. Elliptic CONDIM4 block: b = 0, separating, sticking, sliding on diagonal G
    g4_diag = jnp.diag(jnp.asarray((2.0, 1.5, 1.5, 0.8), dtype=jnp.float64))
    mu4 = jnp.asarray((0.4, 0.4, 0.1), dtype=jnp.float64)
    mask4 = jnp.ones((4,), dtype=jnp.bool_)
    for b4 in (
        jnp.asarray((0.0, 0.0, 0.0, 0.0), dtype=jnp.float64),
        jnp.asarray((0.8, 0.0, 0.0, 0.0), dtype=jnp.float64),  # separating
        jnp.asarray((-1.0, 0.02, 0.0, 0.01), dtype=jnp.float64),  # sticking
        jnp.asarray((-1.0, 2.0, -1.0, 0.9), dtype=jnp.float64),  # sliding
    ):
        g_grad4, b_grad4 = jax.grad(
            lambda g_val, b_val: jnp.sum(
                solve_elliptic_cone_block_subproblem(
                    g_val,
                    b_val,
                    mu4,
                    jnp.asarray(0.0, dtype=jnp.float64),
                    mask4,
                    regularization=0.0,
                )
            ),
            argnums=(0, 1),
        )(g4_diag, b4)
        assert bool(jnp.all(jnp.isfinite(g_grad4)))
        assert bool(jnp.all(jnp.isfinite(b_grad4)))

    # 4. Box block subproblem with zero diagonal entry and regularization == 0 (M5)
    g_zero_diag = jnp.asarray(((2.0, 0.0), (0.0, 0.0)), dtype=jnp.float64)
    p_box = solve_box_block_subproblem(
        g_zero_diag,
        jnp.asarray((-1.0, 0.0), dtype=jnp.float64),
        jnp.asarray((-1.0, -1.0), dtype=jnp.float64),
        jnp.asarray((1.0, 1.0), dtype=jnp.float64),
        jnp.asarray((True, True), dtype=jnp.bool_),
        regularization=0.0,
    )
    assert bool(jnp.all(jnp.isfinite(p_box)))
    np.testing.assert_allclose(p_box[0], 0.5, atol=1.0e-12)


@pytest.mark.strict_jax
def test_box_mixed_branch_classification_and_implicit_sensitivity() -> None:
    """Multi-component BOX block pinned at both lower and upper bounds classifies as BOX_MIXED (H6)."""

    layout = ContactBlockLayout(
        (int(ContactBlockLaw.BOX),),
        (int(ContactBlockIdentity.JOINT_DRIVE),),
        ((True, True, True),),
        (0,),
        family_count=1,
    )
    W = np.asarray(
        (
            (2.4, 0.25, -0.15),
            (0.25, 1.9, 0.2),
            (-0.15, 0.2, 1.6),
        ),
        dtype=np.float64,
    )
    # Component 0 -> pinned at lower (-0.2), component 1 -> interior, component 2 -> pinned at upper (0.3)
    free = np.asarray(((1.8, -0.25, -1.6),), dtype=np.float64)
    box_lo = np.asarray(((-0.2, -1.0, -1.0),), dtype=np.float64)
    box_hi = np.asarray(((1.0, 1.0, 0.3),), dtype=np.float64)
    program = _dense_program(
        W,
        free,
        layout=layout,
        box_lower=box_lo,
        box_upper=box_hi,
        program_id="box-mixed-sensitivity",
    )
    result = solve_contact_cone(program, solver=_REF_SOLVER)
    assert bool(result.successful)
    branches, margins = classify_contact_cone_branches(
        program, result.impulse, result.evidence.certificate
    )
    assert int(branches[0]) == int(ContactConeBranch.BOX_MIXED)
    assert float(margins[0]) > 0.1

    # Verify JVP and VJP against central finite differences wrt free_velocity, box_lower, box_upper
    regularity = SVDSolvePolicy()
    dfree = jnp.asarray(((0.15, -0.3, 0.2),), dtype=jnp.float64)
    dlo = jnp.asarray(((0.25, 0.1, -0.05),), dtype=jnp.float64)
    dhi = jnp.asarray(((-0.1, 0.2, 0.35),), dtype=jnp.float64)
    tangent = ContactConeTangent(
        program, free_velocity=dfree, box_lower=dlo, box_upper=dhi
    )
    jvp_res = contact_cone_solution_jvp(program, result, tangent, regularity=regularity)
    assert bool(jvp_res.evidence.successful)

    eps = 1.0e-6
    prog_plus = _dense_program(
        W,
        free + eps * np.asarray(dfree),
        layout=layout,
        box_lower=box_lo + eps * np.asarray(dlo),
        box_upper=box_hi + eps * np.asarray(dhi),
        program_id="box-mixed-fd-plus",
    )
    prog_minus = _dense_program(
        W,
        free - eps * np.asarray(dfree),
        layout=layout,
        box_lower=box_lo - eps * np.asarray(dlo),
        box_upper=box_hi - eps * np.asarray(dhi),
        program_id="box-mixed-fd-minus",
    )
    fd_tangent = (
        solve_contact_cone(prog_plus, solver=_REF_SOLVER).impulse
        - solve_contact_cone(prog_minus, solver=_REF_SOLVER).impulse
    ) / (2.0 * eps)
    np.testing.assert_allclose(jvp_res.impulse_tangent, fd_tangent, atol=1.0e-7)

    cotangent = jnp.asarray(((0.7, -1.1, 0.4),), dtype=jnp.float64)
    vjp_res = contact_cone_solution_vjp(program, result, cotangent, regularity=regularity)
    assert bool(vjp_res.evidence.successful)
    lhs = float(jnp.sum(cotangent * jvp_res.impulse_tangent))
    rhs = float(
        jnp.sum(vjp_res.cotangent.free_velocity * dfree)
        + jnp.sum(vjp_res.cotangent.box_lower * dlo)
        + jnp.sum(vjp_res.cotangent.box_upper * dhi)
    )
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-9, atol=1.0e-9)


@pytest.mark.strict_jax
def test_static_positive_dynamic_zero_friction_boundary_refusal_and_torsional_sticking() -> (
    None
):
    """mu_s > 0, mu_d == 0 sliding refuses friction AD; CONDIM4 spin sticking certifies (H1)."""

    # 1. Sliding Coulomb block with mu_s = 0.5, mu_d = 0.0 -> one-sided friction derivative refused
    W3 = np.asarray(((2.0, 0.0, 0.0), (0.0, 1.5, 0.0), (0.0, 0.0, 1.5)), dtype=np.float64)
    free_slide = np.asarray(((-1.0, 2.0, -0.5),), dtype=np.float64)
    prog_slide = _dense_program(
        W3,
        free_slide,
        static_friction=0.5,
        dynamic_friction=0.0,
        program_id="mu-s-pos-mu-d-zero-slide",
    )
    res_slide = solve_contact_cone(prog_slide, solver=_REF_SOLVER)
    assert bool(res_slide.successful)
    regularity = SVDSolvePolicy()
    # Friction tangent -> refused
    jvp_fric = contact_cone_solution_jvp(
        prog_slide,
        res_slide,
        ContactConeTangent(prog_slide, dynamic_friction=jnp.asarray((1.0,))),
        regularity=regularity,
    )
    assert not bool(jvp_fric.evidence.successful)
    assert bool(jvp_fric.evidence.friction_boundary_refused)
    # VJP with friction_cotangent=True -> refused; with friction_cotangent=False -> succeeds
    cot3 = jnp.asarray(((1.0, 0.5, -0.2),), dtype=jnp.float64)
    vjp_fric = contact_cone_solution_vjp(
        prog_slide, res_slide, cot3, regularity=regularity, friction_cotangent=True
    )
    assert not bool(vjp_fric.evidence.successful)
    assert bool(vjp_fric.evidence.friction_boundary_refused)
    vjp_no_fric = contact_cone_solution_vjp(
        prog_slide, res_slide, cot3, regularity=regularity, friction_cotangent=False
    )
    assert bool(vjp_no_fric.evidence.successful)
    assert not bool(vjp_no_fric.evidence.friction_boundary_refused)

    # Sticking block with mu_s = 0.5, mu_d = 0.0 still admits sensitivity (not on mu_d boundary)
    free_stick = np.asarray(((-1.0, 0.1, -0.05),), dtype=np.float64)
    prog_stick = _dense_program(
        W3,
        free_stick,
        static_friction=0.5,
        dynamic_friction=0.0,
        program_id="mu-s-pos-mu-d-zero-stick",
    )
    res_stick = solve_contact_cone(prog_stick, solver=_REF_SOLVER)
    assert bool(res_stick.successful)
    vjp_stick = contact_cone_solution_vjp(
        prog_stick, res_stick, cot3, regularity=regularity, friction_cotangent=True
    )
    assert bool(vjp_stick.evidence.successful)
    assert not bool(vjp_stick.evidence.friction_boundary_refused)

    # 2. CONDIM4 certification: mu_s=0.5, mu_d=0.0, mu_spin=0.2 with tangential slip & spin sticking
    layout4 = ContactBlockLayout(
        (int(ContactBlockLaw.COULOMB_TORSIONAL),),
        (int(ContactBlockIdentity.CONTACT_ROUTE),),
        ((True, True, True, True),),
        (0,),
        family_count=1,
    )
    W4 = np.eye(4, dtype=np.float64)
    # p_n = 1.0, p_t = (0, 0), p_spin = 0.1 (<= 0.2 * 1.0); free = (-1.0, 2.0, 0.0, -0.1)
    # -> w = W p + free = (0.0, 2.0, 0.0, 0.0): sliding tangentially (p_t=0) while spin sticks!
    prog_tors = _dense_program(
        W4,
        np.asarray(((-1.0, 2.0, 0.0, -0.1),), dtype=np.float64),
        layout=layout4,
        static_friction=0.5,
        dynamic_friction=0.0,
        torsional_friction=0.2,
        program_id="condim4-spin-stick-mu-d-zero",
    )
    valid_imp = jnp.asarray(((1.0, 0.0, 0.0, 0.1),), dtype=jnp.float64)
    assert bool(certify_contact_cone_impulse(prog_tors, valid_imp).successful)
    # Nonzero tangential impulse when mu_d == 0 and slipping must fail certification
    bad_tan = jnp.asarray(((1.0, 0.05, 0.0, 0.1),), dtype=jnp.float64)
    assert not bool(certify_contact_cone_impulse(prog_tors, bad_tan).successful)
    # Spin torque exceeding mu_spin * p_n must fail certification
    bad_spin = jnp.asarray(((1.0, 0.0, 0.0, 0.3),), dtype=jnp.float64)
    assert not bool(certify_contact_cone_impulse(prog_tors, bad_spin).successful)


@pytest.mark.strict_jax
def test_kelvin_voigt_infinite_stiffness_and_invalid_parameters() -> None:
    """kelvin_voigt_contact_compliance handles k=+inf cleanly and rejects invalid k/c with NaN (H8)."""

    h = 0.01
    # k = +inf (rigid limit) with both penetrating and open gap + finite damping
    gaps = jnp.asarray((-0.02, 0.03), dtype=jnp.float64)
    comp_inf, bias_inf = kelvin_voigt_contact_compliance(gaps, jnp.inf, 100.0, h)
    np.testing.assert_array_equal(comp_inf, (0.0, 0.0))
    np.testing.assert_allclose(bias_inf, (-0.02 / h, 0.03 / h), rtol=1.0e-14)
    # Finite AD gradient wrt gap at k = +inf
    grad_gap = jax.grad(
        lambda g: jnp.sum(kelvin_voigt_contact_compliance(g, jnp.inf, 100.0, h)[1])
    )(gaps)
    np.testing.assert_allclose(grad_gap, (1.0 / h, 1.0 / h), rtol=1.0e-14)

    # Invalid parameters on active entries return NaN; inactive entries remain strictly zero
    active = jnp.asarray((True, True, True, True, False), dtype=jnp.bool_)
    gap_bad = jnp.asarray((-0.01, -0.01, -0.01, -0.01, -0.01), dtype=jnp.float64)
    k_bad = jnp.asarray((-1.0, 10.0, jnp.nan, jnp.inf, -5.0), dtype=jnp.float64)
    c_bad = jnp.asarray((1.0, -2.0, 1.0, jnp.inf, -5.0), dtype=jnp.float64)
    comp_bad, bias_bad = kelvin_voigt_contact_compliance(
        gap_bad, k_bad, c_bad, h, active_mask=active
    )
    assert bool(jnp.all(jnp.isnan(comp_bad[:4])))
    assert bool(jnp.all(jnp.isnan(bias_bad[:4])))
    assert float(comp_bad[4]) == 0.0
    assert float(bias_bad[4]) == 0.0


@pytest.mark.strict_jax
def test_primal_dual_float32_large_adhesion_and_box_bounds() -> None:
    """Primal-dual interior start scales with large float32 adhesion and box bounds (H9)."""

    # Verify a fixed 1e-3 float32 shift would round away at 5e4, breaking strict interiority.
    assert np.float32(5.0e4) + np.float32(1.0e-3) == np.float32(5.0e4)
    layout = ContactBlockLayout(
        (int(ContactBlockLaw.COULOMB), int(ContactBlockLaw.BOX)),
        (
            int(ContactBlockIdentity.CONTACT_ROUTE),
            int(ContactBlockIdentity.JOINT_DRIVE),
        ),
        ((True, True), (True, True)),
        (0, 0),
        family_count=1,
    )
    W = np.eye(4, dtype=np.float32) * np.float32(1.0e-4)
    # Exact solution:
    # Block 0 (adh=5e4): free=(3.5, 0.1) -> p_n=-3.5e4 (shifted_n=1.5e4), p_t=-1e3 (sticking)
    # Block 1 (lo=5e4):  free=(-4.0, -6.0) -> p_box=(5.0e4 lower-pinned, 6.0e4 interior)
    free = np.asarray(((3.5, 0.1), (-4.0, -6.0)), dtype=np.float32)
    box_lo = np.asarray(((-np.inf, -np.inf), (5.0e4, 5.0e4)), dtype=np.float32)
    box_hi = np.asarray(((np.inf, np.inf), (np.inf, np.inf)), dtype=np.float32)
    program = ContactConeProgram(
        dense_contact_response(
            jnp.asarray(W, dtype=jnp.float32),
            contact_cone_space(2, 2, jnp.float32),
        ),
        jnp.asarray(free, dtype=jnp.float32),
        0.0,
        jnp.asarray((0.3, 0.0), dtype=jnp.float32),
        jnp.asarray((0, 1), dtype=jnp.int64),
        jnp.asarray((True, True), dtype=jnp.bool_),
        layout,
        _policy(
            reference=1.0,
            impulse=1.0,
            law=1.0e-2,
            slip=1.0e-2,
            work=1.0e2,
        ),
        "pd-float32-large-bounds",
        adhesion=jnp.asarray((5.0e4, 0.0), dtype=jnp.float32),
        box_lower=jnp.asarray(box_lo, dtype=jnp.float32),
        box_upper=jnp.asarray(box_hi, dtype=jnp.float32),
    )
    pd = solve_contact_primal_dual(
        program,
        solver=PrimalDualContactSolverPlan(outer_iterations=8, tolerance=1.0e-1),
    )
    assert bool(jnp.all(jnp.isfinite(pd.impulse)))
    assert bool(pd.successful)
    expected = np.asarray(((-3.5e4, -1.0e3), (5.0e4, 6.0e4)), dtype=np.float32)
    np.testing.assert_allclose(np.asarray(pd.impulse), expected, rtol=1.0e-4, atol=2.0)


@pytest.mark.strict_jax
def test_preconditioner_strict_jax_with_contact_graph_plan() -> None:
    """apply_contact_block_preconditioner with ContactGraphPlan succeeds under strict_jax (H5)."""

    graph = ContactGraphPlan(
        jnp.asarray((0, 0, 1), dtype=jnp.int32),
        component_count=2,
        route_count=3,
        graph_id="strict-jax-precond-graph",
    )
    plan = ContactBlockPreconditionerPlan(3, regularization=1.0e-6, coarse_weight=0.5)
    base = np.asarray(
        ((2.5, 0.2, -0.1), (0.2, 2.0, 0.15), (-0.1, 0.15, 1.8)), dtype=np.float64
    )
    for dtype in (jnp.float32, jnp.float64):
        blocks = jnp.stack(
            (
                jnp.asarray(base, dtype=dtype),
                jnp.asarray(1.5 * base, dtype=dtype),
                jnp.asarray(2.0 * base, dtype=dtype),
            )
        )
        rhs = jnp.asarray(
            ((1.0, -0.5, 0.25), (-0.4, 0.8, -0.2), (0.6, 0.3, -0.9)), dtype=dtype
        )
        res = apply_contact_block_preconditioner(plan, blocks, rhs, graph=graph)
        assert bool(res.successful)
        assert res.value.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(res.value)))


@pytest.mark.strict_jax
def test_mixed_velocity_operator_dtype_mismatch_and_impact_jit_guards() -> None:
    """Mixed velocity operator checks target dtypes (M3); assemble_contact_impulses is JIT-safe (L3)."""

    tangent64 = ArraySpace((2,), dtype=jnp.float64)
    c_op = FunctionLinearOperator(
        lambda v: v[None, :],
        source=tangent64,
        target=ArraySpace((1, 2), dtype=jnp.float64),
        transpose_action=lambda p: p[0],
        operator_id="m3-contact-f64",
    )
    stop_f32 = FunctionLinearOperator(
        lambda v: v[:1].astype(jnp.float32),
        source=tangent64,
        target=ArraySpace((1,), dtype=jnp.float32),
        transpose_action=lambda p: jnp.asarray(
            (p[0], jnp.asarray(0.0, dtype=p.dtype)), dtype=jnp.float64
        ),
        operator_id="m3-stop-f32",
    )
    stop_f64 = DenseLinearOperator(
        jnp.asarray(((1.0, 0.0),), dtype=jnp.float64),
        source=tangent64,
        target=ArraySpace((1,), dtype=jnp.float64),
        operator_id="m3-stop-f64",
    )
    extra_f32 = FunctionLinearOperator(
        lambda v: v.astype(jnp.float32)[None, :],
        source=tangent64,
        target=ArraySpace((1, 2), dtype=jnp.float32),
        transpose_action=lambda p: p[0].astype(jnp.float64),
        operator_id="m3-extra-f32",
    )
    with pytest.raises(ValueError, match="dtype"):
        build_mixed_contact_velocity_operator(c_op, stop_f32)
    with pytest.raises(ValueError, match="dtype"):
        build_mixed_contact_velocity_operator(
            c_op, stop_f64, extra_operators=((extra_f32, 2),)
        )

    # L3: JIT-safe dt <= 0 refusal, empty positions guard, and invalid-slot NaN masking on dissipated work
    import phydrax as phx

    robot_plan = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((0,), dtype=jnp.int64),
        ambient_dimension=2,
        allow_isolated_vertices=True,
        participant_ids=0,
        body_ids=0,
        material_ids=0,
        pair_policy=phx.discretization.ContactPairPolicy(
            1, allowed_participant_pairs=jnp.asarray(((0, 1),), dtype=jnp.int64)
        ),
    )
    ground_plan = phx.discretization.CollisionSurfacePlan(
        jnp.asarray((1, 2), dtype=jnp.int64),
        ambient_dimension=2,
        edges=jnp.asarray(((0, 1),), dtype=jnp.int32),
        participant_ids=1,
        body_ids=1,
        material_ids=0,
        static_mask=True,
        pair_policy=phx.discretization.ContactPairPolicy(
            2, allowed_participant_pairs=jnp.asarray(((0, 1),), dtype=jnp.int64)
        ),
    )
    cfg_space = ArraySpace((1,), dtype=np.float64)
    tan_space = ArraySpace((2,), dtype=np.float64)
    participant = phx.applications.contact.make_articulated_contact_participant(
        robot_plan,
        cfg_space,
        lambda q: jnp.stack((jnp.asarray(0.0, dtype=q.dtype), q[0]))[None, :],
        tangent_space=tan_space,
        velocity_action=lambda _q, v: jnp.stack((jnp.asarray(0.0, dtype=v.dtype), v[0]))[
            None, :
        ],
        effort_pullback_action=lambda _q, f: jnp.asarray((f[0, 1], 0.0), dtype=f.dtype),
        participant_id="l3-robot",
    )
    ground_space = ArraySpace((0,), dtype=np.float64)
    ground = phx.discretization.FunctionContactParticipant(
        ground_plan,
        ground_space,
        lambda s: jnp.asarray(((-1.0, 0.0), (1.0, 0.0)), dtype=s.dtype),
        tangent_space=ground_space,
        participant_id="l3-ground",
    )
    scene = phx.discretization.ContactParticipantScene((participant, ground))
    cfg = jnp.asarray((0.05,), dtype=jnp.float64)
    free_v = jnp.asarray((-1.0, 0.25), dtype=jnp.float64)
    g_state = ground_space.zeros()
    world_pos = scene.positions((cfg, g_state))
    world_vel = scene.velocities((cfg, g_state), (free_v, g_state))
    # Capacity 2 so slot 1 is unused/invalid
    search = phx.discretization.SweepAndPruneContactSearchPlan(
        edge_vertex_capacity=2,
        edge_edge_capacity=0,
        face_vertex_capacity=0,
        activation_distance=0.1,
    )
    kinematics = phx.discretization.evaluate_contact_kinematics(
        scene,
        search.build(scene, world_pos),
        world_pos,
        world_vel,
        0.01,
        rest_positions=world_pos,
        activation_distance=0.1,
    )
    # Poison unused slot's tangential_velocity with NaN to verify batch.valid masking on dissipated_work
    batch0 = kinematics.batches[0]
    poisoned_tan = batch0.tangential_velocity.at[1].set(jnp.nan)
    kin_poisoned = eqx.tree_at(
        lambda k: k.batches,
        kinematics,
        (eqx.tree_at(lambda b: b.tangential_velocity, batch0, poisoned_tan),),
    )
    layout2 = ContactBlockLayout(
        (int(ContactBlockLaw.COULOMB), int(ContactBlockLaw.COULOMB)),
        (
            int(ContactBlockIdentity.CONTACT_ROUTE),
            int(ContactBlockIdentity.CONTACT_ROUTE),
        ),
        ((True, True), (True, True)),
        (0, 0),
        family_count=1,
    )
    cone_prog = ContactConeProgram(
        local_block_contact_response(
            jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (2, 2, 2))
        ),
        jnp.asarray(((-1.0, 0.5), (0.0, 0.0)), dtype=jnp.float64),
        0.0,
        0.3,
        jnp.asarray((0, 1), dtype=jnp.int64),
        batch0.valid,
        layout2,
        _policy(),
        "l3-impact-test",
    )
    cone_res = solve_contact_pgs(cone_prog)
    assert bool(cone_res.successful)

    # JIT call with valid dt succeeds and masks NaN in invalid slot
    jit_assemble = jax.jit(
        lambda kin, pos, dt: assemble_contact_impulses(kin, cone_res, pos, dt)
    )
    asm_ok = jit_assemble(kin_poisoned, world_pos, jnp.asarray(0.01, dtype=jnp.float64))
    assert bool(asm_ok.successful)
    assert bool(jnp.isfinite(asm_ok.dissipated_work))

    # JIT call with non-positive dt fails closed cleanly without TracerBoolConversionError
    asm_bad_dt = jit_assemble(
        kin_poisoned, world_pos, jnp.asarray(-0.01, dtype=jnp.float64)
    )
    assert not bool(asm_bad_dt.successful)
    assert bool(asm_bad_dt.finite)

    # Empty positions array (0, 2) executes cleanly without index crash
    asm_empty = assemble_contact_impulses(
        kin_poisoned, cone_res, jnp.empty((0, 2), dtype=jnp.float64), 0.01
    )
    assert bool(asm_empty.successful)
    assert asm_empty.surface_impulse.shape == (0, 2)
