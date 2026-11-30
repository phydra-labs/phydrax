#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the Global Relation completion engine and field realization."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest
from jax import Array

import phydrax as phx
import phydrax.enforcement as phenf
import phydrax.typing as pxtyping
from phydrax._term import AbstractScalarTerm
from phydrax.conditions import (
    CallableConditionOperator,
    Condition,
    ConditionQuantifier,
    Equality,
    FieldCodomain,
    FieldSpec,
    ProductFieldSpec,
)
from phydrax.domain import DomainFunction, Interval1d, PointSampling, TimeInterval
from phydrax.enforcement import (
    AuxDim,
    BatchExecutionMode,
    BoundaryPatchQuadrature,
    BoundaryQuadDim,
    complete_global_relation_batch,
    CompletionRule,
    ConditionEvaluationContext,
    EnforcementProgram,
    EnforcementSpec,
    EnforcementState,
    FixedRealizationSource,
    GlobalRelationAuditReport,
    GlobalRelationBatchSolution,
    GlobalRelationCompletion,
    GlobalRelationEvidence,
    GlobalRelationPlan,
    GlobalRelationSolution,
    GlobalRelationSolverConfig,
    LinearFastPathPolicy,
    prepare_global_relation,
    prepare_stage_global_relation,
    PreparedGlobalRelation,
    RealizationLifecyclePhase,
    RealizationStatus,
    ReducedDim,
    RhsEvaluator,
    solve_global_relation,
    TestDim,
    UnknownDim,
    VolumeQuadDim,
    VolumeQuadrature,
)
from phydrax.equations import (
    BiharmonicGreenIdentity,
    BoundaryPartition,
    EllipticGreenIdentity,
    EvolutionGreenIdentity,
    OrderR1DGreenIdentity,
    TraceComponent,
)
from phydrax.equations.trefftz import (
    DispersionExponentialTestBasis,
    HarmonicPolynomialBasis,
    ModifiedHelmholtzRadialBasis,
    PolyharmonicAlmansiBasis,
    SeparatedHarmonicTestBasis,
    SpaceTimeDispersionBasis,
)
from phydrax.geometry import (
    AbstractAffineTraceLift,
    CauchyTraceLift,
    EndpointHermiteLift,
    HarmonicBallLift,
    HarmonicDiskLift,
    SpaceTimeIncrementalLift,
    TransfiniteCoonsLift,
)
from phydrax.integration import (
    fixed,
    InterpolatoryAxisSpec,
    InterpolatoryMomentPlan,
    materialize,
    mean_over,
    prepare_interpolatory_moments,
)
from phydrax.nonlinear import SensitivityStatus
from phydrax.solver import FunctionalSolver, FunctionalTrainingPlan


# ---------------------------------------------------------------------------
# Quadrature & Finite-Difference Helpers
# ---------------------------------------------------------------------------


def _gl_interval(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = np.polynomial.legendre.leggauss(n)
    x = 0.5 * (b - a) * t + 0.5 * (a + b)
    weights = 0.5 * (b - a) * w
    return x.astype(np.float64), weights.astype(np.float64)


def _disk_volume_quadrature(n_r: int = 12, n_theta: int = 24) -> VolumeQuadrature:
    r, wr = _gl_interval(0.0, 1.0, n_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    w_theta = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    coords = np.stack([rr * np.cos(tt), rr * np.sin(tt)], axis=-1).reshape((-1, 2))
    weights = ((r * wr)[:, None] * w_theta[None, :]).reshape((-1,))
    return VolumeQuadrature(coords, weights)


def _disk_boundary_quadrature(
    n_theta: int = 32,
    *,
    aux_bases: Mapping[str, np.ndarray] | None = None,
) -> BoundaryPatchQuadrature:
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    coords = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    weights = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    return BoundaryPatchQuadrature(coords, coords, weights, aux_bases=aux_bases)


def _disk_arc_quadrature(
    theta_a: float,
    theta_b: float,
    n_pts: int,
    *,
    aux_bases: Mapping[str, np.ndarray] | None = None,
) -> BoundaryPatchQuadrature:
    theta, weights = _gl_interval(theta_a, theta_b, n_pts)
    coords = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    return BoundaryPatchQuadrature(coords, coords, weights, aux_bases=aux_bases)


def _ball_volume_quadrature(
    n_r: int = 8, n_mu: int = 10, n_phi: int = 16
) -> VolumeQuadrature:
    r, wr = _gl_interval(0.0, 1.0, n_r)
    mu, wmu = _gl_interval(-1.0, 1.0, n_mu)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    wphi = np.full((n_phi,), 2.0 * math.pi / n_phi, dtype=np.float64)
    rr, mm, pp = np.meshgrid(r, mu, phi, indexing="ij")
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mm * mm))
    x = rr * sin_th * np.cos(pp)
    y = rr * sin_th * np.sin(pp)
    z = rr * mm
    coords = np.stack([x, y, z], axis=-1).reshape((-1, 3))
    weights = (
        (r * r * wr)[:, None, None] * wmu[None, :, None] * wphi[None, None, :]
    ).reshape((-1,))
    return VolumeQuadrature(coords, weights)


def _ball_boundary_quadrature(n_mu: int = 12, n_phi: int = 20) -> BoundaryPatchQuadrature:
    mu, wmu = _gl_interval(-1.0, 1.0, n_mu)
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False, dtype=np.float64)
    wphi = np.full((n_phi,), 2.0 * math.pi / n_phi, dtype=np.float64)
    mm, pp = np.meshgrid(mu, phi, indexing="ij")
    sin_th = np.sqrt(np.maximum(0.0, 1.0 - mm * mm))
    coords = np.stack([sin_th * np.cos(pp), sin_th * np.sin(pp), mm], axis=-1).reshape(
        (-1, 3)
    )
    weights = (wmu[:, None] * wphi[None, :]).reshape((-1,))
    return BoundaryPatchQuadrature(coords, coords, weights)


def _interval_endpoint_quadratures(
    a: float,
    b: float,
    *,
    left_aux: Mapping[str, np.ndarray] | None = None,
    right_aux: Mapping[str, np.ndarray] | None = None,
) -> dict[str, BoundaryPatchQuadrature]:
    return {
        "left": BoundaryPatchQuadrature(
            np.asarray([[a]], dtype=np.float64),
            np.asarray([[-1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases=left_aux,
        ),
        "right": BoundaryPatchQuadrature(
            np.asarray([[b]], dtype=np.float64),
            np.asarray([[1.0]], dtype=np.float64),
            np.asarray([1.0], dtype=np.float64),
            aux_bases=right_aux,
        ),
    }


def _central_fd_grad(fn: Callable[[Array], Array], x: Array, eps: float = 1e-6) -> Array:
    x_np = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x_np)
    for idx in range(x_np.size):
        step = np.zeros_like(x_np)
        step[idx] = eps
        fp = float(fn(jnp.asarray(x_np + step, dtype=jnp.float64)))
        fm = float(fn(jnp.asarray(x_np - step, dtype=jnp.float64)))
        grad[idx] = (fp - fm) / (2.0 * eps)
    return jnp.asarray(grad, dtype=jnp.float64)


def _central_fd_hessian(
    fn: Callable[[Array], Array], x: Array, eps: float = 1e-3
) -> Array:
    x_np = np.asarray(x, dtype=np.float64)
    n = x_np.size
    hess = np.zeros((n, n), dtype=np.float64)
    f0 = float(fn(jnp.asarray(x_np, dtype=jnp.float64)))
    for i in range(n):
        ei = np.zeros_like(x_np)
        ei[i] = eps
        f_pi = float(fn(jnp.asarray(x_np + ei, dtype=jnp.float64)))
        f_mi = float(fn(jnp.asarray(x_np - ei, dtype=jnp.float64)))
        hess[i, i] = (f_pi - 2.0 * f0 + f_mi) / (eps * eps)
        for j in range(i + 1, n):
            ej = np.zeros_like(x_np)
            ej[j] = eps
            f_pp = float(fn(jnp.asarray(x_np + ei + ej, dtype=jnp.float64)))
            f_pm = float(fn(jnp.asarray(x_np + ei - ej, dtype=jnp.float64)))
            f_mp = float(fn(jnp.asarray(x_np - ei + ej, dtype=jnp.float64)))
            f_mm = float(fn(jnp.asarray(x_np - ei - ej, dtype=jnp.float64)))
            val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps * eps)
            hess[i, j] = val
            hess[j, i] = val
    return jnp.asarray(hess, dtype=jnp.float64)


def _build_1d_mixed_problem(
    *,
    rule: CompletionRule = "root",
    is_linear: bool = False,
    shift: float = 1.0,
) -> tuple[PreparedGlobalRelation, VolumeQuadrature]:
    """1D (-d_x^2 + shift) u + q[u] = 0 on [0, 1], Dirichlet at x=0, Neumann at x=1."""
    # u(0) prescribed, u'(0) unknown auxiliary (m'=1); u'(1) prescribed, u(1) unknown encoded (m=1).
    # With shift=1.0, DispersionExponentialTestBasis has 2 modes (exp(x-1), exp(-x)) -> p=2, m'=1 -> n=1=m!
    vol_x, vol_w = _gl_interval(0.0, 1.0, 20)
    vol_q = VolumeQuadrature(vol_x[:, None], vol_w)
    lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    identity = OrderR1DGreenIdentity((0.0, 0.0, -1.0), shift=shift)
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (TraceComponent("derivative", 1, "d1_u"),),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    bnd_q = _interval_endpoint_quadratures(
        0.0, 1.0, left_aux={"d1_u": np.ones((1, 1), dtype=np.float64)}
    )
    basis = DispersionExponentialTestBasis((0.0, 1.0), (0.0, 0.0, -1.0), shift=shift)
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=vol_q,
        boundary_quadrature=bnd_q,
        rule=rule,
        is_linear=is_linear,
    )
    return prepare_global_relation(plan), vol_q


def _build_disk_neumann_prepared(
    *,
    max_mode: int = 2,
    test_order: int | None = None,
    kappa: float = 0.0,
    rule: CompletionRule = "root",
    is_linear: bool = False,
) -> PreparedGlobalRelation:
    t_ord = max_mode if test_order is None else test_order
    identity = EllipticGreenIdentity(2, shift=kappa * kappa)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=t_ord)
    lift = HarmonicDiskLift(
        center=(0.0, 0.0), radius=1.0, max_mode=max_mode, gate_order=1
    )
    vol_q = _disk_volume_quadrature(n_r=14, n_theta=28)
    bnd_q = {"boundary": _disk_boundary_quadrature(n_theta=36)}
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=vol_q,
        boundary_quadrature=bnd_q,
        rule=rule,
        is_linear=is_linear,
    )
    return prepare_global_relation(plan)


# ---------------------------------------------------------------------------
# 1. Public Exports, Contracts & Deterministic Fingerprints
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_public_exports_and_deterministic_fingerprints() -> None:
    assert issubclass(TestDim, pxtyping.Dim)
    assert issubclass(UnknownDim, pxtyping.Dim)
    assert issubclass(AuxDim, pxtyping.Dim)
    assert issubclass(ReducedDim, pxtyping.Dim)
    assert issubclass(VolumeQuadDim, pxtyping.Dim)
    assert issubclass(BoundaryQuadDim, pxtyping.Dim)
    assert CompletionRule is phenf.CompletionRule
    assert LinearFastPathPolicy is phenf.LinearFastPathPolicy
    assert BatchExecutionMode is phenf.BatchExecutionMode
    assert RhsEvaluator is phenf.RhsEvaluator

    prep_a = _build_disk_neumann_prepared(
        max_mode=1, kappa=1.5, rule="root", is_linear=True
    )
    prep_b = _build_disk_neumann_prepared(
        max_mode=1, kappa=1.5, rule="root", is_linear=True
    )
    prep_c = _build_disk_neumann_prepared(
        max_mode=1, kappa=2.0, rule="root", is_linear=True
    )
    assert prep_a.plan_id == prep_b.plan_id
    assert prep_a.prepared_id == prep_b.prepared_id
    assert prep_a.plan_id != prep_c.plan_id
    assert prep_a.prepared_id != prep_c.prepared_id

    cfg_a = GlobalRelationSolverConfig(max_iterations=20, residual_tolerance=1e-11)
    cfg_b = GlobalRelationSolverConfig(max_iterations=20, residual_tolerance=1e-11)
    cfg_c = GlobalRelationSolverConfig(max_iterations=21, residual_tolerance=1e-11)
    assert cfg_a.config_id == cfg_b.config_id
    assert cfg_a.config_id != cfg_c.config_id

    pxtyping.validate(prep_a)


# ---------------------------------------------------------------------------
# 2. m=0 Bypass, m'=0 (T=I) Fast Path & SVD Annihilator T B' = 0
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_zero_dof_bypass_and_identity_annihilator_fast_path() -> None:
    # m = 0 (all Dirichlet encoded in lift, no unknown_encoded traces)
    vol_x, vol_w = _gl_interval(0.0, 1.0, 16)
    vol_q = VolumeQuadrature(vol_x[:, None], vol_w)
    lift_zero = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=()
    )
    identity = OrderR1DGreenIdentity((0.0, 0.0, -1.0), shift=1.0)
    # Use 1 auxiliary trace on right so n = 2 - 1 = 1 >= 1 while m = 0.
    partition = BoundaryPartition(
        prescribed={
            "left": (
                TraceComponent("dirichlet", 0, "u"),
                TraceComponent("derivative", 1, "d1_u"),
            ),
            "right": (TraceComponent("dirichlet", 0, "u"),),
        },
        unknown_auxiliary={"right": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    bnd_q = _interval_endpoint_quadratures(
        0.0, 1.0, right_aux={"d1_u": np.ones((1, 1), dtype=np.float64)}
    )
    basis = DispersionExponentialTestBasis((0.0, 1.0), (0.0, 0.0, -1.0), shift=1.0)
    prep_zero = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift_zero,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            rule="root",
            is_linear=True,
        )
    )
    assert prep_zero.num_unknowns == 0
    assert prep_zero.K.shape == (1, 0)
    sol = solve_global_relation(
        prep_zero,
        jnp.zeros((vol_x.size,), dtype=jnp.float64),
        lambda u, x: jnp.zeros_like(u),
        {"left_0": 1.0, "right_0": math.e, "left:d1_u": 1.0},
    )
    assert sol.z.shape == (0,)
    assert sol.defining_jacobian.shape == (0, 0)
    assert int(sol.evidence.iterations) == 0
    assert bool(sol.evidence.converged)
    assert bool(sol.evidence.finite)
    assert sol.evidence.status is RealizationStatus.SUCCESS
    assert sol.evidence.sensitivity_status is SensitivityStatus.SUCCESS
    assert float(sol.evidence.residual_norm) < 1e-12

    # m' = 0 fast path -> T is exact identity matrix I_p
    prep_no_aux = _build_disk_neumann_prepared(max_mode=2, kappa=1.0, rule="root")
    assert prep_no_aux.num_aux == 0
    assert prep_no_aux.rank_B_prime == 0
    assert prep_no_aux.num_reduced == prep_no_aux.num_tests
    np.testing.assert_array_equal(
        np.asarray(prep_no_aux.T), np.eye(prep_no_aux.num_tests, dtype=np.float64)
    )


@pytest.mark.strict_jax
def test_svd_annihilator_orthogonality_and_rank_deficient_b_prime() -> None:
    rng = np.random.default_rng(7)
    p, m = 10, 3
    # Rank-2 B_prime with 4 columns (2 redundant columns!) -> rank=2, n=8 >= m.
    b_prime_base = rng.normal(size=(p, 2))
    b_prime = np.concatenate(
        [b_prime_base, 2.0 * b_prime_base[:, :1] - b_prime_base[:, 1:], np.zeros((p, 1))],
        axis=1,
    )
    b_mat = rng.normal(size=(p, m))
    vol_x, vol_w = _gl_interval(0.0, 1.0, 8)
    vol_test_w = rng.normal(size=(p, vol_x.size)) * vol_w[None, :]
    lift = EndpointHermiteLift(
        0.0,
        1.0,
        order=4,
        left_order=2,
        right_order=2,
        unknown_jets=(("left", 0), ("left", 1), ("right", 0)),
    )
    prep = PreparedGlobalRelation.from_assembled_operators(
        B=b_mat,
        B_prime=b_prime,
        volume_coords=vol_x[:, None],
        volume_test_weights=vol_test_w,
        lift=lift,
        rhs_evaluator=lambda bd: jnp.zeros((p,), dtype=jnp.float64),
        rule="projected",
        is_linear=True,
    )
    assert prep.rank_B_prime == 2
    assert prep.num_reduced == p - 2
    t_np = np.asarray(prep.T)
    assert float(np.linalg.norm(t_np @ b_prime)) < 1e-13
    assert float(np.linalg.norm(t_np @ t_np.T - np.eye(p - 2))) < 1e-13


# ---------------------------------------------------------------------------
# 3. Linear Fast Path vs Nonlinear Agreement & 1st/2nd-Order IFT All 3 Rules
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("rule", "test_order"),
    [
        ("root", 2),
        ("least-squares", 3),
        ("projected", 3),
    ],
    ids=["root", "least-squares", "projected"],
)
def test_linear_fast_path_vs_nonlinear_agreement_all_rules(
    rule: CompletionRule, test_order: int
) -> None:
    # (-Delta + 2.25) u = F on unit disk with pure Neumann BC (kappa=1.5 -> K nonsingular!)
    prep = _build_disk_neumann_prepared(
        max_mode=2, test_order=test_order, kappa=1.5, rule=rule, is_linear=True
    )

    # Exact solution u(x, y) = 0.7 + 0.5 x - 0.3 y + 0.4 (x^2 - y^2) + 0.25 (1 - r^2)
    # -Delta u = 1.0 (from 0.25 (1 - r^2) -> -Delta(1-r^2) = +4 -> 0.25*4 = 1.0)
    def u_exact(xy: Array) -> Array:
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        return 0.7 + 0.5 * x - 0.3 * y + 0.4 * (x * x - y * y) + 0.25 * (1.0 - r2)

    def dn_exact(xy: Array) -> Array:
        x, y = xy[..., 0], xy[..., 1]
        # On r=1: n . grad u = r d_r u = 0.5 x - 0.3 y + 0.8 (x^2 - y^2) - 0.5
        return 0.5 * x - 0.3 * y + 0.8 * (x * x - y * y) - 0.5

    def q_linear(u: Array, xy: Array) -> Array:
        del u
        return -(1.0 + 2.25 * u_exact(xy))

    z_true = jnp.asarray([0.7, 0.5, -0.3, 0.4, 0.0], dtype=jnp.float64)
    v_vol = jnp.full((prep.volume_coords.shape[0],), 0.25, dtype=jnp.float64)
    bd = {"dn_u": dn_exact}

    sol_lin = solve_global_relation(
        prep,
        v_vol,
        q_linear,
        bd,
        config=GlobalRelationSolverConfig(linear_fast_path="auto"),
    )
    sol_nl = solve_global_relation(
        prep,
        v_vol,
        q_linear,
        bd,
        config=GlobalRelationSolverConfig(linear_fast_path="never"),
    )
    assert isinstance(sol_lin, GlobalRelationSolution)
    assert isinstance(sol_nl, GlobalRelationSolution)
    assert int(sol_lin.evidence.iterations) == 0
    assert bool(sol_lin.evidence.converged)
    assert bool(sol_nl.evidence.converged)
    np.testing.assert_allclose(sol_lin.z, z_true, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(sol_lin.z, sol_nl.z, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        sol_lin.defining_jacobian, sol_nl.defining_jacobian, rtol=1e-12, atol=1e-12
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("rule", "test_order", "nonzero_residual"),
    [
        ("root", 1, False),
        ("least-squares", 2, True),
        ("projected", 2, False),
    ],
    ids=["root", "least-squares-nonzero-res", "projected"],
)
def test_ift_first_and_second_derivatives_all_three_rules(
    rule: CompletionRule,
    test_order: int,
    nonzero_residual: bool,
) -> None:
    """Verify 1st-order (JVP, VJP, grad) AND 2nd-order (Hessian, HVP) IFT to < 1e-6."""
    prep = _build_disk_neumann_prepared(
        max_mode=1, test_order=test_order, kappa=1.5, rule=rule, is_linear=False
    )
    m = prep.num_unknowns  # 3 modes: 1, x, y
    assert m == 3

    # Fixed spatial pattern for v(x) scaled by differentiable scalar parameter p[0],
    # boundary Neumann amplitude scaled by p[1], nonlinear reaction coeff by p[2].
    x_v = prep.volume_coords[:, 0]
    y_v = prep.volume_coords[:, 1]
    v_pattern = 0.2 * (1.0 + 0.3 * x_v - 0.2 * y_v)
    theta_b = jnp.linspace(0.0, 2.0 * math.pi, 36, endpoint=False, dtype=jnp.float64)
    # Include a higher harmonic cos(2 theta) on boundary when nonzero_residual=True so
    # overdetermined least-squares has strictly nonzero residual r(z*) != 0 (activating sum r_i D^2 r_i!).
    h_base = (
        0.4 * jnp.cos(theta_b)
        - 0.25 * jnp.sin(theta_b)
        + (0.6 * jnp.cos(2.0 * theta_b) if nonzero_residual else 0.0)
    )
    weights_obj = jnp.asarray([1.3, -0.8, 0.9], dtype=jnp.float64)
    cfg = GlobalRelationSolverConfig(
        max_iterations=35,
        residual_tolerance=1e-12,
        gauss_newton_polish_steps=5,
    )

    def solve_z(params: Array) -> Array:
        v_vol = params[0] * v_pattern
        bd = {"dn_u": params[1] * h_base}

        def nl_term(u: Array, xy: Array) -> Array:
            return params[2] * (0.25 * u * u + 0.15 * u * u * u) - 0.3 * xy[:, 0]

        sol = solve_global_relation(prep, v_vol, nl_term, bd, config=cfg)
        return sol.z

    def scalar_objective(params: Array) -> Array:
        z_star = solve_z(params)
        return jnp.dot(weights_obj, z_star) + 0.2 * jnp.sum(z_star * z_star * z_star)

    p0 = jnp.asarray([0.8, 1.1, 0.7], dtype=jnp.float64)

    # Confirm nonzero residual genuinely activated for least-squares curvature test!
    sol_check = solve_global_relation(
        prep,
        p0[0] * v_pattern,
        lambda u, xy: p0[2] * (0.25 * u * u + 0.15 * u * u * u) - 0.3 * xy[:, 0],
        {"dn_u": p0[1] * h_base},
        config=cfg,
    )
    assert bool(sol_check.evidence.converged)
    assert bool(sol_check.evidence.pd_certified)
    if nonzero_residual:
        assert float(sol_check.evidence.residual_norm) > 1e-2
        assert float(sol_check.evidence.stationarity_norm) < 1e-11

    # JIT and vmap match eager values cleanly without ConcretizationTypeError.
    z_eager = solve_z(p0)
    z_jit = jax.jit(solve_z)(p0)
    np.testing.assert_allclose(z_jit, z_eager, rtol=1e-12, atol=1e-12)

    p_batch = jnp.stack([p0, jnp.asarray([0.5, 0.9, 1.0], dtype=jnp.float64)], axis=0)
    z_vmap = jax.jit(jax.vmap(solve_z))(p_batch)
    np.testing.assert_allclose(z_vmap[0], z_eager, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(z_vmap[1], solve_z(p_batch[1]), rtol=1e-12, atol=1e-12)

    # 1st derivatives: grad (VJP), JVP, jacfwd vs central finite differences (< 1e-6).
    grad_ift = jax.jit(jax.grad(scalar_objective))(p0)
    grad_fd = _central_fd_grad(scalar_objective, p0)
    np.testing.assert_allclose(grad_ift, grad_fd, rtol=1e-6, atol=1e-6)

    tangent = jnp.asarray([0.4, -0.7, 0.5], dtype=jnp.float64)
    _, jvp_val = jax.jit(lambda p, v: jax.jvp(scalar_objective, (p,), (v,)))(p0, tangent)
    np.testing.assert_allclose(
        jvp_val, jnp.dot(grad_ift, tangent), rtol=1e-10, atol=1e-10
    )

    _, vjp_fn = jax.vjp(solve_z, p0)
    (vjp_grad,) = vjp_fn(weights_obj + 0.6 * z_eager * z_eager)
    np.testing.assert_allclose(vjp_grad, grad_ift, rtol=1e-10, atol=1e-10)

    # 2nd derivatives: Hessian AND HVP via IFT vs central finite differences (< 1e-6).
    hess_ift = jax.jit(jax.hessian(scalar_objective))(p0)
    hess_fd = _central_fd_hessian(scalar_objective, p0)
    np.testing.assert_allclose(hess_ift, hess_fd, rtol=1e-6, atol=1e-6)

    _, hvp_val = jax.jit(lambda p, v: jax.jvp(jax.grad(scalar_objective), (p,), (v,)))(
        p0, tangent
    )
    np.testing.assert_allclose(hvp_val, hess_ift @ tangent, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 4. 2D Disk Pure Neumann N_D (linear_kernel_dim == 1) & Partial-Arc A_alpha
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_disk_pure_neumann_nonlinear_reaction_fixes_constant_mode() -> None:
    prep = _build_disk_neumann_prepared(
        max_mode=3, kappa=0.0, rule="root", is_linear=False
    )
    # Pure Neumann Laplacian has exact 1D constant kernel in K!
    assert prep.linear_kernel_dim == 1
    assert prep.rank_K == prep.num_unknowns - 1

    # Exact solution: harmonic boundary trace + interior bubble 0.2 (1 - r^2).
    z_exact = jnp.asarray([1.15, 0.4, -0.3, 0.25, -0.15, 0.1, 0.08], dtype=jnp.float64)
    lift = prep.lift

    def u_exact(xy: Array) -> Array:
        x, y = xy[..., 0], xy[..., 1]
        r2 = x * x + y * y
        return lift.basis(xy) @ z_exact + 0.2 * (1.0 - r2)

    # -Delta(0.2 (1 - r^2)) = 0.8; harmonic basis has Delta l = 0!
    def q_nl(u: Array, xy: Array) -> Array:
        u_ex = u_exact(xy)
        forcing = 0.8 + u_ex + u_ex * u_ex * u_ex
        return u + u * u * u - forcing

    def dn_exact(xy: Array, normals: Array) -> Array:
        def _u_pt(pt: Array) -> Array:
            return u_exact(pt)

        grads = jax.vmap(jax.grad(_u_pt))(xy)
        return jnp.sum(grads * normals, axis=-1)

    report = prep.audit_exact_solution(
        u_exact, q_nl, {"dn_u": dn_exact}, z_exact=z_exact, tolerance=1e-10
    )
    assert isinstance(report, GlobalRelationAuditReport)
    assert bool(report.certified)
    assert float(report.residual_norm) < 1e-10
    assert float(report.z_error) < 1e-10
    np.testing.assert_allclose(report.solution.z, z_exact, rtol=1e-10, atol=1e-10)


@final
class _DiskPartialArcLift(AbstractAffineTraceLift):
    """Smooth disk lift whose unknown basis modes vanish identically on Dirichlet arc |theta| <= alpha."""

    alpha: float = eqx.field(static=True)
    spatial_dim: int = eqx.field(static=True)
    num_unknowns: int = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: str = eqx.field(static=True)

    def __init__(self, alpha: float, num_unknowns: int) -> None:
        self.alpha = float(alpha)
        self.spatial_dim = 2
        self.num_unknowns = int(num_unknowns)
        self.gate_vanishing_order = 1
        self.lift_id = f"test-disk-arc-lift-{alpha:.4f}-{num_unknowns}"

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        fn = boundary_data.get("dirichlet_fn")
        if fn is None:
            return jnp.zeros(coords.shape[:-1], dtype=coords.dtype)
        return jnp.asarray(fn(coords), dtype=coords.dtype)

    def basis(self, coords: Array, /) -> Array:
        x = coords[..., 0]
        y = coords[..., 1]
        r2 = x * x + y * y
        r = jnp.sqrt(r2 + jnp.asarray(1e-30, dtype=coords.dtype))
        cos_th = x / r
        sin_th = y / r
        # Smooth bump vanishing to order 3 on |theta| <= alpha (where cos_th >= cos_alpha).
        gap = jnp.maximum(
            jnp.asarray(math.cos(self.alpha), dtype=coords.dtype) - cos_th,
            jnp.asarray(0.0, dtype=coords.dtype),
        )
        # Factor r^4 ensures C^2 smoothness at origin r = 0 while equaling 1 on r = 1.
        env = (r2 * r2) * (gap * gap * gap)
        cols = [env]
        if self.num_unknowns >= 2:
            cols.append(env * sin_th)
        if self.num_unknowns >= 3:
            cols.append(env * cos_th)
        return jnp.stack(cols[: self.num_unknowns], axis=-1)

    def gate(self, coords: Array, /) -> Array:
        r2 = jnp.sum(coords * coords, axis=-1)
        return jnp.asarray(1.0, dtype=coords.dtype) - r2


@pytest.mark.strict_jax
def test_disk_partial_arc_mixed_bc_annihilates_dirichlet_flux() -> None:
    alpha = math.pi / 3.0
    m = 3
    m_aux = (
        10  # Degree-9 Legendre flux basis on Dirichlet arc [-alpha, alpha] (err < 1e-11)
    )
    n_arc_d = 28
    n_arc_n = 36

    # Build Legendre auxiliary basis on Dirichlet arc [-alpha, alpha]
    th_d, w_d = _gl_interval(-alpha, alpha, n_arc_d)
    tau_d = th_d / alpha
    leg_d = np.polynomial.legendre.legvander(tau_d, m_aux - 1).astype(np.float64)
    coords_d = np.stack([np.cos(th_d), np.sin(th_d)], axis=-1)
    patch_d = BoundaryPatchQuadrature(coords_d, coords_d, w_d, aux_bases={"dn_u": leg_d})
    patch_n = _disk_arc_quadrature(alpha, 2.0 * math.pi - alpha, n_arc_n)

    # Interior quadrature split cleanly across angular arcs to resolve the C^2 arc junction!
    r_q, wr_q = _gl_interval(0.0, 1.0, 16)
    th_n, w_n = _gl_interval(alpha, 2.0 * math.pi - alpha, n_arc_n)
    th_all = np.concatenate([th_d, th_n])
    wth_all = np.concatenate([w_d, w_n])
    rr, tt = np.meshgrid(r_q, th_all, indexing="ij")
    vol_coords = np.stack([rr * np.cos(tt), rr * np.sin(tt)], axis=-1).reshape((-1, 2))
    vol_weights = ((r_q * wr_q)[:, None] * wth_all[None, :]).reshape((-1,))
    vol_q = VolumeQuadrature(vol_coords, vol_weights)

    identity = EllipticGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            "dirichlet_arc": (TraceComponent("dirichlet", 0, "u"),),
            "neumann_arc": (TraceComponent("neumann", 1, "dn_u"),),
        },
        unknown_encoded={"neumann_arc": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"dirichlet_arc": (TraceComponent("neumann", 1, "dn_u"),)},
        patch_order=("dirichlet_arc", "neumann_arc"),
    )
    # p = 1 + 2 * 8 = 17 tests, m_aux = 10 -> n = 7 >= m = 3 (projected / least-squares).
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, 0.0, max_order=8)
    lift = _DiskPartialArcLift(alpha, num_unknowns=m)
    prep = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift,
            volume_quadrature=vol_q,
            boundary_quadrature={"dirichlet_arc": patch_d, "neumann_arc": patch_n},
            rule="projected",
            is_linear=False,
        )
    )
    assert prep.num_aux == m_aux
    assert prep.num_reduced == basis.rank - prep.rank_B_prime
    assert float(np.linalg.norm(np.asarray(prep.T @ prep.B_prime))) < 1e-13

    z_exact = jnp.asarray([0.6, -0.35, 0.25], dtype=jnp.float64)

    def g_dirichlet(xy: Array) -> Array:
        return 0.5 + 0.3 * xy[..., 0] - 0.2 * xy[..., 1]

    def u_exact_pt(pt: Array) -> Array:
        return g_dirichlet(pt) + jnp.dot(lift.basis(pt), z_exact) + 0.15 * lift.gate(pt)

    def u_exact(xy: Array) -> Array:
        return g_dirichlet(xy) + lift.basis(xy) @ z_exact + 0.15 * lift.gate(xy)

    def lap_u_exact(xy: Array) -> Array:
        def _lap_pt(pt: Array) -> Array:
            return jnp.trace(jax.jacfwd(jax.jacfwd(u_exact_pt))(pt))

        return jax.vmap(_lap_pt)(xy)

    def dn_neumann(xy: Array, normals: Array) -> Array:
        grads = jax.vmap(jax.grad(u_exact_pt))(xy)
        return jnp.sum(grads * normals, axis=-1)

    forcing_vol = -lap_u_exact(prep.volume_coords) + 0.2 * (
        u_exact(prep.volume_coords) ** 2
    )

    def q_nl(u: Array, xy: Array) -> Array:
        del xy
        return 0.2 * u * u - forcing_vol

    report = prep.audit_exact_solution(
        u_exact,
        q_nl,
        {"dirichlet_fn": g_dirichlet, "neumann_arc": {"dn_u": dn_neumann}},
        z_exact=z_exact,
        tolerance=1e-7,
    )
    assert bool(report.certified)
    assert float(report.residual_norm) < 1e-8
    assert float(report.z_error) < 1e-7


# ---------------------------------------------------------------------------
# 5. 2D Square Oscillatory Poisson (nu = 32) via PreparedInterpolatoryMoments
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_square_oscillatory_poisson_nu32_interpolatory_moments() -> None:
    nu_max = 32
    basis = SeparatedHarmonicTestBasis((0.0, 1.0), (0.0, 1.0), max_frequency=nu_max)
    p = basis.rank  # 2 * (32 + 32) = 128

    # Build factorized interpolatory moments directly from SeparatedHarmonicTestBasis factors.
    n_grid = 20
    base_axis = InterpolatoryAxisSpec(
        0.0, 1.0, n_grid, node_rule="gauss-legendre", fine_quadrature_order=32
    )
    sub = base_axis.auto_fine_subintervals(float(nu_max))
    axis_x = InterpolatoryAxisSpec(
        0.0,
        1.0,
        n_grid,
        node_rule="gauss-legendre",
        fine_subintervals=sub,
        fine_quadrature_order=32,
    )
    axis_y = InterpolatoryAxisSpec(
        0.0,
        1.0,
        n_grid,
        node_rule="gauss-legendre",
        fine_subintervals=sub,
        fine_quadrature_order=32,
    )
    factors = basis.separable_factors()

    def _fx(x_np: np.ndarray) -> np.ndarray:
        x_j = jnp.asarray(x_np, dtype=jnp.float64)
        return np.stack(
            [np.asarray(fx(x_j), dtype=np.float64) for fx, _ in factors], axis=0
        )

    def _fy(y_np: np.ndarray) -> np.ndarray:
        y_j = jnp.asarray(y_np, dtype=jnp.float64)
        return np.stack(
            [np.asarray(fy(y_j), dtype=np.float64) for _, fy in factors], axis=0
        )

    interp_moments = prepare_interpolatory_moments(
        InterpolatoryMomentPlan.from_separable_factors(
            (axis_x, axis_y), (_fx, _fy), num_tests=p
        )
    )

    # High-order composite Gauss-Legendre along the 4 edges to integrate sin(32 pi s) exactly!
    sub_b = sub
    ref_t, ref_w = np.polynomial.legendre.leggauss(24)
    edges_s: list[np.ndarray] = []
    edges_w: list[np.ndarray] = []
    for k in range(sub_b):
        a_k = k / sub_b
        b_k = (k + 1) / sub_b
        edges_s.append(0.5 * (b_k - a_k) * ref_t + 0.5 * (a_k + b_k))
        edges_w.append(0.5 * (b_k - a_k) * ref_w)
    s_b = np.concatenate(edges_s).astype(np.float64)
    w_b = np.concatenate(edges_w).astype(np.float64)
    zeros = np.zeros_like(s_b)
    ones = np.ones_like(s_b)
    bnd_quad = {
        "west": BoundaryPatchQuadrature(
            np.stack([zeros, s_b], axis=-1),
            np.stack([-ones, zeros], axis=-1),
            w_b,
        ),
        "east": BoundaryPatchQuadrature(
            np.stack([ones, s_b], axis=-1),
            np.stack([ones, zeros], axis=-1),
            w_b,
        ),
        "south": BoundaryPatchQuadrature(
            np.stack([s_b, zeros], axis=-1),
            np.stack([zeros, -ones], axis=-1),
            w_b,
        ),
        "north": BoundaryPatchQuadrature(
            np.stack([s_b, ones], axis=-1),
            np.stack([zeros, ones], axis=-1),
            w_b,
        ),
    }

    # On [0, 1]^2, SeparatedHarmonicTestBasis vanishes on all 4 edges for its sine axis
    # and vanishes on opposite edges; with prescribed u and dn_u, m = 0 verifies exact nu=32 GR!
    identity = EllipticGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            edge: (
                TraceComponent("dirichlet", 0, "u"),
                TraceComponent("neumann", 1, "dn_u"),
            )
            for edge in ("west", "east", "south", "north")
        },
        patch_order=("west", "east", "south", "north"),
    )
    lift = TransfiniteCoonsLift(x_bounds=(0.0, 1.0), y_bounds=(0.0, 1.0))
    prep = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift,
            volume_quadrature=interp_moments,
            boundary_quadrature=bnd_quad,
            rule="root",
            is_linear=True,
        )
    )

    # Smooth exact solution whose high-frequency nu=32 moments are tested!
    def u_osc(xy: Array) -> Array:
        x, y = xy[..., 0], xy[..., 1]
        return jnp.exp(0.6 * x) * jnp.cos(2.0 * y) + 0.5 * (x * x) * (y * y)

    def dn_osc(xy: Array, normals: Array) -> Array:
        x, y = xy[..., 0], xy[..., 1]
        du_dx = 0.6 * jnp.exp(0.6 * x) * jnp.cos(2.0 * y) + x * (y * y)
        du_dy = -2.0 * jnp.exp(0.6 * x) * jnp.sin(2.0 * y) + (x * x) * y
        return normals[..., 0] * du_dx + normals[..., 1] * du_dy

    def q_poisson(u: Array, xy: Array) -> Array:
        del u
        x, y = xy[..., 0], xy[..., 1]
        lap = (0.36 - 4.0) * jnp.exp(0.6 * x) * jnp.cos(2.0 * y) + y * y + x * x
        return lap  # -Delta u + q = 0 -> q = +Delta u

    report = prep.audit_exact_solution(
        u_osc,
        q_poisson,
        {"dirichlet_fn": u_osc, "dn_u": dn_osc},
        tolerance=1e-10,
    )
    assert bool(report.certified)
    assert float(report.residual_norm) < 1e-10


# ---------------------------------------------------------------------------
# 6. 3D Ball Pure Neumann & Shifted Helmholtz / HarmonicPolynomialBasis
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_3d_ball_pure_neumann_and_shifted_helmholtz() -> None:
    vol_q = _ball_volume_quadrature(n_r=8, n_mu=10, n_phi=16)
    bnd_q = {"boundary": _ball_boundary_quadrature(n_mu=12, n_phi=20)}
    lift = HarmonicBallLift(
        center=(0.0, 0.0, 0.0), radius=1.0, max_degree=2, gate_order=1
    )
    m = lift.num_unknowns  # (2 + 1)^2 = 9
    assert m == 9

    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )

    # Part A: Pure Neumann nonlinear reaction with ModifiedHelmholtzRadialBasis (kappa=0)
    basis_rad = ModifiedHelmholtzRadialBasis((0.0, 0.0, 0.0), 1.0, 0.0, max_order=2)
    prep_rad = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=EllipticGreenIdentity(3, shift=0.0),
            partition=partition,
            test_basis=basis_rad,
            lift=lift,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            rule="root",
            is_linear=False,
        )
    )
    assert prep_rad.linear_kernel_dim == 1

    z_exact = jnp.asarray(
        [1.1, -0.3, 0.4, 0.2, -0.15, 0.12, -0.08, 0.18, -0.1], dtype=jnp.float64
    )

    def u_exact(xyz: Array) -> Array:
        r2 = jnp.sum(xyz * xyz, axis=-1)
        return lift.basis(xyz) @ z_exact + 0.2 * (1.0 - r2)

    def dn_exact(xyz: Array, normals: Array) -> Array:
        def _u_pt(pt: Array) -> Array:
            return jnp.dot(lift.basis(pt), z_exact) + 0.2 * (1.0 - jnp.sum(pt * pt))

        grads = jax.vmap(jax.grad(_u_pt))(xyz)
        return jnp.sum(grads * normals, axis=-1)

    # -Delta(0.2 (1 - r^2)) = 0.2 * 6 = 1.2 in 3D!
    def q_nl(u: Array, xyz: Array) -> Array:
        u_ex = u_exact(xyz)
        return u + u * u * u - (1.2 + u_ex + u_ex * u_ex * u_ex)

    report_rad = prep_rad.audit_exact_solution(
        u_exact, q_nl, {"dn_u": dn_exact}, z_exact=z_exact, tolerance=1e-10
    )
    assert bool(report_rad.certified)
    assert float(report_rad.z_error) < 1e-10

    # Part B: 3D shifted modified Helmholtz linear fast path (kappa = 1.2)
    kappa = 1.2
    basis_mh = ModifiedHelmholtzRadialBasis((0.0, 0.0, 0.0), 1.0, kappa, max_order=2)
    prep_mh = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=EllipticGreenIdentity(3, shift=kappa * kappa),
            partition=partition,
            test_basis=basis_mh,
            lift=lift,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            rule="root",
            is_linear=True,
        )
    )
    assert prep_mh.linear_kernel_dim == 0
    report_mh = prep_mh.audit_exact_solution(
        u_exact,
        lambda u, xyz: -(1.2 + (kappa * kappa) * u_exact(xyz)),
        {"dn_u": dn_exact},
        z_exact=z_exact,
        tolerance=1e-10,
    )
    assert bool(report_mh.certified)
    assert int(report_mh.solution.evidence.iterations) == 0
    assert float(report_mh.z_error) < 1e-10


@pytest.mark.strict_jax
def test_3d_ball_harmonic_polynomial_basis_ad_traces() -> None:
    """Exercise AD trace evaluation through HarmonicPolynomialBasis (native dtype promotion)."""
    vol_q = _ball_volume_quadrature(n_r=8, n_mu=10, n_phi=16)
    bnd_q = {"boundary": _ball_boundary_quadrature(n_mu=12, n_phi=20)}
    lift = HarmonicBallLift(
        center=(0.0, 0.0, 0.0), radius=1.0, max_degree=2, gate_order=1
    )
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    z_exact = jnp.asarray(
        [1.1, -0.3, 0.4, 0.2, -0.15, 0.12, -0.08, 0.18, -0.1], dtype=jnp.float64
    )

    def u_exact(xyz: Array) -> Array:
        r2 = jnp.sum(xyz * xyz, axis=-1)
        return lift.basis(xyz) @ z_exact + 0.2 * (1.0 - r2)

    def dn_exact(xyz: Array, normals: Array) -> Array:
        def _u_pt(pt: Array) -> Array:
            return jnp.dot(lift.basis(pt), z_exact) + 0.2 * (1.0 - jnp.sum(pt * pt))

        grads = jax.vmap(jax.grad(_u_pt))(xyz)
        return jnp.sum(grads * normals, axis=-1)

    def q_nl(u: Array, xyz: Array) -> Array:
        u_ex = u_exact(xyz)
        return u + u * u * u - (1.2 + u_ex + u_ex * u_ex * u_ex)

    basis_poly = HarmonicPolynomialBasis(3, 2)
    prep_poly = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=EllipticGreenIdentity(3, shift=0.0),
            partition=partition,
            test_basis=basis_poly,
            lift=lift,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            rule="root",
            is_linear=False,
        )
    )
    report_poly = prep_poly.audit_exact_solution(
        u_exact, q_nl, {"dn_u": dn_exact}, z_exact=z_exact, tolerance=1e-10
    )
    assert bool(report_poly.certified)
    assert float(report_poly.z_error) < 1e-10


# ---------------------------------------------------------------------------
# 7. Biharmonic 2D Disk (BiharmonicGreenIdentity + PolyharmonicAlmansiBasis)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_biharmonic_2d_disk_global_relation_completion() -> None:
    # Biharmonic Delta^2 u + q[u] = 0 on unit disk with Navier (simply supported) BCs:
    # u and lap_u prescribed, dn_u unknown_encoded via CauchyTraceLift, dn_lap_u unknown_auxiliary!
    max_mode = 2
    m = 1 + 2 * max_mode  # 5 Neumann trace modes: 1, cos(t), sin(t), cos(2t), sin(2t)
    m_aux = 1 + 2 * max_mode  # 5 auxiliary dn_lap_u modes

    def psi_disk(xy: Array) -> Array:
        return 0.5 * (jnp.sum(xy * xy, axis=-1) - 1.0)

    harm_lift_for_modes = HarmonicDiskLift(max_mode=max_mode, gate_order=1)

    lift = CauchyTraceLift(
        2,
        psi_disk,
        neumann_basis_fn=harm_lift_for_modes.basis,
        num_neumann_unknowns=m,
    )
    assert lift.gate_vanishing_order == 2
    assert lift.num_unknowns == m

    vol_q = _disk_volume_quadrature(n_r=14, n_theta=28)
    theta = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False, dtype=np.float64)
    coords_b = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    aux_dn_lap = np.asarray(
        harm_lift_for_modes.basis(jnp.asarray(coords_b, dtype=jnp.float64)),
        dtype=np.float64,
    )
    bnd_q = {
        "boundary": BoundaryPatchQuadrature(
            coords_b,
            coords_b,
            np.full((36,), 2.0 * math.pi / 36.0, dtype=np.float64),
            aux_bases={"dn_lap_u": aux_dn_lap},
        )
    }

    identity = BiharmonicGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            "boundary": (
                TraceComponent("dirichlet", 0, "u"),
                TraceComponent("laplacian", 2, "lap_u"),
            )
        },
        unknown_encoded={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_auxiliary={
            "boundary": (TraceComponent("normal_laplacian", 3, "dn_lap_u"),)
        },
        patch_order=("boundary",),
    )
    # PolyharmonicAlmansiBasis(2, 2, max_mode): rank = 5 (harmonic) + 5 (r^2 * harmonic) = 10.
    # m_aux = 5 -> n = 10 - 5 = 5 == m!
    basis = PolyharmonicAlmansiBasis(2, 2, max_mode)
    prep = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            rule="root",
            is_linear=True,
        )
    )
    assert prep.num_aux == m_aux
    assert prep.num_reduced == m
    assert float(np.linalg.norm(np.asarray(prep.T @ prep.B_prime))) < 1e-13

    z_exact = jnp.asarray([0.5, -0.3, 0.25, 0.15, -0.1], dtype=jnp.float64)

    def g_dir(xy: Array) -> Array:
        return 0.4 + 0.2 * xy[..., 0] - 0.15 * xy[..., 1]

    bd_dir = {"dirichlet_fn": g_dir}

    def u_exact_pt(pt: Array) -> Array:
        return (
            lift.particular(pt, bd_dir)
            + jnp.dot(lift.basis(pt), z_exact)
            + 0.3 * lift.gate(pt)
        )

    def u_exact(xy: Array) -> Array:
        return (
            lift.particular(xy, bd_dir) + lift.basis(xy) @ z_exact + 0.3 * lift.gate(xy)
        )

    def lap_pt(pt: Array) -> Array:
        return jnp.trace(jax.jacfwd(jax.jacfwd(u_exact_pt))(pt))

    def bilap_pt(pt: Array) -> Array:
        return jnp.trace(jax.jacfwd(jax.jacfwd(lap_pt))(pt))

    lap_b = jax.vmap(lap_pt)(jnp.asarray(coords_b, dtype=jnp.float64))
    bilap_vol = jax.vmap(bilap_pt)(prep.volume_coords)

    report = prep.audit_exact_solution(
        u_exact,
        lambda u, xy: -bilap_vol,
        {"dirichlet_fn": g_dir, "lap_u": lap_b},
        z_exact=z_exact,
        tolerance=1e-10,
    )
    assert bool(report.certified)
    assert float(report.residual_norm) < 1e-10
    assert float(report.z_error) < 1e-10


# ---------------------------------------------------------------------------
# 8. Implicit Stage Time-Stepping (1D Heat & 1D KdV, theta_shift in {0, 1})
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize("theta_shift", [0.0, 1.0], ids=["theta0", "theta1"])
def test_prepare_stage_global_relation_1d_heat(theta_shift: float) -> None:
    # Backward Euler stage for 1D heat: (-d_x^2 + 1/dt) u = F_stage on [0, 1].
    # Prescribed: u(0) = g_0, u'(1) = h_1; unknown_encoded: u(1); unknown_auxiliary: u'(0).
    dt = 0.2
    vol_x, vol_w = _gl_interval(0.0, 1.0, 20)
    vol_q = VolumeQuadrature(vol_x[:, None], vol_w)
    spatial_id = OrderR1DGreenIdentity((0.0, 0.0, -1.0), shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (TraceComponent("derivative", 1, "d1_u"),),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    bnd_q = _interval_endpoint_quadratures(
        0.0, 1.0, left_aux={"d1_u": np.ones((1, 1), dtype=np.float64)}
    )

    def basis_factory(total_shift: float | complex) -> DispersionExponentialTestBasis:
        return DispersionExponentialTestBasis(
            (0.0, 1.0), (0.0, 0.0, -1.0), shift=total_shift
        )

    prep = prepare_stage_global_relation(
        spatial_id,
        partition,
        basis_factory,
        lift,
        vol_q,
        bnd_q,
        dt=dt,
        theta_shift=theta_shift,
        rule="root",
        is_linear=True,
    )

    # Exact stage solution u(x) = cos(1.3 x) + 0.4 x^2
    def u_exact(x: Array) -> Array:
        xv = x[..., 0]
        return jnp.cos(1.3 * xv) + 0.4 * xv * xv

    def f_stage(x: Array) -> Array:
        xv = x[..., 0]
        u = u_exact(x)
        u_xx = -1.69 * jnp.cos(1.3 * xv) + 0.8
        return -u_xx + u / dt

    z_exact = jnp.asarray([math.cos(1.3) + 0.4], dtype=jnp.float64)
    bd = {
        "left_0": 1.0,
        "right:d1_u": -1.3 * math.sin(1.3) + 0.8,
    }
    report = prep.audit_exact_solution(
        u_exact,
        lambda u, x: -f_stage(x),
        bd,
        z_exact=z_exact,
        tolerance=1e-11,
    )
    assert bool(report.certified)
    assert int(report.solution.evidence.iterations) == 0
    assert float(report.residual_norm) < 1e-11
    assert float(report.z_error) < 1e-11


@pytest.mark.strict_jax
@pytest.mark.parametrize("theta_shift", [0.0, 1.0], ids=["theta0", "theta1"])
def test_prepare_stage_global_relation_1d_kdv_conservative_flux(
    theta_shift: float,
) -> None:
    # Implicit stage for 1D KdV: (d_x^3 + 1/dt) u + d_x(3 u^2) = F_stage on [0, 1].
    # Cauchy traces: u, d1_u, d2_u.
    # Left: u prescribed, d1_u and d2_u auxiliary (2 aux).
    # Right: u unknown_encoded (m=1), d1_u prescribed, d2_u prescribed (so m'=2, p=3 -> n=1=m!).
    dt = 0.25
    vol_x, vol_w = _gl_interval(0.0, 1.0, 24)
    vol_q = VolumeQuadrature(vol_x[:, None], vol_w)
    kdv_id = OrderR1DGreenIdentity(
        (0.0, 0.0, 0.0, 1.0),
        shift=0.0,
        conservative_flux=lambda u: 3.0 * u * u,
        flux_id="kdv_quadratic_flux",
    )
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (
                TraceComponent("derivative", 1, "d1_u"),
                TraceComponent("derivative", 2, "d2_u"),
            ),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={
            "left": (
                TraceComponent("derivative", 1, "d1_u"),
                TraceComponent("derivative", 2, "d2_u"),
            )
        },
        patch_order=("left", "right"),
    )
    lift = EndpointHermiteLift(
        0.0, 1.0, order=3, left_order=1, right_order=2, unknown_jets=(("right", 0),)
    )
    bnd_q = _interval_endpoint_quadratures(
        0.0,
        1.0,
        left_aux={
            "d1_u": np.ones((1, 1), dtype=np.float64),
            "d2_u": np.ones((1, 1), dtype=np.float64),
        },
    )

    def basis_factory(total_shift: float | complex) -> DispersionExponentialTestBasis:
        return DispersionExponentialTestBasis(
            (0.0, 1.0), (0.0, 0.0, 0.0, 1.0), shift=total_shift
        )

    prep = prepare_stage_global_relation(
        kdv_id,
        partition,
        basis_factory,
        lift,
        vol_q,
        bnd_q,
        dt=dt,
        theta_shift=theta_shift,
        rule="root",
        is_linear=False,
    )
    assert prep.has_conservative_flux
    assert prep.num_reduced == 1

    # Exact smooth solution u(x) = 0.25 * (1 + 0.5 x + 0.3 x^2 - 0.2 x^3 + 0.1 x^4)
    def u_exact(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (1.0 + 0.5 * xv + 0.3 * xv**2 - 0.2 * xv**3 + 0.1 * xv**4)

    def u_x(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (0.5 + 0.6 * xv - 0.6 * xv**2 + 0.4 * xv**3)

    def u_xx(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (0.6 - 1.2 * xv + 1.2 * xv**2)

    def u_xxx(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (-1.2 + 2.4 * xv)

    def f_stage(x: Array) -> Array:
        u = u_exact(x)
        return u_xxx(x) + u / dt + 6.0 * u * u_x(x)

    x1 = jnp.asarray([[1.0]], dtype=jnp.float64)
    x0 = jnp.asarray([[0.0]], dtype=jnp.float64)
    z_exact = jnp.asarray([float(u_exact(x1)[0])], dtype=jnp.float64)
    bd = {
        "left_0": float(u_exact(x0)[0]),
        "right_1": float(u_x(x1)[0]),
        "right:d2_u": float(u_xx(x1)[0]),
    }
    report = prep.audit_exact_solution(
        u_exact,
        lambda u, x: -f_stage(x),
        bd,
        z_exact=z_exact,
        tolerance=1e-10,
    )
    assert bool(report.certified)
    assert float(report.residual_norm) < 1e-10
    assert float(report.z_error) < 1e-10


@pytest.mark.strict_jax
def test_evolution_green_identity_spacetime_projected_completion() -> None:
    """Space-time EvolutionGreenIdentity assembling J_end with SpaceTimeIncrementalLift."""
    t0, t1 = 0.0, 0.5
    spatial_id = OrderR1DGreenIdentity((0.0, 0.0, -0.5), shift=0.0)
    evo_id = EvolutionGreenIdentity(spatial_id, window_ends=(t1,), t_start=t0)
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (TraceComponent("derivative", 1, "d1_u"),),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    sp_lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    st_lift = SpaceTimeIncrementalLift(sp_lift, t0=t0, t1=t1, num_time_modes=2)
    assert st_lift.num_unknowns == 2

    x_q, wx_q = _gl_interval(0.0, 1.0, 12)
    t_q, wt_q = _gl_interval(t0, t1, 10)
    xx, tt = np.meshgrid(x_q, t_q, indexing="ij")
    vol_xt = np.stack([xx, tt], axis=-1).reshape((-1, 2))
    vol_w = (wx_q[:, None] * wt_q[None, :]).reshape((-1,))
    vol_q = VolumeQuadrature(vol_xt, vol_w)
    term_q = VolumeQuadrature(x_q[:, None], wx_q)
    init_q = VolumeQuadrature(x_q[:, None], wx_q)

    # 3 Legendre time modes for auxiliary u_x(0, t)
    tau_t = 2.0 * (t_q - t0) / (t1 - t0) - 1.0
    aux_left = np.polynomial.legendre.legvander(tau_t, 2).astype(np.float64)
    bnd_q = {
        "left": BoundaryPatchQuadrature(
            np.stack([np.zeros_like(t_q), t_q], axis=-1),
            np.full((t_q.size, 1), -1.0, dtype=np.float64),
            wt_q,
            aux_bases={"d1_u": aux_left},
        ),
        "right": BoundaryPatchQuadrature(
            np.stack([np.ones_like(t_q), t_q], axis=-1),
            np.full((t_q.size, 1), 1.0, dtype=np.float64),
            wt_q,
        ),
    }
    # 5 complex wavenumbers -> 10 real test modes, m'=3 -> n=7 >= m=2!
    basis = SpaceTimeDispersionBasis(
        (0.0, 1.0),
        (0.0, 0.0, -0.5),
        (1.0, 2.0, 3.0, 4.0, 5.0),
        t_start=t0,
        t_end=t1,
    )
    prep = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=evo_id,
            partition=partition,
            test_basis=basis,
            lift=st_lift,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            terminal_quadrature=term_q,
            initial_quadrature=init_q,
            rule="projected",
            is_linear=True,
        )
    )
    assert prep.J_end is not None
    assert prep.end_coords is not None
    assert prep.rank_K_star == st_lift.num_unknowns

    # Exact polynomial in (x, t): u(x, t) = (1 + 0.3 x) + 0.4 s(t) x + 0.2 s(t)(2 s(t) - 1) x
    # so u(0, t) = 1, u(x, 0) = 1 + 0.3 x, unknown right trace z_exact = [0.4, 0.2]!
    z_exact = jnp.asarray([0.4, 0.2], dtype=jnp.float64)

    def u0_fn(x: Array) -> Array:
        return 1.0 + 0.3 * x[..., 0]

    def u_exact(xt: Array) -> Array:
        x = xt[..., 0]
        t = xt[..., 1]
        s = (t - t0) / (t1 - t0)
        return (1.0 + 0.3 * x) + x * s * (0.4 + 0.2 * (2.0 * s - 1.0))

    def f_forcing(xt: Array) -> Array:
        # d_t u - 0.5 u_xx = d_t u (since u is linear in x -> u_xx = 0!)
        x = xt[..., 0]
        t = xt[..., 1]
        s = (t - t0) / (t1 - t0)
        du_ds = x * (0.4 + 0.2 * (4.0 * s - 1.0))
        return du_ds / (t1 - t0)

    def ux_right(xt: Array) -> Array:
        t = xt[..., 1]
        s = (t - t0) / (t1 - t0)
        return 0.3 + s * (0.4 + 0.2 * (2.0 * s - 1.0))

    report = prep.audit_exact_solution(
        u_exact,
        lambda u, xt: -f_forcing(xt),
        {"initial_fn": u0_fn, "right:d1_u": ux_right},
        z_exact=z_exact,
        tolerance=1e-10,
    )
    assert bool(report.certified)
    assert float(report.residual_norm) < 1e-10
    assert float(report.z_error) < 1e-10


# ---------------------------------------------------------------------------
# 9. End-to-End GlobalRelationCompletion in EnforcementProgram & FunctionalSolver
# ---------------------------------------------------------------------------


def _1d_field_condition(
    domain: Interval1d,
    condition_id: str,
    *,
    quantifier: ConditionQuantifier = ConditionQuantifier.deterministic,
) -> Condition:
    support = domain.component()
    codomain = FieldCodomain(support)
    spec = ProductFieldSpec((FieldSpec("u", codomain),))

    def _id_op(
        values: Mapping[str, Any], *, key: Any | None = None, **kwargs: Any
    ) -> DomainFunction:
        del key, kwargs
        return values["u"]

    return Condition(
        condition_id,
        spec,
        CallableConditionOperator(_id_op),
        codomain,
        Equality(),
        quantifier=quantifier,
    )


@final
class _NaNOnAttemptTerm(AbstractScalarTerm):
    """Return NaN on one designated attempt iteration to test rollback."""

    inner: phx.terms.ResidualPenalty
    nan_iteration: float = eqx.field(static=True)
    fields: tuple[str, ...] = eqx.field(static=True)
    label: str | None = eqx.field(static=True)

    def __init__(self, inner: phx.terms.ResidualPenalty, nan_iteration: float) -> None:
        self.inner = inner
        self.nan_iteration = float(nan_iteration)
        self.fields = inner.fields
        self.label = inner.label

    def loss(
        self,
        functions: Mapping[str, DomainFunction],
        /,
        *,
        key: Any = None,
        iter_: Any = None,
        **kwargs: Any,
    ) -> Array:
        val = jnp.asarray(
            self.inner.loss(functions, key=key, iter_=iter_, **kwargs),
            dtype=jnp.float64,
        )
        if iter_ is None:
            return val
        trig = jnp.asarray(iter_, dtype=jnp.float64) == jnp.asarray(
            self.nan_iteration, dtype=jnp.float64
        )
        return jnp.where(trig, jnp.asarray(jnp.nan, dtype=jnp.float64), val)


def _build_1d_completion_solver(
    *,
    seed: int = 0,
    hidden_sizes: tuple[int, ...] = (12,),
) -> tuple[FunctionalSolver, GlobalRelationCompletion, Callable[[Array], Array], Array]:
    """1D nonlinear reaction-diffusion: (-d_x^2 + 1) u + 0.5 u^3 = F on [0, 1]."""
    prep, _ = _build_1d_mixed_problem(rule="root", is_linear=False, shift=1.0)

    # Exact solution: u*(x) = 1.0 + 0.5 x + 0.35 x (1 - x)
    # u*(0) = 1.0 (prescribed), u*'(1) = 0.5 - 0.35 = 0.15 (prescribed), u*(1) = 1.5 (unknown z*!).
    def u_star(x: Array) -> Array:
        xv = x[..., 0]
        return 1.0 + 0.5 * xv + 0.35 * xv * (1.0 - xv)

    def f_rhs(x: Array) -> Array:
        u = u_star(x)
        # -u'' = +0.7
        return 0.7 + u + 0.5 * u * u * u

    def q_nl(u: Array, x: Array) -> Array:
        return 0.5 * u * u * u - f_rhs(x)

    boundary_data = {"left_0": 1.0, "right:d1_u": 0.15}
    completion = GlobalRelationCompletion(
        prep,
        source_field="u",
        nonlinear_term=q_nl,
        boundary_data=boundary_data,
        solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
    )

    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=hidden_sizes,
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(seed),
    )
    functions = {"u": domain.Model("x")(model)}
    cond = _1d_field_condition(domain, "gr-1d-mixed")
    program = EnforcementProgram.build(
        functions=functions,
        specs=(EnforcementSpec(cond, realization=completion),),
    )
    f_field = domain.Function("x")(lambda x: f_rhs(x[None])[0])

    def pde_residual(u: DomainFunction) -> DomainFunction:
        uxx = phx.operators.differential.laplacian(u)
        return -uxx + u + 0.5 * (u * u * u) - f_field

    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(18), key=jr.key(77))
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), pde_residual),
        source,
        label="pde",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,), enforcement=program)
    z_exact = jnp.asarray([1.5], dtype=jnp.float64)
    return solver, completion, u_star, z_exact


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("opt_name", "optim", "num_iter"),
    [
        ("ssbroyden", phx.optim.SSBroyden(), 80),
        ("gauss_newton", phx.optim.GaussNewton(), 20),
    ],
    ids=["ssbroyden", "gauss_newton"],
)
def test_end_to_end_global_relation_completion_in_functional_solver(
    opt_name: str, optim: Any, num_iter: int
) -> None:
    del opt_name
    solver, completion, u_star, z_exact = _build_1d_completion_solver(
        seed=3, hidden_sizes=(10,)
    )
    loss_before = float(solver.loss(key=jr.key(5)))
    trained = solver.solve(
        num_iter=num_iter,
        optim=optim,
        training=FunctionalTrainingPlan(),
        seed=0,
        jit=True,
        keep_best=True,
        log_every=0,
    )
    loss_after = float(trained.loss(key=jr.key(5)))
    assert loss_after < 1e-8
    assert loss_after < 1e-4 * loss_before

    # Verify committed state warm-starts realization and reproduces u*(1) = 1.5!
    assert trained.training_state is not None
    enf_state = trained.training_state.enforcement_state
    assert isinstance(enf_state, EnforcementState)
    rstate = enf_state.realizations["gr-1d-mixed"]

    # Verify warm-start drops Newton iterations when starting from committed state!
    cond = _1d_field_condition(Interval1d(0.0, 1.0), "gr-1d-mixed")
    ctx_cold = ConditionEvaluationContext(cond, accepted_step=0)
    res_cold = completion.realize(trained.functions, state=None, context=ctx_cold)
    assert res_cold.successful
    assert isinstance(res_cold.evidence, GlobalRelationEvidence)
    cold_iters = int(res_cold.evidence.iterations)

    ctx_warm = ConditionEvaluationContext(cond, accepted_step=rstate.accepted_step + 1)
    res_warm = completion.realize(trained.functions, state=rstate, context=ctx_warm)
    assert res_warm.successful
    assert isinstance(res_warm.evidence, GlobalRelationEvidence)
    warm_iters = int(res_warm.evidence.iterations)
    assert cold_iters >= 2
    assert warm_iters == 0

    # Verify completed DomainFunction matches u_star across [0, 1] including right trace u*(1)!
    assert res_warm.fields is not None
    u_completed = res_warm.fields["u"]
    eval_x = jnp.linspace(0.0, 1.0, 21, dtype=jnp.float64)[:, None]
    eval_batch = Interval1d(0.0, 1.0).component().points({"x": eval_x})
    u_pred = jnp.asarray(u_completed(eval_batch).data, dtype=jnp.float64)
    np.testing.assert_allclose(u_pred, u_star(eval_x), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(u_pred[-1:], z_exact, rtol=1e-4, atol=1e-4)


@pytest.mark.strict_jax
def test_global_relation_completion_rollback_on_rejected_trial() -> None:
    base_solver, completion, _, _ = _build_1d_completion_solver(seed=9, hidden_sizes=(6,))
    base_term = base_solver.terms[0]
    assert isinstance(base_term, phx.terms.ResidualPenalty)
    solver_rej = FunctionalSolver(
        functions=base_solver.functions,
        terms=(_NaNOnAttemptTerm(base_term, 2.0),),
        enforcement=base_solver.enforcement,
    )
    trained = solver_rej.solve(
        num_iter=3,
        optim=optax.sgd(1e-2),
        training=FunctionalTrainingPlan(),
        seed=0,
        jit=False,
        keep_best=False,
        log_every=0,
    )
    assert trained.training_state is not None
    assert int(trained.training_diagnostics["optimizer/rejected_attempts_nonfinite"]) == 1
    enf_state = trained.training_state.enforcement_state
    assert isinstance(enf_state, EnforcementState)
    # 3 attempts, 1 rejected -> exactly 2 accepted steps & 2 enforcement commits!
    assert enf_state.accepted_step == 2
    assert enf_state.generation == 2
    rstate = enf_state.realizations["gr-1d-mixed"]
    assert rstate.generation == 2
    cond = _1d_field_condition(Interval1d(0.0, 1.0), "gr-1d-mixed")
    res = completion.realize(
        trained.functions,
        state=rstate,
        context=ConditionEvaluationContext(cond, accepted_step=rstate.accepted_step + 1),
    )
    assert res.successful
    assert res.fields is not None
    eval_batch = (
        Interval1d(0.0, 1.0)
        .component()
        .points({"x": jnp.asarray([[0.5]], dtype=jnp.float64)})
    )
    assert bool(jnp.all(jnp.isfinite(jnp.asarray(res.fields["u"](eval_batch).data))))


# ---------------------------------------------------------------------------
# 10. Batched Completion (Wave 3.1: vmap vs pooled & per-case failure isolation)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize("case_shape", [(5,), (2, 3)], ids=["1d-batch", "2d-batch"])
def test_batched_completion_vmap_vs_pooled_equivalence(
    case_shape: tuple[int, ...],
) -> None:
    prep = _build_disk_neumann_prepared(
        max_mode=1, kappa=1.5, rule="root", is_linear=False
    )
    n_v = prep.volume_coords.shape[0]
    rng = np.random.default_rng(42)
    v_batch = jnp.asarray(0.15 * rng.normal(size=(*case_shape, n_v)), dtype=jnp.float64)
    dn_batch = jnp.asarray(0.3 * rng.normal(size=(*case_shape, 36)), dtype=jnp.float64)
    cfg = GlobalRelationSolverConfig(residual_tolerance=1e-11, max_iterations=25)

    def nl_term(u: Array, xy: Array) -> Array:
        return 0.3 * u * u * u - 0.2 * xy[:, 0]

    res_vmap = complete_global_relation_batch(
        prep, v_batch, nl_term, {"dn_u": dn_batch}, execution="vmap", config=cfg
    )
    res_pool = complete_global_relation_batch(
        prep,
        v_batch,
        nl_term,
        {"dn_u": dn_batch},
        execution="pooled",
        config=cfg,
        lane_count=2,
    )
    assert isinstance(res_vmap, GlobalRelationBatchSolution)
    assert isinstance(res_pool, GlobalRelationBatchSolution)
    assert res_vmap.pool_evidence is None
    assert res_pool.pool_evidence is not None
    assert res_vmap.z.shape == (*case_shape, prep.num_unknowns)
    assert res_pool.z.shape == (*case_shape, prep.num_unknowns)
    assert bool(res_vmap.all_certified)
    assert bool(res_pool.all_certified)
    np.testing.assert_allclose(res_vmap.z, res_pool.z, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        res_vmap.defining_jacobian,
        res_pool.defining_jacobian,
        rtol=1e-10,
        atol=1e-10,
    )

    # Verify batched IFT gradients agree between vmap and pooled!
    def _loss(v_in: Array, exec_mode: BatchExecutionMode) -> Array:
        sol = complete_global_relation_batch(
            prep, v_in, nl_term, {"dn_u": dn_batch}, execution=exec_mode, config=cfg
        )
        return jnp.sum(sol.z * sol.z)

    g_vmap = jax.grad(lambda v: _loss(v, "vmap"))(v_batch)
    g_pool = jax.grad(lambda v: _loss(v, "pooled"))(v_batch)
    np.testing.assert_allclose(g_vmap, g_pool, rtol=1e-9, atol=1e-9)


@pytest.mark.strict_jax
@pytest.mark.parametrize("execution", ["vmap", "pooled"], ids=["vmap", "pooled"])
def test_batched_completion_per_case_failure_isolation(
    execution: BatchExecutionMode,
) -> None:
    prep = _build_disk_neumann_prepared(
        max_mode=1, kappa=1.5, rule="root", is_linear=False
    )
    n_v = prep.volume_coords.shape[0]
    v_batch = jnp.zeros((4, n_v), dtype=jnp.float64)
    # Inject NaN ONLY in case index 2!
    v_batch = v_batch.at[2, 0].set(jnp.nan)
    dn_batch = jnp.zeros((4, 36), dtype=jnp.float64)

    res = complete_global_relation_batch(
        prep,
        v_batch,
        lambda u, xy: 0.2 * u * u * u - 0.1 * xy[:, 0],
        {"dn_u": dn_batch},
        execution=execution,
        lane_count=2,
    )
    assert not bool(res.all_certified)
    assert res.evidence.status is RealizationStatus.NONFINITE
    # Cases 0, 1, 3 are healthy and certified; case 2 is isolated as failed!
    for healthy in (0, 1, 3):
        assert bool(res.evidence.finite[healthy])
        assert bool(res.evidence.converged[healthy])
        assert bool(jnp.all(jnp.isfinite(res.z[healthy])))
    assert not bool(res.evidence.finite[2])
    assert not bool(res.evidence.converged[2])


# ---------------------------------------------------------------------------
# 11. Mandatory Failure, Edge-Case & Fault-Adequacy Tests
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_pure_neumann_linear_without_compatibility_fails_closed() -> None:
    prep = _build_disk_neumann_prepared(
        max_mode=2, kappa=0.0, rule="root", is_linear=True
    )
    assert prep.linear_kernel_dim == 1
    v_vol = jnp.zeros((prep.volume_coords.shape[0],), dtype=jnp.float64)
    # Incompatible Neumann data: int_{dOmega} h ds = 2 pi != 0 with F = 0!
    sol = solve_global_relation(
        prep,
        v_vol,
        lambda u, xy: jnp.zeros_like(u),
        {"dn_u": jnp.ones((36,), dtype=jnp.float64)},
    )
    assert not bool(sol.evidence.converged)
    assert sol.evidence.status in (
        RealizationStatus.SOLVE_FAILED,
        RealizationStatus.NONFINITE,
    )
    assert sol.evidence.sensitivity_status in (
        SensitivityStatus.PRIMAL_FAILED,
        SensitivityStatus.SINGULAR,
        SensitivityStatus.NONFINITE,
    )


@pytest.mark.strict_jax
def test_forced_non_pd_least_squares_rejects_eager_and_masks_traced() -> None:
    # Construct a 2-test, 1-unknown nonlinear least-squares system whose stationary point
    # z* = 0 is a local MAXIMUM (so J_C = J_r^T J_r + sum r_i D^2 r_i < 0 -> non-PD!).
    # r(z) = [z, 1 - 2 z^2]^T -> at z=0: r=[0, 1], J_r=[1, 0]^T, C(0)=0,
    # J_C(0) = 1^2 + 1 * (-4) = -3 < 0!
    vol_x = np.asarray([[0.5]], dtype=np.float64)
    lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    # At x=0.5, lift.basis([[0.5]]) = [[0.5]], so u(z) = 0.5 z when L_0 = 0, v = 0.
    # Choose B = [[1], [0]], W_vol = [[0], [1]] so r(z) = [z, q(0.5 z)]!
    # Pick q(u) = 1 - 8 u^2 = 1 - 2 z^2 -> r(z) = [z, 1 - 2 z^2]!
    prep = PreparedGlobalRelation.from_assembled_operators(
        B=np.asarray([[1.0], [0.0]], dtype=np.float64),
        volume_coords=vol_x,
        volume_test_weights=np.asarray([[0.0], [1.0]], dtype=np.float64),
        lift=lift,
        rhs_evaluator=lambda bd: jnp.zeros((2,), dtype=jnp.float64),
        rule="least-squares",
        is_linear=False,
    )

    def q_non_pd(u: Array, x: Array) -> Array:
        del x
        return 1.0 - 8.0 * u * u

    sol = solve_global_relation(
        prep,
        jnp.zeros((1,), dtype=jnp.float64),
        q_non_pd,
        {},
        z_init=jnp.asarray([0.0], dtype=jnp.float64),
    )
    assert bool(sol.evidence.converged)
    assert float(sol.evidence.min_hessian_eigenvalue) < -2.0
    assert not bool(sol.evidence.pd_certified)
    assert sol.evidence.status is RealizationStatus.VALIDATION_FAILED
    assert sol.evidence.sensitivity_status is SensitivityStatus.SINGULAR

    # Inside GlobalRelationCompletion: eager rejects, traced masks z* to NaN!
    domain = Interval1d(0.0, 1.0)
    cond = _1d_field_condition(domain, "non-pd-ls")
    ctx = ConditionEvaluationContext(cond, accepted_step=0)
    completion = GlobalRelationCompletion(prep, source_field="u", nonlinear_term=q_non_pd)
    zero_field = domain.Function("x")(lambda x: jnp.asarray(0.0, dtype=jnp.float64))

    eager = completion.realize({"u": zero_field}, context=ctx)
    assert not eager.successful
    assert eager.status is RealizationStatus.VALIDATION_FAILED
    assert eager.fields is None
    assert eager.state.phase is RealizationLifecyclePhase.FAILED

    def _traced_eval(scale: Array) -> tuple[Array, Array]:
        field = domain.Function("x")(lambda x: scale * 0.0 * x[0])
        res = completion.realize({"u": field}, context=ctx)
        assert res.fields is not None
        assert isinstance(res.evidence, GlobalRelationEvidence)
        pt = domain.component().points({"x": jnp.asarray([[0.5]], dtype=jnp.float64)})
        return jnp.asarray(
            res.fields["u"](pt).data, dtype=jnp.float64
        ), res.evidence.pd_certified

    val_traced, pd_traced = jax.jit(_traced_eval)(jnp.asarray(1.0, dtype=jnp.float64))
    assert not bool(pd_traced)
    assert bool(jnp.all(jnp.isnan(val_traced)))


@pytest.mark.strict_jax
def test_projected_contraction_rate_diagnostic_exactness() -> None:
    # r(z) = K z + M(z) - b with K = [[2], [0]], W_vol = [[1], [0]], lift.basis([[0.5]]) = [[0.5]].
    # q(u) = c * u -> M(z) = [0.5 c z, 0] -> K^+ D_z M = [[0.25 c]] -> contraction_rate = |0.25 c|!
    vol_x = np.asarray([[0.5]], dtype=np.float64)
    lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    prep = PreparedGlobalRelation.from_assembled_operators(
        B=np.asarray([[2.0], [0.0]], dtype=np.float64),
        volume_coords=vol_x,
        volume_test_weights=np.asarray([[1.0], [0.0]], dtype=np.float64),
        lift=lift,
        rhs_evaluator=lambda bd: jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        rule="projected",
        is_linear=False,
    )
    sol_contract = solve_global_relation(
        prep, jnp.zeros((1,), dtype=jnp.float64), lambda u, x: 1.6 * u, {}
    )
    np.testing.assert_allclose(sol_contract.evidence.contraction_rate, 0.4, rtol=1e-12)
    assert float(sol_contract.evidence.contraction_rate) < 1.0

    sol_expand = solve_global_relation(
        prep, jnp.zeros((1,), dtype=jnp.float64), lambda u, x: 6.0 * u, {}
    )
    np.testing.assert_allclose(sol_expand.evidence.contraction_rate, 1.5, rtol=1e-12)
    assert float(sol_expand.evidence.contraction_rate) > 1.0


@pytest.mark.strict_jax
def test_resource_caps_invalid_selectors_and_validation_refusals() -> None:
    prep_base = _build_disk_neumann_prepared(max_mode=1, kappa=1.0, rule="root")

    # Resource cap refusals: max_unknowns & max_tests
    with pytest.raises(ValueError, match="max_unknowns"):
        PreparedGlobalRelation.from_assembled_operators(
            B=prep_base.B,
            volume_coords=prep_base.volume_coords,
            volume_test_weights=prep_base.volume_test_weights,
            lift=prep_base.lift,
            rhs_evaluator=prep_base.rhs_evaluator,
            max_unknowns=2,
        )
    with pytest.raises(ValueError, match="max_tests"):
        PreparedGlobalRelation.from_assembled_operators(
            B=prep_base.B,
            volume_coords=prep_base.volume_coords,
            volume_test_weights=prep_base.volume_test_weights,
            lift=prep_base.lift,
            rhs_evaluator=prep_base.rhs_evaluator,
            max_tests=2,
        )

    # Invalid closed selectors
    with pytest.raises(ValueError, match="rule"):
        PreparedGlobalRelation.from_assembled_operators(
            B=prep_base.B,
            volume_coords=prep_base.volume_coords,
            volume_test_weights=prep_base.volume_test_weights,
            lift=prep_base.lift,
            rhs_evaluator=prep_base.rhs_evaluator,
            rule="invalid-rule",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="linear_fast_path"):
        GlobalRelationSolverConfig(
            linear_fast_path="sometimes"  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="execution"):
        complete_global_relation_batch(
            prep_base,
            jnp.zeros((2, prep_base.volume_coords.shape[0]), dtype=jnp.float64),
            None,
            {"dn_u": jnp.zeros((2, 36), dtype=jnp.float64)},
            execution="serial",  # ty: ignore[invalid-argument-type]
        )

    # Rank-deficient K_star refused for rule="projected"
    with pytest.raises(ValueError, match="full column rank"):
        _build_disk_neumann_prepared(max_mode=2, kappa=0.0, rule="projected")

    # Exhausted test space refused when B_prime spans all rows
    with pytest.raises(ValueError, match="exhausts all test equations"):
        PreparedGlobalRelation.from_assembled_operators(
            B=prep_base.B,
            B_prime=np.eye(prep_base.num_tests, dtype=np.float64),
            volume_coords=prep_base.volume_coords,
            volume_test_weights=prep_base.volume_test_weights,
            lift=prep_base.lift,
            rhs_evaluator=prep_base.rhs_evaluator,
        )

    # Gate vanishing order refusal: dn_u in unknown_encoded with gate_order=1 lift!
    bad_partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_encoded={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        patch_order=("boundary",),
    )
    bad_plan = GlobalRelationPlan(
        green_identity=EllipticGreenIdentity(2),
        partition=bad_partition,
        test_basis=ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, 1.0, max_order=1),
        lift=HarmonicDiskLift(max_mode=1, gate_order=1),
        volume_quadrature=_disk_volume_quadrature(n_r=6, n_theta=12),
        boundary_quadrature={"boundary": _disk_boundary_quadrature(n_theta=16)},
        rule="root",
    )
    with pytest.raises(ValueError, match="gate vanishes insufficiently"):
        prepare_global_relation(bad_plan)


@pytest.mark.strict_jax
def test_fault_adequacy_corrupted_annihilator_and_omitted_ift() -> None:
    """Verify our residual and gradient oracles catch corrupted T and omitted IFT."""
    prep, _ = _build_1d_mixed_problem(rule="root", is_linear=False, shift=1.0)
    assert prep.num_aux == 1

    # Fault 1: Corrupt T so T @ B_prime != 0 (no longer annihilates auxiliary u'(0))!
    corrupted_t = jnp.asarray([[1.0, 0.0]], dtype=jnp.float64)
    assert float(jnp.linalg.norm(corrupted_t @ prep.B_prime)) > 0.1
    assert prep.volume_test_weights is not None
    corrupted_prep = eqx.tree_at(
        lambda p: (p.T, p.K, p.K_star, p.reduced_volume_weights),
        prep,
        (
            corrupted_t,
            corrupted_t @ prep.B,
            corrupted_t @ prep.B,
            corrupted_t @ prep.volume_test_weights,
        ),
    )

    def u_exact(x: Array) -> Array:
        xv = x[..., 0]
        return 1.0 + 0.8 * xv + 0.3 * xv * (1.0 - xv)

    def q_nl(u: Array, x: Array) -> Array:
        u_ex = u_exact(x)
        return 0.4 * u * u * u - (0.6 + u_ex + 0.4 * u_ex * u_ex * u_ex)

    bd = {"left_0": 1.0, "right:d1_u": 0.5}
    z_exact = jnp.asarray([1.8], dtype=jnp.float64)

    healthy_report = prep.audit_exact_solution(
        u_exact, q_nl, bd, z_exact=z_exact, tolerance=1e-10
    )
    corrupt_report = corrupted_prep.audit_exact_solution(
        u_exact, q_nl, bd, z_exact=z_exact, tolerance=1e-10
    )
    assert bool(healthy_report.certified)
    assert not bool(corrupt_report.certified)
    assert float(corrupt_report.residual_norm) > 1e-2

    # Fault 2: Omitting IFT (stop_gradient on z*) fails the finite-difference gradient oracle!
    x_eval = jnp.asarray([[0.75]], dtype=jnp.float64)

    def full_obj(v_scale: Array) -> Array:
        v_vol = v_scale * jnp.ones((prep.volume_coords.shape[0],), dtype=jnp.float64)
        sol = solve_global_relation(prep, v_vol, q_nl, bd)
        return prep.lift.completed_value(x_eval, sol.z, jnp.asarray([v_scale]), bd)[0]

    def stopped_obj(v_scale: Array) -> Array:
        v_vol = v_scale * jnp.ones((prep.volume_coords.shape[0],), dtype=jnp.float64)
        sol = solve_global_relation(prep, v_vol, q_nl, bd)
        z_no_ift = jax.lax.stop_gradient(sol.z)
        return prep.lift.completed_value(x_eval, z_no_ift, jnp.asarray([v_scale]), bd)[0]

    v0 = jnp.asarray(0.4, dtype=jnp.float64)
    g_true_fd = float(
        _central_fd_grad(lambda arr: full_obj(arr[0]), jnp.asarray([0.4]))[0]
    )
    g_ift = float(jax.grad(full_obj)(v0))
    g_stopped = float(jax.grad(stopped_obj)(v0))
    assert abs(g_ift - g_true_fd) < 1e-6
    assert abs(g_stopped - g_true_fd) > 1e-2


# ---------------------------------------------------------------------------
# 12. Audit Regression Suite (Singular Root, Projected Fast Path, Batch Keys,
#     Space-Time 2-Dep Realize, Order-3 Gate, KdV/J_end Audit, Fingerprints)
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize("is_linear", [False, True], ids=["nonlinear", "linear"])
def test_compatible_singular_root_fails_closed_across_realize_batch_and_grad(
    is_linear: bool,
) -> None:
    """Compatible singular 'root' system must return SOLVE_FAILED, all_certified=False, NaN grad."""
    vol_x = np.asarray([[0.5]], dtype=np.float64)
    lift = EndpointHermiteLift(
        0.0,
        1.0,
        order=2,
        left_order=1,
        right_order=1,
        unknown_jets=(("left", 0), ("right", 0)),
    )
    # Row 0: z_0 - g = 0, Row 1: 0 = 0 (compatible at z = [g, 0], singular J_C!).
    prep = PreparedGlobalRelation.from_assembled_operators(
        B=np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        volume_coords=vol_x,
        volume_test_weights=np.asarray([[0.0], [0.0]], dtype=np.float64),
        lift=lift,
        rhs_evaluator=lambda bd: jnp.asarray(
            [
                jnp.asarray(bd["g"], dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
            ],
            dtype=jnp.float64,
        ),
        rule="root",
        is_linear=is_linear,
    )
    v_zero = jnp.zeros((1,), dtype=jnp.float64)
    g0 = jnp.asarray(0.0, dtype=jnp.float64)

    sol = solve_global_relation(prep, v_zero, None, {"g": g0})
    assert sol.evidence.status is RealizationStatus.SOLVE_FAILED
    assert sol.evidence.sensitivity_status is SensitivityStatus.SINGULAR

    # Implicit gradient through singular defining Jacobian must yield NaN (not garbage!).
    def _obj(g_val: Array) -> Array:
        return jnp.sum(solve_global_relation(prep, v_zero, None, {"g": g_val}).z)

    grad_val = jax.grad(_obj)(g0)
    assert bool(jnp.isnan(grad_val))

    # GlobalRelationCompletion.realize() must fail closed with SOLVE_FAILED.
    domain = Interval1d(0.0, 1.0)
    cond = _1d_field_condition(domain, "singular-root")
    ctx = ConditionEvaluationContext(cond, accepted_step=0)
    completion = GlobalRelationCompletion(prep, source_field="u", boundary_data={"g": g0})
    zero_field = domain.Function("x")(lambda x: jnp.asarray(0.0, dtype=jnp.float64))
    realized = completion.realize({"u": zero_field}, context=ctx)
    assert not realized.successful
    assert realized.status is RealizationStatus.SOLVE_FAILED
    assert realized.fields is None

    # Batched completion (both scalar and batched) must report all_certified=False.
    batch_scalar = complete_global_relation_batch(prep, v_zero, None, {"g": g0})
    assert not bool(batch_scalar.all_certified)
    assert batch_scalar.evidence.status is RealizationStatus.SOLVE_FAILED

    batch_multi = complete_global_relation_batch(
        prep,
        jnp.zeros((3, 1), dtype=jnp.float64),
        None,
        {"g": jnp.zeros((3,), dtype=jnp.float64)},
        execution="vmap",
    )
    assert not bool(batch_multi.all_certified)
    assert batch_multi.evidence.status is RealizationStatus.SOLVE_FAILED


@pytest.mark.strict_jax
def test_projected_linear_fast_path_always_on_nonlinear_reports_unconverged() -> None:
    """Forcing linear_fast_path='always' on a nonlinear projected system reports converged=False."""
    vol_x = np.asarray([[0.5]], dtype=np.float64)
    lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    prep = PreparedGlobalRelation.from_assembled_operators(
        B=np.asarray([[2.0], [0.0]], dtype=np.float64),
        volume_coords=vol_x,
        volume_test_weights=np.asarray([[1.0], [0.0]], dtype=np.float64),
        lift=lift,
        rhs_evaluator=lambda bd: jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        rule="projected",
        is_linear=False,
    )
    sol = solve_global_relation(
        prep,
        jnp.zeros((1,), dtype=jnp.float64),
        lambda u, x: jnp.asarray(2.0, dtype=jnp.float64) * u * u,
        {},
        config=GlobalRelationSolverConfig(
            linear_fast_path="always", residual_tolerance=1e-11
        ),
    )
    assert not bool(sol.evidence.converged)
    assert sol.evidence.status is RealizationStatus.SOLVE_FAILED
    assert float(sol.evidence.stationarity_norm) > 1e-2


@pytest.mark.strict_jax
def test_batched_boundary_keys_disambiguates_shared_vector_matching_batch_size() -> None:
    """Explicit batched_boundary_keys prevents slicing a shared vector whose length == batch size."""
    n_theta = 6
    identity = EllipticGreenIdentity(2, shift=2.25)
    partition = BoundaryPartition(
        prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("boundary",),
    )
    basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, 1.5, max_order=1)
    lift = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=1, gate_order=1)
    vol_q = _disk_volume_quadrature(n_r=8, n_theta=16)
    bnd_q = {"boundary": _disk_boundary_quadrature(n_theta=n_theta)}
    prep = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            rule="root",
            is_linear=True,
        )
    )
    # Shared boundary Neumann vector has shape (6,) == case_shape (6,)!
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    shared_dn = jnp.asarray(0.4 * np.cos(theta) - 0.3 * np.sin(theta), dtype=jnp.float64)
    rng = np.random.default_rng(19)
    v_batch = jnp.asarray(
        0.1 * rng.normal(size=(n_theta, prep.volume_coords.shape[0])), dtype=jnp.float64
    )

    batch_sol = complete_global_relation_batch(
        prep,
        v_batch,
        None,
        {"dn_u": shared_dn},
        execution="vmap",
        batched_boundary_keys=(),
    )
    assert bool(batch_sol.all_certified)
    assert batch_sol.z.shape == (n_theta, prep.num_unknowns)
    for idx in range(n_theta):
        single = solve_global_relation(prep, v_batch[idx], None, {"dn_u": shared_dn})
        np.testing.assert_allclose(batch_sol.z[idx], single.z, rtol=1e-12, atol=1e-12)


@pytest.mark.strict_jax
def test_global_relation_completion_realize_2dep_spacetime_domain_function() -> None:
    """GlobalRelationCompletion.realize() handles 2-dep (x, t) DomainFunction & batched eval."""
    t0, t1 = 0.0, 0.5
    spatial_id = OrderR1DGreenIdentity((0.0, 0.0, -0.5), shift=0.0)
    evo_id = EvolutionGreenIdentity(spatial_id, window_ends=(t1,), t_start=t0)
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (TraceComponent("derivative", 1, "d1_u"),),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={"left": (TraceComponent("derivative", 1, "d1_u"),)},
        patch_order=("left", "right"),
    )
    sp_lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    st_lift = SpaceTimeIncrementalLift(sp_lift, t0=t0, t1=t1, num_time_modes=2)

    x_q, wx_q = _gl_interval(0.0, 1.0, 10)
    t_q, wt_q = _gl_interval(t0, t1, 8)
    xx, tt = np.meshgrid(x_q, t_q, indexing="ij")
    vol_q = VolumeQuadrature(
        np.stack([xx, tt], axis=-1).reshape((-1, 2)),
        (wx_q[:, None] * wt_q[None, :]).reshape((-1,)),
    )
    term_q = VolumeQuadrature(x_q[:, None], wx_q)
    init_q = VolumeQuadrature(x_q[:, None], wx_q)
    tau_t = 2.0 * (t_q - t0) / (t1 - t0) - 1.0
    aux_left = np.polynomial.legendre.legvander(tau_t, 2).astype(np.float64)
    bnd_q = {
        "left": BoundaryPatchQuadrature(
            np.stack([np.zeros_like(t_q), t_q], axis=-1),
            np.full((t_q.size, 1), -1.0, dtype=np.float64),
            wt_q,
            aux_bases={"d1_u": aux_left},
        ),
        "right": BoundaryPatchQuadrature(
            np.stack([np.ones_like(t_q), t_q], axis=-1),
            np.full((t_q.size, 1), 1.0, dtype=np.float64),
            wt_q,
        ),
    }
    basis = SpaceTimeDispersionBasis(
        (0.0, 1.0), (0.0, 0.0, -0.5), (1.0, 2.0, 3.0, 4.0, 5.0), t_start=t0, t_end=t1
    )
    prep = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=evo_id,
            partition=partition,
            test_basis=basis,
            lift=st_lift,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            terminal_quadrature=term_q,
            initial_quadrature=init_q,
            rule="projected",
            is_linear=True,
        )
    )

    def u0_fn(x: Array) -> Array:
        return 1.0 + 0.3 * x[..., 0]

    def u_exact(xt: Array) -> Array:
        x = xt[..., 0]
        t = xt[..., 1]
        s = (t - t0) / (t1 - t0)
        return (1.0 + 0.3 * x) + x * s * (0.4 + 0.2 * (2.0 * s - 1.0))

    def f_forcing(xt: Array) -> Array:
        x = xt[..., 0]
        t = xt[..., 1]
        s = (t - t0) / (t1 - t0)
        return x * (0.4 + 0.2 * (4.0 * s - 1.0)) / (t1 - t0)

    def ux_right(xt: Array) -> Array:
        t = xt[..., 1]
        s = (t - t0) / (t1 - t0)
        return 0.3 + s * (0.4 + 0.2 * (2.0 * s - 1.0))

    st_domain = Interval1d(0.0, 1.0, label="x") @ TimeInterval(t0, t1, label="t")
    base_field = st_domain.Function("x", "t")(
        lambda x, t: jnp.asarray(0.0, dtype=jnp.float64) * t
    )
    support = st_domain.component()
    codomain = FieldCodomain(support)
    cond = Condition(
        "gr-spacetime-2dep",
        ProductFieldSpec((FieldSpec("u", codomain),)),
        CallableConditionOperator(lambda values, *, key=None, **kwargs: values["u"]),
        codomain,
        Equality(),
        quantifier=ConditionQuantifier.deterministic,
    )
    completion = GlobalRelationCompletion(
        prep,
        source_field="u",
        nonlinear_term=lambda u, xt: -f_forcing(xt),
        boundary_data={"initial_fn": u0_fn, "right:d1_u": ux_right},
    )
    res = completion.realize(
        {"u": base_field}, context=ConditionEvaluationContext(cond, accepted_step=0)
    )
    assert res.successful
    assert res.fields is not None
    u_comp = res.fields["u"]

    # Evaluate via DomainBatch AND direct batched (N, 1)+(N,) and (N,)+(N,) calls!
    probe_x = jnp.asarray([0.2, 0.5, 0.8, 1.0], dtype=jnp.float64)
    probe_t = jnp.asarray([0.1, 0.25, 0.4, 0.5], dtype=jnp.float64)
    probe_xt = jnp.stack((probe_x, probe_t), axis=-1)
    expected = u_exact(probe_xt)

    batch = st_domain.component().points({"x": probe_x, "t": probe_t})
    np.testing.assert_allclose(
        jnp.asarray(u_comp(batch).data, dtype=jnp.float64), expected, rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        jnp.asarray(u_comp.func(probe_x[:, None], probe_t), dtype=jnp.float64),
        expected,
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        jnp.asarray(u_comp.func(probe_x, probe_t), dtype=jnp.float64),
        expected,
        rtol=1e-9,
        atol=1e-9,
    )


@final
class _Order2OnlyDiskLift(AbstractAffineTraceLift):
    """Disk lift with ``beta = 0.25 (r^2 - 1)^2``: ``beta = dn_beta = 0``, ``lap_beta != 0`` on r=1."""

    spatial_dim: int = eqx.field(static=True)
    num_unknowns: int = eqx.field(static=True)
    gate_vanishing_order: int = eqx.field(static=True)
    lift_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.spatial_dim = 2
        self.num_unknowns = 1
        self.gate_vanishing_order = 2
        self.lift_id = "test-order2-only-disk-lift"

    def particular(self, coords: Array, boundary_data: Mapping[str, Any], /) -> Array:
        del boundary_data
        return jnp.zeros(coords.shape[:-1], dtype=coords.dtype)

    def basis(self, coords: Array, /) -> Array:
        r2 = jnp.sum(coords * coords, axis=-1)
        return ((r2 - jnp.asarray(1.0, dtype=coords.dtype)) ** 3)[..., None]

    def gate(self, coords: Array, /) -> Array:
        r2 = jnp.sum(coords * coords, axis=-1)
        diff = r2 - jnp.asarray(1.0, dtype=coords.dtype)
        return jnp.asarray(0.25, dtype=coords.dtype) * diff * diff


@pytest.mark.strict_jax
def test_verify_gate_preservation_catches_nonzero_lap_beta_on_order3_dn_lap_u() -> None:
    """Encoding order-3 ``dn_lap_u`` must reject a gate with nonzero ``lap_u`` trace."""
    identity = BiharmonicGreenIdentity(2, shift=0.0)
    partition = BoundaryPartition(
        prescribed={
            "boundary": (
                TraceComponent("dirichlet", 0, "u"),
                TraceComponent("neumann", 1, "dn_u"),
                TraceComponent("laplacian", 2, "lap_u"),
            )
        },
        unknown_encoded={
            "boundary": (TraceComponent("normal_laplacian", 3, "dn_lap_u"),)
        },
        patch_order=("boundary",),
    )
    basis = PolyharmonicAlmansiBasis(2, 2, 0)
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=_Order2OnlyDiskLift(),
        volume_quadrature=_disk_volume_quadrature(n_r=6, n_theta=12),
        boundary_quadrature={"boundary": _disk_boundary_quadrature(n_theta=16)},
        rule="least-squares",
    )
    with pytest.raises(ValueError, match="lap_u"):
        prepare_global_relation(plan)


@pytest.mark.strict_jax
def test_audit_exact_solution_without_z_exact_on_kdv_flux_and_rank_deficient_j_end() -> (
    None
):
    """audit_exact_solution recovers z_ref with KdV flux and refuses rank-deficient K + T J_end."""
    # Part A: KdV conservative flux without explicit z_exact.
    dt = 0.25
    vol_x, vol_w = _gl_interval(0.0, 1.0, 24)
    vol_q = VolumeQuadrature(vol_x[:, None], vol_w)
    kdv_id = OrderR1DGreenIdentity(
        (0.0, 0.0, 0.0, 1.0),
        shift=0.0,
        conservative_flux=lambda u: 3.0 * u * u,
        flux_id="kdv_quadratic_flux",
    )
    partition = BoundaryPartition(
        prescribed={
            "left": (TraceComponent("dirichlet", 0, "u"),),
            "right": (
                TraceComponent("derivative", 1, "d1_u"),
                TraceComponent("derivative", 2, "d2_u"),
            ),
        },
        unknown_encoded={"right": (TraceComponent("dirichlet", 0, "u"),)},
        unknown_auxiliary={
            "left": (
                TraceComponent("derivative", 1, "d1_u"),
                TraceComponent("derivative", 2, "d2_u"),
            )
        },
        patch_order=("left", "right"),
    )
    lift_kdv = EndpointHermiteLift(
        0.0, 1.0, order=3, left_order=1, right_order=2, unknown_jets=(("right", 0),)
    )
    bnd_q = _interval_endpoint_quadratures(
        0.0,
        1.0,
        left_aux={
            "d1_u": np.ones((1, 1), dtype=np.float64),
            "d2_u": np.ones((1, 1), dtype=np.float64),
        },
    )
    prep_kdv = prepare_stage_global_relation(
        kdv_id,
        partition,
        lambda s: DispersionExponentialTestBasis(
            (0.0, 1.0), (0.0, 0.0, 0.0, 1.0), shift=s
        ),
        lift_kdv,
        vol_q,
        bnd_q,
        dt=dt,
        theta_shift=1.0,
        rule="root",
        is_linear=False,
    )

    def u_kdv(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (1.0 + 0.5 * xv + 0.3 * xv**2 - 0.2 * xv**3 + 0.1 * xv**4)

    def u_kdv_x(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (0.5 + 0.6 * xv - 0.6 * xv**2 + 0.4 * xv**3)

    def u_kdv_xx(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (0.6 - 1.2 * xv + 1.2 * xv**2)

    def u_kdv_xxx(x: Array) -> Array:
        xv = x[..., 0]
        return 0.25 * (-1.2 + 2.4 * xv)

    def f_kdv(x: Array) -> Array:
        u = u_kdv(x)
        return u_kdv_xxx(x) + u / dt + 6.0 * u * u_kdv_x(x)

    x1 = jnp.asarray([[1.0]], dtype=jnp.float64)
    x0 = jnp.asarray([[0.0]], dtype=jnp.float64)
    z_kdv_true = jnp.asarray([float(u_kdv(x1)[0])], dtype=jnp.float64)
    bd_kdv = {
        "left_0": float(u_kdv(x0)[0]),
        "right_1": float(u_kdv_x(x1)[0]),
        "right:d2_u": float(u_kdv_xx(x1)[0]),
    }
    report = prep_kdv.audit_exact_solution(
        u_kdv, lambda u, x: -f_kdv(x), bd_kdv, tolerance=1e-10
    )
    assert bool(report.certified)
    assert float(report.residual_norm) < 1e-10
    np.testing.assert_allclose(report.solution.z, z_kdv_true, rtol=1e-10, atol=1e-10)

    # Part B: Rank-deficient K + T @ J_end with J_end is not None refuses z_exact=None.
    lift_2 = EndpointHermiteLift(
        0.0,
        1.0,
        order=2,
        left_order=1,
        right_order=1,
        unknown_jets=(("left", 0), ("right", 0)),
    )
    prep_rd = PreparedGlobalRelation.from_assembled_operators(
        B=np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        J_end=np.asarray([[0.0, 0.0], [0.0, -1.0]], dtype=np.float64),
        volume_coords=np.asarray([[0.5]], dtype=np.float64),
        volume_test_weights=np.asarray([[1.0], [0.0]], dtype=np.float64),
        lift=lift_2,
        rhs_evaluator=lambda bd: jnp.zeros((2,), dtype=jnp.float64),
        rule="root",
        is_linear=True,
    )
    with pytest.raises(ValueError, match="rank-deficient"):
        prep_rd.audit_exact_solution(
            lambda x: jnp.zeros((x.shape[0],), dtype=jnp.float64), None, {}
        )


@pytest.mark.strict_jax
def test_from_assembled_operators_fingerprint_sensitive_to_volume_weights() -> None:
    """Changing volume_test_weights must change both plan_id and prepared_id."""
    lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    b_mat = np.asarray([[2.0], [1.0]], dtype=np.float64)
    vol_c = np.asarray([[0.25], [0.75]], dtype=np.float64)
    w_a = np.asarray([[0.5, 0.5], [0.25, 0.75]], dtype=np.float64)
    w_b = np.asarray([[0.4, 0.6], [0.25, 0.75]], dtype=np.float64)

    def _rhs_fn(bd: Mapping[str, Any]) -> Array:
        del bd
        return jnp.zeros((2,), dtype=jnp.float64)

    prep_a = PreparedGlobalRelation.from_assembled_operators(
        B=b_mat,
        volume_coords=vol_c,
        volume_test_weights=w_a,
        lift=lift,
        rhs_evaluator=_rhs_fn,
        rule="least-squares",
    )
    prep_b = PreparedGlobalRelation.from_assembled_operators(
        B=b_mat,
        volume_coords=vol_c,
        volume_test_weights=w_b,
        lift=lift,
        rhs_evaluator=_rhs_fn,
        rule="least-squares",
    )
    assert prep_a.plan_id != prep_b.plan_id
    assert prep_a.prepared_id != prep_b.prepared_id


@pytest.mark.strict_jax
def test_global_relation_completion_lifecycle_guards_and_compile_bool_step() -> None:
    """Verify reserved source name refusal, quantifier refusal, and bool accepted_step refusal."""
    prep, _ = _build_1d_mixed_problem(rule="root", is_linear=True, shift=1.0)
    with pytest.raises(ValueError, match="reserved key"):
        GlobalRelationCompletion(
            prep,
            boundary_data_source=FixedRealizationSource("global_relation_z", {}),
        )

    domain = Interval1d(0.0, 1.0)
    cond = _1d_field_condition(domain, "quantifier-check")
    exp_cond = _1d_field_condition(
        domain, "quantifier-check-exp", quantifier=ConditionQuantifier.expectation
    )
    exp_ctx = ConditionEvaluationContext(exp_cond, accepted_step=0)
    completion = GlobalRelationCompletion(
        prep, boundary_data={"left_0": 1.0, "right:d1_u": 0.0}
    )
    zero_field = domain.Function("x")(lambda x: jnp.asarray(0.0, dtype=jnp.float64))
    res = completion.realize({"u": zero_field}, context=exp_ctx)
    assert not res.successful
    assert res.status is RealizationStatus.UNSUPPORTED

    program = EnforcementProgram.build(
        functions={"u": zero_field},
        specs=(EnforcementSpec(cond, realization=completion),),
    )
    with pytest.raises(TypeError, match="bool"):
        program.prepare_step({"u": zero_field}, accepted_step=True)


@pytest.mark.strict_jax
def test_b1_second_order_hessian_affine_and_singular_root_no_zero_crash() -> None:
    """jax.hessian succeeds on affine-in-u, linear-in-z, and singular root problems."""
    vol_x = np.asarray([[0.5]], dtype=np.float64)
    lift_1 = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    prep_root = PreparedGlobalRelation.from_assembled_operators(
        B=np.asarray([[2.0]], dtype=np.float64),
        volume_coords=vol_x,
        volume_test_weights=np.asarray([[1.0]], dtype=np.float64),
        lift=lift_1,
        rhs_evaluator=lambda bd: jnp.asarray(
            [jnp.asarray(bd["g"], dtype=jnp.float64)], dtype=jnp.float64
        ),
        rule="root",
        is_linear=False,
    )
    prep_ls = PreparedGlobalRelation.from_assembled_operators(
        B=np.asarray([[2.0], [1.0]], dtype=np.float64),
        volume_coords=vol_x,
        volume_test_weights=np.asarray([[1.0], [0.5]], dtype=np.float64),
        lift=lift_1,
        rhs_evaluator=lambda bd: jnp.asarray(
            [
                jnp.asarray(bd["g"], dtype=jnp.float64),
                jnp.asarray(0.5, dtype=jnp.float64)
                * jnp.asarray(bd["g"], dtype=jnp.float64),
            ],
            dtype=jnp.float64,
        ),
        rule="least-squares",
        is_linear=False,
    )
    v_zero = jnp.zeros((1,), dtype=jnp.float64)
    g0 = jnp.asarray(1.5, dtype=jnp.float64)
    eps = jnp.asarray(1e-4, dtype=jnp.float64)

    # Nonlinear cubic with affine-in-z loss under both "root" and "least-squares".
    for prep in (prep_root, prep_ls):

        def _cubic_affine_loss(
            g_val: Array, _prep: PreparedGlobalRelation = prep
        ) -> Array:
            sol = solve_global_relation(
                _prep, v_zero, lambda u, x: u * u * u, {"g": g_val}
            )
            return sol.z[0]

        h_ift = jax.hessian(_cubic_affine_loss)(g0)
        h_fd = (
            _cubic_affine_loss(g0 + eps)
            - jnp.asarray(2.0, dtype=jnp.float64) * _cubic_affine_loss(g0)
            + _cubic_affine_loss(g0 - eps)
        ) / (eps * eps)
        assert bool(jnp.isfinite(h_ift))
        assert abs(float(h_ift - h_fd)) < 1e-6

        # Purely affine residual (zero second derivative) with affine loss -> 0.0 without Zero crash.
        def _linear_affine_loss(
            g_val: Array, _prep: PreparedGlobalRelation = prep
        ) -> Array:
            sol = solve_global_relation(
                _prep,
                v_zero,
                lambda u, x: jnp.asarray(0.5, dtype=jnp.float64) * u,
                {"g": g_val},
            )
            return sol.z[0]

        h_lin = jax.hessian(_linear_affine_loss)(g0)
        assert bool(jnp.isfinite(h_lin))
        assert abs(float(h_lin)) < 1e-12

    # Singular "root" with linear-in-z loss succeeds without Zero crash under jax.hessian.
    lift_2 = EndpointHermiteLift(
        0.0,
        1.0,
        order=2,
        left_order=1,
        right_order=1,
        unknown_jets=(("left", 0), ("right", 0)),
    )
    prep_sing = PreparedGlobalRelation.from_assembled_operators(
        B=np.asarray([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64),
        volume_coords=vol_x,
        volume_test_weights=np.asarray([[1.0], [0.0]], dtype=np.float64),
        lift=lift_2,
        rhs_evaluator=lambda bd: jnp.asarray(
            [
                jnp.asarray(bd["g"], dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
            ],
            dtype=jnp.float64,
        ),
        rule="root",
        is_linear=False,
    )
    g_sing = jnp.asarray(0.5, dtype=jnp.float64)
    # Linear-in-z, constant-Jacobian singular root: grad is NaN, hessian completes without Zero crash.
    grad_sing_lin = jax.grad(
        lambda g_val: jnp.sum(
            solve_global_relation(prep_sing, v_zero, None, {"g": g_val}).z
        )
    )(g_sing)
    hess_sing_lin = jax.hessian(
        lambda g_val: jnp.sum(
            solve_global_relation(prep_sing, v_zero, None, {"g": g_val}).z
        )
    )(g_sing)
    assert bool(jnp.isnan(grad_sing_lin))
    assert hess_sing_lin.shape == ()
    # Nonlinear singular root with linear-in-z loss and quadratic loss both return NaN Hessian.
    hess_sing_nl = jax.hessian(
        lambda g_val: jnp.sum(
            solve_global_relation(
                prep_sing, v_zero, lambda u, x: u * u * u, {"g": g_val}
            ).z
        )
    )(g_sing)
    hess_sing_quad = jax.hessian(
        lambda g_val: jnp.sum(
            solve_global_relation(prep_sing, v_zero, None, {"g": g_val}).z ** 2
        )
    )(g_sing)
    assert bool(jnp.isnan(hess_sing_nl))
    assert bool(jnp.isnan(hess_sing_quad))


@pytest.mark.strict_jax
def test_b4_nonlinear_field_retraction_traced_uncertified_linear_functional_nan_grad() -> (
    None
):
    """Traced uncertified NonlinearFieldRetraction returns NaN grad/jacfwd on linear objectives."""
    from phydrax.conditions import ArrayCodomain
    from phydrax.enforcement import AdditiveCorrectionChart, NonlinearFieldRetraction
    from phydrax.nonlinear import NonlinearTermination

    codomain = ArrayCodomain.from_shape((1,), dtype=jnp.float64)
    cond = Condition(
        "b4-loose-root",
        ProductFieldSpec((FieldSpec("u", codomain), FieldSpec("c", codomain))),
        CallableConditionOperator(
            lambda vals, *, key=None, **kw: vals["u"] ** 2 - vals["c"]
        ),
        codomain,
        Equality(),
        quantifier=ConditionQuantifier.deterministic,
    )
    ctx = ConditionEvaluationContext(cond, accepted_step=0)
    retraction_uncert = NonlinearFieldRetraction(
        AdditiveCorrectionChart("u"),
        termination=NonlinearTermination(
            absolute_residual=1e-1, relative_residual=0.0, maximum_steps=10
        ),
        certification_tolerance=1e-12,
    )
    retraction_cert = NonlinearFieldRetraction(
        AdditiveCorrectionChart("u"),
        termination=NonlinearTermination(
            absolute_residual=1e-13, relative_residual=0.0, maximum_steps=20
        ),
        certification_tolerance=1e-10,
    )
    u_near = jnp.asarray([1.99], dtype=jnp.float64)
    u_init = jnp.asarray([1.5], dtype=jnp.float64)
    c_val = jnp.asarray([4.0], dtype=jnp.float64)

    def _uncert_u(u0: Array) -> Array:
        res = retraction_uncert.realize({"u": u0, "c": c_val}, context=ctx)
        assert res.fields is not None
        return jnp.sum(res.fields["u"])

    def _uncert_c(c0: Array) -> Array:
        res = retraction_uncert.realize({"u": u_near, "c": c0}, context=ctx)
        assert res.fields is not None
        return jnp.sum(res.fields["u"])

    def _cert_c(c0: Array) -> Array:
        res = retraction_cert.realize({"u": u_init, "c": c0}, context=ctx)
        assert res.fields is not None
        return jnp.sum(res.fields["u"])

    assert bool(jnp.all(jnp.isnan(jax.grad(_uncert_u)(u_near))))
    assert bool(jnp.all(jnp.isnan(jax.jacfwd(_uncert_u)(u_near))))
    assert bool(jnp.all(jnp.isnan(jax.grad(_uncert_c)(c_val))))
    assert bool(jnp.all(jnp.isnan(jax.jacfwd(_uncert_c)(c_val))))
    np.testing.assert_allclose(jax.grad(_cert_c)(c_val), [0.25], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(jax.jacfwd(_cert_c)(c_val), [0.25], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        jax.hessian(_cert_c)(c_val), [[-0.03125]], rtol=1e-8, atol=1e-8
    )


@pytest.mark.strict_jax
def test_b55_batched_boundary_keys_rejects_non_array_leaf() -> None:
    """Explicitly listing a non-array key in batched_boundary_keys raises ValueError."""
    vol_x = np.asarray([[0.5]], dtype=np.float64)
    lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    prep = PreparedGlobalRelation.from_assembled_operators(
        B=np.asarray([[2.0]], dtype=np.float64),
        volume_coords=vol_x,
        volume_test_weights=np.asarray([[0.0]], dtype=np.float64),
        lift=lift,
        rhs_evaluator=lambda bd: jnp.asarray(
            [jnp.asarray(bd["g"], dtype=jnp.float64)], dtype=jnp.float64
        ),
        rule="root",
        is_linear=True,
    )
    v_batch = jnp.zeros((3, 1), dtype=jnp.float64)
    with pytest.raises(ValueError, match="at least one array leaf"):
        complete_global_relation_batch(
            prep,
            v_batch,
            None,
            {"g": 1.0},
            execution="vmap",
            batched_boundary_keys=("g",),
        )
