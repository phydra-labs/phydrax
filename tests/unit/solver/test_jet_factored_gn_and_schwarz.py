#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for jet-factored residual linearization and Fokas--Schwarz decomposition."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest
from jax import Array

import phydrax as phx
from phydrax.conditions import (
    CallableConditionOperator,
    Condition,
    ConditionQuantifier,
    Equality,
    FieldCodomain,
    FieldSpec,
    ProductFieldSpec,
)
from phydrax.domain import DomainFunction, Interval1d, PointSampling
from phydrax.enforcement import (
    BoundaryPatchQuadrature,
    CompletionRule,
    ConditionEvaluationContext,
    EnforcementProgram,
    EnforcementSpec,
    FixedRealizationSource,
    GlobalRelationCompletion,
    GlobalRelationEvidence,
    GlobalRelationPlan,
    GlobalRelationSolution,
    GlobalRelationSolverConfig,
    prepare_global_relation,
    PreparedGlobalRelation,
    RealizationStatus,
    solve_global_relation,
    VolumeQuadrature,
)
from phydrax.equations import (
    BoundaryPartition,
    EllipticGreenIdentity,
    OrderR1DGreenIdentity,
    TraceComponent,
)
from phydrax.equations.trefftz import (
    DispersionExponentialTestBasis,
    HarmonicPolynomialBasis,
    ModifiedHelmholtzRadialBasis,
)
from phydrax.geometry import EndpointHermiteLift, HarmonicDiskLift
from phydrax.integration import fixed, materialize, mean_over
from phydrax.linalg import (
    DenseQR,
    GeneralizedLSMR,
    JacobianLinearOperator,
    LinearSolvePolicy,
    MaterializationPolicy,
    materialize as linalg_materialize,
    PyTreeSpace,
    TolerancePolicy,
)
from phydrax.nn._loss import ModelLossTerm, ModelWithLoss
from phydrax.nn.parameters import ParameterSubspace
from phydrax.nonlinear import SensitivityStatus
from phydrax.optim import (
    CompositeLeastSquaresProblem,
    FiniteDifferenceGaussNewton,
    GaussNewton,
    GeneralizedGaussNewton,
    LevenbergMarquardt,
    NonlinearLeastSquaresProblem,
    OptimizationStatus,
    OptimizationTermination,
    SSBroyden,
)
from phydrax.solver import (
    build_jet_factored_residual_linearization,
    functional_jet_factored_linearization_builder,
    FunctionalSolver,
    FunctionalTrainingPlan,
    JetFactoredCompletion,
    JetFactoredLinearizationEvidence,
    JetFactoredLinearizationPolicy,
    JetLinearizationStorage,
    LinearizationSweepMode,
    PointwiseJetDecomposition,
)
from phydrax.solver.functional_decomposition import (
    FokasSchwarzCycleRecord,
    FokasSchwarzInterface,
    FokasSchwarzResult,
    FokasSchwarzSubdomain,
    GlobalRelationSchwarzAdapter,
    solve_fokas_schwarz,
)
from phydrax.solver.functional_decomposition._global_relation_schwarz import (
    _can_use_compiled_fast_path,
    _compiled_run_subdomain_once,
    _FATAL_OPTIMIZER_STATUSES,
    _normalize_dynamic_boundary_data,
)


# ---------------------------------------------------------------------------
# Shared Quadrature & Problem Builders
# ---------------------------------------------------------------------------


def _gl_interval(a: float, b: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    t, w = np.polynomial.legendre.leggauss(n)
    x = 0.5 * (b - a) * t + 0.5 * (a + b)
    weights = 0.5 * (b - a) * w
    return x.astype(np.float64), weights.astype(np.float64)


def _disk_volume_quadrature(n_r: int = 8, n_theta: int = 16) -> VolumeQuadrature:
    r, wr = _gl_interval(0.0, 1.0, n_r)
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    w_theta = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    coords = np.stack([rr * np.cos(tt), rr * np.sin(tt)], axis=-1).reshape((-1, 2))
    weights = ((r * wr)[:, None] * w_theta[None, :]).reshape((-1,))
    return VolumeQuadrature(coords, weights)


def _disk_boundary_quadrature(n_theta: int = 24) -> BoundaryPatchQuadrature:
    theta = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    coords = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    weights = np.full((n_theta,), 2.0 * math.pi / n_theta, dtype=np.float64)
    return BoundaryPatchQuadrature(coords, coords, weights)


def _build_disk_prepared(
    *,
    rule: CompletionRule,
    max_mode: int = 1,
    test_order: int | None = None,
    kappa: float = 1.5,
) -> PreparedGlobalRelation:
    t_ord = max_mode if test_order is None else test_order
    identity = EllipticGreenIdentity(2, shift=kappa * kappa)
    basis = (
        ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, t_ord)
        if kappa > 0.0
        else HarmonicPolynomialBasis(2, t_ord)
    )
    lift = HarmonicDiskLift(max_mode=max_mode, gate_order=1)
    partition = BoundaryPartition(
        prescribed={"outer": (TraceComponent("neumann", 1, "dn_u"),)},
        unknown_encoded={"outer": (TraceComponent("dirichlet", 0, "u"),)},
        patch_order=("outer",),
    )
    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=_disk_volume_quadrature(),
        boundary_quadrature={"outer": _disk_boundary_quadrature()},
        rule=rule,
        is_linear=False,
    )
    return prepare_global_relation(plan)


def _1d_field_condition(domain: Interval1d, condition_id: str) -> Condition:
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
        quantifier=ConditionQuantifier.deterministic,
    )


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


def _build_1d_mixed_bvp_solver(
    *,
    seed: int = 0,
    hidden_width: int = 16,
    num_colloc: int = 24,
    hidden_bandwidth: float = 1.0,
) -> tuple[FunctionalSolver, GlobalRelationCompletion, Callable[[Array], Array], Array]:
    """1D nonlinear elliptic BVP: (-d_x^2 + 1) u + 0.5 u^3 = F on [0, 1]."""
    vol_x, vol_w = _gl_interval(0.0, 1.0, 24)
    vol_q = VolumeQuadrature(vol_x[:, None], vol_w)
    lift = EndpointHermiteLift(
        0.0, 1.0, order=2, left_order=1, right_order=1, unknown_jets=(("right", 0),)
    )
    identity = OrderR1DGreenIdentity((0.0, 0.0, -1.0), shift=1.0)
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
    basis = DispersionExponentialTestBasis((0.0, 1.0), (0.0, 0.0, -1.0), shift=1.0)
    prep = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            rule="root",
            is_linear=False,
        )
    )

    # Smooth non-polynomial exact solution:
    # u*(x) = 1.0 + 0.3 x + 0.25 sin(pi x)
    # u*(0) = 1.0, u*'(1) = 0.3 - 0.25 pi, u*(1) = 1.3 (unknown z*!).
    omega = math.pi

    def u_star(x: Array) -> Array:
        xv = x[..., 0]
        return 1.0 + 0.3 * xv + 0.25 * jnp.sin(omega * xv)

    def f_rhs(x: Array) -> Array:
        xv = x[..., 0]
        u = u_star(x)
        neg_uxx = 0.25 * (omega * omega) * jnp.sin(omega * xv)
        return neg_uxx + u + 0.5 * u * u * u

    def q_nl(u: Array, x: Array) -> Array:
        return 0.5 * u * u * u - f_rhs(x)

    boundary_data = {"left_0": 1.0, "right:d1_u": 0.3 + 0.25 * omega * math.cos(omega)}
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
        hidden_sizes=(hidden_width,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(seed),
    )
    if hidden_bandwidth != 1.0:
        w0 = model.layers[0].weight
        b0 = model.layers[0].bias
        if not isinstance(w0, Array) or not isinstance(b0, Array):
            raise TypeError("Expected dense Array hidden-layer parameters.")
        model = eqx.tree_at(
            lambda m: (m.layers[0].weight, m.layers[0].bias),
            model,
            (w0 * hidden_bandwidth, b0 * hidden_bandwidth),
        )
    functions = {"u": domain.Model("x")(model)}
    cond = _1d_field_condition(domain, "gr-1d-elm")
    program = EnforcementProgram.build(
        functions=functions,
        specs=(EnforcementSpec(cond, realization=completion),),
    )
    f_field = domain.Function("x")(lambda x: f_rhs(x[None])[0])

    def pde_residual(u: DomainFunction) -> DomainFunction:
        uxx = phx.operators.differential.laplacian(u)
        return -uxx + u + 0.5 * (u * u * u) - f_field

    source = fixed(
        materialize(
            mean_over(domain.component()),
            PointSampling(num_colloc),
            key=jr.key(101),
        )
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), pde_residual),
        source,
        label="pde",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,), enforcement=program)
    z_exact = jnp.asarray([1.3], dtype=jnp.float64)
    return solver, completion, u_star, z_exact


# ---------------------------------------------------------------------------
# Test 1: Exactness of Jet-Factored Linearization
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("rule", "test_order"),
    [
        ("root", 1),
        ("least-squares", 2),
        ("projected", 2),
    ],
    ids=["root", "least-squares", "projected"],
)
@pytest.mark.parametrize("storage", ["dense", "factored"], ids=["dense", "factored"])
@pytest.mark.parametrize(
    "sweep_mode", ["auto", "reverse", "forward"], ids=["auto", "reverse", "forward"]
)
def test_jet_factored_linearization_matches_exact_jacrev(
    rule: CompletionRule,
    test_order: int,
    storage: JetLinearizationStorage,
    sweep_mode: LinearizationSweepMode,
) -> None:
    prep = _build_disk_prepared(rule=rule, max_mode=1, test_order=test_order, kappa=1.5)
    m = prep.num_unknowns
    assert m == 3

    rng = np.random.default_rng(123)
    colloc_pts = jnp.asarray(
        0.5 * rng.uniform(-1.0, 1.0, size=(11, 2)), dtype=jnp.float64
    )
    dn_data = jnp.asarray(0.2 * rng.normal(size=(24,)), dtype=jnp.float64)
    boundary_data = {"dn_u": dn_data}
    cfg = GlobalRelationSolverConfig(residual_tolerance=1e-12, max_iterations=25)

    def nl_term(u: Array, xy: Array) -> Array:
        return 0.35 * u * u * u - 0.2 * xy[:, 0] + 0.1 * xy[:, 1]

    # Small PyTree parameters (P = 2 * 4 + 4 + 4 = 16 > m=3, also non-flat PyTree!)
    params = {
        "w1": jnp.asarray(0.25 * rng.normal(size=(4, 2)), dtype=jnp.float64),
        "b1": jnp.asarray(0.1 * rng.normal(size=(4,)), dtype=jnp.float64),
        "w2": jnp.asarray(0.25 * rng.normal(size=(4,)), dtype=jnp.float64),
    }

    def v_eval(coords: Array, p: Mapping[str, Array]) -> Array:
        h = jnp.tanh(coords @ p["w1"].T + p["b1"][None, :])
        return h @ p["w2"]

    def completion_fn(p: Mapping[str, Array]) -> GlobalRelationSolution:
        v_vol = v_eval(prep.volume_coords, p)
        return solve_global_relation(prep, v_vol, nl_term, boundary_data, config=cfg)

    def optimality_fn(z: Array, p: Mapping[str, Array]) -> Array:
        v_vol = v_eval(prep.volume_coords, p)
        b_eff = prep.T @ prep.rhs_evaluator(boundary_data)
        l0 = prep.lift.particular(prep.volume_coords, boundary_data)
        u_base = l0 + prep.gate_at_volume * v_vol

        def moment_fn(z_in: Array) -> Array:
            u_vol = u_base + prep.lift_basis_at_volume @ z_in
            return prep.reduced_volume_moments(nl_term(u_vol, prep.volume_coords))

        def residual_fn(z_in: Array) -> Array:
            return prep.K_star @ z_in + moment_fn(z_in) - b_eff

        if rule == "root":
            return residual_fn(z)
        if rule == "projected":
            return z - prep.apply_k_star_pinv(b_eff - moment_fn(z))
        jr_mat = jax.jacfwd(residual_fn)(z)
        return jr_mat.T @ residual_fn(z)

    def residual_of_z_and_params(z: Array, p: Mapping[str, Array]) -> Array:
        v_c = v_eval(colloc_pts, p)
        u_c = prep.lift.completed_value(colloc_pts, z, v_c, boundary_data)
        return u_c * u_c + 0.3 * jnp.sin(u_c) + 0.1 * v_c - 0.25 * colloc_pts[:, 0]

    def coupled_residual_flat(flat_p: Array) -> Array:
        p = source.unflatten(flat_p)
        sol = completion_fn(p)
        return residual_of_z_and_params(sol.z, p)

    source = PyTreeSpace(params)
    flat_p = source.flatten(params)
    ref_primal = coupled_residual_flat(flat_p)
    ref_jac = jnp.asarray(jax.jacrev(coupled_residual_flat)(flat_p), dtype=jnp.float64)

    policy = JetFactoredLinearizationPolicy(storage=storage, sweep_mode=sweep_mode)
    lin, ev = build_jet_factored_residual_linearization(
        residual_of_z_and_params,
        completion_fn,
        params,
        policy=policy,
        optimality_fn=optimality_fn,
        rule=rule,
    )

    assert isinstance(ev, JetFactoredLinearizationEvidence)
    assert ev.num_residuals == 11
    assert ev.num_parameters == source.size
    assert ev.num_unknowns == m
    assert ev.storage == storage
    assert ev.rank_update_bound == min(m, source.size, 11)
    assert float(ev.defining_condition_number) >= 1.0
    assert np.isfinite(float(ev.defining_condition_number))
    assert bool(ev.certified)

    np.testing.assert_allclose(lin.primal, ref_primal, rtol=1e-12, atol=1e-12)

    tangent_flat = jnp.asarray(rng.normal(size=(source.size,)), dtype=jnp.float64)
    tangent_tree = source.unflatten(tangent_flat)
    cotangent = jnp.asarray(rng.normal(size=(11,)), dtype=jnp.float64)

    np.testing.assert_allclose(
        lin.jvp(tangent_tree), ref_jac @ tangent_flat, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        source.flatten(lin.vjp(cotangent)), ref_jac.T @ cotangent, rtol=1e-12, atol=1e-12
    )

    mat = linalg_materialize(JacobianLinearOperator(lin), MaterializationPolicy())
    np.testing.assert_allclose(mat, ref_jac, rtol=1e-12, atol=1e-12)


@pytest.mark.strict_jax
def test_jet_factored_linearization_fallback_jet_bundle_and_direct_optim_problems() -> (
    None
):
    """Verify fallback (optimality_fn=None), JetFactoredCompletion, PointwiseJetDecomposition, and NLLS/Composite problems."""
    prep = _build_disk_prepared(rule="root", max_mode=1, test_order=1, kappa=1.5)
    rng = np.random.default_rng(7)
    colloc_pts = jnp.asarray(0.4 * rng.uniform(-1.0, 1.0, size=(9, 2)), dtype=jnp.float64)
    boundary_data = {
        "dn_u": jnp.asarray(0.15 * rng.normal(size=(24,)), dtype=jnp.float64)
    }
    cfg = GlobalRelationSolverConfig(residual_tolerance=1e-12, max_iterations=25)

    def nl_term(u: Array, xy: Array) -> Array:
        return 0.25 * u * u * u - 0.1 * xy[:, 0]

    params = jnp.asarray(0.2 * rng.normal(size=(6,)), dtype=jnp.float64)
    features = jnp.stack(
        [
            jnp.ones(prep.volume_coords.shape[0]),
            prep.volume_coords[:, 0],
            prep.volume_coords[:, 1],
            prep.volume_coords[:, 0] ** 2,
            prep.volume_coords[:, 0] * prep.volume_coords[:, 1],
            prep.volume_coords[:, 1] ** 2,
        ],
        axis=-1,
    )
    c_features = jnp.stack(
        [
            jnp.ones(colloc_pts.shape[0]),
            colloc_pts[:, 0],
            colloc_pts[:, 1],
            colloc_pts[:, 0] ** 2,
            colloc_pts[:, 0] * colloc_pts[:, 1],
            colloc_pts[:, 1] ** 2,
        ],
        axis=-1,
    )
    target_val = jnp.asarray(0.3 * rng.normal(size=(9,)), dtype=jnp.float64)

    def completion_fn(p: Array) -> GlobalRelationSolution:
        return solve_global_relation(
            prep, features @ p, nl_term, boundary_data, config=cfg
        )

    def residual_of_z_and_p(z: Array, p: Array) -> Array:
        v_c = c_features @ p
        u_c = prep.lift.completed_value(colloc_pts, z, v_c, boundary_data)
        return u_c + 0.2 * u_c * u_c - target_val

    def coupled(p: Array) -> Array:
        return residual_of_z_and_p(completion_fn(p).z, p)

    ref_jac = jax.jacrev(coupled)(params)

    # 1. Without explicit optimality_fn (uses single-primal VJP/linearize)
    lin_fb, _ = build_jet_factored_residual_linearization(
        residual_of_z_and_p,
        completion_fn,
        params,
        policy=JetFactoredLinearizationPolicy(storage="dense", sweep_mode="auto"),
    )
    mat_fb = linalg_materialize(JacobianLinearOperator(lin_fb), MaterializationPolicy())
    np.testing.assert_allclose(mat_fb, ref_jac, rtol=1e-12, atol=1e-12)

    # 2. With PointwiseJetDecomposition + JetFactoredCompletion
    pw_jet = PointwiseJetDecomposition(
        lambda p: (c_features @ p)[:, None],
        lambda jt, z: (
            prep.lift.completed_value(colloc_pts, z, jt[:, 0], boundary_data)
            + 0.2 * prep.lift.completed_value(colloc_pts, z, jt[:, 0], boundary_data) ** 2
            - target_val
        ),
    )
    lin_pw, _ = build_jet_factored_residual_linearization(
        residual_of_z_and_p,
        lambda p: JetFactoredCompletion(completion_fn(p), rule="root"),
        params,
        policy=JetFactoredLinearizationPolicy(storage="dense"),
        pointwise_jet=pw_jet,
    )
    mat_pw = linalg_materialize(JacobianLinearOperator(lin_pw), MaterializationPolicy())
    np.testing.assert_allclose(mat_pw, ref_jac, rtol=1e-12, atol=1e-12)

    # 3. Directly inside NonlinearLeastSquaresProblem & CompositeLeastSquaresProblem
    pol = JetFactoredLinearizationPolicy(storage="dense")
    nlls = NonlinearLeastSquaresProblem(
        lambda p, _args: coupled(p),
        residual_linearization=lambda p, _args: build_jet_factored_residual_linearization(
            residual_of_z_and_p, completion_fn, p, policy=pol
        )[0],
    )
    gn_res = GaussNewton(linear_policy=LinearSolvePolicy(DenseQR())).solve(
        nlls,
        params,
        termination=OptimizationTermination(maximum_steps=8),
        args=None,
    )
    assert float(gn_res.objective) < 0.5 * float(
        jnp.dot(coupled(params), coupled(params))
    )

    comp = CompositeLeastSquaresProblem(
        lambda p, _args: coupled(p),
        lambda p, _args: 1e-3 * jnp.dot(p, p),
        residual_linearization=lambda p, _args: build_jet_factored_residual_linearization(
            residual_of_z_and_p, completion_fn, p, policy=pol
        )[0],
    )
    ggn_res = GeneralizedGaussNewton().solve(
        comp,
        params,
        termination=OptimizationTermination(maximum_steps=6),
        args=None,
    )
    assert float(ggn_res.objective) < float(comp.objective(params, None))


# ---------------------------------------------------------------------------
# Test 2: Resource Cap & Contract Refusal
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_jet_factored_resource_cap_and_contract_refusals() -> None:
    with pytest.raises(ValueError, match="storage"):
        JetFactoredLinearizationPolicy(
            storage="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="sweep_mode"):
        JetFactoredLinearizationPolicy(
            sweep_mode="backward",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="max_dense_elements"):
        JetFactoredLinearizationPolicy(max_dense_elements=0)

    # Exceeding max_dense_elements with storage='dense' fails closed!
    prep = _build_disk_prepared(rule="root", max_mode=1, test_order=1, kappa=1.5)
    params = jnp.ones((10,), dtype=jnp.float64)
    colloc = jnp.zeros((8, 2), dtype=jnp.float64)
    bdata = {"dn_u": jnp.zeros((24,), dtype=jnp.float64)}

    def comp(p: Array) -> GlobalRelationSolution:
        v = jnp.broadcast_to(jnp.sum(p), (prep.volume_coords.shape[0],))
        return solve_global_relation(prep, v, None, bdata)

    def res(z: Array, p: Array) -> Array:
        return prep.lift.completed_value(colloc, z, jnp.zeros((8,)), bdata) + p[0]

    # 8 * 10 = 80 > max_dense_elements=50 -> fails closed with ValueError!
    capped = JetFactoredLinearizationPolicy(storage="dense", max_dense_elements=50)
    with pytest.raises(ValueError, match="max_dense_elements"):
        build_jet_factored_residual_linearization(res, comp, params, policy=capped)

    # Same problem with storage='factored' succeeds despite small max_dense_elements!
    factored_ok = JetFactoredLinearizationPolicy(
        storage="factored", max_dense_elements=50
    )
    lin, ev = build_jet_factored_residual_linearization(
        res, comp, params, policy=factored_ok
    )
    assert ev.storage == "factored"
    assert lin.primal.shape == (8,)

    # FunctionalSolver.solve rejects non-policy and unsupported optimizers!
    solver, _, _, _ = _build_1d_mixed_bvp_solver(seed=0, hidden_width=6, num_colloc=10)
    with pytest.raises(TypeError, match="JetFactoredLinearizationPolicy"):
        solver.solve(
            num_iter=1,
            optim=GaussNewton(),
            residual_linearization_policy="dense",  # ty: ignore[invalid-argument-type]
            log_every=0,
        )
    with pytest.raises(ValueError, match="least-squares"):
        solver.solve(
            num_iter=1,
            optim=optax.sgd(1e-2),
            residual_linearization_policy=JetFactoredLinearizationPolicy(),
            log_every=0,
        )
    with pytest.raises(ValueError, match="does not support residual_linearization"):
        solver.solve(
            num_iter=1,
            optim=FiniteDifferenceGaussNewton(),
            residual_linearization_policy=JetFactoredLinearizationPolicy(),
            log_every=0,
        )

    # No-op builder when enforcement is None returns None cleanly.
    noop = functional_jet_factored_linearization_builder(
        None, policy=JetFactoredLinearizationPolicy()
    )
    assert noop(None, None, None) is None

    # Fokas--Schwarz invalid selectors / parameters fail closed!
    with pytest.raises(ValueError, match="left_transmission"):
        FokasSchwarzInterface(
            interface_id="if01",
            left_index=0,
            right_index=1,
            left_coords=[[0.5]],
            left_normals=[[1.0]],
            left_data_keys=("right_0",),
            right_data_keys=("left_1",),
            left_transmission="bogus",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="distinct subdomains"):
        FokasSchwarzInterface(
            interface_id="if00",
            left_index=0,
            right_index=0,
            left_coords=[[0.5]],
            left_normals=[[1.0]],
            left_data_keys=("right_0",),
            right_data_keys=("left_1",),
        )


# ---------------------------------------------------------------------------
# Test 3: Coupled ELM (ParameterSubspace + GaussNewton) -> Jet-Factored GN -> SSBroyden
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_coupled_elm_to_jet_factored_gn_to_ssbroyden_polish() -> None:
    solver, completion, u_star, z_exact = _build_1d_mixed_bvp_solver(
        seed=5, hidden_width=16, num_colloc=56, hidden_bandwidth=3.0
    )
    loss_key = jr.key(9)
    loss_init = float(solver.loss(key=loss_key))

    # Identify hidden-layer vs output-layer paths of the 1-hidden-layer MLP.
    leaves_with_paths = jax.tree_util.tree_flatten_with_path(solver.functions)[0]
    output_paths = tuple(
        jax.tree_util.keystr(path)
        for path, leaf in leaves_with_paths
        if eqx.is_inexact_array(leaf) and "layers[1]" in jax.tree_util.keystr(path)
    )
    assert len(output_paths) == 2

    hidden_paths = tuple(
        jax.tree_util.keystr(path)
        for path, leaf in leaves_with_paths
        if eqx.is_inexact_array(leaf) and "layers[0]" in jax.tree_util.keystr(path)
    )
    assert len(hidden_paths) == 2

    def _selected_arrays(
        funcs: Mapping[str, DomainFunction], paths: tuple[str, ...]
    ) -> tuple[Array, ...]:
        sub = ParameterSubspace.from_leaf_paths(funcs, paths)
        return tuple(jax.tree.leaves(sub.initial))

    hidden_w0, hidden_b0 = _selected_arrays(solver.functions, hidden_paths)
    out_w0, out_b0 = _selected_arrays(solver.functions, output_paths)

    # Stage 1: Coupled ELM — freeze hidden layer via ParameterSubspace, train output layer
    # with GaussNewton + dense Jet-Factored Linearization!
    elm_subspace = ParameterSubspace.from_leaf_paths(solver.functions, output_paths)
    dense_policy = JetFactoredLinearizationPolicy(storage="dense", sweep_mode="auto")
    gn_elm = GaussNewton(
        linear_policy=LinearSolvePolicy(
            GeneralizedLSMR(damping=1e-2),
            tolerance=TolerancePolicy(relative=1e-10, absolute=1e-12),
        )
    )

    stage1 = solver.solve(
        num_iter=6,
        optim=gn_elm,
        parameter_subspace=elm_subspace,
        residual_linearization_policy=dense_policy,
        seed=0,
        jit=True,
        keep_best=True,
        log_every=0,
    )
    loss_stage1 = float(stage1.loss(key=loss_key))
    hidden_w1, hidden_b1 = _selected_arrays(stage1.functions, hidden_paths)
    out_w1, out_b1 = _selected_arrays(stage1.functions, output_paths)

    # Hidden layer MUST remain bitwise frozen in Stage 1, output layer MUST move!
    assert bool(jnp.array_equal(hidden_w0, hidden_w1))
    assert bool(jnp.array_equal(hidden_b0, hidden_b1))
    assert not bool(jnp.array_equal(out_w0, out_w1))
    assert not bool(jnp.array_equal(out_b0, out_b1))
    assert loss_stage1 < 1e-4 * loss_init

    # Stage 2: Unfreeze all weights and run Jet-Factored GaussNewton!
    gn_full = GaussNewton(
        linear_policy=LinearSolvePolicy(
            GeneralizedLSMR(damping=1e-3),
            tolerance=TolerancePolicy(relative=1e-10, absolute=1e-12),
        )
    )
    stage2 = stage1.solve(
        num_iter=15,
        optim=gn_full,
        residual_linearization_policy=dense_policy,
        training=FunctionalTrainingPlan(),
        seed=1,
        jit=True,
        keep_best=True,
        log_every=0,
    )
    loss_stage2 = float(stage2.loss(key=loss_key))
    hidden_w2, hidden_b2 = _selected_arrays(stage2.functions, hidden_paths)
    assert not bool(jnp.array_equal(hidden_w1, hidden_w2))
    assert not bool(jnp.array_equal(hidden_b1, hidden_b2))
    assert loss_stage2 < 1e-2 * loss_stage1

    # Stage 3: Polish with SSBroyden!
    stage3 = stage2.solve(
        num_iter=25,
        optim=SSBroyden(),
        training=FunctionalTrainingPlan(),
        seed=2,
        jit=True,
        keep_best=True,
        log_every=0,
    )
    loss_stage3 = float(stage3.loss(key=loss_key))
    hidden_w3, hidden_b3 = _selected_arrays(stage3.functions, hidden_paths)
    assert not bool(jnp.array_equal(hidden_w2, hidden_w3))
    assert not bool(jnp.array_equal(hidden_b2, hidden_b3))
    assert loss_stage3 < loss_stage2
    assert loss_stage3 < 1e-9

    # Realize completed field and verify L^inf solution error < 1e-6 and exact z*!
    cond = _1d_field_condition(Interval1d(0.0, 1.0), "gr-1d-elm")
    res = completion.realize(
        stage3.functions,
        state=None,
        context=ConditionEvaluationContext(cond, accepted_step=0),
    )
    assert res.successful and res.fields is not None
    u_completed = res.fields["u"]
    eval_x = jnp.linspace(0.0, 1.0, 61, dtype=jnp.float64)[:, None]
    eval_batch = Interval1d(0.0, 1.0).component().points({"x": eval_x})
    u_pred = jnp.asarray(u_completed(eval_batch).data, dtype=jnp.float64)
    l_inf_err = float(jnp.max(jnp.abs(u_pred - u_star(eval_x))))
    assert l_inf_err < 1e-6
    np.testing.assert_allclose(u_pred[-1:], z_exact, rtol=1e-6, atol=1e-6)


@pytest.mark.strict_jax
def test_functional_solver_jet_factored_lm_and_ggn_factored_storage() -> None:
    """Verify factored storage with LevenbergMarquardt and GeneralizedGaussNewton under jit."""
    solver, _, _, _ = _build_1d_mixed_bvp_solver(seed=11, hidden_width=8, num_colloc=16)
    loss_before = float(solver.loss(key=jr.key(3)))
    factored_policy = JetFactoredLinearizationPolicy(
        storage="factored", sweep_mode="reverse"
    )

    trained_lm = solver.solve(
        num_iter=6,
        optim=LevenbergMarquardt(),
        residual_linearization_policy=factored_policy,
        seed=0,
        jit=True,
        keep_best=True,
        log_every=0,
    )
    assert float(trained_lm.loss(key=jr.key(3))) < 0.1 * loss_before

    trained_ggn = solver.solve(
        num_iter=4,
        optim=GeneralizedGaussNewton(),
        residual_linearization_policy=JetFactoredLinearizationPolicy(storage="dense"),
        seed=0,
        jit=True,
        keep_best=True,
        log_every=0,
    )
    assert float(trained_ggn.loss(key=jr.key(3))) < loss_before


# ---------------------------------------------------------------------------
# Test 4: Fokas--Schwarz Domain Decomposition (2-Subdomain & 3-Subdomain)
# ---------------------------------------------------------------------------


def _nonlinear_1d_exact_and_rhs(
    shift: float = 2.0, nl_coeff: float = 0.4
) -> tuple[Callable[[Array], Array], Callable[[Array], Array], Callable[[Array], Array]]:
    """Exact non-polynomial solution for (-d_x^2 + shift) u + nl_coeff u^3 = F on [0, 1]."""

    def u_exact(x: Array) -> Array:
        xv = x[..., 0]
        return 1.0 + 0.3 * jnp.cos(math.pi * xv) + 0.2 * jnp.sin(1.5 * math.pi * xv)

    def u_prime(x: Array) -> Array:
        xv = x[..., 0]
        return -0.3 * math.pi * jnp.sin(math.pi * xv) + 0.3 * math.pi * jnp.cos(
            1.5 * math.pi * xv
        )

    def f_rhs(x: Array) -> Array:
        xv = x[..., 0]
        u = u_exact(x)
        neg_uxx = 0.3 * (math.pi**2) * jnp.cos(math.pi * xv) + 0.45 * (
            math.pi**2
        ) * jnp.sin(1.5 * math.pi * xv)
        return neg_uxx + shift * u + nl_coeff * (u * u * u)

    return u_exact, u_prime, f_rhs


def _build_1d_schwarz_subdomain(
    *,
    subdomain_id: str,
    a: float,
    b: float,
    left_bc: str,
    right_bc: str,
    shift: float,
    nl_coeff: float,
    f_rhs: Callable[[Array], Array],
    physical_boundary_data: Mapping[str, Any],
    seed: int,
    hidden_width: int = 12,
    num_colloc: int = 18,
) -> FokasSchwarzSubdomain:
    """Build one 1D Fokas--Schwarz subdomain with exact Global Relation completion.

    Supported ``(left_bc, right_bc)`` modes:
    - ``("dirichlet-aux", "dirichlet-encode-flux")``: prescribed Dirichlet at both
      ends, auxiliary flux at left, unknown encoded flux ``u'(b)`` at right.
    - ``("dirichlet-encode-flux", "dirichlet-aux")``: prescribed Dirichlet at both
      ends, unknown encoded flux ``u'(a)`` at left, auxiliary flux at right.
    - ``("neumann-encode-value", "dirichlet-aux")``: prescribed Neumann ``u'(a)``
      and unknown encoded value ``u(a)`` at left; prescribed Dirichlet ``u(b)``
      and auxiliary flux at right.
    - ``("neumann-encode-value", "neumann-encode-value")``: prescribed Neumann
      ``u'(a), u'(b)`` at both ends; unknown encoded values ``(u(a), u(b))``.
    """
    vol_x, vol_w = _gl_interval(a, b, 18)
    vol_q = VolumeQuadrature(vol_x[:, None], vol_w)
    identity = OrderR1DGreenIdentity((0.0, 0.0, -1.0), shift=shift)
    basis = DispersionExponentialTestBasis((a, b), (0.0, 0.0, -1.0), shift=shift)

    left_pres: list[TraceComponent] = []
    left_unk: list[TraceComponent] = []
    left_aux: list[TraceComponent] = []
    right_pres: list[TraceComponent] = []
    right_unk: list[TraceComponent] = []
    right_aux: list[TraceComponent] = []
    unknown_jets: list[tuple[Any, int]] = []
    left_aux_map: dict[str, np.ndarray] | None = None
    right_aux_map: dict[str, np.ndarray] | None = None

    if left_bc == "dirichlet-aux":
        left_order = 1
        left_pres.append(TraceComponent("dirichlet", 0, "u"))
        left_aux.append(TraceComponent("derivative", 1, "d1_u"))
        left_aux_map = {"d1_u": np.ones((1, 1), dtype=np.float64)}
    elif left_bc == "dirichlet-encode-flux":
        left_order = 2
        left_pres.append(TraceComponent("dirichlet", 0, "u"))
        left_unk.append(TraceComponent("derivative", 1, "d1_u"))
        unknown_jets.append(("left", 1))
    elif left_bc == "neumann-encode-value":
        left_order = 2
        left_pres.append(TraceComponent("derivative", 1, "d1_u"))
        left_unk.append(TraceComponent("dirichlet", 0, "u"))
        unknown_jets.append(("left", 0))
    else:
        raise ValueError(f"Unknown left_bc {left_bc!r}.")

    if right_bc == "dirichlet-aux":
        right_order = 1
        right_pres.append(TraceComponent("dirichlet", 0, "u"))
        right_aux.append(TraceComponent("derivative", 1, "d1_u"))
        right_aux_map = {"d1_u": np.ones((1, 1), dtype=np.float64)}
    elif right_bc == "dirichlet-encode-flux":
        right_order = 2
        right_pres.append(TraceComponent("dirichlet", 0, "u"))
        right_unk.append(TraceComponent("derivative", 1, "d1_u"))
        unknown_jets.append(("right", 1))
    elif right_bc == "neumann-encode-value":
        right_order = 2
        right_pres.append(TraceComponent("derivative", 1, "d1_u"))
        right_unk.append(TraceComponent("dirichlet", 0, "u"))
        unknown_jets.append(("right", 0))
    else:
        raise ValueError(f"Unknown right_bc {right_bc!r}.")

    lift = EndpointHermiteLift(
        a,
        b,
        order=2,
        left_order=left_order,
        right_order=right_order,
        unknown_jets=tuple(unknown_jets),
    )
    partition = BoundaryPartition(
        prescribed={"left": tuple(left_pres), "right": tuple(right_pres)},
        unknown_encoded={"left": tuple(left_unk), "right": tuple(right_unk)},
        unknown_auxiliary={"left": tuple(left_aux), "right": tuple(right_aux)},
        patch_order=("left", "right"),
    )
    bnd_q = _interval_endpoint_quadratures(
        a, b, left_aux=left_aux_map, right_aux=right_aux_map
    )
    prepared = prepare_global_relation(
        GlobalRelationPlan(
            green_identity=identity,
            partition=partition,
            test_basis=basis,
            lift=lift,
            volume_quadrature=vol_q,
            boundary_quadrature=bnd_q,
            rule="root",
            is_linear=False,
        )
    )

    domain = Interval1d(a, b)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(hidden_width,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(seed),
    )
    functions = {"u": domain.Model("x")(model)}
    f_field = domain.Function("x")(lambda x: f_rhs(x[None])[0])

    def pde_residual(u: DomainFunction) -> DomainFunction:
        uxx = phx.operators.differential.laplacian(u)
        return -uxx + shift * u + nl_coeff * (u * u * u) - f_field

    source = fixed(
        materialize(
            mean_over(domain.component()),
            PointSampling(num_colloc),
            key=jr.key(seed + 500),
        )
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), pde_residual),
        source,
        label=f"pde_{subdomain_id}",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,))

    def q_nl(u: Array, x: Array) -> Array:
        return nl_coeff * (u * u * u) - f_rhs(x)

    return FokasSchwarzSubdomain(
        subdomain_id=subdomain_id,
        solver=solver,
        prepared_relation=prepared,
        source_field="u",
        nonlinear_term=q_nl,
        physical_boundary_data=physical_boundary_data,
        solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
    )


@pytest.mark.strict_jax
def test_fokas_schwarz_two_subdomains_exact_dtn_convergence() -> None:
    """2-subdomain non-overlapping Fokas--Schwarz on a nonlinear elliptic BVP on [0, 1]."""
    shift = 2.0
    nl_coeff = 0.4
    u_exact, u_prime, f_rhs = _nonlinear_1d_exact_and_rhs(shift=shift, nl_coeff=nl_coeff)
    u_left_bc = float(u_exact(jnp.asarray([[0.0]], dtype=jnp.float64))[0])
    u_right_bc = float(u_exact(jnp.asarray([[1.0]], dtype=jnp.float64))[0])

    sub0 = _build_1d_schwarz_subdomain(
        subdomain_id="left",
        a=0.0,
        b=0.5,
        left_bc="dirichlet-aux",
        right_bc="dirichlet-encode-flux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"left_0": u_left_bc},
        seed=1,
        hidden_width=12,
        num_colloc=32,
    )
    sub1 = _build_1d_schwarz_subdomain(
        subdomain_id="right",
        a=0.5,
        b=1.0,
        left_bc="neumann-encode-value",
        right_bc="dirichlet-aux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"right_0": u_right_bc},
        seed=2,
        hidden_width=12,
        num_colloc=32,
    )

    # At x=0.5: sub0 receives Dirichlet ("right_0"); sub1 receives Neumann (outward n=-1 -> d1_u = -dn_u!).
    iface = FokasSchwarzInterface(
        interface_id="x_half",
        left_index=0,
        right_index=1,
        left_coords=[[0.5]],
        left_normals=[[1.0]],
        left_transmission="dirichlet",
        right_transmission="neumann",
        left_data_keys=("right_0",),
        right_data_keys=("left_1",),
        right_data_adapter=lambda dn: -dn[0],
        initial_left_target=[0.5 * (u_left_bc + u_right_bc)],
    )
    adapter = GlobalRelationSchwarzAdapter((sub0, sub1), (iface,))

    # Exercise adapter boundary_data and extract_interface_traces contracts directly.
    init_state = adapter.initial_trace_state()
    bd0 = adapter.subdomain_boundary_data(0, init_state)
    assert "left_0" in bd0 and "right_0" in bd0
    comp0_init, _ = sub0.realize_completed_field(bd0)
    traces0 = adapter.extract_interface_traces(
        0, comp0_init, [[0.5]], [[1.0]], robin_alpha=2.0
    )
    assert set(traces0.keys()) == {"dirichlet", "neumann", "robin"}
    np.testing.assert_allclose(
        traces0["dirichlet"], [0.5 * (u_left_bc + u_right_bc)], rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        traces0["robin"],
        traces0["neumann"] + 2.0 * traces0["dirichlet"],
        rtol=1e-12,
        atol=1e-12,
    )

    result = solve_fokas_schwarz(
        adapter,
        max_cycles=10,
        relaxation=0.5,
        optimizer_factory=lambda: LevenbergMarquardt(
            linear_policy=LinearSolvePolicy(DenseQR()), initial_damping=1e-4
        ),
        steps_per_cycle=30,
        tolerance=1e-8,
        sweep="gauss-seidel",
        residual_linearization_policy=JetFactoredLinearizationPolicy(storage="dense"),
    )

    assert isinstance(result, FokasSchwarzResult)
    assert result.converged
    assert result.status == "converged"
    assert len(result.history) == result.cycles_completed
    assert all(isinstance(rec, FokasSchwarzCycleRecord) for rec in result.history)
    assert float(result.max_value_jump) < 1e-7
    assert float(result.max_flux_jump) < 1e-7

    # Verify global accuracy against exact reference on BOTH subdomains!
    x0 = jnp.linspace(0.0, 0.5, 25, dtype=jnp.float64)[:, None]
    x1 = jnp.linspace(0.5, 1.0, 25, dtype=jnp.float64)[:, None]
    u0_pred = adapter.extract_interface_traces(
        0, result.completed_fields[0], x0, jnp.ones_like(x0)
    )["dirichlet"]
    u1_pred = adapter.extract_interface_traces(
        1, result.completed_fields[1], x1, jnp.ones_like(x1)
    )["dirichlet"]
    err0 = float(jnp.max(jnp.abs(u0_pred - u_exact(x0))))
    err1 = float(jnp.max(jnp.abs(u1_pred - u_exact(x1))))
    assert max(err0, err1) < 1e-7

    # Check exact interface flux matches u_exact'(0.5) as well!
    flux_mid = adapter.extract_interface_traces(
        0, result.completed_fields[0], [[0.5]], [[1.0]]
    )["neumann"]
    np.testing.assert_allclose(
        flux_mid, u_prime(jnp.asarray([[0.5]], dtype=jnp.float64)), rtol=1e-6, atol=1e-6
    )


@pytest.mark.strict_jax
def test_fokas_schwarz_three_subdomains_exact_dtn_convergence() -> None:
    """3-subdomain non-overlapping Fokas--Schwarz on [0, 1/3], [1/3, 2/3], [2/3, 1]."""
    shift = 2.0
    nl_coeff = 0.4
    u_exact, _, f_rhs = _nonlinear_1d_exact_and_rhs(shift=shift, nl_coeff=nl_coeff)
    u_left_bc = float(u_exact(jnp.asarray([[0.0]], dtype=jnp.float64))[0])
    u_right_bc = float(u_exact(jnp.asarray([[1.0]], dtype=jnp.float64))[0])
    c1 = 1.0 / 3.0
    c2 = 2.0 / 3.0

    # Omega_0: physical Dirichlet at 0, interface Dirichlet at c1 -> completes Neumann u'(c1)!
    sub0 = _build_1d_schwarz_subdomain(
        subdomain_id="dom0",
        a=0.0,
        b=c1,
        left_bc="dirichlet-aux",
        right_bc="dirichlet-encode-flux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"left_0": u_left_bc},
        seed=21,
        hidden_width=10,
        num_colloc=24,
    )
    # Omega_1: interface Neumann at c1, interface Dirichlet at c2 -> completes (u(c1), u'(c2))!
    sub1 = _build_1d_schwarz_subdomain(
        subdomain_id="dom1",
        a=c1,
        b=c2,
        left_bc="neumann-encode-value",
        right_bc="dirichlet-encode-flux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={},
        seed=22,
        hidden_width=10,
        num_colloc=24,
    )
    # Omega_2: interface Neumann at c2, physical Dirichlet at 1 -> completes Dirichlet u(c2)!
    sub2 = _build_1d_schwarz_subdomain(
        subdomain_id="dom2",
        a=c2,
        b=1.0,
        left_bc="neumann-encode-value",
        right_bc="dirichlet-aux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"right_0": u_right_bc},
        seed=23,
        hidden_width=10,
        num_colloc=24,
    )

    # Interface 0-1 at c1: sub0 receives Dirichlet ("right_0"), sub1 receives Neumann ("left_1" = -dn_u).
    if01 = FokasSchwarzInterface(
        interface_id="if_0_1",
        left_index=0,
        right_index=1,
        left_coords=[[c1]],
        left_normals=[[1.0]],
        left_transmission="dirichlet",
        right_transmission="neumann",
        left_data_keys=("right_0",),
        right_data_keys=("left_1",),
        right_data_adapter=lambda dn: -dn[0],
        initial_left_target=[u_left_bc + c1 * (u_right_bc - u_left_bc)],
    )
    # Interface 1-2 at c2: sub1 receives Dirichlet ("right_0"), sub2 receives Neumann ("left_1" = -dn_u).
    if12 = FokasSchwarzInterface(
        interface_id="if_1_2",
        left_index=1,
        right_index=2,
        left_coords=[[c2]],
        left_normals=[[1.0]],
        left_transmission="dirichlet",
        right_transmission="neumann",
        left_data_keys=("right_0",),
        right_data_keys=("left_1",),
        right_data_adapter=lambda dn: -dn[0],
        initial_left_target=[u_left_bc + c2 * (u_right_bc - u_left_bc)],
    )

    result = solve_fokas_schwarz(
        (sub0, sub1, sub2),
        interfaces=(if01, if12),
        max_cycles=28,
        relaxation=0.5,
        optimizer_factory=lambda: LevenbergMarquardt(
            linear_policy=LinearSolvePolicy(DenseQR()), initial_damping=1e-4
        ),
        steps_per_cycle=20,
        tolerance=1e-8,
        sweep="gauss-seidel",
        residual_linearization_policy=JetFactoredLinearizationPolicy(storage="dense"),
    )

    assert result.converged
    assert result.status == "converged"
    assert float(result.max_value_jump) < 1e-7
    assert float(result.max_flux_jump) < 1e-7

    # Check global solution accuracy across all 3 subdomains!
    adapter = GlobalRelationSchwarzAdapter((sub0, sub1, sub2), (if01, if12))
    intervals = ((0.0, c1), (c1, c2), (c2, 1.0))
    max_global_err = 0.0
    for idx, (lo, hi) in enumerate(intervals):
        xs = jnp.linspace(lo, hi, 21, dtype=jnp.float64)[:, None]
        u_pred = adapter.extract_interface_traces(
            idx, result.completed_fields[idx], xs, jnp.ones_like(xs)
        )["dirichlet"]
        max_global_err = max(
            max_global_err, float(jnp.max(jnp.abs(u_pred - u_exact(xs))))
        )
    assert max_global_err < 1e-7


# ---------------------------------------------------------------------------
# Test 5: Audit Regressions — C3, H3, C2, H4 (Schwarz), L1
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "failure_mode",
    ["not_converged", "nonfinite", "not_pd", "singular"],
    ids=["not-converged", "nonfinite", "not-pd", "singular"],
)
@pytest.mark.parametrize(
    "use_optimality",
    [True, False],
    ids=["explicit-optimality", "fallback-completion"],
)
def test_jet_factored_linearization_masks_uncertified_completion(
    failure_mode: str,
    use_optimality: bool,
) -> None:
    params = jnp.asarray([0.5, -0.3, 0.8], dtype=jnp.float64)

    def make_solution(p: Array) -> GlobalRelationSolution:
        z = jnp.asarray([p[0] + 0.2, p[1] - 0.1], dtype=jnp.float64)
        j_c = jnp.eye(2, dtype=jnp.float64)
        converged = failure_mode != "not_converged"
        finite = failure_mode != "nonfinite"
        pd_cert = failure_mode != "not_pd"
        sens = (
            SensitivityStatus.SINGULAR
            if failure_mode == "singular"
            else SensitivityStatus.SUCCESS
        )
        ev = GlobalRelationEvidence(
            residual_norm=jnp.asarray(1e-12, dtype=jnp.float64),
            stationarity_norm=jnp.asarray(1e-12, dtype=jnp.float64),
            condition_number=jnp.asarray(2.0, dtype=jnp.float64),
            min_hessian_eigenvalue=jnp.asarray(1.0, dtype=jnp.float64),
            contraction_rate=jnp.asarray(0.1, dtype=jnp.float64),
            pd_certified=jnp.asarray(pd_cert, dtype=jnp.bool_),
            converged=jnp.asarray(converged, dtype=jnp.bool_),
            finite=jnp.asarray(finite, dtype=jnp.bool_),
            iterations=jnp.asarray(2, dtype=jnp.int32),
            status=RealizationStatus.SUCCESS,
            sensitivity_status=sens,
        )
        return GlobalRelationSolution(z=z, defining_jacobian=j_c, evidence=ev)

    def optimality_fn(z: Array, p: Array) -> Array:
        return z - jnp.asarray([p[0] + 0.2, p[1] - 0.1], dtype=jnp.float64)

    def residual_fn(z: Array, p: Array) -> Array:
        return jnp.asarray(
            [z[0] + p[0], z[1] + p[1], z[0] * z[1] + p[2]], dtype=jnp.float64
        )

    lin, ev = build_jet_factored_residual_linearization(
        residual_fn,
        make_solution,
        params,
        policy=JetFactoredLinearizationPolicy(storage="dense"),
        optimality_fn=optimality_fn if use_optimality else None,
        rule="least-squares" if failure_mode == "not_pd" else "root",
        require_pd_for_least_squares=True,
    )
    assert not bool(ev.certified)
    assert bool(jnp.isnan(ev.defining_condition_number))
    assert bool(jnp.all(jnp.isnan(lin.primal)))
    jac = linalg_materialize(JacobianLinearOperator(lin), MaterializationPolicy())
    assert bool(jnp.all(jnp.isnan(jac)))


@pytest.mark.strict_jax
def test_jet_factored_single_primal_eval_and_pointwise_jet_factored_refusal() -> None:
    params = jnp.asarray([0.4, -0.2, 0.7], dtype=jnp.float64)

    def make_solution(p: Array, *, m: int) -> GlobalRelationSolution:
        z = p[:m]
        j_c = jnp.eye(m, dtype=jnp.float64)
        ev = GlobalRelationEvidence(
            residual_norm=jnp.asarray(0.0, dtype=jnp.float64),
            stationarity_norm=jnp.asarray(0.0, dtype=jnp.float64),
            condition_number=jnp.asarray(1.0, dtype=jnp.float64),
            min_hessian_eigenvalue=jnp.asarray(1.0, dtype=jnp.float64),
            contraction_rate=jnp.asarray(0.0, dtype=jnp.float64),
            pd_certified=jnp.asarray(True, dtype=jnp.bool_),
            converged=jnp.asarray(True, dtype=jnp.bool_),
            finite=jnp.asarray(True, dtype=jnp.bool_),
            iterations=jnp.asarray(1, dtype=jnp.int32),
            status=RealizationStatus.SUCCESS,
            sensitivity_status=SensitivityStatus.SUCCESS,
        )
        return GlobalRelationSolution(z=z, defining_jacobian=j_c, evidence=ev)

    # 1. pointwise_jet with storage='factored' must raise ValueError!
    pw_jet = PointwiseJetDecomposition(
        lambda p: p[:, None],
        lambda jt, z: jt[:, 0] + z[0],
    )
    with pytest.raises(
        ValueError, match="pointwise_jet is only supported with storage='dense'"
    ):
        build_jet_factored_residual_linearization(
            lambda z, p: p + z[0],
            lambda p: make_solution(p, m=1),
            params,
            policy=JetFactoredLinearizationPolicy(storage="factored"),
            optimality_fn=lambda z, p: z - p[:1],
            pointwise_jet=pw_jet,
        )

    # 2. storage='dense' without pointwise_jet evaluates residual_of_z_and_params ONCE!
    dense_calls = 0

    def counting_res_dense(z: Array, p: Array) -> Array:
        nonlocal dense_calls
        dense_calls += 1
        return jnp.asarray(
            [p[0] ** 2 + z[0], p[1] + 2.0 * z[0], p[2] * p[0] - z[0]],
            dtype=jnp.float64,
        )

    lin_d, ev_d = build_jet_factored_residual_linearization(
        counting_res_dense,
        lambda p: make_solution(p, m=1),
        params,
        policy=JetFactoredLinearizationPolicy(storage="dense"),
        optimality_fn=lambda z, p: z - p[:1],
    )
    assert bool(ev_d.certified)
    assert dense_calls == 1
    assert lin_d.primal.shape == (3,)

    # 3. storage='factored' with m=0 calls residual ONCE (no duplicate direct_of_params);
    # with m=1 calls residual twice total (once in prepare_linearization, once for dR/dz; NOT 3x!).
    factored_m0_calls = 0

    def counting_res_m0(z: Array, p: Array) -> Array:
        del z
        nonlocal factored_m0_calls
        factored_m0_calls += 1
        return p * p + jnp.asarray(1.0, dtype=jnp.float64)

    lin_f0, ev_f0 = build_jet_factored_residual_linearization(
        counting_res_m0,
        lambda p: make_solution(p, m=0),
        params,
        policy=JetFactoredLinearizationPolicy(storage="factored"),
        optimality_fn=lambda z, _p: z,
    )
    assert bool(ev_f0.certified)
    assert factored_m0_calls == 1
    assert lin_f0.primal.shape == (3,)

    factored_m1_calls = 0

    def counting_res_m1(z: Array, p: Array) -> Array:
        nonlocal factored_m1_calls
        factored_m1_calls += 1
        return p * p + z[0]

    lin_f1, ev_f1 = build_jet_factored_residual_linearization(
        counting_res_m1,
        lambda p: make_solution(p, m=1),
        params,
        policy=JetFactoredLinearizationPolicy(storage="factored"),
        optimality_fn=lambda z, p: z - p[:1],
    )
    assert bool(ev_f1.certified)
    assert factored_m1_calls == 2
    assert lin_f1.primal.shape == (3,)


@pytest.mark.strict_jax
def test_fokas_schwarz_compiled_runner_fails_closed_without_nan_poisoning() -> None:
    shift = 2.0
    nl_coeff = 0.4
    u_exact, _, f_rhs = _nonlinear_1d_exact_and_rhs(shift=shift, nl_coeff=nl_coeff)
    u_left_bc = float(u_exact(jnp.asarray([[0.0]], dtype=jnp.float64))[0])
    u_right_bc = float(u_exact(jnp.asarray([[1.0]], dtype=jnp.float64))[0])

    # Tight tolerance with max_iterations=1 forces uncertified Global Relation completion.
    unconverging_cfg = GlobalRelationSolverConfig(
        max_iterations=1,
        residual_tolerance=1e-14,
        step_tolerance=0.0,
    )
    base_sub0 = _build_1d_schwarz_subdomain(
        subdomain_id="left_fail",
        a=0.0,
        b=0.5,
        left_bc="dirichlet-aux",
        right_bc="dirichlet-encode-flux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"left_0": u_left_bc},
        seed=31,
        hidden_width=6,
        num_colloc=10,
    )
    sub0 = FokasSchwarzSubdomain(
        subdomain_id=base_sub0.subdomain_id,
        solver=base_sub0.solver,
        prepared_relation=base_sub0.prepared_relation,
        source_field=base_sub0.source_field,
        nonlinear_term=base_sub0.nonlinear_term,
        physical_boundary_data=base_sub0.physical_boundary_data,
        solver_config=unconverging_cfg,
    )
    sub1 = _build_1d_schwarz_subdomain(
        subdomain_id="right_ok",
        a=0.5,
        b=1.0,
        left_bc="neumann-encode-value",
        right_bc="dirichlet-aux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"right_0": u_right_bc},
        seed=32,
        hidden_width=6,
        num_colloc=10,
    )
    iface = FokasSchwarzInterface(
        interface_id="fail_seam",
        left_index=0,
        right_index=1,
        left_coords=[[0.5]],
        left_normals=[[1.0]],
        left_transmission="dirichlet",
        right_transmission="neumann",
        left_data_keys=("right_0",),
        right_data_keys=("left_1",),
        right_data_adapter=lambda dn: -dn[0],
        initial_left_target=[5.0],
    )

    # solve_fokas_schwarz with both jit=True (compiled fast path) and jit=False
    # (slow path) fails closed cleanly on uncertified completion.
    for jit_flag in (True, False):
        with pytest.raises(
            RuntimeError,
            match="GlobalRelationCompletion failed|Global Relation completion failed",
        ):
            solve_fokas_schwarz(
                (sub0, sub1),
                interfaces=(iface,),
                max_cycles=3,
                steps_per_cycle=2,
                optimizer_factory=lambda: GaussNewton(),
                jit=jit_flag,
            )


@pytest.mark.strict_jax
def test_fokas_schwarz_fast_path_guards_nested_data_and_final_solver_binding() -> None:
    shift = 2.0
    nl_coeff = 0.4
    u_exact, _, f_rhs = _nonlinear_1d_exact_and_rhs(shift=shift, nl_coeff=nl_coeff)
    u_left_bc = float(u_exact(jnp.asarray([[0.0]], dtype=jnp.float64))[0])
    u_right_bc = float(u_exact(jnp.asarray([[1.0]], dtype=jnp.float64))[0])

    sub0 = _build_1d_schwarz_subdomain(
        subdomain_id="guard_left",
        a=0.0,
        b=0.5,
        left_bc="dirichlet-aux",
        right_bc="dirichlet-encode-flux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"left_0": u_left_bc},
        seed=41,
        hidden_width=6,
        num_colloc=10,
    )
    sub1 = _build_1d_schwarz_subdomain(
        subdomain_id="guard_right",
        a=0.5,
        b=1.0,
        left_bc="neumann-encode-value",
        right_bc="dirichlet-aux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"right_0": u_right_bc},
        seed=42,
        hidden_width=6,
        num_colloc=10,
    )

    # 1. Nested callable inside nested mapping disqualifies compiled fast path!
    assert _can_use_compiled_fast_path(
        sub0, GaussNewton(), {"prescribed": {"left": {"u": 1.0}}}, jit=True
    )
    assert not _can_use_compiled_fast_path(
        sub0,
        GaussNewton(),
        {"prescribed": {"left": {"u": lambda x: x}}},
        jit=True,
    )

    # 2. Nested numeric scalars are recursively promoted to float64 JAX arrays!
    normed = _normalize_dynamic_boundary_data(
        {"prescribed": {"left": {"u": 1.25, "flag": True}}, "scalar": 3}
    )
    assert isinstance(normed["prescribed"]["left"]["u"], Array)
    assert normed["prescribed"]["left"]["u"].dtype == jnp.float64
    assert normed["prescribed"]["left"]["flag"] is True
    assert isinstance(normed["scalar"], Array)
    assert normed["scalar"].dtype == jnp.float64

    # 3. Subdomain with attached ModelWithLoss is excluded from compiled fast path!
    domain = Interval1d(0.0, 0.5)
    mlp = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(4,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(43),
    )
    wrapped = ModelWithLoss(
        mlp,
        loss_terms=(
            ModelLossTerm(
                lambda m, **_kw: (
                    jnp.asarray(1e-3, dtype=jnp.float64)
                    * jnp.sum(m.layers[0].weight ** 2)
                ),
                label="reg",
            ),
        ),
    )
    mwl_solver = FunctionalSolver(
        functions={"u": domain.Model("x")(wrapped)},
        terms=sub0.solver.terms,
    )
    sub_mwl = FokasSchwarzSubdomain(
        subdomain_id="mwl_sub",
        solver=mwl_solver,
        prepared_relation=sub0.prepared_relation,
        source_field="u",
        nonlinear_term=sub0.nonlinear_term,
        physical_boundary_data={"left_0": u_left_bc},
    )
    assert not _can_use_compiled_fast_path(
        sub_mwl, GaussNewton(), {"left_0": u_left_bc, "right_0": 1.0}, jit=True
    )

    # 4. Non-string interface data keys are refused with TypeError (L1).
    with pytest.raises(TypeError, match="string keys"):
        FokasSchwarzInterface(
            interface_id="bad_key_type",
            left_index=0,
            right_index=1,
            left_coords=[[0.5]],
            left_normals=[[1.0]],
            left_data_keys=(123,),  # ty: ignore[invalid-argument-type]
            right_data_keys=("left_1",),
        )

    # 5. Slow path (jit=False) and fast path (jit=True) both re-bind ALL final_solvers
    # consistently to the final trace_state!
    iface = FokasSchwarzInterface(
        interface_id="bind_seam",
        left_index=0,
        right_index=1,
        left_coords=[[0.5]],
        left_normals=[[1.0]],
        left_transmission="dirichlet",
        right_transmission="neumann",
        left_data_keys=("right_0",),
        right_data_keys=("left_1",),
        right_data_adapter=lambda dn: -dn[0],
        initial_left_target=[0.5 * (u_left_bc + u_right_bc)],
    )
    adapter = GlobalRelationSchwarzAdapter((sub0, sub1), (iface,))
    for jit_flag in (False, True):
        res = solve_fokas_schwarz(
            adapter,
            max_cycles=1,
            relaxation=0.5,
            optimizer_factory=lambda: LevenbergMarquardt(
                linear_policy=LinearSolvePolicy(DenseQR()), initial_damping=1e-3
            ),
            steps_per_cycle=2,
            tolerance=1e-12,
            sweep="gauss-seidel",
            jit=jit_flag,
        )
        for idx, final_solver in enumerate(res.solvers):
            assert final_solver.enforcement is not None
            comp = final_solver.enforcement.realization_specs[-1].realization
            assert isinstance(comp, GlobalRelationCompletion)
            assert isinstance(comp.boundary_data_source, FixedRealizationSource)
            expected_bd = adapter.subdomain_boundary_data(idx, res.trace_state)
            actual_bd = comp.boundary_data_source.value
            for key, expected_val in expected_bd.items():
                np.testing.assert_allclose(
                    jnp.asarray(actual_bd[key], dtype=jnp.float64),
                    jnp.asarray(expected_val, dtype=jnp.float64),
                    rtol=1e-13,
                    atol=1e-13,
                )


@pytest.mark.strict_jax
@pytest.mark.parametrize("storage", ["dense", "factored"])
def test_jet_factored_uncertified_masks_primal_jvp_vjp_and_dense_jacobian(
    storage: JetLinearizationStorage,
) -> None:
    params = jnp.asarray([1.2, -0.7, 0.4], dtype=jnp.float64)
    tangent = jnp.asarray([0.5, -0.3, 0.8], dtype=jnp.float64)
    cotangent = jnp.asarray([1.0, -2.0], dtype=jnp.float64)
    policy = JetFactoredLinearizationPolicy(storage=storage, sweep_mode="auto")

    def _uncertified_evidence() -> GlobalRelationEvidence:
        return GlobalRelationEvidence(
            residual_norm=jnp.asarray(1.0, dtype=jnp.float64),
            stationarity_norm=jnp.asarray(1.0, dtype=jnp.float64),
            condition_number=jnp.asarray(1.0, dtype=jnp.float64),
            min_hessian_eigenvalue=jnp.asarray(1.0, dtype=jnp.float64),
            contraction_rate=jnp.asarray(0.0, dtype=jnp.float64),
            pd_certified=jnp.asarray(False, dtype=jnp.bool_),
            converged=jnp.asarray(False, dtype=jnp.bool_),
            finite=jnp.asarray(True, dtype=jnp.bool_),
            iterations=jnp.asarray(1, dtype=jnp.int32),
            status=RealizationStatus.SOLVE_FAILED,
            sensitivity_status=SensitivityStatus.SINGULAR,
        )

    # Case A: m == 0 with certified=False must mask primal, JVP, VJP, and Jacobian to NaN!
    def _comp_m0(_p: Array) -> GlobalRelationSolution:
        return GlobalRelationSolution(
            z=jnp.zeros((0,), dtype=jnp.float64),
            defining_jacobian=jnp.zeros((0, 0), dtype=jnp.float64),
            evidence=_uncertified_evidence(),
        )

    def _res_m0(_z: Array, p: Array) -> Array:
        return jnp.asarray([2.0 * p[0] + 1.0, p[1] - 3.0 * p[2]], dtype=jnp.float64)

    lin_m0, ev_m0 = build_jet_factored_residual_linearization(
        _res_m0, _comp_m0, params, policy=policy
    )
    assert not bool(ev_m0.certified)
    assert bool(jnp.all(jnp.isnan(lin_m0.primal)))
    assert bool(jnp.all(jnp.isnan(lin_m0.jvp(tangent))))
    assert bool(jnp.all(jnp.isnan(lin_m0.vjp(cotangent))))
    mat_m0 = linalg_materialize(
        JacobianLinearOperator(lin_m0), MaterializationPolicy(max_entries=100)
    )
    assert bool(jnp.all(jnp.isnan(mat_m0)))

    # Case B: m > 0 with a z-independent residual row and certified=False must mask ALL rows!
    def _comp_m2(p: Array) -> GlobalRelationSolution:
        return GlobalRelationSolution(
            z=jnp.asarray([p[0] + 1.0, p[1] - 0.5], dtype=jnp.float64),
            defining_jacobian=jnp.eye(2, dtype=jnp.float64),
            evidence=_uncertified_evidence(),
        )

    def _res_z_indep(z: Array, p: Array) -> Array:
        # Row 1 is completely independent of z -> without explicit masking it would leak finite values!
        return jnp.asarray(
            [z[0] + p[0], 3.0 * p[1] + 5.0 * p[2] + 1.0], dtype=jnp.float64
        )

    lin_m2, ev_m2 = build_jet_factored_residual_linearization(
        _res_z_indep, _comp_m2, params, policy=policy
    )
    assert not bool(ev_m2.certified)
    assert bool(jnp.all(jnp.isnan(lin_m2.primal)))
    assert bool(jnp.all(jnp.isnan(lin_m2.jvp(tangent))))
    assert bool(jnp.all(jnp.isnan(lin_m2.vjp(cotangent))))
    mat_m2 = linalg_materialize(
        JacobianLinearOperator(lin_m2), MaterializationPolicy(max_entries=100)
    )
    assert bool(jnp.all(jnp.isnan(mat_m2)))


@pytest.mark.strict_jax
def test_fokas_schwarz_compiled_trace_reuse_complex_normalization_and_fatal_statuses() -> (
    None
):
    # 1. Fatal optimizer status set covers all unrecoverable failure states.
    for status in (
        OptimizationStatus.LINEAR_SOLVE_FAILED,
        OptimizationStatus.INVALID_DIRECTION,
        OptimizationStatus.INFEASIBLE,
        OptimizationStatus.CONSTRAINT_QUALIFICATION_FAILED,
        OptimizationStatus.RESTORATION_FAILED,
    ):
        assert status in _FATAL_OPTIMIZER_STATUSES

    # 2. _normalize_dynamic_boundary_data recurses into list/tuple and preserves complex dtypes.
    normed = _normalize_dynamic_boundary_data(
        {
            "modes": [1.0 + 2.0j, (3.0, True)],
            "arr": np.asarray([1.0 - 0.5j, 2.0 + 0.0j], dtype=np.complex128),
        }
    )
    assert isinstance(normed["modes"], list)
    assert isinstance(normed["modes"][0], Array)
    assert normed["modes"][0].dtype == jnp.complex128
    assert isinstance(normed["modes"][1], tuple)
    assert isinstance(normed["modes"][1][0], Array)
    assert normed["modes"][1][0].dtype == jnp.float64
    assert normed["modes"][1][1] is True
    assert isinstance(normed["arr"], Array)
    assert normed["arr"].dtype == jnp.complex128

    # 3. Repeated solve_fokas_schwarz(..., jit=True) calls reuse the module-level compiled trace!
    shift = 2.0
    nl_coeff = 0.4
    u_exact, _, f_rhs = _nonlinear_1d_exact_and_rhs(shift=shift, nl_coeff=nl_coeff)
    u_left_bc = float(u_exact(jnp.asarray([[0.0]], dtype=jnp.float64))[0])
    u_right_bc = float(u_exact(jnp.asarray([[1.0]], dtype=jnp.float64))[0])
    sub0 = _build_1d_schwarz_subdomain(
        subdomain_id="reuse_left",
        a=0.0,
        b=0.5,
        left_bc="dirichlet-aux",
        right_bc="dirichlet-encode-flux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"left_0": u_left_bc},
        seed=51,
        hidden_width=6,
        num_colloc=10,
    )
    sub1 = _build_1d_schwarz_subdomain(
        subdomain_id="reuse_right",
        a=0.5,
        b=1.0,
        left_bc="neumann-encode-value",
        right_bc="dirichlet-aux",
        shift=shift,
        nl_coeff=nl_coeff,
        f_rhs=f_rhs,
        physical_boundary_data={"right_0": u_right_bc},
        seed=52,
        hidden_width=6,
        num_colloc=10,
    )
    iface = FokasSchwarzInterface(
        interface_id="reuse_seam",
        left_index=0,
        right_index=1,
        left_coords=[[0.5]],
        left_normals=[[1.0]],
        left_transmission="dirichlet",
        right_transmission="neumann",
        left_data_keys=("right_0",),
        right_data_keys=("left_1",),
        right_data_adapter=lambda dn: -dn[0],
        initial_left_target=[0.5 * (u_left_bc + u_right_bc)],
    )
    adapter = GlobalRelationSchwarzAdapter((sub0, sub1), (iface,))
    compiled_run: Any = _compiled_run_subdomain_once
    compiled_run._cached.clear_cache()

    res1 = solve_fokas_schwarz(
        adapter,
        max_cycles=1,
        relaxation=0.5,
        optimizer_factory=lambda: LevenbergMarquardt(
            linear_policy=LinearSolvePolicy(DenseQR()), initial_damping=1e-3
        ),
        steps_per_cycle=1,
        tolerance=1e-12,
        jit=True,
    )
    cache_after_1 = compiled_run._cached._cache_size()
    assert cache_after_1 > 0

    res2 = solve_fokas_schwarz(
        adapter,
        max_cycles=1,
        relaxation=0.5,
        optimizer_factory=lambda: LevenbergMarquardt(
            linear_policy=LinearSolvePolicy(DenseQR()), initial_damping=1e-3
        ),
        steps_per_cycle=1,
        tolerance=1e-12,
        jit=True,
    )
    cache_after_2 = compiled_run._cached._cache_size()
    assert cache_after_2 == cache_after_1
    np.testing.assert_allclose(
        res1.max_value_jump, res2.max_value_jump, rtol=1e-13, atol=1e-13
    )
