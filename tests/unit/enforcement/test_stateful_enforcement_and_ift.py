#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array, core as jax_core

import phydrax as phx
import phydrax.axes as cx
from phydrax._term import AbstractScalarTerm
from phydrax.conditions import (
    ArrayCodomain,
    CallableConditionOperator,
    Condition,
    ConditionQuantifier,
    ConditionRealizationStamp,
    Equality,
    FieldCodomain,
    FieldSpec,
    ProductFieldSpec,
)
from phydrax.domain import DomainFunction, Interval1d, PointSampling
from phydrax.enforcement import (
    AbstractFieldRealization,
    AdditiveCorrectionChart,
    ConditionEvaluationContext,
    EnforcementProgram,
    EnforcementSpec,
    EnforcementState,
    FieldMap,
    FieldRealizationResult,
    ImplicitRetractionEvidence,
    LocalNonlinearRetraction,
    MinimumDistanceRetraction,
    NonlinearFieldRetraction,
    PerStepRealizationSource,
    RealizationAdmission,
    RealizationFailure,
    RealizationLifecyclePhase,
    RealizationLifecycleState,
    RealizationSourceKind,
    RealizationSourceStamp,
    RealizationStatus,
)
from phydrax.integration import fixed, materialize, mean_over
from phydrax.nonlinear import NonlinearTermination
from phydrax.solver import (
    FunctionalCheckpointPolicy,
    FunctionalSolver,
    FunctionalTermBalancePolicy,
    FunctionalTrainingPlan,
    PseudoTransientPolicy,
    ResidualRelaxationMap,
)
from phydrax.solver._functional_gradient import (
    _checkpoint_enforcement_template,
    _compiled_prepare_least_squares_state,
    _FunctionalGradientLoss,
    _jit_stable_enforcement_state,
    _prepared_native_state,
    _resolve_functional_optimizer,
)
from phydrax.solver._functional_objective import (
    evaluate_prepared_objective,
    evaluate_prepared_scalar_remainder,
)
from phydrax.solver._functional_residual import (
    materialize_prepared_residual_terms,
    prepare_functional_residual,
    prepared_residual_jacobians,
    prepared_residual_terms_loss,
)
from phydrax.terms._residual import _QuadraticResidualData


def _tight_termination(maximum_steps: int = 40) -> NonlinearTermination:
    return NonlinearTermination(
        absolute_residual=1e-12,
        relative_residual=0.0,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=maximum_steps,
    )


def _central_fd_grad(fn: Any, x: Array, eps: float = 1e-6) -> Array:
    grad = np.zeros(x.shape, dtype=np.float64)
    x_np = np.asarray(x, dtype=np.float64)
    for idx in range(x_np.size):
        step = np.zeros_like(x_np)
        step[idx] = eps
        f_plus = float(fn(jnp.asarray(x_np + step, dtype=jnp.float64)))
        f_minus = float(fn(jnp.asarray(x_np - step, dtype=jnp.float64)))
        grad[idx] = (f_plus - f_minus) / (2.0 * eps)
    return jnp.asarray(grad, dtype=jnp.float64)


def _central_fd_hessian(fn: Any, x: Array, eps: float = 1e-4) -> Array:
    n = x.size
    hess = np.zeros((n, n), dtype=np.float64)
    x_np = np.asarray(x, dtype=np.float64)
    f0 = float(fn(jnp.asarray(x_np, dtype=jnp.float64)))
    for i in range(n):
        ei = np.zeros_like(x_np)
        ei[i] = eps
        f_pi = float(fn(jnp.asarray(x_np + ei, dtype=jnp.float64)))
        f_mi = float(fn(jnp.asarray(x_np - ei, dtype=jnp.float64)))
        hess[i, i] = (f_pi - 2.0 * f0 + f_mi) / (eps**2)
        for j in range(i + 1, n):
            ej = np.zeros_like(x_np)
            ej[j] = eps
            f_pp = float(fn(jnp.asarray(x_np + ei + ej, dtype=jnp.float64)))
            f_pm = float(fn(jnp.asarray(x_np + ei - ej, dtype=jnp.float64)))
            f_mp = float(fn(jnp.asarray(x_np - ei + ej, dtype=jnp.float64)))
            f_mm = float(fn(jnp.asarray(x_np - ei - ej, dtype=jnp.float64)))
            val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * eps**2)
            hess[i, j] = val
            hess[j, i] = val
    return jnp.asarray(hess, dtype=jnp.float64)


def _coupled_root_condition() -> Condition:
    codomain_vec = ArrayCodomain.from_shape((2,), dtype="float64")
    fields = ProductFieldSpec(
        (FieldSpec("u", codomain_vec), FieldSpec("p", codomain_vec))
    )

    def operator_fn(
        values: Mapping[str, Any], *, key: Any | None = None, **kwargs: Any
    ) -> Array:
        del key, kwargs
        u = values["u"]
        p = values["p"]
        return jnp.asarray(
            [
                u[0] ** 2 + 0.3 * u[0] * u[1] - p[0],
                u[1] ** 2 + 0.2 * u[0] - p[1],
            ],
            dtype=jnp.float64,
        )

    return Condition(
        "coupled-nonlinear-root",
        fields,
        CallableConditionOperator(operator_fn),
        codomain_vec,
        Equality(jnp.zeros((2,), dtype=jnp.float64)),
        quantifier=ConditionQuantifier.deterministic,
    )


def _unit_circle_condition() -> Condition:
    codomain_vec = ArrayCodomain.from_shape((2,), dtype="float64")
    codomain_scalar = ArrayCodomain.from_shape((1,), dtype="float64")
    fields = ProductFieldSpec((FieldSpec("u", codomain_vec),))

    def operator_fn(
        values: Mapping[str, Any], *, key: Any | None = None, **kwargs: Any
    ) -> Array:
        del key, kwargs
        u = values["u"]
        return jnp.asarray([jnp.sum(u**2) - 1.0], dtype=jnp.float64)

    return Condition(
        "unit-circle-manifold",
        fields,
        CallableConditionOperator(operator_fn),
        codomain_scalar,
        Equality(jnp.zeros((1,), dtype=jnp.float64)),
        quantifier=ConditionQuantifier.deterministic,
    )


@pytest.mark.strict_jax
def test_nonlinear_field_retraction_local_root_ift_first_and_second_derivatives() -> None:
    condition = _coupled_root_condition()
    retraction = LocalNonlinearRetraction(
        AdditiveCorrectionChart(("u",)),
        termination=_tight_termination(),
        certification_tolerance=1e-10,
    )
    context = ConditionEvaluationContext(condition, exact_required=False)
    u_guess = jnp.asarray([1.1, 1.3], dtype=jnp.float64)
    weights = jnp.asarray([1.7, -0.9], dtype=jnp.float64)

    def retract_u(p: Array) -> Array:
        result = retraction.realize({"u": u_guess, "p": p}, context=context)
        assert result.fields is not None
        return result.fields["u"]

    def objective(p: Array) -> Array:
        u_star = retract_u(p)
        return jnp.dot(weights, u_star) + 0.25 * jnp.sum(u_star**3)

    p0 = jnp.asarray([2.4, 3.1], dtype=jnp.float64)

    # Eager call preserves exact host evidence and certification.
    eager_result = retraction.realize({"u": u_guess, "p": p0}, context=context)
    assert eager_result.successful
    assert isinstance(eager_result.evidence, ImplicitRetractionEvidence)
    assert bool(eager_result.evidence.certified)
    assert eager_result.evidence.certificate.iterations > 0

    # JIT and vmap match eager values cleanly without ConcretizationTypeError.
    u_jit = jax.jit(retract_u)(p0)
    np.testing.assert_allclose(u_jit, retract_u(p0), rtol=1e-12, atol=1e-12)

    p_batch = jnp.asarray([[2.4, 3.1], [1.8, 2.5]], dtype=jnp.float64)
    u_vmap = jax.jit(jax.vmap(retract_u))(p_batch)
    np.testing.assert_allclose(u_vmap[0], retract_u(p_batch[0]), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u_vmap[1], retract_u(p_batch[1]), rtol=1e-12, atol=1e-12)

    # 1st derivatives (grad, jvp, vjp) match finite differences (< 1e-7).
    grad_ift = jax.jit(jax.grad(objective))(p0)
    grad_fd = _central_fd_grad(objective, p0)
    np.testing.assert_allclose(grad_ift, grad_fd, rtol=1e-7, atol=1e-7)

    tangent_dir = jnp.asarray([0.6, -0.8], dtype=jnp.float64)
    _, jvp_val = jax.jit(lambda p, v: jax.jvp(objective, (p,), (v,)))(p0, tangent_dir)
    np.testing.assert_allclose(
        jvp_val, jnp.dot(grad_ift, tangent_dir), rtol=1e-10, atol=1e-10
    )

    # 2nd derivatives (Hessian) via IFT match finite differences (< 1e-7).
    hess_ift = jax.jit(jax.hessian(objective))(p0)
    hess_fd = _central_fd_hessian(objective, p0)
    np.testing.assert_allclose(hess_ift, hess_fd, rtol=1e-7, atol=1e-7)


@pytest.mark.strict_jax
def test_nonlinear_field_retraction_minimum_distance_ift_first_and_second_derivatives() -> (
    None
):
    condition = _unit_circle_condition()
    retraction = MinimumDistanceRetraction(
        AdditiveCorrectionChart(("u",)),
        termination=_tight_termination(),
        certification_tolerance=1e-10,
    )
    context = ConditionEvaluationContext(condition, exact_required=False)
    weights = jnp.asarray([1.3, -2.1], dtype=jnp.float64)

    def retract_u(u_raw: Array) -> Array:
        result = retraction.realize({"u": u_raw}, context=context)
        assert result.fields is not None
        return result.fields["u"]

    def analytic_retract(u_raw: Array) -> Array:
        return u_raw / jnp.linalg.norm(u_raw)

    def objective(u_raw: Array) -> Array:
        return jnp.dot(weights, retract_u(u_raw))

    def analytic_objective(u_raw: Array) -> Array:
        return jnp.dot(weights, analytic_retract(u_raw))

    u0 = jnp.asarray([2.0, 1.2], dtype=jnp.float64)

    # Primal, JIT, and vmap match analytic nearest-point on unit circle.
    np.testing.assert_allclose(
        retract_u(u0), analytic_retract(u0), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        jax.jit(retract_u)(u0), analytic_retract(u0), rtol=1e-12, atol=1e-12
    )
    u_batch = jnp.asarray([[2.0, 1.2], [0.7, 1.9]], dtype=jnp.float64)
    np.testing.assert_allclose(
        jax.jit(jax.vmap(retract_u))(u_batch),
        jax.vmap(analytic_retract)(u_batch),
        rtol=1e-12,
        atol=1e-12,
    )

    # 1st derivatives (jacfwd, jacrev, grad) match analytic & FD (< 1e-7).
    jac_rev = jax.jit(jax.jacrev(retract_u))(u0)
    jac_fwd = jax.jit(jax.jacfwd(retract_u))(u0)
    jac_exact = jax.jacrev(analytic_retract)(u0)
    np.testing.assert_allclose(jac_rev, jac_exact, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(jac_fwd, jac_exact, rtol=1e-10, atol=1e-10)

    grad_ift = jax.jit(jax.grad(objective))(u0)
    grad_fd = _central_fd_grad(objective, u0)
    np.testing.assert_allclose(grad_ift, grad_fd, rtol=1e-7, atol=1e-7)

    # 2nd derivatives (Hessian) match analytic (< 1e-10) & FD (< 1e-7).
    hess_ift = jax.jit(jax.hessian(objective))(u0)
    hess_exact = jax.hessian(analytic_objective)(u0)
    hess_fd = _central_fd_hessian(objective, u0)
    np.testing.assert_allclose(hess_ift, hess_exact, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(hess_ift, hess_fd, rtol=1e-7, atol=1e-7)


@pytest.mark.strict_jax
def test_nonlinear_field_retraction_failure_eager_vs_traced_nan_propagation() -> None:
    codomain = ArrayCodomain.from_shape((1,), dtype="float64")
    fields_spec = ProductFieldSpec((FieldSpec("u", codomain),))

    def impossible_op(
        values: Mapping[str, Any], *, key: Any | None = None, **kwargs: Any
    ) -> Array:
        del key, kwargs
        return values["u"] ** 2 + 1.0

    condition = Condition(
        "impossible-real-root",
        fields_spec,
        CallableConditionOperator(impossible_op),
        codomain,
        Equality(jnp.zeros((1,), dtype=jnp.float64)),
        quantifier=ConditionQuantifier.deterministic,
    )
    retraction = NonlinearFieldRetraction(
        AdditiveCorrectionChart(("u",)),
        objective="local-root",
        termination=_tight_termination(maximum_steps=3),
        certification_tolerance=1e-8,
    )
    context = ConditionEvaluationContext(condition, exact_required=False)
    u0 = jnp.asarray([1.0], dtype=jnp.float64)

    # Eager host call returns explicit RealizationFailure withholding candidate fields.
    eager = retraction.realize({"u": u0}, context=context)
    assert not eager.successful
    assert eager.status is RealizationStatus.SOLVE_FAILED
    assert eager.fields is None
    assert eager.state.phase is RealizationLifecyclePhase.FAILED
    assert eager.state.last_failure is not None
    assert eager.state.last_failure.status is RealizationStatus.SOLVE_FAILED
    assert isinstance(eager.evidence, ImplicitRetractionEvidence)
    assert not bool(eager.evidence.certified)

    # Under jax.jit tracing, no ConcretizationTypeError occurs; failed coordinates are masked to NaN.
    def traced_call(u: Array) -> tuple[Array, Array]:
        res = retraction.realize({"u": u}, context=context)
        assert res.fields is not None
        assert res.stamp is not None
        assert res.stamp.exact is False
        assert res.evidence.certificate.iterations == 0
        return res.fields["u"], res.evidence.certified

    retracted_u, certified = jax.jit(traced_call)(u0)
    assert not bool(certified)
    assert bool(jnp.all(jnp.isnan(retracted_u)))


# ---------------------------------------------------------------------------
# Single-pass enforcement & stateful warm-start realizations
# ---------------------------------------------------------------------------


def _field_condition(domain: Interval1d, condition_id: str) -> Condition:
    support = domain.component()
    codomain = FieldCodomain(support)
    spec = ProductFieldSpec((FieldSpec("u", codomain),))

    def identity_op(
        values: Mapping[str, Any], *, key: Any | None = None, **kwargs: Any
    ) -> DomainFunction:
        del key, kwargs
        return values["u"]

    return Condition(
        condition_id,
        spec,
        CallableConditionOperator(identity_op),
        codomain,
        Equality(),
        quantifier=ConditionQuantifier.deterministic,
    )


@final
class _CountingRealization(AbstractFieldRealization):
    """Identity field realization that counts host invocations."""

    counter: list[int] = eqx.field(static=True)
    provider_id: str = eqx.field(static=True)

    def __init__(
        self, counter: list[int], /, *, provider_id: str = "test.counting"
    ) -> None:
        self.counter = counter
        self.provider_id = provider_id

    def admission(self, condition: Condition, /) -> RealizationAdmission:
        return RealizationAdmission(
            reads=condition.fields.sources,
            writes=condition.fields.sources,
            establishes=(condition.condition_id,),
        )

    def realize(
        self,
        fields: FieldMap,
        state: RealizationLifecycleState | None = None,
        *,
        context: ConditionEvaluationContext,
    ) -> FieldRealizationResult:
        self.counter.append(context.accepted_step)
        current = RealizationLifecycleState.initial() if state is None else state
        stamp = ConditionRealizationStamp(
            context.condition_id,
            "counting-bound",
            f"counting-gen-{current.generation}",
            self.provider_id,
            quantifier=context.quantifier,
            exact=True,
        )
        next_state = RealizationLifecycleState(
            phase=RealizationLifecyclePhase.READY,
            generation=current.generation + 1,
            accepted_step=context.accepted_step,
            parameter_revision=context.parameter_revision,
            values=current.values,
            source_stamps=current.source_stamps,
            realization_stamp=stamp,
        )
        return FieldRealizationResult.success(
            dict(fields),
            state=next_state,
            stamp=stamp,
        )


def _residual_solver(
    num_terms: int,
    counter: list[int],
    *,
    seed: int = 0,
) -> FunctionalSolver:
    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(6,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(seed),
    )
    functions = {"u": domain.Model("x")(model)}
    cond = _field_condition(domain, "counting-cond")
    program = EnforcementProgram.build(
        functions=functions,
        specs=(EnforcementSpec(cond, realization=_CountingRealization(counter)),),
    )
    target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]))
    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(12), key=jr.key(11))
    )
    scale = 1.0 / float(num_terms)
    terms = tuple(
        phx.terms.ResidualPenalty(
            phx.conditions.Residual(
                "u",
                domain.component(),
                lambda u, _target=target: u - _target,
                label=f"fit_{idx}",
            ),
            source,
            scale=scale,
            label=f"fit_{idx}",
        )
        for idx in range(num_terms)
    )
    return FunctionalSolver(
        functions=functions,
        terms=terms,
        enforcement=program,
    )


@pytest.mark.strict_jax
def test_single_pass_enforcement_across_three_residual_terms() -> None:
    # 1. Direct objective, residual, and Jacobian evaluation paths run realization 1x (not 3x).
    counter_direct: list[int] = []
    solver_3 = _residual_solver(3, counter_direct)
    prepared = solver_3.objective.prepare_training(
        range(len(solver_3.terms)),
        scale=1.0,
        evaluation_key=jr.key(1),
        sampling_key=jr.key(2),
        iteration=jnp.asarray(1.0, dtype=jnp.float64),
    )
    params, fixed_part = eqx.partition(solver_3.functions, eqx.is_inexact_array)

    counter_direct.clear()
    _ = evaluate_prepared_objective(prepared, solver_3.functions)
    assert len(counter_direct) == 1

    counter_direct.clear()
    residual = prepare_functional_residual(
        prepared, params, fixed_part, solver_3.enforcement
    )
    assert len(counter_direct) == 1

    counter_direct.clear()
    _ = residual.roots(params)
    assert len(counter_direct) == 1

    counter_direct.clear()
    _ = residual.term_blocks(params)
    assert len(counter_direct) == 1

    counter_direct.clear()
    _ = residual.blocks(params)
    assert len(counter_direct) == 1

    counter_direct.clear()
    _ = prepared_residual_terms_loss(
        params,
        fixed_part,
        solver_3.enforcement,
        residual.terms,
        iteration=prepared.iteration,
    )
    assert len(counter_direct) == 1

    counter_direct.clear()
    _, jacobians, _ = prepared_residual_jacobians(residual, params)
    assert len(jacobians) == 3
    assert len(counter_direct) == 1

    # 2. FunctionalSolver.solve under Optax, GaussNewton, and GeneralizedGaussNewton:
    # 3 terms must invoke the realization the EXACT SAME number of times as 1 term (1x per eval, not 3x).
    for label, optim in (
        ("optax", phx.optim.sgd(1e-2, momentum=0.9)),
        ("gauss_newton", phx.optim.GaussNewton()),
        ("generalized_gauss_newton", phx.optim.GeneralizedGaussNewton()),
    ):
        c1: list[int] = []
        c3: list[int] = []
        s1 = _residual_solver(1, c1)
        s3 = _residual_solver(3, c3)
        s1.solve(num_iter=2, optim=optim, seed=0, jit=False, keep_best=False, log_every=0)
        s3.solve(num_iter=2, optim=optim, seed=0, jit=False, keep_best=False, log_every=0)
        assert len(c1) > 0, f"{label}: realization was never invoked"
        assert len(c3) == len(c1), (
            f"{label}: expected 1x enforcement per evaluation "
            f"(1 term={len(c1)}, 3 terms={len(c3)})"
        )


# ---------------------------------------------------------------------------
# Protocol generalization (_SupportsQuadraticResidualData)
# ---------------------------------------------------------------------------


@final
class _CustomQuadraticTerm(AbstractScalarTerm):
    """Custom non-ResidualPenalty term exposing _quadratic_residual_data."""

    points: Any
    target: Array
    fields: tuple[str, ...] = eqx.field(static=True)
    label: str | None = eqx.field(static=True)

    def __init__(
        self, domain: Interval1d, target_fn: Any, *, label: str = "custom_quad"
    ) -> None:
        xs = jnp.linspace(0.0, 1.0, 8, dtype=jnp.float64)[:, None]
        batch = domain.component().points({"x": xs})
        self.points = batch
        self.target = jnp.asarray(target_fn(xs[:, 0]), dtype=jnp.float64)
        self.fields = ("u",)
        self.label = label

    def _quadratic_residual_data(
        self,
        functions: Mapping[str, DomainFunction],
        residual_override: Any = None,
        /,
        *,
        key: Any = None,
        iter_: Any = None,
        realization: Any = None,
        **kwargs: Any,
    ) -> _QuadraticResidualData:
        del residual_override, key, iter_, realization, kwargs
        pred = functions["u"](self.points)
        diff = cx.AxisArray(
            jnp.asarray(pred.data, dtype=jnp.float64) - self.target, dims=pred.dims
        )
        coeff = cx.AxisArray(
            jnp.full(self.target.shape, 1.0 / float(self.target.size), dtype=jnp.float64),
            dims=pred.dims,
        )
        loss = jnp.sum(coeff.data * (diff.data**2))
        return _QuadraticResidualData((diff,), (coeff,), loss)

    def loss(
        self,
        functions: Mapping[str, DomainFunction],
        /,
        *,
        key: Any = None,
        iter_: Any = None,
        **kwargs: Any,
    ) -> Array:
        return self._quadratic_residual_data(
            functions, key=key, iter_=iter_, **kwargs
        ).loss


@final
class _PlainScalarTerm(AbstractScalarTerm):
    """Non-quadratic scalar penalty that must remain in scalar remainder."""

    point: Any
    fields: tuple[str, ...] = eqx.field(static=True)
    label: str | None = eqx.field(static=True)

    def __init__(self, domain: Interval1d, *, label: str = "plain_scalar") -> None:
        self.point = domain.component().points(
            {"x": jnp.asarray([[0.5]], dtype=jnp.float64)}
        )
        self.fields = ("u",)
        self.label = label

    def loss(
        self,
        functions: Mapping[str, DomainFunction],
        /,
        *,
        key: Any = None,
        iter_: Any = None,
        **kwargs: Any,
    ) -> Array:
        del key, iter_, kwargs
        val = jnp.asarray(functions["u"](self.point).data, dtype=jnp.float64).reshape(())
        return 0.05 * jnp.abs(val)


@pytest.mark.strict_jax
def test_custom_quadratic_residual_protocol_term_and_scalar_remainder() -> None:
    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(6,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(3),
    )
    functions = {"u": domain.Model("x")(model)}
    quad_term = _CustomQuadraticTerm(domain, lambda x: jnp.sin(jnp.pi * x))
    plain_term = _PlainScalarTerm(domain)

    # Composite solver with custom quadratic term + plain scalar term.
    solver = FunctionalSolver(functions=functions, terms=(quad_term, plain_term))
    prepared = solver.objective.prepare_training(
        range(2),
        scale=1.0,
        evaluation_key=jr.key(4),
        sampling_key=jr.key(5),
        iteration=jnp.asarray(1.0, dtype=jnp.float64),
    )
    mat_terms = materialize_prepared_residual_terms(prepared, require_all=False)
    assert len(mat_terms) == 1
    assert mat_terms[0].term is quad_term
    with pytest.raises(TypeError, match="ResidualPenalty training terms only"):
        materialize_prepared_residual_terms(prepared, require_all=True)

    params, fixed_part = eqx.partition(functions, eqx.is_inexact_array)
    residual = prepare_functional_residual(prepared, params, fixed_part, None)
    np.testing.assert_allclose(
        residual.loss(params), quad_term.loss(functions), rtol=1e-12, atol=1e-12
    )
    remainder = evaluate_prepared_scalar_remainder(prepared, functions)
    np.testing.assert_allclose(
        remainder, plain_term.loss(functions), rtol=1e-12, atol=1e-12
    )

    # GaussNewton works directly on pure custom quadratic term.
    pure_solver = FunctionalSolver(functions=functions, terms=(quad_term,))
    loss_before = float(pure_solver.loss(key=jr.key(6)))
    pure_solved = pure_solver.solve(
        num_iter=5,
        optim=phx.optim.GaussNewton(),
        seed=0,
        keep_best=False,
        log_every=0,
    )
    assert float(pure_solved.loss(key=jr.key(6))) < loss_before

    # GeneralizedGaussNewton works on custom quadratic term + plain scalar remainder.
    comp_before = float(solver.loss(key=jr.key(7)))
    comp_solved = solver.solve(
        num_iter=5,
        optim=phx.optim.GeneralizedGaussNewton(),
        seed=0,
        keep_best=False,
        log_every=0,
    )
    assert float(comp_solved.loss(key=jr.key(7))) < comp_before


# ---------------------------------------------------------------------------
# Stateful EnforcementState lifecycle: warm-start, rollback, checkpoint resume
# ---------------------------------------------------------------------------


@final
class _WarmStartRealization(AbstractFieldRealization):
    """Stateful realization recording warm-start values and commit counts in lifecycle state."""

    probe_point: Any
    observed: list[tuple[int, int, float]] = eqx.field(static=True)
    provider_id: str = eqx.field(static=True)

    def __init__(
        self,
        domain: Interval1d,
        observed: list[tuple[int, int, float]],
        /,
        *,
        provider_id: str = "test.warm_start",
    ) -> None:
        self.probe_point = domain.component().points(
            {"x": jnp.asarray([[0.5]], dtype=jnp.float64)}
        )
        self.observed = observed
        self.provider_id = provider_id

    def admission(self, condition: Condition, /) -> RealizationAdmission:
        return RealizationAdmission(
            reads=condition.fields.sources,
            writes=condition.fields.sources,
            establishes=(condition.condition_id,),
        )

    def realize(
        self,
        fields: FieldMap,
        state: RealizationLifecycleState | None = None,
        *,
        context: ConditionEvaluationContext,
    ) -> FieldRealizationResult:
        current = RealizationLifecycleState.initial() if state is None else state
        if context.accepted_step < current.accepted_step:
            return FieldRealizationResult.failure(
                RealizationStatus.REFRESH_FAILED,
                state=current,
                message="Accepted step rewound during warm-start realization.",
            )
        prev_warm = current.values.get("warm_start", jnp.asarray(0.0, dtype=jnp.float64))
        prev_commits = current.values.get("commit_count", jnp.asarray(0, dtype=jnp.int32))
        if not isinstance(prev_warm, jax_core.Tracer):
            self.observed.append(
                (context.accepted_step, current.generation, float(prev_warm))
            )
        probe_val = jnp.asarray(
            fields["u"](self.probe_point).data, dtype=jnp.float64
        ).reshape(())
        next_gen = current.generation + 1
        stamps = {
            "warm_start": RealizationSourceStamp(
                "warm_start",
                RealizationSourceKind.ADAPTIVE,
                accepted_step=context.accepted_step,
                parameter_revision=context.parameter_revision,
                generation=next_gen,
            ),
            "commit_count": RealizationSourceStamp(
                "commit_count",
                RealizationSourceKind.PER_STEP,
                accepted_step=context.accepted_step,
                parameter_revision=context.parameter_revision,
                generation=next_gen,
            ),
        }
        stamp = ConditionRealizationStamp(
            context.condition_id,
            "warm-start-bound",
            f"warm-start-step-{context.accepted_step}-gen-{next_gen}",
            self.provider_id,
            quantifier=context.quantifier,
            exact=True,
        )
        next_state = RealizationLifecycleState(
            phase=RealizationLifecyclePhase.READY,
            generation=next_gen,
            accepted_step=context.accepted_step,
            parameter_revision=context.parameter_revision,
            values={
                "warm_start": probe_val,
                "commit_count": prev_commits + jnp.asarray(1, dtype=jnp.int32),
            },
            source_stamps=stamps,
            realization_stamp=stamp,
        )
        return FieldRealizationResult.success(
            dict(fields),
            state=next_state,
            stamp=stamp,
        )


def _warm_start_solver(
    observed: list[tuple[int, int, float]], *, seed: int = 0
) -> FunctionalSolver:
    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(6,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(seed),
    )
    functions = {"u": domain.Model("x")(model)}
    cond = _field_condition(domain, "warm-start-cond")
    program = EnforcementProgram.build(
        functions=functions,
        specs=(
            EnforcementSpec(cond, realization=_WarmStartRealization(domain, observed)),
        ),
    )
    target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]) + 0.5)
    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(12), key=jr.key(19))
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), lambda u: u - target),
        source,
        label="fit",
    )
    return FunctionalSolver(
        functions=functions,
        terms=(term,),
        enforcement=program,
    )


@final
class _NaNOnIterationTerm(AbstractScalarTerm):
    """Wrap a scalar term to return NaN on one specific attempt iteration."""

    inner: phx.terms.ResidualPenalty
    nan_iteration: float = eqx.field(static=True)
    fields: tuple[str, ...] = eqx.field(static=True)
    label: str | None = eqx.field(static=True)

    def __init__(self, inner: phx.terms.ResidualPenalty, nan_iteration: float, /) -> None:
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
        trigger = jnp.asarray(iter_, dtype=jnp.float64) == jnp.asarray(
            self.nan_iteration, dtype=jnp.float64
        )
        return jnp.where(trigger, jnp.asarray(jnp.nan, dtype=jnp.float64), val)


@pytest.mark.strict_jax
def test_stateful_enforcement_warm_start_persistence_and_rejection_rollback() -> None:
    # Part A: Warm-start persists and advances monotonically across accepted steps.
    observed: list[tuple[int, int, float]] = []
    solver = _warm_start_solver(observed)
    plan = FunctionalTrainingPlan()
    trained = solver.solve(
        num_iter=3,
        optim=phx.optim.sgd(5e-2),
        training=plan,
        seed=0,
        jit=False,
        keep_best=False,
        log_every=0,
    )
    assert trained.training_state is not None
    enf_state = trained.training_state.enforcement_state
    assert isinstance(enf_state, EnforcementState)
    assert enf_state.generation == 3
    assert enf_state.accepted_step == 3
    rstate = enf_state.realizations["warm-start-cond"]
    assert int(rstate.values["commit_count"]) == 3

    # Verify step 2 trials read generation 1 (accepted_step=1), step 3 trials read generation 2 (accepted_step=2).
    trial_generations = [gen for _, gen, _ in observed]
    assert 0 in trial_generations
    assert 1 in trial_generations
    assert 2 in trial_generations

    # Verify EnforcementProgram.apply(..., state=enf_state) works read-only without rewinding accepted_step.
    observed.clear()
    assert solver.enforcement is not None
    applied = solver.enforcement.apply(trained.functions, state=enf_state)
    assert "u" in applied
    assert observed == [
        (3, 3, float(rstate.values["warm_start"])),
    ]

    # Part B: Exact non-advancement / rollback on a rejected attempt (attempt 2 returns NaN).
    observed_rej: list[tuple[int, int, float]] = []
    base_solver = _warm_start_solver(observed_rej)
    base_term = base_solver.terms[0]
    assert isinstance(base_term, phx.terms.ResidualPenalty)
    solver_rej = FunctionalSolver(
        functions=base_solver.functions,
        terms=(_NaNOnIterationTerm(base_term, 2.0),),
        enforcement=base_solver.enforcement,
    )
    trained_rej = solver_rej.solve(
        num_iter=3,
        optim=phx.optim.sgd(5e-2),
        training=FunctionalTrainingPlan(),
        seed=0,
        jit=False,
        keep_best=False,
        log_every=0,
    )
    assert trained_rej.training_state is not None
    assert (
        int(trained_rej.training_diagnostics["optimizer/rejected_attempts_nonfinite"])
        == 1
    )
    rej_enf = trained_rej.training_state.enforcement_state
    assert isinstance(rej_enf, EnforcementState)
    # 3 attempts, 1 rejected -> exactly 2 accepted steps and 2 enforcement commits!
    assert rej_enf.accepted_step == 2
    assert rej_enf.generation == 2
    assert int(rej_enf.realizations["warm-start-cond"].values["commit_count"]) == 2

    # Confirm the rejected attempt 2 did NOT advance enforcement_state:
    # - Commit calls advance accepted_step beyond the incoming generation (step == gen + 1):
    #   there must be exactly two commits: (1, 0) and (2, 1), none on rejected attempt 2!
    # - Every trial between commit 1 and commit 2 (rejected attempt 2 + attempt 3 trial)
    #   must observe the exact committed (accepted_step=1, generation=1, same warm_start).
    step_gen_pairs = [(step, gen) for step, gen, _ in observed_rej]
    commit_indices = [idx for idx, (step, gen) in enumerate(step_gen_pairs) if step > gen]
    assert [step_gen_pairs[idx] for idx in commit_indices] == [(1, 0), (2, 1)]
    between_commits = observed_rej[commit_indices[0] + 1 : commit_indices[1]]
    assert len(between_commits) >= 2
    assert all(step == 1 and gen == 1 for step, gen, _ in between_commits)
    warm_between = {round(warm, 12) for _, _, warm in between_commits}
    assert len(warm_between) == 1


def test_stateful_enforcement_checkpoint_save_and_resume_roundtrip(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "stateful_enforcement_ckpt"
    plan = FunctionalTrainingPlan(
        checkpoint=FunctionalCheckpointPolicy(ckpt_dir, every=2, save_final=True)
    )

    # Continuous 4-step reference run.
    ref_obs: list[tuple[int, int, float]] = []
    ref_solver = _warm_start_solver(ref_obs, seed=5)
    ref_trained = ref_solver.solve(
        num_iter=4,
        optim=phx.optim.adam(2e-2),
        training=FunctionalTrainingPlan(),
        seed=0,
        jit=True,
        keep_best=False,
        log_every=0,
    )
    assert ref_trained.training_state is not None
    ref_enf = ref_trained.training_state.enforcement_state
    assert isinstance(ref_enf, EnforcementState)
    assert ref_enf.generation == 4
    assert ref_enf.accepted_step == 4

    # Split run: train 2 steps & publish checkpoint, then resume on a fresh solver to step 4.
    part1_obs: list[tuple[int, int, float]] = []
    solver_part1 = _warm_start_solver(part1_obs, seed=5)
    part1 = solver_part1.solve(
        num_iter=2,
        optim=phx.optim.adam(2e-2),
        training=plan,
        seed=0,
        jit=True,
        keep_best=False,
        log_every=0,
    )
    assert part1.training_state is not None
    assert part1.training_state.enforcement_state is not None
    assert part1.training_state.enforcement_state.generation == 2
    assert part1.training_state.enforcement_state.accepted_step == 2
    saved_warm = part1.training_state.enforcement_state.realizations[
        "warm-start-cond"
    ].values["warm_start"]

    # Fresh solver (no in-memory training_state) loads from checkpoint on disk and finishes steps 3..4.
    part2_obs: list[tuple[int, int, float]] = []
    fresh_solver = _warm_start_solver(part2_obs, seed=5)
    assert fresh_solver.training_state is None
    resumed = fresh_solver.solve(
        num_iter=4,
        optim=phx.optim.adam(2e-2),
        training=plan,
        resume=True,
        seed=0,
        jit=True,
        keep_best=False,
        log_every=0,
    )
    assert resumed.training_state is not None
    resumed_enf = resumed.training_state.enforcement_state
    assert isinstance(resumed_enf, EnforcementState)
    assert resumed_enf.generation == 4
    assert resumed_enf.accepted_step == 4
    assert int(resumed_enf.realizations["warm-start-cond"].values["commit_count"]) == 4

    # Resumed final parameters and enforcement warm-start match the continuous 4-step reference!
    ref_leaves = jax.tree.leaves(eqx.filter(ref_trained.functions, eqx.is_inexact_array))
    res_leaves = jax.tree.leaves(eqx.filter(resumed.functions, eqx.is_inexact_array))
    for left, right in zip(ref_leaves, res_leaves, strict=True):
        np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        resumed_enf.realizations["warm-start-cond"].values["warm_start"],
        ref_enf.realizations["warm-start-cond"].values["warm_start"],
        rtol=1e-12,
        atol=1e-12,
    )
    assert float(saved_warm) != float(
        resumed_enf.realizations["warm-start-cond"].values["warm_start"]
    )


# ---------------------------------------------------------------------------
# ParameterSubspace support for least-squares, composite, and iterative routes
# ---------------------------------------------------------------------------


def _multilayer_mlp_solver() -> tuple[
    FunctionalSolver, phx.nn.parameters.ParameterSubspace
]:
    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(6, 6),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(42),
    )
    functions = {"u": domain.Model("x")(model)}
    target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]) + 0.3 * x[0])
    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(16), key=jr.key(43))
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), lambda u: u - target),
        source,
        label="fit",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,))
    # Train ONLY the final readout layer (layers[2]); freeze hidden layers 0 and 1.
    all_subspace = phx.nn.parameters.ParameterSubspace(
        solver.functions, eqx.is_inexact_array
    )
    selected_paths = tuple(
        path for path in all_subspace.leaf_paths if ".layers[2]." in path
    )
    assert len(selected_paths) == 2
    subspace = phx.nn.parameters.ParameterSubspace.from_leaf_paths(
        solver.functions, selected_paths
    )
    return solver, subspace


@pytest.mark.parametrize(
    ("name", "optim"),
    [
        pytest.param(
            "gauss_newton", phx.optim.GaussNewton(), marks=pytest.mark.strict_jax
        ),
        pytest.param(
            "levenberg_marquardt",
            phx.optim.LevenbergMarquardt(),
            marks=pytest.mark.strict_jax,
        ),
        pytest.param(
            "generalized_gauss_newton",
            phx.optim.GeneralizedGaussNewton(),
            marks=pytest.mark.strict_jax,
        ),
        pytest.param("bfgs_iterative", phx.optim.BFGS(), marks=pytest.mark.strict_jax),
        ("optax_lbfgs", phx.optim.lbfgs()),
    ],
    ids=[
        "gauss_newton",
        "levenberg_marquardt",
        "generalized_gauss_newton",
        "bfgs_iterative",
        "optax_lbfgs",
    ],
)
def test_parameter_subspace_with_native_and_lbfgs_optimizers(
    name: str, optim: Any
) -> None:
    del name
    solver, subspace = _multilayer_mlp_solver()
    initial_loss = float(solver.loss(key=jr.key(100)))
    initial_selected = tuple(jax.tree.leaves(subspace.initial))

    trained = solver.solve(
        num_iter=6,
        optim=optim,
        parameter_subspace=subspace,
        seed=0,
        keep_best=False,
        log_every=0,
    )
    final_loss = float(trained.loss(key=jr.key(100)))
    rebased = subspace.rebase(trained.functions)
    final_selected = tuple(jax.tree.leaves(rebased.initial))

    assert final_loss < initial_loss
    assert any(
        not bool(jnp.array_equal(before, after))
        for before, after in zip(initial_selected, final_selected, strict=True)
    )
    assert bool(eqx.tree_equal(subspace.frozen, rebased.frozen))


@pytest.mark.strict_jax
def test_parameter_subspace_still_refused_for_mirror_and_riemannian() -> None:
    solver, subspace = _multilayer_mlp_solver()
    dummy_params = {"point": jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)}
    chart = phx.metrix.CoordinateChart("c", ("x0", "x1", "x2"))
    legendre = phx.metrix.LegendreGeometry(
        phx.metrix.HessianGeometry(lambda p: 0.5 * jnp.sum(p**2), chart=chart),
        lambda q: q,
        primal_support=phx.metrix.ChartSupport(
            chart, lambda p: jnp.all(jnp.isfinite(p), axis=-1), support_id="euclid-p"
        ),
        dual_support=phx.metrix.ChartSupport(
            chart, lambda q: jnp.all(jnp.isfinite(q), axis=-1), support_id="euclid-d"
        ),
        geometry_id="euclid-legendre",
    )
    mirror = phx.optim.mirror_descent(
        phx.optim.ParameterMirrorGeometry(dummy_params, {"['point']": legendre}),
        learning_rate=1e-2,
    )
    riemannian = phx.optim.riemannian_sgd(
        phx.optim.ParameterGeometry.from_leaf_paths(
            dummy_params, {"['point']": phx.metrix.SphereManifold(3)}
        ),
        learning_rate=1e-2,
    )
    with pytest.raises(ValueError, match="unsupported by mirror and Riemannian"):
        solver.solve(
            num_iter=1,
            optim=mirror,
            parameter_subspace=subspace,
            keep_best=False,
            log_every=0,
        )
    with pytest.raises(ValueError, match="unsupported by mirror and Riemannian"):
        solver.solve(
            num_iter=1,
            optim=riemannian,
            parameter_subspace=subspace,
            keep_best=False,
            log_every=0,
        )


# ---------------------------------------------------------------------------
# Audit regressions: C1, H1, H4
# ---------------------------------------------------------------------------


@final
class _FailOnAcceptedStepRealization(AbstractFieldRealization):
    """Succeeds on trial/step 0 and fails closed on accepted step >= fail_step."""

    fail_step: int = eqx.field(static=True)
    provider_id: str = eqx.field(static=True)

    def __init__(self, fail_step: int = 1) -> None:
        self.fail_step = fail_step
        self.provider_id = "test.fail_on_step"

    def admission(self, condition: Condition, /) -> RealizationAdmission:
        return RealizationAdmission(
            reads=condition.fields.sources,
            writes=condition.fields.sources,
            establishes=(condition.condition_id,),
        )

    def realize(
        self,
        fields: FieldMap,
        state: RealizationLifecycleState | None = None,
        *,
        context: ConditionEvaluationContext,
    ) -> FieldRealizationResult:
        current = RealizationLifecycleState.initial() if state is None else state
        if context.accepted_step >= self.fail_step:
            failure = RealizationFailure(
                RealizationStatus.SOLVE_FAILED,
                "injected accepted-step enforcement failure",
                accepted_step=context.accepted_step,
                attempt=context.attempt,
            )
            failed_state = RealizationLifecycleState(
                phase=RealizationLifecyclePhase.FAILED,
                generation=current.generation,
                accepted_step=current.accepted_step,
                parameter_revision=current.parameter_revision,
                values=current.values,
                source_stamps=current.source_stamps,
                realization_stamp=current.realization_stamp,
                last_failure=failure,
            )
            return FieldRealizationResult.failure(
                RealizationStatus.SOLVE_FAILED,
                state=failed_state,
                message=failure.message,
            )
        next_gen = current.generation + 1
        stamp = ConditionRealizationStamp(
            context.condition_id,
            "fail-on-step-bound",
            f"step-{context.accepted_step}-gen-{next_gen}",
            self.provider_id,
            quantifier=context.quantifier,
            exact=True,
        )
        next_state = RealizationLifecycleState(
            phase=RealizationLifecyclePhase.READY,
            generation=next_gen,
            accepted_step=context.accepted_step,
            parameter_revision=context.parameter_revision,
            values={"marker": jnp.asarray(1.0, dtype=jnp.float64)},
            source_stamps={
                "marker": RealizationSourceStamp(
                    "marker",
                    RealizationSourceKind.PER_STEP,
                    accepted_step=context.accepted_step,
                    parameter_revision=context.parameter_revision,
                    generation=next_gen,
                )
            },
            realization_stamp=stamp,
        )
        return FieldRealizationResult.success(
            dict(fields),
            state=next_state,
            stamp=stamp,
        )


@pytest.mark.strict_jax
def test_jit_stable_enforcement_state_refuses_failed_realization_cleanly() -> None:
    failure = RealizationFailure(
        RealizationStatus.SOLVE_FAILED,
        "diverged nonlinear completion",
        accepted_step=2,
        attempt=0,
    )
    failed_rstate = RealizationLifecycleState(
        phase=RealizationLifecyclePhase.FAILED,
        generation=2,
        accepted_step=2,
        parameter_revision=0,
        last_failure=failure,
    )
    enf_state = EnforcementState(
        {},
        {"cond-a": failed_rstate},
        accepted_step=2,
        generation=2,
        last_failure=failure,
    )
    with pytest.raises(RuntimeError, match="diverged nonlinear completion"):
        _jit_stable_enforcement_state(enf_state)


@pytest.mark.strict_jax
def test_accepted_step_enforcement_failure_fails_closed_before_commit() -> None:
    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(4,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(71),
    )
    functions = {"u": domain.Model("x")(model)}
    cond = _field_condition(domain, "fail-on-commit")
    program = EnforcementProgram.build(
        functions=functions,
        specs=(EnforcementSpec(cond, realization=_FailOnAcceptedStepRealization(1)),),
    )
    target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]))
    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(8), key=jr.key(72))
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), lambda u: u - target),
        source,
        label="fit",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,), enforcement=program)

    committed_steps: list[int] = []

    def hook(step: int, _params: Any) -> None:
        committed_steps.append(step)

    with pytest.raises(RuntimeError, match="injected accepted-step enforcement failure"):
        solver.solve(
            num_iter=2,
            optim=phx.optim.sgd(1e-2),
            seed=0,
            jit=False,
            keep_best=False,
            log_every=0,
            _accepted_update_hook=hook,
        )
    assert committed_steps == []


@pytest.mark.strict_jax
def test_jit_enforcement_preinit_avoids_epoch_0_to_1_recompile() -> None:
    trace_calls: list[int] = []

    @final
    class _TracingWarmStartRealization(AbstractFieldRealization):
        probe_point: Any
        provider_id: str = eqx.field(static=True)

        def __init__(self, domain: Interval1d) -> None:
            self.probe_point = domain.component().points(
                {"x": jnp.asarray([[0.5]], dtype=jnp.float64)}
            )
            self.provider_id = "test.trace_warm_start"

        def admission(self, condition: Condition, /) -> RealizationAdmission:
            return RealizationAdmission(
                reads=condition.fields.sources,
                writes=condition.fields.sources,
                establishes=(condition.condition_id,),
            )

        def realize(
            self,
            fields: FieldMap,
            state: RealizationLifecycleState | None = None,
            *,
            context: ConditionEvaluationContext,
        ) -> FieldRealizationResult:
            current = RealizationLifecycleState.initial() if state is None else state
            probe_val = jnp.asarray(
                fields["u"](self.probe_point).data, dtype=jnp.float64
            ).reshape(())
            if isinstance(probe_val, jax_core.Tracer):
                trace_calls.append(1)
            next_gen = current.generation + 1
            stamp = ConditionRealizationStamp(
                context.condition_id,
                "trace-warm",
                f"gen-{next_gen}",
                self.provider_id,
                quantifier=context.quantifier,
                exact=True,
            )
            next_state = RealizationLifecycleState(
                phase=RealizationLifecyclePhase.READY,
                generation=next_gen,
                accepted_step=context.accepted_step,
                parameter_revision=context.parameter_revision,
                values={"warm": probe_val},
                source_stamps={
                    "warm": RealizationSourceStamp(
                        "warm",
                        RealizationSourceKind.ADAPTIVE,
                        accepted_step=context.accepted_step,
                        parameter_revision=context.parameter_revision,
                        generation=next_gen,
                    )
                },
                realization_stamp=stamp,
            )
            return FieldRealizationResult.success(
                dict(fields),
                state=next_state,
                stamp=stamp,
            )

    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(4,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(81),
    )
    functions = {"u": domain.Model("x")(model)}
    cond = _field_condition(domain, "trace-cond")
    program = EnforcementProgram.build(
        functions=functions,
        specs=(EnforcementSpec(cond, realization=_TracingWarmStartRealization(domain)),),
    )
    target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]))
    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(8), key=jr.key(82))
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), lambda u: u - target),
        source,
        label="fit",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,), enforcement=program)
    # Without surrogate plane diagnostics, all 4 epochs share a single compiled trace!
    solver.solve(
        num_iter=4,
        optim=phx.optim.sgd(1e-2),
        training=None,
        seed=0,
        jit=True,
        keep_best=False,
        log_every=0,
    )
    assert len(trace_calls) == 1

    # With FunctionalTrainingPlan, 1 epoch vs 4 epochs execute the exact same trace count.
    trace_calls.clear()
    solver.solve(
        num_iter=1,
        optim=phx.optim.sgd(1e-2),
        training=FunctionalTrainingPlan(),
        seed=0,
        jit=True,
        keep_best=False,
        log_every=0,
    )
    traces_1 = len(trace_calls)
    trace_calls.clear()
    trained = solver.solve(
        num_iter=4,
        optim=phx.optim.sgd(1e-2),
        training=FunctionalTrainingPlan(),
        seed=0,
        jit=True,
        keep_best=False,
        log_every=0,
    )
    assert trained.training_state is not None
    assert trained.training_state.enforcement_state is not None
    assert trained.training_state.enforcement_state.generation == 4
    assert len(trace_calls) == traces_1


@pytest.mark.strict_jax
def test_checkpoint_enforcement_template_preserves_restored_stamps_and_fails_closed(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "template_stamps_ckpt"
    plan = FunctionalTrainingPlan(
        checkpoint=FunctionalCheckpointPolicy(ckpt_dir, every=3, save_final=True)
    )
    observed: list[tuple[int, int, float]] = []
    solver = _warm_start_solver(observed, seed=13)
    solver.solve(
        num_iter=3,
        optim=phx.optim.sgd(2e-2),
        training=plan,
        seed=0,
        jit=True,
        keep_best=False,
        log_every=0,
    )
    template = _checkpoint_enforcement_template(
        solver.enforcement,
        solver.functions,
        str(ckpt_dir),
        jr.key(0),
    )
    assert template is not None
    assert template.generation == 3
    assert template.accepted_step == 3
    rstate = template.realizations["warm-start-cond"]
    assert rstate.generation == 3
    assert rstate.accepted_step == 3
    assert isinstance(rstate.realization_stamp, ConditionRealizationStamp)
    assert rstate.realization_stamp.condition_id == "warm-start-cond"
    assert rstate.last_failure is None
    for stamp in rstate.source_stamps.values():
        assert stamp.generation == 3
        assert stamp.accepted_step == 3

    # When prepare_step fails during template building, raise RuntimeError cleanly.
    domain = Interval1d(0.0, 1.0)
    failing_cond = _field_condition(domain, "warm-start-cond")
    failing_program = EnforcementProgram.build(
        functions=solver.functions,
        specs=(
            EnforcementSpec(
                failing_cond, realization=_FailOnAcceptedStepRealization(fail_step=1)
            ),
        ),
    )
    with pytest.raises(RuntimeError, match="Failed to build checkpoint enforcement"):
        _checkpoint_enforcement_template(
            failing_program,
            solver.functions,
            str(ckpt_dir),
            jr.key(0),
        )


@pytest.mark.strict_jax
def test_prepared_native_state_honors_jit_false() -> None:
    from phydrax._training_kernel import prepare_training_kernel, TrainingKernelSpec
    from phydrax.linalg import prepare_linearization
    from phydrax.optim._kernel_rules import LeastSquaresUpdateRule
    from phydrax.solver._functional_kernel import (
        functional_kernel_objective,
        functional_lanes,
        FUNCTIONAL_REJECTION_BUDGET,
        FUNCTIONAL_ROOT_AUTHORITY,
        functional_training_tree,
    )

    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(4,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(91),
    )
    functions = {"u": domain.Model("x")(model)}
    target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]))
    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(8), key=jr.key(92))
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), lambda u: u - target),
        source,
        label="fit",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,))
    method = phx.optim.GaussNewton()
    route = _resolve_functional_optimizer(method, None, None, None)
    tree = functional_training_tree(solver.functions)
    loss = _FunctionalGradientLoss(None, None, False)

    observed_traced: list[bool] = []

    def residual_builder(model_state: Any, fixed_lane: Any, payload: Any) -> Any:
        def _res(parameters: Any) -> Array:
            trained, held = functional_lanes(parameters, model_state, fixed_lane)
            fns = eqx.combine(trained, held)
            return jnp.asarray(
                term._quadratic_residual_data(
                    fns, key=payload.model_loss_key, iter_=payload.iteration
                )
                .residuals[0]
                .data,
                dtype=jnp.float64,
            ).reshape((-1,))

        return _res

    def lin_builder(model_state: Any, fixed_lane: Any, payload: Any) -> Any:
        res_fn = residual_builder(model_state, fixed_lane, payload)

        def _lin(parameters: Any) -> Any:
            first_leaf = jax.tree.leaves(parameters)[0]
            observed_traced.append(isinstance(first_leaf, jax_core.Tracer))
            return prepare_linearization(res_fn, parameters)

        return _lin

    rule = LeastSquaresUpdateRule(
        method,
        residual_builder,
        termination=phx.optim.OptimizationTermination(maximum_steps=2),
        rule_id="test-jit-flag",
        residual_linearization=lin_builder,
    )
    kernel = prepare_training_kernel(
        tree,
        (functional_kernel_objective(loss),),
        TrainingKernelSpec(
            rule, context="test-jit-flag", rejection_budget=FUNCTIONAL_REJECTION_BUDGET
        ),
        root_authority=FUNCTIONAL_ROOT_AUTHORITY,
    )
    probe_state = kernel.init(tree, jr.key(0))
    probe_payload = solver.objective.prepare_training(
        (0,),
        scale=1.0,
        evaluation_key=jr.key(1),
        sampling_key=jr.key(2),
        iteration=jnp.asarray(1.0, dtype=jnp.float64),
    )

    observed_traced.clear()
    _ = _prepared_native_state(route, kernel, probe_state, probe_payload, loss, jit=False)
    assert observed_traced == [False]

    observed_traced.clear()
    _ = _prepared_native_state(route, kernel, probe_state, probe_payload, loss, jit=True)
    assert observed_traced == [True]


@final
class _StateKeyObserverRealization(AbstractFieldRealization):
    """Stateful realization recording received enforcement state and PRNG key."""

    observed: list[tuple[bool, bool, int]] = eqx.field(static=True)
    provider_id: str = eqx.field(static=True)

    def __init__(
        self,
        observed: list[tuple[bool, bool, int]],
        /,
    ) -> None:
        self.observed = observed
        self.provider_id = "test:state-key-observer"

    def admission(self, condition: Condition, /) -> RealizationAdmission:
        return RealizationAdmission(
            reads=condition.fields.sources,
            writes=condition.fields.sources,
            establishes=(condition.condition_id,),
        )

    def realize(
        self,
        fields: FieldMap,
        state: RealizationLifecycleState | None = None,
        *,
        context: ConditionEvaluationContext,
    ) -> FieldRealizationResult:
        self.observed.append(
            (state is not None, context.prng_key is not None, context.accepted_step)
        )
        current = RealizationLifecycleState.initial() if state is None else state
        offset = current.values.get("offset", jnp.asarray(0.25, dtype=jnp.float64))
        u_fn = fields["u"]
        shifted = DomainFunction(
            domain=u_fn.domain,
            deps=u_fn.deps,
            func=lambda *args, **kwargs: u_fn.func(*args, **kwargs) + offset,
            metadata=u_fn.metadata,
        )
        next_gen = current.generation + 1
        stamp = ConditionRealizationStamp(
            context.condition_id,
            "state-key-observer",
            f"state-key-gen-{next_gen}",
            self.provider_id,
            quantifier=context.quantifier,
            exact=True,
        )
        next_state = RealizationLifecycleState(
            phase=RealizationLifecyclePhase.READY,
            generation=next_gen,
            accepted_step=context.accepted_step,
            parameter_revision=context.parameter_revision,
            values={"offset": offset + jnp.asarray(0.1, dtype=jnp.float64)},
            source_stamps={
                "offset": RealizationSourceStamp(
                    "offset",
                    RealizationSourceKind.ADAPTIVE,
                    accepted_step=context.accepted_step,
                    parameter_revision=context.parameter_revision,
                    generation=next_gen,
                )
            },
            realization_stamp=stamp,
        )
        return FieldRealizationResult.success(
            {**dict(fields), "u": shifted}, state=next_state, stamp=stamp
        )


@pytest.mark.strict_jax
def test_surrogate_transforms_forward_enforcement_state_and_key() -> None:
    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(4,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(101),
    )
    functions = {"u": domain.Model("x")(model)}
    cond = _field_condition(domain, "surrogate-state-cond")
    observed: list[tuple[bool, bool, int]] = []
    program = EnforcementProgram.build(
        functions=functions,
        specs=(
            EnforcementSpec(cond, realization=_StateKeyObserverRealization(observed)),
        ),
    )
    target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]))
    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(8), key=jr.key(102))
    )
    term_a = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), lambda u: u - target),
        source,
        label="fit_a",
    )
    term_b = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), lambda u: u + 0.5 * target),
        source,
        label="fit_b",
    )
    solver = FunctionalSolver(
        functions=functions, terms=(term_a, term_b), enforcement=program
    )

    # 1. FunctionalTermBalancePolicy forwards enforcement_state & enforcement_key.
    balance_policy = FunctionalTermBalancePolicy(
        (phx.terms.ResidualBlockRef(0), phx.terms.ResidualBlockRef(1)),
        method="gradient_norm",
        start=1,
        every=1,
    )
    observed.clear()
    trained_bal = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(1e-2),
        training=FunctionalTrainingPlan(term_balance=balance_policy),
        seed=0,
        jit=False,
        keep_best=False,
        log_every=0,
    )
    assert len(observed) > 0
    assert all(has_key for _, has_key, _ in observed)
    assert any(has_state and step >= 1 for has_state, _, step in observed)
    assert trained_bal.training_state is not None
    assert trained_bal.training_state.enforcement_state is not None
    assert trained_bal.training_state.enforcement_state.accepted_step == 2

    # 2. PseudoTransientPolicy forwards enforcement_state & enforcement_key.
    pt_policy = PseudoTransientPolicy(
        0,
        ResidualRelaxationMap(
            "u",
            lambda value: value,
            operator_semantic_id="identity-pt",
            operator_numeric_id="identity-pt",
        ),
        inverse_step=2.0,
        freshness="experimental_fixed",
    )
    observed.clear()
    trained_pt = solver.solve(
        num_iter=2,
        optim=phx.optim.sgd(1e-2),
        training=FunctionalTrainingPlan(pseudo_transient=(pt_policy,)),
        seed=0,
        jit=False,
        keep_best=False,
        log_every=0,
    )
    assert len(observed) > 0
    assert all(has_key for _, has_key, _ in observed)
    assert any(has_state and step >= 1 for has_state, _, step in observed)
    assert trained_pt.training_state is not None
    assert trained_pt.training_state.enforcement_state is not None
    assert trained_pt.training_state.enforcement_state.accepted_step == 2


@final
class _PerStepKeyedShiftRealization(AbstractFieldRealization):
    """Realization driven by a PerStepRealizationSource consuming prng_key and step."""

    source: PerStepRealizationSource = eqx.field(static=True)
    provider_id: str = eqx.field(static=True)

    def __init__(self, source: PerStepRealizationSource, /) -> None:
        self.source = source
        self.provider_id = "test:per-step-keyed-shift"

    def admission(self, condition: Condition, /) -> RealizationAdmission:
        return RealizationAdmission(
            reads=condition.fields.sources,
            writes=condition.fields.sources,
            establishes=(condition.condition_id,),
        )

    def realize(
        self,
        fields: FieldMap,
        state: RealizationLifecycleState | None = None,
        *,
        context: ConditionEvaluationContext,
    ) -> FieldRealizationResult:
        current = RealizationLifecycleState.initial() if state is None else state
        if self.source.needs_refresh(current, context):
            shift = jnp.asarray(
                self.source.resolve(current, context).value, dtype=jnp.float64
            )
            next_gen = current.generation + 1
            stamps = {
                self.source.name: RealizationSourceStamp(
                    self.source.name,
                    RealizationSourceKind.PER_STEP,
                    accepted_step=context.accepted_step,
                    parameter_revision=context.parameter_revision,
                    generation=next_gen,
                )
            }
        else:
            shift = current.values[self.source.name]
            next_gen = current.generation
            stamps = dict(current.source_stamps)
        u_fn = fields["u"]
        shifted = DomainFunction(
            domain=u_fn.domain,
            deps=u_fn.deps,
            func=lambda *args, **kwargs: u_fn.func(*args, **kwargs) + shift,
            metadata=u_fn.metadata,
        )
        stamp = ConditionRealizationStamp(
            context.condition_id,
            "per-step-keyed-shift",
            f"per-step-gen-{next_gen}",
            self.provider_id,
            quantifier=context.quantifier,
            exact=True,
        )
        next_state = RealizationLifecycleState(
            phase=RealizationLifecyclePhase.READY,
            generation=next_gen,
            accepted_step=context.accepted_step,
            parameter_revision=context.parameter_revision,
            values={self.source.name: shift},
            source_stamps=stamps,
            realization_stamp=stamp,
        )
        return FieldRealizationResult.success(
            {**dict(fields), "u": shifted}, state=next_state, stamp=stamp
        )


@pytest.mark.strict_jax
def test_per_step_realization_source_epoch0_jit_parity() -> None:
    def _shift_provider(ctx: ConditionEvaluationContext) -> Array:
        if ctx.prng_key is None:
            raise ValueError("Expected non-None prng_key on evaluation context.")
        noise = jr.normal(ctx.prng_key, (), dtype=jnp.float64)
        return jnp.asarray(0.1, dtype=jnp.float64) * noise + jnp.asarray(
            0.05 * ctx.accepted_step, dtype=jnp.float64
        )

    def _build_solver() -> FunctionalSolver:
        domain = Interval1d(0.0, 1.0)
        model = phx.nn.models.MLP(
            in_size=1,
            out_size="scalar",
            hidden_sizes=(5,),
            activation=jnp.tanh,
            rwf=False,
            key=jr.key(111),
        )
        functions = {"u": domain.Model("x")(model)}
        cond = _field_condition(domain, "per-step-keyed-cond")
        src = PerStepRealizationSource("shift", _shift_provider)
        program = EnforcementProgram.build(
            functions=functions,
            specs=(
                EnforcementSpec(cond, realization=_PerStepKeyedShiftRealization(src)),
            ),
        )
        target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]))
        batch_source = fixed(
            materialize(mean_over(domain.component()), PointSampling(8), key=jr.key(112))
        )
        term = phx.terms.ResidualPenalty(
            phx.conditions.Residual("u", domain.component(), lambda u: u - target),
            batch_source,
            label="fit",
        )
        return FunctionalSolver(functions=functions, terms=(term,), enforcement=program)

    for num_iter in (1, 2):
        eager = _build_solver().solve(
            num_iter=num_iter,
            optim=phx.optim.sgd(5e-2),
            training=FunctionalTrainingPlan(),
            seed=7,
            jit=False,
            keep_best=False,
            log_every=0,
        )
        jitted = _build_solver().solve(
            num_iter=num_iter,
            optim=phx.optim.sgd(5e-2),
            training=FunctionalTrainingPlan(),
            seed=7,
            jit=True,
            keep_best=False,
            log_every=0,
        )
        eager_leaves = jax.tree.leaves(eqx.filter(eager.functions, eqx.is_inexact_array))
        jit_leaves = jax.tree.leaves(eqx.filter(jitted.functions, eqx.is_inexact_array))
        for left, right in zip(eager_leaves, jit_leaves, strict=True):
            np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)
        assert eager.training_state is not None and jitted.training_state is not None
        assert eager.training_state.enforcement_state is not None
        assert jitted.training_state.enforcement_state is not None
        np.testing.assert_allclose(
            eager.training_state.enforcement_state.realizations[
                "per-step-keyed-cond"
            ].values["shift"],
            jitted.training_state.enforcement_state.realizations[
                "per-step-keyed-cond"
            ].values["shift"],
            rtol=1e-12,
            atol=1e-12,
        )


@pytest.mark.strict_jax
def test_repeated_gauss_newton_solve_reuses_compiled_prepare_state() -> None:
    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(4,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(121),
    )
    functions = {"u": domain.Model("x")(model)}
    target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]))
    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(8), key=jr.key(122))
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), lambda u: u - target),
        source,
        label="fit",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,))
    compiled_prepare: Any = _compiled_prepare_least_squares_state
    compiled_prepare._cached.clear_cache()
    for _ in range(3):
        solver = solver.solve(
            num_iter=1,
            optim=phx.optim.GaussNewton(),
            jit=True,
            keep_best=False,
            log_every=0,
        )
    assert compiled_prepare._cached._cache_size() == 1


@final
class _MixedSourceStampRealization(AbstractFieldRealization):
    """Realization with both FIXED and PER_STEP source stamps + realization_stamp."""

    provider_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.provider_id = "test:mixed-source-stamps"

    def admission(self, condition: Condition, /) -> RealizationAdmission:
        return RealizationAdmission(
            reads=condition.fields.sources,
            writes=condition.fields.sources,
            establishes=(condition.condition_id,),
        )

    def realize(
        self,
        fields: FieldMap,
        state: RealizationLifecycleState | None = None,
        *,
        context: ConditionEvaluationContext,
    ) -> FieldRealizationResult:
        current = RealizationLifecycleState.initial() if state is None else state
        next_gen = current.generation + 1
        fixed_stamp = current.source_stamps.get(
            "fixed_src",
            RealizationSourceStamp(
                "fixed_src",
                RealizationSourceKind.FIXED,
                accepted_step=0,
                parameter_revision=0,
                generation=1,
            ),
        )
        per_step_stamp = RealizationSourceStamp(
            "per_step_src",
            RealizationSourceKind.PER_STEP,
            accepted_step=context.accepted_step,
            parameter_revision=context.parameter_revision,
            generation=next_gen,
        )
        stamp = ConditionRealizationStamp(
            context.condition_id,
            "mixed-bound",
            f"mixed-gen-{next_gen}",
            self.provider_id,
            quantifier=context.quantifier,
            exact=True,
        )
        next_state = RealizationLifecycleState(
            phase=RealizationLifecyclePhase.READY,
            generation=next_gen,
            accepted_step=context.accepted_step,
            parameter_revision=context.parameter_revision,
            values={
                "fixed_src": jnp.asarray(1.0, dtype=jnp.float64),
                "per_step_src": jnp.asarray(float(next_gen), dtype=jnp.float64),
            },
            source_stamps={"fixed_src": fixed_stamp, "per_step_src": per_step_stamp},
            realization_stamp=stamp,
        )
        return FieldRealizationResult.success(dict(fields), state=next_state, stamp=stamp)


@pytest.mark.strict_jax
def test_checkpoint_enforcement_template_preserves_fixed_source_stamps(
    tmp_path: Path,
) -> None:
    ckpt_dir = tmp_path / "mixed_stamps_ckpt"
    plan = FunctionalTrainingPlan(
        checkpoint=FunctionalCheckpointPolicy(ckpt_dir, every=3, save_final=True)
    )
    domain = Interval1d(0.0, 1.0)
    model = phx.nn.models.MLP(
        in_size=1,
        out_size="scalar",
        hidden_sizes=(4,),
        activation=jnp.tanh,
        rwf=False,
        key=jr.key(131),
    )
    functions = {"u": domain.Model("x")(model)}
    cond = _field_condition(domain, "mixed-cond")
    program = EnforcementProgram.build(
        functions=functions,
        specs=(EnforcementSpec(cond, realization=_MixedSourceStampRealization()),),
    )
    target = domain.Function("x")(lambda x: jnp.sin(jnp.pi * x[0]))
    source = fixed(
        materialize(mean_over(domain.component()), PointSampling(8), key=jr.key(132))
    )
    term = phx.terms.ResidualPenalty(
        phx.conditions.Residual("u", domain.component(), lambda u: u - target),
        source,
        label="fit",
    )
    solver = FunctionalSolver(functions=functions, terms=(term,), enforcement=program)
    solver.solve(
        num_iter=3,
        optim=phx.optim.sgd(1e-2),
        training=plan,
        seed=0,
        jit=True,
        keep_best=False,
        log_every=0,
    )
    template = _checkpoint_enforcement_template(
        solver.enforcement,
        solver.functions,
        str(ckpt_dir),
        jr.key(0),
    )
    assert template is not None
    rstate = template.realizations["mixed-cond"]
    assert isinstance(rstate.realization_stamp, ConditionRealizationStamp)
    assert rstate.realization_stamp.condition_id == "mixed-cond"
    assert rstate.realization_stamp.provider_id == "test:mixed-source-stamps"
    assert rstate.source_stamps["fixed_src"].generation == 1
    assert rstate.source_stamps["fixed_src"].accepted_step == 0
    assert rstate.source_stamps["per_step_src"].generation == 3
    assert rstate.source_stamps["per_step_src"].accepted_step == 3


@pytest.mark.strict_jax
def test_ansatz_functions_defaults_to_committed_training_enforcement_state() -> None:
    observed: list[tuple[int, int, float]] = []
    solver = _warm_start_solver(observed, seed=17)
    trained = solver.solve(
        num_iter=3,
        optim=phx.optim.sgd(2e-2),
        training=FunctionalTrainingPlan(),
        seed=0,
        jit=False,
        keep_best=False,
        log_every=0,
    )
    assert trained.training_state is not None
    committed_enf = trained.training_state.enforcement_state
    assert isinstance(committed_enf, EnforcementState)
    committed_warm = float(
        committed_enf.realizations["warm-start-cond"].values["warm_start"]
    )

    observed.clear()
    default_ansatz = trained.ansatz_functions()
    assert "u" in default_ansatz
    assert observed == [(3, 3, committed_warm)]

    observed.clear()
    _ = trained["u"]
    assert observed == [(3, 3, committed_warm)]

    observed.clear()
    fresh_ansatz = trained.ansatz_functions(state=EnforcementState(trained.functions))
    assert "u" in fresh_ansatz
    assert observed == [(0, 0, 0.0)]
