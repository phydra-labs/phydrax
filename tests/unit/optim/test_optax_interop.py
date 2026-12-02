#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native phydrax.optim transformations and passive optional Optax interop."""

from __future__ import annotations

import subprocess
import sys
from typing import Any, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.axes as cx
from phydrax._differentiation import ComponentAuthority, DerivativeRoute, ObjectiveKind
from phydrax._strict import StrictModule
from phydrax._trainable import fixed_field, parameter_field
from phydrax._training_kernel import (
    KernelObjective,
    OptaxUpdateRule,
    prepare_training_kernel,
    run_training_attempt,
    TrainingAttemptOutcome,
    TrainingKernelSpec,
)
from phydrax._training_objective import _ObjectiveContribution


class _ScalarRegressor(StrictModule):
    weight: Array = parameter_field()
    target: Array = fixed_field()


class _DecayRate(phx.AbstractComponentSlot):
    component_authority: ClassVar = phx.ComponentAuthority.DISCRETIZATION
    slot_semantic_id: ClassVar[str] = "test.optax-interop-rate"
    rate: Array = phx.parameter_field()

    def __init__(self, rate: float) -> None:
        self.rate = jnp.asarray(rate, dtype=jnp.float64)


class _DecayRollout(eqx.Module):
    step: Array
    closure: _DecayRate | None


def _scalar_objective(
    parameters: Any, model_state: Any, fixed: Any, payload: Any, keys: Any
) -> tuple[_ObjectiveContribution, Any, dict[str, Array]]:
    del payload, keys
    residual = parameters.weight - fixed.target
    return (
        _ObjectiveContribution(jnp.sum(jnp.abs(residual) ** 2), jnp.asarray(1.0)),
        model_state,
        {"residual": residual},
    )


def _functional_quadratic(initial: float = 2.0) -> phx.solver.FunctionalSolver:
    domain = phx.domain.Interval1d(0.0, 1.0)
    field = domain.Parameter(jnp.asarray([initial], dtype=jnp.float64))
    component = domain.component()
    batch = component.points({"x": jnp.asarray([[0.2], [0.5], [0.8]], dtype=jnp.float64)})
    condition = phx.conditions.Residual("u", component, lambda value: value - 0.5)
    term = phx.terms.ResidualPenalty(
        condition,
        phx.integration.fixed(
            phx.integration.from_samples(
                phx.integration.mean_over(component),
                batch,
            )
        ),
    )
    return phx.solver.FunctionalSolver(functions={"u": field}, terms=(term,))


def _semidiscrete_problem() -> Any:
    domain = phx.domain.ScalarInterval(0.0, 1.0, label="x")
    base = phx.integration.over(domain.component())
    log_density = domain.Function("x")(lambda x: jnp.zeros_like(x))
    source = phx.integration.normalized_density(base, log_density)
    realization = phx.integration.materialize(
        source,
        phx.integration.FixedQuadraturePlan(phx.integration.GaussLegendreRule(16)),
    )
    target = phx.integration.discrete(
        jnp.asarray([0.2, 0.8], dtype=jnp.float64),
        cx.AxisArray(jnp.asarray([0.5, 0.5], dtype=jnp.float64), dims=("atom",)),
        axes="atom",
        normalized=True,
        provenance="interop-support",
    )
    return phx.transport.semidiscrete_problem(
        source,
        realization,
        target,
        cost=phx.transport.SquaredEuclideanCost(),
    )


def test_phydrax_optim_never_imports_optax() -> None:
    script = (
        "import sys, jax.numpy as jnp, phydrax.optim as optim\n"
        "assert 'optax' not in sys.modules, 'import phydrax.optim imported optax'\n"
        "x = jnp.asarray([1.0, -2.0], dtype=jnp.float64)\n"
        "g = jnp.asarray([0.5, -0.5], dtype=jnp.float64)\n"
        "for opt in (\n"
        "    optim.identity(),\n"
        "    optim.scale(-0.1),\n"
        "    optim.sgd(0.1, momentum=0.9, nesterov=True),\n"
        "    optim.adam(1e-2),\n"
        "    optim.adamw(1e-2, weight_decay=1e-3),\n"
        "    optim.rprop(1e-2),\n"
        "    optim.chain(optim.clip_by_global_norm(1.0), optim.adam(1e-2)),\n"
        "):\n"
        "    s = opt.init(x)\n"
        "    u, s = opt.update(g, s, x)\n"
        "    _ = optim.apply_updates(x, u)\n"
        "lbfgs_opt = optim.lbfgs(memory_size=4)\n"
        "ls = lbfgs_opt.init(x)\n"
        "u, ls = lbfgs_opt.update(g, ls, x, value=jnp.sum(x**2), grad=g, value_fn=lambda v: jnp.sum(v**2))\n"
        "assert 'optax' not in sys.modules, 'native optimizer usage imported optax'\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_native_transformations_match_closed_form_and_compress() -> None:
    params = jnp.asarray([2.0, -1.0], dtype=jnp.float64)
    grad = jnp.asarray([4.0, 3.0], dtype=jnp.float64)

    clipped_opt = phx.optim.clip_by_global_norm(2.5)
    clipped_state = clipped_opt.init(params)
    clipped, _ = clipped_opt.update(grad, clipped_state, params)
    np.testing.assert_allclose(clipped, jnp.asarray([2.0, 1.5]), atol=1e-12)

    sgd_opt = phx.optim.sgd(0.1, momentum=0.5, nesterov=True)
    sgd_state = sgd_opt.init(params)
    sgd_updates, sgd_state = sgd_opt.update(grad, sgd_state, params)
    assert isinstance(sgd_state[0], phx.optim.TraceState)
    np.testing.assert_allclose(sgd_updates, -0.1 * (grad + 0.5 * grad), atol=1e-12)

    rprop_opt = phx.optim.rprop(0.1, eta_minus=0.5, eta_plus=1.2)
    rprop_state = rprop_opt.init(params)
    u1, rprop_state = rprop_opt.update(
        jnp.asarray([1.0, -1.0], dtype=jnp.float64), rprop_state, params
    )
    assert isinstance(rprop_state, phx.optim.RpropState)
    np.testing.assert_allclose(u1, jnp.asarray([-0.1, 0.1]), atol=1e-12)
    # Same sign on coord 0 grows step by 1.2; opposite sign on coord 1 shrinks by 0.5 and zeroes step.
    u2, rprop_state = rprop_opt.update(
        jnp.asarray([2.0, 1.0], dtype=jnp.float64), rprop_state, params
    )
    np.testing.assert_allclose(u2, jnp.asarray([-0.12, 0.0]), atol=1e-12)
    np.testing.assert_allclose(
        rprop_state.step_sizes, jnp.asarray([0.12, 0.05]), atol=1e-12
    )

    adamw_opt = phx.optim.adamw(0.1, b1=0.0, b2=0.0, eps=1.0e-8, weight_decay=0.5)
    adamw_state = adamw_opt.init(params)
    adamw_updates, _ = adamw_opt.update(jnp.zeros_like(params), adamw_state, params)
    np.testing.assert_allclose(adamw_updates, -0.05 * params, atol=1e-12)

    # Native L-BFGS minimizes a quadratic via FunctionalSolver.
    trained = _functional_quadratic(2.0).solve(
        num_iter=6,
        optim=phx.optim.lbfgs(memory_size=4),
        keep_best=False,
        log_every=0,
    )
    np.testing.assert_allclose(trained.functions["u"].func(), [0.5], atol=1e-6)

    # Native Adam and SGD+momentum states compress without explicit leaf_roles.
    for name, transform in (
        ("native-adam", phx.optim.adam(1e-2)),
        ("native-sgd-momentum", phx.optim.sgd(1e-2, momentum=0.9)),
    ):
        prepared = phx.optim.prepare_compressed_optimizer(
            transform,
            params,
            phx.optim.OptimizerStateCompressionPolicy("float16"),
            transformation_id=name,
        )
        cstate = prepared.init(params)
        updates, cstate = prepared.update(grad, cstate, params)
        assert updates.shape == (2,)
        assert cstate.plan_id == prepared.plan.plan_id


def test_apply_updates_adds_before_rounding_to_parameter_dtype() -> None:
    params = jnp.asarray([65504.0], dtype=jnp.float16)
    updates = jnp.asarray([-65520.0], dtype=jnp.float32)

    result = phx.optim.apply_updates(params, updates)

    assert result.dtype == params.dtype
    np.testing.assert_array_equal(result, [-16.0])


@pytest.mark.parametrize("scale", [1.0e-30, 1.0e30])
def test_clip_keeps_nonzero_complex_direction_at_extreme_scales(scale: float) -> None:
    gradient = {
        "complex": jnp.asarray((3.0 + 4.0j) * scale, dtype=jnp.complex64),
        "real": jnp.asarray(12.0 * scale, dtype=jnp.float32),
    }
    optimizer = phx.optim.clip_by_global_norm(2.0 * scale)
    clipped, _ = jax.jit(optimizer.update)(gradient, optimizer.init(gradient))

    np.testing.assert_allclose(clipped["complex"] / scale, (6.0 + 8.0j) / 13.0, rtol=1e-6)
    np.testing.assert_allclose(clipped["real"] / scale, 24.0 / 13.0, rtol=1e-6)


def test_rprop_tracks_signs_when_products_underflow() -> None:
    gradient = jnp.asarray([1e-30, 1e-30], dtype=jnp.float32)
    optimizer = phx.optim.rprop(0.1)
    _, state = optimizer.update(gradient, optimizer.init(gradient))
    update, _ = optimizer.update(
        gradient * jnp.asarray([1.0, -1.0], dtype=gradient.dtype), state
    )

    np.testing.assert_allclose(update, [-0.12, 0.0], rtol=1e-6)


@pytest.mark.parametrize(
    ("rate", "expected"), [(10.0, [-0.2, 0.0, -0.1]), (0.0, [0.0] * 3)]
)
def test_rprop_bounds_the_first_update_and_respects_a_disabled_rate(
    rate: float, expected: list[float]
) -> None:
    optimizer = phx.optim.rprop(rate, min_step_size=0.05, max_step_size=0.2)
    state = optimizer.init(jnp.asarray(0.0))

    for gradient, wanted in zip([1.0, -1.0, 1.0], expected, strict=True):
        update, state = optimizer.update(jnp.asarray(gradient), state)
        np.testing.assert_allclose(update, wanted, rtol=1e-6)


@pytest.mark.parametrize("complex_parameter", [False, True], ids=["float32", "complex64"])
def test_native_lbfgs_commits_mixed_precision_descent_and_stationary_steps(
    complex_parameter: bool,
) -> None:
    weight, target = (
        (
            jnp.asarray(2.0 - 1.0j, dtype=jnp.complex64),
            jnp.asarray(0.5 + 0.25j, dtype=jnp.complex64),
        )
        if complex_parameter
        else (jnp.asarray(2.0, dtype=jnp.float32), jnp.asarray(0.5, dtype=jnp.float32))
    )
    tree = _ScalarRegressor(weight=weight, target=target)
    rule = OptaxUpdateRule(
        phx.optim.lbfgs(0.5), rule_id="lbfgs", reevaluates_objective=True
    )
    kernel = prepare_training_kernel(
        tree,
        (
            KernelObjective(
                objective_id="fit",
                kind=ObjectiveKind.DATA_FIT,
                route=DerivativeRoute.DIRECT,
                fn=_scalar_objective,
            ),
        ),
        TrainingKernelSpec(rule, context="native-lbfgs-precision", rejection_budget=0),
        root_authority=ComponentAuthority.MODEL,
    )
    state = kernel.init(tree, jr.key(0))

    for _ in range(2):
        state, evidence = run_training_attempt(kernel, state, None)
        assert evidence.outcome == TrainingAttemptOutcome.ACCEPTED
        np.testing.assert_allclose(state.parameters.weight, target, atol=1e-7)


def test_optax_zoom_in_native_chain_handles_complex_objective_slope() -> None:
    optax = pytest.importorskip("optax")
    target = jnp.asarray(2.0j, dtype=jnp.complex128)
    tree = _ScalarRegressor(weight=jnp.asarray(-1.0j), target=target)
    optimizer = phx.optim.chain(
        phx.optim.sgd(0.5), optax.scale_by_zoom_linesearch(max_linesearch_steps=5)
    )
    rule = OptaxUpdateRule(optimizer, rule_id="optax-zoom", reevaluates_objective=True)
    kernel = prepare_training_kernel(
        tree,
        (
            KernelObjective(
                objective_id="fit",
                kind=ObjectiveKind.DATA_FIT,
                route=DerivativeRoute.DIRECT,
                fn=_scalar_objective,
            ),
        ),
        TrainingKernelSpec(rule, context="complex-optax-zoom", rejection_budget=0),
        root_authority=ComponentAuthority.MODEL,
    )

    state, evidence = run_training_attempt(kernel, kernel.init(tree, jr.key(0)), None)

    assert evidence.outcome == TrainingAttemptOutcome.ACCEPTED
    np.testing.assert_allclose(state.parameters.weight, target, atol=1e-12)


def test_optax_transformations_interop_with_training_kernel_and_functional_solver() -> (
    None
):
    optax = pytest.importorskip("optax")

    tree = _ScalarRegressor(
        weight=jnp.asarray([2.0, -1.0], dtype=jnp.float64),
        target=jnp.asarray([0.5, 0.25], dtype=jnp.float64),
    )
    for label, optimizer, reevaluates in (
        ("optax-adam", optax.adam(0.1), False),
        ("optax-sgd", optax.sgd(0.1), False),
        ("optax-lbfgs", optax.lbfgs(memory_size=4), True),
        (
            "optax-backtracking",
            optax.chain(
                optax.sgd(0.5),
                optax.scale_by_backtracking_linesearch(max_backtracking_steps=5),
            ),
            True,
        ),
        (
            "optax-schedule-free",
            optax.contrib.schedule_free(optax.adam(0.1), learning_rate=0.1),
            False,
        ),
    ):
        rule = OptaxUpdateRule(
            optimizer,
            rule_id=label,
            reevaluates_objective=reevaluates,
            evaluation_parameters=(
                optax.contrib.schedule_free_eval_params
                if label == "optax-schedule-free"
                else None
            ),
        )
        kernel = prepare_training_kernel(
            tree,
            (
                KernelObjective(
                    objective_id="fit",
                    kind=ObjectiveKind.DATA_FIT,
                    route=DerivativeRoute.DIRECT,
                    fn=_scalar_objective,
                ),
            ),
            TrainingKernelSpec(rule, context=f"interop-{label}", rejection_budget=0),
            root_authority=ComponentAuthority.MODEL,
        )
        state = kernel.init(tree, jr.key(0))
        next_state, evidence = run_training_attempt(kernel, state, None)
        assert int(evidence.outcome) == TrainingAttemptOutcome.ACCEPTED
        assert jnp.all(jnp.isfinite(next_state.parameters.weight))

    for solver_opt, eval_fn in (
        (optax.adam(0.1), None),
        (optax.sgd(0.1), None),
        (optax.lbfgs(memory_size=4), None),
        (
            optax.chain(
                optax.sgd(0.5),
                optax.scale_by_backtracking_linesearch(max_backtracking_steps=5),
            ),
            None,
        ),
        (
            optax.contrib.schedule_free(optax.adam(0.1), learning_rate=0.1),
            optax.contrib.schedule_free_eval_params,
        ),
    ):
        solver = _functional_quadratic(2.0)
        initial_loss = float(solver.loss(key=jr.key(0)))
        trained = solver.solve(
            num_iter=5,
            optim=solver_opt,
            evaluation_parameters=eval_fn,
            keep_best=False,
            log_every=0,
        )
        assert float(trained.loss(key=jr.key(0))) < initial_loss


def test_optax_interop_with_train_components_swag_quantizer_and_compression() -> None:
    optax = pytest.importorskip("optax")

    # 1. train_components with Optax adam and Optax backtracking line search.
    def rollout(owner: Any, case: Any) -> phx.solver.SolverCaseResult:
        initial, observed = case
        state = jax.lax.fori_loop(
            0, 6, lambda _, u: u - owner.step * owner.closure.rate * u, initial
        )
        return phx.solver.SolverCaseResult(
            residual=state - observed, accepted=jnp.all(jnp.isfinite(state))
        )

    initial = jnp.asarray([[1.0, 2.0]], dtype=jnp.float64)
    observed = initial * (1.0 - 0.1 * 0.7) ** 6
    objective = phx.solver.RolloutObjective(
        _DecayRollout(jnp.asarray(0.1, dtype=jnp.float64), None),
        lambda solve, closure: _DecayRollout(solve.step, closure),
        rollout,
        objective_id="interop-rollout",
        cases=(initial, observed),
    )
    for comp_opt in (
        optax.adam(5e-2),
        optax.chain(
            optax.sgd(0.2),
            optax.scale_by_backtracking_linesearch(max_backtracking_steps=4),
        ),
    ):
        result = phx.solver.train_components(
            _DecayRate(0.2),
            (objective,),
            optimizer=comp_opt,
            steps=4,
            key=jr.key(1),
        )
        assert result.accepted_updates == 4
        assert float(result.values[-1]) < float(result.values[0])

    # 2. fit_swag with Optax sgd.
    swag = phx.uq.fit_swag(
        _functional_quadratic(2.0),
        optim=optax.sgd(0.05),
        num_iter=6,
        collection=phx.uq.SWAGCollectionPlan(
            start_step=2,
            collect_every=1,
            snapshot_capacity=4,
            num_draws=4,
        ),
    )
    assert int(swag.state.count) >= 2
    assert jnp.all(jnp.isfinite(swag.state.mean))

    # 3. SemidiscreteQuantizer with Optax adam.
    problem = _semidiscrete_problem()
    quantizer = phx.transport.SemidiscreteQuantizer(
        phx.transport.SemidiscreteSinkhorn(
            0.08,
            tolerance=1e-7,
            max_iterations=120,
            check_every=1,
        ),
        optax.adam(2e-2),
        num_steps=2,
        support_transform=jax.nn.sigmoid,
    )
    qresult = quantizer(
        problem, initial_parameters=jnp.asarray([-1.0, 1.0], dtype=jnp.float64)
    )
    assert bool(qresult.converged)
    assert qresult.diagnostics.objective_history.shape == (2,)

    # 4. prepare_compressed_optimizer with Optax adam.
    params = jnp.asarray([1.0, -1.0], dtype=jnp.float32)
    prepared = phx.optim.prepare_compressed_optimizer(
        optax.adam(1e-2),
        params,
        phx.optim.OptimizerStateCompressionPolicy("float16"),
        transformation_id="optax.adam:interop",
    )
    cstate = prepared.init(params)
    updates, cstate = prepared.update(
        jnp.asarray([0.5, -0.25], dtype=jnp.float32), cstate, params
    )
    assert updates.shape == (2,)
    assert cstate.plan_id == prepared.plan.plan_id
