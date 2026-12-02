#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax._differentiation import ComponentAuthority, DerivativeRoute, ObjectiveKind
from phydrax._fingerprint import canonical_fingerprint
from phydrax._strict import StrictModule
from phydrax._trainable import fixed_field, model_state_field, parameter_field
from phydrax._training_kernel import (
    KernelObjective,
    prepare_training_kernel,
    TrainingAttemptOutcome,
    TrainingKernelSpec,
)
from phydrax._training_objective import _ObjectiveContribution
from phydrax.linalg import (
    GeneralizedLSMR,
    LinearizationPolicy,
    LinearSolvePolicy,
    PreparedLinearization,
    PyTreeSpace,
    TolerancePolicy,
)
from phydrax.optim import (
    BoundedGaussNewton,
    BoundedLevenbergMarquardt,
    Bounds,
    FiniteDifferenceGaussNewton,
    GaussNewton,
    least_squares,
    LevenbergMarquardt,
    NonlinearLeastSquaresProblem,
    OptimizationStatus,
    OptimizationTermination,
    POUNDERS,
)
from phydrax.optim._kernel_rules import LeastSquaresUpdateRule
from phydrax.typing import PyTree


def _nonlinear_residual_formula(parameters: Array, target: Array, scale: Array) -> Array:
    x0 = parameters[0]
    x1 = parameters[1]
    return scale * jnp.stack(
        [
            x0**2 - target[0],
            x1 - x0**2 - target[1],
            jnp.sin(x0) + 0.5 * x1 - target[2],
        ]
    )


def _analytic_linearization(
    parameters: Array, target: Array, scale: Array
) -> PreparedLinearization:
    primal = _nonlinear_residual_formula(parameters, target, scale)
    x0 = parameters[0]
    cos_x0 = jnp.cos(x0)

    def pushforward(tangent: Array) -> Array:
        v0 = tangent[0]
        v1 = tangent[1]
        return scale * jnp.stack(
            [
                2.0 * x0 * v0,
                v1 - 2.0 * x0 * v0,
                cos_x0 * v0 + 0.5 * v1,
            ]
        )

    def pullback(cotangent: Array) -> Array:
        u0 = cotangent[0]
        u1 = cotangent[1]
        u2 = cotangent[2]
        return scale * jnp.stack(
            [
                2.0 * x0 * u0 - 2.0 * x0 * u1 + cos_x0 * u2,
                u1 + 0.5 * u2,
            ]
        )

    return PreparedLinearization(
        source=PyTreeSpace(parameters),
        target=PyTreeSpace(primal),
        point=parameters,
        primal=primal,
        pushforward=pushforward,
        pullback=pullback,
        policy=LinearizationPolicy(),
        linearization_id="analytic-nonlinear-test",
    )


def _termination(*, maximum_steps: int = 40) -> OptimizationTermination:
    return OptimizationTermination(
        absolute_optimality=1e-10,
        relative_optimality=0.0,
        absolute_step=1e-14,
        relative_step=0.0,
        maximum_steps=maximum_steps,
    )


def _tight_linear_policy() -> LinearSolvePolicy:
    return LinearSolvePolicy(
        GeneralizedLSMR(),
        tolerance=TolerancePolicy(relative=1e-12, absolute=1e-14),
    )


def _make_method(name: str) -> GaussNewton | LevenbergMarquardt:
    if name == "gauss-newton":
        return GaussNewton(linear_policy=_tight_linear_policy())
    if name == "levenberg-marquardt":
        return LevenbergMarquardt(
            linear_policy=_tight_linear_policy(),
            initial_damping=1e-2,
        )
    raise ValueError(f"Unknown method selector {name!r}.")


@final
class _DynamicLinearizationProvider(StrictModule):
    scale: Array

    def residual(self, parameters: Array, target: Array) -> Array:
        return _nonlinear_residual_formula(parameters, target, self.scale)

    def __call__(self, parameters: Array, target: Array) -> PreparedLinearization:
        return _analytic_linearization(parameters, target, self.scale)


@final
class _NonlinearRegressor(StrictModule):
    weight: Array = parameter_field()
    calls: Array = model_state_field()
    target: Array = fixed_field()


def _reference_target() -> tuple[np.ndarray, Array]:
    solution = np.array([1.1, 0.85], dtype=np.float64)
    target = jnp.array(
        [
            solution[0] ** 2,
            solution[1] - solution[0] ** 2,
            np.sin(solution[0]) + 0.5 * solution[1],
        ],
        dtype=jnp.float64,
    )
    return solution, target


@pytest.mark.strict_jax
@pytest.mark.parametrize("method_name", ["gauss-newton", "levenberg-marquardt"])
def test_least_squares_hook_matches_ad_and_skips_primal_replays(
    method_name: str,
) -> None:
    expected_solution, target = _reference_target()
    scale = jnp.asarray(1.5, dtype=jnp.float64)
    initial = jnp.array([0.4, -0.8], dtype=jnp.float64)
    method = _make_method(method_name)
    termination = _termination()

    ad_residual_points: list[np.ndarray] = []

    def record_ad_residual(value: Array) -> None:
        ad_residual_points.append(np.asarray(value, dtype=np.float64).copy())

    def ad_residual(parameters: Array, args: Array) -> Array:
        jax.debug.callback(record_ad_residual, jax.lax.stop_gradient(parameters))
        return _nonlinear_residual_formula(parameters, args, scale)

    ad_result = least_squares(
        NonlinearLeastSquaresProblem(ad_residual),
        initial,
        method=method,
        termination=termination,
        args=target,
    )
    jax.effects_barrier()

    hook_residual_points: list[np.ndarray] = []
    hook_linearization_points: list[np.ndarray] = []

    def record_hook_residual(value: Array) -> None:
        hook_residual_points.append(np.asarray(value, dtype=np.float64).copy())

    def record_hook_linearization(value: Array) -> None:
        hook_linearization_points.append(np.asarray(value, dtype=np.float64).copy())

    def hook_residual(parameters: Array, args: Array) -> Array:
        jax.debug.callback(record_hook_residual, jax.lax.stop_gradient(parameters))
        return _nonlinear_residual_formula(parameters, args, scale)

    def hook_linearization(parameters: Array, args: Array) -> PreparedLinearization:
        jax.debug.callback(record_hook_linearization, jax.lax.stop_gradient(parameters))
        return _analytic_linearization(parameters, args, scale)

    hook_result = least_squares(
        NonlinearLeastSquaresProblem(
            hook_residual,
            residual_linearization=hook_linearization,
        ),
        initial,
        method=method,
        termination=termination,
        args=target,
    )
    jax.effects_barrier()

    assert int(ad_result.status) == int(OptimizationStatus.SUCCESS)
    assert int(hook_result.status) == int(OptimizationStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(hook_result.parameters),
        expected_solution,
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(hook_result.parameters),
        np.asarray(ad_result.parameters),
        rtol=0.0,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(hook_result.residual),
        np.asarray(ad_result.residual),
        rtol=0.0,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(hook_result.objective),
        np.asarray(ad_result.objective),
        rtol=0.0,
        atol=1e-13,
    )
    assert int(hook_result.diagnostics.iterations) == int(
        ad_result.diagnostics.iterations
    )
    assert int(hook_result.diagnostics.accepted_steps) == int(
        ad_result.diagnostics.accepted_steps
    )
    # Hook runs once in prepare_state, once per iteration, and once at finalization.
    expected_hook_calls = int(hook_result.diagnostics.iterations) + 2
    assert len(hook_linearization_points) == expected_hook_calls
    assert len(hook_residual_points) == len(ad_residual_points) - expected_hook_calls
    assert len(hook_residual_points) < len(ad_residual_points)
    # Initial point was never evaluated through hook_residual (only trial points were).
    initial_np = np.asarray(initial, dtype=np.float64)
    assert all(not np.allclose(pt, initial_np, atol=1e-15) for pt in hook_residual_points)


@pytest.mark.strict_jax
@pytest.mark.parametrize("method_name", ["gauss-newton", "levenberg-marquardt"])
def test_prepare_state_and_step_iterate_equivalence_and_counts(
    method_name: str,
) -> None:
    target = jnp.array([1.2, -0.35, 0.9], dtype=jnp.float64)
    scale = jnp.asarray(1.5, dtype=jnp.float64)
    initial = jnp.array([0.4, -0.8], dtype=jnp.float64)
    method = _make_method(method_name)
    termination = _termination()

    ad_calls = 0

    def ad_residual(parameters: Array) -> Array:
        nonlocal ad_calls
        ad_calls += 1
        return _nonlinear_residual_formula(parameters, target, scale)

    hook_residual_calls = 0
    hook_calls = 0

    def hook_residual(parameters: Array) -> Array:
        nonlocal hook_residual_calls
        hook_residual_calls += 1
        return _nonlinear_residual_formula(parameters, target, scale)

    def hook(parameters: Array) -> PreparedLinearization:
        nonlocal hook_calls
        hook_calls += 1
        return _analytic_linearization(parameters, target, scale)

    ad_state = method.prepare_state(ad_residual, initial)
    hook_state = method.prepare_state(
        hook_residual,
        initial,
        residual_linearization=hook,
    )
    assert ad_calls == 1
    assert hook_calls == 1
    assert hook_residual_calls == 0

    ad_x = initial
    hook_x = initial
    for step_index in range(4):
        ad_before = ad_calls
        hook_res_before = hook_residual_calls
        hook_lin_before = hook_calls

        ad_x, ad_state, ad_obj = method.step(
            ad_residual,
            ad_x,
            ad_state,
            termination=termination,
        )
        hook_x, hook_state, hook_obj = method.step(
            hook_residual,
            hook_x,
            hook_state,
            termination=termination,
            residual_linearization=hook,
        )

        np.testing.assert_allclose(
            np.asarray(hook_x),
            np.asarray(ad_x),
            rtol=0.0,
            atol=1e-13,
            err_msg=f"Iterate mismatch at step {step_index} for {method_name}.",
        )
        np.testing.assert_allclose(
            np.asarray(hook_obj),
            np.asarray(ad_obj),
            rtol=0.0,
            atol=1e-13,
        )
        assert hook_calls - hook_lin_before == 1
        assert (ad_calls - ad_before) - (hook_residual_calls - hook_res_before) == 1


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "method",
    [BoundedGaussNewton(), BoundedLevenbergMarquardt()],
    ids=["bounded-gauss-newton", "bounded-levenberg-marquardt"],
)
def test_bounded_least_squares_honors_residual_linearization(
    method: BoundedGaussNewton | BoundedLevenbergMarquardt,
) -> None:
    target = jnp.array([1.2, -0.35, 0.9], dtype=jnp.float64)
    scale = jnp.asarray(1.5, dtype=jnp.float64)
    initial = jnp.array([0.4, -0.2], dtype=jnp.float64)
    bounds = Bounds(
        jnp.array([0.1, -0.5], dtype=jnp.float64),
        jnp.array([1.0, 1.0], dtype=jnp.float64),
    )
    termination = _termination()

    ad_calls: list[int] = []

    def record_ad(_value: Array) -> None:
        ad_calls.append(1)

    def ad_residual(parameters: Array, args: Array) -> Array:
        jax.debug.callback(record_ad, jax.lax.stop_gradient(parameters))
        return _nonlinear_residual_formula(parameters, args, scale)

    hook_residual_calls: list[int] = []
    hook_calls: list[int] = []

    def record_hook_residual(_value: Array) -> None:
        hook_residual_calls.append(1)

    def record_hook(_value: Array) -> None:
        hook_calls.append(1)

    def hook_residual(parameters: Array, args: Array) -> Array:
        jax.debug.callback(record_hook_residual, jax.lax.stop_gradient(parameters))
        return _nonlinear_residual_formula(parameters, args, scale)

    def hook_linearization(parameters: Array, args: Array) -> PreparedLinearization:
        jax.debug.callback(record_hook, jax.lax.stop_gradient(parameters))
        return _analytic_linearization(parameters, args, scale)

    ad_result = least_squares(
        NonlinearLeastSquaresProblem(ad_residual, bounds=bounds),
        initial,
        method=method,
        termination=termination,
        args=target,
    )
    jax.effects_barrier()
    hook_result = least_squares(
        NonlinearLeastSquaresProblem(
            hook_residual,
            bounds=bounds,
            residual_linearization=hook_linearization,
        ),
        initial,
        method=method,
        termination=termination,
        args=target,
    )
    jax.effects_barrier()

    assert int(ad_result.status) == int(OptimizationStatus.SUCCESS)
    assert int(hook_result.status) == int(OptimizationStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(hook_result.parameters),
        np.asarray(ad_result.parameters),
        rtol=0.0,
        atol=1e-13,
    )
    assert len(hook_calls) == int(hook_result.diagnostics.iterations) + 1
    assert len(hook_residual_calls) == len(ad_calls) - len(hook_calls)
    assert len(hook_residual_calls) < len(ad_calls)


@pytest.mark.strict_jax
@pytest.mark.parametrize("method_name", ["gauss-newton", "levenberg-marquardt"])
def test_jit_dynamic_provider_and_strict_jax(method_name: str) -> None:
    method = _make_method(method_name)
    termination = _termination(maximum_steps=50)

    def solve_with_hook(scale: Array, target: Array, initial: Array) -> Array:
        provider = _DynamicLinearizationProvider(scale)
        problem = NonlinearLeastSquaresProblem(
            provider.residual,
            residual_linearization=provider,
        )
        return least_squares(
            problem,
            initial,
            method=method,
            termination=termination,
            args=target,
        ).parameters

    def solve_with_ad(scale: Array, target: Array, initial: Array) -> Array:
        problem = NonlinearLeastSquaresProblem(
            lambda parameters, args: _nonlinear_residual_formula(parameters, args, scale)
        )
        return least_squares(
            problem,
            initial,
            method=method,
            termination=termination,
            args=target,
        ).parameters

    jitted_hook = jax.jit(solve_with_hook)
    jitted_ad = jax.jit(solve_with_ad)

    expected_solution, target = _reference_target()
    initial = jnp.array([0.4, -0.8], dtype=jnp.float64)
    for raw_scale in (1.5, 2.25):
        scale = jnp.asarray(raw_scale, dtype=jnp.float64)
        actual = jitted_hook(scale, target, initial)
        expected = jitted_ad(scale, target, initial)
        np.testing.assert_allclose(
            np.asarray(actual),
            expected_solution,
            rtol=0.0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            np.asarray(actual),
            np.asarray(expected),
            rtol=0.0,
            atol=1e-13,
        )

    # Also verify eqx.filter_jit accepting NonlinearLeastSquaresProblem as a dynamic PyTree
    # and forward-mode sensitivity through both the dynamic provider leaf and args.
    filter_jitted = eqx.filter_jit(
        lambda problem, x0, args: (
            least_squares(
                problem,
                x0,
                method=method,
                termination=termination,
                args=args,
            ).parameters
        )
    )
    provider = _DynamicLinearizationProvider(jnp.asarray(1.5, dtype=jnp.float64))
    problem = NonlinearLeastSquaresProblem(
        provider.residual,
        residual_linearization=provider,
    )
    np.testing.assert_allclose(
        np.asarray(filter_jitted(problem, initial, target)),
        np.asarray(jitted_ad(jnp.asarray(1.5, dtype=jnp.float64), target, initial)),
        rtol=0.0,
        atol=1e-13,
    )

    scale0 = jnp.asarray(1.5, dtype=jnp.float64)
    scale_tangent = jnp.asarray(1.0, dtype=jnp.float64)
    target_tangent = jnp.array([0.5, -0.25, 0.1], dtype=jnp.float64)
    _, d_hook = jax.jvp(
        lambda s, y: solve_with_hook(s, y, initial),
        (scale0, target),
        (scale_tangent, target_tangent),
    )
    _, d_ad = jax.jvp(
        lambda s, y: solve_with_ad(s, y, initial),
        (scale0, target),
        (scale_tangent, target_tangent),
    )
    assert float(jnp.linalg.norm(d_hook)) > 1e-2
    np.testing.assert_allclose(
        np.asarray(d_hook),
        np.asarray(d_ad),
        rtol=1e-11,
        atol=1e-11,
    )


def _build_kernel_objective() -> KernelObjective:
    def objective_fn(
        parameters: _NonlinearRegressor,
        model_state: _NonlinearRegressor,
        fixed: _NonlinearRegressor,
        payload: dict[str, Array],
        keys: Any,
    ) -> tuple[_ObjectiveContribution, _NonlinearRegressor, dict[str, Array]]:
        del keys
        residual = _nonlinear_residual_formula(
            parameters.weight,
            fixed.target,
            payload["scale"],
        )
        contribution = _ObjectiveContribution(
            0.5 * jnp.sum(residual**2),
            payload["support"],
        )
        next_model_state = eqx.tree_at(
            lambda value: value.calls,
            model_state,
            model_state.calls + jnp.asarray(1.0, dtype=model_state.calls.dtype),
        )
        return contribution, next_model_state, {"residual": residual}

    return KernelObjective(
        objective_id="nonlinear-ls-fit",
        kind=ObjectiveKind.DATA_FIT,
        route=DerivativeRoute.DIRECT,
        fn=objective_fn,
    )


def _regressor_tree() -> _NonlinearRegressor:
    return _NonlinearRegressor(
        weight=jnp.array([0.4, -0.8], dtype=jnp.float64),
        calls=jnp.asarray(0.0, dtype=jnp.float64),
        target=jnp.array([1.2, -0.35, 0.9], dtype=jnp.float64),
    )


def _regressor_payload() -> dict[str, Array]:
    return {
        "scale": jnp.asarray(1.5, dtype=jnp.float64),
        "support": jnp.asarray(1.0, dtype=jnp.float64),
    }


def _regressor_linearization(
    parameters: _NonlinearRegressor,
    target: Array,
    scale: Array,
) -> PreparedLinearization:
    base = _analytic_linearization(parameters.weight, target, scale)

    def pushforward(tangent: _NonlinearRegressor) -> Array:
        return base.pushforward(tangent.weight)

    def pullback(cotangent: Array) -> _NonlinearRegressor:
        return eqx.tree_at(
            lambda value: value.weight,
            parameters,
            base.pullback(cotangent),
        )

    return PreparedLinearization(
        source=PyTreeSpace(parameters),
        target=base.target,
        point=parameters,
        primal=base.primal,
        pushforward=pushforward,
        pullback=pullback,
        policy=LinearizationPolicy(),
        linearization_id="regressor-analytic-linearization",
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("method_name", ["gauss-newton", "levenberg-marquardt"])
def test_least_squares_update_rule_fingerprint_and_kernel_forwarding(
    method_name: str,
) -> None:
    method = _make_method(method_name)
    termination = _termination()
    tree = _regressor_tree()
    payload = _regressor_payload()

    ad_residual_calls = 0

    def ad_residual_builder(
        _model_state: Any,
        fixed: _NonlinearRegressor,
        attempt_payload: dict[str, Array],
    ) -> Callable[[PyTree[Any]], PyTree[Any]]:
        def residual(parameters: _NonlinearRegressor) -> Array:
            nonlocal ad_residual_calls
            ad_residual_calls += 1
            return _nonlinear_residual_formula(
                parameters.weight,
                fixed.target,
                attempt_payload["scale"],
            )

        return residual

    hook_residual_calls = 0
    hook_linearization_calls = 0

    def hook_residual_builder(
        _model_state: Any,
        fixed: _NonlinearRegressor,
        attempt_payload: dict[str, Array],
    ) -> Callable[[PyTree[Any]], PyTree[Any]]:
        def residual(parameters: _NonlinearRegressor) -> Array:
            nonlocal hook_residual_calls
            hook_residual_calls += 1
            return _nonlinear_residual_formula(
                parameters.weight,
                fixed.target,
                attempt_payload["scale"],
            )

        return residual

    def hook_linearization_builder(
        _model_state: Any,
        fixed: _NonlinearRegressor,
        attempt_payload: dict[str, Array],
    ) -> Callable[[PyTree[Any]], PreparedLinearization]:
        def linearize(parameters: _NonlinearRegressor) -> PreparedLinearization:
            nonlocal hook_linearization_calls
            hook_linearization_calls += 1
            return _regressor_linearization(
                parameters,
                fixed.target,
                attempt_payload["scale"],
            )

        return linearize

    parameters_lane, model_state_lane, fixed_lane = phx._trainable.partition_parameters(
        tree
    )
    ad_prepared = method.prepare_state(
        ad_residual_builder(model_state_lane, fixed_lane, payload),
        parameters_lane,
    )
    hook_prepared = method.prepare_state(
        hook_residual_builder(model_state_lane, fixed_lane, payload),
        parameters_lane,
        residual_linearization=hook_linearization_builder(
            model_state_lane, fixed_lane, payload
        ),
    )
    assert ad_residual_calls == 1
    assert hook_linearization_calls == 1
    assert hook_residual_calls == 0

    ad_rule = LeastSquaresUpdateRule(
        method,
        ad_residual_builder,
        termination=termination,
        rule_id="wave4c-frontend",
        prepared_state=ad_prepared,
    )
    hook_rule = LeastSquaresUpdateRule(
        method,
        hook_residual_builder,
        termination=termination,
        rule_id="wave4c-frontend",
        prepared_state=hook_prepared,
        residual_linearization=hook_linearization_builder,
    )
    # Exact existing rule_id fingerprint is preserved when residual_linearization is None.
    assert ad_rule.rule_id == canonical_fingerprint(
        {
            "kind": "least-squares-rule",
            "method": method.method_id,
            "frontend": "wave4c-frontend",
        }
    )
    assert hook_rule.rule_id != ad_rule.rule_id
    assert (
        hook_rule.rule_id
        == LeastSquaresUpdateRule(
            method,
            hook_residual_builder,
            termination=termination,
            rule_id="wave4c-frontend",
            prepared_state=hook_prepared,
            residual_linearization=hook_linearization_builder,
        ).rule_id
    )

    objective = (_build_kernel_objective(),)
    ad_kernel = prepare_training_kernel(
        tree,
        objective,
        TrainingKernelSpec(ad_rule, context="ad-ls-rule", rejection_budget=3),
        root_authority=ComponentAuthority.MODEL,
    )
    hook_kernel = prepare_training_kernel(
        tree,
        objective,
        TrainingKernelSpec(hook_rule, context="hook-ls-rule", rejection_budget=3),
        root_authority=ComponentAuthority.MODEL,
    )
    ad_state = ad_kernel.init(tree, jr.key(0))
    hook_state = hook_kernel.init(tree, jr.key(0))

    for attempt_index in range(4):
        ad_before = ad_residual_calls
        hook_res_before = hook_residual_calls
        hook_lin_before = hook_linearization_calls

        ad_state, ad_evidence = ad_kernel.attempt(ad_state, payload)
        hook_state, hook_evidence = hook_kernel.attempt(hook_state, payload)

        assert int(ad_evidence.outcome) == int(TrainingAttemptOutcome.ACCEPTED)
        assert int(hook_evidence.outcome) == int(TrainingAttemptOutcome.ACCEPTED)
        np.testing.assert_allclose(
            np.asarray(hook_state.parameters.weight),
            np.asarray(ad_state.parameters.weight),
            rtol=0.0,
            atol=1e-13,
            err_msg=f"Kernel iterate mismatch at attempt {attempt_index}.",
        )
        assert hook_linearization_calls - hook_lin_before == 1
        assert (ad_residual_calls - ad_before) - (
            hook_residual_calls - hook_res_before
        ) == 1


@pytest.mark.strict_jax
@pytest.mark.parametrize("method_name", ["gauss-newton", "levenberg-marquardt"])
def test_least_squares_update_rule_jitted_and_none_fallback(method_name: str) -> None:
    method = _make_method(method_name)
    termination = _termination()
    tree = _regressor_tree()
    payload = _regressor_payload()

    def residual_builder(
        _model_state: Any,
        fixed: _NonlinearRegressor,
        attempt_payload: dict[str, Array],
    ) -> Callable[[PyTree[Any]], PyTree[Any]]:
        return lambda parameters: _nonlinear_residual_formula(
            parameters.weight,
            fixed.target,
            attempt_payload["scale"],
        )

    def linearization_builder(
        _model_state: Any,
        fixed: _NonlinearRegressor,
        attempt_payload: dict[str, Array],
    ) -> Callable[[PyTree[Any]], PreparedLinearization]:
        return lambda parameters: _regressor_linearization(
            parameters,
            fixed.target,
            attempt_payload["scale"],
        )

    def none_linearization_builder(
        _model_state: Any,
        _fixed: _NonlinearRegressor,
        _attempt_payload: dict[str, Array],
    ) -> Callable[[PyTree[Any]], PreparedLinearization] | None:
        return None

    parameters_lane, model_state_lane, fixed_lane = phx._trainable.partition_parameters(
        tree
    )
    prepared_hook = method.prepare_state(
        residual_builder(model_state_lane, fixed_lane, payload),
        parameters_lane,
        residual_linearization=linearization_builder(
            model_state_lane, fixed_lane, payload
        ),
    )
    prepared_none = method.prepare_state(
        residual_builder(model_state_lane, fixed_lane, payload),
        parameters_lane,
    )

    objective = (_build_kernel_objective(),)
    hook_kernel = prepare_training_kernel(
        tree,
        objective,
        TrainingKernelSpec(
            LeastSquaresUpdateRule(
                method,
                residual_builder,
                termination=termination,
                rule_id="strict-jitted",
                prepared_state=prepared_hook,
                residual_linearization=linearization_builder,
            ),
            context="jitted-hook",
            rejection_budget=3,
        ),
        root_authority=ComponentAuthority.MODEL,
    )
    none_kernel = prepare_training_kernel(
        tree,
        objective,
        TrainingKernelSpec(
            LeastSquaresUpdateRule(
                method,
                residual_builder,
                termination=termination,
                rule_id="strict-jitted",
                prepared_state=prepared_none,
                residual_linearization=none_linearization_builder,
            ),
            context="jitted-none-fallback",
            rejection_budget=3,
        ),
        root_authority=ComponentAuthority.MODEL,
    )

    hook_attempt = eqx.filter_jit(hook_kernel.attempt)
    none_attempt = eqx.filter_jit(none_kernel.attempt)
    hook_state = hook_kernel.init(tree, jr.key(1))
    none_state = none_kernel.init(tree, jr.key(1))

    for _ in range(3):
        hook_state, hook_ev = hook_attempt(hook_state, payload)
        none_state, none_ev = none_attempt(none_state, payload)
        assert int(hook_ev.outcome) == int(TrainingAttemptOutcome.ACCEPTED)
        assert int(none_ev.outcome) == int(TrainingAttemptOutcome.ACCEPTED)
        np.testing.assert_allclose(
            np.asarray(hook_state.parameters.weight),
            np.asarray(none_state.parameters.weight),
            rtol=0.0,
            atol=1e-13,
        )


@pytest.mark.strict_jax
def test_invalid_residual_linearization_constructors_and_methods_fail_closed() -> None:
    with pytest.raises(TypeError):
        NonlinearLeastSquaresProblem(
            lambda x, _args: x,
            residual_linearization=42,  # ty: ignore[invalid-argument-type]
        )

    for method in (GaussNewton(), LevenbergMarquardt()):
        point = jnp.ones(2, dtype=jnp.float64)
        state = method.prepare_state(lambda x: x, point)
        with pytest.raises(TypeError):
            method.prepare_state(
                lambda x: x,
                point,
                residual_linearization="not-callable",  # ty: ignore[invalid-argument-type]
            )
        with pytest.raises(TypeError):
            method.step(
                lambda x: x,
                point,
                state,
                termination=None,
                residual_linearization="not-callable",  # ty: ignore[invalid-argument-type]
            )

    with pytest.raises(TypeError):
        LeastSquaresUpdateRule(
            GaussNewton(),
            lambda _m, _f, _p: lambda x: x,
            termination=None,
            rule_id="invalid-rule",
            residual_linearization=123,  # ty: ignore[invalid-argument-type]
        )

    for unsupported in (POUNDERS(), FiniteDifferenceGaussNewton()):
        problem = NonlinearLeastSquaresProblem(
            lambda x, _args: x,
            residual_linearization=lambda x, _args: phx.linalg.prepare_linearization(
                lambda v: v, x
            ),
        )
        with pytest.raises(ValueError, match="does not support residual_linearization"):
            least_squares(
                problem,
                jnp.ones(2, dtype=jnp.float64),
                method=unsupported,
                termination=_termination(maximum_steps=2),
            )
        with pytest.raises(ValueError, match="does not support residual_linearization"):
            LeastSquaresUpdateRule(
                unsupported,
                lambda _m, _f, _p: lambda x: x,
                termination=None,
                rule_id="unsupported-method",
                residual_linearization=lambda _m, _f, _p: (
                    lambda x: phx.linalg.prepare_linearization(lambda v: v, x)
                ),
            )


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("failure", "error_type"),
    [
        ("kind", TypeError),
        ("source-id", ValueError),
        ("source-shape", ValueError),
        ("complex", TypeError),
    ],
    ids=["artifact-kind", "source-space-id", "source-shape", "complex-primal"],
)
@pytest.mark.parametrize("method_name", ["gauss-newton", "levenberg-marquardt"])
def test_invalid_prepared_linearization_artifacts_fail_closed(
    failure: str,
    error_type: type[Exception],
    method_name: str,
) -> None:
    def provider(point: Array, _args: None) -> PreparedLinearization:
        if failure == "kind":
            return point  # ty: ignore[invalid-explicit-return]
        if failure == "source-id":
            source = PyTreeSpace(point, space_id="unrelated-space")
            return phx.linalg.prepare_linearization(
                lambda value: value, point, source=source
            )
        if failure == "source-shape":
            wrong_point = jnp.ones((point.size + 1,), dtype=point.dtype)
            return phx.linalg.prepare_linearization(lambda value: value, wrong_point)
        return phx.linalg.prepare_linearization(
            lambda value: value.astype(jnp.complex128), point
        )

    problem = NonlinearLeastSquaresProblem(
        lambda point, _args: point,
        residual_linearization=provider,
    )
    with pytest.raises(error_type):
        least_squares(
            problem,
            jnp.ones(2, dtype=jnp.float64),
            method=_make_method(method_name),
            termination=_termination(maximum_steps=2),
        )


@pytest.mark.strict_jax
def test_least_squares_update_rule_refuses_noncallable_attempt_linearization() -> None:
    method = GaussNewton()
    tree = _regressor_tree()
    payload = _regressor_payload()
    parameters_lane, _, fixed_lane = phx._trainable.partition_parameters(tree)

    def residual_builder(
        _model_state: Any,
        fixed: _NonlinearRegressor,
        attempt_payload: dict[str, Array],
    ) -> Callable[[PyTree[Any]], PyTree[Any]]:
        return lambda parameters: _nonlinear_residual_formula(
            parameters.weight,
            fixed.target,
            attempt_payload["scale"],
        )

    prepared = method.prepare_state(
        residual_builder(None, fixed_lane, payload),
        parameters_lane,
    )
    rule = LeastSquaresUpdateRule(
        method,
        residual_builder,
        termination=_termination(),
        rule_id="bad-attempt-lin",
        prepared_state=prepared,
        residual_linearization=lambda _m, _f, _p: 7,  # ty: ignore[invalid-argument-type]
    )
    kernel = prepare_training_kernel(
        tree,
        (_build_kernel_objective(),),
        TrainingKernelSpec(rule, context="bad-attempt-lin", rejection_budget=3),
        root_authority=ComponentAuthority.MODEL,
    )
    state = kernel.init(tree, jr.key(0))
    with pytest.raises(TypeError):
        kernel.attempt(state, payload)
