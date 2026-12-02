from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.linalg as la
import phydrax.nonlinear as nl
from phydrax.sparse import EdgeRelation, SparseCoordinateOperator
from phydrax.sparse._linear import _SparseStoragePlan


def _termination(*, maximum_steps: Any = 20) -> Any:
    return nl.NonlinearTermination(
        absolute_residual=1e-11,
        relative_residual=0.0,
        absolute_step=0.0,
        relative_step=0.0,
        maximum_steps=maximum_steps,
    )


def test_implicit_root_result_retains_native_evidence_and_analytic_derivatives() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, target: state**2 - target,
        problem_id="implicit-square",
    )

    def root(target: Any) -> Any:
        result = nl.implicit_root_result(
            problem,
            jnp.asarray([1.0, 1.0]),
            termination=_termination(),
            args=target,
        )
        return result.state

    target = jnp.asarray([1.0, 4.0])
    value, tangent = jax.jvp(root, (target,), (jnp.ones_like(target),))
    gradient = jax.grad(lambda argument: jnp.sum(root(argument)))(target)
    result = nl.implicit_root_result(
        problem,
        jnp.asarray([1.0, 1.0]),
        termination=_termination(),
        args=target,
    )

    assert result.successful
    assert result.provenance.problem_id == "implicit-square"
    assert result.diagnostics.iterations > 0
    assert jnp.allclose(value, jnp.asarray([1.0, 2.0]), rtol=1e-9, atol=1e-11)
    assert jnp.allclose(tangent, jnp.asarray([0.5, 0.25]), rtol=1e-8, atol=1e-10)
    assert jnp.allclose(gradient, tangent, rtol=1e-8, atol=1e-10)


def test_implicit_root_result_recomputes_differentiable_auxiliary_at_root() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, target: (state**2 - target, target * state),
        has_aux=True,
        problem_id="implicit-auxiliary",
    )

    def observable(target: Any) -> Any:
        result = nl.implicit_root_result(
            problem,
            jnp.asarray(1.0),
            termination=_termination(),
            args=target,
        )
        return result.auxiliary

    value, gradient = jax.value_and_grad(observable)(jnp.asarray(4.0))

    assert jnp.allclose(value, 8.0, rtol=1e-9, atol=1e-11)
    assert jnp.allclose(gradient, 3.0, rtol=1e-8, atol=1e-10)


def test_implicit_nonlinear_result_solves_and_certifies_linearization() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, target: state**2 - target,
        problem_id="prepared-implicit-square",
    )
    prepared = nl.prepare_nonlinear(
        problem,
        jnp.asarray([1.0, 1.0]),
        termination=_termination(),
        args=jnp.asarray([1.0, 1.0]),
    )
    refreshed = nl.refresh_nonlinear(
        prepared,
        problem,
        jnp.asarray([2.0, 3.0]),
        args=jnp.asarray([4.0, 9.0]),
    )
    result = nl.implicit_root_result(refreshed)

    assert result.successful
    assert jnp.allclose(result.state, jnp.asarray([2.0, 3.0]), atol=1e-11)
    assert refreshed.linear_template_id == prepared.linear_template_id
    assert refreshed.linear_plan_id == prepared.linear_plan_id
    assert refreshed.numeric_version == prepared.numeric_version + 1
    assert result.provenance.linear_plan_id == prepared.linear_plan_id


def test_unconverged_implicit_root_reports_status_and_refuses_gradient() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, _: state**2 - 2.0,
        problem_id="failed-implicit-root",
    )
    termination = _termination(maximum_steps=1)
    result = nl.implicit_root_result(
        problem,
        jnp.asarray(10.0),
        termination=termination,
    )

    assert not result.successful
    assert result.status == int(nl.NonlinearStatus.MAXIMUM_STEPS_REACHED)
    assert jnp.isfinite(result.state)
    with pytest.raises(
        eqx.EquinoxRuntimeError, match="Implicit nonlinear root solve failed"
    ):
        nl.implicit_root(problem, jnp.asarray(10.0), termination=termination)


def test_structured_implicit_setup_preserves_nonlinear_status() -> None:
    target = jnp.asarray([1.0, 4.0, 9.0])
    history = jnp.asarray(0.25)
    problem, initial, space = _structured_setup_root(target)
    method = nl.NewtonKrylov(
        linear_policy=_one_step_preconditioned_policy(
            la.DenseInversePreconditionerBuilder()
        )
    )
    termination = _termination(maximum_steps=1)
    result = nl.implicit_root_result(
        problem, initial, method=method, termination=termination, args=history
    )
    initial_coordinates = space.flatten(initial)
    expected = 0.5 * (initial_coordinates + (target + history) / initial_coordinates)
    assert result.status == int(nl.NonlinearStatus.MAXIMUM_STEPS_REACHED)
    assert result.diagnostics.iterations == 1
    assert jnp.allclose(space.flatten(result.state), expected, rtol=1e-10, atol=1e-11)
    with pytest.raises(
        eqx.EquinoxRuntimeError, match="Implicit nonlinear root solve failed"
    ):
        nl.implicit_root(
            problem, initial, method=method, termination=termination, args=history
        )


def test_implicit_nonnormal_reverse_gradient_matches_transpose_oracle() -> None:
    matrix, problem, method = _nonnormal_root()
    policy = nl.ImplicitRootDerivativePolicy(
        tangent_linear_policy=la.LinearSolvePolicy(la.DenseLU())
    )
    target = jnp.asarray([1.0, -0.5, 0.25, 2.0])

    gradient = jax.grad(
        lambda argument: jnp.sum(
            nl.implicit_root(
                problem,
                jnp.zeros_like(argument),
                method=method,
                termination=_termination(),
                derivative_policy=policy,
                args=argument,
            )
        )
    )(target)

    assert jnp.allclose(
        gradient,
        jnp.linalg.solve(matrix.T, jnp.ones_like(target)),
        rtol=1e-10,
        atol=1e-11,
    )


def test_implicit_gradient_requires_declared_tangent_policy() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, target: state**2 - target,
        problem_id="implicit-quasi-newton-policy",
    )

    with pytest.raises(ValueError, match="tangent linear policy is required"):
        nl.implicit_root_result(
            problem,
            jnp.asarray(1.0),
            method=nl.Broyden(),
            termination=_termination(),
            args=jnp.asarray(2.0),
        )
    for method in (
        nl.NonlinearRichardson(
            nl.FunctionNonlinearUpdate(lambda state, target: target / state)
        ),
        nl.NonlinearGMRES(
            nl.FunctionNonlinearUpdate(lambda state, target: target / state)
        ),
    ):
        problem = nl.NonlinearSystemProblem(
            lambda state, target: state**2 - target,
            problem_id="implicit-unsupported-method",
        )
        dense = la.LinearSolvePolicy(la.DenseLU())
        policy = nl.ImplicitRootDerivativePolicy(
            tangent_linear_policy=dense,
            adjoint_linear_policy=dense,
        )

        assert not method.capabilities.implicit_differentiation
        with pytest.raises(ValueError, match="does not support implicit root"):
            nl.implicit_root_result(
                problem,
                jnp.asarray(1.0),
                method=method,
                termination=_termination(),
                derivative_policy=policy,
                args=jnp.asarray(2.0),
            )
        with pytest.raises(ValueError, match="does not support implicit root"):
            nl.implicit_root_result(
                problem,
                jnp.asarray(1.0),
                method=method,
                termination=_termination(),
                args=jnp.asarray(2.0),
            )
    with pytest.raises(ValueError, match="implicit-requires-c1"):
        _implicit(_NetworkResidual(_network(jax.nn.relu)))


def test_implicit_component_execution_enforces_network_inference_state() -> None:
    result = _implicit(_NetworkResidual(_network(jnp.tanh)))
    assert bool(result.successful)
    assert result.component_evidence == ("residual.network:deterministic",)
    residual = _NetworkResidual(_network(jnp.tanh, dropout=0.25))
    with pytest.raises(ValueError, match="inference-state-unbound"):
        _implicit(residual)

    result = _implicit(phx.nn.layers.inference_mode(residual))
    assert bool(result.successful)
    with pytest.raises(TypeError, match="tangent_linear_policy"):
        # ty: ignore[invalid-argument-type]
        nl.ImplicitRootDerivativePolicy(tangent_linear_policy=object())
    with pytest.raises(TypeError, match="adjoint_linear_policy"):
        # ty: ignore[invalid-argument-type]
        nl.ImplicitRootDerivativePolicy(adjoint_linear_policy=object())


def _nonnormal_root() -> Any:
    matrix = jnp.asarray(
        [
            [1.0, 4.0, 0.0, 0.0],
            [0.0, 2.0, 4.0, 0.0],
            [0.0, 0.0, 3.0, 4.0],
            [0.0, 0.0, 0.0, 4.0],
        ]
    )
    problem = nl.NonlinearSystemProblem(
        lambda state, target: matrix @ state - target,
        problem_id="implicit-nonnormal-linear",
    )
    method = nl.NewtonKrylov(linear_policy=la.LinearSolvePolicy(la.DenseLU()))
    return matrix, problem, method


def _underresolved_gmres() -> Any:
    return la.LinearSolvePolicy(
        la.GMRES(restart=1),
        tolerance=la.TolerancePolicy(
            relative=1e-14,
            absolute=1e-14,
            max_steps=1,
        ),
    )


def test_implicit_root_uses_distinct_tangent_and_adjoint_policies() -> None:
    matrix, problem, method = _nonnormal_root()
    dense = la.LinearSolvePolicy(la.DenseLU())
    target = jnp.asarray([1.0, -0.5, 0.25, 2.0])
    direction = jnp.asarray([0.2, -0.1, 0.4, 0.3])

    def root(argument: Any, policy: Any) -> Any:
        return nl.implicit_root(
            problem,
            jnp.zeros_like(argument),
            method=method,
            termination=_termination(),
            derivative_policy=policy,
            args=argument,
        )

    tangent_policy = nl.ImplicitRootDerivativePolicy(
        tangent_linear_policy=dense,
        adjoint_linear_policy=_underresolved_gmres(),
    )
    value, tangent = jax.jvp(
        lambda argument: root(argument, tangent_policy),
        (target,),
        (direction,),
    )

    assert jnp.allclose(matrix @ value, target, rtol=1e-10, atol=1e-11)
    assert jnp.allclose(matrix @ tangent, direction, rtol=1e-10, atol=1e-11)
    failed_adjoint = eqx.filter_jit(
        jax.grad(lambda argument: jnp.sum(root(argument, tangent_policy)))
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="root derivative solve failed"):
        failed_adjoint(target)

    adjoint_policy = nl.ImplicitRootDerivativePolicy(
        tangent_linear_policy=_underresolved_gmres(),
        adjoint_linear_policy=dense,
    )
    gradient = jax.grad(lambda argument: jnp.sum(root(argument, adjoint_policy)))(target)
    expected_gradient = jnp.linalg.solve(matrix.T, jnp.ones_like(target))
    assert jnp.allclose(gradient, expected_gradient, rtol=1e-10, atol=1e-11)
    failed_tangent = eqx.filter_jit(
        lambda argument: jax.jvp(
            lambda value: root(value, adjoint_policy),
            (argument,),
            (direction,),
        )[1]
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="root derivative solve failed"):
        failed_tangent(target)


def test_state_dependent_derivative_setups_use_converged_native_coordinates() -> None:
    source = la.ArraySpace((2,), dtype=jnp.float64, space_id="domain-root-state")
    target = la.ArraySpace((2,), dtype=jnp.float64, space_id="domain-root-residual")

    def setup(state: Any, _: Any) -> Any:
        return la.DenseLinearOperator(jnp.diag(2.0 * state), source=source, target=target)

    def transpose_setup(state: Any, _: Any) -> Any:
        return la.DenseLinearOperator(jnp.diag(2.0 * state), source=target, target=source)

    problem = nl.NonlinearSystemProblem(
        lambda state, rhs: state**2 - rhs,
        state_space=source,
        residual_space=target,
        trial_validity=lambda state, _: jnp.all(state > 0.0),
        trial_validity_id="positive-square-domain",
        linear_setup=setup,
        tangent_linear_setup=setup,
        adjoint_linear_setup=transpose_setup,
    )
    # One Krylov iteration only succeeds with the refreshed diagonal setup.
    # No coordinate Jacobian materialization is permitted, including in replay.
    policy = la.LinearSolvePolicy(
        la.FGMRES(restart=1),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=1e-12, max_steps=1),
        preconditioning=la.PreconditioningPolicy(la.JacobiPreconditionerBuilder()),
        materialization=la.MaterializationPolicy(max_entries=1, max_bytes=8),
    )
    method = nl.NewtonKrylov(linear_policy=policy)

    def root(rhs: Any) -> Any:
        return nl.implicit_root_result(
            problem,
            jnp.ones(2),
            method=method,
            termination=_termination(),
            args=rhs,
        ).state

    rhs = jnp.asarray([4.0, 9.0])
    value, tangent = jax.jit(lambda x: jax.jvp(root, (x,), (jnp.ones_like(x),)))(rhs)
    gradient = jax.jit(jax.grad(lambda x: jnp.sum(root(x))))(rhs)
    assert jnp.allclose(value, jnp.sqrt(rhs), atol=1e-9)
    assert jnp.allclose(tangent, 0.5 / jnp.sqrt(rhs), atol=1e-9)
    assert jnp.allclose(gradient, tangent, atol=1e-9)


def test_sparse_derivative_setups_preserve_factorization_storage() -> None:
    size = 3
    sources = np.asarray([0, 1, 2, 1, 2, 0], dtype=np.int32)
    targets = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
    relation = EdgeRelation(sources, targets, source_size=size, target_size=size)
    transposed_relation = relation.transpose()
    storage_plan = _SparseStoragePlan(relation)
    transposed_storage_plan = _SparseStoragePlan(transposed_relation)
    space = la.ArraySpace((size,), dtype=jnp.float64)
    coefficients = jnp.asarray([2.0, 3.0, 4.0, -0.2, 0.3, 0.4], dtype=jnp.float64)
    dense = np.asarray([[2.0, -0.2, 0.0], [0.0, 3.0, 0.3], [0.4, 0.0, 4.0]])
    matrix = jnp.asarray(dense)

    def residual(state: jax.Array, rhs: jax.Array) -> jax.Array:
        return matrix @ state + 0.1 * state**3 - rhs

    def setup(state: jax.Array, rhs: jax.Array) -> SparseCoordinateOperator:
        del rhs
        return SparseCoordinateOperator(
            relation,
            coefficients.at[:size].add(0.3 * state**2),
            source=space,
            target=space,
            operator_id="sparse-implicit-tangent",
            storage_plan=storage_plan,
        )

    def adjoint_setup(state: jax.Array, rhs: jax.Array) -> SparseCoordinateOperator:
        del rhs
        return SparseCoordinateOperator(
            transposed_relation,
            coefficients.at[:size].add(0.3 * state**2),
            source=space,
            target=space,
            operator_id="sparse-implicit-adjoint",
            storage_plan=transposed_storage_plan,
        )

    problem = nl.NonlinearSystemProblem(
        residual,
        state_space=space,
        residual_space=space,
        linear_setup=setup,
        tangent_linear_setup=setup,
        adjoint_linear_setup=adjoint_setup,
        problem_id="sparse-implicit-derivative-setups",
    )
    policy = _one_step_preconditioned_policy(
        la.SparseFactorizationPreconditionerBuilder(
            la.SparseFactorizationPolicy("lu", ordering="approximate-minimum-degree")
        )
    )
    method = nl.NewtonKrylov(linear_policy=policy)

    def root(rhs: jax.Array) -> jax.Array:
        return nl.implicit_root_result(
            problem,
            jnp.zeros_like(rhs),
            method=method,
            termination=_termination(),
            args=rhs,
        ).state

    expected = np.asarray([0.5, 1.0, 1.5], dtype=np.float64)
    rhs = jnp.asarray(dense @ expected + 0.1 * expected**3)
    direction = jnp.asarray([0.2, -0.4, 0.3], dtype=jnp.float64)
    weights = jnp.asarray([1.0, -0.5, 2.0], dtype=jnp.float64)
    value, tangent = jax.jvp(root, (rhs,), (direction,))
    gradient = jax.jit(jax.grad(lambda argument: jnp.vdot(weights, root(argument))))(rhs)
    dense_jacobian = dense + np.diag(0.3 * expected**2)
    expected_tangent = np.linalg.solve(dense_jacobian, np.asarray(direction))
    expected_gradient = np.linalg.solve(dense_jacobian.T, np.asarray(weights))

    np.testing.assert_allclose(value, expected, rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(tangent, expected_tangent, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-9, atol=1e-11)


def _structured_setup_root(target: Any) -> Any:
    initial = (jnp.asarray([[4.0], [5.0]]), jnp.asarray(6.0))
    space = la.PyTreeSpace(initial)

    def mixing(history: Any) -> Any:
        return jnp.asarray(
            [[2.0, 1.0, 0.0], [0.0, 3.0, 1.0], [1.0, 0.0, 4.0]]
        ) + history * jnp.diag(jnp.asarray([1.0, 2.0, 3.0]))

    def residual(state: Any, history: Any) -> Any:
        coordinates = space.flatten(state)
        return space.unflatten(mixing(history) @ (coordinates**2 - target - history))

    def setup(state: Any, history: Any) -> Any:
        matrix = mixing(history) * (2 * space.flatten(state))[None, :]
        return la.DenseLinearOperator(matrix, source=space, target=space)

    problem = nl.NonlinearSystemProblem(
        residual,
        state_space=space,
        residual_space=space,
        linear_setup=setup,
        problem_id="structured-implicit-setup",
    )
    return problem, initial, space


def _one_step_preconditioned_policy(builder: Any) -> Any:
    # One Krylov direction resolves this nonnormal system only with exact,
    # correctly oriented setup at the current root, not at a Newton iterate.
    return la.LinearSolvePolicy(
        la.GMRES(restart=1),
        preconditioning=la.PreconditioningPolicy(builder, side="right"),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=1e-12, max_steps=1),
    )


def test_implicit_setup_tracks_structured_root_history_and_single_primal(
    monkeypatch: Any,
) -> None:
    executions = []
    original_solve = nl.NewtonKrylov.solve

    def counted_solve(self: Any, *arguments: Any, **keywords: Any) -> Any:
        jax.debug.callback(lambda: executions.append(None), ordered=True)
        return original_solve(self, *arguments, **keywords)

    monkeypatch.setattr(nl.NewtonKrylov, "solve", counted_solve)
    method = nl.NewtonKrylov(
        linear_policy=_one_step_preconditioned_policy(
            la.DenseInversePreconditionerBuilder()
        )
    )

    def observe(target: Any, history: Any) -> Any:
        problem, initial, space = _structured_setup_root(target)
        result = nl.implicit_root_result(
            problem, initial, method=method, termination=_termination(), args=history
        )
        evidence = jnp.stack(
            (
                result.status.astype(target.dtype),
                result.diagnostics.iterations.astype(target.dtype),
                result.diagnostics.initial_residual_norm,
            )
        )
        return space.flatten(result.state), evidence

    direction = jnp.asarray([0.2, -0.4, 0.3])
    history_direction = jnp.asarray(0.1)
    weights = jnp.asarray([1.0, -0.5, 2.0])
    forward = jax.jit(
        lambda target, history: jax.jvp(
            observe, (target, history), (direction, history_direction)
        )
    )

    @jax.jit
    def reverse(target: Any, history: Any) -> Any:
        value, pullback = jax.vjp(observe, target, history)
        first = pullback((weights, jnp.zeros(3)))
        second = pullback((2 * weights, jnp.zeros(3)))
        return value, first, second

    for index, (target, history) in enumerate(
        (
            (jnp.asarray([1.0, 4.0, 9.0]), jnp.asarray(0.25)),
            (jnp.asarray([2.0, 7.0, 5.0]), jnp.asarray(0.75)),
        )
    ):
        expected = jnp.sqrt(target + history)
        (value, evidence), (tangent, evidence_tangent) = forward(target, history)
        jax.effects_barrier()
        assert len(executions) == 2 * index + 1
        assert evidence[0] == int(nl.NonlinearStatus.SUCCESS)
        assert evidence[1] > 0
        assert jnp.all(evidence_tangent == 0)
        assert jnp.allclose(value, expected, rtol=1e-10, atol=1e-11)
        assert jnp.allclose(
            tangent,
            (direction + history_direction) / (2 * expected),
            rtol=1e-9,
            atol=1e-11,
        )
        (_, reverse_evidence), first, second = reverse(target, history)
        jax.effects_barrier()
        assert len(executions) == 2 * index + 2
        assert jnp.array_equal(reverse_evidence[:2], evidence[:2])
        assert jnp.allclose(reverse_evidence[2], evidence[2], rtol=1e-12, atol=1e-12)
        expected_gradient = weights / (2 * expected)
        assert jnp.allclose(first[0], expected_gradient, rtol=1e-9, atol=1e-11)
        assert jnp.allclose(first[1], expected_gradient.sum(), rtol=1e-9, atol=1e-11)
        assert jnp.allclose(second[0], 2 * first[0], rtol=1e-9, atol=1e-11)
        assert jnp.allclose(second[1], 2 * first[1], rtol=1e-9, atol=1e-11)


def test_implicit_setup_binds_independent_forward_and_transpose_builders() -> None:
    exact = _one_step_preconditioned_policy(la.DenseInversePreconditionerBuilder())
    unresolved = _one_step_preconditioned_policy(la.JacobiPreconditionerBuilder())
    method = nl.NewtonKrylov(linear_policy=exact)
    target = jnp.asarray([1.0, 4.0, 9.0])
    history = jnp.asarray(0.25)
    direction = jnp.asarray([0.2, -0.4, 0.3])

    def root(argument: Any, policy: Any) -> Any:
        problem, initial, space = _structured_setup_root(argument)
        result = nl.implicit_root_result(
            problem,
            initial,
            method=method,
            termination=_termination(),
            derivative_policy=policy,
            args=history,
        )
        return space.flatten(result.state)

    forward_policy = nl.ImplicitRootDerivativePolicy(
        tangent_linear_policy=exact, adjoint_linear_policy=unresolved
    )
    reverse_policy = nl.ImplicitRootDerivativePolicy(
        tangent_linear_policy=unresolved, adjoint_linear_policy=exact
    )
    _, tangent = jax.jvp(
        lambda argument: root(argument, forward_policy), (target,), (direction,)
    )
    gradient = jax.grad(lambda argument: jnp.sum(root(argument, reverse_policy)))(target)
    expected = 0.5 / jnp.sqrt(target + history)
    assert jnp.allclose(tangent, direction * expected, rtol=1e-9, atol=1e-11)
    assert jnp.allclose(gradient, expected, rtol=1e-9, atol=1e-11)
    failed_forward = eqx.filter_jit(
        lambda argument: jax.jvp(
            lambda value: root(value, reverse_policy), (argument,), (direction,)
        )[1]
    )
    failed_reverse = eqx.filter_jit(
        jax.grad(lambda argument: jnp.sum(root(argument, forward_policy)))
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="root derivative solve failed"):
        failed_forward(target)
    with pytest.raises(eqx.EquinoxRuntimeError, match="root derivative solve failed"):
        failed_reverse(target)


class _NetworkResidual(eqx.Module):
    network: eqx.Module

    def __call__(self, state: Any, target: Any) -> Any:
        # ty: ignore[call-non-callable]
        return state + 0.1 * self.network(state, key=jax.random.key(3)) - target


def _network(activation: Any, *, dropout: Any = 0.0) -> Any:
    return phx.nn.models.MLP(
        in_size=2,
        out_size=2,
        width_size=4,
        depth=1,
        activation=activation,
        dropout=dropout,
        key=jax.random.key(0),
    )


def _implicit(residual: Any) -> Any:
    return nl.implicit_root_result(
        nl.NonlinearSystemProblem(residual),
        jnp.zeros(2),
        termination=_termination(),
        args=jnp.asarray([0.5, -0.25]),
    )


def test_opaque_residual_closures_record_undeclared_determinism() -> None:
    result = _implicit(lambda state, target: state + state**3 - target)

    assert result.component_evidence == (
        "residual:determinism-undeclared",
        "residual:regularity-undeclared",
    )


def _receipt_equations(
    state: Array, arguments: tuple[Array, Array]
) -> tuple[Array, Array]:
    target, history_offset = arguments
    return state**2 - target, state * target + history_offset


def _receipt_linear_solve(operator: la.AbstractLinearOperator) -> la.PreparedLinearSolve:
    return la.prepare(
        la.LinearSystem(operator),
        la.LinearSolvePolicy(
            la.GMRES(restart=2),
            tolerance=la.TolerancePolicy(relative=1e-12, absolute=1e-12, max_steps=20),
        ),
        rhs_layout=la.RHSLayout((1,)),
    )


def _fixed_point_receipt(
    arguments: tuple[Array, Array], *, maximum_evaluations: int = 20
) -> tuple[Array, Array, Array]:
    target, _ = arguments
    result = nl.FixedPointIteration().solve(
        nl.FixedPointProblem(
            lambda state, value: 0.5 * (state + value / state),
            problem_id="physical-square-partition",
        ),
        jnp.ones_like(target),
        args=target,
        termination=nl.NonlinearTermination(
            absolute_residual=1e-12,
            relative_residual=0.0,
            maximum_steps=20,
            maximum_evaluations=maximum_evaluations,
        ),
    )
    state = jax.lax.stop_gradient(result.state)
    receipt = jax.lax.stop_gradient(_receipt_equations(state, arguments)[1])
    return state, receipt, result.successful


def test_implicit_output_receipt_preserves_primal_and_physical_history_derivatives() -> (
    None
):
    space = la.ArraySpace((2,), dtype=jnp.float64, space_id="physical-square-receipt")

    def observable(arguments: tuple[Array, Array]) -> Array:
        point, receipt, successful = _fixed_point_receipt(arguments)
        _, output = nl.implicit_root_output(
            point,
            arguments,
            receipt,
            successful,
            residual_and_output=_receipt_equations,
            root_space=space,
            prepare_linear_solve=_receipt_linear_solve,
        )
        return output

    arguments = (
        jnp.asarray([4.0, 9.0], dtype=jnp.float64),
        jnp.asarray([0.7, 0.9], dtype=jnp.float64),
    )
    _, receipt, successful = _fixed_point_receipt(arguments)
    assert bool(successful)
    output = eqx.filter_jit(observable)(arguments)
    assert jnp.array_equal(output, receipt)
    directions = (
        jnp.asarray([1.0, -2.0], dtype=jnp.float64),
        jnp.asarray([0.3, 0.4], dtype=jnp.float64),
    )
    _, tangent = eqx.filter_jit(
        lambda values, directions: eqx.filter_jvp(observable, (values,), (directions,))
    )(arguments, directions)

    def summed_observable(arguments: tuple[Array, Array]) -> Array:
        return jnp.sum(observable(arguments))

    gradient = eqx.filter_jit(eqx.filter_grad(summed_observable))(arguments)
    assert jnp.allclose(tangent, jnp.asarray([3.3, -8.6]), rtol=1e-10, atol=1e-11)
    assert jnp.allclose(gradient[0], jnp.asarray([3.0, 4.5]), rtol=1e-10, atol=1e-11)
    assert jnp.allclose(gradient[1], jnp.ones(2), rtol=1e-10, atol=1e-11)


def test_implicit_output_receipt_refuses_derivative_of_failed_native_root() -> None:
    space = la.ArraySpace((2,), dtype=jnp.float64, space_id="failed-square-receipt")
    history = jnp.zeros(2, dtype=jnp.float64)

    def observable(target: Array) -> Array:
        arguments = target, history
        point, receipt, successful = _fixed_point_receipt(
            arguments, maximum_evaluations=1
        )
        _, output = nl.implicit_root_output(
            point,
            arguments,
            receipt,
            successful,
            residual_and_output=_receipt_equations,
            root_space=space,
            prepare_linear_solve=_receipt_linear_solve,
        )
        return jnp.sum(output)

    target = jnp.asarray([4.0, 9.0], dtype=jnp.float64)
    _, _, successful = _fixed_point_receipt((target, history), maximum_evaluations=1)
    assert not bool(successful)
    with pytest.raises(eqx.EquinoxRuntimeError):
        eqx.filter_jit(eqx.filter_grad(observable))(target)
