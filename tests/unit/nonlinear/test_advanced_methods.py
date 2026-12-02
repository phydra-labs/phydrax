#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.sparse import EdgeRelation, SparseCoordinateOperator
from phydrax.sparse._linear import _SparseStoragePlan


la = phx.linalg
nl = phx.nonlinear


class _CoordinateState(NamedTuple):
    value: jax.Array


class _CoordinateResidual(NamedTuple):
    value: jax.Array


class _NoDenseDistinctJacobian(la.AbstractLinearOperator):
    def __init__(self, source: la.PyTreeSpace, target: la.PyTreeSpace) -> None:
        self.source = source
        self.target = target
        self.properties = la.OperatorProperties()
        self.capabilities = la.OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=False,
        )
        self.batch_shape = ()
        self.operator_id = "no-dense-distinct-jacobian"

    def mv(self, vector: Any) -> Any:
        value = self.source.validate(vector)
        return self.target.validate(_CoordinateResidual(2.0 * value.value))

    def transpose_mv(self, vector: Any) -> Any:
        value = self.target.validate(vector)
        return self.source.validate(_CoordinateState(2.0 * value.value))

    def adjoint_mv(self, vector: Any) -> Any:
        return self.transpose_mv(vector)

    # ty: ignore[incompatible-method-override]
    def _materialize(self) -> None:
        raise AssertionError("The distinct-space Jacobian must remain matrix-free.")

    def to_dense(self) -> None:
        raise AssertionError("The distinct-space Jacobian must remain matrix-free.")


class _NoMaterializeArrayOperator(la.AbstractLinearOperator):
    matrix: jax.Array

    def __init__(self, matrix: Any, source: Any, target: Any, operator_id: Any) -> None:
        self.matrix = jnp.asarray(matrix)
        self.source = source
        self.target = target
        self.properties = la.OperatorProperties()
        self.capabilities = la.OperatorCapabilities(
            transpose=True,
            adjoint=True,
            materialize=False,
        )
        self.batch_shape = ()
        self.operator_id = operator_id

    def mv(self, vector: Any) -> Any:
        return self.target.validate(self.matrix @ self.source.validate(vector))

    def transpose_mv(self, vector: Any) -> Any:
        return self.source.validate(self.matrix.T @ self.target.validate(vector))

    def adjoint_mv(self, vector: Any) -> Any:
        covector = self.target.riesz(self.target.validate(vector))
        return self.source.inverse_riesz(jnp.conj(self.matrix.T) @ covector)

    # ty: ignore[incompatible-method-override]
    def _materialize(self) -> None:
        raise AssertionError("The supplied nonlinear setup must remain matrix-free.")


class _DensePairing(la.AbstractPairing):
    matrix: jax.Array
    inverse: jax.Array

    def __init__(self) -> None:
        self.matrix = jnp.asarray([[2.0, 1.0], [1.0, 2.0]], dtype=jnp.float64)
        self.inverse = (
            jnp.asarray(
                [[2.0, -1.0], [-1.0, 2.0]],
                dtype=jnp.float64,
            )
            / 3.0
        )
        self.pairing_id = "dense-coupled-pairing"

    def inner(self, left: Any, right: Any) -> Any:
        return jnp.vdot(left, self.matrix @ right)

    def riesz(self, vector: Any) -> Any:
        return self.matrix @ vector

    def inverse_riesz(self, covector: Any) -> Any:
        return self.inverse @ covector


def test_advanced_nonlinear_public_exports_are_available() -> None:
    names = {
        "AbstractNonlinearSystemTransformation",
        "Bounds",
        "FASCyclePolicy",
        "FASHierarchy",
        "FASLevel",
        "FunctionLeftNonlinearPreconditioner",
        "FunctionRightNonlinearPreconditioner",
        "NonlinearGMRES",
        "NonlinearTransformationEvidence",
        "NonlinearScaling",
        "NonlinearScalingPolicy",
        "SemismoothNewton",
        "VariationalInequalityProblem",
        "complementarity_certificate",
        "fas_cycle",
        "left_precondition",
        "implicit_root",
        "ScaledRootSystem",
        "scale_root",
        "right_precondition",
    }

    assert names <= set(nl.__all__)
    assert all(hasattr(nl, name) for name in names)


def test_implicit_root_matches_analytic_primal_forward_and_reverse_sensitivities() -> (
    None
):
    for linear_solver in ("matrix-free", "dense-lu"):
        problem = nl.NonlinearSystemProblem(
            lambda state, target: state * state - target,
            problem_id="implicit-positive-square-root",
        )
        initial = jnp.ones((3,), dtype=jnp.float64)
        target = jnp.asarray([0.5, 1.0, 2.0], dtype=jnp.float64)
        direction = jnp.asarray([0.2, -0.3, 0.4], dtype=jnp.float64)
        termination = nl.NonlinearTermination(
            absolute_residual=1e-11,
            relative_residual=1e-11,
            maximum_steps=20,
            maximum_evaluations=40,
        )
        method = (
            nl.NewtonKrylov()
            if linear_solver == "matrix-free"
            else nl.NewtonKrylov(linear_policy=la.LinearSolvePolicy(la.DenseLU()))
        )

        def solution(expected: Any) -> Any:
            return nl.implicit_root(
                problem,
                initial,
                method=method,
                termination=termination,
                args=expected,
            )

        root, tangent = jax.jvp(solution, (target,), (direction,))
        gradient = jax.grad(lambda expected: jnp.sum(solution(expected)))(target)
        expected_root = jnp.sqrt(target)
        expected_diagonal = 0.5 / expected_root

        assert jnp.allclose(root, expected_root, rtol=1e-9, atol=1e-10)
        assert jnp.allclose(
            tangent,
            expected_diagonal * direction,
            rtol=1e-8,
            atol=1e-10,
        )
        assert jnp.allclose(gradient, expected_diagonal, rtol=1e-8, atol=1e-10)


def test_newton_rebases_distinct_pytree_spaces_without_dense_fallback() -> None:
    for globalization in ("line-search", "trust-region"):
        problem = nl.NonlinearSystemProblem(
            lambda state, args: _CoordinateResidual(2.0 * state.value - 4.0),
            problem_id=f"distinct-space-{globalization}",
        )

        def jacobian(state: Any, args: Any) -> Any:
            del args
            source = la.PyTreeSpace(state)
            target = la.PyTreeSpace(_CoordinateResidual(jnp.zeros_like(state.value)))
            return _NoDenseDistinctJacobian(source, target)

        jacobian_policy = nl.JacobianPolicy("explicit", operator=jacobian)
        if globalization == "line-search":
            method = nl.NewtonKrylov(jacobian_policy=jacobian_policy)
        else:
            method = nl.NewtonTrustRegion(jacobian_policy=jacobian_policy)
        termination = nl.NonlinearTermination(
            absolute_residual=1e-10,
            relative_residual=1e-10,
            maximum_steps=8,
        )
        initial = jnp.asarray([0.0])

        result = method.solve(
            problem,
            _CoordinateState(initial),
            termination=termination,
        )
        jitted_state = jax.jit(
            lambda value: (
                method.solve(
                    problem,
                    _CoordinateState(value),
                    termination=termination,
                ).state.value
            )
        )(initial)

        assert bool(result.successful)
        assert result.transformation_evidence is None
        assert isinstance(result.state, _CoordinateState)
        assert isinstance(result.residual, _CoordinateResidual)
        assert jnp.allclose(result.state.value, jnp.asarray([2.0]))
        assert jnp.allclose(jitted_state, jnp.asarray([2.0]))


def test_jitted_explicit_sparse_newton_refreshes_factor_preconditioner() -> None:
    size = 6
    sources = np.asarray([0, 1, 1, 2, 3, 4, 4, 5], dtype=np.int32)
    targets = np.asarray([1, 0, 2, 3, 4, 3, 5, 4], dtype=np.int32)
    diagonal = np.arange(size, dtype=np.int32)
    relation = EdgeRelation(
        np.concatenate((targets, diagonal)),
        np.concatenate((sources, diagonal)),
        source_size=size,
        target_size=size,
    )
    storage_plan = _SparseStoragePlan(relation)
    space = la.ArraySpace((size,), dtype=jnp.float64)

    def residual(state: jax.Array, rhs: jax.Array) -> jax.Array:
        coupling = jnp.zeros_like(state).at[sources].add(0.15 * state[targets] ** 2)
        return state - coupling - rhs

    def jacobian(state: jax.Array, rhs: jax.Array) -> SparseCoordinateOperator:
        del rhs
        coefficients = jnp.concatenate((-0.3 * state[targets], jnp.ones_like(state)))
        return SparseCoordinateOperator(
            relation,
            coefficients,
            source=space,
            target=space,
            operator_id="explicit-sparse-newton-jacobian",
            storage_plan=storage_plan,
        )

    problem = nl.NonlinearSystemProblem(
        residual,
        state_space=space,
        residual_space=space,
        problem_id="explicit-sparse-newton",
    )
    method = nl.NewtonKrylov(
        jacobian_policy=nl.JacobianPolicy("explicit", operator=jacobian),
        linear_policy=la.LinearSolvePolicy(
            la.GMRES(restart=4),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=8),
            preconditioning=la.PreconditioningPolicy(
                la.SparseFactorizationPreconditionerBuilder(
                    la.SparseFactorizationPolicy(
                        "lu", ordering="approximate-minimum-degree"
                    )
                )
            ),
        ),
    )
    rhs = jnp.full((size,), 0.5, dtype=jnp.float64)
    result = jax.jit(
        lambda argument: nl.root(
            problem,
            jnp.zeros_like(argument),
            method=method,
            args=argument,
            termination=nl.NonlinearTermination(
                absolute_residual=1e-11, relative_residual=0.0
            ),
        )
    )(rhs)

    # Independent host Newton solve assembles and factors the dense Jacobian.
    adjacency = np.zeros((size, size), dtype=np.float64)
    np.add.at(adjacency, (sources, targets), 0.3)
    expected = np.zeros(size, dtype=np.float64)
    for _ in range(8):
        dense_residual = expected - 0.5 * adjacency @ expected**2 - np.asarray(rhs)
        dense_jacobian = np.eye(size, dtype=np.float64) - adjacency * expected[None, :]
        expected -= np.linalg.solve(dense_jacobian, dense_residual)

    assert bool(result.successful)
    assert int(result.diagnostics.iterations) > 1
    assert int(result.diagnostics.numeric_refreshes) > 1
    np.testing.assert_allclose(result.state, expected, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(result.residual, 0.0, atol=1e-11)

    prepared = nl.prepare_nonlinear(
        problem,
        jnp.zeros_like(rhs),
        method=method,
        args=rhs,
        termination=nl.NonlinearTermination(
            absolute_residual=1e-11, relative_residual=0.0
        ),
    )

    @eqx.filter_jit
    def refresh_and_solve(
        retained: nl.PreparedNonlinearSolve, argument: jax.Array
    ) -> nl.NonlinearResult:
        refreshed = nl.refresh_nonlinear(
            retained,
            retained.problem,
            jnp.zeros_like(argument),
            args=argument,
        )
        return nl.solve_prepared_nonlinear(refreshed)

    refreshed_result = refresh_and_solve(prepared, rhs)
    assert bool(refreshed_result.successful)
    np.testing.assert_allclose(refreshed_result.state, expected, rtol=1e-9, atol=1e-11)


def test_newton_still_rejects_unequal_coordinate_dimensions() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, args: _CoordinateResidual(
            jnp.concatenate((state.value, state.value))
        )
    )

    with pytest.raises(ValueError, match="square Jacobian coordinate map"):
        nl.NewtonKrylov().solve(
            problem,
            _CoordinateState(jnp.asarray([1.0])),
            termination=nl.NonlinearTermination(maximum_steps=2),
        )


def test_nonlinear_system_explicit_spaces_validate_and_missing_spaces_bind() -> None:
    state_space = la.ArraySpace((1,), dtype=jnp.float64)
    residual_space = la.ArraySpace((2,), dtype=jnp.float64)
    problem = nl.NonlinearSystemProblem(
        lambda state, args: jnp.concatenate((state, state)),
        state_space=state_space,
        residual_space=residual_space,
    )

    assert jnp.allclose(problem.residual(jnp.ones((1,))), jnp.ones((2,)))
    with pytest.raises(ValueError, match="shape"):
        problem.evaluate(jnp.ones((2,)))
    with pytest.raises(ValueError, match="shape"):
        nl.NonlinearSystemProblem(
            lambda state, args: state,
            state_space=state_space,
            residual_space=residual_space,
        ).evaluate(jnp.ones((1,)))

    calls = 0

    def residual(state: Any, args: Any) -> Any:
        nonlocal calls
        calls += 1
        return jnp.concatenate((state, -state))

    inferred = nl.NonlinearSystemProblem(residual)
    bound = inferred.bind_spaces(
        jnp.ones((1,), dtype=jnp.float64),
        jnp.ones((2,), dtype=jnp.float64),
    )
    assert calls == 0

    assert isinstance(bound.state_space, la.PyTreeSpace)
    assert isinstance(bound.residual_space, la.PyTreeSpace)
    assert jnp.allclose(bound.residual(jnp.ones((1,))), jnp.asarray([1.0, -1.0]))
    assert calls == 1


def test_left_and_right_preconditioned_roots_expose_physical_results() -> None:
    physical_space = la.ArraySpace((1,), dtype=jnp.float64)
    residual_space = la.ArraySpace((1,), dtype=jnp.float64)
    latent_space = la.ArraySpace((1,), dtype=jnp.float64)
    problem = nl.NonlinearSystemProblem(
        lambda state, args: (state - args, state + 10.0),
        state_space=physical_space,
        residual_space=residual_space,
        has_aux=True,
        problem_id="shifted-root",
    )
    left = nl.left_precondition(
        problem,
        nl.FunctionLeftNonlinearPreconditioner(
            lambda state, residual, args: residual / (1.0 + state**2),
            state_space=physical_space,
            source=residual_space,
            target=residual_space,
            preconditioner_id="diagonal-left",
        ),
    )
    right = nl.right_precondition(
        problem,
        nl.FunctionRightNonlinearPreconditioner(
            lambda latent, args: 2.0 * latent,
            source=latent_space,
            target=physical_space,
            preconditioner_id="doubling-right",
        ),
    )

    termination = nl.NonlinearTermination(
        absolute_residual=1e-10,
        relative_residual=1e-10,
        maximum_steps=10,
    )
    left_result = nl.root(
        left,
        jnp.asarray([1.0]),
        termination=termination,
        args=jnp.asarray([2.0]),
    )
    right_result = nl.root(
        right,
        jnp.asarray([0.0]),
        termination=termination,
        args=jnp.asarray([2.0]),
    )

    assert bool(left_result.successful)
    assert jnp.allclose(left_result.state, jnp.asarray([2.0]))
    assert jnp.allclose(left_result.residual, 0.0)
    assert jnp.allclose(left_result.auxiliary, jnp.asarray([12.0]))
    assert left_result.provenance.problem_id == problem.problem_id
    assert left_result.provenance.precision_policy_id
    assert left_result.precision_evidence is not None
    assert isinstance(
        left_result.transformation_evidence, nl.NonlinearTransformationEvidence
    )
    assert jnp.allclose(left_result.transformation_evidence.state, jnp.asarray([2.0]))
    assert jnp.allclose(left_result.transformation_evidence.residual, 0.0)
    assert jnp.allclose(
        left_result.transformation_evidence.auxiliary, jnp.asarray([12.0])
    )

    assert bool(right_result.successful)
    assert jnp.allclose(right_result.state, jnp.asarray([2.0]))
    assert jnp.allclose(right_result.residual, 0.0)
    assert jnp.allclose(right_result.auxiliary, jnp.asarray([12.0]))
    assert right_result.provenance.problem_id == problem.problem_id
    assert right_result.provenance.precision_policy_id
    assert right_result.precision_evidence is not None
    assert isinstance(
        right_result.transformation_evidence, nl.NonlinearTransformationEvidence
    )
    assert jnp.allclose(right_result.transformation_evidence.state, jnp.asarray([1.0]))
    assert jnp.allclose(right_result.transformation_evidence.residual, 0.0)
    assert jnp.allclose(
        right_result.transformation_evidence.auxiliary, jnp.asarray([12.0])
    )

    with pytest.raises(ValueError, match="shape"):
        right.reconstruct(jnp.ones((2,), dtype=jnp.float64))
    invalid_target = nl.FunctionRightNonlinearPreconditioner(
        lambda latent, args: jnp.concatenate((latent, latent)),
        source=latent_space,
        target=physical_space,
    )
    with pytest.raises(ValueError, match="shape"):
        invalid_target.reconstruct(jnp.ones((1,), dtype=jnp.float64))


def test_zeroing_left_preconditioner_cannot_certify_a_false_physical_root() -> None:
    space = la.ArraySpace((1,), dtype=jnp.float64)
    problem = nl.NonlinearSystemProblem(
        lambda state, args: state - 2.0,
        state_space=space,
        residual_space=space,
        problem_id="nonzero-physical-residual",
    )
    transformed = nl.left_precondition(
        problem,
        nl.FunctionLeftNonlinearPreconditioner(
            lambda state, residual, args: jnp.zeros_like(residual),
            state_space=space,
            source=space,
            target=space,
            preconditioner_id="zero-residual",
        ),
    )

    result = nl.root(
        transformed,
        jnp.asarray([0.0]),
        termination=nl.NonlinearTermination(maximum_steps=2),
    )

    assert not bool(result.successful)
    assert int(result.status) == int(
        nl.NonlinearStatus.TRANSFORMATION_CERTIFICATION_FAILED
    )
    assert jnp.allclose(result.state, jnp.asarray([0.0]))
    assert jnp.allclose(result.residual, jnp.asarray([-2.0]))
    assert result.transformation_evidence is not None
    assert jnp.allclose(result.transformation_evidence.residual, 0.0)


def test_left_preconditioner_validates_state_source_and_target_spaces() -> None:
    scalar = la.ArraySpace((1,), dtype=jnp.float64)
    pair = la.ArraySpace((2,), dtype=jnp.float64)
    preconditioner = nl.FunctionLeftNonlinearPreconditioner(
        lambda state, residual, args: jnp.concatenate((residual, residual)),
        state_space=scalar,
        source=scalar,
        target=pair,
    )
    bad_target = nl.FunctionLeftNonlinearPreconditioner(
        lambda state, residual, args: jnp.concatenate((residual, residual)),
        state_space=scalar,
        source=scalar,
        target=scalar,
    )

    assert jnp.allclose(
        preconditioner.apply(jnp.ones((1,)), jnp.ones((1,))),
        jnp.ones((2,)),
    )
    with pytest.raises(ValueError, match="shape"):
        preconditioner.apply(jnp.ones((2,)), jnp.ones((1,)))
    with pytest.raises(ValueError, match="shape"):
        preconditioner.apply(jnp.ones((1,)), jnp.ones((2,)))
    with pytest.raises(ValueError, match="shape"):
        bad_target.apply(jnp.ones((1,)), jnp.ones((1,)))


def test_scaled_root_uses_physical_initial_and_preserves_jit_and_evidence() -> None:
    initial = {"state": jnp.asarray([3.0], dtype=jnp.float64)}
    problem = nl.NonlinearSystemProblem(
        lambda state, target: (
            state["state"] - target,
            state["state"] ** 2,
        ),
        has_aux=True,
        problem_id="nested-scaled-root",
    )
    scaling = nl.NonlinearScaling(
        {"state": jnp.asarray([2.0], dtype=jnp.float64)},
        jnp.asarray([4.0], dtype=jnp.float64),
    )
    transformed = nl.scale_root(
        problem,
        initial,
        policy=nl.NonlinearScalingPolicy("explicit", explicit=scaling),
        args=jnp.asarray([3.0], dtype=jnp.float64),
    )
    termination = nl.NonlinearTermination(
        absolute_residual=1e-12,
        relative_residual=0.0,
        maximum_steps=2,
        maximum_evaluations=2,
    )
    iteration = phx.execution.IterationPlan(
        granularity="terminal",
        observers=(phx.execution.IterationTraceObserver(0),),
    )

    result = nl.root(
        transformed,
        initial,
        termination=termination,
        args=jnp.asarray([3.0], dtype=jnp.float64),
        iteration=iteration,
    )
    jitted_state = jax.jit(
        lambda value: nl.root(
            transformed,
            {"state": value},
            termination=termination,
            args=jnp.asarray([3.0], dtype=jnp.float64),
        ).state["state"]
    )(initial["state"])

    assert isinstance(transformed, nl.ScaledRootSystem)
    assert bool(result.successful)
    assert jnp.allclose(result.state["state"], initial["state"])
    assert jnp.allclose(result.residual, 0.0)
    assert jnp.allclose(result.auxiliary, jnp.asarray([9.0]))
    assert jnp.allclose(jitted_state, initial["state"])
    assert result.provenance.problem_id == problem.problem_id
    assert result.provenance.precision_policy_id
    assert result.precision_evidence is not None
    assert result.iteration_evidence is not None
    assert result.transformation_evidence is not None
    assert jnp.allclose(
        result.transformation_evidence.state["state"],
        jnp.asarray([1.5]),
    )
    assert jnp.allclose(result.transformation_evidence.residual, 0.0)
    assert jnp.allclose(
        result.transformation_evidence.auxiliary,
        jnp.asarray([9.0]),
    )
    assert int(result.diagnostics.iterations) == 0
    assert int(result.diagnostics.residual_evaluations) == 2
    assert result.attempts == ()


def test_large_residual_scale_does_not_cause_premature_success() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, args: state - 1.0,
        problem_id="large-residual-scale",
    )
    initial = jnp.asarray([0.0], dtype=jnp.float64)
    scaling = nl.NonlinearScaling(
        jnp.asarray([1e12], dtype=jnp.float64),
        jnp.asarray([1e12], dtype=jnp.float64),
    )
    transformed = nl.scale_root(
        problem,
        initial,
        policy=nl.NonlinearScalingPolicy("explicit", explicit=scaling),
    )

    result = nl.root(
        transformed,
        initial,
        termination=nl.NonlinearTermination(
            absolute_residual=1e-8,
            relative_residual=0.0,
            maximum_steps=4,
        ),
    )

    assert bool(result.successful)
    assert jnp.allclose(result.state, jnp.asarray([1.0]), rtol=1e-10, atol=1e-10)
    assert jnp.allclose(result.residual, 0.0, atol=1e-10)
    assert int(result.diagnostics.iterations) > 0


def test_scaled_root_divergence_limit_respects_the_solver_norm_floor() -> None:
    initial = jnp.asarray([1e-40], dtype=jnp.float64)
    transformed = nl.scale_root(
        nl.NonlinearSystemProblem(lambda state, args: state),
        initial,
        policy=nl.NonlinearScalingPolicy(
            "explicit",
            explicit=nl.NonlinearScaling(
                jnp.ones((1,), dtype=jnp.float64),
                jnp.asarray([1e-6], dtype=jnp.float64),
            ),
        ),
    )
    physical = nl.NonlinearTermination(divergence_factor=1e8)
    solver = transformed.solver_termination(physical)

    assert solver.divergence_factor == pytest.approx(1e14)


def test_scaled_root_enforces_physical_accepted_validity() -> None:
    initial = jnp.asarray([1.0], dtype=jnp.float64)
    problem = nl.NonlinearSystemProblem(
        lambda state, args: (state - 1.0, state),
        has_aux=True,
        validity=lambda state, residual, auxiliary, args: jnp.all(auxiliary < 0.5),
        trial_validity=lambda state, args: state[0] <= 2.0,
        trial_validity_id="physical-state-at-most-two",
        problem_id="invalid-physical-root",
    )
    transformed = nl.scale_root(
        problem,
        initial,
        policy=nl.NonlinearScalingPolicy(
            "explicit",
            explicit=nl.NonlinearScaling(
                jnp.asarray([2.0], dtype=jnp.float64),
                jnp.asarray([3.0], dtype=jnp.float64),
            ),
        ),
    )

    result = nl.root(
        transformed,
        initial,
        termination=nl.NonlinearTermination(
            maximum_steps=2,
            maximum_evaluations=2,
        ),
    )
    invalid_trial = transformed.solver_initial(jnp.asarray([3.0], dtype=jnp.float64))

    assert not bool(result.successful)
    assert int(result.status) == int(nl.NonlinearStatus.UNRECOVERABLE_DOMAIN_FAILURE)
    assert jnp.allclose(result.state, initial)
    assert jnp.allclose(result.residual, 0.0)
    assert jnp.allclose(result.auxiliary, initial)
    assert not bool(transformed.problem.trial_valid(invalid_trial))


def test_scaled_root_transforms_matrix_free_setup_tangent_and_adjoint_routes() -> None:
    state_space = la.ArraySpace(
        (2,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(jnp.asarray([2.0, 5.0])),
    )
    residual_space = la.ArraySpace(
        (2,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(jnp.asarray([7.0, 11.0])),
    )
    matrix = jnp.asarray([[2.0, -1.0], [3.0, 4.0]], dtype=jnp.float64)
    physical_operator = _NoMaterializeArrayOperator(
        matrix,
        state_space,
        residual_space,
        "physical-matrix-free-setup",
    )
    problem = nl.NonlinearSystemProblem(
        lambda state, args: matrix @ state,
        state_space=state_space,
        residual_space=residual_space,
        linear_setup=lambda state, args: physical_operator,
        tangent_linear_setup=lambda state, args: physical_operator,
        adjoint_linear_setup=lambda state, args: la.adjoint(physical_operator),
        problem_id="scaled-operator-routes",
    )
    state_scale = jnp.asarray([2.0, 3.0], dtype=jnp.float64)
    residual_scale = jnp.asarray([5.0, 7.0], dtype=jnp.float64)
    transformed = nl.scale_root(
        problem,
        jnp.zeros((2,), dtype=jnp.float64),
        policy=nl.NonlinearScalingPolicy(
            "explicit",
            explicit=nl.NonlinearScaling(state_scale, residual_scale),
        ),
    )
    solver_state = transformed.solver_initial(jnp.zeros((2,), dtype=jnp.float64))
    setup = transformed.problem.linear_setup(solver_state)
    tangent = transformed.problem.derivative_linear_setup(solver_state)
    adjoint_setup = transformed.problem.derivative_linear_setup(
        solver_state,
        transpose=True,
    )
    direction = jnp.asarray([0.25, -0.5], dtype=jnp.float64)
    covector = jnp.asarray([0.75, -0.25], dtype=jnp.float64)
    expected = (matrix * state_scale[None, :]) / residual_scale[:, None]

    assert setup is not None
    assert tangent is not None
    assert adjoint_setup is not None
    assert not setup.capabilities.materialize
    assert not tangent.capabilities.materialize
    assert not adjoint_setup.capabilities.materialize
    assert jnp.allclose(setup.mv(direction), expected @ direction)
    assert jnp.allclose(tangent.mv(direction), expected @ direction)
    assert jnp.allclose(adjoint_setup.mv(covector), expected.T @ covector)


def test_real_scaling_supports_complex_physical_states_and_has_content_identity() -> None:
    space = la.ArraySpace((2,), dtype=jnp.complex128)
    target = jnp.asarray([1.0 + 2.0j, -3.0 + 0.5j], dtype=jnp.complex128)
    initial = jnp.zeros((2,), dtype=jnp.complex128)
    scaling = nl.NonlinearScaling(
        jnp.asarray([2.0, 3.0], dtype=jnp.float64),
        jnp.asarray([4.0, 5.0], dtype=jnp.float64),
    )
    changed = nl.NonlinearScaling(
        jnp.asarray([2.0, 6.0], dtype=jnp.float64),
        jnp.asarray([4.0, 5.0], dtype=jnp.float64),
    )
    transformed = nl.scale_root(
        nl.NonlinearSystemProblem(
            lambda state, expected: state - expected,
            state_space=space,
            residual_space=space,
            problem_id="complex-scaled-root",
        ),
        initial,
        policy=nl.NonlinearScalingPolicy("explicit", explicit=scaling),
        args=target,
    )

    result = nl.root(
        transformed,
        initial,
        args=target,
        termination=nl.NonlinearTermination(
            absolute_residual=1e-11,
            relative_residual=1e-11,
            maximum_steps=4,
        ),
    )

    assert scaling.scaling_id != changed.scaling_id
    assert jnp.issubdtype(scaling.state_scale.dtype, jnp.floating)
    assert jnp.issubdtype(scaling.residual_scale.dtype, jnp.floating)
    assert bool(result.successful)
    assert jnp.issubdtype(result.state.dtype, jnp.complexfloating)
    assert jnp.allclose(result.state, target, rtol=1e-9, atol=1e-10)
    assert jnp.allclose(result.residual, 0.0, atol=1e-10)


def test_scaled_root_rejects_unsupported_physical_pairings() -> None:
    space = la.ArraySpace((2,), dtype=jnp.float64, pairing=_DensePairing())
    problem = nl.NonlinearSystemProblem(
        lambda state, args: state - 1.0,
        state_space=space,
        residual_space=space,
    )

    with pytest.raises(TypeError, match="Euclidean or coordinate-diagonal"):
        nl.scale_root(
            problem,
            jnp.zeros((2,), dtype=jnp.float64),
            policy=nl.NonlinearScalingPolicy(
                "explicit",
                explicit=nl.NonlinearScaling(
                    jnp.ones((2,), dtype=jnp.float64),
                    jnp.ones((2,), dtype=jnp.float64),
                ),
            ),
        )


def test_nonlinear_gmres_rejects_a_harmful_affine_combination_and_restarts() -> None:
    def residual(state: Any, args: Any) -> Any:
        del args
        return 1.0 - 0.1 * (state - 1.0) + 10.0 * jnp.maximum(state - 2.0, 0.0) ** 2

    method = nl.NonlinearGMRES(
        nl.FunctionNonlinearUpdate(lambda state, args: state + 1.0),
        history=2,
        safeguard_factor=1.0,
    )
    result = method.solve(
        nl.NonlinearSystemProblem(residual, problem_id="harmful-secant"),
        jnp.asarray([0.0]),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=2,
        ),
    )

    assert jnp.allclose(result.state, jnp.asarray([2.0]))
    assert jnp.allclose(result.residual, jnp.asarray([0.9]))
    assert int(result.diagnostics.accepted_steps) == 2
    assert int(result.diagnostics.rejected_steps) == 1
    assert int(result.diagnostics.acceleration_restarts) == 1
    assert method.capabilities.nonlinear_preconditioning


def _nonlinear_fas_hierarchy() -> Any:
    fine_space = la.ArraySpace((4,), dtype=jnp.float64)
    middle_space = la.ArraySpace((2,), dtype=jnp.float64)
    coarse_space = la.ArraySpace((1,), dtype=jnp.float64)

    def operator(state: Any, args: Any) -> Any:
        del args
        return state**2

    def smoother(state: Any, right_hand_side: Any, args: Any) -> Any:
        del args
        return 0.5 * (state + right_hand_side / state)

    def restrict(value: Any) -> Any:
        return jnp.mean(value.reshape((-1, 2)), axis=1)

    def prolong(value: Any) -> Any:
        return jnp.repeat(value, 2)

    fine = nl.FASLevel(
        operator,
        smoother,
        state_space=fine_space,
        residual_space=fine_space,
        restrict_state=restrict,
        restrict_residual=restrict,
        prolong_correction=prolong,
        level_id="fine-square",
    )
    middle = nl.FASLevel(
        operator,
        smoother,
        state_space=middle_space,
        residual_space=middle_space,
        restrict_state=restrict,
        restrict_residual=restrict,
        prolong_correction=prolong,
        level_id="middle-square",
    )
    coarse = nl.FASLevel(
        operator,
        smoother,
        state_space=coarse_space,
        residual_space=coarse_space,
        level_id="coarse-square",
    )
    return nl.FASHierarchy(
        (fine, middle, coarse),
        lambda state, right_hand_side, args: jnp.sqrt(right_hand_side),
        hierarchy_id="square-fas",
        numeric_refreshes=3,
    )


def test_fas_cycles_reduce_a_nonlinear_residual_across_levels() -> None:
    for kind, coarse_solves, level_visits in (
        ("v", 1, (1, 1, 1)),
        ("w", 4, (1, 2, 4)),
        ("f", 3, (1, 2, 3)),
    ):
        hierarchy = _nonlinear_fas_hierarchy()
        result = nl.fas_cycle(
            hierarchy,
            jnp.full((4,), 0.5),
            right_hand_side=jnp.ones((4,)),
            policy=nl.FASCyclePolicy(kind),
        )

        assert bool(result.successful)
        assert float(result.diagnostics.final_residual_norm) < float(
            result.diagnostics.initial_residual_norm
        )
        assert jnp.allclose(result.state, jnp.ones((4,)))
        assert int(result.diagnostics.coarse_solves) == coarse_solves
        assert jnp.array_equal(result.diagnostics.level_visits, jnp.asarray(level_visits))
        assert result.provenance.problem_id == "square-fas"
        assert int(hierarchy.numeric_refreshes) == 3


def test_vi_certificate_separates_feasibility_from_complementarity() -> None:
    problem = nl.VariationalInequalityProblem(
        lambda state, args: -jnp.ones_like(state),
        nl.Bounds(0.0, 1.0),
        problem_id="upper-bound-vi",
    )
    feasible_but_wrong = nl.complementarity_certificate(problem, jnp.asarray([0.5]))
    complementary = nl.complementarity_certificate(problem, jnp.asarray([1.0]))
    solved = nl.SemismoothNewton(
        formulation="fischer-burmeister",
        certification_tolerance=1e-7,
    ).solve(
        problem,
        jnp.asarray([0.5]),
        termination=nl.NonlinearTermination(
            absolute_residual=1e-9,
            relative_residual=1e-9,
            maximum_steps=20,
        ),
    )

    assert bool(feasible_but_wrong.feasible)
    assert not bool(feasible_but_wrong.complementary)
    assert not bool(feasible_but_wrong.certified)
    assert float(feasible_but_wrong.natural_residual_norm) > 0.0
    assert float(feasible_but_wrong.fischer_burmeister_norm) > 0.0
    assert int(feasible_but_wrong.free) == 1
    assert bool(complementary.certified)
    assert int(complementary.upper_active) == 1
    assert jnp.allclose(complementary.fischer_burmeister_norm, 0.0)
    assert bool(solved.successful)
    assert bool(solved.certificate.certified)
    assert int(solved.certificate.upper_active) == 1
    assert jnp.allclose(solved.state, jnp.asarray([1.0]))
    assert int(solved.diagnostics.iterations) > 0


def test_fischer_burmeister_residual_is_finite_for_unbounded_variables() -> None:
    problem = nl.VariationalInequalityProblem(
        lambda state, args: state - 1.0,
        nl.Bounds(),
    )
    state = jnp.asarray([0.25])
    residual, tangent = jax.jvp(
        problem.fischer_burmeister_residual,
        (state,),
        (jnp.ones_like(state),),
    )

    assert jnp.allclose(residual, state - 1.0)
    assert jnp.allclose(tangent, jnp.ones_like(state))
    assert jnp.all(jnp.isfinite(tangent))


def test_fischer_burmeister_map_vanishes_exactly_on_box_complementarity() -> None:
    # Entries: box [0, 1], box [0, 1], unbounded, fixed at 0.5, lower bound 0.
    bounds = nl.Bounds(
        jnp.asarray([0.0, 0.0, -jnp.inf, 0.5, 0.0], dtype=jnp.float64),
        jnp.asarray([1.0, 1.0, jnp.inf, 0.5, jnp.inf], dtype=jnp.float64),
    )
    complementary = nl.fischer_burmeister_map(
        jnp.asarray([0.0, 1.0, 0.3, 0.5, 0.4], dtype=jnp.float64),
        jnp.asarray([2.0, -3.0, 0.0, 7.0, 0.0], dtype=jnp.float64),
        bounds,
    )
    violated = nl.fischer_burmeister_map(
        jnp.asarray([0.5, 1.0, 0.3, 0.7, 0.0], dtype=jnp.float64),
        jnp.asarray([2.0, 3.0, -1.5, 0.0, -1.0], dtype=jnp.float64),
        bounds,
        derivative_policy=nl.GeneralizedDerivativePolicy(),
    )

    assert jnp.array_equal(complementary, jnp.zeros((5,), dtype=jnp.float64))
    assert float(violated[0]) != 0.0
    assert float(violated[1]) != 0.0
    assert float(violated[2]) == -1.5
    assert jnp.allclose(violated[3], 0.2)
    assert float(violated[4]) == 2.0
    with pytest.raises(TypeError, match="derivative_policy"):
        nl.fischer_burmeister_map(
            jnp.zeros((1,), dtype=jnp.float64),
            jnp.zeros((1,), dtype=jnp.float64),
            nl.Bounds(),
            derivative_policy=1.0,  # ty: ignore[invalid-argument-type]
        )


def test_semismooth_solver_cannot_report_false_success_from_a_loose_tolerance() -> None:
    problem = nl.VariationalInequalityProblem(
        lambda state, args: -jnp.ones_like(state),
        nl.Bounds(0.0, 1.0),
    )
    result = nl.SemismoothNewton(
        formulation="fischer-burmeister",
        certification_tolerance=1e-8,
    ).solve(
        problem,
        jnp.asarray([0.5]),
        termination=nl.NonlinearTermination(
            absolute_residual=10.0,
            relative_residual=0.0,
            maximum_steps=1,
            maximum_evaluations=1,
        ),
    )

    assert bool(result.certificate.feasible)
    assert not bool(result.certificate.complementary)
    assert not bool(result.successful)
    assert int(result.status) == int(nl.NonlinearStatus.RESIDUAL_STAGNATION)
    assert result.provenance.problem_id.endswith("/fischer-burmeister")


def test_generalized_derivative_policy_requires_a_clarke_unit_vector() -> None:
    with pytest.raises(ValueError, match="Clarke unit ball"):
        nl.GeneralizedDerivativePolicy(origin_coefficient=0.8)


def test_newton_globalization_reports_finite_domain_rejections() -> None:
    for globalization in ("line-search", "trust-region"):
        problem = nl.NonlinearSystemProblem(
            lambda state, args: state - 2.0,
            validity=lambda state, residual, auxiliary, args: jnp.all(state <= 0.0),
            problem_id=f"{globalization}-domain",
        )
        if globalization == "line-search":
            method = nl.NewtonKrylov(line_search=nl.RootLineSearch(maximum_steps=3))
        else:
            method = nl.NewtonTrustRegion(
                trust_region=nl.RootTrustRegion(maximum_attempts=3)
            )

        result = method.solve(
            problem,
            jnp.asarray([0.0]),
            termination=nl.NonlinearTermination(maximum_steps=2),
        )

        assert int(result.status) == int(nl.NonlinearStatus.RECOVERABLE_DOMAIN_FAILURE)
        assert int(result.diagnostics.domain_failures) == 3
        assert int(result.diagnostics.nonfinite_trials) == 0
        assert int(result.diagnostics.rejected_steps) == 1
        assert jnp.allclose(result.state, jnp.asarray([0.0]))
        assert jnp.all(jnp.isfinite(result.residual))


def test_newton_rejects_a_finite_but_invalid_initial_state_using_auxiliary_data() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, args: (jnp.zeros_like(state), state < 0.0),
        has_aux=True,
        validity=lambda state, residual, auxiliary, args: jnp.all(auxiliary),
        problem_id="auxiliary-domain",
    )
    result = nl.NewtonKrylov().solve(
        problem,
        jnp.asarray([0.5]),
        termination=nl.NonlinearTermination(maximum_steps=2),
    )

    assert int(result.status) == int(nl.NonlinearStatus.UNRECOVERABLE_DOMAIN_FAILURE)
    assert int(result.diagnostics.iterations) == 0
    assert int(result.diagnostics.domain_failures) == 1
    assert jnp.allclose(result.state, jnp.asarray([0.5]))


def test_newton_keeps_nonfinite_trials_distinct_from_domain_rejections() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, args: jnp.where(state > 0.0, jnp.asarray(jnp.nan), state - 2.0),
        validity=lambda state, residual, auxiliary, args: jnp.asarray(True),
        problem_id="nonfinite-trials",
    )
    result = nl.NewtonKrylov(line_search=nl.RootLineSearch(maximum_steps=3)).solve(
        problem,
        jnp.asarray([0.0]),
        termination=nl.NonlinearTermination(maximum_steps=2),
    )

    assert int(result.status) == int(nl.NonlinearStatus.NONFINITE_EVALUATION)
    assert int(result.diagnostics.domain_failures) == 0
    assert int(result.diagnostics.nonfinite_trials) == 3


def test_projected_vi_caps_each_inner_linear_solve_by_remaining_budget() -> None:
    matrix = jnp.diag(jnp.asarray([1.0, 2.0, 4.0, 8.0]))
    target = jnp.ones(4)
    problem = nl.VariationalInequalityProblem(
        lambda state, args: matrix @ state - target,
        nl.Bounds(0.0, 10.0),
    )
    method = nl.SemismoothNewton(
        feasibility="preserve-box",
        newton=nl.NewtonKrylov(
            linear_policy=la.LinearSolvePolicy(
                la.GMRES(restart=4),
                tolerance=la.TolerancePolicy(
                    relative=0.0,
                    absolute=0.0,
                    max_steps=4,
                ),
            )
        ),
    )
    result = method.solve(
        problem,
        jnp.full(4, 0.5),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            maximum_steps=4,
            maximum_evaluations=10,
            maximum_linear_iterations=1,
        ),
    )

    assert int(result.diagnostics.linear_iterations) <= 1
    assert int(result.status) == int(nl.NonlinearStatus.MAXIMUM_LINEAR_ITERATIONS_REACHED)
