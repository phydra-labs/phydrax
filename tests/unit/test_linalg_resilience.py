#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import pytest

import phydrax as phx


la = phx.linalg


def _positive_definite_properties() -> Any:
    return la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
            "positive_semidefinite": "construction",
        },
    )


def _status_policy(equilibration: Any, *, refinement_steps: Any = 3) -> Any:
    return la.ResilientSolvePolicy(
        la.LinearSolvePolicy(
            la.DenseLU(),
            failure=la.FailurePolicy("status"),
        ),
        equilibration=equilibration,
        refinement=la.RefinementPolicy(
            max_steps=refinement_steps,
            tolerance=la.TolerancePolicy(relative=2e-8, absolute=1e-12),
        ),
        failure=la.FailurePolicy("status"),
    )


def test_linalg_resilience_scenario_1() -> None:
    matrix = jnp.asarray([[4.0, 1.0], [1.0, 3.0]])
    base = la.DenseLinearOperator(matrix, properties=_positive_definite_properties())
    left = jnp.asarray([2.0, 0.5])
    right = jnp.asarray([0.25, 3.0])
    transformed = la.TwoSidedScaledLinearOperator(base, left, right)
    dense = left[:, None] * matrix * right[None, :]
    vector = jnp.asarray([1.0, -2.0])

    assert jnp.allclose(transformed.mv(vector), dense @ vector)
    assert jnp.allclose(transformed.transpose_mv(vector), dense.T @ vector)
    assert jnp.allclose(transformed.adjoint_mv(vector), dense.T @ vector)
    assert jnp.allclose(la.assemble_diagonal(transformed), jnp.diag(dense))
    assert not transformed.properties.certifies("self_adjoint")
    cost = la.estimate_operator_action_cost(transformed)
    assert cost.exact
    assert cost.operation_class == "two-sided-scaled-action"

    congruence = la.TwoSidedScaledLinearOperator(
        base,
        left,
        congruence=True,
    )
    assert congruence.properties.certifies("self_adjoint")
    assert congruence.properties.certifies("positive_definite")
    assert jnp.allclose(
        la.materialize(congruence, la.MaterializationPolicy(max_entries=4)),
        left[:, None] * matrix * left[None, :],
    )
    matrix = jnp.asarray([[1e-6, 2e-3], [3e2, 4e6]])
    operator = la.DenseLinearOperator(matrix, operator_id="ill-scaled-system")
    problem = la.LinearSystem(operator, problem_id="ill-scaled-problem")
    policy = _status_policy(
        la.EquilibrationPolicy(
            "ruiz",
            max_steps=12,
            tolerance=5e-2,
            diagnose_condition=True,
        )
    )
    plan = la.plan_resilient_solve(problem, policy)
    prepared = la.prepare_resilient_solve(problem, plan)
    rhs = jnp.asarray([[1.0, 2.0], [2.0, -1.0]])
    layout = la.RHSLayout((2,))

    result = la.solve_resilient(prepared, rhs, rhs_layout=layout)
    compiled = jax.jit(la.solve_resilient)(prepared, rhs, rhs_layout=layout)
    expected = jnp.linalg.solve(matrix, rhs)

    assert prepared.transform.converged
    assert prepared.transform.row_spread < 1.1
    assert prepared.transform.column_spread < 1.1
    assert prepared.condition_after < prepared.condition_before
    assert jnp.all(result.successful)
    assert jnp.all(
        result.diagnostics.residual_norm <= result.diagnostics.initial_residual_norm
    )
    assert jnp.allclose(result.value, expected, rtol=1e-9, atol=1e-9)
    assert jnp.allclose(compiled.value, expected, rtol=1e-9, atol=1e-9)
    assert result.provenance.plan_id == plan.plan_id

    updated_matrix = jnp.asarray([[2e-6, 1e-3], [5e2, 3e6]])
    updated_problem = la.LinearSystem(
        la.DenseLinearOperator(updated_matrix, operator_id="ill-scaled-system"),
        problem_id="ill-scaled-problem",
    )
    refreshed = la.refresh_resilient_solve(prepared, updated_problem)
    refreshed_result = la.solve_resilient(refreshed, rhs, rhs_layout=layout)

    assert refreshed.plan.plan_id == prepared.plan.plan_id
    assert refreshed.numeric_version == 1
    assert refreshed.base_prepared.numeric_version == 1
    assert jnp.allclose(
        refreshed_result.value,
        jnp.linalg.solve(updated_matrix, rhs),
        rtol=1e-9,
        atol=1e-9,
    )
    matrix = jnp.asarray([[1e-6, 1e-3], [1e-3, 2e3]])
    operator = la.DenseLinearOperator(
        matrix,
        properties=_positive_definite_properties(),
    )
    problem = la.LinearSystem(operator)
    policy = la.ResilientSolvePolicy(
        la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(relative=1e-12, max_steps=10),
            failure=la.FailurePolicy("status"),
        ),
        equilibration=la.EquilibrationPolicy("symmetric-ruiz", max_steps=10),
        failure=la.FailurePolicy("status"),
    )

    prepared = la.prepare_resilient_solve(problem, policy)
    result = la.solve_resilient(prepared, jnp.asarray([1.0, 2.0]))

    assert prepared.transformed_operator.congruence
    assert prepared.transformed_operator.properties.certifies("self_adjoint")
    assert prepared.transformed_operator.properties.certifies("positive_definite")
    assert prepared.base_prepared.plan.method == "pcg"
    assert result.successful
    assert jnp.allclose(result.value, jnp.linalg.solve(matrix, jnp.asarray([1.0, 2.0])))


def test_linalg_resilience_scenario_2() -> None:
    matrix = jnp.asarray([[4.0, 1.0], [2.0, 3.0]])
    space = la.ArraySpace((2,), dtype=jnp.float64)
    operator = la.FunctionLinearOperator(
        lambda value: matrix @ value,
        source=space,
        target=space,
        transpose_action=lambda value: matrix.T @ value,
    )
    problem = la.LinearSystem(operator)
    policy = la.ResilientSolvePolicy(
        la.LinearSolvePolicy(
            la.GMRES(),
            tolerance=la.TolerancePolicy(relative=1e-12, max_steps=10),
            failure=la.FailurePolicy("status"),
        ),
        equilibration=la.EquilibrationPolicy(
            "explicit",
            left_scale=jnp.asarray([0.25, 0.5]),
            right_scale=jnp.asarray([2.0, 0.5]),
        ),
        failure=la.FailurePolicy("status"),
    )
    rhs = jnp.asarray([1.0, -2.0])

    prepared = la.prepare_resilient_solve(problem, policy)
    result = la.solve_resilient(prepared, rhs)

    assert prepared.plan.cost.materialization_bytes == 0
    assert jnp.isnan(prepared.condition_before)
    assert prepared.base_prepared.plan.backend == "native-krylov"
    assert result.successful
    assert jnp.allclose(result.value, jnp.linalg.solve(matrix, rhs), atol=1e-11)
    space = la.ArraySpace((2,), dtype=jnp.float64)
    matrix = jnp.asarray([[1.0, -1.0], [-1.0, 1.0]])
    operator = la.DenseLinearOperator(
        matrix,
        source=space,
        target=space,
        operator_id="resilient-singular-laplacian",
    )
    kernel = la.LinearSubspace(space, jnp.ones((2, 1)))
    certificate = la.KernelCertificate(
        operator,
        kernel,
        left=kernel,
        complete=True,
    )
    problem = la.LinearSystem(
        operator,
        nullspace_policy=la.NullspacePolicy(
            certificate=certificate,
            compatibility="error",
            gauge="project",
        ),
    )
    left_scale = jnp.asarray([2.0, 0.5])
    right_scale = jnp.asarray([0.25, 3.0])
    policy = la.ResilientSolvePolicy(
        la.LinearSolvePolicy(
            la.FGMRES(restart=2),
            tolerance=la.TolerancePolicy(
                relative=1e-10,
                absolute=1e-12,
                max_steps=8,
            ),
            failure=la.FailurePolicy("status"),
        ),
        equilibration=la.EquilibrationPolicy(
            "explicit",
            left_scale=left_scale,
            right_scale=right_scale,
        ),
        refinement=la.RefinementPolicy(max_steps=0),
        failure=la.FailurePolicy("status"),
    )
    prepared = la.prepare_resilient_solve(problem, policy)
    transformed_policy = prepared.base_prepared.problem.nullspace_policy
    rhs = jnp.asarray([1.0, -1.0])

    assert transformed_policy is not None
    assert transformed_policy.certificate is not None
    assert bool(transformed_policy.certificate.valid)
    assert transformed_policy.certificate.matches(prepared.transformed_operator)
    assert jnp.allclose(
        transformed_policy.right.basis[:, 0],
        kernel.basis[:, 0] / right_scale,
    )
    assert jnp.allclose(
        transformed_policy.left.basis[:, 0],
        kernel.basis[:, 0] / left_scale,
    )
    result = la.solve_resilient(prepared, rhs)
    assert bool(result.successful)
    assert jnp.allclose(matrix @ result.value, rhs, atol=1e-10)
    matrix = jnp.eye(3)
    space = la.ArraySpace((3,), dtype=jnp.float64)
    matrix_free = la.FunctionLinearOperator(
        lambda value: matrix @ value,
        source=space,
        target=space,
        transpose_action=lambda value: matrix.T @ value,
    )
    with pytest.raises(ValueError, match="exceeds max_entries"):
        la.plan_resilient_solve(
            la.LinearSystem(matrix_free),
            _status_policy(
                la.EquilibrationPolicy(
                    "ruiz",
                    materialization=la.MaterializationPolicy(max_entries=1),
                )
            ),
        )
    problem = la.LinearSystem(la.DenseLinearOperator(matrix))
    policy = la.ResilientSolvePolicy(
        la.LinearSolvePolicy(la.DenseLU()),
        equilibration=la.EquilibrationPolicy("ruiz"),
        resources=la.ResilienceResourcePolicy(max_workspace_bytes=1),
    )
    with pytest.raises(ValueError, match="workspace exceeds"):
        la.plan_resilient_solve(problem, policy)


def test_resilient_one_shot_solve_has_the_dense_mathematical_derivative() -> None:
    rhs = jnp.asarray([1.0, -2.0])
    policy = la.ResilientSolvePolicy(
        la.LinearSolvePolicy(
            la.DenseLU(),
            differentiation=la.DifferentiationPolicy("mathematical"),
            failure=la.FailurePolicy("status"),
        ),
        refinement=la.RefinementPolicy(max_steps=0),
        failure=la.FailurePolicy("status"),
    )

    def resilient(diagonal: Any) -> Any:
        matrix = jnp.asarray([[diagonal[0], 0.25], [0.5, diagonal[1]]])
        problem = la.LinearSystem(la.DenseLinearOperator(matrix))
        return jnp.sum(la.solve_resilient(problem, rhs, policy).value)

    def dense(diagonal: Any) -> Any:
        matrix = jnp.asarray([[diagonal[0], 0.25], [0.5, diagonal[1]]])
        return jnp.sum(jnp.linalg.solve(matrix, rhs))

    diagonal = jnp.asarray([3.0, 4.0])
    actual = jax.jit(jax.grad(resilient))(diagonal)
    expected = jax.grad(dense)(diagonal)

    assert jnp.allclose(actual, expected, rtol=1e-10, atol=1e-11)


def test_symmetric_jacobi_equilibration_sparse_congruence_and_zero_materialization() -> (
    None
):
    space = la.ArraySpace((4,), dtype=jnp.float64)
    dense = jnp.asarray(
        [
            [1.0e-4, 1.0e-2, 0.0, 0.0],
            [1.0e-2, 4.0, -1.0, 0.0],
            [0.0, -1.0, 2.5e3, 1.0e3],
            [0.0, 0.0, 1.0e3, 1.0e6],
        ],
        dtype=jnp.float64,
    )
    rows, cols = jnp.nonzero(dense)
    relation = phx.sparse.EdgeRelation(cols, rows, source_size=4, target_size=4)
    operator = phx.sparse.SparseCoordinateOperator(
        relation,
        dense[rows, cols],
        source=space,
        target=space,
        properties=_positive_definite_properties(),
        operator_id="sym-jacobi-sparse-spd",
    )
    problem = la.LinearSystem(operator, problem_id="sym-jacobi-problem")
    tight_mat = la.MaterializationPolicy(max_entries=1, max_bytes=8)
    policy = la.ResilientSolvePolicy(
        la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(relative=1e-12, absolute=1e-14, max_steps=20),
            failure=la.FailurePolicy("status"),
        ),
        equilibration=la.EquilibrationPolicy(
            "symmetric-jacobi",
            materialization=tight_mat,
        ),
        refinement=la.RefinementPolicy(
            max_steps=2,
            tolerance=la.TolerancePolicy(relative=1e-10, absolute=1e-12),
        ),
        failure=la.FailurePolicy("status"),
    )

    plan = la.plan_resilient_solve(problem, policy)
    assert plan.cost.materialization_bytes == 0
    prepared = la.prepare_resilient_solve(problem, plan)
    assert prepared.transformed_operator.congruence
    assert prepared.transformed_operator.properties.certifies("self_adjoint")
    assert prepared.transformed_operator.properties.certifies("positive_definite")
    assert bool(prepared.transform.converged)
    assert int(prepared.transform.steps) == 1
    assert jnp.allclose(prepared.transform.left_scale, prepared.transform.right_scale)
    assert jnp.allclose(
        la.assemble_diagonal(prepared.transformed_operator),
        jnp.ones((4,), dtype=jnp.float64),
    )
    assert jnp.isnan(prepared.condition_before)
    assert jnp.isnan(prepared.condition_after)

    rhs = jnp.asarray([1.0, -2.0, 3.0, -4.0], dtype=jnp.float64)
    result = la.solve_resilient(prepared, rhs)
    compiled = jax.jit(la.solve_resilient)(prepared, rhs)
    expected = jnp.linalg.solve(dense, rhs)
    assert bool(result.successful)
    assert jnp.allclose(result.value, expected, rtol=1e-9, atol=1e-9)
    assert jnp.allclose(compiled.value, expected, rtol=1e-9, atol=1e-9)

    updated_dense = dense + jnp.diag(jnp.asarray([1.0e-4, 1.0, 5.0e2, 2.0e5]))
    updated_problem = la.LinearSystem(
        phx.sparse.SparseCoordinateOperator(
            relation,
            updated_dense[rows, cols],
            source=space,
            target=space,
            properties=_positive_definite_properties(),
            operator_id="sym-jacobi-sparse-spd",
        ),
        problem_id="sym-jacobi-problem",
    )
    refreshed = la.refresh_resilient_solve(prepared, updated_problem)
    assert int(refreshed.numeric_version) == 1
    refreshed_result = la.solve_resilient(refreshed, rhs)
    assert bool(refreshed_result.successful)
    assert jnp.allclose(
        refreshed_result.value,
        jnp.linalg.solve(updated_dense, rhs),
        rtol=1e-9,
        atol=1e-9,
    )

    # diagnose_condition=True reports improved condition number and spreads.
    diag_policy = la.ResilientSolvePolicy(
        la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(relative=1e-12, max_steps=20),
            failure=la.FailurePolicy("status"),
        ),
        equilibration=la.EquilibrationPolicy(
            "symmetric-jacobi",
            diagnose_condition=True,
        ),
        failure=la.FailurePolicy("status"),
    )
    diag_prepared = la.prepare_resilient_solve(problem, diag_policy)
    assert diag_prepared.plan.cost.materialization_bytes > 0
    assert float(diag_prepared.condition_after) < float(diag_prepared.condition_before)
    assert jnp.isfinite(diag_prepared.transform.row_spread)
    assert jnp.isfinite(diag_prepared.transform.column_spread)

    # Zero diagonal entry falls back to scale 1.0 and clipping bounds apply.
    zero_diag = la.DenseLinearOperator(
        jnp.asarray([[0.0, 1.0], [1.0, 1.0e8]], dtype=jnp.float64)
    )
    bounded_prepared = la.prepare_resilient_solve(
        la.LinearSystem(zero_diag),
        _status_policy(
            la.EquilibrationPolicy(
                "symmetric-jacobi",
                minimum_scale=1.0e-2,
                maximum_scale=1.0e2,
            )
        ),
    )
    assert jnp.allclose(
        bounded_prepared.transform.left_scale,
        jnp.asarray([1.0, 1.0e-2], dtype=jnp.float64),
    )


def test_symmetric_jacobi_equilibration_validation_refuses_unsupported_operators() -> (
    None
):
    space = la.ArraySpace((2,), dtype=jnp.float64)
    matrix = jnp.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=jnp.float64)
    matrix_free = la.FunctionLinearOperator(
        lambda value: matrix @ value,
        source=space,
        target=space,
        transpose_action=lambda value: matrix.T @ value,
    )
    sym_jacobi = la.ResilientSolvePolicy(
        la.LinearSolvePolicy(la.GMRES()),
        equilibration=la.EquilibrationPolicy("symmetric-jacobi"),
    )
    with pytest.raises(ValueError, match="diagonal assembly"):
        la.plan_resilient_solve(la.LinearSystem(matrix_free), sym_jacobi)

    complex_op = la.DenseLinearOperator(
        jnp.asarray([[4.0 + 0.0j, 1.0j], [-1.0j, 3.0 + 0.0j]], dtype=jnp.complex128)
    )
    with pytest.raises(ValueError, match="real coordinate"):
        la.plan_resilient_solve(la.LinearSystem(complex_op), sym_jacobi)

    metric = la.DenseLinearOperator(
        jnp.asarray([[2.0, 0.5], [0.5, 2.0]], dtype=jnp.float64),
        properties=_positive_definite_properties(),
    )
    non_diag_space = la.ArraySpace(
        (2,),
        dtype=jnp.float64,
        pairing=la.OperatorPairing(
            metric,
            inverse_action=lambda value: jnp.linalg.solve(metric.matrix, value),
        ),
    )
    non_diag_op = la.DenseLinearOperator(
        matrix, source=non_diag_space, target=non_diag_space
    )
    with pytest.raises(ValueError, match="diagonal-pairing"):
        la.plan_resilient_solve(la.LinearSystem(non_diag_op), sym_jacobi)

    with pytest.raises(ValueError, match="only valid for explicit"):
        la.EquilibrationPolicy(
            "symmetric-jacobi",
            left_scale=jnp.ones((2,)),
            right_scale=jnp.ones((2,)),
        )
