#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX unit tests for equilibration and composable iterative refinement."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax import config as pxconfig


pytestmark = pytest.mark.strict_jax

la = phx.linalg


def _positive_definite_properties() -> la.OperatorProperties:
    return la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
            "positive_semidefinite": "construction",
        },
    )


def _status_policy(
    equilibration: la.EquilibrationPolicy | None,
    *,
    max_steps: int = 4,
) -> la.LinearSolvePolicy:
    return la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.DenseLU(),
                failure=la.FailurePolicy("status"),
            ),
            equilibration=equilibration,
        ),
        tolerance=la.TolerancePolicy(
            relative=2e-8,
            absolute=1e-12,
            max_steps=max_steps,
        ),
        failure=la.FailurePolicy("status"),
    )


def _sparse_operator_from_dense(
    dense: np.ndarray,
    *,
    properties: la.OperatorProperties | None = None,
    operator_id: str | None = None,
) -> phx.sparse.SparseCoordinateOperator:
    n = dense.shape[0]
    dense_jax = jnp.asarray(dense, dtype=jnp.dtype(dense.dtype))
    space = la.ArraySpace((n,), dtype=dense_jax.dtype)
    rows, cols = np.nonzero(dense)
    relation = phx.sparse.EdgeRelation(
        jnp.asarray(cols, dtype=jnp.int32),
        jnp.asarray(rows, dtype=jnp.int32),
        source_size=n,
        target_size=n,
    )
    return phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray(dense[rows, cols], dtype=dense_jax.dtype),
        source=space,
        target=space,
        properties=properties,
        operator_id=operator_id,
    )


def _retained_array_bytes(tree: object) -> int:
    return sum(
        leaf.nbytes
        for leaf in jax.tree.leaves(eqx.filter(tree, eqx.is_array))
        if isinstance(leaf, jax.Array)
    )


# ---------------------------------------------------------------------------
# 1. Two-sided scaled operator contract
# ---------------------------------------------------------------------------


def test_two_sided_scaled_operator_actions_and_congruence() -> None:
    matrix_np = np.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    left_np = np.asarray([2.0, 0.5], dtype=np.float64)
    right_np = np.asarray([0.25, 3.0], dtype=np.float64)
    vector_np = np.asarray([1.0, -2.0], dtype=np.float64)
    scaled_np = left_np[:, None] * matrix_np * right_np[None, :]
    congruence_np = left_np[:, None] * matrix_np * left_np[None, :]

    base = la.DenseLinearOperator(
        jnp.asarray(matrix_np, dtype=jnp.float64),
        properties=_positive_definite_properties(),
    )
    left = jnp.asarray(left_np, dtype=jnp.float64)
    right = jnp.asarray(right_np, dtype=jnp.float64)
    vector = jnp.asarray(vector_np, dtype=jnp.float64)

    transformed = la.TwoSidedScaledLinearOperator(base, left, right)
    np.testing.assert_allclose(np.asarray(transformed.mv(vector)), scaled_np @ vector_np)
    np.testing.assert_allclose(
        np.asarray(transformed.transpose_mv(vector)),
        scaled_np.T @ vector_np,
    )
    np.testing.assert_allclose(
        np.asarray(transformed.adjoint_mv(vector)),
        scaled_np.T @ vector_np,
    )
    np.testing.assert_allclose(
        np.asarray(la.assemble_diagonal(transformed)),
        np.diag(scaled_np),
    )
    assert not transformed.properties.certifies("self_adjoint")
    cost = la.estimate_operator_action_cost(transformed)
    assert cost.exact
    assert cost.operation_class == "two-sided-scaled-action"

    congruence = la.TwoSidedScaledLinearOperator(base, left, congruence=True)
    assert congruence.properties.certifies("self_adjoint")
    assert congruence.properties.certifies("positive_definite")
    np.testing.assert_allclose(
        np.asarray(la.materialize(congruence, la.MaterializationPolicy(max_entries=4))),
        congruence_np,
    )


# ---------------------------------------------------------------------------
# 2. Dense, matrix-free, and nullspace equilibration contracts
# ---------------------------------------------------------------------------


def test_ruiz_equilibration_condition_reduction_batched_rhs_jit_and_refresh() -> None:
    matrix_np = np.asarray([[1e-6, 2e-3], [3e2, 4e6]], dtype=np.float64)
    rhs_np = np.asarray([[1.0, 2.0], [2.0, -1.0]], dtype=np.float64)
    expected_np = np.linalg.solve(matrix_np, rhs_np)

    operator = la.DenseLinearOperator(
        jnp.asarray(matrix_np, dtype=jnp.float64),
        operator_id="ill-scaled-system",
    )
    problem = la.LinearSystem(operator, problem_id="ill-scaled-problem")
    policy = _status_policy(
        la.EquilibrationPolicy(
            "ruiz",
            max_steps=12,
            tolerance=5e-2,
            diagnose_condition=True,
        )
    )
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    layout = la.RHSLayout((2,))

    solve_plan = la.plan(problem, policy, rhs_layout=layout)
    prepared = la.prepare(problem, solve_plan)
    result = la.solve(prepared, rhs, rhs_layout=layout)
    compiled = jax.jit(lambda b: la.solve(prepared, b, rhs_layout=layout))(rhs)

    assert result.refinement is not None
    assert bool(jnp.isfinite(result.refinement.condition_before))
    assert bool(jnp.isfinite(result.refinement.condition_after))
    assert float(result.refinement.condition_after) < float(
        result.refinement.condition_before
    )
    assert float(result.refinement.equilibration_row_spread) < 1.1
    assert float(result.refinement.equilibration_column_spread) < 1.1
    assert bool(jnp.all(result.successful))
    assert bool(jnp.all(result.status == int(la.LinearSolveStatus.SUCCESS)))
    assert bool(
        jnp.all(
            result.diagnostics.residual_norm <= result.refinement.initial_residual_norm
        )
    )
    np.testing.assert_allclose(
        np.asarray(result.value), expected_np, rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(compiled.value),
        expected_np,
        rtol=1e-9,
        atol=1e-9,
    )
    assert result.provenance.plan_id == solve_plan.plan_id

    updated_matrix_np = np.asarray([[2e-6, 1e-3], [5e2, 3e6]], dtype=np.float64)
    updated_expected_np = np.linalg.solve(updated_matrix_np, rhs_np)
    updated_problem = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(updated_matrix_np, dtype=jnp.float64),
            operator_id="ill-scaled-system",
        ),
        problem_id="ill-scaled-problem",
    )
    refreshed = la.refresh(prepared, updated_problem)
    refreshed_result = la.solve(refreshed, rhs, rhs_layout=layout)

    assert refreshed.plan.plan_id == prepared.plan.plan_id
    assert int(refreshed.numeric_version) == 1
    assert int(refreshed_result.provenance.operator_numeric_version) == 1
    assert refreshed_result.refinement is not None
    assert float(refreshed_result.refinement.condition_after) < float(
        refreshed_result.refinement.condition_before
    )
    assert bool(jnp.all(refreshed_result.successful))
    np.testing.assert_allclose(
        np.asarray(refreshed_result.value),
        updated_expected_np,
        rtol=1e-9,
        atol=1e-9,
    )


def test_symmetric_ruiz_equilibration_preserves_spd_congruence_for_pcg() -> None:
    matrix_np = np.asarray([[1e-6, 1e-3], [1e-3, 2e3]], dtype=np.float64)
    rhs_np = np.asarray([1.0, 2.0], dtype=np.float64)
    expected_np = np.linalg.solve(matrix_np, rhs_np)

    operator = la.DenseLinearOperator(
        jnp.asarray(matrix_np, dtype=jnp.float64),
        properties=_positive_definite_properties(),
    )
    problem = la.LinearSystem(operator)
    inner_pcg = la.LinearSolvePolicy(
        la.PCG(),
        tolerance=la.TolerancePolicy(relative=1e-12, max_steps=10),
        failure=la.FailurePolicy("status"),
    )

    # Fault adequacy: unsymmetric Ruiz drops SPD certification so inner PCG refuses it.
    unsymmetric_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            inner_pcg,
            equilibration=la.EquilibrationPolicy("ruiz", max_steps=10),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, max_steps=4),
        failure=la.FailurePolicy("status"),
    )
    with pytest.raises(ValueError, match="positive definiteness"):
        la.plan(problem, unsymmetric_policy)

    # Symmetric Ruiz preserves SPD congruence, so inner PCG is admitted and converges.
    symmetric_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            inner_pcg,
            equilibration=la.EquilibrationPolicy("symmetric-ruiz", max_steps=10),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, max_steps=4),
        failure=la.FailurePolicy("status"),
    )
    prepared = la.prepare(problem, symmetric_policy)
    result = la.solve(prepared, jnp.asarray(rhs_np, dtype=jnp.float64))

    assert bool(result.successful)
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert result.refinement is not None
    assert int(result.refinement.child_iterations) >= 1
    np.testing.assert_allclose(
        float(result.refinement.equilibration_row_spread),
        float(result.refinement.equilibration_column_spread),
        rtol=1e-12,
        atol=1e-12,
    )
    assert float(result.refinement.equilibration_row_spread) < 1.1
    np.testing.assert_allclose(
        np.asarray(result.value),
        expected_np,
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize(
    "equilibration",
    [
        la.EquilibrationPolicy("none"),
        la.EquilibrationPolicy(
            "explicit",
            left_scale=jnp.asarray([0.25, 0.5], dtype=jnp.float64),
            right_scale=jnp.asarray([2.0, 0.5], dtype=jnp.float64),
        ),
    ],
    ids=["none", "explicit"],
)
def test_none_and_explicit_equilibration_on_matrix_free_operator(
    equilibration: la.EquilibrationPolicy,
) -> None:
    matrix_np = np.asarray([[4.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    rhs_np = np.asarray([1.0, -2.0], dtype=np.float64)
    expected_np = np.linalg.solve(matrix_np, rhs_np)

    matrix = jnp.asarray(matrix_np, dtype=jnp.float64)
    space = la.ArraySpace((2,), dtype=jnp.float64)
    operator = la.FunctionLinearOperator(
        lambda value: matrix @ value,
        source=space,
        target=space,
        transpose_action=lambda value: matrix.T @ value,
    )
    problem = la.LinearSystem(operator)
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.GMRES(),
                tolerance=la.TolerancePolicy(relative=1e-12, max_steps=10),
                failure=la.FailurePolicy("status"),
            ),
            equilibration=equilibration,
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, max_steps=4),
        failure=la.FailurePolicy("status"),
    )

    solve_plan = la.plan(problem, policy)
    prepared = la.prepare(problem, solve_plan)
    result = la.solve(prepared, jnp.asarray(rhs_np, dtype=jnp.float64))

    assert solve_plan.candidates[-1].additional_matrix_bytes == 0
    assert result.refinement is not None
    assert bool(jnp.isnan(result.refinement.condition_before))
    assert bool(jnp.isnan(result.refinement.condition_after))
    assert int(result.refinement.child_iterations) >= 1
    assert int(result.refinement.child_matvec_count) >= 1
    assert bool(result.successful)
    np.testing.assert_allclose(
        np.asarray(result.value),
        expected_np,
        rtol=1e-10,
        atol=1e-11,
    )


def test_equilibration_transforms_and_preserves_declared_nullspace() -> None:
    matrix_np = np.asarray([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    compatible_rhs_np = np.asarray([1.0, -1.0], dtype=np.float64)
    expected_min_norm_np = np.asarray([0.5, -0.5], dtype=np.float64)

    space = la.ArraySpace((2,), dtype=jnp.float64)
    operator = la.DenseLinearOperator(
        jnp.asarray(matrix_np, dtype=jnp.float64),
        source=space,
        target=space,
        operator_id="equilibrated-singular-laplacian",
    )
    kernel = la.LinearSubspace(space, jnp.ones((2, 1), dtype=jnp.float64))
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
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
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
                left_scale=jnp.asarray([2.0, 0.5], dtype=jnp.float64),
                right_scale=jnp.asarray([0.25, 3.0], dtype=jnp.float64),
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=1e-12, max_steps=1),
        failure=la.FailurePolicy("status"),
    )
    prepared = la.prepare(problem, policy)
    result = la.solve(prepared, jnp.asarray(compatible_rhs_np, dtype=jnp.float64))

    assert bool(result.successful)
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert float(result.diagnostics.compatibility_residual) <= 1e-12
    assert float(result.diagnostics.gauge_residual) <= 1e-10
    np.testing.assert_allclose(
        matrix_np @ np.asarray(result.value),
        compatible_rhs_np,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        np.asarray(result.value),
        expected_min_norm_np,
        rtol=1e-10,
        atol=1e-10,
    )

    # Incompatible RHS lying in the left kernel is refused under compatibility="error".
    with pytest.raises(eqx.EquinoxRuntimeError, match="incompatible"):
        la.solve(prepared, jnp.asarray([1.0, 1.0], dtype=jnp.float64))


def test_equilibration_refuses_exceeding_materialization_budget() -> None:
    matrix = jnp.eye(3, dtype=jnp.float64)
    space = la.ArraySpace((3,), dtype=jnp.float64)
    matrix_free = la.FunctionLinearOperator(
        lambda value: matrix @ value,
        source=space,
        target=space,
        transpose_action=lambda value: matrix.T @ value,
    )
    with pytest.raises(ValueError, match="exceeds max_entries"):
        la.plan(
            la.LinearSystem(matrix_free),
            _status_policy(
                la.EquilibrationPolicy(
                    "ruiz",
                    materialization=la.MaterializationPolicy(max_entries=1),
                )
            ),
        )


def test_equilibration_refuses_exceeding_workspace_resource_budget() -> None:
    problem = la.LinearSystem(la.DenseLinearOperator(jnp.eye(3, dtype=jnp.float64)))
    tight_resources = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status")),
            equilibration=la.EquilibrationPolicy("ruiz"),
        ),
        resources=la.SolveResourcePolicy(workspace_bytes=1),
    )
    with pytest.raises(ValueError, match="workspace"):
        la.plan(problem, tight_resources)


def test_iterative_refinement_one_shot_has_exact_mathematical_derivative() -> None:
    rhs_np = np.asarray([1.0, -2.0], dtype=np.float64)
    diagonal_np = np.asarray([3.0, 4.0], dtype=np.float64)
    off_diagonal_np = np.asarray([[0.0, 0.25], [0.5, 0.0]], dtype=np.float64)

    # Independent analytical gradient of f(d) = 1^T A(d)^{-1} b:
    # df/dd_i = -v_i * x_i where A x = b and A^T v = 1.
    matrix_np = np.diag(diagonal_np) + off_diagonal_np
    primal_np = np.linalg.solve(matrix_np, rhs_np)
    adjoint_np = np.linalg.solve(matrix_np.T, np.ones((2,), dtype=np.float64))
    expected_grad_np = -(adjoint_np * primal_np)

    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    off_diagonal = jnp.asarray(off_diagonal_np, dtype=jnp.float64)
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.DenseLU(),
                failure=la.FailurePolicy("status"),
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=1e-14, max_steps=2),
        differentiation=la.DifferentiationPolicy("mathematical"),
        failure=la.FailurePolicy("status"),
    )

    def refined(diagonal: jax.Array) -> jax.Array:
        matrix = jnp.diag(diagonal) + off_diagonal
        problem = la.LinearSystem(la.DenseLinearOperator(matrix))
        return jnp.sum(la.solve(problem, rhs, policy=policy).value)

    actual = jax.jit(jax.grad(refined))(jnp.asarray(diagonal_np, dtype=jnp.float64))
    np.testing.assert_allclose(
        np.asarray(actual),
        expected_grad_np,
        rtol=1e-10,
        atol=1e-11,
    )


# ---------------------------------------------------------------------------
# 3. Sparse equilibration: symmetric-Jacobi, Ruiz, symmetric-Ruiz
# ---------------------------------------------------------------------------


def _sparse_spd_matrix() -> np.ndarray:
    return np.asarray(
        [
            [1.0e-4, 1.0e-2, 0.0, 0.0],
            [1.0e-2, 4.0, -1.0, 0.0],
            [0.0, -1.0, 2.5e3, 1.0e3],
            [0.0, 0.0, 1.0e3, 1.0e6],
        ],
        dtype=np.float64,
    )


def test_symmetric_jacobi_equilibration_sparse_zero_materialization_jit_and_refresh() -> (
    None
):
    dense_np = _sparse_spd_matrix()
    rhs_np = np.asarray([1.0, -2.0, 3.0, -4.0], dtype=np.float64)
    expected_np = np.linalg.solve(dense_np, rhs_np)

    operator = _sparse_operator_from_dense(
        dense_np,
        properties=_positive_definite_properties(),
        operator_id="sym-jacobi-sparse-spd",
    )
    problem = la.LinearSystem(operator, problem_id="sym-jacobi-problem")
    tight_mat = la.MaterializationPolicy(max_entries=1, max_bytes=8)
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.PCG(),
                tolerance=la.TolerancePolicy(
                    relative=1e-12, absolute=1e-14, max_steps=20
                ),
                failure=la.FailurePolicy("status"),
            ),
            equilibration=la.EquilibrationPolicy(
                "symmetric-jacobi",
                materialization=tight_mat,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=1e-12, max_steps=3),
        failure=la.FailurePolicy("status"),
    )

    solve_plan = la.plan(problem, policy)
    assert solve_plan.candidates[-1].additional_matrix_bytes == 0
    prepared = la.prepare(problem, solve_plan)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    result = la.solve(prepared, rhs)
    compiled = jax.jit(lambda b: la.solve(prepared, b))(rhs)

    assert bool(result.successful)
    assert result.refinement is not None
    assert bool(jnp.isnan(result.refinement.condition_before))
    assert bool(jnp.isnan(result.refinement.condition_after))
    assert int(result.refinement.child_iterations) >= 1
    np.testing.assert_allclose(
        np.asarray(result.value), expected_np, rtol=1e-9, atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(compiled.value),
        expected_np,
        rtol=1e-9,
        atol=1e-9,
    )

    updated_dense_np = dense_np + np.diag(
        np.asarray([1.0e-4, 1.0, 5.0e2, 2.0e5], dtype=np.float64)
    )
    updated_expected_np = np.linalg.solve(updated_dense_np, rhs_np)
    updated_problem = la.LinearSystem(
        _sparse_operator_from_dense(
            updated_dense_np,
            properties=_positive_definite_properties(),
            operator_id="sym-jacobi-sparse-spd",
        ),
        problem_id="sym-jacobi-problem",
    )
    refreshed = la.refresh(prepared, updated_problem)
    assert refreshed.plan.plan_id == prepared.plan.plan_id
    assert int(refreshed.numeric_version) == 1
    refreshed_result = la.solve(refreshed, rhs)
    assert bool(refreshed_result.successful)
    assert int(refreshed_result.provenance.operator_numeric_version) == 1
    np.testing.assert_allclose(
        np.asarray(refreshed_result.value),
        updated_expected_np,
        rtol=1e-9,
        atol=1e-9,
    )


def test_symmetric_jacobi_diagnose_condition_reports_improved_conditioning() -> None:
    dense_np = _sparse_spd_matrix()
    rhs_np = np.asarray([1.0, -2.0, 3.0, -4.0], dtype=np.float64)
    expected_np = np.linalg.solve(dense_np, rhs_np)
    operator = _sparse_operator_from_dense(
        dense_np,
        properties=_positive_definite_properties(),
        operator_id="sym-jacobi-diag-spd",
    )
    problem = la.LinearSystem(operator, problem_id="sym-jacobi-diag-problem")
    diag_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.PCG(),
                tolerance=la.TolerancePolicy(relative=1e-12, max_steps=20),
                failure=la.FailurePolicy("status"),
            ),
            equilibration=la.EquilibrationPolicy(
                "symmetric-jacobi",
                diagnose_condition=True,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, max_steps=3),
        failure=la.FailurePolicy("status"),
    )

    diag_plan = la.plan(problem, diag_policy)
    assert diag_plan.candidates[-1].additional_matrix_bytes > 0
    result = la.solve(problem, jnp.asarray(rhs_np, dtype=jnp.float64), policy=diag_policy)

    assert bool(result.successful)
    assert result.refinement is not None
    assert bool(jnp.isfinite(result.refinement.condition_before))
    assert bool(jnp.isfinite(result.refinement.condition_after))
    assert float(result.refinement.condition_after) < float(
        result.refinement.condition_before
    )
    assert bool(jnp.isfinite(result.refinement.equilibration_row_spread))
    assert bool(jnp.isfinite(result.refinement.equilibration_column_spread))
    np.testing.assert_allclose(
        np.asarray(result.value), expected_np, rtol=1e-9, atol=1e-9
    )


def test_symmetric_jacobi_zero_diagonal_fallback_and_scale_clipping_bounds() -> None:
    matrix_np = np.asarray([[0.0, 1.0], [1.0, 1.0e8]], dtype=np.float64)
    rhs_np = np.asarray([2.0, 3.0], dtype=np.float64)
    expected_np = np.linalg.solve(matrix_np, rhs_np)

    # Zero diagonal entry falls back to scale 1.0, while 1 / sqrt(1e8) = 1e-4
    # is clipped to minimum_scale = 1e-2, producing scaled matrix [[0, 1e-2], [1e-2, 1e4]].
    scale_np = np.asarray([1.0, 1.0e-2], dtype=np.float64)
    expected_scaled_np = scale_np[:, None] * matrix_np * scale_np[None, :]
    expected_cond_after = float(np.linalg.cond(expected_scaled_np))
    expected_row_norms = np.max(np.abs(expected_scaled_np), axis=1)
    expected_spread = float(np.max(expected_row_norms) / np.min(expected_row_norms))

    operator = la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    policy = _status_policy(
        la.EquilibrationPolicy(
            "symmetric-jacobi",
            minimum_scale=1.0e-2,
            maximum_scale=1.0e2,
            diagnose_condition=True,
        )
    )
    result = la.solve(
        la.LinearSystem(operator),
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=policy,
    )

    assert bool(result.successful)
    assert result.refinement is not None
    np.testing.assert_allclose(
        float(result.refinement.equilibration_row_spread),
        expected_spread,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        float(result.refinement.equilibration_column_spread),
        expected_spread,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        float(result.refinement.condition_after),
        expected_cond_after,
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        np.asarray(result.value),
        expected_np,
        rtol=1e-9,
        atol=1e-10,
    )


def test_sparse_ruiz_equilibration_zero_materialization_and_jit() -> None:
    unsym_dense_np = np.asarray(
        [
            [1.0e-5, 2.0e-3, 0.0, 0.0],
            [3.0e-1, 5.0e1, -4.0, 0.0],
            [0.0, 2.0e2, 4.0e3, 1.0e3],
            [0.0, 0.0, 5.0e4, 2.0e6],
        ],
        dtype=np.float64,
    )
    rhs_np = np.asarray([1.0, -2.0, 3.0, -4.0], dtype=np.float64)
    expected_np = np.linalg.solve(unsym_dense_np, rhs_np)

    tight_mat = la.MaterializationPolicy(max_entries=1, max_bytes=8)
    unsym_op = _sparse_operator_from_dense(
        unsym_dense_np,
        operator_id="sparse-ruiz-unsym",
    )
    unsym_problem = la.LinearSystem(unsym_op, problem_id="sparse-ruiz-unsym")
    ruiz_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.GMRES(restart=4),
                tolerance=la.TolerancePolicy(
                    relative=1e-12, absolute=1e-14, max_steps=20
                ),
                failure=la.FailurePolicy("status"),
            ),
            equilibration=la.EquilibrationPolicy(
                "ruiz",
                max_steps=16,
                tolerance=1e-2,
                materialization=tight_mat,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=1e-12, max_steps=4),
        failure=la.FailurePolicy("status"),
    )

    ruiz_plan = la.plan(unsym_problem, ruiz_policy)
    assert ruiz_plan.candidates[-1].additional_matrix_bytes == 0
    ruiz_prepared = la.prepare(unsym_problem, ruiz_plan)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    ruiz_result = la.solve(ruiz_prepared, rhs)
    ruiz_jit = jax.jit(lambda b: la.solve(ruiz_prepared, b))(rhs)

    assert bool(ruiz_result.successful)
    assert ruiz_result.refinement is not None
    assert float(ruiz_result.refinement.equilibration_row_spread) < 1.1
    assert float(ruiz_result.refinement.equilibration_column_spread) < 1.1
    np.testing.assert_allclose(
        np.asarray(ruiz_result.value),
        expected_np,
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        np.asarray(ruiz_jit.value),
        expected_np,
        rtol=1e-9,
        atol=1e-9,
    )


def test_sparse_symmetric_ruiz_equilibration_preserves_spd_zero_materialization() -> None:
    spd_dense_np = _sparse_spd_matrix()
    rhs_np = np.asarray([1.0, -2.0, 3.0, -4.0], dtype=np.float64)
    expected_np = np.linalg.solve(spd_dense_np, rhs_np)

    tight_mat = la.MaterializationPolicy(max_entries=1, max_bytes=8)
    spd_op = _sparse_operator_from_dense(
        spd_dense_np,
        properties=_positive_definite_properties(),
        operator_id="sparse-sym-ruiz-spd",
    )
    spd_problem = la.LinearSystem(spd_op, problem_id="sparse-sym-ruiz-spd")
    sym_ruiz_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.PCG(),
                tolerance=la.TolerancePolicy(
                    relative=1e-12, absolute=1e-14, max_steps=20
                ),
                failure=la.FailurePolicy("status"),
            ),
            equilibration=la.EquilibrationPolicy(
                "symmetric-ruiz",
                max_steps=16,
                tolerance=1e-2,
                materialization=tight_mat,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=1e-12, max_steps=4),
        failure=la.FailurePolicy("status"),
    )

    sym_plan = la.plan(spd_problem, sym_ruiz_policy)
    assert sym_plan.candidates[-1].additional_matrix_bytes == 0
    sym_prepared = la.prepare(spd_problem, sym_plan)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    sym_result = la.solve(sym_prepared, rhs)
    sym_jit = jax.jit(lambda b: la.solve(sym_prepared, b))(rhs)

    assert bool(sym_result.successful)
    assert sym_result.refinement is not None
    np.testing.assert_allclose(
        float(sym_result.refinement.equilibration_row_spread),
        float(sym_result.refinement.equilibration_column_spread),
        rtol=1e-12,
        atol=1e-12,
    )
    assert float(sym_result.refinement.equilibration_row_spread) < 1.1
    assert float(sym_result.refinement.equilibration_column_spread) < 1.1
    np.testing.assert_allclose(
        np.asarray(sym_result.value),
        expected_np,
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        np.asarray(sym_jit.value),
        expected_np,
        rtol=1e-9,
        atol=1e-9,
    )


# ---------------------------------------------------------------------------
# 4. Mixed-precision iterative refinement, escalation, and failure modes
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not bool(pxconfig.x64_enabled()),
    reason="Mixed float64/float32 iterative refinement requires JAX x64.",
)
def test_iterative_refinement_mixed_precision_tier0_convergence_and_factor_stripping() -> (
    None
):
    matrix_np = np.asarray(
        [
            [1.234567890123, 0.345678901234, -0.123456789012],
            [0.456789012345, 1.876543210987, 0.234567890123],
            [-0.210987654321, 0.321098765432, 2.345678901234],
        ],
        dtype=np.float64,
    )
    expected_np = np.asarray(
        [0.1234567890123, -0.9876543210987, 0.5555555555555],
        dtype=np.float64,
    )
    rhs_np = matrix_np @ expected_np
    problem = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )

    stripped_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status")),
            child_dtype=jnp.float32,
            reuse_direct_factors_only=True,
        ),
        tolerance=la.TolerancePolicy(relative=1e-13, absolute=0.0, max_steps=6),
        failure=la.FailurePolicy("status"),
    )
    retained_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status")),
            child_dtype=jnp.float32,
            reuse_direct_factors_only=False,
        ),
        tolerance=la.TolerancePolicy(relative=1e-13, absolute=0.0, max_steps=6),
        failure=la.FailurePolicy("status"),
    )

    prepared_stripped = la.prepare(problem, stripped_policy)
    prepared_retained = la.prepare(problem, retained_policy)
    matrix_f32_bytes = matrix_np.size * jnp.dtype(jnp.float32).itemsize
    assert (
        _retained_array_bytes(prepared_retained)
        - _retained_array_bytes(prepared_stripped)
        >= matrix_f32_bytes
    )

    result = la.solve(prepared_stripped, jnp.asarray(rhs_np, dtype=jnp.float64))
    assert bool(result.successful)
    assert result.refinement is not None
    assert int(result.diagnostics.refinement_steps) >= 1
    assert int(result.refinement.accepted_steps) >= 2
    assert int(result.refinement.active_tier) == 0
    assert int(result.refinement.escalations) == 0
    np.testing.assert_allclose(
        np.asarray(result.value),
        expected_np,
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.skipif(
    not bool(pxconfig.x64_enabled()),
    reason="Mixed float64/float32 iterative refinement requires JAX x64.",
)
def test_iterative_refinement_mixed_precision_gmres_tier1_escalation() -> None:
    matrix_np = np.asarray(
        [
            [1.234567890123, 0.345678901234, -0.123456789012],
            [0.456789012345, 1.876543210987, 0.234567890123],
            [-0.210987654321, 0.321098765432, 2.345678901234],
        ],
        dtype=np.float64,
    )
    expected_np = np.asarray(
        [0.1234567890123, -0.9876543210987, 0.5555555555555],
        dtype=np.float64,
    )
    rhs_np = matrix_np @ expected_np
    problem = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )

    gmres_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status")),
            child_dtype=jnp.float32,
            gmres_fallback=la.GMRES(restart=4),
        ),
        tolerance=la.TolerancePolicy(relative=1e-13, absolute=0.0, max_steps=1),
        failure=la.FailurePolicy("status"),
    )
    gmres_result = la.solve(
        problem,
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=gmres_policy,
    )

    assert bool(gmres_result.successful)
    assert gmres_result.refinement is not None
    assert int(gmres_result.refinement.active_tier) == 1
    assert int(gmres_result.refinement.escalations) == 1
    np.testing.assert_allclose(
        np.asarray(gmres_result.value),
        expected_np,
        rtol=1e-12,
        atol=1e-12,
    )


def _weak_child_problem() -> tuple[la.LinearSystem, np.ndarray, np.ndarray]:
    matrix_np = np.asarray(
        [
            [4.0, 1.0, 0.5],
            [0.25, 3.0, -0.5],
            [-0.5, 0.75, 2.5],
        ],
        dtype=np.float64,
    )
    rhs_np = np.asarray([1.0, -2.0, 0.5], dtype=np.float64)
    expected_np = np.linalg.solve(matrix_np, rhs_np)
    problem = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    return problem, rhs_np, expected_np


def test_iterative_refinement_tier2_fallback_escalation_recovers_solution() -> None:
    problem, rhs_np, expected_np = _weak_child_problem()
    weak_child = la.LinearSolvePolicy(
        la.GMRES(restart=1),
        tolerance=la.TolerancePolicy(relative=1e-12, max_steps=1),
        failure=la.FailurePolicy("status"),
    )
    fallback_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            weak_child,
            acceptance=la.RefinementAcceptancePolicy(dynamic_child_tolerance=False),
            fallback=la.LinearSolvePolicy(
                la.DenseLU(),
                failure=la.FailurePolicy("status"),
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=1),
        failure=la.FailurePolicy("status"),
    )

    result = la.solve(
        problem,
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=fallback_policy,
    )
    assert bool(result.successful)
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert result.refinement is not None
    assert int(result.refinement.active_tier) == 2
    assert int(result.refinement.escalations) == 1
    np.testing.assert_allclose(
        np.asarray(result.value),
        expected_np,
        rtol=1e-11,
        atol=1e-11,
    )


def test_iterative_refinement_without_fallback_reports_maximum_steps_reached() -> None:
    problem, rhs_np, _ = _weak_child_problem()
    weak_child = la.LinearSolvePolicy(
        la.GMRES(restart=1),
        tolerance=la.TolerancePolicy(relative=1e-12, max_steps=1),
        failure=la.FailurePolicy("status"),
    )
    no_fallback = la.LinearSolvePolicy(
        la.IterativeRefinement(
            weak_child,
            acceptance=la.RefinementAcceptancePolicy(dynamic_child_tolerance=False),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=1),
        failure=la.FailurePolicy("status"),
    )

    incomplete = la.solve(
        problem,
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=no_fallback,
    )
    assert not bool(incomplete.successful)
    assert int(incomplete.status) == int(la.LinearSolveStatus.MAXIMUM_STEPS_REACHED)


def test_iterative_refinement_singular_operator_reports_singular_in_status_mode() -> None:
    singular_problem = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=jnp.float64))
    )
    singular_rhs = jnp.asarray([1.0, 2.0], dtype=jnp.float64)

    status_res = la.solve(
        singular_problem,
        singular_rhs,
        policy=_status_policy(None),
    )
    assert not bool(status_res.successful)
    assert int(status_res.status) == int(la.LinearSolveStatus.SINGULAR)


def test_iterative_refinement_singular_operator_raises_in_error_mode() -> None:
    singular_problem = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=jnp.float64))
    )
    singular_rhs = jnp.asarray([1.0, 2.0], dtype=jnp.float64)
    error_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status")),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, max_steps=2),
        failure=la.FailurePolicy("error"),
    )

    with pytest.raises(eqx.EquinoxRuntimeError, match="Linear solve failed"):
        la.solve(singular_problem, singular_rhs, policy=error_policy)


# ---------------------------------------------------------------------------
# 5. Equilibration and refinement validation matrices
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("operator_kind", "mode", "match"),
    [
        ("matrix-free", "symmetric-jacobi", "diagonal assembly"),
        ("complex", "symmetric-jacobi", "real coordinate"),
        ("complex", "symmetric-ruiz", "real coordinate"),
        ("non-diagonal-pairing", "symmetric-jacobi", "diagonal-pairing"),
        ("non-diagonal-pairing", "symmetric-ruiz", "diagonal-pairing"),
    ],
    ids=[
        "sym-jacobi-no-diagonal-assembly",
        "sym-jacobi-complex-operator",
        "sym-ruiz-complex-operator",
        "sym-jacobi-non-diagonal-pairing",
        "sym-ruiz-non-diagonal-pairing",
    ],
)
def test_equilibration_plan_refuses_incompatible_operator(
    operator_kind: str,
    mode: la.EquilibrationMode,
    match: str,
) -> None:
    matrix = jnp.asarray([[4.0, 1.0], [1.0, 3.0]], dtype=jnp.float64)
    space = la.ArraySpace((2,), dtype=jnp.float64)

    if operator_kind == "matrix-free":
        operator: la.AbstractLinearOperator = la.FunctionLinearOperator(
            lambda value: matrix @ value,
            source=space,
            target=space,
            transpose_action=lambda value: matrix.T @ value,
        )
    elif operator_kind == "complex":
        operator = la.DenseLinearOperator(
            jnp.asarray(
                [[4.0 + 0.0j, 1.0j], [-1.0j, 3.0 + 0.0j]],
                dtype=jnp.complex128,
            )
        )
    else:
        metric_np = np.asarray([[2.0, 0.5], [0.5, 2.0]], dtype=np.float64)
        metric_inv = jnp.asarray(np.linalg.inv(metric_np), dtype=jnp.float64)
        metric = la.DenseLinearOperator(
            jnp.asarray(metric_np, dtype=jnp.float64),
            properties=_positive_definite_properties(),
        )
        non_diag_space = la.ArraySpace(
            (2,),
            dtype=jnp.float64,
            pairing=la.OperatorPairing(
                metric,
                inverse_action=lambda value: metric_inv @ value,
            ),
        )
        operator = la.DenseLinearOperator(
            matrix,
            source=non_diag_space,
            target=non_diag_space,
        )

    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.GMRES()),
            equilibration=la.EquilibrationPolicy(mode),
        )
    )
    with pytest.raises(ValueError, match=match):
        la.plan(la.LinearSystem(operator), policy)


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (
            lambda: la.EquilibrationPolicy(
                "symmetric-jacobi",
                left_scale=jnp.ones((2,), dtype=jnp.float64),
                right_scale=jnp.ones((2,), dtype=jnp.float64),
            ),
            "only valid for explicit",
        ),
        (
            lambda: la.EquilibrationPolicy("explicit"),
            "requires both scaling arrays",
        ),
        (
            lambda: la.EquilibrationPolicy("ruiz", max_steps=0),
            "max_steps must be positive",
        ),
        (
            lambda: la.EquilibrationPolicy("ruiz", tolerance=0.0),
            "tolerance must be finite and positive",
        ),
        (
            lambda: la.EquilibrationPolicy("ruiz", minimum_scale=10.0, maximum_scale=1.0),
            "Scale bounds",
        ),
    ],
    ids=[
        "scales-for-non-explicit",
        "explicit-missing-scales",
        "non-positive-max-steps",
        "non-positive-tolerance",
        "inverted-scale-bounds",
    ],
)
def test_equilibration_policy_refuses_invalid_configuration(
    factory: Callable[[], la.EquilibrationPolicy],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        factory()


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (
            lambda: la.RefinementAcceptancePolicy(damping=True, on_violation="fallback"),
            "progress_threshold",
        ),
        (
            lambda: la.RefinementAcceptancePolicy(stagnation_steps=0),
            "stagnation_steps",
        ),
    ],
    ids=[
        "damped-fallback-missing-progress-threshold",
        "non-positive-stagnation-steps",
    ],
)
def test_refinement_acceptance_policy_refuses_invalid_configuration(
    factory: Callable[[], la.RefinementAcceptancePolicy],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        factory()
