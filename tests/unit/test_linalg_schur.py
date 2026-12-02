#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


la = phx.linalg
eig = la.eigen
# The JAX Schur substrate refuses non-CPU default backends at planning.
cpu_schur = pytest.mark.skipif(
    jax.default_backend() != "cpu", reason="the JAX Schur backend is CPU-only"
)


def _problem(matrix: Any, *, operator_id: Any = "general-schur") -> Any:
    return eig.SchurEigenproblem(
        la.DenseLinearOperator(jnp.asarray(matrix), operator_id=operator_id)
    )


@cpu_schur
def test_complex_schur_reconstructs_nonnormal_operator_and_reports_spectrum() -> None:
    matrix = jnp.asarray(
        [
            [1.0, 8.0, 0.0],
            [-2.0, 1.0, 3.0],
            [0.0, 0.0, 4.0],
        ]
    )
    result = eig.schur_eigensolve(_problem(matrix))

    reconstructed = (
        result.schur_vectors @ result.schur_form @ jnp.conj(result.schur_vectors.T)
    )
    # Characteristic-polynomial coefficients compare eigenvalue multisets without
    # depending on a sort order that rounding can flip for conjugate pairs.
    expected_characteristic = np.poly(np.asarray(jnp.linalg.eigvals(matrix)))
    actual_characteristic = np.poly(np.asarray(result.eigenvalues))

    assert result.status == int(eig.SchurSolveStatus.SUCCESS)
    assert result.successful
    assert jnp.allclose(reconstructed, matrix, rtol=1e-11, atol=1e-12)
    assert np.allclose(
        actual_characteristic, expected_characteristic, rtol=1e-11, atol=1e-12
    )
    assert result.diagnostics.departure_from_normality > 0.5
    assert result.provenance.ordering == "backend Schur order; no eigenvalue reordering"


@cpu_schur
def test_schur_relation_and_column_diagnostics_hold_for_complex_operator() -> None:
    matrix = jnp.asarray(
        [
            [1.0 + 2.0j, 3.0 - 1.0j, 0.5j],
            [0.0, -2.0 + 0.25j, 4.0],
            [1.0j, 0.0, 0.5 - 1.0j],
        ]
    )
    result = eig.schur_eigensolve(_problem(matrix, operator_id="complex-schur"))
    relation = matrix @ result.schur_vectors - result.schur_vectors @ result.schur_form

    assert result.status == int(eig.SchurSolveStatus.SUCCESS)
    assert jnp.allclose(
        result.diagnostics.column_residual_norms,
        jnp.linalg.norm(relation, axis=0),
    )
    assert result.diagnostics.residual_norm == pytest.approx(
        float(jnp.linalg.norm(relation))
    )
    assert result.diagnostics.unitarity_error < 1e-12


@cpu_schur
def test_schur_planning_enforces_materialization_and_resource_budgets() -> None:
    problem = _problem(jnp.eye(4), operator_id="budgeted-schur")
    materialization_policy = eig.SchurSolvePolicy(
        materialization=la.MaterializationPolicy(max_entries=15)
    )
    prepared = eig.prepare_schur_eigensolve
    with pytest.raises(la.LinearCapabilityError, match="exceeding"):
        prepared(problem, materialization_policy)

    resource_policy = eig.SchurSolvePolicy(
        resources=eig.SchurResourcePolicy(preparation_bytes=127)
    )
    with pytest.raises(ValueError, match="preparation estimate"):
        eig.plan_schur_eigensolve(problem, resource_policy)


@cpu_schur
def test_schur_status_reports_an_unsatisfied_zero_tolerance() -> None:
    matrix = jnp.asarray(
        [
            [1.0, 8.0, 0.0],
            [-2.0, 1.0, 3.0],
            [0.0, 0.0, 4.0],
        ]
    )
    policy = eig.SchurSolvePolicy(
        tolerance=eig.SchurTolerancePolicy(relative=0.0, absolute=0.0)
    )
    result = eig.schur_eigensolve(
        _problem(matrix, operator_id="strict-schur"), policy=policy
    )

    assert result.status == int(eig.SchurSolveStatus.RESIDUAL_TOLERANCE_NOT_MET)
    assert not result.successful
    assert not result.diagnostics.converged


@cpu_schur
def test_schur_rejects_nonfinite_inputs_and_incompatible_refreshes() -> None:
    with pytest.raises(ValueError, match="finite"):
        eig.prepare_schur_eigensolve(
            _problem(jnp.asarray([[1.0, jnp.nan], [0.0, 2.0]]), operator_id="nan-schur")
        )

    prepared = eig.prepare_schur_eigensolve(
        _problem(jnp.eye(2), operator_id="first-schur")
    )
    with pytest.raises(ValueError, match="different symbolic"):
        eig.refresh_schur_eigensolve(
            prepared,
            _problem(2.0 * jnp.eye(2), operator_id="second-schur"),
        )


@cpu_schur
def test_defective_jordan_block_preserves_schur_semantics_without_eigenvectors() -> None:
    matrix = jnp.asarray(
        [
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 1.0],
            [0.0, 0.0, 2.0],
        ]
    )
    result = eig.schur_eigensolve(_problem(matrix, operator_id="jordan-schur"))

    assert result.status == int(eig.SchurSolveStatus.SUCCESS)
    assert jnp.allclose(result.eigenvalues, 2.0)
    assert jnp.allclose(result.diagnostics.eigenvalue_separation, 0.0)
    assert result.diagnostics.departure_from_normality > 0.0
    assert result.schur_vectors.shape == (3, 3)


@cpu_schur
def test_prepared_schur_is_jittable_and_refreshes_under_same_symbolic_plan() -> None:
    first_matrix = jnp.asarray([[1.0, 3.0], [-2.0, 4.0]])
    second_matrix = jnp.asarray([[2.0, -1.0], [5.0, 3.0]])
    first_problem = _problem(first_matrix, operator_id="refreshable-schur")
    second_problem = _problem(second_matrix, operator_id="refreshable-schur")
    plan = eig.plan_schur_eigensolve(first_problem)
    prepared = eig.prepare_schur_eigensolve(first_problem, plan)

    compiled = jax.jit(eig.schur_eigensolve)
    first = compiled(prepared)
    refreshed = eig.refresh_schur_eigensolve(prepared, second_problem)
    second = compiled(refreshed)

    assert first.status == int(eig.SchurSolveStatus.SUCCESS)
    assert second.status == int(eig.SchurSolveStatus.SUCCESS)
    assert refreshed.plan.plan_id == prepared.plan.plan_id
    assert refreshed.prepared_id == prepared.prepared_id
    assert refreshed.numeric_version == 1
    assert refreshed.refresh_count == 1
    assert second.provenance.numeric_version == 1
    assert np.allclose(
        np.poly(np.asarray(second.eigenvalues)),
        np.poly(np.asarray(jnp.linalg.eigvals(second_matrix))),
    )
