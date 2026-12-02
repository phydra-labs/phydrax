#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._execution_device import device_platform
from phydrax._jax_config import default_device
from phydrax.linalg._svd_dense import prepare_host_svd


la = phx.linalg
svd = la.svd


@pytest.mark.parametrize("require_full_rank", [False, True])
def test_host_table_svd_uses_canonical_float64_rank_and_status(
    require_full_rank: bool,
) -> None:
    matrix = np.diag(np.asarray([4.0, 2.0, 1e-12], dtype=np.float64))
    policy = la.RankPolicy(relative_cutoff=1e-10, require_full_rank=require_full_rank)
    result = prepare_host_svd(matrix, policy)
    expected = (
        svd.SVDSolveStatus.RANK_DEFICIENT
        if require_full_rank
        else svd.SVDSolveStatus.SUCCESS
    )
    assert int(result.primal_status) == expected
    assert isinstance(result.right_coordinates, np.ndarray)
    assert result.right_coordinates.dtype == np.dtype(np.float64)
    assert not result.right_coordinates.flags.writeable
    rank = svd.require_exact_svd_rank(result.rank_evidence)
    assert isinstance(rank, np.ndarray)
    assert int(rank) == 2
    assert not rank.flags.writeable
    assert float(result.rank_evidence.threshold_lower) == 4e-10
    assert float(result.rank_evidence.threshold_upper) == 4e-10
    assert result.rank_evidence.full_spectrum
    assert bool(result.rank_evidence.deterministic_exact)
    with pytest.raises(TypeError, match="NumPy float64"):
        prepare_host_svd(matrix.astype(np.float32), policy)


def test_nonfinite_host_table_svd_refuses_exact_rank_evidence() -> None:
    result = prepare_host_svd(
        np.asarray([[1.0, np.nan], [0.0, 2.0]], dtype=np.float64), la.RankPolicy()
    )
    assert int(result.primal_status) == svd.SVDSolveStatus.PREPARATION_FAILED
    assert np.all(np.isnan(result.right_coordinates))
    with pytest.raises(ValueError, match="Deterministic exact global"):
        svd.require_exact_svd_rank(result.rank_evidence)


def test_failed_host_table_svd_never_substitutes_an_identity_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scipy.linalg

    def nonconverged(*args: Any, **kwargs: Any) -> Any:
        raise scipy.linalg.LinAlgError("nonconverged")

    monkeypatch.setattr(scipy.linalg, "svd", nonconverged)
    result = prepare_host_svd(np.eye(3, dtype=np.float64), la.RankPolicy())
    assert int(result.primal_status) == svd.SVDSolveStatus.NONFINITE_OUTPUT
    assert np.all(np.isnan(result.right_coordinates))
    assert not bool(result.rank_evidence.available)
    with pytest.raises(ValueError, match="Deterministic exact global"):
        svd.require_exact_svd_rank(result.rank_evidence)


@pytest.mark.parametrize("compiled", (False, True), ids=("eager", "jit"))
def test_default_dense_svd_reconstructs_on_default_platform(compiled: bool) -> None:
    matrix = jnp.asarray([[3.0, 1.0], [0.0, 2.0], [1.0, 0.0]])
    problem = svd.SVDProblem(la.DenseLinearOperator(matrix))
    policy = svd.SVDSolvePolicy(svd.DenseSVD(), count=2)
    prepared = svd.prepare_svd(problem, policy)
    result = jax.jit(svd.svd)(prepared) if compiled else svd.svd(prepared)
    assert bool(result.successful)
    np.testing.assert_allclose(
        result.singular_values, np.linalg.svd(np.asarray(matrix), compute_uv=False)
    )
    np.testing.assert_allclose(
        (result.left_coordinates * result.singular_values)
        @ result.right_coordinates.conj().T,
        matrix,
        atol=1e-12,
    )


def test_cpu_default_dense_svd_retains_plan_identity() -> None:
    with default_device(jax.devices("cpu")[0]):
        problem = svd.SVDProblem(
            la.DenseLinearOperator(jnp.asarray([[3.0, 0.0], [0.0, 2.0]]))
        )
        implicit = svd.plan_svd(problem, svd.SVDSolvePolicy(svd.DenseSVD(), count=2))
        explicit = svd.plan_svd(
            problem,
            svd.SVDSolvePolicy(svd.DenseSVD(algorithm="divide-and-conquer"), count=2),
        )
    assert implicit.plan_id == explicit.plan_id


@pytest.mark.parametrize("preparing", (False, True), ids=("plan", "prepare"))
def test_cuda_refuses_explicit_divide_and_conquer(preparing: bool) -> None:
    if device_platform(jax.devices()[0]) != "cuda":
        pytest.skip("Requires the CUDA backend.")
    matrix = jnp.asarray([[3.0, 0.0], [0.0, 2.0]])
    problem = svd.SVDProblem(la.DenseLinearOperator(matrix))
    policy = svd.SVDSolvePolicy(svd.DenseSVD(algorithm="divide-and-conquer"), count=2)
    action = svd.prepare_svd if preparing else svd.plan_svd
    # Concrete CUDA operands own admission even under a CPU default-device context.
    with default_device(jax.devices("cpu")[0]):
        with pytest.raises(ValueError, match="divide-and-conquer.*platform 'cuda'"):
            action(problem, policy)


class _DensePairing(la.AbstractPairing):
    matrix: jax.Array

    def __init__(self, matrix: Any) -> None:
        self.matrix = jnp.asarray(matrix)
        self.pairing_id = "svd-eligibility-dense-pairing"

    def inner(self, left: Any, right: Any, /) -> Any:
        return jnp.vdot(left, self.matrix @ right)

    def riesz(self, vector: Any, /) -> Any:
        return self.matrix @ vector

    def inverse_riesz(self, covector: Any, /) -> Any:
        return jnp.linalg.solve(self.matrix, covector)


def test_dense_linear_svd_planning_requires_every_materialized_metric() -> None:
    source = la.ArraySpace(
        (2,),
        dtype=jnp.float64,
        pairing=_DensePairing(jnp.asarray([[2.0, 0.25], [0.25, 1.5]])),
    )
    least_squares = la.LeastSquaresProblem(
        la.DenseLinearOperator(
            jnp.asarray([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]]),
            source=source,
        )
    )
    target = la.ArraySpace(
        (2,),
        dtype=jnp.float64,
        pairing=_DensePairing(jnp.asarray([[3.0, 0.5], [0.5, 2.0]])),
    )
    minimum_norm = la.MinimumNormProblem(
        la.DenseLinearOperator(
            jnp.asarray([[1.0, 0.0, 1.0], [0.0, 1.0, -1.0]]),
            target=target,
        )
    )
    policy = la.LinearSolvePolicy(la.DenseSVD())

    with pytest.raises(ValueError, match="metric pairings"):
        la.plan(least_squares, policy)
    with pytest.raises(ValueError, match="metric pairings"):
        la.plan(minimum_norm, policy)


def test_dense_svd_is_jittable_refreshable_and_reports_rank() -> None:
    matrix = jnp.asarray([[3.0, 1.0], [0.0, 2.0], [1.0, 0.0]])
    operator = la.DenseLinearOperator(matrix, operator_id="refreshable-svd")
    problem = svd.SVDProblem(operator, problem_id="svd-problem")
    policy = svd.SVDSolvePolicy(count=2)
    plan = svd.plan_svd(problem, policy)
    prepared = svd.prepare_svd(problem, plan)
    result = svd.svd(prepared)
    compiled = jax.jit(svd.svd)(prepared)

    assert bool(result.successful)
    assert jnp.allclose(
        result.singular_values,
        jnp.linalg.svd(matrix, compute_uv=False),
    )
    assert jnp.allclose(compiled.singular_values, result.singular_values)
    assert int(svd.require_exact_svd_rank(result)) == 2
    assert result.rank_evidence.full_spectrum
    assert result.rank_evidence.deterministic_exact
    assert int(result.rank_evidence.lower_bound) == int(result.rank_evidence.upper_bound)
    assert jnp.max(result.diagnostics.left_residual_norms) < 1e-12
    assert jnp.max(result.diagnostics.right_residual_norms) < 1e-12

    changed_operator = la.DenseLinearOperator(
        2.0 * matrix,
        operator_id=operator.operator_id,
    )
    refreshed = svd.refresh_svd(
        prepared,
        svd.SVDProblem(changed_operator, problem_id=problem.problem_id),
    )
    refreshed_result = svd.svd(refreshed)
    assert int(refreshed.numeric_version) == 1
    assert jnp.allclose(
        refreshed_result.singular_values,
        2.0 * result.singular_values,
    )


def test_dense_svd_certifies_rank_one_and_zero_matrices() -> None:
    for entry, expected_rank in [(1.0, 1), (0.0, 0)]:
        for which in ["largest", "smallest"]:
            matrix = jnp.full((2, 2), entry)
            result = svd.svd(
                svd.SVDProblem(la.DenseLinearOperator(matrix)),
                policy=svd.SVDSolvePolicy(count=2, which=which),
            )
            expected_values = jnp.asarray([2 * entry, 0.0])
            if which == "smallest":
                expected_values = expected_values[::-1]

            assert bool(result.successful)
            assert int(svd.require_exact_svd_rank(result)) == expected_rank
            assert jnp.allclose(result.singular_values, expected_values, atol=1e-12)
            assert jnp.allclose(
                (result.left_vectors * result.singular_values) @ result.right_vectors.T,
                matrix,
                atol=1e-12,
            )


def test_svd_refuses_stale_decomposition_state() -> None:
    matrix = jnp.asarray([[3.0, 1.0], [0.0, 2.0]])
    operator = la.DenseLinearOperator(matrix, operator_id="stale-svd")
    problem = svd.SVDProblem(operator, problem_id="stale-svd-problem")
    prepared = svd.prepare_svd(problem, svd.SVDSolvePolicy(count=2))
    changed = svd.refresh_svd(
        prepared,
        svd.SVDProblem(
            la.DenseLinearOperator(2 * matrix, operator_id=operator.operator_id),
            problem_id=problem.problem_id,
        ),
    )
    stale = svd.PreparedSVDSolve(problem, prepared.plan, changed.state)
    result = svd.svd(stale)

    assert not bool(result.successful)
    assert result.status == int(svd.SVDSolveStatus.RESIDUAL_TOLERANCE_NOT_MET)


def test_svd_honors_source_and_target_pairings_and_smallest_target() -> None:
    source_weights = jnp.asarray([2.0, 5.0])
    target_weights = jnp.asarray([3.0, 4.0, 6.0])
    source = la.ArraySpace(
        (2,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(source_weights),
    )
    target = la.ArraySpace(
        (3,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(target_weights),
    )
    matrix = jnp.asarray([[2.0, 1.0], [-1.0, 3.0], [0.5, 2.0]])
    operator = la.DenseLinearOperator(
        matrix,
        source=source,
        target=target,
    )
    result = svd.svd(
        svd.SVDProblem(operator),
        policy=svd.SVDSolvePolicy(count=2, which="smallest"),
    )
    transformed = (
        jnp.sqrt(target_weights)[:, None] * matrix / jnp.sqrt(source_weights)[None, :]
    )
    expected = jnp.linalg.svd(transformed, compute_uv=False)[::-1]
    left = jnp.asarray(result.left_vectors)
    right = jnp.asarray(result.right_vectors)

    assert bool(result.successful)
    assert jnp.allclose(result.singular_values, expected)
    assert jnp.allclose(
        left.T @ (target_weights[:, None] * left),
        jnp.eye(2),
        atol=1e-12,
    )
    assert jnp.allclose(
        right.T @ (source_weights[:, None] * right),
        jnp.eye(2),
        atol=1e-12,
    )


def test_singular_value_derivatives_require_nonzero_isolated_values() -> None:
    policy = svd.SVDSolvePolicy(
        count=2,
        differentiation="singular-values",
    )

    def nuclear_norm(matrix: Any) -> Any:
        return jnp.sum(
            svd.svd(
                svd.SVDProblem(la.DenseLinearOperator(matrix)),
                policy=policy,
            ).singular_values
        )

    matrix = jnp.asarray([[3.0, 0.5], [0.0, 2.0], [1.0, 0.0]])
    gradient = jax.jit(jax.grad(nuclear_norm))(matrix)
    left, _, right_adjoint = jnp.linalg.svd(matrix, full_matrices=False)
    assert jnp.allclose(gradient, left @ right_adjoint, atol=1e-10)

    repeated = svd.svd(
        svd.SVDProblem(la.DenseLinearOperator(jnp.eye(2))),
        policy=policy,
    )
    assert repeated.status == int(svd.SVDSolveStatus.DIFFERENTIATION_REJECTED)

    rank_deficient = svd.svd(
        svd.SVDProblem(la.DenseLinearOperator(jnp.asarray([[1.0, 0.0], [0.0, 0.0]]))),
        policy=svd.SVDSolvePolicy(
            count=2,
            rank=la.RankPolicy(require_full_rank=True),
            differentiation="singular-values",
        ),
    )
    assert rank_deficient.status == int(svd.SVDSolveStatus.RANK_DEFICIENT)
    assert int(svd.require_exact_svd_rank(rank_deficient)) == 1

    with pytest.raises(ValueError, match="materialization limit"):
        svd.plan_svd(
            svd.SVDProblem(la.DenseLinearOperator(matrix)),
            svd.SVDSolvePolicy(
                count=2,
                materialization=la.MaterializationPolicy(
                    max_entries=5,
                    max_bytes=1024,
                ),
            ),
        )


def test_matrix_free_singular_value_gradient_supports_closure_converted_operator() -> (
    None
):
    policy = svd.SVDSolvePolicy(
        count=2,
        differentiation="singular-values",
    )

    def nuclear_norm(coefficient: Any) -> Any:
        diagonal = jnp.stack((coefficient, jnp.asarray(3.0)))
        space = la.ArraySpace((2,), dtype=diagonal.dtype)
        operator = la.FunctionLinearOperator(
            lambda vector: diagonal * vector,
            source=space,
            target=space,
        )
        return jnp.sum(
            svd.svd(
                svd.SVDProblem(operator),
                policy=policy,
            ).singular_values
        )

    gradient = jax.jit(jax.grad(nuclear_norm))(jnp.asarray(1.25))

    assert jnp.allclose(gradient, 1.0, atol=1e-8)


def test_dense_general_spd_pairing_remains_supported_randomized_refuses() -> None:
    source_metric = jnp.asarray([[2.0, 0.3], [0.3, 1.5]], dtype=jnp.float64)
    target_metric = jnp.asarray(
        [[1.5, 0.2, -0.1], [0.2, 2.0, 0.4], [-0.1, 0.4, 1.8]], dtype=jnp.float64
    )
    source = la.ArraySpace((2,), dtype=jnp.float64, pairing=_DensePairing(source_metric))
    target = la.ArraySpace((3,), dtype=jnp.float64, pairing=_DensePairing(target_metric))
    matrix = jnp.asarray([[2.0, -0.3], [0.4, 1.5], [-0.2, 0.6]], dtype=jnp.float64)
    problem = svd.SVDProblem(la.DenseLinearOperator(matrix, source=source, target=target))
    prepared = svd.prepare_svd(problem, svd.SVDSolvePolicy(count=2))
    assert isinstance(prepared.state, svd.DenseSVDState)
    result = svd.svd(prepared)
    assert not prepared.state.diagonal
    assert bool(result.successful)
    assert jnp.allclose(
        matrix @ result.right_coordinates,
        result.left_coordinates * result.singular_values,
        atol=1e-12,
    )
    assert jnp.allclose(
        result.right_coordinates.T @ source_metric @ result.right_coordinates,
        jnp.eye(2),
        atol=1e-12,
    )
    assert jnp.allclose(
        result.left_coordinates.T @ target_metric @ result.left_coordinates,
        jnp.eye(2),
        atol=1e-12,
    )
    with pytest.raises(TypeError, match="coordinate-diagonal"):
        svd.plan_svd(problem, svd.SVDSolvePolicy(svd.RandomizedSVD(), count=1))


def test_dense_compact_pairing_factors_do_not_require_square_metric_budgets() -> None:
    matrix = jnp.asarray(
        [[3.0, -0.2], [0.4, 1.7], [0.6, -0.1], [-0.3, 0.5]], dtype=jnp.float64
    )
    prepared = svd.prepare_svd(
        svd.SVDProblem(la.DenseLinearOperator(matrix)),
        svd.SVDSolvePolicy(
            count=1, materialization=la.MaterializationPolicy(max_entries=8, max_bytes=64)
        ),
    )
    assert isinstance(prepared.state, svd.DenseSVDState)
    assert prepared.state.diagonal
    assert prepared.state.source_factor.shape == (2,)
    assert prepared.state.target_factor.shape == (4,)
    assert int(svd.require_exact_svd_rank(svd.svd(prepared))) == 2


def test_smallest_selection_reports_its_actual_factor_residual_and_no_leading_claim() -> (
    None
):
    matrix = jnp.diag(jnp.asarray([9.0, 4.0, 1.0], dtype=jnp.float64))
    result = svd.svd(
        svd.SVDProblem(la.DenseLinearOperator(matrix)),
        policy=svd.SVDSolvePolicy(count=1, which="smallest"),
    )
    approximation = result.left_coordinates @ (
        result.singular_values[:, None] * result.right_coordinates.conj().T
    )
    residual = np.linalg.norm(np.asarray(matrix - approximation), ord=2)
    assert bool(result.successful)
    assert np.allclose(result.singular_values, np.asarray([1.0], dtype=np.float64))
    assert result.range_evidence.factor_residual_upper_bound >= residual
    assert not bool(result.leading_evidence.certified)
    assert result.leading_evidence.gap_lower_bound <= 0.0


def test_partial_smallest_selection_refuses_a_required_leading_certificate() -> None:
    matrix = jnp.diag(jnp.asarray([9.0, 4.0, 1.0], dtype=jnp.float64))
    with pytest.raises(ValueError):
        svd.plan_svd(
            svd.SVDProblem(la.DenseLinearOperator(matrix)),
            svd.SVDSolvePolicy(
                count=1,
                which="smallest",
                approximation=svd.SVDApproximationPolicy(require_leading=True),
            ),
        )
