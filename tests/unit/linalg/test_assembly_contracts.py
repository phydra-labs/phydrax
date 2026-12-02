#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import jax
import jax.numpy as jnp
import pytest

import phydrax as phx
import phydrax.ein as ein


la = phx.linalg


def test_sparse_assembly_defaults_follow_index_representability() -> None:
    from phydrax.linalg._assembly import _check_contribution_budget

    policy = la.SparseAssemblyPolicy()
    # Ordinary FE assemblies may exceed historical logistics defaults.
    assert policy.max_nnz > 1_000_000
    _check_contribution_budget(policy, 4_000_001, arrays=8)
    # Explicit caller limits remain effective.
    with pytest.raises(la.LinearCapabilityError, match="symbolic contributions"):
        _check_contribution_budget(
            la.SparseAssemblyPolicy(max_contributions=4), 5, arrays=8
        )
    # Safety is independent of even an explicitly oversized caller limit.
    with pytest.raises(la.LinearCapabilityError, match="32-bit contribution"):
        _check_contribution_budget(
            la.SparseAssemblyPolicy(max_contributions=2**40), 2**31, arrays=8
        )


def _materialized_diagonal(operator: la.AbstractLinearOperator) -> jax.Array:
    matrix = la.materialize(
        operator,
        la.MaterializationPolicy(max_entries=100_000, max_bytes=1_000_000),
    )
    return jnp.diagonal(matrix, axis1=-2, axis2=-1)


def test_composed_operator_diagonals_match_dense_reference() -> None:
    factor_space = la.ArraySpace((2,), dtype=jnp.float64)
    left = la.DiagonalLinearOperator(jnp.asarray([2.0, 3.0]), space=factor_space)
    right = la.DenseLinearOperator(
        jnp.asarray([[4.0, 1.0], [-2.0, 5.0]]),
        source=factor_space,
        target=factor_space,
    )
    summed = 2.0 * left + right
    block = la.BlockDiagonalLinearOperator(
        (summed, la.IdentityLinearOperator(factor_space))
    )
    kronecker = la.KroneckerLinearOperator((summed, right))
    kronecker_sum = la.KroneckerSumLinearOperator((summed, right))

    for operator in (
        summed,
        la.transpose(summed),
        la.adjoint(summed),
        block,
        kronecker,
        kronecker_sum,
    ):
        actual = jax.jit(la.assemble_diagonal)(operator)
        assert jnp.allclose(actual, _materialized_diagonal(operator))


def test_function_operator_diagonal_requires_sufficient_materialization() -> None:
    space = la.ArraySpace((2,), dtype=jnp.float64)
    matrix = jnp.asarray([[2.0, 1.0], [3.0, 4.0]])
    operator = la.FunctionLinearOperator(
        lambda value: matrix @ value,
        source=space,
        target=space,
    )

    with pytest.raises(la.LinearCapabilityError, match="explicit materialization"):
        la.assemble_diagonal(operator)
    with pytest.raises(la.LinearCapabilityError, match="exceeding"):
        la.assemble_diagonal(
            operator,
            materialization=la.MaterializationPolicy(max_entries=1, max_bytes=8),
        )

    diagonal = la.assemble_diagonal(
        operator,
        materialization=la.MaterializationPolicy(max_entries=4, max_bytes=32),
    )
    assert jnp.array_equal(diagonal, jnp.asarray([2.0, 4.0]))


def test_jacobi_uses_direct_diagonal_without_materialization() -> None:
    space = la.ArraySpace((3,), dtype=jnp.float64)
    left = la.DiagonalLinearOperator(jnp.asarray([2.0, 4.0, 5.0]), space=space)
    right = la.DiagonalLinearOperator(jnp.asarray([1.0, 2.0, 5.0]), space=space)
    operator = left + right
    builder = la.JacobiPreconditionerBuilder(relaxation=0.5)
    cost = builder.cost_for(
        operator,
        materialization=la.MaterializationPolicy(max_entries=1, max_bytes=8),
    )
    preconditioner = builder.prepare(
        operator,
        materialization=la.MaterializationPolicy(max_entries=1, max_bytes=8),
    )

    assert cost.accepted
    assert cost.setup_matvec_count == 0
    residual = jnp.asarray([3.0, 6.0, 10.0])
    assert jnp.allclose(preconditioner.apply(residual), jnp.asarray([0.5, 0.5, 0.5]))


def test_sparse_contracts() -> None:
    relation = phx.sparse.EdgeRelation(
        jnp.asarray([0, 2, 1, 2], dtype=jnp.int32),
        jnp.asarray([0, 0, 1, 2], dtype=jnp.int32),
        source_size=3,
        target_size=3,
    )
    sparse = phx.sparse.SparseLinearMap(
        relation,
        jnp.asarray([2.0, 8.0, 4.0, 7.0]),
    )
    assert jnp.allclose(la.assemble_diagonal(sparse), jnp.asarray([2.0, 4.0, 7.0]))

    matrices = jnp.asarray(
        [
            [[2.0, 1.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ]
    )
    batched = la.DenseLinearOperator(matrices)
    assert jnp.array_equal(
        jax.jit(la.assemble_diagonal)(batched),
        jnp.asarray([[2.0, 4.0], [5.0, 8.0]]),
    )
    weights = jnp.asarray([2.0, 3.0, 5.0])
    space = la.ArraySpace(
        (3,),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(weights),
    )
    relation = phx.sparse.EdgeRelation(
        jnp.asarray([2, 0, 1, 1, 0]),
        jnp.asarray([0, 0, 1, 1, 2]),
        source_size=3,
        target_size=3,
    )
    sparse = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray([1.0j, 2.0, 3.0 - 1.0j, 4.0, 5.0j]),
        source=space,
        target=space,
    )
    diagonal = la.DiagonalLinearOperator(
        jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.complex128),
        space=space,
    )
    permutation = la.PermutationLinearOperator(
        jnp.asarray([2, 0, 1]),
        space=space,
        dtype=jnp.complex128,
    )
    operator = la.adjoint(2.0 * sparse + diagonal) @ (sparse + permutation)
    plan = la.plan_sparse_assembly(operator)
    prepared = la.prepare_sparse_assembly(plan, operator)
    storage = prepared.operator.sparse_storage()
    dense_policy = la.MaterializationPolicy(max_entries=9, max_bytes=144)
    expected = la.materialize(operator, dense_policy)
    actual = la.materialize(prepared.operator, dense_policy)
    vector = jnp.asarray([1.0 + 0.5j, -2.0j, 3.0])

    assert storage.canonical
    assert storage.sorted_indices
    assert plan.nnz == storage.values.size
    assert plan.cost.result_nnz == plan.nnz
    assert plan.cost.output_bytes > 0
    assert jnp.allclose(actual, expected)
    assert jnp.allclose(
        jax.jit(lambda value: prepared.operator.mv(value))(vector),
        operator.mv(vector),
    )
    space = la.ArraySpace((2,), dtype=jnp.float64)
    relation = phx.sparse.EdgeRelation(
        jnp.asarray([0, 1]),
        jnp.asarray([0, 1]),
        source_size=2,
        target_size=2,
    )
    positive = la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )
    indefinite = la.OperatorProperties(
        self_adjoint=True,
        evidence={"self_adjoint": "construction"},
    )
    initial = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray([2.0, 3.0]),
        source=space,
        target=space,
        properties=positive,
    )
    refreshed_operator = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray([-2.0, -3.0]),
        source=space,
        target=space,
        properties=indefinite,
    )
    prepared = la.prepare_sparse_assembly(la.plan_sparse_assembly(initial), initial)

    refreshed = la.refresh_sparse_assembly(prepared, refreshed_operator)

    assert prepared.operator.properties.certifies("positive_definite")
    assert not refreshed.operator.properties.positive_definite
    assert refreshed.operator.properties.certifies("self_adjoint")
    space = la.ArraySpace((2,), dtype=jnp.float64)
    matrix = jnp.asarray([[2.0, 0.0], [3.0, 4.0]])
    operator = la.FunctionLinearOperator(
        lambda value: matrix @ value,
        source=space,
        target=space,
    )

    with pytest.raises(la.LinearCapabilityError, match="materialization policy"):
        la.plan_sparse_assembly(operator)
    with pytest.raises(la.LinearCapabilityError, match="4 nonzeros"):
        la.plan_sparse_assembly(
            operator,
            la.SparseAssemblyPolicy(
                max_nnz=3,
                materialization=la.MaterializationPolicy(
                    max_entries=4,
                    max_bytes=32,
                ),
            ),
        )

    policy = la.SparseAssemblyPolicy(
        max_nnz=4,
        max_bytes=64,
        materialization=la.MaterializationPolicy(
            max_entries=4,
            max_bytes=32,
        ),
    )
    plan = la.plan_sparse_assembly(operator, policy)
    assembled = la.assemble_sparse(operator, policy)

    assert plan.nnz == 4
    assert jnp.array_equal(
        la.materialize(
            assembled,
            la.MaterializationPolicy(max_entries=4, max_bytes=32),
        ),
        matrix,
    )
    first = la.TridiagonalLinearOperator(
        jnp.asarray([1.0, 2.0]),
        jnp.asarray([3.0, 4.0, 5.0]),
        jnp.asarray([6.0, 7.0]),
    )
    second = la.BandedLinearOperator(
        jnp.asarray([[0.0, 8.0, 9.0], [10.0, 11.0, 12.0]]),
        lower_bandwidth=0,
        upper_bandwidth=1,
    )
    operators = (
        la.LocalBlockDiagonalLinearOperator(
            jnp.asarray(
                [
                    [[2.0, 1.0], [3.0, 4.0]],
                    [[5.0, 6.0], [7.0, 8.0]],
                ]
            )
        ),
        la.BlockDiagonalLinearOperator((first, second)),
        la.KroneckerLinearOperator((first, second)),
        la.KroneckerSumLinearOperator((first, second)),
    )

    for operator in operators:
        assembled = la.assemble_sparse(operator)
        entries = operator.target.size * operator.source.size
        materialization = la.MaterializationPolicy(
            max_entries=entries,
            max_bytes=entries * 8,
        )
        assert jnp.allclose(
            la.materialize(assembled, materialization),
            la.materialize(operator, materialization),
        )


def test_local_contracts() -> None:
    blocks = jnp.asarray(
        [
            [[2.0, 1.0, -1.0], [0.0, 3.0, 2.0]],
            [[4.0, 0.0, 1.0], [1.0, 2.0, -2.0]],
        ]
    )
    operator = la.LocalBlockDiagonalLinearOperator(blocks)
    values = jnp.arange(2 * 3 * 2 * 3, dtype=jnp.float64).reshape((2, 3, 2, 3))
    expected = ein.contract("boi,bijk->bojk", blocks, values)

    assert operator.batch_shape == ()
    assert operator.source.shape == (2, 3)
    assert operator.target.shape == (2, 2)
    assert jnp.allclose(jax.jit(lambda value: operator.mv(value))(values), expected)
    assert jnp.allclose(
        operator.transpose_mv(expected),
        ein.contract("boi,bojk->bijk", blocks, expected),
    )
    assert jnp.allclose(
        operator._materialize(), jnp.kron(jnp.eye(2), blocks[0]).at[2:, 3:].set(blocks[1])
    )
    source_weights = jnp.asarray([[2.0, 3.0], [5.0, 7.0]])
    target_weights = jnp.asarray([[11.0, 13.0], [17.0, 19.0]])
    source = la.ArraySpace(
        (2, 2),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(source_weights),
    )
    target = la.ArraySpace(
        (2, 2),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(target_weights),
    )
    blocks = jnp.asarray(
        [
            [[2.0 + 1.0j, -1.0j], [3.0, 4.0 - 2.0j]],
            [[1.0, 2.0j], [-3.0j, 5.0]],
        ]
    )
    operator = la.LocalBlockDiagonalLinearOperator(
        blocks,
        source=source,
        target=target,
    )
    value = jnp.asarray([[1.0 + 2.0j, -3.0], [2.0j, 4.0 - 1.0j]])
    dense = operator._materialize()
    expected = (
        jnp.conj(dense.T)
        @ (target_weights.reshape((-1,)) * value.reshape((-1,)))
        / source_weights.reshape((-1,))
    ).reshape(source.shape)

    assert jnp.allclose(
        jax.jit(lambda vector: operator.adjoint_mv(vector))(value),
        expected,
    )
    blocks = jnp.asarray(
        [
            [[2.0, 1.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
            [[9.0, 0.0], [-1.0, 10.0]],
        ]
    )
    operator = la.LocalBlockDiagonalLinearOperator(blocks)
    dense = la.materialize(
        operator,
        la.MaterializationPolicy(max_entries=36, max_bytes=288),
    )

    assert jnp.allclose(
        la.assemble_diagonal(operator),
        jnp.asarray([2.0, 4.0, 5.0, 8.0, 9.0, 10.0]),
    )
    assert jnp.allclose(dense, jax.scipy.linalg.block_diag(*blocks))
    blocks = jnp.asarray(
        [
            [[2.0, 1.0], [0.0, 3.0]],
            [[4.0, 0.0], [1.0, 2.0]],
        ]
    )
    solution = jnp.asarray([[1.0, -2.0], [3.0, 4.0]])
    residual = ein.contract("bij,bj->bi", blocks, solution)
    preconditioner = la.LocalBlockPreconditioner(blocks, relaxation=0.25)

    assert jnp.allclose(
        jax.jit(lambda value: preconditioner.apply(value))(residual),
        0.25 * solution,
    )
    with pytest.raises(ValueError, match="nonsingular"):
        la.LocalBlockPreconditioner(blocks.at[1].set(0.0))
    metric = jnp.asarray([[2.0, 5.0], [3.0, 7.0]])
    metric_sqrt = jnp.sqrt(metric)
    hermitian = jnp.asarray(
        [
            [[4.0, 1.0], [1.0, 3.0]],
            [[5.0, -1.0], [-1.0, 2.0]],
        ]
    )
    blocks = hermitian * metric_sqrt[:, None, :] / metric_sqrt[:, :, None]
    space = la.ArraySpace(
        (2, 2),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(metric),
    )
    preconditioner = la.LocalBlockPreconditioner(
        blocks,
        space=space,
        positive_definite=True,
    )
    solution = jnp.asarray([[1.0, 2.0], [-3.0, 4.0]])
    residual = ein.contract("bij,bj->bi", blocks, solution)

    assert preconditioner.properties.certifies("positive_definite")
    assert jnp.allclose(preconditioner.apply(residual), solution)
    plan = la.LocalEliminationPlan(3, jnp.asarray([1, 2]))
    matrix = jnp.asarray([[[4.0, 1.0, -1.0], [1.0, 3.0, 0.5], [-1.0, 0.5, 2.5]]])
    right_hand_side = jnp.asarray([[[1.0, -2.0], [3.0, 0.5], [-1.0, 4.0]]])

    condensed = plan.condense(matrix, right_hand_side)
    retained = jnp.linalg.solve(condensed.schur[0], condensed.right_hand_side[0])[
        None, ...
    ]
    solution = plan.reconstruct(retained, condensed)

    assert condensed.right_hand_side.shape == (1, 2, 2)
    assert solution.shape == right_hand_side.shape
    assert jnp.allclose(matrix[0] @ solution[0], right_hand_side[0])


@pytest.mark.parametrize("positive", [False, True], ids=["lu", "weighted-cholesky"])
def test_local_pivot_admission_respects_units_and_condition(positive: bool) -> None:
    matrix = jnp.asarray([[2.0, 1.0], [1.0, 3.0]], dtype=jnp.float64)
    scales = jnp.asarray([1e-80, 1.0, 1e80], dtype=jnp.float64)
    blocks = scales[:, None, None] * matrix[None, :, :]
    rhs = scales[:, None] * jnp.asarray([[1.0, 2.0]])
    factors = la.prepare_local_block_factorization(blocks, positive_definite=positive)
    result = la.solve_local_blocks_detailed(factors, rhs)
    assert not jnp.any(result.failed_blocks)
    assert jnp.allclose(
        result.value, jnp.broadcast_to(jnp.asarray([0.2, 0.6]), (3, 2)), atol=1e-12
    )
    rank_lost = la.prepare_local_block_factorization(
        jnp.diag(jnp.asarray([1.0, 1e-25]))[None, :, :], positive_definite=positive
    )
    assert bool(rank_lost.failed_blocks[0])


def test_structured_local_block_solve_is_exact_resource_bounded_and_differentiable() -> (
    None
):
    blocks = jnp.asarray(
        [
            [[3.0, 1.0], [0.0, 2.0]],
            [[4.0, -1.0], [2.0, 3.0]],
        ]
    )
    rhs = jnp.asarray([[2.0, 3.0], [5.0, -1.0]])
    operator = la.LocalBlockDiagonalLinearOperator(blocks, operator_id="local-block")
    policy = la.LinearSolvePolicy(la.StructuredDirect())
    solve_plan = la.plan(la.LinearSystem(operator), policy)
    result = la.solve(la.LinearSystem(operator), rhs, policy=policy)
    expected = jax.vmap(jnp.linalg.solve)(blocks, rhs)
    structured_cost = next(
        candidate
        for candidate in solve_plan.candidates
        if candidate.provider == "jax-structured" and candidate.accepted
    )

    assert solve_plan.backend == "jax-structured"
    assert structured_cost.additional_matrix_bytes == 0
    assert structured_cost.factorization_bytes < operator.source.size**2 * 8
    assert bool(result.successful)
    assert jnp.allclose(result.value, expected)

    def objective(values: jax.Array) -> jax.Array:
        dynamic = la.LocalBlockDiagonalLinearOperator(
            values,
            operator_id="local-block-gradient",
        )
        solved = la.solve(la.LinearSystem(dynamic), rhs, policy=policy)
        return jnp.sum(solved.value)

    gradient = jax.jit(jax.grad(objective))(blocks)
    assert gradient.shape == blocks.shape
    assert jnp.all(jnp.isfinite(gradient))


def test_sparse_assembly_refresh_reuses_structure_and_rejects_route_changes() -> None:
    space = la.ArraySpace((3,), dtype=jnp.float64)

    def graph(
        relation: phx.sparse.EdgeRelation,
        coefficients: jax.Array,
    ) -> la.AbstractLinearOperator:
        sparse = phx.sparse.SparseCoordinateOperator(
            relation,
            coefficients,
            source=space,
            target=space,
        )
        diagonal = la.DiagonalLinearOperator(
            jnp.asarray([2.0, 3.0, 4.0]),
            space=space,
        )
        return (sparse + diagonal) @ la.transpose(sparse)

    initial_relation = phx.sparse.EdgeRelation(
        jnp.asarray([2, 0, 1, 1, 0]),
        jnp.asarray([0, 0, 1, 1, 2]),
        source_size=3,
        target_size=3,
    )
    initial = graph(
        initial_relation,
        jnp.asarray([1.0, 2.0, 3.0, 4.0, 5.0]),
    )
    prepared = la.prepare_sparse_assembly(la.plan_sparse_assembly(initial), initial)

    refreshed_operator = graph(
        initial_relation,
        jnp.asarray([7.0, 11.0, 13.0, 17.0, 19.0]),
    )
    refreshed = la.refresh_sparse_assembly(prepared, refreshed_operator)
    initial_storage = prepared.operator.sparse_storage()
    refreshed_storage = refreshed.operator.sparse_storage()
    dense_policy = la.MaterializationPolicy(max_entries=9, max_bytes=72)

    assert refreshed.numeric_version == prepared.numeric_version + 1
    assert refreshed.plan.plan_id == prepared.plan.plan_id
    assert jnp.array_equal(initial_storage.indices, refreshed_storage.indices)
    assert jnp.array_equal(initial_storage.indptr, refreshed_storage.indptr)
    assert not jnp.array_equal(initial_storage.values, refreshed_storage.values)
    assert jnp.allclose(
        la.materialize(refreshed.operator, dense_policy),
        la.materialize(refreshed_operator, dense_policy),
    )

    # Route identity belongs to the prepared assembly: a refresh may not rebind
    # routes, even ones that coalesce to the same canonical pattern.
    reordered_relation = phx.sparse.EdgeRelation(
        jnp.asarray([1, 0, 2, 0, 1]),
        jnp.asarray([1, 2, 0, 0, 1]),
        source_size=3,
        target_size=3,
    )
    changed_relation = phx.sparse.EdgeRelation(
        jnp.asarray([1, 0, 2, 0, 2]),
        jnp.asarray([1, 2, 0, 0, 2]),
        source_size=3,
        target_size=3,
    )
    for relation in (reordered_relation, changed_relation):
        with pytest.raises(ValueError, match="unchanged relation routes"):
            la.refresh_sparse_assembly(
                prepared,
                graph(relation, jnp.asarray([7.0, 11.0, 13.0, 17.0, 19.0])),
            )


def test_cudss_csr_admission_rejects_complex_storage() -> None:
    from phydrax.linalg.backends._cudss import _storage

    space = la.ArraySpace((2,), dtype=jnp.complex128)
    relation = phx.sparse.EdgeRelation(
        jnp.asarray([0, 1]),
        jnp.asarray([0, 1]),
        source_size=2,
        target_size=2,
    )
    operator = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray([1.0 + 0.0j, 2.0 + 0.0j]),
        source=space,
        target=space,
    )

    with pytest.raises(ValueError, match="real-valued CSR"):
        _storage(la.LinearSystem(operator))


def test_sparse_sum_assembles_uniform_diagonal_blocks() -> None:
    space = la.ArraySpace((4,), dtype=jnp.float64)
    relation = phx.sparse.EdgeRelation(
        jnp.asarray([0, 1, 2, 3, 2, 0]),
        jnp.asarray([0, 0, 2, 2, 3, 3]),
        source_size=4,
        target_size=4,
    )
    sparse = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray([4.0, 1.0, 5.0, 2.0, 6.0, 0.5]),
        source=space,
        target=space,
    )
    diagonal = la.DiagonalLinearOperator(
        jnp.asarray([1.0, 2.0, 3.0, 4.0]),
        space=space,
    )
    operator = sparse + la.transpose(sparse) + diagonal
    blocks = la.assemble_uniform_blocks(
        operator,
        2,
        policy=la.SparseAssemblyPolicy(max_nnz=16),
    )
    dense = la.materialize(
        operator,
        la.MaterializationPolicy(max_entries=16, max_bytes=128),
    )

    assert jnp.allclose(
        blocks,
        jnp.stack((dense[:2, :2], dense[2:, 2:])),
    )
    with pytest.raises(ValueError, match="divide"):
        la.assemble_uniform_blocks(operator, 3)


def test_block_jacobi_refreshes_and_solves_under_materialization_policy() -> None:
    properties = la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "asserted",
            "positive_definite": "asserted",
        },
    )
    matrix = jnp.asarray(
        [
            [4.0, 1.0, 0.2, 0.0],
            [1.0, 3.0, 0.0, 0.1],
            [0.2, 0.0, 5.0, 2.0],
            [0.0, 0.1, 2.0, 6.0],
        ]
    )
    operator = la.DenseLinearOperator(
        matrix,
        properties=properties,
        operator_id="block-jacobi-refresh",
    )
    builder = la.BlockJacobiPreconditionerBuilder(2, relaxation=0.5)
    materialization = la.MaterializationPolicy(max_entries=16, max_bytes=128)
    cost = builder.cost_for(operator, materialization=materialization)
    preconditioner = builder.prepare(
        operator,
        materialization=materialization,
    )
    residual = jnp.asarray([1.0, 2.0, 3.0, 4.0])
    expected = 0.5 * jnp.concatenate(
        (
            jnp.linalg.solve(matrix[:2, :2], residual[:2]),
            jnp.linalg.solve(matrix[2:, 2:], residual[2:]),
        )
    )

    assert cost.accepted
    assert cost.setup_matvec_count == 0
    assert cost.storage_bytes < matrix.size * matrix.dtype.itemsize
    assert preconditioner.properties.certifies("positive_definite")
    assert jnp.allclose(
        jax.jit(lambda value: preconditioner.apply(value))(residual),
        expected,
    )

    solve_policy = la.LinearSolvePolicy(
        la.PCG(),
        tolerance=la.TolerancePolicy(
            relative=1e-10,
            absolute=1e-12,
            max_steps=20,
        ),
        preconditioning=la.PreconditioningPolicy(builder),
    )
    problem = la.LinearSystem(operator)
    prepared = la.prepare(problem, solve_policy)
    changed_matrix = matrix + jnp.diag(jnp.asarray([1.0, 2.0, 3.0, 4.0]))
    changed_problem = la.LinearSystem(
        la.DenseLinearOperator(
            changed_matrix,
            properties=properties,
            operator_id="block-jacobi-refresh",
        ),
        problem_id=problem.problem_id,
    )
    refreshed = la.refresh(prepared, changed_problem)
    result = la.solve(refreshed, residual)

    assert refreshed.preconditioning_state is not None
    assert refreshed.preconditioning_state.refresh_kind == "refreshed"
    assert isinstance(
        refreshed.preconditioning_state.action,
        la.LocalBlockPreconditioner,
    )
    assert bool(result.successful)
    assert jnp.allclose(result.value, jnp.linalg.solve(changed_matrix, residual))

    matrix_free = la.FunctionLinearOperator(
        lambda value: matrix @ value,
        source=operator.source,
        target=operator.target,
        properties=properties,
    )
    rejected = builder.cost_for(
        matrix_free,
        materialization=la.MaterializationPolicy(max_entries=1, max_bytes=8),
    )
    assert not rejected.accepted
    assert "materialization" in rejected.reason


def test_batched_banded_structured_solve_preserves_batch_and_rhs_axes() -> None:
    bands = jnp.asarray(
        [
            [[0.0, -1.0, -1.0], [0.0, 4.0, 4.0], [-1.0, -1.0, 0.0]],
            [[0.0, 0.5, 0.5], [3.0, 3.5, 4.0], [0.25, 0.25, 0.0]],
        ],
        dtype=jnp.float64,
    )
    operator = la.BandedLinearOperator(
        bands,
        lower_bandwidth=1,
        upper_bandwidth=1,
    )
    rhs = jnp.arange(12.0, dtype=jnp.float64).reshape((2, 3, 2)) + 1.0
    prepared = la.prepare(
        la.LinearSystem(operator),
        la.LinearSolvePolicy(la.StructuredDirect()),
        rhs_layout=la.RHSLayout((2,)),
    )
    result = la.solve(
        prepared,
        rhs,
        rhs_layout=la.RHSLayout((2,)),
    )
    dense = la.materialize(
        operator,
        la.MaterializationPolicy(max_entries=18, max_bytes=4096),
    )
    expected = jax.vmap(jnp.linalg.solve)(dense, rhs)

    assert operator.batch_shape == (2,)
    assert result.value.shape == rhs.shape
    assert jnp.allclose(result.value, expected, rtol=2e-12, atol=2e-12)
    assert jnp.all(result.successful)


@pytest.mark.parametrize("adjoint", [False, True], ids=["transpose", "adjoint"])
def test_prepared_complex_banded_transformed_solve_reuses_factors(
    adjoint: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from phydrax.linalg.backends import _jax_structured

    bands = jnp.asarray(
        [
            [0.0, 1.0 + 2.0j, -0.5j],
            [0.0, 4.0 - 0.5j, 3.0 + 1.0j],
            [2.0 - 1.0j, -1.0 + 0.25j, 0.0],
        ],
        dtype=jnp.complex128,
    )
    dense = jnp.asarray(
        [
            [0.0, 1.0 + 2.0j, 0.0],
            [2.0 - 1.0j, 4.0 - 0.5j, -0.5j],
            [0.0, -1.0 + 0.25j, 3.0 + 1.0j],
        ],
        dtype=jnp.complex128,
    )
    operator = la.BandedLinearOperator(bands, lower_bandwidth=1, upper_bandwidth=1)
    prepared = la.prepare(
        la.LinearSystem(operator), la.LinearSolvePolicy(la.StructuredDirect())
    )
    rhs = jnp.asarray(
        [[1.0 + 2.0j, 2.0 - 1.0j], [3.0 - 1.0j, -2.0j], [4.0j, 0.5]],
        dtype=jnp.complex128,
    )

    def refuse_new_factorization(operator: la.BandedLinearOperator) -> None:
        del operator
        raise RuntimeError("Prepared solve must not factor the operator again.")

    monkeypatch.setattr(_jax_structured, "_prepare_banded_lu", refuse_new_factorization)
    result = (
        la.solve_adjoint(prepared, rhs, rhs_layout=la.RHSLayout((2,)))
        if adjoint
        else la.solve_transpose(prepared, rhs, rhs_layout=la.RHSLayout((2,)))
    )
    expected = jnp.linalg.solve(jnp.conj(dense.T) if adjoint else dense.T, rhs)
    assert jnp.all(result.successful)
    assert jnp.allclose(result.value, expected, rtol=2e-12, atol=2e-12)
    assert jnp.all(result.diagnostics.relative_residual < 2e-12)


def test_prepared_banded_primal_factor_derivatives_match_dense(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from phydrax.linalg.backends import _jax_structured

    dense = jnp.asarray([[0.0, 2.0, 0.0], [1.0, 4.0, -1.0], [0.0, 0.5, 3.0]])
    operator = la.BandedLinearOperator(
        jnp.asarray([[0.0, 2.0, -1.0], [0.0, 4.0, 3.0], [1.0, 0.5, 0.0]]),
        lower_bandwidth=1,
        upper_bandwidth=1,
    )
    prepared = la.prepare(
        la.LinearSystem(operator),
        la.LinearSolvePolicy(
            la.StructuredDirect(),
            derivative_solve=la.LinearDerivativeSolvePolicy(route="primal-factors"),
        ),
    )

    def refuse_new_factorization(operator: la.BandedLinearOperator) -> None:
        del operator
        raise RuntimeError("Prepared derivative must not factor the operator again.")

    monkeypatch.setattr(_jax_structured, "_prepare_banded_lu", refuse_new_factorization)

    def action(rhs: jax.Array) -> jax.Array:
        return la.solve(prepared, rhs, rhs_layout=la.RHSLayout((2,))).value

    rhs = jnp.arange(6.0).reshape((3, 2)) + 1.0
    tangent = jnp.asarray([[0.5, -1.0], [2.0, 0.25], [1.0, -0.5]])
    value, pushforward = jax.jvp(action, (rhs,), (tangent,))
    _, pullback = jax.vjp(action, rhs)
    assert jnp.allclose(value, jnp.linalg.solve(dense, rhs), atol=2e-12)
    assert jnp.allclose(pushforward, jnp.linalg.solve(dense, tangent), atol=2e-12)
    assert jnp.allclose(
        pullback(tangent)[0], jnp.linalg.solve(dense.T, tangent), atol=2e-12
    )


@pytest.mark.parametrize("transpose", [False, True], ids=["primal", "transpose"])
def test_wider_banded_lu_pivoting_matches_dense(transpose: bool) -> None:
    dense = jnp.asarray(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [1.0, 4.0, 2.0, 0.0, 0.0],
            [3.0, -1.0, 5.0, 1.0, 0.0],
            [0.0, 2.0, 1.0, 6.0, -1.0],
            [0.0, 0.0, 2.0, 1.0, 4.0],
        ],
        dtype=jnp.float64,
    )
    operator = la.BandedLinearOperator(
        jnp.asarray(
            [
                [0.0, 1.0, 2.0, 1.0, -1.0],
                [0.0, 4.0, 5.0, 6.0, 4.0],
                [1.0, -1.0, 1.0, 1.0, 0.0],
                [3.0, 2.0, 2.0, 0.0, 0.0],
            ],
            dtype=jnp.float64,
        ),
        lower_bandwidth=2,
        upper_bandwidth=1,
    )
    prepared = la.prepare(
        la.LinearSystem(operator), la.LinearSolvePolicy(la.StructuredDirect())
    )
    rhs = jnp.arange(15.0, dtype=jnp.float64).reshape((5, 3)) + 1.0
    result = (
        la.solve_transpose(prepared, rhs, rhs_layout=la.RHSLayout((3,)))
        if transpose
        else la.solve(prepared, rhs, rhs_layout=la.RHSLayout((3,)))
    )
    assert jnp.all(result.successful)
    assert jnp.allclose(
        result.value,
        jnp.linalg.solve(dense.T if transpose else dense, rhs),
        rtol=2e-12,
        atol=2e-12,
    )


@pytest.mark.parametrize("operation", ["primal", "transpose", "adjoint"])
def test_singular_banded_prepared_solves_preserve_failure_status(operation: str) -> None:
    operator = la.BandedLinearOperator(
        jnp.zeros((3, 4), dtype=jnp.complex128),
        lower_bandwidth=1,
        upper_bandwidth=1,
    )
    prepared = la.prepare(
        la.LinearSystem(operator), la.LinearSolvePolicy(la.StructuredDirect())
    )
    rhs = jnp.ones((4, 2), dtype=jnp.complex128)
    match operation:
        case "primal":
            result = la.solve(prepared, rhs, rhs_layout=la.RHSLayout((2,)))
        case "transpose":
            result = la.solve_transpose(prepared, rhs, rhs_layout=la.RHSLayout((2,)))
        case "adjoint":
            result = la.solve_adjoint(prepared, rhs, rhs_layout=la.RHSLayout((2,)))
        case _:
            raise ValueError("Unknown test operation.")
    assert jnp.all(result.status == int(la.LinearSolveStatus.SINGULAR))
    assert not bool(jnp.any(result.successful))


def _bordered_roundoff_case(
    leakage: float, multiplier: float, /
) -> tuple[la.BorderedBlockAssemblyPlan, la.DenseLinearOperator, jax.Array]:
    source = la.ArraySpace((4,), dtype=jnp.float64, space_id="bordered-roundoff")
    local = la.CoordinateBlock(
        la.ArraySpace((3,), dtype=jnp.float64, space_id="bordered-roundoff/local"),
        ((0, 1), (1, 2), (2, 3)),
    )
    border = la.CoordinateBlock(
        la.ArraySpace((1,), dtype=jnp.float64, space_id="bordered-roundoff/border"),
        ((3, 4),),
    )
    selection = la.BlockSelection(source, (("local", local), ("border", border)))
    matrix = jnp.asarray(
        [
            [4.0, -1.0, leakage, 0.2],
            [-1.0, 4.0, -1.0, 0.3],
            [0.0, -1.0, 4.0, 0.4],
            [0.2, 0.3, 0.4, 2.0],
        ],
        dtype=jnp.float64,
    )
    plan = la.BorderedBlockAssemblyPlan(
        selection,
        local_bandwidth=(1, 1),
        verify_local_independence=True,
        probe_chunk_size=2,
        max_local_size=3,
        max_border_size=1,
        max_workspace_bytes=1_000_000,
        max_output_bytes=1_000_000,
        leakage_roundoff_multiplier=multiplier,
    )
    return plan, la.DenseLinearOperator(matrix, source=source, target=source), matrix


def test_bordered_assembly_reports_accepted_roundoff_leakage() -> None:
    plan, operator, matrix = _bordered_roundoff_case(1.0e-15, 4.0)
    assembled = plan.assemble(operator)
    actual = jax.vmap(assembled.mv)(jnp.eye(4, dtype=jnp.float64)).T
    expected = matrix.at[0, 2].set(0.0)

    assert bool(assembled.assembly_evidence.accepted)
    assert not bool(assembled.assembly_evidence.exact)
    assert jnp.isclose(
        assembled.assembly_evidence.maximum_absolute_omitted_coupling,
        1.0e-15,
    )
    assert (
        assembled.assembly_evidence.maximum_relative_omitted_coupling
        <= assembled.assembly_evidence.relative_roundoff_limit
    )
    assert jnp.array_equal(actual, expected)


@pytest.mark.parametrize(
    ("leakage", "multiplier"),
    ((1.0e-15, 0.0), (1.0e-6, 4.0)),
    ids=("undeclared-roundoff", "resolved"),
)
def test_bordered_assembly_refuses_leakage_outside_policy(
    leakage: float, multiplier: float
) -> None:
    plan, operator, _ = _bordered_roundoff_case(leakage, multiplier)

    @jax.jit
    def action(value: jax.Array) -> jax.Array:
        return plan.assemble(operator).mv(value)

    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(action(jnp.ones((4,))))


def test_two_sided_scaled_sparse_assembly_preserves_pattern_and_refreshes() -> None:
    space = la.ArraySpace((3,), dtype=jnp.float64)
    relation = phx.sparse.EdgeRelation(
        jnp.asarray([0, 2, 1, 0, 2], dtype=jnp.int32),
        jnp.asarray([0, 0, 1, 2, 2], dtype=jnp.int32),
        source_size=3,
        target_size=3,
    )
    spd = la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )
    inner = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray([4.0, 0.5, 3.0, 0.5, 5.0]),
        source=space,
        target=space,
        properties=spd,
    )
    left = jnp.asarray([2.0, 0.5, 1.5])
    right = jnp.asarray([0.25, 3.0, 2.0])
    general = la.TwoSidedScaledLinearOperator(inner, left, right)
    congruent = la.TwoSidedScaledLinearOperator(inner, left, congruence=True)

    inner_plan = la.plan_sparse_assembly(inner)
    general_plan = la.plan_sparse_assembly(general)
    congruent_plan = la.plan_sparse_assembly(congruent)
    dense_policy = la.MaterializationPolicy(max_entries=9, max_bytes=72)

    assert not general_plan.uses_materialization
    assert not congruent_plan.uses_materialization
    assert general_plan.nnz == inner_plan.nnz
    assert jnp.array_equal(general_plan.row_indices, inner_plan.row_indices)
    assert jnp.array_equal(general_plan.column_indices, inner_plan.column_indices)
    assert jnp.array_equal(congruent_plan.row_indices, inner_plan.row_indices)
    assert jnp.array_equal(congruent_plan.column_indices, inner_plan.column_indices)

    prepared_general = la.prepare_sparse_assembly(general_plan, general)
    prepared_congruent = la.prepare_sparse_assembly(congruent_plan, congruent)
    inner_dense = la.materialize(inner, dense_policy)
    assert jnp.allclose(
        la.materialize(prepared_general.operator, dense_policy),
        left[:, None] * inner_dense * right[None, :],
    )
    assert jnp.allclose(
        la.materialize(prepared_congruent.operator, dense_policy),
        left[:, None] * inner_dense * left[None, :],
    )
    assert not prepared_general.operator.properties.certifies("self_adjoint")
    assert prepared_congruent.operator.properties.certifies("self_adjoint")
    assert prepared_congruent.operator.properties.certifies("positive_definite")

    new_inner = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray([6.0, -0.25, 4.0, -0.25, 7.0]),
        source=space,
        target=space,
        properties=spd,
    )
    new_left = jnp.asarray([0.5, 2.5, 1.25])
    new_right = jnp.asarray([1.5, 0.75, 0.5])
    updated = la.TwoSidedScaledLinearOperator(new_inner, new_left, new_right)

    refreshed = jax.jit(la.refresh_sparse_assembly)(prepared_general, updated)
    old_storage = prepared_general.operator.sparse_storage()
    new_storage = refreshed.operator.sparse_storage()
    assert int(refreshed.numeric_version) == 1
    assert refreshed.plan.plan_id == prepared_general.plan.plan_id
    assert jnp.array_equal(old_storage.indptr, new_storage.indptr)
    assert jnp.array_equal(old_storage.indices, new_storage.indices)
    assert jnp.allclose(
        la.materialize(refreshed.operator, dense_policy),
        new_left[:, None] * la.materialize(new_inner, dense_policy) * new_right[None, :],
    )

    changed_relation = phx.sparse.EdgeRelation(
        jnp.asarray([0, 1, 1, 0, 2], dtype=jnp.int32),
        jnp.asarray([0, 0, 1, 2, 2], dtype=jnp.int32),
        source_size=3,
        target_size=3,
    )
    changed_inner = phx.sparse.SparseCoordinateOperator(
        changed_relation,
        jnp.asarray([6.0, -0.25, 4.0, -0.25, 7.0]),
        source=space,
        target=space,
    )
    with pytest.raises(ValueError, match="unchanged relation routes"):
        la.refresh_sparse_assembly(
            prepared_general,
            la.TwoSidedScaledLinearOperator(changed_inner, new_left, new_right),
        )

    prolongation = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(
            jnp.asarray([0, 1, 1], dtype=jnp.int32),
            jnp.asarray([0, 1, 2], dtype=jnp.int32),
            source_size=2,
            target_size=3,
        ),
        jnp.asarray([1.0, 1.0, 0.5]),
        source=la.ArraySpace((2,), dtype=jnp.float64),
        target=space,
    )
    composed = la.transpose(prolongation) @ congruent @ prolongation
    composed_plan = la.plan_sparse_assembly(composed)
    assert not composed_plan.uses_materialization
    assert jnp.allclose(
        la.materialize(
            la.prepare_sparse_assembly(composed_plan, composed).operator,
            la.MaterializationPolicy(max_entries=4, max_bytes=32),
        ),
        la.materialize(composed, la.MaterializationPolicy(max_entries=9, max_bytes=72)),
    )

    opaque = la.FunctionLinearOperator(
        lambda value: inner.mv(value), source=space, target=space
    )
    with pytest.raises(la.LinearCapabilityError, match="materialization policy"):
        la.plan_sparse_assembly(la.TwoSidedScaledLinearOperator(opaque, left, right))


def test_constraint_sparse_reduction_non_euclidean_nan_prolongation_and_reduced_plan() -> (
    None
):
    import numpy as np

    spd_diag = la.OperatorProperties(
        diagonal=True,
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "diagonal": "construction",
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )
    spd = la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )

    # 1. Non-Euclidean DiagonalPairing strips inner-product self-adjointness and
    # definiteness for both coordinate selection (preserving only diagonal) and
    # Galerkin MPC (returning uncertified properties).
    weighted_full = la.ArraySpace(
        (3,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(jnp.asarray([1.0, 2.0, 5.0])),
    )
    weighted_reduced = la.ArraySpace(
        (2,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(jnp.asarray([3.0, 1.0])),
    )
    diag_edge = phx.sparse.EdgeRelation(
        np.asarray([0, 1, 2], dtype=np.int32),
        np.asarray([0, 1, 2], dtype=np.int32),
        source_size=3,
        target_size=3,
    )
    diag_op = phx.sparse.SparseCoordinateOperator(
        diag_edge,
        jnp.asarray([4.0, 5.0, 6.0]),
        source=weighted_full,
        target=weighted_full,
        properties=spd_diag,
    )
    sel_p = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(
            np.asarray([0, 1], dtype=np.int32),
            np.asarray([0, 2], dtype=np.int32),
            source_size=2,
            target_size=3,
        ),
        jnp.ones((2,), dtype=jnp.float64),
        source=weighted_reduced,
        target=weighted_full,
    )
    sel_map = la.ConstraintMap(weighted_full, weighted_reduced, sel_p)
    sel_prepared = sel_map.prepare_sparse_reduction(diag_op)
    sel_refreshed = sel_map.refresh_sparse_reduction(sel_prepared, diag_op)
    for reduced_op in (sel_prepared.operator, sel_refreshed.operator):
        assert reduced_op.properties.diagonal
        assert reduced_op.properties.certifies("diagonal")
        assert not reduced_op.properties.self_adjoint
        assert not reduced_op.properties.positive_semidefinite
        assert not reduced_op.properties.positive_definite

    mpc_p = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(
            np.asarray([0, 1, 0, 1], dtype=np.int32),
            np.asarray([0, 1, 2, 2], dtype=np.int32),
            source_size=2,
            target_size=3,
        ),
        jnp.asarray([1.0, 1.0, 0.5, 0.5]),
        source=weighted_reduced,
        target=weighted_full,
    )
    mpc_map = la.ConstraintMap(weighted_full, weighted_reduced, mpc_p)
    mpc_prepared = mpc_map.prepare_sparse_reduction(diag_op)
    mpc_refreshed = mpc_map.refresh_sparse_reduction(mpc_prepared, diag_op)
    for reduced_op in (mpc_prepared.operator, mpc_refreshed.operator):
        assert not reduced_op.properties.diagonal
        assert not reduced_op.properties.self_adjoint
        assert not reduced_op.properties.positive_semidefinite
        assert not reduced_op.properties.positive_definite

    # 2. NaN or Inf prolongation entry must never certify positive_definite=True.
    euclid_full = la.ArraySpace((3,), dtype=jnp.float64)
    euclid_reduced = la.ArraySpace((2,), dtype=jnp.float64)
    euclid_op = phx.sparse.SparseCoordinateOperator(
        diag_edge,
        jnp.asarray([4.0, 5.0, 6.0]),
        source=euclid_full,
        target=euclid_full,
        properties=spd,
    )
    for bad_value in (float("nan"), float("inf")):
        bad_p = phx.sparse.SparseCoordinateOperator(
            phx.sparse.EdgeRelation(
                np.asarray([0, 1, 0], dtype=np.int32),
                np.asarray([0, 1, 2], dtype=np.int32),
                source_size=2,
                target_size=3,
            ),
            jnp.asarray([1.0, 1.0, bad_value]),
            source=euclid_reduced,
            target=euclid_full,
        )
        bad_map = la.ConstraintMap(euclid_full, euclid_reduced, bad_p)
        bad_prepared = bad_map.prepare_sparse_reduction(euclid_op)
        assert not bad_prepared.operator.properties.positive_definite
        assert not bad_prepared.operator.properties.certifies("positive_definite")

    # 3. Coordinate selection and Galerkin MPC both return reduced-space plans
    # (including non-ascending coordinate selection and DualSpace targets).
    perm_p = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(
            np.asarray([0, 1], dtype=np.int32),
            np.asarray([2, 0], dtype=np.int32),
            source_size=2,
            target_size=3,
        ),
        jnp.ones((2,), dtype=jnp.float64),
        source=euclid_reduced,
        target=euclid_full,
    )
    perm_map = la.ConstraintMap(euclid_full, euclid_reduced, perm_p)
    full_edge = phx.sparse.EdgeRelation(
        np.asarray([0, 1, 2, 0, 1, 0, 2], dtype=np.int32),
        np.asarray([0, 0, 0, 1, 1, 2, 2], dtype=np.int32),
        source_size=3,
        target_size=3,
    )
    full_values = jnp.asarray([4.0, -1.0, 0.25, -1.0, 5.0, 0.25, 6.0])
    dense_policy = la.MaterializationPolicy(max_entries=9, max_bytes=72)
    for dual in (False, True):
        op_target = la.DualSpace(euclid_full) if dual else euclid_full
        red_target = la.DualSpace(euclid_reduced) if dual else euclid_reduced
        op = phx.sparse.SparseCoordinateOperator(
            full_edge,
            full_values,
            source=euclid_full,
            target=op_target,
            properties=la.OperatorProperties() if dual else spd,
        )
        sel_plan = perm_map.plan_sparse_reduction(op)
        assert sel_plan.source.compatible(euclid_reduced)
        assert sel_plan.target.compatible(red_target)
        assert sel_plan.shape == (2, 2)
        assert sel_plan.nnz == 4 < 7
        prepared = perm_map.prepare_sparse_reduction(op, plan=sel_plan)
        assert prepared.plan.plan_id == sel_plan.plan_id
        p_dense = np.asarray([[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]])
        op_dense = np.asarray(la.materialize(op, dense_policy))
        np.testing.assert_allclose(
            np.asarray(la.materialize(prepared.operator, dense_policy)),
            p_dense.T @ op_dense @ p_dense,
            atol=1e-13,
        )
        # Full-space plan is rejected when passed to prepare_sparse_reduction.
        wrong_plan = la.plan_sparse_assembly(op)
        with pytest.raises(ValueError, match="reduced operator spaces"):
            perm_map.prepare_sparse_reduction(op, plan=wrong_plan)


@pytest.mark.strict_jax
def test_linear_solve_float32_accepts_float64_control_tolerances() -> None:
    matrix = jnp.asarray([[4.0, -1.0], [-1.0, 3.0]], dtype=jnp.float32)
    operator = la.DenseLinearOperator(
        matrix,
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    rhs = jnp.asarray([1.0, 2.0], dtype=jnp.float32)
    prepared = la.prepare(
        la.LinearSystem(operator),
        la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(relative=1e-5, absolute=0.0, max_steps=20),
        ),
    )
    control = la.LinearSolveControl(
        relative_tolerance=jnp.asarray(1e-5, dtype=jnp.float64),
        absolute_tolerance=jnp.asarray(0.0, dtype=jnp.float64),
    )
    result = la.solve(prepared, rhs, control=control)
    assert bool(result.successful)
    assert result.value.dtype == jnp.float32
    assert jnp.allclose(result.value, jnp.linalg.solve(matrix, rhs), atol=1e-5)
