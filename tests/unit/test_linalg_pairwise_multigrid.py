#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp
from jax import Array

import phydrax as phx
from phydrax._fingerprint import canonical_fingerprint
from phydrax.linalg._multigrid import (
    _safe_inverse_diagonal,
    CoarseCorrectionScalingKind,
)
from phydrax.linalg._multigrid_setup import (
    _contract_strength_graph,
    _injection_prolongator,
    _merged_pairwise_aggregates,
    _pairwise_match_pass,
    _pairwise_strength_graph,
    PairwiseAggregationHierarchyBuilder,
    PairwiseAggregationPolicy,
    PairwiseMatchingKind,
)


pytestmark = pytest.mark.strict_jax

la = phx.linalg


def _spd_properties() -> la.OperatorProperties:
    return la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
            "positive_semidefinite": "construction",
        },
    )


def _spd_preconditioner_properties() -> la.PreconditionerProperties:
    return la.PreconditionerProperties(
        linear=True,
        stationary=True,
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "linear": "construction",
            "stationary": "construction",
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )


def _poisson_1d_np(size: int) -> sp.csr_matrix:
    diag = np.full((size,), 2.0, dtype=np.float64)
    off = np.full((size - 1,), -1.0, dtype=np.float64)
    dense = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    return sp.csr_matrix(dense, dtype=np.float64)


def _anisotropic_grid_laplacian_csr(
    weights: tuple[float, ...], side: int
) -> sp.csr_matrix:
    chain = _poisson_1d_np(side)
    identity = sp.eye(side, dtype=np.float64, format="csr")
    dimension = len(weights)
    total = sp.csr_matrix((side**dimension, side**dimension), dtype=np.float64)
    for axis, weight in enumerate(weights):
        term = chain if axis == 0 else identity
        for index in range(1, dimension):
            term = sp.kron(term, chain if index == axis else identity, format="csr")
        total = total + weight * term
    total.sum_duplicates()
    total.sort_indices()
    return total


def _sparse_map_from_csr(
    matrix: sp.csr_matrix,
    *,
    properties: la.OperatorProperties | None = None,
) -> phx.sparse.SparseLinearMap:
    coo = matrix.tocoo()
    relation = phx.sparse.EdgeRelation(
        jnp.asarray(coo.col, dtype=jnp.int32),
        jnp.asarray(coo.row, dtype=jnp.int32),
        source_size=matrix.shape[1],
        target_size=matrix.shape[0],
    )
    return phx.sparse.SparseLinearMap(
        relation,
        jnp.asarray(coo.data, dtype=jnp.float64),
        properties=properties,
    )


_BUDGET = la.MaterializationPolicy(max_entries=1_000_000, max_bytes=100_000_000)


def test_cycle_policy_default_cycle_id_unchanged_and_rayleigh_jacobi_distinct() -> None:
    default_policy = la.MultigridCyclePolicy()
    explicit_none = la.MultigridCyclePolicy("v", coarse_correction_scaling="none")
    scaled_policy = la.MultigridCyclePolicy(
        "v", coarse_correction_scaling="rayleigh-jacobi"
    )
    expected_default_id = canonical_fingerprint(
        {"kind": "multigrid-cycle-policy", "cycle": "v"}
    )

    assert default_policy.coarse_correction_scaling == "none"
    assert default_policy.cycle_id == expected_default_id
    assert explicit_none.cycle_id == expected_default_id
    assert scaled_policy.coarse_correction_scaling == "rayleigh-jacobi"
    assert scaled_policy.cycle_id != expected_default_id

    for kind in ("w", "f", "full"):
        expected = canonical_fingerprint(
            {"kind": "multigrid-cycle-policy", "cycle": kind}
        )
        assert la.MultigridCyclePolicy(kind).cycle_id == expected

    with pytest.raises(ValueError, match="coarse_correction_scaling"):
        la.MultigridCyclePolicy(
            "v",
            coarse_correction_scaling="invalid",  # ty: ignore[invalid-argument-type]
        )


def test_pairwise_policy_validation_and_fingerprint_determinism() -> None:
    default_policy = PairwiseAggregationPolicy()
    explicit_scalar = PairwiseAggregationPolicy(block_size=1)
    notay_policy = PairwiseAggregationPolicy(matching_strategy="notay-double")
    block_policy = PairwiseAggregationPolicy(block_size=3)

    assert default_policy.merge_levels == 2
    assert default_policy.strength_threshold == 0.25
    assert default_policy.matching_strategy == "heavy-edge"
    assert default_policy.max_levels == 10
    assert default_policy.minimum_coarse_size == 8
    assert default_policy.pre_smoothing == 1
    assert default_policy.post_smoothing == 1
    assert default_policy.block_size == 1
    assert default_policy.policy_id == explicit_scalar.policy_id
    assert notay_policy.policy_id != default_policy.policy_id
    assert block_policy.policy_id != default_policy.policy_id

    with pytest.raises(ValueError, match="merge_levels"):
        PairwiseAggregationPolicy(merge_levels=0)
    with pytest.raises(TypeError, match="merge_levels"):
        PairwiseAggregationPolicy(merge_levels=True)
    with pytest.raises(ValueError, match="strength_threshold"):
        PairwiseAggregationPolicy(strength_threshold=-0.1)
    with pytest.raises(ValueError, match="strength_threshold"):
        PairwiseAggregationPolicy(strength_threshold=1.1)
    with pytest.raises(TypeError, match="strength_threshold"):
        PairwiseAggregationPolicy(strength_threshold=True)
    with pytest.raises(ValueError, match="matching_strategy"):
        PairwiseAggregationPolicy(
            matching_strategy="unknown",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="max_levels"):
        PairwiseAggregationPolicy(max_levels=1)
    with pytest.raises(ValueError, match="minimum_coarse_size"):
        PairwiseAggregationPolicy(minimum_coarse_size=0)
    with pytest.raises(ValueError, match="pre_smoothing"):
        PairwiseAggregationPolicy(pre_smoothing=-1)
    with pytest.raises(ValueError, match="post_smoothing"):
        PairwiseAggregationPolicy(post_smoothing=-1)
    with pytest.raises(ValueError, match="maximum_grid_complexity"):
        PairwiseAggregationPolicy(maximum_grid_complexity=0.5)
    with pytest.raises(TypeError, match="maximum_grid_complexity"):
        PairwiseAggregationPolicy(maximum_grid_complexity=True)
    with pytest.raises(ValueError, match="maximum_operator_complexity"):
        PairwiseAggregationPolicy(maximum_operator_complexity=0.5)
    with pytest.raises(TypeError, match="maximum_operator_complexity"):
        PairwiseAggregationPolicy(maximum_operator_complexity=False)
    with pytest.raises(ValueError, match="maximum_level_storage_bytes"):
        PairwiseAggregationPolicy(maximum_level_storage_bytes=0)
    with pytest.raises(ValueError, match="block_size"):
        PairwiseAggregationPolicy(block_size=0)
    with pytest.raises(TypeError, match="block_size"):
        PairwiseAggregationPolicy(block_size=True)


def test_merged_pairwise_index_composition_matches_explicit_prolongator_product() -> None:
    matrix = _anisotropic_grid_laplacian_csr((1.0, 1.0), side=8)
    strength0 = _pairwise_strength_graph(matrix, 0.25, "heavy-edge", 1)
    agg0, n0 = _pairwise_match_pass(strength0)
    strength1 = _contract_strength_graph(strength0, agg0, n0)
    agg1, n1 = _pairwise_match_pass(strength1, drop_isolated=False)
    strength2 = _contract_strength_graph(strength1, agg1, n1)
    agg2, n2 = _pairwise_match_pass(strength2, drop_isolated=False)

    p0 = _injection_prolongator(agg0, block_size=1, dtype=np.float64)
    p1 = _injection_prolongator(agg1, block_size=1, dtype=np.float64)
    p2 = _injection_prolongator(agg2, block_size=1, dtype=np.float64)

    merged2, count2 = _merged_pairwise_aggregates(
        matrix,
        merge_levels=2,
        threshold=0.25,
        strategy="heavy-edge",
        block_size=1,
        minimum_coarse_size=1,
    )
    merged3, count3 = _merged_pairwise_aggregates(
        matrix,
        merge_levels=3,
        threshold=0.25,
        strategy="heavy-edge",
        block_size=1,
        minimum_coarse_size=1,
    )

    assert count2 == n1
    assert count3 == n2
    np.testing.assert_array_equal(
        _injection_prolongator(merged2, block_size=1, dtype=np.float64).toarray(),
        (p0 @ p1).toarray(),
    )
    np.testing.assert_array_equal(
        _injection_prolongator(merged3, block_size=1, dtype=np.float64).toarray(),
        (p0 @ p1 @ p2).toarray(),
    )


@pytest.mark.parametrize(
    ("dimension", "side", "merge_levels", "strategy"),
    [
        (2, 16, 1, "heavy-edge"),
        (2, 16, 2, "heavy-edge"),
        (2, 16, 3, "heavy-edge"),
        (2, 16, 2, "notay-double"),
        (3, 6, 2, "heavy-edge"),
        (3, 6, 3, "heavy-edge"),
        (3, 6, 2, "notay-double"),
    ],
    ids=[
        "2d-merge1-heavy",
        "2d-merge2-heavy",
        "2d-merge3-heavy",
        "2d-merge2-notay",
        "3d-merge2-heavy",
        "3d-merge3-heavy",
        "3d-merge2-notay",
    ],
)
def test_pairwise_aggregation_isotropic_2d_and_3d_poisson(
    dimension: int,
    side: int,
    merge_levels: int,
    strategy: PairwiseMatchingKind,
) -> None:
    csr = _anisotropic_grid_laplacian_csr((1.0,) * dimension, side=side)
    operator = _sparse_map_from_csr(csr, properties=_spd_properties())
    builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(
            merge_levels=merge_levels,
            matching_strategy=strategy,
            minimum_coarse_size=8,
        ),
        la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
        la.DenseInversePreconditionerBuilder(),
        properties=_spd_preconditioner_properties(),
    )
    estimate = builder.cost_for(operator, materialization=_BUDGET)
    hierarchy = builder.prepare_hierarchy(operator, materialization=_BUDGET)
    diagnostics = hierarchy.diagnostics
    dims = diagnostics.level_dimensions

    assert estimate.accepted
    assert (
        estimate.storage_bytes + diagnostics.level_storage_bytes[0]
        == diagnostics.prepared_state_bytes
    )
    assert len(dims) >= 2
    assert all(fine > coarse for fine, coarse in zip(dims, dims[1:]))
    assert diagnostics.prolongation_spectral_radii == ()
    assert diagnostics.operator_complexity is not None
    complexity_cap = 2.6 if merge_levels == 1 else 1.75
    assert diagnostics.operator_complexity < complexity_cap

    rhs = jnp.sin(jnp.arange(csr.shape[0], dtype=jnp.float64) + 0.5)
    action = la.MultigridPreconditioner(hierarchy)
    result = la.solve(
        la.LinearSystem(operator),
        rhs,
        policy=la.LinearSolvePolicy(
            la.PCG(),
            preconditioning=la.PreconditioningPolicy(action),
            tolerance=la.TolerancePolicy(relative=1e-8, absolute=0.0, max_steps=120),
            differentiation=la.DifferentiationPolicy("none"),
        ),
    )
    assert bool(result.successful)
    assert float(result.diagnostics.relative_residual) < 1e-8


@pytest.mark.parametrize("strategy", ["heavy-edge", "notay-double"])
def test_pairwise_aggregation_anisotropic_1000_to_1_poisson(
    strategy: PairwiseMatchingKind,
) -> None:
    for weights, side in (((1000.0, 1.0), 16), ((1000.0, 1.0, 1.0), 6)):
        csr = _anisotropic_grid_laplacian_csr(weights, side=side)
        operator = _sparse_map_from_csr(csr, properties=_spd_properties())
        builder = PairwiseAggregationHierarchyBuilder(
            PairwiseAggregationPolicy(
                merge_levels=2,
                strength_threshold=0.25,
                matching_strategy=strategy,
                minimum_coarse_size=8,
            ),
            la.GaussSeidelPreconditionerBuilder(direction="symmetric"),
            la.DenseInversePreconditionerBuilder(),
            properties=_spd_preconditioner_properties(),
        )
        hierarchy = builder.prepare_hierarchy(operator, materialization=_BUDGET)
        diagnostics = hierarchy.diagnostics
        assert diagnostics.operator_complexity is not None
        assert diagnostics.operator_complexity < 1.8

        rhs = jnp.cos(jnp.arange(csr.shape[0], dtype=jnp.float64) + 0.25)
        action = la.MultigridPreconditioner(hierarchy)
        result = la.solve(
            la.LinearSystem(operator),
            rhs,
            policy=la.LinearSolvePolicy(
                la.PCG(),
                preconditioning=la.PreconditioningPolicy(action),
                tolerance=la.TolerancePolicy(relative=1e-8, absolute=0.0, max_steps=100),
                differentiation=la.DifferentiationPolicy("none"),
            ),
        )
        assert bool(result.successful)
        assert float(result.diagnostics.relative_residual) < 1e-8


def test_pairwise_aggregation_nodal_block_vector_system() -> None:
    side = 4
    scalar_3d = _anisotropic_grid_laplacian_csr((1.0, 1.0, 1.0), side=side)
    coupling = sp.csr_matrix(
        np.asarray(
            [[2.0, 0.35, 0.2], [0.35, 2.0, 0.3], [0.2, 0.3, 2.0]],
            dtype=np.float64,
        )
    )
    coupled = (
        sp.kron(scalar_3d, coupling, format="csr")
        + 0.1 * sp.eye(3 * side**3, dtype=np.float64, format="csr")
    ).tocsr()
    coupled.sum_duplicates()
    coupled.sort_indices()
    operator = _sparse_map_from_csr(coupled, properties=_spd_properties())
    builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(
            merge_levels=2,
            max_levels=5,
            minimum_coarse_size=12,
            block_size=3,
        ),
        la.BlockJacobiPreconditionerBuilder(3, relaxation=2.0 / 3.0),
        la.DenseInversePreconditionerBuilder(),
        properties=_spd_preconditioner_properties(),
    )
    hierarchy = builder.prepare_hierarchy(operator, materialization=_BUDGET)
    dims = hierarchy.diagnostics.level_dimensions
    assert len(dims) >= 2
    assert all(dim % 3 == 0 for dim in dims)
    assert all(fine > coarse for fine, coarse in zip(dims, dims[1:]))
    for assignment in hierarchy.diagnostics.aggregate_assignments:
        grouped = np.asarray(assignment, dtype=np.int64).reshape((-1, 3))
        assert np.all(grouped[:, 0] == grouped[:, 1])
        assert np.all(grouped[:, 0] == grouped[:, 2])

    rhs = jnp.sin(jnp.arange(coupled.shape[0], dtype=jnp.float64))
    action = la.MultigridPreconditioner(hierarchy)
    result = la.solve(
        la.LinearSystem(operator),
        rhs,
        policy=la.LinearSolvePolicy(
            la.PCG(),
            preconditioning=la.PreconditioningPolicy(action),
            tolerance=la.TolerancePolicy(relative=1e-8, absolute=0.0, max_steps=100),
            differentiation=la.DifferentiationPolicy("none"),
        ),
    )
    assert bool(result.successful)
    assert float(result.diagnostics.relative_residual) < 1e-8

    non_divisible = _sparse_map_from_csr(_poisson_1d_np(10), properties=_spd_properties())
    bad_builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(block_size=3, minimum_coarse_size=2),
        la.JacobiPreconditionerBuilder(),
        la.DenseInversePreconditionerBuilder(),
    )
    planned = bad_builder.plan_setup(non_divisible, materialization=_BUDGET)
    assert not planned.cost.accepted
    assert "divisible by block_size" in planned.cost.reason


def test_pairwise_aggregation_edge_cases_isolated_rows_small_system_and_nonsymmetric() -> (
    None
):
    # 1. Isolated zero-off-diagonal rows stay unaggregated (label -1) and solve cleanly.
    base = _anisotropic_grid_laplacian_csr((1.0, 1.0), side=6).toarray()
    isolated_indices = (0, 17, 35)
    for row in isolated_indices:
        base[row, :] = 0.0
        base[:, row] = 0.0
        base[row, row] = 5.0
    iso_op = _sparse_map_from_csr(sp.csr_matrix(base), properties=_spd_properties())
    iso_builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(merge_levels=2, minimum_coarse_size=4),
        la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
        la.DenseInversePreconditionerBuilder(),
        properties=_spd_preconditioner_properties(),
    )
    iso_hierarchy = iso_builder.prepare_hierarchy(iso_op, materialization=_BUDGET)
    fine_assignment = iso_hierarchy.diagnostics.aggregate_assignments[0]
    for row in isolated_indices:
        assert fine_assignment[row] == -1
    assert any(label >= 0 for label in fine_assignment)
    iso_rhs = jnp.linspace(-1.0, 1.0, base.shape[0], dtype=jnp.float64)
    iso_result = la.solve(
        la.LinearSystem(iso_op),
        iso_rhs,
        policy=la.LinearSolvePolicy(
            la.PCG(),
            preconditioning=la.PreconditioningPolicy(
                la.MultigridPreconditioner(iso_hierarchy)
            ),
            tolerance=la.TolerancePolicy(relative=1e-8, absolute=0.0, max_steps=100),
            differentiation=la.DifferentiationPolicy("none"),
        ),
    )
    assert bool(iso_result.successful)

    # 2. Small system at or below minimum_coarse_size is rejected cleanly.
    small_op = _sparse_map_from_csr(_poisson_1d_np(6), properties=_spd_properties())
    small_builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(minimum_coarse_size=8),
        la.JacobiPreconditionerBuilder(),
        la.DenseInversePreconditionerBuilder(),
    )
    small_plan = small_builder.plan_setup(small_op, materialization=_BUDGET)
    assert not small_plan.cost.accepted
    with pytest.raises(la.LinearCapabilityError, match="minimum-coarse-size"):
        small_builder.prepare_hierarchy(small_op, materialization=_BUDGET)

    # 3. Non-symmetric 2D convection-diffusion solves cleanly with GMRES/FGMRES.
    side = 10
    cd_1d = sp.csr_matrix(
        np.diag(np.full((side,), 3.0, dtype=np.float64))
        + np.diag(np.full((side - 1,), -1.4, dtype=np.float64), -1)
        + np.diag(np.full((side - 1,), -0.6, dtype=np.float64), 1),
        dtype=np.float64,
    )
    ident = sp.eye(side, dtype=np.float64, format="csr")
    cd_2d = (
        sp.kron(cd_1d, ident, format="csr") + sp.kron(ident, cd_1d, format="csr")
    ).tocsr()
    cd_2d.sum_duplicates()
    cd_2d.sort_indices()
    cd_op = _sparse_map_from_csr(cd_2d)
    cd_builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(
            merge_levels=2,
            matching_strategy="notay-double",
            minimum_coarse_size=8,
        ),
        la.GaussSeidelPreconditionerBuilder(direction="forward"),
        la.DenseInversePreconditionerBuilder(),
    )
    cd_rhs = jnp.sin(jnp.arange(cd_2d.shape[0], dtype=jnp.float64) + 0.1)
    cd_result = la.solve(
        la.LinearSystem(cd_op),
        cd_rhs,
        policy=la.LinearSolvePolicy(
            la.FGMRES(restart=30),
            preconditioning=la.PreconditioningPolicy(cd_builder),
            tolerance=la.TolerancePolicy(relative=1e-8, absolute=0.0, max_steps=100),
            differentiation=la.DifferentiationPolicy("none"),
        ),
    )
    assert bool(cd_result.successful)
    assert float(cd_result.diagnostics.relative_residual) < 1e-8


@pytest.mark.parametrize(
    "refresh_mode",
    [
        "rebuild-all",
        "reuse-aggregates",
        "reuse-transfers",
        "reuse-symbolic-sparse-products",
    ],
)
def test_pairwise_aggregation_all_four_refresh_modes_and_jit_traceability(
    refresh_mode: la.MultigridRefreshMode,
) -> None:
    csr = _anisotropic_grid_laplacian_csr((1.0, 1.0), side=10)
    operator = _sparse_map_from_csr(csr, properties=_spd_properties())
    assert isinstance(operator.relation, phx.sparse.EdgeRelation)
    diag_mask = operator.relation.source_indices == operator.relation.target_indices
    shift = jnp.where(
        diag_mask,
        jnp.full(operator.coefficients.shape, 0.35, dtype=jnp.float64),
        jnp.zeros(operator.coefficients.shape, dtype=jnp.float64),
    )
    builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(merge_levels=2, minimum_coarse_size=8),
        la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
        la.DenseInversePreconditionerBuilder(),
        refresh_mode=refresh_mode,
        properties=_spd_preconditioner_properties(),
    )
    action = builder.prepare(operator, materialization=_BUDGET)
    assert isinstance(action, la.MultigridPreconditioner)
    residual = jnp.cos(jnp.arange(csr.shape[0], dtype=jnp.float64))

    updated_operator = eqx.tree_at(
        lambda op: op.coefficients,
        operator,
        operator.coefficients * 1.5 + shift,
    )
    refreshed = builder.refresh(action, updated_operator, materialization=_BUDGET)
    assert isinstance(refreshed, la.MultigridPreconditioner)
    assert not jnp.allclose(refreshed.apply(residual), action.apply(residual))

    if refresh_mode == "rebuild-all":
        assert all(value is None for value in refreshed.hierarchy.sparse_assemblies)
        assert any(
            "aggregates-rebuilt" in decision
            for decision in refreshed.hierarchy.diagnostics.reuse_decisions
        )
    elif refresh_mode == "reuse-aggregates":
        assert refreshed.hierarchy.diagnostics.aggregate_assignments == (
            action.hierarchy.diagnostics.aggregate_assignments
        )
        assert any(
            "aggregates-reused" in decision
            for decision in refreshed.hierarchy.diagnostics.reuse_decisions
        )
    else:
        if refresh_mode == "reuse-symbolic-sparse-products":
            assert all(value is not None for value in action.hierarchy.sparse_assemblies)
            for old_asm, new_asm in zip(
                action.hierarchy.sparse_assemblies,
                refreshed.hierarchy.sparse_assemblies,
                strict=True,
            ):
                assert old_asm is not None and new_asm is not None
                assert new_asm.plan.plan_id == old_asm.plan.plan_id
                assert new_asm.numeric_version == 1
            assert any(
                "sparse-route-reused;coarse-values-refreshed" in decision
                for decision in refreshed.hierarchy.diagnostics.reuse_decisions
            )
        else:
            assert any(
                "transfers-reused;coarse-values-recomputed" in decision
                for decision in refreshed.hierarchy.diagnostics.reuse_decisions
            )

        def refresh_and_apply(scale: Array, offset: Array, vec: Array) -> Array:
            changed = eqx.tree_at(
                lambda op: op.coefficients,
                operator,
                operator.coefficients * scale + offset,
            )
            return builder.refresh(action, changed, materialization=_BUDGET).apply(vec)

        eager = refresh_and_apply(jnp.asarray(1.5, dtype=jnp.float64), shift, residual)
        traced = jax.jit(refresh_and_apply)(
            jnp.asarray(1.5, dtype=jnp.float64), shift, residual
        )
        scaled = jax.jit(refresh_and_apply)(
            jnp.asarray(2.0, dtype=jnp.float64), jnp.zeros_like(shift), residual
        )
        assert jnp.allclose(traced, eager, rtol=0.0, atol=1e-13)
        assert jnp.allclose(2.0 * scaled, action.apply(residual), rtol=0.0, atol=1e-12)


def test_rayleigh_jacobi_properties_plan_admission_and_validation() -> None:
    csr = _anisotropic_grid_laplacian_csr((1.0, 1.0), side=8)
    operator = _sparse_map_from_csr(csr, properties=_spd_properties())
    rj_policy = la.MultigridCyclePolicy("v", coarse_correction_scaling="rayleigh-jacobi")

    # Caller-supplied properties claiming linear/stationary/SA/PD must be refused.
    for bad_props in (
        la.PreconditionerProperties(linear=True),
        la.PreconditionerProperties(stationary=True),
        _spd_preconditioner_properties(),
    ):
        with pytest.raises(ValueError, match="nonlinear and nonstationary"):
            PairwiseAggregationHierarchyBuilder(
                PairwiseAggregationPolicy(merge_levels=2, minimum_coarse_size=4),
                la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
                la.DenseInversePreconditionerBuilder(),
                properties=bad_props,
                cycle_policy=rj_policy,
            )

    builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(merge_levels=2, minimum_coarse_size=4),
        la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
        la.DenseInversePreconditionerBuilder(),
        cycle_policy=rj_policy,
    )
    planned_props = builder.properties_for(operator)
    assert (
        planned_props.linear,
        planned_props.stationary,
        planned_props.self_adjoint,
        planned_props.positive_definite,
    ) == (False, False, False, False)

    action = builder.prepare(operator, materialization=_BUDGET)
    assert isinstance(action, la.MultigridPreconditioner)
    assert (
        action.properties.linear,
        action.properties.stationary,
        action.properties.self_adjoint,
        action.properties.positive_definite,
    ) == (False, False, False, False)

    # Storage cost accounting matches prepared_state_bytes including inv-diag leaves.
    estimate = builder.cost_for(operator, materialization=_BUDGET)
    assert (
        estimate.storage_bytes + action.hierarchy.diagnostics.level_storage_bytes[0]
        == action.hierarchy.diagnostics.prepared_state_bytes
    )

    # LinearSolvePlan refuses PCG, MINRES, GMRES, BiCGStab, and admits FGMRES + Auto.
    problem = la.LinearSystem(operator)
    for precond in (builder, action):
        precond_policy = la.PreconditioningPolicy(precond)
        for rigid_method in (la.PCG(), la.MINRES(), la.GMRES(), la.BiCGStab()):
            with pytest.raises(ValueError):
                la.plan(
                    problem,
                    la.LinearSolvePolicy(
                        rigid_method,
                        preconditioning=precond_policy,
                        materialization=_BUDGET,
                    ),
                )
        fgmres_plan = la.plan(
            problem,
            la.LinearSolvePolicy(
                la.FGMRES(restart=20),
                preconditioning=precond_policy,
                materialization=_BUDGET,
            ),
        )
        assert fgmres_plan.method == "fgmres"
        auto_plan = la.plan(
            problem,
            la.LinearSolvePolicy(
                la.AutoLinearMethod(),
                preconditioning=precond_policy,
                materialization=_BUDGET,
            ),
        )
        assert auto_plan.method == "fgmres"

    # Standalone multigrid application works directly.
    rhs = jnp.sin(jnp.arange(csr.shape[0], dtype=jnp.float64))
    standalone = action.apply(rhs)
    assert jnp.all(jnp.isfinite(standalone))

    # Hierarchy without coarse_scale_inv_diagonal is refused under rayleigh-jacobi.
    plain_hierarchy = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(merge_levels=2, minimum_coarse_size=4),
        la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
        la.DenseInversePreconditionerBuilder(),
    ).prepare_hierarchy(operator, materialization=_BUDGET)
    with pytest.raises(ValueError, match="coarse_scale_inv_diagonal"):
        la.MultigridPreconditioner(plain_hierarchy, cycle_policy=rj_policy)

    # MultigridLevel validates coarse_scale_inv_diagonal type, dtype, and shape.
    space = la.ArraySpace((4,), dtype=jnp.float64)
    small_op = la.DenseLinearOperator(
        jnp.eye(4, dtype=jnp.float64) * 2.0, source=space, target=space
    )
    ident = la.IdentityPreconditioner(space)
    with pytest.raises(TypeError, match="JAX Array"):
        la.MultigridLevel(
            small_op,
            ident,
            coarse_scale_inv_diagonal=[0.5, 0.5, 0.5, 0.5],  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="dtype"):
        la.MultigridLevel(
            small_op,
            ident,
            coarse_scale_inv_diagonal=jnp.ones((4,), dtype=jnp.float32),
        )
    with pytest.raises(ValueError, match="shape/size"):
        la.MultigridLevel(
            small_op,
            ident,
            coarse_scale_inv_diagonal=jnp.ones((3,), dtype=jnp.float64),
        )


def test_rayleigh_jacobi_exact_formula_complex_2d_space_zero_diag_and_ad_safety() -> None:
    # 1. Exact formula on 2D ArraySpace((2, 2)) with zero pre/post smoothing.
    fine_space = la.ArraySpace((2, 2), dtype=jnp.float64)
    coarse_space = la.ArraySpace((2,), dtype=jnp.float64)
    a_mat = jnp.asarray(
        [
            [4.0, -1.0, -0.5, 0.0],
            [-1.0, 4.0, 0.0, -0.5],
            [-0.5, 0.0, 3.0, -1.0],
            [0.0, -0.5, -1.0, 3.0],
        ],
        dtype=jnp.float64,
    )
    p_mat = jnp.asarray(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=jnp.float64
    )
    a_op = la.DenseLinearOperator(a_mat, source=fine_space, target=fine_space)
    p_op = la.DenseLinearOperator(p_mat, source=coarse_space, target=fine_space)
    r_op = la.DenseLinearOperator(p_mat.T, source=fine_space, target=coarse_space)
    ac_mat = p_mat.T @ a_mat @ p_mat
    ac_op = la.DenseLinearOperator(ac_mat, source=coarse_space, target=coarse_space)
    inv_diag = _safe_inverse_diagonal(jnp.diag(a_mat)).reshape((2, 2))
    hierarchy = la.MultigridHierarchy(
        (
            la.MultigridLevel(
                a_op,
                la.IdentityPreconditioner(fine_space),
                restriction=r_op,
                prolongation=p_op,
                pre_smoothing=0,
                post_smoothing=0,
                coarse_scale_inv_diagonal=inv_diag,
            ),
            la.MultigridLevel(
                ac_op,
                la.DenseInversePreconditionerBuilder().prepare(
                    ac_op, materialization=_BUDGET
                ),
            ),
        )
    )
    scaling: CoarseCorrectionScalingKind = "rayleigh-jacobi"
    mg = la.MultigridPreconditioner(
        hierarchy,
        cycle_policy=la.MultigridCyclePolicy("v", coarse_correction_scaling=scaling),
    )
    rhs = jnp.asarray([[1.2, -0.4], [0.7, -1.5]], dtype=jnp.float64)
    actual = mg.apply(rhs)

    # Independent reference calculation.
    r_flat = rhs.reshape((-1,))
    e_c = jnp.linalg.solve(ac_mat, p_mat.T @ r_flat)
    d_flat = p_mat @ e_c
    ad_flat = a_mat @ d_flat
    sf = jnp.vdot(d_flat, r_flat) / jnp.vdot(d_flat, ad_flat)
    expected = (sf * d_flat + (1.0 / jnp.diag(a_mat)) * (r_flat - sf * ad_flat)).reshape(
        (2, 2)
    )
    assert jnp.allclose(actual, expected, rtol=1e-13, atol=1e-13)

    # 2. Complex Hermitian operator preserves dtype and exact inner-product scaling.
    c_fine = la.ArraySpace((4,), dtype=jnp.complex128)
    c_coarse = la.ArraySpace((2,), dtype=jnp.complex128)
    c_mat = jnp.asarray(
        [
            [5.0 + 0.0j, -1.0 + 0.5j, 0.0j, 0.0j],
            [-1.0 - 0.5j, 5.0 + 0.0j, -0.5 + 0.2j, 0.0j],
            [0.0j, -0.5 - 0.2j, 4.0 + 0.0j, -1.0 + 0.3j],
            [0.0j, 0.0j, -1.0 - 0.3j, 4.0 + 0.0j],
        ],
        dtype=jnp.complex128,
    )
    cp_mat = p_mat.astype(jnp.complex128)
    c_op = la.DenseLinearOperator(c_mat, source=c_fine, target=c_fine)
    cp_op = la.DenseLinearOperator(cp_mat, source=c_coarse, target=c_fine)
    cr_op = la.DenseLinearOperator(cp_mat.conj().T, source=c_fine, target=c_coarse)
    cac_mat = cp_mat.conj().T @ c_mat @ cp_mat
    cac_op = la.DenseLinearOperator(cac_mat, source=c_coarse, target=c_coarse)
    c_hierarchy = la.MultigridHierarchy(
        (
            la.MultigridLevel(
                c_op,
                la.IdentityPreconditioner(c_fine),
                restriction=cr_op,
                prolongation=cp_op,
                pre_smoothing=0,
                post_smoothing=0,
                coarse_scale_inv_diagonal=_safe_inverse_diagonal(jnp.diag(c_mat)),
            ),
            la.MultigridLevel(
                cac_op,
                la.DenseInversePreconditionerBuilder().prepare(
                    cac_op, materialization=_BUDGET
                ),
            ),
        )
    )
    c_mg = la.MultigridPreconditioner(
        c_hierarchy,
        cycle_policy=la.MultigridCyclePolicy("v", coarse_correction_scaling=scaling),
    )
    c_rhs = jnp.asarray(
        [1.0 + 0.5j, -0.5 + 1.2j, 0.3 - 0.8j, -1.1 + 0.4j], dtype=jnp.complex128
    )
    c_out = c_mg.apply(c_rhs)
    assert c_out.dtype == jnp.complex128
    assert jnp.all(jnp.isfinite(c_out))
    c_ec = jnp.linalg.solve(cac_mat, cp_mat.conj().T @ c_rhs)
    c_d = cp_mat @ c_ec
    c_ad = c_mat @ c_d
    c_sf = jnp.vdot(c_d, c_rhs) / jnp.vdot(c_d, c_ad)
    c_expected = c_sf * c_d + (1.0 / jnp.diag(c_mat)) * (c_rhs - c_sf * c_ad)
    assert jnp.allclose(c_out, c_expected, rtol=1e-13, atol=1e-13)

    # 3. Zero diagonal entry AND zero Rayleigh denominator (den == 0) stay finite & AD-safe.
    z_fine = la.ArraySpace((4,), dtype=jnp.float64)
    z_coarse = la.ArraySpace((2,), dtype=jnp.float64)
    z_mat = jnp.asarray(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 3.0, -1.0, 0.0],
            [0.0, -1.0, 3.0, -1.0],
            [0.0, 0.0, -1.0, 2.0],
        ],
        dtype=jnp.float64,
    )
    z_op = la.DenseLinearOperator(z_mat, source=z_fine, target=z_fine)
    zp_op = la.DenseLinearOperator(p_mat, source=z_coarse, target=z_fine)
    zr_op = la.DenseLinearOperator(p_mat.T, source=z_fine, target=z_coarse)
    zac_op = la.DenseLinearOperator(
        p_mat.T @ z_mat @ p_mat, source=z_coarse, target=z_coarse
    )

    def apply_zero_diag(rhs_vec: Array) -> Array:
        z_hierarchy = la.MultigridHierarchy(
            (
                la.MultigridLevel(
                    z_op,
                    la.IdentityPreconditioner(z_fine),
                    restriction=zr_op,
                    prolongation=zp_op,
                    pre_smoothing=0,
                    post_smoothing=0,
                    coarse_scale_inv_diagonal=_safe_inverse_diagonal(jnp.diag(z_mat)),
                ),
                la.MultigridLevel(
                    zac_op,
                    la.IdentityPreconditioner(z_coarse),
                ),
            )
        )
        z_mg = la.MultigridPreconditioner(
            z_hierarchy,
            cycle_policy=la.MultigridCyclePolicy(
                "v", coarse_correction_scaling="rayleigh-jacobi"
            ),
        )
        return jnp.sum(z_mg.apply(rhs_vec))

    # Zero RHS triggers den == 0 AND zero diagonal entry z_mat[0, 0] == 0.
    zero_rhs = jnp.zeros((4,), dtype=jnp.float64)
    zero_val = apply_zero_diag(zero_rhs)
    zero_grad = jax.grad(apply_zero_diag)(zero_rhs)
    assert jnp.isfinite(zero_val)
    assert jnp.all(jnp.isfinite(zero_grad))

    # Orthogonal RHS where R @ rhs == 0 also triggers d == 0, den == 0 with nonzero defect.
    orth_rhs = jnp.asarray([1.0, -1.0, 2.0, -2.0], dtype=jnp.float64)
    orth_val = apply_zero_diag(orth_rhs)
    orth_grad = jax.grad(apply_zero_diag)(orth_rhs)
    assert jnp.isfinite(orth_val)
    assert jnp.all(jnp.isfinite(orth_grad))


@pytest.mark.parametrize(
    ("dimension", "side"),
    [(2, 16), (3, 6)],
    ids=["2d-poisson", "3d-poisson"],
)
def test_rayleigh_jacobi_fgmres_convergence_2d_3d_poisson_and_jit_refresh(
    dimension: int, side: int
) -> None:
    csr = _anisotropic_grid_laplacian_csr((1.0,) * dimension, side=side)
    operator = _sparse_map_from_csr(csr, properties=_spd_properties())
    builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(merge_levels=2, minimum_coarse_size=8),
        la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
        la.DenseInversePreconditionerBuilder(),
        cycle_policy=la.MultigridCyclePolicy(
            "v", coarse_correction_scaling="rayleigh-jacobi"
        ),
        refresh_mode="reuse-symbolic-sparse-products",
    )
    rhs = jnp.sin(jnp.arange(csr.shape[0], dtype=jnp.float64) + 0.3)
    result = la.solve(
        la.LinearSystem(operator),
        rhs,
        policy=la.LinearSolvePolicy(
            la.FGMRES(restart=30),
            preconditioning=la.PreconditioningPolicy(builder),
            tolerance=la.TolerancePolicy(relative=1e-8, absolute=0.0, max_steps=100),
            differentiation=la.DifferentiationPolicy("none"),
            materialization=_BUDGET,
        ),
    )
    assert bool(result.successful)
    assert float(result.diagnostics.relative_residual) < 1e-8

    # Refresh inside jax.jit updates both coarse Galerkin values and coarse_scale_inv_diagonal.
    action = builder.prepare(operator, materialization=_BUDGET)
    assert isinstance(action, la.MultigridPreconditioner)
    assert isinstance(operator.relation, phx.sparse.EdgeRelation)
    diag_mask = operator.relation.source_indices == operator.relation.target_indices
    shift = jnp.where(
        diag_mask,
        jnp.full(operator.coefficients.shape, 0.4, dtype=jnp.float64),
        jnp.zeros(operator.coefficients.shape, dtype=jnp.float64),
    )

    def refresh_and_apply(scale: Array, offset: Array, vec: Array) -> Array:
        changed = eqx.tree_at(
            lambda op: op.coefficients,
            operator,
            operator.coefficients * scale + offset,
        )
        return builder.refresh(action, changed, materialization=_BUDGET).apply(vec)

    eager = refresh_and_apply(jnp.asarray(1.5, dtype=jnp.float64), shift, rhs)
    traced = jax.jit(refresh_and_apply)(jnp.asarray(1.5, dtype=jnp.float64), shift, rhs)
    scaled = jax.jit(refresh_and_apply)(
        jnp.asarray(2.0, dtype=jnp.float64), jnp.zeros_like(shift), rhs
    )
    assert jnp.allclose(traced, eager, rtol=0.0, atol=1e-13)
    assert not jnp.allclose(eager, action.apply(rhs))
    # Homogeneous of degree -1 in the operator: scaling A -> 2A scales M(r) -> 0.5 M(r).
    assert jnp.allclose(2.0 * scaled, action.apply(rhs), rtol=0.0, atol=1e-12)


def test_pairwise_aggregation_resource_limit_refusals() -> None:
    csr = _anisotropic_grid_laplacian_csr((1.0, 1.0), side=10)
    operator = _sparse_map_from_csr(csr, properties=_spd_properties())

    for kwargs, expected_fragment in (
        ({"maximum_grid_complexity": 1.01}, "Grid complexity"),
        ({"maximum_operator_complexity": 1.01}, "Operator complexity"),
        ({"maximum_level_storage_bytes": 64}, "Level 0 storage"),
    ):
        builder = PairwiseAggregationHierarchyBuilder(
            PairwiseAggregationPolicy(
                merge_levels=2,
                minimum_coarse_size=8,
                **kwargs,  # ty: ignore[invalid-argument-type]
            ),
            la.JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
            la.DenseInversePreconditionerBuilder(),
        )
        estimate = builder.cost_for(operator, materialization=_BUDGET)
        assert not estimate.accepted
        assert expected_fragment in estimate.reason
        with pytest.raises(la.LinearCapabilityError, match=expected_fragment):
            builder.prepare_hierarchy(operator, materialization=_BUDGET)


def test_pairwise_aggregation_zero_dimension_operator_refuses_cleanly() -> None:
    zero_space = la.ArraySpace((0,), dtype=jnp.float64)
    zero_op = la.DenseLinearOperator(
        jnp.zeros((0, 0), dtype=jnp.float64),
        source=zero_space,
        target=zero_space,
        properties=_spd_properties(),
    )
    builder = PairwiseAggregationHierarchyBuilder(
        PairwiseAggregationPolicy(minimum_coarse_size=1),
        la.JacobiPreconditionerBuilder(),
        la.DenseInversePreconditionerBuilder(),
    )
    estimate = builder.cost_for(zero_op, materialization=_BUDGET)
    assert not estimate.accepted
    with pytest.raises(la.LinearCapabilityError):
        builder.prepare_hierarchy(zero_op, materialization=_BUDGET)


def test_rayleigh_jacobi_cost_for_checks_diagonal_materialization_admissibility() -> None:
    fine_space = la.ArraySpace((4,), dtype=jnp.float64)
    coarse_space = la.ArraySpace((2,), dtype=jnp.float64)
    a_mat = jnp.asarray(
        [
            [4.0, -1.0, 0.0, 0.0],
            [-1.0, 4.0, -1.0, 0.0],
            [0.0, -1.0, 4.0, -1.0],
            [0.0, 0.0, -1.0, 4.0],
        ],
        dtype=jnp.float64,
    )
    p_mat = jnp.asarray(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]], dtype=jnp.float64
    )
    func_op = la.FunctionLinearOperator(
        lambda vec: a_mat @ vec,
        source=fine_space,
        target=fine_space,
        properties=_spd_properties(),
    )
    p_op = la.DenseLinearOperator(p_mat, source=coarse_space, target=fine_space)
    r_op = la.DenseLinearOperator(p_mat.T, source=fine_space, target=coarse_space)
    ac_op = la.DenseLinearOperator(
        p_mat.T @ a_mat @ p_mat, source=coarse_space, target=coarse_space
    )
    rj_policy = la.MultigridCyclePolicy("v", coarse_correction_scaling="rayleigh-jacobi")
    tight_budget = la.MaterializationPolicy(max_entries=1, max_bytes=8)
    admissible_budget = la.MaterializationPolicy(max_entries=16, max_bytes=128)

    explicit_builder = la.MultigridHierarchyBuilder(
        (
            la.MultigridLevelBuilder(
                func_op,
                la.IdentityPreconditioner(fine_space),
                restriction=r_op,
                prolongation=p_op,
            ),
            la.MultigridLevelBuilder(
                ac_op,
                la.IdentityPreconditioner(coarse_space),
            ),
        ),
        cycle_policy=rj_policy,
    )
    galerkin_builder = la.GalerkinHierarchyBuilder(
        ((r_op, p_op),),
        (la.IdentityPreconditioner(fine_space),),
        la.IdentityPreconditioner(coarse_space),
        cycle_policy=rj_policy,
    )

    for builder in (explicit_builder, galerkin_builder):
        rejected = builder.cost_for(func_op, materialization=tight_budget)
        assert not rejected.accepted
        assert "rayleigh-jacobi diagonal" in rejected.reason
        with pytest.raises(la.LinearCapabilityError):
            builder.prepare_hierarchy(func_op, materialization=tight_budget)

        accepted = builder.cost_for(func_op, materialization=admissible_budget)
        assert accepted.accepted
        assert accepted.preparation_workspace_bytes >= 16 * 8
        assert accepted.setup_matvec_count >= 4

    # MultigridHierarchyBuilder keeps base_properties on the prepared MultigridHierarchy
    # while builder.properties, properties_for, and prepare().properties stay nonstationary/nonlinear.
    assert (
        explicit_builder.properties.linear,
        explicit_builder.properties.stationary,
        explicit_builder.properties.self_adjoint,
        explicit_builder.properties.positive_definite,
    ) == (False, False, False, False)
    props_for = explicit_builder.properties_for(func_op)
    assert (
        props_for.linear,
        props_for.stationary,
        props_for.self_adjoint,
        props_for.positive_definite,
    ) == (False, False, False, False)
    hierarchy = explicit_builder.prepare_hierarchy(
        func_op, materialization=admissible_budget
    )
    assert hierarchy.properties.linear
    assert hierarchy.properties.stationary
    action = explicit_builder.prepare(func_op, materialization=admissible_budget)
    assert (
        action.properties.linear,
        action.properties.stationary,
        action.properties.self_adjoint,
        action.properties.positive_definite,
    ) == (False, False, False, False)
