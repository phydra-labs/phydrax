#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit and contract tests for composable multi-precision IterativeRefinement."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final, get_args, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import ArrayLike

import phydrax as phx
import phydrax.linalg as la
from phydrax._linear_refresh import LinearRefreshState, prepare_refresh_state
from phydrax._model import model_from_structure_recipe, model_structure_recipe
from phydrax.sparse import EdgeRelation, SparseCoordinateOperator, SparseLinearMap
from phydrax.typing import PyTree


pytestmark = pytest.mark.strict_jax


def _spd_properties() -> la.OperatorProperties:
    return la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )


def _conditioned_dense_matrix(
    size: int,
    condition_number: float,
    seed: int,
    *,
    symmetric_pd: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q_left, _ = np.linalg.qr(rng.standard_normal((size, size)))
    singular_values = np.geomspace(1.0, 1.0 / condition_number, size, dtype=np.float64)
    if symmetric_pd:
        matrix = (q_left * singular_values) @ q_left.T
        return (0.5 * (matrix + matrix.T)).astype(np.float64)
    q_right, _ = np.linalg.qr(rng.standard_normal((size, size)))
    return ((q_left * singular_values) @ q_right.T).astype(np.float64)


def _conditioned_complex_matrix(
    size: int,
    condition_number: float,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z_left = rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))
    z_right = rng.standard_normal((size, size)) + 1j * rng.standard_normal((size, size))
    u_left, _ = np.linalg.qr(z_left)
    u_right, _ = np.linalg.qr(z_right)
    singular_values = np.geomspace(1.0, 1.0 / condition_number, size, dtype=np.float64)
    return ((u_left * singular_values) @ u_right.conj().T).astype(np.complex128)


def _sparse_ill_conditioned_data(
    size: int,
    dtype: np.dtype,
    *,
    gap: float = 2.5e-5,
) -> tuple[EdgeRelation, Array, np.ndarray]:
    """Build a symmetric block-2x2 sparse system with cond ~ 1.4e5 in float32."""
    rows: list[int] = []
    cols: list[int] = []
    values: list[float] = []
    for index in range(0, size, 2):
        d0 = float(np.asarray(1.0 + 0.08 * index, dtype=dtype))
        d1 = float(np.asarray(1.0 + 0.08 * (index + 1), dtype=dtype))
        off = float(np.asarray(np.sqrt(d0 * d1) * (1.0 - gap), dtype=dtype))
        rows.extend((index, index + 1, index, index + 1))
        cols.extend((index, index + 1, index + 1, index))
        values.extend((d0, d1, off, off))
    targets = jnp.asarray(rows, dtype=jnp.int32)
    sources = jnp.asarray(cols, dtype=jnp.int32)
    coeffs_np = np.asarray(values, dtype=dtype)
    coeffs = jnp.asarray(coeffs_np, dtype=dtype)
    relation = EdgeRelation(
        sources,
        targets,
        source_size=size,
        target_size=size,
    )
    dense_ref = np.zeros((size, size), dtype=np.float64)
    for row, col, value in zip(rows, cols, coeffs_np.astype(np.float64), strict=True):
        dense_ref[row, col] += value
    return relation, coeffs, dense_ref


def _logical_array_bytes(tree: PyTree[Any], /) -> int:
    """Sum unique array leaf byte footprints reachable from a PyTree."""
    seen: set[int] = set()
    total = 0
    for leaf in jax.tree.leaves(tree):
        if eqx.is_array(leaf) and id(leaf) not in seen:
            seen.add(id(leaf))
            total += leaf.nbytes
    return total


def _scaled_relative_error(actual: np.ndarray, reference: np.ndarray, /) -> float:
    """Overflow/underflow-safe relative Euclidean error against an exact reference."""
    scale = float(np.max(np.abs(reference)))
    if scale == 0.0:
        return float(np.max(np.abs(actual)))
    diff_norm = float(np.linalg.norm((actual - reference) / scale))
    ref_norm = float(np.linalg.norm(reference / scale))
    return diff_norm / ref_norm


@final
class _TrainableScalePreconditioner(la.AbstractPreconditioner):
    """Differentiable positive diagonal scaling with an explicit parameter leaf."""

    log_scale: Array = phx.parameter_field()

    def __init__(self, log_scale: Array, space: la.AbstractVectorSpace, /) -> None:
        self.log_scale = jnp.asarray(log_scale)
        self.space = space
        self.properties = la.PreconditionerProperties(linear=False, stationary=False)
        self.preconditioner_id = "test:trainable-scale-preconditioner"

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        validated = self.space.validate(residual)
        flat = self.space.flatten(validated)
        scaled = flat * jnp.exp(self.log_scale).astype(flat.dtype)
        return self.space.unflatten(scaled)


def _array_leaf_ids(tree: PyTree[Any], /) -> set[int]:
    return {id(leaf) for leaf in jax.tree.leaves(tree) if eqx.is_array(leaf)}


# ---------------------------------------------------------------------------
# 1. Direct IR (float64 outer, float32 DenseLU child) & factor-only storage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "reuse_direct_factors_only",
    [True, False],
    ids=["factors-only", "retain-matrix"],
)
def test_direct_ir_float64_outer_float32_lu_child_and_factor_storage(
    reuse_direct_factors_only: bool,
) -> None:
    matrix_np = _conditioned_dense_matrix(16, condition_number=1e4, seed=11)
    rng = np.random.default_rng(12)
    rhs_np = rng.standard_normal(16).astype(np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            reuse_direct_factors_only=reuse_direct_factors_only,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )

    prepared = la.prepare(system, policy)
    result = la.solve(prepared, jnp.asarray(rhs_np, dtype=jnp.float64))
    assert bool(result.successful)
    solution_np = np.asarray(result.value, dtype=np.float64)
    rel_error = np.linalg.norm(solution_np - ref_solution) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-12

    refinement = result.refinement
    assert refinement is not None
    assert int(refinement.active_tier) == 0
    assert int(refinement.escalations) == 0
    assert int(refinement.accepted_steps) >= 1
    assert float(refinement.backward_error) < 1e-12

    evidence = refinement.precision_evidence
    assert evidence is not None
    observed = dict(evidence.observed)
    assert observed["storage"] == "float64"
    assert observed["compute"] == "float32"
    assert observed["factorization"] == "float32"
    assert observed["residual"] == "float64"
    assert observed["accumulation"] == "float64"
    assert observed["certification"] == "float64"

    eff_precision = result.provenance.effective_precision
    assert eff_precision is not None
    assert eff_precision.operator_dtype == "float64"
    assert eff_precision.factorization_dtype == "float32"
    assert eff_precision.residual_dtype == "float64"


def test_reuse_direct_factors_only_reduces_logical_bytes_and_supports_full_lifecycle() -> (
    None
):
    size = 32
    matrix_np = _conditioned_dense_matrix(size, condition_number=1e4, seed=13)
    delta_np = _conditioned_dense_matrix(size, condition_number=1e2, seed=14) * 0.05
    rng = np.random.default_rng(15)
    rhs_np = rng.standard_normal(size).astype(np.float64)

    system = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(matrix_np, dtype=jnp.float64),
            operator_id="test:factors-only-32",
        )
    )
    policy_strip = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            reuse_direct_factors_only=True,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    policy_keep = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            reuse_direct_factors_only=False,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )

    prepared_strip = la.prepare(system, policy_strip)
    prepared_keep = la.prepare(system, policy_keep)
    bytes_strip = _logical_array_bytes(prepared_strip)
    bytes_keep = _logical_array_bytes(prepared_keep)
    assert bytes_strip < bytes_keep
    assert bytes_keep - bytes_strip == size * size * 4

    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    primal = la.solve(prepared_strip, rhs)
    transposed = la.solve_transpose(prepared_strip, rhs)
    adjoint = la.solve_adjoint(prepared_strip, rhs)
    assert bool(primal.successful)
    assert bool(transposed.successful)
    assert bool(adjoint.successful)
    np.testing.assert_allclose(
        np.asarray(primal.value, dtype=np.float64),
        np.linalg.solve(matrix_np, rhs_np),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(transposed.value, dtype=np.float64),
        np.linalg.solve(matrix_np.T, rhs_np),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(adjoint.value, dtype=np.float64),
        np.linalg.solve(matrix_np.T, rhs_np),
        rtol=1e-11,
        atol=1e-12,
    )

    updated_np = matrix_np + delta_np
    refreshed = la.refresh(
        prepared_strip,
        la.LinearSystem(
            la.DenseLinearOperator(
                jnp.asarray(updated_np, dtype=jnp.float64),
                operator_id="test:factors-only-32",
            )
        ),
    )
    assert _logical_array_bytes(refreshed) == bytes_strip
    refreshed_res = la.solve(refreshed, rhs)
    assert bool(refreshed_res.successful)
    np.testing.assert_allclose(
        np.asarray(refreshed_res.value, dtype=np.float64),
        np.linalg.solve(updated_np, rhs_np),
        rtol=1e-11,
        atol=1e-12,
    )

    small_mat_np = _conditioned_dense_matrix(6, condition_number=5e1, seed=16)
    small_rhs_np = rng.standard_normal(6).astype(np.float64)
    small_w_np = rng.standard_normal(6).astype(np.float64)
    x_ref = np.linalg.solve(small_mat_np, small_rhs_np)
    lam_ref = np.linalg.solve(small_mat_np.T, small_w_np)
    grad_a_ref = -np.outer(lam_ref, x_ref)

    def loss_fn(mat: Array, vec: Array) -> Array:
        solved = la.solve(
            la.LinearSystem(la.DenseLinearOperator(mat)),
            vec,
            policy=policy_strip,
        )
        return jnp.vdot(jnp.asarray(small_w_np, dtype=jnp.float64), solved.value)

    grad_a, grad_b = jax.grad(loss_fn, argnums=(0, 1))(
        jnp.asarray(small_mat_np, dtype=jnp.float64),
        jnp.asarray(small_rhs_np, dtype=jnp.float64),
    )
    np.testing.assert_allclose(
        np.asarray(grad_a, dtype=np.float64), grad_a_ref, rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(grad_b, dtype=np.float64), lam_ref, rtol=1e-9, atol=1e-10
    )


# ---------------------------------------------------------------------------
# 2. Shared-Factor GMRES-IR (kappa = 1e10)
# ---------------------------------------------------------------------------


def test_shared_factor_gmres_ir_escalates_on_ill_conditioned_system() -> None:
    matrix_np = _conditioned_dense_matrix(16, condition_number=1e10, seed=21)
    rng = np.random.default_rng(22)
    planted_x = rng.standard_normal(16).astype(np.float64)
    rhs_np = (matrix_np @ planted_x).astype(np.float64)

    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            gmres_fallback=la.GMRES(restart=16),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=8),
    )

    result = la.solve(system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=policy)
    assert bool(result.successful)
    solution_np = np.asarray(result.value, dtype=np.float64)
    rel_residual = np.linalg.norm(rhs_np - matrix_np @ solution_np) / np.linalg.norm(
        rhs_np
    )
    assert rel_residual < 1e-11

    refinement = result.refinement
    assert refinement is not None
    assert int(refinement.active_tier) == 1
    assert int(refinement.escalations) == 1


# ---------------------------------------------------------------------------
# 3. Lazy Tier-2 Fallback
# ---------------------------------------------------------------------------


def test_lazy_tier2_fallback_stays_in_tier0_on_well_conditioned_system() -> None:
    matrix_np = _conditioned_dense_matrix(12, condition_number=1e2, seed=31)
    rng = np.random.default_rng(32)
    rhs_np = rng.standard_normal(12).astype(np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            fallback=la.LinearSolvePolicy(la.DenseLU()),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )

    result = la.solve(system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=policy)
    assert bool(result.successful)
    rel_error = np.linalg.norm(
        np.asarray(result.value, dtype=np.float64) - ref_solution
    ) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-12
    assert result.refinement is not None
    assert int(result.refinement.active_tier) == 0
    assert int(result.refinement.escalations) == 0


def test_lazy_tier2_fallback_escalates_on_extreme_condition_number() -> None:
    matrix_np = _conditioned_dense_matrix(12, condition_number=1e13, seed=33)
    rng = np.random.default_rng(34)
    planted_x = rng.standard_normal(12).astype(np.float64)
    rhs_np = (matrix_np @ planted_x).astype(np.float64)

    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            fallback=la.LinearSolvePolicy(la.DenseLU()),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=6),
    )

    result = la.solve(system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=policy)
    assert bool(result.successful)
    solution_np = np.asarray(result.value, dtype=np.float64)
    rel_residual = np.linalg.norm(rhs_np - matrix_np @ solution_np) / np.linalg.norm(
        rhs_np
    )
    assert rel_residual < 1e-11
    assert result.refinement is not None
    assert int(result.refinement.active_tier) == 2
    assert int(result.refinement.escalations) == 1


# ---------------------------------------------------------------------------
# 4. Bounded-Budget Krylov IR (GMRES & PCG + Jacobi)
# ---------------------------------------------------------------------------


def test_bounded_budget_gmres_ir_refines_float64_with_float32_child() -> None:
    rng = np.random.default_rng(41)
    matrix_np = (6.0 * np.eye(16) + 0.5 * rng.standard_normal((16, 16))).astype(
        np.float64
    )
    rhs_np = rng.standard_normal(16).astype(np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    child_policy = la.LinearSolvePolicy(
        la.GMRES(restart=6),
        tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=6),
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(child_policy, child_dtype="float32"),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=20),
    )

    result = la.solve(system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=policy)
    assert bool(result.successful)
    rel_error = np.linalg.norm(
        np.asarray(result.value, dtype=np.float64) - ref_solution
    ) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-12
    assert result.refinement is not None
    assert int(result.refinement.accepted_steps) >= 2
    assert int(result.refinement.active_tier) == 0


def test_bounded_budget_pcg_jacobi_ir_refines_spd_float64_system() -> None:
    matrix_np = _conditioned_dense_matrix(
        16, condition_number=4e1, seed=43, symmetric_pd=True
    )
    rng = np.random.default_rng(44)
    rhs_np = rng.standard_normal(16).astype(np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    operator = la.DenseLinearOperator(
        jnp.asarray(matrix_np, dtype=jnp.float64),
        properties=_spd_properties(),
    )
    system = la.LinearSystem(operator)

    # Lowering an SPD float64 operator to float32 drops unverified PD certification,
    # so direct child_dtype="float32" with PCG is honestly refused at planning time.
    with pytest.raises(ValueError, match="positive definiteness"):
        la.plan(
            system,
            la.LinearSolvePolicy(
                la.IterativeRefinement(
                    la.LinearSolvePolicy(
                        la.PCG(),
                        preconditioning=la.PreconditioningPolicy(
                            la.JacobiPreconditionerBuilder()
                        ),
                    ),
                    child_dtype="float32",
                )
            ),
        )

    # Bounded PCG child with a float32 Jacobi preconditioner refines the SPD
    # float64 system to 1e-12 while keeping the SPD operator certified.
    child_policy = la.LinearSolvePolicy(
        la.PCG(),
        preconditioning=la.PreconditioningPolicy(la.JacobiPreconditionerBuilder()),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
        tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=6),
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            child_policy,
            acceptance=la.RefinementAcceptancePolicy(criterion="energy"),
        ),
        tolerance=la.TolerancePolicy(relative=1e-13, absolute=0.0, max_steps=24),
    )

    result = la.solve(system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=policy)
    assert bool(result.successful)
    rel_error = np.linalg.norm(
        np.asarray(result.value, dtype=np.float64) - ref_solution
    ) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-12
    assert result.provenance.effective_precision is not None
    assert result.provenance.effective_precision.preconditioner_dtype == "float32"


# ---------------------------------------------------------------------------
# 5. Nested 3-Precision Cascade (float64 -> float32 -> float16) & depth guard
# ---------------------------------------------------------------------------


def test_nested_three_precision_cascade_and_recursive_precision_evidence() -> None:
    matrix_np = _conditioned_dense_matrix(10, condition_number=2e1, seed=51)
    rng = np.random.default_rng(52)
    rhs_np = rng.standard_normal(10).astype(np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    inner_gmres = la.LinearSolvePolicy(
        la.GMRES(restart=10),
        tolerance=la.TolerancePolicy(relative=2e-2, absolute=0.0, max_steps=10),
    )
    middle_ir = la.LinearSolvePolicy(
        la.IterativeRefinement(inner_gmres, child_dtype="float16"),
        tolerance=la.TolerancePolicy(relative=1e-5, absolute=0.0, max_steps=12),
    )
    outer_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(middle_ir, child_dtype="float32"),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=12),
    )

    result = la.solve(system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=outer_policy)
    assert bool(result.successful)
    rel_error = np.linalg.norm(
        np.asarray(result.value, dtype=np.float64) - ref_solution
    ) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-11

    assert result.refinement is not None
    outer_evidence = result.refinement.precision_evidence
    assert outer_evidence is not None
    assert dict(outer_evidence.observed)["storage"] == "float64"
    assert dict(outer_evidence.observed)["compute"] == "float32"

    children = dict(outer_evidence.children)
    assert "child" in children
    middle_evidence = children["child"]
    assert dict(middle_evidence.observed)["storage"] == "float32"
    assert dict(middle_evidence.observed)["compute"] == "float16"


def test_nesting_depth_guard_refuses_more_than_eight_levels() -> None:
    nested: la.LinearSolvePolicy = la.LinearSolvePolicy(la.DenseLU())
    for _ in range(8):
        nested = la.LinearSolvePolicy(la.IterativeRefinement(nested))
    with pytest.raises(ValueError, match="nesting depth"):
        la.IterativeRefinement(nested)


# ---------------------------------------------------------------------------
# 6. Non-Stationary GMRES Refusal vs FGMRES Admission
# ---------------------------------------------------------------------------


def test_non_stationary_child_refuses_gmres_fallback_and_admits_fgmres() -> None:
    matrix_np = _conditioned_dense_matrix(12, condition_number=5e1, seed=61)
    rng = np.random.default_rng(62)
    rhs_np = rng.standard_normal(12).astype(np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    iterative_child = la.LinearSolvePolicy(
        la.GMRES(restart=4),
        tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=4),
    )

    with pytest.raises(ValueError, match="stationary direct"):
        la.plan(
            system,
            la.LinearSolvePolicy(
                la.IterativeRefinement(
                    iterative_child,
                    gmres_fallback=la.GMRES(restart=12),
                )
            ),
        )

    admitted_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            iterative_child,
            child_dtype="float32",
            gmres_fallback=la.FGMRES(restart=12),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=12),
    )
    result = la.solve(
        system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=admitted_policy
    )
    assert bool(result.successful)
    rel_error = np.linalg.norm(
        np.asarray(result.value, dtype=np.float64) - ref_solution
    ) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-12


# ---------------------------------------------------------------------------
# 7. Damping + Fallback Guard
# ---------------------------------------------------------------------------


def test_damping_with_fallback_requires_progress_threshold() -> None:
    with pytest.raises(ValueError, match="progress_threshold"):
        la.RefinementAcceptancePolicy(damping=True, on_violation="fallback")

    with pytest.raises(ValueError, match="progress_threshold"):
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            acceptance=la.RefinementAcceptancePolicy(damping=True),
            gmres_fallback=la.GMRES(restart=8),
        )

    matrix_np = _conditioned_dense_matrix(10, condition_number=1e3, seed=71)
    rng = np.random.default_rng(72)
    rhs_np = rng.standard_normal(10).astype(np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    acceptance = la.RefinementAcceptancePolicy(
        damping=True,
        on_violation="fallback",
        progress_threshold=0.8,
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            acceptance=acceptance,
            gmres_fallback=la.GMRES(restart=10),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    result = la.solve(system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=policy)
    assert bool(result.successful)
    rel_error = np.linalg.norm(
        np.asarray(result.value, dtype=np.float64) - ref_solution
    ) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-12


# ---------------------------------------------------------------------------
# 8. Committed-Displacement Energy Counterexample & PD Energy Gating
# ---------------------------------------------------------------------------


def test_energy_criterion_gating_on_non_spd_and_convergence_on_spd() -> None:
    non_spd = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray([[4.0, 2.0], [0.5, 3.0]], dtype=jnp.float64))
    )
    energy_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            acceptance=la.RefinementAcceptancePolicy(criterion="energy"),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    with pytest.raises(ValueError, match="positive-definite"):
        la.plan(non_spd, energy_policy)

    matrix_np = _conditioned_dense_matrix(
        12, condition_number=1e3, seed=81, symmetric_pd=True
    )
    rng = np.random.default_rng(82)
    rhs_np = rng.standard_normal(12).astype(np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    spd_system = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(matrix_np, dtype=jnp.float64),
            properties=_spd_properties(),
        )
    )
    result = la.solve(
        spd_system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=energy_policy
    )
    assert bool(result.successful)
    rel_error = np.linalg.norm(
        np.asarray(result.value, dtype=np.float64) - ref_solution
    ) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-12


def test_energy_criterion_committed_displacement_rejects_phantom_rounding_drop() -> None:
    # Exact IEEE-754 float64 counterexample with exact power-of-two entries:
    # A = [[4, 2], [2, 2]] is SPD with det(A) = 4 and A^{-1} = [[0.5, -0.5], [-0.5, 1]].
    # At y0 = [2^53, -2^53], A y0 = [2 * 2^53, 0] exactly, so for b = [2 * 2^53, -0.5],
    # r0 = [0, -0.5] and exact correction d = A^{-1} r0 = [0.25, -0.5].
    # Because ulp(2^53) = 2.0 (round-to-nearest-even), y0 + d == y0 bit-for-bit,
    # giving committed displacement h = (y0 + d) - y0 == [0, 0] (committed energy
    # change 0.0), while the uncommitted step d has negative energy change -0.125.
    matrix_np = np.asarray([[4.0, 2.0], [2.0, 2.0]], dtype=np.float64)
    y0_np = np.asarray([float(2**53), -float(2**53)], dtype=np.float64)
    rhs_np = np.asarray([2.0 * float(2**53), -0.5], dtype=np.float64)

    residual_np = rhs_np - matrix_np @ y0_np
    direction_np = np.linalg.solve(matrix_np, residual_np)
    assert float(direction_np[0]) == 0.25
    assert np.array_equal(y0_np + direction_np, y0_np)
    uncommitted_delta_e = float(
        0.5 * direction_np @ (matrix_np @ direction_np) - residual_np @ direction_np
    )
    assert uncommitted_delta_e < 0.0
    committed_h = (y0_np + direction_np) - y0_np
    committed_delta_e = float(
        0.5 * committed_h @ (matrix_np @ committed_h) - residual_np @ committed_h
    )
    assert committed_delta_e == 0.0

    system = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(matrix_np, dtype=jnp.float64),
            properties=_spd_properties(),
        )
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            acceptance=la.RefinementAcceptancePolicy(
                criterion="energy",
                stagnation_steps=2,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-20, absolute=0.0, max_steps=6),
        failure=la.FailurePolicy("status"),
    )

    result = la.solve(
        system,
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=policy,
        initial_guess=jnp.asarray(y0_np, dtype=jnp.float64),
    )
    assert not bool(result.successful)
    assert int(result.status) == int(la.LinearSolveStatus.STAGNATION)
    assert result.refinement is not None
    assert int(result.refinement.accepted_steps) == 0
    assert int(result.refinement.rejected_steps) == 2
    np.testing.assert_array_equal(np.asarray(result.value, dtype=np.float64), y0_np)


# ---------------------------------------------------------------------------
# 9. zero_guard Modes ("fail" vs "identity")
# ---------------------------------------------------------------------------


def test_zero_guard_fail_vs_identity_on_underflowed_child_step() -> None:
    # With residual_scaling="none" and child_dtype="float32", a float64 RHS of
    # scale 1e-50 underflows to exact 0.0 in float32 so DenseLU returns d == 0
    # with SUCCESS. zero_guard="fail" rejects/escalates while zero_guard="identity"
    # substitutes the residual direction and converges with damping.
    diag_np = np.asarray([0.8, 1.1, 1.3], dtype=np.float64)
    matrix_np = np.diag(diag_np)
    rhs_np = np.asarray([1.0e-50, -2.0e-50, 3.0e-50], dtype=np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)
    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    fail_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            acceptance=la.RefinementAcceptancePolicy(
                residual_scaling="none",
                zero_guard="fail",
                stagnation_steps=2,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=6),
        failure=la.FailurePolicy("status"),
    )
    fail_result = la.solve(system, rhs, policy=fail_policy)
    assert not bool(fail_result.successful)
    assert fail_result.refinement is not None
    assert int(fail_result.refinement.accepted_steps) == 0
    assert int(fail_result.refinement.identity_substitutions) == 0

    escalate_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            acceptance=la.RefinementAcceptancePolicy(
                residual_scaling="none",
                zero_guard="fail",
                on_violation="fallback",
            ),
            fallback=la.LinearSolvePolicy(la.DenseLU()),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=4),
        failure=la.FailurePolicy("status"),
    )
    escalate_result = la.solve(system, rhs, policy=escalate_policy)
    assert bool(escalate_result.successful)
    assert escalate_result.refinement is not None
    assert int(escalate_result.refinement.active_tier) == 2
    assert int(escalate_result.refinement.escalations) == 1
    assert int(escalate_result.refinement.identity_substitutions) == 0

    identity_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            acceptance=la.RefinementAcceptancePolicy(
                residual_scaling="none",
                zero_guard="identity",
                damping=True,
                max_damping=2.0,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=32),
        failure=la.FailurePolicy("status"),
    )
    identity_result = la.solve(system, rhs, policy=identity_policy)
    assert bool(identity_result.successful)
    assert identity_result.refinement is not None
    assert int(identity_result.refinement.identity_substitutions) >= 1
    assert int(identity_result.refinement.active_tier) == 0
    rel_error = np.linalg.norm(
        np.asarray(identity_result.value, dtype=np.float64) - ref_solution
    ) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-11


# ---------------------------------------------------------------------------
# 10. Multi-RHS Per-Column Independence
# ---------------------------------------------------------------------------


def test_multi_rhs_per_column_independence() -> None:
    sub_block = _conditioned_dense_matrix(11, condition_number=1e4, seed=101)
    matrix_np = np.zeros((12, 12), dtype=np.float64)
    matrix_np[0, 0] = 2.0
    matrix_np[1:, 1:] = sub_block

    rng = np.random.default_rng(102)
    col_exact = np.zeros(12, dtype=np.float64)
    col_exact[0] = 2.0
    col_general = np.zeros(12, dtype=np.float64)
    col_general[1:] = rng.standard_normal(11)
    rhs_np = np.stack((col_exact, col_general), axis=-1)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )

    result = la.solve(
        system,
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=policy,
        rhs_layout=la.RHSLayout((2,)),
    )
    assert result.status.shape == (2,)
    assert result.diagnostics.residual_norm.shape == (2,)
    assert result.refinement is not None
    assert result.refinement.accepted_steps.shape == (2,)
    assert bool(jnp.all(result.successful))
    assert int(result.refinement.accepted_steps[0]) == 1
    assert int(result.refinement.accepted_steps[1]) >= 2

    solution_np = np.asarray(result.value, dtype=np.float64)
    for col in range(2):
        err = np.linalg.norm(solution_np[:, col] - ref_solution[:, col]) / np.linalg.norm(
            ref_solution[:, col]
        )
        assert err < 1e-12


# ---------------------------------------------------------------------------
# 11. vmap + jit & Batched Direct IterativeRefinement
# ---------------------------------------------------------------------------


def test_jit_and_vmap_over_rhs_match_numpy_reference() -> None:
    matrix_np = _conditioned_dense_matrix(10, condition_number=1e4, seed=111)
    rng = np.random.default_rng(112)
    rhs_batch_np = rng.standard_normal((4, 10)).astype(np.float64)
    ref_batch = np.linalg.solve(matrix_np, rhs_batch_np.T).T

    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )

    def solve_one(rhs_i: Array) -> Array:
        return la.solve(system, rhs_i, policy=policy).value

    compiled = jax.jit(jax.vmap(solve_one))
    solutions = np.asarray(
        compiled(jnp.asarray(rhs_batch_np, dtype=jnp.float64)),
        dtype=np.float64,
    )
    np.testing.assert_allclose(solutions, ref_batch, rtol=1e-11, atol=1e-12)


def test_batched_dense_operator_direct_iterative_refinement() -> None:
    matrices_np = np.stack(
        [
            _conditioned_dense_matrix(8, condition_number=1e3, seed=113 + idx)
            for idx in range(3)
        ],
        axis=0,
    )
    rng = np.random.default_rng(116)
    rhs_np = rng.standard_normal((3, 8)).astype(np.float64)
    ref_batch = np.stack(
        [np.linalg.solve(matrices_np[idx], rhs_np[idx]) for idx in range(3)],
        axis=0,
    )

    operator = la.DenseLinearOperator(jnp.asarray(matrices_np, dtype=jnp.float64))
    assert operator.batch_shape == (3,)
    system = la.LinearSystem(operator)
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            equilibration=None,
            gmres_fallback=None,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )

    result = la.solve(system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=policy)
    assert result.status.shape == (3,)
    assert bool(jnp.all(result.successful))
    solutions_np = np.asarray(result.value, dtype=np.float64)
    assert solutions_np.shape == (3, 8)
    np.testing.assert_allclose(solutions_np, ref_batch, rtol=1e-11, atol=1e-12)


# ---------------------------------------------------------------------------
# 12. General Vector Spaces (Diagonal/Operator Pairings, Block, PyTree) & Complex
# ---------------------------------------------------------------------------


def test_non_euclidean_diagonal_and_operator_pairings() -> None:
    matrix_np = _conditioned_dense_matrix(6, condition_number=1e3, seed=121)
    rng = np.random.default_rng(122)
    rhs_np = rng.standard_normal(6).astype(np.float64)
    ref_solution = np.linalg.solve(matrix_np, rhs_np)

    weights = jnp.asarray([1.0, 4.0, 9.0, 2.0, 5.0, 3.0], dtype=jnp.float64)
    diag_space = la.ArraySpace(
        (6,), dtype=jnp.float64, pairing=la.DiagonalPairing(weights)
    )
    diag_system = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(matrix_np, dtype=jnp.float64),
            source=diag_space,
            target=diag_space,
        )
    )
    diag_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            gmres_fallback=la.GMRES(restart=6),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    diag_result = la.solve(
        diag_system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=diag_policy
    )
    assert bool(diag_result.successful)
    np.testing.assert_allclose(
        np.asarray(diag_result.value, dtype=np.float64),
        ref_solution,
        rtol=1e-11,
        atol=1e-12,
    )

    metric_np = _conditioned_dense_matrix(
        6, condition_number=10.0, seed=123, symmetric_pd=True
    )
    metric_op = la.DenseLinearOperator(
        jnp.asarray(metric_np, dtype=jnp.float64),
        properties=_spd_properties(),
    )
    metric_prepared = la.prepare(
        la.LinearSystem(metric_op),
        la.LinearSolvePolicy(la.DenseCholesky()),
    )
    op_pairing = la.OperatorPairing(metric_op, prepared_inverse=metric_prepared)
    op_space = la.ArraySpace((6,), dtype=jnp.float64, pairing=op_pairing)
    op_system = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(matrix_np, dtype=jnp.float64),
            source=op_space,
            target=op_space,
        )
    )
    with pytest.raises(ValueError, match="FGMRES"):
        la.plan(
            op_system,
            la.LinearSolvePolicy(
                la.IterativeRefinement(
                    la.LinearSolvePolicy(la.DenseLU()),
                    gmres_fallback=la.GMRES(restart=6),
                )
            ),
        )

    op_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.FGMRES(restart=4),
                tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=4),
            ),
            gmres_fallback=la.FGMRES(restart=6),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=16),
    )
    op_result = la.solve(
        op_system, jnp.asarray(rhs_np, dtype=jnp.float64), policy=op_policy
    )
    assert bool(op_result.successful)
    np.testing.assert_allclose(
        np.asarray(op_result.value, dtype=np.float64),
        ref_solution,
        rtol=1e-11,
        atol=1e-12,
    )


def test_block_space_and_pytree_space_operators() -> None:
    rng = np.random.default_rng(124)
    block_mat = _conditioned_dense_matrix(7, condition_number=3e1, seed=125)
    rhs_u_np = rng.standard_normal(4).astype(np.float64)
    rhs_p_np = rng.standard_normal(3).astype(np.float64)
    ref_block = np.linalg.solve(block_mat, np.concatenate((rhs_u_np, rhs_p_np)))

    space_u = la.ArraySpace((4,), dtype=jnp.float64)
    space_p = la.ArraySpace((3,), dtype=jnp.float64)
    block_space = la.BlockSpace((space_u, space_p), names=("u", "p"))
    block_op = la.BlockLinearOperator(
        (
            (
                la.DenseLinearOperator(
                    jnp.asarray(block_mat[:4, :4], dtype=jnp.float64),
                    source=space_u,
                    target=space_u,
                ),
                la.DenseLinearOperator(
                    jnp.asarray(block_mat[:4, 4:], dtype=jnp.float64),
                    source=space_p,
                    target=space_u,
                ),
            ),
            (
                la.DenseLinearOperator(
                    jnp.asarray(block_mat[4:, :4], dtype=jnp.float64),
                    source=space_u,
                    target=space_p,
                ),
                la.DenseLinearOperator(
                    jnp.asarray(block_mat[4:, 4:], dtype=jnp.float64),
                    source=space_p,
                    target=space_p,
                ),
            ),
        ),
        source=block_space,
        target=block_space,
    )
    block_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.GMRES(restart=7),
                tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=7),
            ),
            child_dtype="float32",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=16),
    )
    block_res = la.solve(
        la.LinearSystem(block_op),
        (
            jnp.asarray(rhs_u_np, dtype=jnp.float64),
            jnp.asarray(rhs_p_np, dtype=jnp.float64),
        ),
        policy=block_policy,
    )
    assert bool(block_res.successful)
    sol_u, sol_p = block_res.value
    np.testing.assert_allclose(
        np.concatenate(
            (np.asarray(sol_u, dtype=np.float64), np.asarray(sol_p, dtype=np.float64))
        ),
        ref_block,
        rtol=1e-11,
        atol=1e-12,
    )

    tree_mat = _conditioned_dense_matrix(5, condition_number=2e1, seed=126)
    tree_mat_jax = jnp.asarray(tree_mat, dtype=jnp.float64)
    tree_space = la.PyTreeSpace(
        {
            "a": jax.ShapeDtypeStruct((3,), jnp.float64),
            "b": jax.ShapeDtypeStruct((2,), jnp.float64),
        }
    )

    def tree_action(vec: dict[str, Array]) -> dict[str, Array]:
        flat = jnp.concatenate((vec["a"], vec["b"]))
        out = tree_mat_jax @ flat
        return {"a": out[:3], "b": out[3:]}

    tree_op = la.FunctionLinearOperator(
        tree_action,
        source=tree_space,
        target=tree_space,
        operator_id="test:pytree-refinement",
    )
    rhs_a_np = rng.standard_normal(3).astype(np.float64)
    rhs_b_np = rng.standard_normal(2).astype(np.float64)
    ref_tree = np.linalg.solve(tree_mat, np.concatenate((rhs_a_np, rhs_b_np)))

    tree_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.GMRES(restart=5),
                tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=5),
            ),
            child_dtype="float32",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=16),
    )
    tree_res = la.solve(
        la.LinearSystem(tree_op),
        {
            "a": jnp.asarray(rhs_a_np, dtype=jnp.float64),
            "b": jnp.asarray(rhs_b_np, dtype=jnp.float64),
        },
        policy=tree_policy,
    )
    assert bool(tree_res.successful)
    np.testing.assert_allclose(
        np.concatenate(
            (
                np.asarray(tree_res.value["a"], dtype=np.float64),
                np.asarray(tree_res.value["b"], dtype=np.float64),
            )
        ),
        ref_tree,
        rtol=1e-11,
        atol=1e-12,
    )


def test_complex128_direct_ir_and_gmres_ir_with_complex64_child() -> None:
    rng = np.random.default_rng(127)
    rhs_np = (rng.standard_normal(14) + 1j * rng.standard_normal(14)).astype(
        np.complex128
    )

    # Direct IR at kappa = 1e4
    mat_direct_np = _conditioned_complex_matrix(14, condition_number=1e4, seed=128)
    ref_direct = np.linalg.solve(mat_direct_np, rhs_np)
    direct_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="complex64",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    direct_res = la.solve(
        la.LinearSystem(
            la.DenseLinearOperator(jnp.asarray(mat_direct_np, dtype=jnp.complex128))
        ),
        jnp.asarray(rhs_np, dtype=jnp.complex128),
        policy=direct_policy,
    )
    assert bool(direct_res.successful)
    direct_err = np.linalg.norm(
        np.asarray(direct_res.value, dtype=np.complex128) - ref_direct
    ) / np.linalg.norm(ref_direct)
    assert direct_err < 1e-12
    assert direct_res.refinement is not None
    assert int(direct_res.refinement.active_tier) == 0
    assert direct_res.provenance.effective_precision is not None
    assert direct_res.provenance.effective_precision.factorization_dtype == "complex64"

    # Shared-factor GMRES-IR at kappa = 1e10
    mat_ill_np = _conditioned_complex_matrix(14, condition_number=1e10, seed=129)
    rhs_ill_np = (mat_ill_np @ rhs_np).astype(np.complex128)
    gmres_ir_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="complex64",
            gmres_fallback=la.GMRES(restart=14),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=8),
    )
    gmres_res = la.solve(
        la.LinearSystem(
            la.DenseLinearOperator(jnp.asarray(mat_ill_np, dtype=jnp.complex128))
        ),
        jnp.asarray(rhs_ill_np, dtype=jnp.complex128),
        policy=gmres_ir_policy,
    )
    assert bool(gmres_res.successful)
    sol_ill = np.asarray(gmres_res.value, dtype=np.complex128)
    rel_res = np.linalg.norm(rhs_ill_np - mat_ill_np @ sol_ill) / np.linalg.norm(
        rhs_ill_np
    )
    assert rel_res < 1e-11
    assert gmres_res.refinement is not None
    assert int(gmres_res.refinement.active_tier) == 1
    assert int(gmres_res.refinement.escalations) == 1


# ---------------------------------------------------------------------------
# 13. All 4 DifferentiationPolicy Modes & primal-factors Refusal
# ---------------------------------------------------------------------------


def test_all_four_differentiation_policy_modes() -> None:
    matrix_np = _conditioned_dense_matrix(6, condition_number=5e1, seed=131)
    rng = np.random.default_rng(132)
    rhs_np = rng.standard_normal(6).astype(np.float64)
    weights_np = rng.standard_normal(6).astype(np.float64)
    d_matrix_np = rng.standard_normal((6, 6)).astype(np.float64) * 0.1
    d_rhs_np = rng.standard_normal(6).astype(np.float64) * 0.1

    matrix = jnp.asarray(matrix_np, dtype=jnp.float64)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    weights = jnp.asarray(weights_np, dtype=jnp.float64)
    d_matrix = jnp.asarray(d_matrix_np, dtype=jnp.float64)
    d_rhs = jnp.asarray(d_rhs_np, dtype=jnp.float64)

    # Analytical implicit derivatives for L(A, b) = w^T (A^{-1} b).
    x_ref = np.linalg.solve(matrix_np, rhs_np)
    lam_ref = np.linalg.solve(matrix_np.T, weights_np)
    grad_a_ref = -np.outer(lam_ref, x_ref)
    grad_b_ref = lam_ref
    jvp_x_ref = np.linalg.solve(matrix_np, d_rhs_np - d_matrix_np @ x_ref)

    def make_policy(
        mode: Literal["none", "rhs-only", "mathematical", "algorithmic"],
        route: Literal["krylov", "primal-factors"] = "krylov",
    ) -> la.LinearSolvePolicy:
        derivative_solve = (
            la.LinearDerivativeSolvePolicy(
                route="primal-factors",
                relative_tolerance=1e-11,
                absolute_tolerance=1e-12,
            )
            if route == "primal-factors"
            else la.LinearDerivativeSolvePolicy(
                route="krylov",
                relative_tolerance=1e-11,
                absolute_tolerance=1e-12,
                maximum_steps=16,
            )
        )
        return la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.DenseLU()),
                child_dtype="float32",
            ),
            tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=8),
            differentiation=la.DifferentiationPolicy(mode),
            derivative_solve=derivative_solve,
        )

    def make_solve_fn(
        policy: la.LinearSolvePolicy,
    ) -> Callable[[Array, Array], Array]:
        def solve_value(mat: Array, vec: Array) -> Array:
            return la.solve(
                la.LinearSystem(la.DenseLinearOperator(mat)),
                vec,
                policy=policy,
            ).value

        return solve_value

    # Mode 1: "none"
    none_fn = make_solve_fn(make_policy("none"))
    grad_a_none, grad_b_none = jax.grad(
        lambda m, v: jnp.vdot(weights, none_fn(m, v)), argnums=(0, 1)
    )(matrix, rhs)
    np.testing.assert_array_equal(
        np.asarray(grad_a_none, dtype=np.float64), np.zeros_like(matrix_np)
    )
    np.testing.assert_array_equal(
        np.asarray(grad_b_none, dtype=np.float64), np.zeros_like(rhs_np)
    )

    # Mode 2: "rhs-only"
    rhs_only_fn = make_solve_fn(make_policy("rhs-only"))
    grad_a_ro, grad_b_ro = jax.grad(
        lambda m, v: jnp.vdot(weights, rhs_only_fn(m, v)), argnums=(0, 1)
    )(matrix, rhs)
    np.testing.assert_array_equal(
        np.asarray(grad_a_ro, dtype=np.float64), np.zeros_like(matrix_np)
    )
    np.testing.assert_allclose(
        np.asarray(grad_b_ro, dtype=np.float64), grad_b_ref, rtol=1e-9, atol=1e-10
    )

    # Mode 3 & Mode 4: "mathematical" with route="krylov" and route="primal-factors"
    for route in ("krylov", "primal-factors"):
        math_fn = make_solve_fn(make_policy("mathematical", route=route))
        primal, tangent = jax.jvp(math_fn, (matrix, rhs), (d_matrix, d_rhs))
        np.testing.assert_allclose(
            np.asarray(primal, dtype=np.float64), x_ref, rtol=1e-11, atol=1e-12
        )
        np.testing.assert_allclose(
            np.asarray(tangent, dtype=np.float64), jvp_x_ref, rtol=1e-9, atol=1e-10
        )
        grad_a_m, grad_b_m = jax.grad(
            lambda m, v: jnp.vdot(weights, math_fn(m, v)), argnums=(0, 1)
        )(matrix, rhs)
        np.testing.assert_allclose(
            np.asarray(grad_a_m, dtype=np.float64), grad_a_ref, rtol=1e-9, atol=1e-10
        )
        np.testing.assert_allclose(
            np.asarray(grad_b_m, dtype=np.float64), grad_b_ref, rtol=1e-9, atol=1e-10
        )

    # Mode 5: "algorithmic" (fixed-trip fori_loop unrolling)
    algo_fn = make_solve_fn(make_policy("algorithmic"))
    grad_a_alg, grad_b_alg = jax.grad(
        lambda m, v: jnp.vdot(weights, algo_fn(m, v)), argnums=(0, 1)
    )(matrix, rhs)
    np.testing.assert_allclose(
        np.asarray(grad_a_alg, dtype=np.float64), grad_a_ref, rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        np.asarray(grad_b_alg, dtype=np.float64), grad_b_ref, rtol=1e-6, atol=1e-7
    )


def test_primal_factors_derivative_route_refuses_iterative_child() -> None:
    matrix_np = _conditioned_dense_matrix(6, condition_number=1e2, seed=133)
    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(la.LinearSolvePolicy(la.GMRES(restart=6))),
        differentiation=la.DifferentiationPolicy("mathematical"),
        derivative_solve=la.LinearDerivativeSolvePolicy(route="primal-factors"),
    )
    with pytest.raises(ValueError, match="primal-factors"):
        la.plan(system, policy)


# ---------------------------------------------------------------------------
# 14. Transpose & Adjoint Reuse
# ---------------------------------------------------------------------------


def test_transpose_and_adjoint_reuse_real_complex_and_non_euclidean() -> None:
    rng = np.random.default_rng(141)

    # Real non-symmetric operator
    real_mat = _conditioned_dense_matrix(10, condition_number=1e4, seed=142)
    real_rhs = rng.standard_normal(10).astype(np.float64)
    real_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    real_prepared = la.prepare(
        la.LinearSystem(la.DenseLinearOperator(jnp.asarray(real_mat, dtype=jnp.float64))),
        real_policy,
    )
    real_t = la.solve_transpose(real_prepared, jnp.asarray(real_rhs, dtype=jnp.float64))
    real_h = la.solve_adjoint(real_prepared, jnp.asarray(real_rhs, dtype=jnp.float64))
    assert bool(real_t.successful) and bool(real_h.successful)
    ref_real_t = np.linalg.solve(real_mat.T, real_rhs)
    np.testing.assert_allclose(
        np.asarray(real_t.value, dtype=np.float64), ref_real_t, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(real_h.value, dtype=np.float64), ref_real_t, rtol=1e-11, atol=1e-12
    )

    # Complex non-Hermitian operator: A^T != A^H
    cplx_mat = _conditioned_complex_matrix(10, condition_number=1e4, seed=143)
    cplx_rhs = (rng.standard_normal(10) + 1j * rng.standard_normal(10)).astype(
        np.complex128
    )
    cplx_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="complex64",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    cplx_prepared = la.prepare(
        la.LinearSystem(
            la.DenseLinearOperator(jnp.asarray(cplx_mat, dtype=jnp.complex128))
        ),
        cplx_policy,
    )
    cplx_t = la.solve_transpose(
        cplx_prepared, jnp.asarray(cplx_rhs, dtype=jnp.complex128)
    )
    cplx_h = la.solve_adjoint(cplx_prepared, jnp.asarray(cplx_rhs, dtype=jnp.complex128))
    assert bool(cplx_t.successful) and bool(cplx_h.successful)
    ref_cplx_t = np.linalg.solve(cplx_mat.T, cplx_rhs)
    ref_cplx_h = np.linalg.solve(cplx_mat.conj().T, cplx_rhs)
    assert np.linalg.norm(ref_cplx_t - ref_cplx_h) > 1e-2
    np.testing.assert_allclose(
        np.asarray(cplx_t.value, dtype=np.complex128), ref_cplx_t, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(cplx_h.value, dtype=np.complex128), ref_cplx_h, rtol=1e-11, atol=1e-12
    )

    # Non-Euclidean DiagonalPairing: A^T != A* = W^{-1} A^T W
    weights_np = np.asarray([1.0, 5.0, 0.25, 4.0, 2.0, 8.0], dtype=np.float64)
    non_euc_mat = _conditioned_dense_matrix(6, condition_number=1e3, seed=144)
    non_euc_rhs = rng.standard_normal(6).astype(np.float64)
    weighted_space = la.ArraySpace(
        (6,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(jnp.asarray(weights_np, dtype=jnp.float64)),
    )
    weighted_prepared = la.prepare(
        la.LinearSystem(
            la.DenseLinearOperator(
                jnp.asarray(non_euc_mat, dtype=jnp.float64),
                source=weighted_space,
                target=weighted_space,
            )
        ),
        real_policy,
    )
    weighted_t = la.solve_transpose(
        weighted_prepared, jnp.asarray(non_euc_rhs, dtype=jnp.float64)
    )
    weighted_h = la.solve_adjoint(
        weighted_prepared, jnp.asarray(non_euc_rhs, dtype=jnp.float64)
    )
    assert bool(weighted_t.successful) and bool(weighted_h.successful)
    ref_weighted_t = np.linalg.solve(non_euc_mat.T, non_euc_rhs)
    hilbert_adjoint = np.diag(1.0 / weights_np) @ non_euc_mat.T @ np.diag(weights_np)
    ref_weighted_h = np.linalg.solve(hilbert_adjoint, non_euc_rhs)
    assert np.linalg.norm(ref_weighted_t - ref_weighted_h) > 1e-2
    np.testing.assert_allclose(
        np.asarray(weighted_t.value, dtype=np.float64),
        ref_weighted_t,
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(weighted_h.value, dtype=np.float64),
        ref_weighted_h,
        rtol=1e-11,
        atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 15. IterationPlan ("terminal", "inner-iteration", and stop rule)
# ---------------------------------------------------------------------------


def test_iteration_plan_terminal_inner_trace_and_early_stop() -> None:
    matrix_np = _conditioned_dense_matrix(16, condition_number=1e4, seed=151)
    rng = np.random.default_rng(152)
    rhs_np = rng.standard_normal(16).astype(np.float64)
    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=10),
    )

    # Terminal granularity
    terminal_res = la.solve(
        system,
        rhs,
        policy=policy,
        iteration=phx.execution.IterationPlan(
            granularity="terminal",
            observers=(phx.execution.IterationTraceObserver(0),),
        ),
    )
    assert bool(terminal_res.successful)
    assert terminal_res.iteration_evidence is not None
    terminal_trace = terminal_res.iteration_evidence.observer_outputs[0]
    assert int(terminal_trace.stored_count) == 0
    assert bool(terminal_trace.terminal.coordinates.terminal)

    # Inner-iteration tracing
    inner_res = la.solve(
        system,
        rhs,
        policy=policy,
        iteration=phx.execution.IterationPlan(
            granularity="inner-iteration",
            observers=(phx.execution.IterationTraceObserver(10),),
        ),
    )
    assert bool(inner_res.successful)
    assert inner_res.iteration_evidence is not None
    inner_trace = inner_res.iteration_evidence.observer_outputs[0]
    stored = int(inner_trace.stored_count)
    assert stored >= 2
    residuals = np.asarray(
        inner_trace.records.metrics.residual_norm[:stored], dtype=np.float64
    )
    assert residuals[-1] < residuals[0]

    # Stop rule terminates early with USER_STOPPED before reaching 1e-12
    stop_rule = phx.execution.CallableIterationStopRule(
        lambda initial: jnp.asarray(0, dtype=jnp.int32),
        lambda state, record: (
            state + jnp.asarray(1, dtype=jnp.int32),
            record.coordinates.ordinal >= 1,
        ),
        "stop-after-first-refinement-step",
    )
    stopped_res = la.solve(
        system,
        rhs,
        policy=policy,
        iteration=phx.execution.IterationPlan(
            granularity="inner-iteration",
            observers=(phx.execution.IterationTraceObserver(10),),
            stop_rule=stop_rule,
        ),
    )
    assert int(stopped_res.status) == int(la.LinearSolveStatus.USER_STOPPED)
    assert int(stopped_res.diagnostics.iterations) == 1
    assert stopped_res.iteration_evidence is not None
    stopped_trace = stopped_res.iteration_evidence.observer_outputs[0]
    assert int(stopped_trace.stored_count) == 1


# ---------------------------------------------------------------------------
# 16. Lifecycle prepare / refresh inside jax.lax.while_loop
# ---------------------------------------------------------------------------


def test_prepare_and_refresh_inside_lax_while_loop() -> None:
    size = 8
    steps = 4
    base_np = _conditioned_dense_matrix(size, condition_number=1e3, seed=161)
    delta_np = _conditioned_dense_matrix(size, condition_number=1e1, seed=162) * 0.05
    rng = np.random.default_rng(163)
    rhs_np = rng.standard_normal(size).astype(np.float64)

    base = jnp.asarray(base_np, dtype=jnp.float64)
    delta = jnp.asarray(delta_np, dtype=jnp.float64)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            reuse_direct_factors_only=True,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    initial_prepared = la.prepare(
        la.LinearSystem(la.DenseLinearOperator(base)),
        policy,
    )

    type _LoopCarry = tuple[Array, la.PreparedLinearSolve, Array, Array, Array]

    @eqx.filter_jit
    def run_sequence(
        prepared_init: la.PreparedLinearSolve,
    ) -> tuple[Array, Array, Array]:
        def cond_fn(carry: _LoopCarry) -> Array:
            return carry[0] < jnp.asarray(steps, dtype=jnp.int32)

        def body_fn(carry: _LoopCarry) -> _LoopCarry:
            step, prepared_curr, solutions, versions, successes = carry
            scale = (step + jnp.asarray(1, dtype=jnp.int32)).astype(jnp.float64)
            updated_matrix = base + scale * delta
            refreshed = la.refresh(
                prepared_curr,
                la.LinearSystem(la.DenseLinearOperator(updated_matrix)),
            )
            solved = la.solve(refreshed, rhs)
            return (
                step + jnp.asarray(1, dtype=jnp.int32),
                refreshed,
                solutions.at[step].set(solved.value),
                versions.at[step].set(solved.provenance.operator_numeric_version),
                successes.at[step].set(solved.successful),
            )

        init_carry: _LoopCarry = (
            jnp.asarray(0, dtype=jnp.int32),
            prepared_init,
            jnp.zeros((steps, size), dtype=jnp.float64),
            jnp.zeros((steps,), dtype=jnp.int32),
            jnp.zeros((steps,), dtype=jnp.bool_),
        )
        _, _, final_solutions, final_versions, final_successes = jax.lax.while_loop(
            cond_fn, body_fn, init_carry
        )
        return final_solutions, final_versions, final_successes

    solutions, versions, successes = run_sequence(initial_prepared)
    assert bool(jnp.all(successes))
    np.testing.assert_array_equal(
        np.asarray(versions, dtype=np.int32),
        np.asarray([1, 2, 3, 4], dtype=np.int32),
    )
    solutions_np = np.asarray(solutions, dtype=np.float64)
    for step in range(steps):
        expected = np.linalg.solve(base_np + float(step + 1) * delta_np, rhs_np)
        err = np.linalg.norm(solutions_np[step] - expected) / np.linalg.norm(expected)
        assert err < 1e-12


# ---------------------------------------------------------------------------
# 17. Compensated & float64 Residual Accumulation on float32 Dense & Sparse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", ["compensated", "float64"], ids=["compensated", "float64"]
)
@pytest.mark.parametrize(
    "operator_kind",
    ["dense", "sparse-coordinate", "sparse-traced-map"],
    ids=["dense", "sparse-coordinate", "sparse-traced-map"],
)
def test_compensated_and_float64_residual_accumulation_dense_and_sparse(
    mode: Literal["compensated", "float64"],
    operator_kind: Literal["dense", "sparse-coordinate", "sparse-traced-map"],
) -> None:
    size = 12
    rng = np.random.default_rng(171)
    planted_x = rng.standard_normal(size).astype(np.float64)

    if operator_kind == "dense":
        mat_f32_np = _conditioned_dense_matrix(
            size, condition_number=2e5, seed=172
        ).astype(np.float32)
        ref_matrix = mat_f32_np.astype(np.float64)
        operator: la.AbstractLinearOperator = la.DenseLinearOperator(
            jnp.asarray(mat_f32_np, dtype=jnp.float32)
        )
    else:
        relation, coeffs, ref_matrix = _sparse_ill_conditioned_data(
            size, np.dtype(np.float32)
        )
        assert np.linalg.cond(ref_matrix) > 1e5
        if operator_kind == "sparse-coordinate":
            space_f32 = la.ArraySpace((size,), dtype=jnp.float32)
            operator = SparseCoordinateOperator(
                relation,
                coeffs,
                source=space_f32,
                target=space_f32,
                operator_id=f"test-sparse-ill-coord-{size}",
            )
        else:
            operator = SparseLinearMap(
                relation,
                coeffs,
                operator_id=f"test-sparse-ill-map-{size}",
            )

    rhs_f32_np = (ref_matrix @ planted_x).astype(np.float32)
    ref_solution = np.linalg.solve(ref_matrix, rhs_f32_np.astype(np.float64))
    rhs_jax = jnp.asarray(rhs_f32_np, dtype=jnp.float32)

    def make_policy(
        accum_mode: la.ResidualAccumulationMode,
    ) -> la.LinearSolvePolicy:
        return la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.DenseLU()),
                acceptance=la.RefinementAcceptancePolicy(
                    residual_accumulation=accum_mode
                ),
            ),
            tolerance=la.TolerancePolicy(
                relative=5e-7, absolute=0.0, max_steps=16, min_steps=2
            ),
            failure=la.FailurePolicy("status"),
        )

    @eqx.filter_jit
    def solve_traced(
        op: la.AbstractLinearOperator,
        b: Array,
        pol: la.LinearSolvePolicy,
    ) -> la.LinearSolveResult:
        return la.solve(la.LinearSystem(op), b, policy=pol)

    def run_solve(pol: la.LinearSolvePolicy) -> la.LinearSolveResult:
        if operator_kind == "sparse-traced-map":
            return solve_traced(operator, rhs_jax, pol)
        return la.solve(la.LinearSystem(operator), rhs_jax, policy=pol)

    # Fault adequacy: uncompensated float32 residuals cannot reach rel_error < 1e-6.
    coord_result = run_solve(make_policy("coordinate"))
    coord_sol_f64 = np.asarray(coord_result.value, dtype=np.float32).astype(np.float64)
    coord_rel_error = np.linalg.norm(coord_sol_f64 - ref_solution) / np.linalg.norm(
        ref_solution
    )
    assert coord_rel_error > 1e-4

    # Compensated and float64 residual accumulation both converge cleanly to < 1e-6.
    result = run_solve(make_policy(mode))
    assert bool(result.successful)
    solution_f64 = np.asarray(result.value, dtype=np.float32).astype(np.float64)
    rel_error = np.linalg.norm(solution_f64 - ref_solution) / np.linalg.norm(ref_solution)
    assert rel_error < 1e-6

    assert result.refinement is not None
    evidence = result.refinement.precision_evidence
    assert evidence is not None
    expected_residual_role = "float64" if mode == "float64" else "float32"
    observed = dict(evidence.observed)
    assert observed["storage"] == "float32"
    assert observed["residual"] == expected_residual_role
    assert observed["accumulation"] == expected_residual_role
    assert result.provenance.effective_precision is not None
    assert result.provenance.effective_precision.residual_dtype == expected_residual_role


@pytest.mark.parametrize(
    "mode", ["compensated", "float64"], ids=["compensated", "float64"]
)
def test_residual_accumulation_refuses_matrix_free_operator(
    mode: Literal["compensated", "float64"],
) -> None:
    space = la.ArraySpace((4,), dtype=jnp.float32)
    matrix_free = la.FunctionLinearOperator(
        lambda x: jnp.asarray(2.0, dtype=jnp.float32) * x,
        source=space,
        target=space,
        operator_id="test:matrix-free-residual-accum",
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.GMRES(restart=4)),
            acceptance=la.RefinementAcceptancePolicy(residual_accumulation=mode),
        )
    )
    with pytest.raises(la.LinearCapabilityError):
        la.plan(la.LinearSystem(matrix_free), policy)


# ---------------------------------------------------------------------------
# 18. Resource Refusal, plan_id Sensitivity & Archive Codec Round-Trip
# ---------------------------------------------------------------------------


def test_resource_policy_refuses_excessive_factorization_krylov_and_workspace_bytes() -> (
    None
):
    matrix_np = _conditioned_dense_matrix(16, condition_number=1e2, seed=181)
    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(matrix_np, dtype=jnp.float64))
    )

    with pytest.raises(ValueError, match="factorization"):
        la.plan(
            system,
            la.LinearSolvePolicy(
                la.IterativeRefinement(
                    la.LinearSolvePolicy(la.DenseLU()),
                    child_dtype="float32",
                ),
                resources=la.SolveResourcePolicy(factorization_bytes=16),
            ),
        )

    with pytest.raises(ValueError, match="Krylov basis"):
        la.plan(
            system,
            la.LinearSolvePolicy(
                la.IterativeRefinement(
                    la.LinearSolvePolicy(la.DenseLU()),
                    child_dtype="float32",
                    gmres_fallback=la.GMRES(restart=8),
                ),
                resources=la.SolveResourcePolicy(krylov_basis_bytes=16),
            ),
        )

    with pytest.raises(ValueError, match="workspace"):
        la.plan(
            system,
            la.LinearSolvePolicy(
                la.IterativeRefinement(
                    la.LinearSolvePolicy(la.DenseLU()),
                    child_dtype="float32",
                ),
                resources=la.SolveResourcePolicy(workspace_bytes=16),
            ),
        )


def test_plan_id_distinguishes_every_refinement_configuration_field() -> None:
    matrix_np = _conditioned_dense_matrix(
        8, condition_number=1e2, seed=182, symmetric_pd=True
    )
    system = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(matrix_np, dtype=jnp.float64),
            properties=_spd_properties(),
        )
    )
    base_child = la.LinearSolvePolicy(la.DenseLU())
    variants: dict[str, la.IterativeRefinement] = {
        "baseline": la.IterativeRefinement(base_child, child_dtype="float32"),
        "child_dtype": la.IterativeRefinement(base_child, child_dtype="float64"),
        "criterion": la.IterativeRefinement(
            base_child,
            child_dtype="float32",
            acceptance=la.RefinementAcceptancePolicy(criterion="energy"),
        ),
        "residual_accumulation": la.IterativeRefinement(
            base_child,
            child_dtype="float32",
            acceptance=la.RefinementAcceptancePolicy(residual_accumulation="compensated"),
        ),
        "equilibration": la.IterativeRefinement(
            base_child,
            child_dtype="float32",
            equilibration=la.EquilibrationPolicy("ruiz"),
        ),
        "gmres_fallback": la.IterativeRefinement(
            base_child,
            child_dtype="float32",
            gmres_fallback=la.GMRES(restart=8),
        ),
        "fallback": la.IterativeRefinement(
            base_child,
            child_dtype="float32",
            fallback=la.LinearSolvePolicy(la.DenseLU()),
        ),
        "reuse_direct_factors_only": la.IterativeRefinement(
            base_child,
            child_dtype="float32",
            reuse_direct_factors_only=False,
        ),
    }
    plan_ids = {
        name: la.plan(system, la.LinearSolvePolicy(method)).plan_id
        for name, method in variants.items()
    }
    assert len(set(plan_ids.values())) == len(variants)


def test_archive_codec_round_trip_preserves_iterative_refinement_policy() -> None:
    from phydrax.meshing._codec._discretization import register_archive_types

    register_archive_types()
    matrix_np = _conditioned_dense_matrix(
        8, condition_number=4e1, seed=183, symmetric_pd=True
    )
    rng = np.random.default_rng(184)
    rhs_np = rng.standard_normal(8).astype(np.float64)
    system = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(matrix_np, dtype=jnp.float64),
            properties=_spd_properties(),
        )
    )
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    child_policy = la.LinearSolvePolicy(
        la.PCG(),
        preconditioning=la.PreconditioningPolicy(la.JacobiPreconditionerBuilder()),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
        tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=6),
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            child_policy,
            equilibration=la.EquilibrationPolicy("symmetric-ruiz", max_steps=6),
            acceptance=la.RefinementAcceptancePolicy(
                criterion="energy",
                on_violation="fallback",
                residual_accumulation="compensated",
                damping=True,
                progress_threshold=0.8,
            ),
            fallback=la.LinearSolvePolicy(
                la.PCG(),
                preconditioning=la.PreconditioningPolicy(
                    la.JacobiPreconditionerBuilder()
                ),
            ),
            reuse_direct_factors_only=False,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=20),
    )

    recipe = model_structure_recipe(policy)
    restored = model_from_structure_recipe(recipe, limits=None)
    assert type(restored) is la.LinearSolvePolicy
    assert restored == policy
    assert la.plan(system, restored).plan_id == la.plan(system, policy).plan_id

    builder = la.LinearSolvePreconditionerBuilder(child_policy)
    builder_restored = model_from_structure_recipe(
        model_structure_recipe(builder), limits=None
    )
    assert type(builder_restored) is la.LinearSolvePreconditionerBuilder
    assert builder_restored == builder

    original_res = la.solve(system, rhs, policy=policy)
    restored_res = la.solve(system, rhs, policy=restored)
    assert bool(original_res.successful) and bool(restored_res.successful)
    np.testing.assert_allclose(
        np.asarray(restored_res.value, dtype=np.float64),
        np.asarray(original_res.value, dtype=np.float64),
        rtol=0.0,
        atol=0.0,
    )


# ---------------------------------------------------------------------------
# 19. Trainable Preconditioner Neutrality & Fault Adequacy
# ---------------------------------------------------------------------------


def test_trainable_preconditioner_neutrality_and_non_trainable_policies() -> None:
    space = la.ArraySpace((4,), dtype=jnp.float64)
    log_scale = jnp.zeros((4,), dtype=jnp.float64)
    preconditioner = _TrainableScalePreconditioner(log_scale, space)

    acceptance = la.RefinementAcceptancePolicy()
    mixed_precision = la.MixedPrecisionPolicy(factorization_dtype="float32")
    assert isinstance(acceptance, phx.NonTrainableState)
    assert isinstance(mixed_precision, phx.NonTrainableState)

    child_policy = la.LinearSolvePolicy(
        la.FGMRES(restart=4),
        preconditioning=la.PreconditioningPolicy(
            preconditioner,
            side="right",
            refresh="frozen",
        ),
        tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=2),
    )
    method = la.IterativeRefinement(child_policy, acceptance=acceptance)
    assert not isinstance(method, phx.NonTrainableState)

    policy = la.LinearSolvePolicy(
        method,
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=4),
        differentiation=la.DifferentiationPolicy("algorithmic"),
    )

    parameters, model_state, fixed = phx.partition_parameters(policy)
    assert _array_leaf_ids(parameters) == {id(preconditioner.log_scale)}
    assert not _array_leaf_ids(model_state)
    assert _array_leaf_ids(fixed).isdisjoint(_array_leaf_ids(parameters))

    dynamic, static = eqx.partition(policy, eqx.is_inexact_array)
    assert _array_leaf_ids(dynamic) == {id(preconditioner.log_scale)}
    assert eqx.combine(dynamic, static) == policy

    matrix = jnp.diag(jnp.asarray([2.0, 4.0, 6.0, 8.0], dtype=jnp.float64))
    rhs = jnp.asarray([1.0, -2.0, 3.0, -4.0], dtype=jnp.float64)
    system = la.LinearSystem(la.DenseLinearOperator(matrix))

    def loss(param_lane: PyTree[Any]) -> Array:
        recombined = phx.combine_parameters(param_lane, model_state, fixed)
        res = la.solve(system, rhs, policy=recombined)
        return jnp.sum(res.value**2)

    grad_params = jax.grad(loss)(parameters)
    grad_leaves = [leaf for leaf in jax.tree.leaves(grad_params) if eqx.is_array(leaf)]
    assert len(grad_leaves) == 1
    assert bool(jnp.all(jnp.isfinite(grad_leaves[0])))


def test_fault_adequacy_nonfinite_rhs_and_singular_operator() -> None:
    # Non-finite RHS -> NONFINITE_INPUT
    well_matrix = _conditioned_dense_matrix(6, condition_number=1e2, seed=191)
    well_system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(well_matrix, dtype=jnp.float64))
    )
    status_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
        ),
        failure=la.FailurePolicy("status"),
    )
    nan_rhs = jnp.asarray([1.0, jnp.nan, 2.0, 3.0, 4.0, 5.0], dtype=jnp.float64)
    nan_result = la.solve(well_system, nan_rhs, policy=status_policy)
    assert not bool(nan_result.successful)
    assert int(nan_result.status) == int(la.LinearSolveStatus.NONFINITE_INPUT)

    # Exact singular operator -> non-SUCCESS in status mode, raises in error mode
    singular_mat = np.asarray(
        [
            [2.0, 1.0, 0.0, 0.0],
            [2.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 1.0],
            [0.0, 0.0, 1.0, 4.0],
        ],
        dtype=np.float64,
    )
    singular_system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(singular_mat, dtype=jnp.float64))
    )
    rhs = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)

    singular_status_res = la.solve(singular_system, rhs, policy=status_policy)
    assert not bool(singular_status_res.successful)
    assert int(singular_status_res.status) == int(la.LinearSolveStatus.SINGULAR)

    error_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
        ),
        failure=la.FailurePolicy("error"),
    )
    with pytest.raises((eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError)):
        jax.block_until_ready(la.solve(singular_system, rhs, policy=error_policy).value)


# ---------------------------------------------------------------------------
# 20. Dense Mixed-Precision LU Hager-Higham Screening & Extreme Scaling
# ---------------------------------------------------------------------------


def test_dense_mixed_precision_lu_hager_higham_rejects_block_diagonal_and_singular() -> (
    None
):
    policy = la.LinearSolvePolicy(
        la.DenseLU(),
        precision=la.MixedPrecisionPolicy(
            factorization_dtype="float32",
            maximum_refinement_steps=8,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )

    # Classic Hager-Higham Stage-2 counterexample: naive 5-step Hager returns ~2.0,
    # while true 1-norm condition is ~2e6 (exceeding the float32 safe limit ~8.4e5).
    block_diag_np = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 1.0 - 1e-6],
            [0.0, 1.0 - 1e-6, 1.0],
        ],
        dtype=np.float64,
    )
    block_system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(block_diag_np, dtype=jnp.float64))
    )
    with pytest.raises(la.LinearCapabilityError, match="condition estimate"):
        la.prepare(block_system, policy)

    singular_np = np.asarray(
        [
            [2.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 0.0, 3.0],
        ],
        dtype=np.float64,
    )
    singular_system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(singular_np, dtype=jnp.float64))
    )
    with pytest.raises(la.LinearCapabilityError, match="condition estimate"):
        la.prepare(singular_system, policy)


def test_dense_mixed_precision_lu_complex_scalar_and_finite_gradients() -> None:
    real_policy = la.LinearSolvePolicy(
        la.DenseLU(),
        precision=la.MixedPrecisionPolicy(
            factorization_dtype="float32",
            maximum_refinement_steps=8,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    complex_policy = la.LinearSolvePolicy(
        la.DenseLU(),
        precision=la.MixedPrecisionPolicy(
            factorization_dtype="complex64",
            maximum_refinement_steps=8,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )

    # Complex128 outer / complex64 factorization
    cplx_mat_np = _conditioned_complex_matrix(6, condition_number=5e2, seed=201)
    rng = np.random.default_rng(202)
    cplx_rhs_np = (rng.standard_normal(6) + 1j * rng.standard_normal(6)).astype(
        np.complex128
    )
    cplx_ref = np.linalg.solve(cplx_mat_np, cplx_rhs_np)
    cplx_res = la.solve(
        la.LinearSystem(
            la.DenseLinearOperator(jnp.asarray(cplx_mat_np, dtype=jnp.complex128))
        ),
        jnp.asarray(cplx_rhs_np, dtype=jnp.complex128),
        policy=complex_policy,
    )
    assert bool(cplx_res.successful)
    assert (
        _scaled_relative_error(np.asarray(cplx_res.value, dtype=np.complex128), cplx_ref)
        < 1e-12
    )

    # n == 1 scalar system
    scalar_res = la.solve(
        la.LinearSystem(la.DenseLinearOperator(jnp.asarray([[2.5]], dtype=jnp.float64))),
        jnp.asarray([5.0], dtype=jnp.float64),
        policy=real_policy,
    )
    assert bool(scalar_res.successful)
    np.testing.assert_allclose(
        np.asarray(scalar_res.value, dtype=np.float64),
        np.asarray([2.0], dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
    )

    # jax.grad through mixed-precision DenseLU produces finite, accurate gradients
    mat_np = _conditioned_dense_matrix(5, condition_number=2e2, seed=203)
    rhs_np = rng.standard_normal(5).astype(np.float64)
    weights_np = rng.standard_normal(5).astype(np.float64)
    x_ref = np.linalg.solve(mat_np, rhs_np)
    lam_ref = np.linalg.solve(mat_np.T, weights_np)
    grad_a_ref = -np.outer(lam_ref, x_ref)

    def loss_fn(mat: Array, vec: Array) -> Array:
        solved = la.solve(
            la.LinearSystem(la.DenseLinearOperator(mat)),
            vec,
            policy=real_policy,
        )
        return jnp.vdot(jnp.asarray(weights_np, dtype=jnp.float64), solved.value)

    grad_a, grad_b = jax.grad(loss_fn, argnums=(0, 1))(
        jnp.asarray(mat_np, dtype=jnp.float64),
        jnp.asarray(rhs_np, dtype=jnp.float64),
    )
    assert bool(jnp.all(jnp.isfinite(grad_a)))
    assert bool(jnp.all(jnp.isfinite(grad_b)))
    np.testing.assert_allclose(
        np.asarray(grad_a, dtype=np.float64), grad_a_ref, rtol=1e-9, atol=1e-10
    )
    np.testing.assert_allclose(
        np.asarray(grad_b, dtype=np.float64), lam_ref, rtol=1e-9, atol=1e-10
    )


@pytest.mark.parametrize(
    "rhs_scale",
    [1e200, 1e-200],
    ids=["rhs-1e200", "rhs-1e-200"],
)
def test_dense_mixed_precision_lu_extreme_rhs_scaling(rhs_scale: float) -> None:
    mat_np = np.asarray(
        [[1.0, 1.0 - 1e-4], [1.0 - 1e-4, 1.0]],
        dtype=np.float64,
    )
    rhs_np = np.asarray([rhs_scale, rhs_scale], dtype=np.float64)
    ref_solution = np.linalg.solve(mat_np, rhs_np)

    policy = la.LinearSolvePolicy(
        la.DenseLU(),
        precision=la.MixedPrecisionPolicy(
            factorization_dtype="float32",
            maximum_refinement_steps=8,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    result = la.solve(
        la.LinearSystem(la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))),
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=policy,
    )
    assert bool(result.successful)
    assert int(result.diagnostics.refinement_steps) >= 1
    assert (
        _scaled_relative_error(np.asarray(result.value, dtype=np.float64), ref_solution)
        < 1e-10
    )


@pytest.mark.parametrize(
    "matrix_scale",
    [1e50, 1e-50],
    ids=["matrix-1e50", "matrix-1e-50"],
)
def test_dense_mixed_precision_lu_extreme_matrix_scaling(matrix_scale: float) -> None:
    base_np = np.asarray(
        [[1.0, 1.0 - 1e-4], [1.0 - 1e-4, 1.0]],
        dtype=np.float64,
    )
    mat_np = matrix_scale * base_np
    rhs_np = np.asarray([1.0, -2.0], dtype=np.float64)
    ref_solution = np.linalg.solve(mat_np, rhs_np)

    policy = la.LinearSolvePolicy(
        la.DenseLU(),
        precision=la.MixedPrecisionPolicy(
            factorization_dtype="float32",
            maximum_refinement_steps=8,
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    prepared = la.prepare(
        la.LinearSystem(la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))),
        policy,
    )
    result = la.solve(prepared, jnp.asarray(rhs_np, dtype=jnp.float64))
    assert bool(result.successful)
    assert (
        _scaled_relative_error(np.asarray(result.value, dtype=np.float64), ref_solution)
        < 1e-10
    )


# ---------------------------------------------------------------------------
# 21. Compensated & Float64 Residual Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode", ["compensated", "float64"], ids=["compensated", "float64"]
)
def test_compensated_and_float64_residual_composed_transpose_adjoint_complex(
    mode: Literal["compensated", "float64"],
) -> None:
    mat_np = _conditioned_complex_matrix(6, condition_number=1e3, seed=211)
    rng = np.random.default_rng(212)
    rhs_np = (rng.standard_normal(6) + 1j * rng.standard_normal(6)).astype(np.complex128)
    # Both (A^H)^T and (A^T)^H equal conj(A), distinct from A^H.
    ref_conj = np.linalg.solve(mat_np.conj(), rhs_np)
    ref_herm = np.linalg.solve(mat_np.conj().T, rhs_np)
    assert _scaled_relative_error(ref_conj, ref_herm) > 1e-2

    base_op = la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.complex128))
    composed_op = la.TransposeLinearOperator(la.AdjointLinearOperator(base_op))
    transposed_op = la.TransposeLinearOperator(base_op)

    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="complex64",
            acceptance=la.RefinementAcceptancePolicy(residual_accumulation=mode),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    rhs = jnp.asarray(rhs_np, dtype=jnp.complex128)

    composed_res = la.solve(la.LinearSystem(composed_op), rhs, policy=policy)
    assert bool(composed_res.successful)
    assert (
        _scaled_relative_error(
            np.asarray(composed_res.value, dtype=np.complex128), ref_conj
        )
        < 1e-12
    )

    prepared_t = la.prepare(la.LinearSystem(transposed_op), policy)
    adjoint_of_t_res = la.solve_adjoint(prepared_t, rhs)
    assert bool(adjoint_of_t_res.successful)
    assert (
        _scaled_relative_error(
            np.asarray(adjoint_of_t_res.value, dtype=np.complex128), ref_conj
        )
        < 1e-12
    )


@pytest.mark.parametrize(
    "mode", ["compensated", "float64"], ids=["compensated", "float64"]
)
def test_compensated_and_float64_residual_diagonal_pairing_adjoint_and_operator_pairing_refusal(
    mode: Literal["compensated", "float64"],
) -> None:
    rng = np.random.default_rng(213)
    w_u = np.asarray([1.5, 4.0, 0.5, 2.5], dtype=np.float64)
    w_v = np.asarray([2.0, 0.75, 3.5, 1.25], dtype=np.float64)
    real_mat = _conditioned_dense_matrix(4, condition_number=2e2, seed=214)
    real_rhs = rng.standard_normal(4).astype(np.float64)
    space_u = la.ArraySpace(
        (4,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(jnp.asarray(w_u, dtype=jnp.float64)),
    )
    space_v = la.ArraySpace(
        (4,),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(jnp.asarray(w_v, dtype=jnp.float64)),
    )
    real_op = la.DenseLinearOperator(
        jnp.asarray(real_mat, dtype=jnp.float64),
        source=space_u,
        target=space_v,
    )
    real_adj_matrix = np.diag(1.0 / w_u) @ real_mat.T @ np.diag(w_v)
    real_adj_ref = np.linalg.solve(real_adj_matrix, real_rhs)

    real_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            acceptance=la.RefinementAcceptancePolicy(residual_accumulation=mode),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    real_prepared = la.prepare(la.LinearSystem(real_op), real_policy)
    real_adj_res = la.solve_adjoint(
        real_prepared, jnp.asarray(real_rhs, dtype=jnp.float64)
    )
    assert bool(real_adj_res.successful)
    assert (
        _scaled_relative_error(
            np.asarray(real_adj_res.value, dtype=np.float64), real_adj_ref
        )
        < 1e-12
    )

    # Complex DiagonalPairing adjoint: A* = G_U^{-1} A^H G_V
    cplx_mat = _conditioned_complex_matrix(4, condition_number=2e2, seed=215)
    cplx_rhs = (rng.standard_normal(4) + 1j * rng.standard_normal(4)).astype(
        np.complex128
    )
    cspace_u = la.ArraySpace(
        (4,),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(jnp.asarray(w_u, dtype=jnp.float64)),
    )
    cspace_v = la.ArraySpace(
        (4,),
        dtype=jnp.complex128,
        pairing=la.DiagonalPairing(jnp.asarray(w_v, dtype=jnp.float64)),
    )
    cplx_op = la.DenseLinearOperator(
        jnp.asarray(cplx_mat, dtype=jnp.complex128),
        source=cspace_u,
        target=cspace_v,
    )
    cplx_adj_matrix = np.diag(1.0 / w_u) @ cplx_mat.conj().T @ np.diag(w_v)
    cplx_adj_ref = np.linalg.solve(cplx_adj_matrix, cplx_rhs)
    cplx_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="complex64",
            acceptance=la.RefinementAcceptancePolicy(residual_accumulation=mode),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    cplx_prepared = la.prepare(la.LinearSystem(cplx_op), cplx_policy)
    cplx_adj_res = la.solve_adjoint(
        cplx_prepared, jnp.asarray(cplx_rhs, dtype=jnp.complex128)
    )
    assert bool(cplx_adj_res.successful)
    assert (
        _scaled_relative_error(
            np.asarray(cplx_adj_res.value, dtype=np.complex128), cplx_adj_ref
        )
        < 1e-12
    )

    # Non-diagonal OperatorPairing must be refused with LinearCapabilityError on adjoint
    metric_np = _conditioned_dense_matrix(
        4, condition_number=10.0, seed=216, symmetric_pd=True
    )
    metric_op = la.DenseLinearOperator(
        jnp.asarray(metric_np, dtype=jnp.float64),
        properties=_spd_properties(),
    )
    metric_prepared = la.prepare(
        la.LinearSystem(metric_op),
        la.LinearSolvePolicy(la.DenseCholesky()),
    )
    op_space = la.ArraySpace(
        (4,),
        dtype=jnp.float64,
        pairing=la.OperatorPairing(metric_op, prepared_inverse=metric_prepared),
    )
    op_paired = la.DenseLinearOperator(
        jnp.asarray(real_mat, dtype=jnp.float64),
        source=op_space,
        target=op_space,
    )
    same_prec_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            acceptance=la.RefinementAcceptancePolicy(residual_accumulation=mode),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    op_prepared = la.prepare(la.LinearSystem(op_paired), same_prec_policy)
    with pytest.raises(la.LinearCapabilityError, match="diagonal pairings"):
        la.solve_adjoint(op_prepared, jnp.asarray(real_rhs, dtype=jnp.float64))


@pytest.mark.parametrize(
    "mode", ["compensated", "float64"], ids=["compensated", "float64"]
)
def test_compensated_and_float64_residual_banded_wide_bandwidth_and_empty_system(
    mode: Literal["compensated", "float64"],
) -> None:
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            acceptance=la.RefinementAcceptancePolicy(residual_accumulation=mode),
        ),
        tolerance=la.TolerancePolicy(relative=1e-6, absolute=0.0),
    )

    # Bandwidths strictly larger than matrix dimension n = 3 (lower_bw = upper_bw = 5)
    bands_np = np.zeros((5 + 5 + 1, 3), dtype=np.float32)
    bands_np[5, :] = np.asarray([4.0, 5.0, 6.0], dtype=np.float32)
    bands_np[4, 1:] = np.asarray([0.5, -0.3], dtype=np.float32)
    bands_np[6, :-1] = np.asarray([-0.4, 0.2], dtype=np.float32)
    bands_np[3, 2:] = np.asarray([0.15], dtype=np.float32)
    bands_np[7, :1] = np.asarray([-0.25], dtype=np.float32)
    wide_op = la.BandedLinearOperator(
        jnp.asarray(bands_np, dtype=jnp.float32),
        lower_bandwidth=5,
        upper_bandwidth=5,
    )
    dense_ref = np.asarray(
        la.materialize(wide_op, la.MaterializationPolicy()),
        dtype=np.float64,
    )
    rhs_np = np.asarray([1.0, -2.0, 3.0], dtype=np.float32)
    ref_solution = np.linalg.solve(dense_ref, rhs_np.astype(np.float64))

    res_wide = la.solve(
        la.LinearSystem(wide_op),
        jnp.asarray(rhs_np, dtype=jnp.float32),
        policy=policy,
    )
    assert bool(res_wide.successful)
    assert (
        _scaled_relative_error(
            np.asarray(res_wide.value, dtype=np.float32).astype(np.float64),
            ref_solution,
        )
        < 1e-6
    )

    # Empty n == 0 banded system
    empty_op = la.BandedLinearOperator(
        jnp.zeros((3, 0), dtype=jnp.float32),
        lower_bandwidth=1,
        upper_bandwidth=1,
    )
    res_empty = la.solve(
        la.LinearSystem(empty_op),
        jnp.zeros((0,), dtype=jnp.float32),
        policy=policy,
    )
    assert bool(res_empty.successful)
    assert res_empty.value.shape == (0,)


def test_compensated_residual_overflow_safe_dekker_two_prod_large_float32() -> None:
    scale_f32 = np.float32(1e35)
    base_np = np.asarray([[2.0, 0.5], [0.25, 3.0]], dtype=np.float32)
    rhs_unit_np = np.asarray([1.0, -2.0], dtype=np.float32)
    ref_solution = np.linalg.solve(
        base_np.astype(np.float64), rhs_unit_np.astype(np.float64)
    )

    scaled_op = la.ScaledLinearOperator(
        la.DenseLinearOperator(jnp.asarray(base_np, dtype=jnp.float32)),
        jnp.asarray(scale_f32, dtype=jnp.float32),
    )
    rhs_big = jnp.asarray(rhs_unit_np * scale_f32, dtype=jnp.float32)
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            acceptance=la.RefinementAcceptancePolicy(residual_accumulation="compensated"),
        ),
        tolerance=la.TolerancePolicy(relative=1e-6, absolute=0.0),
    )
    result = la.solve(la.LinearSystem(scaled_op), rhs_big, policy=policy)
    assert bool(result.successful)
    assert bool(jnp.all(jnp.isfinite(result.value)))
    assert (
        _scaled_relative_error(
            np.asarray(result.value, dtype=np.float32).astype(np.float64),
            ref_solution,
        )
        < 1e-6
    )


# ---------------------------------------------------------------------------
# 22. Refinement Runtime, Differentiation, Escalation & Policy Edge Cases
# ---------------------------------------------------------------------------


def test_operator_pairing_with_equilibration_solve_adjoint_accuracy() -> None:
    mat_np = np.asarray(
        [
            [1e2, 2.0, 0.5, 0.1],
            [-0.5, 1e-1, 0.4, 0.2],
            [0.1, -0.3, 5e1, 0.6],
            [0.2, 0.1, -0.4, 3e-1],
        ],
        dtype=np.float64,
    )
    rhs_np = np.asarray([1.0, -2.0, 0.5, 3.0], dtype=np.float64)
    metric_np = _conditioned_dense_matrix(
        4, condition_number=5.0, seed=221, symmetric_pd=True
    )
    metric_op = la.DenseLinearOperator(
        jnp.asarray(metric_np, dtype=jnp.float64),
        properties=_spd_properties(),
    )
    metric_prepared = la.prepare(
        la.LinearSystem(metric_op),
        la.LinearSolvePolicy(la.DenseCholesky()),
    )
    op_space = la.ArraySpace(
        (4,),
        dtype=jnp.float64,
        pairing=la.OperatorPairing(metric_op, prepared_inverse=metric_prepared),
    )
    operator = la.DenseLinearOperator(
        jnp.asarray(mat_np, dtype=jnp.float64),
        source=op_space,
        target=op_space,
    )
    adjoint_matrix = np.linalg.solve(metric_np, mat_np.T @ metric_np)
    ref_solution = np.linalg.solve(adjoint_matrix, rhs_np)

    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            equilibration=la.EquilibrationPolicy("ruiz"),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )
    prepared = la.prepare(la.LinearSystem(operator), policy)
    result = la.solve_adjoint(prepared, jnp.asarray(rhs_np, dtype=jnp.float64))
    assert bool(result.successful)
    assert (
        _scaled_relative_error(np.asarray(result.value, dtype=np.float64), ref_solution)
        < 1e-12
    )


@pytest.mark.parametrize(
    "diff_mode",
    ["mathematical", "rhs-only"],
    ids=["mathematical", "rhs-only"],
)
def test_solve_transpose_and_solve_adjoint_gradients_match_finite_differences(
    diff_mode: Literal["mathematical", "rhs-only"],
) -> None:
    mat_np = _conditioned_dense_matrix(4, condition_number=2e1, seed=222)
    rng = np.random.default_rng(223)
    rhs_np = rng.standard_normal(4).astype(np.float64)
    weights_np = rng.standard_normal(4).astype(np.float64)
    weights = jnp.asarray(weights_np, dtype=jnp.float64)
    matrix = jnp.asarray(mat_np, dtype=jnp.float64)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
        differentiation=la.DifferentiationPolicy(diff_mode),
    )

    x_t_ref = np.linalg.solve(mat_np.T, rhs_np)
    lam_ref = np.linalg.solve(mat_np, weights_np)
    grad_a_ref = (
        -np.outer(x_t_ref, lam_ref)
        if diff_mode == "mathematical"
        else np.zeros_like(mat_np)
    )

    def eval_transformed(m: Array, b: Array, *, use_adjoint: bool) -> Array:
        prepared = la.prepare(la.LinearSystem(la.DenseLinearOperator(m)), policy)
        res = (
            la.solve_adjoint(prepared, b)
            if use_adjoint
            else la.solve_transpose(prepared, b)
        )
        return jnp.vdot(weights, res.value)

    eps = 1e-6
    for use_adjoint in (False, True):
        gm, gb = jax.grad(
            lambda m, b: eval_transformed(m, b, use_adjoint=use_adjoint),
            argnums=(0, 1),
        )(matrix, rhs)
        gm_np = np.asarray(gm, dtype=np.float64)
        gb_np = np.asarray(gb, dtype=np.float64)
        np.testing.assert_allclose(gm_np, grad_a_ref, rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(gb_np, lam_ref, rtol=1e-9, atol=1e-10)

        # Cross-check with central finite differences against NumPy solve.
        fd_b = np.zeros_like(rhs_np)
        for idx in range(4):
            e_i = np.zeros(4, dtype=np.float64)
            e_i[idx] = eps
            plus = float(weights_np @ np.linalg.solve(mat_np.T, rhs_np + e_i))
            minus = float(weights_np @ np.linalg.solve(mat_np.T, rhs_np - e_i))
            fd_b[idx] = (plus - minus) / (2.0 * eps)
        np.testing.assert_allclose(gb_np, fd_b, rtol=1e-7, atol=1e-8)

        if diff_mode == "mathematical":
            fd_a = np.zeros_like(mat_np)
            for row in range(4):
                for col in range(4):
                    e_rc = np.zeros_like(mat_np)
                    e_rc[row, col] = eps
                    plus = float(weights_np @ np.linalg.solve((mat_np + e_rc).T, rhs_np))
                    minus = float(weights_np @ np.linalg.solve((mat_np - e_rc).T, rhs_np))
                    fd_a[row, col] = (plus - minus) / (2.0 * eps)
            np.testing.assert_allclose(gm_np, fd_a, rtol=1e-7, atol=1e-8)


def test_zero_guard_fail_succeeds_on_exact_zero_rhs_and_exact_initial_guess_with_min_steps() -> (
    None
):
    mat_np = _conditioned_dense_matrix(5, condition_number=5e1, seed=224)
    rhs_np = np.asarray([1.0, -2.0, 0.5, 3.0, -1.5], dtype=np.float64)
    x_exact = np.linalg.solve(mat_np, rhs_np)
    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            acceptance=la.RefinementAcceptancePolicy(zero_guard="fail"),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, min_steps=1),
        failure=la.FailurePolicy("status"),
    )

    zero_res = la.solve(system, jnp.zeros((5,), dtype=jnp.float64), policy=policy)
    assert bool(zero_res.successful)
    assert int(zero_res.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_array_equal(
        np.asarray(zero_res.value, dtype=np.float64),
        np.zeros((5,), dtype=np.float64),
    )

    exact_res = la.solve(
        system,
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=policy,
        initial_guess=jnp.asarray(x_exact, dtype=jnp.float64),
    )
    assert bool(exact_res.successful)
    assert int(exact_res.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(exact_res.value, dtype=np.float64),
        x_exact,
        rtol=1e-12,
        atol=1e-12,
    )


def test_nonfinite_initial_guess_not_masked_by_tier2_fallback() -> None:
    mat_np = _conditioned_dense_matrix(4, condition_number=2e1, seed=225)
    rhs_np = np.asarray([1.0, -2.0, 0.5, 3.0], dtype=np.float64)
    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            fallback=la.LinearSolvePolicy(la.DenseLU()),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
        failure=la.FailurePolicy("status"),
    )
    nan_guess = jnp.asarray([1.0, jnp.nan, 0.0, 2.0], dtype=jnp.float64)
    result = la.solve(
        system,
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=policy,
        initial_guess=nan_guess,
    )
    assert not bool(result.successful)
    assert int(result.status) == int(la.LinearSolveStatus.NONFINITE_OUTPUT)
    assert result.refinement is not None
    assert int(result.refinement.active_tier) == 0
    assert int(result.refinement.escalations) == 0


def test_iteration_plan_stop_rule_blocks_tier1_and_tier2_escalation_with_accurate_counts() -> (
    None
):
    mat_np = np.asarray(
        [
            [1.0, 1.0 - 1e-5, 0.0],
            [1.0 - 1e-5, 1.0, 0.0],
            [0.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    rhs_np = np.asarray([1.0, -1.0, 2.0], dtype=np.float64)
    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            gmres_fallback=la.GMRES(restart=3),
            fallback=la.LinearSolvePolicy(la.DenseLU()),
        ),
        tolerance=la.TolerancePolicy(relative=1e-14, absolute=0.0, max_steps=10),
        failure=la.FailurePolicy("status"),
    )
    stop_rule = phx.execution.CallableIterationStopRule(
        lambda initial: jnp.asarray(0, dtype=jnp.int32),
        lambda state, record: (
            state + jnp.asarray(1, dtype=jnp.int32),
            record.coordinates.ordinal >= 1,
        ),
        "stop-after-one-step",
    )
    result = la.solve(
        system,
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=policy,
        iteration=phx.execution.IterationPlan(
            granularity="inner-iteration",
            observers=(phx.execution.IterationTraceObserver(10),),
            stop_rule=stop_rule,
        ),
    )
    assert not bool(result.successful)
    assert int(result.status) == int(la.LinearSolveStatus.USER_STOPPED)
    assert result.refinement is not None
    assert int(result.refinement.active_tier) == 0
    assert int(result.refinement.escalations) == 0
    assert result.iteration_evidence is not None
    trace = result.iteration_evidence.observer_outputs[0]
    assert int(trace.stored_count) == 1
    assert int(trace.records.coordinates.accepted[0]) == int(
        result.refinement.accepted_steps
    )
    assert int(trace.records.coordinates.rejected[0]) == int(
        result.refinement.rejected_steps
    )
    assert (
        int(trace.records.coordinates.accepted[0])
        + int(trace.records.coordinates.rejected[0])
        == 1
    )


def test_tier2_fallback_rescues_fatal_tier0_and_preserves_finite_accurate_gradients() -> (
    None
):
    # Matrix 1e-45 * [[2, 1], [1, 3]] underflows to exact 0.0 in float32, causing a
    # fatal zero-pivot Tier-0 child solve that Tier-2 float64 DenseLU rescues cleanly,
    # while implicit differentiation stays finite and accurate (no NaN preconditioner).
    mat_np = 1e-45 * np.asarray([[2.0, 1.0], [1.0, 3.0]], dtype=np.float64)
    rhs_np = 1e-45 * np.asarray([3.0, 4.0], dtype=np.float64)
    weights_np = np.asarray([1e-45, -2e-45], dtype=np.float64)
    x_ref = np.linalg.solve(mat_np, rhs_np)
    lam_ref = np.linalg.solve(mat_np.T, weights_np)
    grad_a_ref = -np.outer(lam_ref, x_ref)

    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            fallback=la.LinearSolvePolicy(la.DenseLU()),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=4),
        differentiation=la.DifferentiationPolicy("mathematical"),
        derivative_solve=la.LinearDerivativeSolvePolicy(
            route="krylov",
            relative_tolerance=1e-12,
            absolute_tolerance=0.0,
            maximum_steps=32,
        ),
    )

    primal_res = la.solve(
        la.LinearSystem(la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))),
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=policy,
    )
    assert bool(primal_res.successful)
    assert primal_res.refinement is not None
    assert int(primal_res.refinement.active_tier) == 2
    assert int(primal_res.refinement.escalations) == 1
    assert (
        _scaled_relative_error(np.asarray(primal_res.value, dtype=np.float64), x_ref)
        < 1e-12
    )

    def loss_fn(mat: Array, vec: Array) -> Array:
        solved = la.solve(
            la.LinearSystem(la.DenseLinearOperator(mat)),
            vec,
            policy=policy,
        )
        return jnp.vdot(jnp.asarray(weights_np, dtype=jnp.float64), solved.value)

    grad_a, grad_b = jax.grad(loss_fn, argnums=(0, 1))(
        jnp.asarray(mat_np, dtype=jnp.float64),
        jnp.asarray(rhs_np, dtype=jnp.float64),
    )
    assert bool(jnp.all(jnp.isfinite(grad_a)))
    assert bool(jnp.all(jnp.isfinite(grad_b)))
    assert (
        _scaled_relative_error(np.asarray(grad_a, dtype=np.float64), grad_a_ref) < 1e-12
    )
    assert _scaled_relative_error(np.asarray(grad_b, dtype=np.float64), lam_ref) < 1e-12


def test_terminal_status_honesty_for_tier2_failure_and_unbacked_violation_fallback() -> (
    None
):
    # Tier-2 failure on a truly singular matrix propagates Tier-2's SINGULAR status.
    singular_np = np.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    t2_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            fallback=la.LinearSolvePolicy(la.DenseLU()),
        ),
        failure=la.FailurePolicy("status"),
    )
    t2_res = la.solve(
        la.LinearSystem(
            la.DenseLinearOperator(jnp.asarray(singular_np, dtype=jnp.float64))
        ),
        jnp.asarray([1.0, 2.0], dtype=jnp.float64),
        policy=t2_policy,
    )
    assert not bool(t2_res.successful)
    assert int(t2_res.status) == int(la.LinearSolveStatus.SINGULAR)
    assert t2_res.refinement is not None
    assert int(t2_res.refinement.active_tier) == 2

    # on_violation="fallback" with no configured fallback reports STAGNATION
    # rather than misleadingly reporting MAXIMUM_STEPS_REACHED.
    unbacked_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            acceptance=la.RefinementAcceptancePolicy(
                residual_scaling="none",
                zero_guard="fail",
                on_violation="fallback",
                stagnation_steps=5,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=10),
        failure=la.FailurePolicy("status"),
    )
    unbacked_res = la.solve(
        la.LinearSystem(
            la.DenseLinearOperator(jnp.diag(jnp.asarray([1.0, 2.0], dtype=jnp.float64)))
        ),
        jnp.asarray([1e-50, -2e-50], dtype=jnp.float64),
        policy=unbacked_policy,
    )
    assert not bool(unbacked_res.successful)
    assert int(unbacked_res.status) == int(la.LinearSolveStatus.STAGNATION)
    assert int(unbacked_res.diagnostics.iterations) == 1


def test_fatal_fallback_with_exact_candidate_is_not_a_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from phydrax.linalg.backends import _native_refinement as native

    solve_columns = native._solve_child_columns

    def failing_fallback(
        prepared: la.PreparedLinearSolve,
        rhs: Array,
        /,
        *,
        transpose: bool,
        adjoint: bool,
        control: la.LinearSolveControl | None,
        apply_metric: bool = True,
    ) -> native._ChildSolveOutput:
        result = solve_columns(
            prepared,
            rhs,
            transpose=transpose,
            adjoint=adjoint,
            control=control,
            apply_metric=apply_metric,
        )
        if rhs.dtype == jnp.float64:
            return result._replace(
                status=jnp.full_like(result.status, int(la.LinearSolveStatus.BREAKDOWN))
            )
        return result

    monkeypatch.setattr(native, "_solve_child_columns", failing_fallback)
    system = la.LinearSystem(la.DenseLinearOperator(jnp.eye(2, dtype=jnp.float64)))
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            fallback=la.LinearSolvePolicy(la.DenseLU()),
            acceptance=la.RefinementAcceptancePolicy(
                residual_scaling="none", zero_guard="fail", on_violation="fallback"
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=4),
    )
    rhs = jnp.asarray([1e-50, -2e-50], dtype=jnp.float64)
    result = la.solve(system, rhs, policy=policy)
    assert result.refinement is not None
    assert int(result.refinement.active_tier) == 2
    assert (
        int(result.refinement.child_status)
        == int(result.status)
        == int(la.LinearSolveStatus.BREAKDOWN)
    )
    assert not bool(result.successful)
    assert bool(jnp.array_equal(result.value, jnp.zeros_like(rhs)))


def test_plan_id_distinguishes_child_and_fallback_subpolicies() -> None:
    full_rank_props = la.OperatorProperties(rank=4, evidence={"rank": "construction"})
    system = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.eye(4, dtype=jnp.float64),
            properties=full_rank_props,
        )
    )
    direct_variants: dict[str, la.LinearSolvePolicy] = {
        "baseline": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.DenseLU()),
                child_dtype="float32",
                fallback=la.LinearSolvePolicy(la.DenseLU()),
            )
        ),
        "child_resources": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(
                    la.DenseLU(),
                    resources=la.SolveResourcePolicy(workspace_bytes=10**6),
                ),
                child_dtype="float32",
                fallback=la.LinearSolvePolicy(la.DenseLU()),
            )
        ),
        "child_materialization": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(
                    la.DenseLU(),
                    materialization=la.MaterializationPolicy(max_bytes=10**6),
                ),
                child_dtype="float32",
                fallback=la.LinearSolvePolicy(la.DenseLU()),
            )
        ),
        "child_rank": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(
                    la.DenseLU(),
                    rank=la.RankPolicy(require_full_rank=True),
                ),
                child_dtype="float32",
                fallback=la.LinearSolvePolicy(la.DenseLU()),
            )
        ),
        "fallback_resources": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.DenseLU()),
                child_dtype="float32",
                fallback=la.LinearSolvePolicy(
                    la.DenseLU(),
                    resources=la.SolveResourcePolicy(workspace_bytes=10**6),
                ),
            )
        ),
        "fallback_materialization": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.DenseLU()),
                child_dtype="float32",
                fallback=la.LinearSolvePolicy(
                    la.DenseLU(),
                    materialization=la.MaterializationPolicy(max_bytes=10**6),
                ),
            )
        ),
        "fallback_rank": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.DenseLU()),
                child_dtype="float32",
                fallback=la.LinearSolvePolicy(
                    la.DenseLU(),
                    rank=la.RankPolicy(require_full_rank=True),
                ),
            )
        ),
    }
    direct_ids = {
        name: la.plan(system, pol).plan_id for name, pol in direct_variants.items()
    }
    assert len(set(direct_ids.values())) == len(direct_variants)

    recycling_variants: dict[str, la.LinearSolvePolicy] = {
        "baseline": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.GMRES(restart=4)),
                fallback=la.LinearSolvePolicy(la.GMRES(restart=4)),
            )
        ),
        "child_recycling": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(
                    la.GMRES(restart=4),
                    recycling=la.RecyclingPolicy(capacity=2),
                ),
                fallback=la.LinearSolvePolicy(la.GMRES(restart=4)),
            )
        ),
        "fallback_recycling": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.GMRES(restart=4)),
                fallback=la.LinearSolvePolicy(
                    la.GMRES(restart=4),
                    recycling=la.RecyclingPolicy(capacity=2),
                ),
            )
        ),
    }
    recycling_ids = {
        name: la.plan(system, pol).plan_id for name, pol in recycling_variants.items()
    }
    assert len(set(recycling_ids.values())) == len(recycling_variants)


def test_nested_refinement_with_host_sparse_grandchild_rejected_at_plan_time() -> None:
    indices = jnp.asarray([0, 1, 2, 3], dtype=jnp.int32)
    relation = EdgeRelation(indices, indices, source_size=4, target_size=4)
    space = la.ArraySpace((4,), dtype=jnp.float64)
    sparse_system = la.LinearSystem(
        SparseCoordinateOperator(
            relation,
            jnp.asarray([2.0, 3.0, 4.0, 5.0], dtype=jnp.float64),
            source=space,
            target=space,
            operator_id="test:nested-host-sparse-grandchild",
        )
    )
    inner_ir = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(
                la.SparseLU(provider="scipy-superlu"),
                differentiation=la.DifferentiationPolicy("none"),
            )
        ),
        differentiation=la.DifferentiationPolicy("none"),
    )

    with pytest.raises(ValueError, match="host-sparse"):
        la.plan(
            sparse_system,
            la.LinearSolvePolicy(
                la.IterativeRefinement(inner_ir),
                differentiation=la.DifferentiationPolicy("mathematical"),
            ),
        )

    with pytest.raises(ValueError, match="JAX-traceable"):
        la.plan(
            sparse_system,
            la.LinearSolvePolicy(
                la.IterativeRefinement(
                    inner_ir,
                    gmres_fallback=la.FGMRES(restart=4),
                ),
                differentiation=la.DifferentiationPolicy("none"),
            ),
        )


def test_multi_rhs_primal_direct_refinement_not_rejected_by_tight_krylov_budget() -> None:
    mat_np = _conditioned_dense_matrix(4, condition_number=2e1, seed=226)
    rhs_np = np.eye(4, dtype=np.float64)
    ref_solution = np.linalg.solve(mat_np, rhs_np)
    system = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))
    )
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    # With gmres_fallback=None and direct child, primal_krylov_basis_bytes_per_rhs is 0,
    # so 4 RHS columns must NOT multiply the 1-RHS implicit derivative Krylov estimate.
    tight_math_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
        resources=la.SolveResourcePolicy(krylov_basis_bytes=512),
        differentiation=la.DifferentiationPolicy("mathematical"),
        derivative_solve=la.LinearDerivativeSolvePolicy(route="krylov"),
    )
    res_math = la.solve(
        system,
        rhs,
        policy=tight_math_policy,
        rhs_layout=la.RHSLayout((4,)),
    )
    assert bool(jnp.all(res_math.successful))
    np.testing.assert_allclose(
        np.asarray(res_math.value, dtype=np.float64),
        ref_solution,
        rtol=1e-11,
        atol=1e-12,
    )

    # Without Krylov differentiation, even a 1-byte Krylov basis cap must admit multi-RHS.
    tight_none_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
        ),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
        resources=la.SolveResourcePolicy(krylov_basis_bytes=1),
        differentiation=la.DifferentiationPolicy("none"),
    )
    res_none = la.solve(
        system,
        rhs,
        policy=tight_none_policy,
        rhs_layout=la.RHSLayout((4,)),
    )
    assert bool(jnp.all(res_none.successful))
    np.testing.assert_allclose(
        np.asarray(res_none.value, dtype=np.float64),
        ref_solution,
        rtol=1e-11,
        atol=1e-12,
    )


def test_refinement_acceptance_policy_validation_and_closed_selector_exports() -> None:
    with pytest.raises(ValueError, match="stagnation_threshold"):
        la.RefinementAcceptancePolicy(stagnation_threshold=1.0)
    with pytest.raises(ValueError, match="stagnation_threshold"):
        la.RefinementAcceptancePolicy(stagnation_threshold=0.0)

    with pytest.raises(TypeError, match="ulp_slack"):
        la.RefinementAcceptancePolicy(ulp_slack=True)
    with pytest.raises(TypeError, match="max_damping"):
        la.RefinementAcceptancePolicy(max_damping=False)
    with pytest.raises(TypeError, match="stagnation_threshold"):
        la.RefinementAcceptancePolicy(stagnation_threshold=True)
    with pytest.raises(TypeError, match="progress_threshold"):
        la.RefinementAcceptancePolicy(progress_threshold=True)

    for selector in (
        la.RefinementCriterion,
        la.RefinementViolationAction,
        la.ResidualScalingMode,
        la.ResidualAccumulationMode,
        la.ZeroResidualGuard,
    ):
        members = get_args(selector)
        assert isinstance(members, tuple) and len(members) >= 2


def test_prepared_factorization_rank_on_factor_only_dense_lu() -> None:
    full_rank_op = la.DenseLinearOperator(
        jnp.diag(jnp.asarray([2.0, 3.0, 4.0, 5.0], dtype=jnp.float64))
    )
    singular_op = la.DenseLinearOperator(
        jnp.asarray(
            [
                [1.0, 1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 3.0],
            ],
            dtype=jnp.float64,
        )
    )
    lu_policy = la.FactorizationPolicy("lu")
    base_full = la.factorize(full_rank_op, lu_policy)
    base_sing = la.factorize(singular_op, lu_policy)
    assert int(base_full.rank()) == 4
    assert int(base_sing.rank()) == -1

    ir_factor_only = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU()),
            child_dtype="float32",
            reuse_direct_factors_only=True,
        )
    )
    prepared_full = la.prepare(la.LinearSystem(full_rank_op), ir_factor_only)
    prepared_sing = la.prepare(la.LinearSystem(singular_op), ir_factor_only)
    factor_only_full = la.PreparedFactorization(
        full_rank_op,
        prepared_full.state.child_prepared,
        lu_policy,
        base_full.capabilities,
    )
    factor_only_sing = la.PreparedFactorization(
        singular_op,
        prepared_sing.state.child_prepared,
        lu_policy,
        base_sing.capabilities,
    )
    assert int(factor_only_full.rank()) == 4
    assert int(factor_only_sing.rank()) == -1


def test_linear_refresh_state_with_iterative_refinement_increments_version_and_preserves_frozen_child_preconditioner() -> (
    None
):
    child_policy = la.LinearSolvePolicy(
        la.GMRES(restart=4),
        preconditioning=la.PreconditioningPolicy(
            la.JacobiPreconditionerBuilder(),
            refresh="frozen",
        ),
        tolerance=la.TolerancePolicy(relative=1e-3, absolute=0.0, max_steps=4),
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(child_policy, child_dtype="float32"),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0),
    )

    mat_a = np.diag(np.asarray([2.0, 4.0, 6.0, 8.0], dtype=np.float64))
    mat_b = np.diag(np.asarray([3.0, 5.0, 7.0, 9.0], dtype=np.float64))
    rhs_np = np.asarray([1.0, -2.0, 3.0, -4.0], dtype=np.float64)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    sys_a = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(mat_a, dtype=jnp.float64),
            operator_id="test:refresh-state-ir",
        )
    )
    sys_b = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(mat_b, dtype=jnp.float64),
            operator_id="test:refresh-state-ir",
        )
    )

    prepared_0, refresh_state_0 = prepare_refresh_state(sys_a, policy)
    assert isinstance(refresh_state_0, LinearRefreshState)
    assert int(prepared_0.numeric_version) == 0
    assert refresh_state_0.child_refresh_state is not None
    assert (
        int(refresh_state_0.child_refresh_state.preconditioner_built_numeric_version) == 0
    )

    prepared_1, refresh_state_1 = refresh_state_0.refresh(sys_b)
    assert int(prepared_1.numeric_version) == 1
    assert int(refresh_state_1.numeric_version) == 1
    assert refresh_state_1.child_refresh_state is not None
    assert (
        int(refresh_state_1.child_refresh_state.preconditioner_built_numeric_version) == 0
    )

    res_0 = la.solve(prepared_0, rhs)
    res_1 = la.solve(prepared_1, rhs)
    assert bool(res_0.successful) and bool(res_1.successful)
    assert int(res_0.provenance.operator_numeric_version) == 0
    assert int(res_1.provenance.operator_numeric_version) == 1
    np.testing.assert_allclose(
        np.asarray(res_0.value, dtype=np.float64),
        np.linalg.solve(mat_a, rhs_np),
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(res_1.value, dtype=np.float64),
        np.linalg.solve(mat_b, rhs_np),
        rtol=1e-11,
        atol=1e-12,
    )
