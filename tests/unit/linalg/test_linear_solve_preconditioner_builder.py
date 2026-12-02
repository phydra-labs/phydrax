#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX unit tests for LinearSolvePreconditionerBuilder and PrecisionCastPreconditioner."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import ArrayLike

import phydrax as phx
from phydrax.linalg._preconditioners import PrecisionCastPreconditioner
from phydrax.typing import PyTree


pytestmark = pytest.mark.strict_jax

la = phx.linalg

_SPD_PROPERTIES = la.OperatorProperties(
    self_adjoint=True,
    positive_definite=True,
    evidence={
        "self_adjoint": "construction",
        "positive_definite": "construction",
    },
)


def _conditioned_dense_matrix(
    n: int,
    *,
    condition_number: float,
    spd: bool,
    seed: int,
) -> np.ndarray:
    """Build an explicit float64 matrix with exact singular-value spread ``condition_number``."""
    rng = np.random.default_rng(seed)
    q_left, _ = np.linalg.qr(rng.normal(size=(n, n)))
    sigma = np.geomspace(1.0, 1.0 / condition_number, n, dtype=np.float64)
    if spd:
        mat = q_left @ np.diag(sigma) @ q_left.T
        return 0.5 * (mat + mat.T)
    q_right, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q_left @ np.diag(sigma) @ q_right.T


def _banded_matrix_and_operator(
    n: int,
    *,
    diag_shift: float = 0.0,
) -> tuple[la.BandedLinearOperator, np.ndarray]:
    """Build a diagonally dominant tridiagonal BandedLinearOperator and dense NumPy array."""
    upper = np.full((n,), -0.6, dtype=np.float64)
    upper[0] = 0.0
    diag = np.linspace(3.5, 5.5, n, dtype=np.float64) + diag_shift
    lower = np.full((n,), -0.9, dtype=np.float64)
    lower[-1] = 0.0
    bands = np.stack((upper, diag, lower), axis=0)
    dense = np.diag(diag) + np.diag(upper[1:], k=1) + np.diag(lower[:-1], k=-1)
    operator = la.BandedLinearOperator(
        jnp.asarray(bands, dtype=jnp.float64),
        lower_bandwidth=1,
        upper_bandwidth=1,
    )
    return operator, dense


@final
class _NonlinearBiasedPreconditioner(la.AbstractPreconditioner):
    """Inhomogeneous nonlinear stationary preconditioner for scaling-neutrality tests."""

    bias: float = eqx.field(static=True)

    def __init__(
        self,
        space: la.AbstractVectorSpace,
        *,
        bias: float = 0.5,
    ) -> None:
        self.space = space
        self.bias = bias
        self.properties = la.PreconditionerProperties(linear=False, stationary=True)
        self.preconditioner_id = f"test-nonlinear-biased:{space.space_id}:{bias}"

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[jax.Array]:
        del iteration
        validated = self.space.validate(residual)
        return jax.tree.map(
            lambda leaf: jnp.tanh(leaf) + jnp.asarray(self.bias, dtype=leaf.dtype),
            validated,
        )


# ---------------------------------------------------------------------------
# 1. LinearSolvePreconditionerBuilder: direct & iterative inner policies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("inner_kind", "outer_kind"),
    [
        ("dense-lu", "gmres"),
        ("dense-lu", "fgmres"),
        ("dense-cholesky", "pcg"),
        ("dense-cholesky", "gmres"),
        ("structured-direct", "gmres"),
        ("structured-direct", "fgmres"),
    ],
    ids=[
        "lu-in-gmres",
        "lu-in-fgmres",
        "cholesky-in-pcg",
        "cholesky-in-gmres",
        "structured-in-gmres",
        "structured-in-fgmres",
    ],
)
def test_linear_solve_preconditioner_builder_direct_inner_policies_and_refresh_reuse(
    inner_kind: str,
    outer_kind: str,
) -> None:
    n = 12
    rng = np.random.default_rng(11)
    rhs_np = rng.normal(size=(n,)).astype(np.float64)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    if inner_kind == "dense-lu":
        mat_1 = _conditioned_dense_matrix(n, condition_number=50.0, spd=False, seed=12)
        mat_2 = mat_1 + 0.75 * np.eye(n, dtype=np.float64)
        op_1: la.AbstractLinearOperator = la.DenseLinearOperator(
            jnp.asarray(mat_1, dtype=jnp.float64)
        )
        op_2: la.AbstractLinearOperator = la.DenseLinearOperator(
            jnp.asarray(mat_2, dtype=jnp.float64)
        )
        inner_policy = la.LinearSolvePolicy(la.DenseLU())
    elif inner_kind == "dense-cholesky":
        mat_1 = _conditioned_dense_matrix(n, condition_number=50.0, spd=True, seed=13)
        mat_2 = mat_1 + 0.5 * np.eye(n, dtype=np.float64)
        op_1 = la.DenseLinearOperator(
            jnp.asarray(mat_1, dtype=jnp.float64),
            properties=_SPD_PROPERTIES,
        )
        op_2 = la.DenseLinearOperator(
            jnp.asarray(mat_2, dtype=jnp.float64),
            properties=_SPD_PROPERTIES,
        )
        inner_policy = la.LinearSolvePolicy(la.DenseCholesky())
    else:
        op_1, mat_1 = _banded_matrix_and_operator(n, diag_shift=0.0)
        op_2, mat_2 = _banded_matrix_and_operator(n, diag_shift=1.25)
        inner_policy = la.LinearSolvePolicy(la.StructuredDirect())

    builder = la.LinearSolvePreconditionerBuilder(inner_policy)
    outer_method: la.AbstractLinearMethod = (
        la.PCG()
        if outer_kind == "pcg"
        else (la.GMRES(restart=12) if outer_kind == "gmres" else la.FGMRES(restart=12))
    )
    outer_policy = la.LinearSolvePolicy(
        outer_method,
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=40),
        preconditioning=la.PreconditioningPolicy(builder),
    )

    prepared = la.prepare(la.LinearSystem(op_1), outer_policy)
    assert prepared.preconditioning_state is not None
    assert isinstance(prepared.preconditioning_state.action, la.LinearSolvePreconditioner)
    inner_plan_id = prepared.preconditioning_state.action.prepared.plan.plan_id

    result_1 = la.solve(prepared, rhs)
    assert int(result_1.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(result_1.diagnostics.iterations) <= 2
    np.testing.assert_allclose(
        np.asarray(result_1.value),
        np.linalg.solve(mat_1, rhs_np),
        rtol=1e-10,
        atol=1e-11,
    )

    # Refresh reuses both outer and inner symbolic plans cleanly under JIT.
    trace_count = 0

    @eqx.filter_jit
    def refresh_and_solve(
        state: la.PreparedLinearSolve,
        operator: la.AbstractLinearOperator,
        load: jax.Array,
    ) -> tuple[la.PreparedLinearSolve, la.LinearSolveResult]:
        nonlocal trace_count
        trace_count += 1
        refreshed = la.refresh(state, la.LinearSystem(operator))
        return refreshed, la.solve(refreshed, load)

    # Refreshing from prepared twice compiles once.
    refreshed_2, result_2 = refresh_and_solve(prepared, op_2, rhs)
    _, result_1_again = refresh_and_solve(prepared, op_1, rhs)
    assert trace_count == 1

    # Chained steady-state refreshes (refresh_kind="refreshed") also compile once
    # and reuse the compiled program on subsequent refreshes.
    chained_1, chained_res_1 = refresh_and_solve(refreshed_2, op_1, rhs)
    steady_state_traces = trace_count
    chained_2, chained_res_2 = refresh_and_solve(chained_1, op_2, rhs)
    assert trace_count == steady_state_traces

    assert refreshed_2.plan.plan_id == prepared.plan.plan_id
    assert chained_2.plan.plan_id == prepared.plan.plan_id
    assert refreshed_2.preconditioning_state is not None
    assert chained_2.preconditioning_state is not None
    assert refreshed_2.preconditioning_state.refresh_kind == "refreshed"
    assert chained_2.preconditioning_state.refresh_kind == "refreshed"
    assert isinstance(
        chained_2.preconditioning_state.action, la.LinearSolvePreconditioner
    )
    assert chained_2.preconditioning_state.action.prepared.plan.plan_id == inner_plan_id
    assert int(result_2.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(chained_res_2.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(result_2.value),
        np.linalg.solve(mat_2, rhs_np),
        rtol=1e-10,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        np.asarray(result_1_again.value),
        np.linalg.solve(mat_1, rhs_np),
        rtol=1e-10,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        np.asarray(chained_res_1.value),
        np.linalg.solve(mat_1, rhs_np),
        rtol=1e-10,
        atol=1e-11,
    )
    np.testing.assert_allclose(
        np.asarray(chained_res_2.value),
        np.linalg.solve(mat_2, rhs_np),
        rtol=1e-10,
        atol=1e-11,
    )


@pytest.mark.parametrize("outer_kind", ("gmres", "fgmres"))
def test_lowered_float32_linear_solve_preconditioner_converges_fast_on_kappa_1e4(
    outer_kind: str,
) -> None:
    n = 20
    mat_np = _conditioned_dense_matrix(n, condition_number=1e4, spd=False, seed=21)
    rhs_np = np.random.default_rng(22).normal(size=(n,)).astype(np.float64)
    expected = np.linalg.solve(mat_np, rhs_np)

    operator = la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))
    builder = la.LinearSolvePreconditionerBuilder(la.LinearSolvePolicy(la.DenseLU()))
    method: la.AbstractLinearMethod = (
        la.GMRES(restart=16) if outer_kind == "gmres" else la.FGMRES(restart=16)
    )
    policy = la.LinearSolvePolicy(
        method,
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=30),
        preconditioning=la.PreconditioningPolicy(builder),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
    )

    result = la.solve(
        la.LinearSystem(operator),
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=policy,
    )
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(result.diagnostics.converged)
    assert int(result.diagnostics.iterations) <= 4
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=1e-9, atol=1e-10)
    assert result.provenance.effective_precision is not None
    assert result.provenance.effective_precision.preconditioner_dtype == "float32"


def test_lowered_linear_solve_preconditioner_builder_refresh_updates_matrix_values() -> (
    None
):
    n = 16
    mat_1 = _conditioned_dense_matrix(n, condition_number=1e4, spd=False, seed=201)
    mat_2 = _conditioned_dense_matrix(n, condition_number=1e4, spd=False, seed=202)
    rhs_np = np.random.default_rng(203).normal(size=(n,)).astype(np.float64)
    expected_1 = np.linalg.solve(mat_1, rhs_np)
    expected_2 = np.linalg.solve(mat_2, rhs_np)

    op_1 = la.DenseLinearOperator(
        jnp.asarray(mat_1, dtype=jnp.float64),
        operator_id="lowered-refresh-op",
    )
    op_2 = la.DenseLinearOperator(
        jnp.asarray(mat_2, dtype=jnp.float64),
        operator_id="lowered-refresh-op",
    )
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    builder = la.LinearSolvePreconditionerBuilder(la.LinearSolvePolicy(la.DenseLU()))
    numeric_policy = la.LinearSolvePolicy(
        la.GMRES(restart=6),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=6),
        preconditioning=la.PreconditioningPolicy(builder, refresh="numeric"),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
        failure=la.FailurePolicy("status"),
    )
    prepared = la.prepare(la.LinearSystem(op_1), numeric_policy)
    result_1 = la.solve(prepared, rhs)
    assert int(result_1.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(result_1.diagnostics.iterations) <= 4
    np.testing.assert_allclose(
        np.asarray(result_1.value), expected_1, rtol=1e-9, atol=1e-10
    )

    # Eager and JIT lowered refresh cleanly updates the float32 LU factors to mat_2.
    refreshed = la.refresh(prepared, la.LinearSystem(op_2))
    assert refreshed.plan.plan_id == prepared.plan.plan_id
    assert int(refreshed.numeric_version) == 1
    assert refreshed.preconditioning_state is not None
    assert refreshed.preconditioning_state.refresh_kind == "refreshed"

    result_2 = la.solve(refreshed, rhs)
    assert int(result_2.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(result_2.diagnostics.iterations) <= 4
    assert int(result_2.provenance.operator_numeric_version) == 1
    assert result_2.provenance.effective_precision is not None
    assert result_2.provenance.effective_precision.preconditioner_dtype == "float32"
    np.testing.assert_allclose(
        np.asarray(result_2.value), expected_2, rtol=1e-9, atol=1e-10
    )

    @eqx.filter_jit
    def jit_refresh_and_solve(
        state: la.PreparedLinearSolve,
        operator: la.AbstractLinearOperator,
        load: jax.Array,
    ) -> tuple[la.PreparedLinearSolve, la.LinearSolveResult]:
        updated = la.refresh(state, la.LinearSystem(operator))
        return updated, la.solve(updated, load)

    jit_refreshed, jit_result = jit_refresh_and_solve(refreshed, op_1, rhs)
    assert int(jit_refreshed.numeric_version) == 2
    assert int(jit_result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(jit_result.diagnostics.iterations) <= 4
    np.testing.assert_allclose(
        np.asarray(jit_result.value), expected_1, rtol=1e-9, atol=1e-10
    )

    # Fault adequacy: keeping the stale mat_1 float32 factor ("frozen") cannot converge
    # on unrelated mat_2 within the same 6-step budget.
    frozen_policy = la.LinearSolvePolicy(
        la.GMRES(restart=6),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=6),
        preconditioning=la.PreconditioningPolicy(builder, refresh="frozen"),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
        failure=la.FailurePolicy("status"),
    )
    frozen_prepared = la.prepare(la.LinearSystem(op_1), frozen_policy)
    frozen_refreshed = la.refresh(frozen_prepared, la.LinearSystem(op_2))
    frozen_result = la.solve(frozen_refreshed, rhs)
    assert int(frozen_result.status) == int(la.LinearSolveStatus.MAXIMUM_STEPS_REACHED)


def test_properties_for_lowered_drops_positive_definite_so_pcg_refuses_and_gmres_admits() -> (
    None
):
    n = 8
    spd_np = _conditioned_dense_matrix(n, condition_number=50.0, spd=True, seed=31)
    rhs_np = np.random.default_rng(32).normal(size=(n,)).astype(np.float64)
    expected = np.linalg.solve(spd_np, rhs_np)

    spd_op = la.DenseLinearOperator(
        jnp.asarray(spd_np, dtype=jnp.float64),
        properties=_SPD_PROPERTIES,
    )
    problem = la.LinearSystem(spd_op)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    # 1. Explicit DenseCholesky builder certifies positive_definite at full precision
    # and is admitted by PCG, while strictly lowering to float32 drops positive_definite
    # on the setup operator so DenseCholesky refuses lowering honestly.
    chol_builder = la.LinearSolvePreconditionerBuilder(
        la.LinearSolvePolicy(la.DenseCholesky())
    )
    assert chol_builder.properties_for(spd_op).certifies("positive_definite") is True
    full_pcg = la.solve(
        problem,
        rhs,
        policy=la.LinearSolvePolicy(
            la.PCG(),
            preconditioning=la.PreconditioningPolicy(chol_builder),
        ),
    )
    assert int(full_pcg.status) == int(la.LinearSolveStatus.SUCCESS)
    with pytest.raises(ValueError, match="positive definiteness"):
        chol_builder.properties_for_lowered(spd_op, compute_dtype="float32")
    with pytest.raises(ValueError, match="positive definiteness"):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.PCG(),
                preconditioning=la.PreconditioningPolicy(chol_builder),
                precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
            ),
        )

    # 2. Auto/DenseLU direct builder certifies positive_definite on the float64 SPD
    # operator, drops positive_definite under properties_for_lowered("float32") while
    # preserving self_adjoint/linear/stationary, so PCG refuses it while GMRES and
    # FGMRES admit it and converge.
    auto_builder = la.LinearSolvePreconditionerBuilder(
        la.LinearSolvePolicy(la.AutoLinearMethod())
    )
    full_props = auto_builder.properties_for(spd_op)
    assert full_props.certifies("positive_definite") is True

    lowered_props = auto_builder.properties_for_lowered(spd_op, compute_dtype="float32")
    assert lowered_props.certifies("linear") is True
    assert lowered_props.certifies("stationary") is True
    assert lowered_props.certifies("self_adjoint") is True
    assert lowered_props.certifies("positive_definite") is False

    with pytest.raises(
        ValueError, match="PCG requires.*positive-definite preconditioner"
    ):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.PCG(),
                preconditioning=la.PreconditioningPolicy(auto_builder),
                precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
            ),
        )

    for method in (la.GMRES(restart=10), la.FGMRES(restart=10)):
        res = la.solve(
            problem,
            rhs,
            policy=la.LinearSolvePolicy(
                method,
                tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=20),
                preconditioning=la.PreconditioningPolicy(auto_builder),
                precision=la.MixedPrecisionPolicy(preconditioner_dtype="float32"),
            ),
        )
        assert int(res.status) == int(la.LinearSolveStatus.SUCCESS)
        np.testing.assert_allclose(np.asarray(res.value), expected, rtol=1e-9, atol=1e-10)


def test_mixed_precision_dense_lu_inner_policy_drops_spd_and_self_adjoint_certification() -> (
    None
):
    n = 8
    spd_np = _conditioned_dense_matrix(n, condition_number=40.0, spd=True, seed=35)
    rhs_np = np.random.default_rng(36).normal(size=(n,)).astype(np.float64)
    expected = np.linalg.solve(spd_np, rhs_np)

    spd_op = la.DenseLinearOperator(
        jnp.asarray(spd_np, dtype=jnp.float64),
        properties=_SPD_PROPERTIES,
    )
    problem = la.LinearSystem(spd_op)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    # Non-refining mixed-precision DenseLU stays linear/stationary, but drops both
    # self_adjoint and positive_definite certification.
    direct_mp_policy = la.LinearSolvePolicy(
        la.DenseLU(),
        precision=la.MixedPrecisionPolicy(
            factorization_dtype="float32",
            maximum_refinement_steps=0,
        ),
    )
    direct_builder = la.LinearSolvePreconditionerBuilder(direct_mp_policy)
    builder_props = direct_builder.properties_for(spd_op)
    direct_prec = la.LinearSolvePreconditioner(spd_op, direct_mp_policy)

    for props in (builder_props, direct_prec.properties):
        assert props.certifies("linear") is True
        assert props.certifies("stationary") is True
        assert props.certifies("self_adjoint") is False
        assert props.certifies("positive_definite") is False

    with pytest.raises(
        ValueError, match="PCG requires.*positive-definite preconditioner"
    ):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.PCG(),
                preconditioning=la.PreconditioningPolicy(direct_builder),
            ),
        )

    gmres_res = la.solve(
        problem,
        rhs,
        policy=la.LinearSolvePolicy(
            la.GMRES(restart=8),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=20),
            preconditioning=la.PreconditioningPolicy(direct_builder),
        ),
    )
    assert int(gmres_res.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(gmres_res.value), expected, rtol=1e-9, atol=1e-10
    )

    # Refining mixed-precision DenseLU also drops linearity/stationarity so GMRES refuses
    # and FGMRES admits it.
    refining_mp_policy = la.LinearSolvePolicy(
        la.DenseLU(),
        precision=la.MixedPrecisionPolicy(
            factorization_dtype="float32",
            maximum_refinement_steps=2,
        ),
    )
    refining_builder = la.LinearSolvePreconditionerBuilder(refining_mp_policy)
    refining_prec = la.LinearSolvePreconditioner(spd_op, refining_mp_policy)
    for props in (refining_builder.properties_for(spd_op), refining_prec.properties):
        assert props.certifies("linear") is False
        assert props.certifies("stationary") is False
        assert props.certifies("self_adjoint") is False
        assert props.certifies("positive_definite") is False

    with pytest.raises(ValueError, match="GMRES requires fixed linear preconditioning"):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.GMRES(restart=8),
                preconditioning=la.PreconditioningPolicy(refining_builder),
            ),
        )

    fgmres_res = la.solve(
        problem,
        rhs,
        policy=la.LinearSolvePolicy(
            la.FGMRES(restart=8),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=20),
            preconditioning=la.PreconditioningPolicy(refining_builder),
        ),
    )
    assert int(fgmres_res.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(fgmres_res.value), expected, rtol=1e-9, atol=1e-10
    )


@pytest.mark.parametrize("inner_kind", ("gmres", "pcg"))
def test_nonstationary_iterative_inner_policy_is_refused_by_gmres_and_admitted_by_fgmres(
    inner_kind: str,
) -> None:
    n = 14
    spd = inner_kind == "pcg"
    mat_np = _conditioned_dense_matrix(n, condition_number=25.0, spd=spd, seed=41)
    rhs_np = np.random.default_rng(42).normal(size=(n,)).astype(np.float64)
    expected = np.linalg.solve(mat_np, rhs_np)

    operator = la.DenseLinearOperator(
        jnp.asarray(mat_np, dtype=jnp.float64),
        properties=_SPD_PROPERTIES if spd else la.OperatorProperties(),
    )
    problem = la.LinearSystem(operator)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)

    inner_method: la.AbstractLinearMethod = (
        la.PCG() if inner_kind == "pcg" else la.GMRES(restart=6)
    )
    builder = la.LinearSolvePreconditionerBuilder(
        la.LinearSolvePolicy(
            inner_method,
            tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=6),
        )
    )
    props = builder.properties_for(operator)
    assert props.stationary is False
    assert props.linear is False

    # Outer GMRES refuses non-stationary preconditioning.
    with pytest.raises(ValueError, match="GMRES requires fixed linear preconditioning"):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.GMRES(restart=14),
                preconditioning=la.PreconditioningPolicy(builder),
            ),
        )

    # Outer FGMRES admits non-stationary preconditioning and converges cleanly.
    result = la.solve(
        problem,
        rhs,
        policy=la.LinearSolvePolicy(
            la.FGMRES(restart=14),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=40),
            preconditioning=la.PreconditioningPolicy(builder),
        ),
    )
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(result.diagnostics.converged)
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=1e-9, atol=1e-10)


def test_iterative_refinement_with_fallback_inside_linear_solve_preconditioner_rescues_singular_child() -> (
    None
):
    # 5e-8 < 0.5 * 2^-23, so 1.0 + 5e-8 rounds to exact 1.0 in float32, making the
    # Tier-0 float32 LU child strictly singular while the float64 system is invertible.
    mat_np = np.asarray(
        [
            [1.0, 1.0, 0.0],
            [1.0, 1.0 + 5.0e-8, 0.0],
            [0.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    expected_np = np.asarray([1.0, -2.0, 0.5], dtype=np.float64)
    rhs_np = mat_np @ expected_np
    expected_solve = np.linalg.solve(mat_np, rhs_np)

    operator = la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    child_lu = la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status"))

    with_fallback_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            child_lu,
            child_dtype=jnp.float32,
            fallback=child_lu,
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=2),
        failure=la.FailurePolicy("status"),
    )
    without_fallback_policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            child_lu,
            child_dtype=jnp.float32,
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=2),
        failure=la.FailurePolicy("status"),
    )

    # Fault adequacy: without a Tier-2 fallback, preparation fails on the singular
    # float32 child and apply masks the output with NaN.
    no_fb_builder = la.LinearSolvePreconditionerBuilder(without_fallback_policy)
    no_fb_prec = no_fb_builder.prepare(
        operator, materialization=la.MaterializationPolicy()
    )
    assert bool(no_fb_prec.preparation_failed) is True
    assert bool(jnp.all(jnp.isnan(no_fb_prec.apply(rhs))))

    # With Tier-2 DenseLU fallback, preparation_failed stays False, apply does not
    # poison with NaN, and outer FGMRES converges cleanly.
    fb_builder = la.LinearSolvePreconditionerBuilder(with_fallback_policy)
    fb_prec = fb_builder.prepare(operator, materialization=la.MaterializationPolicy())
    assert bool(fb_prec.preparation_failed) is False
    rescued = fb_prec.apply(rhs)
    assert bool(jnp.all(jnp.isfinite(rescued)))
    np.testing.assert_allclose(np.asarray(rescued), expected_solve, rtol=1e-6, atol=1e-6)

    outer_res = la.solve(
        la.LinearSystem(operator),
        rhs,
        policy=la.LinearSolvePolicy(
            la.FGMRES(restart=4),
            tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=10),
            preconditioning=la.PreconditioningPolicy(fb_builder),
            failure=la.FailurePolicy("status"),
        ),
    )
    assert int(outer_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(jnp.all(jnp.isfinite(outer_res.value)))
    np.testing.assert_allclose(
        np.asarray(outer_res.value), expected_solve, rtol=1e-6, atol=1e-6
    )


# ---------------------------------------------------------------------------
# 2. Builder identity, materialization intersection, canonical IDs, validation
# ---------------------------------------------------------------------------


def test_linear_solve_preconditioner_builder_ids_and_plan_ids_distinguish_inner_policy_fields() -> (
    None
):
    n = 6
    mat_np = _conditioned_dense_matrix(n, condition_number=20.0, spd=False, seed=51)
    problem = la.LinearSystem(
        la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64)),
        problem_id="builder-id-distinctness",
    )

    variants: dict[str, la.LinearSolvePolicy] = {
        "gmres-cgs2-r4": la.LinearSolvePolicy(
            la.GMRES(restart=4, orthogonalization="cgs2"),
            tolerance=la.TolerancePolicy(relative=1e-2, max_steps=6),
        ),
        "gmres-mgs2-r4": la.LinearSolvePolicy(
            la.GMRES(restart=4, orthogonalization="mgs2"),
            tolerance=la.TolerancePolicy(relative=1e-2, max_steps=6),
        ),
        "gmres-cgs2-r32": la.LinearSolvePolicy(
            la.GMRES(restart=32, orthogonalization="cgs2"),
            tolerance=la.TolerancePolicy(relative=1e-2, max_steps=6),
        ),
        "gmres-tight-tol": la.LinearSolvePolicy(
            la.GMRES(restart=4, orthogonalization="cgs2"),
            tolerance=la.TolerancePolicy(relative=1e-4, max_steps=6),
        ),
        "gmres-resources": la.LinearSolvePolicy(
            la.GMRES(restart=4, orthogonalization="cgs2"),
            tolerance=la.TolerancePolicy(relative=1e-2, max_steps=6),
            resources=la.SolveResourcePolicy(workspace_bytes=10**6),
        ),
        "gmres-materialization": la.LinearSolvePolicy(
            la.GMRES(restart=4, orthogonalization="cgs2"),
            tolerance=la.TolerancePolicy(relative=1e-2, max_steps=6),
            materialization=la.MaterializationPolicy(max_entries=64),
        ),
        "ir-f32-strip-true": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status")),
                child_dtype=jnp.float32,
                reuse_direct_factors_only=True,
            ),
            failure=la.FailurePolicy("status"),
        ),
        "ir-f32-strip-false": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status")),
                child_dtype=jnp.float32,
                reuse_direct_factors_only=False,
            ),
            failure=la.FailurePolicy("status"),
        ),
        "ir-f32-ruiz": la.LinearSolvePolicy(
            la.IterativeRefinement(
                la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status")),
                child_dtype=jnp.float32,
                equilibration=la.EquilibrationPolicy("ruiz"),
            ),
            failure=la.FailurePolicy("status"),
        ),
    }

    builder_ids: dict[str, str] = {}
    plan_ids: dict[str, str] = {}
    for label, inner_policy in variants.items():
        builder = la.LinearSolvePreconditionerBuilder(inner_policy)
        outer_plan = la.plan(
            problem,
            la.LinearSolvePolicy(
                la.FGMRES(restart=6),
                preconditioning=la.PreconditioningPolicy(builder),
            ),
        )
        builder_ids[label] = builder.builder_id
        plan_ids[label] = outer_plan.plan_id

    assert len(set(builder_ids.values())) == len(variants)
    assert len(set(plan_ids.values())) == len(variants)

    # Identical policies produce deterministic identical IDs.
    duplicate_builder = la.LinearSolvePreconditionerBuilder(
        la.LinearSolvePolicy(
            la.GMRES(restart=4, orthogonalization="cgs2"),
            tolerance=la.TolerancePolicy(relative=1e-2, max_steps=6),
        )
    )
    duplicate_plan = la.plan(
        problem,
        la.LinearSolvePolicy(
            la.FGMRES(restart=6),
            preconditioning=la.PreconditioningPolicy(duplicate_builder),
        ),
    )
    assert duplicate_builder.builder_id == builder_ids["gmres-cgs2-r4"]
    assert duplicate_plan.plan_id == plan_ids["gmres-cgs2-r4"]


def test_linear_solve_preconditioner_builder_intersects_outer_materialization_policy() -> (
    None
):
    mat_np = np.asarray(
        [
            [4.0, 0.5, 0.0, 0.0],
            [0.25, 3.5, 0.4, 0.0],
            [0.0, -0.3, 5.0, 0.2],
            [0.0, 0.0, 0.1, 4.5],
        ],
        dtype=np.float64,
    )
    rhs_np = np.asarray([1.0, -2.0, 3.0, -4.0], dtype=np.float64)
    expected_np = np.linalg.solve(mat_np, rhs_np)

    mat_jax = jnp.asarray(mat_np, dtype=jnp.float64)
    space = la.ArraySpace((4,), dtype=jnp.float64)
    matrix_free = la.FunctionLinearOperator(
        lambda value: mat_jax @ value,
        source=space,
        target=space,
        transpose_action=lambda value: mat_jax.T @ value,
    )
    problem = la.LinearSystem(matrix_free)

    permissive_mat = la.MaterializationPolicy(max_entries=100, max_bytes=10_000)
    tight_mat = la.MaterializationPolicy(max_entries=1, max_bytes=8)

    permissive_inner_builder = la.LinearSolvePreconditionerBuilder(
        la.LinearSolvePolicy(la.DenseLU(), materialization=permissive_mat)
    )
    # Tight outer materialization overrides a permissive inner policy.
    with pytest.raises(ValueError, match="materialization requires 16 entries"):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.GMRES(restart=4),
                preconditioning=la.PreconditioningPolicy(permissive_inner_builder),
                materialization=tight_mat,
            ),
        )

    # Tight inner materialization still restricts a permissive outer policy.
    tight_inner_builder = la.LinearSolvePreconditionerBuilder(
        la.LinearSolvePolicy(la.DenseLU(), materialization=tight_mat)
    )
    with pytest.raises(ValueError, match="materialization requires 16 entries"):
        la.plan(
            problem,
            la.LinearSolvePolicy(
                la.GMRES(restart=4),
                preconditioning=la.PreconditioningPolicy(tight_inner_builder),
                materialization=permissive_mat,
            ),
        )

    # Control: permissive on both sides succeeds and matches independent NumPy solve.
    result = la.solve(
        problem,
        jnp.asarray(rhs_np, dtype=jnp.float64),
        policy=la.LinearSolvePolicy(
            la.GMRES(restart=4),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=10),
            preconditioning=la.PreconditioningPolicy(permissive_inner_builder),
            materialization=permissive_mat,
        ),
    )
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(result.value), expected_np, rtol=1e-10, atol=1e-11
    )


def test_linear_solve_preconditioner_builder_canonical_preconditioner_id_and_lowered_plan_dtype() -> (
    None
):
    mat_np = _conditioned_dense_matrix(6, condition_number=15.0, spd=False, seed=61)
    operator = la.DenseLinearOperator(
        jnp.asarray(mat_np, dtype=jnp.float64),
        operator_id="canonical-id-op",
    )
    builder = la.LinearSolvePreconditionerBuilder(la.LinearSolvePolicy(la.DenseLU()))
    mat_policy = la.MaterializationPolicy()

    # Full-precision prepare and prepare_planned produce identical preconditioner_id.
    planned = builder.plan_setup(operator, materialization=mat_policy)
    from_prepare = builder.prepare(operator, materialization=mat_policy)
    from_planned = builder.prepare_planned(planned, operator, materialization=mat_policy)
    assert from_prepare.preconditioner_id == from_planned.preconditioner_id

    # Lowered setup canonicalizes dtype aliases ("f4" -> "float32") consistently.
    planned_alias = builder.plan_lowered_setup(
        operator, compute_dtype="f4", materialization=mat_policy
    )
    planned_canonical = builder.plan_lowered_setup(
        operator, compute_dtype="float32", materialization=mat_policy
    )
    assert planned_alias.content_id == f"{operator.operator_id}:float32"
    assert planned_alias.content_id == planned_canonical.content_id
    assert planned_alias.cost == planned_canonical.cost

    lowered_prepare = builder.prepare_lowered(
        operator, compute_dtype="f4", materialization=mat_policy
    )
    lowered_planned = builder.prepare_lowered_planned(
        planned_alias,
        operator,
        compute_dtype="float32",
        materialization=mat_policy,
    )
    assert lowered_prepare.preconditioner_id == lowered_planned.preconditioner_id

    prec_plan_alias = la.PreconditionerPlan(
        la.PreconditioningPolicy(builder),
        operator,
        side="right",
        compute_dtype="f4",
    )
    prec_plan_canonical = la.PreconditionerPlan(
        la.PreconditioningPolicy(builder),
        operator,
        side="right",
        compute_dtype="float32",
    )
    assert prec_plan_alias.compute_dtype == "float32"
    assert prec_plan_alias.plan_id == prec_plan_canonical.plan_id


def test_linear_solve_preconditioner_rejects_invalid_or_mismatched_prepared() -> None:
    mat_a = _conditioned_dense_matrix(4, condition_number=10.0, spd=True, seed=71)
    mat_b = _conditioned_dense_matrix(3, condition_number=10.0, spd=True, seed=72)
    op_a = la.DenseLinearOperator(
        jnp.asarray(mat_a, dtype=jnp.float64),
        properties=_SPD_PROPERTIES,
        operator_id="op-a",
    )
    op_a_other_id = la.DenseLinearOperator(
        jnp.asarray(mat_a, dtype=jnp.float64),
        properties=_SPD_PROPERTIES,
        operator_id="op-a-different",
    )
    op_b = la.DenseLinearOperator(
        jnp.asarray(mat_b, dtype=jnp.float64),
        properties=_SPD_PROPERTIES,
        operator_id="op-b",
    )
    lu_policy = la.LinearSolvePolicy(la.DenseLU())
    chol_policy = la.LinearSolvePolicy(la.DenseCholesky())

    # Deliberate static type misuse: non-PreparedLinearSolve object.
    with pytest.raises(TypeError, match="PreparedLinearSolve"):
        la.LinearSolvePreconditioner(
            op_a,
            lu_policy,
            prepared="not-prepared",  # ty: ignore[invalid-argument-type]
        )

    # Prepared LeastSquaresProblem rather than LinearSystem.
    lsq_prepared = la.prepare(
        la.LeastSquaresProblem(op_a),
        la.LinearSolvePolicy(la.DenseQR()),
    )
    with pytest.raises(TypeError, match="LinearSystem"):
        la.LinearSolvePreconditioner(op_a, lu_policy, prepared=lsq_prepared)

    # Incompatible operator space dimensions.
    prepared_b = la.prepare(la.LinearSystem(op_b), lu_policy)
    with pytest.raises(ValueError, match="spaces must be compatible"):
        la.LinearSolvePreconditioner(op_a, lu_policy, prepared=prepared_b)

    # Compatible spaces but mismatched operator_id.
    prepared_other_id = la.prepare(la.LinearSystem(op_a_other_id), lu_policy)
    with pytest.raises(ValueError, match="operator_id"):
        la.LinearSolvePreconditioner(op_a, lu_policy, prepared=prepared_other_id)

    # Matching operator but mismatched LinearSolvePolicy.
    prepared_chol = la.prepare(la.LinearSystem(op_a), chol_policy)
    with pytest.raises(ValueError, match="policy must match"):
        la.LinearSolvePreconditioner(op_a, lu_policy, prepared=prepared_chol)


def test_stale_same_id_inverse_refuses_reuse_and_refreshes_qr() -> None:
    first = la.DenseLinearOperator(jnp.eye(2), operator_id="changing-coefficients")
    second = la.DenseLinearOperator(
        jnp.diag(jnp.asarray([2.0, 4.0])), operator_id=first.operator_id
    )
    policy = la.LinearSolvePolicy(
        la.DenseQR(), rank=la.RankPolicy(require_full_rank=True, relative_cutoff=1e-12)
    )
    builder = la.LinearSolvePreconditionerBuilder(policy)
    budget = la.MaterializationPolicy()
    inverse = builder.prepare_planned(
        builder.plan_setup(first, materialization=budget), first, materialization=budget
    )
    with pytest.raises(ValueError, match="bound to the supplied operator"):
        la.LinearSolvePreconditioner(second, policy, prepared=inverse.prepared)
    updated = builder.refresh(inverse, second, materialization=budget)
    np.testing.assert_allclose(updated.apply(jnp.ones(2)), [0.5, 0.25])
    altered = la.prepare(la.LeastSquaresProblem(first, regularizer=first), policy)
    with pytest.raises(ValueError, match="unmodified square problem"):
        la.LinearSolvePreconditioner(first, policy, prepared=altered)


def test_square_qr_inverse_dual_reuses_complex_factors_and_refuses_rank_loss() -> None:
    a = jnp.asarray([[2.0 + 1j, 0.5j], [1.0, 3.0 - 1j]], dtype=jnp.complex128)
    rhs = jnp.asarray([1.0 - 1j, 2.0 + 1j], dtype=jnp.complex128)
    policy = la.LinearSolvePolicy(
        la.DenseQR(), rank=la.RankPolicy(require_full_rank=True, relative_cutoff=1e-10)
    )
    action = la.LinearSolvePreconditioner(la.DenseLinearOperator(a), policy)
    np.testing.assert_allclose(
        action.apply_adjoint(rhs),
        np.linalg.solve(np.asarray(a).conj().T, np.asarray(rhs)),
        atol=1e-12,
    )
    singular = la.LinearSolvePreconditioner(
        la.DenseLinearOperator(jnp.diag(jnp.asarray([1.0, 1e-15]))), policy
    )
    assert bool(singular.preparation_failed)
    assert bool(jnp.all(jnp.isnan(singular.apply(jnp.ones(2)))))
    assert bool(jnp.all(jnp.isnan(singular.apply_adjoint(jnp.ones(2)))))


def test_refresh_rebuilds_for_changed_inner_policy_with_same_budget() -> None:
    op = la.DenseLinearOperator(jnp.eye(2), properties=_SPD_PROPERTIES)
    budget = la.MaterializationPolicy()
    lu = la.LinearSolvePreconditionerBuilder(la.LinearSolvePolicy(la.DenseLU())).prepare(
        op, materialization=budget
    )
    chol = la.LinearSolvePreconditionerBuilder(
        la.LinearSolvePolicy(la.DenseCholesky())
    ).refresh(lu, op, materialization=budget)
    assert chol.prepared.plan.method == la.DenseCholesky().name
    assert chol.prepared.plan.plan_id != lu.prepared.plan.plan_id
    np.testing.assert_allclose(chol.apply(jnp.asarray([2.0, 3.0])), [2.0, 3.0])


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        (
            lambda: PrecisionCastPreconditioner(
                la.DiagonalPreconditioner(
                    jnp.asarray([2.0, 3.0], dtype=jnp.float32),
                    space=la.ArraySpace((2,), dtype=jnp.float32),
                ),
                la.ArraySpace((2,), dtype=jnp.float64),
                "float8_e4m3fn",
            ),
            "float8",
        ),
        (
            lambda: PrecisionCastPreconditioner(
                la.DiagonalPreconditioner(
                    jnp.asarray([2.0, 3.0], dtype=jnp.float64),
                    space=la.ArraySpace((2,), dtype=jnp.float64),
                ),
                la.ArraySpace((2,), dtype=jnp.float32),
                jnp.float64,
            ),
            "does not embed",
        ),
        (
            lambda: PrecisionCastPreconditioner(
                la.DiagonalPreconditioner(
                    jnp.asarray([2.0, 3.0, 4.0], dtype=jnp.float32),
                    space=la.ArraySpace((3,), dtype=jnp.float32),
                ),
                la.ArraySpace((2,), dtype=jnp.float64),
                jnp.float32,
            ),
            "size",
        ),
        (
            lambda: PrecisionCastPreconditioner(
                la.DiagonalPreconditioner(
                    jnp.asarray([2.0, 3.0], dtype=jnp.float32),
                    space=la.ArraySpace((2,), dtype=jnp.float32),
                ),
                la.ArraySpace((2,), dtype=jnp.float64),
                jnp.float16,
            ),
            "coordinate dtype",
        ),
        (
            lambda: PrecisionCastPreconditioner(
                la.DiagonalPreconditioner(
                    jnp.asarray([2.0, 3.0], dtype=jnp.float32),
                    space=la.PyTreeSpace(
                        (
                            jnp.zeros((1,), dtype=jnp.float32),
                            jnp.zeros((1,), dtype=jnp.float32),
                        )
                    ),
                ),
                la.ArraySpace((2,), dtype=jnp.float64),
                jnp.float32,
            ),
            "PyTree structure",
        ),
    ],
    ids=[
        "unsupported-float8-dtype",
        "non-embedding-compute-dtype",
        "mismatched-inner-space-size",
        "mismatched-inner-space-dtype",
        "mismatched-inner-space-pytree",
    ],
)
def test_precision_cast_preconditioner_rejects_invalid_compute_dtype_or_mismatched_space(
    factory: Callable[[], PrecisionCastPreconditioner],
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        factory()


# ---------------------------------------------------------------------------
# 3. PrecisionCastPreconditioner: power-of-two scaling, fault adequacy,
#    nonlinear neutrality, and public adjoint/transpose contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", (1e200, 1e-200), ids=["overflow", "underflow"])
@pytest.mark.parametrize(
    ("builder_kind", "prec_dtype"),
    [
        ("jacobi", "float32"),
        ("jacobi", "float16"),
        ("linear-solve-lu", "float32"),
    ],
    ids=["jacobi-f32", "jacobi-f16", "lu-f32"],
)
def test_precision_cast_power_of_two_scaling_succeeds_at_extreme_rhs_magnitudes(
    scale: float,
    builder_kind: str,
    prec_dtype: la.PrecisionDType,
) -> None:
    n = 6
    mat_np = np.diag(np.linspace(2.0, 7.0, n, dtype=np.float64))
    mat_np += np.diag(np.full((n - 1,), 0.25, dtype=np.float64), k=1)
    mat_np += np.diag(np.full((n - 1,), -0.15, dtype=np.float64), k=-1)
    rhs_unit = np.linspace(0.5, 2.0, n, dtype=np.float64)
    rhs_scaled = rhs_unit * scale
    expected_scaled = np.linalg.solve(mat_np, rhs_unit) * scale

    operator = la.DenseLinearOperator(jnp.asarray(mat_np, dtype=jnp.float64))
    builder: la.AbstractPreconditionerBuilder = (
        la.JacobiPreconditionerBuilder()
        if builder_kind == "jacobi"
        else la.LinearSolvePreconditionerBuilder(la.LinearSolvePolicy(la.DenseLU()))
    )
    policy = la.LinearSolvePolicy(
        la.GMRES(restart=6),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=30),
        preconditioning=la.PreconditioningPolicy(builder),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype=prec_dtype),
    )

    result = la.solve(
        la.LinearSystem(operator),
        jnp.asarray(rhs_scaled, dtype=jnp.float64),
        policy=policy,
    )
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(result.diagnostics.converged)
    assert bool(jnp.all(jnp.isfinite(result.value)))
    np.testing.assert_allclose(
        np.asarray(result.value) / scale,
        expected_scaled / scale,
        rtol=1e-10,
        atol=1e-11,
    )


def test_precision_cast_scaling_none_overflows_and_underflows_as_fault_adequacy_control() -> (
    None
):
    n = 4
    high_space = la.ArraySpace((n,), dtype=jnp.float64)

    # 1. Direct apply in float32 at 1e200 / 1e-200: power-of-two succeeds while
    # scaling="none" overflows to inf / underflows to zero.
    low_space_f32 = la.ArraySpace((n,), dtype=jnp.float32)
    inner_f32 = la.DiagonalPreconditioner(
        jnp.asarray([2.0, 3.0, 4.0, 5.0], dtype=jnp.float32),
        space=low_space_f32,
    )
    scaled_f32 = PrecisionCastPreconditioner(
        inner_f32, high_space, jnp.float32, scaling="power-of-two"
    )
    unscaled_f32 = PrecisionCastPreconditioner(
        inner_f32, high_space, jnp.float32, scaling="none"
    )
    unit = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)
    large_rhs = unit * jnp.asarray(1e200, dtype=jnp.float64)
    small_rhs = unit * jnp.asarray(1e-200, dtype=jnp.float64)

    large_ok = scaled_f32.apply(large_rhs)
    small_ok = scaled_f32.apply(small_rhs)
    assert bool(jnp.all(jnp.isfinite(large_ok)))
    assert bool(jnp.all(jnp.isfinite(small_ok)))
    expected_unit = np.asarray([0.5, 2.0 / 3.0, 0.75, 0.8], dtype=np.float64)
    np.testing.assert_allclose(np.asarray(large_ok) / 1e200, expected_unit, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(small_ok) / 1e-200, expected_unit, rtol=1e-6)

    assert not bool(jnp.all(jnp.isfinite(unscaled_f32.apply(large_rhs))))
    np.testing.assert_array_equal(
        np.asarray(unscaled_f32.apply(small_rhs)),
        np.zeros((n,), dtype=np.float64),
    )

    # 2. End-to-end PCG solve in float16 at 1e20: power-of-two converges cleanly
    # while scaling="none" overflows float16 and reports NONFINITE_OUTPUT.
    mat_np = np.diag(np.asarray([2.0, 3.0, 4.0, 5.0], dtype=np.float64))
    mat_np += np.diag(np.asarray([0.2, 0.2, 0.2], dtype=np.float64), k=1)
    mat_np += np.diag(np.asarray([0.2, 0.2, 0.2], dtype=np.float64), k=-1)
    rhs_unit_np = np.asarray([1.0, -2.0, 3.0, -4.0], dtype=np.float64)
    expected_unit_solve = np.linalg.solve(mat_np, rhs_unit_np)
    rhs_1e20 = jnp.asarray(rhs_unit_np * 1e20, dtype=jnp.float64)

    low_space_f16 = la.ArraySpace((n,), dtype=jnp.float16)
    inner_f16 = la.DiagonalPreconditioner(
        jnp.asarray([2.0, 3.0, 4.0, 5.0], dtype=jnp.float16),
        space=low_space_f16,
        positive_definite=True,
    )
    scaled_f16 = PrecisionCastPreconditioner(
        inner_f16, high_space, jnp.float16, scaling="power-of-two"
    )
    unscaled_f16 = PrecisionCastPreconditioner(
        inner_f16, high_space, jnp.float16, scaling="none"
    )
    spd_problem = la.LinearSystem(
        la.DenseLinearOperator(
            jnp.asarray(mat_np, dtype=jnp.float64),
            properties=_SPD_PROPERTIES,
        )
    )

    scaled_res = la.solve(
        spd_problem,
        rhs_1e20,
        policy=la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=20),
            preconditioning=la.PreconditioningPolicy(scaled_f16),
            failure=la.FailurePolicy("status"),
        ),
    )
    unscaled_res = la.solve(
        spd_problem,
        rhs_1e20,
        policy=la.LinearSolvePolicy(
            la.PCG(),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=20),
            preconditioning=la.PreconditioningPolicy(unscaled_f16),
            failure=la.FailurePolicy("status"),
        ),
    )
    assert int(scaled_res.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(scaled_res.value) / 1e20,
        expected_unit_solve,
        rtol=1e-10,
        atol=1e-11,
    )
    assert int(unscaled_res.status) == int(la.LinearSolveStatus.NONFINITE_OUTPUT)


def test_precision_cast_does_not_scale_nonlinear_preconditioner() -> None:
    n = 5
    high_space = la.ArraySpace((n,), dtype=jnp.float64)
    low_space = la.ArraySpace((n,), dtype=jnp.float32)
    nonlinear_inner = _NonlinearBiasedPreconditioner(low_space, bias=0.5)

    cast_prec = PrecisionCastPreconditioner(
        nonlinear_inner,
        high_space,
        jnp.float32,
        scaling="power-of-two",
    )

    # Use an input whose magnitude (~16) would alter tanh(r) + 0.5 drastically if scaled.
    residual = jnp.asarray([-12.0, -3.5, 0.25, 4.5, 16.0], dtype=jnp.float64)
    observed = cast_prec.apply(residual)
    expected_unscaled = nonlinear_inner.apply(residual.astype(jnp.float32)).astype(
        jnp.float64
    )
    np.testing.assert_array_equal(np.asarray(observed), np.asarray(expected_unscaled))

    # Fault adequacy: verify a hypothetically rescaled nonlinear evaluation disagrees.
    hypothetically_scaled = nonlinear_inner.apply(
        (residual / jnp.asarray(16.0, dtype=jnp.float64)).astype(jnp.float32)
    ).astype(jnp.float64) * jnp.asarray(16.0, dtype=jnp.float64)
    assert float(jnp.max(jnp.abs(observed - hypothetically_scaled))) > 1.0


@pytest.mark.parametrize("complex_valued", (False, True), ids=["real", "complex"])
@pytest.mark.parametrize("weighted", (False, True), ids=["euclidean", "diagonal-pairing"])
def test_lowered_linear_solve_preconditioner_adjoint_and_transpose_solves_preserve_scaling(
    complex_valued: bool,
    weighted: bool,
) -> None:
    n = 8
    rng = np.random.default_rng(77 if not complex_valued else 78)
    high_dtype = jnp.complex128 if complex_valued else jnp.float64
    low_dtype: la.PrecisionDType = "complex64" if complex_valued else "float32"

    # Build a non-normal matrix with kappa = 1e3 so unpreconditioned GMRES cannot
    # finish in <= 4 iterations, ensuring the lowered adjoint/transpose LU preconditioner
    # is genuinely exercised.
    if complex_valued:
        q_l, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
        q_r, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
        sigma = np.geomspace(1.0, 1e-3, n, dtype=np.float64)
        mat_np = (q_l @ np.diag(sigma) @ q_r.conj().T).astype(np.complex128)
        y_np = (rng.normal(size=(n,)) + 1j * rng.normal(size=(n,))).astype(np.complex128)
    else:
        mat_np = _conditioned_dense_matrix(n, condition_number=1e3, spd=False, seed=79)
        y_np = rng.normal(size=(n,)).astype(np.float64)

    weights_np = np.asarray([1.0, 2.0, 0.5, 3.0, 1.5, 2.5, 0.75, 1.25], dtype=np.float64)
    pairing: la.AbstractPairing = (
        la.DiagonalPairing(jnp.asarray(weights_np, dtype=high_dtype))
        if weighted
        else la.EuclideanPairing()
    )
    high_space = la.ArraySpace((n,), dtype=high_dtype, pairing=pairing)
    operator = la.DenseLinearOperator(
        jnp.asarray(mat_np, dtype=high_dtype),
        source=high_space,
        target=high_space,
    )
    builder = la.LinearSolvePreconditionerBuilder(la.LinearSolvePolicy(la.DenseLU()))
    policy = la.LinearSolvePolicy(
        la.GMRES(restart=4),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=6),
        preconditioning=la.PreconditioningPolicy(builder),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype=low_dtype),
    )
    prepared = la.prepare(la.LinearSystem(operator), policy)
    y = jnp.asarray(y_np, dtype=high_dtype)

    # Independent NumPy solutions for weighted adjoint A* = G^{-1} A^H G and transpose A^T.
    adjoint_mat_np = (
        np.diag(1.0 / weights_np) @ mat_np.conj().T @ np.diag(weights_np)
        if weighted
        else mat_np.conj().T
    )
    expected_adjoint = np.linalg.solve(adjoint_mat_np, y_np)
    expected_transpose = np.linalg.solve(mat_np.T, y_np)

    adjoint_res = la.solve_adjoint(prepared, y)
    transpose_res = la.solve_transpose(prepared, y)
    assert int(adjoint_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(transpose_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(adjoint_res.diagnostics.iterations) <= 4
    assert int(transpose_res.diagnostics.iterations) <= 4
    np.testing.assert_allclose(
        np.asarray(adjoint_res.value), expected_adjoint, rtol=1e-8, atol=1e-9
    )
    np.testing.assert_allclose(
        np.asarray(transpose_res.value), expected_transpose, rtol=1e-8, atol=1e-9
    )

    # Adjoint and transpose solves preserve power-of-two scaling at 1e200 and 1e-200.
    for extreme in (1e200, 1e-200):
        scale = jnp.asarray(extreme, dtype=high_dtype)
        adj_extreme = la.solve_adjoint(prepared, y * scale)
        trans_extreme = la.solve_transpose(prepared, y * scale)
        assert int(adj_extreme.status) == int(la.LinearSolveStatus.SUCCESS)
        assert int(trans_extreme.status) == int(la.LinearSolveStatus.SUCCESS)
        assert int(adj_extreme.diagnostics.iterations) <= 4
        assert int(trans_extreme.diagnostics.iterations) <= 4
        assert bool(jnp.all(jnp.isfinite(adj_extreme.value)))
        assert bool(jnp.all(jnp.isfinite(trans_extreme.value)))
        np.testing.assert_allclose(
            np.asarray(adj_extreme.value) / extreme,
            expected_adjoint,
            rtol=1e-8,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            np.asarray(trans_extreme.value) / extreme,
            expected_transpose,
            rtol=1e-8,
            atol=1e-9,
        )
