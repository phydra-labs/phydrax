#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX unit tests for lowered sparse factor preconditioners and mixed-dtype solves."""

from __future__ import annotations

from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.linalg._sparse_factorizations import admit_sparse_factorization_values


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


def _grid_stencil_values(
    kind: Literal["spd", "convection-diffusion", "hpd-complex", "nonhermitian-complex"],
    diag_shift: float,
    /,
) -> tuple[complex | float, dict[tuple[int, int], complex | float]]:
    """Return diagonal and directional off-diagonal stencil weights for a 2-D 5-point grid."""
    if kind == "spd":
        return 4.2 + diag_shift, {
            (-1, 0): -1.0,
            (1, 0): -1.0,
            (0, -1): -1.0,
            (0, 1): -1.0,
        }
    if kind == "convection-diffusion":
        return 4.6 + diag_shift, {
            (-1, 0): -0.85,
            (1, 0): -1.15,
            (0, -1): -0.65,
            (0, 1): -1.35,
        }
    if kind == "hpd-complex":
        pos = complex(-0.9, 0.15)
        neg = complex(-0.9, -0.15)
        return complex(4.5 + diag_shift, 0.0), {
            (-1, 0): neg,
            (1, 0): pos,
            (0, -1): neg,
            (0, 1): pos,
        }
    return complex(4.8 + diag_shift, 0.6), {
        (-1, 0): complex(-0.9, -0.15),
        (1, 0): complex(-1.1, 0.15),
        (0, -1): complex(-0.75, -0.1),
        (0, 1): complex(-1.25, 0.2),
    }


def _grid_sparse_operator(
    side: int,
    *,
    kind: Literal["spd", "convection-diffusion", "hpd-complex", "nonhermitian-complex"],
    diag_shift: float = 0.0,
) -> tuple[phx.sparse.SparseCoordinateOperator, np.ndarray]:
    """Build a canonical 2-D 5-point sparse operator and independent dense NumPy array."""
    n = side * side
    rows: list[int] = []
    cols: list[int] = []
    vals: list[complex | float] = []
    is_complex = kind in ("hpd-complex", "nonhermitian-complex")
    diag, offsets = _grid_stencil_values(kind, diag_shift)

    for i in range(side):
        for j in range(side):
            idx = i * side + j
            rows.append(idx)
            cols.append(idx)
            vals.append(diag)
            for (di, dj), entry in offsets.items():
                ni = i + di
                nj = j + dj
                if 0 <= ni < side and 0 <= nj < side:
                    rows.append(idx)
                    cols.append(ni * side + nj)
                    vals.append(entry)

    np_dtype = np.complex128 if is_complex else np.float64
    jax_dtype = jnp.complex128 if is_complex else jnp.float64
    rows_arr = np.asarray(rows, dtype=np.int32)
    cols_arr = np.asarray(cols, dtype=np.int32)
    vals_arr = np.asarray(vals, dtype=np_dtype)
    dense = np.zeros((n, n), dtype=np_dtype)
    dense[rows_arr, cols_arr] = vals_arr

    relation = phx.sparse.EdgeRelation(
        jnp.asarray(cols_arr, dtype=jnp.int32),
        jnp.asarray(rows_arr, dtype=jnp.int32),
        source_size=n,
        target_size=n,
    )
    space = la.ArraySpace((n,), dtype=jax_dtype)
    props = _SPD_PROPERTIES if kind in ("spd", "hpd-complex") else la.OperatorProperties()
    operator = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray(vals_arr, dtype=jax_dtype),
        source=space,
        target=space,
        properties=props,
    )
    return operator, dense


def _make_rhs(n: int, *, complex_valued: bool, seed: int) -> tuple[jax.Array, np.ndarray]:
    rng = np.random.default_rng(seed)
    if complex_valued:
        rhs_np = (rng.normal(size=n) + 1j * rng.normal(size=n)).astype(np.complex128)
        return jnp.asarray(rhs_np, dtype=jnp.complex128), rhs_np
    rhs_np = rng.normal(size=n).astype(np.float64)
    return jnp.asarray(rhs_np, dtype=jnp.float64), rhs_np


def _float16_overflow_operator(
    case: Literal["direct-entry-overflow", "post-elimination-cast-overflow"],
) -> tuple[phx.sparse.SparseCoordinateOperator, np.ndarray]:
    """Build a 4x4 sparse operator whose float16 ILU(0) factor overflows."""
    n = 4
    rows = np.asarray([0, 0, 1, 1, 2, 3], dtype=np.int32)
    cols = np.asarray([0, 1, 0, 1, 2, 3], dtype=np.int32)
    relation = phx.sparse.EdgeRelation(
        jnp.asarray(cols, dtype=jnp.int32),
        jnp.asarray(rows, dtype=jnp.int32),
        source_size=n,
        target_size=n,
    )
    if case == "direct-entry-overflow":
        # 1e5 exceeds float16 max (65504), overflowing to inf during lowering.
        vals_np = np.asarray([1.0e5, 1.0e5, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    else:
        # Every input entry fits in float16, but the Schur update
        # 2 - (-300)*(300)/1 = 90002 overflows float16 on cast from float32.
        vals_np = np.asarray([1.0, 300.0, -300.0, 2.0, 3.0, 4.0], dtype=np.float64)

    dense_np = np.zeros((n, n), dtype=np.float64)
    dense_np[rows, cols] = vals_np
    space = la.ArraySpace((n,), dtype=jnp.float64)
    operator = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray(vals_np, dtype=jnp.float64),
        source=space,
        target=space,
    )
    return operator, dense_np


# ---------------------------------------------------------------------------
# 1. Lowered sparse factor preconditioners inside GMRES / FGMRES / PCG
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prec_dtype", ("float32", "float16", "bfloat16"))
@pytest.mark.parametrize(
    ("builder_kind", "method_kind"),
    [
        ("ilu", "gmres"),
        ("ilu", "fgmres"),
        ("ilut", "gmres"),
        ("ilut", "fgmres"),
        ("ic", "pcg"),
        ("ic", "gmres"),
        ("complete-lu", "gmres"),
        ("complete-cholesky", "pcg"),
    ],
    ids=[
        "ilu-gmres",
        "ilu-fgmres",
        "ilut-gmres",
        "ilut-fgmres",
        "ic-pcg",
        "ic-gmres",
        "complete-lu-gmres",
        "complete-cholesky-pcg",
    ],
)
def test_lowered_real_sparse_factor_preconditioners_converge_to_float64_tolerance(
    prec_dtype: la.PrecisionDType,
    builder_kind: str,
    method_kind: str,
) -> None:
    symmetric = builder_kind in ("ic", "complete-cholesky") or method_kind == "pcg"
    operator, dense_np = _grid_sparse_operator(
        8, kind="spd" if symmetric else "convection-diffusion"
    )
    n = operator.source.size
    rhs, rhs_np = _make_rhs(n, complex_valued=False, seed=101)
    expected = np.linalg.solve(dense_np, rhs_np)

    if builder_kind == "ilu":
        builder: la.AbstractPreconditionerBuilder = la.ILUPreconditionerBuilder(0)
    elif builder_kind == "ilut":
        builder = la.ILUTPreconditionerBuilder(
            fill_level=1, drop_tolerance=1e-3, maximum_fill_per_row=8
        )
    elif builder_kind == "ic":
        builder = la.IncompleteCholeskyPreconditionerBuilder(0)
    elif builder_kind == "complete-lu":
        builder = la.SparseFactorizationPreconditionerBuilder(
            la.SparseFactorizationPolicy("lu", ordering="reverse-cuthill-mckee")
        )
    else:
        builder = la.SparseFactorizationPreconditionerBuilder(
            la.SparseFactorizationPolicy("cholesky", ordering="reverse-cuthill-mckee")
        )

    if method_kind == "gmres":
        method: la.AbstractLinearMethod = la.GMRES(restart=40)
    elif method_kind == "fgmres":
        method = la.FGMRES(restart=40)
    else:
        method = la.PCG()

    tolerance = la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=120)
    problem = la.LinearSystem(operator)

    unpreconditioned = la.solve(
        problem,
        rhs,
        policy=la.LinearSolvePolicy(method, tolerance=tolerance),
    )
    assert int(unpreconditioned.status) == int(la.LinearSolveStatus.SUCCESS)

    policy = la.LinearSolvePolicy(
        method,
        tolerance=tolerance,
        preconditioning=la.PreconditioningPolicy(builder),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype=prec_dtype),
    )
    result = la.solve(problem, rhs, policy=policy)

    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(result.diagnostics.converged)
    assert result.value.dtype == jnp.dtype(jnp.float64)
    rel_res = float(
        np.linalg.norm(dense_np @ np.asarray(result.value) - rhs_np)
        / np.linalg.norm(rhs_np)
    )
    assert rel_res <= 1e-11
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=1e-9, atol=1e-10)
    assert int(result.diagnostics.iterations) < int(
        unpreconditioned.diagnostics.iterations
    )

    effective = result.provenance.effective_precision
    assert effective is not None
    assert effective.preconditioner_dtype == prec_dtype
    assert effective.operator_dtype == "float64"
    assert effective.residual_dtype == "float64"


@pytest.mark.parametrize(
    ("builder_kind", "method_kind"),
    [
        ("ilu", "gmres"),
        ("ilut", "fgmres"),
        ("ic", "pcg"),
        ("complete-lu", "gmres"),
        ("complete-cholesky", "pcg"),
    ],
    ids=[
        "complex-ilu-gmres",
        "complex-ilut-fgmres",
        "complex-ic-pcg",
        "complex-complete-lu-gmres",
        "complex-complete-cholesky-pcg",
    ],
)
def test_lowered_complex128_sparse_factor_preconditioners_use_complex64(
    builder_kind: str,
    method_kind: str,
) -> None:
    hermitian = builder_kind in ("ic", "complete-cholesky") or method_kind == "pcg"
    operator, dense_np = _grid_sparse_operator(
        8, kind="hpd-complex" if hermitian else "nonhermitian-complex"
    )
    n = operator.source.size
    rhs, rhs_np = _make_rhs(n, complex_valued=True, seed=202)
    expected = np.linalg.solve(dense_np, rhs_np)

    if builder_kind == "ilu":
        builder: la.AbstractPreconditionerBuilder = la.ILUPreconditionerBuilder(0)
    elif builder_kind == "ilut":
        builder = la.ILUTPreconditionerBuilder(
            fill_level=1, drop_tolerance=1e-3, maximum_fill_per_row=8
        )
    elif builder_kind == "ic":
        builder = la.IncompleteCholeskyPreconditionerBuilder(0)
    elif builder_kind == "complete-lu":
        builder = la.SparseFactorizationPreconditionerBuilder(
            la.SparseFactorizationPolicy("lu", ordering="reverse-cuthill-mckee")
        )
    else:
        builder = la.SparseFactorizationPreconditionerBuilder(
            la.SparseFactorizationPolicy("cholesky", ordering="reverse-cuthill-mckee")
        )

    if method_kind == "gmres":
        method: la.AbstractLinearMethod = la.GMRES(restart=40)
    elif method_kind == "fgmres":
        method = la.FGMRES(restart=40)
    else:
        method = la.PCG()

    tolerance = la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=120)
    problem = la.LinearSystem(operator)

    unpreconditioned = la.solve(
        problem,
        rhs,
        policy=la.LinearSolvePolicy(method, tolerance=tolerance),
    )
    result = la.solve(
        problem,
        rhs,
        policy=la.LinearSolvePolicy(
            method,
            tolerance=tolerance,
            preconditioning=la.PreconditioningPolicy(builder),
            precision=la.MixedPrecisionPolicy(preconditioner_dtype="complex64"),
        ),
    )

    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(result.diagnostics.converged)
    assert result.value.dtype == jnp.dtype(jnp.complex128)
    rel_res = float(
        np.linalg.norm(dense_np @ np.asarray(result.value) - rhs_np)
        / np.linalg.norm(rhs_np)
    )
    assert rel_res <= 1e-11
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=1e-9, atol=1e-10)
    assert int(result.diagnostics.iterations) < int(
        unpreconditioned.diagnostics.iterations
    )

    effective = result.provenance.effective_precision
    assert effective is not None
    assert effective.preconditioner_dtype == "complex64"
    assert effective.operator_dtype == "complex128"


# ---------------------------------------------------------------------------
# 2. SparseFactorizationPlan plan_id distinctness, capability bounds & refresh
# ---------------------------------------------------------------------------


def test_sparse_factorization_plan_ids_distinguish_precision_formats_on_same_pattern() -> (
    None
):
    real_op, _ = _grid_sparse_operator(5, kind="spd")
    complex_op, _ = _grid_sparse_operator(5, kind="hpd-complex")
    policy = la.SparseFactorizationPolicy("lu", fill_level=0)

    plan_f16 = la.prepare_sparse_factorization(real_op, policy, value_dtype="float16")
    plan_bf16 = la.prepare_sparse_factorization(real_op, policy, value_dtype="bfloat16")
    plan_f32 = la.prepare_sparse_factorization(real_op, policy, value_dtype="float32")
    plan_f64 = la.prepare_sparse_factorization(real_op, policy, value_dtype="float64")
    plan_c64 = la.prepare_sparse_factorization(
        complex_op, policy, value_dtype="complex64"
    )

    assert (
        plan_f16.input_pattern_id
        == plan_bf16.input_pattern_id
        == plan_c64.input_pattern_id
    )
    assert plan_f16.plan_id != plan_bf16.plan_id
    assert plan_f64.plan_id != plan_c64.plan_id
    ids = {
        plan_f16.plan_id,
        plan_bf16.plan_id,
        plan_f32.plan_id,
        plan_f64.plan_id,
        plan_c64.plan_id,
    }
    assert len(ids) == 5

    assert plan_f16.value_dtype == "float16"
    assert plan_f16.accumulation_dtype == "float32"
    assert plan_bf16.value_dtype == "bfloat16"
    assert plan_bf16.accumulation_dtype == "float32"
    assert plan_c64.value_dtype == "complex64"
    assert plan_c64.accumulation_dtype == "complex64"


def test_sparse_factorization_plan_refuses_widening_and_incomparable_dtypes() -> None:
    real_op, _ = _grid_sparse_operator(4, kind="spd")
    op_f32 = la.lower_operator(real_op, jnp.float32)
    op_f16 = la.lower_operator(real_op, jnp.float16)
    op_bf16 = la.lower_operator(real_op, jnp.bfloat16)
    assert isinstance(op_f32, phx.sparse.SparseCoordinateOperator)
    assert isinstance(op_f16, phx.sparse.SparseCoordinateOperator)
    assert isinstance(op_bf16, phx.sparse.SparseCoordinateOperator)

    policy = la.SparseFactorizationPolicy("lu", fill_level=0)

    # Widening float32 -> float64 is refused.
    with pytest.raises(la.LinearCapabilityError, match="does not embed"):
        la.prepare_sparse_factorization(op_f32, policy, value_dtype="float64")

    # Incomparable float16 <-> bfloat16 are refused.
    with pytest.raises(la.LinearCapabilityError, match="does not embed"):
        la.prepare_sparse_factorization(op_f16, policy, value_dtype="bfloat16")
    with pytest.raises(la.LinearCapabilityError, match="does not embed"):
        la.prepare_sparse_factorization(op_bf16, policy, value_dtype="float16")

    # Cross-family real -> complex is refused.
    with pytest.raises(la.LinearCapabilityError, match="does not embed"):
        la.prepare_sparse_factorization(real_op, policy, value_dtype="complex64")


@pytest.mark.parametrize(
    "fp8_dtype",
    ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"),
    ids=["e4m3fn", "e5m2", "e4m3fnuz", "e5m2fnuz"],
)
def test_prepare_sparse_factorization_refuses_float8_dtypes(fp8_dtype: str) -> None:
    real_op, _ = _grid_sparse_operator(4, kind="spd")
    policy = la.SparseFactorizationPolicy("lu", fill_level=0)
    with pytest.raises(la.LinearCapabilityError, match="float8"):
        la.prepare_sparse_factorization(real_op, policy, value_dtype=fp8_dtype)


@pytest.mark.parametrize(
    ("kind", "fill_level", "value_dtype", "rtol"),
    [
        ("cholesky", None, "float32", 1e-5),
        ("lu", None, "float32", 1e-5),
        ("lu", None, "float16", 2e-2),
        ("cholesky", None, "float16", 2e-2),
    ],
    ids=[
        "supernodal-cholesky-f32",
        "complete-lu-f32",
        "complete-lu-f16",
        "complete-cholesky-f16",
    ],
)
def test_lowered_sparse_factorization_refreshes_and_admits_directly_from_float64_values(
    kind: Literal["lu", "cholesky"],
    fill_level: int | None,
    value_dtype: str,
    rtol: float,
) -> None:
    operator, dense_np = _grid_sparse_operator(4, kind="spd")
    n = operator.source.size
    rhs_f64, rhs_np = _make_rhs(n, complex_valued=False, seed=314)
    expected = np.linalg.solve(dense_np, rhs_np)

    policy = la.SparseFactorizationPolicy(
        kind,
        ordering="nested-dissection" if kind == "cholesky" else "natural",
        fill_level=fill_level,
    )
    plan = la.prepare_sparse_factorization(operator, policy, value_dtype=value_dtype)
    assert plan.value_dtype == value_dtype
    assert plan.input_dtype == "float64"

    values_f64 = operator.sparse_storage().values
    assert values_f64.dtype == jnp.dtype(jnp.float64)

    factor = la.refresh_sparse_factorization_values(plan, values_f64)
    assert int(factor.status) == int(la.SparseFactorizationStatus.SUCCESS)
    assert factor.factor_values.dtype == jnp.dtype(value_dtype)
    assert bool(factor.diagnostics.finite)

    solved = factor.solve(rhs_f64)
    assert bool(solved.success)
    assert solved.value.dtype == jnp.dtype(jnp.float64)
    np.testing.assert_allclose(np.asarray(solved.value), expected, rtol=rtol, atol=rtol)

    if plan.supernodal is not None:
        admitted_f64 = admit_sparse_factorization_values(plan, values_f64)
        admitted_low = admit_sparse_factorization_values(
            plan, values_f64.astype(jnp.dtype(value_dtype))
        )
        assert int(admitted_f64.status) == int(la.SparseFactorizationStatus.SUCCESS)
        assert int(admitted_low.status) == int(la.SparseFactorizationStatus.SUCCESS)
        assert bool(admitted_f64.finite)
        np.testing.assert_allclose(
            float(admitted_f64.minimum_pivot),
            float(factor.diagnostics.minimum_pivot),
            rtol=1e-6,
        )

    # An unrelated dtype (neither value_dtype nor input_dtype) is refused.
    wrong_dtype = jnp.bfloat16
    with pytest.raises(ValueError, match="unchanged value dtype"):
        la.refresh_sparse_factorization_values(plan, values_f64.astype(wrong_dtype))


# ---------------------------------------------------------------------------
# 3. Numerical honesty, post-cast pivot checks, and failure / fallback boundaries
# ---------------------------------------------------------------------------


def test_float16_underflowing_pivot_replacement_is_refused_at_plan_time() -> None:
    operator, _ = _grid_sparse_operator(4, kind="convection-diffusion")
    default_replace_policy = la.SparseFactorizationPolicy(
        "lu",
        fill_level=0,
        allow_pivot_replacement=True,
    )
    with pytest.raises(ValueError, match="rounds to"):
        la.prepare_sparse_factorization(
            operator,
            default_replace_policy,
            value_dtype="float16",
        )

    # End-to-end through LinearSolvePolicy + ILUPreconditionerBuilder.
    solve_policy = la.LinearSolvePolicy(
        la.GMRES(restart=8),
        preconditioning=la.PreconditioningPolicy(
            la.ILUPreconditionerBuilder(0, allow_pivot_replacement=True)
        ),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype="float16"),
    )
    with pytest.raises(ValueError, match="rounds to"):
        la.plan(la.LinearSystem(operator), solve_policy)

    # A float16-representable replacement value is admitted cleanly.
    representable = la.prepare_sparse_factorization(
        operator,
        la.SparseFactorizationPolicy(
            "lu",
            fill_level=0,
            allow_pivot_replacement=True,
            replacement_value=1e-3,
        ),
        value_dtype="float16",
    )
    assert representable.value_dtype == "float16"


def test_float16_cholesky_post_cast_pivot_check_uses_squared_factor_diagonal() -> None:
    n = 2
    relation = phx.sparse.EdgeRelation(
        jnp.asarray([0, 1], dtype=jnp.int32),
        jnp.asarray([0, 1], dtype=jnp.int32),
        source_size=n,
        target_size=n,
    )
    space = la.ArraySpace((n,), dtype=jnp.float64)

    def make_diag_spd(d0: float, d1: float) -> phx.sparse.SparseCoordinateOperator:
        return phx.sparse.SparseCoordinateOperator(
            relation,
            jnp.asarray([d0, d1], dtype=jnp.float64),
            source=space,
            target=space,
            properties=_SPD_PROPERTIES,
        )

    # d_k = 9.0, tol = 4.0: stored L_kk = 3.0 in float16 satisfies |L_kk|^2 = 9.0 > 4.0.
    op_ok = make_diag_spd(9.0, 9.0)
    plan_ok = la.prepare_sparse_factorization(
        op_ok,
        la.SparseFactorizationPolicy("cholesky", fill_level=0, pivot_tolerance=4.0),
        value_dtype="float16",
    )
    factor_ok = la.refresh_sparse_factorization_values(
        plan_ok, op_ok.sparse_storage().values
    )
    assert int(factor_ok.status) == int(la.SparseFactorizationStatus.SUCCESS)
    assert int(factor_ok.diagnostics.rejected_pivots) == 0
    assert factor_ok.factor_values.dtype == jnp.dtype(jnp.float16)
    rhs_np = np.asarray([18.0, -27.0], dtype=np.float64)
    solved_ok = factor_ok.solve(jnp.asarray(rhs_np, dtype=jnp.float64))
    assert bool(solved_ok.success)
    np.testing.assert_allclose(
        np.asarray(solved_ok.value),
        np.linalg.solve(np.diag([9.0, 9.0]), rhs_np),
        rtol=1e-6,
    )

    # d_k = 1.0, tol = 4.0 without replacement flags NONPOSITIVE_PIVOT.
    op_small = make_diag_spd(1.0, 9.0)
    plan_reject = la.prepare_sparse_factorization(
        op_small,
        la.SparseFactorizationPolicy("cholesky", fill_level=0, pivot_tolerance=4.0),
        value_dtype="float16",
    )
    factor_reject = la.refresh_sparse_factorization_values(
        plan_reject, op_small.sparse_storage().values
    )
    assert int(factor_reject.status) == int(
        la.SparseFactorizationStatus.NONPOSITIVE_PIVOT
    )
    assert int(factor_reject.diagnostics.rejected_pivots) == 1

    # d_k = 1.0, tol = 4.0 with replacement_value = 9.0 replaces cleanly and succeeds.
    plan_replace = la.prepare_sparse_factorization(
        op_small,
        la.SparseFactorizationPolicy(
            "cholesky",
            fill_level=0,
            pivot_tolerance=4.0,
            allow_pivot_replacement=True,
            replacement_value=9.0,
        ),
        value_dtype="float16",
    )
    factor_replace = la.refresh_sparse_factorization_values(
        plan_replace, op_small.sparse_storage().values
    )
    assert int(factor_replace.status) == int(la.SparseFactorizationStatus.SUCCESS)
    assert int(factor_replace.diagnostics.rejected_pivots) == 1
    assert int(factor_replace.diagnostics.replaced_pivots) == 1

    # Post-cast rounding check: d_k = 4.0005 passes float32 elimination (> 4.0),
    # but float16(sqrt(4.0005)) rounds to 2.0 with |L_kk|^2 = 4.0 <= 4.0.
    op_round = make_diag_spd(4.0005, 9.0)
    factor_round = la.refresh_sparse_factorization_values(
        plan_ok, op_round.sparse_storage().values
    )
    assert int(factor_round.status) == int(la.SparseFactorizationStatus.NONPOSITIVE_PIVOT)
    assert int(factor_round.diagnostics.rejected_pivots) == 1


def test_two_sweep_float16_elimination_solve_avoids_intermediate_overflow() -> None:
    # A = [[1, 0], [1000, -10000]], b = [100, 0] -> L^-1 b = [100, -100000]
    # (exceeds float16 max 65504), while x = U^-1 L^-1 b = [100, 10] fits in float16.
    rows = jnp.asarray([0, 1, 1], dtype=jnp.int32)
    cols = jnp.asarray([0, 0, 1], dtype=jnp.int32)
    vals_np = np.asarray([1.0, 1000.0, -10000.0], dtype=np.float64)
    dense_np = np.asarray([[1.0, 0.0], [1000.0, -10000.0]], dtype=np.float64)
    rhs_np = np.asarray([100.0, 0.0], dtype=np.float64)
    expected = np.linalg.solve(dense_np, rhs_np)

    relation = phx.sparse.EdgeRelation(cols, rows, source_size=2, target_size=2)
    space = la.ArraySpace((2,), dtype=jnp.float64)
    op = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray(vals_np, dtype=jnp.float64),
        source=space,
        target=space,
    )
    plan = la.prepare_sparse_factorization(
        op,
        la.SparseFactorizationPolicy("lu", fill_level=0),
        value_dtype="float16",
    )
    factor = la.refresh_sparse_factorization_values(plan, op.sparse_storage().values)
    assert int(factor.status) == int(la.SparseFactorizationStatus.SUCCESS)
    assert factor.factor_values.dtype == jnp.dtype(jnp.float16)

    solved = factor.solve(jnp.asarray(rhs_np, dtype=jnp.float16))
    assert bool(solved.success)
    assert int(solved.lower_status) == int(la.SparseTriangularStatus.SUCCESS)
    assert int(solved.upper_status) == int(la.SparseTriangularStatus.SUCCESS)
    assert solved.value.dtype == jnp.dtype(jnp.float16)
    np.testing.assert_allclose(
        np.asarray(solved.value, dtype=np.float64), expected, rtol=1e-3, atol=1e-3
    )


@pytest.mark.parametrize(
    "case",
    ("direct-entry-overflow", "post-elimination-cast-overflow"),
)
def test_float16_overflow_sets_nonfinite_and_propagates_failure_to_krylov(
    case: Literal["direct-entry-overflow", "post-elimination-cast-overflow"],
) -> None:
    operator, _ = _float16_overflow_operator(case)
    n = operator.source.size

    # Verify via public sparse factorization API that float16 lowering records NONFINITE.
    factor_plan = la.prepare_sparse_factorization(
        operator,
        la.SparseFactorizationPolicy("lu", fill_level=0),
        value_dtype="float16",
    )
    low_op = la.lower_operator(operator, jnp.float16)
    assert isinstance(low_op, phx.sparse.SparseCoordinateOperator)
    factor = la.refresh_sparse_factorization(factor_plan, low_op)
    assert int(factor.status) == int(la.SparseFactorizationStatus.NONFINITE)
    assert not bool(factor.diagnostics.finite)

    # Under FailurePolicy("status"), both zero and nonzero RHS return BREAKDOWN cleanly.
    status_policy = la.LinearSolvePolicy(
        la.GMRES(restart=4),
        preconditioning=la.PreconditioningPolicy(la.ILUPreconditionerBuilder(0)),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype="float16"),
        failure=la.FailurePolicy("status"),
    )
    prepared_status = la.prepare(la.LinearSystem(operator), status_policy)

    zero_result = la.solve(prepared_status, jnp.zeros((n,), dtype=jnp.float64))
    assert int(zero_result.status) == int(la.LinearSolveStatus.BREAKDOWN)
    assert not bool(zero_result.diagnostics.converged)

    nonzero_result = la.solve(prepared_status, jnp.ones((n,), dtype=jnp.float64))
    assert int(nonzero_result.status) == int(la.LinearSolveStatus.BREAKDOWN)
    assert not bool(nonzero_result.diagnostics.converged)

    # Under FailurePolicy("error"), nonzero RHS raises EquinoxRuntimeError.
    error_policy = la.LinearSolvePolicy(
        la.GMRES(restart=4),
        preconditioning=la.PreconditioningPolicy(la.ILUPreconditionerBuilder(0)),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype="float16"),
        failure=la.FailurePolicy("error"),
    )
    prepared_error = la.prepare(la.LinearSystem(operator), error_policy)
    with pytest.raises(eqx.EquinoxRuntimeError, match="Linear solve failed"):
        la.solve(prepared_error, jnp.ones((n,), dtype=jnp.float64))


@pytest.mark.parametrize(
    "case",
    ("direct-entry-overflow", "post-elimination-cast-overflow"),
)
def test_iterative_refinement_recovers_via_tier2_fallback_when_float16_ilu_overflows(
    case: Literal["direct-entry-overflow", "post-elimination-cast-overflow"],
) -> None:
    operator, dense_np = _float16_overflow_operator(case)
    rhs_np = np.asarray([1.5, -2.0, 3.0, 4.0], dtype=np.float64)
    rhs = jnp.asarray(rhs_np, dtype=jnp.float64)
    expected = np.linalg.solve(dense_np, rhs_np)

    child_policy = la.LinearSolvePolicy(
        la.GMRES(restart=4),
        preconditioning=la.PreconditioningPolicy(la.ILUPreconditionerBuilder(0)),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype="float16"),
        failure=la.FailurePolicy("status"),
    )
    fallback_policy = la.LinearSolvePolicy(
        la.DenseLU(),
        failure=la.FailurePolicy("status"),
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(child_policy, fallback=fallback_policy),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=16),
    )

    result = la.solve(la.LinearSystem(operator), rhs, policy=policy)
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(result.diagnostics.converged)
    assert result.refinement is not None
    assert int(result.refinement.active_tier) == 2
    assert result.value.dtype == jnp.dtype(jnp.float64)
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=1e-10, atol=1e-10)


# ---------------------------------------------------------------------------
# 4. prepare + refresh + jit lifecycle & lowered incomplete-factorization builders
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("prec_dtype", ("float32", "float16"))
def test_lowered_sparse_factor_prepare_refresh_jit_reuses_plan_without_replanning(
    prec_dtype: la.PrecisionDType,
) -> None:
    base_op, _ = _grid_sparse_operator(6, kind="spd", diag_shift=0.0)
    shifted_op_1, dense_1 = _grid_sparse_operator(6, kind="spd", diag_shift=1.5)
    shifted_op_2, dense_2 = _grid_sparse_operator(6, kind="spd", diag_shift=3.0)
    shifted_op_3, dense_3 = _grid_sparse_operator(6, kind="spd", diag_shift=4.5)
    n = base_op.source.size
    rhs, rhs_np = _make_rhs(n, complex_valued=False, seed=303)

    # Reuse the base operator's relation so numeric updates share operator identity.
    op_1 = base_op.with_coefficients(shifted_op_1.coefficients)
    op_2 = base_op.with_coefficients(shifted_op_2.coefficients)
    op_3 = base_op.with_coefficients(shifted_op_3.coefficients)

    policy = la.LinearSolvePolicy(
        la.PCG(),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=120),
        preconditioning=la.PreconditioningPolicy(
            la.IncompleteCholeskyPreconditionerBuilder(0)
        ),
        precision=la.MixedPrecisionPolicy(preconditioner_dtype=prec_dtype),
    )
    prepared = la.prepare(la.LinearSystem(base_op), policy)
    assert prepared.preconditioning_state is not None
    initial_preconditioner_id = prepared.preconditioning_state.action.preconditioner_id

    trace_count = 0

    @eqx.filter_jit
    def refresh_and_solve(
        state: la.PreparedLinearSolve,
        coeffs: jax.Array,
        load: jax.Array,
    ) -> tuple[la.PreparedLinearSolve, la.LinearSolveResult]:
        nonlocal trace_count
        trace_count += 1
        updated_op = base_op.with_coefficients(coeffs)
        refreshed = la.refresh(state, la.LinearSystem(updated_op))
        return refreshed, la.solve(refreshed, load)

    # Refreshing from the initial prepared state twice compiles once.
    refreshed_1, result_1 = refresh_and_solve(prepared, op_1.coefficients, rhs)
    _, result_2 = refresh_and_solve(prepared, op_2.coefficients, rhs)
    assert trace_count == 1

    # Chained steady-state refreshes (refresh_kind="refreshed") also compile once
    # and reuse the compiled program on subsequent refreshes.
    chained_2, chained_res_2 = refresh_and_solve(refreshed_1, op_2.coefficients, rhs)
    traces_after_steady_state = trace_count
    chained_3, result_3 = refresh_and_solve(chained_2, op_3.coefficients, rhs)
    assert trace_count == traces_after_steady_state

    assert refreshed_1.plan.plan_id == prepared.plan.plan_id
    assert chained_3.plan.plan_id == prepared.plan.plan_id
    assert refreshed_1.preconditioning_state is not None
    assert chained_3.preconditioning_state is not None
    assert refreshed_1.preconditioning_state.refresh_kind == "refreshed"
    assert chained_3.preconditioning_state.refresh_kind == "refreshed"
    assert refreshed_1.preconditioning_state.action.preconditioner_id == (
        initial_preconditioner_id
    )
    assert chained_3.preconditioning_state.action.preconditioner_id == (
        initial_preconditioner_id
    )

    for res, dense_ref in (
        (result_1, dense_1),
        (result_2, dense_2),
        (chained_res_2, dense_2),
        (result_3, dense_3),
    ):
        assert int(res.status) == int(la.LinearSolveStatus.SUCCESS)
        effective = res.provenance.effective_precision
        assert effective is not None
        assert effective.preconditioner_dtype == prec_dtype
        expected = np.linalg.solve(dense_ref, rhs_np)
        np.testing.assert_allclose(np.asarray(res.value), expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("builder_kind", ("ilu", "ic"), ids=["ilu", "ic"])
def test_incomplete_factorization_builders_lowered_setup_refresh_and_dtype_mismatch(
    builder_kind: Literal["ilu", "ic"],
) -> None:
    # 1-D SPD tridiagonal matrix where ILU(0) and IC(0) are exact factorizations.
    n = 5
    rows: list[int] = []
    cols: list[int] = []
    vals_a: list[float] = []
    vals_b: list[float] = []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals_a.append(4.0)
        vals_b.append(6.5)
        if i + 1 < n:
            rows.extend((i, i + 1))
            cols.extend((i + 1, i))
            vals_a.extend((-1.0, -1.0))
            vals_b.extend((-0.5, -0.5))

    rows_arr = np.asarray(rows, dtype=np.int32)
    cols_arr = np.asarray(cols, dtype=np.int32)
    vals_b_np = np.asarray(vals_b, dtype=np.float64)
    dense_b = np.zeros((n, n), dtype=np.float64)
    dense_b[rows_arr, cols_arr] = vals_b_np

    rel = phx.sparse.EdgeRelation(
        jnp.asarray(cols_arr, dtype=jnp.int32),
        jnp.asarray(rows_arr, dtype=jnp.int32),
        source_size=n,
        target_size=n,
    )
    space_f64 = la.ArraySpace((n,), dtype=jnp.float64)
    op_a = phx.sparse.SparseCoordinateOperator(
        rel,
        jnp.asarray(vals_a, dtype=jnp.float64),
        source=space_f64,
        target=space_f64,
        properties=_SPD_PROPERTIES,
    )
    op_b = op_a.with_coefficients(jnp.asarray(vals_b_np, dtype=jnp.float64))

    builder: la.ILUPreconditionerBuilder | la.IncompleteCholeskyPreconditionerBuilder = (
        la.ILUPreconditionerBuilder(0)
        if builder_kind == "ilu"
        else la.IncompleteCholeskyPreconditionerBuilder(0)
    )

    # plan_lowered_setup propagates LinearCapabilityError for float8 and widening.
    with pytest.raises(la.LinearCapabilityError, match="float8"):
        builder.plan_lowered_setup(op_a, compute_dtype="float8_e4m3fn")
    op_f32 = la.lower_operator(op_a, jnp.float32, preserve_definite=True)
    with pytest.raises(la.LinearCapabilityError, match="does not embed"):
        builder.plan_lowered_setup(op_f32, compute_dtype="float64")

    # prepare_lowered + refresh_incomplete_factorization refreshes directly from a
    # float64 operator while preserving the lowered outer space and factor dtype.
    mat_policy = la.MaterializationPolicy()
    prec_f16 = builder.prepare_lowered(
        op_a,
        compute_dtype="float16",
        materialization=mat_policy,
    )
    assert isinstance(prec_f16, la.SparseFactorizationPreconditioner)
    assert prec_f16.factorization.factor_values.dtype == jnp.dtype(jnp.float16)

    refreshed = la.refresh_incomplete_factorization(prec_f16, op_b)
    assert refreshed.space == prec_f16.space
    assert refreshed.preconditioner_id == prec_f16.preconditioner_id
    assert refreshed.factorization.factor_values.dtype == jnp.dtype(jnp.float16)

    rhs_np = np.asarray([1.0, -2.0, 0.5, 3.0, -1.5], dtype=np.float64)
    expected_b = np.linalg.solve(dense_b, rhs_np)
    applied_b = refreshed.apply(jnp.asarray(rhs_np, dtype=jnp.float16))
    assert applied_b.dtype == jnp.dtype(jnp.float16)
    np.testing.assert_allclose(
        np.asarray(applied_b, dtype=np.float64),
        expected_b,
        rtol=5e-3,
        atol=5e-3,
    )

    # prepare_lowered rejects a previous preconditioner whose factor dtype mismatches.
    prec_f32 = builder.prepare_lowered(
        op_a,
        compute_dtype="float32",
        materialization=mat_policy,
    )
    with pytest.raises(ValueError, match="value dtype 'float16'; got 'float32'"):
        builder.prepare_lowered(
            op_b,
            compute_dtype="float16",
            materialization=mat_policy,
            previous=prec_f32,
        )


# ---------------------------------------------------------------------------
# 5. Supernodal sparse factorization & solve_sparse_triangular mixed-dtype primal + AD
# ---------------------------------------------------------------------------


def test_supernodal_sparse_factorization_mixed_float32_factor_float64_rhs_primal_and_ad() -> (
    None
):
    operator, dense_np = _grid_sparse_operator(4, kind="spd")
    n = operator.source.size
    plan = la.prepare_sparse_factorization(
        operator,
        la.SparseFactorizationPolicy("cholesky", ordering="nested-dissection"),
        value_dtype="float32",
    )
    assert plan.supernodal is not None
    assert plan.value_dtype == "float32"

    values_f32 = operator.sparse_storage().values.astype(jnp.float32)
    factor = la.refresh_sparse_factorization_values(plan, values_f32)
    assert factor.factor_values.dtype == jnp.dtype(jnp.float32)

    rhs_f64, rhs_np = _make_rhs(n, complex_valued=False, seed=404)
    expected_x = np.linalg.solve(dense_np, rhs_np)

    solved = factor.solve(rhs_f64)
    assert bool(solved.success)
    assert int(solved.lower_status) == int(la.SparseTriangularStatus.SUCCESS)
    assert int(solved.upper_status) == int(la.SparseTriangularStatus.SUCCESS)
    assert solved.value.dtype == jnp.dtype(jnp.float64)
    np.testing.assert_allclose(np.asarray(solved.value), expected_x, rtol=1e-5, atol=1e-5)

    # Reverse-mode AD through public refresh_sparse_factorization_values + solve
    # w.r.t. float32 values and float64 RHS.
    weights_np = np.random.default_rng(405).normal(size=(n,)).astype(np.float64)
    weights = jnp.asarray(weights_np, dtype=jnp.float64)
    expected_rhs_grad = np.linalg.solve(dense_np, weights_np)

    @jax.jit
    def objective(values: jax.Array, load: jax.Array) -> jax.Array:
        refreshed = la.refresh_sparse_factorization_values(plan, values)
        return jnp.vdot(weights, refreshed.solve(load).value)

    grad_vals, grad_rhs = jax.grad(objective, argnums=(0, 1))(values_f32, rhs_f64)
    assert grad_vals.dtype == jnp.dtype(jnp.float32)
    assert grad_rhs.dtype == jnp.dtype(jnp.float64)
    assert bool(jnp.all(jnp.isfinite(grad_vals)))
    assert bool(jnp.all(jnp.isfinite(grad_rhs)))
    np.testing.assert_allclose(
        np.asarray(grad_rhs), expected_rhs_grad, rtol=1e-5, atol=1e-5
    )

    # Forward-mode JVP w.r.t. both float32 values and float64 RHS matches reverse-mode.
    tangent_rhs = jnp.asarray(
        np.random.default_rng(406).normal(size=(n,)), dtype=jnp.float64
    )
    _, jvp_rhs = jax.jvp(lambda b: objective(values_f32, b), (rhs_f64,), (tangent_rhs,))
    np.testing.assert_allclose(
        float(jvp_rhs),
        float(jnp.vdot(grad_rhs, tangent_rhs)),
        rtol=1e-6,
    )

    tangent_vals = jnp.asarray(
        np.random.default_rng(407).normal(size=values_f32.shape), dtype=jnp.float32
    )
    _, jvp_vals = jax.jvp(lambda v: objective(v, rhs_f64), (values_f32,), (tangent_vals,))
    np.testing.assert_allclose(
        float(jvp_vals),
        float(jnp.vdot(grad_vals.astype(jnp.float64), tangent_vals.astype(jnp.float64))),
        rtol=1e-5,
    )


def test_sparse_public_vmap_preserves_independent_factor_and_rhs_status() -> None:
    operator, _ = _grid_sparse_operator(3, kind="spd")
    storage = operator.sparse_storage()
    plan = la.prepare_sparse_factorization(
        operator, la.SparseFactorizationPolicy("lu", fill_level=0)
    )
    numeric = jnp.stack((storage.values, jnp.zeros_like(storage.values)))
    results = jax.jit(
        jax.vmap(lambda v: la.refresh_sparse_factorization_values(plan, v))
    )(numeric)
    np.testing.assert_array_equal(
        results.status,
        [la.SparseFactorizationStatus.SUCCESS, la.SparseFactorizationStatus.ZERO_PIVOT],
    )
    healthy = la.refresh_sparse_factorization_values(plan, storage.values)
    np.testing.assert_allclose(results.factor_values[0], healthy.factor_values)

    # One matrix, two independent RHS lanes: a NaN is not a matrix failure.
    schedule = healthy.plan.elimination
    assert schedule is not None
    lower = schedule.lower_analysis
    coefficients = healthy.factor_values[schedule.lower_positions]
    rhs = jnp.ones(lower.shape[0], dtype=storage.values.dtype)

    def triangular(b: jax.Array) -> la.SparseTriangularSolveResult:
        return la.solve_sparse_triangular(lower, coefficients, b)

    solved = jax.jit(jax.vmap(triangular))(jnp.stack((rhs, rhs.at[0].set(jnp.nan))))
    np.testing.assert_array_equal(
        solved.status,
        [la.SparseTriangularStatus.SUCCESS, la.SparseTriangularStatus.NONFINITE],
    )
    np.testing.assert_allclose(solved.value[0], triangular(rhs).value)


def test_solve_sparse_triangular_mixed_dtype_primal_and_ad_under_strict_jax() -> None:
    # Lower triangular CSR matrix with nonzero subdiagonals.
    n = 6
    lower_np = np.eye(n, dtype=np.float64) * 3.0
    for i in range(1, n):
        lower_np[i, i - 1] = -0.6
    for i in range(2, n):
        lower_np[i, i - 2] = 0.25

    rows_idx, cols_idx = np.nonzero(lower_np)
    vals_np = lower_np[rows_idx, cols_idx]
    relation = phx.sparse.EdgeRelation(
        jnp.asarray(cols_idx, dtype=jnp.int32),
        jnp.asarray(rows_idx, dtype=jnp.int32),
        source_size=n,
        target_size=n,
    )
    space = la.ArraySpace((n,), dtype=jnp.float64)
    op = phx.sparse.SparseCoordinateOperator(
        relation,
        jnp.asarray(vals_np, dtype=jnp.float64),
        source=space,
        target=space,
    )
    storage = op.sparse_storage()
    analysis = la.analyze_sparse_triangular(
        storage, triangle="lower", unit_diagonal=False
    )

    rhs_np = np.linspace(1.0, 3.0, n, dtype=np.float64)
    weights_np = np.linspace(-1.0, 2.0, n, dtype=np.float64)

    # Case A: float32 factor values with float64 RHS -> float64 accumulation and output.
    vals_f32 = storage.values.astype(jnp.float32)
    rhs_f64 = jnp.asarray(rhs_np, dtype=jnp.float64)
    res_a = la.solve_sparse_triangular(analysis, vals_f32, rhs_f64)
    assert bool(res_a.success)
    assert res_a.value.dtype == jnp.dtype(jnp.float64)

    lower_f32_as_f64 = lower_np.astype(np.float32).astype(np.float64)
    expected_a = np.linalg.solve(lower_f32_as_f64, rhs_np)
    np.testing.assert_allclose(
        np.asarray(res_a.value), expected_a, rtol=1e-12, atol=1e-12
    )

    weights_f64 = jnp.asarray(weights_np, dtype=jnp.float64)

    @jax.jit
    def loss_a(v: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.vdot(weights_f64, la.solve_sparse_triangular(analysis, v, b).value)

    gv_a, gb_a = jax.grad(loss_a, argnums=(0, 1))(vals_f32, rhs_f64)
    assert gv_a.dtype == jnp.dtype(jnp.float32)
    assert gb_a.dtype == jnp.dtype(jnp.float64)
    expected_gb_a = np.linalg.solve(lower_f32_as_f64.T, weights_np)
    np.testing.assert_allclose(np.asarray(gb_a), expected_gb_a, rtol=1e-11, atol=1e-12)
    # Analytical gradient w.r.t. L_{ij}: -lambda_i * x_j where L^T lambda = w, L x = b.
    expected_gv_a = np.asarray(
        [
            -expected_gb_a[r] * expected_a[c]
            for r, c in zip(rows_idx, cols_idx, strict=True)
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(
        np.asarray(gv_a, dtype=np.float64), expected_gv_a, rtol=1e-5
    )

    # Case B: float16 factor with float32 accumulation (both float16 and float32 RHS).
    vals_f16 = storage.values.astype(jnp.float16)
    rhs_f16 = jnp.asarray(rhs_np, dtype=jnp.float16)
    rhs_f32 = jnp.asarray(rhs_np, dtype=jnp.float32)

    res_b1 = la.solve_sparse_triangular(
        analysis, vals_f16, rhs_f16, accumulation_dtype=jnp.float32
    )
    res_b2 = la.solve_sparse_triangular(
        analysis, vals_f16, rhs_f32, accumulation_dtype=jnp.float32
    )
    assert bool(res_b1.success) and bool(res_b2.success)
    assert res_b1.value.dtype == jnp.dtype(jnp.float16)
    assert res_b2.value.dtype == jnp.dtype(jnp.float32)

    lower_f16_as_f64 = lower_np.astype(np.float16).astype(np.float64)
    expected_b2 = np.linalg.solve(
        lower_f16_as_f64, rhs_np.astype(np.float32).astype(np.float64)
    )
    np.testing.assert_allclose(
        np.asarray(res_b2.value), expected_b2, rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(res_b1.value, dtype=np.float64),
        expected_b2,
        rtol=2e-3,
        atol=2e-3,
    )

    weights_f32 = jnp.asarray(weights_np, dtype=jnp.float32)

    @jax.jit
    def loss_b(v: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.vdot(
            weights_f32,
            la.solve_sparse_triangular(
                analysis, v, b, accumulation_dtype=jnp.float32
            ).value,
        )

    gv_b, gb_b = jax.grad(loss_b, argnums=(0, 1))(vals_f16, rhs_f32)
    assert gv_b.dtype == jnp.dtype(jnp.float16)
    assert gb_b.dtype == jnp.dtype(jnp.float32)
    assert bool(jnp.all(jnp.isfinite(gv_b)))
    assert bool(jnp.all(jnp.isfinite(gb_b)))
    expected_gb_b = np.linalg.solve(lower_f16_as_f64.T, weights_np)
    np.testing.assert_allclose(np.asarray(gb_b), expected_gb_b, rtol=1e-5, atol=1e-5)


def test_solve_sparse_triangular_validation_empty_matrix_and_accum_tolerance() -> None:
    # 1. Sub-float32 accumulation_dtype is rejected.
    unit_storage = la.SparseStorage(
        jnp.asarray([1.0], dtype=jnp.float16),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([0, 1], dtype=jnp.int32),
        shape=(1, 1),
    )
    unit_analysis = la.analyze_sparse_triangular(
        unit_storage, triangle="lower", unit_diagonal=False
    )
    rhs_f16 = jnp.asarray([2.0], dtype=jnp.float16)
    for narrow_accum in ("float16", "bfloat16", "float8_e4m3fn"):
        with pytest.raises(ValueError, match="requires float32 or wider"):
            la.solve_sparse_triangular(
                unit_analysis,
                unit_storage.values,
                rhs_f16,
                accumulation_dtype=narrow_accum,
            )

    # 2. |diag| is compared against pivot_tolerance in accum_real_dtype (float32),
    # not rounded into float16 where both 0.9999 and 1.0001 round to 1.0.
    ok_res = la.solve_sparse_triangular(
        unit_analysis,
        unit_storage.values,
        rhs_f16,
        pivot_tolerance=0.9999,
    )
    assert int(ok_res.status) == int(la.SparseTriangularStatus.SUCCESS)
    np.testing.assert_allclose(np.asarray(ok_res.value, dtype=np.float64), [2.0])

    zero_pivot_res = la.solve_sparse_triangular(
        unit_analysis,
        unit_storage.values,
        rhs_f16,
        pivot_tolerance=1.0001,
    )
    assert int(zero_pivot_res.status) == int(la.SparseTriangularStatus.ZERO_PIVOT)

    # 3. 0x0 empty triangular system succeeds cleanly for vector and matrix RHS.
    for dtype in (jnp.float16, jnp.float32, jnp.float64):
        empty_storage = la.SparseStorage(
            jnp.zeros((0,), dtype=dtype),
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            shape=(0, 0),
        )
        empty_analysis = la.analyze_sparse_triangular(
            empty_storage, triangle="lower", unit_diagonal=False
        )
        vec_res = la.solve_sparse_triangular(
            empty_analysis,
            empty_storage.values,
            jnp.zeros((0,), dtype=dtype),
        )
        mat_res = la.solve_sparse_triangular(
            empty_analysis,
            empty_storage.values,
            jnp.zeros((0, 2), dtype=dtype),
        )
        assert int(vec_res.status) == int(la.SparseTriangularStatus.SUCCESS)
        assert int(mat_res.status) == int(la.SparseTriangularStatus.SUCCESS)
        assert vec_res.value.shape == (0,)
        assert mat_res.value.shape == (0, 2)
        assert vec_res.value.dtype == jnp.dtype(dtype)
        assert mat_res.value.dtype == jnp.dtype(dtype)
        assert bool(vec_res.diagnostics.finite)
        assert bool(jnp.isinf(vec_res.diagnostics.minimum_pivot))


# ---------------------------------------------------------------------------
# 6. FGMRES / GMRES compressed basis (krylov_dtype) regression under strict_jax
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("krylov_dtype", ("float32", "float16"))
@pytest.mark.parametrize("method_kind", ("gmres", "fgmres"))
@pytest.mark.parametrize("use_preconditioner", (False, True), ids=["unprec", "precond"])
def test_fgmres_compressed_basis_converges_under_strict_jax(
    krylov_dtype: la.PrecisionDType,
    method_kind: str,
    use_preconditioner: bool,
) -> None:
    operator, dense_np = _grid_sparse_operator(6, kind="convection-diffusion")
    n = operator.source.size
    rhs, rhs_np = _make_rhs(n, complex_valued=False, seed=505)
    expected = np.linalg.solve(dense_np, rhs_np)

    # Small restart forces multiple finish_cycle basis reconstructions where the
    # compressed update_basis must promote cleanly to float64 under strict_jax.
    method: la.AbstractLinearMethod = (
        la.GMRES(restart=8) if method_kind == "gmres" else la.FGMRES(restart=8)
    )
    preconditioning = (
        la.PreconditioningPolicy(la.ILUPreconditionerBuilder(0))
        if use_preconditioner
        else None
    )
    precision = la.MixedPrecisionPolicy(
        krylov_dtype=krylov_dtype,
        preconditioner_dtype=krylov_dtype if use_preconditioner else None,
    )
    policy = la.LinearSolvePolicy(
        method,
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=160),
        preconditioning=preconditioning,
        precision=precision,
    )
    prepared = la.prepare(la.LinearSystem(operator), policy)
    result = eqx.filter_jit(la.solve)(prepared, rhs)

    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    assert bool(result.diagnostics.converged)
    assert result.value.dtype == jnp.dtype(jnp.float64)
    rel_res = float(
        np.linalg.norm(dense_np @ np.asarray(result.value) - rhs_np)
        / np.linalg.norm(rhs_np)
    )
    assert rel_res <= 1e-10
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=1e-8, atol=1e-9)

    effective = result.provenance.effective_precision
    assert effective is not None
    assert effective.krylov_dtype == krylov_dtype
    assert effective.operator_dtype == "float64"
    assert effective.residual_dtype == "float64"
