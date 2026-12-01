#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bounded two-sided diagonal equilibration for linear systems.

Equilibration maps ``A x = b`` to ``(D_L A D_R) y = D_L b`` with ``x = D_R y``.
Sparse operators run Ruiz and symmetric-Ruiz scaling directly in ``O(nnz)``
without dense materialization, and structure-preserving equilibration scales
dense and sparse coefficients in place while preserving congruence properties
and transforming declared nullspaces.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._dtype_names import accumulation_dtype_for, canonical_dtype
from .._fingerprint import canonical_fingerprint
from .._model import register_artifact_value
from .._strict import StrictModule
from ..typing import checked, parse
from ._assembly import assemble_diagonal
from ._certificates import KernelCertificate
from ._materialization import MaterializationPolicy, materialize
from ._operators import AbstractLinearOperator, DenseLinearOperator
from ._problems import LinearSystem
from ._properties import OperatorProperties, PropertyEvidence
from ._spaces import _coordinate_dtype, _has_diagonal_pairing
from ._sparse_contract import AbstractSparseLinearOperator, SparseStorage
from ._structured_operators import TwoSidedScaledLinearOperator
from ._subspaces import LinearSubspace, NullspacePolicy


EquilibrationMode: TypeAlias = Literal[
    "none", "ruiz", "symmetric-ruiz", "symmetric-jacobi", "explicit"
]
type _RuizState = tuple[Array, Array, Array, Array, Array, Array]


def _real_dtype(dtype: np.dtype, /) -> np.dtype:
    return np.dtype(jnp.finfo(dtype).dtype)


def _scale_bounds(
    policy: EquilibrationPolicy,
    storage_real_dtype: np.dtype,
    work_real_dtype: np.dtype,
    /,
) -> tuple[Array, Array]:
    finfo = jnp.finfo(storage_real_dtype)
    min_val = max(policy.minimum_scale, float(finfo.tiny))
    max_val = min(policy.maximum_scale, float(finfo.max))
    if max_val < min_val:
        max_val = min_val
    return (
        jnp.asarray(min_val, dtype=work_real_dtype),
        jnp.asarray(max_val, dtype=work_real_dtype),
    )


def _transform_id(problem: LinearSystem, policy: EquilibrationPolicy, /) -> str:
    return canonical_fingerprint(
        {
            "kind": "diagonal-system-transform",
            "problem": problem.problem_id,
            "operator": problem.operator.operator_id,
            "mode": policy.mode,
            "max_steps": policy.max_steps,
            "tolerance": policy.tolerance,
            "minimum_scale": policy.minimum_scale,
            "maximum_scale": policy.maximum_scale,
        }
    )


def _validated_real(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    return float(value)


@final
class EquilibrationPolicy(StrictModule):
    """Bounded two-sided diagonal equilibration policy.

    Stays role-neutral (not ``NonTrainableState``) so explicit ``left_scale``
    and ``right_scale`` dynamic array leaves remain visible to parameter
    partitioning when supplied.
    """

    mode: EquilibrationMode = eqx.field(static=True)
    max_steps: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    minimum_scale: float = eqx.field(static=True)
    maximum_scale: float = eqx.field(static=True)
    diagnose_condition: bool = eqx.field(static=True)
    materialization: MaterializationPolicy
    left_scale: Array | None
    right_scale: Array | None

    @checked
    def __init__(
        self,
        mode: EquilibrationMode = "none",
        *,
        max_steps: int = 8,
        tolerance: float = 1e-2,
        minimum_scale: float = 1e-12,
        maximum_scale: float = 1e12,
        diagnose_condition: bool = False,
        materialization: MaterializationPolicy | None = None,
        left_scale: ArrayLike | None = None,
        right_scale: ArrayLike | None = None,
    ) -> None:
        mode_ = parse(mode, EquilibrationMode, "mode")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise TypeError("max_steps must be an int.")
        if max_steps < 1:
            raise ValueError("max_steps must be positive.")
        if type(diagnose_condition) is not bool:
            raise TypeError("diagnose_condition must be a bool.")
        tolerance_ = _validated_real(tolerance, "tolerance")
        minimum = _validated_real(minimum_scale, "minimum_scale")
        maximum = _validated_real(maximum_scale, "maximum_scale")
        if not math.isfinite(tolerance_) or tolerance_ <= 0.0:
            raise ValueError("tolerance must be finite and positive.")
        if (
            not math.isfinite(minimum)
            or not math.isfinite(maximum)
            or minimum <= 0.0
            or maximum < minimum
        ):
            raise ValueError("Scale bounds must be finite, positive, and ordered.")
        materialization_ = (
            MaterializationPolicy() if materialization is None else materialization
        )
        if mode_ == "explicit":
            if left_scale is None or right_scale is None:
                raise ValueError("Explicit equilibration requires both scaling arrays.")
            left: Array | None = jnp.asarray(left_scale)
            right: Array | None = jnp.asarray(right_scale)
        else:
            if left_scale is not None or right_scale is not None:
                raise ValueError("Scaling arrays are only valid for explicit mode.")
            left = right = None
        self.mode = mode_
        self.max_steps = max_steps
        self.tolerance = tolerance_
        self.minimum_scale = minimum
        self.maximum_scale = maximum
        self.diagnose_condition = diagnose_condition
        self.materialization = materialization_
        self.left_scale = left
        self.right_scale = right


register_artifact_value(
    "phydrax.linalg.policy:EquilibrationPolicy",
    EquilibrationPolicy,
)


@final
class DiagonalSystemTransform(StrictModule):
    """Auditable map between original and diagonally transformed coordinates."""

    left_scale: Array
    right_scale: Array
    converged: Array
    steps: Array
    row_spread: Array
    column_spread: Array
    mode: EquilibrationMode = eqx.field(static=True)
    transform_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        left_scale: ArrayLike,
        right_scale: ArrayLike,
        converged: ArrayLike,
        steps: ArrayLike,
        row_spread: ArrayLike,
        column_spread: ArrayLike,
        mode: EquilibrationMode,
        transform_id: str,
    ) -> None:
        if not isinstance(transform_id, str):
            raise TypeError("transform_id must be a str.")
        if not transform_id:
            raise ValueError("transform_id must be non-empty.")
        self.left_scale = jnp.asarray(left_scale)
        self.right_scale = jnp.asarray(right_scale)
        self.converged = jnp.asarray(converged, dtype=jnp.bool_)
        self.steps = jnp.asarray(steps, dtype=jnp.int32)
        self.row_spread = jnp.asarray(row_spread)
        self.column_spread = jnp.asarray(column_spread)
        self.mode = parse(mode, EquilibrationMode, "mode")
        self.transform_id = transform_id


@checked
def equilibration_requires_materialization(
    operator: AbstractLinearOperator,
    policy: EquilibrationPolicy,
    /,
) -> bool:
    """Return whether equilibration requires dense materialization of ``operator``."""
    if policy.diagnose_condition:
        return True
    match policy.mode:
        case "ruiz" | "symmetric-ruiz":
            return not isinstance(
                operator,
                (AbstractSparseLinearOperator, DenseLinearOperator),
            )
        case "none" | "symmetric-jacobi" | "explicit":
            return False
        case _:
            assert_never(policy.mode)


@checked
def equilibration_materialization_bytes(
    operator: AbstractLinearOperator,
    policy: EquilibrationPolicy,
    /,
) -> int:
    """Return dense materialization bytes required for equilibrating ``operator``."""
    if not equilibration_requires_materialization(operator, policy):
        return 0
    dtype = _coordinate_dtype(operator.target)
    return operator.target.size * operator.source.size * dtype.itemsize


@checked
def equilibration_storage_bytes(
    problem: LinearSystem,
    policy: EquilibrationPolicy,
    /,
) -> int:
    """Return persistent diagonal-transform storage bytes for ``problem``."""
    if policy.mode == "none":
        return 0
    dtype = _coordinate_dtype(problem.operator.source)
    return (problem.operator.target.size + problem.operator.source.size) * dtype.itemsize


def _validate_explicit_scales(
    operator: AbstractLinearOperator,
    policy: EquilibrationPolicy,
    dtype: np.dtype,
    /,
) -> None:
    left_scale = policy.left_scale
    right_scale = policy.right_scale
    if left_scale is None or right_scale is None:
        raise ValueError("Explicit equilibration requires both scaling arrays.")
    n = operator.source.size
    if left_scale.shape != (n,) or right_scale.shape != (n,):
        raise ValueError("Explicit equilibration scales must match the system dimension.")
    if np.dtype(left_scale.dtype) != dtype or np.dtype(right_scale.dtype) != dtype:
        raise TypeError("Explicit equilibration dtype must match system coordinates.")


def _validate_symmetric_mode(
    operator: AbstractLinearOperator,
    mode: Literal["symmetric-jacobi", "symmetric-ruiz"],
    dtype: np.dtype,
    /,
) -> None:
    label = "Symmetric-Jacobi" if mode == "symmetric-jacobi" else "Symmetric-Ruiz"
    if mode == "symmetric-jacobi" and not operator.capabilities.diagonal_assembly:
        raise ValueError(
            "Symmetric-Jacobi equilibration requires exact diagonal assembly capability."
        )
    if np.issubdtype(dtype, np.complexfloating):
        raise ValueError(f"{label} equilibration requires real coordinate dtypes.")
    if not _has_diagonal_pairing(operator.source):
        raise ValueError(
            f"{label} equilibration requires a square diagonal-pairing endomorphism."
        )


def _validate_materialization_budget(
    operator: AbstractLinearOperator,
    policy: EquilibrationPolicy,
    dtype: np.dtype,
    /,
) -> None:
    if not equilibration_requires_materialization(operator, policy):
        return
    n = operator.source.size
    entries = n * n
    mat_bytes = entries * dtype.itemsize
    materialization = policy.materialization
    if entries > materialization.max_entries:
        raise ValueError("Equilibration matrix exceeds max_entries.")
    if mat_bytes > materialization.max_bytes:
        raise ValueError("Equilibration matrix exceeds max_bytes.")
    if not operator.capabilities.materialize:
        raise ValueError("Automatic equilibration requires materialization capability.")


@checked
def validate_equilibration(
    problem: LinearSystem,
    policy: EquilibrationPolicy,
    /,
) -> None:
    """Validate problem compatibility, mode requirements, and materialization limits."""
    operator = problem.operator
    if operator.batch_shape or not operator.source.compatible(operator.target):
        raise ValueError("Equilibration requires an unbatched operator endomorphism.")
    dtype = _coordinate_dtype(operator.source)
    if _coordinate_dtype(operator.target) != dtype:
        raise TypeError("Source and target coordinate dtypes must match.")

    match policy.mode:
        case "none" | "ruiz":
            pass
        case "explicit":
            _validate_explicit_scales(operator, policy, dtype)
        case "symmetric-jacobi" | "symmetric-ruiz":
            _validate_symmetric_mode(operator, policy.mode, dtype)
        case _:
            assert_never(policy.mode)

    _validate_materialization_budget(operator, policy, dtype)


@checked
def placeholder_transform(
    problem: LinearSystem,
    policy: EquilibrationPolicy,
    /,
) -> DiagonalSystemTransform:
    """Build an identity transform matching ``problem`` for coefficient-free planning."""
    n = problem.operator.source.size
    dtype = _coordinate_dtype(problem.operator.source)
    real_dtype = _real_dtype(dtype)
    one = jnp.ones((n,), dtype=dtype)
    return DiagonalSystemTransform(
        left_scale=one,
        right_scale=one,
        converged=jnp.asarray(True, dtype=jnp.bool_),
        steps=jnp.asarray(0, dtype=jnp.int32),
        row_spread=jnp.asarray(1.0, dtype=real_dtype),
        column_spread=jnp.asarray(1.0, dtype=real_dtype),
        mode=policy.mode,
        transform_id=_transform_id(problem, policy),
    )


def _spreads_from_norms(
    row_norm: Array,
    column_norm: Array,
    real_dtype: np.dtype,
    /,
) -> tuple[Array, Array]:
    if row_norm.size == 0 or column_norm.size == 0:
        one = jnp.asarray(1.0, dtype=real_dtype)
        return one, one
    tiny = jnp.asarray(jnp.finfo(real_dtype).tiny, dtype=real_dtype)
    row_spread = jnp.max(row_norm) / jnp.maximum(jnp.min(row_norm), tiny)
    column_spread = jnp.max(column_norm) / jnp.maximum(jnp.min(column_norm), tiny)
    return row_spread, column_spread


def _matrix_spreads(matrix: Array, /) -> tuple[Array, Array]:
    real_dtype = matrix.real.dtype
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        one = jnp.asarray(1.0, dtype=real_dtype)
        return one, one
    magnitudes = jnp.abs(matrix)
    return _spreads_from_norms(
        jnp.max(magnitudes, axis=1),
        jnp.max(magnitudes, axis=0),
        real_dtype,
    )


def _condition_pair(
    matrix: Array,
    left_scale: Array,
    right_scale: Array,
    real_dtype: np.dtype,
    /,
) -> tuple[Array, Array]:
    # The equilibration substrate owns optional dense condition diagnostics
    # (explicitly gated by diagnose_condition=True and MaterializationPolicy) so
    # pre- and post-scaling conditioning is evaluated in LAPACK-supported working
    # precision without mutating the operator's storage dtype.
    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        nan = jnp.asarray(jnp.nan, dtype=real_dtype)
        return nan, nan
    work_dtype = canonical_dtype(accumulation_dtype_for(matrix.dtype))
    work_matrix = matrix.astype(work_dtype)
    work_left = left_scale.astype(work_dtype)
    work_right = right_scale.astype(work_dtype)
    condition_before = jnp.linalg.cond(work_matrix).astype(real_dtype)
    transformed = work_left[:, None] * work_matrix * work_right[None, :]
    condition_after = jnp.linalg.cond(transformed).astype(real_dtype)
    return condition_before, condition_after


def _inverse_sqrt_step(magnitude: Array, /) -> Array:
    zeros = jnp.zeros_like(magnitude)
    ones = jnp.ones_like(magnitude)
    nan = jnp.asarray(jnp.nan, dtype=magnitude.dtype)
    finite = jnp.isfinite(magnitude)
    positive = finite & (magnitude > zeros)
    safe = jnp.where(positive, magnitude, ones)
    return jnp.where(finite, jnp.where(positive, jax.lax.rsqrt(safe), ones), nan)


def _ruiz_step_factors(
    row_norm: Array,
    col_norm: Array,
    *,
    symmetric: bool,
) -> tuple[Array, Array]:
    if symmetric:
        sym_norm = jnp.maximum(row_norm, col_norm)
        step = _inverse_sqrt_step(sym_norm)
        return step, step
    return _inverse_sqrt_step(row_norm), _inverse_sqrt_step(col_norm)


def _ruiz_converged(
    row_after: Array,
    col_after: Array,
    *,
    tiny: Array,
    tol: Array,
) -> Array:
    positive = jnp.concatenate((row_after, col_after))
    floor = jnp.full_like(positive, tiny)
    error = jnp.max(jnp.abs(jnp.log(jnp.maximum(positive, floor))))
    return error <= tol


def _dense_ruiz_equilibrate(
    matrix: Array,
    policy: EquilibrationPolicy,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    n = matrix.shape[0]
    dtype = matrix.dtype
    real_dtype = matrix.real.dtype
    if n == 0:
        one = jnp.ones((0,), dtype=dtype)
        spread = jnp.asarray(1.0, dtype=real_dtype)
        return (
            one,
            one,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(0, dtype=jnp.int32),
            spread,
            spread,
        )

    work_real_dtype = _real_dtype(canonical_dtype(accumulation_dtype_for(dtype)))
    abs_matrix = jnp.abs(matrix).astype(work_real_dtype)
    row_init = jnp.max(abs_matrix, axis=1)
    col_init = jnp.max(abs_matrix, axis=0)
    min_scale, max_scale = _scale_bounds(policy, real_dtype, work_real_dtype)
    tiny = jnp.asarray(jnp.finfo(work_real_dtype).tiny, dtype=work_real_dtype)
    tol = jnp.asarray(policy.tolerance, dtype=work_real_dtype)
    symmetric = policy.mode == "symmetric-ruiz"

    def step(_: Array, state: _RuizState) -> _RuizState:
        left_, right_, row_norm, col_norm, converged_, steps_ = state
        left_step, right_step = _ruiz_step_factors(
            row_norm, col_norm, symmetric=symmetric
        )
        active = ~converged_
        active_vec = jnp.broadcast_to(active, left_.shape)
        candidate_left = jnp.where(
            active_vec,
            jnp.clip(left_ * left_step, min_scale, max_scale),
            left_,
        )
        candidate_right = jnp.where(
            active_vec,
            jnp.clip(right_ * right_step, min_scale, max_scale),
            right_,
        )
        scaled_abs = candidate_left[:, None] * abs_matrix * candidate_right[None, :]
        row_after = jnp.max(scaled_abs, axis=1)
        col_after = jnp.max(scaled_abs, axis=0)
        converged_after = converged_ | _ruiz_converged(
            row_after, col_after, tiny=tiny, tol=tol
        )
        return (
            candidate_left,
            candidate_right,
            row_after,
            col_after,
            converged_after,
            steps_ + active.astype(jnp.int32),
        )

    init_state: _RuizState = (
        jnp.ones((n,), dtype=work_real_dtype),
        jnp.ones((n,), dtype=work_real_dtype),
        row_init,
        col_init,
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.asarray(0, dtype=jnp.int32),
    )
    left, right, final_row, final_col, converged, steps = jax.lax.fori_loop(
        0, policy.max_steps, step, init_state
    )
    row_spread, col_spread = _spreads_from_norms(final_row, final_col, work_real_dtype)
    return (
        left.astype(dtype),
        right.astype(dtype),
        converged,
        steps,
        row_spread.astype(real_dtype),
        col_spread.astype(real_dtype),
    )


def _csr_entries(storage: SparseStorage, /) -> tuple[Array, Array, Array]:
    if storage.batch_shape:
        raise ValueError("Sparse equilibration requires an unbatched sparse operator.")
    raw = jnp.searchsorted(
        storage.indptr,
        jnp.arange(storage.nnz, dtype=storage.indptr.dtype),
        side="right",
    )
    rows = raw - jnp.asarray(1, dtype=raw.dtype)
    return rows, storage.indices, storage.values


def _coalesce_traced_edges(
    rows: Array,
    cols: Array,
    values: Array,
    valid: Array,
    /,
) -> tuple[Array, Array, Array]:
    idx_dtype = (
        rows.dtype if rows.dtype == cols.dtype else np.result_type(rows.dtype, cols.dtype)
    )
    zero_idx = jnp.zeros((), dtype=idx_dtype)
    zero_val = jnp.zeros((), dtype=values.dtype)
    safe_rows = jnp.where(valid, rows.astype(idx_dtype), zero_idx)
    safe_cols = jnp.where(valid, cols.astype(idx_dtype), zero_idx)
    safe_vals = jnp.where(valid, values, zero_val)
    edge_count = safe_vals.size
    if edge_count == 0:
        return safe_rows, safe_cols, safe_vals
    order = jnp.lexsort((safe_cols, safe_rows))
    sorted_rows = safe_rows[order]
    sorted_cols = safe_cols[order]
    sorted_vals = safe_vals[order]
    is_new = jnp.concatenate(
        (
            jnp.ones((1,), dtype=jnp.bool_),
            (sorted_rows[1:] != sorted_rows[:-1]) | (sorted_cols[1:] != sorted_cols[:-1]),
        )
    )
    seg_ids = jnp.cumsum(is_new, dtype=jnp.int32) - jnp.asarray(1, dtype=jnp.int32)
    coalesced_vals = jax.ops.segment_sum(sorted_vals, seg_ids, num_segments=edge_count)
    target_slot = jnp.where(is_new, seg_ids, jnp.asarray(edge_count, dtype=seg_ids.dtype))
    coalesced_rows = (
        jnp.zeros((edge_count,), dtype=idx_dtype)
        .at[target_slot]
        .set(sorted_rows, mode="drop")
    )
    coalesced_cols = (
        jnp.zeros((edge_count,), dtype=idx_dtype)
        .at[target_slot]
        .set(sorted_cols, mode="drop")
    )
    return coalesced_rows, coalesced_cols, coalesced_vals


def _sparse_entries(
    operator: AbstractSparseLinearOperator,
    /,
) -> tuple[Array, Array, Array]:
    from ..sparse._linear import SparseCoordinateOperator, SparseLinearMap
    from ..sparse._relation import _relation_traced

    if (
        isinstance(operator, (SparseCoordinateOperator, SparseLinearMap))
        and not (
            isinstance(operator, SparseCoordinateOperator)
            and operator._storage_plan is not None
        )
        and _relation_traced(operator.relation)
    ):
        edge, coefficients = operator._edge_form()
        return _coalesce_traced_edges(
            edge.target_indices,
            edge.source_indices,
            coefficients,
            edge.valid,
        )
    return _csr_entries(operator.sparse_storage())


def _segment_inf_norm(
    magnitudes: Array,
    indices: Array,
    size: int,
    real_dtype: np.dtype,
    /,
) -> Array:
    raw = jax.ops.segment_max(magnitudes, indices, num_segments=size)
    return jnp.maximum(raw, jnp.zeros((size,), dtype=real_dtype))


def _sparse_ruiz_equilibrate(
    operator: AbstractSparseLinearOperator,
    policy: EquilibrationPolicy,
    /,
    *,
    dtype: np.dtype,
    real_dtype: np.dtype,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    n = operator.source.size
    if n == 0:
        one = jnp.ones((0,), dtype=dtype)
        spread = jnp.asarray(1.0, dtype=real_dtype)
        return (
            one,
            one,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(0, dtype=jnp.int32),
            spread,
            spread,
        )

    work_real_dtype = _real_dtype(canonical_dtype(accumulation_dtype_for(dtype)))
    rows, cols, values = _sparse_entries(operator)
    abs_values = jnp.abs(values).astype(work_real_dtype)
    row_init = _segment_inf_norm(abs_values, rows, n, work_real_dtype)
    col_init = _segment_inf_norm(abs_values, cols, n, work_real_dtype)
    min_scale, max_scale = _scale_bounds(policy, real_dtype, work_real_dtype)
    tiny = jnp.asarray(jnp.finfo(work_real_dtype).tiny, dtype=work_real_dtype)
    tol = jnp.asarray(policy.tolerance, dtype=work_real_dtype)
    symmetric = policy.mode == "symmetric-ruiz"

    def step(_: Array, state: _RuizState) -> _RuizState:
        left_, right_, row_norm, col_norm, converged_, steps_ = state
        left_step, right_step = _ruiz_step_factors(
            row_norm, col_norm, symmetric=symmetric
        )
        active = ~converged_
        active_vec = jnp.broadcast_to(active, left_.shape)
        candidate_left = jnp.where(
            active_vec,
            jnp.clip(left_ * left_step, min_scale, max_scale),
            left_,
        )
        candidate_right = jnp.where(
            active_vec,
            jnp.clip(right_ * right_step, min_scale, max_scale),
            right_,
        )
        scaled_abs = candidate_left[rows] * abs_values * candidate_right[cols]
        row_after = _segment_inf_norm(scaled_abs, rows, n, work_real_dtype)
        col_after = _segment_inf_norm(scaled_abs, cols, n, work_real_dtype)
        converged_after = converged_ | _ruiz_converged(
            row_after, col_after, tiny=tiny, tol=tol
        )
        return (
            candidate_left,
            candidate_right,
            row_after,
            col_after,
            converged_after,
            steps_ + active.astype(jnp.int32),
        )

    init_state: _RuizState = (
        jnp.ones((n,), dtype=work_real_dtype),
        jnp.ones((n,), dtype=work_real_dtype),
        row_init,
        col_init,
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.asarray(0, dtype=jnp.int32),
    )
    left, right, final_row, final_col, converged, steps = jax.lax.fori_loop(
        0, policy.max_steps, step, init_state
    )
    row_spread, col_spread = _spreads_from_norms(final_row, final_col, work_real_dtype)
    return (
        left.astype(dtype),
        right.astype(dtype),
        converged,
        steps,
        row_spread.astype(real_dtype),
        col_spread.astype(real_dtype),
    )


def _symmetric_jacobi_transform(
    problem: LinearSystem,
    policy: EquilibrationPolicy,
    /,
) -> tuple[DiagonalSystemTransform, Array, Array]:
    dtype = _coordinate_dtype(problem.operator.source)
    real_dtype = _real_dtype(dtype)
    work_dtype = canonical_dtype(accumulation_dtype_for(dtype))
    work_real_dtype = _real_dtype(work_dtype)
    diagonal = assemble_diagonal(problem.operator)
    magnitude = jnp.abs(diagonal).astype(work_real_dtype)
    raw = _inverse_sqrt_step(magnitude)
    min_scale, max_scale = _scale_bounds(policy, real_dtype, work_real_dtype)
    scale = jnp.clip(raw, min_scale, max_scale).astype(dtype)
    converged = jnp.all(jnp.isfinite(diagonal))
    nan = jnp.asarray(jnp.nan, dtype=real_dtype)
    if policy.diagnose_condition:
        matrix = materialize(problem.operator, policy.materialization)
        work_scale = scale.astype(work_dtype)
        scaled = work_scale[:, None] * matrix.astype(work_dtype) * work_scale[None, :]
        row_spread_w, column_spread_w = _matrix_spreads(scaled)
        row_spread = row_spread_w.astype(real_dtype)
        column_spread = column_spread_w.astype(real_dtype)
        condition_before, condition_after = _condition_pair(
            matrix, scale, scale, real_dtype
        )
    else:
        row_spread = column_spread = nan
        condition_before = condition_after = nan
    transform = DiagonalSystemTransform(
        left_scale=scale,
        right_scale=scale,
        converged=converged,
        steps=jnp.asarray(1, dtype=jnp.int32),
        row_spread=row_spread,
        column_spread=column_spread,
        mode=policy.mode,
        transform_id=_transform_id(problem, policy),
    )
    return transform, condition_before, condition_after


def _explicit_transform(
    problem: LinearSystem,
    policy: EquilibrationPolicy,
    /,
) -> tuple[DiagonalSystemTransform, Array, Array]:
    n = problem.operator.source.size
    dtype = _coordinate_dtype(problem.operator.source)
    real_dtype = _real_dtype(dtype)
    work_dtype = canonical_dtype(accumulation_dtype_for(dtype))
    zero_real = jnp.asarray(0, dtype=real_dtype)
    nan = jnp.asarray(jnp.nan, dtype=real_dtype)
    left = jnp.asarray(policy.left_scale, dtype=dtype)
    right = jnp.asarray(policy.right_scale, dtype=dtype)
    coefficients = jnp.concatenate((left, right))
    coefficients = eqx.error_if(
        coefficients,
        jnp.any(~jnp.isfinite(coefficients))
        | jnp.any(jnp.real(coefficients) <= zero_real)
        | jnp.any(jnp.imag(coefficients) != zero_real),
        "Explicit equilibration scales must be finite and positive real values.",
    )
    left_out = coefficients[:n]
    right_out = coefficients[n:]
    if policy.diagnose_condition:
        matrix = materialize(problem.operator, policy.materialization)
        scaled = (
            left_out.astype(work_dtype)[:, None]
            * matrix.astype(work_dtype)
            * right_out.astype(work_dtype)[None, :]
        )
        row_spread_w, column_spread_w = _matrix_spreads(scaled)
        row_spread = row_spread_w.astype(real_dtype)
        column_spread = column_spread_w.astype(real_dtype)
        condition_before, condition_after = _condition_pair(
            matrix, left_out, right_out, real_dtype
        )
    else:
        row_spread = column_spread = nan
        condition_before = condition_after = nan
    transform = DiagonalSystemTransform(
        left_scale=left_out,
        right_scale=right_out,
        converged=jnp.asarray(True, dtype=jnp.bool_),
        steps=jnp.asarray(0, dtype=jnp.int32),
        row_spread=row_spread,
        column_spread=column_spread,
        mode=policy.mode,
        transform_id=_transform_id(problem, policy),
    )
    return transform, condition_before, condition_after


def _ruiz_transform(
    problem: LinearSystem,
    policy: EquilibrationPolicy,
    /,
) -> tuple[DiagonalSystemTransform, Array, Array]:
    operator = problem.operator
    dtype = _coordinate_dtype(operator.source)
    real_dtype = _real_dtype(dtype)
    nan = jnp.asarray(jnp.nan, dtype=real_dtype)

    matrix: Array | None = None
    if isinstance(operator, AbstractSparseLinearOperator):
        left, right, converged, steps, row_spread, column_spread = (
            _sparse_ruiz_equilibrate(operator, policy, dtype=dtype, real_dtype=real_dtype)
        )
    elif isinstance(operator, DenseLinearOperator):
        matrix = operator.matrix
        left, right, converged, steps, row_spread, column_spread = (
            _dense_ruiz_equilibrate(matrix, policy)
        )
    else:
        matrix = materialize(operator, policy.materialization)
        left, right, converged, steps, row_spread, column_spread = (
            _dense_ruiz_equilibrate(matrix, policy)
        )

    if policy.diagnose_condition:
        diag_matrix = (
            materialize(operator, policy.materialization)
            if matrix is None or isinstance(operator, DenseLinearOperator)
            else matrix
        )
        condition_before, condition_after = _condition_pair(
            diag_matrix, left, right, real_dtype
        )
    else:
        condition_before = condition_after = nan

    transform = DiagonalSystemTransform(
        left_scale=left,
        right_scale=right,
        converged=converged,
        steps=steps,
        row_spread=row_spread,
        column_spread=column_spread,
        mode=policy.mode,
        transform_id=_transform_id(problem, policy),
    )
    return transform, condition_before, condition_after


@checked
def build_transform(
    problem: LinearSystem,
    policy: EquilibrationPolicy,
    /,
) -> tuple[DiagonalSystemTransform, Array, Array]:
    """Compute diagonal equilibration scales and optional condition diagnostics.

    Returns ``(transform, condition_before, condition_after)``. Condition
    numbers are computed only when ``policy.diagnose_condition`` is ``True``;
    otherwise both are ``nan``.
    """
    validate_equilibration(problem, policy)
    n = problem.operator.source.size
    dtype = _coordinate_dtype(problem.operator.source)
    real_dtype = _real_dtype(dtype)
    nan = jnp.asarray(jnp.nan, dtype=real_dtype)

    match policy.mode:
        case "none":
            one = jnp.ones((n,), dtype=dtype)
            transform = DiagonalSystemTransform(
                left_scale=one,
                right_scale=one,
                converged=jnp.asarray(True, dtype=jnp.bool_),
                steps=jnp.asarray(0, dtype=jnp.int32),
                row_spread=jnp.asarray(1.0, dtype=real_dtype),
                column_spread=jnp.asarray(1.0, dtype=real_dtype),
                mode=policy.mode,
                transform_id=_transform_id(problem, policy),
            )
            if policy.diagnose_condition:
                matrix = materialize(problem.operator, policy.materialization)
                cond_before, cond_after = _condition_pair(matrix, one, one, real_dtype)
            else:
                cond_before = cond_after = nan
            return transform, cond_before, cond_after
        case "explicit":
            return _explicit_transform(problem, policy)
        case "symmetric-jacobi":
            return _symmetric_jacobi_transform(problem, policy)
        case "ruiz" | "symmetric-ruiz":
            return _ruiz_transform(problem, policy)
        case _:
            assert_never(policy.mode)


def _equilibrated_properties(
    operator: AbstractLinearOperator,
    /,
    *,
    congruence: bool,
) -> OperatorProperties:
    preserves_diagonal = operator.source.compatible(
        operator.target
    ) and operator.properties.certifies("diagonal")
    preserves_triangular = operator.source.compatible(
        operator.target
    ) and operator.properties.certifies("triangular")
    preserves_blocks = operator.properties.certifies("block_diagonal")
    rank = operator.properties.rank if operator.properties.certifies("rank") else None
    self_adjoint = congruence and operator.properties.certifies("self_adjoint")
    positive_definite = congruence and operator.properties.certifies("positive_definite")
    positive_semidefinite = congruence and operator.properties.certifies(
        "positive_semidefinite"
    )
    claims: dict[str, bool | int | None] = {
        "diagonal": preserves_diagonal,
        "triangular": preserves_triangular,
        "self_adjoint": self_adjoint,
        "positive_definite": positive_definite,
        "positive_semidefinite": positive_semidefinite,
        "block_diagonal": preserves_blocks,
        "rank": rank,
    }
    evidence: dict[str, PropertyEvidence] = {
        name: "transformed"
        for name, value in claims.items()
        if value is not False and value is not None
    }
    return OperatorProperties(
        diagonal=preserves_diagonal,
        triangular=preserves_triangular,
        self_adjoint=self_adjoint,
        positive_definite=positive_definite,
        positive_semidefinite=positive_semidefinite,
        block_diagonal=preserves_blocks,
        rank=rank,
        evidence=evidence,
    )


def _validated_scales(
    operator: AbstractLinearOperator,
    transform: DiagonalSystemTransform,
    /,
    *,
    congruence: bool,
) -> tuple[Array, Array]:
    dtype = _coordinate_dtype(operator.source)
    if _coordinate_dtype(operator.target) != dtype:
        raise TypeError("Source and target coordinate dtypes must match.")
    left = transform.left_scale
    right = left if congruence else transform.right_scale
    if left.shape != (operator.target.size,) or right.shape != (operator.source.size,):
        raise ValueError("Scaling arrays must match target and source dimensions.")
    if np.dtype(left.dtype) != dtype or np.dtype(right.dtype) != dtype:
        raise TypeError("Scaling dtype must match the operator coordinate dtype.")
    zero = jnp.asarray(0, dtype=dtype)
    coefficients = jnp.concatenate((left, right))
    coefficients = eqx.error_if(
        coefficients,
        jnp.any(~jnp.isfinite(coefficients)) | jnp.any(coefficients == zero),
        "Two-sided scaling coefficients must be finite and nonzero.",
    )
    return coefficients[: operator.target.size], coefficients[operator.target.size :]


def _scale_sparse_coefficients(
    operator: AbstractLinearOperator,
    coefficients: Array,
    left: Array,
    right: Array,
    /,
    *,
    block_shape: tuple[int, int] | None,
) -> Array:
    from ..sparse._linear import SparseCoordinateOperator, SparseLinearMap
    from ..sparse._relation import EdgeRelation, RowRelation

    if not isinstance(operator, (SparseCoordinateOperator, SparseLinearMap)):
        raise TypeError("Expected SparseCoordinateOperator or SparseLinearMap.")
    if operator.target.size == 0 or operator.source.size == 0:
        return coefficients
    relation = operator.relation
    coeff_dtype = coefficients.dtype
    work_dtype = canonical_dtype(accumulation_dtype_for(coeff_dtype))
    work_coeffs = coefficients.astype(work_dtype)

    if isinstance(relation, EdgeRelation):
        zero_idx = jnp.zeros((), dtype=relation.target_indices.dtype)
        safe_target = jnp.where(relation.valid, relation.target_indices, zero_idx)
        safe_source = jnp.where(relation.valid, relation.source_indices, zero_idx)
        if block_shape is None:
            left_route = left[safe_target].astype(work_dtype)
            right_route = right[safe_source].astype(work_dtype)
        else:
            target_fiber, source_fiber = block_shape
            left_cells = left.reshape((relation.target_size, target_fiber))
            right_cells = right.reshape((relation.source_size, source_fiber))
            left_route = left_cells[safe_target][:, :, None].astype(work_dtype)
            right_route = right_cells[safe_source][:, None, :].astype(work_dtype)
        return (left_route * work_coeffs * right_route).astype(coeff_dtype)

    if isinstance(relation, RowRelation):
        num_cases = relation.num_cases
        targets = relation.targets_per_case
        width = relation.width
        local_source = relation.source_indices.reshape((num_cases, targets, width))
        valid_3d = relation.valid.reshape((num_cases, targets, width))
        case_offsets = (
            jnp.arange(num_cases, dtype=local_source.dtype)
            * jnp.asarray(relation.source_size, dtype=local_source.dtype)
        ).reshape((num_cases, 1, 1))
        zero_idx = jnp.zeros((), dtype=local_source.dtype)
        safe_source = jnp.where(valid_3d, local_source + case_offsets, zero_idx)
        if block_shape is None:
            left_route = left.reshape(
                relation.case_shape + relation.target_shape + (1,)
            ).astype(work_dtype)
            right_route = (
                right[safe_source].reshape(relation.route_shape).astype(work_dtype)
            )
        else:
            target_fiber, source_fiber = block_shape
            left_route = left.reshape(
                relation.case_shape + relation.target_shape + (1, target_fiber, 1)
            ).astype(work_dtype)
            right_cells = right.reshape((num_cases * relation.source_size, source_fiber))
            right_route = (
                right_cells[safe_source]
                .reshape(relation.route_shape + (1, source_fiber))
                .astype(work_dtype)
            )
        return (left_route * work_coeffs * right_route).astype(coeff_dtype)

    raise TypeError(f"Unsupported sparse relation type {type(relation).__name__}.")


def _congruence_for_transform(
    operator: AbstractLinearOperator,
    transform: DiagonalSystemTransform,
    /,
) -> bool:
    match transform.mode:
        case "symmetric-ruiz" | "symmetric-jacobi":
            label = (
                "Symmetric-Jacobi"
                if transform.mode == "symmetric-jacobi"
                else "Symmetric-Ruiz"
            )
            if not operator.source.compatible(operator.target):
                raise ValueError(
                    f"{label} equilibration requires an operator endomorphism."
                )
            dtype = _coordinate_dtype(operator.source)
            if np.issubdtype(dtype, np.complexfloating):
                raise ValueError(
                    f"{label} equilibration requires real coordinate dtypes."
                )
            if not _has_diagonal_pairing(operator.source):
                raise ValueError(
                    f"{label} equilibration requires a square diagonal-pairing endomorphism."
                )
            return True
        case "none":
            dtype = _coordinate_dtype(operator.source)
            return (
                operator.source.compatible(operator.target)
                and _has_diagonal_pairing(operator.source)
                and not np.issubdtype(dtype, np.complexfloating)
            )
        case "ruiz" | "explicit":
            return False
        case _:
            assert_never(transform.mode)


def _equilibrated_operator(
    operator: AbstractLinearOperator,
    transform: DiagonalSystemTransform,
    /,
    *,
    congruence: bool,
    preserve_structure: bool,
) -> AbstractLinearOperator:
    from ..sparse._linear import SparseCoordinateOperator, SparseLinearMap

    structure_tag = "preserved" if preserve_structure else "wrapped"
    operator_id = (
        f"{operator.operator_id}:equilibrated:{transform.mode}:"
        f"{transform.transform_id}:{structure_tag}"
    )
    if preserve_structure:
        if isinstance(operator, DenseLinearOperator) and not operator.batch_shape:
            left, right = _validated_scales(operator, transform, congruence=congruence)
            work_dtype = canonical_dtype(accumulation_dtype_for(operator.matrix.dtype))
            scaled_matrix = (
                left.astype(work_dtype)[:, None]
                * operator.matrix.astype(work_dtype)
                * right.astype(work_dtype)[None, :]
            ).astype(operator.matrix.dtype)
            return DenseLinearOperator(
                scaled_matrix,
                source=operator.source,
                target=operator.target,
                properties=_equilibrated_properties(operator, congruence=congruence),
                operator_id=operator_id,
            )
        if isinstance(operator, SparseCoordinateOperator):
            left, right = _validated_scales(operator, transform, congruence=congruence)
            scaled_coeffs = _scale_sparse_coefficients(
                operator,
                operator.coefficients,
                left,
                right,
                block_shape=operator.block_shape,
            )
            return operator.with_coefficients(
                scaled_coeffs,
                properties=_equilibrated_properties(operator, congruence=congruence),
                operator_id=operator_id,
                accumulation_dtype=operator.accumulation_dtype,
            )
        if isinstance(operator, SparseLinearMap) and not operator.batch_shape:
            left, right = _validated_scales(operator, transform, congruence=congruence)
            scaled_coeffs = _scale_sparse_coefficients(
                operator,
                operator.coefficients,
                left,
                right,
                block_shape=None,
            )
            return SparseLinearMap(
                operator.relation,
                scaled_coeffs,
                properties=_equilibrated_properties(operator, congruence=congruence),
                operator_id=operator_id,
            )
    return TwoSidedScaledLinearOperator(
        operator,
        transform.left_scale,
        None if congruence else transform.right_scale,
        congruence=congruence,
        operator_id=operator_id,
    )


def _scaled_right_nullspace(
    subspace: LinearSubspace | None,
    transform: DiagonalSystemTransform,
    /,
) -> LinearSubspace | None:
    if subspace is None:
        return None
    scale = transform.right_scale.reshape(
        (1,) * len(subspace.batch_shape) + (subspace.space.size, 1)
    )
    return LinearSubspace(
        subspace.space,
        subspace.basis / scale,
        dimension=subspace.dimension,
        subspace_id=f"{subspace.subspace_id}:right:{transform.transform_id}",
    )


def _scaled_left_nullspace(
    subspace: LinearSubspace | None,
    transform: DiagonalSystemTransform,
    /,
) -> LinearSubspace | None:
    if subspace is None:
        return None
    space = subspace.space

    def transform_basis_column(column: Array) -> Array:
        vector = space.unflatten(column)
        covector = space.flatten(space.riesz(vector))
        scaled_covector = covector / jnp.conj(transform.left_scale)
        return space.flatten(space.inverse_riesz(space.unflatten(scaled_covector)))

    transform_matrix = jax.vmap(transform_basis_column, in_axes=1, out_axes=1)
    if subspace.batch_shape:
        batch_count = math.prod(subspace.batch_shape)
        flattened = subspace.basis.reshape((batch_count, space.size, subspace.capacity))
        basis = jax.vmap(transform_matrix)(flattened).reshape(
            subspace.batch_shape + (space.size, subspace.capacity)
        )
    else:
        basis = transform_matrix(subspace.basis)
    return LinearSubspace(
        subspace.space,
        basis,
        dimension=subspace.dimension,
        subspace_id=f"{subspace.subspace_id}:left:{transform.transform_id}",
    )


def _transformed_nullspace_policy(
    policy: NullspacePolicy | None,
    operator: AbstractLinearOperator,
    transform: DiagonalSystemTransform,
    /,
) -> NullspacePolicy | None:
    if policy is None:
        return None
    right = _scaled_right_nullspace(policy.right, transform)
    left = _scaled_left_nullspace(policy.left, transform)
    certificate = (
        None
        if policy.certificate is None
        else KernelCertificate(
            operator,
            right,
            left=left,
            evidence=policy.certificate.evidence,
            scope=policy.certificate.scope,
            complete=policy.certificate.complete,
            tolerance=policy.certificate.tolerance,
        )
    )
    return NullspacePolicy(
        right=right,
        left=left,
        certificate=certificate,
        compatibility=policy.compatibility,
        gauge=policy.gauge,
    )


@checked
def equilibrated_problem(
    problem: LinearSystem,
    transform: DiagonalSystemTransform,
    /,
    *,
    preserve_structure: bool = True,
) -> LinearSystem:
    """Apply ``transform`` to ``problem`` and its declared nullspace policy."""
    if type(preserve_structure) is not bool:
        raise TypeError("preserve_structure must be a bool.")
    if transform.mode == "none" and preserve_structure:
        return problem
    congruence = _congruence_for_transform(problem.operator, transform)
    operator = _equilibrated_operator(
        problem.operator,
        transform,
        congruence=congruence,
        preserve_structure=preserve_structure,
    )
    nullspace_policy = _transformed_nullspace_policy(
        problem.nullspace_policy,
        operator,
        transform,
    )
    structure_tag = "preserved" if preserve_structure else "wrapped"
    return LinearSystem(
        operator,
        nullspace_policy=nullspace_policy,
        problem_id=(
            f"{problem.problem_id}:equilibrated:{transform.mode}:"
            f"{transform.transform_id}:{structure_tag}"
        ),
    )


__all__ = [
    "DiagonalSystemTransform",
    "EquilibrationMode",
    "EquilibrationPolicy",
    "build_transform",
    "equilibrated_problem",
    "equilibration_materialization_bytes",
    "equilibration_requires_materialization",
    "equilibration_storage_bytes",
    "placeholder_transform",
    "validate_equilibration",
]
