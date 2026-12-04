#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from math import comb, pi, sqrt
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ...._compute._integral import (
    aca_bem_galerkin_block,
    aca_partial,
    h2_block_partition,
    h2_kdtree_build,
    H2AdmissibilityKind,
    integral_compute_available,
)
from ...._fingerprint import canonical_fingerprint
from ...._strict import StrictModule
from ...._trainable import NonTrainableState
from ....linalg import (
    ArraySpace,
    FunctionLinearOperator,
    OperatorProperties,
)
from ....typing import parse
from ._fast_provider import (
    BEMExecutionEnvelope,
    BEMLocalBlock3D,
    BoundaryGalerkinFormulation,
    LaplaceDP0ExactNearProvider3D,
)
from ._galerkin3d import LaplaceSingleLayerDP0Galerkin3D


ScalarFastAlgorithm3D: TypeAlias = Literal["fmm", "h-matrix", "h2-matrix"]

_NEAR_CHUNK_SIZE = 32
_H_CHUNK_SIZE = 32
_M2L_CHUNK_SIZE = 64
_ACA_PROBE_LIMIT = 4


@final
class ACAFactorizationResult(StrictModule, NonTrainableState):
    """Rank-revealing ``U @ V.T`` factorization produced by partially-pivoted ACA."""

    left_factor: Array
    right_factor: Array
    singular_values: Array
    rank: int = eqx.field(static=True)
    aca_rank: int = eqx.field(static=True)
    row_evaluations: int = eqx.field(static=True)
    column_evaluations: int = eqx.field(static=True)
    estimated_relative_error: float = eqx.field(static=True)
    converged: bool = eqx.field(static=True)


def _qr_orthonormal_factor(matrix: Array, /) -> tuple[Array, Array]:
    """Return thin ``(Q, R)`` via reduced QR when tall or thin SVD otherwise."""
    rows, cols = matrix.shape
    if rows >= cols:
        q_mat, r_mat = jnp.linalg.qr(matrix, mode="reduced")
        if not bool(jnp.all(jnp.isfinite(q_mat)) & jnp.all(jnp.isfinite(r_mat))):
            raise ValueError("QR factorization produced non-finite factors.")
        return q_mat, r_mat
    u_mat, s_vals, vh_mat = jnp.linalg.svd(matrix, full_matrices=False)
    if not bool(jnp.all(jnp.isfinite(s_vals))):
        raise ValueError("SVD factorization produced non-finite singular values.")
    r_factor = s_vals.astype(matrix.dtype)[:, None] * vh_mat
    return u_mat, r_factor


def _core_svd_factors(matrix: Array, /) -> tuple[Array, Array, Array]:
    """Return thin ``(U, singular_values, Vh)`` with finiteness validation."""
    u_mat, s_vals, vh_mat = jnp.linalg.svd(matrix, full_matrices=False)
    if not bool(jnp.all(jnp.isfinite(s_vals))):
        raise ValueError("Core SVD recompression produced non-finite singular values.")
    return u_mat, s_vals, vh_mat


def _recompress_low_rank_factors(
    u_host: np.ndarray,
    v_host: np.ndarray,
    recompression_tolerance: float,
    maximum_rank: int,
    /,
) -> tuple[Array, Array, Array, float]:
    """Recompress ``U @ V.T`` via thin QR and rank-revealing core SVD in ``phydrax.linalg``."""
    u = jnp.asarray(u_host)
    v = jnp.asarray(v_host)
    raw_rank = u.shape[1]
    q_u, r_u = _qr_orthonormal_factor(u)
    q_v, r_v = _qr_orthonormal_factor(v)
    core = ein.contract("ik,jk->ij", r_u, r_v, backend="jax")
    u_core, singular_values, vh_core = _core_svd_factors(core)
    sv_host = np.asarray(singular_values, dtype=np.float64)
    total_sq = float(np.sum(sv_host**2))
    if total_sq <= 0.0:
        empty_u = jnp.zeros((u.shape[0], 0), dtype=u.dtype)
        empty_v = jnp.zeros((v.shape[0], 0), dtype=v.dtype)
        empty_s = jnp.zeros((0,), dtype=singular_values.dtype)
        return empty_u, empty_v, empty_s, 0.0

    tail_sq = np.cumsum(sv_host[::-1] ** 2)[::-1]
    limit = min(raw_rank, maximum_rank)
    keep = limit
    truncation_rel = 0.0
    threshold_sq = (recompression_tolerance**2) * total_sq
    for candidate in range(1, limit + 1):
        rem_sq = float(tail_sq[candidate]) if candidate < raw_rank else 0.0
        if rem_sq <= threshold_sq:
            keep = candidate
            truncation_rel = sqrt(max(rem_sq, 0.0) / total_sq)
            break
    else:
        rem_sq = float(tail_sq[keep]) if keep < raw_rank else 0.0
        truncation_rel = sqrt(max(rem_sq, 0.0) / total_sq)

    kept_sv = singular_values[:keep]
    left_factor = (
        ein.contract("mi,ij->mj", q_u, u_core[:, :keep], backend="jax")
        * kept_sv.astype(u.dtype)[None, :]
    )
    right_factor = ein.contract("ni,ji->nj", q_v, vh_core[:keep, :], backend="jax")
    return left_factor, right_factor, kept_sv, truncation_rel


def _probe_candidate_rows(
    preferred_row: int,
    used_rows: np.ndarray,
    limit: int,
    /,
) -> tuple[int, ...]:
    candidates: list[int] = []
    if not bool(used_rows[preferred_row]):
        candidates.append(preferred_row)
    remaining = np.flatnonzero(~used_rows)
    extras = remaining[remaining != preferred_row]
    if extras.size == 0:
        return tuple(candidates)
    sample_count = min(limit, extras.size)
    positions = (
        np.arange(sample_count, dtype=np.int64)
        if sample_count == extras.size
        else np.linspace(0, extras.size - 1, num=sample_count, dtype=np.int64)
    )
    for pos in positions:
        candidates.append(int(extras[pos]))
    return tuple(candidates)


@dataclass(slots=True)
class _ACARunState:
    u_buf: np.ndarray
    v_buf: np.ndarray
    used_rows: np.ndarray
    used_cols: np.ndarray
    cached_row0: np.ndarray | None
    work_dtype: np.dtype
    rows: int
    cols: int
    rank: int
    row_evals: int
    col_evals: int
    frobenius_sq: float


def _aca_residual_row(
    state: _ACARunState,
    evaluate_row: Callable[[int], ArrayLike],
    row_index: int,
    /,
) -> np.ndarray:
    if row_index == 0 and state.cached_row0 is not None:
        raw = state.cached_row0
        state.cached_row0 = None
    else:
        raw = np.asarray(evaluate_row(row_index), dtype=state.work_dtype)
        state.row_evals += 1
        if raw.shape != (state.cols,) or not np.all(np.isfinite(raw)):
            raise ValueError("ACA row evaluation returned invalid or non-finite data.")
    if state.rank == 0:
        return raw.copy()
    return raw - state.v_buf[:, : state.rank] @ state.u_buf[row_index, : state.rank]


def _aca_residual_column(
    state: _ACARunState,
    evaluate_column: Callable[[int], ArrayLike],
    col_index: int,
    /,
) -> np.ndarray:
    raw = np.asarray(evaluate_column(col_index), dtype=state.work_dtype)
    state.col_evals += 1
    if raw.shape != (state.rows,) or not np.all(np.isfinite(raw)):
        raise ValueError("ACA column evaluation returned invalid or non-finite data.")
    if state.rank == 0:
        return raw.copy()
    return raw - state.u_buf[:, : state.rank] @ state.v_buf[col_index, : state.rank]


def _select_aca_pivot(
    state: _ACARunState,
    evaluate_row: Callable[[int], ArrayLike],
    preferred_row: int,
    pivot_threshold: float,
    /,
) -> tuple[int, np.ndarray | None, float]:
    candidates = _probe_candidate_rows(preferred_row, state.used_rows, _ACA_PROBE_LIMIT)
    max_probe_norm = 0.0
    for cand_row in candidates:
        res_row = _aca_residual_row(state, evaluate_row, cand_row)
        state.used_rows[cand_row] = True
        abs_row = np.where(state.used_cols, -1.0, np.abs(res_row))
        cand_col = int(np.argmax(abs_row))
        if float(abs_row[cand_col]) > pivot_threshold:
            return cand_col, res_row, max_probe_norm
        max_probe_norm = max(max_probe_norm, float(np.linalg.norm(res_row)))
    return -1, None, max_probe_norm


def _append_aca_cross(
    state: _ACARunState,
    col_index: int,
    res_row: np.ndarray,
    evaluate_column: Callable[[int], ArrayLike],
    /,
) -> tuple[np.ndarray, float]:
    state.used_cols[col_index] = True
    v_k = res_row / res_row[col_index]
    u_k = _aca_residual_column(state, evaluate_column, col_index)
    u_norm_sq = float(np.real(np.vdot(u_k, u_k)))
    v_norm_sq = float(np.real(np.vdot(v_k, v_k)))
    uv_norm_sq = u_norm_sq * v_norm_sq
    if state.rank > 0:
        u_dots = np.conj(state.u_buf[:, : state.rank]).T @ u_k
        v_dots = np.conj(state.v_buf[:, : state.rank]).T @ v_k
        cross = float(np.real(np.dot(u_dots, v_dots)))
    else:
        cross = 0.0
    state.frobenius_sq = max(state.frobenius_sq + 2.0 * cross + uv_norm_sq, 0.0)
    state.u_buf[:, state.rank] = u_k
    state.v_buf[:, state.rank] = v_k
    state.rank += 1
    return u_k, sqrt(max(uv_norm_sq, 0.0))


def _finalize_aca_result(
    state: _ACARunState,
    real_dtype: np.dtype,
    tolerance: float,
    maximum_rank: int,
    recompress: bool,
    estimated_rel_err: float,
    converged: bool,
    /,
) -> ACAFactorizationResult:
    if state.rank == 0:
        return ACAFactorizationResult(
            left_factor=jnp.zeros((state.rows, 0), dtype=state.work_dtype),
            right_factor=jnp.zeros((state.cols, 0), dtype=state.work_dtype),
            singular_values=jnp.zeros((0,), dtype=real_dtype),
            rank=0,
            aca_rank=0,
            row_evaluations=state.row_evals,
            column_evaluations=state.col_evals,
            estimated_relative_error=0.0,
            converged=True,
        )

    u_used = state.u_buf[:, : state.rank]
    v_used = state.v_buf[:, : state.rank]
    if recompress:
        left_factor, right_factor, singular_values, truncation_rel = (
            _recompress_low_rank_factors(u_used, v_used, 0.25 * tolerance, maximum_rank)
        )
        final_rank = left_factor.shape[1]
        total_rel_err = estimated_rel_err + truncation_rel
    else:
        left_factor = jnp.asarray(u_used)
        right_factor = jnp.asarray(v_used)
        singular_values = jnp.sqrt(
            jnp.sum(jnp.abs(left_factor) ** 2, axis=0)
            * jnp.sum(jnp.abs(right_factor) ** 2, axis=0)
        )
        final_rank = state.rank
        total_rel_err = estimated_rel_err

    return ACAFactorizationResult(
        left_factor=left_factor,
        right_factor=right_factor,
        singular_values=singular_values,
        rank=final_rank,
        aca_rank=state.rank,
        row_evaluations=state.row_evals,
        column_evaluations=state.col_evals,
        estimated_relative_error=total_rel_err,
        converged=converged,
    )


def _validate_aca_inputs(
    row_count: int,
    column_count: int,
    evaluate_row: Callable[[int], ArrayLike],
    evaluate_column: Callable[[int], ArrayLike],
    tolerance: float,
    maximum_rank: int,
    /,
) -> tuple[int, int, float, int]:
    rows = int(row_count)
    cols = int(column_count)
    tol = float(tolerance)
    max_rank = int(maximum_rank)
    if rows <= 0 or cols <= 0:
        raise ValueError("ACA matrix dimensions must be positive.")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("ACA tolerance must be finite and positive.")
    if max_rank <= 0:
        raise ValueError("ACA maximum_rank must be positive.")
    if not callable(evaluate_row) or not callable(evaluate_column):
        raise TypeError("ACA row and column evaluators must be callable.")
    return rows, cols, tol, max_rank


def partially_pivoted_aca(
    row_count: int,
    column_count: int,
    evaluate_row: Callable[[int], ArrayLike],
    evaluate_column: Callable[[int], ArrayLike],
    /,
    *,
    tolerance: float = 1.0e-6,
    maximum_rank: int = 32,
    recompress: bool = True,
) -> ACAFactorizationResult:
    """Compute a low-rank ``U @ V.T`` approximation in ``O(r (m + n))`` kernel evaluations.

    Evaluates only pivot rows and columns of the target block, never materializing
    the full ``(row_count, column_count)`` matrix. When ``recompress=True``, applies
    thin QR and rank-revealing core SVD via ``phydrax.linalg``.
    """
    rows, cols, tol, max_rank = _validate_aca_inputs(
        row_count, column_count, evaluate_row, evaluate_column, tolerance, maximum_rank
    )
    first_raw = np.asarray(evaluate_row(0))
    if first_raw.shape != (cols,):
        raise ValueError(
            "ACA evaluate_row must return a 1-D array of length column_count."
        )
    work_dtype = (
        first_raw.dtype
        if np.issubdtype(first_raw.dtype, np.inexact)
        else np.dtype(np.float64)
    )
    real_dtype = np.real(np.zeros((), dtype=work_dtype)).dtype
    eps = float(np.finfo(real_dtype).eps)
    tiny = float(np.finfo(real_dtype).tiny)
    first_row = np.asarray(first_raw, dtype=work_dtype)
    if not np.all(np.isfinite(first_row)):
        raise ValueError("ACA row evaluation produced non-finite values.")

    if (
        work_dtype
        in (
            np.dtype(np.float64),
            np.dtype(np.complex128),
        )
        and integral_compute_available()
    ):
        native_aca = aca_partial(
            rows,
            cols,
            evaluate_row,
            evaluate_column,
            is_complex=bool(np.issubdtype(work_dtype, np.complexfloating)),
            tolerance=tol,
            maximum_rank=max_rank,
            recompress=recompress,
            initial_row0=first_row,
        )
        return ACAFactorizationResult(
            left_factor=jnp.asarray(native_aca.left_factor, dtype=work_dtype),
            right_factor=jnp.asarray(native_aca.right_factor, dtype=work_dtype),
            singular_values=jnp.asarray(native_aca.singular_values, dtype=real_dtype),
            rank=native_aca.rank,
            aca_rank=native_aca.aca_rank,
            row_evaluations=native_aca.row_evaluations,
            column_evaluations=native_aca.column_evaluations,
            estimated_relative_error=native_aca.estimated_relative_error,
            converged=native_aca.converged,
        )

    rank_cap = min(rows, cols, max_rank)
    state = _ACARunState(
        u_buf=np.empty((rows, rank_cap), dtype=work_dtype),
        v_buf=np.empty((cols, rank_cap), dtype=work_dtype),
        used_rows=np.zeros((rows,), dtype=np.bool_),
        used_cols=np.zeros((cols,), dtype=np.bool_),
        cached_row0=first_row,
        work_dtype=work_dtype,
        rows=rows,
        cols=cols,
        rank=0,
        row_evals=1,
        col_evals=0,
        frobenius_sq=0.0,
    )
    aca_tol = min(0.25 * tol, 0.5)
    estimated_rel_err = 1.0
    converged = False
    consecutive_small = 0
    next_row = 0

    for _ in range(rank_cap):
        scale = sqrt(max(state.frobenius_sq, 0.0))
        pivot_threshold = (
            max(eps * scale, (aca_tol / sqrt(max(rows * cols, 1))) * scale)
            if state.rank > 0
            else 0.0
        )
        col_index, res_row, max_probe_norm = _select_aca_pivot(
            state, evaluate_row, next_row, pivot_threshold
        )
        if res_row is None or col_index < 0:
            converged = True
            estimated_rel_err = (
                0.0
                if state.rank == 0
                else min(
                    estimated_rel_err,
                    sqrt(max(rows - state.rank, 1)) * max_probe_norm / max(scale, tiny),
                )
            )
            break
        u_k, step_norm = _append_aca_cross(state, col_index, res_row, evaluate_column)
        approx_norm = sqrt(max(state.frobenius_sq, tiny))
        estimated_rel_err = step_norm / approx_norm
        if state.rank == min(rows, cols):
            converged = True
            estimated_rel_err = 0.0
            break
        if step_norm <= aca_tol * approx_norm:
            consecutive_small += 1
            if consecutive_small >= 2:
                converged = True
                break
        else:
            consecutive_small = 0
        unused_u = np.where(state.used_rows, -1.0, np.abs(u_k))
        next_row = int(np.argmax(unused_u))
        if float(unused_u[next_row]) < 0.0:
            converged = True
            estimated_rel_err = 0.0
            break

    return _finalize_aca_result(
        state, real_dtype, tol, max_rank, recompress, estimated_rel_err, converged
    )


@final
class ScalarFastPolicy3D(StrictModule, NonTrainableState):
    """Static accuracy and resource envelope for a 3-D scalar fast provider."""

    tolerance: float = eqx.field(static=True)
    leaf_size: int = eqx.field(static=True)
    admissibility: float = eqx.field(static=True)
    interpolation_order: int = eqx.field(static=True)
    maximum_rank: int = eqx.field(static=True)
    maximum_depth: int = eqx.field(static=True)
    maximum_blocks: int = eqx.field(static=True)
    maximum_resident_bytes: int = eqx.field(static=True)
    maximum_block_entries: int = eqx.field(static=True)
    formulation: BoundaryGalerkinFormulation = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        tolerance: float = 1e-5,
        leaf_size: int = 32,
        admissibility: float = 1.0,
        interpolation_order: int = 3,
        maximum_rank: int = 32,
        maximum_depth: int = 24,
        maximum_blocks: int = 1_000_000,
        maximum_resident_bytes: int = 2_000_000_000,
        maximum_block_entries: int = 1_000_000,
        formulation: str = "strong",
    ) -> None:
        tolerance_ = float(tolerance)
        eta = float(admissibility)
        integers = (
            int(leaf_size),
            int(interpolation_order),
            int(maximum_rank),
            int(maximum_depth),
            int(maximum_blocks),
            int(maximum_resident_bytes),
            int(maximum_block_entries),
        )
        if not np.isfinite(tolerance_) or tolerance_ <= 0.0:
            raise ValueError("Fast-provider tolerance must be finite and positive.")
        if not np.isfinite(eta) or eta <= 0.0:
            raise ValueError("Fast-provider admissibility must be finite and positive.")
        if any(value <= 0 for value in integers):
            raise ValueError("Fast-provider resource bounds must be positive.")
        formulation_ = parse(str(formulation), BoundaryGalerkinFormulation, "formulation")
        self.tolerance = tolerance_
        self.leaf_size = integers[0]
        self.admissibility = eta
        self.interpolation_order = integers[1]
        self.maximum_rank = integers[2]
        self.maximum_depth = integers[3]
        self.maximum_blocks = integers[4]
        self.maximum_resident_bytes = integers[5]
        self.maximum_block_entries = integers[6]
        self.formulation = formulation_
        self.policy_id = canonical_fingerprint(
            {
                "kind": "scalar-fast-policy-3d",
                "tolerance": tolerance_,
                "leaf_size": integers[0],
                "admissibility": eta,
                "interpolation_order": integers[1],
                "maximum_rank": integers[2],
                "maximum_depth": integers[3],
                "maximum_blocks": integers[4],
                "maximum_resident_bytes": integers[5],
                "maximum_block_entries": integers[6],
                "formulation": formulation_,
            }
        )


@final
class ScalarFastEvidence3D(StrictModule, NonTrainableState):
    algorithm: ScalarFastAlgorithm3D = eqx.field(static=True)
    cluster_count: int = eqx.field(static=True)
    far_block_count: int = eqx.field(static=True)
    exact_near_block_count: int = eqx.field(static=True)
    maximum_depth: int = eqx.field(static=True)
    maximum_active_rank: int = eqx.field(static=True)
    resident_bytes: int = eqx.field(static=True)
    maximum_block_relative_error: float = eqx.field(static=True)
    maximum_nested_transfer_defect: float = eqx.field(static=True)
    exact_near: bool = eqx.field(static=True)
    global_dense_materialized: bool = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)


@final
class ScalarH2TransferLevel3D(StrictModule, NonTrainableState):
    """Batched child-to-parent transfer matrices at one cluster-tree depth."""

    child_clusters: Array
    parent_clusters: Array
    transfer_matrices: Array


@final
class ScalarH2ExecutionPlan3D(StrictModule, NonTrainableState):
    """Level-batched nested H² / FMM execution plan (O(log N) XLA trace depth)."""

    leaf_cluster_ids: Array
    leaf_face_indices: Array
    leaf_bases: Array
    transfer_levels: tuple[ScalarH2TransferLevel3D, ...]
    m2l_target_clusters: Array
    m2l_source_clusters: Array
    m2l_matrices: Array
    cluster_count: int = eqx.field(static=True)
    rank: int = eqx.field(static=True)


@final
class ScalarHBucket3D(StrictModule, NonTrainableState):
    """Chunked batched H-matrix far blocks for one tree-level bucket."""

    target_indices: Array
    source_indices: Array
    left_factors: Array
    right_factors: Array


@final
class ScalarHExecutionPlan3D(StrictModule, NonTrainableState):
    """Level-bucketed H-matrix execution plan (O(log N) XLA trace depth)."""

    buckets: tuple[ScalarHBucket3D, ...]


@final
class ScalarNearExecutionPlan3D(StrictModule, NonTrainableState):
    """Chunked exact near-field P2P execution plan (O(1) XLA trace depth)."""

    target_indices: Array
    source_indices: Array
    values: Array


@final
class PreparedScalarFastProvider3D(StrictModule, NonTrainableState):
    """No-global-dense DP0 Galerkin fast action with exact prepared near blocks."""

    h_plan: ScalarHExecutionPlan3D | None
    h2_plan: ScalarH2ExecutionPlan3D | None
    near_plan: ScalarNearExecutionPlan3D | None
    inverse_areas: Array
    evidence: ScalarFastEvidence3D
    envelope: BEMExecutionEnvelope
    algorithm: ScalarFastAlgorithm3D = eqx.field(static=True)
    formulation: BoundaryGalerkinFormulation = eqx.field(static=True)
    face_count: int = eqx.field(static=True)
    provider_id: str = eqx.field(static=True)

    def _matrix_input(self, values: ArrayLike, /) -> tuple[Array, bool]:
        value = jnp.asarray(values)
        if value.ndim == 1:
            if value.shape != (self.face_count,):
                raise ValueError("Fast BEM input has incompatible face dimension.")
            return value[:, None], True
        if value.ndim == 2 and value.shape[0] == self.face_count:
            return value, False
        raise ValueError(
            "Fast BEM input must have shape (face_count,) or (face_count, rhs)."
        )

    def _apply_h_plan(
        self,
        x_padded: Array,
        y_padded: Array,
        /,
        *,
        transpose: bool,
    ) -> Array:
        if self.h_plan is None:
            return y_padded
        for bucket in self.h_plan.buckets:

            def chunk_step(
                acc: Array,
                chunk: tuple[Array, Array, Array, Array],
            ) -> tuple[Array, None]:
                tgt_idx, src_idx, left_f, right_f = chunk
                if transpose:
                    gathered = x_padded[tgt_idx]
                    coeffs = ein.contract("bmk,bmr->bkr", left_f, gathered, backend="jax")
                    contrib = ein.contract("bnk,bkr->bnr", right_f, coeffs, backend="jax")
                    return acc.at[src_idx].add(contrib), None
                gathered = x_padded[src_idx]
                coeffs = ein.contract("bnk,bnr->bkr", right_f, gathered, backend="jax")
                contrib = ein.contract("bmk,bkr->bmr", left_f, coeffs, backend="jax")
                return acc.at[tgt_idx].add(contrib), None

            y_padded, _ = jax.lax.scan(
                chunk_step,
                y_padded,
                (
                    bucket.target_indices,
                    bucket.source_indices,
                    bucket.left_factors,
                    bucket.right_factors,
                ),
            )
        return y_padded

    def _apply_h2_plan(
        self,
        state: Array,
        x_padded: Array,
        y_padded: Array,
        /,
        *,
        transpose: bool,
    ) -> Array:
        plan = self.h2_plan
        if plan is None:
            return y_padded
        rhs = state.shape[1]
        result_dtype = state.dtype
        if self.formulation == "strong" and transpose:
            scaled = state * self.inverse_areas.astype(result_dtype)[:, None]
            x_far_padded = jnp.concatenate(
                (scaled, jnp.zeros((1, rhs), dtype=result_dtype)), axis=0
            )
        else:
            x_far_padded = x_padded

        # Stage 1: Batched P2M across all leaf clusters.
        leaf_values = x_far_padded[plan.leaf_face_indices]
        leaf_multipoles = ein.contract(
            "lmk,lmr->lkr", plan.leaf_bases, leaf_values, backend="jax"
        )
        multipoles = jnp.zeros((plan.cluster_count, plan.rank, rhs), dtype=result_dtype)
        multipoles = multipoles.at[plan.leaf_cluster_ids].add(leaf_multipoles)

        # Stage 2: Level-batched upward M2M sweep from deepest level to root.
        for level in reversed(plan.transfer_levels):
            child_m = multipoles[level.child_clusters]
            translated = ein.contract(
                "eij,eir->ejr", level.transfer_matrices, child_m, backend="jax"
            )
            multipoles = multipoles.at[level.parent_clusters].add(translated)

        # Stage 3: Chunked batched M2L sweep via jax.lax.scan.
        multipoles_padded = jnp.concatenate(
            (multipoles, jnp.zeros((1, plan.rank, rhs), dtype=result_dtype)), axis=0
        )
        locals_padded = jnp.zeros(
            (plan.cluster_count + 1, plan.rank, rhs), dtype=result_dtype
        )

        def m2l_step(
            acc: Array,
            chunk: tuple[Array, Array, Array],
        ) -> tuple[Array, None]:
            tgt_c, src_c, coupling = chunk
            if transpose:
                src_m = multipoles_padded[tgt_c]
                contrib = ein.contract("bij,bir->bjr", coupling, src_m, backend="jax")
                return acc.at[src_c].add(contrib), None
            src_m = multipoles_padded[src_c]
            contrib = ein.contract("bij,bjr->bir", coupling, src_m, backend="jax")
            return acc.at[tgt_c].add(contrib), None

        locals_padded, _ = jax.lax.scan(
            m2l_step,
            locals_padded,
            (plan.m2l_target_clusters, plan.m2l_source_clusters, plan.m2l_matrices),
        )
        locals_arr = locals_padded[: plan.cluster_count]

        # Stage 4: Level-batched downward L2L sweep from root to leaves.
        for level in plan.transfer_levels:
            parent_l = locals_arr[level.parent_clusters]
            translated = ein.contract(
                "eij,ejr->eir", level.transfer_matrices, parent_l, backend="jax"
            )
            locals_arr = locals_arr.at[level.child_clusters].add(translated)

        # Stage 5: Batched L2P across all leaf clusters.
        leaf_locals = locals_arr[plan.leaf_cluster_ids]
        leaf_output = ein.contract(
            "lmk,lkr->lmr", plan.leaf_bases, leaf_locals, backend="jax"
        )
        far_padded = jnp.zeros((self.face_count + 1, rhs), dtype=result_dtype)
        far_padded = far_padded.at[plan.leaf_face_indices].add(leaf_output)
        far_output = far_padded[: self.face_count]
        if self.formulation == "strong" and not transpose:
            far_output = far_output * self.inverse_areas.astype(result_dtype)[:, None]
        return y_padded.at[: self.face_count].add(far_output)

    def _apply_near_plan(
        self,
        x_padded: Array,
        y_padded: Array,
        /,
        *,
        transpose: bool,
    ) -> Array:
        plan = self.near_plan
        if plan is None:
            return y_padded

        def near_step(
            acc: Array,
            chunk: tuple[Array, Array, Array],
        ) -> tuple[Array, None]:
            tgt_idx, src_idx, values = chunk
            if transpose:
                gathered = x_padded[tgt_idx]
                contrib = ein.contract("bmn,bmr->bnr", values, gathered, backend="jax")
                return acc.at[src_idx].add(contrib), None
            gathered = x_padded[src_idx]
            contrib = ein.contract("bmn,bnr->bmr", values, gathered, backend="jax")
            return acc.at[tgt_idx].add(contrib), None

        y_padded, _ = jax.lax.scan(
            near_step,
            y_padded,
            (plan.target_indices, plan.source_indices, plan.values),
        )
        return y_padded

    def apply(self, values: ArrayLike, /, *, transpose: bool = False) -> Array:
        raw_state, squeeze = self._matrix_input(values)
        result_dtype = jnp.result_type(raw_state.dtype, self.inverse_areas.dtype)
        state = raw_state.astype(result_dtype)
        rhs = state.shape[1]
        x_padded = jnp.concatenate(
            (state, jnp.zeros((1, rhs), dtype=result_dtype)), axis=0
        )
        y_padded = jnp.zeros((self.face_count + 1, rhs), dtype=result_dtype)
        match self.algorithm:
            case "h-matrix":
                y_padded = self._apply_h_plan(x_padded, y_padded, transpose=transpose)
            case "fmm" | "h2-matrix":
                y_padded = self._apply_h2_plan(
                    state, x_padded, y_padded, transpose=transpose
                )
            case unknown:
                assert_never(unknown)
        y_padded = self._apply_near_plan(x_padded, y_padded, transpose=transpose)
        result = y_padded[: self.face_count]
        return result[:, 0] if squeeze else result

    def mv(self, values: ArrayLike, /) -> Array:
        return self.apply(values)

    def transpose_mv(self, values: ArrayLike, /) -> Array:
        return self.apply(values, transpose=True)

    def adjoint_mv(self, values: ArrayLike, /) -> Array:
        value = jnp.asarray(values)
        return jnp.conj(self.transpose_mv(jnp.conj(value)))

    def as_linear_operator(self, /) -> FunctionLinearOperator:
        space = ArraySpace((self.face_count,), dtype=self.inverse_areas.dtype)
        return FunctionLinearOperator(
            self.mv,
            source=space,
            target=space,
            transpose_action=self.transpose_mv,
            properties=OperatorProperties(evidence={}),
            operator_id=self.provider_id,
            closure_convert=False,
        )


@dataclass(slots=True)
class _HostCluster:
    indices: np.ndarray
    center: np.ndarray
    diameter: float
    basis_scale: float
    depth: int
    children: tuple[int, ...]


def _cluster_tree(
    points: np.ndarray,
    regular_points: np.ndarray,
    policy: ScalarFastPolicy3D,
    /,
) -> tuple[list[_HostCluster], int]:
    if integral_compute_available():
        kd = h2_kdtree_build(
            points,
            regular_points=regular_points,
            leaf_size=policy.leaf_size,
            maximum_depth=policy.maximum_depth,
            depth_error_message="Fast BEM cluster tree exceeded maximum_depth.",
        )
        clusters_native: list[_HostCluster] = []
        for cid in range(kd.index_offsets.shape[0]):
            start = int(kd.index_offsets[cid])
            count = int(kd.index_counts[cid])
            left = int(kd.left_children[cid])
            right = int(kd.right_children[cid])
            children: tuple[int, ...] = (left, right) if left >= 0 else ()
            clusters_native.append(
                _HostCluster(
                    indices=kd.permutation[start : start + count].copy(),
                    center=kd.centers[cid].copy(),
                    diameter=float(kd.diameters[cid]),
                    basis_scale=float(kd.basis_scales[cid]),
                    depth=int(kd.depths[cid]),
                    children=children,
                )
            )
        return clusters_native, kd.root_index

    clusters: list[_HostCluster] = []
    eps = float(np.finfo(np.float64).eps)

    def build(indices: np.ndarray, depth: int) -> int:
        selected = points[indices]
        lower = np.min(selected, axis=0)
        upper = np.max(selected, axis=0)
        center = 0.5 * (lower + upper)
        diameter = float(np.linalg.norm(upper - lower))
        quad = regular_points[indices].reshape((-1, 3))
        quad_diameter = float(np.linalg.norm(np.max(quad, axis=0) - np.min(quad, axis=0)))
        basis_scale = max(0.5 * quad_diameter, 0.5 * diameter, eps)
        cluster_index = len(clusters)
        clusters.append(_HostCluster(indices, center, diameter, basis_scale, depth, ()))
        if indices.size <= policy.leaf_size:
            return cluster_index
        if depth >= policy.maximum_depth:
            raise ValueError("Fast BEM cluster tree exceeded maximum_depth.")
        axis = int(np.argmax(upper - lower))
        order = np.lexsort((indices, selected[:, axis]))
        ordered = indices[order]
        midpoint = ordered.size // 2
        left = build(ordered[:midpoint], depth + 1)
        right = build(ordered[midpoint:], depth + 1)
        clusters[cluster_index].children = (left, right)
        clusters[cluster_index].indices = np.concatenate(
            (clusters[left].indices, clusters[right].indices)
        )
        return cluster_index

    root = build(np.arange(points.shape[0], dtype=np.int32), 0)
    return clusters, root


def _admissible(
    target: _HostCluster,
    source: _HostCluster,
    eta: float,
    /,
) -> bool:
    separation = float(np.linalg.norm(target.center - source.center))
    distance = separation - 0.5 * (target.diameter + source.diameter)
    return distance > 0.0 and max(target.diameter, source.diameter) <= eta * distance


def _block_partition(
    clusters: list[_HostCluster],
    root: int,
    policy: ScalarFastPolicy3D,
    /,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    if integral_compute_available():
        centers = np.stack([c.center for c in clusters], axis=0).astype(
            np.float64, copy=False
        )
        diameters = np.asarray([c.diameter for c in clusters], dtype=np.float64)
        child_offsets = np.empty((len(clusters) + 1,), dtype=np.int64)
        child_offsets[0] = 0
        children_list: list[int] = []
        for idx, cluster in enumerate(clusters):
            children_list.extend(cluster.children)
            child_offsets[idx + 1] = len(children_list)
        children_arr = np.asarray(children_list, dtype=np.int32)
        far_t, far_s, near_t, near_s = h2_block_partition(
            dim=centers.shape[1],
            admissibility_kind=H2AdmissibilityKind.SPHERE,
            admissibility=policy.admissibility,
            maximum_blocks=policy.maximum_blocks,
            target_root=root,
            target_centers=centers,
            target_lower=None,
            target_upper=None,
            target_diameters=diameters,
            target_child_offsets=child_offsets,
            target_children=children_arr,
            source_root=root,
            source_centers=centers,
            source_lower=None,
            source_upper=None,
            source_diameters=diameters,
            source_child_offsets=child_offsets,
            source_children=children_arr,
            capacity_error_message="Fast BEM block tree exceeded maximum_blocks.",
        )
        return (
            list(zip(far_t.tolist(), far_s.tolist(), strict=True)),
            list(zip(near_t.tolist(), near_s.tolist(), strict=True)),
        )

    far: list[tuple[int, int]] = []
    near: list[tuple[int, int]] = []

    def visit(target_index: int, source_index: int) -> None:
        if len(far) + len(near) >= policy.maximum_blocks:
            raise ValueError("Fast BEM block tree exceeded maximum_blocks.")
        target = clusters[target_index]
        source = clusters[source_index]
        if _admissible(target, source, policy.admissibility):
            far.append((target_index, source_index))
            return
        if not target.children and not source.children:
            near.append((target_index, source_index))
            return
        split_target = bool(target.children) and (
            not source.children or target.diameter >= source.diameter
        )
        if split_target:
            for child in target.children:
                visit(child, source_index)
        else:
            for child in source.children:
                visit(target_index, child)

    visit(root, root)
    return far, near


def _monomial_exponents(
    order: int, maximum_rank: int, /
) -> tuple[tuple[int, int, int], ...]:
    """Return total-degree-complete 3-D monomial exponents fitting within maximum_rank."""
    selected_degree = 0
    for degree in range(order + 1):
        if comb(degree + 3, 3) <= maximum_rank:
            selected_degree = degree
        else:
            break
    values = sorted(
        (
            (x, y, z)
            for x, y, z in product(range(selected_degree + 1), repeat=3)
            if x + y + z <= selected_degree
        ),
        key=lambda exp: (exp[0] + exp[1] + exp[2], exp),
    )
    return tuple(values)


def _monomial_shift_matrix(
    child: _HostCluster,
    parent: _HostCluster,
    exponents: tuple[tuple[int, int, int], ...],
    /,
) -> np.ndarray:
    """Return exact shift matrix ``C`` such that ``P_parent|_child = P_child @ C``."""
    count = len(exponents)
    lookup = {exp: idx for idx, exp in enumerate(exponents)}
    alpha = child.basis_scale / parent.basis_scale
    delta = (child.center - parent.center) / parent.basis_scale
    matrix = np.zeros((count, count), dtype=np.float64)
    for col_a, (a0, a1, a2) in enumerate(exponents):
        for b0 in range(a0 + 1):
            c0 = comb(a0, b0) * (delta[0] ** (a0 - b0))
            for b1 in range(a1 + 1):
                c1 = c0 * comb(a1, b1) * (delta[1] ** (a1 - b1))
                for b2 in range(a2 + 1):
                    col_b = lookup[(b0, b1, b2)]
                    matrix[col_b, col_a] = (
                        c1
                        * comb(a2, b2)
                        * (delta[2] ** (a2 - b2))
                        * (alpha ** (b0 + b1 + b2))
                    )
    return matrix


def _leaf_moment_matrix(
    regular_points: np.ndarray,
    regular_weights: np.ndarray,
    cluster: _HostCluster,
    exponents: tuple[tuple[int, int, int], ...],
    /,
) -> np.ndarray:
    pts = regular_points[cluster.indices]
    wts = regular_weights[cluster.indices]
    local = (pts - cluster.center[None, None, :]) / cluster.basis_scale
    columns = tuple(
        np.sum(
            wts
            * (local[:, :, 0] ** exp[0])
            * (local[:, :, 1] ** exp[1])
            * (local[:, :, 2] ** exp[2]),
            axis=1,
        )
        for exp in exponents
    )
    return np.stack(columns, axis=1)


@dataclass(slots=True)
class _NestedBasisHostData:
    leaf_bases: dict[int, np.ndarray]
    child_transfers: dict[int, np.ndarray]
    cluster_ranks: list[int]
    nested_defect: float


def _build_nested_h2_bases(
    clusters: list[_HostCluster],
    regular_points: np.ndarray,
    regular_weights: np.ndarray,
    exponents: tuple[tuple[int, int, int], ...],
    /,
) -> _NestedBasisHostData:
    leaf_bases: dict[int, np.ndarray] = {}
    child_transfers: dict[int, np.ndarray] = {}
    r_factors: dict[int, np.ndarray] = {}
    cluster_ranks = [0] * len(clusters)
    nested_defect = 0.0
    tiny = float(np.finfo(np.float64).tiny)

    order = sorted(range(len(clusters)), key=lambda idx: (-clusters[idx].depth, idx))
    for cluster_index in order:
        cluster = clusters[cluster_index]
        if not cluster.children:
            moments = _leaf_moment_matrix(
                regular_points, regular_weights, cluster, exponents
            )
            q_leaf, r_leaf = _qr_orthonormal_factor(
                jnp.asarray(moments, dtype=jnp.float64)
            )
            q_host = np.asarray(q_leaf, dtype=np.float64)
            r_host = np.asarray(r_leaf, dtype=np.float64)
            leaf_bases[cluster_index] = q_host
            r_factors[cluster_index] = r_host
            cluster_ranks[cluster_index] = q_host.shape[1]
            continue

        blocks: list[np.ndarray] = []
        child_sizes: list[int] = []
        for child_index in cluster.children:
            shift = _monomial_shift_matrix(clusters[child_index], cluster, exponents)
            blocks.append(r_factors[child_index] @ shift)
            child_sizes.append(cluster_ranks[child_index])
        stacked = np.vstack(blocks)
        q_int, r_int = _qr_orthonormal_factor(jnp.asarray(stacked, dtype=jnp.float64))
        q_host = np.asarray(q_int, dtype=np.float64)
        r_host = np.asarray(r_int, dtype=np.float64)
        reconstructed = q_host @ r_host
        scale = max(float(np.max(np.abs(stacked))), tiny)
        moment_defect = float(np.max(np.abs(stacked - reconstructed))) / scale
        orth_defect = float(
            np.max(np.abs(q_host.T @ q_host - np.eye(q_host.shape[1], dtype=np.float64)))
        )
        nested_defect = max(nested_defect, moment_defect, orth_defect)

        offset = 0
        for child_index, child_rank in zip(cluster.children, child_sizes, strict=True):
            child_transfers[child_index] = q_host[offset : offset + child_rank]
            offset += child_rank
        r_factors[cluster_index] = r_host
        cluster_ranks[cluster_index] = q_host.shape[1]

    return _NestedBasisHostData(
        leaf_bases=leaf_bases,
        child_transfers=child_transfers,
        cluster_ranks=cluster_ranks,
        nested_defect=nested_defect,
    )


def _project_onto_cluster(
    cluster_index: int,
    values: np.ndarray,
    clusters: list[_HostCluster],
    nested: _NestedBasisHostData,
    /,
) -> np.ndarray:
    """Compute ``V_cluster.T @ values`` recursively without materializing internal bases."""
    cluster = clusters[cluster_index]
    if not cluster.children:
        return nested.leaf_bases[cluster_index].T @ values
    offset = 0
    total = np.zeros(
        (nested.cluster_ranks[cluster_index], values.shape[1]), dtype=values.dtype
    )
    for child_index in cluster.children:
        child_size = clusters[child_index].indices.size
        child_proj = _project_onto_cluster(
            child_index,
            values[offset : offset + child_size],
            clusters,
            nested,
        )
        total = total + nested.child_transfers[child_index].T @ child_proj
        offset += child_size
    return total


def _lift_from_cluster(
    cluster_index: int,
    coefficients: np.ndarray,
    clusters: list[_HostCluster],
    nested: _NestedBasisHostData,
    /,
) -> np.ndarray:
    """Compute ``V_cluster @ coefficients`` recursively without materializing internal bases."""
    cluster = clusters[cluster_index]
    if not cluster.children:
        return nested.leaf_bases[cluster_index] @ coefficients
    pieces = tuple(
        _lift_from_cluster(
            child_index,
            nested.child_transfers[child_index] @ coefficients,
            clusters,
            nested,
        )
        for child_index in cluster.children
    )
    return np.vstack(pieces)


@dataclass(slots=True)
class _GalerkinBlockEvaluator3D:
    regular_points: np.ndarray
    regular_weights: np.ndarray
    exception_keys: np.ndarray
    exception_values: np.ndarray
    areas: np.ndarray
    face_count: int

    def evaluate_row(
        self,
        target_indices: np.ndarray,
        source_indices: np.ndarray,
        local_row: int,
        formulation: BoundaryGalerkinFormulation,
        /,
    ) -> np.ndarray:
        target_face = int(target_indices[local_row])
        tp = self.regular_points[target_face]
        tw = self.regular_weights[target_face]
        sp = self.regular_points[source_indices]
        sw = self.regular_weights[source_indices]
        pair_keys = np.int64(target_face) * self.face_count + source_indices.astype(
            np.int64
        )
        is_exc, safe_pos = self._lookup_exceptions(pair_keys)
        diff = tp[None, :, None, :] - sp[:, None, :, :]
        radii = np.linalg.norm(diff, axis=-1)
        safe_radii = np.where(is_exc[:, None, None], 1.0, radii)
        if np.any(safe_radii <= 0.0):
            raise ValueError("Admissible scalar blocks cannot contain coincident points.")
        kernel = 1.0 / (4.0 * pi * safe_radii)
        regular = np.sum(tw[None, :, None] * sw[:, None, :] * kernel, axis=(1, 2))
        values = (
            np.where(is_exc, self.exception_values[safe_pos], regular)
            if self.exception_keys.size > 0
            else regular
        )
        if formulation == "strong":
            values = values / self.areas[target_face]
        return values

    def evaluate_column(
        self,
        target_indices: np.ndarray,
        source_indices: np.ndarray,
        local_col: int,
        formulation: BoundaryGalerkinFormulation,
        /,
    ) -> np.ndarray:
        source_face = int(source_indices[local_col])
        tp = self.regular_points[target_indices]
        tw = self.regular_weights[target_indices]
        sp = self.regular_points[source_face]
        sw = self.regular_weights[source_face]
        pair_keys = target_indices.astype(np.int64) * self.face_count + np.int64(
            source_face
        )
        is_exc, safe_pos = self._lookup_exceptions(pair_keys)
        diff = tp[:, :, None, :] - sp[None, None, :, :]
        radii = np.linalg.norm(diff, axis=-1)
        safe_radii = np.where(is_exc[:, None, None], 1.0, radii)
        if np.any(safe_radii <= 0.0):
            raise ValueError("Admissible scalar blocks cannot contain coincident points.")
        kernel = 1.0 / (4.0 * pi * safe_radii)
        regular = np.sum(tw[:, :, None] * sw[None, None, :] * kernel, axis=(1, 2))
        values = (
            np.where(is_exc, self.exception_values[safe_pos], regular)
            if self.exception_keys.size > 0
            else regular
        )
        if formulation == "strong":
            values = values / self.areas[target_indices]
        return values

    def _lookup_exceptions(
        self, pair_keys: np.ndarray, /
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.exception_keys.size == 0:
            zeros = np.zeros((pair_keys.size,), dtype=np.int64)
            return np.zeros((pair_keys.size,), dtype=np.bool_), zeros
        positions = np.searchsorted(self.exception_keys, pair_keys)
        safe_positions = np.minimum(positions, self.exception_keys.size - 1)
        matched = (positions < self.exception_keys.size) & (
            self.exception_keys[safe_positions] == pair_keys
        )
        return matched, safe_positions


def _pack_near_plan(
    near_blocks: tuple[BEMLocalBlock3D, ...],
    face_count: int,
    dtype: np.dtype,
    /,
) -> ScalarNearExecutionPlan3D | None:
    count = len(near_blocks)
    if count == 0:
        return None
    max_m = max(block.values.shape[0] for block in near_blocks)
    max_n = max(block.values.shape[1] for block in near_blocks)
    chunk_size = min(count, _NEAR_CHUNK_SIZE)
    num_chunks = (count + chunk_size - 1) // chunk_size
    padded_count = num_chunks * chunk_size
    target_indices = np.full((padded_count, max_m), face_count, dtype=np.int32)
    source_indices = np.full((padded_count, max_n), face_count, dtype=np.int32)
    values = np.zeros((padded_count, max_m, max_n), dtype=dtype)
    for idx, block in enumerate(near_blocks):
        m, n = block.values.shape
        target_indices[idx, :m] = np.asarray(block.target_indices, dtype=np.int32)
        source_indices[idx, :n] = np.asarray(block.source_indices, dtype=np.int32)
        values[idx, :m, :n] = np.asarray(block.values, dtype=dtype)
    return ScalarNearExecutionPlan3D(
        target_indices=jnp.asarray(
            target_indices.reshape((num_chunks, chunk_size, max_m))
        ),
        source_indices=jnp.asarray(
            source_indices.reshape((num_chunks, chunk_size, max_n))
        ),
        values=jnp.asarray(values.reshape((num_chunks, chunk_size, max_m, max_n))),
    )


def _pack_h_plan(
    h_entries: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    face_count: int,
    dtype: np.dtype,
    /,
) -> ScalarHExecutionPlan3D | None:
    if not h_entries:
        return None
    grouped: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for depth_key, tgt_idx, src_idx, left_f, right_f in h_entries:
        grouped.setdefault(depth_key, []).append((tgt_idx, src_idx, left_f, right_f))
    buckets: list[ScalarHBucket3D] = []
    for depth_key in sorted(grouped):
        items = grouped[depth_key]
        count = len(items)
        max_m = max(item[0].size for item in items)
        max_n = max(item[1].size for item in items)
        max_r = max(1, max(item[2].shape[1] for item in items))
        chunk_size = min(count, _H_CHUNK_SIZE)
        num_chunks = (count + chunk_size - 1) // chunk_size
        padded = num_chunks * chunk_size
        tgt_arr = np.full((padded, max_m), face_count, dtype=np.int32)
        src_arr = np.full((padded, max_n), face_count, dtype=np.int32)
        left_arr = np.zeros((padded, max_m, max_r), dtype=dtype)
        right_arr = np.zeros((padded, max_n, max_r), dtype=dtype)
        for idx, (tgt_idx, src_idx, left_f, right_f) in enumerate(items):
            m, r = left_f.shape
            n = right_f.shape[0]
            tgt_arr[idx, :m] = tgt_idx
            src_arr[idx, :n] = src_idx
            if r > 0:
                left_arr[idx, :m, :r] = left_f
                right_arr[idx, :n, :r] = right_f
        buckets.append(
            ScalarHBucket3D(
                target_indices=jnp.asarray(
                    tgt_arr.reshape((num_chunks, chunk_size, max_m))
                ),
                source_indices=jnp.asarray(
                    src_arr.reshape((num_chunks, chunk_size, max_n))
                ),
                left_factors=jnp.asarray(
                    left_arr.reshape((num_chunks, chunk_size, max_m, max_r))
                ),
                right_factors=jnp.asarray(
                    right_arr.reshape((num_chunks, chunk_size, max_n, max_r))
                ),
            )
        )
    return ScalarHExecutionPlan3D(buckets=tuple(buckets))


def _pack_h2_plan(
    clusters: list[_HostCluster],
    nested: _NestedBasisHostData,
    couplings: list[tuple[int, int, np.ndarray]],
    face_count: int,
    dtype: np.dtype,
    /,
) -> ScalarH2ExecutionPlan3D | None:
    if not couplings:
        return None
    cluster_count = len(clusters)
    max_rank = max(1, max(nested.cluster_ranks))
    leaf_ids = sorted(nested.leaf_bases)
    max_leaf_size = max(clusters[idx].indices.size for idx in leaf_ids)
    leaf_face_indices = np.full(
        (len(leaf_ids), max_leaf_size), face_count, dtype=np.int32
    )
    leaf_bases = np.zeros((len(leaf_ids), max_leaf_size, max_rank), dtype=dtype)
    for pos, leaf_id in enumerate(leaf_ids):
        basis = nested.leaf_bases[leaf_id]
        m, k = basis.shape
        leaf_face_indices[pos, :m] = clusters[leaf_id].indices
        leaf_bases[pos, :m, :k] = basis

    edges_by_depth: dict[int, list[tuple[int, int, np.ndarray]]] = {}
    for parent_id, parent in enumerate(clusters):
        for child_id in parent.children:
            child_depth = clusters[child_id].depth
            edges_by_depth.setdefault(child_depth, []).append(
                (child_id, parent_id, nested.child_transfers[child_id])
            )
    transfer_levels: list[ScalarH2TransferLevel3D] = []
    for depth in sorted(edges_by_depth):
        edges = edges_by_depth[depth]
        child_ids = np.asarray([edge[0] for edge in edges], dtype=np.int32)
        parent_ids = np.asarray([edge[1] for edge in edges], dtype=np.int32)
        matrices = np.zeros((len(edges), max_rank, max_rank), dtype=dtype)
        for pos, (_, _, mat) in enumerate(edges):
            k_c, k_p = mat.shape
            matrices[pos, :k_c, :k_p] = mat
        transfer_levels.append(
            ScalarH2TransferLevel3D(
                child_clusters=jnp.asarray(child_ids),
                parent_clusters=jnp.asarray(parent_ids),
                transfer_matrices=jnp.asarray(matrices),
            )
        )

    m2l_count = len(couplings)
    chunk_size = min(m2l_count, _M2L_CHUNK_SIZE)
    num_chunks = (m2l_count + chunk_size - 1) // chunk_size
    padded = num_chunks * chunk_size
    m2l_tgt = np.full((padded,), cluster_count, dtype=np.int32)
    m2l_src = np.full((padded,), cluster_count, dtype=np.int32)
    m2l_mat = np.zeros((padded, max_rank, max_rank), dtype=dtype)
    for pos, (tgt_id, src_id, mat) in enumerate(couplings):
        k_t, k_s = mat.shape
        m2l_tgt[pos] = tgt_id
        m2l_src[pos] = src_id
        m2l_mat[pos, :k_t, :k_s] = mat

    return ScalarH2ExecutionPlan3D(
        leaf_cluster_ids=jnp.asarray(np.asarray(leaf_ids, dtype=np.int32)),
        leaf_face_indices=jnp.asarray(leaf_face_indices),
        leaf_bases=jnp.asarray(leaf_bases),
        transfer_levels=tuple(transfer_levels),
        m2l_target_clusters=jnp.asarray(m2l_tgt.reshape((num_chunks, chunk_size))),
        m2l_source_clusters=jnp.asarray(m2l_src.reshape((num_chunks, chunk_size))),
        m2l_matrices=jnp.asarray(
            m2l_mat.reshape((num_chunks, chunk_size, max_rank, max_rank))
        ),
        cluster_count=cluster_count,
        rank=max_rank,
    )


def _plan_resident_bytes(
    near_plan: ScalarNearExecutionPlan3D | None,
    h_plan: ScalarHExecutionPlan3D | None,
    h2_plan: ScalarH2ExecutionPlan3D | None,
    inverse_areas: Array,
    /,
) -> int:
    total = inverse_areas.size * inverse_areas.dtype.itemsize
    if near_plan is not None:
        total += (
            near_plan.values.size * near_plan.values.dtype.itemsize
            + near_plan.target_indices.size * near_plan.target_indices.dtype.itemsize
            + near_plan.source_indices.size * near_plan.source_indices.dtype.itemsize
        )
    if h_plan is not None:
        for bucket in h_plan.buckets:
            total += (
                bucket.left_factors.size * bucket.left_factors.dtype.itemsize
                + bucket.right_factors.size * bucket.right_factors.dtype.itemsize
                + bucket.target_indices.size * bucket.target_indices.dtype.itemsize
                + bucket.source_indices.size * bucket.source_indices.dtype.itemsize
            )
    if h2_plan is not None:
        total += (
            h2_plan.leaf_bases.size * h2_plan.leaf_bases.dtype.itemsize
            + h2_plan.leaf_face_indices.size * h2_plan.leaf_face_indices.dtype.itemsize
            + h2_plan.leaf_cluster_ids.size * h2_plan.leaf_cluster_ids.dtype.itemsize
            + h2_plan.m2l_matrices.size * h2_plan.m2l_matrices.dtype.itemsize
            + h2_plan.m2l_target_clusters.size
            * h2_plan.m2l_target_clusters.dtype.itemsize
            + h2_plan.m2l_source_clusters.size
            * h2_plan.m2l_source_clusters.dtype.itemsize
        )
        for level in h2_plan.transfer_levels:
            total += (
                level.transfer_matrices.size * level.transfer_matrices.dtype.itemsize
                + level.child_clusters.size * level.child_clusters.dtype.itemsize
                + level.parent_clusters.size * level.parent_clusters.dtype.itemsize
            )
    return total


def _provider_name(algorithm: ScalarFastAlgorithm3D, /) -> str:
    match algorithm:
        case "fmm":
            return "laplace-fmm-3d"
        case "h-matrix":
            return "scalar-h-matrix-3d"
        case "h2-matrix":
            return "scalar-h2-matrix-3d"
        case unknown:
            assert_never(unknown)


def _galerkin_block_aca(
    evaluator: _GalerkinBlockEvaluator3D,
    t_idx: np.ndarray,
    s_idx: np.ndarray,
    formulation: BoundaryGalerkinFormulation,
    *,
    tolerance: float,
    maximum_rank: int,
    use_native: bool,
) -> tuple[np.ndarray, np.ndarray, int, float, bool]:
    if use_native:
        native = aca_bem_galerkin_block(
            regular_points=evaluator.regular_points,
            regular_weights=evaluator.regular_weights,
            exception_keys=evaluator.exception_keys,
            exception_values=evaluator.exception_values,
            areas=evaluator.areas,
            strong_formulation=formulation == "strong",
            target_indices=t_idx,
            source_indices=s_idx,
            tolerance=tolerance,
            maximum_rank=maximum_rank,
            recompress=True,
        )
        return (
            np.asarray(native.left_factor, dtype=np.float64),
            np.asarray(native.right_factor, dtype=np.float64),
            native.rank,
            native.estimated_relative_error,
            native.converged,
        )

    def eval_row(row: int, ti: np.ndarray = t_idx, si: np.ndarray = s_idx) -> np.ndarray:
        return evaluator.evaluate_row(ti, si, row, formulation)

    def eval_col(col: int, ti: np.ndarray = t_idx, si: np.ndarray = s_idx) -> np.ndarray:
        return evaluator.evaluate_column(ti, si, col, formulation)

    aca = partially_pivoted_aca(
        t_idx.size,
        s_idx.size,
        eval_row,
        eval_col,
        tolerance=tolerance,
        maximum_rank=maximum_rank,
        recompress=True,
    )
    return (
        np.asarray(aca.left_factor, dtype=np.float64),
        np.asarray(aca.right_factor, dtype=np.float64),
        aca.rank,
        aca.estimated_relative_error,
        aca.converged,
    )


def _compress_h_blocks(
    clusters: list[_HostCluster],
    far_pairs: list[tuple[int, int]],
    evaluator: _GalerkinBlockEvaluator3D,
    policy: ScalarFastPolicy3D,
    /,
) -> tuple[
    list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    int,
    float,
]:
    entries: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    maximum_rank = 0
    maximum_error = 0.0
    use_native = integral_compute_available()
    for target_index, source_index in far_pairs:
        target = clusters[target_index]
        source = clusters[source_index]
        t_idx = target.indices
        s_idx = source.indices
        left_host, right_host, rank, rel_err, converged = _galerkin_block_aca(
            evaluator,
            t_idx,
            s_idx,
            policy.formulation,
            tolerance=policy.tolerance,
            maximum_rank=policy.maximum_rank,
            use_native=use_native,
        )
        if not converged:
            raise ValueError(
                "H-matrix far block exhausted maximum_rank without meeting tolerance."
            )
        if rel_err > policy.tolerance:
            raise ValueError("H-matrix far block did not meet tolerance.")
        depth_key = max(target.depth, source.depth)
        entries.append((depth_key, t_idx, s_idx, left_host, right_host))
        maximum_rank = max(maximum_rank, rank)
        maximum_error = max(maximum_error, rel_err)
    return entries, maximum_rank, maximum_error


def _compress_h2_couplings(
    clusters: list[_HostCluster],
    far_pairs: list[tuple[int, int]],
    nested: _NestedBasisHostData,
    evaluator: _GalerkinBlockEvaluator3D,
    areas: np.ndarray,
    policy: ScalarFastPolicy3D,
    algorithm: ScalarFastAlgorithm3D,
    /,
) -> tuple[list[tuple[int, int, np.ndarray]], int, float]:
    couplings: list[tuple[int, int, np.ndarray]] = []
    maximum_rank = 0
    maximum_error = 0.0
    tiny = float(np.finfo(np.float64).tiny)
    aca_tol = min(0.25 * policy.tolerance, policy.tolerance)
    use_native = integral_compute_available()

    for target_index, source_index in far_pairs:
        target = clusters[target_index]
        source = clusters[source_index]
        t_idx = target.indices
        s_idx = source.indices
        u_aca, v_aca, aca_rank, aca_rel_err, converged = _galerkin_block_aca(
            evaluator,
            t_idx,
            s_idx,
            "weak",
            tolerance=aca_tol,
            maximum_rank=policy.maximum_rank,
            use_native=use_native,
        )
        if not converged:
            raise ValueError(
                f"{algorithm} far block exhausted maximum_rank during ACA compression."
            )
        if aca_rank == 0:
            coupling = np.zeros(
                (
                    nested.cluster_ranks[target_index],
                    nested.cluster_ranks[source_index],
                ),
                dtype=np.float64,
            )
            relative_error = 0.0
        else:
            c_u = _project_onto_cluster(target_index, u_aca, clusters, nested)
            c_v = _project_onto_cluster(source_index, v_aca, clusters, nested)
            coupling = c_u @ c_v.T
            u_par = _lift_from_cluster(target_index, c_u, clusters, nested)
            v_par = _lift_from_cluster(source_index, c_v, clusters, nested)
            u_perp = u_aca - u_par
            v_perp = v_aca - v_par
            if policy.formulation == "strong":
                inv_a = 1.0 / areas[t_idx]
                u_scale = u_aca * inv_a[:, None]
                u_par_scale = u_par * inv_a[:, None]
                u_perp_scale = u_perp * inv_a[:, None]
            else:
                u_scale = u_aca
                u_par_scale = u_par
                u_perp_scale = u_perp
            block_norm_sq = max(
                float(np.sum((u_scale.T @ u_scale) * (v_aca.T @ v_aca))),
                tiny * tiny,
            )
            a_err = np.hstack((u_par_scale, u_perp_scale))
            b_err = np.hstack((v_perp, v_aca))
            err_norm_sq = max(
                float(np.sum((a_err.T @ a_err) * (b_err.T @ b_err))),
                0.0,
            )
            proj_rel_error = sqrt(err_norm_sq / block_norm_sq)
            relative_error = aca_rel_err + proj_rel_error
        if relative_error > policy.tolerance:
            raise ValueError(
                f"{algorithm} interpolation order did not meet the block tolerance."
            )
        couplings.append((target_index, source_index, coupling))
        maximum_rank = max(
            maximum_rank,
            nested.cluster_ranks[target_index],
            nested.cluster_ranks[source_index],
        )
        maximum_error = max(maximum_error, relative_error)
    return couplings, maximum_rank, maximum_error


def _prepare_scalar_fast_provider_3d(
    prepared: LaplaceSingleLayerDP0Galerkin3D,
    algorithm: ScalarFastAlgorithm3D,
    policy: ScalarFastPolicy3D | None,
    /,
) -> PreparedScalarFastProvider3D:
    if not isinstance(prepared, LaplaceSingleLayerDP0Galerkin3D):
        raise TypeError("3-D scalar fast providers require Laplace DP0 Galerkin data.")
    algorithm = parse(algorithm, ScalarFastAlgorithm3D, "algorithm")
    selected = ScalarFastPolicy3D() if policy is None else policy
    if not isinstance(selected, ScalarFastPolicy3D):
        raise TypeError("policy must be ScalarFastPolicy3D or None.")

    triangle_mesh = prepared._binding.region.triangle_mesh
    vertices = np.asarray(triangle_mesh.vertices, dtype=np.float64)
    faces = np.asarray(triangle_mesh.faces, dtype=np.int32)
    centroids = np.mean(vertices[faces], axis=1)
    areas = np.asarray(prepared.face_areas, dtype=np.float64)
    operator_dtype = np.dtype(prepared.face_areas.dtype)

    exact = LaplaceDP0ExactNearProvider3D(
        prepared,
        formulation=selected.formulation,
        max_block_entries=selected.maximum_block_entries,
        max_block_workspace_bytes=selected.maximum_resident_bytes,
    )
    pair_data = exact.weak.pair_data
    regular_points = np.asarray(pair_data.regular_points, dtype=np.float64)
    regular_weights = np.asarray(pair_data.regular_weights, dtype=np.float64)
    exception_keys = np.asarray(pair_data.exception_keys, dtype=np.int64)
    exception_values = np.asarray(pair_data.values, dtype=np.float64)

    clusters_host, root = _cluster_tree(centroids, regular_points, selected)
    far_pairs, near_pairs = _block_partition(clusters_host, root, selected)
    near_blocks = tuple(
        exact.local_block(
            clusters_host[target].indices,
            clusters_host[source].indices,
        )
        for target, source in near_pairs
    )
    near_plan = _pack_near_plan(near_blocks, prepared.face_count, operator_dtype)
    evaluator = _GalerkinBlockEvaluator3D(
        regular_points=regular_points,
        regular_weights=regular_weights,
        exception_keys=exception_keys,
        exception_values=exception_values,
        areas=areas,
        face_count=prepared.face_count,
    )

    h_plan: ScalarHExecutionPlan3D | None = None
    h2_plan: ScalarH2ExecutionPlan3D | None = None
    nested_defect = 0.0
    match algorithm:
        case "h-matrix":
            h_entries, maximum_rank, maximum_error = _compress_h_blocks(
                clusters_host, far_pairs, evaluator, selected
            )
            h_plan = _pack_h_plan(h_entries, prepared.face_count, operator_dtype)
        case "fmm" | "h2-matrix":
            exponents = _monomial_exponents(
                selected.interpolation_order, selected.maximum_rank
            )
            nested = _build_nested_h2_bases(
                clusters_host, regular_points, regular_weights, exponents
            )
            nested_defect = nested.nested_defect
            couplings, maximum_rank, maximum_error = _compress_h2_couplings(
                clusters_host,
                far_pairs,
                nested,
                evaluator,
                areas,
                selected,
                algorithm,
            )
            h2_plan = _pack_h2_plan(
                clusters_host, nested, couplings, prepared.face_count, operator_dtype
            )
        case unknown:
            assert_never(unknown)

    inverse_areas = jnp.reciprocal(prepared.face_areas)
    resident_bytes = _plan_resident_bytes(near_plan, h_plan, h2_plan, inverse_areas)
    if resident_bytes > selected.maximum_resident_bytes:
        raise ValueError("Fast BEM prepared storage exceeds maximum_resident_bytes.")

    envelope = BEMExecutionEnvelope(
        ambient_dimension=3,
        pde="laplace",
        geometry="closed-oriented-triangular-surface",
        formulation=f"dp0-galerkin-single-layer-{selected.formulation}",
        provider=_provider_name(algorithm),
        precision=operator_dtype.name,
        resource_evidence=(
            f"clusters={len(clusters_host)}",
            f"far-blocks={len(far_pairs)}",
            f"exact-near-blocks={len(near_blocks)}",
            f"resident-bytes={resident_bytes}",
        ),
        error_evidence=(
            f"maximum-independent-block-relative-error={maximum_error}",
            "exact-near-prepared-quadrature-parity",
            "partially-pivoted-aca-far-compression",
        ),
        non_goals=(
            "continuum-error-certification",
            "unbounded-rank-or-order",
            "geometry-derivatives-across-tree-or-admissibility-changes",
        ),
        accelerated=True,
    )
    evidence_id = canonical_fingerprint(
        {
            "kind": "scalar-fast-evidence-3d",
            "algorithm": algorithm,
            "policy": selected.policy_id,
            "envelope": envelope.envelope_id,
            "clusters": len(clusters_host),
            "far": len(far_pairs),
            "near": len(near_blocks),
            "rank": maximum_rank,
            "resident_bytes": resident_bytes,
            "maximum_error": maximum_error,
            "nested_defect": nested_defect,
        }
    )
    evidence = ScalarFastEvidence3D(
        algorithm=algorithm,
        cluster_count=len(clusters_host),
        far_block_count=len(far_pairs),
        exact_near_block_count=len(near_blocks),
        maximum_depth=max(cluster.depth for cluster in clusters_host),
        maximum_active_rank=maximum_rank,
        resident_bytes=resident_bytes,
        maximum_block_relative_error=maximum_error,
        maximum_nested_transfer_defect=nested_defect,
        exact_near=True,
        global_dense_materialized=False,
        evidence_id=evidence_id,
    )
    provider_id = canonical_fingerprint(
        {
            "kind": "prepared-scalar-fast-provider-3d",
            "algorithm": algorithm,
            "operator": prepared.weak_operator.operator_id,
            "formulation": selected.formulation,
            "policy": selected.policy_id,
            "evidence": evidence_id,
        }
    )
    return PreparedScalarFastProvider3D(
        h_plan=h_plan,
        h2_plan=h2_plan,
        near_plan=near_plan,
        inverse_areas=inverse_areas,
        evidence=evidence,
        envelope=envelope,
        algorithm=algorithm,
        formulation=selected.formulation,
        face_count=prepared.face_count,
        provider_id=provider_id,
    )


def prepare_scalar_fmm_provider_3d(
    prepared: LaplaceSingleLayerDP0Galerkin3D,
    policy: ScalarFastPolicy3D | None = None,
    /,
) -> PreparedScalarFastProvider3D:
    """Prepare a bounded kernel-independent multilevel Laplace FMM action."""

    return _prepare_scalar_fast_provider_3d(prepared, "fmm", policy)


def prepare_scalar_h_matrix_provider_3d(
    prepared: LaplaceSingleLayerDP0Galerkin3D,
    policy: ScalarFastPolicy3D | None = None,
    /,
) -> PreparedScalarFastProvider3D:
    """Prepare a bounded adaptive low-rank H-matrix action."""

    return _prepare_scalar_fast_provider_3d(prepared, "h-matrix", policy)


def prepare_scalar_h2_matrix_provider_3d(
    prepared: LaplaceSingleLayerDP0Galerkin3D,
    policy: ScalarFastPolicy3D | None = None,
    /,
) -> PreparedScalarFastProvider3D:
    """Prepare a bounded nested-basis H² action."""

    return _prepare_scalar_fast_provider_3d(prepared, "h2-matrix", policy)


__all__ = [
    "ACAFactorizationResult",
    "PreparedScalarFastProvider3D",
    "ScalarFastAlgorithm3D",
    "ScalarFastEvidence3D",
    "ScalarFastPolicy3D",
    "partially_pivoted_aca",
    "prepare_scalar_fmm_provider_3d",
    "prepare_scalar_h_matrix_provider_3d",
    "prepare_scalar_h2_matrix_provider_3d",
]
