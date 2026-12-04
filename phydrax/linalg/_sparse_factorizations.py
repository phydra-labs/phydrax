#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
from functools import partial
from hashlib import sha256
from math import isfinite, isqrt, prod, sqrt
from numbers import Integral
from typing import Any, Literal, NoReturn, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax._src import dispatch
from jax._src.core import ShapedArray
from jax.extend import core as jex_core
from jax.interpreters import ad, batching, mlir
from jax.typing import ArrayLike, DTypeLike

from .._compute._sparse import (
    ffi_sparse_csr_elim,
    ffi_supernodal_admit,
    ffi_supernodal_factor,
    ffi_supernodal_product,
    ffi_supernodal_solve,
    ffi_supernodal_tangent,
    sparse_cpu_available,
    sparse_cpu_ffi_available,
    sparse_ilu_symbolic,
    SparseSymbolicRefusal,
)
from .._dtype_names import (
    accumulation_dtype_for,
    canonical_dtype,
    format_embeds,
    is_precision_dtype,
    join_precision_dtype,
    precision_dtype_name,
    strictly_narrower,
)
from .._strict import StrictModule
from ..typing import parse
from . import _sparse_supernodal as _supernodal
from ._properties import LinearCapabilityError
from ._sparse_contract import AbstractSparseLinearOperator, SparseStorage
from ._sparse_ordering import (
    _order_pattern,
    _pattern_identifier,
    _validated_pattern,
    _WorkMeter,
    PreparedSparseOrdering,
    SparseOrdering,
    SparseOrderingPolicy,
)
from ._sparse_supernodal import SupernodalAnalysis
from ._sparse_triangular import (
    _cusparse_precond_available,
    _is_cpu_target,
    analyze_sparse_triangular,
    solve_sparse_triangular,
    SparseTriangularAnalysis,
    SparseTriangularStatus,
)


_NATIVE_SPARSE_DTYPES = frozenset(
    (
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.complex64),
        np.dtype(np.complex128),
    )
)
_ORIGINAL_SUPERNODAL_FACTOR = _supernodal.factor_values
_ORIGINAL_SUPERNODAL_SOLVE = _supernodal.solve_values
_ORIGINAL_SUPERNODAL_TANGENT = _supernodal.tangent_values
_ORIGINAL_SUPERNODAL_PRODUCT = _supernodal.symmetric_product


def _use_supernodal_cpu_ffi(
    dtype: DTypeLike,
    original: object,
    current: object,
    *arrays: Array,
) -> bool:
    return (
        current is original
        and np.dtype(dtype) in _NATIVE_SPARSE_DTYPES
        and sparse_cpu_ffi_available()
        and _is_cpu_target(*arrays)
    )


SparseFactorizationKind: TypeAlias = Literal["auto", "lu", "cholesky"]


class SparseFactorizationStatus(IntEnum):
    SUCCESS = 0
    ZERO_PIVOT = 1
    NONPOSITIVE_PIVOT = 2
    NONFINITE = 3


class SparseFactorizationPolicy(StrictModule):
    """Symbolic fill, ordering, dropping, and explicit pivot-replacement policy.

    ``ordering`` selects the symmetric fill-reducing ordering owned by
    `prepare_sparse_ordering`; its work is charged to ``max_symbolic_work``.
    """

    kind: SparseFactorizationKind = eqx.field(static=True)
    ordering: SparseOrdering = eqx.field(static=True)
    fill_level: int | None = eqx.field(static=True)
    drop_tolerance: float = eqx.field(static=True)
    maximum_fill_per_row: int | None = eqx.field(static=True)
    pivot_tolerance: float = eqx.field(static=True)
    diagonal_shift: float = eqx.field(static=True)
    allow_pivot_replacement: bool = eqx.field(static=True)
    replacement_value: float = eqx.field(static=True)
    max_factor_nnz: int = eqx.field(static=True)
    max_factor_bytes: int = eqx.field(static=True)
    max_symbolic_work: int = eqx.field(static=True)

    def __init__(
        self,
        kind: SparseFactorizationKind = "auto",
        /,
        *,
        ordering: SparseOrdering = "natural",
        fill_level: int | None = None,
        drop_tolerance: float = 0.0,
        maximum_fill_per_row: int | None = None,
        pivot_tolerance: float = 0.0,
        diagonal_shift: float = 0.0,
        allow_pivot_replacement: bool = False,
        replacement_value: float = 1e-12,
        max_factor_nnz: int = 2_000_000,
        max_factor_bytes: int = 256 * 1024 * 1024,
        max_symbolic_work: int = 512_000_000,
    ) -> None:
        kind = parse(kind, SparseFactorizationKind, "kind")
        ordering = parse(ordering, SparseOrdering, "ordering")
        fill = None if fill_level is None else int(fill_level)
        maximum_fill = None if maximum_fill_per_row is None else int(maximum_fill_per_row)
        resource_limits = {
            "max_factor_nnz": max_factor_nnz,
            "max_factor_bytes": max_factor_bytes,
            "max_symbolic_work": max_symbolic_work,
        }
        for name, value in resource_limits.items():
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be a host integer.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        if fill is not None and fill < 0:
            raise ValueError("fill_level must be non-negative or None.")
        if maximum_fill is not None and maximum_fill < 0:
            raise ValueError("maximum_fill_per_row must be non-negative or None.")
        numeric = tuple(
            float(value)
            for value in (
                drop_tolerance,
                pivot_tolerance,
                diagonal_shift,
                replacement_value,
            )
        )
        if any(not isfinite(value) for value in numeric):
            raise ValueError("Sparse factorization numeric policies must be finite.")
        if numeric[0] < 0.0 or numeric[1] < 0.0 or numeric[2] < 0.0:
            raise ValueError("Drop, pivot, and shift tolerances must be non-negative.")
        if numeric[3] <= 0.0:
            raise ValueError("replacement_value must be positive.")
        self.kind = kind
        self.ordering = ordering
        self.fill_level = fill
        self.drop_tolerance = numeric[0]
        self.maximum_fill_per_row = maximum_fill
        self.pivot_tolerance = numeric[1]
        self.diagonal_shift = numeric[2]
        self.allow_pivot_replacement = bool(allow_pivot_replacement)
        self.replacement_value = numeric[3]
        self.max_factor_nnz = int(max_factor_nnz)
        self.max_factor_bytes = int(max_factor_bytes)
        self.max_symbolic_work = int(max_symbolic_work)


class SparseEliminationSchedule(StrictModule):
    """Pivot-by-pivot factor pattern of incomplete and static-pivot LU plans.

    It stores only the factor pattern: CSR rows of the combined factor and a
    column-major index of its strictly lower entries. The numeric kernel
    derives every elimination target at runtime from that pattern, so stored
    bytes scale with the factor nonzeros, not with the number of elimination
    updates. ``row_width``, ``column_width`` and ``upper_width`` bound the
    fixed per-pivot windows: the longest factor row, the longest strictly
    lower column, and the longest strictly upper row.
    """

    factor_indices: Array
    factor_indptr: Array
    factor_rows: Array
    input_positions: Array
    input_conjugate: Array
    column_positions: Array
    column_offsets: Array
    lower_positions: Array
    upper_positions: Array | None
    lower_analysis: SparseTriangularAnalysis
    upper_analysis: SparseTriangularAnalysis | None
    row_width: int = eqx.field(static=True)
    column_width: int = eqx.field(static=True)
    upper_width: int = eqx.field(static=True)


class SparseFactorizationPlan(StrictModule):
    """Immutable host symbolic plan for refreshable sparse LU or Cholesky values.

    Complete Cholesky plans (``fill_level=None``, no dropping) carry a
    ``supernodal`` analysis: elimination tree, column counts and relaxed
    supernodes, factored by dense multifrontal blocks into column-major
    supernode panels. Incomplete and LU plans carry an ``elimination``
    schedule factored pivot by pivot on the combined CSR factor pattern.
    ``factor_size`` is the length of the numeric factor values,
    ``factor_nnz`` the structural nonzeros of the factor, and
    ``factor_flops`` the floating-point operations of one numeric refresh
    (zero where the pattern alone does not determine them).
    ``diagonal_positions[k]`` locates pivot ``k`` in the factor values.
    Supernodal plans also carry ``entry_routes`` (rows: input position,
    original row, original column) and ``entry_conjugate`` for the one stored
    entry per symmetric pair that the factor reads, so solves differentiate
    through the factored operator itself.
    ``ordering_id`` identifies the symmetric ordering ``permutation`` and
    ``ordering_work`` is its share of ``symbolic_work``.
    ``value_dtype`` fixes the numeric dtype admitted by the resource estimate;
    numeric refresh cannot widen retained factor or workspace allocations.
    ``accumulation_dtype`` fixes the working precision used during elimination
    and triangular substitution (at least ``float32`` for narrower real factors).
    """

    permutation: Array
    inverse_permutation: Array
    diagonal_positions: Array
    elimination: SparseEliminationSchedule | None
    entry_routes: Array | None
    entry_conjugate: Array | None
    shape: tuple[int, int] = eqx.field(static=True)
    batch_shape: tuple[int, ...] = eqx.field(static=True)
    kind: Literal["lu", "cholesky"] = eqx.field(static=True)
    policy: SparseFactorizationPolicy = eqx.field(static=True)
    input_pattern_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    input_nnz: int = eqx.field(static=True)
    factor_nnz: int = eqx.field(static=True)
    factor_size: int = eqx.field(static=True)
    factor_bytes: int = eqx.field(static=True)
    factor_flops: int = eqx.field(static=True)
    symbolic_work: int = eqx.field(static=True)
    ordering_id: str = eqx.field(static=True)
    ordering_work: int = eqx.field(static=True)
    value_dtype: str = eqx.field(static=True)
    accumulation_dtype: str = eqx.field(static=True)
    input_dtype: str = eqx.field(static=True)
    supernodal: SupernodalAnalysis | None = eqx.field(static=True, default=None)
    storage_plan: Any = None


class SparseFactorizationDiagnostics(StrictModule):
    """Numerical refresh evidence for one fixed symbolic factor pattern.

    ``rejected_pivots`` counts pivots that failed the acceptance test
    (non-positive or non-finite for Cholesky, below tolerance for LU), whether
    or not they were replaced; a positive count refutes definiteness.
    """

    minimum_pivot: Array
    replaced_pivots: Array
    rejected_pivots: Array
    dropped_entries: Array
    input_nonzeros: Array
    factor_nonzeros: Array
    fill_ratio: Array
    finite: Array


class SparseFactorizationSolveResult(StrictModule):
    """Sparse-factor solve with factor and triangular status evidence."""

    value: Array
    status: Array
    factorization_status: Array
    lower_status: Array
    upper_status: Array

    @property
    def success(self) -> Array:
        return self.status == int(SparseFactorizationStatus.SUCCESS)


class PreparedSparseFactorization(StrictModule):
    """Refreshable sparse factor values paired with immutable symbolic analysis.

    Supernodal factors keep the refreshed ``input_values``: their solves are
    implicit linear solves whose derivatives with respect to the values and
    right-hand sides are solves with the same prepared panels, in forward and
    reverse mode and at every order, so no derivative refactors the values.
    The factor panels and minimum pivot differentiate in forward mode at every
    order from the stored panels; reverse mode through them raises
    `SparseFactorDerivativeError`.
    """

    plan: SparseFactorizationPlan
    factor_values: Array
    status: Array
    diagnostics: SparseFactorizationDiagnostics
    factorization_id: str = eqx.field(static=True)
    input_values: Array | None = None

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.plan.batch_shape

    def solve(
        self,
        right_hand_side: ArrayLike,
        /,
        *,
        adjoint: bool = False,
    ) -> SparseFactorizationSolveResult:
        """Solve with the prepared factors, optionally for the conjugate transpose."""
        rhs = jnp.asarray(right_hand_side)
        size = self.plan.shape[0]
        shared_vector = rhs.shape == (size,)
        batched_vector = rhs.shape == self.batch_shape + (size,)
        shared_matrix = rhs.ndim == 2 and rhs.shape[0] == size
        batched_matrix = (
            rhs.ndim == len(self.batch_shape) + 2
            and rhs.shape[: len(self.batch_shape)] == self.batch_shape
            and rhs.shape[-2] == size
        )
        if shared_vector:
            rhs = jnp.broadcast_to(rhs, self.batch_shape + (size,))[..., None]
            vector_input = True
        elif batched_vector:
            rhs = rhs[..., None]
            vector_input = True
        elif shared_matrix:
            rhs = jnp.broadcast_to(rhs, self.batch_shape + rhs.shape)
            vector_input = False
        elif batched_matrix:
            vector_input = False
        else:
            raise ValueError(
                "right_hand_side must have shape (n,), (n, k), batch_shape + (n,), or batch_shape + (n, k)."
            )
        batch_count = int(np.prod(self.batch_shape)) if self.batch_shape else 1
        factors = self.factor_values.reshape((batch_count, -1))
        statuses = self.status.reshape((batch_count,))
        right_hand_sides = rhs.reshape((batch_count, size, rhs.shape[-1]))
        if self.plan.supernodal is not None:
            if self.input_values is None:
                raise ValueError(
                    "A supernodal factorization must retain its input values."
                )
            # A Cholesky factor is Hermitian: the adjoint solve is the solve.
            plan = self.plan
            solution, (lower_status, upper_status) = jax.vmap(
                lambda factor_values, values, value: _supernodal_solve(
                    plan, factor_values, values, value
                )
            )(
                factors,
                self.input_values.reshape((batch_count, plan.input_nnz)),
                right_hand_sides,
            )
        else:
            schedule = self.plan.elimination
            if schedule is None:
                raise ValueError("Sparse factorization plan has no elimination schedule.")
            plan = self.plan
            solution, lower_status, upper_status = jax.vmap(
                lambda factor_values, value: _elimination_solve(
                    plan, schedule, factor_values, value, adjoint=adjoint
                )
            )(factors, right_hand_sides)
        status = _solve_status(statuses, lower_status, upper_status)
        value = solution.reshape(self.batch_shape + (size, rhs.shape[-1]))
        if vector_input:
            value = value[..., 0]
        return SparseFactorizationSolveResult(
            value=value,
            status=status.reshape(self.batch_shape),
            factorization_status=self.status,
            lower_status=lower_status.reshape(self.batch_shape),
            upper_status=upper_status.reshape(self.batch_shape),
        )


def _validate_solve_rhs_dtype(
    factor_dtype: np.dtype,
    rhs_dtype: np.dtype,
    /,
) -> None:
    if not jnp.issubdtype(rhs_dtype, jnp.inexact):
        raise TypeError("right_hand_side must use an inexact dtype.")
    if jnp.issubdtype(factor_dtype, jnp.complexfloating) != jnp.issubdtype(
        rhs_dtype, jnp.complexfloating
    ):
        raise TypeError(
            "Sparse factor values and right_hand_side must share real or complex kind; "
            f"got {factor_dtype.name} and {rhs_dtype.name}."
        )


def _elimination_solve_dtypes(
    plan: SparseFactorizationPlan,
    factor_dtype: np.dtype,
    rhs_dtype: np.dtype,
    /,
) -> tuple[np.dtype, np.dtype]:
    """Return ``(accumulation_dtype, output_dtype)`` for one elimination solve."""
    _validate_solve_rhs_dtype(factor_dtype, rhs_dtype)
    output_dtype = canonical_dtype(join_precision_dtype(factor_dtype, rhs_dtype))
    accum_dtype = canonical_dtype(
        join_precision_dtype(plan.accumulation_dtype, output_dtype)
    )
    return accum_dtype, output_dtype


def _elimination_solve(
    plan: SparseFactorizationPlan,
    schedule: SparseEliminationSchedule,
    factor_values: Array,
    value: Array,
    /,
    *,
    adjoint: bool,
) -> tuple[Array, Array, Array]:
    """Level-scheduled triangular sweeps of one pivot-by-pivot factor."""
    permuted_rhs = value[plan.permutation]
    lower_values = factor_values[schedule.lower_positions]
    tolerance = (
        sqrt(plan.policy.pivot_tolerance)
        if plan.kind == "cholesky"
        else plan.policy.pivot_tolerance
    )
    solve_accum, output_dtype = _elimination_solve_dtypes(
        plan, factor_values.dtype, permuted_rhs.dtype
    )
    # Keep the intermediate triangular solution in working accumulation dtype
    # across both sweeps so narrow formats such as float16 do not overflow or
    # truncate between L and U.
    rhs_work = permuted_rhs.astype(solve_accum)
    if plan.kind == "lu":
        lower_values = jnp.where(
            schedule.lower_analysis.row_indices == schedule.lower_analysis.indices,
            jnp.ones((), dtype=lower_values.dtype),
            lower_values,
        )
        if schedule.upper_analysis is None or schedule.upper_positions is None:
            raise ValueError("LU plan is missing upper triangular analysis.")
        upper_values = factor_values[schedule.upper_positions]
        if adjoint:
            upper = solve_sparse_triangular(
                schedule.upper_analysis,
                upper_values,
                rhs_work,
                pivot_tolerance=tolerance,
                adjoint=True,
                accumulation_dtype=solve_accum,
            )
            lower = solve_sparse_triangular(
                schedule.lower_analysis,
                lower_values,
                upper.value,
                pivot_tolerance=tolerance,
                adjoint=True,
                accumulation_dtype=solve_accum,
            )
            permuted_work = lower.value
        else:
            lower = solve_sparse_triangular(
                schedule.lower_analysis,
                lower_values,
                rhs_work,
                pivot_tolerance=tolerance,
                accumulation_dtype=solve_accum,
            )
            upper = solve_sparse_triangular(
                schedule.upper_analysis,
                upper_values,
                lower.value,
                pivot_tolerance=tolerance,
                accumulation_dtype=solve_accum,
            )
            permuted_work = upper.value
    else:
        lower = solve_sparse_triangular(
            schedule.lower_analysis,
            lower_values,
            rhs_work,
            pivot_tolerance=tolerance,
            accumulation_dtype=solve_accum,
        )
        upper = solve_sparse_triangular(
            schedule.lower_analysis,
            lower_values,
            lower.value,
            pivot_tolerance=tolerance,
            adjoint=True,
            accumulation_dtype=solve_accum,
        )
        permuted_work = upper.value
    permuted_solution = permuted_work.astype(output_dtype)
    cast_nonfinite = ~jnp.all(jnp.isfinite(permuted_solution))
    nonfinite_status = jnp.asarray(int(SparseTriangularStatus.NONFINITE), dtype=jnp.int32)
    lower_status = lower.status
    upper_status = upper.status
    if plan.kind == "lu" and adjoint:
        lower_status = jnp.where(cast_nonfinite, nonfinite_status, lower_status)
    else:
        upper_status = jnp.where(cast_nonfinite, nonfinite_status, upper_status)
    solution = (
        jnp.zeros_like(permuted_solution).at[plan.permutation].set(permuted_solution)
    )
    return solution, lower_status, upper_status


def _solve_status(
    factor_status: Array, lower_status: Array, upper_status: Array, /
) -> Array:
    """Combine factor and triangular sweep statuses; non-finite dominates."""
    triangular_success = (lower_status == int(SparseTriangularStatus.SUCCESS)) & (
        upper_status == int(SparseTriangularStatus.SUCCESS)
    )
    triangular_nonfinite = (lower_status == int(SparseTriangularStatus.NONFINITE)) | (
        upper_status == int(SparseTriangularStatus.NONFINITE)
    )
    # Any other non-success sweep status is a zero triangular pivot.
    triangular_status = jnp.where(
        triangular_nonfinite,
        int(SparseFactorizationStatus.NONFINITE),
        jnp.where(
            triangular_success,
            int(SparseFactorizationStatus.SUCCESS),
            int(SparseFactorizationStatus.ZERO_PIVOT),
        ),
    )
    any_nonfinite = (factor_status == int(SparseFactorizationStatus.NONFINITE)) | (
        triangular_status == int(SparseFactorizationStatus.NONFINITE)
    )
    return jnp.where(
        any_nonfinite,
        int(SparseFactorizationStatus.NONFINITE),
        jnp.where(
            factor_status != int(SparseFactorizationStatus.SUCCESS),
            factor_status,
            triangular_status,
        ),
    ).astype(jnp.int32)


@dataclass(frozen=True)
class _SupernodalSolveCallback:
    """Host supernodal sweeps over any leading batch axes of factors and RHS."""

    analysis: SupernodalAnalysis

    def __call__(
        self, factors: np.ndarray, right_hand_sides: np.ndarray, /
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        factors = np.asarray(factors)
        right_hand_sides = np.asarray(right_hand_sides)
        batch = np.broadcast_shapes(factors.shape[:-1], right_hand_sides.shape[:-2])
        factors = np.broadcast_to(factors, batch + factors.shape[-1:])
        right_hand_sides = np.broadcast_to(
            right_hand_sides, batch + right_hand_sides.shape[-2:]
        )
        dtype = np.result_type(factors.dtype, right_hand_sides.dtype)
        solutions = np.empty(batch + right_hand_sides.shape[-2:], dtype=dtype)
        lower = np.empty(batch, dtype=np.int32)
        upper = np.empty(batch, dtype=np.int32)
        for index in np.ndindex(*batch):
            solutions[index], lower[index], upper[index] = _supernodal.solve_values(
                self.analysis, factors[index], right_hand_sides[index]
            )
        return solutions, lower, upper


def _supernodal_matvec(
    plan: SparseFactorizationPlan, values: Array, value: Array, /
) -> Array:
    """``A x`` for the shifted Hermitian operator the supernodal factor reads."""
    if plan.entry_routes is None or plan.entry_conjugate is None:
        raise ValueError("A supernodal plan must carry its factored entry routes.")
    sources, rows, columns = plan.entry_routes
    entries = values[sources].astype(value.dtype)
    entries = jnp.where(plan.entry_conjugate, jnp.conj(entries), entries)
    mirrored = jnp.where(rows == columns, jnp.zeros((), entries.dtype), jnp.conj(entries))
    result = jnp.zeros_like(value).at[rows].add(entries[:, None] * value[columns])
    result = result.at[columns].add(mirrored[:, None] * value[rows])
    return result + jnp.asarray(plan.policy.diagonal_shift, dtype=value.dtype) * value


def _resolve_supernodal_solve_dtype(
    factor_dtype: np.dtype,
    rhs_dtype: np.dtype,
    /,
) -> np.dtype:
    """Resolve the compatible solve dtype for a supernodal factor and RHS."""
    _validate_solve_rhs_dtype(factor_dtype, rhs_dtype)
    return canonical_dtype(
        accumulation_dtype_for(join_precision_dtype(factor_dtype, rhs_dtype))
    )


def _supernodal_solve(
    plan: SparseFactorizationPlan,
    factor_values: Array,
    values: Array,
    right_hand_side: Array,
    /,
) -> tuple[Array, tuple[Array, Array]]:
    """Supernodal sweeps of one ``(n, k)`` block as an implicit linear solve.

    The host sweeps apply the stored panels; `jax.lax.custom_linear_solve`
    differentiates the solution through the factored operator's action on the
    input values, so tangents and cotangents reuse the same host sweeps.
    """
    analysis = plan.supernodal
    if analysis is None:
        raise ValueError("A supernodal solve requires a supernodal plan.")
    panels = jax.lax.stop_gradient(factor_values)
    dtype = _resolve_supernodal_solve_dtype(factor_values.dtype, right_hand_side.dtype)
    complex_ = jnp.issubdtype(dtype, jnp.complexfloating)
    callback = _SupernodalSolveCallback(analysis)

    def sweep(block: Array, /) -> tuple[Array, tuple[Array, Array]]:
        if _use_supernodal_cpu_ffi(
            dtype,
            _ORIGINAL_SUPERNODAL_SOLVE,
            _supernodal.solve_values,
            panels,
            block,
        ):
            solution, lower, upper = ffi_supernodal_solve(
                size=analysis.size,
                factor_size=analysis.factor_size,
                elimination=analysis.elimination,
                supernode_columns=analysis.supernode_columns,
                row_offsets=analysis.row_offsets,
                rows=analysis.rows,
                value_offsets=analysis.value_offsets,
                panels=panels.astype(dtype),
                rhs=block,
            )
            return solution, (lower, upper)
        solution, lower, upper = jax.pure_callback(
            callback,
            (
                jax.ShapeDtypeStruct(block.shape, dtype),
                jax.ShapeDtypeStruct((), jnp.int32),
                jax.ShapeDtypeStruct((), jnp.int32),
            ),
            panels,
            block,
            vmap_method="broadcast_all",
        )
        return solution, (lower, upper)

    def solve(_: Any, block: Array, /) -> tuple[Array, tuple[Array, Array]]:
        return sweep(block)

    def transpose_solve(_: Any, block: Array, /) -> tuple[Array, tuple[Array, Array]]:
        # The linear transpose of a Hermitian operator is its conjugate.
        if not complex_:
            return sweep(block)
        solution, statuses = sweep(jnp.conj(block))
        return jnp.conj(solution), statuses

    return jax.lax.custom_linear_solve(
        lambda value: _supernodal_matvec(plan, values, value),
        right_hand_side.astype(dtype),
        solve,
        transpose_solve,
        has_aux=True,
    )


@dataclass
class _SymbolicResourceTracker:
    size: int
    kind: Literal["lu", "cholesky"]
    batch_count: int
    value_itemsize: int
    index_itemsize: int
    max_factor_nnz: int
    max_factor_bytes: int
    max_symbolic_work: int
    base_bytes: int
    supernodal: bool = False
    factor_nnz: int = 0
    lower_nnz: int = 0
    strictly_lower_nnz: int = 0
    upper_nnz: int = 0
    factor_bytes: int = 0
    symbolic_work: int = 0

    def _refuse(
        self,
        metric: str,
        required: int,
        limit: int,
        /,
        *,
        factor_nnz: int | None = None,
        factor_bytes: int | None = None,
        symbolic_work: int | None = None,
    ) -> NoReturn:
        observed_nnz = self.factor_nnz if factor_nnz is None else factor_nnz
        observed_bytes = self.factor_bytes if factor_bytes is None else factor_bytes
        observed_work = self.symbolic_work if symbolic_work is None else symbolic_work
        raise LinearCapabilityError(
            "Sparse symbolic factorization refused before allocation: "
            f"{metric} requires {required}, exceeding limit {limit}; "
            f"factor_nnz={observed_nnz}/{self.max_factor_nnz}, "
            f"factor_bytes={observed_bytes}/{self.max_factor_bytes}, "
            f"symbolic_work={observed_work}/{self.max_symbolic_work}."
        )

    def _retained_bytes(
        self,
        factor_nnz: int,
        lower_nnz: int,
        strictly_lower_nnz: int,
        upper_nnz: int,
        /,
    ) -> int:
        index = self.index_itemsize
        if self.supernodal:
            # Permutation, inverse permutation and pivot positions; panels and
            # host indices are admitted in bulk by `admit_supernodal`.
            return self.base_bytes + 3 * index * self.size
        triangular_fixed = index * (4 * self.size + 2) + 8 * self.size
        fixed = self.base_bytes + index * (5 * self.size + 2) + triangular_fixed
        if self.kind == "lu":
            fixed += triangular_fixed
        return (
            fixed
            + self.batch_count * factor_nnz * self.value_itemsize
            + factor_nnz * (3 * index + 1)
            + strictly_lower_nnz * index
            + lower_nnz * 6 * index
            + upper_nnz * 6 * index
        )

    def reserve_fixed_bytes(self, /) -> None:
        required = self._retained_bytes(0, 0, 0, 0)
        if required > self.max_factor_bytes:
            self._refuse(
                "factor_bytes",
                required,
                self.max_factor_bytes,
                factor_bytes=required,
            )
        self.factor_bytes = required

    def add_fixed_bytes(self, count: int, /) -> None:
        projected = self.factor_bytes + count
        if projected > self.max_factor_bytes:
            self._refuse(
                "factor_bytes",
                projected,
                self.max_factor_bytes,
                factor_bytes=projected,
            )
        self.factor_bytes = projected

    def add_work(self, count: int = 1, /) -> None:
        projected = self.symbolic_work + count
        if projected > self.max_symbolic_work:
            self._refuse(
                "symbolic_work",
                projected,
                self.max_symbolic_work,
                symbolic_work=projected,
            )
        self.symbolic_work = projected

    def admit_supernodal(
        self, structural_nnz: int, panel_entries: int, index_bytes: int, /
    ) -> None:
        """Admit a counted supernodal factor before any panel is allocated."""
        if structural_nnz > self.max_factor_nnz:
            self._refuse(
                "factor_nnz",
                structural_nnz,
                self.max_factor_nnz,
                factor_nnz=structural_nnz,
            )
        required = (
            self._retained_bytes(0, 0, 0, 0)
            + self.batch_count * panel_entries * self.value_itemsize
            + index_bytes
        )
        if required > self.max_factor_bytes:
            self._refuse(
                "factor_bytes",
                required,
                self.max_factor_bytes,
                factor_nnz=structural_nnz,
                factor_bytes=required,
            )
        self.factor_nnz = structural_nnz
        self.lower_nnz = structural_nnz
        self.factor_bytes = required

    def add_factor_entry(self, row: int, column: int, /) -> None:
        projected_nnz = self.factor_nnz + 1
        projected_lower = self.lower_nnz + (column <= row)
        projected_strictly_lower = self.strictly_lower_nnz + (column < row)
        projected_upper = self.upper_nnz + (self.kind == "lu" and column >= row)
        projected_bytes = self._retained_bytes(
            projected_nnz,
            projected_lower,
            projected_strictly_lower,
            projected_upper,
        )
        if projected_nnz > self.max_factor_nnz:
            self._refuse(
                "factor_nnz",
                projected_nnz,
                self.max_factor_nnz,
                factor_nnz=projected_nnz,
                factor_bytes=projected_bytes,
            )
        if projected_bytes > self.max_factor_bytes:
            self._refuse(
                "factor_bytes",
                projected_bytes,
                self.max_factor_bytes,
                factor_nnz=projected_nnz,
                factor_bytes=projected_bytes,
            )
        self.factor_nnz = projected_nnz
        self.lower_nnz = projected_lower
        self.strictly_lower_nnz = projected_strictly_lower
        self.upper_nnz = projected_upper
        self.factor_bytes = projected_bytes


def _symbolic_resource_tracker(
    storage: SparseStorage,
    policy: SparseFactorizationPolicy,
    kind: Literal["lu", "cholesky"],
    base_bytes: int,
    /,
    *,
    value_itemsize: int,
    supernodal: bool,
) -> _SymbolicResourceTracker:
    tracker = _SymbolicResourceTracker(
        size=storage.shape[0],
        kind=kind,
        batch_count=prod(storage.batch_shape or (1,)),
        value_itemsize=value_itemsize,
        index_itemsize=storage.indices.dtype.itemsize,
        max_factor_nnz=policy.max_factor_nnz,
        max_factor_bytes=policy.max_factor_bytes,
        max_symbolic_work=policy.max_symbolic_work,
        base_bytes=base_bytes,
        supernodal=supernodal,
    )
    tracker.reserve_fixed_bytes()
    return tracker


def _resolved_ordering(
    storage: SparseStorage,
    indices: np.ndarray,
    indptr: np.ndarray,
    pattern_id: str,
    policy: SparseFactorizationPolicy,
    ordering: PreparedSparseOrdering | None,
    tracker: _SymbolicResourceTracker,
    /,
) -> PreparedSparseOrdering:
    """Charge a prepared ordering, or prepare the policy's, before any fill.

    Ordering work is symbolic work: it is charged to ``max_symbolic_work``
    before diagonal or fill entries are reserved, whether it was prepared here
    or earlier, so equal orderings give equal plans. A nested-dissection
    separator of ``s`` vertices is eliminated as one dense block of
    ``s(s+1)/2`` factor entries, so its capacity is the largest ``s`` that the
    declared ``max_factor_nnz`` admits.
    """
    if ordering is None:
        return _order_pattern(
            storage.shape[0],
            indices,
            indptr,
            SparseOrderingPolicy(policy.ordering)
            if policy.ordering != "nested-dissection"
            else SparseOrderingPolicy(
                policy.ordering,
                separator_capacity=(isqrt(8 * policy.max_factor_nnz + 1) - 1) // 2,
            ),
            None,
            _WorkMeter(
                None,
                tracker.add_work,
                native_limit=max(0, tracker.max_symbolic_work - tracker.symbolic_work),
            ),
        )
    if not isinstance(ordering, PreparedSparseOrdering):
        raise TypeError("ordering must be a PreparedSparseOrdering or None.")
    if ordering.method != policy.ordering:
        raise ValueError(
            f"Prepared ordering method {ordering.method!r} differs from the "
            f"policy ordering {policy.ordering!r}."
        )
    if ordering.pattern_id != pattern_id:
        raise ValueError("Prepared ordering belongs to a different sparse pattern.")
    tracker.add_work(ordering.work)
    return ordering


def _permuted_entries(
    indices: np.ndarray,
    indptr: np.ndarray,
    permutation: np.ndarray,
    tracker: _SymbolicResourceTracker,
    /,
) -> dict[tuple[int, int], tuple[int, bool]]:
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(permutation.size)
    entries: dict[tuple[int, int], tuple[int, bool]] = {}
    for old_row in range(permutation.size):
        new_row = int(inverse[old_row])
        for position in range(indptr[old_row], indptr[old_row + 1]):
            tracker.add_work()
            new_column = int(inverse[indices[position]])
            if tracker.kind == "lu":
                coordinate = (new_row, new_column)
                conjugate = False
            else:
                coordinate = (
                    max(new_row, new_column),
                    min(new_row, new_column),
                )
                conjugate = new_row < new_column
            previous = entries.get(coordinate)
            if previous is None:
                if coordinate[0] != coordinate[1]:
                    tracker.add_factor_entry(*coordinate)
                entries[coordinate] = (position, conjugate)
            elif previous[1] and not conjugate:
                entries[coordinate] = (position, False)
    return entries


def _insert_symbolic_entry(
    rows: list[dict[int, int]],
    column_rows: list[set[int]],
    row: int,
    column: int,
    level: int,
    tracker: _SymbolicResourceTracker,
    /,
) -> None:
    previous = rows[row].get(column)
    if previous is None:
        tracker.add_factor_entry(row, column)
        rows[row][column] = level
        column_rows[column].add(row)
    elif level < previous:
        rows[row][column] = level


def _lu_symbolic_rows(
    size: int,
    entries: dict[tuple[int, int], tuple[int, bool]],
    fill_level: int | None,
    tracker: _SymbolicResourceTracker,
    /,
) -> list[dict[int, int]]:
    rows = [dict() for _ in range(size)]
    column_rows = [set() for _ in range(size)]
    for row, column in entries:
        rows[row][column] = 0
        column_rows[column].add(row)
    for row in range(size):
        rows[row].setdefault(row, 0)
        column_rows[row].add(row)
    if fill_level == 0:
        return rows
    for pivot in range(size):
        upper = [
            (column, level)
            for column, level in sorted(rows[pivot].items())
            if column > pivot
        ]
        below = [row for row in sorted(column_rows[pivot]) if row > pivot]
        for row in below:
            lower_level = rows[row][pivot]
            for column, upper_level in upper:
                tracker.add_work()
                level = lower_level + upper_level + 1
                if fill_level is None or level <= fill_level:
                    _insert_symbolic_entry(
                        rows,
                        column_rows,
                        row,
                        column,
                        level,
                        tracker,
                    )
    return rows


def _cholesky_symbolic_rows(
    size: int,
    entries: dict[tuple[int, int], tuple[int, bool]],
    fill_level: int | None,
    tracker: _SymbolicResourceTracker,
    /,
) -> list[dict[int, int]]:
    rows = [dict() for _ in range(size)]
    column_rows = [set() for _ in range(size)]
    for row, column in entries:
        rows[row][column] = 0
        column_rows[column].add(row)
    for row in range(size):
        rows[row].setdefault(row, 0)
        column_rows[row].add(row)
    if fill_level == 0:
        return rows
    for pivot in range(size):
        neighbors = [row for row in sorted(column_rows[pivot]) if row > pivot]
        for left_index, row in enumerate(neighbors):
            left_level = rows[row][pivot]
            for column in neighbors[: left_index + 1]:
                tracker.add_work()
                right_level = rows[column][pivot]
                level = left_level + right_level + 1
                if fill_level is None or level <= fill_level:
                    _insert_symbolic_entry(
                        rows,
                        column_rows,
                        row,
                        column,
                        level,
                        tracker,
                    )
    return rows


def _csr_from_rows(
    rows: list[dict[int, int]],
    tracker: _SymbolicResourceTracker,
    /,
) -> tuple[np.ndarray, np.ndarray, dict[tuple[int, int], int]]:
    indices: list[int] = []
    indptr = [0]
    positions: dict[tuple[int, int], int] = {}
    for row, columns in enumerate(rows):
        for column in sorted(columns):
            tracker.add_work()
            positions[(row, column)] = len(indices)
            indices.append(column)
        indptr.append(len(indices))
    return (
        np.asarray(indices, dtype=np.int64),
        np.asarray(indptr, dtype=np.int64),
        positions,
    )


def _column_index(
    indices: np.ndarray,
    indptr: np.ndarray,
    diagonal: np.ndarray,
    tracker: _SymbolicResourceTracker,
    /,
) -> tuple[np.ndarray, np.ndarray, int, int, int]:
    """Return the column-major index of strictly lower factor entries and widths.

    ``column_positions[column_offsets[k] : column_offsets[k + 1]]`` are the CSR
    positions of the entries ``(i, k)`` with ``i > k`` in ascending row order.
    The widths are the longest factor row, strictly lower column and strictly
    upper row.
    """
    tracker.add_work(indices.size)
    size = indptr.size - 1
    rows = np.repeat(np.arange(size, dtype=np.int64), np.diff(indptr))
    strictly_lower = np.flatnonzero(indices < rows)
    columns = indices[strictly_lower]
    # A stable sort keeps CSR (ascending-row) order inside every column.
    column_positions = strictly_lower[np.argsort(columns, kind="stable")]
    counts = np.bincount(columns, minlength=size)
    column_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    return (
        column_positions,
        column_offsets,
        int(np.diff(indptr).max(initial=0)),
        int(counts.max(initial=0)),
        int((indptr[1:] - diagonal - 1).max(initial=0)),
    )


def _triangular_pattern(
    rows: list[dict[int, int]],
    combined_positions: dict[tuple[int, int], int],
    triangle: Literal["lower", "upper"],
    index_dtype: DTypeLike,
    tracker: _SymbolicResourceTracker,
    /,
    *,
    unit_diagonal: bool,
) -> tuple[SparseTriangularAnalysis, np.ndarray]:
    selected: list[list[int]] = []
    factor_positions: list[int] = []
    for row, columns in enumerate(rows):
        kept: list[int] = []
        for column in sorted(columns):
            tracker.add_work()
            if column <= row if triangle == "lower" else column >= row:
                kept.append(column)
        selected.append(kept)
        factor_positions.extend(combined_positions[(row, column)] for column in kept)
    triangular_nnz = len(factor_positions)
    tracker.add_work(2 * triangular_nnz)
    indices = np.asarray([column for row in selected for column in row], dtype=np.int64)
    indptr = np.concatenate(
        ([0], np.cumsum([len(row) for row in selected], dtype=np.int64))
    )
    storage = SparseStorage(
        jnp.ones((indices.size,), dtype=jnp.float64),
        jnp.asarray(indices, dtype=index_dtype),
        jnp.asarray(indptr, dtype=index_dtype),
        shape=(len(rows), len(rows)),
    )
    return (
        analyze_sparse_triangular(
            storage,
            triangle=triangle,
            unit_diagonal=unit_diagonal,
        ),
        np.asarray(factor_positions, dtype=np.int64),
    )


def _validate_pivot_replacement_dtype(
    target_dtype: np.dtype,
    target_name: str,
    kind: Literal["lu", "cholesky"],
    policy: SparseFactorizationPolicy,
    /,
) -> None:
    if not policy.allow_pivot_replacement:
        return
    effective_replacement = max(policy.replacement_value, policy.pivot_tolerance)
    stored_value = (
        sqrt(effective_replacement) if kind == "cholesky" else effective_replacement
    )
    finfo = jnp.finfo(target_dtype)
    storage_real_dtype = np.dtype(finfo.dtype)
    if stored_value > float(finfo.max):
        raise ValueError(
            f"Effective pivot replacement {effective_replacement!r} rounds to "
            f"inf in {target_name!r}; choose a representable finite nonzero "
            "replacement_value."
        )
    rounded = np.asarray(stored_value, dtype=storage_real_dtype)
    if not bool(np.isfinite(rounded)) or bool(
        rounded == np.asarray(0, dtype=storage_real_dtype)
    ):
        raise ValueError(
            f"Effective pivot replacement {effective_replacement!r} rounds to "
            f"{rounded!r} in {target_name!r}; choose a representable finite nonzero "
            "replacement_value."
        )


def _resolve_plan_dtypes(
    storage_dtype: np.dtype,
    value_dtype: DTypeLike | None,
    kind: Literal["lu", "cholesky"],
    policy: SparseFactorizationPolicy,
    /,
) -> tuple[np.dtype, str, str, str]:
    """Validate and resolve factor storage, accumulation, and input dtypes."""
    if not is_precision_dtype(storage_dtype):
        raise LinearCapabilityError(
            f"Sparse factorization operator dtype {storage_dtype.name!r} is unsupported."
        )
    input_name = precision_dtype_name(storage_dtype)
    if value_dtype is None:
        target_dtype = storage_dtype
    else:
        target_dtype = canonical_dtype(value_dtype)
        if not jnp.issubdtype(target_dtype, jnp.inexact):
            raise LinearCapabilityError(
                "Sparse factorization value_dtype must be an inexact precision dtype; "
                f"got {target_dtype.name!r}."
            )
    if not is_precision_dtype(target_dtype):
        raise LinearCapabilityError(
            f"Sparse factorization value_dtype {target_dtype.name!r} is unsupported "
            f"for operator dtype {storage_dtype.name!r}."
        )
    target_name = precision_dtype_name(target_dtype)
    if target_name.startswith("float8_"):
        raise LinearCapabilityError(
            f"Sparse factorization does not support float8 dtype {target_name!r}."
        )
    if not format_embeds(target_name, storage_dtype):
        raise LinearCapabilityError(
            f"Sparse factorization value_dtype {target_name!r} does not embed "
            f"in operator value dtype {storage_dtype.name!r}."
        )
    accum_name = accumulation_dtype_for(target_name)
    _validate_pivot_replacement_dtype(target_dtype, target_name, kind, policy)
    return target_dtype, target_name, accum_name, input_name


def _plan_storage_plan(
    operator: AbstractSparseLinearOperator,
    /,
) -> tuple[Any, int]:
    # Canonicalization is symbolic work. Retain its route-to-CSR scatter for
    # numeric Jacobians carried through cond/while_loop, where even invariant
    # relation indices are traced arrays and cannot be converted to NumPy.
    from ..sparse._linear import (
        _SparseStoragePlan,
        SparseCoordinateOperator,
        SparseLinearMap,
    )

    if (
        isinstance(operator, SparseCoordinateOperator)
        and operator._storage_plan is not None
    ):
        storage_plan: Any = operator._storage_plan
    elif isinstance(operator, (SparseCoordinateOperator, SparseLinearMap)):
        storage_plan = _SparseStoragePlan(
            operator.relation,
            block_shape=operator.block_shape
            if isinstance(operator, SparseCoordinateOperator)
            else None,
        )
    else:
        storage_plan = None
    storage_plan_arrays = (
        {}
        if storage_plan is None
        else {
            id(leaf): leaf for leaf in jax.tree.leaves(storage_plan) if eqx.is_array(leaf)
        }
    )
    base_bytes = sum(
        array.size * array.dtype.itemsize for array in storage_plan_arrays.values()
    )
    return storage_plan, base_bytes


def _build_plan_id(
    input_pattern_id: str,
    kind: Literal["lu", "cholesky"],
    ordering_id: str,
    storage: SparseStorage,
    policy: SparseFactorizationPolicy,
    tracker: _SymbolicResourceTracker,
    value_dtype_name: str,
    accum_dtype_name: str,
    input_dtype_name: str,
    pattern_payload: tuple[bytes, ...],
    /,
) -> str:
    extra_input = (
        (f"input_dtype={input_dtype_name}".encode(),)
        if input_dtype_name != value_dtype_name
        else ()
    )
    plan_payload = b"|".join(
        (
            input_pattern_id.encode(),
            kind.encode(),
            ordering_id.encode(),
            str(policy.fill_level).encode(),
            str(storage.batch_shape).encode(),
            str(storage.index_width).encode(),
            str(policy.max_factor_nnz).encode(),
            str(policy.max_factor_bytes).encode(),
            str(policy.max_symbolic_work).encode(),
            str(tracker.factor_bytes).encode(),
            str(tracker.symbolic_work).encode(),
            f"value_dtype={value_dtype_name}".encode(),
            f"accumulation_dtype={accum_dtype_name}".encode(),
            *extra_input,
            *pattern_payload,
        )
    )
    return sha256(plan_payload).hexdigest()


def _charge_elimination_level_schedules(
    elimination: SparseEliminationSchedule,
    tracker: _SymbolicResourceTracker,
    /,
) -> None:
    # Level schedules are sized by the analyzed level histogram, so they
    # are charged once both analyses exist; the plan identity keeps the
    # pattern-determined bytes counted during symbolic construction.
    tracker.add_fixed_bytes(
        sum(
            triangular.level_schedule.nbytes + triangular.transpose_level_schedule.nbytes
            for triangular in (
                elimination.lower_analysis,
                elimination.upper_analysis,
            )
            if triangular is not None
        )
    )


@dataclass(frozen=True, slots=True)
class _SymbolicFactorData:
    analysis: SupernodalAnalysis | None
    elimination: SparseEliminationSchedule | None
    entry_routes: Array | None
    entry_conjugate: Array | None
    diagonal: np.ndarray
    factor_size: int
    factor_flops: int
    pattern_payload: tuple[bytes, ...]


def _build_symbolic_factor(
    storage: SparseStorage,
    input_indices: np.ndarray,
    input_indptr: np.ndarray,
    prepared_ordering: PreparedSparseOrdering,
    kind: Literal["lu", "cholesky"],
    policy: SparseFactorizationPolicy,
    tracker: _SymbolicResourceTracker,
    *,
    supernodal: bool,
) -> _SymbolicFactorData:
    index_dtype = storage.indices.dtype
    if supernodal:
        analysis, routes, conjugate = _supernodal_analysis(
            storage, input_indices, input_indptr, prepared_ordering, tracker
        )
        return _SymbolicFactorData(
            analysis=analysis,
            elimination=None,
            entry_routes=jnp.asarray(routes, dtype=index_dtype),
            entry_conjugate=jnp.asarray(conjugate),
            diagonal=analysis.diagonal_targets,
            factor_size=analysis.factor_size,
            factor_flops=analysis.factor_flops,
            pattern_payload=(analysis.analysis_id.encode(),),
        )
    elimination, diagonal, factor_flops, pattern_payload = _elimination_schedule(
        storage,
        input_indices,
        input_indptr,
        prepared_ordering,
        kind,
        policy,
        tracker,
    )
    return _SymbolicFactorData(
        analysis=None,
        elimination=elimination,
        entry_routes=None,
        entry_conjugate=None,
        diagonal=diagonal,
        factor_size=elimination.factor_indices.size,
        factor_flops=factor_flops,
        pattern_payload=pattern_payload,
    )


# Symbolic planning reads concrete host patterns. Evaluate it eagerly even
# when a caller prepares inside an ambient trace such as a guarded cond.
@jax.ensure_compile_time_eval()
def prepare_sparse_factorization(
    operator: AbstractSparseLinearOperator,
    policy: SparseFactorizationPolicy | None = None,
    /,
    *,
    ordering: PreparedSparseOrdering | None = None,
    value_dtype: DTypeLike | None = None,
) -> SparseFactorizationPlan:
    """Build a bounded host symbolic factorization plan without reading values.

    Factor fill is bounded by the policy's own ``max_factor_nnz``,
    ``max_factor_bytes`` and ``max_symbolic_work``. Factoring stored sparse
    values is not a dense materialization, so ``MaterializationPolicy`` does not
    apply; solve plans charge the retained factor to
    ``SolveResourcePolicy.preconditioner_bytes``.

    ``ordering`` reuses a `PreparedSparseOrdering` of this exact pattern whose
    method matches ``policy.ordering``; otherwise the policy's ordering is
    prepared with default capacities. Ordering work is charged first, so a
    work cap below it refuses before any factor entry is reserved.

    ``value_dtype`` optionally lowers the stored factor dtype to any precision
    dtype embedded in the operator's value dtype; elimination and triangular
    solves accumulate in ``accumulation_dtype_for(value_dtype)``.
    """
    policy_ = SparseFactorizationPolicy() if policy is None else policy
    if not isinstance(policy_, SparseFactorizationPolicy):
        raise TypeError("policy must be SparseFactorizationPolicy or None.")
    storage, input_indices, input_indptr = _validated_pattern(operator)
    kind: Literal["lu", "cholesky"] = (
        ("cholesky" if operator.properties.certifies("positive_definite") else "lu")
        if policy_.kind == "auto"
        else policy_.kind
    )
    target_dtype, value_dtype_name, accum_dtype_name, input_dtype_name = (
        _resolve_plan_dtypes(storage.values.dtype, value_dtype, kind, policy_)
    )
    if kind == "cholesky" and not operator.properties.certifies("self_adjoint"):
        raise ValueError("Sparse Cholesky requires a certified self-adjoint operator.")
    storage_plan, base_bytes = _plan_storage_plan(operator)
    supernodal = not strictly_narrower(target_dtype, "float32") and _supernodal_route(
        kind, policy_
    )
    tracker = _symbolic_resource_tracker(
        storage,
        policy_,
        kind,
        base_bytes,
        value_itemsize=target_dtype.itemsize,
        supernodal=supernodal,
    )
    input_pattern_id = _pattern_identifier(storage.shape, input_indices, input_indptr)
    prepared_ordering = _resolved_ordering(
        storage,
        input_indices,
        input_indptr,
        input_pattern_id,
        policy_,
        ordering,
        tracker,
    )
    ordering_work = tracker.symbolic_work
    index_dtype = storage.indices.dtype
    symbolic = _build_symbolic_factor(
        storage,
        input_indices,
        input_indptr,
        prepared_ordering,
        kind,
        policy_,
        tracker,
        supernodal=supernodal,
    )
    plan_id = _build_plan_id(
        input_pattern_id,
        kind,
        prepared_ordering.ordering_id,
        storage,
        policy_,
        tracker,
        value_dtype_name,
        accum_dtype_name,
        input_dtype_name,
        symbolic.pattern_payload,
    )
    if symbolic.elimination is not None:
        _charge_elimination_level_schedules(symbolic.elimination, tracker)
    return SparseFactorizationPlan(
        permutation=jnp.asarray(prepared_ordering.permutation, dtype=index_dtype),
        inverse_permutation=jnp.asarray(
            prepared_ordering.inverse_permutation, dtype=index_dtype
        ),
        diagonal_positions=jnp.asarray(symbolic.diagonal, dtype=index_dtype),
        elimination=symbolic.elimination,
        entry_routes=symbolic.entry_routes,
        entry_conjugate=symbolic.entry_conjugate,
        shape=storage.shape,
        batch_shape=storage.batch_shape,
        kind=kind,
        policy=policy_,
        input_pattern_id=input_pattern_id,
        plan_id=plan_id,
        input_nnz=input_indices.size,
        factor_nnz=tracker.factor_nnz,
        factor_size=symbolic.factor_size,
        factor_bytes=tracker.factor_bytes,
        factor_flops=symbolic.factor_flops,
        symbolic_work=tracker.symbolic_work,
        ordering_id=prepared_ordering.ordering_id,
        ordering_work=ordering_work,
        value_dtype=value_dtype_name,
        accumulation_dtype=accum_dtype_name,
        input_dtype=input_dtype_name,
        supernodal=symbolic.analysis,
        storage_plan=storage_plan,
    )


def _supernodal_route(
    kind: Literal["lu", "cholesky"],
    policy: SparseFactorizationPolicy,
    /,
) -> bool:
    """Complete Cholesky plans use the supernodal route when the dtype allows it."""
    return (
        kind == "cholesky"
        and policy.fill_level is None
        and policy.drop_tolerance == 0.0
        and policy.maximum_fill_per_row is None
    )


def _supernodal_analysis(
    storage: SparseStorage,
    indices: np.ndarray,
    indptr: np.ndarray,
    ordering: PreparedSparseOrdering,
    tracker: _SymbolicResourceTracker,
    /,
) -> tuple[SupernodalAnalysis, np.ndarray, np.ndarray]:
    """Counted supernodal symbolic factorization, admitted before allocation.

    The elimination tree, postorder and column counts read every stored entry
    a bounded number of times and are charged up front. Column counts give
    the exact factor nonzeros and the amalgamated panel sizes before any row
    structure or numeric panel exists, so caps refuse at that point. Retained
    bytes cover the panels, the host analysis, the factored entry routes, and
    the input values a prepared factorization keeps for its solves.

    Returns the analysis, the ``(3, entries)`` routes (input position,
    original row, original column) of the factored entries, and their
    conjugation flags.
    """
    size = storage.shape[0]
    tracker.add_work(2 * indices.size + 2 * size)
    counts, boundaries, heights = _supernodal.symbolic_counts_and_supernodes(
        size, indices, indptr, ordering.inverse_permutation
    )
    widths = np.diff(boundaries)
    entries = counts.source_rows.size
    rows_total = int(heights.sum())
    index = storage.indices.dtype.itemsize
    tracker.admit_supernodal(
        int(counts.column_counts.sum()),
        int(np.sum(widths * heights)) + indices.size,
        _supernodal.retained_index_bytes(size, widths.size, rows_total, entries)
        + entries * (3 * index + 1),
    )
    tracker.add_work(2 * rows_total + entries)
    analysis = _supernodal.analyze_supernodal(
        size,
        indices,
        indptr,
        ordering.permutation,
        counts,
        boundaries,
        heights,
    )
    routes = np.stack(
        (
            counts.source_positions,
            analysis.elimination[counts.source_rows],
            analysis.elimination[counts.source_columns],
        )
    )
    return analysis, routes, counts.source_conjugate


def _native_elimination_schedule(
    storage: SparseStorage,
    input_indices: np.ndarray,
    input_indptr: np.ndarray,
    ordering: PreparedSparseOrdering,
    kind: Literal["lu", "cholesky"],
    policy: SparseFactorizationPolicy,
    tracker: _SymbolicResourceTracker,
    /,
) -> tuple[SparseEliminationSchedule, np.ndarray, int, tuple[bytes, ...]]:
    """Build symbolic ILU/IC/LU/Cholesky elimination schedule via ``phx_sparse_cpu``."""
    size = storage.shape[0]
    native = sparse_ilu_symbolic(
        size,
        input_indptr,
        input_indices,
        ordering.permutation,
        is_cholesky=kind == "cholesky",
        fill_level=policy.fill_level,
        batch_count=tracker.batch_count,
        value_itemsize=tracker.value_itemsize,
        index_itemsize=tracker.index_itemsize,
        base_bytes=tracker.base_bytes,
        max_factor_nnz=tracker.max_factor_nnz,
        max_factor_bytes=tracker.max_factor_bytes,
        max_symbolic_work=tracker.max_symbolic_work,
        initial_symbolic_work=tracker.symbolic_work,
    )
    if native.refusal is SparseSymbolicRefusal.NNZ:
        tracker._refuse(
            "factor_nnz",
            native.refusal_required,
            native.refusal_limit,
            factor_nnz=native.factor_nnz,
            factor_bytes=native.factor_bytes,
            symbolic_work=native.symbolic_work,
        )
    if native.refusal is SparseSymbolicRefusal.BYTES:
        tracker._refuse(
            "factor_bytes",
            native.refusal_required,
            native.refusal_limit,
            factor_nnz=native.factor_nnz,
            factor_bytes=native.factor_bytes,
            symbolic_work=native.symbolic_work,
        )
    if native.refusal is SparseSymbolicRefusal.WORK:
        tracker._refuse(
            "symbolic_work",
            native.refusal_required,
            native.refusal_limit,
            factor_nnz=native.factor_nnz,
            factor_bytes=native.factor_bytes,
            symbolic_work=native.symbolic_work,
        )
    tracker.factor_nnz = native.factor_nnz
    tracker.lower_nnz = native.lower_positions.size
    tracker.strictly_lower_nnz = native.column_positions.size
    tracker.upper_nnz = (
        0 if native.upper_positions is None else native.upper_positions.size
    )
    tracker.factor_bytes = native.factor_bytes
    tracker.symbolic_work = native.symbolic_work

    index_dtype = storage.indices.dtype
    lower_storage = SparseStorage(
        jnp.ones((native.lower_indices.size,), dtype=jnp.float64),
        jnp.asarray(native.lower_indices, dtype=index_dtype),
        jnp.asarray(native.lower_indptr, dtype=index_dtype),
        shape=(size, size),
    )
    lower_analysis = analyze_sparse_triangular(
        lower_storage, triangle="lower", unit_diagonal=kind == "lu"
    )
    if (
        kind == "lu"
        and native.upper_indices is not None
        and native.upper_indptr is not None
        and native.upper_positions is not None
    ):
        upper_storage = SparseStorage(
            jnp.ones((native.upper_indices.size,), dtype=jnp.float64),
            jnp.asarray(native.upper_indices, dtype=index_dtype),
            jnp.asarray(native.upper_indptr, dtype=index_dtype),
            shape=(size, size),
        )
        upper_analysis: SparseTriangularAnalysis | None = analyze_sparse_triangular(
            upper_storage, triangle="upper", unit_diagonal=False
        )
        upper_positions: Array | None = jnp.asarray(
            native.upper_positions, dtype=index_dtype
        )
    else:
        upper_analysis = None
        upper_positions = None
    schedule = SparseEliminationSchedule(
        factor_indices=jnp.asarray(native.factor_indices, dtype=index_dtype),
        factor_indptr=jnp.asarray(native.factor_indptr, dtype=index_dtype),
        factor_rows=jnp.asarray(native.factor_rows, dtype=index_dtype),
        input_positions=jnp.asarray(native.input_positions, dtype=index_dtype),
        input_conjugate=jnp.asarray(native.input_conjugate),
        column_positions=jnp.asarray(native.column_positions, dtype=index_dtype),
        column_offsets=jnp.asarray(native.column_offsets, dtype=index_dtype),
        lower_positions=jnp.asarray(native.lower_positions, dtype=index_dtype),
        upper_positions=upper_positions,
        lower_analysis=lower_analysis,
        upper_analysis=upper_analysis,
        row_width=native.row_width,
        column_width=native.column_width,
        upper_width=native.upper_width,
    )
    return (
        schedule,
        native.diagonal_positions,
        native.factor_flops,
        (native.factor_indices.tobytes(), native.factor_indptr.tobytes()),
    )


def _elimination_schedule(
    storage: SparseStorage,
    input_indices: np.ndarray,
    input_indptr: np.ndarray,
    ordering: PreparedSparseOrdering,
    kind: Literal["lu", "cholesky"],
    policy: SparseFactorizationPolicy,
    tracker: _SymbolicResourceTracker,
    /,
) -> tuple[SparseEliminationSchedule, np.ndarray, int, tuple[bytes, ...]]:
    """Pivot-by-pivot symbolic fill of incomplete and static-pivot LU plans.

    Returns the schedule, the pivot positions, the pattern operation count
    (exact for complete factors, an upper bound under dropping) and the
    pattern bytes that enter the plan identity.
    """
    if sparse_cpu_available():
        return _native_elimination_schedule(
            storage, input_indices, input_indptr, ordering, kind, policy, tracker
        )
    size = storage.shape[0]
    for row in range(size):
        tracker.add_work()
        tracker.add_factor_entry(row, row)
    entries = _permuted_entries(
        input_indices, input_indptr, ordering.permutation, tracker
    )
    rows = (
        _lu_symbolic_rows(size, entries, policy.fill_level, tracker)
        if kind == "lu"
        else _cholesky_symbolic_rows(size, entries, policy.fill_level, tracker)
    )
    factor_indices, factor_indptr, positions = _csr_from_rows(rows, tracker)
    input_positions = np.full(factor_indices.size, -1, dtype=np.int64)
    input_conjugate = np.zeros(factor_indices.size, dtype=np.bool_)
    for coordinate, factor_position in positions.items():
        tracker.add_work()
        route = entries.get(coordinate)
        if route is not None:
            input_positions[factor_position] = route[0]
            input_conjugate[factor_position] = route[1]
    diagonal = np.asarray([positions[(row, row)] for row in range(size)], dtype=np.int64)
    (
        column_positions,
        column_offsets,
        row_width,
        column_width,
        upper_width,
    ) = _column_index(factor_indices, factor_indptr, diagonal, tracker)
    lower_analysis, lower_positions = _triangular_pattern(
        rows,
        positions,
        "lower",
        storage.indices.dtype,
        tracker,
        unit_diagonal=kind == "lu",
    )
    if kind == "lu":
        upper_analysis, upper_positions = _triangular_pattern(
            rows,
            positions,
            "upper",
            storage.indices.dtype,
            tracker,
            unit_diagonal=False,
        )
    else:
        upper_analysis = None
        upper_positions = None
    below = np.diff(column_offsets)
    # One division per multiplier and one multiply-add per pattern update:
    # the lower triangle of an outer product for Cholesky, the full one for LU.
    updates = (
        below * (below + 1) // 2
        if kind == "cholesky"
        else below * (factor_indptr[1:] - diagonal - 1)
    )
    flops = int(np.sum(below + 2 * updates))
    index_dtype = storage.indices.dtype
    schedule = SparseEliminationSchedule(
        factor_indices=jnp.asarray(factor_indices, dtype=index_dtype),
        factor_indptr=jnp.asarray(factor_indptr, dtype=index_dtype),
        factor_rows=jnp.asarray(
            np.repeat(np.arange(size, dtype=np.int64), np.diff(factor_indptr)),
            dtype=index_dtype,
        ),
        input_positions=jnp.asarray(input_positions, dtype=index_dtype),
        input_conjugate=jnp.asarray(input_conjugate),
        column_positions=jnp.asarray(column_positions, dtype=index_dtype),
        column_offsets=jnp.asarray(column_offsets, dtype=index_dtype),
        lower_positions=jnp.asarray(lower_positions, dtype=index_dtype),
        upper_positions=(
            None
            if upper_positions is None
            else jnp.asarray(upper_positions, dtype=index_dtype)
        ),
        lower_analysis=lower_analysis,
        upper_analysis=upper_analysis,
        row_width=row_width,
        column_width=column_width,
        upper_width=upper_width,
    )
    return (
        schedule,
        diagonal,
        flops,
        (factor_indices.tobytes(), factor_indptr.tobytes()),
    )


def _window(start: Array, stop: Array, width: int, /) -> tuple[Array, Array]:
    """Return ``width`` consecutive positions from ``start`` masked below ``stop``.

    Masked positions are replaced by zero so gathers stay in bounds; scatters
    route them out of bounds and drop them.
    """
    positions = start + jnp.arange(width, dtype=start.dtype)
    valid = positions < stop
    return jnp.where(valid, positions, 0), valid


def _prune_row_raw(
    values: Array,
    factor_indptr: Array,
    diagonal_positions: Array,
    row: Array,
    row_width: int,
    drop_tolerance: float,
    maximum_fill_per_row: int | None,
    /,
) -> tuple[Array, Array, Array]:
    safe_positions, valid = _window(factor_indptr[row], factor_indptr[row + 1], row_width)
    row_values = values[safe_positions]
    row_finite = jnp.all(
        jnp.where(valid, jnp.isfinite(row_values), jnp.asarray(True, dtype=jnp.bool_))
    )
    real_dtype = row_values.real.dtype
    diagonal = safe_positions == diagonal_positions[row]
    row_scale = jnp.max(
        jnp.where(valid, jnp.abs(row_values), jnp.zeros((), dtype=real_dtype))
    )
    drop_tol = jnp.asarray(drop_tolerance, dtype=real_dtype)
    threshold_keep = jnp.abs(row_values) >= (drop_tol * row_scale)
    candidate = valid & ~diagonal & threshold_keep
    if maximum_fill_per_row is None:
        selected = candidate
    elif maximum_fill_per_row == 0:
        selected = jnp.zeros_like(candidate)
    else:
        count = min(maximum_fill_per_row, row_width)
        scores = jnp.where(
            candidate, jnp.abs(row_values), jnp.asarray(-jnp.inf, dtype=real_dtype)
        )
        _, selected_indices = jax.lax.top_k(scores, count)
        selected = (
            jnp.any(
                jnp.arange(scores.size, dtype=selected_indices.dtype)[:, None]
                == selected_indices[None, :],
                axis=1,
            )
            & candidate
        )
    removed = valid & ~(diagonal | selected)
    pruned = values.at[jnp.where(removed, safe_positions, values.size)].set(
        jnp.zeros((), values.dtype), mode="drop"
    )
    return pruned, jnp.sum(removed, dtype=jnp.int32), row_finite


def _prune_row(
    values: Array,
    plan: SparseFactorizationPlan,
    schedule: SparseEliminationSchedule,
    row: Array,
    /,
) -> tuple[Array, Array, Array]:
    return _prune_row_raw(
        values,
        schedule.factor_indptr,
        plan.diagonal_positions,
        row,
        schedule.row_width,
        plan.policy.drop_tolerance,
        plan.policy.maximum_fill_per_row,
    )


def _eliminate_pivot_raw(
    values: Array,
    marker: Array,
    factor_indptr: Array,
    factor_indices: Array,
    factor_rows: Array,
    diagonal_positions: Array,
    column_offsets: Array,
    column_positions: Array,
    row_width: int,
    column_width: int,
    upper_width: int,
    is_cholesky: bool,
    pivot: Array,
    denominator: Array,
    /,
) -> tuple[Array, Array]:
    size = values.size
    below, below_valid = _window(
        column_offsets[pivot],
        column_offsets[pivot + 1],
        column_width,
    )
    below = column_positions[below]
    multipliers = values[below] / denominator
    values = values.at[jnp.where(below_valid, below, size)].set(multipliers, mode="drop")
    if not is_cholesky and upper_width == 0:
        return values, marker
    if not is_cholesky:
        right, right_valid = _window(
            diagonal_positions[pivot] + 1,
            factor_indptr[pivot + 1],
            upper_width,
        )
        keys = factor_indices[right]
        right_values = values[right]
    else:
        right_valid = below_valid
        keys = factor_rows[below]
        right_values = jnp.conj(multipliers)
    marked = jnp.where(right_valid, keys, marker.size)
    marker = marker.at[marked].set(jnp.arange(keys.size, dtype=marker.dtype), mode="drop")
    rows = factor_rows[below]
    tail = below[:, None] + 1 + jnp.arange(row_width, dtype=below.dtype)[None, :]
    tail_valid = below_valid[:, None] & (tail < factor_indptr[rows + 1][:, None])
    tail = jnp.where(tail_valid, tail, 0)
    slot = marker[factor_indices[tail]]
    hit = tail_valid & (slot >= 0)
    updates = multipliers[:, None] * right_values[jnp.where(hit, slot, 0)]
    values = values.at[jnp.where(hit, tail, size)].add(-updates, mode="drop")
    return values, marker.at[marked].set(-1, mode="drop")


def _eliminate_pivot(
    values: Array,
    marker: Array,
    plan: SparseFactorizationPlan,
    schedule: SparseEliminationSchedule,
    pivot: Array,
    denominator: Array,
    /,
) -> tuple[Array, Array]:
    """Divide pivot column ``k`` and apply its rank-one update on the pattern.

    Targets come from the stored factor rows at runtime: ``marker`` maps every
    column of the pivot's update row (``U[k, j > k]`` for LU, the conjugate
    column ``L[j > k, k]`` for Cholesky) to its window slot. Each target row's
    entries right of its pivot-column entry look up the marker, so an update
    is applied exactly where the symbolic pattern holds ``(i, j)``. Targets are
    unique within one pivot, which keeps the scatter deterministic.
    """
    return _eliminate_pivot_raw(
        values,
        marker,
        schedule.factor_indptr,
        schedule.factor_indices,
        schedule.factor_rows,
        plan.diagonal_positions,
        schedule.column_offsets,
        schedule.column_positions,
        schedule.row_width,
        schedule.column_width,
        schedule.upper_width,
        plan.kind == "cholesky",
        pivot,
        denominator,
    )


_ORIGINAL_ELIMINATE_PIVOT = _eliminate_pivot


def _refresh_workspace_bytes(plan: SparseFactorizationPlan, itemsize: int, /) -> int:
    """Transient bytes of one numeric refresh besides the factor values.

    A supernodal refresh holds the largest dense front, the multifrontal
    stack of pending update matrices at its peak, and the gathered input
    pairs. A pivot-by-pivot refresh holds the dense column marker, a
    ``column_width x row_width`` target window (positions, columns, slots,
    update values and masks), and—when elimination accumulates in a wider
    dtype than the stored factor—the full-factor accumulation buffer.
    """
    if plan.supernodal is not None:
        analysis = plan.supernodal
        return (
            analysis.front_entries + analysis.stack_entries + analysis.input_sources.size
        ) * itemsize
    schedule = plan.elimination
    if schedule is None:
        raise ValueError("Sparse factorization plan has no elimination schedule.")
    index = schedule.factor_indices.dtype.itemsize
    accum_itemsize = jnp.dtype(plan.accumulation_dtype).itemsize
    work_itemsize = max(itemsize, accum_itemsize)
    window = schedule.column_width * schedule.row_width * (3 * index + work_itemsize + 2)
    accum_buffer = (
        plan.factor_size * accum_itemsize
        if plan.accumulation_dtype != plan.value_dtype
        else 0
    )
    return plan.shape[0] * index + window + accum_buffer


def refresh_sparse_factorization(
    plan: SparseFactorizationPlan,
    operator: AbstractSparseLinearOperator,
    /,
) -> PreparedSparseFactorization:
    """Refresh independent numeric factors under one shared CSR pattern."""
    if not isinstance(plan, SparseFactorizationPlan):
        raise TypeError("plan must be a SparseFactorizationPlan.")
    from ..sparse._linear import SparseCoordinateOperator, SparseLinearMap

    routed = isinstance(operator, (SparseCoordinateOperator, SparseLinearMap))
    traced_routes = routed and any(
        isinstance(leaf, jax_core.Tracer)
        for leaf in jax.tree_util.tree_leaves(operator.relation)
    )
    if (
        isinstance(operator, (SparseCoordinateOperator, SparseLinearMap))
        and traced_routes
        and plan.storage_plan is not None
    ):
        storage = plan.storage_plan.apply(
            operator.coefficients, relation=operator.relation
        )
    else:
        storage, indices, indptr = _validated_pattern(operator)
        if _pattern_identifier(storage.shape, indices, indptr) != plan.input_pattern_id:
            raise ValueError(
                "Sparse factorization refresh requires an unchanged CSR pattern."
            )
    if storage.batch_shape != plan.batch_shape:
        raise ValueError(
            "Sparse factorization refresh requires an unchanged value batch shape."
        )
    return refresh_sparse_factorization_values(plan, storage.values)


@dataclass(frozen=True, slots=True)
class _EliminationConstants:
    storage_dtype: np.dtype
    accum_dtype: np.dtype
    accum_real_dtype: np.dtype
    zero_real: Array
    one_real: Array
    one_accum: Array
    pivot_tol_real: Array
    diagonal_shift_accum: Array
    replacement_magnitude: Array
    hermitian_eps: Array


def _elimination_constants(plan: SparseFactorizationPlan, /) -> _EliminationConstants:
    storage_dtype = jnp.dtype(plan.value_dtype)
    accum_dtype = jnp.dtype(plan.accumulation_dtype)
    accum_real_dtype = np.dtype(jnp.finfo(accum_dtype).dtype)
    return _EliminationConstants(
        storage_dtype=storage_dtype,
        accum_dtype=accum_dtype,
        accum_real_dtype=accum_real_dtype,
        zero_real=jnp.zeros((), dtype=accum_real_dtype),
        one_real=jnp.ones((), dtype=accum_real_dtype),
        one_accum=jnp.ones((), dtype=accum_dtype),
        pivot_tol_real=jnp.asarray(plan.policy.pivot_tolerance, dtype=accum_real_dtype),
        diagonal_shift_accum=jnp.asarray(plan.policy.diagonal_shift, dtype=accum_dtype),
        replacement_magnitude=jnp.asarray(
            max(plan.policy.replacement_value, plan.policy.pivot_tolerance),
            dtype=accum_dtype,
        ),
        hermitian_eps=(
            jnp.asarray(64.0, dtype=accum_real_dtype) * jnp.finfo(accum_real_dtype).eps
        ),
    )


def _validated_refresh_values(
    plan: SparseFactorizationPlan,
    values: ArrayLike,
    /,
) -> Array:
    numeric_values = jnp.asarray(values)
    if numeric_values.shape != plan.batch_shape + (plan.input_nnz,):
        raise ValueError("Sparse factorization values must match the plan's input shape.")
    if not jnp.issubdtype(numeric_values.dtype, jnp.inexact):
        raise TypeError("Sparse factorization values must have an inexact dtype.")
    expected_dtypes = (jnp.dtype(plan.value_dtype), jnp.dtype(plan.input_dtype))
    if numeric_values.dtype not in expected_dtypes:
        expected_desc = (
            plan.value_dtype
            if plan.value_dtype == plan.input_dtype
            else f"{plan.value_dtype} or {plan.input_dtype}"
        )
        raise ValueError(
            "Sparse factorization refresh requires an unchanged value dtype "
            f"({expected_desc}); got {numeric_values.dtype.name}."
        )
    return numeric_values


def _finalize_elimination_factor(
    values: Array,
    status: Array,
    minimum_pivot: Array,
    rejected: Array,
    plan: SparseFactorizationPlan,
    storage_dtype: np.dtype,
    accum_dtype: np.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Validate finiteness, cast to storage dtype, and re-verify stored pivots."""
    finite = jnp.all(jnp.isfinite(values)) & (
        status != int(SparseFactorizationStatus.NONFINITE)
    )
    status = jnp.where(
        ~finite,
        int(SparseFactorizationStatus.NONFINITE),
        status,
    ).astype(jnp.int32)
    if storage_dtype != accum_dtype:
        values = values.astype(storage_dtype)
        post_finite = finite & jnp.all(jnp.isfinite(values))
        if plan.shape[0] > 0:
            accum_real_dtype = np.dtype(jnp.finfo(accum_dtype).dtype)
            post_diag = values[plan.diagonal_positions]
            post_real_dtype = post_diag.real.dtype
            post_diag_accum = jnp.abs(post_diag).astype(accum_real_dtype)
            post_tol = jnp.asarray(plan.policy.pivot_tolerance, dtype=accum_real_dtype)
            if plan.kind == "cholesky":
                post_pivot_mag = post_diag_accum**2
                post_pivot_ok = (
                    jnp.isfinite(post_diag)
                    & (jnp.real(post_diag) > jnp.zeros((), dtype=post_real_dtype))
                    & (post_pivot_mag > post_tol)
                )
                post_failure = int(SparseFactorizationStatus.NONPOSITIVE_PIVOT)
                post_min_pivot = jnp.min(post_pivot_mag)
            else:
                post_pivot_ok = jnp.isfinite(post_diag) & (post_diag_accum > post_tol)
                post_failure = int(SparseFactorizationStatus.ZERO_PIVOT)
                post_min_pivot = jnp.min(post_diag_accum)
            post_bad = ~jnp.all(post_pivot_ok)
            was_success = status == int(SparseFactorizationStatus.SUCCESS)
            rejected = rejected + jnp.where(
                was_success,
                jnp.sum(~post_pivot_ok, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )
            status = jnp.where(
                ~post_finite,
                int(SparseFactorizationStatus.NONFINITE),
                jnp.where(was_success & post_bad, post_failure, status),
            ).astype(jnp.int32)
            minimum_pivot = jnp.minimum(minimum_pivot, post_min_pivot)
        else:
            status = jnp.where(
                ~post_finite,
                int(SparseFactorizationStatus.NONFINITE),
                status,
            ).astype(jnp.int32)
        finite = post_finite
    factor_nonzeros = jnp.count_nonzero(values).astype(jnp.int32)
    return values, status, minimum_pivot, rejected, factor_nonzeros, finite


def _elimination_pivot_step(
    pivot_index: Array,
    carry: tuple[Array, Array, Array, Array, Array, Array, Array],
    plan: SparseFactorizationPlan,
    schedule: SparseEliminationSchedule,
    constants: _EliminationConstants,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    current, marker, status, replaced, rejected, dropped, minimum_pivot = carry
    if plan.policy.drop_tolerance > 0.0 or plan.policy.maximum_fill_per_row is not None:
        current, row_dropped, row_finite = _prune_row(
            current, plan, schedule, pivot_index
        )
        dropped = dropped + row_dropped
        status = jnp.where(
            ~row_finite,
            int(SparseFactorizationStatus.NONFINITE),
            status,
        ).astype(jnp.int32)
    pivot_position = plan.diagonal_positions[pivot_index]
    pivot = current[pivot_position]
    finite = jnp.isfinite(pivot)
    if plan.kind == "cholesky":
        real_pivot = jnp.real(pivot)
        hermitian_roundoff = constants.hermitian_eps * jnp.maximum(
            constants.one_real, jnp.abs(real_pivot)
        )
        imaginary_tolerance = jnp.maximum(constants.pivot_tol_real, hermitian_roundoff)
        acceptable = (
            finite
            & (real_pivot > constants.pivot_tol_real)
            & (jnp.abs(jnp.imag(pivot)) <= imaginary_tolerance)
        )
        failure_status = int(SparseFactorizationStatus.NONPOSITIVE_PIVOT)
        replacement = constants.replacement_magnitude
    else:
        abs_pivot = jnp.abs(pivot)
        acceptable = finite & (abs_pivot > constants.pivot_tol_real)
        failure_status = int(SparseFactorizationStatus.ZERO_PIVOT)
        safe_abs = jnp.where(
            abs_pivot > constants.zero_real, abs_pivot, constants.one_real
        )
        phase = jnp.where(
            abs_pivot > constants.zero_real,
            pivot / safe_abs.astype(constants.accum_dtype),
            constants.one_accum,
        )
        replacement = phase * constants.replacement_magnitude
    bad = ~acceptable
    rejected = rejected + bad.astype(jnp.int32)
    status = jnp.where(
        ~finite,
        int(SparseFactorizationStatus.NONFINITE),
        jnp.where(
            (status == int(SparseFactorizationStatus.SUCCESS)) & bad,
            failure_status,
            status,
        ),
    ).astype(jnp.int32)
    use_replacement = bad & plan.policy.allow_pivot_replacement
    effective_pivot = jnp.where(
        acceptable,
        pivot,
        jnp.where(use_replacement, replacement, constants.one_accum),
    )
    replaced = replaced + use_replacement.astype(jnp.int32)
    status = jnp.where(
        use_replacement & (status == failure_status),
        int(SparseFactorizationStatus.SUCCESS),
        status,
    ).astype(jnp.int32)
    minimum_pivot = jnp.minimum(minimum_pivot, jnp.abs(effective_pivot))
    if plan.kind == "cholesky":
        factor_pivot = jnp.sqrt(jnp.real(effective_pivot)).astype(constants.accum_dtype)
        current = current.at[pivot_position].set(factor_pivot)
        denominator = factor_pivot
    else:
        current = current.at[pivot_position].set(effective_pivot)
        denominator = effective_pivot
    current, marker = _eliminate_pivot(
        current, marker, plan, schedule, pivot_index, denominator
    )
    return current, marker, status, replaced, rejected, dropped, minimum_pivot


def _factor_elimination_single(
    input_values: Array,
    plan: SparseFactorizationPlan,
    schedule: SparseEliminationSchedule,
    constants: _EliminationConstants,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    input_accum = input_values.astype(constants.accum_dtype)
    input_finite = jnp.all(jnp.isfinite(input_accum))
    safe_input = jnp.maximum(schedule.input_positions, 0)
    gathered = input_accum[safe_input]
    gathered = jnp.where(schedule.input_conjugate, jnp.conj(gathered), gathered)
    values = jnp.where(
        schedule.input_positions >= 0,
        gathered,
        jnp.zeros((), dtype=constants.accum_dtype),
    )
    values = values.at[plan.diagonal_positions].add(constants.diagonal_shift_accum)
    initial_status = jnp.where(
        input_finite,
        int(SparseFactorizationStatus.SUCCESS),
        int(SparseFactorizationStatus.NONFINITE),
    ).astype(jnp.int32)
    initial = (
        values,
        jnp.full((plan.shape[0],), -1, dtype=schedule.factor_indices.dtype),
        initial_status,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(jnp.inf, dtype=constants.accum_real_dtype),
    )
    values, _, status, replaced, rejected, dropped, minimum_pivot = jax.lax.fori_loop(
        0,
        plan.shape[0],
        lambda pivot_index, carry: _elimination_pivot_step(
            pivot_index, carry, plan, schedule, constants
        ),
        initial,
    )
    (
        values,
        status,
        minimum_pivot,
        rejected,
        factor_nonzeros,
        finite,
    ) = _finalize_elimination_factor(
        values,
        status,
        minimum_pivot,
        rejected,
        plan,
        constants.storage_dtype,
        constants.accum_dtype,
    )
    return (
        values,
        status,
        minimum_pivot,
        replaced,
        rejected,
        dropped,
        factor_nonzeros,
        finite,
    )


def _csr_elimination_jax_batch(
    factor_indptr: Array,
    factor_indices: Array,
    factor_rows: Array,
    diagonal_positions: Array,
    input_positions: Array,
    input_conjugate: Array,
    column_offsets: Array,
    column_positions: Array,
    input_accum: Array,
    /,
    *,
    size: int,
    factor_nnz: int,
    row_width: int,
    column_width: int,
    upper_width: int,
    is_cholesky: bool,
    is_zero_fill: bool,
    diagonal_shift: float,
    pivot_tolerance: float,
    drop_tolerance: float,
    maximum_fill_per_row: int | None,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Differentiable JAX fallback for unpadded CSR elimination."""
    del is_zero_fill
    accum_dtype = np.dtype(input_accum.dtype)
    accum_real_dtype = np.dtype(jnp.finfo(accum_dtype).dtype)
    zero_real = jnp.zeros((), dtype=accum_real_dtype)
    one_real = jnp.ones((), dtype=accum_real_dtype)
    one_accum = jnp.ones((), dtype=accum_dtype)
    pivot_tol_real = jnp.asarray(pivot_tolerance, dtype=accum_real_dtype)
    shift_accum = jnp.asarray(diagonal_shift, dtype=accum_dtype)
    replacement_mag = jnp.asarray(
        max(replacement_value, pivot_tolerance), dtype=accum_dtype
    )
    hermitian_eps = (
        jnp.asarray(64.0, dtype=accum_real_dtype) * jnp.finfo(accum_real_dtype).eps
    )
    do_prune = drop_tolerance > 0.0 or maximum_fill_per_row is not None

    def run_single(single: Array, /) -> tuple[Array, Array, Array, Array, Array, Array]:
        input_finite = jnp.all(jnp.isfinite(single))
        safe_input = jnp.maximum(input_positions, 0)
        gathered = single[safe_input]
        gathered = jnp.where(input_conjugate, jnp.conj(gathered), gathered)
        values = jnp.where(
            input_positions >= 0,
            gathered,
            jnp.zeros((), dtype=accum_dtype),
        )
        values = values.at[diagonal_positions].add(shift_accum)
        initial_status = jnp.where(
            input_finite,
            int(SparseFactorizationStatus.SUCCESS),
            int(SparseFactorizationStatus.NONFINITE),
        ).astype(jnp.int32)
        initial = (
            values,
            jnp.full((size,), -1, dtype=factor_indices.dtype),
            initial_status,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(jnp.inf, dtype=accum_real_dtype),
        )

        def step(
            pivot_index: Array,
            carry: tuple[Array, Array, Array, Array, Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
            current, marker, status, replaced, rejected, dropped, min_piv = carry
            if do_prune:
                current, row_dropped, row_finite = _prune_row_raw(
                    current,
                    factor_indptr,
                    diagonal_positions,
                    pivot_index,
                    row_width,
                    drop_tolerance,
                    maximum_fill_per_row,
                )
                dropped = dropped + row_dropped
                status = jnp.where(
                    ~row_finite,
                    int(SparseFactorizationStatus.NONFINITE),
                    status,
                ).astype(jnp.int32)
            pivot_position = diagonal_positions[pivot_index]
            pivot = current[pivot_position]
            finite = jnp.isfinite(pivot)
            if is_cholesky:
                real_pivot = jnp.real(pivot)
                herm_round = hermitian_eps * jnp.maximum(one_real, jnp.abs(real_pivot))
                imag_tol = jnp.maximum(pivot_tol_real, herm_round)
                acceptable = (
                    finite
                    & (real_pivot > pivot_tol_real)
                    & (jnp.abs(jnp.imag(pivot)) <= imag_tol)
                )
                failure_status = int(SparseFactorizationStatus.NONPOSITIVE_PIVOT)
                replacement = replacement_mag
            else:
                abs_pivot = jnp.abs(pivot)
                acceptable = finite & (abs_pivot > pivot_tol_real)
                failure_status = int(SparseFactorizationStatus.ZERO_PIVOT)
                safe_abs = jnp.where(abs_pivot > zero_real, abs_pivot, one_real)
                phase = jnp.where(
                    abs_pivot > zero_real,
                    pivot / safe_abs.astype(accum_dtype),
                    one_accum,
                )
                replacement = phase * replacement_mag
            bad = ~acceptable
            rejected = rejected + bad.astype(jnp.int32)
            status = jnp.where(
                ~finite,
                int(SparseFactorizationStatus.NONFINITE),
                jnp.where(
                    (status == int(SparseFactorizationStatus.SUCCESS)) & bad,
                    failure_status,
                    status,
                ),
            ).astype(jnp.int32)
            use_replacement = bad & allow_replacement
            effective_pivot = jnp.where(
                acceptable,
                pivot,
                jnp.where(use_replacement, replacement, one_accum),
            )
            replaced = replaced + use_replacement.astype(jnp.int32)
            status = jnp.where(
                use_replacement & (status == failure_status),
                int(SparseFactorizationStatus.SUCCESS),
                status,
            ).astype(jnp.int32)
            min_piv = jnp.minimum(min_piv, jnp.abs(effective_pivot))
            if is_cholesky:
                factor_pivot = jnp.sqrt(jnp.real(effective_pivot)).astype(accum_dtype)
                current = current.at[pivot_position].set(factor_pivot)
                denominator = factor_pivot
            else:
                current = current.at[pivot_position].set(effective_pivot)
                denominator = effective_pivot
            current, marker = _eliminate_pivot_raw(
                current,
                marker,
                factor_indptr,
                factor_indices,
                factor_rows,
                diagonal_positions,
                column_offsets,
                column_positions,
                row_width,
                column_width,
                upper_width,
                is_cholesky,
                pivot_index,
                denominator,
            )
            return current, marker, status, replaced, rejected, dropped, min_piv

        values_out, _, status, replaced, rejected, dropped, min_piv = jax.lax.fori_loop(
            0, size, step, initial
        )
        status = jnp.where(
            ~jnp.all(jnp.isfinite(values_out)),
            int(SparseFactorizationStatus.NONFINITE),
            status,
        ).astype(jnp.int32)
        return values_out, status, min_piv, replaced, rejected, dropped

    batch_shape = input_accum.shape[:-1]
    batch_count = prod(batch_shape) if batch_shape else 1
    flat = input_accum.reshape((batch_count, input_accum.shape[-1]))
    vals, status, min_piv, replaced, rejected, dropped = jax.vmap(run_single)(flat)
    return (
        vals.reshape(batch_shape + (factor_nnz,)),
        status.reshape(batch_shape),
        min_piv.reshape(batch_shape),
        replaced.reshape(batch_shape),
        rejected.reshape(batch_shape),
        dropped.reshape(batch_shape),
    )


def _csr_elimination_abstract(
    _factor_indptr: ShapedArray,
    _factor_indices: ShapedArray,
    _factor_rows: ShapedArray,
    _diagonal_positions: ShapedArray,
    _input_positions: ShapedArray,
    _input_conjugate: ShapedArray,
    _column_offsets: ShapedArray,
    _column_positions: ShapedArray,
    input_accum: ShapedArray,
    /,
    *,
    size: int,
    factor_nnz: int,
    row_width: int,
    column_width: int,
    upper_width: int,
    is_cholesky: bool,
    is_zero_fill: bool,
    diagonal_shift: float,
    pivot_tolerance: float,
    drop_tolerance: float,
    maximum_fill_per_row: int | None,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[ShapedArray, ...]:
    del (
        size,
        row_width,
        column_width,
        upper_width,
        is_cholesky,
        is_zero_fill,
        diagonal_shift,
        pivot_tolerance,
        drop_tolerance,
        maximum_fill_per_row,
        allow_replacement,
        replacement_value,
    )
    batch = input_accum.shape[:-1]
    dtype = input_accum.dtype
    rdtype = np.dtype(jnp.finfo(dtype).dtype)
    return (
        ShapedArray(batch + (factor_nnz,), dtype),
        ShapedArray(batch, jnp.int32),
        ShapedArray(batch, rdtype),
        ShapedArray(batch, jnp.int32),
        ShapedArray(batch, jnp.int32),
        ShapedArray(batch, jnp.int32),
    )


def _csr_elimination_cpu_body(
    factor_indptr: Array,
    factor_indices: Array,
    factor_rows: Array,
    diagonal_positions: Array,
    input_positions: Array,
    input_conjugate: Array,
    column_offsets: Array,
    column_positions: Array,
    input_accum: Array,
    /,
    *,
    size: int,
    factor_nnz: int,
    row_width: int,
    column_width: int,
    upper_width: int,
    is_cholesky: bool,
    is_zero_fill: bool,
    diagonal_shift: float,
    pivot_tolerance: float,
    drop_tolerance: float,
    maximum_fill_per_row: int | None,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    if (
        sparse_cpu_ffi_available()
        and np.dtype(input_accum.dtype) in _NATIVE_SPARSE_DTYPES
        and _eliminate_pivot is _ORIGINAL_ELIMINATE_PIVOT
    ):
        return ffi_sparse_csr_elim(
            size=size,
            factor_nnz=factor_nnz,
            is_cholesky=is_cholesky,
            factor_indptr=factor_indptr,
            factor_indices=factor_indices,
            factor_rows=factor_rows,
            diagonal_positions=diagonal_positions,
            input_positions=input_positions,
            input_conjugate=input_conjugate,
            column_offsets=column_offsets,
            column_positions=column_positions,
            input_values=input_accum,
            diagonal_shift=diagonal_shift,
            pivot_tolerance=pivot_tolerance,
            drop_tolerance=drop_tolerance,
            maximum_fill_per_row=maximum_fill_per_row,
            allow_replacement=allow_replacement,
            replacement_value=replacement_value,
        )
    return _csr_elimination_jax_batch(
        factor_indptr,
        factor_indices,
        factor_rows,
        diagonal_positions,
        input_positions,
        input_conjugate,
        column_offsets,
        column_positions,
        input_accum,
        size=size,
        factor_nnz=factor_nnz,
        row_width=row_width,
        column_width=column_width,
        upper_width=upper_width,
        is_cholesky=is_cholesky,
        is_zero_fill=is_zero_fill,
        diagonal_shift=diagonal_shift,
        pivot_tolerance=pivot_tolerance,
        drop_tolerance=drop_tolerance,
        maximum_fill_per_row=maximum_fill_per_row,
        allow_replacement=allow_replacement,
        replacement_value=replacement_value,
    )


def _csr_elimination_cuda_body(
    factor_indptr: Array,
    factor_indices: Array,
    factor_rows: Array,
    diagonal_positions: Array,
    input_positions: Array,
    input_conjugate: Array,
    column_offsets: Array,
    column_positions: Array,
    input_accum: Array,
    /,
    *,
    size: int,
    factor_nnz: int,
    row_width: int,
    column_width: int,
    upper_width: int,
    is_cholesky: bool,
    is_zero_fill: bool,
    diagonal_shift: float,
    pivot_tolerance: float,
    drop_tolerance: float,
    maximum_fill_per_row: int | None,
    allow_replacement: bool,
    replacement_value: float,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    batch_shape = input_accum.shape[:-1]
    batch_count = prod(batch_shape) if batch_shape else 1
    max_i32 = np.iinfo(np.int32).max
    if (
        _cusparse_precond_available()
        and np.dtype(input_accum.dtype) in _NATIVE_SPARSE_DTYPES
        and _eliminate_pivot is _ORIGINAL_ELIMINATE_PIVOT
        and batch_count > 0
        and size > 0
        and factor_indptr.dtype == jnp.dtype(jnp.int32)
        and factor_indices.dtype == jnp.dtype(jnp.int32)
        and size <= max_i32
        and factor_nnz <= max_i32
        and is_zero_fill
        and diagonal_shift == 0.0
        and pivot_tolerance == 0.0
        and drop_tolerance == 0.0
        and maximum_fill_per_row is None
        and not allow_replacement
    ):
        from .._cuda_native import cuda_partition_key
        from .backends import _cusparse_precond_ffi as cusparse_ffi

        flat_input = input_accum.reshape((batch_count, input_accum.shape[-1]))
        safe_input = jnp.maximum(input_positions, 0)
        gathered = flat_input[:, safe_input]
        gathered = jnp.where(input_conjugate[None, :], jnp.conj(gathered), gathered)
        csr_values = jnp.where(
            input_positions[None, :] >= 0,
            gathered,
            jnp.zeros((), dtype=input_accum.dtype),
        )
        mode: cusparse_ffi.CusparsePrecondMode = "ic0" if is_cholesky else "ilu0"
        val_in = csr_values[0] if not batch_shape else csr_values
        token = cusparse_ffi.analyze(
            val_in,
            factor_indptr,
            factor_indices,
            partition=cuda_partition_key(f"cusparse_precond_{mode}"),
            capacity=64,
            mode=mode,
            triangle="lower",
            unit_diagonal=False,
        )
        factored = cusparse_ffi.factorize(token, val_in, pivot_tolerance=0.0)
        raw_factor_vals, raw_status, id_after = jax.lax.optimization_barrier(
            (factored.factor_values, factored.status, factored.id)
        )
        cusparse_ffi.release(replace(factored, id=id_after))
        factor_vals = raw_factor_vals.reshape((batch_count, factor_nnz))
        real_dtype = np.dtype(jnp.finfo(input_accum.dtype).dtype)
        diag_vals = factor_vals[:, diagonal_positions]
        if is_cholesky:
            min_piv = jnp.min((jnp.real(diag_vals) ** 2).astype(real_dtype), axis=1)
        else:
            min_piv = jnp.min(jnp.abs(diag_vals).astype(real_dtype), axis=1)
        success_code = jnp.int32(int(SparseFactorizationStatus.SUCCESS))
        nonfinite_code = jnp.int32(int(SparseFactorizationStatus.NONFINITE))
        nonpos_code = jnp.int32(int(SparseFactorizationStatus.NONPOSITIVE_PIVOT))
        input_finite = jnp.all(jnp.isfinite(flat_input), axis=1)
        status_vec = raw_status.reshape((batch_count,))
        if is_cholesky and jnp.issubdtype(input_accum.dtype, jnp.complexfloating):
            input_diag = csr_values[:, diagonal_positions]
            real_diag = jnp.real(input_diag).astype(real_dtype)
            imag_abs = jnp.abs(jnp.imag(input_diag)).astype(real_dtype)
            hermitian_eps = (
                jnp.asarray(64.0, dtype=real_dtype) * jnp.finfo(real_dtype).eps
            )
            imag_tol = hermitian_eps * jnp.maximum(
                jnp.ones((), dtype=real_dtype), jnp.abs(real_diag)
            )
            nonhermitian_diag = jnp.any(
                jnp.isfinite(input_diag) & (imag_abs > imag_tol), axis=1
            )
            status_vec = jnp.where(
                (status_vec == success_code) & nonhermitian_diag,
                nonpos_code,
                status_vec,
            )
        status_vec = jnp.where(~input_finite, nonfinite_code, status_vec).astype(
            jnp.int32
        )
        zero_counts = jnp.zeros((batch_count,), dtype=jnp.int32)
        rejected = jnp.where(
            status_vec == success_code,
            zero_counts,
            jnp.ones((batch_count,), dtype=jnp.int32),
        )
        return (
            factor_vals.reshape(batch_shape + (factor_nnz,)),
            status_vec.reshape(batch_shape),
            min_piv.reshape(batch_shape),
            zero_counts.reshape(batch_shape),
            rejected.reshape(batch_shape),
            zero_counts.reshape(batch_shape),
        )
    return _csr_elimination_jax_batch(
        factor_indptr,
        factor_indices,
        factor_rows,
        diagonal_positions,
        input_positions,
        input_conjugate,
        column_offsets,
        column_positions,
        input_accum,
        size=size,
        factor_nnz=factor_nnz,
        row_width=row_width,
        column_width=column_width,
        upper_width=upper_width,
        is_cholesky=is_cholesky,
        is_zero_fill=is_zero_fill,
        diagonal_shift=diagonal_shift,
        pivot_tolerance=pivot_tolerance,
        drop_tolerance=drop_tolerance,
        maximum_fill_per_row=maximum_fill_per_row,
        allow_replacement=allow_replacement,
        replacement_value=replacement_value,
    )


_csr_elimination_p = jex_core.Primitive("phydrax_sparse_csr_elimination")
_csr_elimination_p.multiple_results = True
_csr_elimination_p.def_impl(partial(dispatch.apply_primitive, _csr_elimination_p))
_csr_elimination_p.def_abstract_eval(_csr_elimination_abstract)
mlir.register_lowering(
    _csr_elimination_p,
    mlir.lower_fun(_csr_elimination_jax_batch, multiple_results=True),
)
mlir.register_lowering(
    _csr_elimination_p,
    mlir.lower_fun(_csr_elimination_cpu_body, multiple_results=True),
    platform="cpu",
)
mlir.register_lowering(
    _csr_elimination_p,
    mlir.lower_fun(_csr_elimination_cuda_body, multiple_results=True),
    platform="cuda",
)


def _csr_elimination_jvp(
    primals: tuple[Array, ...],
    tangents: tuple[Array | ad.Zero, ...],
    **params: Any,
) -> tuple[tuple[Array, ...], tuple[Array | ad.Zero, ...]]:
    *static_args, input_accum = primals
    input_tangent = tangents[-1]
    if isinstance(input_tangent, ad.Zero):
        out = tuple(_csr_elimination_p.bind(*primals, **params))
        return out, tuple(ad.Zero(jax.typeof(o).to_tangent_aval()) for o in out)
    primals_out, tangents_out = jax.jvp(
        lambda x: _csr_elimination_jax_batch(*static_args, x, **params),
        (input_accum,),
        (input_tangent,),
    )
    normalized_tangents = tuple(
        ad.Zero(jax.typeof(p).to_tangent_aval())
        if isinstance(t, ad.Zero) or t.dtype == jax.dtypes.float0
        else t
        for p, t in zip(primals_out, tangents_out, strict=True)
    )
    return tuple(primals_out), normalized_tangents


def _csr_elimination_batch(
    operands: tuple[Array, ...],
    axes: tuple[int | None, ...],
    **params: Any,
) -> tuple[tuple[Array, ...], tuple[int | None, ...]]:
    if all(axis is None for axis in axes):
        return tuple(_csr_elimination_p.bind(*operands, **params)), (None,) * 6
    batch_size = next(
        operand.shape[axis]
        for operand, axis in zip(operands, axes, strict=True)
        if axis is not None
    )
    if any(axis is not None for axis in axes[:-1]):
        # Equal capacities do not imply equal sparsity patterns or index maps.
        def factor_lane(i: Array) -> tuple[Array, ...]:
            return tuple(
                _csr_elimination_p.bind(
                    *(
                        operand if axis is None else jnp.take(operand, i, axis=axis)
                        for operand, axis in zip(operands, axes, strict=True)
                    ),
                    **params,
                )
            )

        return jax.lax.map(factor_lane, jnp.arange(batch_size, dtype=jnp.int32)), (0,) * 6
    in_arr = operands[-1]
    in_axis = axes[-1]
    if in_axis is None:
        batched_in = jnp.broadcast_to(in_arr[None], (batch_size, *in_arr.shape))
    else:
        batched_in = jnp.moveaxis(in_arr, in_axis, 0)
    out = tuple(_csr_elimination_p.bind(*operands[:-1], batched_in, **params))
    return out, (0,) * 6


ad.primitive_jvps[_csr_elimination_p] = _csr_elimination_jvp
batching.primitive_batchers[_csr_elimination_p] = _csr_elimination_batch


def refresh_sparse_factorization_values(
    plan: SparseFactorizationPlan,
    values: ArrayLike,
    /,
) -> PreparedSparseFactorization:
    """Refresh traced numeric values in the plan's original CSR entry order.

    Symbolic analysis and pattern validation belong to
    :func:`prepare_sparse_factorization`. This numeric-only boundary accepts
    exactly ``plan.batch_shape + (plan.input_nnz,)`` values without inspecting
    traced CSR indices on the host.
    """
    if not isinstance(plan, SparseFactorizationPlan):
        raise TypeError("plan must be a SparseFactorizationPlan.")
    numeric_values = _validated_refresh_values(plan, values)
    if plan.supernodal is not None:
        supernodal_values = numeric_values.astype(jnp.dtype(plan.value_dtype))
        return _refresh_supernodal(plan, plan.supernodal, supernodal_values)
    schedule = plan.elimination
    if schedule is None:
        raise ValueError("Sparse factorization plan has no elimination schedule.")
    constants = _elimination_constants(plan)
    batch_count = prod(plan.batch_shape) if plan.batch_shape else 1
    flattened_input = numeric_values.reshape((batch_count, plan.input_nnz))
    if (
        _eliminate_pivot is _ORIGINAL_ELIMINATE_PIVOT
        and constants.accum_dtype in _NATIVE_SPARSE_DTYPES
        and (sparse_cpu_ffi_available() or _cusparse_precond_available())
    ):
        vals_acc, status_raw, min_piv_raw, replaced, rejected_raw, dropped = (
            _csr_elimination_p.bind(
                schedule.factor_indptr,
                schedule.factor_indices,
                schedule.factor_rows,
                plan.diagonal_positions,
                schedule.input_positions,
                schedule.input_conjugate,
                schedule.column_offsets,
                schedule.column_positions,
                flattened_input.astype(constants.accum_dtype),
                size=plan.shape[0],
                factor_nnz=plan.factor_size,
                row_width=schedule.row_width,
                column_width=schedule.column_width,
                upper_width=schedule.upper_width,
                is_cholesky=plan.kind == "cholesky",
                is_zero_fill=plan.policy.fill_level == 0,
                diagonal_shift=plan.policy.diagonal_shift,
                pivot_tolerance=plan.policy.pivot_tolerance,
                drop_tolerance=plan.policy.drop_tolerance,
                maximum_fill_per_row=plan.policy.maximum_fill_per_row,
                allow_replacement=plan.policy.allow_pivot_replacement,
                replacement_value=plan.policy.replacement_value,
            )
        )
        (
            values_out,
            status,
            minimum_pivot,
            rejected,
            factor_nonzeros,
            finite,
        ) = jax.vmap(
            lambda v, s, mp, rej: _finalize_elimination_factor(
                v,
                s,
                mp,
                rej,
                plan,
                constants.storage_dtype,
                constants.accum_dtype,
            )
        )(vals_acc, status_raw, min_piv_raw, rejected_raw)
    else:
        (
            values_out,
            status,
            minimum_pivot,
            replaced,
            rejected,
            dropped,
            factor_nonzeros,
            finite,
        ) = jax.vmap(
            lambda single: _factor_elimination_single(single, plan, schedule, constants)
        )(flattened_input)
    return _prepared(
        plan,
        values_out.reshape(plan.batch_shape + (plan.factor_size,)),
        status.reshape(plan.batch_shape),
        minimum_pivot.reshape(plan.batch_shape),
        replaced.reshape(plan.batch_shape),
        rejected.reshape(plan.batch_shape),
        dropped.reshape(plan.batch_shape),
        factor_nonzeros.reshape(plan.batch_shape),
        finite.reshape(plan.batch_shape),
    )


def _prepared(
    plan: SparseFactorizationPlan,
    values: Array,
    status: Array,
    minimum_pivot: Array,
    replaced: Array,
    rejected: Array,
    dropped: Array,
    factor_nonzeros: Array,
    finite: Array,
    /,
    *,
    input_values: Array | None = None,
) -> PreparedSparseFactorization:
    diagnostics = SparseFactorizationDiagnostics(
        minimum_pivot=minimum_pivot,
        replaced_pivots=replaced,
        rejected_pivots=rejected,
        dropped_entries=dropped,
        input_nonzeros=jnp.full(plan.batch_shape, plan.input_nnz, dtype=jnp.int32),
        factor_nonzeros=factor_nonzeros,
        fill_ratio=factor_nonzeros / max(plan.input_nnz, 1),
        finite=finite,
    )
    return PreparedSparseFactorization(
        plan=plan,
        factor_values=values,
        status=status,
        diagnostics=diagnostics,
        factorization_id=f"{plan.plan_id}/numeric",
        input_values=input_values,
    )


@dataclass(frozen=True)
class _SupernodalFactorCallback:
    """Host multifrontal refresh over any leading batch axes of the values.

    Returns panels, status, minimum pivot, replaced and rejected pivot counts,
    realized nonzeros, finiteness, the minimum pivot's panel position and the
    per-column pivot kinds that `_panel_tangent_p` reads to differentiate the
    panels without refactoring.
    """

    analysis: SupernodalAnalysis
    diagonal_shift: float
    pivot_tolerance: float
    allow_replacement: bool
    replacement_value: float

    def result_shapes(self, values: Array, /) -> tuple[jax.ShapeDtypeStruct, ...]:
        batch = values.shape[:-1]
        return (
            jax.ShapeDtypeStruct(batch + (self.analysis.factor_size,), values.dtype),
            jax.ShapeDtypeStruct(batch, jnp.int32),
            jax.ShapeDtypeStruct(batch, jnp.finfo(values.dtype).dtype),
            jax.ShapeDtypeStruct(batch, jnp.int32),
            jax.ShapeDtypeStruct(batch, jnp.int32),
            jax.ShapeDtypeStruct(batch, jnp.int32),
            jax.ShapeDtypeStruct(batch, jnp.bool_),
            jax.ShapeDtypeStruct(batch, jnp.int32),
            jax.ShapeDtypeStruct(batch + (self.analysis.size,), jnp.int8),
        )

    def __call__(self, values: np.ndarray, /) -> tuple[np.ndarray, ...]:
        values = np.asarray(values)
        batch = values.shape[:-1]
        panels = np.empty(batch + (self.analysis.factor_size,), dtype=values.dtype)
        status = np.empty(batch, dtype=np.int32)
        minimum_pivot = np.empty(batch, dtype=np.finfo(values.dtype).dtype)
        replaced = np.empty(batch, dtype=np.int32)
        rejected = np.empty(batch, dtype=np.int32)
        nonzeros = np.empty(batch, dtype=np.int32)
        finite = np.empty(batch, dtype=np.bool_)
        position = np.empty(batch, dtype=np.int32)
        kinds = np.empty(batch + (self.analysis.size,), dtype=np.int8)
        for index in np.ndindex(*batch):
            result = _supernodal.factor_values(
                self.analysis,
                values[index],
                self.diagonal_shift,
                self.pivot_tolerance,
                self.allow_replacement,
                self.replacement_value,
            )
            panels[index] = result.panels
            status[index] = result.status
            minimum_pivot[index] = result.minimum_pivot
            replaced[index] = result.replaced
            rejected[index] = result.rejected
            nonzeros[index] = np.count_nonzero(result.panels)
            finite[index] = result.status != _supernodal.STATUS_NONFINITE
            position[index] = result.minimum_position
            kinds[index] = result.pivot_kinds
        return (
            panels,
            status,
            minimum_pivot,
            replaced,
            rejected,
            nonzeros,
            finite,
            position,
            kinds,
        )


class SparseFactorizationAdmission(StrictModule):
    """Numeric pivot evidence of one supernodal refresh, without its panels.

    The fields equal the status and diagnostics that
    `refresh_sparse_factorization_values` reports for the same values.
    """

    status: Array
    minimum_pivot: Array
    replaced_pivots: Array
    rejected_pivots: Array
    finite: Array


@dataclass(frozen=True)
class _SupernodalAdmissionCallback:
    """Host multifrontal refresh that keeps only its pivot evidence.

    Each value set runs the same `factor_values` as the full refresh; its
    panels are released on the host before the next set, so no factor ever
    reaches a device buffer.
    """

    analysis: SupernodalAnalysis
    diagonal_shift: float
    pivot_tolerance: float
    allow_replacement: bool
    replacement_value: float

    def result_shapes(self, values: Array, /) -> tuple[jax.ShapeDtypeStruct, ...]:
        batch = values.shape[:-1]
        return (
            jax.ShapeDtypeStruct(batch, jnp.int32),
            jax.ShapeDtypeStruct(batch, jnp.finfo(values.dtype).dtype),
            jax.ShapeDtypeStruct(batch, jnp.int32),
            jax.ShapeDtypeStruct(batch, jnp.int32),
            jax.ShapeDtypeStruct(batch, jnp.bool_),
        )

    def __call__(self, values: np.ndarray, /) -> tuple[np.ndarray, ...]:
        values = np.asarray(values)
        batch = values.shape[:-1]
        status = np.empty(batch, dtype=np.int32)
        minimum_pivot = np.empty(batch, dtype=np.finfo(values.dtype).dtype)
        replaced = np.empty(batch, dtype=np.int32)
        rejected = np.empty(batch, dtype=np.int32)
        finite = np.empty(batch, dtype=np.bool_)
        for index in np.ndindex(*batch):
            result = _supernodal.factor_values(
                self.analysis,
                values[index],
                self.diagonal_shift,
                self.pivot_tolerance,
                self.allow_replacement,
                self.replacement_value,
            )
            status[index] = result.status
            minimum_pivot[index] = result.minimum_pivot
            replaced[index] = result.replaced
            rejected[index] = result.rejected
            finite[index] = result.status != _supernodal.STATUS_NONFINITE
            del result
        return status, minimum_pivot, replaced, rejected, finite


def numeric_admission_bytes(plan: SparseFactorizationPlan, /) -> int:
    """Working set of one `admit_sparse_factorization_values` call.

    The plan's admitted bytes (retained indices and the panels the refresh
    fills) plus the bounded multifrontal workspace of
    `numeric_workspace_bytes`: dense fronts, the pending update stack and the
    dense kernel temporaries, none of which ``factor_bytes`` charges.
    """
    if not isinstance(plan, SparseFactorizationPlan) or plan.supernodal is None:
        raise TypeError("Numeric admission requires a supernodal Cholesky plan.")
    itemsize = np.dtype(plan.value_dtype).itemsize
    return plan.factor_bytes + _supernodal.numeric_workspace_bytes(
        plan.supernodal, itemsize
    )


def admit_sparse_factorization_values(
    plan: SparseFactorizationPlan, values: ArrayLike, /
) -> SparseFactorizationAdmission:
    """Decide a supernodal refresh of ``values`` and keep only its evidence.

    The decision and evidence (status, minimum pivot, replaced and rejected
    pivots, finiteness) equal `refresh_sparse_factorization_values` for the
    same values, but the panels never leave the host refresh, so its working
    set is `numeric_admission_bytes`. The evidence carries no derivative:
    the values enter through ``stop_gradient``.
    """
    if not isinstance(plan, SparseFactorizationPlan):
        raise TypeError("plan must be a SparseFactorizationPlan.")
    if plan.supernodal is None:
        raise ValueError("Numeric admission requires a supernodal Cholesky plan.")
    numeric_values = _validated_refresh_values(plan, values).astype(
        jnp.dtype(plan.value_dtype)
    )
    policy = plan.policy
    callback = _SupernodalAdmissionCallback(
        plan.supernodal,
        policy.diagonal_shift,
        policy.pivot_tolerance,
        policy.allow_pivot_replacement,
        policy.replacement_value,
    )
    held = jax.lax.stop_gradient(numeric_values)
    analysis = plan.supernodal
    if _use_supernodal_cpu_ffi(
        held.dtype, _ORIGINAL_SUPERNODAL_FACTOR, _supernodal.factor_values, held
    ):
        status, minimum_pivot, replaced, rejected, finite = ffi_supernodal_admit(
            size=analysis.size,
            factor_size=analysis.factor_size,
            front_entries=analysis.front_entries,
            stack_entries=analysis.stack_entries,
            supernode_columns=analysis.supernode_columns,
            row_offsets=analysis.row_offsets,
            value_offsets=analysis.value_offsets,
            update_offsets=analysis.update_offsets,
            relative=analysis.relative,
            contiguous_update=analysis.contiguous_update,
            child_counts=analysis.child_counts,
            input_sources=analysis.input_sources,
            input_targets=analysis.input_targets,
            input_conjugate=analysis.input_conjugate,
            diagonal_targets=analysis.diagonal_targets,
            values=held,
            diagonal_shift=policy.diagonal_shift,
            pivot_tolerance=policy.pivot_tolerance,
            allow_replacement=policy.allow_pivot_replacement,
            replacement_value=policy.replacement_value,
        )
    else:
        status, minimum_pivot, replaced, rejected, finite = jax.pure_callback(
            callback, callback.result_shapes(held), held, vmap_method="broadcast_all"
        )
    return SparseFactorizationAdmission(status, minimum_pivot, replaced, rejected, finite)


class SparseFactorDerivativeError(LinearCapabilityError):
    """A reverse-mode cotangent reached supernodal factor panels.

    Supernodal solves differentiate at every order in forward and reverse mode
    through the retained input values. The factor panels and minimum pivot
    carry exact forward-mode derivatives at every order, but their tangents
    have no transpose, so reverse mode through them is refused at trace time.
    """


@dataclass(frozen=True)
class _SupernodalPanelCallback:
    """Host panel tangent or symmetric panel product over broadcast batch axes."""

    analysis: SupernodalAnalysis
    product: bool

    def __call__(self, *operands: np.ndarray) -> np.ndarray:
        arrays = tuple(np.asarray(operand) for operand in operands)
        batch = np.broadcast_shapes(*(array.shape[:-1] for array in arrays))
        floating = (arrays[0], arrays[-1])
        dtype = np.result_type(*floating)
        arrays = tuple(
            np.broadcast_to(array, batch + array.shape[-1:]) for array in arrays
        )
        kernel = (
            _supernodal.symmetric_product if self.product else _supernodal.tangent_values
        )
        result = np.empty(batch + (self.analysis.factor_size,), dtype=dtype)
        for index in np.ndindex(*batch):
            result[index] = kernel(self.analysis, *(array[index] for array in arrays))
        return result


def _panel_abstract(
    *operands: ShapedArray, analysis: SupernodalAnalysis, native_ffi: bool = False
) -> ShapedArray:
    del native_ffi
    batch = np.broadcast_shapes(*(operand.shape[:-1] for operand in operands))
    dtype = jnp.result_type(operands[0].dtype, operands[-1].dtype)
    return ShapedArray(batch + (analysis.factor_size,), dtype)


def _panel_host(
    *operands: Array,
    analysis: SupernodalAnalysis,
    product: bool,
    native_ffi: bool = False,
) -> Array:
    del native_ffi
    result = _panel_abstract(*map(jax.typeof, operands), analysis=analysis)
    return jax.pure_callback(
        _SupernodalPanelCallback(analysis, product),
        jax.ShapeDtypeStruct(result.shape, result.dtype),
        *operands,
        vmap_method="broadcast_all",
    )


def _panel_batch(
    primitive: jex_core.Primitive,
    operands: tuple[Array, ...],
    axes: tuple[int | None, ...],
    *,
    analysis: SupernodalAnalysis,
    native_ffi: bool,
) -> tuple[Array, int]:
    """Lead with the mapped axis; unmapped operands broadcast against it."""
    rank = max(operand.ndim - (axis is not None) for operand, axis in zip(operands, axes))
    aligned = []
    for operand, axis in zip(operands, axes):
        leading = operand[None] if axis is None else jnp.moveaxis(operand, axis, 0)
        padding = (1,) * (rank + 1 - leading.ndim)
        aligned.append(leading.reshape(leading.shape[:1] + padding + leading.shape[1:]))
    return primitive.bind(*aligned, analysis=analysis, native_ffi=native_ffi), 0


def _refuse_panel_transpose(
    cotangent: Array | ad.Zero,
    *operands: Array | ad.UndefinedPrimal,
    analysis: SupernodalAnalysis,
    native_ffi: bool,
) -> tuple[ad.Zero | None, ...]:
    del analysis, native_ffi
    if not isinstance(cotangent, ad.Zero):
        raise SparseFactorDerivativeError(
            "Reverse-mode differentiation of supernodal factor panels or the "
            "minimum pivot is unsupported; differentiate the solve, whose "
            "derivatives are solves with the prepared factor, or use forward mode."
        )
    return tuple(
        ad.Zero(operand.aval.to_tangent_aval())
        if ad.is_undefined_primal(operand)
        else None
        for operand in operands
    )


def _panel_product_cpu(
    left: Array, right: Array, /, *, analysis: SupernodalAnalysis, native_ffi: bool
) -> Array:
    dtype = jnp.result_type(left.dtype, right.dtype)
    if (
        native_ffi
        and np.dtype(dtype) in _NATIVE_SPARSE_DTYPES
        and sparse_cpu_ffi_available()
    ):
        return ffi_supernodal_product(
            size=analysis.size,
            factor_size=analysis.factor_size,
            front_entries=analysis.front_entries,
            stack_entries=analysis.stack_entries,
            supernode_columns=analysis.supernode_columns,
            row_offsets=analysis.row_offsets,
            value_offsets=analysis.value_offsets,
            update_offsets=analysis.update_offsets,
            relative=analysis.relative,
            contiguous_update=analysis.contiguous_update,
            child_counts=analysis.child_counts,
            left=left,
            right=right,
        )
    return _panel_host(left, right, analysis=analysis, product=True)


def _panel_tangent_cpu(
    panels: Array,
    kinds: Array,
    seed: Array,
    /,
    *,
    analysis: SupernodalAnalysis,
    native_ffi: bool,
) -> Array:
    dtype = jnp.result_type(panels.dtype, seed.dtype)
    if (
        native_ffi
        and np.dtype(dtype) in _NATIVE_SPARSE_DTYPES
        and sparse_cpu_ffi_available()
    ):
        return ffi_supernodal_tangent(
            size=analysis.size,
            factor_size=analysis.factor_size,
            front_entries=analysis.front_entries,
            stack_entries=analysis.stack_entries,
            supernode_columns=analysis.supernode_columns,
            row_offsets=analysis.row_offsets,
            value_offsets=analysis.value_offsets,
            update_offsets=analysis.update_offsets,
            relative=analysis.relative,
            contiguous_update=analysis.contiguous_update,
            child_counts=analysis.child_counts,
            panels=panels,
            pivot_kinds=kinds,
            seed=seed,
        )
    return _panel_host(panels, kinds, seed, analysis=analysis, product=False)


# ``tril(X Yᴴ + Y Xᴴ)`` of two panel-stored lower factors (bilinear).
_panel_product_p = jex_core.Primitive("phydrax_supernodal_panel_product")
_panel_product_p.def_impl(partial(dispatch.apply_primitive, _panel_product_p))
_panel_product_p.def_abstract_eval(_panel_abstract)
mlir.register_lowering(
    _panel_product_p,
    mlir.lower_fun(partial(_panel_host, product=True), multiple_results=False),
)
mlir.register_lowering(
    _panel_product_p,
    mlir.lower_fun(_panel_product_cpu, multiple_results=False),
    platform="cpu",
)

# Panel tangent ``dL`` solving ``tril(dL Lᴴ + L dLᴴ) = seed`` with stored panels
# ``L`` and their pivot kinds (linear in the seed).
_panel_tangent_p = jex_core.Primitive("phydrax_supernodal_panel_tangent")
_panel_tangent_p.def_impl(partial(dispatch.apply_primitive, _panel_tangent_p))
_panel_tangent_p.def_abstract_eval(_panel_abstract)
mlir.register_lowering(
    _panel_tangent_p,
    mlir.lower_fun(partial(_panel_host, product=False), multiple_results=False),
)
mlir.register_lowering(
    _panel_tangent_p,
    mlir.lower_fun(_panel_tangent_cpu, multiple_results=False),
    platform="cpu",
)


def _panel_product_jvp(
    primals: tuple[Array, Array],
    tangents: tuple[Array | ad.Zero, Array | ad.Zero],
    *,
    analysis: SupernodalAnalysis,
    native_ffi: bool,
) -> tuple[Array, Array | ad.Zero]:
    (left, right), (left_tangent, right_tangent) = primals, tangents
    result = _panel_product_p.bind(left, right, analysis=analysis, native_ffi=native_ffi)
    terms = []
    if not isinstance(left_tangent, ad.Zero):
        terms.append(
            _panel_product_p.bind(
                left_tangent, right, analysis=analysis, native_ffi=native_ffi
            )
        )
    if not isinstance(right_tangent, ad.Zero):
        terms.append(
            _panel_product_p.bind(
                left, right_tangent, analysis=analysis, native_ffi=native_ffi
            )
        )
    if not terms:
        return result, ad.Zero(jax.typeof(result))
    return result, terms[0] if len(terms) == 1 else terms[0] + terms[1]


def _panel_tangent_jvp(
    primals: tuple[Array, Array, Array],
    tangents: tuple[Array | ad.Zero, Array | ad.Zero, Array | ad.Zero],
    *,
    analysis: SupernodalAnalysis,
    native_ffi: bool,
) -> tuple[Array, Array | ad.Zero]:
    """Differentiate ``tril(X Lᴴ + L Xᴴ) = seed`` implicitly in ``L`` and seed.

    ``dX`` solves the same identity for ``d seed − tril(dL Xᴴ + X dLᴴ)``, so
    every order reuses the stored panels and this primitive.
    """
    (panels, kinds, seed), (panel_tangent, _, seed_tangent) = primals, tangents
    result = _panel_tangent_p.bind(
        panels, kinds, seed, analysis=analysis, native_ffi=native_ffi
    )
    right = seed_tangent
    if not isinstance(panel_tangent, ad.Zero):
        prod_ffi = (
            _supernodal.symmetric_product is _ORIGINAL_SUPERNODAL_PRODUCT
            and sparse_cpu_ffi_available()
        )
        coupling = _panel_product_p.bind(
            panel_tangent, result, analysis=analysis, native_ffi=prod_ffi
        )
        right = -coupling if isinstance(right, ad.Zero) else right - coupling
    if isinstance(right, ad.Zero):
        return result, ad.Zero(jax.typeof(result))
    return result, _panel_tangent_p.bind(
        panels, kinds, right, analysis=analysis, native_ffi=native_ffi
    )


ad.primitive_jvps[_panel_product_p] = _panel_product_jvp
ad.primitive_transposes[_panel_product_p] = _refuse_panel_transpose
batching.primitive_batchers[_panel_product_p] = partial(_panel_batch, _panel_product_p)
ad.primitive_jvps[_panel_tangent_p] = _panel_tangent_jvp
ad.primitive_transposes[_panel_tangent_p] = _refuse_panel_transpose
batching.primitive_batchers[_panel_tangent_p] = partial(_panel_batch, _panel_tangent_p)


def _panel_seed(analysis: SupernodalAnalysis, direction: Array, /) -> Array:
    """Scatter a value direction onto the panel pattern, as the refresh does."""
    gathered = direction[..., analysis.input_sources]
    if jnp.iscomplexobj(direction):
        gathered = jnp.where(analysis.input_conjugate, jnp.conj(gathered), gathered)
    seed = jnp.zeros(direction.shape[:-1] + (analysis.factor_size,), direction.dtype)
    return seed.at[..., analysis.input_targets].set(gathered)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _supernodal_refresh(
    callback: _SupernodalFactorCallback, values: Array, /
) -> tuple[Array, ...]:
    if _use_supernodal_cpu_ffi(
        values.dtype, _ORIGINAL_SUPERNODAL_FACTOR, _supernodal.factor_values, values
    ):
        analysis = callback.analysis
        return ffi_supernodal_factor(
            size=analysis.size,
            factor_size=analysis.factor_size,
            front_entries=analysis.front_entries,
            stack_entries=analysis.stack_entries,
            supernode_columns=analysis.supernode_columns,
            row_offsets=analysis.row_offsets,
            value_offsets=analysis.value_offsets,
            update_offsets=analysis.update_offsets,
            relative=analysis.relative,
            contiguous_update=analysis.contiguous_update,
            child_counts=analysis.child_counts,
            input_sources=analysis.input_sources,
            input_targets=analysis.input_targets,
            input_conjugate=analysis.input_conjugate,
            diagonal_targets=analysis.diagonal_targets,
            values=values,
            diagonal_shift=callback.diagonal_shift,
            pivot_tolerance=callback.pivot_tolerance,
            allow_replacement=callback.allow_replacement,
            replacement_value=callback.replacement_value,
        )
    return jax.pure_callback(
        callback, callback.result_shapes(values), values, vmap_method="broadcast_all"
    )


@_supernodal_refresh.defjvp
def _supernodal_refresh_jvp(
    callback: _SupernodalFactorCallback,
    primals: tuple[Array],
    tangents: tuple[Array],
) -> tuple[tuple[Array, ...], tuple[Array | np.ndarray, ...]]:
    """Exact panel tangents from the refreshed panels, at every order.

    The panel tangent solves the linearized factor identity with the stored
    panels (`_panel_tangent_p`), so no tangent refactors the values and every
    higher derivative recurses through the same primitive. The minimum pivot
    ``|L_kk|²`` moves with ``2 Re(conj(L_kk) dL_kk)`` when it is an accepted
    pivot and is constant when replaced or continued. Integer and boolean
    evidence has no tangent.
    """
    (values,), (direction,) = primals, tangents
    primal = _supernodal_refresh(callback, values)
    panels, _, minimum_pivot, *_, position, kinds = primal
    analysis = callback.analysis
    tangent_ffi = (
        _supernodal.tangent_values is _ORIGINAL_SUPERNODAL_TANGENT
        and sparse_cpu_ffi_available()
    )
    panel_tangent = _panel_tangent_p.bind(
        panels,
        kinds,
        _panel_seed(analysis, direction),
        analysis=analysis,
        native_ffi=tangent_ffi,
    )
    safe = jnp.maximum(position, 0)[..., None]
    pivot = jnp.take_along_axis(panels, safe, axis=-1)[..., 0]
    pivot_tangent = jnp.take_along_axis(panel_tangent, safe, axis=-1)[..., 0]
    minimum_tangent = jnp.where(
        position >= 0, 2.0 * jnp.real(jnp.conj(pivot) * pivot_tangent), 0.0
    ).astype(minimum_pivot.dtype)
    integer_tangents = tuple(
        np.zeros(output.shape, dtype=jax.dtypes.float0)
        for output in (
            primal[1],
            primal[3],
            primal[4],
            primal[5],
            primal[6],
            primal[7],
            primal[8],
        )
    )
    return primal, (
        panel_tangent,
        integer_tangents[0],
        minimum_tangent,
        *integer_tangents[1:],
    )


def _refresh_supernodal(
    plan: SparseFactorizationPlan, analysis: SupernodalAnalysis, values: Array, /
) -> PreparedSparseFactorization:
    """Multifrontal numeric refresh through one host callback per value set."""
    policy = plan.policy
    panels, status, minimum_pivot, replaced, rejected, nonzeros, finite, _, _ = (
        _supernodal_refresh(
            _SupernodalFactorCallback(
                analysis,
                policy.diagonal_shift,
                policy.pivot_tolerance,
                policy.allow_pivot_replacement,
                policy.replacement_value,
            ),
            values,
        )
    )
    return _prepared(
        plan,
        panels,
        status,
        minimum_pivot,
        replaced,
        rejected,
        jnp.zeros(plan.batch_shape, dtype=jnp.int32),
        nonzeros,
        finite,
        input_values=values,
    )


def factorize_sparse(
    operator: AbstractSparseLinearOperator,
    policy: SparseFactorizationPolicy | None = None,
    /,
) -> PreparedSparseFactorization:
    """Symbolically plan and numerically factor one sparse operator."""
    plan = prepare_sparse_factorization(operator, policy)
    return refresh_sparse_factorization(plan, operator)


__all__ = [
    "PreparedSparseFactorization",
    "SparseFactorDerivativeError",
    "SparseFactorizationDiagnostics",
    "SparseFactorizationKind",
    "SparseFactorizationPlan",
    "SparseFactorizationPolicy",
    "SparseFactorizationSolveResult",
    "SparseFactorizationStatus",
    "factorize_sparse",
    "prepare_sparse_factorization",
    "refresh_sparse_factorization",
    "refresh_sparse_factorization_values",
]
