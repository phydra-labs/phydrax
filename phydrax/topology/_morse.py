#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import numpy as np

from .._compute._runtime import ComputeStatus
from .._compute._tda import tda_compute_available, tda_morse_cancel_unit
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ._integer import ExactChainComplex, ExactIntegerCOO
from ._resources import TopologyResourceError, TopologyResourcePolicy


class MorseReductionResult(StrictModule, NonTrainableState):
    """Exact elementary unit cancellation and its reduced chain complex."""

    source: ExactChainComplex
    reduced: ExactChainComplex
    degree: int = eqx.field(static=True)
    lower_cell: int = eqx.field(static=True)
    upper_cell: int = eqx.field(static=True)
    pivot: int = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        source: ExactChainComplex,
        reduced: ExactChainComplex,
        degree: int,
        lower_cell: int,
        upper_cell: int,
        pivot: int,
        /,
    ) -> None:
        self.source = source
        self.reduced = reduced
        self.degree = int(degree)
        self.lower_cell = int(lower_cell)
        self.upper_cell = int(upper_cell)
        self.pivot = int(pivot)
        self.result_id = canonical_fingerprint(
            {
                "kind": "morse-reduction-result",
                "source": source.complex_id,
                "reduced": reduced.complex_id,
                "degree": int(degree),
                "lower": int(lower_cell),
                "upper": int(upper_cell),
                "pivot": int(pivot),
            }
        )


def _from_dense(
    matrix: np.ndarray, /, *, source_id: str, target_id: str
) -> ExactIntegerCOO:
    rows, columns = np.nonzero(np.asarray(matrix, dtype=object))
    return ExactIntegerCOO(
        matrix.shape[0],
        matrix.shape[1],
        rows.astype(np.int32),
        columns.astype(np.int32),
        tuple(
            int(matrix[row, column]) for row, column in zip(rows, columns, strict=True)
        ),
        source_id=source_id,
        target_id=target_id,
    )


_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _delete_sparse_column(
    matrix: ExactIntegerCOO,
    column_to_delete: int,
    /,
    *,
    source_id: str,
    target_id: str,
) -> ExactIntegerCOO:
    rows: list[int] = []
    cols: list[int] = []
    coeffs: list[int] = []
    for row, col, coeff in matrix.entries():
        if col == column_to_delete:
            continue
        rows.append(row)
        cols.append(col - 1 if col > column_to_delete else col)
        coeffs.append(coeff)
    return ExactIntegerCOO(
        matrix.row_count,
        matrix.column_count - 1,
        np.asarray(rows, dtype=np.int32),
        np.asarray(cols, dtype=np.int32),
        tuple(coeffs),
        source_id=source_id,
        target_id=target_id,
    )


def _delete_sparse_row(
    matrix: ExactIntegerCOO,
    row_to_delete: int,
    /,
    *,
    source_id: str,
    target_id: str,
) -> ExactIntegerCOO:
    rows: list[int] = []
    cols: list[int] = []
    coeffs: list[int] = []
    for row, col, coeff in matrix.entries():
        if row == row_to_delete:
            continue
        rows.append(row - 1 if row > row_to_delete else row)
        cols.append(col)
        coeffs.append(coeff)
    return ExactIntegerCOO(
        matrix.row_count - 1,
        matrix.column_count,
        np.asarray(rows, dtype=np.int32),
        np.asarray(cols, dtype=np.int32),
        tuple(coeffs),
        source_id=source_id,
        target_id=target_id,
    )


def _retag_sparse(
    matrix: ExactIntegerCOO, /, *, source_id: str, target_id: str
) -> ExactIntegerCOO:
    return ExactIntegerCOO(
        matrix.row_count,
        matrix.column_count,
        np.asarray(matrix.row_indices, dtype=np.int32),
        np.asarray(matrix.column_indices, dtype=np.int32),
        matrix.coefficients,
        source_id=source_id,
        target_id=target_id,
    )


def cancel_unit_pair(
    complex: ExactChainComplex,
    degree: int,
    lower_cell: int,
    upper_cell: int,
    /,
    *,
    resources: TopologyResourcePolicy | None = None,
) -> MorseReductionResult:
    """Cancel one unit boundary pair by exact Schur-complement elimination."""
    policy = TopologyResourcePolicy() if resources is None else resources
    degree_ = int(degree)
    if degree_ <= 0 or degree_ >= len(complex.boundaries):
        raise ValueError("Morse cancellation degree must be positive and represented.")
    lower = int(lower_cell)
    upper = int(upper_cell)
    target_boundary = complex.boundaries[degree_]
    if (
        lower < 0
        or lower >= target_boundary.row_count
        or upper < 0
        or upper >= target_boundary.column_count
    ):
        raise ValueError("Morse cancellation cell index is out of range.")

    identifier = f"morse:{complex.complex_id}:{degree_}:{lower}:{upper}"
    if tda_compute_available() and all(
        _INT64_MIN <= coeff <= _INT64_MAX for coeff in target_boundary.coefficients
    ):
        status, native_pivot, out_r, out_c, out_v = tda_morse_cancel_unit(
            target_boundary.row_count,
            target_boundary.column_count,
            np.asarray(target_boundary.row_indices, dtype=np.int32),
            np.asarray(target_boundary.column_indices, dtype=np.int32),
            np.asarray(target_boundary.coefficients, dtype=np.int64),
            lower,
            upper,
            policy.max_reduction_entries,
        )
        if status is ComputeStatus.INVALID_INPUT:
            raise ValueError("Integral Morse cancellation requires a unit pivot ±1.")
        if status is ComputeStatus.CAPACITY_EXCEEDED:
            raise TopologyResourceError(
                "Exact Morse cancellation exceeded max_reduction_entries."
            )
        if status is ComputeStatus.OK:
            boundaries_native: list[ExactIntegerCOO] = []
            for current_degree, matrix in enumerate(complex.boundaries):
                src_id = f"{identifier}:degree:{current_degree}"
                tgt_id = f"{identifier}:degree:{current_degree - 1}"
                if current_degree == degree_:
                    boundaries_native.append(
                        ExactIntegerCOO(
                            matrix.row_count - 1,
                            matrix.column_count - 1,
                            out_r,
                            out_c,
                            tuple(int(v) for v in out_v.tolist()),
                            source_id=src_id,
                            target_id=tgt_id,
                        )
                    )
                elif current_degree == degree_ - 1:
                    boundaries_native.append(
                        _delete_sparse_column(
                            matrix, lower, source_id=src_id, target_id=tgt_id
                        )
                    )
                elif current_degree == degree_ + 1:
                    boundaries_native.append(
                        _delete_sparse_row(
                            matrix, upper, source_id=src_id, target_id=tgt_id
                        )
                    )
                else:
                    boundaries_native.append(
                        _retag_sparse(matrix, source_id=src_id, target_id=tgt_id)
                    )
            reduced_native = ExactChainComplex(boundaries_native, complex_id=identifier)
            return MorseReductionResult(
                complex,
                reduced_native,
                degree_,
                lower,
                upper,
                native_pivot,
            )
        # RANGE_ERROR escalates to arbitrary-precision Python integer path below.

    matrices = [boundary.dense(resources=policy) for boundary in complex.boundaries]
    boundary = matrices[degree_]
    pivot = int(boundary[lower, upper])
    if abs(pivot) != 1:
        raise ValueError("Integral Morse cancellation requires a unit pivot ±1.")
    inverse = pivot
    remaining_rows = [index for index in range(boundary.shape[0]) if index != lower]
    remaining_columns = [index for index in range(boundary.shape[1]) if index != upper]
    updated = np.empty((len(remaining_rows), len(remaining_columns)), dtype=object)
    for row_position, row in enumerate(remaining_rows):
        for column_position, column in enumerate(remaining_columns):
            updated[row_position, column_position] = int(boundary[row, column]) - int(
                boundary[row, upper]
            ) * inverse * int(boundary[lower, column])
    matrices[degree_] = updated
    matrices[degree_ - 1] = np.delete(matrices[degree_ - 1], lower, axis=1)
    if degree_ + 1 < len(matrices):
        matrices[degree_ + 1] = np.delete(matrices[degree_ + 1], upper, axis=0)
    boundaries = []
    for current_degree, matrix in enumerate(matrices):
        boundaries.append(
            _from_dense(
                matrix,
                source_id=f"{identifier}:degree:{current_degree}",
                target_id=f"{identifier}:degree:{current_degree - 1}",
            )
        )
    reduced = ExactChainComplex(boundaries, complex_id=identifier)
    return MorseReductionResult(
        complex,
        reduced,
        degree_,
        lower,
        upper,
        pivot,
    )


__all__ = ["MorseReductionResult", "cancel_unit_pair"]
