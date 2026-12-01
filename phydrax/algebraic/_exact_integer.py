#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from numbers import Integral
from typing import Any, NamedTuple

import numpy as np

from ..linalg._exact import solve_exact


def _integer_matrix(values: Any, /) -> np.ndarray:
    array = np.asarray(values, dtype=object)
    if array.ndim != 2:
        raise ValueError("Exact integer matrices must be rank two.")
    result = np.empty(array.shape, dtype=object)
    for index in np.ndindex(array.shape):
        value = array[index]
        integer = int(value)
        if value != integer:
            raise ValueError("Exact integer matrices must contain integer values.")
        result[index] = integer
    return result


def exact_integer_rank(values: Any, /) -> int:
    """Return matrix rank using fraction-free exact row elimination."""

    matrix = _integer_matrix(values)
    rows, columns = matrix.shape
    rank = 0
    previous_pivot = 1
    for column in range(columns):
        pivot_row = next(
            (row for row in range(rank, rows) if matrix[row, column] != 0),
            None,
        )
        if pivot_row is None:
            continue
        if pivot_row != rank:
            matrix[[rank, pivot_row]] = matrix[[pivot_row, rank]]
        pivot = matrix[rank, column]
        for row in range(rank + 1, rows):
            for target_column in range(column + 1, columns):
                numerator = (
                    pivot * matrix[row, target_column]
                    - matrix[row, column] * matrix[rank, target_column]
                )
                matrix[row, target_column] = numerator // previous_pivot
            matrix[row, column] = 0
        previous_pivot = pivot
        rank += 1
        if rank == rows:
            break
    return rank


def exact_integer_determinant(values: Sequence[Sequence[int]] | np.ndarray, /) -> int:
    """Return the exact determinant of a square integer matrix.

    Fraction-free Bareiss elimination keeps every intermediate an exact
    arbitrary-precision integer: each update ``(pivot * a - b * c) //
    previous_pivot`` divides exactly.  Row swaps flip the sign and a column
    without a pivot makes the matrix singular, returning zero.
    """

    array = np.asarray(values)
    if array.dtype.kind not in "iuO" or any(
        isinstance(value, bool) or not isinstance(value, Integral) for value in array.flat
    ):
        raise TypeError("Exact determinants require integer matrix entries.")
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("Exact determinants require a square rank-two matrix.")
    matrix = _integer_matrix(array)
    size = matrix.shape[0]
    sign = 1
    previous_pivot = 1
    for column in range(size):
        pivot_row = next(
            (row for row in range(column, size) if matrix[row, column] != 0),
            None,
        )
        if pivot_row is None:
            return 0
        if pivot_row != column:
            matrix[[column, pivot_row]] = matrix[[pivot_row, column]]
            sign = -sign
        pivot = matrix[column, column]
        for row in range(column + 1, size):
            for target_column in range(column + 1, size):
                numerator = (
                    pivot * matrix[row, target_column]
                    - matrix[row, column] * matrix[column, target_column]
                )
                matrix[row, target_column] = numerator // previous_pivot
            matrix[row, column] = 0
        previous_pivot = pivot
    return sign * int(matrix[size - 1, size - 1]) if size else 1


class _IntegerWork:
    """Shared scalar and allocation guards for bounded integer reduction."""

    def __init__(
        self,
        max_entries: int,
        max_operations: int,
        max_bits: int,
        resource_error: type[Exception],
        /,
    ) -> None:
        self.max_entries = max_entries
        self.max_operations = max_operations
        self.max_bits = max_bits
        self.resource_error = resource_error
        self.operations = 0
        self.peak_bits = 0
        self.peak_dense_entries = 0
        self.trace_entries = 0

    def charge(self, operations: int = 1) -> None:
        if operations > self.max_operations - self.operations:
            raise self.resource_error("Integer Smith reduction exceeds max_operations.")
        self.operations += operations

    def workspace(self, entries: int) -> None:
        if entries + self.trace_entries > self.max_entries:
            raise self.resource_error(
                "Integer Smith workspace exceeds max_reduction_entries."
            )
        self.peak_dense_entries = max(self.peak_dense_entries, entries)

    def retain_trace(self, entries: int) -> None:
        self.trace_entries += entries
        self.workspace(self.peak_dense_entries)

    def integer(self, value: int) -> int:
        bits = value.bit_length()
        if bits > self.max_bits:
            raise self.resource_error(
                "Integer Smith coefficient exceeds max_rational_bit_length."
            )
        self.peak_bits = max(self.peak_bits, bits)
        return value

    def product(self, left: int, right: int) -> int:
        if left and right and left.bit_length() + right.bit_length() - 1 > self.max_bits:
            raise self.resource_error(
                "Integer Smith product exceeds max_rational_bit_length."
            )
        return self.integer(left * right)

    def matmul(self, left: np.ndarray, right: np.ndarray, /) -> np.ndarray:
        rows, inner = left.shape
        columns = right.shape[1]
        self.charge(rows * columns * (1 + 2 * inner))
        result = np.zeros((rows, columns), dtype=object)
        for row in range(rows):
            for column in range(columns):
                total = 0
                for index in range(inner):
                    a = int(left[row, index])
                    b = int(right[index, column])
                    if a and b:
                        total = self.integer(total + self.product(a, b))
                result[row, column] = total
        return result


# An elementary operation is (kind, target, source, multiplier).
_SmithOperation = tuple[int, int, int, int]
_SmithTrace = tuple[_SmithOperation, ...]
_ROW_SWAP, _COLUMN_SWAP, _ROW_ADD, _COLUMN_ADD, _ROW_NEGATE = range(5)


class _SmithReduction(NamedTuple):
    diagonal: np.ndarray
    left: np.ndarray
    right: np.ndarray
    left_inverse: np.ndarray | None
    right_inverse: np.ndarray | None
    rank: int
    trace: _SmithTrace


def _line_operation(
    matrix: np.ndarray,
    kind: int,
    target: int,
    source: int,
    factor: int,
    work: _IntegerWork | None,
    /,
) -> None:
    if kind == _COLUMN_SWAP or kind == _COLUMN_ADD:
        matrix = matrix.T
    if work is None:
        if kind == _ROW_SWAP or kind == _COLUMN_SWAP:
            matrix[[target, source]] = matrix[[source, target]]
        elif kind == _ROW_NEGATE:
            matrix[target] *= -1
        else:
            matrix[target] += factor * matrix[source]
        return
    width = matrix.shape[1]
    work.charge(width * (2 if kind == _ROW_ADD or kind == _COLUMN_ADD else 1))
    for column in range(width):
        value = int(matrix[target, column])
        if kind == _ROW_SWAP or kind == _COLUMN_SWAP:
            matrix[target, column], matrix[source, column] = matrix[source, column], value
        elif kind == _ROW_NEGATE:
            matrix[target, column] = -value
        else:
            product = work.product(factor, int(matrix[source, column]))
            matrix[target, column] = work.integer(value + product)


def smith_normal_decomposition(
    values: Any,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return D, U, V with U @ values @ V == D over the integers."""

    original = _integer_matrix(values)
    reduction = _smith_reduce(original)
    diagonal, left, right = reduction.diagonal, reduction.left, reduction.right
    if not np.array_equal(left @ original @ right, diagonal):
        raise RuntimeError("Exact Smith decomposition identity failed.")
    return diagonal, left, right


def _smith_reduce(
    values: np.ndarray,
    /,
    *,
    work: _IntegerWork | None = None,
    left_inverse: bool = False,
    right_inverse: bool = False,
    record: bool = False,
    replay: _SmithTrace | None = None,
) -> _SmithReduction:
    """Reduce an exact integer array, or replay elementary unimodular operations."""
    rows, columns = values.shape
    if work is not None:
        transforms = (1 + left_inverse) * rows**2 + (1 + right_inverse) * columns**2
        work.workspace(rows * columns + transforms)
        work.charge(rows * columns * 2 + transforms)
        for value in values.flat:
            work.integer(int(value))
    matrix = values.copy()
    left = np.eye(rows, dtype=object)
    right = np.eye(columns, dtype=object)
    left_back = np.eye(rows, dtype=object) if left_inverse else None
    right_back = np.eye(columns, dtype=object) if right_inverse else None
    trace: list[_SmithOperation] = []

    def apply(kind: int, target: int, source: int, factor: int = 0) -> None:
        if work is not None:
            work.charge()
            work.integer(factor)
        if record:
            if work is not None:
                work.retain_trace(4)
            trace.append((kind, target, source, factor))
        _line_operation(matrix, kind, target, source, factor, work)
        if kind == _COLUMN_SWAP or kind == _COLUMN_ADD:
            _line_operation(right, kind, target, source, factor, work)
            if right_back is not None:
                inverse_kind = _ROW_SWAP if kind == _COLUMN_SWAP else _ROW_ADD
                _line_operation(right_back, inverse_kind, source, target, -factor, work)
        else:
            _line_operation(left, kind, target, source, factor, work)
            if left_back is not None:
                if kind == _ROW_NEGATE:
                    _line_operation(left_back.T, _ROW_NEGATE, target, source, 0, work)
                else:
                    inverse_kind = _COLUMN_SWAP if kind == _ROW_SWAP else _COLUMN_ADD
                    _line_operation(
                        left_back, inverse_kind, source, target, -factor, work
                    )

    if replay is not None:
        if work is not None:
            work.retain_trace(4 * len(replay))
        for kind, target, source, factor in replay:
            if not all(type(value) is int for value in (kind, target, source, factor)):
                raise ValueError("Smith operations require integer entries.")
            if kind not in (_ROW_SWAP, _COLUMN_SWAP, _ROW_ADD, _COLUMN_ADD, _ROW_NEGATE):
                raise ValueError("Invalid Smith operation.")
            size = columns if kind == _COLUMN_SWAP or kind == _COLUMN_ADD else rows
            if not (0 <= target < size and 0 <= source < size):
                raise ValueError("Smith operation indexes outside the matrix.")
            if kind == _ROW_NEGATE:
                valid = target == source and factor == 0
            elif kind == _ROW_SWAP or kind == _COLUMN_SWAP:
                valid = target != source and factor == 0
            else:
                valid = target != source and factor != 0
            if not valid:
                raise ValueError("Invalid elementary Smith transformation.")
            apply(kind, target, source, factor)
    else:
        _smith_pivot(matrix, apply, work)

    if work is not None:
        work.charge(rows * columns)
    rank = 0
    previous = 1
    for row in range(rows):
        for column in range(columns):
            entry = int(matrix[row, column])
            if not entry:
                continue
            if row != column or row != rank or entry < 0 or entry % previous:
                raise ValueError(
                    "Elementary Smith operations did not produce Smith form."
                )
            previous = entry
            rank += 1
    return _SmithReduction(matrix, left, right, left_back, right_back, rank, tuple(trace))


def _smith_pivot(
    matrix: np.ndarray,
    apply: Callable[[int, int, int, int], None],
    work: _IntegerWork | None,
    /,
) -> None:
    rows, columns = matrix.shape
    for pivot in range(min(rows, columns)):
        if work is not None:
            work.charge((rows - pivot) * (columns - pivot))
        smallest: tuple[int, int, int] | None = None
        for row in range(pivot, rows):
            for column in range(pivot, columns):
                magnitude = abs(int(matrix[row, column]))
                if magnitude and (smallest is None or magnitude < smallest[0]):
                    smallest = (magnitude, row, column)
        if smallest is None:
            return
        _, row, column = smallest
        if row != pivot:
            apply(_ROW_SWAP, pivot, row, 0)
        if column != pivot:
            apply(_COLUMN_SWAP, pivot, column, 0)

        while True:
            if work is not None:
                work.charge(rows + columns - 2 * pivot)
            changed = False
            divisor = int(matrix[pivot, pivot])
            for row in range(pivot + 1, rows):
                entry = int(matrix[row, pivot])
                if entry:
                    quotient = entry // divisor
                    if quotient:
                        apply(_ROW_ADD, row, pivot, -quotient)
                    if matrix[row, pivot]:
                        apply(_ROW_SWAP, row, pivot, 0)
                    changed = True
                    break
            if changed:
                continue
            for column in range(pivot + 1, columns):
                entry = int(matrix[pivot, column])
                if entry:
                    quotient = entry // divisor
                    if quotient:
                        apply(_COLUMN_ADD, column, pivot, -quotient)
                    if matrix[pivot, column]:
                        apply(_COLUMN_SWAP, column, pivot, 0)
                    changed = True
                    break
            if changed:
                continue
            if work is not None:
                work.charge((rows - pivot - 1) * (columns - pivot - 1))
            offender = next(
                (
                    row
                    for row in range(pivot + 1, rows)
                    for column in range(pivot + 1, columns)
                    if matrix[row, column] % divisor
                ),
                None,
            )
            if offender is None:
                break
            apply(_ROW_ADD, pivot, offender, 1)
        if matrix[pivot, pivot] < 0:
            apply(_ROW_NEGATE, pivot, pivot, 0)


def invert_unimodular(values: Any, /) -> np.ndarray:
    """Invert a square unimodular integer matrix exactly."""

    matrix = _integer_matrix(values)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Unimodular inversion requires a square matrix.")
    size = matrix.shape[0]
    rational_inverse = solve_exact(
        [
            [Fraction(matrix[row, column]) for column in range(size)]
            for row in range(size)
        ],
        [[Fraction(int(row == column)) for column in range(size)] for row in range(size)],
        singular_message="Matrix is singular and not unimodular.",
    )
    inverse = np.empty((size, size), dtype=object)
    for row in range(size):
        for column in range(size):
            value = rational_inverse[row][column]
            if value.denominator != 1:
                raise ValueError(
                    "Matrix inverse is not integral; matrix is not unimodular."
                )
            inverse[row, column] = value.numerator
    return inverse


def smith_rank(diagonal: Any, /) -> int:
    matrix = np.asarray(diagonal, dtype=object)
    return sum(matrix[index, index] != 0 for index in range(min(matrix.shape)))


__all__ = [
    "exact_integer_determinant",
    "exact_integer_rank",
    "invert_unimodular",
    "smith_normal_decomposition",
    "smith_rank",
]
