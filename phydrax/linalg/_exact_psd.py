#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bounded host certificates for the sign of a symmetric rational form."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import final

from .._fingerprint import canonical_fingerprint, LazyCanonicalSequence
from ._exact_proof_resources import ExactProofResourceError, ExactProofResources


type _ExactScalar = int | Fraction | str | Decimal
type _Vector = tuple[Fraction, ...]
type _Matrix = tuple[_Vector, ...]

_ZERO = Fraction(0)
_ONE = Fraction(1)
_TWO = Fraction(2)


@final
@dataclass(frozen=True, slots=True)
class ExactPSDCertificate:
    """A source-bound weighted Gram witness or a rational negative direction.

    The Gram claim is ``matrix = B.T @ diag(weights) @ B`` where ``B`` has
    ``factor_rows`` as its rows. Empty rows and weights claim a zero matrix.
    A negative direction excludes any Gram data. Replay is required before
    treating either claim as evidence.
    """

    dimension: int
    matrix_id: str
    factor_rows: _Matrix
    weights: _Vector
    negative_direction: _Vector | None
    certificate_id: str

    @property
    def positive_semidefinite(self) -> bool:
        """Whether this certificate claims PSD rather than refuting it."""
        return self.negative_direction is None


def _admit_matrix(
    matrix: Sequence[Sequence[_ExactScalar]], resources: ExactProofResources, /
) -> _Matrix:
    if not isinstance(matrix, Sequence) or isinstance(matrix, (str, bytes, bytearray)):
        raise TypeError("Exact PSD matrices must be sequences of rows.")
    dimension = len(matrix)
    if dimension == 0:
        raise ValueError("Exact PSD matrices must be non-empty and square.")
    resources.require_dimension(dimension)
    resources.require_workspace(dimension * dimension + dimension)
    rows = tuple(matrix[i] for i in range(dimension))
    for row in rows:
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
            raise TypeError("Exact PSD matrix rows must be sequences of exact scalars.")
        if len(row) != dimension:
            raise ValueError("Exact PSD matrices must be non-empty and square.")
    exact = tuple(
        tuple(resources.fraction(row[j]) for j in range(dimension)) for row in rows
    )
    if any(exact[i][j] != exact[j][i] for i in range(dimension) for j in range(i)):
        raise ValueError("Exact PSD matrices must be symmetric.")
    return exact


def _encode_vector(vector: _Vector, /) -> LazyCanonicalSequence:
    # Hexadecimal keeps the exact numerator/positive-denominator pair portable
    # even when an admitted integer exceeds Python's decimal conversion limit.
    return LazyCanonicalSequence(
        lambda: ((format(x.numerator, "x"), format(x.denominator, "x")) for x in vector)
    )


def _encode_matrix(matrix: _Matrix, /) -> LazyCanonicalSequence:
    return LazyCanonicalSequence(lambda: map(_encode_vector, matrix))


def _matrix_id(matrix: _Matrix, /) -> str:
    return canonical_fingerprint(
        {
            "kind": "exact-psd-matrix",
            "entries": _encode_matrix(matrix),
        }
    )


def _certificate_id(
    matrix_id: str, factor_rows: _Matrix, weights: _Vector, direction: _Vector | None, /
) -> str:
    return canonical_fingerprint(
        {
            "kind": "exact-psd-certificate",
            "matrix_id": matrix_id,
            "factor_rows": _encode_matrix(factor_rows),
            "weights": _encode_vector(weights),
            "negative_direction": None
            if direction is None
            else _encode_vector(direction),
        }
    )


def _negative_direction(
    remaining: list[list[Fraction]],
    pivot: int,
    coupled: int | None,
    pivots: list[int],
    factor_rows: list[_Vector],
    resources: ExactProofResources,
    /,
) -> _Vector:
    dimension = len(remaining)
    direction = [_ZERO] * dimension
    if coupled is None:
        direction[pivot] = _ONE
    else:
        # Set the reduced quadratic form to -1 on the coupled two coordinates.
        diagonal = resources.add(remaining[coupled][coupled], _ONE)
        coupling = resources.multiply(_TWO, remaining[pivot][coupled])
        direction[pivot] = -resources.divide(diagonal, coupling)
        direction[coupled] = _ONE
    # Lift by annihilating the already-eliminated rows. Each pivot entry is one
    # and each row is zero before its pivot, so back substitution needs no division.
    for index, row in zip(reversed(pivots), reversed(factor_rows), strict=True):
        total = _ZERO
        for j in range(index + 1, dimension):
            if row[j] and direction[j]:
                total = resources.add(total, resources.multiply(row[j], direction[j]))
        direction[index] = -total
    return tuple(direction)


def _eliminate(
    matrix: _Matrix, resources: ExactProofResources, /
) -> tuple[_Matrix, _Vector, _Vector | None]:
    dimension = len(matrix)
    resources.require_workspace(3 * dimension * dimension + 4 * dimension)
    remaining = [list(row) for row in matrix]
    pivots: list[int] = []
    factor_rows: list[_Vector] = []
    weights: list[Fraction] = []
    for pivot in range(dimension):
        diagonal = remaining[pivot][pivot]
        tail = range(pivot + 1, dimension)
        if diagonal < 0:
            return (
                (),
                (),
                _negative_direction(
                    remaining, pivot, None, pivots, factor_rows, resources
                ),
            )
        if not diagonal:
            coupled = next((j for j in tail if remaining[pivot][j]), None)
            if coupled is not None:
                return (
                    (),
                    (),
                    _negative_direction(
                        remaining, pivot, coupled, pivots, factor_rows, resources
                    ),
                )
            continue
        # Subtract the positive outer product d * row.T @ row; only its
        # trailing principal block participates in later pivots.
        row = (
            (_ZERO,) * pivot
            + (_ONE,)
            + tuple(resources.divide(remaining[pivot][j], diagonal) for j in tail)
        )
        for i in tail:
            if not remaining[pivot][i]:
                continue
            for j in range(i, dimension):
                if row[j]:
                    product = resources.multiply(remaining[pivot][i], row[j])
                    entry = resources.subtract(remaining[i][j], product)
                    remaining[i][j] = remaining[j][i] = entry
        pivots.append(pivot)
        factor_rows.append(row)
        weights.append(diagonal)
    return tuple(factor_rows), tuple(weights), None


def certify_exact_psd(
    matrix: Sequence[Sequence[_ExactScalar]],
    /,
    *,
    resources: ExactProofResources = ExactProofResources(),
) -> ExactPSDCertificate:
    """Construct a Gram witness or a negative direction for a nonempty square matrix.

    Entries must describe exact real rationals, not binary floats. A malformed
    matrix is invalid input; exceeding ``resources`` raises
    ``ExactProofResourceError`` rather than refuting PSD.
    """
    exact = _admit_matrix(matrix, resources)
    factor_rows, weights, direction = _eliminate(exact, resources)
    matrix_id = _matrix_id(exact)
    return ExactPSDCertificate(
        dimension=len(exact),
        matrix_id=matrix_id,
        factor_rows=factor_rows,
        weights=weights,
        negative_direction=direction,
        certificate_id=_certificate_id(matrix_id, factor_rows, weights, direction),
    )


def _admit_vector(vector: _Vector, width: int, resources: ExactProofResources, /) -> bool:
    if type(vector) is not tuple or len(vector) != width:
        return False
    for value in vector:
        if type(value) is not Fraction:
            return False
        try:
            resources.fraction(value)
        except ExactProofResourceError:
            raise
        except ValueError:
            return False
    return True


def _verify_gram(
    matrix: _Matrix,
    factor_rows: _Matrix,
    weights: _Vector,
    resources: ExactProofResources,
    /,
) -> bool:
    dimension = len(matrix)
    rank = len(factor_rows)
    if rank > dimension or not _admit_vector(weights, rank, resources):
        return False
    if rank == 0:
        return not any(map(any, matrix))
    if not all(weight > 0 for weight in weights) or not all(
        _admit_vector(row, dimension, resources) for row in factor_rows
    ):
        return False
    # Retain the source, witness, and both operands during product replay.
    retained = dimension * dimension + 3 * rank * dimension + rank
    resources.require_workspace(retained)
    weighted = tuple(
        tuple(resources.multiply(weight, entry) for entry in row)
        for row, weight in zip(factor_rows, weights, strict=True)
    )
    return (
        resources.matmul(
            tuple(zip(*factor_rows, strict=True)), weighted, reserved_entries=retained
        )
        == matrix
    )


def _verify_direction(
    matrix: _Matrix, direction: _Vector, resources: ExactProofResources, /
) -> bool:
    dimension = len(matrix)
    if not _admit_vector(direction, dimension, resources):
        return False
    retained = dimension * dimension + dimension
    left = resources.matmul((direction,), matrix, reserved_entries=retained)
    retained += 2 * dimension  # left product and direction column
    resources.require_workspace(retained)
    column = tuple((entry,) for entry in direction)
    return resources.matmul(left, column, reserved_entries=retained)[0][0] < 0


def verify_exact_psd(
    matrix: Sequence[Sequence[_ExactScalar]],
    certificate: ExactPSDCertificate,
    /,
    *,
    resources: ExactProofResources = ExactProofResources(),
) -> bool:
    """Replay a source-bound claim without elimination.

    ``True`` means the claimed Gram identity or strict negative quadratic form
    has been checked. Only a replayed certificate with ``positive_semidefinite``
    true proves PSD. Malformed input matrices and resource refusals raise rather
    than returning a mathematical verdict.
    """
    exact = _admit_matrix(matrix, resources)
    if (
        type(certificate) is not ExactPSDCertificate
        or type(certificate.dimension) is not int
        or certificate.dimension != len(exact)
        or type(certificate.matrix_id) is not str
        or type(certificate.certificate_id) is not str
        or type(certificate.factor_rows) is not tuple
        or type(certificate.weights) is not tuple
    ):
        return False
    matrix_id = _matrix_id(exact)
    if matrix_id != certificate.matrix_id:
        return False
    direction = certificate.negative_direction
    rows = certificate.factor_rows
    weights = certificate.weights
    if direction is None:
        valid = _verify_gram(exact, rows, weights, resources)
    else:
        valid = (
            not rows and not weights and _verify_direction(exact, direction, resources)
        )
    return valid and certificate.certificate_id == _certificate_id(
        matrix_id, rows, weights, direction
    )


__all__ = ["ExactPSDCertificate", "certify_exact_psd", "verify_exact_psd"]
