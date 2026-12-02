from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from math import gcd

from ._exact import matmul_exact, solve_exact


class ExactProofResourceError(ValueError):
    """An exact witness cannot be constructed or checked within its policy."""


def _product_bits(left: int, right: int) -> int:
    if not left or not right:
        return 0
    if abs(left) == 1:
        return right.bit_length()
    if abs(right) == 1:
        return left.bit_length()
    return left.bit_length() + right.bit_length()


@dataclass(frozen=True, slots=True)
class ExactProofResources:
    """Host proof limits, including transient integer products and accumulators.

    Bounds are sufficient, not necessary: a product later canceled by a GCD
    can be refused. Entries bound logical slots, not interpreter-private bytes.
    """

    max_dimension: int = 64
    max_workspace_entries: int = 131072
    max_bits: int = 16384

    def __post_init__(self) -> None:
        for value in (self.max_dimension, self.max_workspace_entries, self.max_bits):
            if type(value) is not int:
                raise TypeError("Exact proof limits must be integers.")
            if value < 1:
                raise ValueError("Exact proof limits must be positive.")

    def require_dimension(self, size: int, /) -> None:
        if size < 0:
            raise ValueError("Exact proof dimensions must be nonnegative.")
        if size > self.max_dimension:
            raise ExactProofResourceError(
                f"Exact proof dimension {size} exceeds limit {self.max_dimension}."
            )

    def require_workspace(self, entries: int, /) -> None:
        if entries < 0:
            raise ValueError("Exact proof workspace must be nonnegative.")
        if entries > self.max_workspace_entries:
            raise ExactProofResourceError(
                f"Exact proof needs {entries} entries; limit is {self.max_workspace_entries}."
            )

    def require_bits(self, bits: int, /) -> None:
        if bits > self.max_bits:
            raise ExactProofResourceError(
                f"Exact proof needs up to {bits} integer bits; limit is {self.max_bits}."
            )

    def fraction(self, value: int | Fraction | str | Decimal, /) -> Fraction:
        """Decode exact input without expanding an unadmitted decimal exponent."""
        if isinstance(value, Fraction):
            if type(value) is not Fraction:
                raise TypeError("Proof arithmetic requires a canonical Fraction.")
            n, d = value.numerator, value.denominator
            if type(n) is not int or type(d) is not int or d <= 0:
                raise ValueError("Invalid exact rational numerator or denominator.")
            self.require_bits(max(n.bit_length(), d.bit_length()))
            if gcd(n, d) != 1:
                raise ValueError("Exact proof rational is not reduced.")
            return value
        if isinstance(value, bool):
            raise TypeError("Boolean values are not exact proof scalars.")
        if isinstance(value, int):
            self.require_bits(value.bit_length())
            return Fraction(value)
        if isinstance(value, str):
            if len(value) > self.max_bits + 32:
                raise ExactProofResourceError(
                    "Exact input text exceeds integer decoding budget."
                )
            if "/" in value:
                numerator, _, denominator = value.partition("/")
                if not all(
                    s.lstrip("+-").isascii() and s.lstrip("+-").isdigit()
                    for s in (numerator, denominator)
                ):
                    raise ValueError("Expected an integer numerator and denominator.")
                return self.divide(self.fraction(numerator), self.fraction(denominator))
            try:
                decimal = Decimal(value)
            except InvalidOperation as exc:
                raise ValueError("Invalid decimal proof input.") from exc
        elif isinstance(value, Decimal):
            decimal = value
        else:
            raise TypeError(
                "Exact proof inputs must be integers, rationals, or decimals."
            )
        if not decimal.is_finite():
            raise ValueError("Exact proof inputs must be finite.")
        if decimal.is_zero():
            return Fraction(0)
        representation = decimal.as_tuple()
        exponent = representation.exponent
        if not isinstance(exponent, int):
            raise ValueError("A finite decimal must have an integer exponent.")
        # 3322/1000 exceeds log2(10). Bound both raw integers before reduction.
        digits = max(len(representation.digits) + max(exponent, 0), -exponent)
        self.require_bits((3322 * digits + 999) // 1000)
        return Fraction(decimal)

    def _admit_sum(self, a: Fraction, b: Fraction, /) -> None:
        common = gcd(a.denominator, b.denominator)
        left_scale, right_scale = b.denominator // common, a.denominator // common
        self.require_bits(
            max(
                max(
                    _product_bits(a.numerator, left_scale),
                    _product_bits(b.numerator, right_scale),
                )
                + 1,
                _product_bits(a.denominator, left_scale),
            )
        )

    def add(self, a: Fraction, b: Fraction, /) -> Fraction:
        self._admit_sum(a, b)
        return a + b

    def subtract(self, a: Fraction, b: Fraction, /) -> Fraction:
        self._admit_sum(a, b)
        return a - b

    def multiply(self, a: Fraction, b: Fraction, /) -> Fraction:
        self.require_bits(
            max(
                _product_bits(a.numerator, b.numerator),
                _product_bits(a.denominator, b.denominator),
            )
        )
        return a * b

    def divide(self, a: Fraction, b: Fraction, /) -> Fraction:
        if not b:
            raise ZeroDivisionError("Cannot divide by a zero exact proof scalar.")
        self.require_bits(
            max(
                _product_bits(a.numerator, b.denominator),
                _product_bits(a.denominator, b.numerator),
            )
        )
        return a / b

    def solve(
        self,
        matrix: Sequence[Sequence[Fraction]],
        right: Sequence[Sequence[Fraction]],
        /,
        *,
        singular_error: type[ValueError] = ValueError,
    ) -> list[list[Fraction]]:
        """Reuse pivoted exact LU, guarding every elimination and substitution operation."""
        n = len(matrix)
        width = len(right[0]) if right else 0
        self.require_dimension(n)
        self.require_workspace(4 * n * (n + width) + 6 * n)
        operands = [
            [_ProofRational(self.fraction(x), self) for x in row] for row in matrix
        ]
        rhs = [[_ProofRational(self.fraction(x), self) for x in row] for row in right]
        solution = solve_exact(operands, rhs, singular_error=singular_error)
        return [[x.value for x in row] for row in solution]

    def _scaled_extent(self, values: Sequence[Fraction], /) -> tuple[int, int]:
        scale = 1
        for value in values:
            self.fraction(value)
            factor = value.denominator // gcd(scale, value.denominator)
            self.require_bits(_product_bits(scale, factor))
            scale *= factor
        bits = max(
            (
                _product_bits(value.numerator, scale // value.denominator)
                for value in values
            ),
            default=0,
        )
        self.require_bits(bits)
        return scale, bits

    def matmul(
        self,
        left: Sequence[Sequence[Fraction]],
        right: Sequence[Sequence[Fraction]],
        /,
        *,
        reserved_entries: int = 0,
    ) -> tuple[tuple[Fraction, ...], ...]:
        """Admit the actual row/column denominator lifting used by matmul_exact."""
        rows, inner, cols = len(left), len(right), len(right[0]) if right else 0
        self.require_dimension(max(rows, inner, cols))
        if any(len(row) != inner for row in left) or any(
            len(row) != cols for row in right
        ):
            raise ValueError("Exact proof matrix product extents disagree.")
        if reserved_entries < 0:
            raise ValueError("Reserved exact workspace must be nonnegative.")
        self.require_workspace(
            reserved_entries + rows * cols + 3 * inner * cols + rows + 2 * cols + inner
        )
        right_scales = tuple(self._scaled_extent(col) for col in zip(*right, strict=True))
        for row in left:
            left_scale, left_bits = self._scaled_extent(row)
            for right_scale, right_bits in right_scales:
                self.require_bits(_product_bits(left_scale, right_scale))
                if left_bits and right_bits:
                    self.require_bits(left_bits + right_bits + (inner - 1).bit_length())
        return matmul_exact(left, right)


@dataclass(frozen=True, slots=True)
class _ProofRational:
    value: Fraction
    policy: ExactProofResources

    def __bool__(self) -> bool:
        return bool(self.value)

    def __neg__(self) -> _ProofRational:
        return _ProofRational(-self.value, self.policy)

    def __sub__(self, other: _ProofRational, /) -> _ProofRational:
        return _ProofRational(self.policy.subtract(self.value, other.value), self.policy)

    def __mul__(self, other: _ProofRational | Fraction | int, /) -> _ProofRational:
        value = other.value if isinstance(other, _ProofRational) else Fraction(other)
        return _ProofRational(self.policy.multiply(self.value, value), self.policy)

    def __rmul__(self, other: Fraction | int, /) -> _ProofRational:
        return self * other

    def __truediv__(self, other: _ProofRational, /) -> _ProofRational:
        return _ProofRational(self.policy.divide(self.value, other.value), self.policy)


__all__ = ["ExactProofResourceError", "ExactProofResources"]
