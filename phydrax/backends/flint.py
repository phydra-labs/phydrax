#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Optional runtime-loaded FLINT (``python-flint``) exact algebra provider."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import threading
from collections.abc import Sequence
from fractions import Fraction
from math import gcd, isqrt, lcm
from numbers import Integral
from pathlib import Path
from types import ModuleType
from typing import Any, TYPE_CHECKING

import numpy as np

from .._fingerprint import canonical_fingerprint
from ._availability import import_backend_module, probe_backend
from ._types import (
    AbstractExternalBackend,
    BackendAvailability,
    BackendCapabilities,
)


if TYPE_CHECKING:
    from ..algebraic._exact import (
        ExactSparsePolynomialSystem,
        ExactSymbolicPlan,
        ExactSymbolicResult,
        PreparedExactSymbolic,
    )


FLINT_CAPABILITIES = BackendCapabilities(
    backend="flint",
    problem_kinds=(
        "algebraic.exact.integer_matrix",
        "algebraic.exact.rational_linear_solve",
        "algebraic.exact.univariate_polynomial",
        "algebraic.exact.resultant_univariate",
        "algebraic.exact.discriminant_univariate",
        "algebraic.exact.real_root_isolation",
    ),
    execution="host",
    host_only=True,
    supports_matrix_free=False,
    supports_assembled=True,
    coordinate_dtypes=("exact-integer", "exact-rational", "prime-field"),
    supports_plan_prepare_solve_refresh=False,
    requires_explicit_release=False,
)

_FLINT_REQUIREMENT = "install phydrax[flint]"
_FLINT_ABSENT_SYS_PATH: tuple[str, ...] | None = None
_FLINT_CTX_LOCK = threading.Lock()
_MAX_PRIME = 2_147_483_647
_MAX_ISOLATION_PRECISION_DOUBLINGS = 12


def flint_availability() -> BackendAvailability:
    """Probe ``python-flint`` lazily without importing it at package import."""
    return probe_backend(
        FLINT_CAPABILITIES,
        module="flint",
        requirement=_FLINT_REQUIREMENT,
        distributions=("python-flint",),
    )


_DEFAULT_FLINT_AVAILABILITY = flint_availability


class FLINTBackend(AbstractExternalBackend):
    """Lazy host exact-algebra backend boundary for ``python-flint``."""

    @property
    def name(self) -> str:
        return "flint"

    @property
    def capabilities(self) -> BackendCapabilities:
        return FLINT_CAPABILITIES

    def availability(self, /) -> BackendAvailability:
        return flint_availability()


def require_flint(
    capability: str = "algebraic.exact.univariate_polynomial", /
) -> ModuleType:
    """Import ``flint`` or raise ``BackendUnavailableError`` for ``capability``."""
    return import_backend_module(flint_availability(), capability, "flint")


def optional_flint_module() -> ModuleType | None:
    """Return the loaded ``flint`` module when installed, else ``None``.

    Avoids repeated metadata probes on hot pure-Python fallback paths while
    honoring test overrides on ``sys.modules['flint']`` or
    :func:`flint_availability`.
    """
    global _FLINT_ABSENT_SYS_PATH
    if flint_availability is not _DEFAULT_FLINT_AVAILABILITY:
        availability = flint_availability()
        if not availability.available:
            return None
        return import_backend_module(
            availability, "algebraic.exact.univariate_polynomial", "flint"
        )
    if "flint" in sys.modules:
        loaded = sys.modules["flint"]
        return loaded if isinstance(loaded, ModuleType) else None
    path_snapshot = tuple(sys.path)
    if _FLINT_ABSENT_SYS_PATH == path_snapshot:
        return None
    if importlib.util.find_spec("flint") is None:
        _FLINT_ABSENT_SYS_PATH = path_snapshot
        return None
    availability = flint_availability()
    if not availability.available:
        return None
    return import_backend_module(
        availability, "algebraic.exact.univariate_polynomial", "flint"
    )


def _validate_integer_matrix(
    values: Sequence[Sequence[int]] | np.ndarray, /, *, square: bool = False
) -> tuple[int, int, list[int]]:
    array = np.asarray(values, dtype=object)
    if array.ndim != 2:
        raise ValueError("Exact integer matrices must be rank two.")
    rows, columns = array.shape
    if square and rows != columns:
        raise ValueError("Exact integer operation requires a square rank-two matrix.")
    entries: list[int] = []
    for row in range(rows):
        for column in range(columns):
            value = array[row, column]
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError("Exact integer matrices require integer entries.")
            entries.append(int(value))
    return rows, columns, entries


def _is_prime(value: int, /) -> bool:
    if value < 2:
        return False
    if value in (2, 3):
        return True
    if value % 2 == 0 or value % 3 == 0:
        return False
    candidate = 5
    step = 2
    limit = isqrt(value)
    while candidate <= limit:
        if value % candidate == 0:
            return False
        candidate += step
        step = 6 - step
    return True


def _validate_modulus(modulus: int, /) -> int:
    if isinstance(modulus, bool) or not isinstance(modulus, Integral):
        raise TypeError("Finite-field modulus must be an integer.")
    prime = int(modulus)
    if prime > _MAX_PRIME:
        raise ValueError(f"Finite-field modulus must not exceed {_MAX_PRIME}.")
    if not _is_prime(prime):
        raise ValueError("Finite-field modulus must be prime.")
    return prime


def _to_fraction(value: int | Fraction, /) -> Fraction:
    if isinstance(value, bool):
        raise TypeError("Exact polynomial coefficients cannot be boolean.")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, Integral):
        return Fraction(int(value))
    raise TypeError("Exact polynomial coefficients must be integers or Fractions.")


def _trim_fractions(values: Sequence[int | Fraction], /) -> tuple[Fraction, ...]:
    trimmed = [_to_fraction(value) for value in values]
    if not trimmed:
        return (Fraction(0),)
    while len(trimmed) > 1 and trimmed[-1] == 0:
        trimmed.pop()
    return tuple(trimmed)


def _monic_fractions(values: tuple[Fraction, ...], /) -> tuple[Fraction, ...]:
    trimmed = _trim_fractions(values)
    if trimmed == (Fraction(0),):
        return trimmed
    leading = trimmed[-1]
    return tuple(value / leading for value in trimmed)


def _cleared_integer_polynomial(
    values: tuple[Fraction, ...], /
) -> tuple[tuple[int, ...], int]:
    """Return ``(integer_coeffs, scale)`` with ``values == integer_coeffs / scale``."""
    scale = 1
    for value in values:
        scale = lcm(scale, value.denominator)
    integers = tuple(value.numerator * (scale // value.denominator) for value in values)
    return integers, scale


def _primitive_integer_polynomial(values: tuple[Fraction, ...], /) -> tuple[int, ...]:
    integers, _ = _cleared_integer_polynomial(values)
    common = 0
    for value in integers:
        common = gcd(common, abs(value))
    common = max(common, 1)
    result = tuple(value // common for value in integers)
    if result[-1] < 0:
        return tuple(-value for value in result)
    return result


def _mod_coefficients(values: tuple[Fraction, ...], prime: int, /) -> tuple[int, ...]:
    residues: list[int] = []
    for value in values:
        denominator = value.denominator % prime
        if denominator == 0:
            raise ValueError("Coefficient denominator is zero modulo the prime.")
        residue = ((value.numerator % prime) * pow(denominator, prime - 2, prime)) % prime
        residues.append(residue)
    while len(residues) > 1 and residues[-1] == 0:
        residues.pop()
    return tuple(residues)


def _poly_integer_coeffs(poly: Any, /) -> tuple[int, ...]:
    raw = poly.coeffs()
    if not raw:
        return (0,)
    result = [int(value) for value in raw]
    while len(result) > 1 and result[-1] == 0:
        result.pop()
    return tuple(result)


def _evaluate_integer_poly(coefficients: tuple[int, ...], point: Fraction, /) -> int:
    """Return the exact integer numerator of ``q^deg * p(a / q)`` for ``point = a / q``."""
    numerator, denominator = point.numerator, point.denominator
    shift = denominator.bit_length() - 1
    if denominator == 1 << shift:
        value = coefficients[-1]
        offset = shift
        for coefficient in reversed(coefficients[:-1]):
            value = value * numerator + (coefficient << offset)
            offset += shift
        return value
    powers = [1]
    for _ in range(len(coefficients) - 1):
        powers.append(powers[-1] * denominator)
    value = coefficients[-1]
    for power, coefficient in enumerate(reversed(coefficients[:-1]), 1):
        value = value * numerator + coefficient * powers[power]
    return value


def _dyadic_fraction(mantissa: int, exponent: int, /) -> Fraction:
    if mantissa == 0:
        return Fraction(0)
    if exponent >= 0:
        return Fraction(mantissa << exponent, 1)
    return Fraction(mantissa, 1 << (-exponent))


def _arb_real_interval(real_ball: Any, /) -> tuple[Fraction, Fraction] | None:
    try:
        lower_m, lower_e = real_ball.lower().man_exp()
        upper_m, upper_e = real_ball.upper().man_exp()
    except ValueError:
        return None
    return (
        _dyadic_fraction(int(lower_m), int(lower_e)),
        _dyadic_fraction(int(upper_m), int(upper_e)),
    )


def _integer_rank_with_module(
    module: ModuleType, values: Sequence[Sequence[int]] | np.ndarray, /
) -> int:
    rows, columns, entries = _validate_integer_matrix(values)
    if rows == 0 or columns == 0:
        return 0
    return int(module.fmpz_mat(rows, columns, entries).rank())


def flint_integer_rank(values: Sequence[Sequence[int]] | np.ndarray, /) -> int:
    """Return exact rank of an integer matrix via ``flint.fmpz_mat``."""
    _validate_integer_matrix(values)
    module = require_flint("algebraic.exact.integer_matrix")
    return _integer_rank_with_module(module, values)


def _integer_determinant_with_module(
    module: ModuleType, values: Sequence[Sequence[int]] | np.ndarray, /
) -> int:
    size, _, entries = _validate_integer_matrix(values, square=True)
    if size == 0:
        return 1
    return int(module.fmpz_mat(size, size, entries).det())


def flint_integer_determinant(values: Sequence[Sequence[int]] | np.ndarray, /) -> int:
    """Return exact determinant of a square integer matrix via ``flint.fmpz_mat``."""
    _validate_integer_matrix(values, square=True)
    module = require_flint("algebraic.exact.integer_matrix")
    return _integer_determinant_with_module(module, values)


def flint_smith_invariant_factors(
    values: Sequence[Sequence[int]] | np.ndarray, /
) -> tuple[int, ...]:
    """Return positive Smith normal form invariant factors (no unimodular trace)."""
    rows, columns, entries = _validate_integer_matrix(values)
    module = require_flint("algebraic.exact.integer_matrix")
    if rows == 0 or columns == 0:
        return ()
    snf = module.fmpz_mat(rows, columns, entries).snf()
    factors: list[int] = []
    for index in range(min(rows, columns)):
        diagonal = int(snf[index, index])
        if diagonal != 0:
            factors.append(abs(diagonal))
    return tuple(factors)


def _rational_solve_with_module(
    module: ModuleType,
    matrix: Sequence[Sequence[Fraction]],
    right: Sequence[Sequence[Fraction]],
    /,
) -> list[list[Fraction]] | None:
    size = len(matrix)
    rhs_width = len(right[0]) if size > 0 else 0
    if size == 0:
        return []
    if rhs_width == 0:
        return [[] for _ in range(size)]
    fmpq = module.fmpq
    left_mat = module.fmpq_mat(
        size,
        size,
        [fmpq(value.numerator, value.denominator) for row in matrix for value in row],
    )
    right_mat = module.fmpq_mat(
        size,
        rhs_width,
        [fmpq(value.numerator, value.denominator) for row in right for value in row],
    )
    try:
        solution = left_mat.solve(right_mat)
    except ZeroDivisionError:
        return None
    return [
        [
            Fraction(int(solution[row, column].p), int(solution[row, column].q))
            for column in range(rhs_width)
        ]
        for row in range(size)
    ]


def flint_rational_solve(
    matrix: Sequence[Sequence[Fraction]],
    right: Sequence[Sequence[Fraction]],
    /,
) -> list[list[Fraction]] | None:
    """Solve ``matrix @ X = right`` exactly over ``QQ`` via ``flint.fmpq_mat``.

    Returns ``None`` when ``matrix`` is singular.
    """
    size = len(matrix)
    if size > 0:
        width = len(matrix[0])
        if any(len(row) != width for row in matrix):
            raise ValueError("matrix must be rectangular.")
        if width != size:
            raise ValueError(f"matrix must be square; got shape ({size}, {width}).")
    if len(right) != size:
        raise ValueError(
            f"right must have {size} rows to match matrix; got {len(right)}."
        )
    rhs_width = len(right[0]) if size > 0 else 0
    if any(len(row) != rhs_width for row in right):
        raise ValueError("right must be rectangular.")
    if any(type(value) is not Fraction for row in matrix for value in row) or any(
        type(value) is not Fraction for row in right for value in row
    ):
        raise TypeError("flint_rational_solve requires Fraction entries.")
    module = require_flint("algebraic.exact.rational_linear_solve")
    return _rational_solve_with_module(module, matrix, right)


def _univariate_gcd_with_module(
    module: ModuleType,
    left: Sequence[int | Fraction],
    right: Sequence[int | Fraction],
    /,
) -> tuple[Fraction, ...]:
    left_ = _trim_fractions(left)
    right_ = _trim_fractions(right)
    if left_ == (Fraction(0),) and right_ == (Fraction(0),):
        return (Fraction(0),)
    if left_ == (Fraction(0),):
        return _monic_fractions(right_)
    if right_ == (Fraction(0),):
        return _monic_fractions(left_)
    f = module.fmpz_poly(list(_primitive_integer_polynomial(left_)))
    g = module.fmpz_poly(list(_primitive_integer_polynomial(right_)))
    coeffs = _poly_integer_coeffs(f.gcd(g))
    return _monic_fractions(tuple(Fraction(value) for value in coeffs))


def flint_univariate_gcd(
    left: Sequence[int | Fraction], right: Sequence[int | Fraction], /
) -> tuple[Fraction, ...]:
    """Return the monic GCD of two univariate rational polynomials via FLINT."""
    _trim_fractions(left)
    _trim_fractions(right)
    module = require_flint("algebraic.exact.univariate_polynomial")
    return _univariate_gcd_with_module(module, left, right)


def _multiply_integer_polys(
    left: tuple[int, ...], right: tuple[int, ...], /
) -> tuple[int, ...]:
    product = [0] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        if a:
            for j, b in enumerate(right):
                product[i + j] += a * b
    while len(product) > 1 and product[-1] == 0:
        product.pop()
    return tuple(product)


def _univariate_square_free_with_module(
    module: ModuleType, values: Sequence[int | Fraction], /
) -> tuple[tuple[tuple[Fraction, ...], int], ...]:
    polynomial = _trim_fractions(values)
    if len(polynomial) <= 1:
        return ()
    f = module.fmpz_poly(list(_primitive_integer_polynomial(polynomial)))
    _, raw_factors = f.factor_squarefree()
    grouped: dict[int, tuple[int, ...]] = {}
    for factor, multiplicity in raw_factors:
        mult = int(multiplicity)
        coeffs = _poly_integer_coeffs(factor)
        if len(coeffs) <= 1:
            continue
        grouped[mult] = (
            coeffs
            if mult not in grouped
            else _multiply_integer_polys(grouped[mult], coeffs)
        )
    return tuple(
        (_monic_fractions(tuple(Fraction(value) for value in grouped[mult])), mult)
        for mult in sorted(grouped)
    )


def flint_univariate_square_free(
    values: Sequence[int | Fraction], /
) -> tuple[tuple[tuple[Fraction, ...], int], ...]:
    """Return monic square-free factors ``((poly, multiplicity), ...)`` via FLINT."""
    _trim_fractions(values)
    module = require_flint("algebraic.exact.univariate_polynomial")
    return _univariate_square_free_with_module(module, values)


def flint_univariate_resultant(
    left: Sequence[int | Fraction],
    right: Sequence[int | Fraction],
    /,
    *,
    modulus: int | None = None,
) -> int | Fraction:
    """Return exact univariate resultant over ``ZZ``, ``QQ``, or ``GF(modulus)``."""
    left_ = _trim_fractions(left)
    right_ = _trim_fractions(right)
    module = require_flint("algebraic.exact.resultant_univariate")
    if modulus is not None:
        prime = _validate_modulus(modulus)
        left_mod = _mod_coefficients(left_, prime)
        right_mod = _mod_coefficients(right_, prime)
        if left_mod == (0,) or right_mod == (0,):
            raise ValueError("Resultant inputs must be nonzero.")
        deg_f = len(left_mod) - 1
        deg_g = len(right_mod) - 1
        if deg_f == 0 and deg_g == 0:
            return 1 % prime
        if deg_f == 0:
            return pow(left_mod[0], deg_g, prime)
        if deg_g == 0:
            return pow(right_mod[0], deg_f, prime)
        f = module.nmod_poly(list(left_mod), prime)
        g = module.nmod_poly(list(right_mod), prime)
        return int(f.resultant(g)) % prime
    if left_ == (Fraction(0),) or right_ == (Fraction(0),):
        raise ValueError("Resultant inputs must be nonzero.")
    is_rational = any(isinstance(value, Fraction) for value in (*left, *right))
    deg_f = len(left_) - 1
    deg_g = len(right_) - 1
    if deg_f == 0 and deg_g == 0:
        return Fraction(1) if is_rational else 1
    if deg_f == 0:
        power = left_[0] ** deg_g
        return power if is_rational else power.numerator
    if deg_g == 0:
        power = right_[0] ** deg_f
        return power if is_rational else power.numerator
    left_int, left_scale = _cleared_integer_polynomial(left_)
    right_int, right_scale = _cleared_integer_polynomial(right_)
    f = module.fmpz_poly(list(left_int))
    g = module.fmpz_poly(list(right_int))
    resultant_int = int(f.resultant(g))
    if not is_rational and left_scale == 1 and right_scale == 1:
        return resultant_int
    return Fraction(resultant_int, (left_scale**deg_g) * (right_scale**deg_f))


def flint_univariate_discriminant(
    values: Sequence[int | Fraction],
    /,
    *,
    modulus: int | None = None,
) -> int | Fraction:
    """Return exact univariate discriminant over ``ZZ``, ``QQ``, or ``GF(modulus)``."""
    poly = _trim_fractions(values)
    module = require_flint("algebraic.exact.discriminant_univariate")
    if modulus is not None:
        prime = _validate_modulus(modulus)
        poly_mod = _mod_coefficients(poly, prime)
        if poly_mod == (0,):
            raise ValueError("Discriminant input must be nonzero.")
        degree = len(poly_mod) - 1
        if degree == 0:
            raise ValueError("Discriminant requires a polynomial of degree at least one.")
        derivative_mod = [
            (index * poly_mod[index]) % prime for index in range(1, degree + 1)
        ]
        while len(derivative_mod) > 1 and derivative_mod[-1] == 0:
            derivative_mod.pop()
        if derivative_mod == [0]:
            return 0
        deg_deriv = len(derivative_mod) - 1
        lead = poly_mod[-1]
        sign = -1 if ((degree * (degree - 1)) // 2) % 2 else 1
        if deg_deriv == 0:
            resultant = pow(derivative_mod[0], degree, prime)
        else:
            f = module.nmod_poly(list(poly_mod), prime)
            df = module.nmod_poly(derivative_mod, prime)
            resultant = int(f.resultant(df)) % prime
        exponent = degree - 2 - deg_deriv
        if exponent >= 0:
            lead_factor = pow(lead, exponent, prime)
        else:
            lead_factor = pow(lead, -exponent * (prime - 2), prime)
        return (sign * resultant * lead_factor) % prime
    if poly == (Fraction(0),):
        raise ValueError("Discriminant input must be nonzero.")
    degree = len(poly) - 1
    if degree == 0:
        raise ValueError("Discriminant requires a polynomial of degree at least one.")
    is_rational = any(isinstance(value, Fraction) for value in values)
    if degree == 1:
        return Fraction(1) if is_rational else 1
    poly_int, scale = _cleared_integer_polynomial(poly)
    f = module.fmpz_poly(list(poly_int))
    disc_int = int(f.discriminant())
    if not is_rational and scale == 1:
        return disc_int
    return Fraction(disc_int, scale ** (2 * degree - 2))


def _isolate_squarefree_factor_flint(
    module: ModuleType,
    factor_coeffs: tuple[int, ...],
    tolerance: Fraction,
    *,
    recognize_rational_roots: bool,
) -> tuple[tuple[Fraction, Fraction], ...] | None:
    """Certify all real roots of one primitive square-free integer polynomial."""
    degree = len(factor_coeffs) - 1
    if degree <= 0:
        return ()
    if degree == 1:
        root = Fraction(-factor_coeffs[0], factor_coeffs[1])
        return ((root, root),)
    exact_roots: list[tuple[Fraction, Fraction]] = []
    nonlinear_factors: list[tuple[int, ...]] = []
    if recognize_rational_roots:
        _, irreducibles = module.fmpz_poly(list(factor_coeffs)).factor()
        for irred, _ in irreducibles:
            coeffs = _poly_integer_coeffs(irred)
            if len(coeffs) == 2:
                root = Fraction(-coeffs[0], coeffs[1])
                if _evaluate_integer_poly(factor_coeffs, root) != 0:
                    return None
                exact_roots.append((root, root))
            elif len(coeffs) > 2:
                nonlinear_factors.append(coeffs)
    else:
        nonlinear_factors.append(factor_coeffs)

    intervals: list[tuple[Fraction, Fraction]] = list(exact_roots)
    for poly_coeffs in nonlinear_factors:
        isolated = _isolate_nonlinear_with_arb(module, poly_coeffs, tolerance)
        if isolated is None:
            return None
        intervals.extend(isolated)
    intervals.sort()
    if all(left[1] < right[0] for left, right in zip(intervals, intervals[1:])):
        return tuple(intervals)
    return None


def _isolate_nonlinear_with_arb(
    module: ModuleType,
    poly_coeffs: tuple[int, ...],
    tolerance: Fraction,
) -> list[tuple[Fraction, Fraction]] | None:
    """Isolate real roots of a square-free polynomial via Arb + exact sign check."""
    degree = len(poly_coeffs) - 1
    tol_bits = max(
        1, tolerance.denominator.bit_length() - tolerance.numerator.bit_length() + 1
    )
    precision = max(64, tol_bits + 64)
    poly = module.fmpz_poly(list(poly_coeffs))
    for _ in range(_MAX_ISOLATION_PRECISION_DOUBLINGS):
        # Serialize global flint.ctx.prec mutation and Arb endpoint extraction
        # so concurrent callers cannot clobber each other's working precision.
        with _FLINT_CTX_LOCK:
            previous_prec = int(module.ctx.prec)
            try:
                module.ctx.prec = precision
                roots = poly.complex_roots()
                ball_bounds: (
                    list[tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]]
                    | None
                ) = None
                if len(roots) == degree:
                    extracted: list[
                        tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]
                    ] = []
                    for root_ball, multiplicity in roots:
                        if multiplicity != 1:  # This factor is square-free.
                            break
                        imag_bounds = _arb_real_interval(root_ball.imag)
                        real_bounds = _arb_real_interval(root_ball.real)
                        if imag_bounds is None or real_bounds is None:
                            break
                        extracted.append((real_bounds, imag_bounds))
                    else:
                        ball_bounds = extracted
            finally:
                module.ctx.prec = previous_prec
        if ball_bounds is None:
            precision *= 2
            continue
        real_intervals: list[tuple[Fraction, Fraction]] = []
        nonreal_count = 0
        certified = True
        for (lo, hi), (imag_lo, imag_hi) in ball_bounds:
            if imag_hi < 0 or imag_lo > 0:
                nonreal_count += 1
                continue
            if hi - lo > tolerance:
                certified = False
                break
            val_lo = _evaluate_integer_poly(poly_coeffs, lo)
            val_hi = _evaluate_integer_poly(poly_coeffs, hi)
            if val_lo == 0:
                real_intervals.append((lo, lo))
            elif val_hi == 0:
                real_intervals.append((hi, hi))
            elif (val_lo > 0) != (val_hi > 0):
                real_intervals.append((lo, hi))
            else:
                certified = False
                break
        real_intervals.sort()
        if (
            certified
            and len(real_intervals) + nonreal_count == degree
            and all(
                left[1] < right[0]
                for left, right in zip(real_intervals, real_intervals[1:])
            )
        ):
            return real_intervals
        precision *= 2
    return None


def _isolate_real_roots_with_module(
    module: ModuleType,
    coefficients: Sequence[int | Fraction],
    /,
    *,
    tolerance: Fraction,
    recognize_rational_roots: bool = True,
) -> tuple[tuple[Fraction, Fraction, int], ...]:
    polynomial = _trim_fractions(coefficients)
    if polynomial == (Fraction(0),):
        raise ValueError("A nonzero coefficient sequence is required.")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive.")
    square_free = _univariate_square_free_with_module(module, polynomial)
    integer_factors = tuple(
        (_primitive_integer_polynomial(factor), multiplicity)
        for factor, multiplicity in square_free
    )
    width = tolerance
    for _ in range(_MAX_ISOLATION_PRECISION_DOUBLINGS):
        result: list[tuple[Fraction, Fraction, int]] = []
        certified = True
        for factor_coeffs, multiplicity in integer_factors:
            intervals = _isolate_squarefree_factor_flint(
                module,
                factor_coeffs,
                width,
                recognize_rational_roots=recognize_rational_roots,
            )
            if intervals is None:
                certified = False
                break
            for lower, upper in intervals:
                result.append((lower, upper, multiplicity))
        if certified:
            result.sort()
            if all(left[1] < right[0] for left, right in zip(result, result[1:])):
                return tuple(result)
        width /= 2
    from ..algebraic._exact_univariate import _sturm_isolate_real_roots

    return _sturm_isolate_real_roots(
        polynomial,
        tolerance=tolerance,
        recognize_rational_roots=recognize_rational_roots,
    )


def flint_isolate_real_roots(
    coefficients: Sequence[int | Fraction],
    /,
    *,
    tolerance: Fraction,
    recognize_rational_roots: bool = True,
) -> tuple[tuple[Fraction, Fraction, int], ...]:
    """Isolate all real roots with multiplicity using FLINT + exact sign verification.

    Falls back to exact Sturm isolation only if the precision doubling budget
    cannot certify a factor's intervals.
    """
    polynomial = _trim_fractions(coefficients)
    if polynomial == (Fraction(0),):
        raise ValueError("A nonzero coefficient sequence is required.")
    if tolerance <= 0:
        raise ValueError("tolerance must be positive.")
    module = require_flint("algebraic.exact.real_root_isolation")
    return _isolate_real_roots_with_module(
        module,
        polynomial,
        tolerance=tolerance,
        recognize_rational_roots=recognize_rational_roots,
    )


def _extract_univariate_coefficients(
    system: ExactSparsePolynomialSystem, equation_index: int, /
) -> tuple[Fraction | int, ...]:
    eq_indices = np.asarray(system.support.equation_indices)
    exponents = np.asarray(system.support.exponents)
    parsed = system.coefficient_values()
    terms: dict[int, int | Fraction] = {}
    max_degree = 0
    for term_index in range(system.term_count):
        if int(eq_indices[term_index]) != equation_index:
            continue
        degree = int(exponents[term_index, 0])
        max_degree = max(max_degree, degree)
        value = parsed[term_index]
        terms[degree] = value if degree not in terms else terms[degree] + value
    zero: int | Fraction = Fraction(0) if system.domain.kind == "QQ" else 0
    return tuple(terms.get(degree, zero) for degree in range(max_degree + 1))


def prepare_flint_symbolic(
    plan: ExactSymbolicPlan, provider: FLINTBackend, /
) -> PreparedExactSymbolic:
    """Bind one univariate exact symbolic plan to the in-process FLINT backend."""
    from ..algebraic._exact import ExactSymbolicPlan, PreparedExactSymbolic

    if not isinstance(plan, ExactSymbolicPlan):
        raise TypeError("plan must be ExactSymbolicPlan.")
    if not isinstance(provider, FLINTBackend):
        raise TypeError("provider must be FLINTBackend.")
    provider.availability().require(f"algebraic.exact.{plan.operation.value}")
    request_id = canonical_fingerprint(
        {
            "kind": "flint-exact-request",
            "plan": plan.plan_id,
            "provider": provider.name,
        }
    )
    return PreparedExactSymbolic(plan, provider, request_id)


def execute_flint_symbolic(prepared: PreparedExactSymbolic, /) -> ExactSymbolicResult:
    """Execute univariate resultant/discriminant via in-process FLINT."""
    from ..algebraic._exact import (
        ExactSparsePolynomialSystem,
        ExactSymbolicEvidence,
        ExactSymbolicOperation,
        ExactSymbolicResult,
        ExactSymbolicStatus,
        PreparedExactSymbolic,
        UnivariateDiscriminantArguments,
        UnivariateResultantArguments,
    )
    from ..algebraic._system import SparsePolynomialSupport

    if not isinstance(prepared, PreparedExactSymbolic):
        raise TypeError("prepared must be PreparedExactSymbolic.")
    if not isinstance(prepared.provider, FLINTBackend):
        raise TypeError("prepared provider must be FLINTBackend.")
    plan = prepared.plan
    availability = prepared.provider.availability()
    if not availability.available:
        return ExactSymbolicResult(
            ExactSymbolicStatus.PROVIDER_FAILED,
            None,
            None,
            plan_id=plan.plan_id,
            request_id=prepared.request_id,
            diagnostic=availability.reason,
        )
    system = plan.system
    modulus = system.domain.modulus
    try:
        if plan.operation is ExactSymbolicOperation.RESULTANT_UNIVARIATE and isinstance(
            plan.arguments, UnivariateResultantArguments
        ):
            eq0, eq1 = plan.arguments.equation_indices
            left = _extract_univariate_coefficients(system, eq0)
            right = _extract_univariate_coefficients(system, eq1)
            scalar = flint_univariate_resultant(left, right, modulus=modulus)
        elif (
            plan.operation is ExactSymbolicOperation.DISCRIMINANT_UNIVARIATE
            and isinstance(plan.arguments, UnivariateDiscriminantArguments)
        ):
            coeffs = _extract_univariate_coefficients(
                system, plan.arguments.equation_index
            )
            scalar = flint_univariate_discriminant(coeffs, modulus=modulus)
        else:
            return ExactSymbolicResult(
                ExactSymbolicStatus.PROVIDER_FAILED,
                None,
                None,
                plan_id=plan.plan_id,
                request_id=prepared.request_id,
                diagnostic=(
                    f"FLINT does not serve exact symbolic operation {plan.operation.value!r}."
                ),
            )
    except (TypeError, ValueError) as error:
        return ExactSymbolicResult(
            ExactSymbolicStatus.PROVIDER_FAILED,
            None,
            None,
            plan_id=plan.plan_id,
            request_id=prepared.request_id,
            diagnostic=str(error),
        )
    support = SparsePolynomialSupport(
        system.support.variable_labels,
        ("output_0",),
        np.asarray([0], dtype=np.int64),
        np.asarray([[0]], dtype=np.int64),
    )
    output = ExactSparsePolynomialSystem(
        support,
        (system.domain.normalize(scalar),),
        system.domain,
    )
    version = dict(availability.versions).get("python-flint", "unknown")
    adapter_digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    provider_id = canonical_fingerprint(
        {
            "kind": "flint-provider",
            "version": version,
            "adapter": adapter_digest,
        }
    )
    run_artifact_id = canonical_fingerprint(
        {
            "kind": "flint-exact-run",
            "request": prepared.request_id,
            "output": output.system_id,
        }
    )
    evidence = ExactSymbolicEvidence(
        provider_id=provider_id,
        provider_version=version,
        executable_sha256="in-process-flint",
        worker_sha256=adapter_digest,
        run_artifact_id=run_artifact_id,
        independently_checked=(
            "coefficient-domain-normalization",
            "canonical-sparse-support",
            "operation-variable-order",
        ),
    )
    return ExactSymbolicResult(
        ExactSymbolicStatus.SUCCESS,
        output,
        evidence,
        plan_id=plan.plan_id,
        request_id=prepared.request_id,
    )


__all__ = [
    "FLINT_CAPABILITIES",
    "FLINTBackend",
    "execute_flint_symbolic",
    "flint_availability",
    "flint_integer_determinant",
    "flint_integer_rank",
    "flint_isolate_real_roots",
    "flint_rational_solve",
    "flint_smith_invariant_factors",
    "flint_univariate_discriminant",
    "flint_univariate_gcd",
    "flint_univariate_resultant",
    "flint_univariate_square_free",
    "prepare_flint_symbolic",
    "require_flint",
]
