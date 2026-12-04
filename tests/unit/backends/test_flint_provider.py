#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import sys
from collections.abc import Sequence
from fractions import Fraction
from importlib.machinery import ModuleSpec
from math import gcd, lcm
from types import ModuleType
from typing import Any

import numpy as np
import pytest

import phydrax as phx
from phydrax.algebraic._exact import (
    ExactSparsePolynomialSystem,
    ExactSymbolicOperation,
    ExactSymbolicStatus,
    execute_exact_symbolic,
    GF,
    GroebnerBasisArguments,
    plan_exact_symbolic,
    prepare_exact_symbolic,
    QQ,
    UnivariateDiscriminantArguments,
    UnivariateResultantArguments,
    ZZ,
)
from phydrax.algebraic._exact_integer import (
    _IntegerWork,
    _smith_reduce,
    exact_integer_determinant,
    exact_integer_rank,
)
from phydrax.algebraic._exact_univariate import (
    _gcd,
    _square_free_factors,
    isolate_real_roots,
    RealRootIsolator,
)
from phydrax.backends import flint as flint_backend
from phydrax.linalg._exact import solve_exact


def _pure_poly_trim(coeffs: Sequence[int]) -> list[int]:
    values = [int(value) for value in coeffs]
    while len(values) > 1 and values[-1] == 0:
        values.pop()
    return values or [0]


def _pure_poly_trim_frac(coeffs: Sequence[Fraction]) -> list[Fraction]:
    values = list(coeffs)
    while len(values) > 1 and values[-1] == 0:
        values.pop()
    return values or [Fraction(0)]


def _pure_poly_divmod_frac(
    left: Sequence[Fraction], right: Sequence[Fraction]
) -> tuple[list[Fraction], list[Fraction]]:
    num = _pure_poly_trim_frac(left)
    den = _pure_poly_trim_frac(right)
    if den == [Fraction(0)]:
        raise ZeroDivisionError
    if len(num) < len(den):
        return [Fraction(0)], num
    quotient = [Fraction(0)] * (len(num) - len(den) + 1)
    while len(num) >= len(den) and any(num):
        offset = len(num) - len(den)
        scale = num[-1] / den[-1]
        quotient[offset] = scale
        for index, coeff in enumerate(den):
            num[offset + index] -= scale * coeff
        num = _pure_poly_trim_frac(num)
    return _pure_poly_trim_frac(quotient), _pure_poly_trim_frac(num)


def _pure_poly_gcd_int(left: Sequence[int], right: Sequence[int]) -> list[int]:
    a = _pure_poly_trim_frac([Fraction(v) for v in left])
    b = _pure_poly_trim_frac([Fraction(v) for v in right])
    while b != [Fraction(0)]:
        _, rem = _pure_poly_divmod_frac(a, b)
        a, b = b, rem
    scale = 1
    for value in a:
        scale = lcm(scale, value.denominator)
    ints = [value.numerator * (scale // value.denominator) for value in a]
    common = 0
    for value in ints:
        common = gcd(common, abs(value))
    common = max(common, 1)
    result = [value // common for value in ints]
    if result[-1] < 0:
        result = [-value for value in result]
    return result


def _pure_smith_normal_form(grid: Sequence[Sequence[int]]) -> list[list[int]]:
    """Independent Euclidean Smith normal form reference for small test matrices."""
    rows = len(grid)
    cols = len(grid[0]) if rows else 0
    mat = [[int(v) for v in row] for row in grid]
    pivot = 0
    while pivot < rows and pivot < cols:
        best: tuple[int, int, int] | None = None
        for r in range(pivot, rows):
            for c in range(pivot, cols):
                val = abs(mat[r][c])
                if val != 0 and (best is None or val < best[0]):
                    best = (val, r, c)
        if best is None:
            break
        _, pr, pc = best
        if pr != pivot:
            mat[pivot], mat[pr] = mat[pr], mat[pivot]
        if pc != pivot:
            for r in range(rows):
                mat[r][pivot], mat[r][pc] = mat[r][pc], mat[r][pivot]
        if mat[pivot][pivot] < 0:
            mat[pivot] = [-v for v in mat[pivot]]
        while True:
            changed = False
            p = mat[pivot][pivot]
            for r in range(pivot + 1, rows):
                if mat[r][pivot] != 0:
                    q = mat[r][pivot] // p
                    for c in range(pivot, cols):
                        mat[r][c] -= q * mat[pivot][c]
                    if mat[r][pivot] != 0:
                        mat[pivot], mat[r] = mat[r], mat[pivot]
                        if mat[pivot][pivot] < 0:
                            mat[pivot] = [-v for v in mat[pivot]]
                        p = mat[pivot][pivot]
                        changed = True
            for c in range(pivot + 1, cols):
                if mat[pivot][c] != 0:
                    q = mat[pivot][c] // p
                    for r in range(pivot, rows):
                        mat[r][c] -= q * mat[r][pivot]
                    if mat[pivot][c] != 0:
                        for r in range(rows):
                            mat[r][pivot], mat[r][c] = mat[r][c], mat[r][pivot]
                        if mat[pivot][pivot] < 0:
                            mat[pivot] = [-v for v in mat[pivot]]
                        p = mat[pivot][pivot]
                        changed = True
            if not changed:
                violator: tuple[int, int] | None = None
                for r in range(pivot + 1, rows):
                    for c in range(pivot + 1, cols):
                        if mat[r][c] % p != 0:
                            violator = (r, c)
                            break
                    if violator is not None:
                        break
                if violator is None:
                    break
                vr, _ = violator
                for c in range(pivot, cols):
                    mat[pivot][c] += mat[vr][c]
        pivot += 1
    return mat


def _pure_rational_solve(
    left: Sequence[Sequence[Fraction]], right: Sequence[Sequence[Fraction]]
) -> list[list[Fraction]]:
    """Independent Gauss-Jordan rational linear solver reference."""
    size = len(left)
    rhs_width = len(right[0]) if size else 0
    aug = [
        [Fraction(v) for v in left[r]] + [Fraction(v) for v in right[r]]
        for r in range(size)
    ]
    for col in range(size):
        pivot_row = next((r for r in range(col, size) if aug[r][col] != 0), None)
        if pivot_row is None:
            raise ZeroDivisionError("singular matrix")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for c in range(col, size + rhs_width):
            aug[col][c] /= pivot
        for r in range(size):
            if r != col and aug[r][col] != 0:
                factor = aug[r][col]
                for c in range(col, size + rhs_width):
                    aug[r][c] -= factor * aug[col][c]
    return [row[size:] for row in aug]


def _pure_sylvester_det_int(left: Sequence[int], right: Sequence[int]) -> int:
    f = _pure_poly_trim(left)
    g = _pure_poly_trim(right)
    df = len(f) - 1
    dg = len(g) - 1
    size = df + dg
    if size == 0:
        return 1
    # Canonical descending Sylvester convention matching FLINT (res(x-2, x-3) = -1).
    mat = [[0] * size for _ in range(size)]
    for col in range(dg):
        for offset, coeff in enumerate(reversed(f)):
            mat[col + offset][col] = coeff
    for col in range(df):
        for offset, coeff in enumerate(reversed(g)):
            mat[col + offset][dg + col] = coeff
    # Bareiss exact determinant
    sign = 1
    prev = 1
    for col in range(size):
        pivot_row = next((r for r in range(col, size) if mat[r][col] != 0), None)
        if pivot_row is None:
            return 0
        if pivot_row != col:
            mat[col], mat[pivot_row] = mat[pivot_row], mat[col]
            sign = -sign
        pivot = mat[col][col]
        for r in range(col + 1, size):
            for c in range(col + 1, size):
                mat[r][c] = (pivot * mat[r][c] - mat[r][col] * mat[col][c]) // prev
            mat[r][col] = 0
        prev = pivot
    return sign * mat[size - 1][size - 1]


def _pure_sylvester_det_mod(left: Sequence[int], right: Sequence[int], prime: int) -> int:
    f = [value % prime for value in left]
    g = [value % prime for value in right]
    while len(f) > 1 and f[-1] == 0:
        f.pop()
    while len(g) > 1 and g[-1] == 0:
        g.pop()
    df = len(f) - 1
    dg = len(g) - 1
    size = df + dg
    if size == 0:
        return 1 % prime
    mat = [[0] * size for _ in range(size)]
    for col in range(dg):
        for offset, coeff in enumerate(reversed(f)):
            mat[col + offset][col] = coeff
    for col in range(df):
        for offset, coeff in enumerate(reversed(g)):
            mat[col + offset][dg + col] = coeff
    det = 1
    for col in range(size):
        pivot_row = next((r for r in range(col, size) if mat[r][col] != 0), None)
        if pivot_row is None:
            return 0
        if pivot_row != col:
            mat[col], mat[pivot_row] = mat[pivot_row], mat[col]
            det = (-det) % prime
        pivot = mat[col][col]
        det = (det * pivot) % prime
        inv = pow(pivot, prime - 2, prime)
        for r in range(col + 1, size):
            factor = (mat[r][col] * inv) % prime
            if factor:
                for c in range(col, size):
                    mat[r][c] = (mat[r][c] - factor * mat[col][c]) % prime
    return det


def _make_fake_flint(
    *,
    corrupt_roots: bool = False,
    indeterminate_below_prec: int | None = None,
) -> ModuleType:
    """Build a self-contained mock ``flint`` module matching ``python-flint`` API."""
    module = ModuleType("flint")
    module.__spec__ = ModuleSpec("flint", None)

    class _Ctx:
        prec: int = 53

    ctx = _Ctx()

    class _FakeArf:
        def __init__(
            self,
            mantissa: int,
            exponent: int,
            *,
            indeterminate: bool = False,
        ) -> None:
            self._m = int(mantissa)
            self._e = int(exponent)
            self._indeterminate = indeterminate

        def man_exp(self) -> tuple[int, int]:
            if self._indeterminate:
                raise ValueError(
                    "cannot compute mantissa and exponent of non-finite value"
                )
            return self._m, self._e

    class _FakeArb:
        def __init__(
            self,
            low: tuple[int, int],
            high: tuple[int, int],
            *,
            indeterminate: bool = False,
        ) -> None:
            self._low = _FakeArf(*low, indeterminate=indeterminate)
            self._high = _FakeArf(*high, indeterminate=indeterminate)

        def lower(self) -> _FakeArf:
            return self._low

        def upper(self) -> _FakeArf:
            return self._high

    class _FakeAcb:
        def __init__(self, real: _FakeArb, imag: _FakeArb) -> None:
            self.real = real
            self.imag = imag

    def _float_to_dyadic_ball(value: float, prec: int) -> _FakeArb:
        shift = min(max(prec - 4, 20), 60)
        scale = 1 << shift
        center = int(round(value * scale))
        radius = 2
        return _FakeArb((center - radius, -shift), (center + radius, -shift))

    class _FakeFmpq:
        def __init__(self, p: int, q: int = 1) -> None:
            frac = Fraction(int(p), int(q))
            self.p = frac.numerator
            self.q = frac.denominator

    class _FakeFmpzMat:
        def __init__(self, rows: int, cols: int, entries: Sequence[int]) -> None:
            self._rows = rows
            self._cols = cols
            self._grid = [
                [int(entries[r * cols + c]) for c in range(cols)] for r in range(rows)
            ]

        def __getitem__(self, index: tuple[int, int]) -> int:
            return self._grid[index[0]][index[1]]

        def rank(self) -> int:
            mat = [[Fraction(v) for v in row] for row in self._grid]
            rank = 0
            for col in range(self._cols):
                pivot = next((r for r in range(rank, self._rows) if mat[r][col]), None)
                if pivot is None:
                    continue
                mat[rank], mat[pivot] = mat[pivot], mat[rank]
                lead = mat[rank][col]
                for r in range(rank + 1, self._rows):
                    factor = mat[r][col] / lead
                    for c in range(col, self._cols):
                        mat[r][c] -= factor * mat[rank][c]
                rank += 1
            return rank

        def det(self) -> int:
            size = self._rows
            mat = [row[:] for row in self._grid]
            sign = 1
            prev = 1
            for col in range(size):
                pivot_row = next((r for r in range(col, size) if mat[r][col]), None)
                if pivot_row is None:
                    return 0
                if pivot_row != col:
                    mat[col], mat[pivot_row] = mat[pivot_row], mat[col]
                    sign = -sign
                pivot = mat[col][col]
                for r in range(col + 1, size):
                    for c in range(col + 1, size):
                        mat[r][c] = (
                            pivot * mat[r][c] - mat[r][col] * mat[col][c]
                        ) // prev
                    mat[r][col] = 0
                prev = pivot
            return sign * mat[size - 1][size - 1] if size else 1

        def snf(self) -> _FakeFmpzMat:
            diagonal = _pure_smith_normal_form(self._grid)
            flat = [diagonal[r][c] for r in range(self._rows) for c in range(self._cols)]
            return _FakeFmpzMat(self._rows, self._cols, flat)

    class _FakeFmpqMat:
        def __init__(self, rows: int, cols: int, entries: Sequence[_FakeFmpq]) -> None:
            self._rows = rows
            self._cols = cols
            self._grid = [
                [
                    Fraction(entries[r * cols + c].p, entries[r * cols + c].q)
                    for c in range(cols)
                ]
                for r in range(rows)
            ]

        def __getitem__(self, index: tuple[int, int]) -> _FakeFmpq:
            val = self._grid[index[0]][index[1]]
            return _FakeFmpq(val.numerator, val.denominator)

        def solve(self, right: _FakeFmpqMat) -> _FakeFmpqMat:
            solved = _pure_rational_solve(self._grid, right._grid)
            return _FakeFmpqMat(
                self._rows,
                right._cols,
                [
                    _FakeFmpq(val.numerator, val.denominator)
                    for row in solved
                    for val in row
                ],
            )

    class _FakeFmpzPoly:
        def __init__(self, coeffs: Sequence[int]) -> None:
            self._coeffs = _pure_poly_trim(coeffs)

        def coeffs(self) -> list[int]:
            return [] if self._coeffs == [0] else list(self._coeffs)

        def gcd(self, other: _FakeFmpzPoly) -> _FakeFmpzPoly:
            return _FakeFmpzPoly(_pure_poly_gcd_int(self._coeffs, other._coeffs))

        def factor_squarefree(self) -> tuple[int, list[tuple[_FakeFmpzPoly, int]]]:
            poly = _pure_poly_trim_frac([Fraction(v) for v in self._coeffs])
            lead = poly[-1]
            poly = [v / lead for v in poly]
            deriv = (
                [Fraction(i) * poly[i] for i in range(1, len(poly))]
                if len(poly) > 1
                else [Fraction(0)]
            )

            def frac_gcd(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
                x, y = _pure_poly_trim_frac(a), _pure_poly_trim_frac(b)
                while y != [Fraction(0)]:
                    _, r = _pure_poly_divmod_frac(x, y)
                    x, y = y, r
                l_val = x[-1]
                return [v / l_val for v in x] if l_val else x

            repeated = frac_gcd(poly, deriv)
            remaining, _ = _pure_poly_divmod_frac(poly, repeated)
            mult = 1
            out: list[tuple[_FakeFmpzPoly, int]] = []
            while len(remaining) > 1:
                shared = frac_gcd(remaining, repeated)
                factor, _ = _pure_poly_divmod_frac(remaining, shared)
                if len(factor) > 1:
                    scale = 1
                    for val in factor:
                        scale = lcm(scale, val.denominator)
                    ints = [val.numerator * (scale // val.denominator) for val in factor]
                    out.append((_FakeFmpzPoly(ints), mult))
                remaining = shared
                repeated, _ = _pure_poly_divmod_frac(repeated, shared)
                mult += 1
            return 1, out

        def factor(self) -> tuple[int, list[tuple[_FakeFmpzPoly, int]]]:
            remaining = [Fraction(v) for v in self._coeffs]
            factors: list[tuple[_FakeFmpzPoly, int]] = []
            if len(remaining) > 2:
                roots = np.roots(list(reversed([float(v) for v in self._coeffs])))
                lead_abs = abs(self._coeffs[-1])
                tested: set[Fraction] = set()
                for approx in roots:
                    if abs(approx.imag) > 1e-4:
                        continue
                    candidate = Fraction(float(approx.real)).limit_denominator(
                        min(lead_abs, 10**12)
                    )
                    if candidate in tested:
                        continue
                    tested.add(candidate)
                    while True:
                        q_poly, rem = _pure_poly_divmod_frac(
                            remaining, [-candidate, Fraction(1)]
                        )
                        if rem == [Fraction(0)]:
                            factors.append(
                                (
                                    _FakeFmpzPoly(
                                        [-candidate.numerator, candidate.denominator]
                                    ),
                                    1,
                                )
                            )
                            remaining = q_poly
                        else:
                            break
            if len(remaining) > 1:
                scale = 1
                for val in remaining:
                    scale = lcm(scale, val.denominator)
                ints = [val.numerator * (scale // val.denominator) for val in remaining]
                factors.append((_FakeFmpzPoly(ints), 1))
            return 1, factors

        def resultant(self, other: _FakeFmpzPoly) -> int:
            return _pure_sylvester_det_int(self._coeffs, other._coeffs)

        def discriminant(self) -> int:
            deg = len(self._coeffs) - 1
            deriv = [i * self._coeffs[i] for i in range(1, deg + 1)]
            sign = -1 if ((deg * (deg - 1)) // 2) % 2 else 1
            return (sign * _pure_sylvester_det_int(self._coeffs, deriv)) // self._coeffs[
                -1
            ]

        def complex_roots(self) -> list[tuple[_FakeAcb, int]]:
            deg = len(self._coeffs) - 1
            if (
                indeterminate_below_prec is not None
                and ctx.prec < indeterminate_below_prec
            ):
                return [
                    (
                        _FakeAcb(
                            _FakeArb((0, 0), (0, 0), indeterminate=True),
                            _FakeArb((0, 0), (0, 0), indeterminate=True),
                        ),
                        1,
                    )
                    for _ in range(deg)
                ]
            if corrupt_roots:
                return [
                    (_FakeAcb(_FakeArb((0, 0), (1, 0)), _FakeArb((-1, -10), (1, -10))), 1)
                    for _ in range(deg)
                ]
            np_roots = np.roots(list(reversed([float(v) for v in self._coeffs])))
            out: list[tuple[_FakeAcb, int]] = []
            for value in np_roots:
                if abs(value.imag) < 1e-9:
                    approx = Fraction(float(value.real)).limit_denominator(10**12)
                    for _ in range(6):
                        f_val = sum(c * (approx**i) for i, c in enumerate(self._coeffs))
                        df_val = sum(
                            i * c * (approx ** (i - 1))
                            for i, c in enumerate(self._coeffs)
                            if i > 0
                        )
                        if df_val == 0:
                            break
                        approx = approx - f_val / df_val
                    shift = min(max(ctx.prec - 8, 24), 160)
                    scale = 1 << shift
                    center = (approx.numerator * scale) // approx.denominator
                    real_ball = _FakeArb((center - 2, -shift), (center + 2, -shift))
                    imag_ball = _FakeArb((-1, -shift), (1, -shift))
                else:
                    real_ball = _float_to_dyadic_ball(float(value.real), ctx.prec)
                    imag_ball = _float_to_dyadic_ball(float(value.imag), ctx.prec)
                out.append((_FakeAcb(real_ball, imag_ball), 1))
            return out

    class _FakeNmodPoly:
        def __init__(self, coeffs: Sequence[int], modulus: int) -> None:
            self._modulus = int(modulus)
            self._coeffs = [int(value) % self._modulus for value in coeffs]
            while len(self._coeffs) > 1 and self._coeffs[-1] == 0:
                self._coeffs.pop()

        def resultant(self, other: _FakeNmodPoly) -> int:
            return _pure_sylvester_det_mod(self._coeffs, other._coeffs, self._modulus)

    setattr(module, "ctx", ctx)
    setattr(module, "fmpq", _FakeFmpq)
    setattr(module, "fmpz_mat", _FakeFmpzMat)
    setattr(module, "fmpq_mat", _FakeFmpqMat)
    setattr(module, "fmpz_poly", _FakeFmpzPoly)
    setattr(module, "nmod_poly", _FakeNmodPoly)
    return module


def _install_fake_flint(
    monkeypatch: pytest.MonkeyPatch,
    *,
    corrupt_roots: bool = False,
    indeterminate_below_prec: int | None = None,
) -> ModuleType:
    fake = _make_fake_flint(
        corrupt_roots=corrupt_roots,
        indeterminate_below_prec=indeterminate_below_prec,
    )
    monkeypatch.setitem(sys.modules, "flint", fake)
    availability = phx.backends.BackendAvailability(
        capabilities=phx.backends.FLINT_CAPABILITIES,
        available=True,
        requirement="install phydrax[flint]",
        reason="mocked flint provider",
        versions=(("python-flint", "0.7.0-mock"),),
    )
    monkeypatch.setattr(flint_backend, "flint_availability", lambda: availability)
    return fake


def test_flint_capabilities_and_lazy_probe() -> None:
    availability = phx.backends.flint_availability()
    capabilities = availability.capabilities
    backend = phx.backends.FLINTBackend()

    assert backend.name == "flint"
    assert backend.capabilities == phx.backends.FLINT_CAPABILITIES
    assert capabilities.backend == "flint"
    assert capabilities.host_only
    assert capabilities.supports("algebraic.exact.integer_matrix")
    assert capabilities.supports("algebraic.exact.rational_linear_solve")
    assert capabilities.supports("algebraic.exact.univariate_polynomial")
    assert capabilities.supports("algebraic.exact.resultant_univariate")
    assert capabilities.supports("algebraic.exact.discriminant_univariate")
    assert capabilities.supports("algebraic.exact.real_root_isolation")
    assert not capabilities.supports("algebraic.exact.groebner_basis")
    assert availability.requirement == "install phydrax[flint]"


def test_missing_flint_raises_backend_unavailable_and_preserves_python_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unavailable = phx.backends.BackendAvailability(
        capabilities=phx.backends.FLINT_CAPABILITIES,
        available=False,
        requirement="install phydrax[flint]",
        reason="required module 'flint' is not installed",
    )
    monkeypatch.setattr(flint_backend, "flint_availability", lambda: unavailable)

    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.require_flint()
    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.flint_integer_rank(((1, 0), (0, 1)))
    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.flint_integer_determinant(((1, 0), (0, 1)))
    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.flint_smith_invariant_factors(((2, 0), (0, 6)))
    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.flint_rational_solve(((Fraction(1),),), ((Fraction(2),),))
    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.flint_univariate_gcd((-1, 0, 1), (-1, 1))
    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.flint_univariate_square_free((1, -2, 1))
    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.flint_univariate_resultant((-1, 0, 1), (-1, 1))
    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.flint_univariate_discriminant((1, -2, 1))
    with pytest.raises(phx.backends.BackendUnavailableError, match="flint"):
        phx.backends.flint_isolate_real_roots((-2, 0, 1), tolerance=Fraction(1, 100))

    # Pure-Python exact fallbacks still execute transparently.
    assert exact_integer_rank(((1, 2), (2, 4))) == 1
    assert exact_integer_determinant(((2, 1), (7, 4))) == 1
    assert _gcd(
        (Fraction(-1), Fraction(0), Fraction(1)), (Fraction(-1), Fraction(1))
    ) == (
        Fraction(-1),
        Fraction(1),
    )
    roots = isolate_real_roots((-2, 0, 1), tolerance=Fraction(1, 1000))
    assert len(roots) == 2


def test_mocked_flint_integer_and_rational_parity_and_smith_trace_preservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_flint(monkeypatch)

    matrix = ((0, -6, 0), (4, 0, 0))
    assert exact_integer_rank(matrix) == 2
    assert phx.backends.flint_integer_rank(matrix) == 2
    assert exact_integer_determinant(((1, 2, 3), (2, 4, 7), (1, 3, 3))) == -1
    assert phx.backends.flint_integer_determinant(((1, 2, 3), (2, 4, 7), (1, 3, 3))) == -1
    assert phx.backends.flint_smith_invariant_factors(matrix) == (2, 12)

    # Smith trace replay remains untouched and unimodular.
    original = np.asarray(matrix, dtype=object)
    work = _IntegerWork(256, 1000, 16, RuntimeError)
    reduced = _smith_reduce(
        original, work=work, left_inverse=True, right_inverse=True, record=True
    )
    replayed = _smith_reduce(
        original,
        work=_IntegerWork(256, 1000, 16, RuntimeError),
        left_inverse=True,
        right_inverse=True,
        replay=reduced.trace,
    )
    np.testing.assert_array_equal(
        replayed.left @ original @ replayed.right, reduced.diagonal
    )

    # Rational linear solve for size >= 24 satisfies exact A @ X == B.
    rng = np.random.default_rng(24)
    size = 24
    a_rows = [
        [Fraction(int(v), int(d)) for v, d in zip(row, den, strict=True)]
        for row, den in zip(
            rng.integers(-10, 11, (size, size)).tolist(),
            rng.integers(1, 7, (size, size)).tolist(),
            strict=True,
        )
    ]
    b_rows = [[Fraction(int(r) - 5, 3), Fraction(1, 2)] for r in range(size)]
    solved = solve_exact(a_rows, b_rows)
    assert all(type(value) is Fraction for row in solved for value in row)
    for r in range(size):
        for c in range(2):
            lhs = sum(a_rows[r][k] * solved[k][c] for k in range(size))
            assert lhs == b_rows[r][c]
    assert phx.backends.flint_rational_solve(a_rows, b_rows) == solved

    # Singular matrix raises ValueError cleanly.
    a_rows[3] = [2 * value for value in a_rows[1]]
    assert phx.backends.flint_rational_solve(a_rows, b_rows) is None
    with pytest.raises(ValueError, match="singular"):
        solve_exact(a_rows, b_rows)


def test_mocked_flint_univariate_gcd_sqfree_roots_and_corrupt_ball_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _install_fake_flint(monkeypatch)

    # GCD & square-free fast-paths
    g = _gcd(
        (Fraction(-1), Fraction(0), Fraction(1)),
        (Fraction(1), Fraction(-2), Fraction(1)),
    )
    assert g == (Fraction(-1), Fraction(1))
    assert phx.backends.flint_univariate_gcd((-1, 0, 1), (1, -2, 1)) == g

    # (x - 1)^2 * (x^2 - 2) = x^4 - 2x^3 - x^2 + 4x - 2
    poly = (Fraction(-2), Fraction(4), Fraction(-1), Fraction(-2), Fraction(1))
    sqf = _square_free_factors(poly)
    assert sqf == (
        ((Fraction(-2), Fraction(0), Fraction(1)), 1),
        ((Fraction(-1), Fraction(1)), 2),
    )
    assert phx.backends.flint_univariate_square_free(poly) == sqf

    isolator = RealRootIsolator(poly)
    roots = isolator.isolate(tolerance=Fraction(1, 10**6))
    assert len(roots) == 3
    assert [mult for _, _, mult in roots] == [1, 2, 1]
    assert roots[1] == (Fraction(1), Fraction(1), 2)
    assert roots[0][0] ** 2 > 2 > roots[0][1] ** 2
    assert roots[2][0] ** 2 < 2 < roots[2][1] ** 2
    assert fake.ctx.prec == 53

    # Complex conjugate roots + real root: (x^2 + 1)(x^2 - 2)
    mixed = (Fraction(-2), Fraction(0), Fraction(-1), Fraction(0), Fraction(1))
    mixed_roots = phx.backends.flint_isolate_real_roots(
        mixed, tolerance=Fraction(1, 10**6)
    )
    assert len(mixed_roots) == 2
    assert mixed_roots[0][1] < 0 < mixed_roots[1][0]

    # Indeterminate Arb ball raising ValueError at low precision recovers on doubling.
    fake_doubling = _install_fake_flint(monkeypatch, indeterminate_below_prec=256)
    recovered = phx.backends.flint_isolate_real_roots(
        (-2, 0, 1), tolerance=Fraction(1, 10**4)
    )
    assert len(recovered) == 2
    assert recovered[0][0] ** 2 > 2 > recovered[0][1] ** 2
    assert recovered[1][0] ** 2 < 2 < recovered[1][1] ** 2
    assert fake_doubling.ctx.prec == 53

    # Always-indeterminate Arb balls safely fall back to exact Sturm isolation.
    fake_indet = _install_fake_flint(monkeypatch, indeterminate_below_prec=10**9)
    indet_roots = phx.backends.flint_isolate_real_roots(
        (-2, 0, 1), tolerance=Fraction(1, 10**4)
    )
    assert len(indet_roots) == 2
    assert indet_roots[0][0] ** 2 > 2 > indet_roots[0][1] ** 2
    assert indet_roots[1][0] ** 2 < 2 < indet_roots[1][1] ** 2
    assert fake_indet.ctx.prec == 53

    # Corrupt Arb intervals fail exact sign-change check and safely fall back to Sturm.
    fake_corrupt = _install_fake_flint(monkeypatch, corrupt_roots=True)
    fallback_roots = phx.backends.flint_isolate_real_roots(
        (-2, 0, 1), tolerance=Fraction(1, 10**4)
    )
    assert len(fallback_roots) == 2
    assert fallback_roots[0][0] ** 2 > 2 > fallback_roots[0][1] ** 2
    assert fallback_roots[1][0] ** 2 < 2 < fallback_roots[1][1] ** 2
    assert fake_corrupt.ctx.prec == 53


def test_mocked_flint_serves_exact_symbolic_resultant_and_discriminant_without_m2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_flint(monkeypatch)
    # Refuse any Macaulay2 subprocess attempt to prove FLINT executes in-process.
    from phydrax.backends import macaulay2

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Macaulay2 must not be invoked for FLINT univariate ops.")

    monkeypatch.setattr(macaulay2, "prepare_macaulay2_symbolic", _forbid)
    monkeypatch.setattr(macaulay2, "execute_macaulay2_symbolic", _forbid)

    # Odd deg(f)*deg(g) sign convention: Res(x - 2, x - 3) = -1 (4 mod 5),
    # Res(x^3 - 2, x - 3) = -25.
    assert phx.backends.flint_univariate_resultant((-2, 1), (-3, 1)) == -1
    assert phx.backends.flint_univariate_resultant(
        (Fraction(-2), Fraction(1)), (Fraction(-3), Fraction(1))
    ) == Fraction(-1)
    assert phx.backends.flint_univariate_resultant((-2, 1), (-3, 1), modulus=5) == 4
    assert phx.backends.flint_univariate_resultant((-2, 0, 0, 1), (-3, 1)) == -25

    for domain, expected_odd in ((ZZ, "-1"), (QQ, "-1"), (GF(5), "4")):
        odd_system = ExactSparsePolynomialSystem.from_coo(
            ("x",),
            ("f", "g"),
            [0, 0, 1, 1],
            [[0], [1], [0], [1]],
            ("-2", "1", "-3", "1"),
            domain,
        )
        odd_plan = plan_exact_symbolic(
            odd_system,
            ExactSymbolicOperation.RESULTANT_UNIVARIATE,
            UnivariateResultantArguments((0, 1), 0),
        )
        odd_result = execute_exact_symbolic(prepare_exact_symbolic(odd_plan))
        assert odd_result.status is ExactSymbolicStatus.SUCCESS
        assert odd_result.output is not None
        assert odd_result.output.coefficients == (expected_odd,)
        assert odd_result.evidence is not None
        assert odd_result.evidence.executable_sha256 == "in-process-flint"

    # f = x^2 - 2, g = x - 3 -> Res(f, g) = 3^2 - 2 = 7, disc(f) = 8
    for domain, expected_res, expected_disc in (
        (ZZ, "7", "8"),
        (QQ, "7", "8"),
        (GF(5), "2", "3"),
    ):
        system = ExactSparsePolynomialSystem.from_coo(
            ("x",),
            ("f", "g"),
            [0, 0, 1, 1],
            [[0], [2], [0], [1]],
            ("-2", "1", "-3", "1"),
            domain,
        )
        res_plan = plan_exact_symbolic(
            system,
            ExactSymbolicOperation.RESULTANT_UNIVARIATE,
            UnivariateResultantArguments((0, 1), 0),
        )
        res_result = execute_exact_symbolic(prepare_exact_symbolic(res_plan))
        assert res_result.status is ExactSymbolicStatus.SUCCESS
        assert res_result.output is not None
        assert res_result.output.coefficients == (expected_res,)
        assert res_result.evidence is not None
        assert res_result.evidence.executable_sha256 == "in-process-flint"

        disc_plan = plan_exact_symbolic(
            system,
            ExactSymbolicOperation.DISCRIMINANT_UNIVARIATE,
            UnivariateDiscriminantArguments(0, 0),
        )
        disc_result = execute_exact_symbolic(
            prepare_exact_symbolic(disc_plan, phx.backends.FLINTBackend())
        )
        assert disc_result.status is ExactSymbolicStatus.SUCCESS
        assert disc_result.output is not None
        assert disc_result.output.coefficients == (expected_disc,)
        assert disc_result.evidence is not None
        assert disc_result.evidence.executable_sha256 == "in-process-flint"

    # Rational scaling check: f = (1/2) x^2 - 3/2 -> disc = 0^2 - 4*(1/2)*(-3/2) = 3
    q_system = ExactSparsePolynomialSystem.from_coo(
        ("x",),
        ("f",),
        [0, 0],
        [[0], [2]],
        ("-3/2", "1/2"),
        QQ,
    )
    q_disc_plan = plan_exact_symbolic(
        q_system,
        ExactSymbolicOperation.DISCRIMINANT_UNIVARIATE,
        UnivariateDiscriminantArguments(0, 0),
    )
    q_disc_res = execute_exact_symbolic(prepare_exact_symbolic(q_disc_plan))
    assert q_disc_res.status is ExactSymbolicStatus.SUCCESS
    assert q_disc_res.output is not None
    assert q_disc_res.output.coefficients == ("3",)

    # Multivariate / Groebner operations are refused by FLINTBackend.
    gb_plan = plan_exact_symbolic(
        q_system,
        ExactSymbolicOperation.GROEBNER_BASIS,
        GroebnerBasisArguments(),
    )
    with pytest.raises(phx.backends.BackendUnavailableError, match="does not declare"):
        prepare_exact_symbolic(gb_plan, phx.backends.FLINTBackend())


def test_live_flint_parity_when_installed() -> None:
    if not phx.backends.flint_availability().available:
        pytest.skip("python-flint is not installed in this environment.")

    assert phx.backends.flint_integer_rank(((1, 2, 3), (2, 4, 6), (0, 1, 5))) == 2
    assert phx.backends.flint_integer_determinant(((1, 2, 3), (2, 4, 7), (1, 3, 3))) == -1
    assert phx.backends.flint_smith_invariant_factors(((0, -6, 0), (4, 0, 0))) == (2, 12)
    assert phx.backends.flint_univariate_resultant((-2, 1), (-3, 1)) == -1
    assert phx.backends.flint_univariate_resultant((-2, 1), (-3, 1), modulus=5) == 4
    assert phx.backends.flint_univariate_resultant((-2, 0, 1), (-3, 1)) == 7
    assert phx.backends.flint_univariate_discriminant((-2, 0, 1)) == 8
    assert phx.backends.flint_univariate_resultant((-2, 0, 1), (-3, 1), modulus=5) == 2
    roots = phx.backends.flint_isolate_real_roots(
        (-2, 4, -1, -2, 1), tolerance=Fraction(1, 10**9)
    )
    assert len(roots) == 3
    assert roots[1] == (Fraction(1), Fraction(1), 2)
    assert roots[0][0] ** 2 > 2 > roots[0][1] ** 2
    assert roots[2][0] ** 2 < 2 < roots[2][1] ** 2
    # Without exact rational factorization, the Arb result also contains nonreal balls.
    mixed = phx.backends.flint_isolate_real_roots(
        (-2, 0, -1, 0, 1),
        tolerance=Fraction(1, 10**12),
        recognize_rational_roots=False,
    )
    assert len(mixed) == 2
    (
        (negative_lo, negative_hi, negative_multiplicity),
        (positive_lo, positive_hi, positive_multiplicity),
    ) = mixed
    assert negative_lo**2 > 2 > negative_hi**2
    assert positive_lo**2 < 2 < positive_hi**2
    assert negative_multiplicity == positive_multiplicity == 1
