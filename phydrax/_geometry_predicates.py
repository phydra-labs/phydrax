#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Filtered and exact geometric predicates.

Three evaluation modes share one sign convention:

- ``orient2d(a, b, c)`` is the sign of ``det[b - a, c - a]`` (positive for a
  counterclockwise triangle);
- ``orient3d(a, b, c, d)`` is the sign of ``det[b - a, c - a, d - a]`` (positive
  for a right-handed tetrahedron);
- ``incircle(a, b, c, d)`` is positive when ``d`` lies inside the circle through a
  counterclockwise ``(a, b, c)``;
- ``insphere(a, b, c, d, e)`` is positive when ``e`` lies inside the sphere
  through a positively oriented ``(a, b, c, d)``.

``FILTERED`` (host NumPy) and ``FILTERED_DEVICE`` (pure JAX, jittable) evaluate
the determinant in floating point and certify its sign with Shewchuk's static
stage-A error bounds (Adaptive Precision Floating-Point Arithmetic and Fast
Robust Geometric Predicates, 1997) derived for the input dtype, extended by an
absolute term covering gradual underflow and flush-to-zero. A certified sign is
never wrong; unresolved entries are ``UNCERTAIN``. Exact zeros are certified
structurally, when every monomial of the determinant contains a coordinate
difference of equal inputs. ``EXACT`` resolves uncertain host entries with the
native meshcore adaptive expansion arithmetic when available and otherwise with
exact dyadic-rational evaluation of the input floating-point coordinates.

``segment_intersections_2d`` and ``polygon_simplicity_2d`` are host algorithms
built on ``orient2d`` and exact coordinate comparisons; their classifications
are exact wherever every contributing sign is certified.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum, StrEnum
from types import ModuleType
from typing import Any, cast, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ._bvh import bvh_overlap_pair_blocks, prepare_bvh
from ._meshcore import (
    exact_incircle,
    exact_insphere,
    exact_orient2d,
    exact_orient3d,
    load_meshcore,
    meshcore_available,
)
from ._strict import StrictModule
from ._trainable import NonTrainableState


class PredicateMode(StrEnum):
    """Evaluation route of a geometric predicate."""

    FILTERED = "filtered"
    EXACT = "exact"
    FILTERED_DEVICE = "filtered_device"


class PredicateSign(IntEnum):
    """Predicate outcome; ``UNCERTAIN`` marks an unresolved filtered sign."""

    NEGATIVE = -1
    ZERO = 0
    POSITIVE = 1
    UNCERTAIN = 2


class PredicateResult(StrictModule, NonTrainableState):
    """Batched predicate signs with certification.

    ``signs`` is int8 with :class:`PredicateSign` values and ``certain`` marks the
    entries whose sign is exact.  Host modes carry NumPy arrays; the device mode
    carries JAX arrays.
    """

    signs: Array
    certain: Array
    mode: PredicateMode = eqx.field(static=True)

    def __init__(self, signs: Array, certain: Array, mode: PredicateMode) -> None:
        if not isinstance(mode, PredicateMode):
            raise TypeError("mode must be a PredicateMode.")
        if signs.dtype != np.int8:
            raise TypeError("Predicate signs must be int8.")
        if certain.dtype != np.bool_:
            raise TypeError("Predicate certainty must be boolean.")
        if signs.shape != certain.shape:
            raise ValueError("Predicate signs and certainty must share one shape.")
        self.signs = signs
        self.certain = certain
        self.mode = mode


def resolve_host_predicate_mode(mode: PredicateMode, /) -> PredicateMode:
    """Effective mode of a host geometric algorithm that reports decisions.

    ``EXACT`` uses the optional meshcore adaptive predicates when available and
    the exact dyadic host fallback otherwise. It therefore remains exact in
    either environment; ``FILTERED`` alone may return unresolved entries.
    """

    match mode:
        case PredicateMode.EXACT | PredicateMode.FILTERED:
            return mode
        case PredicateMode.FILTERED_DEVICE:
            raise ValueError(
                "Host geometric algorithms require the FILTERED or EXACT predicate mode."
            )
        case _:
            raise TypeError("mode must be a PredicateMode.")


# ------------------------------------------------------------------ filter kernels
#
# Each kernel returns the floating determinant in the package convention, its
# Shewchuk permanent, the structural exact-zero mask, the largest coordinate
# difference, and the static constants (relative bound coefficient, polynomial
# degree, absolute-term multiplier).  Kernels are written once for NumPy and JAX.


def _orient2d_kernel(xp: ModuleType, a: Any, b: Any, c: Any, /) -> Any:
    acx = a[..., 0] - c[..., 0]
    bcx = b[..., 0] - c[..., 0]
    acy = a[..., 1] - c[..., 1]
    bcy = b[..., 1] - c[..., 1]
    detleft = acx * bcy
    detright = acy * bcx
    det = detleft - detright
    permanent = xp.abs(detleft) + xp.abs(detright)
    ex = a[..., 0] == c[..., 0]
    ey = a[..., 1] == c[..., 1]
    fx = b[..., 0] == c[..., 0]
    fy = b[..., 1] == c[..., 1]
    zero = (ex | fy) & (ey | fx)
    largest = xp.maximum(
        xp.maximum(xp.abs(acx), xp.abs(bcx)), xp.maximum(xp.abs(acy), xp.abs(bcy))
    )
    return det, permanent, zero, largest


def _minor_zero(x_equal: Any, y_equal: Any, first: int, second: int, /) -> Any:
    # det[[x_i, y_i], [x_j, y_j]] = x_i y_j - x_j y_i is structurally zero when
    # each monomial has a vanishing difference.
    return (x_equal[first] | y_equal[second]) & (x_equal[second] | y_equal[first])


def _orient3d_kernel(xp: ModuleType, a: Any, b: Any, c: Any, d: Any, /) -> Any:
    rows = (a, b, c)
    x = tuple(row[..., 0] - d[..., 0] for row in rows)
    y = tuple(row[..., 1] - d[..., 1] for row in rows)
    z = tuple(row[..., 2] - d[..., 2] for row in rows)
    bxcy = x[1] * y[2]
    cxby = x[2] * y[1]
    cxay = x[2] * y[0]
    axcy = x[0] * y[2]
    axby = x[0] * y[1]
    bxay = x[1] * y[0]
    shewchuk = z[0] * (bxcy - cxby) + z[1] * (cxay - axcy) + z[2] * (axby - bxay)
    permanent = (
        (xp.abs(bxcy) + xp.abs(cxby)) * xp.abs(z[0])
        + (xp.abs(cxay) + xp.abs(axcy)) * xp.abs(z[1])
        + (xp.abs(axby) + xp.abs(bxay)) * xp.abs(z[2])
    )
    xe = tuple((row[..., 0] == d[..., 0]) for row in rows)
    ye = tuple((row[..., 1] == d[..., 1]) for row in rows)
    ze = tuple((row[..., 2] == d[..., 2]) for row in rows)
    zero = (
        (ze[0] | _minor_zero(xe, ye, 1, 2))
        & (ze[1] | _minor_zero(xe, ye, 2, 0))
        & (ze[2] | _minor_zero(xe, ye, 0, 1))
    )
    largest = xp.max(xp.abs(xp.stack(x + y + z, axis=-1)), axis=-1)
    return -shewchuk, permanent, zero, largest


def _incircle_kernel(xp: ModuleType, a: Any, b: Any, c: Any, d: Any, /) -> Any:
    rows = (a, b, c)
    x = tuple(row[..., 0] - d[..., 0] for row in rows)
    y = tuple(row[..., 1] - d[..., 1] for row in rows)
    bxcy = x[1] * y[2]
    cxby = x[2] * y[1]
    cxay = x[2] * y[0]
    axcy = x[0] * y[2]
    axby = x[0] * y[1]
    bxay = x[1] * y[0]
    lift = tuple(x[k] * x[k] + y[k] * y[k] for k in range(3))
    det = lift[0] * (bxcy - cxby) + lift[1] * (cxay - axcy) + lift[2] * (axby - bxay)
    permanent = (
        (xp.abs(bxcy) + xp.abs(cxby)) * lift[0]
        + (xp.abs(cxay) + xp.abs(axcy)) * lift[1]
        + (xp.abs(axby) + xp.abs(bxay)) * lift[2]
    )
    xe = tuple((row[..., 0] == d[..., 0]) for row in rows)
    ye = tuple((row[..., 1] == d[..., 1]) for row in rows)
    lift_zero = tuple(xe[k] & ye[k] for k in range(3))
    zero = (
        (lift_zero[0] | _minor_zero(xe, ye, 1, 2))
        & (lift_zero[1] | _minor_zero(xe, ye, 2, 0))
        & (lift_zero[2] | _minor_zero(xe, ye, 0, 1))
    )
    largest = xp.max(xp.abs(xp.stack(x + y, axis=-1)), axis=-1)
    return det, permanent, zero, largest


def _insphere_kernel(xp: ModuleType, a: Any, b: Any, c: Any, d: Any, e: Any, /) -> Any:
    rows = (a, b, c, d)
    x = tuple(row[..., 0] - e[..., 0] for row in rows)
    y = tuple(row[..., 1] - e[..., 1] for row in rows)
    z = tuple(row[..., 2] - e[..., 2] for row in rows)
    products = {(i, j): x[i] * y[j] for i in range(4) for j in range(4) if i != j}
    ab = products[0, 1] - products[1, 0]
    bc = products[1, 2] - products[2, 1]
    cd = products[2, 3] - products[3, 2]
    da = products[3, 0] - products[0, 3]
    ac = products[0, 2] - products[2, 0]
    bd = products[1, 3] - products[3, 1]
    abc = z[0] * bc - z[1] * ac + z[2] * ab
    bcd = z[1] * cd - z[2] * bd + z[3] * bc
    cda = z[2] * da + z[3] * ac + z[0] * cd
    dab = z[3] * ab + z[0] * bd + z[1] * da
    lift = tuple(x[k] * x[k] + y[k] * y[k] + z[k] * z[k] for k in range(4))
    shewchuk = (lift[3] * abc - lift[2] * dab) + (lift[1] * cda - lift[0] * bcd)

    def plus(i: int, j: int, /) -> Any:
        return xp.abs(products[i, j]) + xp.abs(products[j, i])

    zp = tuple(xp.abs(value) for value in z)
    permanent = (
        (plus(2, 3) * zp[1] + plus(3, 1) * zp[2] + plus(1, 2) * zp[3]) * lift[0]
        + (plus(3, 0) * zp[2] + plus(0, 2) * zp[3] + plus(2, 3) * zp[0]) * lift[1]
        + (plus(0, 1) * zp[3] + plus(1, 3) * zp[0] + plus(3, 0) * zp[1]) * lift[2]
        + (plus(1, 2) * zp[0] + plus(2, 0) * zp[1] + plus(0, 1) * zp[2]) * lift[3]
    )
    xe = tuple((row[..., 0] == e[..., 0]) for row in rows)
    ye = tuple((row[..., 1] == e[..., 1]) for row in rows)
    ze = tuple((row[..., 2] == e[..., 2]) for row in rows)

    def triple_zero(i: int, j: int, k: int, /) -> Any:
        return (
            (ze[i] | _minor_zero(xe, ye, j, k))
            & (ze[j] | _minor_zero(xe, ye, i, k))
            & (ze[k] | _minor_zero(xe, ye, i, j))
        )

    lift_zero = tuple(xe[k] & ye[k] & ze[k] for k in range(4))
    zero = (
        (lift_zero[3] | triple_zero(0, 1, 2))
        & (lift_zero[2] | triple_zero(3, 0, 1))
        & (lift_zero[1] | triple_zero(2, 3, 0))
        & (lift_zero[0] | triple_zero(1, 2, 3))
    )
    largest = xp.max(xp.abs(xp.stack(x + y + z, axis=-1)), axis=-1)
    return -shewchuk, permanent, zero, largest


class _Filter:
    """Static description of one predicate filter."""

    __slots__ = (
        "arity",
        "coefficient",
        "degree",
        "kernel",
        "multiplier",
        "name",
        "width",
    )

    def __init__(
        self,
        name: str,
        kernel: Callable,
        width: int,
        arity: int,
        coefficient: tuple[float, float],
        degree: int,
        multiplier: float,
    ) -> None:
        self.name = name
        self.kernel = kernel
        self.width = width
        self.arity = arity
        # Shewchuk's stage-A bound (first + second * u) * u for unit roundoff u.
        self.coefficient = coefficient
        self.degree = degree
        # Absolute underflow term: every rounding may lose up to 4 * tiny, which
        # propagates through at most `degree` factors bounded by (1 + largest).
        self.multiplier = multiplier


_ORIENT2D = _Filter("orient2d", _orient2d_kernel, 2, 3, (3.0, 16.0), 2, 32.0)
_ORIENT3D = _Filter("orient3d", _orient3d_kernel, 3, 4, (7.0, 56.0), 3, 144.0)
_INCIRCLE = _Filter("incircle", _incircle_kernel, 2, 4, (10.0, 96.0), 4, 384.0)
_INSPHERE = _Filter("insphere", _insphere_kernel, 3, 5, (16.0, 224.0), 5, 2880.0)


def _filter_bound(
    xp: ModuleType,
    spec: _Filter,
    permanent: Any,
    largest: Any,
    dtype: Any,
    safety: float,
    /,
) -> Any:
    info = np.finfo(dtype)
    unit = float(info.eps) / 2.0
    first, second = spec.coefficient

    # The static error estimate is itself an upper bound, not an ordinary
    # floating-point approximation. Direct every operation upward.
    def upper(value: Any, /) -> Any:
        if xp is np:
            return np.nextafter(value, np.inf)
        return flush_safe_outward(value, "up")

    unit_value = xp.asarray(unit, dtype=dtype)
    relative = upper(upper(first + upper(second * unit_value)) * unit_value)
    largest_upper = upper(largest)
    base = upper(1.0 + largest_upper)
    power = base
    for _ in range(spec.degree - 2):
        power = upper(power * base)
    absolute = upper(xp.asarray(spec.multiplier * float(info.tiny), dtype=dtype) * power)
    return upper(safety * upper(upper(relative * permanent) + absolute))


def _filter(
    xp: ModuleType, spec: _Filter, points: tuple, dtype: Any, safety: float, /
) -> tuple:
    det, permanent, zero, largest = spec.kernel(xp, *points)
    bound = _filter_bound(xp, spec, permanent, largest, dtype, safety)
    finite = xp.isfinite(det) & xp.isfinite(bound)
    decided = finite & (xp.abs(det) > bound)
    for point in points:
        finite = finite & xp.all(xp.isfinite(point), axis=-1)
    zero = zero & finite
    certain = zero | decided
    sign = xp.where(zero, 0, xp.sign(det)).astype(xp.int8)
    signs = xp.where(certain, sign, xp.asarray(PredicateSign.UNCERTAIN, dtype=xp.int8))
    return signs.astype(xp.int8), certain


# ------------------------------------------------------------------ host routes


def _host_points(
    values: tuple, width: int, /
) -> tuple[tuple[np.ndarray, ...], tuple[int, ...]]:
    arrays = []
    for value in values:
        array = np.asarray(value)
        if np.issubdtype(array.dtype, np.integer):
            if np.any((array > 2**53) | (array < -(2**53))):
                raise ValueError("Integer coordinates must be exactly representable.")
        elif not np.issubdtype(array.dtype, np.floating):
            raise TypeError(
                "Predicate coordinates must be real floating or integer arrays."
            )
        if array.ndim < 1 or array.shape[-1] != width:
            raise ValueError(f"Predicate coordinates must have shape (..., {width}).")
        arrays.append(array.astype(np.float64, copy=False))
    leading = np.broadcast_shapes(*(array.shape[:-1] for array in arrays))
    flat = tuple(
        np.ascontiguousarray(
            np.broadcast_to(array, leading + (width,)).reshape((-1, width))
        )
        for array in arrays
    )
    return flat, leading


_EXACT_ROUTES = {
    "orient2d": exact_orient2d,
    "orient3d": exact_orient3d,
    "incircle": exact_incircle,
    "insphere": exact_insphere,
}


def _normalize_dyadic(numerator: int, exponent: int, /) -> tuple[int, int]:
    """Canonical ``numerator * 2**exponent`` without even numerator factors."""
    if numerator == 0:
        return 0, 0
    magnitude = abs(numerator)
    shift = (magnitude & -magnitude).bit_length() - 1
    return numerator >> shift, exponent + shift


def _dyadic(value: np.float64, /) -> tuple[int, int]:
    """Exact integer significand and binary exponent of one finite binary64."""
    numerator, denominator = float(value).as_integer_ratio()
    return _normalize_dyadic(numerator, 1 - denominator.bit_length())


def _dyadic_add(first: tuple[int, int], second: tuple[int, int], /) -> tuple[int, int]:
    exponent = min(first[1], second[1])
    numerator = (first[0] << (first[1] - exponent)) + (
        second[0] << (second[1] - exponent)
    )
    return _normalize_dyadic(numerator, exponent)


def _dyadic_subtract(
    first: tuple[int, int], second: tuple[int, int], /
) -> tuple[int, int]:
    return _dyadic_add(first, (-second[0], second[1]))


def _dyadic_multiply(
    first: tuple[int, int], second: tuple[int, int], /
) -> tuple[int, int]:
    return _normalize_dyadic(first[0] * second[0], first[1] + second[1])


def _dyadic_sign(value: tuple[int, int], /) -> np.int8:
    return np.int8((value[0] > 0) - (value[0] < 0))


def _exact_dyadic_row(
    spec: _Filter, points: tuple[np.ndarray, ...], row: int, /
) -> np.int8:
    """Exact sign of one unresolved predicate on binary64 coordinates."""
    values = tuple(
        tuple(_dyadic(coordinate) for coordinate in point[row]) for point in points
    )

    def difference(first: int, second: int, axis: int, /) -> tuple[int, int]:
        return _dyadic_subtract(values[first][axis], values[second][axis])

    if spec.name == "orient2d":
        ab = (difference(1, 0, 0), difference(1, 0, 1))
        ac = (difference(2, 0, 0), difference(2, 0, 1))
        determinant = _dyadic_subtract(
            _dyadic_multiply(ab[0], ac[1]), _dyadic_multiply(ab[1], ac[0])
        )
        return _dyadic_sign(determinant)
    if spec.name == "orient3d":
        ab = tuple(difference(1, 0, axis) for axis in range(3))
        ac = tuple(difference(2, 0, axis) for axis in range(3))
        ad = tuple(difference(3, 0, axis) for axis in range(3))
        first = _dyadic_multiply(
            ab[0],
            _dyadic_subtract(
                _dyadic_multiply(ac[1], ad[2]), _dyadic_multiply(ac[2], ad[1])
            ),
        )
        second = _dyadic_multiply(
            ab[1],
            _dyadic_subtract(
                _dyadic_multiply(ac[0], ad[2]), _dyadic_multiply(ac[2], ad[0])
            ),
        )
        third = _dyadic_multiply(
            ab[2],
            _dyadic_subtract(
                _dyadic_multiply(ac[0], ad[1]), _dyadic_multiply(ac[1], ad[0])
            ),
        )
        return _dyadic_sign(_dyadic_add(_dyadic_subtract(first, second), third))

    width = spec.width
    translated = tuple(
        tuple(difference(row_, spec.arity - 1, axis) for axis in range(width))
        for row_ in range(spec.arity - 1)
    )
    x = tuple(row_[0] for row_ in translated)
    y = tuple(row_[1] for row_ in translated)
    products = {
        (first, second): _dyadic_multiply(x[first], y[second])
        for first in range(spec.arity - 1)
        for second in range(spec.arity - 1)
        if first != second
    }

    def cross(first: int, second: int, /) -> tuple[int, int]:
        return _dyadic_subtract(products[first, second], products[second, first])

    if spec.name == "incircle":
        lift = tuple(
            _dyadic_add(
                _dyadic_multiply(x[index], x[index]), _dyadic_multiply(y[index], y[index])
            )
            for index in range(3)
        )
        determinant = _dyadic_add(
            _dyadic_add(
                _dyadic_multiply(lift[0], cross(1, 2)),
                _dyadic_multiply(lift[1], cross(2, 0)),
            ),
            _dyadic_multiply(lift[2], cross(0, 1)),
        )
        return _dyadic_sign(determinant)
    if spec.name != "insphere":
        raise ValueError(f"Unknown exact predicate {spec.name!r}.")
    z = tuple(row_[2] for row_ in translated)
    ab, bc, cd = cross(0, 1), cross(1, 2), cross(2, 3)
    da, ac, bd = cross(3, 0), cross(0, 2), cross(1, 3)
    abc = _dyadic_add(
        _dyadic_subtract(_dyadic_multiply(z[0], bc), _dyadic_multiply(z[1], ac)),
        _dyadic_multiply(z[2], ab),
    )
    bcd = _dyadic_add(
        _dyadic_subtract(_dyadic_multiply(z[1], cd), _dyadic_multiply(z[2], bd)),
        _dyadic_multiply(z[3], bc),
    )
    cda = _dyadic_add(
        _dyadic_add(_dyadic_multiply(z[2], da), _dyadic_multiply(z[3], ac)),
        _dyadic_multiply(z[0], cd),
    )
    dab = _dyadic_add(
        _dyadic_add(_dyadic_multiply(z[3], ab), _dyadic_multiply(z[0], bd)),
        _dyadic_multiply(z[1], da),
    )
    lift = tuple(
        _dyadic_add(
            _dyadic_add(
                _dyadic_multiply(x[index], x[index]), _dyadic_multiply(y[index], y[index])
            ),
            _dyadic_multiply(z[index], z[index]),
        )
        for index in range(4)
    )
    shewchuk = _dyadic_add(
        _dyadic_subtract(_dyadic_multiply(lift[3], abc), _dyadic_multiply(lift[2], dab)),
        _dyadic_subtract(_dyadic_multiply(lift[1], cda), _dyadic_multiply(lift[0], bcd)),
    )
    return -_dyadic_sign(shewchuk)


def _exact_dyadic(
    spec: _Filter, points: tuple[np.ndarray, ...], unresolved: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    signs = np.full((unresolved.size,), PredicateSign.UNCERTAIN, dtype=np.int8)
    certain = np.zeros((unresolved.size,), dtype=np.bool_)
    for output, row in enumerate(unresolved.tolist()):
        if all(np.all(np.isfinite(point[row])) for point in points):
            signs[output] = _exact_dyadic_row(spec, points, row)
            certain[output] = True
    return signs, certain


def _host(spec: _Filter, values: tuple, mode: PredicateMode, /) -> PredicateResult:
    native_exact = mode is PredicateMode.EXACT and meshcore_available()
    if native_exact:
        load_meshcore()
    flat, leading = _host_points(values, spec.width)
    if native_exact:
        signs = _EXACT_ROUTES[spec.name](*flat)
        certain = np.ones((signs.shape[0],), dtype=np.bool_)
    else:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            signs, certain = _filter(np, spec, flat, np.float64, 1.0)
        if mode is PredicateMode.EXACT:
            unresolved = np.flatnonzero(~certain)
            if unresolved.size:
                exact_signs, exact_certain = _exact_dyadic(spec, flat, unresolved)
                signs[unresolved] = exact_signs
                certain[unresolved] = exact_certain
    # PredicateResult exposes Array for device callers while storing NumPy
    # arrays on host modes (matching its runtime contract).
    return PredicateResult(
        cast(Array, signs.reshape(leading)),
        cast(Array, certain.reshape(leading)),
        mode,
    )


# ------------------------------------------------------------------ device route


_SUBNORMAL_MASKS = {
    np.dtype(np.float32): (jnp.uint32, 0x7F800000, 0x007FFFFF),
    np.dtype(np.float64): (jnp.uint64, 0x7FF0000000000000, 0x000FFFFFFFFFFFFF),
}


def _device_points(values: tuple, width: int, /) -> tuple[tuple[Array, ...], np.dtype]:
    arrays = []
    for value in values:
        array = jnp.asarray(value)
        if not isinstance(value, jax.Array):
            source = np.asarray(value).dtype
            if (
                np.issubdtype(source, np.floating)
                and source.itemsize > array.dtype.itemsize
            ):
                raise ValueError(
                    "Device predicates would round the input coordinates; enable "
                    "jax_enable_x64 or pass arrays of the device dtype."
                )
        if not jnp.issubdtype(array.dtype, jnp.floating):
            raise TypeError("Predicate coordinates must be real floating arrays.")
        if array.ndim < 1 or array.shape[-1] != width:
            raise ValueError(f"Predicate coordinates must have shape (..., {width}).")
        arrays.append(array)
    dtype = jnp.result_type(*arrays)
    if np.dtype(dtype) not in _SUBNORMAL_MASKS:
        raise TypeError("Device predicates support float32 and float64 coordinates.")
    broadcast = jnp.broadcast_arrays(*(array.astype(dtype) for array in arrays))
    return tuple(broadcast), np.dtype(dtype)


def _device(spec: _Filter, values: tuple, /) -> PredicateResult:
    points, dtype = _device_points(values, spec.width)
    # Safety factor 2 covers backend contraction of products into fused
    # multiply-adds, which only removes roundings.
    signs, certain = _filter(jnp, spec, points, dtype, 2.0)
    unsigned, exponent_mask, mantissa_mask = _SUBNORMAL_MASKS[dtype]
    # Denormals-are-zero backends see subnormal inputs as zero; such entries
    # are never certified.
    subnormal = jnp.zeros(signs.shape, dtype=jnp.bool_)
    for point in points:
        bits = jax.lax.bitcast_convert_type(point, unsigned)
        is_subnormal = ((bits & exponent_mask) == 0) & ((bits & mantissa_mask) != 0)
        subnormal = subnormal | jnp.any(is_subnormal, axis=-1)
    certain = certain & ~subnormal
    signs = jnp.where(certain, signs, jnp.int8(PredicateSign.UNCERTAIN)).astype(jnp.int8)
    return PredicateResult(signs, certain, PredicateMode.FILTERED_DEVICE)


OutwardDirection: TypeAlias = Literal["down", "up"]


def flush_safe_outward(
    value: Array, direction: OutwardDirection, /, error: Array | None = None
) -> Array:
    """Directed bound of one rounded device operation, sound under flush-to-zero.

    ``value`` is the result of one IEEE basic operation evaluated by JAX. XLA
    CPU flushes subnormal results to zero and reads subnormal operands as zero,
    in eager and compiled code alike, so a bare ``nextafter`` pad (often itself
    subnormal) does not bound the exact result there. ``error`` bounds the
    absolute difference between the exact results on the true and on the
    flushed operands beyond the two flushed addends of a sum; a product
    ``a * b`` passes ``tiny * (1 + |a| + |b|)``. ``error`` is zero or at least
    ``tiny``, as every flushed result is.

    Proof sketch for ``"down"`` (``"up"`` is symmetric). The exact result ``x``
    satisfies ``x >= value - gap / 2 - 4 tiny - error``, where ``gap`` is the
    spacing below ``value``: half a spacing or one flushed result (below
    ``tiny``), two flushed addends, and one flushed read of ``value``. With
    ``pad = RN(4 error + 8 tiny) >= 2 error + 8 tiny`` the returned
    ``pred(RN(value - pad))`` is at most ``value - pad`` (``pred`` of a rounded
    value never exceeds the rounded argument; if the argument flushes,
    ``value >= 7 tiny`` and the result is not positive) and at most
    ``pred(value) = value - gap`` (monotone rounding). The larger of ``pad`` and
    ``gap`` dominates ``gap / 2 + 4 tiny + error`` in every binade. A subnormal
    bound read as zero by a later operation is covered by that operation's own
    flushed-operand term. Bounds of normal magnitude above roughly
    ``2^52 * pad`` equal the plain ``nextafter`` step bit for bit. The pad is
    capped at the largest finite value so that infinite endpoints keep the
    plain ``nextafter`` semantics instead of becoming ``inf - inf``.
    """
    info = jnp.finfo(value.dtype)
    tiny = jnp.asarray(info.tiny, dtype=value.dtype)
    pad = 8.0 * tiny if error is None else 4.0 * error.astype(value.dtype) + 8.0 * tiny
    pad = jnp.minimum(pad, jnp.asarray(info.max, dtype=value.dtype))
    match direction:
        case "down":
            return jnp.nextafter(value - pad, jnp.asarray(-jnp.inf, dtype=value.dtype))
        case "up":
            return jnp.nextafter(value + pad, jnp.asarray(jnp.inf, dtype=value.dtype))
        case _:
            raise TypeError("direction must be 'down' or 'up'.")


def _evaluate(spec: _Filter, values: tuple, mode: PredicateMode, /) -> PredicateResult:
    match mode:
        case PredicateMode.FILTERED | PredicateMode.EXACT:
            return _host(spec, values, mode)
        case PredicateMode.FILTERED_DEVICE:
            return _device(spec, values)
        case _:
            raise TypeError("mode must be a PredicateMode.")


def orient2d(a: Any, b: Any, c: Any, /, *, mode: PredicateMode) -> PredicateResult:
    """Sign of ``det[b - a, c - a]`` for ``(..., 2)`` coordinates (leading axes broadcast)."""

    return _evaluate(_ORIENT2D, (a, b, c), mode)


def orient3d(
    a: Any, b: Any, c: Any, d: Any, /, *, mode: PredicateMode
) -> PredicateResult:
    """Sign of ``det[b - a, c - a, d - a]`` for ``(..., 3)`` coordinates."""

    return _evaluate(_ORIENT3D, (a, b, c, d), mode)


def incircle(
    a: Any, b: Any, c: Any, d: Any, /, *, mode: PredicateMode
) -> PredicateResult:
    """Positive when ``d`` lies inside the circle through counterclockwise ``(a, b, c)``."""

    return _evaluate(_INCIRCLE, (a, b, c, d), mode)


def insphere(
    a: Any, b: Any, c: Any, d: Any, e: Any, /, *, mode: PredicateMode
) -> PredicateResult:
    """Positive when ``e`` lies inside the sphere through positively oriented ``(a..d)``."""

    return _evaluate(_INSPHERE, (a, b, c, d, e), mode)


# ------------------------------------------------------------------ segments and polygons


class SegmentIntersectionStatus(IntEnum):
    """Contact class of two closed segments.

    ``ENDPOINT_CONTACT`` is a single common point that is an endpoint of at least
    one segment; ``COLLINEAR_OVERLAP`` is a common piece of positive length.
    """

    DISJOINT = 0
    PROPER_CROSSING = 1
    ENDPOINT_CONTACT = 2
    COLLINEAR_OVERLAP = 3
    UNCERTAIN = 4


class SegmentIntersectionResult(StrictModule, NonTrainableState):
    """Batched closed-segment contact classes (int8 :class:`SegmentIntersectionStatus`)."""

    status: Array | np.ndarray
    mode: PredicateMode = eqx.field(static=True)

    def __init__(self, status: Array | np.ndarray, mode: PredicateMode) -> None:
        if not isinstance(mode, PredicateMode):
            raise TypeError("mode must be a PredicateMode.")
        if status.dtype != np.int8:
            raise TypeError("Segment intersection status must be int8.")
        self.status = status
        self.mode = mode

    @property
    def certain(self) -> np.ndarray:
        return np.asarray(self.status) != SegmentIntersectionStatus.UNCERTAIN


class PolygonSimplicityStatus(IntEnum):
    """Whether a closed vertex loop bounds a simple polygon."""

    SIMPLE = 0
    SELF_INTERSECTING = 1
    UNCERTAIN = 2


class PolygonSimplicityResult(StrictModule, NonTrainableState):
    """Per-polygon simplicity, orientation, and the edge-pair evidence behind it.

    ``orientation`` is the :class:`PredicateSign` of the signed area of SIMPLE
    loops (never ``ZERO``: a simple loop encloses positive area) and
    ``UNCERTAIN`` for every other loop or an unresolved sign.
    ``intersecting_pairs`` counts certified offending edge pairs (non-adjacent
    edges in contact, or adjacent edges meeting beyond their shared vertex) and
    ``uncertain_pairs`` the candidate pairs whose class stayed unresolved.
    """

    status: Array | np.ndarray
    orientation: Array | np.ndarray
    intersecting_pairs: Array | np.ndarray
    uncertain_pairs: Array | np.ndarray
    mode: PredicateMode = eqx.field(static=True)

    def __init__(
        self,
        status: Array | np.ndarray,
        orientation: Array | np.ndarray,
        intersecting_pairs: Array | np.ndarray,
        uncertain_pairs: Array | np.ndarray,
        mode: PredicateMode,
    ) -> None:
        if not isinstance(mode, PredicateMode):
            raise TypeError("mode must be a PredicateMode.")
        if status.dtype != np.int8 or orientation.dtype != np.int8:
            raise TypeError("Polygon simplicity status and orientation must be int8.")
        if intersecting_pairs.dtype != np.int64 or uncertain_pairs.dtype != np.int64:
            raise TypeError("Polygon simplicity pair counts must be int64.")
        if not (
            status.shape
            == orientation.shape
            == intersecting_pairs.shape
            == uncertain_pairs.shape
        ):
            raise ValueError("Polygon simplicity arrays must share one shape.")
        self.status = status
        self.orientation = orientation
        self.intersecting_pairs = intersecting_pairs
        self.uncertain_pairs = uncertain_pairs
        self.mode = mode


def _require_host_mode(mode: PredicateMode, /) -> None:
    match mode:
        case PredicateMode.FILTERED | PredicateMode.EXACT:
            return
        case PredicateMode.FILTERED_DEVICE:
            raise ValueError(
                "Segment and polygon predicates require the FILTERED or EXACT mode."
            )
        case _:
            raise TypeError("mode must be a PredicateMode.")


def _classify_segments(
    a: Any, b: Any, c: Any, d: Any, mode: PredicateMode, /
) -> np.ndarray:
    """Contact classes of closed segments ``ab`` and ``cd`` of shape ``(..., 2)``."""

    orientation = orient2d(
        np.stack((a, a, c, c)),
        np.stack((b, b, d, d)),
        np.stack((c, d, a, b)),
        mode=mode,
    )
    signs = orientation.signs.astype(np.int16)
    certain = orientation.certain
    first = signs[0] * signs[1]
    second = signs[2] * signs[3]
    # One certified supporting line with both ends of the other segment strictly
    # on one side separates the segments whatever the remaining signs are.
    separated = (certain[0] & certain[1] & (first > 0)) | (
        certain[2] & certain[3] & (second > 0)
    )
    # Coordinate comparisons are exact; for collinear segments the common box is
    # their common piece.
    lower = np.maximum(np.minimum(a, b), np.minimum(c, d))
    upper = np.minimum(np.maximum(a, b), np.maximum(c, d))
    boxes_apart = np.any(lower > upper, axis=-1)
    collinear = np.all(signs == 0, axis=0)
    collinear_status = np.where(
        np.all(lower == upper, axis=-1),
        SegmentIntersectionStatus.ENDPOINT_CONTACT,
        SegmentIntersectionStatus.COLLINEAR_OVERLAP,
    )
    general_status = np.where(
        (first < 0) & (second < 0),
        SegmentIntersectionStatus.PROPER_CROSSING,
        np.where(
            (first <= 0) & (second <= 0),
            SegmentIntersectionStatus.ENDPOINT_CONTACT,
            SegmentIntersectionStatus.DISJOINT,
        ),
    )
    status = np.where(
        np.all(certain, axis=0),
        np.where(collinear, collinear_status, general_status),
        SegmentIntersectionStatus.UNCERTAIN,
    )
    return np.where(
        separated | boxes_apart, SegmentIntersectionStatus.DISJOINT, status
    ).astype(np.int8)


def segment_intersections_2d(
    a: Any, b: Any, c: Any, d: Any, /, *, mode: PredicateMode
) -> SegmentIntersectionResult:
    """Classify the contact of closed segments ``ab`` and ``cd`` (``(..., 2)``, broadcast).

    Host-only (``FILTERED`` or ``EXACT``); unresolved filtered signs yield
    ``UNCERTAIN`` unless an exact coordinate or certified sign test separates
    the segments.
    """

    _require_host_mode(mode)
    flat, leading = _host_points((a, b, c, d), 2)
    status = _classify_segments(flat[0], flat[1], flat[2], flat[3], mode)
    return SegmentIntersectionResult(status.reshape(leading), mode)


def _edge_pair_evidence(
    points: np.ndarray, mode: PredicateMode, /
) -> tuple[np.ndarray, np.ndarray]:
    """Count every certified offending and unresolved edge pair."""

    polygon_count, corner_count, _ = points.shape
    intersecting = np.zeros((polygon_count,), dtype=np.int64)
    uncertain = np.zeros((polygon_count,), dtype=np.int64)
    starts = points.reshape((-1, 2))
    stops = np.roll(points, -1, axis=1).reshape((-1, 2))
    # A coordinate axis keeps broad-phase candidates within their polygons.
    group = np.repeat(np.arange(polygon_count, dtype=np.float64), corner_count)
    bvh = prepare_bvh(
        np.column_stack((np.minimum(starts, stops), group)),
        np.column_stack((np.maximum(starts, stops), group)),
        dtype=np.float64,
    )
    for first, second in bvh_overlap_pair_blocks(bvh, bvh, include_touching=True):
        keep = first < second
        first = first[keep]
        second = second[keep]
        if first.size == 0:
            continue
        status = _classify_segments(
            starts[first], stops[first], starts[second], stops[second], mode
        )
        gap = second - first
        adjacent = (gap == 1) | (gap == corner_count - 1)
        allowed = (status == SegmentIntersectionStatus.DISJOINT) | (
            adjacent & (status == SegmentIntersectionStatus.ENDPOINT_CONTACT)
        )
        unresolved = status == SegmentIntersectionStatus.UNCERTAIN
        polygon = first // corner_count
        np.add.at(intersecting, polygon[~allowed & ~unresolved], 1)
        np.add.at(uncertain, polygon[unresolved], 1)
    return intersecting, uncertain


def _extreme_turn(points: np.ndarray, mode: PredicateMode, /) -> PredicateResult:
    """Turn at the lexicographically smallest vertex of ``(polygons, n, 2)`` loops.

    That vertex is extreme, so for a simple loop its turn is the orientation.
    """

    corner_count = points.shape[1]
    order = np.lexsort((points[..., 1], points[..., 0]), axis=-1)[:, 0]
    rows = np.arange(points.shape[0])
    return orient2d(
        points[rows, (order - 1) % corner_count],
        points[rows, order],
        points[rows, (order + 1) % corner_count],
        mode=mode,
    )


def polygon_simplicity_2d(
    vertices: Any, /, *, mode: PredicateMode
) -> PolygonSimplicityResult:
    """Certify that closed vertex loops ``(..., n, 2)`` bound simple polygons.

    A loop is simple when non-adjacent edges are disjoint and adjacent edges
    meet only at their shared vertex. Candidate edge pairs are streamed
    completely from a BVH over exact edge boxes, partitioned by polygon.
    Host-only (``FILTERED`` or ``EXACT``).
    """

    _require_host_mode(mode)
    array = np.asarray(vertices)
    if array.ndim < 2 or array.shape[-2] < 3:
        raise ValueError("Polygon vertices must have shape (..., n >= 3, 2).")
    (flat,), _ = _host_points((array,), 2)
    if not np.all(np.isfinite(flat)):
        raise ValueError("Polygon vertices must be finite.")
    leading = array.shape[:-2]
    points = flat.reshape((-1, array.shape[-2], 2))
    if points.shape[0] == 0:
        empty = np.zeros(leading, dtype=np.int64)
        return PolygonSimplicityResult(
            empty.astype(np.int8),
            empty.astype(np.int8),
            empty,
            empty.copy(),
            mode,
        )
    intersecting, uncertain = _edge_pair_evidence(points, mode)
    status = np.where(
        intersecting > 0,
        PolygonSimplicityStatus.SELF_INTERSECTING,
        np.where(
            uncertain > 0,
            PolygonSimplicityStatus.UNCERTAIN,
            PolygonSimplicityStatus.SIMPLE,
        ),
    ).astype(np.int8)
    turn = _extreme_turn(points, mode)
    orientation = np.where(
        (status == PolygonSimplicityStatus.SIMPLE) & turn.certain,
        turn.signs,
        np.int8(PredicateSign.UNCERTAIN),
    ).astype(np.int8)
    return PolygonSimplicityResult(
        status.reshape(leading),
        orientation.reshape(leading),
        intersecting.reshape(leading),
        uncertain.reshape(leading),
        mode,
    )


__all__ = [
    "PolygonSimplicityResult",
    "PolygonSimplicityStatus",
    "PredicateMode",
    "PredicateResult",
    "PredicateSign",
    "SegmentIntersectionResult",
    "SegmentIntersectionStatus",
    "incircle",
    "insphere",
    "orient2d",
    "orient3d",
    "polygon_simplicity_2d",
    "resolve_host_predicate_mode",
    "segment_intersections_2d",
]
