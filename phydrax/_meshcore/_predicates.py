#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact/symbolic predicates, quadratic bounds, angle and cell-quality kernels."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from enum import IntEnum
from fractions import Fraction
from math import lcm

import numpy as np

from ._runtime import (
    _batched_points,
    _data_pointer,
    _F64,
    _flag_array,
    _I32,
    _I64,
    _index_array,
    _int32_argument,
    _load_library,
    _native_integer_array,
    _nonnegative_capacity,
    _nonnegative_int32_argument,
    _P,
    _points,
    _raise_for_call,
    _real_array,
    MeshcoreStatus,
    register_signatures,
)


class QuadraticValidityDecision(IntEnum):
    """Per-cell continuous quadratic-map validity decision."""

    VALID = 0
    INVALID = 1
    UNRESOLVED = 2


def simplex_quadratic_bounds(
    q_lower: object,
    q_upper: object,
    barycentric_lower: object,
    barycentric_upper: object,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Return outward Bernstein coefficient bounds for simplex quadratic maps."""

    lower_coefficients = _real_array(q_lower, "q_lower")
    upper_coefficients = _real_array(q_upper, "q_upper")
    if (
        lower_coefficients.ndim != 4
        or upper_coefficients.shape != lower_coefficients.shape
        or lower_coefficients.shape[2] != lower_coefficients.shape[3]
    ):
        raise ValueError("quadratic coefficients must have aligned shape (n, c, m, m).")
    count, components, vertex_count, _ = lower_coefficients.shape
    if not 1 <= components <= 3 or not 2 <= vertex_count <= 4:
        raise ValueError(
            "quadratic maps require 1-3 components and simplex dimension 1-3."
        )
    bary_lower = _real_array(barycentric_lower, "barycentric_lower")
    bary_upper = _real_array(barycentric_upper, "barycentric_upper")
    expected = (count, vertex_count, vertex_count)
    if bary_lower.shape != expected or bary_upper.shape != expected:
        raise ValueError(f"barycentric bounds must have shape {expected}.")
    lower = np.empty((count, components), dtype=np.float64)
    upper = np.empty((count, components), dtype=np.float64)
    library = _load_library()
    status = library["phx_mc_simplex_quadratic_bounds"](
        count,
        vertex_count - 1,
        components,
        lower_coefficients.ctypes.data,
        upper_coefficients.ctypes.data,
        bary_lower.ctypes.data,
        bary_upper.ctypes.data,
        lower.ctypes.data,
        upper.ctypes.data,
    )
    _raise_for_call(status, "simplex_quadratic_bounds")
    return lower, upper


def quadratic_tetrahedron_validity(
    nodes: object,
    derivative_weights: object,
    relative_floor: float,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Certify quadratic tetrahedron validity or return per-cell UNRESOLVED."""

    node_array = _real_array(nodes, "nodes")
    if node_array.ndim != 3 or node_array.shape[1:] != (10, 3):
        raise ValueError("nodes must have shape (n, 10, 3).")
    weight_array = _native_integer_array(
        derivative_weights, "derivative_weights", np.dtype(np.int32)
    )
    if weight_array.shape != (3, 4, 10):
        raise ValueError("derivative_weights must have shape (3, 4, 10).")
    floor = float(relative_floor)
    if not 0.0 <= floor < 1.0:
        raise ValueError("relative_floor must lie in [0, 1).")
    count = node_array.shape[0]
    decisions = np.empty((count,), dtype=np.int32)
    lower = np.empty((count,), dtype=np.float64)
    upper = np.empty((count,), dtype=np.float64)
    library = _load_library()
    status = library["phx_mc_quadratic_tetrahedron_validity"](
        count,
        node_array.ctypes.data,
        weight_array.ctypes.data,
        floor,
        decisions.ctypes.data,
        lower.ctypes.data,
        upper.ctypes.data,
    )
    _raise_for_call(status, "quadratic_tetrahedron_validity")
    return decisions, lower, upper


def _predicate(
    name: str, arrays: tuple[object, ...], width: int, /, ids: object = None
) -> np.ndarray:
    library = _load_library()
    names = tuple(f"point {index}" for index in range(len(arrays)))
    flat, leading = _batched_points(arrays, names, width)
    count = flat[0].shape[0]
    signs = np.zeros((count,), dtype=np.int8)
    pointers = [array.ctypes.data for array in flat]
    if ids is None:
        status = library[name](count, *pointers, signs.ctypes.data)
    else:
        index = _index_array(ids, "ids")
        if index.shape[-1:] != (len(arrays),):
            raise ValueError(f"ids must have shape (..., {len(arrays)}).")
        index_flat = np.ascontiguousarray(
            np.broadcast_to(index, leading + (len(arrays),)).reshape((-1, len(arrays))),
            dtype=np.int64,
        )
        status = library[name](
            count, *pointers, index_flat.ctypes.data, signs.ctypes.data
        )
    _raise_for_call(status, name.removeprefix("phx_mc_"))
    return signs.reshape(leading)


def exact_orient2d(a: object, b: object, c: object, /) -> np.ndarray:
    """Exact ``sign det[b - a, c - a]`` for ``(..., 2)`` arrays (int8 in {-1, 0, 1})."""

    return _predicate("phx_mc_orient2d", (a, b, c), 2)


def exact_orient3d(a: object, b: object, c: object, d: object, /) -> np.ndarray:
    """Exact ``sign det[b - a, c - a, d - a]`` for ``(..., 3)`` arrays."""

    return _predicate("phx_mc_orient3d", (a, b, c, d), 3)


def exact_incircle(a: object, b: object, c: object, d: object, /) -> np.ndarray:
    """Exact in-circle sign: positive when ``d`` is inside the circle of CCW ``(a, b, c)``."""

    return _predicate("phx_mc_incircle", (a, b, c, d), 2)


def exact_insphere(
    a: object, b: object, c: object, d: object, e: object, /
) -> np.ndarray:
    """Exact in-sphere sign: positive when ``e`` is inside the sphere of positive ``(a..d)``."""

    return _predicate("phx_mc_insphere", (a, b, c, d, e), 3)


def symbolic_orient2d(a: object, b: object, c: object, ids: object, /) -> np.ndarray:
    """Index-ordered Simulation-of-Simplicity ``orient2d``; never zero for distinct ids."""

    return _predicate("phx_mc_orient2d_sos", (a, b, c), 2, ids)


def symbolic_orient3d(
    a: object, b: object, c: object, d: object, ids: object, /
) -> np.ndarray:
    """Index-ordered Simulation-of-Simplicity ``orient3d``; never zero for distinct ids."""

    return _predicate("phx_mc_orient3d_sos", (a, b, c, d), 3, ids)


def symbolic_incircle(
    a: object, b: object, c: object, d: object, ids: object, /
) -> np.ndarray:
    """Lifted-perturbation ``incircle``; zero only for four collinear points."""

    return _predicate("phx_mc_incircle_sos", (a, b, c, d), 2, ids)


def symbolic_insphere(
    a: object, b: object, c: object, d: object, e: object, ids: object, /
) -> np.ndarray:
    """Lifted-perturbation ``insphere``; zero only for five coplanar points."""

    return _predicate("phx_mc_insphere_sos", (a, b, c, d, e), 3, ids)


def _tetrahedral_mesh(points: object, cells: object, /) -> tuple[np.ndarray, np.ndarray]:
    point_array = np.ascontiguousarray(_points(points, "points", 3), dtype=np.float64)
    cell_array = _native_integer_array(cells, "cells", np.dtype(np.int32))
    if cell_array.ndim != 2 or cell_array.shape[1] != 4:
        raise ValueError("cells must have shape (m, 4).")
    if point_array.shape[0] > np.iinfo(np.int32).max:
        raise OverflowError("points exceed native int32 vertex indices.")
    return point_array, cell_array


def validity_coordinates(values: object, /) -> np.ndarray:
    """Which values ``tetrahedra_validity`` decides exactly (elementwise mask).

    A cell's coordinates and the floor must be zero or of magnitude in
    [2**-60, 2**60], so that the degree-eight validity margin is free of
    overflow and underflow.
    """
    magnitudes = np.abs(np.asarray(values, dtype=np.float64))
    return (magnitudes == 0.0) | ((magnitudes >= 2.0**-60) & (magnitudes <= 2.0**60))


def tetrahedra_positive_orientation(
    points: np.ndarray, cells: np.ndarray, /, *, parallelism: int
) -> bool:
    """Whether every indexed tetrahedron has strictly positive exact orientation."""
    point_array, cell_array = _tetrahedral_mesh(points, cells)
    workers = _int32_argument(parallelism, "parallelism")
    positive = ctypes.c_int8()
    status = _load_library()["phx_mc_tetrahedra_positive_orientation"](
        point_array.shape[0],
        point_array.ctypes.data,
        cell_array.shape[0],
        cell_array.ctypes.data,
        workers,
        ctypes.addressof(positive),
    )
    _raise_for_call(status, "tetrahedra_positive_orientation")
    return bool(positive.value)


def tetrahedra_validity(
    points: object, cells: object, floor: float, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact affine validity of ``(m, 4)`` tetrahedra under a determinant floor.

    Returns ``(valid, lower, upper)``: ``valid`` when the Jacobian determinant
    ``d = det[v1 - v0, v2 - v0, v3 - v0]`` and ``d^2 - floor^2 |v1 - v0|^2
    |v2 - v0|^2 |v3 - v0|^2`` are positive (exact signs), and a rigorous
    binary64 enclosure ``lower <= d <= upper``. Cell coordinates outside
    ``validity_coordinates`` raise ``ValueError``.
    """
    point_array, cell_array = _tetrahedral_mesh(points, cells)
    count = cell_array.shape[0]
    valid = np.zeros((count,), dtype=np.int8)
    lower = np.zeros((count,), dtype=np.float64)
    upper = np.zeros((count,), dtype=np.float64)
    status = _load_library()["phx_mc_tetrahedra_validity"](
        point_array.shape[0],
        point_array.ctypes.data,
        count,
        cell_array.ctypes.data,
        float(floor),
        valid.ctypes.data,
        lower.ctypes.data,
        upper.ctypes.data,
    )
    _raise_for_call(status, "tetrahedra_validity")
    return valid.astype(np.bool_), lower, upper


def cell_map_validity(
    domain: str,
    basis: Sequence[Sequence[tuple[tuple[int, int, int], int]]],
    denominator_log2: int,
    kind: str,
    significands: object,
    exponents: object,
    sparse_exponent: int,
    routes: object,
    floor: float,
    /,
    *,
    parallelism: int,
    wide: tuple[object, object, object] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact root validity proof of dof-linear polynomial cell maps in 3D.

    ``basis`` lists each dof's integer terms ``(exponent, numerator)`` of the
    basis ``numerator / 2**denominator_log2 * xi**exponent``; the coordinate
    bank is the exact dyadic ``significands * 2**exponents`` of shape
    ``(rows, 3)``. At ``sparse_exponent``, a zero significand is unknown;
    a signed ``±(i + 1)`` references row ``i`` of ``wide`` (exponents,
    limb offsets, and little-endian uint64 magnitude limbs). Returns
    ``(decided, status, lower, upper, digests)``: a decided cell's
    ``CellValidityStatus`` value (0 certified, 1 invalid), directed
    determinant endpoints and exact-map digest equal those of the rational
    per-cell proof; undecided cells are left to it.
    """
    significand_array = np.ascontiguousarray(significands, dtype=np.int64)
    exponent_array = np.ascontiguousarray(exponents, dtype=np.int16)
    route_array = np.ascontiguousarray(routes, dtype=np.int64)
    expected_ambient = 2 if domain == "simplex_2d" else 3
    if (
        significand_array.ndim != 2
        or significand_array.shape[1] != expected_ambient
        or exponent_array.shape != significand_array.shape
        or route_array.ndim != 2
        or route_array.shape[1] != len(basis)
    ):
        raise ValueError(
            f"Cell map validity requires (rows, {expected_ambient}) banks and dof routes."
        )
    wide_args: tuple[int, int | None, int | None, int, int | None] = (
        0,
        None,
        None,
        0,
        None,
    )
    if wide is not None:
        wide_exponents = np.ascontiguousarray(wide[0], dtype=np.int16)
        wide_offsets = np.ascontiguousarray(wide[1], dtype=np.int64)
        wide_limbs = np.ascontiguousarray(wide[2], dtype=np.uint64)
        if (
            wide_exponents.ndim != 1
            or wide_offsets.shape != (wide_exponents.size + 1,)
            or wide_limbs.ndim != 1
        ):
            raise ValueError(
                "Cell map validity requires one offset per wide entry and a final offset."
            )
        if wide_exponents.size:
            wide_args = (
                wide_exponents.size,
                wide_exponents.ctypes.data,
                wide_offsets.ctypes.data,
                wide_limbs.size,
                wide_limbs.ctypes.data,
            )
    starts = np.zeros((len(basis) + 1,), dtype=np.int64)
    starts[1:] = np.cumsum([len(terms) for terms in basis])
    term_exponents = np.asarray(
        [exponent for terms in basis for exponent, _ in terms], dtype=np.int32
    ).reshape(-1, 3)
    term_numerators = np.asarray(
        [numerator for terms in basis for _, numerator in terms], dtype=np.int64
    )
    encoded_kind = kind.encode("ascii")
    count = route_array.shape[0]
    decided = np.zeros((count,), dtype=np.int8)
    status = np.zeros((count,), dtype=np.int32)
    lower = np.zeros((count,), dtype=np.float64)
    upper = np.zeros((count,), dtype=np.float64)
    digests = np.zeros((count, 16), dtype=np.uint8)
    result = _load_library()["phx_mc_certify_cell_maps"](
        {"simplex": 0, "box": 1, "prism": 2, "simplex_2d": 3}[domain],
        len(basis),
        starts.ctypes.data,
        term_exponents.ctypes.data,
        term_numerators.ctypes.data,
        int(denominator_log2),
        encoded_kind,
        len(encoded_kind),
        significand_array.shape[0],
        significand_array.ctypes.data,
        exponent_array.ctypes.data,
        int(sparse_exponent),
        *wide_args,
        count,
        route_array.ctypes.data,
        float(floor),
        decided.ctypes.data,
        status.ctypes.data,
        lower.ctypes.data,
        upper.ctypes.data,
        digests.ctypes.data,
        parallelism,
    )
    _raise_for_call(result, "cell_map_validity")
    return decided.astype(np.bool_), status, lower, upper, digests


def common_denominator_rows(
    points: Sequence[Sequence[object]], /
) -> tuple[list[int], int] | None:
    """Integer rows ``X = L x`` of rational points over their least common ``L``.

    Flattened row-major; ``None`` when a coordinate is not rational.
    """
    values: list[Fraction] = []
    for point in points:
        for value in point:
            if not isinstance(value, (Fraction, int)) or isinstance(value, bool):
                return None
            values.append(Fraction(value))
    common = lcm(*(value.denominator for value in values)) if values else 1
    return [value.numerator * (common // value.denominator) for value in values], common


def _angle_map(entry: str, name: str, values: np.ndarray, /) -> np.ndarray:
    arguments = _real_array(values, "values")
    results = np.empty_like(arguments)
    status = _load_library()[entry](
        arguments.size, arguments.ctypes.data, results.ctypes.data
    )
    _raise_for_call(status, name)
    return results


def angle_arcsine(values: np.ndarray, /) -> np.ndarray:
    """``asin`` of values in ``[-1, 1]``, the same binary64 result on every
    platform (within 7 units in the last place); NaN outside the interval.

    The value the native meshers use. It is not correctly rounded and no
    exact decision may rest on it.
    """
    return _angle_map("phx_mc_angle_arcsine", "angle_arcsine", values)


def angle_arccosine(values: np.ndarray, /) -> np.ndarray:
    """``acos`` of values in ``[-1, 1]``, the same binary64 result on every
    platform (within 5 units in the last place); NaN outside the interval."""
    return _angle_map("phx_mc_angle_arccosine", "angle_arccosine", values)


def angle_sine(values: np.ndarray, /) -> np.ndarray:
    """``sin`` of finite values, the same binary64 result on every platform:
    the lower endpoint of the native interval enclosure, at most the true
    value and at most four binary64 values below it; NaN otherwise."""
    return _angle_map("phx_mc_angle_sine", "angle_sine", values)


def angle_cosine(values: np.ndarray, /) -> np.ndarray:
    """``cos`` of finite values, as :func:`angle_sine`."""
    return _angle_map("phx_mc_angle_cosine", "angle_cosine", values)


def angle_between(across: np.ndarray, along: np.ndarray, /) -> np.ndarray:
    """The angle in ``[0, pi]`` of each direction ``(along, across)`` with
    ``across >= 0``: ``atan2(across, along)``, the same binary64 result on
    every platform (within 7 units in the last place).

    Between two vectors these are the length of their cross product and their
    dot product. The quadrant follows the sign of ``along`` exactly; a
    negative ``across`` and a value that is not finite give NaN.
    """
    cross = _real_array(across, "across")
    dot = _real_array(along, "along")
    if cross.shape != dot.shape:
        raise ValueError("across and along must have one shape.")
    results = np.empty_like(cross)
    status = _load_library()["phx_mc_angle_between"](
        cross.size, cross.ctypes.data, dot.ctypes.data, results.ctypes.data
    )
    _raise_for_call(status, "angle_between")
    return results


def angle_arctangent2(ordinates: np.ndarray, abscissas: np.ndarray, /) -> np.ndarray:
    """``atan2(ordinates, abscissas)`` in ``[-pi, pi]``, the same binary64
    result on every platform (within 7 units in the last place).

    :func:`angle_between` of the magnitude of the ordinate, with the
    ordinate's sign. Zeros follow IEEE 754: the result has the sign of the
    ordinate, also of a negative zero, and a zero ordinate gives a zero for an
    abscissa that is positive or ``+0`` and pi for one that is negative or
    ``-0``. A value that is not finite gives NaN.
    """
    first = _real_array(ordinates, "ordinates")
    second = _real_array(abscissas, "abscissas")
    if first.shape != second.shape:
        raise ValueError("ordinates and abscissas must have one shape.")
    results = np.empty_like(first)
    status = _load_library()["phx_mc_angle_arctangent2"](
        first.size, first.ctypes.data, second.ctypes.data, results.ctypes.data
    )
    _raise_for_call(status, "angle_arctangent2")
    return results


def _quality_cells(
    points: np.ndarray, rows: np.ndarray, width: int, /
) -> tuple[np.ndarray, np.ndarray]:
    corners = _real_array(points, "points")
    table = np.ascontiguousarray(rows, dtype=np.int64)
    if corners.ndim != 3 or corners.shape[2] != 3 or corners.shape[1] == 0:
        raise ValueError("points must have shape (cells, corners, 3).")
    if table.ndim != 2 or table.shape[1] != width:
        raise ValueError(f"Corner index rows must have shape (rows, {width}).")
    return corners, table


def quality_dihedral_angles(points: np.ndarray, samples: np.ndarray, /) -> np.ndarray:
    """Dihedral angles ``(cells, samples)`` of ``points`` ``(cells, corners,
    3)`` with the host quality formula's rounded binary64 operations: per
    sample row ``(origin, end, first, second)`` of corner indices, the angle
    about the edge ``(origin, end)`` from the first to the second corner by
    :func:`angle_arctangent2`, plus ``2 pi`` when negative.
    """
    corners, rows = _quality_cells(points, samples, 4)
    angles = np.empty((corners.shape[0], rows.shape[0]), dtype=np.float64)
    status = _load_library()["phx_mc_quality_dihedral_angles"](
        corners.shape[0],
        corners.shape[1],
        corners.ctypes.data,
        rows.shape[0],
        rows.ctypes.data,
        angles.ctypes.data,
    )
    _raise_for_call(status, "quality_dihedral_angles")
    return angles


def quality_solid_corners(
    points: np.ndarray,
    frames: np.ndarray,
    ideal_inverse: np.ndarray,
    ideal_scaled: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Corner measures ``(cells, rows)`` of ``points`` ``(cells, corners, 3)``
    with the host quality formula's rounded binary64 operations: per frame
    row ``(apex, n0, n1, n2)``, the frame determinant, the scaled Jacobian,
    the shape ratio and the condition number against the row's ideal inverse
    ``(3, 3)`` and ideal scaled Jacobian (``phx_mc_quality_solid_corners``).
    """
    corners, rows = _quality_cells(points, frames, 4)
    inverse = np.ascontiguousarray(ideal_inverse, dtype=np.float64)
    scale = np.ascontiguousarray(ideal_scaled, dtype=np.float64)
    if inverse.shape != (rows.shape[0], 3, 3) or scale.shape != (rows.shape[0],):
        raise ValueError("Ideal frames must align with the frame rows.")
    results = tuple(
        np.empty((corners.shape[0], rows.shape[0]), dtype=np.float64) for _ in range(4)
    )
    status = _load_library()["phx_mc_quality_solid_corners"](
        corners.shape[0],
        corners.shape[1],
        corners.ctypes.data,
        rows.shape[0],
        rows.ctypes.data,
        inverse.ctypes.data,
        scale.ctypes.data,
        *(result.ctypes.data for result in results),
    )
    _raise_for_call(status, "quality_solid_corners")
    return results[0], results[1], results[2], results[3]


AMR_STENCIL_FACE = 0
AMR_STENCIL_EDGE = 1
AMR_STENCIL_CORNER = 2


def morton_encode_u64(coords: object, bits_per_axis: int, /) -> np.ndarray:
    """Bit-exact 1D/2D/3D uint64 Morton encoding (``phx_mc_morton_encode_u64``)."""
    raw = _index_array(coords, "coords")
    if raw.ndim != 2 or raw.shape[1] not in (1, 2, 3):
        raise ValueError("coords must have shape (count, dim) with dim in {1, 2, 3}.")
    if raw.dtype.kind == "i" and raw.size and bool(np.any(raw < 0)):
        raise ValueError("coords must be non-negative.")
    u64 = _native_integer_array(raw, "coords", np.dtype(np.uint64))
    dim = u64.shape[1]
    bits = _int32_argument(bits_per_axis, "bits_per_axis")
    if bits < 1 or dim * bits > 63:
        raise ValueError(
            f"bits_per_axis={bits} for dim={dim} must satisfy 1 <= bits and dim * bits <= 63."
        )
    count = u64.shape[0]
    out = np.empty((count,), dtype=np.uint64)
    status = _load_library()["phx_mc_morton_encode_u64"](
        dim,
        bits,
        count,
        _data_pointer(u64),
        _data_pointer(out),
    )
    _raise_for_call(status, "morton_encode_u64")
    return out


def amr_balance_2to1(
    dimension: int,
    maximum_level: int,
    stencil: int,
    root_shape: object,
    periodic_axes: object,
    levels: object,
    coordinates: object,
    /,
    *,
    max_leaves_limit: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Iterative ripple 2:1 balance closure over a quadtree/octree forest."""
    dim = _int32_argument(dimension, "dimension")
    if dim not in (1, 2, 3):
        raise ValueError("dimension must lie in {1, 2, 3}.")
    max_lvl = _nonnegative_int32_argument(maximum_level, "maximum_level")
    st = _int32_argument(stencil, "stencil")
    if st not in (AMR_STENCIL_FACE, AMR_STENCIL_EDGE, AMR_STENCIL_CORNER):
        raise ValueError("stencil must be AMR_STENCIL_FACE, EDGE, or CORNER.")
    shape_arr = _native_integer_array(root_shape, "root_shape", np.dtype(np.int64))
    if shape_arr.shape != (dim,):
        raise ValueError(f"root_shape must have shape ({dim},).")
    periodic_arr = _flag_array(periodic_axes, "periodic_axes", np.dtype(np.uint8))
    if periodic_arr.shape != (dim,):
        raise ValueError(f"periodic_axes must have shape ({dim},).")
    in_levels = _native_integer_array(levels, "levels", np.dtype(np.int64))
    if in_levels.ndim != 1:
        raise ValueError("levels must have shape (count,).")
    in_count = in_levels.shape[0]
    in_coords = _native_integer_array(coordinates, "coordinates", np.dtype(np.int64))
    if in_coords.shape != (in_count, dim):
        raise ValueError(f"coordinates must have shape ({in_count}, {dim}).")
    limit = _nonnegative_capacity(
        max_leaves_limit, "max_leaves_limit", np.iinfo(np.int64).max
    )

    library = _load_library()
    fn = library["phx_mc_amr_balance_2to1"]
    out_count = _I64(0)
    out_refinements = _I64(0)
    capacity = in_count if limit == 0 else min(in_count, limit)
    out_levels = np.empty((capacity,), dtype=np.int64)
    out_coords = np.empty((capacity, dim), dtype=np.int64)
    out_keys = np.empty((capacity,), dtype=np.int64)
    status = fn(
        dim,
        max_lvl,
        st,
        shape_arr.ctypes.data,
        periodic_arr.ctypes.data,
        in_count,
        _data_pointer(in_levels),
        _data_pointer(in_coords),
        limit,
        capacity,
        _data_pointer(out_levels),
        _data_pointer(out_coords),
        _data_pointer(out_keys),
        ctypes.byref(out_count),
        ctypes.byref(out_refinements),
    )
    if (
        status == MeshcoreStatus.CAPACITY_EXCEEDED
        and out_count.value > capacity
        and (limit == 0 or out_count.value <= limit)
    ):
        capacity = int(out_count.value)
        out_levels = np.empty((capacity,), dtype=np.int64)
        out_coords = np.empty((capacity, dim), dtype=np.int64)
        out_keys = np.empty((capacity,), dtype=np.int64)
        status = fn(
            dim,
            max_lvl,
            st,
            shape_arr.ctypes.data,
            periodic_arr.ctypes.data,
            in_count,
            _data_pointer(in_levels),
            _data_pointer(in_coords),
            limit,
            capacity,
            _data_pointer(out_levels),
            _data_pointer(out_coords),
            _data_pointer(out_keys),
            ctypes.byref(out_count),
            ctypes.byref(out_refinements),
        )
    _raise_for_call(status, "amr_balance_2to1")
    n_out = int(out_count.value)
    return (
        out_levels[:n_out],
        out_coords[:n_out],
        out_keys[:n_out],
        int(out_refinements.value),
    )


def points_in_tetrahedra(
    points: object,
    tetrahedra: object,
    /,
    *,
    strict_interior: bool = False,
    parallelism: int | None = None,
) -> np.ndarray:
    """Batched exact orient3d point-in-tetrahedron classification."""
    from .._exact_kernels import exact_kernel_parallelism

    pts = _points(points, "points", 3)
    tets = _real_array(tetrahedra, "tetrahedra")
    if tets.ndim != 3 or tets.shape[1:] != (4, 3):
        raise ValueError("tetrahedra must have shape (count, 4, 3).")
    count = pts.shape[0]
    if tets.shape[0] != count:
        raise ValueError("points and tetrahedra must share the same row count.")
    if not isinstance(strict_interior, bool):
        raise TypeError("strict_interior must be a bool.")
    workers = (
        exact_kernel_parallelism()
        if parallelism is None
        else _int32_argument(parallelism, "parallelism")
    )
    if workers < 1:
        raise ValueError("parallelism must be positive.")
    out = np.empty((count,), dtype=np.int8)
    status = _load_library()["phx_mc_points_in_tetrahedra"](
        count,
        _data_pointer(pts),
        _data_pointer(tets),
        1 if strict_interior else 0,
        workers,
        _data_pointer(out),
    )
    _raise_for_call(status, "points_in_tetrahedra")
    return out.astype(np.bool_)


def _bytes_buffer(data: bytes | bytearray | memoryview, /) -> np.ndarray:
    if isinstance(data, (bytes, bytearray)):
        return np.frombuffer(data, dtype=np.uint8)
    if isinstance(data, memoryview):
        if data.ndim == 1 and data.c_contiguous and data.itemsize == 1:
            return np.frombuffer(data, dtype=np.uint8)
        return np.frombuffer(data.tobytes(), dtype=np.uint8)
    raise TypeError("data must be bytes, bytearray, or memoryview.")


def crc32c(data: bytes | bytearray | memoryview, /, *, init_crc: int = 0) -> int:
    """Reflected Castagnoli CRC-32C (hardware accelerated when available)."""
    if isinstance(init_crc, bool) or not isinstance(init_crc, (int, np.integer)):
        raise TypeError("init_crc must be an integer.")
    seed = int(init_crc)
    if not 0 <= seed <= 0xFFFFFFFF:
        raise ValueError("init_crc must lie in [0, 0xFFFFFFFF].")
    buf = _bytes_buffer(data)
    out_crc = ctypes.c_uint32(0)
    status = _load_library()["phx_mc_crc32c"](
        _data_pointer(buf),
        buf.size,
        ctypes.c_uint32(seed),
        ctypes.byref(out_crc),
    )
    _raise_for_call(status, "crc32c")
    return int(out_crc.value)


def e57_verify_pages(data: bytes | bytearray | memoryview, page_size: int, /) -> int:
    """Verify ASTM E2807 E57 page CRC-32C trailers; return -1 or first bad page."""
    size = _nonnegative_capacity(page_size, "page_size", np.iinfo(np.int64).max)
    if size <= 4:
        raise ValueError("page_size must be greater than 4.")
    buf = _bytes_buffer(data)
    if buf.size % size != 0:
        raise ValueError("data length must be a multiple of page_size.")
    bad_page = _I64(-1)
    status = _load_library()["phx_mc_e57_verify_pages"](
        _data_pointer(buf),
        buf.size,
        size,
        ctypes.byref(bad_page),
    )
    _raise_for_call(status, "e57_verify_pages")
    return int(bad_page.value)


register_signatures(
    {
        "phx_mc_orient2d": (_I32, (_I64, _P, _P, _P, _P)),
        "phx_mc_orient3d": (_I32, (_I64, _P, _P, _P, _P, _P)),
        "phx_mc_tetrahedra_positive_orientation": (_I32, (_I64, _P, _I64, _P, _I32, _P)),
        "phx_mc_incircle": (_I32, (_I64, _P, _P, _P, _P, _P)),
        "phx_mc_insphere": (_I32, (_I64, _P, _P, _P, _P, _P, _P)),
        "phx_mc_orient2d_sos": (_I32, (_I64, _P, _P, _P, _P, _P)),
        "phx_mc_orient3d_sos": (_I32, (_I64, _P, _P, _P, _P, _P, _P)),
        "phx_mc_incircle_sos": (_I32, (_I64, _P, _P, _P, _P, _P, _P)),
        "phx_mc_insphere_sos": (_I32, (_I64, _P, _P, _P, _P, _P, _P, _P)),
        "phx_mc_tetrahedra_validity": (_I32, (_I64, _P, _I64, _P, _F64, _P, _P, _P)),
        "phx_mc_certify_cell_maps": (
            _I32,
            (
                _I32,
                _I64,
                _P,
                _P,
                _P,
                _I32,
                _P,
                _I64,
                _I64,
                _P,
                _P,
                ctypes.c_int16,
                _I64,
                _P,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _F64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _I32,
            ),
        ),
        "phx_mc_simplex_quadratic_bounds": (
            _I32,
            (_I64, _I32, _I32, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_quadratic_tetrahedron_validity": (
            _I32,
            (_I64, _P, _P, _F64, _P, _P, _P),
        ),
        "phx_mc_angle_sine": (_I32, (_I64, _P, _P)),
        "phx_mc_angle_cosine": (_I32, (_I64, _P, _P)),
        "phx_mc_angle_arcsine": (_I32, (_I64, _P, _P)),
        "phx_mc_angle_arccosine": (_I32, (_I64, _P, _P)),
        "phx_mc_angle_between": (_I32, (_I64, _P, _P, _P)),
        "phx_mc_angle_arctangent2": (_I32, (_I64, _P, _P, _P)),
        "phx_mc_quality_dihedral_angles": (_I32, (_I64, _I64, _P, _I64, _P, _P)),
        "phx_mc_quality_solid_corners": (
            _I32,
            (_I64, _I64, _P, _I64, _P, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_bvh_query_nearest_points": (
            _I32,
            (_P, _I64, _P, _I64, _P, _I32, _I32, _I32, _P, _P),
        ),
        "phx_mc_polyhedral_locator_prepare": (
            _I32,
            (_I64, _P, _I64, _P, _I64, _P, _P, _P, _I64, _P),
        ),
        "phx_mc_polyhedral_locator_query": (
            _I32,
            (_P, _P, _I64, _P, _I32, _I32, _P, _P, _P),
        ),
        "phx_mc_polyhedral_locator_free": (None, (_P,)),
        "phx_mc_bvh_exact_triangle_distance_bounds": (
            _I32,
            (_P, _I64, _P, _P, _I32, _I64, _P, _P, _P, _I32, _P, _P, _P, _P),
        ),
        "phx_mc_bvh_sbr_keller_discover": (_I32, (_P, _P)),
        "phx_mc_morton_encode_u64": (_I32, (_I32, _I32, _I64, _P, _P)),
        "phx_mc_amr_balance_2to1": (
            _I32,
            (
                _I32,
                _I32,
                _I32,
                _P,
                _P,
                _I64,
                _P,
                _P,
                _I64,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
            ),
        ),
        "phx_mc_points_in_tetrahedra": (_I32, (_I64, _P, _P, _I32, _I32, _P)),
        "phx_mc_crc32c": (_I32, (_P, _I64, ctypes.c_uint32, _P)),
        "phx_mc_e57_verify_pages": (_I32, (_P, _I64, _I64, _P)),
    }
)
