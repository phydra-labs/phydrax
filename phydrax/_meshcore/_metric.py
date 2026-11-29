#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Riemannian metric tensor kernels, MetricSource, and MetricRelocationSearch."""

from __future__ import annotations

import ctypes
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction
from math import lcm
from typing import final, NamedTuple

import numpy as np

from .._validation import finite_real_scalar
from ._runtime import (
    _F64,
    _flag_array,
    _I32,
    _I64,
    _int32_argument,
    _load_library,
    _native_integer_array,
    _P,
    _raise_for_call,
    _real_array,
    _tet_mesh_pointer,
    _tet_mesh_uint64,
    _U64,
    register_signatures,
)


class _MetricAdapt2DBoxRequest(ctypes.Structure):
    _fields_ = (
        ("vertex_count", _I64),
        ("points", _P),
        ("scalar_metrics", _P),
        ("vertex_ids", _P),
        ("fixed_vertices", _P),
        ("cell_count", _I64),
        ("cells", _P),
        ("cell_ids", _P),
        ("edge_count", _I64),
        ("edges", _P),
        ("edge_classes", _P),
        ("protected_edges", _P),
        ("next_vertex_id", _U64),
        ("next_cell_id", _U64),
        ("lower", _F64),
    )


class _MetricAdapt2DOutput(ctypes.Structure):
    _fields_ = (
        ("points", _P),
        ("vertex_ids", _P),
        ("scalar_metrics", _P),
        ("stencil_offsets", _P),
        ("stencil_rows", _P),
        ("stencil_weights", _P),
        ("cells", _P),
        ("cell_ids", _P),
        ("ancestry_offsets", _P),
        ("ancestry_ids", _P),
        ("edge_relation_sources", _P),
        ("edge_relation_targets", _P),
        ("edge_relation_kinds", _P),
        ("measurements", _P),
    )


def _metric_tensors(value: np.ndarray, name: str, /) -> np.ndarray:
    array = np.ascontiguousarray(value, dtype=np.float64)
    if array.ndim != 3 or array.shape[1:] != (3, 3):
        raise ValueError(f"{name} must have shape (n, 3, 3).")
    return array


def _metric_rows(value: np.ndarray, name: str, width: int, /) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iu":
        raise TypeError(f"{name} must be an integer array.")
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} must have shape (n, {width}).")
    return np.ascontiguousarray(array, dtype=np.int64)


def _metric_point_bank(
    points: np.ndarray, metrics: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    coordinates = np.ascontiguousarray(points, dtype=np.float64)
    tensors = _metric_tensors(metrics, "metrics")
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("points must have shape (n, 3).")
    if tensors.shape[0] != coordinates.shape[0]:
        raise ValueError("metrics must have one tensor per point.")
    return coordinates, tensors


def metric_logarithms(metrics: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """``log M`` of ``(n, 3, 3)`` metrics and whether each tensor is a metric.

    A tensor whose eigenvalues are not all positive has no logarithm: its row
    is zero and its flag is false.
    """
    tensors = _metric_tensors(metrics, "metrics")
    logarithms = np.empty_like(tensors)
    valid = np.empty((tensors.shape[0],), dtype=np.int8)
    status = _load_library()["phx_mc_metric_logarithms"](
        tensors.shape[0], tensors.ctypes.data, logarithms.ctypes.data, valid.ctypes.data
    )
    _raise_for_call(status, "metric_logarithms")
    return logarithms, valid.astype(np.bool_)


def metric_interpolations(
    offsets: np.ndarray,
    support: np.ndarray,
    weights: np.ndarray,
    source_metrics: np.ndarray,
    source_logarithms: np.ndarray | None,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Log-Euclidean means ``exp(sum_k w_k log M_k)`` over source supports.

    Row ``r`` averages the source rows ``support[offsets[r]:offsets[r + 1]]``
    with the weights at the same positions, summed in that order. A support
    whose tensors are all equal returns its first tensor unchanged, once that
    tensor is a metric. ``source_logarithms`` are the logarithms of
    ``source_metrics``, or ``None`` to evaluate them per row; supplied
    logarithms are taken as those of the bank, whose tensors are then not
    examined again. The flag of a row is false, and the row zero, when a
    support tensor has no logarithm (it is not a metric) or the mean is not
    finite.
    """
    sources = _metric_tensors(source_metrics, "source_metrics")
    row_offsets = np.ascontiguousarray(offsets, dtype=np.int64)
    rows = np.ascontiguousarray(support, dtype=np.int64)
    coefficients = np.ascontiguousarray(weights, dtype=np.float64)
    if row_offsets.ndim != 1 or row_offsets.shape[0] == 0:
        raise ValueError("offsets must have shape (rows + 1,).")
    if rows.shape != coefficients.shape or rows.shape != (int(row_offsets[-1]),):
        raise ValueError("support and weights must have one entry per offset position.")
    logarithms = None
    if source_logarithms is not None:
        logarithms = _metric_tensors(source_logarithms, "source_logarithms")
        if logarithms.shape != sources.shape:
            raise ValueError("source_logarithms must match source_metrics.")
    count = row_offsets.shape[0] - 1
    metrics = np.empty((count, 3, 3), dtype=np.float64)
    valid = np.empty((count,), dtype=np.int8)
    status = _load_library()["phx_mc_metric_interpolate"](
        count,
        row_offsets.ctypes.data,
        rows.ctypes.data,
        coefficients.ctypes.data,
        sources.shape[0],
        sources.ctypes.data,
        None if logarithms is None else logarithms.ctypes.data,
        metrics.ctypes.data,
        valid.ctypes.data,
    )
    _raise_for_call(status, "metric_interpolations")
    return metrics, valid.astype(np.bool_)


def metric_lengths(
    points: np.ndarray, metrics: np.ndarray, edges: np.ndarray, /
) -> np.ndarray:
    """Riemannian lengths of ``(n, 2)`` edges of point rows.

    The log-mean ``(l_p - l_q) / log(l_p / l_q)`` of the two endpoint lengths
    ``sqrt(d^T M d)`` (Alauzet 2010), and their arithmetic mean when they
    agree within ``1e-6``. NaN where an endpoint tensor gives a negative form.
    """
    coordinates, tensors = _metric_point_bank(points, metrics)
    rows = _metric_rows(edges, "edges", 2)
    lengths = np.empty((rows.shape[0],), dtype=np.float64)
    status = _load_library()["phx_mc_metric_lengths"](
        rows.shape[0],
        rows.ctypes.data,
        coordinates.shape[0],
        coordinates.ctypes.data,
        tensors.ctypes.data,
        lengths.ctypes.data,
    )
    _raise_for_call(status, "metric_lengths")
    return lengths


def metric_grade_physical(
    initial: np.ndarray,
    edges: np.ndarray,
    steps: np.ndarray,
    bounds: tuple[float, float, float] | None = None,
    /,
) -> tuple[np.ndarray, int, int, int, bool, float]:
    """Grade scalar sizes or coordinate eigenvalues with physical growth.

    Return the graded bank, equivalent nonstale pops, successful relaxations,
    changed rows, bounds admission, and the diagonal directed-edge residual.
    """
    values = np.ascontiguousarray(initial, dtype=np.float64)
    if (bounds is None and values.ndim != 1) or (
        bounds is not None and (values.ndim != 2 or values.shape[1] not in (2, 3))
    ):
        raise ValueError("Expected scalar sizes or a (rows, axes) diagonal metric bank.")
    axes = 1 if bounds is None else values.shape[1]
    rows = _metric_rows(edges, "edges", 2)
    increments = np.ascontiguousarray(steps, dtype=np.float64)
    if increments.shape != (rows.shape[0],):
        raise ValueError("steps must contain one increment per edge.")
    limits = None if bounds is None else (_F64 * 3)(*bounds)
    graded = np.empty_like(values)
    stats = (_I64 * 4)()
    violation = _F64()
    status = _load_library()["phx_mc_metric_grade_physical"](
        values.shape[0],
        axes,
        values.ctypes.data,
        rows.shape[0],
        rows.ctypes.data,
        increments.ctypes.data,
        limits,
        graded.ctypes.data,
        stats,
        ctypes.byref(violation),
    )
    _raise_for_call(status, "metric_grade_physical")
    return graded, stats[0], stats[1], stats[2], bool(stats[3]), violation.value


@final
@dataclass(frozen=True, slots=True)
class MetricAdapt2DBoxResult:
    """Native whole-rectangle 2D scalar metric adaptation result.

    ``outcome`` is 1 when adapted and 2 when every source edge already lies in
    the strict unit band (declined requests return ``None`` from
    :func:`metric_adapt_2d_box`).
    """

    outcome: int
    points: np.ndarray
    vertex_ids: np.ndarray
    scalar_metrics: np.ndarray
    stencil_offsets: np.ndarray
    stencil_rows: np.ndarray
    stencil_weights: np.ndarray
    cells: np.ndarray
    cell_ids: np.ndarray
    ancestry_offsets: np.ndarray
    ancestry_ids: np.ndarray
    edge_relation_sources: np.ndarray
    edge_relation_targets: np.ndarray
    edge_relation_kinds: np.ndarray
    measured_edges: int
    minimum_metric_length: float
    maximum_metric_length: float
    unit_fraction: float
    minimum_metric_quality: float


def metric_adapt_2d_box(
    points: np.ndarray,
    scalar_metrics: np.ndarray,
    vertex_ids: np.ndarray,
    fixed_vertices: np.ndarray,
    cells: np.ndarray,
    cell_ids: np.ndarray,
    edges: np.ndarray,
    edge_classes: np.ndarray,
    protected_edges: np.ndarray,
    /,
    *,
    next_vertex_id: int,
    next_cell_id: int,
    lower: float,
) -> MetricAdapt2DBoxResult | None:
    """Run whole-rectangle 2D scalar metric adaptation in meshcore."""
    pts = _real_array(points, "points")
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (vertices, 2).")
    nv = pts.shape[0]
    scalars = _real_array(scalar_metrics, "scalar_metrics")
    if scalars.shape != (nv,):
        raise ValueError("scalar_metrics must have shape (vertices,).")
    vids = _native_integer_array(vertex_ids, "vertex_ids", np.dtype(np.uint64))
    if vids.shape != (nv,):
        raise ValueError("vertex_ids must have shape (vertices,).")
    fixed = _flag_array(fixed_vertices, "fixed_vertices", np.dtype(np.int8))
    if fixed.shape != (nv,):
        raise ValueError("fixed_vertices must have shape (vertices,).")
    tris = _native_integer_array(cells, "cells", np.dtype(np.int64))
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError("cells must have shape (cells, 3).")
    nc = tris.shape[0]
    cids = _native_integer_array(cell_ids, "cell_ids", np.dtype(np.uint64))
    if cids.shape != (nc,):
        raise ValueError("cell_ids must have shape (cells,).")
    edge_rows = _native_integer_array(edges, "edges", np.dtype(np.int64))
    if edge_rows.ndim != 2 or edge_rows.shape[1] != 2:
        raise ValueError("edges must have shape (edges, 2).")
    ne = edge_rows.shape[0]
    eclasses = _native_integer_array(edge_classes, "edge_classes", np.dtype(np.int64))
    if eclasses.shape != (ne,):
        raise ValueError("edge_classes must have shape (edges,).")
    eprot = _flag_array(protected_edges, "protected_edges", np.dtype(np.int8))
    if eprot.shape != (ne,):
        raise ValueError("protected_edges must have shape (edges,).")
    next_vid = _tet_mesh_uint64(next_vertex_id, "next_vertex_id")
    next_cid = _tet_mesh_uint64(next_cell_id, "next_cell_id")
    lower_val = finite_real_scalar(lower, "lower")
    request = _MetricAdapt2DBoxRequest(
        vertex_count=nv,
        points=_tet_mesh_pointer(pts),
        scalar_metrics=_tet_mesh_pointer(scalars),
        vertex_ids=_tet_mesh_pointer(vids),
        fixed_vertices=_tet_mesh_pointer(fixed),
        cell_count=nc,
        cells=_tet_mesh_pointer(tris),
        cell_ids=_tet_mesh_pointer(cids),
        edge_count=ne,
        edges=_tet_mesh_pointer(edge_rows),
        edge_classes=_tet_mesh_pointer(eclasses),
        protected_edges=_tet_mesh_pointer(eprot),
        next_vertex_id=next_vid,
        next_cell_id=next_cid,
        lower=lower_val,
    )
    library = _load_library()
    outcome = _I32()
    handle = ctypes.c_void_p()
    try:
        status = library["phx_mc_metric_adapt_2d_box"](
            ctypes.byref(request), ctypes.addressof(outcome), ctypes.addressof(handle)
        )
        _raise_for_call(status, "metric_adapt_2d_box")
        if outcome.value == 0 or not handle.value:
            return None
        sizes = np.empty((6,), dtype=np.int64)
        _raise_for_call(
            library["phx_mc_metric_adapt_2d_sizes"](handle, sizes.ctypes.data),
            "metric_adapt_2d_sizes",
        )
        v_n, st_n, c_n, anc_n, er_n, measured_edges = (int(x) for x in sizes)
        out_points = np.empty((v_n, 2), dtype=np.float64)
        out_vids = np.empty((v_n,), dtype=np.uint64)
        out_scalars = np.empty((v_n,), dtype=np.float64)
        out_st_off = np.empty((v_n + 1 if v_n else 0,), dtype=np.int64)
        out_st_rows = np.empty((st_n,), dtype=np.int32)
        out_st_weights = np.empty((st_n,), dtype=np.float64)
        out_cells = np.empty((c_n, 3), dtype=np.int32)
        out_cids = np.empty((c_n,), dtype=np.uint64)
        out_anc_off = np.empty((c_n + 1 if c_n else 0,), dtype=np.int64)
        out_anc_ids = np.empty((anc_n,), dtype=np.uint64)
        out_er_src = np.empty((er_n, 2), dtype=np.uint64)
        out_er_tgt = np.empty((er_n, 2), dtype=np.uint64)
        out_er_kind = np.empty((er_n,), dtype=np.int32)
        measurements = np.empty((4,), dtype=np.float64)
        banks = _MetricAdapt2DOutput(
            points=_tet_mesh_pointer(out_points),
            vertex_ids=_tet_mesh_pointer(out_vids),
            scalar_metrics=_tet_mesh_pointer(out_scalars),
            stencil_offsets=_tet_mesh_pointer(out_st_off),
            stencil_rows=_tet_mesh_pointer(out_st_rows),
            stencil_weights=_tet_mesh_pointer(out_st_weights),
            cells=_tet_mesh_pointer(out_cells),
            cell_ids=_tet_mesh_pointer(out_cids),
            ancestry_offsets=_tet_mesh_pointer(out_anc_off),
            ancestry_ids=_tet_mesh_pointer(out_anc_ids),
            edge_relation_sources=_tet_mesh_pointer(out_er_src),
            edge_relation_targets=_tet_mesh_pointer(out_er_tgt),
            edge_relation_kinds=_tet_mesh_pointer(out_er_kind),
            measurements=measurements.ctypes.data,
        )
        _raise_for_call(
            library["phx_mc_metric_adapt_2d_export"](handle, ctypes.byref(banks)),
            "metric_adapt_2d_export",
        )
        return MetricAdapt2DBoxResult(
            outcome=int(outcome.value),
            points=out_points,
            vertex_ids=out_vids,
            scalar_metrics=out_scalars,
            stencil_offsets=out_st_off,
            stencil_rows=out_st_rows,
            stencil_weights=out_st_weights,
            cells=out_cells,
            cell_ids=out_cids,
            ancestry_offsets=out_anc_off,
            ancestry_ids=out_anc_ids,
            edge_relation_sources=out_er_src,
            edge_relation_targets=out_er_tgt,
            edge_relation_kinds=out_er_kind,
            measured_edges=measured_edges,
            minimum_metric_length=float(measurements[0]),
            maximum_metric_length=float(measurements[1]),
            unit_fraction=float(measurements[2]),
            minimum_metric_quality=float(measurements[3]),
        )
    finally:
        if handle.value:
            library["phx_mc_metric_adapt_2d_free"](handle)


def metric_band_quanta(lengths: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Quanta by which each length leaves the band ``[1/sqrt(2), sqrt(2)]``.

    ``(above, below)`` as float arrays of the shape of ``lengths``: the
    violation ``|log(length / band edge)|`` in quanta of ``2**-10`` rounded
    up, at least one for a length outside the band and zero inside it. A zero
    or infinite length has an infinite count. A NaN length was not measured
    and has no count: both are NaN.
    """
    values = np.ascontiguousarray(lengths, dtype=np.float64)
    above = np.empty_like(values)
    below = np.empty_like(values)
    status = _load_library()["phx_mc_metric_band_quanta"](
        values.size, values.ctypes.data, above.ctypes.data, below.ctypes.data
    )
    _raise_for_call(status, "metric_band_quanta")
    return above, below


def metric_relative_determinants(corners: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Determinants and relative determinants of ``(n, 4, 3)`` cell corners.

    ``det(p1 - p0, p2 - p0, p3 - p0)``, and its magnitude over the largest
    product of the three edge lengths at a corner (zero when either is not
    finite or the product vanishes). The evaluated determinant is within
    ``50 * 2**-53`` times that product of the exact one.
    """
    values = np.ascontiguousarray(corners, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (4, 3):
        raise ValueError("corners must have shape (n, 4, 3).")
    determinants = np.empty((values.shape[0],), dtype=np.float64)
    relative = np.empty((values.shape[0],), dtype=np.float64)
    status = _load_library()["phx_mc_metric_relative_determinants"](
        values.shape[0],
        values.ctypes.data,
        determinants.ctypes.data,
        relative.ctypes.data,
    )
    _raise_for_call(status, "metric_relative_determinants")
    return determinants, relative


def metric_tetra_quality(
    points: np.ndarray, metrics: np.ndarray, cells: np.ndarray, /
) -> np.ndarray:
    """Metric mean-ratio quality of ``(n, 4)`` cells of point rows.

    ``12 (3 V)^(2/3) / sum l^2`` with the six metric edge lengths ``l`` and
    the volume ``V`` in the log-Euclidean barycentric cell metric, whose
    determinant is ``exp(mean_k log det M_k)``. Zero unless the metric volume
    and the sum are both positive; NaN when both are infinite.
    """
    coordinates, tensors = _metric_point_bank(points, metrics)
    rows = _metric_rows(cells, "cells", 4)
    quality = np.empty((rows.shape[0],), dtype=np.float64)
    status = _load_library()["phx_mc_metric_tetra_quality"](
        rows.shape[0],
        rows.ctypes.data,
        coordinates.shape[0],
        coordinates.ctypes.data,
        tensors.ctypes.data,
        quality.ctypes.data,
    )
    _raise_for_call(status, "metric_tetra_quality")
    return quality


def metric_tetra_quality_min(
    points: np.ndarray,
    metrics: np.ndarray,
    cells: np.ndarray,
    /,
    *,
    parallelism: int,
) -> float:
    """Minimum exact-order native metric quality, NaN for any nonfinite row."""
    coordinates, tensors = _metric_point_bank(points, metrics)
    rows = _metric_rows(cells, "cells", 4)
    workers = _int32_argument(parallelism, "parallelism")
    minimum = _F64()
    status = _load_library()["phx_mc_metric_tetra_quality_min"](
        rows.shape[0],
        rows.ctypes.data,
        coordinates.shape[0],
        coordinates.ctypes.data,
        tensors.ctypes.data,
        workers,
        ctypes.addressof(minimum),
    )
    _raise_for_call(status, "metric_tetra_quality_min")
    return minimum.value


def metric_tensor_properties(tensors: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Whether ``(n, 3, 3)`` tensors are symmetric and positive definite.

    The gate of a metric field. With ``lambda`` the eigenvalues of the
    symmetric part ``(M + M^T) / 2`` and ``tol = 64 eps max |lambda|``, a
    tensor is symmetric when ``max |M - M^T| <= tol`` and positive definite
    when it is symmetric and ``min lambda > tol``. Neither holds for a
    non-finite entry. A deterministic kernel verdict: the same on every
    platform.
    """
    values = _metric_tensors(tensors, "tensors")
    symmetric = np.empty((values.shape[0],), dtype=np.int8)
    positive_definite = np.empty((values.shape[0],), dtype=np.int8)
    status = _load_library()["phx_mc_metric_tensor_properties"](
        values.shape[0],
        values.ctypes.data,
        symmetric.ctypes.data,
        positive_definite.ctypes.data,
    )
    _raise_for_call(status, "metric_tensor_properties")
    return symmetric.astype(np.bool_), positive_definite.astype(np.bool_)


def metric_congruence_defects(
    linear: np.ndarray, metrics: np.ndarray, references: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Defects of the congruences ``A^T M A = R`` of ``(n, 3, 3)`` arrays.

    The form in which a metric ``M`` at the image of a linear map ``A`` agrees
    with the metric ``R`` at its source. Returns the infinity norms of
    ``A^T M A - R`` and, as their scale, the larger of the infinity norms of
    ``A^T M A`` and ``R``. Deterministic kernel values: the same bits on
    every platform.
    """
    maps = _metric_tensors(linear, "linear")
    tensors = _metric_tensors(metrics, "metrics")
    sources = _metric_tensors(references, "references")
    if tensors.shape != maps.shape or sources.shape != maps.shape:
        raise ValueError("linear, metrics and references must have the same shape.")
    errors = np.empty((maps.shape[0],), dtype=np.float64)
    scales = np.empty((maps.shape[0],), dtype=np.float64)
    status = _load_library()["phx_mc_metric_congruence_defects"](
        maps.shape[0],
        maps.ctypes.data,
        tensors.ctypes.data,
        sources.ctypes.data,
        errors.ctypes.data,
        scales.ctypes.data,
    )
    _raise_for_call(status, "metric_congruence_defects")
    return errors, scales


def metric_midpoints(
    first_points: np.ndarray,
    second_points: np.ndarray,
    first_metrics: np.ndarray,
    second_metrics: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Metric midpoints of ``n`` segments: parameters ``(n,)`` and points ``(n, 3)``.

    The parameter ``t`` of the point at half the metric length of the segment
    when the size varies geometrically between the metrics at its ends,
    ``log1p((r - 1) / 2) / log1p(r - 1)`` with ``r`` the ratio of the end
    lengths, and the point ``first + t (second - first)``. ``t`` is ``1/2``
    for equal end lengths and where an end length is not positive and finite.
    A deterministic kernel value: the same bits on every platform.
    """
    first = np.ascontiguousarray(first_points, dtype=np.float64)
    second = np.ascontiguousarray(second_points, dtype=np.float64)
    if first.ndim != 2 or first.shape[1] != 3 or second.shape != first.shape:
        raise ValueError("first_points and second_points must both have shape (n, 3).")
    first_tensors = _metric_tensors(first_metrics, "first_metrics")
    second_tensors = _metric_tensors(second_metrics, "second_metrics")
    if (
        first_tensors.shape[0] != first.shape[0]
        or second_tensors.shape != first_tensors.shape
    ):
        raise ValueError("Metrics must have one tensor per segment end.")
    parameters = np.empty((first.shape[0],), dtype=np.float64)
    points = np.empty_like(first)
    status = _load_library()["phx_mc_metric_midpoints"](
        first.shape[0],
        first.ctypes.data,
        second.ctypes.data,
        first_tensors.ctypes.data,
        second_tensors.ctypes.data,
        parameters.ctypes.data,
        points.ctypes.data,
    )
    _raise_for_call(status, "metric_midpoints")
    return parameters, points


def metric_survivor_goals(
    points: np.ndarray, metrics: np.ndarray, corners: np.ndarray | None, /
) -> tuple[np.ndarray, np.ndarray]:
    """The three goals of a collapse survivor, in the order they are tried.

    ``points`` hold the survivor, the removed vertex and then the merged
    link; ``metrics`` the ``(2, 3, 3)`` tensors of the first two. The goals
    ``(3, 3)`` are the metric midpoint of the collapsed edge, the point
    halfway to it, and the center of the smallest ball that holds the link in
    the log-Euclidean mean of the two tensors (it minimizes the longest
    survivor spoke). With ``corners`` (two or three points) each goal is
    projected onto their affine hull, the survivor's carrier. The flags
    ``(3,)`` are false, with a zero goal, where a goal does not exist: no link
    vertex, a tensor that is not positive definite, or a value that is not
    finite. Deterministic kernel values: the same bits on every platform.
    """
    coordinates = np.ascontiguousarray(points, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or coordinates.shape[0] < 2:
        raise ValueError("points must have shape (n, 3) with n >= 2.")
    tensors = _metric_tensors(metrics, "metrics")
    if tensors.shape[0] != 2:
        raise ValueError(
            "metrics must hold the tensors of the survivor and the removed vertex."
        )
    hull = None
    if corners is not None:
        hull = np.ascontiguousarray(corners, dtype=np.float64)
        if hull.ndim != 2 or hull.shape[1] != 3 or hull.shape[0] not in (2, 3):
            raise ValueError("corners must have shape (2, 3) or (3, 3).")
    goals = np.empty((3, 3), dtype=np.float64)
    valid = np.empty((3,), dtype=np.int8)
    status = _load_library()["phx_mc_metric_survivor_goals"](
        coordinates.shape[0],
        coordinates.ctypes.data,
        tensors.ctypes.data,
        0 if hull is None else hull.shape[0],
        None if hull is None else hull.ctypes.data,
        goals.ctypes.data,
        valid.ctypes.data,
    )
    _raise_for_call(status, "metric_survivor_goals")
    return goals, valid.astype(np.bool_)


def metric_hull_frame(corners: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
    """Orthonormal basis and projector of the affine hull of 2 or 3 corners.

    The basis ``(rank, 3)`` spans the edges from the first corner
    (Gram-Schmidt in corner order; dependent edges add no row) and the
    ``(3, 3)`` projector is the orthogonal projector onto it. Deterministic
    kernel values: the same bits on every platform.
    """
    hull = np.ascontiguousarray(corners, dtype=np.float64)
    if hull.ndim != 2 or hull.shape[1] != 3 or hull.shape[0] not in (2, 3):
        raise ValueError("corners must have shape (2, 3) or (3, 3).")
    basis = np.empty((2, 3), dtype=np.float64)
    projector = np.empty((3, 3), dtype=np.float64)
    rank = _I32(0)
    status = _load_library()["phx_mc_metric_hull_frame"](
        hull.shape[0],
        hull.ctypes.data,
        basis.ctypes.data,
        projector.ctypes.data,
        ctypes.byref(rank),
    )
    _raise_for_call(status, "metric_hull_frame")
    return basis[: rank.value].copy(), projector


def metric_project_goals(
    goals: np.ndarray, origin: np.ndarray, projector: np.ndarray, /
) -> np.ndarray:
    """``origin + projector (goal - origin)`` for ``(n, 3)`` goals.

    Each coordinate is a fixed-order sum of three products: the same bits on
    every platform.
    """
    rows = np.ascontiguousarray(goals, dtype=np.float64)
    start = np.ascontiguousarray(origin, dtype=np.float64)
    matrix = np.ascontiguousarray(projector, dtype=np.float64)
    if (
        rows.ndim != 2
        or rows.shape[1] != 3
        or start.shape != (3,)
        or matrix.shape != (3, 3)
    ):
        raise ValueError(
            "goals, origin and projector must have shapes (n, 3), (3,), (3, 3)."
        )
    projected = np.empty_like(rows)
    status = _load_library()["phx_mc_metric_project_goals"](
        rows.shape[0],
        rows.ctypes.data,
        start.ctypes.data,
        matrix.ctypes.data,
        projected.ctypes.data,
    )
    _raise_for_call(status, "metric_project_goals")
    return projected


def metric_relocation_pulls(
    points: np.ndarray,
    metric: np.ndarray,
    lengths: np.ndarray,
    measured: np.ndarray,
    /,
    *,
    deep: bool,
    interior: bool,
    basis: np.ndarray,
    projector: np.ndarray | None,
    jacobian: np.ndarray | None,
) -> np.ndarray:
    """Pulls ``(p, 3)`` of a relocation: displacements of the first point.

    ``points`` hold a vertex and then its ``n`` neighbors, ``metric`` the
    tensor at the vertex, ``lengths`` the metric lengths of its spokes and
    ``measured`` which of them count. A spoke is outside when it is measured
    and its length is outside the band. The pulls, in order:

    - with ``jacobian`` (derivatives of the spoke lengths along the rows of
      ``basis``, shape ``(len(basis), n)``), for a deep search with an outside
      spoke: the least-squares step that moves every measured spoke to the
      band, then the gradient direction of each outside spoke;
    - the spring forces of the outside spokes and their mean over all spokes
      (forces first for a deep search, the mean first otherwise);
    - for a deep search with an outside spoke: each outside force without its
      part along every band normal it pushes across the band, then, for an
      ``interior`` vertex, its part along each cross product of two normals.
      Forces and normals are projected by ``projector`` when it is given.

    A pull that is not finite is left out. Deterministic kernel values: the
    same bits on every platform.
    """
    coordinates = np.ascontiguousarray(points, dtype=np.float64)
    tensor = np.ascontiguousarray(metric, dtype=np.float64)
    spokes = np.ascontiguousarray(lengths, dtype=np.float64)
    counted = np.ascontiguousarray(measured, dtype=np.int8)
    count = spokes.shape[0]
    if (
        coordinates.shape != (count + 1, 3)
        or count < 1
        or tensor.shape != (3, 3)
        or spokes.ndim != 1
        or counted.shape != (count,)
    ):
        raise ValueError(
            "points, metric, lengths and measured must have shapes (n + 1, 3), "
            "(3, 3), (n,), (n,) with n >= 1."
        )
    frame = np.ascontiguousarray(basis, dtype=np.float64)
    if frame.ndim != 2 or frame.shape[1] != 3 or frame.shape[0] > 3:
        raise ValueError("basis must have shape (k, 3) with k <= 3.")
    matrix = None
    if projector is not None:
        matrix = np.ascontiguousarray(projector, dtype=np.float64)
        if matrix.shape != (3, 3):
            raise ValueError("projector must have shape (3, 3).")
    derivatives = None
    if jacobian is not None:
        derivatives = np.ascontiguousarray(jacobian, dtype=np.float64)
        if derivatives.shape != (frame.shape[0], count) or frame.shape[0] == 0:
            raise ValueError("jacobian must have shape (len(basis), n) with a basis.")
    # Rows the kernel can write if every measured spoke is outside the band:
    # gradient pulls, forces and mean, tangents.
    active = int(np.count_nonzero(counted))
    capacity = active + 1
    if derivatives is not None:
        capacity += active + 1
    if deep:
        capacity += active * (active + (active * (active - 1) // 2 if interior else 0))
    pulls = np.empty((capacity, 3), dtype=np.float64)
    written = _I64(0)
    status = _load_library()["phx_mc_metric_relocation_pulls"](
        count,
        coordinates.ctypes.data,
        tensor.ctypes.data,
        spokes.ctypes.data,
        counted.ctypes.data,
        int(deep),
        int(interior),
        frame.shape[0],
        frame.ctypes.data,
        None if matrix is None else matrix.ctypes.data,
        None if derivatives is None else derivatives.ctypes.data,
        capacity,
        pulls.ctypes.data,
        ctypes.byref(written),
    )
    _raise_for_call(status, "metric_relocation_pulls")
    return pulls[: written.value].copy()


class MetricCarrierOrder(IntEnum):
    """Order in which the dyadic resolutions of one goal are tried."""

    COARSE_FIRST = 0
    FINE_FIRST = 1
    COARSE_THEN_FINE = 2


class MetricCarrier(NamedTuple):
    """One exact carrier: ``sum_i weights[i] / 2**bits * X[rows[i]]``."""

    rows: tuple[int, ...]
    """Distinct source point rows, ascending."""
    weights: tuple[int, ...]
    """Positive integers that sum to ``2**bits``."""
    bits: int
    point: np.ndarray
    """The correctly rounded binary64 image of the exact point."""
    exact: bool
    """Whether the image is the exact point itself."""


class MetricPositionVerdict(IntEnum):
    """Verdict of one position of a collapse survivor, in the order decided."""

    ADMITTED = 0
    COINCIDENT = 1
    """The position is the other end of a spoke."""
    NOT_DECREASING = 2
    """The band violations do not strictly decrease."""
    NOT_ORIENTED = 3
    """A cell is not positively oriented or is under the determinant floor."""
    NO_QUALITY = 4
    """A cell quality is not positive and finite."""
    UNMEASURED = 5
    """A length is not a positive finite number."""
    OUTSIDE_DOMAIN = 6
    """A cell coordinate is outside the exact predicate domain."""


class MetricSearchEnd(IntEnum):
    """How a search of survivor moves ended."""

    EXHAUSTED = 0
    IN_BAND = 1
    """The last move leaves no spoke above the band."""
    GOAL_NOT_FINITE = 2
    """A goal is not a finite point; the moves before it stand."""
    UNMEASURED = 3
    """The last entry is not a move: its verdict is ``UNMEASURED``."""
    OUTSIDE_DOMAIN = 4
    """The last entry is not a move: its verdict is ``OUTSIDE_DOMAIN``."""


class MetricCollapseStar(NamedTuple):
    """The star of an edge collapse; row 0 is the survivor."""

    points: np.ndarray
    """``(n, 3)`` coordinates."""
    metrics: np.ndarray
    """``(n, 3, 3)`` tensors."""
    spokes: np.ndarray
    """Star row (not 0) of the other end of each measured survivor spoke."""
    before_lengths: np.ndarray
    """Metric lengths of the measured edges the collapse removes."""
    cells: np.ndarray
    """``(m, 4)`` star rows of the survivor's cells after the collapse."""
    determinant_floor: float
    """A cell is oriented only above this relative determinant."""


class MetricSurvivorMove(NamedTuple):
    """A carrier of the source a collapse survivor may move to."""

    goal: int
    rows: tuple[int, ...]
    """Distinct source point rows, ascending."""
    weights: tuple[int, ...]
    """Positive integers that sum to ``2**bits``."""
    bits: int
    point: np.ndarray
    metric: np.ndarray
    """``(3, 3)`` log-Euclidean mean of the source tensors over ``rows``."""
    quality: float
    """Smallest cell quality of the star at the move."""
    lengths: np.ndarray
    """Metric lengths of the survivor's spokes at the move."""


def _collapse_star_arrays(
    star: MetricCollapseStar, least: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    points = np.ascontiguousarray(star.points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < least:
        raise ValueError(f"star points must have shape (n, 3) with n >= {least}.")
    metrics = _metric_tensors(star.metrics, "star metrics")
    if metrics.shape[0] != points.shape[0]:
        raise ValueError("star metrics must hold one tensor per point.")
    spokes = np.ascontiguousarray(star.spokes, dtype=np.int64)
    before = np.ascontiguousarray(star.before_lengths, dtype=np.float64)
    if spokes.ndim != 1 or before.ndim != 1:
        raise ValueError("star spokes and lengths must be one-dimensional.")
    cells = _metric_rows(star.cells, "star cells", 4)
    if cells.shape[0] == 0:
        raise ValueError("A collapse star has at least one cell.")
    return points, metrics, spokes, before, cells


def metric_collapse_positions(
    star: MetricCollapseStar, positions: np.ndarray, metrics: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Verdicts of positions ``(p, 3)`` of a collapse survivor with tensors ``(p, 3, 3)``.

    A position replaces row 0 of the star. Returns the int32
    :class:`MetricPositionVerdict` of each, the smallest cell quality of an
    admitted one and its spoke lengths ``(p, s)`` (zero for a coincident
    one). A position is admitted when the violations of its spokes are
    strictly smaller than those of the lengths before (quanta above the band
    largest first, a proper prefix smaller, then those below it), every cell
    is positive by the exact orientation predicate and above the determinant
    floor, and every cell quality is positive. The same verdicts and values
    on every platform.
    """
    points, tensors, spokes, before, cells = _collapse_star_arrays(star, 1)
    candidates = np.ascontiguousarray(positions, dtype=np.float64)
    if candidates.ndim != 2 or candidates.shape[1] != 3:
        raise ValueError("positions must have shape (p, 3).")
    candidate_metrics = _metric_tensors(metrics, "metrics")
    if candidate_metrics.shape[0] != candidates.shape[0]:
        raise ValueError("metrics must hold one tensor per position.")
    verdicts = np.empty((candidates.shape[0],), dtype=np.int32)
    qualities = np.empty((candidates.shape[0],), dtype=np.float64)
    lengths = np.empty((candidates.shape[0], spokes.shape[0]), dtype=np.float64)
    status = _load_library()["phx_mc_metric_collapse_positions"](
        points.shape[0],
        points.ctypes.data,
        tensors.ctypes.data,
        spokes.shape[0],
        spokes.ctypes.data,
        before.shape[0],
        before.ctypes.data,
        cells.shape[0],
        cells.ctypes.data,
        star.determinant_floor,
        candidates.shape[0],
        candidates.ctypes.data,
        candidate_metrics.ctypes.data,
        verdicts.ctypes.data,
        qualities.ctypes.data,
        lengths.ctypes.data,
    )
    _raise_for_call(status, "metric_collapse_positions")
    return verdicts, qualities, lengths


def _simplex_arrays(
    simplices: Sequence[tuple[tuple[int, ...], bool]], /
) -> tuple[np.ndarray, np.ndarray]:
    """Three point rows per edge or triangle (unused -1) and its declared flag."""
    simplex_rows = np.full((len(simplices), 3), -1, dtype=np.int64)
    declared = np.zeros((len(simplices),), dtype=np.int8)
    for index, (vertices, is_declared) in enumerate(simplices):
        simplex_rows[index, : len(vertices)] = vertices
        declared[index] = is_declared
    return simplex_rows, declared


# Three goals at the 53 resolutions of a carrier.
_SURVIVOR_MOVE_CAPACITY = 159


@final
class MetricSource:
    """Exact tetrahedral source of a metric adaptation (owned native handle).

    A carrier of a floating-point goal is an exact combination of source
    points with dyadic weights whose binary64 image is closer to the goal than
    the current point. The search is integer arithmetic over the exact
    points, so its result is the same on every platform.
    """

    __slots__ = ("_handle", "_library", "_searches")

    def __init__(
        self,
        points: np.ndarray,
        exact_points: Sequence[Sequence[Fraction]],
        cells: np.ndarray,
        metrics: np.ndarray,
        logarithms: np.ndarray,
        /,
    ) -> None:
        """``points`` are the binary64 roundings of ``exact_points``, ``cells``
        four point rows per cell in the order cells are searched, and
        ``metrics`` and ``logarithms`` the ``(n, 3, 3)`` tensors of the points
        and their logarithms."""
        self._handle = ctypes.c_void_p()
        self._library = _load_library()
        self._searches: weakref.WeakSet[MetricRelocationSearch] = weakref.WeakSet()
        coordinates = np.ascontiguousarray(points, dtype=np.float64)
        if coordinates.ndim != 2 or coordinates.shape[1] != 3:
            raise ValueError("points must have shape (n, 3).")
        rows = _metric_rows(cells, "cells", 4)
        if len(exact_points) != coordinates.shape[0] or any(
            len(point) != 3 for point in exact_points
        ):
            raise ValueError("exact_points must hold three rationals per point.")
        tensors = _metric_tensors(metrics, "metrics")
        tensor_logarithms = _metric_tensors(logarithms, "logarithms")
        if (
            tensors.shape[0] != coordinates.shape[0]
            or tensor_logarithms.shape != tensors.shape
        ):
            raise ValueError("metrics and logarithms must hold one tensor per point.")
        # One common denominator: point p is numerators[p] / denominator.
        denominator = lcm(
            *(value.denominator for point in exact_points for value in point)
        )
        integers = [
            value.numerator * (denominator // value.denominator)
            for point in exact_points
            for value in point
        ]
        integers.append(denominator)
        lengths = [(abs(value).bit_length() + 31) // 32 for value in integers]
        offsets = np.zeros((len(integers) + 1,), dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        words = np.frombuffer(
            b"".join(
                abs(value).to_bytes(4 * length, "little")
                for value, length in zip(integers, lengths, strict=True)
            ),
            dtype="<u4",
        )
        signs = np.asarray(
            [-1 if value < 0 else 1 for value in integers[:-1]], dtype=np.int8
        )
        status = self._library["phx_mc_metric_source_create"](
            coordinates.shape[0],
            coordinates.ctypes.data,
            words.ctypes.data,
            offsets.ctypes.data,
            signs.ctypes.data,
            rows.shape[0],
            rows.ctypes.data,
            tensors.ctypes.data,
            tensor_logarithms.ctypes.data,
            ctypes.byref(self._handle),
        )
        _raise_for_call(status, "MetricSource")

    def carriers(
        self,
        target: np.ndarray,
        current: np.ndarray,
        simplices: Sequence[tuple[tuple[int, ...], bool]] | None,
        order: MetricCarrierOrder,
        limit: int,
        /,
        *,
        cell: int | None = None,
    ) -> tuple[MetricCarrier, ...]:
        """Carriers of ``target`` closer to it than ``current``, at most ``limit``.

        With ``simplices`` ``None`` the target is located in the first cell
        that holds it (in ``cell`` alone when given) and is its own goal.
        Otherwise each simplex is an edge or a triangle (point rows) with
        whether it is a declared exact face; the goal is the rounded
        orthogonal projection on the first simplex that holds it, and a
        carrier there must be exact unless the simplex is declared. At
        ``2**-bits`` the partial sums of the barycentric weights are rounded
        half to even; ``order`` walks the resolutions from the coarsest that
        can resolve the move to 53 bits, or back.
        """
        if not self._handle.value:
            raise RuntimeError("The metric source is closed.")
        goal = np.ascontiguousarray(target, dtype=np.float64)
        start = np.ascontiguousarray(current, dtype=np.float64)
        if goal.shape != (3,) or start.shape != (3,):
            raise ValueError("target and current must have shape (3,).")
        # Only edges and triangles are projected on; a located route with
        # none of them has no carrier (and is not a search of the cells).
        usable = (
            []
            if simplices is None
            else [entry for entry in simplices if len(entry[0]) in (2, 3)]
        )
        if simplices is not None and not usable:
            return ()
        simplex_rows, declared = _simplex_arrays(usable)
        room = max(limit, 0)
        rows = np.empty((room, 4), dtype=np.int64)
        weights = np.empty((room, 4), dtype=np.int64)
        bits = np.empty((room,), dtype=np.int32)
        points = np.empty((room, 3), dtype=np.float64)
        exact = np.empty((room,), dtype=np.int8)
        found = _I64(0)
        status = self._library["phx_mc_metric_source_carriers"](
            self._handle,
            goal.ctypes.data,
            start.ctypes.data,
            -1 if cell is None or simplices is not None else cell,
            simplex_rows.shape[0],
            simplex_rows.ctypes.data,
            declared.ctypes.data,
            int(order),
            room,
            rows.ctypes.data,
            weights.ctypes.data,
            bits.ctypes.data,
            points.ctypes.data,
            exact.ctypes.data,
            ctypes.byref(found),
        )
        _raise_for_call(status, "MetricSource.carriers")
        carriers = []
        for index in range(found.value):
            used = int(np.count_nonzero(rows[index] >= 0))
            carriers.append(
                MetricCarrier(
                    tuple(rows[index, :used].tolist()),
                    tuple(weights[index, :used].tolist()),
                    int(bits[index]),
                    points[index].copy(),
                    bool(exact[index]),
                )
            )
        return tuple(carriers)

    def survivor_moves(
        self,
        star: MetricCollapseStar,
        simplices: Sequence[tuple[tuple[int, ...], bool]] | None,
        every_resolution: bool,
        /,
    ) -> tuple[tuple[MetricSurvivorMove, ...], MetricSearchEnd]:
        """Moves of the survivor of ``star`` to carriers of the source, in order.

        Row 1 of the star is the removed vertex and the merged link follows.
        The three goals of :func:`metric_survivor_goals` are tried in order,
        projected onto the hull of the first simplex when ``simplices`` (edges
        or triangles, as for :meth:`carriers`) are given. The carriers of a
        goal are searched coarse first from the survivor: all of them with
        ``every_resolution``, the coarsest only without. A carrier at the
        survivor or the removed vertex, or without a tensor, is skipped; the
        others are evaluated as positions (:func:`metric_collapse_positions`)
        and the admitted ones returned. The search ends as the returned
        :class:`MetricSearchEnd` states; for its last two values the last
        entry is not a move but the carrier whose verdict the caller reports.
        """
        if not self._handle.value:
            raise RuntimeError("The metric source is closed.")
        points, tensors, spokes, before, cells = _collapse_star_arrays(star, 2)
        simplex_rows, declared = _simplex_arrays(() if simplices is None else simplices)
        room = _SURVIVOR_MOVE_CAPACITY
        goals = np.empty((room,), dtype=np.int32)
        rows = np.empty((room, 4), dtype=np.int64)
        weights = np.empty((room, 4), dtype=np.int64)
        bits = np.empty((room,), dtype=np.int32)
        carrier_points = np.empty((room, 3), dtype=np.float64)
        carrier_metrics = np.empty((room, 3, 3), dtype=np.float64)
        qualities = np.empty((room,), dtype=np.float64)
        lengths = np.empty((room, spokes.shape[0]), dtype=np.float64)
        found = _I64(0)
        end = _I32(0)
        status = self._library["phx_mc_metric_source_survivor_moves"](
            self._handle,
            points.shape[0],
            points.ctypes.data,
            tensors.ctypes.data,
            spokes.shape[0],
            spokes.ctypes.data,
            before.shape[0],
            before.ctypes.data,
            cells.shape[0],
            cells.ctypes.data,
            star.determinant_floor,
            simplex_rows.shape[0],
            simplex_rows.ctypes.data,
            declared.ctypes.data,
            int(every_resolution),
            room,
            goals.ctypes.data,
            rows.ctypes.data,
            weights.ctypes.data,
            bits.ctypes.data,
            carrier_points.ctypes.data,
            carrier_metrics.ctypes.data,
            qualities.ctypes.data,
            lengths.ctypes.data,
            ctypes.byref(found),
            ctypes.byref(end),
        )
        _raise_for_call(status, "MetricSource.survivor_moves")
        moves = []
        for index in range(found.value):
            used = int(np.count_nonzero(rows[index] >= 0))
            moves.append(
                MetricSurvivorMove(
                    int(goals[index]),
                    tuple(rows[index, :used].tolist()),
                    tuple(weights[index, :used].tolist()),
                    int(bits[index]),
                    carrier_points[index].copy(),
                    carrier_metrics[index].copy(),
                    float(qualities[index]),
                    lengths[index].copy(),
                )
            )
        return tuple(moves), MetricSearchEnd(end.value)

    def relocation_search(
        self,
        star: MetricRelocationStar,
        pulls: np.ndarray,
        frame: tuple[np.ndarray, np.ndarray] | None,
        simplices: Sequence[tuple[tuple[int, ...], bool]] | None,
        /,
        *,
        deep: bool,
        refine: bool,
        band_only: bool,
        constant_field: bool,
    ) -> MetricRelocationSearch:
        """The candidate positions of one relocated vertex, as a sequence.

        ``pulls`` are ``(p, 3)`` displacements; ``frame`` the origin and the
        ``(3, 3)`` projector of the vertex's carrier hull, or ``None``;
        ``simplices`` the carrier's edges or triangles as for
        :meth:`carriers`, or ``None`` for a vertex that moves in the source
        cells. See :class:`MetricRelocationSearch`.
        """
        if not self._handle.value:
            raise RuntimeError("The metric source is closed.")
        search = MetricRelocationSearch(
            self,
            star,
            pulls,
            frame,
            simplices,
            deep=deep,
            refine=refine,
            band_only=band_only,
            constant_field=constant_field,
        )
        self._searches.add(search)
        return search

    def close(self) -> None:
        # A search reads this source: it ends first.
        for search in tuple(self._searches):
            search.close()
        if self._handle.value:
            self._library["phx_mc_metric_source_free"](self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        # A constructor that raised before the handle existed leaves nothing
        # to free; interpreter shutdown may already have unloaded the library.
        searches = getattr(self, "_searches", None)
        if searches is not None:
            for search in tuple(searches):
                try:
                    search.close()
                except BaseException:
                    pass
        handle = getattr(self, "_handle", None)
        library = getattr(self, "_library", None)
        if library is not None and handle is not None and handle.value:
            self._handle = ctypes.c_void_p()
            try:
                library["phx_mc_metric_source_free"](handle)
            except BaseException:
                pass


class MetricRelocationEnd(IntEnum):
    """What a call of :meth:`MetricRelocationSearch.next` returned."""

    GROUP = 0
    """The candidates of one goal, at least one."""
    EXHAUSTED = 1
    """No goal is left."""
    UNMEASURED_GOAL = 2
    """A goal whose screen met a spoke without a finite length."""
    UNMEASURED_CARRIER = 3
    """A carrier whose evaluation met one."""
    NO_TENSOR = 4
    """A carrier whose tensor could not be interpolated."""


class MetricRelocationStar(NamedTuple):
    """The star of a relocated vertex.

    Row 0 of ``points`` and ``metrics`` is the vertex and rows 1.. are its
    neighbors; spoke ``j`` runs from row 0 to row ``j + 1``.
    """

    points: np.ndarray
    metrics: np.ndarray
    measured: np.ndarray
    """Per spoke, whether its length counts toward the band violations."""
    before_lengths: np.ndarray
    """Per spoke, its metric length now."""
    before_quality: float
    """Smallest cell quality now."""
    cells: np.ndarray
    """``(k, 4)`` star rows of the cells."""
    determinant_floor: float
    improvement: float


class MetricRelocationCandidate(NamedTuple):
    """A carrier of the source a relocated vertex may move to."""

    rows: tuple[int, ...]
    """Distinct source point rows, ascending; empty for a reported goal."""
    weights: tuple[int, ...]
    """Positive integers that sum to ``2**bits``."""
    bits: int
    point: np.ndarray
    metric: np.ndarray
    """``(3, 3)`` log-Euclidean mean of the source tensors over ``rows``."""
    quality: float
    """Smallest cell quality of the star with the vertex at the carrier."""
    lengths: np.ndarray
    """Metric lengths of the vertex's spokes at the carrier."""


# The carriers of one goal: at most the 53 resolutions and one more.
_RELOCATION_GROUP_CAPACITY = 54


@final
class MetricRelocationSearch:
    """Candidate positions of one relocated vertex (owned native handle).

    Each pull ``p`` gives the goals ``x + 2**-s p`` for ``s = 0, 1, ...``
    until the goal is the vertex ``x`` itself (``s <= 5`` unless the search
    is deep). A goal is projected onto the carrier hull when the vertex has a
    frame; one seen before is passed over. A goal is screened in binary64
    (in a constant field by the full evaluation with the vertex's own tensor,
    otherwise by the determinants of the star) and, when kept, replaced by
    exact carriers of the source: the coarsest; for a deep search the
    coarsest and the finest; for a refining search the finest and, after
    every goal, the remaining resolutions of the kept goals in order. A
    carrier is a candidate when no neighbor lies at it, the band violations
    of its measured spokes do not increase (and decrease when the search is
    band-only), every cell keeps a positive determinant above the floor and,
    with unchanged violations, the smallest cell quality improves by more
    than the improvement.

    :meth:`next` returns the candidates of the next goal that has any, in the
    order of its carriers. The sequence does not depend on how the calls are
    spaced and is the same on every platform. The search reads its source,
    which closes it when it closes.
    """

    __slots__ = ("__weakref__", "_handle", "_library", "_source", "_spokes")

    def __init__(
        self,
        source: MetricSource,
        star: MetricRelocationStar,
        pulls: np.ndarray,
        frame: tuple[np.ndarray, np.ndarray] | None,
        simplices: Sequence[tuple[tuple[int, ...], bool]] | None,
        /,
        *,
        deep: bool,
        refine: bool,
        band_only: bool,
        constant_field: bool,
    ) -> None:
        self._handle = ctypes.c_void_p()
        self._library = source._library
        self._source = source
        points = np.ascontiguousarray(star.points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape[0] < 2:
            raise ValueError("star points must have shape (n, 3) with n >= 2.")
        metrics = _metric_tensors(star.metrics, "star metrics")
        if metrics.shape[0] != points.shape[0]:
            raise ValueError("star metrics must hold one tensor per point.")
        self._spokes = points.shape[0] - 1
        measured = np.ascontiguousarray(star.measured, dtype=np.int8)
        before = np.ascontiguousarray(star.before_lengths, dtype=np.float64)
        if measured.shape != (self._spokes,) or before.shape != (self._spokes,):
            raise ValueError("A relocation star holds one flag and one length per spoke.")
        cells = _metric_rows(star.cells, "star cells", 4)
        if cells.shape[0] == 0:
            raise ValueError("A relocation star has at least one cell.")
        directions = np.ascontiguousarray(pulls, dtype=np.float64)
        if directions.ndim != 2 or directions.shape[1] != 3:
            raise ValueError("pulls must have shape (p, 3).")
        origin = projector = None
        if frame is not None:
            origin = np.ascontiguousarray(frame[0], dtype=np.float64)
            projector = np.ascontiguousarray(frame[1], dtype=np.float64)
            if origin.shape != (3,) or projector.shape != (3, 3):
                raise ValueError("A frame is an origin (3,) and a projector (3, 3).")
        simplex_rows, declared = _simplex_arrays(() if simplices is None else simplices)
        status = self._library["phx_mc_metric_relocation_create"](
            source._handle,
            points.shape[0],
            points.ctypes.data,
            metrics.ctypes.data,
            measured.ctypes.data,
            before.ctypes.data,
            star.before_quality,
            cells.shape[0],
            cells.ctypes.data,
            star.determinant_floor,
            star.improvement,
            directions.shape[0],
            directions.ctypes.data,
            None if origin is None else origin.ctypes.data,
            None if projector is None else projector.ctypes.data,
            simplex_rows.shape[0],
            simplex_rows.ctypes.data,
            declared.ctypes.data,
            int(deep) | int(refine) << 1 | int(band_only) << 2 | int(constant_field) << 3,
            ctypes.byref(self._handle),
        )
        _raise_for_call(status, "MetricRelocationSearch")

    def next(
        self,
    ) -> tuple[tuple[MetricRelocationCandidate, ...], MetricRelocationEnd]:
        """The candidates of the next goal that has any, and how the call ended.

        For the three failures of :class:`MetricRelocationEnd` the one entry
        is the goal or the carrier that cannot be decided, for the caller to
        report.
        """
        if not self._handle.value:
            raise RuntimeError("The relocation search is closed.")
        room = _RELOCATION_GROUP_CAPACITY
        rows = np.empty((room, 4), dtype=np.int64)
        weights = np.empty((room, 4), dtype=np.int64)
        bits = np.empty((room,), dtype=np.int32)
        points = np.empty((room, 3), dtype=np.float64)
        metrics = np.empty((room, 3, 3), dtype=np.float64)
        qualities = np.empty((room,), dtype=np.float64)
        lengths = np.zeros((room, self._spokes), dtype=np.float64)
        found = _I64(0)
        end = _I32(0)
        status = self._library["phx_mc_metric_relocation_next"](
            self._handle,
            room,
            rows.ctypes.data,
            weights.ctypes.data,
            bits.ctypes.data,
            points.ctypes.data,
            metrics.ctypes.data,
            qualities.ctypes.data,
            lengths.ctypes.data,
            ctypes.byref(found),
            ctypes.byref(end),
        )
        _raise_for_call(status, "MetricRelocationSearch.next")
        group = []
        for index in range(found.value):
            used = int(np.count_nonzero(rows[index] >= 0))
            group.append(
                MetricRelocationCandidate(
                    tuple(rows[index, :used].tolist()),
                    tuple(weights[index, :used].tolist()),
                    int(bits[index]),
                    points[index].copy(),
                    metrics[index].copy(),
                    float(qualities[index]),
                    lengths[index].copy(),
                )
            )
        return tuple(group), MetricRelocationEnd(end.value)

    def close(self) -> None:
        if self._handle.value:
            self._library["phx_mc_metric_relocation_free"](self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        # A constructor that raised before the handle existed leaves nothing
        # to free; interpreter shutdown may already have unloaded the library.
        handle = getattr(self, "_handle", None)
        library = getattr(self, "_library", None)
        if library is not None and handle is not None and handle.value:
            self._handle = ctypes.c_void_p()
            try:
                library["phx_mc_metric_relocation_free"](handle)
            except BaseException:
                pass


register_signatures(
    {
        "phx_mc_metric_adapt_2d_box": (
            _I32,
            (ctypes.POINTER(_MetricAdapt2DBoxRequest), _P, _P),
        ),
        "phx_mc_metric_adapt_2d_sizes": (_I32, (_P, _P)),
        "phx_mc_metric_adapt_2d_export": (
            _I32,
            (_P, ctypes.POINTER(_MetricAdapt2DOutput)),
        ),
        "phx_mc_metric_adapt_2d_free": (None, (_P,)),
        "phx_mc_metric_logarithms": (_I32, (_I64, _P, _P, _P)),
        "phx_mc_metric_interpolate": (_I32, (_I64, _P, _P, _P, _I64, _P, _P, _P, _P)),
        "phx_mc_metric_lengths": (_I32, (_I64, _P, _I64, _P, _P, _P)),
        "phx_mc_metric_grade_physical": (
            _I32,
            (_I64, _I32, _P, _I64, _P, _P, _P, _P, _P, _P),
        ),
        "phx_mc_metric_band_quanta": (_I32, (_I64, _P, _P, _P)),
        "phx_mc_metric_relative_determinants": (_I32, (_I64, _P, _P, _P)),
        "phx_mc_metric_tetra_quality": (_I32, (_I64, _P, _I64, _P, _P, _P)),
        "phx_mc_metric_tetra_quality_min": (_I32, (_I64, _P, _I64, _P, _P, _I32, _P)),
        "phx_mc_metric_midpoints": (_I32, (_I64, _P, _P, _P, _P, _P, _P)),
        "phx_mc_metric_survivor_goals": (_I32, (_I64, _P, _P, _I32, _P, _P, _P)),
        "phx_mc_metric_tensor_properties": (_I32, (_I64, _P, _P, _P)),
        "phx_mc_metric_congruence_defects": (_I32, (_I64, _P, _P, _P, _P, _P)),
        "phx_mc_metric_hull_frame": (_I32, (_I32, _P, _P, _P, ctypes.POINTER(_I32))),
        "phx_mc_metric_project_goals": (_I32, (_I64, _P, _P, _P, _P)),
        "phx_mc_metric_relocation_pulls": (
            _I32,
            (
                _I64,
                _P,
                _P,
                _P,
                _P,
                _I32,
                _I32,
                _I32,
                _P,
                _P,
                _P,
                _I64,
                _P,
                ctypes.POINTER(_I64),
            ),
        ),
        "phx_mc_metric_source_create": (
            _I32,
            (_I64, _P, _P, _P, _P, _I64, _P, _P, _P, ctypes.POINTER(ctypes.c_void_p)),
        ),
        "phx_mc_metric_source_free": (None, (_P,)),
        "phx_mc_metric_source_carriers": (
            _I32,
            (
                _P,
                _P,
                _P,
                _I64,
                _I64,
                _P,
                _P,
                _I32,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
                ctypes.POINTER(_I64),
            ),
        ),
        "phx_mc_metric_collapse_positions": (
            _I32,
            (_I64, _P, _P, _I64, _P, _I64, _P, _I64, _P, _F64, _I64, _P, _P, _P, _P, _P),
        ),
        "phx_mc_metric_source_survivor_moves": (
            _I32,
            (
                _P,
                _I64,
                _P,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _I64,
                _P,
                _F64,
                _I64,
                _P,
                _P,
                _I32,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                ctypes.POINTER(_I64),
                ctypes.POINTER(_I32),
            ),
        ),
        "phx_mc_metric_relocation_create": (
            _I32,
            (
                _P,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _F64,
                _I64,
                _P,
                _F64,
                _F64,
                _I64,
                _P,
                _P,
                _P,
                _I64,
                _P,
                _P,
                _I32,
                ctypes.POINTER(_P),
            ),
        ),
        "phx_mc_metric_relocation_free": (None, (_P,)),
        "phx_mc_metric_relocation_next": (
            _I32,
            (
                _P,
                _I64,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                _P,
                ctypes.POINTER(_I64),
                ctypes.POINTER(_I32),
            ),
        ),
    }
)
