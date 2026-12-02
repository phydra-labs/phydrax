#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Interval and native C++20 coedge face-gap certification and tolerance evidence."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from math import isfinite
from numbers import Real
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._fingerprint import canonical_fingerprint
from .._meshcore import CadModel, meshcore_available
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..geometry._interval_enclosure import (
    interval_add,
    interval_cos,
    interval_divide,
    interval_multiply,
    interval_sin,
    interval_sqrt,
    interval_square,
    interval_subtract,
    IntervalExtensionError,
    prepare_interval_function,
    PreparedIntervalFunction,
)
from ..geometry.brep._boolean_core import AffinePCurve, PeriodicPCurve
from ..geometry.brep._correspondence import exact_source_lift
from ..geometry.brep._intersection_curve import SurfaceRegion
from ..geometry.brep._model import BRepEntityId, BRepGeometry, BRepModel
from ..geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExactLineCurve,
    ExtrusionSurface,
    LineCurve,
    OffsetCurve,
    ParabolaCurve,
    PlanePatch,
    RevolutionSurface,
    RuledSurface,
    SpherePatch,
    TorusPatch,
)
from ..geometry.brep._placed import PlacedSurface
from ..typing import checked
from ._cad_curves import eval_curve_host
from ._cad_policy import (
    _prepare_declared_tolerances,
    _tolerance_envelope,
    _written_upper_bound,
    CadCodecInvariantError,
    CadExportTolerances,
    ExactFaceGapProofUnsupportedError,
    refuse,
)
from ._report import AdapterLoss


type _DualInterval = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


# ----------------------------------------- shared CadModel + coeff bounds


def entity_model_with_coefficient_bounds(
    surfaces: Sequence[AbstractSurfacePatch],
    curves: Sequence[AbstractCurve],
    /,
) -> tuple[CadModel, np.ndarray, np.ndarray, list[int], list[int]]:
    """Build one native ``CadModel`` with exact outward-rounded coefficient bounds."""
    from ..discretization._exact_algebraic_geometry import coefficient_endpoint
    from ..geometry.brep._native_bundle import (
        _coefficient_sources,
        _computed_coefficient_intervals,
        _issues,
        _NodeBank,
        _ragged,
        _Tables,
        CadBundleSupportError,
    )

    bank = _NodeBank()
    tables = _Tables(np.zeros((1, 3), dtype=np.float64))
    surface_nodes: list[int] = []
    curve_nodes: list[int] = []
    for surface in surfaces:
        snode = bank.node(surface)
        tables.surfaces.append(surface)
        tables.surface_nodes.append(snode)
        tables.surface_orientations.append(1)
        surface_nodes.append(snode)
    for curve in curves:
        cnode = bank.node(curve)
        if curve.ambient_dimension == 3:
            tables.curve_nodes.append(cnode)
            tables.curve_corners.append((0, 0))
            tables.curve_ranges.append((0.0, 1.0))
        curve_nodes.append(cnode)
    found = _issues(bank, [*tables.surface_nodes, *curve_nodes], [])
    if found:
        raise CadBundleSupportError("; ".join(found))
    cad_model = tables.model(bank)
    real_offsets, reals = _ragged(bank.reals, np.float64)
    lower = np.full(reals.shape, -np.inf, dtype=np.float64)
    upper = np.full(reals.shape, np.inf, dtype=np.float64)
    for entity in bank._entities:
        index = bank._memo[id(entity)]
        first, last = int(real_offsets[index]), int(real_offsets[index + 1])
        computed = _computed_coefficient_intervals(bank, entity, index)
        if computed is not None:
            for node, intervals in computed.items():
                node_first = int(real_offsets[node])
                if len(intervals) != int(real_offsets[node + 1]) - node_first:
                    raise ValueError(
                        "CAD exact coefficient count does not match its native node."
                    )
                for offset, (lo, hi) in enumerate(intervals):
                    lower[node_first + offset] = coefficient_endpoint(
                        lo, upper=False, saturate=True
                    )
                    upper[node_first + offset] = coefficient_endpoint(
                        hi, upper=True, saturate=True
                    )
            continue
        exact = _coefficient_sources(entity, reals[first:last])
        if exact is None:
            continue
        if len(exact) != last - first:
            raise ValueError(
                "CAD exact coefficient count does not match its native node."
            )
        for offset, value in enumerate(exact):
            lower[first + offset] = coefficient_endpoint(
                value, upper=False, saturate=True
            )
            upper[first + offset] = coefficient_endpoint(value, upper=True, saturate=True)
    return cad_model, lower, upper, surface_nodes, curve_nodes


# ----------------------------------------- shared interval & dual arithmetic


def _iv_pair(
    result: tuple[np.ndarray | np.generic, np.ndarray | np.generic], /
) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(result[0], dtype=np.float64), np.asarray(
        result[1], dtype=np.float64
    )


def _id_add(a: _DualInterval, b: _DualInterval, /) -> _DualInterval:
    v_lo, v_hi = _iv_pair(interval_add((a[0], a[1]), (b[0], b[1])))
    d_lo, d_hi = _iv_pair(interval_add((a[2], a[3]), (b[2], b[3])))
    return v_lo, v_hi, d_lo, d_hi


def _id_sub(a: _DualInterval, b: _DualInterval, /) -> _DualInterval:
    v_lo, v_hi = _iv_pair(interval_subtract((a[0], a[1]), (b[0], b[1])))
    d_lo, d_hi = _iv_pair(interval_subtract((a[2], a[3]), (b[2], b[3])))
    return v_lo, v_hi, d_lo, d_hi


def _id_mul(a: _DualInterval, b: _DualInterval, /) -> _DualInterval:
    v_lo, v_hi = _iv_pair(interval_multiply((a[0], a[1]), (b[0], b[1])))
    p1 = interval_multiply((a[2], a[3]), (b[0], b[1]))
    p2 = interval_multiply((a[0], a[1]), (b[2], b[3]))
    d_lo, d_hi = _iv_pair(interval_add(p1, p2))
    return v_lo, v_hi, d_lo, d_hi


def _id_scale(a: _DualInterval, s_lo: np.ndarray, s_hi: np.ndarray, /) -> _DualInterval:
    v_lo, v_hi = _iv_pair(interval_multiply((a[0], a[1]), (s_lo, s_hi)))
    d_lo, d_hi = _iv_pair(interval_multiply((a[2], a[3]), (s_lo, s_hi)))
    return v_lo, v_hi, d_lo, d_hi


def _id_div(num: _DualInterval, den: _DualInterval, /) -> _DualInterval:
    v_lo, v_hi = _iv_pair(interval_divide((num[0], num[1]), (den[0], den[1])))
    p1 = interval_multiply((num[2], num[3]), (den[0], den[1]))
    p2 = interval_multiply((num[0], num[1]), (den[2], den[3]))
    top = interval_subtract(p1, p2)
    sq = interval_square((den[0], den[1]))
    d_lo, d_hi = _iv_pair(interval_divide(top, sq))
    return v_lo, v_hi, d_lo, d_hi


def _id_const(value: np.ndarray, /) -> _DualInterval:
    arr = np.asarray(value, dtype=np.float64)
    zeros = np.zeros_like(arr, dtype=np.float64)
    return arr, arr, zeros, zeros


def _id_sin_cos(angle: _DualInterval, /) -> tuple[_DualInterval, _DualInterval]:
    s_lo, s_hi = _iv_pair(interval_sin((angle[0], angle[1])))
    c_lo, c_hi = _iv_pair(interval_cos((angle[0], angle[1])))
    ds_lo, ds_hi = _iv_pair(interval_multiply((c_lo, c_hi), (angle[2], angle[3])))
    dc_lo, dc_hi = _iv_pair(interval_multiply((-s_hi, -s_lo), (angle[2], angle[3])))
    return (s_lo, s_hi, ds_lo, ds_hi), (c_lo, c_hi, dc_lo, dc_hi)


def _id_slice(vec: _DualInterval, idx: int, /) -> _DualInterval:
    return (
        vec[0][:, idx : idx + 1],
        vec[1][:, idx : idx + 1],
        vec[2][:, idx : idx + 1],
        vec[3][:, idx : idx + 1],
    )


def _id_concat(parts: Sequence[_DualInterval], /) -> _DualInterval:
    return (
        np.concatenate([p[0] for p in parts], axis=1),
        np.concatenate([p[1] for p in parts], axis=1),
        np.concatenate([p[2] for p in parts], axis=1),
        np.concatenate([p[3] for p in parts], axis=1),
    )


def _id_dot3(a: _DualInterval, b: _DualInterval, /) -> _DualInterval:
    return _id_add(
        _id_add(
            _id_mul(_id_slice(a, 0), _id_slice(b, 0)),
            _id_mul(_id_slice(a, 1), _id_slice(b, 1)),
        ),
        _id_mul(_id_slice(a, 2), _id_slice(b, 2)),
    )


def _id_cross3(a: _DualInterval, b: _DualInterval, /) -> _DualInterval:
    a0, a1, a2 = _id_slice(a, 0), _id_slice(a, 1), _id_slice(a, 2)
    b0, b1, b2 = _id_slice(b, 0), _id_slice(b, 1), _id_slice(b, 2)
    c0 = _id_sub(_id_mul(a1, b2), _id_mul(a2, b1))
    c1 = _id_sub(_id_mul(a2, b0), _id_mul(a0, b2))
    c2 = _id_sub(_id_mul(a0, b1), _id_mul(a1, b0))
    return _id_concat((c0, c1, c2))


def _collect_curve_breakpoints(
    curve: AbstractCurve, t0: float, t1: float, /
) -> list[float]:
    """Collect interior parameter knots in ``(t0, t1)`` for piecewise curves."""
    points: list[float] = []
    current: AbstractCurve = curve
    while True:
        if isinstance(current, PeriodicPCurve):
            current = current.source_curve
            continue
        if isinstance(current, AffinePCurve):
            current = current.curve
            continue
        if isinstance(current, OffsetCurve):
            current = current.base
            continue
        break
    if isinstance(current, BSplineCurve):
        for knot in np.asarray(current.knots, dtype=np.float64).tolist():
            k = float(knot)
            if t0 < k < t1:
                points.append(k)
    return points


def _interval_vec_norm_bounds(
    lo: np.ndarray, hi: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Sound outward-rounded Euclidean norm interval for an ``(N, D)`` vector box."""
    dim = lo.shape[1]
    sq_lo, sq_hi = interval_square((lo[:, 0], hi[:, 0]))
    for axis in range(1, dim):
        axis_sq = interval_square((lo[:, axis], hi[:, axis]))
        sq_lo, sq_hi = interval_add((sq_lo, sq_hi), axis_sq)
    norm_lo, norm_hi = interval_sqrt((sq_lo, sq_hi))
    norm_lo_arr = np.asarray(norm_lo, dtype=np.float64)
    norm_hi_arr = np.asarray(norm_hi, dtype=np.float64)
    sq_lo_arr = np.asarray(sq_lo, dtype=np.float64)
    sq_hi_arr = np.asarray(sq_hi, dtype=np.float64)
    exact_zero = (sq_lo_arr == 0.0) & (sq_hi_arr == 0.0)
    if np.any(exact_zero):
        norm_lo_arr = np.where(exact_zero, 0.0, norm_lo_arr)
        norm_hi_arr = np.where(exact_zero, 0.0, norm_hi_arr)
    return norm_lo_arr, norm_hi_arr


def _certify_vector_map_norm_interval(
    diff_fn: Callable[[Array], Array],
    t0: float,
    t1: float,
    breakpoints: Sequence[float] = (),
    /,
    *,
    target_tolerance: float | None = None,
    max_depth: int = 12,
    max_boxes: int = 512,
    prepared_val: PreparedIntervalFunction | None = None,
    prepared_jac: PreparedIntervalFunction | None = None,
    use_prepared_jac: bool = False,
) -> float:
    """Return a sound outward-rounded upper bound on ``sup_{t in [t0, t1]} ||diff_fn(t)||``."""
    first, last = float(t0), float(t1)
    if not (isfinite(first) and isfinite(last) and first <= last):
        raise ValueError(
            f"Interval certification requires finite ordered bounds; got ({t0!r}, {t1!r})."
        )
    if prepared_val is not None:
        val_prog = prepared_val
    else:
        try:
            val_prog = prepare_interval_function(
                diff_fn, 1, batch_capacity=64, execution="host"
            )
        except (IntervalExtensionError, ValueError, NotImplementedError) as err:
            raise ValueError(
                f"Continuous interval gap certification is unsupported for this map: {err}"
            ) from err
    jac_prog: PreparedIntervalFunction | None
    if use_prepared_jac:
        jac_prog = prepared_jac
    else:
        try:
            jac_prog = prepare_interval_function(
                jax.jacfwd(diff_fn), 1, batch_capacity=64, execution="host"
            )
        except (IntervalExtensionError, ValueError, NotImplementedError):
            jac_prog = None

    if first == last:
        pt = np.asarray([[first]], dtype=np.float64)
        try:
            lo, hi = val_prog.evaluate(pt, pt)
        except IntervalExtensionError as err:
            raise ValueError(
                f"Interval certification failed at point {first!r}: {err}"
            ) from err
        _, norm_hi = _interval_vec_norm_bounds(
            np.asarray(lo, dtype=np.float64).reshape((1, -1)),
            np.asarray(hi, dtype=np.float64).reshape((1, -1)),
        )
        bound = float(norm_hi[0])
        if not isfinite(bound):
            raise ValueError("Interval certification produced a non-finite gap bound.")
        return bound

    cuts = sorted(
        {first, last, *(float(k) for k in breakpoints if first < float(k) < last)}
    )
    if breakpoints:
        sub_per_span = max(1, min(4, 64 // max(1, len(cuts) - 1)))
        refined_cuts: list[float] = []
        for idx in range(len(cuts) - 1):
            span_grid = np.linspace(
                cuts[idx], cuts[idx + 1], sub_per_span + 1, dtype=np.float64
            ).tolist()
            refined_cuts.extend(float(v) for v in span_grid)
        cuts = sorted(set(refined_cuts))
    if len(cuts) < 9:
        grid = np.linspace(first, last, 9, dtype=np.float64).tolist()
        cuts = sorted({*cuts, *(float(v) for v in grid)})
    active_a = np.asarray(cuts[:-1], dtype=np.float64).reshape((-1, 1))
    active_b = np.asarray(cuts[1:], dtype=np.float64).reshape((-1, 1))

    def _eval_batch_or_split(
        a: np.ndarray, b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n_box = a.shape[0]
        try:
            if jac_prog is not None:
                raw_lo, raw_hi, smooth, _ = val_prog.evaluate_branches(a, b)
                return (
                    np.asarray(raw_lo, dtype=np.float64).reshape((n_box, -1)),
                    np.asarray(raw_hi, dtype=np.float64).reshape((n_box, -1)),
                    np.asarray(smooth, dtype=np.bool_).reshape((n_box,)),
                    np.ones((n_box,), dtype=np.bool_),
                )
            raw_lo, raw_hi = val_prog.evaluate(a, b)
            return (
                np.asarray(raw_lo, dtype=np.float64).reshape((n_box, -1)),
                np.asarray(raw_hi, dtype=np.float64).reshape((n_box, -1)),
                np.zeros((n_box,), dtype=np.bool_),
                np.ones((n_box,), dtype=np.bool_),
            )
        except IntervalExtensionError:
            pass
        try:
            raw_lo, raw_hi = val_prog.evaluate(a, b)
            return (
                np.asarray(raw_lo, dtype=np.float64).reshape((n_box, -1)),
                np.asarray(raw_hi, dtype=np.float64).reshape((n_box, -1)),
                np.zeros((n_box,), dtype=np.bool_),
                np.ones((n_box,), dtype=np.bool_),
            )
        except IntervalExtensionError:
            pass
        if n_box > 64:
            return (
                np.full((n_box, 1), -np.inf, dtype=np.float64),
                np.full((n_box, 1), np.inf, dtype=np.float64),
                np.zeros((n_box,), dtype=np.bool_),
                np.zeros((n_box,), dtype=np.bool_),
            )
        out_lo: list[np.ndarray | None] = [None] * n_box
        out_hi: list[np.ndarray | None] = [None] * n_box
        smooth_flags = np.zeros((n_box,), dtype=np.bool_)
        ok_flags = np.zeros((n_box,), dtype=np.bool_)
        dim: int | None = None
        for idx in range(n_box):
            ai = a[idx : idx + 1]
            bi = b[idx : idx + 1]
            try:
                if jac_prog is not None:
                    r_lo, r_hi, sm, _ = val_prog.evaluate_branches(ai, bi)
                    smooth_flags[idx] = bool(np.asarray(sm).ravel()[0])
                else:
                    r_lo, r_hi = val_prog.evaluate(ai, bi)
                arr_lo = np.asarray(r_lo, dtype=np.float64).reshape((-1,))
                arr_hi = np.asarray(r_hi, dtype=np.float64).reshape((-1,))
                dim = arr_lo.shape[0]
                out_lo[idx] = arr_lo
                out_hi[idx] = arr_hi
                ok_flags[idx] = True
            except IntervalExtensionError:
                try:
                    r_lo, r_hi = val_prog.evaluate(ai, bi)
                    arr_lo = np.asarray(r_lo, dtype=np.float64).reshape((-1,))
                    arr_hi = np.asarray(r_hi, dtype=np.float64).reshape((-1,))
                    dim = arr_lo.shape[0]
                    out_lo[idx] = arr_lo
                    out_hi[idx] = arr_hi
                    ok_flags[idx] = True
                except IntervalExtensionError:
                    pass
        width = dim if dim is not None else 1
        d_lo_all = np.full((n_box, width), -np.inf, dtype=np.float64)
        d_hi_all = np.full((n_box, width), np.inf, dtype=np.float64)
        for idx in range(n_box):
            lo_item = out_lo[idx]
            hi_item = out_hi[idx]
            if lo_item is not None and hi_item is not None:
                d_lo_all[idx] = lo_item
                d_hi_all[idx] = hi_item
        return d_lo_all, d_hi_all, smooth_flags, ok_flags

    return _refine_interval_norm_boxes(
        active_a,
        active_b,
        target_tolerance=target_tolerance,
        max_depth=max_depth,
        max_boxes=max_boxes,
        eval_step=lambda a_box, b_box: _eval_jax_mvt_step(
            a_box, b_box, _eval_batch_or_split, val_prog, jac_prog
        ),
    )


def _eval_jax_mvt_step(
    active_a: np.ndarray,
    active_b: np.ndarray,
    eval_batch: Callable[
        [np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ],
    val_prog: PreparedIntervalFunction,
    jac_prog: PreparedIntervalFunction | None,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    count = active_a.shape[0]
    d_lo, d_hi, smooth, ok_boxes = eval_batch(active_a, active_b)
    mid = np.minimum(np.maximum(0.5 * (active_a + active_b), active_a), active_b)
    fm_lo: np.ndarray | None = None
    fm_hi: np.ndarray | None = None
    step_lower = 0.0
    if np.any(ok_boxes):
        try:
            fm_raw_lo, fm_raw_hi = val_prog.evaluate(mid, mid)
            fm_lo = np.asarray(fm_raw_lo, dtype=np.float64).reshape((count, -1))
            fm_hi = np.asarray(fm_raw_hi, dtype=np.float64).reshape((count, -1))
            mid_norm_lo, _ = _interval_vec_norm_bounds(fm_lo, fm_hi)
            valid_mid = ok_boxes & np.isfinite(mid_norm_lo)
            if np.any(valid_mid):
                step_lower = float(np.max(mid_norm_lo[valid_mid]))
        except IntervalExtensionError:
            fm_lo = None
            fm_hi = None
    lo, hi = d_lo, d_hi
    if (
        jac_prog is not None
        and fm_lo is not None
        and fm_hi is not None
        and np.any(ok_boxes & smooth)
    ):
        try:
            j_raw_lo, j_raw_hi = jac_prog.evaluate(active_a, active_b)
            j_lo = np.asarray(j_raw_lo, dtype=np.float64).reshape((count, -1))
            j_hi = np.asarray(j_raw_hi, dtype=np.float64).reshape((count, -1))
            lo, hi = _apply_mvt_intersection(
                active_a,
                active_b,
                mid,
                d_lo,
                d_hi,
                fm_lo,
                fm_hi,
                j_lo,
                j_hi,
                ok_boxes & smooth,
            )
        except IntervalExtensionError:
            pass
    return lo, hi, ok_boxes, step_lower


def _apply_mvt_intersection(
    active_a: np.ndarray,
    active_b: np.ndarray,
    mid: np.ndarray,
    d_lo: np.ndarray,
    d_hi: np.ndarray,
    fm_lo: np.ndarray,
    fm_hi: np.ndarray,
    j_lo: np.ndarray,
    j_hi: np.ndarray,
    mask: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    count = active_a.shape[0]
    dt_lo, dt_hi = interval_subtract((active_a, active_b), (mid, mid))
    dt_lo_arr = np.broadcast_to(
        np.asarray(dt_lo, dtype=np.float64).reshape((count, 1)), j_lo.shape
    )
    dt_hi_arr = np.broadcast_to(
        np.asarray(dt_hi, dtype=np.float64).reshape((count, 1)), j_hi.shape
    )
    mvt_lo_raw, mvt_hi_raw = interval_add(
        (fm_lo, fm_hi), interval_multiply((j_lo, j_hi), (dt_lo_arr, dt_hi_arr))
    )
    mvt_lo = np.asarray(mvt_lo_raw, dtype=np.float64)
    mvt_hi = np.asarray(mvt_hi_raw, dtype=np.float64)
    inter_lo = np.maximum(d_lo, mvt_lo)
    inter_hi = np.minimum(d_hi, mvt_hi)
    use_mvt = (
        mask[:, None]
        & np.all(np.isfinite(mvt_lo), axis=1, keepdims=True)
        & np.all(np.isfinite(mvt_hi), axis=1, keepdims=True)
        & np.all(inter_lo <= inter_hi, axis=1, keepdims=True)
    )
    return np.where(use_mvt, inter_lo, d_lo), np.where(use_mvt, inter_hi, d_hi)


def _refine_interval_norm_boxes(
    active_a: np.ndarray,
    active_b: np.ndarray,
    /,
    *,
    target_tolerance: float | None,
    max_depth: int,
    max_boxes: int,
    eval_step: Callable[
        [np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray, float],
    ],
) -> float:
    """Shared branch-and-bound MVT interval norm loop for both dual and JAX backends."""
    certified_max = 0.0
    best_lower = 0.0
    for depth in range(max_depth + 1):
        if active_a.shape[0] == 0:
            return certified_max
        lo, hi, ok_boxes, step_lower = eval_step(active_a, active_b)
        best_lower = max(best_lower, step_lower)
        _, norm_hi = _interval_vec_norm_bounds(lo, hi)
        norm_hi = np.where(ok_boxes, norm_hi, np.inf)
        if target_tolerance is not None:
            passed = np.isfinite(norm_hi) & (norm_hi <= target_tolerance)
            if np.any(passed):
                certified_max = max(certified_max, float(np.max(norm_hi[passed])))
            if best_lower > target_tolerance and np.all(np.isfinite(norm_hi)):
                return max(certified_max, float(np.max(norm_hi)))
            keep = ~passed
        else:
            global_hi = (
                float(np.max(norm_hi)) if np.all(np.isfinite(norm_hi)) else float("inf")
            )
            if isfinite(global_hi) and global_hi <= max(best_lower * 1.05, 1.0e-11):
                return max(certified_max, global_hi)
            threshold = max(certified_max, best_lower * (1.0 + 1.0e-3), 1.0e-12)
            done = np.isfinite(norm_hi) & (norm_hi <= threshold)
            if np.any(done):
                certified_max = max(certified_max, float(np.max(norm_hi[done])))
            keep = ~done

        if not np.any(keep):
            return certified_max
        if depth == max_depth:
            rem_hi = norm_hi[keep]
            if not np.all(np.isfinite(rem_hi)):
                raise ValueError(
                    "Interval certification could not produce a finite gap bound."
                )
            return max(certified_max, float(np.max(rem_hi)))

        rem_a = active_a[keep]
        rem_b = active_b[keep]
        rem_hi = norm_hi[keep]
        if 2 * rem_a.shape[0] > max_boxes:
            split_cap = max(1, max_boxes // 2)
            order = np.argsort(-np.where(np.isfinite(rem_hi), rem_hi, np.inf))
            split_idx = order[:split_cap]
            stay_idx = order[split_cap:]
            stay_hi = rem_hi[stay_idx]
            if np.any(~np.isfinite(stay_hi)):
                raise ValueError(
                    "Interval certification exceeded box budget with non-finite enclosure."
                )
            if stay_hi.size:
                certified_max = max(certified_max, float(np.max(stay_hi)))
            rem_a = rem_a[split_idx]
            rem_b = rem_b[split_idx]
            rem_hi = rem_hi[split_idx]

        mids = 0.5 * (rem_a + rem_b)
        can_split = (mids > rem_a) & (mids < rem_b)
        if not np.any(can_split):
            if not np.all(np.isfinite(rem_hi)):
                raise ValueError(
                    "Interval certification reached binary64 resolution with non-finite bound."
                )
            return max(certified_max, float(np.max(rem_hi)))
        unsplit = ~can_split[:, 0]
        if np.any(unsplit):
            u_hi = rem_hi[unsplit]
            if not np.all(np.isfinite(u_hi)):
                raise ValueError(
                    "Interval certification reached binary64 resolution with non-finite bound."
                )
            certified_max = max(certified_max, float(np.max(u_hi)))
        sp_a = rem_a[can_split[:, 0]]
        sp_b = rem_b[can_split[:, 0]]
        sp_m = mids[can_split[:, 0]]
        active_a = np.concatenate((sp_a, sp_m), axis=0)
        active_b = np.concatenate((sp_m, sp_b), axis=0)

    raise ValueError("Interval certification failed to converge.")


# ------------------------------------------- B-spline span & dual evaluators


def _find_bspline_span(
    knots: np.ndarray, degree: int, n_ctrl: int, a: float, b: float, /
) -> int | None:
    """Return a non-degenerate knot span ``s`` satisfying ``knots[s] <= a <= b <= knots[s+1]``."""
    first, last = float(a), float(b)
    for span in range(degree, n_ctrl):
        k0 = float(knots[span])
        k1 = float(knots[span + 1])
        if k1 > k0 and k0 <= first and last <= k1:
            return span
    return None


def _deboor_curve_span_eval(
    curve: BSplineCurve, span: int, /
) -> Callable[[Array], Array]:
    """Branch-free exact rational/polynomial Cox–de Boor evaluator on one knot span."""
    degree = curve.degree
    knots = np.asarray(curve.knots, dtype=np.float64)
    ctrl = np.asarray(curve.control_points, dtype=np.float64)
    weights = np.asarray(curve.weights, dtype=np.float64)
    local_ctrl = ctrl[span - degree : span + 1]
    local_w = weights[span - degree : span + 1]
    is_rational = bool(np.any(local_w != 1.0))
    if is_rational:
        hom = [
            jnp.asarray(
                np.concatenate((local_ctrl[j] * local_w[j], (local_w[j],))),
                dtype=jnp.float64,
            )
            for j in range(degree + 1)
        ]
    else:
        hom = [jnp.asarray(local_ctrl[j], dtype=jnp.float64) for j in range(degree + 1)]
    steps: list[list[tuple[int, float, float]]] = []
    for r in range(1, degree + 1):
        row: list[tuple[int, float, float]] = []
        for j in range(degree, r - 1, -1):
            k_lo = float(knots[j + span - degree])
            k_hi = float(knots[j + 1 + span - r])
            row.append((j, k_lo, k_hi))
        steps.append(row)

    def _eval(t: Array) -> Array:
        d = list(hom)
        for row in steps:
            for j, k_lo, k_hi in row:
                d[j] = ((k_hi - t) * d[j - 1] + (t - k_lo) * d[j]) / (k_hi - k_lo)
        res = d[degree]
        if is_rational:
            return res[:-1] / res[-1]
        return res

    return _eval


def _deboor_surface_span_eval(
    patch: BSplineSurfacePatch, su: int, sv: int, /
) -> Callable[[Array], Array]:
    """Branch-free exact rational/polynomial tensor-product de Boor evaluator on one bi-span."""
    pu = patch.u_degree
    pv = patch.v_degree
    u_knots = np.asarray(patch.u_knots, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    weights = np.asarray(patch.weights, dtype=np.float64)
    local_ctrl = ctrl[su - pu : su + 1, sv - pv : sv + 1, :]
    local_w = weights[su - pu : su + 1, sv - pv : sv + 1]
    is_rational = bool(np.any(local_w != 1.0))
    if is_rational:
        hom_grid = [
            jnp.asarray(
                np.concatenate(
                    (local_ctrl[i] * local_w[i, :, None], local_w[i, :, None]), axis=1
                ),
                dtype=jnp.float64,
            )
            for i in range(pu + 1)
        ]
    else:
        hom_grid = [jnp.asarray(local_ctrl[i], dtype=jnp.float64) for i in range(pu + 1)]
    u_steps: list[list[tuple[int, float, float]]] = []
    for r in range(1, pu + 1):
        row: list[tuple[int, float, float]] = []
        for i in range(pu, r - 1, -1):
            row.append((i, float(u_knots[i + su - pu]), float(u_knots[i + 1 + su - r])))
        u_steps.append(row)
    v_steps: list[list[tuple[int, float, float]]] = []
    for r in range(1, pv + 1):
        row_v: list[tuple[int, float, float]] = []
        for j in range(pv, r - 1, -1):
            row_v.append((j, float(v_knots[j + sv - pv]), float(v_knots[j + 1 + sv - r])))
        v_steps.append(row_v)

    def _eval(uv: Array) -> Array:
        u = uv[0]
        v = uv[1]
        du = list(hom_grid)
        for row in u_steps:
            for i, k_lo, k_hi in row:
                du[i] = ((k_hi - u) * du[i - 1] + (u - k_lo) * du[i]) / (k_hi - k_lo)
        curve_v = du[pu]
        dv = [curve_v[j] for j in range(pv + 1)]
        for row_v in v_steps:
            for j, k_lo, k_hi in row_v:
                dv[j] = ((k_hi - v) * dv[j - 1] + (v - k_lo) * dv[j]) / (k_hi - k_lo)
        res = dv[pv]
        if is_rational:
            return res[:-1] / res[-1]
        return res

    return _eval


def _curve_span_evaluator(
    curve: AbstractCurve, a: float, b: float, /
) -> Callable[[Array], Array]:
    """Return a smooth branch-free evaluator for ``curve`` on ``[a, b]`` when spline-backed."""
    if isinstance(curve, BSplineCurve):
        knots = np.asarray(curve.knots, dtype=np.float64)
        span = _find_bspline_span(
            knots, curve.degree, curve.control_points.shape[0], a, b
        )
        if span is not None:
            return _deboor_curve_span_eval(curve, span)
        return curve.evaluate
    if isinstance(curve, PeriodicPCurve):
        inner_p = _curve_span_evaluator(curve.source_curve, a, b)
        offset = curve.offset_value

        def _eval_periodic(t: Array) -> Array:
            return inner_p(t) + offset

        return _eval_periodic
    if isinstance(curve, AffinePCurve):
        inner_a = _curve_span_evaluator(curve.curve, a, b)
        mat = curve.matrix_value
        off = curve.offset_value

        def _eval_affine(t: Array) -> Array:
            return mat @ inner_a(t) + off

        return _eval_affine
    return curve.evaluate


def _active_bspline_spans(
    knots: np.ndarray, degree: int, n_ctrl: int, lo: float, hi: float, /
) -> list[tuple[int, float, float, float]]:
    """Return ``[(span, k_lo, k_hi, overshoot), ...]`` for every span intersecting ``clip([lo, hi], dom)``."""
    first, last = float(lo), float(hi)
    if not (isfinite(first) and isfinite(last) and first <= last):
        return []
    dom_lo = float(knots[degree])
    dom_hi = float(knots[n_ctrl])
    c_lo = min(max(first, dom_lo), dom_hi)
    c_hi = min(max(last, dom_lo), dom_hi)
    active: list[tuple[int, float, float, float]] = []
    for span in range(degree, n_ctrl):
        k0 = float(knots[span])
        k1 = float(knots[span + 1])
        if k1 <= k0 or k1 < c_lo or k0 > c_hi:
            continue
        if c_lo < c_hi and (k1 == c_lo or k0 == c_hi):
            continue
        over_lo = float(np.nextafter(k0 - first, np.inf)) if first < k0 else 0.0
        over_hi = float(np.nextafter(last - k1, np.inf)) if last > k1 else 0.0
        active.append((span, k0, k1, max(0.0, over_lo, over_hi)))
    if not active:
        span_exact = _find_bspline_span(knots, degree, n_ctrl, c_lo, c_hi)
        if span_exact is not None:
            k0 = float(knots[span_exact])
            k1 = float(knots[span_exact + 1])
            over_lo = float(np.nextafter(k0 - first, np.inf)) if first < k0 else 0.0
            over_hi = float(np.nextafter(last - k1, np.inf)) if last > k1 else 0.0
            active.append((span_exact, k0, k1, max(0.0, over_lo, over_hi)))
    return active


def _surface_span_breakpoints_for_pcurve(
    patch: AbstractSurfacePatch, pcurve: AbstractCurve, t0: float, t1: float, /
) -> list[float]:
    """Collect parameter crossings of ``patch``'s interior knots along ``pcurve``."""
    if not isinstance(patch, BSplineSurfacePatch):
        return []
    u_knots = np.asarray(patch.u_knots, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    pu, pv = patch.u_degree, patch.v_degree
    nu, nv = patch.control_points.shape[0], patch.control_points.shape[1]
    u_lo, u_hi = float(u_knots[pu]), float(u_knots[nu])
    v_lo, v_hi = float(v_knots[pv]), float(v_knots[nv])
    u_interior = sorted({float(k) for k in u_knots if u_lo < float(k) < u_hi})
    v_interior = sorted({float(k) for k in v_knots if v_lo < float(k) < v_hi})
    if not u_interior and not v_interior:
        return []

    inner: AbstractCurve = pcurve
    while isinstance(inner, (PeriodicPCurve, AffinePCurve)):
        inner = inner.source_curve if isinstance(inner, PeriodicPCurve) else inner.curve
    if isinstance(inner, (LineCurve, ExactLineCurve)):
        ends = eval_curve_host(pcurve, np.asarray((t0, t1), dtype=np.float64))
        if ends.shape != (2, 2):
            return []
        p0, p1 = ends[0], ends[1]
        breaks: list[float] = []
        for axis, interior in ((0, u_interior), (1, v_interior)):
            dv = float(p1[axis] - p0[axis])
            if abs(dv) <= 1.0e-15:
                continue
            for knot in interior:
                s = (knot - float(p0[axis])) / dv
                if 0.0 < s < 1.0:
                    t_cross = float(t0 + s * (t1 - t0))
                    if t0 < t_cross < t1:
                        breaks.append(t_cross)
        return breaks

    ts = np.linspace(float(t0), float(t1), 33, dtype=np.float64)
    uvs = eval_curve_host(pcurve, ts).reshape((-1, 2))
    breaks_gen: list[float] = []
    for axis, interior in ((0, u_interior), (1, v_interior)):
        vals = uvs[:, axis]
        for knot in interior:
            for idx in range(len(ts) - 1):
                d0 = float(vals[idx] - knot)
                d1 = float(vals[idx + 1] - knot)
                if d0 == 0.0 and t0 < float(ts[idx]) < t1:
                    breaks_gen.append(float(ts[idx]))
                elif (d0 < 0.0 < d1) or (d1 < 0.0 < d0):
                    lo_t = float(ts[idx])
                    hi_t = float(ts[idx + 1])
                    lo_d = d0
                    for _ in range(52):
                        mid_t = 0.5 * (lo_t + hi_t)
                        if mid_t <= lo_t or mid_t >= hi_t:
                            break
                        mid_uv = eval_curve_host(pcurve, mid_t)
                        mid_d = float(mid_uv[axis] - knot)
                        if mid_d == 0.0:
                            lo_t = hi_t = mid_t
                            break
                        if (lo_d < 0.0 < mid_d) or (mid_d < 0.0 < lo_d):
                            hi_t = mid_t
                        else:
                            lo_t = mid_t
                            lo_d = mid_d
                    t_cross = 0.5 * (lo_t + hi_t)
                    if t0 < t_cross < t1:
                        breaks_gen.append(t_cross)
    return breaks_gen


def _bspline_pcurve_hull_uv(
    pcurve: AbstractCurve, a: float, b: float, /
) -> tuple[float, float, float, float] | None:
    if not isinstance(pcurve, BSplineCurve):
        return None
    knots = np.asarray(pcurve.knots, dtype=np.float64)
    deg = pcurve.degree
    ctrl = np.asarray(pcurve.control_points, dtype=np.float64)
    weights = np.asarray(pcurve.weights, dtype=np.float64)
    span = _find_bspline_span(knots, deg, ctrl.shape[0], a, b)
    if span is None or not np.all(weights[span - deg : span + 1] > 0.0):
        return None
    local = ctrl[span - deg : span + 1]
    u_lo = float(np.nextafter(float(np.min(local[:, 0])), -np.inf))
    u_hi = float(np.nextafter(float(np.max(local[:, 0])), np.inf))
    v_lo = float(np.nextafter(float(np.min(local[:, 1])), -np.inf))
    v_hi = float(np.nextafter(float(np.max(local[:, 1])), np.inf))
    if isfinite(u_lo) and isfinite(u_hi) and isfinite(v_lo) and isfinite(v_hi):
        return u_lo, u_hi, v_lo, v_hi
    return None


def _enclose_pcurve_uv_box(
    pcurve: AbstractCurve,
    a: float,
    b: float,
    /,
    *,
    use_control_hull: bool = True,
    is_linear: bool = False,
    uv_prog: PreparedIntervalFunction | None = None,
    jac_uv: PreparedIntervalFunction | None = None,
) -> tuple[float, float, float, float] | None:
    """Return a sound outward-rounded UV box ``(u_lo, u_hi, v_lo, v_hi)`` for ``pcurve([a, b])``."""
    if use_control_hull:
        hull = _bspline_pcurve_hull_uv(pcurve, a, b)
        if hull is not None:
            return hull
    if uv_prog is None:
        return None
    if is_linear:
        try:
            pts = np.asarray([[float(a)], [float(b)]], dtype=np.float64)
            lo_uv, hi_uv = uv_prog.evaluate(pts, pts)
            lo_arr = np.asarray(lo_uv, dtype=np.float64).reshape((2, 2))
            hi_arr = np.asarray(hi_uv, dtype=np.float64).reshape((2, 2))
            u_lo, u_hi = float(np.min(lo_arr[:, 0])), float(np.max(hi_arr[:, 0]))
            v_lo, v_hi = float(np.min(lo_arr[:, 1])), float(np.max(hi_arr[:, 1]))
            if isfinite(u_lo) and isfinite(u_hi) and isfinite(v_lo) and isfinite(v_hi):
                return u_lo, u_hi, v_lo, v_hi
        except (IntervalExtensionError, ValueError, NotImplementedError):
            return None

    try:
        grid = np.linspace(float(a), float(b), 9, dtype=np.float64)
        a_arr = grid[:-1].reshape((-1, 1))
        b_arr = grid[1:].reshape((-1, 1))
        lo_uv, hi_uv = uv_prog.evaluate(a_arr, b_arr)
        lo_arr = np.asarray(lo_uv, dtype=np.float64).reshape((-1, 2))
        hi_arr = np.asarray(hi_uv, dtype=np.float64).reshape((-1, 2))
        if jac_uv is not None:
            try:
                mid = np.minimum(np.maximum(0.5 * (a_arr + b_arr), a_arr), b_arr)
                fm_lo_raw, fm_hi_raw = uv_prog.evaluate(mid, mid)
                fm_lo = np.asarray(fm_lo_raw, dtype=np.float64).reshape((-1, 2))
                fm_hi = np.asarray(fm_hi_raw, dtype=np.float64).reshape((-1, 2))
                j_lo_raw, j_hi_raw = jac_uv.evaluate(a_arr, b_arr)
                j_lo = np.asarray(j_lo_raw, dtype=np.float64).reshape((-1, 2))
                j_hi = np.asarray(j_hi_raw, dtype=np.float64).reshape((-1, 2))
                lo_arr, hi_arr = _apply_mvt_intersection(
                    a_arr,
                    b_arr,
                    mid,
                    lo_arr,
                    hi_arr,
                    fm_lo,
                    fm_hi,
                    j_lo,
                    j_hi,
                    np.ones((a_arr.shape[0],), dtype=np.bool_),
                )
            except (IntervalExtensionError, ValueError, NotImplementedError):
                pass
        u_lo, u_hi = float(np.min(lo_arr[:, 0])), float(np.max(hi_arr[:, 0]))
        v_lo, v_hi = float(np.min(lo_arr[:, 1])), float(np.max(hi_arr[:, 1]))
        if isfinite(u_lo) and isfinite(u_hi) and isfinite(v_lo) and isfinite(v_hi):
            return u_lo, u_hi, v_lo, v_hi
    except (IntervalExtensionError, ValueError, NotImplementedError):
        return None
    return None


def _bspline_surface_clip_error_bound(
    jac_prog: PreparedIntervalFunction | None,
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    du: float,
    dv: float,
    dom_u: tuple[float, float],
    dom_v: tuple[float, float],
    /,
) -> float | None:
    """Sound upper bound on ``sup ||P(clip(u, v)) - P(u, v)||`` via interval Jacobian on hull."""
    if du == 0.0 and dv == 0.0:
        return 0.0
    if jac_prog is None:
        return None
    cu_lo, cu_hi = min(max(u_lo, dom_u[0]), dom_u[1]), min(max(u_hi, dom_u[0]), dom_u[1])
    cv_lo, cv_hi = min(max(v_lo, dom_v[0]), dom_v[1]), min(max(v_hi, dom_v[0]), dom_v[1])
    hull_lo = np.asarray([[min(u_lo, cu_lo), min(v_lo, cv_lo)]], dtype=np.float64)
    hull_hi = np.asarray([[max(u_hi, cu_hi), max(v_hi, cv_hi)]], dtype=np.float64)
    try:
        j_lo_raw, j_hi_raw = jac_prog.evaluate(hull_lo, hull_hi)
    except (IntervalExtensionError, ValueError, NotImplementedError):
        return None
    j_lo = np.asarray(j_lo_raw, dtype=np.float64).reshape((1, 3, 2))
    j_hi = np.asarray(j_hi_raw, dtype=np.float64).reshape((1, 3, 2))
    _, lu_hi = _interval_vec_norm_bounds(j_lo[:, :, 0], j_hi[:, :, 0])
    _, lv_hi = _interval_vec_norm_bounds(j_lo[:, :, 1], j_hi[:, :, 1])
    lu = float(lu_hi[0])
    lv = float(lv_hi[0])
    if not (isfinite(lu) and isfinite(lv)):
        return None
    tu = interval_multiply(
        (np.asarray(0.0, dtype=np.float64), np.asarray(lu, dtype=np.float64)),
        (np.asarray(0.0, dtype=np.float64), np.asarray(du, dtype=np.float64)),
    )
    tv = interval_multiply(
        (np.asarray(0.0, dtype=np.float64), np.asarray(lv, dtype=np.float64)),
        (np.asarray(0.0, dtype=np.float64), np.asarray(dv, dtype=np.float64)),
    )
    _, total_hi = interval_add(tu, tv)
    bound = float(np.asarray(total_hi, dtype=np.float64))
    return bound if isfinite(bound) else None


def _try_prepare_bspline_interval(
    function: Callable[[Array], Array],
    dimension: int,
    batch_capacity: int,
    /,
    *,
    derivative: bool = False,
) -> PreparedIntervalFunction | None:
    """Unsupported interval extensions leave the enclosing proof to its fallback."""
    try:
        return prepare_interval_function(
            jax.jacfwd(function) if derivative else function,
            dimension,
            batch_capacity=batch_capacity,
            execution="host",
        )
    except (IntervalExtensionError, ValueError, NotImplementedError):
        return None


def _certify_bspline_surface_piece(
    patch: BSplineSurfacePatch,
    pcurve: AbstractCurve,
    c_eval: Callable[[Array], Array],
    pc_eval: Callable[[Array], Array],
    a: float,
    b: float,
    target_tolerance: float | None,
    /,
    *,
    max_splits: int = 64,
) -> float:
    """Certify ``sup_{t in [a, b]} ||S(P(t)) - C(t)||`` on a ``BSplineSurfacePatch`` using active spans."""
    u_knots = np.asarray(patch.u_knots, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    pu, pv = patch.u_degree, patch.v_degree
    nu, nv = patch.control_points.shape[0], patch.control_points.shape[1]

    inner: AbstractCurve = pcurve
    while isinstance(inner, (PeriodicPCurve, AffinePCurve)):
        inner = inner.source_curve if isinstance(inner, PeriodicPCurve) else inner.curve
    is_linear = isinstance(inner, (LineCurve, ExactLineCurve))

    def _pc_vec(x: Array) -> Array:
        return pc_eval(x[0])

    uv_prog = _try_prepare_bspline_interval(_pc_vec, 1, 16)
    jac_uv = (
        _try_prepare_bspline_interval(_pc_vec, 1, 16, derivative=True)
        if uv_prog is not None and not is_linear
        else None
    )

    span_cache: dict[tuple[int, int], _BSplineSpanPrograms] = {}

    def _get_span_progs(su: int, sv: int) -> _BSplineSpanPrograms:
        key = (su, sv)
        cached = span_cache.get(key)
        if cached is not None:
            return cached
        p_eval = _deboor_surface_span_eval(patch, su, sv)
        p_jac = _try_prepare_bspline_interval(p_eval, 2, 2, derivative=True)

        def _diff_fn(x: Array, *, _p_eval: Callable[[Array], Array] = p_eval) -> Array:
            t = x[0]
            return _p_eval(pc_eval(t)) - c_eval(t)

        d_val = _try_prepare_bspline_interval(_diff_fn, 1, 64)
        d_jac = (
            _try_prepare_bspline_interval(_diff_fn, 1, 64, derivative=True)
            if d_val is not None
            else None
        )
        entry = (p_eval, p_jac, _diff_fn, d_val, d_jac)
        span_cache[key] = entry
        return entry

    clip_limit = 0.25 * target_tolerance if target_tolerance is not None else 1.0e-6
    worklist: list[tuple[float, float, int]] = [(a, b, 0)]
    splits = 0
    worst = 0.0

    while worklist:
        lo, hi, depth = worklist.pop()
        intersections = _enclosed_bspline_span_intersections(
            pcurve,
            pu,
            pv,
            nu,
            nv,
            u_knots,
            v_knots,
            lo,
            hi,
            depth,
            is_linear,
            uv_prog,
            jac_uv,
        )
        clip_bounds = _admit_bspline_clip_bounds(
            intersections, _get_span_progs, clip_limit
        )
        if clip_bounds is None or clip_bounds:
            mid = 0.5 * (lo + hi)
            piece_max: float | None = None
            if clip_bounds is not None:
                piece_max = _certify_clipped_bspline_spans(
                    clip_bounds, _get_span_progs, lo, hi, target_tolerance
                )
                exceeds_goal = (
                    piece_max > target_tolerance
                    if target_tolerance is not None
                    else piece_max > 1.0e-6
                )
                needs_bisect = len(clip_bounds) > 1 and exceeds_goal
            else:
                needs_bisect = True
            if needs_bisect and splits < max_splits and lo < mid < hi:
                splits += 1
                worklist.append((mid, hi, depth + 1))
                worklist.append((lo, mid, depth + 1))
                continue
            if piece_max is not None:
                if piece_max > worst:
                    worst = piece_max
                if target_tolerance is not None and worst > target_tolerance:
                    return worst
                continue

        def _fallback_diff(x: Array) -> Array:
            t = x[0]
            return patch.evaluate(pc_eval(t)) - c_eval(t)

        fb_bound = _certify_vector_map_norm_interval(
            _fallback_diff, lo, hi, (), target_tolerance=target_tolerance
        )
        if fb_bound > worst:
            worst = fb_bound
        if target_tolerance is not None and worst > target_tolerance:
            return worst

    return worst


type _BSplineSpanPrograms = tuple[
    Callable[[Array], Array],
    PreparedIntervalFunction | None,
    Callable[[Array], Array],
    PreparedIntervalFunction | None,
    PreparedIntervalFunction | None,
]


def _admit_bspline_clip_bounds(
    intersections: tuple[
        tuple[float, float, float, float],
        list[tuple[int, float, float, float]],
        list[tuple[int, float, float, float]],
    ]
    | None,
    get_span_programs: Callable[[int, int], _BSplineSpanPrograms],
    clip_limit: float,
) -> Sequence[tuple[int, int, float]] | None:
    """An empty bank requests the native fallback; `None` first requests bisection."""
    if intersections is None:
        return ()
    (u_lo, u_hi, v_lo, v_hi), u_spans, v_spans = intersections
    if not u_spans or not v_spans:
        return ()
    clip_bounds: list[tuple[int, int, float]] = []
    for su, uk0, uk1, du in u_spans:
        for sv, vk0, vk1, dv in v_spans:
            _, p_jac, _, _, _ = get_span_programs(su, sv)
            c_err = _bspline_surface_clip_error_bound(
                p_jac, u_lo, u_hi, v_lo, v_hi, du, dv, (uk0, uk1), (vk0, vk1)
            )
            if c_err is None or c_err > clip_limit:
                return None
            clip_bounds.append((su, sv, c_err))
    return clip_bounds


def _certify_clipped_bspline_spans(
    clip_bounds: Sequence[tuple[int, int, float]],
    get_span_programs: Callable[[int, int], _BSplineSpanPrograms],
    lo: float,
    hi: float,
    target_tolerance: float | None,
) -> float:
    piece_max = 0.0
    for su, sv, c_err in clip_bounds:
        _, _, d_fn, d_val, d_jac = get_span_programs(su, sv)
        sub_tol = (
            None
            if target_tolerance is None
            else max(
                0.0,
                float(np.nextafter(target_tolerance - c_err, -np.inf)),
            )
        )
        raw_b = _certify_vector_map_norm_interval(
            d_fn,
            lo,
            hi,
            (),
            target_tolerance=sub_tol,
            prepared_val=d_val,
            prepared_jac=d_jac,
            use_prepared_jac=(d_val is not None),
        )
        total_b = _add_clip_error(raw_b, c_err)
        if total_b > piece_max:
            piece_max = total_b
        if target_tolerance is not None and piece_max > target_tolerance:
            break
    return piece_max


def _enclosed_bspline_span_intersections(
    pcurve: AbstractCurve,
    pu: int,
    pv: int,
    nu: int,
    nv: int,
    u_knots: np.ndarray,
    v_knots: np.ndarray,
    lo: float,
    hi: float,
    depth: int,
    is_linear: bool,
    uv_prog: PreparedIntervalFunction | None,
    jac_uv: PreparedIntervalFunction | None,
) -> (
    tuple[
        tuple[float, float, float, float],
        list[tuple[int, float, float, float]],
        list[tuple[int, float, float, float]],
    ]
    | None
):
    uv_box = _enclose_pcurve_uv_box(
        pcurve,
        lo,
        hi,
        use_control_hull=(depth == 0),
        is_linear=is_linear,
        uv_prog=uv_prog,
        jac_uv=jac_uv,
    )
    if uv_box is not None:
        u_lo, u_hi, v_lo, v_hi = uv_box
        u_spans = _active_bspline_spans(u_knots, pu, nu, u_lo, u_hi)
        v_spans = _active_bspline_spans(v_knots, pv, nv, v_lo, v_hi)
        if depth == 0 and (
            len(u_spans) > 1
            or len(v_spans) > 1
            or any(item[3] > 0.0 for item in u_spans)
            or any(item[3] > 0.0 for item in v_spans)
        ):
            tight_box = _enclose_pcurve_uv_box(
                pcurve,
                lo,
                hi,
                use_control_hull=False,
                is_linear=is_linear,
                uv_prog=uv_prog,
                jac_uv=jac_uv,
            )
            if tight_box is not None:
                u_lo, u_hi, v_lo, v_hi = tight_box
                u_spans = _active_bspline_spans(u_knots, pu, nu, u_lo, u_hi)
                v_spans = _active_bspline_spans(v_knots, pv, nv, v_lo, v_hi)
        return (u_lo, u_hi, v_lo, v_hi), u_spans, v_spans
    return None


def _add_clip_error(raw_b: float, c_err: float, /) -> float:
    if c_err <= 0.0:
        return raw_b
    _, sum_hi = interval_add(
        (np.asarray(0.0, dtype=np.float64), np.asarray(raw_b, dtype=np.float64)),
        (np.asarray(0.0, dtype=np.float64), np.asarray(c_err, dtype=np.float64)),
    )
    return float(np.asarray(sum_hi, dtype=np.float64))


def _deboor_1d_dual(
    hom: list[_DualInterval],
    steps: list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]],
    t_dual: _DualInterval,
    /,
) -> _DualInterval:
    """Outward-rounded vectorized dual-interval Cox–de Boor using single-occurrence alpha."""
    d = list(hom)
    for row in steps:
        for j, k_lo_arr, inv_lo, inv_hi in row:
            t_shift = _id_sub(t_dual, _id_const(k_lo_arr))
            alpha = _id_scale(t_shift, inv_lo, inv_hi)
            delta = _id_sub(d[j], d[j - 1])
            d[j] = _id_add(d[j - 1], _id_mul(alpha, delta))
    return d[-1]


def _make_deboor_steps(
    knots: np.ndarray, degree: int, span: int, /
) -> list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]]:
    steps: list[list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]] = []
    one = np.asarray(1.0, dtype=np.float64)
    for r in range(1, degree + 1):
        row: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
        for j in range(degree, r - 1, -1):
            k_lo = np.asarray(float(knots[j + span - degree]), dtype=np.float64)
            k_hi = np.asarray(float(knots[j + 1 + span - r]), dtype=np.float64)
            den = interval_subtract((k_hi, k_hi), (k_lo, k_lo))
            inv_lo, inv_hi = _iv_pair(interval_divide((one, one), den))
            row.append((j, k_lo, inv_lo, inv_hi))
        steps.append(row)
    return steps


def _build_curve_dual_evaluator(
    curve: AbstractCurve, a: float, b: float, /
) -> Callable[[np.ndarray, np.ndarray], _DualInterval] | None:
    """Build a zero-trace vectorized NumPy dual-interval evaluator for common curves."""
    if isinstance(curve, BSplineCurve):
        knots = np.asarray(curve.knots, dtype=np.float64)
        degree = curve.degree
        ctrl = np.asarray(curve.control_points, dtype=np.float64)
        weights = np.asarray(curve.weights, dtype=np.float64)
        span = _find_bspline_span(knots, degree, ctrl.shape[0], a, b)
        if span is None:
            return None
        local_ctrl = ctrl[span - degree : span + 1]
        local_w = weights[span - degree : span + 1]
        is_rational = bool(np.any(local_w != 1.0))
        if is_rational:
            hom = [
                _id_const(
                    np.concatenate((local_ctrl[j] * local_w[j], (local_w[j],)))[None, :]
                )
                for j in range(degree + 1)
            ]
        else:
            hom = [_id_const(local_ctrl[j][None, :]) for j in range(degree + 1)]
        steps = _make_deboor_steps(knots, degree, span)

        def _eval_bspline(t_lo: np.ndarray, t_hi: np.ndarray) -> _DualInterval:
            tl = np.asarray(t_lo, dtype=np.float64).reshape((-1, 1))
            th = np.asarray(t_hi, dtype=np.float64).reshape((-1, 1))
            ones = np.ones_like(tl, dtype=np.float64)
            res = _deboor_1d_dual(hom, steps, (tl, th, ones, ones))
            if is_rational:
                num = (res[0][:, :-1], res[1][:, :-1], res[2][:, :-1], res[3][:, :-1])
                den = (res[0][:, -1:], res[1][:, -1:], res[2][:, -1:], res[3][:, -1:])
                return _id_div(num, den)
            return res

        return _eval_bspline

    if isinstance(curve, LineCurve):
        orig = _id_const(np.asarray(curve.origin, dtype=np.float64)[None, :])
        direc = _id_const(np.asarray(curve.direction, dtype=np.float64)[None, :])

        def _eval_line(t_lo: np.ndarray, t_hi: np.ndarray) -> _DualInterval:
            tl = np.asarray(t_lo, dtype=np.float64).reshape((-1, 1))
            th = np.asarray(t_hi, dtype=np.float64).reshape((-1, 1))
            ones = np.ones_like(tl, dtype=np.float64)
            return _id_add(orig, _id_mul((tl, th, ones, ones), direc))

        return _eval_line

    if isinstance(curve, ExactLineCurve):
        first_pt = np.asarray(curve.first, dtype=np.float64)[None, :]
        last_pt = np.asarray(curve.last, dtype=np.float64)[None, :]
        orig_e = _id_const(first_pt)
        diff_e = _id_sub(_id_const(last_pt), orig_e)

        def _eval_exact_line(t_lo: np.ndarray, t_hi: np.ndarray) -> _DualInterval:
            tl = np.asarray(t_lo, dtype=np.float64).reshape((-1, 1))
            th = np.asarray(t_hi, dtype=np.float64).reshape((-1, 1))
            ones = np.ones_like(tl, dtype=np.float64)
            return _id_add(orig_e, _id_mul((tl, th, ones, ones), diff_e))

        return _eval_exact_line

    if isinstance(curve, CircleCurve):
        ctr = _id_const(np.asarray(curve.center, dtype=np.float64)[None, :])
        r_val = _id_const(np.asarray(float(curve.radius), dtype=np.float64))
        ax1 = _id_mul(
            r_val, _id_const(np.asarray(curve.first_axis, dtype=np.float64)[None, :])
        )
        ax2 = _id_mul(
            r_val, _id_const(np.asarray(curve.second_axis, dtype=np.float64)[None, :])
        )

        def _eval_circle(t_lo: np.ndarray, t_hi: np.ndarray) -> _DualInterval:
            tl = np.asarray(t_lo, dtype=np.float64).reshape((-1, 1))
            th = np.asarray(t_hi, dtype=np.float64).reshape((-1, 1))
            ones = np.ones_like(tl, dtype=np.float64)
            sin_t, cos_t = _id_sin_cos((tl, th, ones, ones))
            return _id_add(ctr, _id_add(_id_mul(cos_t, ax1), _id_mul(sin_t, ax2)))

        return _eval_circle

    if isinstance(curve, EllipseCurve):
        ctr_e = _id_const(np.asarray(curve.center, dtype=np.float64)[None, :])
        ax1_e = _id_mul(
            _id_const(np.asarray(float(curve.first_radius), dtype=np.float64)),
            _id_const(np.asarray(curve.first_axis, dtype=np.float64)[None, :]),
        )
        ax2_e = _id_mul(
            _id_const(np.asarray(float(curve.second_radius), dtype=np.float64)),
            _id_const(np.asarray(curve.second_axis, dtype=np.float64)[None, :]),
        )

        def _eval_ellipse(t_lo: np.ndarray, t_hi: np.ndarray) -> _DualInterval:
            tl = np.asarray(t_lo, dtype=np.float64).reshape((-1, 1))
            th = np.asarray(t_hi, dtype=np.float64).reshape((-1, 1))
            ones = np.ones_like(tl, dtype=np.float64)
            sin_t, cos_t = _id_sin_cos((tl, th, ones, ones))
            return _id_add(ctr_e, _id_add(_id_mul(cos_t, ax1_e), _id_mul(sin_t, ax2_e)))

        return _eval_ellipse

    if isinstance(curve, ParabolaCurve):
        vtx = _id_const(np.asarray(curve.vertex, dtype=np.float64)[None, :])
        e1_p = _id_const(np.asarray(curve.first_axis, dtype=np.float64)[None, :])
        e2_p = _id_const(np.asarray(curve.second_axis, dtype=np.float64)[None, :])
        four_f = _id_const(np.asarray(4.0 * float(curve.focal_length), dtype=np.float64))

        def _eval_parabola(t_lo: np.ndarray, t_hi: np.ndarray) -> _DualInterval:
            tl = np.asarray(t_lo, dtype=np.float64).reshape((-1, 1))
            th = np.asarray(t_hi, dtype=np.float64).reshape((-1, 1))
            ones = np.ones_like(tl, dtype=np.float64)
            t_d = (tl, th, ones, ones)
            t_sq = _id_mul(t_d, t_d)
            return _id_add(
                vtx, _id_add(_id_mul(_id_div(t_sq, four_f), e1_p), _id_mul(t_d, e2_p))
            )

        return _eval_parabola

    if isinstance(curve, PeriodicPCurve):
        inner_p = _build_curve_dual_evaluator(curve.source_curve, a, b)
        if inner_p is None:
            return None
        off_p = _id_const(np.asarray(curve.offset_value, dtype=np.float64)[None, :])

        def _eval_periodic(t_lo: np.ndarray, t_hi: np.ndarray) -> _DualInterval:
            return _id_add(inner_p(t_lo, t_hi), off_p)

        return _eval_periodic

    if isinstance(curve, AffinePCurve):
        inner_a = _build_curve_dual_evaluator(curve.curve, a, b)
        if inner_a is None:
            return None
        mat_np = np.asarray(curve.matrix_value, dtype=np.float64)
        off_np = np.asarray(curve.offset_value, dtype=np.float64)
        m00 = _id_const(np.asarray(mat_np[0, 0], dtype=np.float64))
        m01 = _id_const(np.asarray(mat_np[0, 1], dtype=np.float64))
        m10 = _id_const(np.asarray(mat_np[1, 0], dtype=np.float64))
        m11 = _id_const(np.asarray(mat_np[1, 1], dtype=np.float64))
        b0 = _id_const(np.asarray(off_np[0], dtype=np.float64))
        b1 = _id_const(np.asarray(off_np[1], dtype=np.float64))

        def _eval_affine(t_lo: np.ndarray, t_hi: np.ndarray) -> _DualInterval:
            uv = inner_a(t_lo, t_hi)
            u_in = _id_slice(uv, 0)
            v_in = _id_slice(uv, 1)
            out0 = _id_add(_id_add(_id_mul(m00, u_in), _id_mul(m01, v_in)), b0)
            out1 = _id_add(_id_add(_id_mul(m10, u_in), _id_mul(m11, v_in)), b1)
            return _id_concat((out0, out1))

        return _eval_affine

    return None


def _build_bspline_surface_dual_evaluator(
    patch: BSplineSurfacePatch, su: int, sv: int, /
) -> Callable[[_DualInterval, _DualInterval], _DualInterval]:
    """Zero-trace vectorized NumPy dual-interval Cox–de Boor evaluator on one bi-span."""
    pu = patch.u_degree
    pv = patch.v_degree
    u_knots = np.asarray(patch.u_knots, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    weights = np.asarray(patch.weights, dtype=np.float64)
    local_ctrl = ctrl[su - pu : su + 1, sv - pv : sv + 1, :]
    local_w = weights[su - pu : su + 1, sv - pv : sv + 1]
    is_rational = bool(np.any(local_w != 1.0))
    if is_rational:
        grid_hom = [
            [
                _id_const(
                    np.concatenate((local_ctrl[i, j] * local_w[i, j], (local_w[i, j],)))[
                        None, :
                    ]
                )
                for j in range(pv + 1)
            ]
            for i in range(pu + 1)
        ]
    else:
        grid_hom = [
            [_id_const(local_ctrl[i, j][None, :]) for j in range(pv + 1)]
            for i in range(pu + 1)
        ]
    u_steps = _make_deboor_steps(u_knots, pu, su)
    v_steps = _make_deboor_steps(v_knots, pv, sv)

    def _eval_surf(u_dual: _DualInterval, v_dual: _DualInterval) -> _DualInterval:
        v_curve: list[_DualInterval] = []
        for j in range(pv + 1):
            col = [grid_hom[i][j] for i in range(pu + 1)]
            v_curve.append(_deboor_1d_dual(col, u_steps, u_dual))
        res = _deboor_1d_dual(v_curve, v_steps, v_dual)
        if is_rational:
            num = (res[0][:, :-1], res[1][:, :-1], res[2][:, :-1], res[3][:, :-1])
            den = (res[0][:, -1:], res[1][:, -1:], res[2][:, -1:], res[3][:, -1:])
            return _id_div(num, den)
        return res

    return _eval_surf


def _build_analytic_surface_dual_evaluator(
    patch: AbstractSurfacePatch, /
) -> Callable[[_DualInterval, _DualInterval], _DualInterval] | None:
    """Zero-trace dual-interval evaluator for analytic and placed surface families."""
    if isinstance(patch, PlanePatch):
        orig = _id_const(np.asarray(patch.origin, dtype=np.float64)[None, :])
        e1 = _id_const(np.asarray(patch.first_axis, dtype=np.float64)[None, :])
        e2 = _id_const(np.asarray(patch.second_axis, dtype=np.float64)[None, :])

        def _eval_plane(u_d: _DualInterval, v_d: _DualInterval) -> _DualInterval:
            return _id_add(orig, _id_add(_id_mul(u_d, e1), _id_mul(v_d, e2)))

        return _eval_plane

    if isinstance(patch, CylinderPatch):
        orig_c = _id_const(np.asarray(patch.origin, dtype=np.float64)[None, :])
        rad = _id_const(np.asarray(float(patch.radius), dtype=np.float64))
        re1 = _id_mul(
            rad, _id_const(np.asarray(patch.first_axis, dtype=np.float64)[None, :])
        )
        re2 = _id_mul(
            rad, _id_const(np.asarray(patch.second_axis, dtype=np.float64)[None, :])
        )
        ax = _id_const(np.asarray(patch.axis, dtype=np.float64)[None, :])

        def _eval_cyl(u_d: _DualInterval, v_d: _DualInterval) -> _DualInterval:
            sin_u, cos_u = _id_sin_cos(u_d)
            radial = _id_add(_id_mul(cos_u, re1), _id_mul(sin_u, re2))
            return _id_add(orig_c, _id_add(radial, _id_mul(v_d, ax)))

        return _eval_cyl

    if isinstance(patch, ConePatch):
        orig_k = _id_const(np.asarray(patch.origin, dtype=np.float64)[None, :])
        e1_k = _id_const(np.asarray(patch.first_axis, dtype=np.float64)[None, :])
        e2_k = _id_const(np.asarray(patch.second_axis, dtype=np.float64)[None, :])
        ax_k = _id_const(np.asarray(patch.axis, dtype=np.float64)[None, :])
        ref_r = _id_const(np.asarray(float(patch.reference_radius), dtype=np.float64))
        semi = np.asarray(float(patch.semi_angle), dtype=np.float64)
        try:
            tan_lo, tan_hi = _iv_pair(
                interval_divide(interval_sin((semi, semi)), interval_cos((semi, semi)))
            )
        except IntervalExtensionError:
            return None
        zeros = np.zeros_like(tan_lo, dtype=np.float64)
        tan_s: _DualInterval = (tan_lo, tan_hi, zeros, zeros)

        def _eval_cone(u_d: _DualInterval, v_d: _DualInterval) -> _DualInterval:
            sin_u, cos_u = _id_sin_cos(u_d)
            radial = _id_add(_id_mul(cos_u, e1_k), _id_mul(sin_u, e2_k))
            r_v = _id_add(ref_r, _id_mul(v_d, tan_s))
            return _id_add(orig_k, _id_add(_id_mul(v_d, ax_k), _id_mul(r_v, radial)))

        return _eval_cone

    if isinstance(patch, SpherePatch):
        ctr_s = _id_const(np.asarray(patch.center, dtype=np.float64)[None, :])
        r_s = _id_const(np.asarray(float(patch.radius), dtype=np.float64))
        re1_s = _id_mul(
            r_s, _id_const(np.asarray(patch.first_axis, dtype=np.float64)[None, :])
        )
        re2_s = _id_mul(
            r_s, _id_const(np.asarray(patch.second_axis, dtype=np.float64)[None, :])
        )
        rax_s = _id_mul(r_s, _id_const(np.asarray(patch.axis, dtype=np.float64)[None, :]))

        def _eval_sphere(u_d: _DualInterval, v_d: _DualInterval) -> _DualInterval:
            sin_u, cos_u = _id_sin_cos(u_d)
            sin_v, cos_v = _id_sin_cos(v_d)
            radial = _id_add(_id_mul(cos_u, re1_s), _id_mul(sin_u, re2_s))
            return _id_add(ctr_s, _id_add(_id_mul(cos_v, radial), _id_mul(sin_v, rax_s)))

        return _eval_sphere

    if isinstance(patch, TorusPatch):
        ctr_t = _id_const(np.asarray(patch.center, dtype=np.float64)[None, :])
        e1_t = _id_const(np.asarray(patch.first_axis, dtype=np.float64)[None, :])
        e2_t = _id_const(np.asarray(patch.second_axis, dtype=np.float64)[None, :])
        ax_t = _id_const(np.asarray(patch.axis, dtype=np.float64)[None, :])
        major = _id_const(np.asarray(float(patch.major_radius), dtype=np.float64))
        minor = _id_const(np.asarray(float(patch.minor_radius), dtype=np.float64))
        minor_ax = _id_mul(minor, ax_t)

        def _eval_torus(u_d: _DualInterval, v_d: _DualInterval) -> _DualInterval:
            sin_u, cos_u = _id_sin_cos(u_d)
            sin_v, cos_v = _id_sin_cos(v_d)
            ring = _id_add(major, _id_mul(minor, cos_v))
            radial = _id_add(_id_mul(cos_u, e1_t), _id_mul(sin_u, e2_t))
            return _id_add(
                ctr_t, _id_add(_id_mul(ring, radial), _id_mul(sin_v, minor_ax))
            )

        return _eval_torus

    if isinstance(patch, PlacedSurface):
        inner_placed = _build_analytic_surface_dual_evaluator(patch.definition)
        if inner_placed is None:
            return None
        rot = np.asarray(patch.rotation, dtype=np.float64)
        trans = np.asarray(patch.translation, dtype=np.float64)
        rows = [
            tuple(_id_const(np.asarray(rot[r, c], dtype=np.float64)) for c in range(3))
            for r in range(3)
        ]
        t_vec = tuple(_id_const(np.asarray(trans[r], dtype=np.float64)) for r in range(3))

        def _eval_placed(u_d: _DualInterval, v_d: _DualInterval) -> _DualInterval:
            p = inner_placed(u_d, v_d)
            px, py, pz = _id_slice(p, 0), _id_slice(p, 1), _id_slice(p, 2)
            out = [
                _id_add(
                    _id_add(
                        _id_add(_id_mul(rows[r][0], px), _id_mul(rows[r][1], py)),
                        _id_mul(rows[r][2], pz),
                    ),
                    t_vec[r],
                )
                for r in range(3)
            ]
            return _id_concat(out)

        return _eval_placed

    if isinstance(patch, ExtrusionSurface):
        if isinstance(
            patch.curve, (LineCurve, ExactLineCurve, CircleCurve, EllipseCurve)
        ):
            c_ext = _build_curve_dual_evaluator(patch.curve, 0.0, 1.0)
            if c_ext is not None:
                direc_e = _id_const(
                    np.asarray(patch.direction, dtype=np.float64)[None, :]
                )

                def _eval_extrusion(
                    u_d: _DualInterval, v_d: _DualInterval
                ) -> _DualInterval:
                    cv = c_ext(u_d[0], u_d[1])
                    dcv_lo, dcv_hi = _iv_pair(
                        interval_multiply((cv[2], cv[3]), (u_d[2], u_d[3]))
                    )
                    c_comp: _DualInterval = (cv[0], cv[1], dcv_lo, dcv_hi)
                    return _id_add(c_comp, _id_mul(v_d, direc_e))

                return _eval_extrusion

    if isinstance(patch, RevolutionSurface):
        if isinstance(
            patch.curve, (LineCurve, ExactLineCurve, CircleCurve, EllipseCurve)
        ):
            c_rev = _build_curve_dual_evaluator(patch.curve, 0.0, 1.0)
            if c_rev is not None:
                ax_orig = _id_const(
                    np.asarray(patch.axis_origin, dtype=np.float64)[None, :]
                )
                ax_dir = _id_const(
                    np.asarray(patch.axis_direction, dtype=np.float64)[None, :]
                )

                def _eval_rev(u_d: _DualInterval, v_d: _DualInterval) -> _DualInterval:
                    cv = c_rev(v_d[0], v_d[1])
                    dcv_lo, dcv_hi = _iv_pair(
                        interval_multiply((cv[2], cv[3]), (v_d[2], v_d[3]))
                    )
                    c_comp: _DualInterval = (cv[0], cv[1], dcv_lo, dcv_hi)
                    rel = _id_sub(c_comp, ax_orig)
                    axial = _id_mul(_id_dot3(rel, ax_dir), ax_dir)
                    radial = _id_sub(rel, axial)
                    perp = _id_cross3(ax_dir, radial)
                    sin_u, cos_u = _id_sin_cos(u_d)
                    return _id_add(
                        ax_orig,
                        _id_add(
                            axial,
                            _id_add(_id_mul(cos_u, radial), _id_mul(sin_u, perp)),
                        ),
                    )

                return _eval_rev

    if isinstance(patch, RuledSurface):
        if isinstance(
            patch.first, (LineCurve, ExactLineCurve, CircleCurve, EllipseCurve)
        ) and isinstance(
            patch.second, (LineCurve, ExactLineCurve, CircleCurve, EllipseCurve)
        ):
            c1_r = _build_curve_dual_evaluator(patch.first, 0.0, 1.0)
            c2_r = _build_curve_dual_evaluator(patch.second, 0.0, 1.0)
            if c1_r is not None and c2_r is not None:
                one_r = _id_const(np.asarray(1.0, dtype=np.float64))

                def _eval_ruled(u_d: _DualInterval, v_d: _DualInterval) -> _DualInterval:
                    p1 = c1_r(u_d[0], u_d[1])
                    dp1_lo, dp1_hi = _iv_pair(
                        interval_multiply((p1[2], p1[3]), (u_d[2], u_d[3]))
                    )
                    p2 = c2_r(u_d[0], u_d[1])
                    dp2_lo, dp2_hi = _iv_pair(
                        interval_multiply((p2[2], p2[3]), (u_d[2], u_d[3]))
                    )
                    q1: _DualInterval = (p1[0], p1[1], dp1_lo, dp1_hi)
                    q2: _DualInterval = (p2[0], p2[1], dp2_lo, dp2_hi)
                    return _id_add(_id_mul(_id_sub(one_r, v_d), q1), _id_mul(v_d, q2))

                return _eval_ruled

    return None


def _certify_dual_interval_norm(
    dual_fn: Callable[[np.ndarray, np.ndarray], _DualInterval],
    t0: float,
    t1: float,
    /,
    *,
    target_tolerance: float | None = None,
    max_depth: int = 12,
    max_boxes: int = 512,
) -> float:
    """Zero-trace outward-rounded MVT norm certifier over ``[t0, t1]``."""
    first, last = float(t0), float(t1)
    if not (isfinite(first) and isfinite(last) and first <= last):
        raise ValueError(
            f"Interval certification requires finite ordered bounds; got ({t0!r}, {t1!r})."
        )
    if first == last:
        pt = np.asarray([[first]], dtype=np.float64)
        lo, hi, _, _ = dual_fn(pt, pt)
        _, norm_hi = _interval_vec_norm_bounds(lo, hi)
        bound = float(norm_hi[0])
        if not isfinite(bound):
            raise ValueError("Interval certification produced a non-finite gap bound.")
        return bound

    grid = np.linspace(first, last, 9, dtype=np.float64)
    active_a = grid[:-1].reshape((-1, 1))
    active_b = grid[1:].reshape((-1, 1))

    def _step(
        a_box: np.ndarray, b_box: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        d_lo, d_hi, j_lo, j_hi = dual_fn(a_box, b_box)
        mid = np.minimum(np.maximum(0.5 * (a_box + b_box), a_box), b_box)
        fm_lo, fm_hi, _, _ = dual_fn(mid, mid)
        mid_norm_lo, _ = _interval_vec_norm_bounds(fm_lo, fm_hi)
        valid_mid = np.isfinite(mid_norm_lo)
        step_lower = float(np.max(mid_norm_lo[valid_mid])) if np.any(valid_mid) else 0.0
        ok = np.ones((a_box.shape[0],), dtype=np.bool_)
        lo, hi = _apply_mvt_intersection(
            a_box, b_box, mid, d_lo, d_hi, fm_lo, fm_hi, j_lo, j_hi, ok
        )
        return lo, hi, ok, step_lower

    return _refine_interval_norm_boxes(
        active_a,
        active_b,
        target_tolerance=target_tolerance,
        max_depth=max_depth,
        max_boxes=max_boxes,
        eval_step=_step,
    )


def _enclose_pcurve_uv_box_dual(
    pcurve: AbstractCurve,
    pc_dual: Callable[[np.ndarray, np.ndarray], _DualInterval],
    a: float,
    b: float,
    /,
    *,
    use_control_hull: bool = True,
    is_linear: bool = False,
) -> tuple[float, float, float, float] | None:
    """Zero-trace sound outward-rounded MVT UV enclosure for ``pcurve([a, b])``."""
    if use_control_hull:
        hull = _bspline_pcurve_hull_uv(pcurve, a, b)
        if hull is not None:
            return hull
    if is_linear:
        pts = np.asarray([[float(a)], [float(b)]], dtype=np.float64)
        lo_arr, hi_arr, _, _ = pc_dual(pts, pts)
        u_lo, u_hi = float(np.min(lo_arr[:, 0])), float(np.max(hi_arr[:, 0]))
        v_lo, v_hi = float(np.min(lo_arr[:, 1])), float(np.max(hi_arr[:, 1]))
        if isfinite(u_lo) and isfinite(u_hi) and isfinite(v_lo) and isfinite(v_hi):
            return u_lo, u_hi, v_lo, v_hi
        return None

    grid = np.linspace(float(a), float(b), 9, dtype=np.float64)
    a_arr = grid[:-1].reshape((-1, 1))
    b_arr = grid[1:].reshape((-1, 1))
    lo_arr, hi_arr, j_lo, j_hi = pc_dual(a_arr, b_arr)
    mid = np.minimum(np.maximum(0.5 * (a_arr + b_arr), a_arr), b_arr)
    fm_lo, fm_hi, _, _ = pc_dual(mid, mid)
    lo_t, hi_t = _apply_mvt_intersection(
        a_arr,
        b_arr,
        mid,
        lo_arr,
        hi_arr,
        fm_lo,
        fm_hi,
        j_lo,
        j_hi,
        np.ones((a_arr.shape[0],), dtype=np.bool_),
    )
    u_lo, u_hi = float(np.min(lo_t[:, 0])), float(np.max(hi_t[:, 0]))
    v_lo, v_hi = float(np.min(lo_t[:, 1])), float(np.max(hi_t[:, 1]))
    if isfinite(u_lo) and isfinite(u_hi) and isfinite(v_lo) and isfinite(v_hi):
        return u_lo, u_hi, v_lo, v_hi
    return None


def _bspline_surface_clip_error_dual(
    surf_dual: Callable[[_DualInterval, _DualInterval], _DualInterval],
    u_lo: float,
    u_hi: float,
    v_lo: float,
    v_hi: float,
    du: float,
    dv: float,
    dom_u: tuple[float, float],
    dom_v: tuple[float, float],
    /,
) -> float | None:
    """Zero-trace sound upper bound on ``sup ||P(clip(u, v)) - P(u, v)||`` on hull box."""
    if du == 0.0 and dv == 0.0:
        return 0.0
    cu_lo, cu_hi = min(max(u_lo, dom_u[0]), dom_u[1]), min(max(u_hi, dom_u[0]), dom_u[1])
    cv_lo, cv_hi = min(max(v_lo, dom_v[0]), dom_v[1]), min(max(v_hi, dom_v[0]), dom_v[1])
    bu_lo = np.asarray([[min(u_lo, cu_lo)]], dtype=np.float64)
    bu_hi = np.asarray([[max(u_hi, cu_hi)]], dtype=np.float64)
    bv_lo = np.asarray([[min(v_lo, cv_lo)]], dtype=np.float64)
    bv_hi = np.asarray([[max(v_hi, cv_hi)]], dtype=np.float64)
    ones = np.ones((1, 1), dtype=np.float64)
    zeros = np.zeros((1, 1), dtype=np.float64)
    lu = 0.0
    if du > 0.0:
        _, _, dpu_lo, dpu_hi = surf_dual(
            (bu_lo, bu_hi, ones, ones), (bv_lo, bv_hi, zeros, zeros)
        )
        _, lu_hi = _interval_vec_norm_bounds(dpu_lo, dpu_hi)
        lu = float(lu_hi[0])
        if not isfinite(lu):
            return None
    lv = 0.0
    if dv > 0.0:
        _, _, dpv_lo, dpv_hi = surf_dual(
            (bu_lo, bu_hi, zeros, zeros), (bv_lo, bv_hi, ones, ones)
        )
        _, lv_hi = _interval_vec_norm_bounds(dpv_lo, dpv_hi)
        lv = float(lv_hi[0])
        if not isfinite(lv):
            return None
    tu = interval_multiply(
        (np.asarray(0.0, dtype=np.float64), np.asarray(lu, dtype=np.float64)),
        (np.asarray(0.0, dtype=np.float64), np.asarray(du, dtype=np.float64)),
    )
    tv = interval_multiply(
        (np.asarray(0.0, dtype=np.float64), np.asarray(lv, dtype=np.float64)),
        (np.asarray(0.0, dtype=np.float64), np.asarray(dv, dtype=np.float64)),
    )
    _, total_hi = interval_add(tu, tv)
    bound = float(np.asarray(total_hi, dtype=np.float64))
    return bound if isfinite(bound) else None


def _certify_bspline_surface_piece_dual(
    patch: BSplineSurfacePatch,
    pcurve: AbstractCurve,
    c_dual: Callable[[np.ndarray, np.ndarray], _DualInterval],
    pc_dual: Callable[[np.ndarray, np.ndarray], _DualInterval],
    a: float,
    b: float,
    target_tolerance: float | None,
    /,
    *,
    max_splits: int = 64,
) -> float:
    """Zero-trace active-span worklist certifier for ``BSplineSurfacePatch``."""
    u_knots = np.asarray(patch.u_knots, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    pu, pv = patch.u_degree, patch.v_degree
    nu, nv = patch.control_points.shape[0], patch.control_points.shape[1]

    inner: AbstractCurve = pcurve
    while isinstance(inner, (PeriodicPCurve, AffinePCurve)):
        inner = inner.source_curve if isinstance(inner, PeriodicPCurve) else inner.curve
    is_linear = isinstance(inner, (LineCurve, ExactLineCurve))

    span_cache: dict[
        tuple[int, int], Callable[[_DualInterval, _DualInterval], _DualInterval]
    ] = {}

    def _get_surf_dual(
        su: int, sv: int
    ) -> Callable[[_DualInterval, _DualInterval], _DualInterval]:
        key = (su, sv)
        cached = span_cache.get(key)
        if cached is not None:
            return cached
        fn = _build_bspline_surface_dual_evaluator(patch, su, sv)
        span_cache[key] = fn
        return fn

    clip_limit = 0.25 * target_tolerance if target_tolerance is not None else 1.0e-6
    worklist: list[tuple[float, float, int]] = [(a, b, 0)]
    splits = 0
    worst = 0.0

    while worklist:
        lo, hi, depth = worklist.pop()
        uv_box = _enclose_pcurve_uv_box_dual(
            pcurve,
            pc_dual,
            lo,
            hi,
            use_control_hull=(depth == 0),
            is_linear=is_linear,
        )
        if uv_box is None:
            raise ValueError(
                "Interval certification failed to enclose B-spline surface p-curve."
            )
        u_lo, u_hi, v_lo, v_hi = uv_box
        u_spans = _active_bspline_spans(u_knots, pu, nu, u_lo, u_hi)
        v_spans = _active_bspline_spans(v_knots, pv, nv, v_lo, v_hi)
        if depth == 0 and (
            len(u_spans) > 1
            or len(v_spans) > 1
            or any(item[3] > 0.0 for item in u_spans)
            or any(item[3] > 0.0 for item in v_spans)
        ):
            tight_box = _enclose_pcurve_uv_box_dual(
                pcurve,
                pc_dual,
                lo,
                hi,
                use_control_hull=False,
                is_linear=is_linear,
            )
            if tight_box is not None:
                u_lo, u_hi, v_lo, v_hi = tight_box
                u_spans = _active_bspline_spans(u_knots, pu, nu, u_lo, u_hi)
                v_spans = _active_bspline_spans(v_knots, pv, nv, v_lo, v_hi)
        if not u_spans or not v_spans:
            raise ValueError(
                "Interval certification found no active B-spline surface spans."
            )

        candidates = [
            (su, sv, du, dv, (uk0, uk1), (vk0, vk1))
            for su, uk0, uk1, du in u_spans
            for sv, vk0, vk1, dv in v_spans
        ]
        clip_bounds: list[tuple[int, int, float]] = []
        needs_bisect = False
        for su, sv, du, dv, dom_u, dom_v in candidates:
            surf_dual = _get_surf_dual(su, sv)
            c_err = _bspline_surface_clip_error_dual(
                surf_dual, u_lo, u_hi, v_lo, v_hi, du, dv, dom_u, dom_v
            )
            if c_err is None or c_err > clip_limit:
                needs_bisect = True
                break
            clip_bounds.append((su, sv, c_err))

        mid = 0.5 * (lo + hi)
        if needs_bisect and splits < max_splits and lo < mid < hi:
            splits += 1
            worklist.append((mid, hi, depth + 1))
            worklist.append((lo, mid, depth + 1))
            continue
        if needs_bisect:
            clip_bounds = []
            for su, sv, du, dv, dom_u, dom_v in candidates:
                surf_dual = _get_surf_dual(su, sv)
                c_err = _bspline_surface_clip_error_dual(
                    surf_dual, u_lo, u_hi, v_lo, v_hi, du, dv, dom_u, dom_v
                )
                if c_err is None:
                    raise ValueError(
                        "Interval certification could not bound B-spline clip error."
                    )
                clip_bounds.append((su, sv, c_err))

        piece_max = 0.0
        for su, sv, c_err in clip_bounds:
            surf_dual = _get_surf_dual(su, sv)

            def _diff_dual(
                t_lo_in: np.ndarray,
                t_hi_in: np.ndarray,
                *,
                _s_dual: Callable[
                    [_DualInterval, _DualInterval], _DualInterval
                ] = surf_dual,
            ) -> _DualInterval:
                uv = pc_dual(t_lo_in, t_hi_in)
                return _id_sub(
                    _s_dual(_id_slice(uv, 0), _id_slice(uv, 1)), c_dual(t_lo_in, t_hi_in)
                )

            sub_tol = (
                None
                if target_tolerance is None
                else max(0.0, float(np.nextafter(target_tolerance - c_err, -np.inf)))
            )
            raw_b = _certify_dual_interval_norm(
                _diff_dual, lo, hi, target_tolerance=sub_tol
            )
            total_b = _add_clip_error(raw_b, c_err)
            if total_b > piece_max:
                piece_max = total_b
            if target_tolerance is not None and piece_max > target_tolerance:
                break
        exceeds_goal = (
            piece_max > target_tolerance
            if target_tolerance is not None
            else piece_max > 1.0e-6
        )
        if (
            len(clip_bounds) > 1
            and exceeds_goal
            and splits < max_splits
            and lo < mid < hi
        ):
            splits += 1
            worklist.append((mid, hi, depth + 1))
            worklist.append((lo, mid, depth + 1))
            continue
        if piece_max > worst:
            worst = piece_max
        if target_tolerance is not None and worst > target_tolerance:
            return worst

    return worst


def certify_curve_surface_gap_interval(
    curve: AbstractCurve,
    pcurve: AbstractCurve,
    patch: AbstractSurfacePatch,
    t0: float,
    t1: float,
    /,
    *,
    target_tolerance: float | None = None,
) -> float:
    """Certify a continuous outward-rounded upper bound on ``||S(P(t)) - C(t)||``."""
    first, last = float(t0), float(t1)
    breaks = sorted(
        {
            first,
            last,
            *(
                float(k)
                for k in (
                    _collect_curve_breakpoints(curve, first, last)
                    + _collect_curve_breakpoints(pcurve, first, last)
                    + _surface_span_breakpoints_for_pcurve(patch, pcurve, first, last)
                )
                if first < float(k) < last
            ),
        }
    )
    spans = (
        [(first, last)]
        if len(breaks) <= 1
        else [(breaks[i], breaks[i + 1]) for i in range(len(breaks) - 1)]
    )
    analytic_dual = _build_analytic_surface_dual_evaluator(patch)
    worst = 0.0
    for a, b in spans:
        c_dual = _build_curve_dual_evaluator(curve, a, b)
        pc_dual = _build_curve_dual_evaluator(pcurve, a, b)
        if (
            isinstance(patch, BSplineSurfacePatch)
            and c_dual is not None
            and pc_dual is not None
        ):
            span_bound = _certify_bspline_surface_piece_dual(
                patch, pcurve, c_dual, pc_dual, a, b, target_tolerance
            )
        elif analytic_dual is not None and c_dual is not None and pc_dual is not None:

            def _analytic_diff_dual(
                t_lo_in: np.ndarray,
                t_hi_in: np.ndarray,
                *,
                _s_dual: Callable[
                    [_DualInterval, _DualInterval], _DualInterval
                ] = analytic_dual,
                _pc_d: Callable[[np.ndarray, np.ndarray], _DualInterval] = pc_dual,
                _c_d: Callable[[np.ndarray, np.ndarray], _DualInterval] = c_dual,
            ) -> _DualInterval:
                uv = _pc_d(t_lo_in, t_hi_in)
                return _id_sub(
                    _s_dual(_id_slice(uv, 0), _id_slice(uv, 1)), _c_d(t_lo_in, t_hi_in)
                )

            span_bound = _certify_dual_interval_norm(
                _analytic_diff_dual, a, b, target_tolerance=target_tolerance
            )
        else:
            c_eval = _curve_span_evaluator(curve, a, b)
            pc_eval = _curve_span_evaluator(pcurve, a, b)
            if isinstance(patch, BSplineSurfacePatch):
                span_bound = _certify_bspline_surface_piece(
                    patch, pcurve, c_eval, pc_eval, a, b, target_tolerance
                )
            else:

                def _diff(
                    x: Array,
                    *,
                    _pc_eval: Callable[[Array], Array] = pc_eval,
                    _c_eval: Callable[[Array], Array] = c_eval,
                ) -> Array:
                    t = x[0]
                    return patch.evaluate(_pc_eval(t)) - _c_eval(t)

                span_bound = _certify_vector_map_norm_interval(
                    _diff, a, b, (), target_tolerance=target_tolerance
                )
        if span_bound > worst:
            worst = span_bound
        if target_tolerance is not None and worst > target_tolerance:
            return worst
    return worst


def certify_curve_plane_gap_interval(
    curve: AbstractCurve,
    patch: PlanePatch,
    t0: float,
    t1: float,
    /,
    *,
    target_tolerance: float | None = None,
) -> float:
    """Certify a continuous outward-rounded upper bound on distance from ``C(t)`` to ``patch``."""
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        p_o = tuple(
            Fraction(float(v)) for v in np.asarray(patch.origin, dtype=np.float64)
        )
        p_e1 = tuple(
            Fraction(float(v)) for v in np.asarray(patch.first_axis, dtype=np.float64)
        )
        p_e2 = tuple(
            Fraction(float(v)) for v in np.asarray(patch.second_axis, dtype=np.float64)
        )
        p_n = (
            p_e1[1] * p_e2[2] - p_e1[2] * p_e2[1],
            p_e1[2] * p_e2[0] - p_e1[0] * p_e2[2],
            p_e1[0] * p_e2[1] - p_e1[1] * p_e2[0],
        )
        if any(comp != 0 for comp in p_n):
            if isinstance(curve, ExactLineCurve):
                c_o = curve.first_exact
                c_d = tuple(
                    b - a
                    for a, b in zip(curve.first_exact, curve.last_exact, strict=True)
                )
            else:
                c_o = tuple(
                    Fraction(float(v)) for v in np.asarray(curve.origin, dtype=np.float64)
                )
                c_d = tuple(
                    Fraction(float(v))
                    for v in np.asarray(curve.direction, dtype=np.float64)
                )
            if (
                len(c_o) == 3
                and len(c_d) == 3
                and all(
                    sum(
                        (c_o[k] + Fraction(float(t_end)) * c_d[k] - p_o[k]) * p_n[k]
                        for k in range(3)
                    )
                    == 0
                    for t_end in (t0, t1)
                )
            ):
                return 0.0

    origin_np = np.asarray(patch.origin, dtype=np.float64)[None, :]
    e1_np = np.asarray(patch.first_axis, dtype=np.float64)[None, :]
    e2_np = np.asarray(patch.second_axis, dtype=np.float64)[None, :]
    orig_d = _id_const(origin_np)
    e1_d = _id_const(e1_np)
    e2_d = _id_const(e2_np)
    g11_d = _id_dot3(e1_d, e1_d)
    g12_d = _id_dot3(e1_d, e2_d)
    g22_d = _id_dot3(e2_d, e2_d)
    det_d = _id_sub(_id_mul(g11_d, g22_d), _id_mul(g12_d, g12_d))

    def _plane_diff_dual(pt: _DualInterval) -> _DualInterval:
        rel = _id_sub(pt, orig_d)
        r1 = _id_dot3(rel, e1_d)
        r2 = _id_dot3(rel, e2_d)
        u = _id_div(_id_sub(_id_mul(g22_d, r1), _id_mul(g12_d, r2)), det_d)
        v = _id_div(_id_sub(_id_mul(g11_d, r2), _id_mul(g12_d, r1)), det_d)
        proj = _id_add(orig_d, _id_add(_id_mul(u, e1_d), _id_mul(v, e2_d)))
        return _id_sub(pt, proj)

    if isinstance(curve, (LineCurve, ExactLineCurve)):
        c_lin = _build_curve_dual_evaluator(curve, float(t0), float(t1))
        if c_lin is not None:
            pts = np.asarray([[float(t0)], [float(t1)]], dtype=np.float64)
            diff_d = _plane_diff_dual(c_lin(pts, pts))
            _, norm_hi = _interval_vec_norm_bounds(diff_d[0], diff_d[1])
            bound = float(np.max(norm_hi))
            if not isfinite(bound):
                raise ValueError(
                    "Curve-to-plane certification produced a non-finite bound."
                )
            return bound

    origin = jnp.asarray(patch.origin, dtype=jnp.float64)
    e1 = jnp.asarray(patch.first_axis, dtype=jnp.float64)
    e2 = jnp.asarray(patch.second_axis, dtype=jnp.float64)
    g11 = jnp.dot(e1, e1)
    g12 = jnp.dot(e1, e2)
    g22 = jnp.dot(e2, e2)
    det = g11 * g22 - g12 * g12

    def _plane_diff(pt: Array) -> Array:
        rel = pt - origin
        r1 = jnp.dot(rel, e1)
        r2 = jnp.dot(rel, e2)
        u = (g22 * r1 - g12 * r2) / det
        v = (g11 * r2 - g12 * r1) / det
        proj = origin + u * e1 + v * e2
        return pt - proj

    first, last = float(t0), float(t1)
    breaks = sorted(
        {
            first,
            last,
            *(
                float(k)
                for k in _collect_curve_breakpoints(curve, first, last)
                if first < float(k) < last
            ),
        }
    )
    spans = (
        [(first, last)]
        if len(breaks) <= 1
        else [(breaks[i], breaks[i + 1]) for i in range(len(breaks) - 1)]
    )
    worst = 0.0
    for a, b in spans:
        c_dual = _build_curve_dual_evaluator(curve, a, b)
        if c_dual is not None:
            span_bound = _certify_dual_interval_norm(
                lambda tl, th, _c=c_dual: _plane_diff_dual(_c(tl, th)),
                a,
                b,
                target_tolerance=target_tolerance,
            )
        else:
            c_eval = _curve_span_evaluator(curve, a, b)

            def _span_plane_diff(
                x: Array, *, _c_eval: Callable[[Array], Array] = c_eval
            ) -> Array:
                return _plane_diff(_c_eval(x[0]))

            span_bound = _certify_vector_map_norm_interval(
                _span_plane_diff, a, b, (), target_tolerance=target_tolerance
            )
        if span_bound > worst:
            worst = span_bound
        if target_tolerance is not None and worst > target_tolerance:
            return worst
    return worst


def certify_curve_pair_hausdorff_interval(
    curve_a: AbstractCurve,
    ta0: float,
    ta1: float,
    curve_b: AbstractCurve,
    tb0: float,
    tb1: float,
    /,
    *,
    reversed_b: bool = False,
    target_tolerance: float | None = None,
) -> float:
    """Certify a sound upper bound on ``sup_{s in [0, 1]} ||C_a(ta(s)) - C_b(tb(s))||``."""
    a0, a1 = float(ta0), float(ta1)
    b_start = float(tb1 if reversed_b else tb0)
    b_end = float(tb0 if reversed_b else tb1)

    if isinstance(curve_a, (LineCurve, ExactLineCurve)) and isinstance(
        curve_b, (LineCurve, ExactLineCurve)
    ):
        da = _build_curve_dual_evaluator(curve_a, min(a0, a1), max(a0, a1))
        db = _build_curve_dual_evaluator(
            curve_b, min(b_start, b_end), max(b_start, b_end)
        )
        if da is not None and db is not None:
            pts_a = np.asarray([[a0], [a1]], dtype=np.float64)
            pts_b = np.asarray([[b_start], [b_end]], dtype=np.float64)
            diff_d = _id_sub(da(pts_a, pts_a), db(pts_b, pts_b))
            _, norm_hi = _interval_vec_norm_bounds(diff_d[0], diff_d[1])
            bound = float(np.max(norm_hi))
            if not isfinite(bound):
                raise ValueError(
                    "Line-pair distance certification produced a non-finite bound."
                )
            return bound

    s_breaks: list[float] = [0.0, 1.0]
    if a1 != a0:
        for k in _collect_curve_breakpoints(curve_a, min(a0, a1), max(a0, a1)):
            s_val = (k - a0) / (a1 - a0)
            if 0.0 < s_val < 1.0:
                s_breaks.append(float(s_val))
    if b_end != b_start:
        for k in _collect_curve_breakpoints(
            curve_b, min(b_start, b_end), max(b_start, b_end)
        ):
            s_val = (k - b_start) / (b_end - b_start)
            if 0.0 < s_val < 1.0:
                s_breaks.append(float(s_val))
    s_sorted = sorted(set(s_breaks))
    worst = 0.0
    for idx in range(len(s_sorted) - 1):
        s0, s1 = s_sorted[idx], s_sorted[idx + 1]
        ta_lo = a0 + s0 * (a1 - a0)
        ta_hi = a0 + s1 * (a1 - a0)
        tb_lo = b_start + s0 * (b_end - b_start)
        tb_hi = b_start + s1 * (b_end - b_start)
        eval_a = _curve_span_evaluator(curve_a, min(ta_lo, ta_hi), max(ta_lo, ta_hi))
        eval_b = _curve_span_evaluator(curve_b, min(tb_lo, tb_hi), max(tb_lo, tb_hi))

        def _span_diff(
            x: Array,
            *,
            _eval_a: Callable[[Array], Array] = eval_a,
            _eval_b: Callable[[Array], Array] = eval_b,
        ) -> Array:
            s = x[0]
            return _eval_a(a0 + s * (a1 - a0)) - _eval_b(b_start + s * (b_end - b_start))

        span_bound = _certify_vector_map_norm_interval(
            _span_diff, s0, s1, (), target_tolerance=target_tolerance
        )
        if span_bound > worst:
            worst = span_bound
        if target_tolerance is not None and worst > target_tolerance:
            return worst
    return worst


# ----------------------------------------- batch & hybrid B-Rep gap certifier


def _validate_declared_gap_limit(value: object, /) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(
            "Declared face-gap limits must be finite nonnegative real scalars."
        )
    return float(value)


def _try_native_batch_coedge_gaps(
    geometry: BRepGeometry,
    patches: tuple[AbstractSurfacePatch, ...],
    coedge_faces: list[int],
    ranges: np.ndarray,
    targets: list[float | None],
    /,
) -> dict[int, tuple[int, float, float]]:
    """Run parallel C++20 ``cad_certify_coedge_gaps_batch`` on all eligible coedges."""
    if not meshcore_available():
        return {}
    from .._meshcore import cad_certify_coedge_gaps_batch
    from ..geometry.brep._native_bundle import CadBundleSupportError

    active_coedges: list[int] = []
    unique_surfaces: dict[int, int] = {}
    unique_curves: dict[int, int] = {}
    surface_list: list[AbstractSurfacePatch] = []
    curve_list: list[AbstractCurve] = []
    coedge_specs: list[tuple[int, int, int, int, float, float, float]] = []

    for coedge, edge in enumerate(geometry.coedge_edges):
        curve_index = geometry.edge_curves[edge]
        if curve_index < 0:
            continue
        face = coedge_faces[coedge]
        patch = patches[face]
        curve = geometry.curves[curve_index]
        pcurve = geometry.pcurves[coedge]
        first, last = float(ranges[edge, 0]), float(ranges[edge, 1])
        if not (isfinite(first) and isfinite(last) and first < last):
            continue
        s_key = id(patch)
        s_pos = unique_surfaces.get(s_key)
        if s_pos is None:
            s_pos = len(surface_list)
            unique_surfaces[s_key] = s_pos
            surface_list.append(patch)
        c_key = id(curve)
        c_pos = unique_curves.get(c_key)
        if c_pos is None:
            c_pos = len(curve_list)
            unique_curves[c_key] = c_pos
            curve_list.append(curve)
        p_key = id(pcurve)
        p_pos = unique_curves.get(p_key)
        if p_pos is None:
            p_pos = len(curve_list)
            unique_curves[p_key] = p_pos
            curve_list.append(pcurve)
        tol = targets[coedge]
        batch_tol = 1.0e-11 if tol is None else max(0.0, float(tol))
        active_coedges.append(coedge)
        coedge_specs.append((coedge, c_pos, p_pos, s_pos, first, last, batch_tol))

    if not coedge_specs:
        return {}

    try:
        cad_model, coeff_lo, coeff_hi, s_nodes, c_nodes = (
            entity_model_with_coefficient_bounds(surface_list, curve_list)
        )
    except (CadBundleSupportError, TypeError, ValueError):
        return {}

    n_batch = len(coedge_specs)
    c3d_arr = np.empty((n_batch,), dtype=np.int32)
    pc_arr = np.empty((n_batch,), dtype=np.int32)
    sf_arr = np.empty((n_batch,), dtype=np.int32)
    t0_arr = np.empty((n_batch,), dtype=np.float64)
    t1_arr = np.empty((n_batch,), dtype=np.float64)
    tol_arr = np.empty((n_batch,), dtype=np.float64)
    for idx, (_, c_pos, p_pos, s_pos, first, last, batch_tol) in enumerate(coedge_specs):
        c3d_arr[idx] = c_nodes[c_pos]
        pc_arr[idx] = c_nodes[p_pos]
        sf_arr[idx] = s_nodes[s_pos]
        t0_arr[idx] = first
        t1_arr[idx] = last
        tol_arr[idx] = batch_tol

    try:
        res = cad_certify_coedge_gaps_batch(
            cad_model,
            c3d_arr,
            pc_arr,
            sf_arr,
            t0_arr,
            t1_arr,
            tol_arr,
            coeff_lo=coeff_lo,
            coeff_hi=coeff_hi,
            max_depth=10,
            parallelism=None,
        )
    except (ValueError, RuntimeError):
        return {}

    out: dict[int, tuple[int, float, float]] = {}
    for idx, coedge in enumerate(active_coedges):
        out[coedge] = (
            int(res.status_flags[idx]),
            float(res.gap_lo[idx]),
            float(res.gap_hi[idx]),
        )
    return out


def certify_brep_coedge_face_gap_bounds(
    geometry: BRepGeometry,
    patches: tuple[AbstractSurfacePatch, ...],
    parameter_bounds: np.ndarray,
    /,
    *,
    declared_bounds: tuple[float, ...] | None = None,
    max_tolerance: float | None = None,
) -> tuple[float, ...]:
    """Independently certify every coedge's actual stored ``pcurve`` face gap.

    Executes C++20 parallel outward-rounded interval certification across all
    eligible coedges first, short-circuiting pure-Python ``Fraction`` replay
    whenever native binary64 interval bounds already certify within tolerance.
    Escalates to exact algebraic replay and dual-interval refinement only for
    unresolved, exact-zero, or non-native coedges, and fails closed if any
    declared limit or tolerance ceiling is exceeded.
    """
    from .._meshcore import CAD_COEDGE_GAP_CERTIFIED
    from ..geometry.brep._conic_gaps import native_face_gap_squared
    from ..geometry.brep._correspondence import (
        _exact_spline_boundary_lift,
        _exact_spline_rectangle_bounds,
    )
    from ..geometry.brep._exact import square_root_interval

    if len(patches) != len(geometry.face_loops):
        raise ValueError("Face-gap certification requires one patch per source face.")
    bounds_arr = np.asarray(parameter_bounds, dtype=np.float64)
    if bounds_arr.shape != (len(patches), 2, 2):
        raise ValueError("parameter_bounds must contain one 2D box per source face.")
    n_coedges = len(geometry.coedge_edges)
    declared_floats: tuple[float, ...] | None = None
    if declared_bounds is not None:
        if len(declared_bounds) != n_coedges:
            raise ValueError(
                "Declared face-gap bounds must align with every source coedge."
            )
        declared_floats = tuple(
            _validate_declared_gap_limit(value) for value in declared_bounds
        )

    coedge_faces = [-1] * n_coedges
    for face, loops in enumerate(geometry.face_loops):
        for loop in loops:
            for coedge in loop:
                if coedge_faces[coedge] not in (-1, face):
                    raise ValueError(
                        "Each source coedge must belong to exactly one face."
                    )
                coedge_faces[coedge] = face
    for coedge, face in enumerate(coedge_faces):
        if face < 0:
            raise ValueError("Every source coedge must belong to a face.")

    ranges = np.asarray(geometry.edge_ranges, dtype=np.float64)
    targets: list[float | None] = []
    for coedge in range(n_coedges):
        target = None if declared_floats is None else declared_floats[coedge]
        if max_tolerance is not None:
            target = max_tolerance if target is None else min(target, max_tolerance)
        targets.append(target)

    native_results = _try_native_batch_coedge_gaps(
        geometry, patches, coedge_faces, ranges, targets
    )

    rectangle_bounds: dict[
        int, tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]] | None
    ] = {}
    certified: list[float] = []
    for coedge, edge in enumerate(geometry.coedge_edges):
        curve_index = geometry.edge_curves[edge]
        if curve_index < 0:
            bound = 0.0
        else:
            target = targets[coedge]
            native = native_results.get(coedge)
            bound_opt: float | None = None
            if native is not None:
                status, _, gap_hi = native
                if isfinite(gap_hi) and gap_hi == 0.0:
                    bound_opt = 0.0
                elif (
                    status == CAD_COEDGE_GAP_CERTIFIED
                    and target is not None
                    and target > 0.0
                    and isfinite(gap_hi)
                    and gap_hi <= target
                ):
                    bound_opt = gap_hi

            if bound_opt is None:
                face = coedge_faces[coedge]
                curve = geometry.curves[curve_index]
                pcurve = geometry.pcurves[coedge]
                patch = patches[face]
                first, last = float(ranges[edge, 0]), float(ranges[edge, 1])
                region = SurfaceRegion(patch, bounds_arr[face])
                squared: Fraction | None
                if exact_source_lift(curve, pcurve, region, first, last):
                    squared = Fraction(0)
                else:
                    if face not in rectangle_bounds:
                        loops = geometry.face_loops[face]
                        boundary = (
                            tuple(
                                (
                                    geometry.pcurves[used],
                                    float(ranges[geometry.coedge_edges[used], 0]),
                                    float(ranges[geometry.coedge_edges[used], 1]),
                                )
                                for used in loops[0]
                            )
                            if len(loops) == 1
                            else ()
                        )
                        rectangle_bounds[face] = _exact_spline_rectangle_bounds(
                            region, boundary
                        )
                    exact_box = rectangle_bounds[face]
                    if exact_box is not None and _exact_spline_boundary_lift(
                        curve, pcurve, region, first, last, exact_region_bounds=exact_box
                    ):
                        squared = Fraction(0)
                    else:
                        squared = native_face_gap_squared(
                            curve, pcurve, region, first, last
                        )
                if squared is not None:
                    bound_opt = square_root_interval(squared)[1]
                elif (
                    native is not None
                    and native[0] == CAD_COEDGE_GAP_CERTIFIED
                    and isfinite(native[2])
                    and (target is None or native[2] <= target)
                ):
                    bound_opt = native[2]
                else:
                    bound_opt = certify_curve_surface_gap_interval(
                        curve, pcurve, patch, first, last, target_tolerance=target
                    )
            bound = bound_opt

        if declared_floats is not None and bound > declared_floats[coedge]:
            raise ValueError(
                f"Declared face-gap limit for coedge {coedge} ({declared_floats[coedge]:.3e}) "
                f"does not cover its recomputed source gap ({bound:.3e})."
            )
        if max_tolerance is not None and bound > max_tolerance:
            raise ValueError(
                f"Recomputed face gap for coedge {coedge} ({bound:.3e}) exceeds "
                f"tolerance ({max_tolerance:.3e})."
            )
        certified.append(float(bound))
    return tuple(certified)


def _bind_stage_face_gap_bounds(
    geometry: BRepGeometry,
    patches: tuple[AbstractSurfacePatch, ...],
    parameter_bounds: np.ndarray,
    maximum_gap: float,
    /,
) -> BRepGeometry:
    """Publish only independently proved gaps within the import requirement."""
    from ..geometry.brep._model import (
        _certify_edge_face_gap_bounds,
        _validate_degenerate_coedge_poles,
    )

    if not isfinite(maximum_gap) or maximum_gap < 0.0:
        raise ValueError("The import gap requirement must be finite and nonnegative.")
    _validate_degenerate_coedge_poles(geometry, patches)
    bounds = _certify_edge_face_gap_bounds(
        geometry,
        patches,
        parameter_bounds=parameter_bounds,
        exact_unsupported=False,
        certified_degenerate_coedges=True,
    )
    if bounds is None:
        raise ExactFaceGapProofUnsupportedError(
            "No exact source face-gap proof supports every coedge in this stage."
        )
    if any(bound > maximum_gap for bound in bounds):
        raise ValueError("Source face gaps exceed the declared import tolerance.")
    if not any(bounds):
        return geometry
    return BRepGeometry(
        vertex_points=geometry.vertex_points,
        vertex_exact_points=geometry.vertex_exact_points,
        vertex_roots=geometry.vertex_roots,
        edge_endpoint_roots=geometry.edge_endpoint_roots,
        coedge_endpoint_roots=geometry.coedge_endpoint_roots,
        edge_vertex_gap_bounds=geometry.edge_vertex_gap_bounds,
        edge_face_gap_bounds=bounds,
        curves=geometry.curves,
        edge_curves=geometry.edge_curves,
        edge_ranges=geometry.edge_ranges,
        edge_vertices=geometry.edge_vertices,
        pcurves=geometry.pcurves,
        coedge_edges=geometry.coedge_edges,
        coedge_senses=geometry.coedge_senses,
        face_loops=geometry.face_loops,
        shell_faces=geometry.shell_faces,
        shell_orientations=geometry.shell_orientations,
        solid_shells=geometry.solid_shells,
        assembly_graph=geometry.assembly_graph,
    )


def _gap_entity_bounds(
    model: BRepModel,
    patches: Sequence[AbstractSurfacePatch] | None = None,
    /,
    *,
    verified_face_gaps: tuple[float, ...] | None = None,
) -> dict[BRepEntityId, float]:
    """Map certified source gaps using the model or an exact exported surface bank."""
    model.require_current()
    geometry = model.geometry
    patches_ = model.patches if patches is None else tuple(patches)
    if len(patches_) != len(model.patches):
        raise CadCodecInvariantError(
            "CAD gap certification requires one surface carrier per source face."
        )
    bounds: dict[BRepEntityId, float] = {}

    def admit(kind: str, index: int, value: float, /) -> None:
        entity = BRepEntityId(model.source_id, model.source_revision, kind, index)
        bounds[entity] = max(bounds.get(entity, 0.0), float(value))

    vertex_errors = np.asarray(geometry.vertex_evaluation_bounds, dtype=np.float64)
    for vertex, value in enumerate(vertex_errors):
        admit("vertex", vertex, float(value))

    endpoint_gaps = geometry.edge_vertex_gap_bounds
    if endpoint_gaps is None:
        endpoint_gaps = ((0.0, 0.0),) * len(geometry.edge_curves)
    coedge_faces = [-1] * len(geometry.coedge_edges)
    for face, loops in enumerate(geometry.face_loops):
        for loop in loops:
            for coedge in loop:
                if coedge_faces[coedge] not in (-1, face):
                    raise ValueError("A source coedge must belong to exactly one face.")
                coedge_faces[coedge] = face
    edge_coedges: list[list[int]] = [[] for _ in range(len(geometry.edge_curves))]
    for coedge, edge in enumerate(geometry.coedge_edges):
        if coedge_faces[coedge] < 0:
            raise ValueError("A source coedge must belong to a face.")
        edge_coedges[edge].append(coedge)

    from ..geometry.brep._model import _validate_degenerate_coedge_poles

    if patches is not None:
        from ..geometry.brep._patches import _validate_surface_source_shadows

        for patch in patches_:
            _validate_surface_source_shadows(patch)
        _validate_degenerate_coedge_poles(geometry, patches_)

    if (
        patches is None
        and verified_face_gaps is not None
        and len(verified_face_gaps) == len(geometry.coedge_edges)
    ):
        face_gaps: tuple[float, ...] = verified_face_gaps
    else:
        face_gaps = certify_brep_coedge_face_gap_bounds(
            geometry,
            patches_,
            np.asarray(model.parameter_bounds, dtype=np.float64),
            declared_bounds=geometry.edge_face_gap_bounds,
        )

    face_bounds = [0.0] * len(patches_)
    edge_face_bounds = [0.0] * len(geometry.edge_curves)
    for coedge, value in enumerate(face_gaps):
        face = coedge_faces[coedge]
        edge = geometry.coedge_edges[coedge]
        face_bounds[face] = max(face_bounds[face], float(value))
        edge_face_bounds[edge] = max(edge_face_bounds[edge], float(value))
    for edge, endpoint_pair in enumerate(endpoint_gaps):
        endpoint_bound = max(float(endpoint_pair[0]), float(endpoint_pair[1]))
        for vertex, value in zip(
            geometry.edge_vertices[edge], endpoint_pair, strict=True
        ):
            admit("vertex", vertex, float(value))
        admit("edge", edge, max(endpoint_bound, edge_face_bounds[edge]))
    for face, value in enumerate(face_bounds):
        admit("face", face, value)
    return bounds


@final
class CadImportToleranceEvidence(StrictModule, NonTrainableState):
    """Record native gap bounds and separately carried source uncertainty envelopes."""

    entities: tuple[BRepEntityId, ...] = eqx.field(static=True)
    certified_bounds: tuple[float | None, ...] = eqx.field(static=True)
    source_bounds: tuple[float | None, ...] = eqx.field(static=True)
    upper_bounds: tuple[float | None, ...] = eqx.field(static=True)
    source_tolerance: float | None = eqx.field(static=True)
    declared_limit: float = eqx.field(static=True)
    uncertainty: float | None = eqx.field(static=True)
    losses: tuple[AdapterLoss, ...] = eqx.field(static=True)
    model_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        model: BRepModel,
        declared: Sequence[tuple[BRepEntityId | None, float]],
        /,
        *,
        unrepresentable_losses: Sequence[AdapterLoss] = (),
        verified_face_gaps: tuple[float, ...] | None = None,
    ) -> None:
        entities = tuple(sorted((*model.vertex_ids, *model.edge_ids, *model.face_ids)))
        prepared = _prepare_declared_tolerances(
            entities, declared, model.report.curve_surface_tolerance
        )
        certified = _gap_entity_bounds(model, verified_face_gaps=verified_face_gaps)
        self.entities = entities
        self.certified_bounds = tuple(certified.get(entity) for entity in entities)
        self.source_bounds = prepared.source_bounds
        self.upper_bounds = tuple(
            _tolerance_envelope(native, source)
            for native, source in zip(
                self.certified_bounds, self.source_bounds, strict=True
            )
        )
        self.source_tolerance = prepared.source_tolerance
        self.declared_limit = model.report.curve_surface_tolerance
        available = tuple(value for value in self.upper_bounds if value is not None)
        self.uncertainty = max(available, default=self.source_tolerance)
        self.losses = (*prepared.losses, *unrepresentable_losses)
        self.model_id = model.model_id
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "cad-import-tolerance-evidence",
                "model": self.model_id,
                "limit": self.declared_limit,
                "entities": [
                    [
                        entity.source_revision,
                        entity.kind,
                        entity.index,
                        list(entity.occurrence_path),
                    ]
                    for entity in entities
                ],
                "certified": [
                    None if bound is None else float(bound).hex()
                    for bound in self.certified_bounds
                ],
                "source": [
                    None if bound is None else float(bound).hex()
                    for bound in self.source_bounds
                ],
                "upper": [
                    None if bound is None else float(bound).hex()
                    for bound in self.upper_bounds
                ],
                "source-tolerance": self.source_tolerance,
                "losses": [loss.loss_id for loss in self.losses],
            }
        )


@checked
def build_cad_import_tolerance_evidence(
    model: BRepModel,
    declared: Sequence[tuple[BRepEntityId | None, float]],
    /,
    *,
    unrepresentable_losses: Sequence[AdapterLoss] = (),
    verified_face_gaps: tuple[float, ...] | None = None,
) -> CadImportToleranceEvidence:
    """Carry raw source tolerances beside the model's certified source gaps."""
    return CadImportToleranceEvidence(
        model,
        declared,
        unrepresentable_losses=unrepresentable_losses,
        verified_face_gaps=verified_face_gaps,
    )


@checked
def _certified_cad_export_tolerances(
    model: BRepModel,
    patches: Sequence[AbstractSurfacePatch],
    /,
) -> CadExportTolerances:
    geometry = model.geometry
    if geometry is None:
        raise refuse(
            "inexact-export",
            model.source_id,
            "BRepModel.geometry must be present for CAD export; got None",
        )
    bounds = _gap_entity_bounds(model, patches)
    rows: list[tuple[float, ...]] = []
    for kind, count in (
        ("vertex", len(geometry.vertex_roots)),
        ("edge", len(geometry.edge_curves)),
        ("face", len(geometry.face_loops)),
    ):
        row: list[float] = []
        for index in range(count):
            entity = BRepEntityId(model.source_id, model.source_revision, kind, index)
            if entity not in bounds:
                raise refuse(
                    "inexact-export",
                    f"{kind}:{index}",
                    f"CadExportTolerances.{kind + '_bounds'} must have certified gap evidence; got absent entity={entity}",
                )
            row.append(_written_upper_bound(bounds[entity]))
        rows.append(tuple(row))
    return CadExportTolerances(
        vertex_bounds=rows[0],
        edge_bounds=rows[1],
        face_bounds=rows[2],
        uncertainty=max((value for row in rows for value in row), default=0.0),
    )


@checked
def certified_cad_export_tolerances(
    model: BRepModel,
    /,
) -> CadExportTolerances:
    """Return entity tolerances from the model's certified source gap bounds."""
    return _certified_cad_export_tolerances(model, model.patches)
