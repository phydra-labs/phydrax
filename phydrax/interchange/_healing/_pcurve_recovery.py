#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Certified p-curve recovery, planar projection, curve refitting, and stage helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite, pi

import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._meshcore import CadModel
from ...geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExactLineCurve,
    LineCurve,
    OffsetSurface,
    PlanePatch,
    SpherePatch,
    TorusPatch,
)
from ...geometry.brep._placed import PlacedSurface
from ...typing import checked
from .._cad_certification import (
    certify_curve_pair_hausdorff_interval,
    certify_curve_plane_gap_interval,
    certify_curve_surface_gap_interval,
    entity_model_with_coefficient_bounds,
)
from .._cad_curves import (
    curve_parameter,
    eval_curve_host,
    natural_box,
    recover_pcurve,
)
from .._cad_policy import _TWO_PI
from .._cad_stage import CadStage, StagedCoedge, StagedFace
from ._policy import (
    _effective_healing_tol,
    _require_nonnegative_finite,
    BRepHealingDefect,
    BRepHealingDefectKind,
    BRepHealingEntityRecord,
    BRepHealingFailure,
    BRepHealingPolicy,
    CertifiedPCurveRecovery,
)


def _unwrap_surface_base(patch: AbstractSurfacePatch, /) -> AbstractSurfacePatch:
    current = patch
    while isinstance(current, (OffsetSurface, PlacedSurface)):
        current = (
            current.base if isinstance(current, OffsetSurface) else current.definition
        )
    return current


def _eval_curve_np(curve: AbstractCurve, ts: np.ndarray, /) -> np.ndarray:
    """Evaluate a 2D/3D curve at 1D float64 ``ts`` on host without JAX tracing."""
    return eval_curve_host(curve, np.asarray(ts, dtype=np.float64))


def _curve_sample_bbox(curve: AbstractCurve, t0: float, t1: float, /) -> np.ndarray:
    ts = np.linspace(t0, t1, 17, dtype=np.float64)
    pts = eval_curve_host(curve, ts)
    return np.stack((np.min(pts, axis=0), np.max(pts, axis=0)), axis=0)


def _surface_uv_bounds_for_curve(
    surface: AbstractSurfacePatch,
    curve: AbstractCurve,
    t0: float,
    t1: float,
    uv_bounds: tuple[tuple[float, float], tuple[float, float]] | np.ndarray | None,
    /,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    periods = tuple(0.0 if p is None else float(p) for p in surface.periods)
    periods_pair = (periods[0], periods[1])
    if uv_bounds is not None:
        arr = np.asarray(uv_bounds, dtype=np.float64)
        if arr.shape != (2, 2) or not np.all(np.isfinite(arr)):
            raise ValueError("uv_bounds must have finite shape (2, 2).")
        return (
            (float(arr[0, 0]), float(arr[0, 1])),
            (float(arr[1, 0]), float(arr[1, 1])),
            periods_pair,
        )

    nat = natural_box(surface)
    bbox = _curve_sample_bbox(curve, t0, t1)
    corners = np.asarray(
        [
            (bbox[ix, 0], bbox[iy, 1], bbox[iz, 2])
            for ix in (0, 1)
            for iy in (0, 1)
            for iz in (0, 1)
        ],
        dtype=np.float64,
    )
    extent = max(1.0, float(np.linalg.norm(bbox[1] - bbox[0])))
    base = _unwrap_surface_base(surface)
    lo = [float(nat[0, 0]), float(nat[0, 1])]
    hi = [float(nat[1, 0]), float(nat[1, 1])]

    if isinstance(base, PlanePatch):
        origin = np.asarray(base.origin, dtype=np.float64)
        e1 = np.asarray(base.first_axis, dtype=np.float64)
        e2 = np.asarray(base.second_axis, dtype=np.float64)
        basis = np.stack((e1, e2), axis=1)
        gram = basis.T @ basis
        rel = corners - origin[None, :]
        uv_corners = np.linalg.solve(gram, (rel @ basis).T).T
        margin = 0.25 * extent + 1.0
        lo = [
            float(np.min(uv_corners[:, 0])) - margin,
            float(np.min(uv_corners[:, 1])) - margin,
        ]
        hi = [
            float(np.max(uv_corners[:, 0])) + margin,
            float(np.max(uv_corners[:, 1])) + margin,
        ]
    elif isinstance(base, (CylinderPatch, ConePatch)):
        origin = np.asarray(base.origin, dtype=np.float64)
        axis = np.asarray(base.axis, dtype=np.float64)
        proj = (corners - origin[None, :]) @ axis / float(axis @ axis)
        margin = 0.5 * extent + 1.0
        lo = [0.0, float(np.min(proj)) - margin]
        hi = [_TWO_PI, float(np.max(proj)) + margin]
    elif isinstance(base, SpherePatch):
        lo = [0.0, -0.5 * pi]
        hi = [_TWO_PI, 0.5 * pi]
    elif isinstance(base, TorusPatch):
        lo = [0.0, 0.0]
        hi = [_TWO_PI, _TWO_PI]
    else:
        for axis in (0, 1):
            if not isfinite(lo[axis]) or not isfinite(hi[axis]):
                if periods_pair[axis] > 0.0:
                    lo[axis] = 0.0
                    hi[axis] = periods_pair[axis]
                else:
                    span = max(10.0, 4.0 * extent + 2.0 * float(np.linalg.norm(bbox[0])))
                    lo[axis] = -span
                    hi[axis] = span

    return (lo[0], lo[1]), (hi[0], hi[1]), periods_pair


@dataclass(frozen=True, slots=True)
class _SharedPcurveModel:
    """Single stage-wide ``CadModel`` + exact coefficient bounds for batch p-curve recovery."""

    cad_model: CadModel
    coeff_lo: np.ndarray
    coeff_hi: np.ndarray
    surface_nodes: dict[int, int]
    curve_nodes: dict[int, int]


def _build_shared_pcurve_model(
    surfaces: Sequence[AbstractSurfacePatch],
    curves: Sequence[AbstractCurve],
    /,
) -> _SharedPcurveModel | None:
    from ...meshing.providers._native_cad_bundle import CadBundleSupportError

    if not surfaces or not curves:
        return None
    uniq_s: list[AbstractSurfacePatch] = []
    seen_s: dict[int, int] = {}
    for surf in surfaces:
        key = id(surf)
        if key not in seen_s:
            seen_s[key] = len(uniq_s)
            uniq_s.append(surf)
    uniq_c: list[AbstractCurve] = []
    seen_c: dict[int, int] = {}
    for crv in curves:
        key = id(crv)
        if key not in seen_c:
            seen_c[key] = len(uniq_c)
            uniq_c.append(crv)
    try:
        cad_model, coeff_lo, coeff_hi, s_nodes, c_nodes = (
            entity_model_with_coefficient_bounds(uniq_s, uniq_c)
        )
    except (CadBundleSupportError, TypeError, ValueError):
        return None
    return _SharedPcurveModel(
        cad_model=cad_model,
        coeff_lo=coeff_lo,
        coeff_hi=coeff_hi,
        surface_nodes={key: s_nodes[pos] for key, pos in seen_s.items()},
        curve_nodes={key: c_nodes[pos] for key, pos in seen_c.items()},
    )


def _recover_certified_pcurve_with_model(
    curve: AbstractCurve,
    t0: float,
    t1: float,
    surface: AbstractSurfacePatch,
    uv_bounds: tuple[tuple[float, float], tuple[float, float]] | np.ndarray | None,
    *,
    max_healing_tolerance: float,
    min_samples: int = 17,
    max_samples: int = 257,
    degree: int = 3,
    cert_max_depth: int = 10,
    source_entity: str = "pcurve",
    shared_model: _SharedPcurveModel | None = None,
) -> CertifiedPCurveRecovery:
    from ..._meshcore import cad_recover_pcurve

    tol = _require_nonnegative_finite(
        max_healing_tolerance, "recover_certified_pcurve_native.max_healing_tolerance"
    )
    if tol <= 0.0:
        raise ValueError(
            "recover_certified_pcurve_native.max_healing_tolerance must be positive."
        )
    first, last = float(t0), float(t1)
    if not (isfinite(first) and isfinite(last) and first < last):
        raise ValueError(
            f"recover_certified_pcurve_native requires finite t0 < t1; got ({t0!r}, {t1!r})."
        )
    uv_lo, uv_hi, periods = _surface_uv_bounds_for_curve(
        surface, curve, first, last, uv_bounds
    )
    if (
        shared_model is not None
        and id(surface) in shared_model.surface_nodes
        and id(curve) in shared_model.curve_nodes
    ):
        cad_model = shared_model.cad_model
        coeff_lo = shared_model.coeff_lo
        coeff_hi = shared_model.coeff_hi
        surface_node = shared_model.surface_nodes[id(surface)]
        curve_node = shared_model.curve_nodes[id(curve)]
    else:
        cad_model, coeff_lo, coeff_hi, s_nodes, c_nodes = (
            entity_model_with_coefficient_bounds((surface,), (curve,))
        )
        surface_node = s_nodes[0]
        curve_node = c_nodes[0]

    result = cad_recover_pcurve(
        cad_model,
        curve_node,
        first,
        last,
        surface_node,
        uv_lo,
        uv_hi,
        periods,
        max_healing_tolerance=tol,
        min_samples=min_samples,
        max_samples=max_samples,
        degree=degree,
        cert_max_depth=cert_max_depth,
        coeff_lo=coeff_lo,
        coeff_hi=coeff_hi,
    )
    if (
        result.status != 0
        or not isfinite(result.certified_max_gap)
        or result.certified_max_gap > tol
        or result.ctrl_uv.shape[0] < 2
    ):
        defect_kind: BRepHealingDefectKind = (
            "tolerance-exceeded" if result.status == 1 else "pcurve-recovery-failed"
        )
        defect = BRepHealingDefect(
            source_entity,
            defect_kind,
            result.certified_max_gap
            if isfinite(result.certified_max_gap)
            else float("inf"),
            tol,
            f"Certified p-curve recovery failed on {type(surface).__name__} for "
            f"{type(curve).__name__} (status={result.status}, "
            f"certified_max_gap={result.certified_max_gap:.3e} > tol={tol:.3e}).",
        )
        raise BRepHealingFailure(
            defect.message,
            defects=(defect,),
            entity=source_entity,
        )
    ctrl_uv = np.asarray(result.ctrl_uv, dtype=np.float64)
    knots = np.asarray(result.knots, dtype=np.float64)
    weights = np.ones((ctrl_uv.shape[0],), dtype=np.float64)
    pcurve = BSplineCurve(ctrl_uv, weights, knots, int(result.degree))
    return CertifiedPCurveRecovery(
        pcurve,
        float(result.certified_max_gap),
        crosses_seam=bool(result.crosses_seam),
        touches_pole=bool(result.touches_pole),
    )


@checked
def recover_certified_pcurve_native(
    curve: AbstractCurve,
    t0: float,
    t1: float,
    surface: AbstractSurfacePatch,
    uv_bounds: tuple[tuple[float, float], tuple[float, float]] | np.ndarray | None = None,
    *,
    max_healing_tolerance: float,
    min_samples: int = 17,
    max_samples: int = 257,
    degree: int = 3,
    cert_max_depth: int = 10,
    source_entity: str = "pcurve",
) -> CertifiedPCurveRecovery:
    """Recover an interval-certified 2D B-spline p-curve lifting ``curve`` onto ``surface``."""
    return _recover_certified_pcurve_with_model(
        curve,
        t0,
        t1,
        surface,
        uv_bounds,
        max_healing_tolerance=max_healing_tolerance,
        min_samples=min_samples,
        max_samples=max_samples,
        degree=degree,
        cert_max_depth=cert_max_depth,
        source_entity=source_entity,
    )


# ----------------------------------------- Geometry & Projection Utilities


def _plane_frame_uv(
    patch: PlanePatch, points: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points orthogonally onto ``PlanePatch``; return (uv, normal_offsets)."""
    origin = np.asarray(patch.origin, dtype=np.float64)
    e1 = np.asarray(patch.first_axis, dtype=np.float64)
    e2 = np.asarray(patch.second_axis, dtype=np.float64)
    basis = np.stack((e1, e2), axis=1)
    gram = basis.T @ basis
    rel = points - origin[None, :]
    uv = np.linalg.solve(gram, (rel @ basis).T).T
    lifted = origin[None, :] + uv @ basis.T
    offsets = np.linalg.norm(points - lifted, axis=1)
    return uv, offsets


def _project_curve_to_plane(
    patch: PlanePatch,
    curve: AbstractCurve,
    t0: float,
    t1: float,
    *,
    max_tolerance: float,
    source_entity: str,
    shared_model: _SharedPcurveModel | None = None,
) -> tuple[AbstractCurve, float]:
    """Project a 3D curve onto a ``PlanePatch`` and certify continuous normal offset."""
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        pts = eval_curve_host(curve, np.asarray((t0, t1), dtype=np.float64))
        uv, offsets = _plane_frame_uv(patch, pts)
        gap = max(
            float(np.max(offsets)),
            certify_curve_plane_gap_interval(
                curve, patch, t0, t1, target_tolerance=max_tolerance
            ),
        )
        if gap > max_tolerance:
            defect = BRepHealingDefect(
                source_entity,
                "tolerance-exceeded",
                gap,
                max_tolerance,
                f"Linear edge deviates from PlanePatch by {gap:.3e} > {max_tolerance:.3e}.",
            )
            raise BRepHealingFailure(
                defect.message, defects=(defect,), entity=source_entity
            )
        span = t1 - t0
        if abs(span) <= 1.0e-15:
            return LineCurve(uv[0], np.asarray((1.0, 0.0), dtype=np.float64)), gap
        direction = (uv[1] - uv[0]) / span
        origin_uv = uv[0] - t0 * direction
        return LineCurve(origin_uv, direction), gap
    if isinstance(curve, BSplineCurve):
        ctrl = np.asarray(curve.control_points, dtype=np.float64)
        weights = np.asarray(curve.weights, dtype=np.float64)
        uv_ctrl, offsets = _plane_frame_uv(patch, ctrl)
        pcurve = BSplineCurve(
            uv_ctrl,
            weights,
            np.asarray(curve.knots, dtype=np.float64),
            curve.degree,
        )
        hull_gap = float(np.max(offsets))
        if np.all(weights > 0.0) and hull_gap == 0.0:
            gap = 0.0
        else:
            gap = certify_curve_surface_gap_interval(
                curve, pcurve, patch, t0, t1, target_tolerance=max_tolerance
            )
        if gap > max_tolerance:
            defect = BRepHealingDefect(
                source_entity,
                "tolerance-exceeded",
                gap,
                max_tolerance,
                f"B-spline edge deviates from PlanePatch by {gap:.3e} > {max_tolerance:.3e}.",
            )
            raise BRepHealingFailure(
                defect.message, defects=(defect,), entity=source_entity
            )
        return pcurve, gap
    try:
        exact = recover_pcurve(patch, curve, None)
        gap = certify_curve_surface_gap_interval(
            curve, exact, patch, t0, t1, target_tolerance=max_tolerance
        )
        if gap <= max_tolerance:
            return exact, gap
    except ValueError:
        pass
    recovered = _recover_certified_pcurve_with_model(
        curve,
        t0,
        t1,
        patch,
        None,
        max_healing_tolerance=max_tolerance,
        source_entity=source_entity,
        shared_model=shared_model,
    )
    return recovered.pcurve, recovered.certified_max_gap


def _refit_edge_curve_to_vertices(
    curve: AbstractCurve,
    t0: float,
    t1: float,
    p0: np.ndarray,
    p1: np.ndarray,
    *,
    max_tolerance: float,
    source_entity: str = "edge",
) -> tuple[AbstractCurve, float, float, float]:
    """Refit or realign an edge's 3D carrier to healed endpoint coordinates."""
    ends = eval_curve_host(curve, np.asarray((t0, t1), dtype=np.float64))
    d0 = float(np.linalg.norm(ends[0] - p0))
    d1 = float(np.linalg.norm(ends[1] - p1))
    if max(d0, d1) == 0.0:
        return curve, t0, t1, 0.0

    if isinstance(curve, (LineCurve, ExactLineCurve)):
        chord = p1 - p0
        length = float(np.linalg.norm(chord))
        if length > 0.0:
            return LineCurve(p0.copy(), chord / length), 0.0, length, max(d0, d1)
        orig_len = float(np.linalg.norm(ends[1] - ends[0]))
        disp = max(d0, d1, orig_len)
        if disp > max_tolerance:
            defect = BRepHealingDefect(
                source_entity,
                "tolerance-exceeded",
                disp,
                max_tolerance,
                f"Degenerate zero-length line refit exceeds tolerance ({disp:.3e} > {max_tolerance:.3e}).",
            )
            raise BRepHealingFailure(
                defect.message, defects=(defect,), entity=source_entity
            )
        return curve, t0, t0, disp

    if isinstance(curve, BSplineCurve):
        ctrl = np.array(curve.control_points, dtype=np.float64, copy=True)
        knots = np.asarray(curve.knots, dtype=np.float64)
        degree = curve.degree
        clamped = bool(
            np.all(knots[: degree + 1] == t0) and np.all(knots[-degree - 1 :] == t1)
        )
        if clamped and ctrl.shape[0] >= 2:
            delta0 = p0 - ctrl[0]
            delta1 = p1 - ctrl[-1]
            s = np.linspace(0.0, 1.0, ctrl.shape[0], dtype=np.float64)[:, None]
            ctrl = ctrl + (1.0 - s) * delta0[None, :] + s * delta1[None, :]
            new_curve = BSplineCurve(
                ctrl, np.asarray(curve.weights, dtype=np.float64), knots, degree
            )
            disp = max(
                float(np.linalg.norm(delta0)),
                float(np.linalg.norm(delta1)),
                certify_curve_pair_hausdorff_interval(
                    curve, t0, t1, new_curve, t0, t1, target_tolerance=max_tolerance
                ),
            )
            if disp > max_tolerance:
                defect = BRepHealingDefect(
                    source_entity,
                    "tolerance-exceeded",
                    disp,
                    max_tolerance,
                    f"B-spline refit interior displacement {disp:.3e} exceeds tolerance {max_tolerance:.3e}.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=source_entity
                )
            return new_curve, t0, t1, disp

    if isinstance(curve, (CircleCurve, EllipseCurve)):
        return _refit_conic_curve_to_vertices(
            curve, t0, t1, p0, p1, d0, d1, max_tolerance, source_entity
        )

    if max(d0, d1) > max_tolerance:
        defect = BRepHealingDefect(
            source_entity,
            "tolerance-exceeded",
            max(d0, d1),
            max_tolerance,
            f"Edge carrier {type(curve).__name__} cannot be refitted within tolerance "
            f"({max(d0, d1):.3e} > {max_tolerance:.3e}).",
        )
        raise BRepHealingFailure(defect.message, defects=(defect,), entity=source_entity)
    return curve, t0, t1, max(d0, d1)


def _refit_conic_curve_to_vertices(
    curve: CircleCurve | EllipseCurve,
    t0: float,
    t1: float,
    p0: np.ndarray,
    p1: np.ndarray,
    d0: float,
    d1: float,
    max_tolerance: float,
    source_entity: str,
    /,
) -> tuple[AbstractCurve, float, float, float]:
    orig_span = t1 - t0
    if float(np.linalg.norm(p1 - p0)) <= 1.0e-15 and abs(orig_span - _TWO_PI) <= 1.0e-9:
        return curve, t0, t0 + _TWO_PI, max(d0, d1)
    new_t0, g0 = curve_parameter(curve, p0)
    new_t1, g1 = curve_parameter(curve, p1)
    if max(g0, g1) <= max_tolerance:
        k0 = round((t0 - new_t0) / _TWO_PI)
        new_t0 += k0 * _TWO_PI
        k1 = round((t1 - new_t1) / _TWO_PI)
        new_t1 += k1 * _TWO_PI
        if new_t1 <= new_t0:
            wrapped_span = (new_t1 + _TWO_PI) - new_t0
            if (
                orig_span > pi
                and wrapped_span <= _TWO_PI + 1.0e-9
                and abs(wrapped_span - orig_span) < abs(orig_span)
            ):
                new_t1 += _TWO_PI
            elif float(np.linalg.norm(p1 - p0)) <= 1.0e-15 and orig_span <= pi:
                const_pt = LineCurve(p0.copy(), np.zeros(3, dtype=np.float64))
                collapse_disp = certify_curve_pair_hausdorff_interval(
                    curve, t0, t1, const_pt, 0.0, 1.0, target_tolerance=max_tolerance
                )
                if collapse_disp <= max_tolerance:
                    return curve, new_t0, new_t0, max(g0, g1, d0, d1, collapse_disp)
                defect = BRepHealingDefect(
                    source_entity,
                    "tolerance-exceeded",
                    collapse_disp,
                    max_tolerance,
                    f"Collapsed conic arc interior deviates by {collapse_disp:.3e} > {max_tolerance:.3e}.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=source_entity
                )
            else:
                defect = BRepHealingDefect(
                    source_entity,
                    "tolerance-exceeded",
                    float("inf"),
                    max_tolerance,
                    "Conic endpoint snapping inverted arc parameter order; refusing complementary +2pi arc flip.",
                )
                raise BRepHealingFailure(
                    defect.message, defects=(defect,), entity=source_entity
                )
        if new_t1 - new_t0 <= _TWO_PI + 1.0e-9:
            arc_disp = certify_curve_pair_hausdorff_interval(
                curve, t0, t1, curve, new_t0, new_t1, target_tolerance=max_tolerance
            )
            total_disp = max(g0, g1, d0, d1, arc_disp)
            if total_disp <= max_tolerance:
                return curve, new_t0, new_t1, total_disp
            defect = BRepHealingDefect(
                source_entity,
                "tolerance-exceeded",
                total_disp,
                max_tolerance,
                f"Conic arc refit displacement {total_disp:.3e} exceeds tolerance {max_tolerance:.3e}.",
            )
            raise BRepHealingFailure(
                defect.message, defects=(defect,), entity=source_entity
            )
    if max(d0, d1) > max_tolerance:
        defect = BRepHealingDefect(
            source_entity,
            "tolerance-exceeded",
            max(d0, d1),
            max_tolerance,
            f"Edge carrier {type(curve).__name__} cannot be refitted within tolerance "
            f"({max(d0, d1):.3e} > {max_tolerance:.3e}).",
        )
        raise BRepHealingFailure(defect.message, defects=(defect,), entity=source_entity)
    return curve, t0, t1, max(d0, d1)


def _signed_uv_area(stage: CadStage, loop: Sequence[StagedCoedge], /) -> float:
    pts: list[np.ndarray] = []
    for coedge in loop:
        if coedge.pcurve is None:
            return 0.0
        first, last = stage.edge_ranges[coedge.edge]
        if isinstance(coedge.pcurve, (LineCurve, ExactLineCurve)):
            t_start = first if coedge.sense > 0 else last
            uv = eval_curve_host(coedge.pcurve, np.asarray((t_start,), dtype=np.float64))
        else:
            ts = np.linspace(first, last, 17, dtype=np.float64)
            if coedge.sense < 0:
                ts = ts[::-1]
            uv = eval_curve_host(coedge.pcurve, ts[:-1])
        pts.append(uv.reshape((-1, 2)))
    if not pts:
        return 0.0
    poly = np.concatenate(pts, axis=0)
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _reverse_staged_loop(loop: Sequence[StagedCoedge], /) -> list[StagedCoedge]:
    return [replace(c, sense=-c.sense) for c in reversed(loop)]


def _provenance_maps(
    stage: CadStage, /
) -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    v_labels: dict[int, str] = {}
    e_labels: dict[int, str] = {}
    f_labels: dict[int, str] = {}
    for key, value in stage.provenance:
        kind, _, idx_str = key.partition(":")
        if not idx_str.isdigit():
            continue
        idx = int(idx_str)
        if kind == "vertex":
            v_labels[idx] = value
        elif kind == "edge":
            e_labels[idx] = value
        elif kind == "face":
            f_labels[idx] = value
    return v_labels, e_labels, f_labels


def _stage_revision_fingerprint(stage: CadStage, source_digest: str, /) -> str:
    return canonical_fingerprint(
        {
            "kind": "cad-stage-source",
            "source_digest": source_digest,
            "vertices": len(stage.vertices),
            "edges": len(stage.edge_curves),
            "faces": len(stage.faces),
            "shells": len(stage.shells),
            "solids": len(stage.solids),
        }
    )


def _align_loop_periodic_pcurves(
    stage: CadStage,
    face: StagedFace,
    loop: list[StagedCoedge],
    /,
) -> None:
    """Shift consecutive periodic p-curves in ``loop`` onto one continuous sheet."""
    periods = face.patch.periods
    if periods[0] is None and periods[1] is None:
        return
    prev_end: np.ndarray | None = None
    for idx, coedge in enumerate(loop):
        if coedge.pcurve is None:
            continue
        t0, t1 = stage.edge_ranges[coedge.edge]
        ends = eval_curve_host(coedge.pcurve, np.asarray((t0, t1), dtype=np.float64))
        if coedge.sense < 0:
            ends = ends[::-1]
        if prev_end is not None:
            shift = np.zeros(2, dtype=np.float64)
            for axis, period in enumerate(periods):
                if period is not None:
                    k = round((prev_end[axis] - ends[0, axis]) / period)
                    if k != 0:
                        shift[axis] = k * period
            if np.any(shift != 0.0):
                shifted = stage._shift_pcurve(coedge.pcurve, face.patch, shift)
                loop[idx] = replace(coedge, pcurve=shifted)
                ends = ends + shift
        prev_end = ends[1]


def _recover_missing_stage_pcurves(
    stage: CadStage,
    policy: BRepHealingPolicy,
    records: list[BRepHealingEntityRecord],
    /,
) -> tuple[int, float, bool]:
    """Recover missing p-curves across all staged faces using one shared ``CadModel``."""
    recovered_count = 0
    max_gap = 0.0
    has_curved_native = False
    tol = _effective_healing_tol(stage, policy)

    # First pass: resolve exact algebraic p-curves and collect native recovery jobs.
    native_jobs: list[tuple[int, int, int, AbstractSurfacePatch, AbstractCurve]] = []
    for face_idx, face in enumerate(stage.faces):
        for loop_idx, loop in enumerate(face.loops):
            for co_idx, coedge in enumerate(loop):
                if coedge.pcurve is not None:
                    continue
                edge = coedge.edge
                curve_idx = stage.edge_curves[edge]
                if curve_idx < 0:
                    continue
                curve = stage.curves[curve_idx]
                try:
                    exact_pc = recover_pcurve(face.patch, curve, None)
                    loop[co_idx] = replace(coedge, pcurve=exact_pc, origin="recovered")
                    continue
                except ValueError:
                    pass
                if not policy.recover_general_pcurves:
                    continue
                if isinstance(face.patch, PlanePatch):
                    t0, t1 = stage.edge_ranges[edge]
                    pc, gap = _project_curve_to_plane(
                        face.patch,
                        curve,
                        t0,
                        t1,
                        max_tolerance=tol,
                        source_entity=coedge.label,
                    )
                    loop[co_idx] = replace(coedge, pcurve=pc, origin="recovered")
                    recovered_count += 1
                    max_gap = max(max_gap, gap)
                    records.append(
                        BRepHealingEntityRecord(
                            coedge.label,
                            f"coedge:{face_idx}:{loop_idx}:{co_idx}",
                            "coedge",
                            "pcurve-recovered",
                            gap,
                            "Projected missing planar p-curve within tolerance.",
                        )
                    )
                else:
                    native_jobs.append((face_idx, loop_idx, co_idx, face.patch, curve))

    # Build ONE CadModel + exact coefficient bounds for every native recovery job.
    shared_model = (
        _build_shared_pcurve_model(
            [job[3] for job in native_jobs],
            [job[4] for job in native_jobs],
        )
        if native_jobs
        else None
    )
    for face_idx, loop_idx, co_idx, patch, curve in native_jobs:
        loop = stage.faces[face_idx].loops[loop_idx]
        coedge = loop[co_idx]
        t0, t1 = stage.edge_ranges[coedge.edge]
        rec = _recover_certified_pcurve_with_model(
            curve,
            t0,
            t1,
            patch,
            None,
            max_healing_tolerance=policy.max_healing_tolerance,
            source_entity=coedge.label,
            shared_model=shared_model,
        )
        loop[co_idx] = replace(coedge, pcurve=rec.pcurve, origin="recovered")
        recovered_count += 1
        max_gap = max(max_gap, rec.certified_max_gap)
        has_curved_native = True
        records.append(
            BRepHealingEntityRecord(
                coedge.label,
                f"coedge:{face_idx}:{loop_idx}:{co_idx}",
                "coedge",
                "pcurve-recovered",
                rec.certified_max_gap,
                f"Native certified p-curve recovery (crosses_seam={rec.crosses_seam}, "
                f"touches_pole={rec.touches_pole}).",
            )
        )

    for face in stage.faces:
        if face.patch.periods[0] is not None or face.patch.periods[1] is not None:
            for loop in face.loops:
                _align_loop_periodic_pcurves(stage, face, loop)
    return recovered_count, max_gap, has_curved_native
