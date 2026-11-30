#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Exact conversion of native B-Rep curves and surface patches to rational NURBS."""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from numbers import Real
from typing import Literal

import numpy as np

from ...typing import checked, ConvertibleToArray
from ._bspline_ops import eval_curve_point_and_tangent_host
from ._loft import (
    _abstract_curve_to_exact,
    _conic_arc_exact_curve,
    _convert_exact_tuple,
    _distinct_interior_knots,
    _exact_scalar_to_fraction_with_error,
    _ExactCurve,
    _ExactSurface,
    _find_knot_span_exact,
    _float_to_fraction,
    _insert_knot,
    _knot_multiplicity,
    _scale_hom_curve,
    _unify_exact_curves,
)
from ._patches import (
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
    HyperbolaCurve,
    LineCurve,
    OffsetSurface,
    ParabolaCurve,
    PlanePatch,
    RevolutionSurface,
    RuledSurface,
    SpherePatch,
    SurfaceIsoparametricCurve,
    TorusPatch,
)
from ._placed import PlacedCurve, PlacedSurface
from ._tspline import TSplineSurfacePatch


_ZERO = Fraction(0)
_ONE = Fraction(1)
_BOUND_SNAP_TOL = 1.0e-12


def _validate_parameter_range(
    parameter_range: tuple[float, float], name: str = "parameter_range", /
) -> tuple[float, float]:
    if not isinstance(parameter_range, tuple) or len(parameter_range) != 2:
        raise TypeError(f"{name} must be a 2-tuple of real floats.")
    t0_raw, t1_raw = parameter_range
    if (
        isinstance(t0_raw, bool)
        or isinstance(t1_raw, bool)
        or not isinstance(t0_raw, Real)
        or not isinstance(t1_raw, Real)
    ):
        raise TypeError(f"{name} entries must be real numbers, not booleans.")
    t0, t1 = float(t0_raw), float(t1_raw)
    if not (math.isfinite(t0) and math.isfinite(t1) and t0 < t1):
        raise ValueError(
            f"{name} must be finite and strictly increasing; got ({t0!r}, {t1!r})."
        )
    return t0, t1


def _validate_parameter_bounds(parameter_bounds: ConvertibleToArray, /) -> np.ndarray:
    box = np.asarray(parameter_bounds, dtype=np.float64)
    if box.shape != (2, 2) or not np.all(np.isfinite(box)):
        raise ValueError("parameter_bounds must be a finite array of shape (2, 2).")
    if float(box[1, 0]) <= float(box[0, 0]) or float(box[1, 1]) <= float(box[0, 1]):
        raise ValueError("parameter_bounds must define a strictly positive UV box.")
    return box


def _remap_exact_knots(
    knots: tuple[Fraction, ...], target_lo: Fraction, target_hi: Fraction, /
) -> tuple[Fraction, ...]:
    src_lo, src_hi = knots[0], knots[-1]
    src_span = src_hi - src_lo
    tgt_span = target_hi - target_lo
    if src_lo == target_lo and src_hi == target_hi:
        return knots
    return tuple(target_lo + (k - src_lo) * tgt_span / src_span for k in knots)


def _extract_exact_curve_subinterval(
    curve: _ExactCurve,
    t0: float,
    t1: float,
    /,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    """Extract an exact rational sub-curve over ``[t0, t1]`` via Boehm knot insertion."""
    p = curve.degree
    n = curve.num_control_points
    dom_lo = curve.knots[p]
    dom_hi = curve.knots[n]
    dom_lo_f = float(dom_lo)
    dom_hi_f = float(dom_hi)
    if t0 < dom_lo_f - _BOUND_SNAP_TOL or t1 > dom_hi_f + _BOUND_SNAP_TOL:
        raise ValueError(
            f"Subinterval [{t0}, {t1}] lies outside curve domain [{dom_lo_f}, {dom_hi_f}]."
        )
    f0 = dom_lo if abs(t0 - dom_lo_f) <= _BOUND_SNAP_TOL else _float_to_fraction(t0)
    f1 = dom_hi if abs(t1 - dom_hi_f) <= _BOUND_SNAP_TOL else _float_to_fraction(t1)
    if f0 < dom_lo:
        f0 = dom_lo
    if f1 > dom_hi:
        f1 = dom_hi
    if not f0 < f1:
        raise ValueError("Subinterval bounds collapse to an empty parameter span.")

    working = curve
    # Trim left endpoint at f0
    if f0 > dom_lo or any(k != dom_lo for k in working.knots[: p + 1]):
        mult0 = _knot_multiplicity(working.knots, f0)
        if mult0 < p:
            working = _insert_knot(working, f0, p - mult0)
            mult0 = p
        first0 = working.knots.index(f0)
        start_ctrl = first0 + mult0 - p - 1
        working = _ExactCurve(
            degree=p,
            knots=(f0,) * (p + 1) + working.knots[first0 + mult0 :],
            hom_points=working.hom_points[start_ctrl:],
            dim=working.dim,
            conversion_error=working.conversion_error,
        )
    # Trim right endpoint at f1
    n_cur = working.num_control_points
    if f1 < dom_hi or any(k != dom_hi for k in working.knots[n_cur : n_cur + p + 1]):
        mult1 = _knot_multiplicity(working.knots, f1)
        if mult1 < p:
            working = _insert_knot(working, f1, p - mult1)
        first1 = working.knots.index(f1)
        working = _ExactCurve(
            degree=p,
            knots=working.knots[:first1] + (f1,) * (p + 1),
            hom_points=working.hom_points[:first1],
            dim=working.dim,
            conversion_error=working.conversion_error,
        )

    if normalize_domain:
        remapped = _remap_exact_knots(working.knots, _ZERO, _ONE)
        return _ExactCurve(
            degree=working.degree,
            knots=remapped,
            hom_points=working.hom_points,
            dim=working.dim,
            conversion_error=working.conversion_error,
        )
    return working


def _bspline_curve_to_exact_raw(curve: BSplineCurve, /) -> _ExactCurve:
    """Convert BSplineCurve to _ExactCurve preserving its native knot domain."""
    exact_pts = curve.exact_control_points
    exact_w = curve.exact_weights
    exact_k = curve.exact_knots
    max_err = 0.0
    hom_list: list[tuple[Fraction, ...]] = []
    for pt, w in zip(exact_pts, exact_w, strict=True):
        wf, w_err = _exact_scalar_to_fraction_with_error(w)
        coords: list[Fraction] = []
        coord_err_sq = 0.0
        for c in pt:
            cf, c_err = _exact_scalar_to_fraction_with_error(c)
            coords.append(cf * wf)
            coord_err_sq += c_err * c_err
        if coord_err_sq > 0.0 or w_err > 0.0:
            pt_norm = math.sqrt(sum(float(v / wf) ** 2 for v in coords))
            max_err = max(
                max_err, math.sqrt(coord_err_sq) + (w_err / float(wf)) * max(1.0, pt_norm)
            )
        hom_list.append(tuple(coords) + (wf,))
    knots_list: list[Fraction] = []
    for k in exact_k:
        kf, k_err = _exact_scalar_to_fraction_with_error(k)
        knots_list.append(kf)
        if k_err > 0.0:
            max_err = max(max_err, k_err)
    return _ExactCurve(
        degree=curve.degree,
        knots=tuple(knots_list),
        hom_points=tuple(hom_list),
        dim=curve.ambient_dimension,
        conversion_error=max_err,
    )


def _parabola_to_exact_curve(
    curve: ParabolaCurve, t0: float, t1: float, /, *, normalize_domain: bool
) -> _ExactCurve:
    """Exact polynomial degree-2 Bezier conversion of ``vertex + t^2/(4f) e1 + t e2``."""
    v = tuple(
        _float_to_fraction(float(x)) for x in np.asarray(curve.vertex, dtype=np.float64)
    )
    e1 = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(curve.first_axis, dtype=np.float64)
    )
    e2 = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(curve.second_axis, dtype=np.float64)
    )
    f_val = _float_to_fraction(float(np.asarray(curve.focal_length, dtype=np.float64)))
    four_f = Fraction(4) * f_val
    f0 = _float_to_fraction(t0)
    f1 = _float_to_fraction(t1)
    dim = len(v)

    q0 = tuple(v[d] + (f0 * f0 / four_f) * e1[d] + f0 * e2[d] for d in range(dim))
    q1 = tuple(
        v[d] + (f0 * f1 / four_f) * e1[d] + ((f0 + f1) / Fraction(2)) * e2[d]
        for d in range(dim)
    )
    q2 = tuple(v[d] + (f1 * f1 / four_f) * e1[d] + f1 * e2[d] for d in range(dim))
    knots = (
        (_ZERO, _ZERO, _ZERO, _ONE, _ONE, _ONE)
        if normalize_domain
        else (f0, f0, f0, f1, f1, f1)
    )
    return _ExactCurve(
        degree=2,
        knots=knots,
        hom_points=(q0 + (_ONE,), q1 + (_ONE,), q2 + (_ONE,)),
        dim=dim,
        conversion_error=0.0,
    )


def _hyperbola_to_exact_curve(
    curve: HyperbolaCurve, t0: float, t1: float, /, *, normalize_domain: bool
) -> _ExactCurve:
    """Exact rational degree-2 NURBS conversion of ``center + r1 cosh(t) e1 + r2 sinh(t) e2``."""
    center = np.asarray(curve.center, dtype=np.float64)
    e1 = np.asarray(curve.first_axis, dtype=np.float64)
    e2 = np.asarray(curve.second_axis, dtype=np.float64)
    r1 = float(np.asarray(curve.first_radius, dtype=np.float64))
    r2 = float(np.asarray(curve.second_radius, dtype=np.float64))
    dim = center.shape[0]
    dt = t1 - t0
    num_arcs = max(1, int(math.ceil(dt / 2.0)))
    step = dt / float(num_arcs)
    half = 0.5 * step
    cosh_h = math.cosh(half)
    w_mid = _float_to_fraction(cosh_h)
    inv_cosh = 1.0 / cosh_h

    def eval_pt(t_val: float) -> tuple[Fraction, ...]:
        vec = center + r1 * math.cosh(t_val) * e1 + r2 * math.sinh(t_val) * e2
        return tuple(_float_to_fraction(float(x)) for x in vec)

    hom_list: list[tuple[Fraction, ...]] = []
    for k in range(num_arcs):
        a0 = t0 + k * step
        a1 = t0 + (k + 1) * step
        am = 0.5 * (a0 + a1)
        p0 = eval_pt(a0)
        p2 = eval_pt(a1)
        p1_vec = (
            center
            + (r1 * inv_cosh) * math.cosh(am) * e1
            + (r2 * inv_cosh) * math.sinh(am) * e2
        )
        p1 = tuple(_float_to_fraction(float(x)) for x in p1_vec)
        if k == 0:
            hom_list.append(p0 + (_ONE,))
        hom_list.append(tuple(coord * w_mid for coord in p1) + (w_mid,))
        hom_list.append(p2 + (_ONE,))

    knot_list: list[Fraction] = [_ZERO, _ZERO, _ZERO]
    for k in range(1, num_arcs):
        u_val = Fraction(k, num_arcs)
        knot_list.extend((u_val, u_val))
    knot_list.extend((_ONE, _ONE, _ONE))
    knots = tuple(knot_list)
    if not normalize_domain:
        knots = _remap_exact_knots(knots, _float_to_fraction(t0), _float_to_fraction(t1))
    return _ExactCurve(
        degree=2,
        knots=knots,
        hom_points=tuple(hom_list),
        dim=dim,
        conversion_error=0.0,
    )


def _transform_exact_curve_affine(
    curve: _ExactCurve, matrix: tuple[tuple[Fraction, ...], ...], /
) -> _ExactCurve:
    """Apply exact 3D affine placement matrix ``(4, 4)`` to a 3D homogeneous _ExactCurve."""
    if curve.dim != 3:
        raise ValueError("PlacedCurve requires a 3D underlying curve.")
    transformed: list[tuple[Fraction, ...]] = []
    for hx, hy, hz, w in curve.hom_points:
        nx = matrix[0][0] * hx + matrix[0][1] * hy + matrix[0][2] * hz + matrix[0][3] * w
        ny = matrix[1][0] * hx + matrix[1][1] * hy + matrix[1][2] * hz + matrix[1][3] * w
        nz = matrix[2][0] * hx + matrix[2][1] * hy + matrix[2][2] * hz + matrix[2][3] * w
        transformed.append((nx, ny, nz, w))
    return _ExactCurve(
        degree=curve.degree,
        knots=curve.knots,
        hom_points=tuple(transformed),
        dim=3,
        conversion_error=curve.conversion_error,
    )


def _eval_exact_curve_hom(curve: _ExactCurve, u: Fraction, /) -> tuple[Fraction, ...]:
    """Evaluate an ``_ExactCurve`` at ``u`` in exact homogeneous ``Fraction`` coordinates."""
    p = curve.degree
    n = curve.num_control_points
    knots = curve.knots
    k = _find_knot_span_exact(knots, p, n, u)
    d = [curve.hom_points[j] for j in range(k - p, k + 1)]
    dim_hom = curve.dim + 1
    for r in range(1, p + 1):
        for j in range(p, r - 1, -1):
            left_k = knots[j + k - p]
            right_k = knots[j + 1 + k - r]
            denom = right_k - left_k
            alpha = _ZERO if denom == _ZERO else (u - left_k) / denom
            one_minus = _ONE - alpha
            d[j] = tuple(
                one_minus * d[j - 1][c] + alpha * d[j][c] for c in range(dim_hom)
            )
    return d[p]


def _exact_line_segment_curve(
    p0: tuple[Fraction, ...],
    p1: tuple[Fraction, ...],
    t0: float,
    t1: float,
    /,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    knots = (
        (_ZERO, _ZERO, _ONE, _ONE)
        if normalize_domain
        else (
            _float_to_fraction(t0),
            _float_to_fraction(t0),
            _float_to_fraction(t1),
            _float_to_fraction(t1),
        )
    )
    return _ExactCurve(
        degree=1,
        knots=knots,
        hom_points=(p0 + (_ONE,), p1 + (_ONE,)),
        dim=len(p0),
        conversion_error=0.0,
    )


def _exact_conic_on_unit_arc(
    center: tuple[Fraction, ...],
    first_axis: tuple[Fraction, ...],
    second_axis: tuple[Fraction, ...],
    r1: Fraction,
    r2: Fraction,
    unit_arc: _ExactCurve,
    /,
    *,
    frame_error: float = 0.0,
) -> _ExactCurve:
    """Map a canonical 2D unit-circle rational arc onto ``center + r1*c*e1 + r2*s*e2``."""
    dim = len(center)
    hom_pts = tuple(
        tuple(
            center[d] * w + r1 * hcu * first_axis[d] + r2 * hsu * second_axis[d]
            for d in range(dim)
        )
        + (w,)
        for hcu, hsu, w in unit_arc.hom_points
    )
    return _ExactCurve(
        degree=unit_arc.degree,
        knots=unit_arc.knots,
        hom_points=hom_pts,
        dim=dim,
        conversion_error=unit_arc.conversion_error + frame_error,
    )


def _trig_curve_to_exact_on_unit_arc(
    curve: CircleCurve | EllipseCurve,
    unit_arc: _ExactCurve,
    /,
) -> _ExactCurve:
    """Convert a ``CircleCurve`` or ``EllipseCurve`` using a shared unit-circle arc."""
    center, ec = _convert_exact_tuple(curve.center_exact)
    e1, ee1 = _convert_exact_tuple(curve.first_axis_exact)
    e2, ee2 = _convert_exact_tuple(curve.second_axis_exact)
    if isinstance(curve, CircleCurve):
        r1, er1 = _exact_scalar_to_fraction_with_error(curve.radius_exact)
        r2, er2 = r1, er1
    else:
        r1, er1 = _exact_scalar_to_fraction_with_error(curve.first_radius_exact)
        r2, er2 = _exact_scalar_to_fraction_with_error(curve.second_radius_exact)
    frame_err = ec + abs(float(r1)) * ee1 + abs(float(r2)) * ee2 + er1 + er2
    return _exact_conic_on_unit_arc(
        center, e1, e2, r1, r2, unit_arc, frame_error=frame_err
    )


def _rail_param_family(
    curve: AbstractCurve, /
) -> Literal["affine", "trig", "hyperbolic"] | None:
    """Classify a rail curve's exact NURBS parameterization family ``u(s)``."""
    if isinstance(curve, PlacedCurve):
        return _rail_param_family(curve.definition)
    if isinstance(curve, (LineCurve, ExactLineCurve, ParabolaCurve, BSplineCurve)):
        return "affine"
    if isinstance(curve, (CircleCurve, EllipseCurve)):
        return "trig"
    if isinstance(curve, HyperbolaCurve):
        return "hyperbolic"
    if isinstance(curve, SurfaceIsoparametricCurve):
        return _surface_iso_param_family(curve.surface, curve.fixed_axis)
    return None


def _surface_iso_param_family(
    surface: AbstractSurfacePatch, fixed_axis: int, /
) -> Literal["affine", "trig", "hyperbolic"] | None:
    if isinstance(surface, PlacedSurface):
        return _surface_iso_param_family(surface.definition, fixed_axis)
    if isinstance(surface, OffsetSurface):
        equiv = surface.analytic_equivalent()
        return None if equiv is None else _surface_iso_param_family(equiv, fixed_axis)
    if isinstance(surface, (PlanePatch, BSplineSurfacePatch)):
        return "affine"
    if isinstance(surface, (CylinderPatch, ConePatch)):
        return "trig" if fixed_axis == 1 else "affine"
    if isinstance(surface, (SpherePatch, TorusPatch)):
        return "trig"
    if isinstance(surface, ExtrusionSurface):
        return _rail_param_family(surface.curve) if fixed_axis == 1 else "affine"
    if isinstance(surface, RevolutionSurface):
        return "trig" if fixed_axis == 1 else _rail_param_family(surface.curve)
    if isinstance(surface, RuledSurface):
        if fixed_axis == 0:
            return "affine"
        f1 = _rail_param_family(surface.first)
        f2 = _rail_param_family(surface.second)
        return f1 if f1 is not None and f1 == f2 else None
    return None


def _curve_to_exact_nurbs(
    curve: AbstractCurve,
    parameter_range: tuple[float, float],
    /,
    *,
    normalize_domain: bool = True,
) -> _ExactCurve:
    """Convert any supported native curve on ``parameter_range`` to an ``_ExactCurve``."""
    t0, t1 = _validate_parameter_range(parameter_range)
    if isinstance(curve, BSplineCurve):
        raw = _bspline_curve_to_exact_raw(curve)
        return _extract_exact_curve_subinterval(
            raw, t0, t1, normalize_domain=normalize_domain
        )
    if isinstance(curve, (LineCurve, ExactLineCurve)):
        exact = _abstract_curve_to_exact(curve, t0=t0, t1=t1)
        if not normalize_domain:
            remapped = _remap_exact_knots(
                exact.knots, _float_to_fraction(t0), _float_to_fraction(t1)
            )
            return _ExactCurve(
                degree=exact.degree,
                knots=remapped,
                hom_points=exact.hom_points,
                dim=exact.dim,
                conversion_error=exact.conversion_error,
            )
        return exact
    if isinstance(curve, (CircleCurve, EllipseCurve)):
        unit_arc = _unit_circle_arc_exact_2d(t0, t1, normalize_domain=normalize_domain)
        return _trig_curve_to_exact_on_unit_arc(curve, unit_arc)
    if isinstance(curve, ParabolaCurve):
        return _parabola_to_exact_curve(curve, t0, t1, normalize_domain=normalize_domain)
    if isinstance(curve, HyperbolaCurve):
        return _hyperbola_to_exact_curve(curve, t0, t1, normalize_domain=normalize_domain)
    if isinstance(curve, PlacedCurve):
        inner = _curve_to_exact_nurbs(
            curve.definition, (t0, t1), normalize_domain=normalize_domain
        )
        return _transform_exact_curve_affine(inner, curve.affine.matrix)
    if isinstance(curve, SurfaceIsoparametricCurve):
        return _isoparametric_curve_to_exact(
            curve, (t0, t1), normalize_domain=normalize_domain
        )
    raise NotImplementedError(
        f"Cannot convert curve of type {type(curve).__name__} losslessly to NURBS."
    )


def _bspline_isoparametric_to_exact(
    surface: BSplineSurfacePatch,
    fixed_axis: int,
    fixed_val: float,
    t0: float,
    t1: float,
    /,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    """Extract an exact isoparametric curve from a ``BSplineSurfacePatch`` via de Boor."""
    surf = _bspline_surface_to_exact_raw(surface)
    if fixed_axis == 0:
        dom_lo, dom_hi = surf.u_knots[surf.u_degree], surf.u_knots[surf.num_u]
        if (
            fixed_val < float(dom_lo) - _BOUND_SNAP_TOL
            or fixed_val > float(dom_hi) + _BOUND_SNAP_TOL
        ):
            raise ValueError(
                f"Fixed u={fixed_val} lies outside BSplineSurfacePatch domain [{float(dom_lo)}, {float(dom_hi)}]."
            )
        if abs(fixed_val - float(dom_lo)) <= _BOUND_SNAP_TOL:
            fu = dom_lo
        elif abs(fixed_val - float(dom_hi)) <= _BOUND_SNAP_TOL:
            fu = dom_hi
        else:
            fu = min(dom_hi, max(dom_lo, _float_to_fraction(fixed_val)))
        hom_pts = tuple(
            _eval_exact_curve_hom(surf.u_isoparametric(j), fu) for j in range(surf.num_v)
        )
        iso = _ExactCurve(
            degree=surf.v_degree, knots=surf.v_knots, hom_points=hom_pts, dim=3
        )
        return _extract_exact_curve_subinterval(
            iso, t0, t1, normalize_domain=normalize_domain
        )
    dom_lo, dom_hi = surf.v_knots[surf.v_degree], surf.v_knots[surf.num_v]
    if (
        fixed_val < float(dom_lo) - _BOUND_SNAP_TOL
        or fixed_val > float(dom_hi) + _BOUND_SNAP_TOL
    ):
        raise ValueError(
            f"Fixed v={fixed_val} lies outside BSplineSurfacePatch domain [{float(dom_lo)}, {float(dom_hi)}]."
        )
    if abs(fixed_val - float(dom_lo)) <= _BOUND_SNAP_TOL:
        fv = dom_lo
    elif abs(fixed_val - float(dom_hi)) <= _BOUND_SNAP_TOL:
        fv = dom_hi
    else:
        fv = min(dom_hi, max(dom_lo, _float_to_fraction(fixed_val)))
    hom_pts = tuple(
        _eval_exact_curve_hom(surf.v_isoparametric(i), fv) for i in range(surf.num_u)
    )
    iso = _ExactCurve(degree=surf.u_degree, knots=surf.u_knots, hom_points=hom_pts, dim=3)
    return _extract_exact_curve_subinterval(
        iso, t0, t1, normalize_domain=normalize_domain
    )


def _vec3_to_fractions(
    values: ConvertibleToArray, /
) -> tuple[Fraction, Fraction, Fraction]:
    arr = np.asarray(values, dtype=np.float64)
    return (
        _float_to_fraction(float(arr[0])),
        _float_to_fraction(float(arr[1])),
        _float_to_fraction(float(arr[2])),
    )


def _plane_iso_to_exact(
    surface: PlanePatch,
    fixed_axis: int,
    ff: Fraction,
    t0: float,
    t1: float,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    ft0, ft1 = _float_to_fraction(t0), _float_to_fraction(t1)
    o = _vec3_to_fractions(surface.origin)
    e1 = _vec3_to_fractions(surface.first_axis)
    e2 = _vec3_to_fractions(surface.second_axis)
    if fixed_axis == 0:
        p0 = tuple(o[d] + ff * e1[d] + ft0 * e2[d] for d in range(3))
        p1 = tuple(o[d] + ff * e1[d] + ft1 * e2[d] for d in range(3))
    else:
        p0 = tuple(o[d] + ft0 * e1[d] + ff * e2[d] for d in range(3))
        p1 = tuple(o[d] + ft1 * e1[d] + ff * e2[d] for d in range(3))
    return _exact_line_segment_curve(p0, p1, t0, t1, normalize_domain=normalize_domain)


def _cylinder_iso_to_exact(
    surface: CylinderPatch,
    fixed_axis: int,
    fixed_val: float,
    t0: float,
    t1: float,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    o, _ = _convert_exact_tuple(surface.origin_exact)
    e1, _ = _convert_exact_tuple(surface.first_axis_exact)
    e2, _ = _convert_exact_tuple(surface.second_axis_exact)
    ax, _ = _convert_exact_tuple(surface.axis_exact)
    r, _ = _exact_scalar_to_fraction_with_error(surface.radius_exact)
    if fixed_axis == 0:
        ft0, ft1 = _float_to_fraction(t0), _float_to_fraction(t1)
        cu, su = (
            _float_to_fraction(math.cos(fixed_val)),
            _float_to_fraction(math.sin(fixed_val)),
        )
        base = tuple(o[d] + r * (cu * e1[d] + su * e2[d]) for d in range(3))
        p0 = tuple(base[d] + ft0 * ax[d] for d in range(3))
        p1 = tuple(base[d] + ft1 * ax[d] for d in range(3))
        return _exact_line_segment_curve(
            p0, p1, t0, t1, normalize_domain=normalize_domain
        )
    ff = _float_to_fraction(fixed_val)
    center = tuple(o[d] + ff * ax[d] for d in range(3))
    unit_arc = _unit_circle_arc_exact_2d(t0, t1, normalize_domain=normalize_domain)
    return _exact_conic_on_unit_arc(center, e1, e2, r, r, unit_arc)


def _cone_iso_to_exact(
    surface: ConePatch,
    fixed_axis: int,
    fixed_val: float,
    t0: float,
    t1: float,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    o = _vec3_to_fractions(surface.origin)
    e1 = _vec3_to_fractions(surface.first_axis)
    e2 = _vec3_to_fractions(surface.second_axis)
    ax = _vec3_to_fractions(surface.axis)
    r0 = float(np.asarray(surface.reference_radius, dtype=np.float64))
    tan_a = math.tan(float(np.asarray(surface.semi_angle, dtype=np.float64)))
    if fixed_axis == 0:
        ft0, ft1 = _float_to_fraction(t0), _float_to_fraction(t1)
        cu, su = (
            _float_to_fraction(math.cos(fixed_val)),
            _float_to_fraction(math.sin(fixed_val)),
        )
        radial = tuple(cu * e1[d] + su * e2[d] for d in range(3))
        rad0 = _float_to_fraction(r0 + t0 * tan_a)
        rad1 = _float_to_fraction(r0 + t1 * tan_a)
        p0 = tuple(o[d] + ft0 * ax[d] + rad0 * radial[d] for d in range(3))
        p1 = tuple(o[d] + ft1 * ax[d] + rad1 * radial[d] for d in range(3))
        return _exact_line_segment_curve(
            p0, p1, t0, t1, normalize_domain=normalize_domain
        )
    ff = _float_to_fraction(fixed_val)
    center = tuple(o[d] + ff * ax[d] for d in range(3))
    rad = _float_to_fraction(r0 + fixed_val * tan_a)
    if rad == _ZERO:
        return _exact_line_segment_curve(
            center, center, t0, t1, normalize_domain=normalize_domain
        )
    unit_arc = _unit_circle_arc_exact_2d(t0, t1, normalize_domain=normalize_domain)
    return _exact_conic_on_unit_arc(center, e1, e2, rad, rad, unit_arc)


def _sphere_iso_to_exact(
    surface: SpherePatch,
    fixed_axis: int,
    fixed_val: float,
    t0: float,
    t1: float,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    c = _vec3_to_fractions(surface.center)
    e1 = _vec3_to_fractions(surface.first_axis)
    e2 = _vec3_to_fractions(surface.second_axis)
    ax = _vec3_to_fractions(surface.axis)
    r = _float_to_fraction(float(np.asarray(surface.radius, dtype=np.float64)))
    unit_arc = _unit_circle_arc_exact_2d(t0, t1, normalize_domain=normalize_domain)
    if fixed_axis == 0:
        cu, su = (
            _float_to_fraction(math.cos(fixed_val)),
            _float_to_fraction(math.sin(fixed_val)),
        )
        eq = tuple(cu * e1[d] + su * e2[d] for d in range(3))
        return _exact_conic_on_unit_arc(c, eq, ax, r, r, unit_arc)
    cv, sv = (
        _float_to_fraction(math.cos(fixed_val)),
        _float_to_fraction(math.sin(fixed_val)),
    )
    center = tuple(c[d] + r * sv * ax[d] for d in range(3))
    rad = r * cv
    if rad == _ZERO:
        return _exact_line_segment_curve(
            center, center, t0, t1, normalize_domain=normalize_domain
        )
    return _exact_conic_on_unit_arc(center, e1, e2, rad, rad, unit_arc)


def _torus_iso_to_exact(
    surface: TorusPatch,
    fixed_axis: int,
    fixed_val: float,
    t0: float,
    t1: float,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    c, _ = _convert_exact_tuple(surface.center_exact)
    e1, _ = _convert_exact_tuple(surface.first_axis_exact)
    e2, _ = _convert_exact_tuple(surface.second_axis_exact)
    ax, _ = _convert_exact_tuple(surface.axis_exact)
    r_maj, _ = _exact_scalar_to_fraction_with_error(surface.major_radius_exact)
    r_min, _ = _exact_scalar_to_fraction_with_error(surface.minor_radius_exact)
    unit_arc = _unit_circle_arc_exact_2d(t0, t1, normalize_domain=normalize_domain)
    if fixed_axis == 0:
        cu, su = (
            _float_to_fraction(math.cos(fixed_val)),
            _float_to_fraction(math.sin(fixed_val)),
        )
        radial = tuple(cu * e1[d] + su * e2[d] for d in range(3))
        center = tuple(c[d] + r_maj * radial[d] for d in range(3))
        return _exact_conic_on_unit_arc(center, radial, ax, r_min, r_min, unit_arc)
    cv, sv = (
        _float_to_fraction(math.cos(fixed_val)),
        _float_to_fraction(math.sin(fixed_val)),
    )
    center = tuple(c[d] + r_min * sv * ax[d] for d in range(3))
    rad = r_maj + r_min * cv
    return _exact_conic_on_unit_arc(center, e1, e2, rad, rad, unit_arc)


def _analytic_isoparametric_to_exact(
    surface: PlanePatch | CylinderPatch | ConePatch | SpherePatch | TorusPatch,
    fixed_axis: int,
    fixed_val: float,
    t0: float,
    t1: float,
    /,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    """Exact isoparametric curve conversion for analytic quadric/toric carriers."""
    if isinstance(surface, PlanePatch):
        return _plane_iso_to_exact(
            surface,
            fixed_axis,
            _float_to_fraction(fixed_val),
            t0,
            t1,
            normalize_domain=normalize_domain,
        )
    if isinstance(surface, CylinderPatch):
        return _cylinder_iso_to_exact(
            surface, fixed_axis, fixed_val, t0, t1, normalize_domain=normalize_domain
        )
    if isinstance(surface, ConePatch):
        return _cone_iso_to_exact(
            surface, fixed_axis, fixed_val, t0, t1, normalize_domain=normalize_domain
        )
    if isinstance(surface, SpherePatch):
        return _sphere_iso_to_exact(
            surface, fixed_axis, fixed_val, t0, t1, normalize_domain=normalize_domain
        )
    return _torus_iso_to_exact(
        surface, fixed_axis, fixed_val, t0, t1, normalize_domain=normalize_domain
    )


def _revolution_iso_to_exact(
    surface: RevolutionSurface,
    fixed_axis: int,
    fixed_val: float,
    t0: float,
    t1: float,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    ax_o = _vec3_to_fractions(surface.axis_origin)
    ax_d = _vec3_to_fractions(surface.axis_direction)
    if fixed_axis == 0:
        prof = _curve_to_exact_nurbs(
            surface.curve, (t0, t1), normalize_domain=normalize_domain
        )
        cu, su = (
            _float_to_fraction(math.cos(fixed_val)),
            _float_to_fraction(math.sin(fixed_val)),
        )
        rotated: list[tuple[Fraction, ...]] = []
        for hx, hy, hz, wv in prof.hom_points:
            q = (hx / wv, hy / wv, hz / wv)
            rel = (q[0] - ax_o[0], q[1] - ax_o[1], q[2] - ax_o[2])
            dot_ax = rel[0] * ax_d[0] + rel[1] * ax_d[1] + rel[2] * ax_d[2]
            base = tuple(ax_o[d] + dot_ax * ax_d[d] for d in range(3))
            rad = tuple(q[d] - base[d] for d in range(3))
            crs = (
                ax_d[1] * rad[2] - ax_d[2] * rad[1],
                ax_d[2] * rad[0] - ax_d[0] * rad[2],
                ax_d[0] * rad[1] - ax_d[1] * rad[0],
            )
            rotated.append(
                tuple((base[d] + cu * rad[d] + su * crs[d]) * wv for d in range(3))
                + (wv,)
            )
        return _ExactCurve(
            degree=prof.degree,
            knots=prof.knots,
            hom_points=tuple(rotated),
            dim=3,
            conversion_error=prof.conversion_error,
        )
    q_pt = _vec3_to_fractions(
        eval_curve_point_and_tangent_host(surface.curve, fixed_val)[0]
    )
    rel = tuple(q_pt[d] - ax_o[d] for d in range(3))
    dot_ax = rel[0] * ax_d[0] + rel[1] * ax_d[1] + rel[2] * ax_d[2]
    base = tuple(ax_o[d] + dot_ax * ax_d[d] for d in range(3))
    rad = tuple(q_pt[d] - base[d] for d in range(3))
    if all(r == _ZERO for r in rad):
        return _exact_line_segment_curve(
            base, base, t0, t1, normalize_domain=normalize_domain
        )
    crs = (
        ax_d[1] * rad[2] - ax_d[2] * rad[1],
        ax_d[2] * rad[0] - ax_d[0] * rad[2],
        ax_d[0] * rad[1] - ax_d[1] * rad[0],
    )
    unit_arc = _unit_circle_arc_exact_2d(t0, t1, normalize_domain=normalize_domain)
    return _exact_conic_on_unit_arc(base, rad, crs, _ONE, _ONE, unit_arc)


def _swept_isoparametric_to_exact(
    surface: ExtrusionSurface | RevolutionSurface | RuledSurface,
    fixed_axis: int,
    fixed_val: float,
    t0: float,
    t1: float,
    /,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    """Exact isoparametric curve conversion for extrusion, revolution, and ruled carriers."""
    if isinstance(surface, RevolutionSurface):
        return _revolution_iso_to_exact(
            surface, fixed_axis, fixed_val, t0, t1, normalize_domain=normalize_domain
        )
    ft0, ft1 = _float_to_fraction(t0), _float_to_fraction(t1)
    if isinstance(surface, ExtrusionSurface):
        d_vec = _vec3_to_fractions(surface.direction)
        if fixed_axis == 0:
            p_u = _vec3_to_fractions(
                eval_curve_point_and_tangent_host(surface.curve, fixed_val)[0]
            )
            p0 = tuple(p_u[d] + ft0 * d_vec[d] for d in range(3))
            p1 = tuple(p_u[d] + ft1 * d_vec[d] for d in range(3))
            return _exact_line_segment_curve(
                p0, p1, t0, t1, normalize_domain=normalize_domain
            )
        ff = _float_to_fraction(fixed_val)
        prof = _curve_to_exact_nurbs(
            surface.curve, (t0, t1), normalize_domain=normalize_domain
        )
        shifted = tuple(
            (
                hx + w * ff * d_vec[0],
                hy + w * ff * d_vec[1],
                hz + w * ff * d_vec[2],
                w,
            )
            for hx, hy, hz, w in prof.hom_points
        )
        return _ExactCurve(
            degree=prof.degree,
            knots=prof.knots,
            hom_points=shifted,
            dim=3,
            conversion_error=prof.conversion_error,
        )

    # RuledSurface
    if fixed_axis == 0:
        p1 = _vec3_to_fractions(
            eval_curve_point_and_tangent_host(surface.first, fixed_val)[0]
        )
        p2 = _vec3_to_fractions(
            eval_curve_point_and_tangent_host(surface.second, fixed_val)[0]
        )
        q0 = tuple((_ONE - ft0) * p1[d] + ft0 * p2[d] for d in range(3))
        q1 = tuple((_ONE - ft1) * p1[d] + ft1 * p2[d] for d in range(3))
        return _exact_line_segment_curve(
            q0, q1, t0, t1, normalize_domain=normalize_domain
        )
    if fixed_val < -_BOUND_SNAP_TOL or fixed_val > 1.0 + _BOUND_SNAP_TOL:
        raise ValueError("RuledSurface fixed v parameter must lie in [0, 1].")
    if abs(fixed_val) <= _BOUND_SNAP_TOL:
        return _curve_to_exact_nurbs(
            surface.first, (t0, t1), normalize_domain=normalize_domain
        )
    if abs(fixed_val - 1.0) <= _BOUND_SNAP_TOL:
        return _curve_to_exact_nurbs(
            surface.second, (t0, t1), normalize_domain=normalize_domain
        )
    c1, c2 = _ruled_compatible_unified_rails(surface, t0, t1)
    fv = _float_to_fraction(max(0.0, min(1.0, fixed_val)))
    return _blend_ruled_curves_1d(c1, c2, fv, t0, t1, normalize_domain=normalize_domain)


def _isoparametric_curve_to_exact(
    curve: SurfaceIsoparametricCurve,
    parameter_range: tuple[float, float],
    /,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    t0, t1 = parameter_range
    fixed_val = float(np.asarray(curve.fixed_value, dtype=np.float64))
    surface = curve.surface
    if isinstance(surface, PlacedSurface):
        inner = _isoparametric_curve_to_exact(
            SurfaceIsoparametricCurve(surface.definition, curve.fixed_axis, fixed_val),
            parameter_range,
            normalize_domain=normalize_domain,
        )
        return _transform_exact_curve_affine(inner, surface.affine.matrix)
    if isinstance(surface, OffsetSurface):
        equiv = surface.analytic_equivalent()
        if equiv is None:
            raise NotImplementedError(
                "OffsetSurface without an exact analytic equivalent cannot produce an exact NURBS isoparametric curve."
            )
        return _isoparametric_curve_to_exact(
            SurfaceIsoparametricCurve(equiv, curve.fixed_axis, fixed_val),
            parameter_range,
            normalize_domain=normalize_domain,
        )
    if isinstance(surface, BSplineSurfacePatch):
        return _bspline_isoparametric_to_exact(
            surface,
            curve.fixed_axis,
            fixed_val,
            t0,
            t1,
            normalize_domain=normalize_domain,
        )
    if isinstance(
        surface, (PlanePatch, CylinderPatch, ConePatch, SpherePatch, TorusPatch)
    ):
        return _analytic_isoparametric_to_exact(
            surface,
            curve.fixed_axis,
            fixed_val,
            t0,
            t1,
            normalize_domain=normalize_domain,
        )
    if isinstance(surface, (ExtrusionSurface, RevolutionSurface, RuledSurface)):
        return _swept_isoparametric_to_exact(
            surface,
            curve.fixed_axis,
            fixed_val,
            t0,
            t1,
            normalize_domain=normalize_domain,
        )

    # Fallback for remaining multi-span patch carriers (e.g. TSplineSurfacePatch):
    # clamp span padding to the carrier domain and preserve exact Fraction metadata.
    dom = surface.parameter_domain
    if dom is not None:
        dom_lo = float(dom[0][curve.fixed_axis])
        dom_hi = float(dom[1][curve.fixed_axis])
        span_pad = 0.5 * min(1.0e-3, max(1.0e-12, dom_hi - dom_lo))
    else:
        dom_hi = math.inf
        span_pad = 1.0e-3
    if fixed_val + span_pad > dom_hi:
        a0, a1, pick_end = fixed_val - span_pad, fixed_val, True
    else:
        a0, a1, pick_end = fixed_val, fixed_val + span_pad, False
    box = (
        np.asarray(((a0, t0), (a1, t1)), dtype=np.float64)
        if curve.fixed_axis == 0
        else np.asarray(((t0, a0), (t1, a1)), dtype=np.float64)
    )
    patches = surface_patch_to_nurbs(surface, box, normalize_domain=normalize_domain)
    if len(patches) != 1:
        raise NotImplementedError(
            "Multi-patch SurfaceIsoparametricCurve conversion is unsupported."
        )
    surf_exact = _bspline_surface_to_exact_raw(patches[0])
    if curve.fixed_axis == 0:
        idx = surf_exact.num_u - 1 if pick_end else 0
        return surf_exact.v_isoparametric(idx)
    idx = surf_exact.num_v - 1 if pick_end else 0
    return surf_exact.u_isoparametric(idx)


@checked
def curve_to_nurbs(
    curve: AbstractCurve,
    parameter_range: tuple[float, float],
    /,
    *,
    normalize_domain: bool = True,
) -> BSplineCurve:
    """Convert a native B-Rep curve on ``parameter_range`` to an exact ``BSplineCurve``."""
    if not isinstance(normalize_domain, bool):
        raise TypeError("normalize_domain must be a boolean.")
    exact = _curve_to_exact_nurbs(
        curve, parameter_range, normalize_domain=normalize_domain
    )
    return exact.to_bspline_curve()


# ---------------------------------------------------------------------------
# Surface patch exact NURBS conversion helpers


def _flip_bspline_patch_u(patch: BSplineSurfacePatch, /) -> BSplineSurfacePatch:
    """Flip axis 0 (u) of a BSplineSurfacePatch so ``dS/du x dS/dv`` negates."""
    ctrl = np.asarray(patch.control_points, dtype=np.float64)[::-1, :, :].copy()
    weights = np.asarray(patch.weights, dtype=np.float64)[::-1, :].copy()
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    exact_u = patch.exact_u_knots
    u_lo_e = exact_u[patch.u_degree]
    u_hi_e = exact_u[ctrl.shape[0]]
    u_sum_e = u_lo_e + u_hi_e
    flipped_exact_u = tuple(u_sum_e - k for k in reversed(exact_u))
    flipped_u = np.asarray([float(k) for k in flipped_exact_u], dtype=np.float64)
    flipped_exact_pts = tuple(reversed(patch.exact_control_points))
    flipped_exact_w = tuple(reversed(patch.exact_weights))
    return BSplineSurfacePatch(
        ctrl,
        weights,
        flipped_u,
        v_knots,
        patch.u_degree,
        patch.v_degree,
        exact_control_points=flipped_exact_pts,
        exact_weights=flipped_exact_w,
        exact_u_knots=flipped_exact_u,
        exact_v_knots=patch.exact_v_knots,
    )


def _bspline_surface_to_exact_raw(patch: BSplineSurfacePatch, /) -> _ExactSurface:
    """Convert a BSplineSurfacePatch to exact homogeneous Fractions preserving its knots."""
    nu, nv = patch.control_points.shape[0], patch.control_points.shape[1]
    ex_pts = patch.exact_control_points
    ex_w = patch.exact_weights
    hom_grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for i in range(nu):
        row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for j in range(nv):
            wf, _ = _exact_scalar_to_fraction_with_error(ex_w[i][j])
            p0, _ = _exact_scalar_to_fraction_with_error(ex_pts[i][j][0])
            p1, _ = _exact_scalar_to_fraction_with_error(ex_pts[i][j][1])
            p2, _ = _exact_scalar_to_fraction_with_error(ex_pts[i][j][2])
            row.append((p0 * wf, p1 * wf, p2 * wf, wf))
        hom_grid.append(tuple(row))
    return _ExactSurface(
        u_degree=patch.u_degree,
        v_degree=patch.v_degree,
        u_knots=patch.exact_u_knots,
        v_knots=patch.exact_v_knots,
        hom_grid=tuple(hom_grid),
    )


def _extract_exact_surface_subbox(
    surf: _ExactSurface,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> _ExactSurface:
    """Extract an exact rational subpatch over ``[u0, u1] x [v0, v1]`` via separable Boehm insertion."""
    # Trim u along every v-column
    u_cols = [
        _extract_exact_curve_subinterval(
            surf.u_isoparametric(j), u0, u1, normalize_domain=normalize_domain
        )
        for j in range(surf.num_v)
    ]
    new_u_knots = u_cols[0].knots
    new_nu = u_cols[0].num_control_points
    # Trim v along every u-row of the u-trimmed grid
    v_rows = [
        _extract_exact_curve_subinterval(
            _ExactCurve(
                degree=surf.v_degree,
                knots=surf.v_knots,
                hom_points=tuple(u_cols[j].hom_points[i] for j in range(surf.num_v)),
                dim=3,
            ),
            v0,
            v1,
            normalize_domain=normalize_domain,
        )
        for i in range(new_nu)
    ]
    new_v_knots = v_rows[0].knots
    hom_grid = tuple(
        tuple((pt[0], pt[1], pt[2], pt[3]) for pt in v_rows[i].hom_points)
        for i in range(new_nu)
    )
    return _ExactSurface(
        u_degree=surf.u_degree,
        v_degree=surf.v_degree,
        u_knots=new_u_knots,
        v_knots=new_v_knots,
        hom_grid=hom_grid,
    )


def _unit_circle_arc_exact_2d(
    theta0: float, theta1: float, /, *, normalize_domain: bool
) -> _ExactCurve:
    """Exact rational quadratic NURBS for ``(cos(theta), sin(theta))`` over ``[theta0, theta1]``."""
    arc = _conic_arc_exact_curve(
        (_ZERO, _ZERO), (_ONE, _ZERO), (_ZERO, _ONE), _ONE, _ONE, theta0, theta1
    )
    if not normalize_domain:
        arc = _ExactCurve(
            degree=arc.degree,
            knots=_remap_exact_knots(
                arc.knots, _float_to_fraction(theta0), _float_to_fraction(theta1)
            ),
            hom_points=arc.hom_points,
            dim=2,
            conversion_error=arc.conversion_error,
        )
    return arc


def _plane_to_nurbs(
    patch: PlanePatch,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> BSplineSurfacePatch:
    o = tuple(
        _float_to_fraction(float(x)) for x in np.asarray(patch.origin, dtype=np.float64)
    )
    e1 = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(patch.first_axis, dtype=np.float64)
    )
    e2 = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(patch.second_axis, dtype=np.float64)
    )
    fu0, fu1 = _float_to_fraction(u0), _float_to_fraction(u1)
    fv0, fv1 = _float_to_fraction(v0), _float_to_fraction(v1)

    def corner(u: Fraction, v: Fraction) -> tuple[Fraction, Fraction, Fraction, Fraction]:
        return (
            o[0] + u * e1[0] + v * e2[0],
            o[1] + u * e1[1] + v * e2[1],
            o[2] + u * e1[2] + v * e2[2],
            _ONE,
        )

    u_knots = (_ZERO, _ZERO, _ONE, _ONE) if normalize_domain else (fu0, fu0, fu1, fu1)
    v_knots = (_ZERO, _ZERO, _ONE, _ONE) if normalize_domain else (fv0, fv0, fv1, fv1)
    surf = _ExactSurface(
        u_degree=1,
        v_degree=1,
        u_knots=u_knots,
        v_knots=v_knots,
        hom_grid=(
            (corner(fu0, fv0), corner(fu0, fv1)),
            (corner(fu1, fv0), corner(fu1, fv1)),
        ),
    )
    return surf.to_bspline_patch()


def _cylinder_to_nurbs(
    patch: CylinderPatch,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> BSplineSurfacePatch:
    o, _ = _convert_exact_tuple(patch.origin_exact)
    e1, _ = _convert_exact_tuple(patch.first_axis_exact)
    e2, _ = _convert_exact_tuple(patch.second_axis_exact)
    ax, _ = _convert_exact_tuple(patch.axis_exact)
    r, _ = _exact_scalar_to_fraction_with_error(patch.radius_exact)
    arc = _conic_arc_exact_curve(o, e1, e2, r, r, u0, u1)
    u_knots = (
        arc.knots
        if normalize_domain
        else _remap_exact_knots(arc.knots, _float_to_fraction(u0), _float_to_fraction(u1))
    )
    fv0, fv1 = _float_to_fraction(v0), _float_to_fraction(v1)
    v_knots = (_ZERO, _ZERO, _ONE, _ONE) if normalize_domain else (fv0, fv0, fv1, fv1)
    hom_grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for hx, hy, hz, w in arc.hom_points:
        c0 = (hx + w * fv0 * ax[0], hy + w * fv0 * ax[1], hz + w * fv0 * ax[2], w)
        c1 = (hx + w * fv1 * ax[0], hy + w * fv1 * ax[1], hz + w * fv1 * ax[2], w)
        hom_grid.append((c0, c1))
    return _ExactSurface(
        u_degree=arc.degree,
        v_degree=1,
        u_knots=u_knots,
        v_knots=v_knots,
        hom_grid=tuple(hom_grid),
    ).to_bspline_patch()


def _cone_to_nurbs(
    patch: ConePatch,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> BSplineSurfacePatch:
    o = tuple(
        _float_to_fraction(float(x)) for x in np.asarray(patch.origin, dtype=np.float64)
    )
    e1 = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(patch.first_axis, dtype=np.float64)
    )
    e2 = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(patch.second_axis, dtype=np.float64)
    )
    ax = tuple(
        _float_to_fraction(float(x)) for x in np.asarray(patch.axis, dtype=np.float64)
    )
    r0 = float(np.asarray(patch.reference_radius, dtype=np.float64))
    tan_a = math.tan(float(np.asarray(patch.semi_angle, dtype=np.float64)))
    rad0 = _float_to_fraction(r0 + v0 * tan_a)
    rad1 = _float_to_fraction(r0 + v1 * tan_a)
    fv0, fv1 = _float_to_fraction(v0), _float_to_fraction(v1)
    unit_u = _unit_circle_arc_exact_2d(u0, u1, normalize_domain=normalize_domain)
    v_knots = (_ZERO, _ZERO, _ONE, _ONE) if normalize_domain else (fv0, fv0, fv1, fv1)
    hom_grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for hc, hs, w in unit_u.hom_points:
        cu = hc / w
        su = hs / w
        radial = (
            cu * e1[0] + su * e2[0],
            cu * e1[1] + su * e2[1],
            cu * e1[2] + su * e2[2],
        )
        p0 = tuple((o[d] + fv0 * ax[d] + rad0 * radial[d]) * w for d in range(3)) + (w,)
        p1 = tuple((o[d] + fv1 * ax[d] + rad1 * radial[d]) * w for d in range(3)) + (w,)
        hom_grid.append(((p0[0], p0[1], p0[2], p0[3]), (p1[0], p1[1], p1[2], p1[3])))
    return _ExactSurface(
        u_degree=unit_u.degree,
        v_degree=1,
        u_knots=unit_u.knots,
        v_knots=v_knots,
        hom_grid=tuple(hom_grid),
    ).to_bspline_patch()


def _sphere_to_nurbs(
    patch: SpherePatch,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> BSplineSurfacePatch:
    c = tuple(
        _float_to_fraction(float(x)) for x in np.asarray(patch.center, dtype=np.float64)
    )
    e1 = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(patch.first_axis, dtype=np.float64)
    )
    e2 = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(patch.second_axis, dtype=np.float64)
    )
    ax = tuple(
        _float_to_fraction(float(x)) for x in np.asarray(patch.axis, dtype=np.float64)
    )
    r = _float_to_fraction(float(np.asarray(patch.radius, dtype=np.float64)))
    arc_u = _unit_circle_arc_exact_2d(u0, u1, normalize_domain=normalize_domain)
    arc_v = _unit_circle_arc_exact_2d(v0, v1, normalize_domain=normalize_domain)
    hom_grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for hcu, hsu, wu in arc_u.hom_points:
        cu, su = hcu / wu, hsu / wu
        eq = (
            cu * e1[0] + su * e2[0],
            cu * e1[1] + su * e2[1],
            cu * e1[2] + su * e2[2],
        )
        row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for hcv, hsv, wv in arc_v.hom_points:
            cv, sv = hcv / wv, hsv / wv
            w = wu * wv
            px = (c[0] + r * (cv * eq[0] + sv * ax[0])) * w
            py = (c[1] + r * (cv * eq[1] + sv * ax[1])) * w
            pz = (c[2] + r * (cv * eq[2] + sv * ax[2])) * w
            row.append((px, py, pz, w))
        hom_grid.append(tuple(row))
    return _ExactSurface(
        u_degree=arc_u.degree,
        v_degree=arc_v.degree,
        u_knots=arc_u.knots,
        v_knots=arc_v.knots,
        hom_grid=tuple(hom_grid),
    ).to_bspline_patch()


def _torus_to_nurbs(
    patch: TorusPatch,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> BSplineSurfacePatch:
    c, _ = _convert_exact_tuple(patch.center_exact)
    e1, _ = _convert_exact_tuple(patch.first_axis_exact)
    e2, _ = _convert_exact_tuple(patch.second_axis_exact)
    ax, _ = _convert_exact_tuple(patch.axis_exact)
    r_maj, _ = _exact_scalar_to_fraction_with_error(patch.major_radius_exact)
    r_min, _ = _exact_scalar_to_fraction_with_error(patch.minor_radius_exact)
    arc_u = _unit_circle_arc_exact_2d(u0, u1, normalize_domain=normalize_domain)
    arc_v = _unit_circle_arc_exact_2d(v0, v1, normalize_domain=normalize_domain)
    hom_grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for hcu, hsu, wu in arc_u.hom_points:
        cu, su = hcu / wu, hsu / wu
        radial = (
            cu * e1[0] + su * e2[0],
            cu * e1[1] + su * e2[1],
            cu * e1[2] + su * e2[2],
        )
        row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for hcv, hsv, wv in arc_v.hom_points:
            cv, sv = hcv / wv, hsv / wv
            w = wu * wv
            rad = r_maj + r_min * cv
            px = (c[0] + rad * radial[0] + (r_min * sv) * ax[0]) * w
            py = (c[1] + rad * radial[1] + (r_min * sv) * ax[1]) * w
            pz = (c[2] + rad * radial[2] + (r_min * sv) * ax[2]) * w
            row.append((px, py, pz, w))
        hom_grid.append(tuple(row))
    return _ExactSurface(
        u_degree=arc_u.degree,
        v_degree=arc_v.degree,
        u_knots=arc_u.knots,
        v_knots=arc_v.knots,
        hom_grid=tuple(hom_grid),
    ).to_bspline_patch()


def _extrusion_to_nurbs(
    patch: ExtrusionSurface,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> BSplineSurfacePatch:
    prof = _curve_to_exact_nurbs(patch.curve, (u0, u1), normalize_domain=normalize_domain)
    d_vec = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(patch.direction, dtype=np.float64)
    )
    fv0, fv1 = _float_to_fraction(v0), _float_to_fraction(v1)
    v_knots = (_ZERO, _ZERO, _ONE, _ONE) if normalize_domain else (fv0, fv0, fv1, fv1)
    hom_grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for hx, hy, hz, w in prof.hom_points:
        c0 = (
            hx + w * fv0 * d_vec[0],
            hy + w * fv0 * d_vec[1],
            hz + w * fv0 * d_vec[2],
            w,
        )
        c1 = (
            hx + w * fv1 * d_vec[0],
            hy + w * fv1 * d_vec[1],
            hz + w * fv1 * d_vec[2],
            w,
        )
        hom_grid.append((c0, c1))
    return _ExactSurface(
        u_degree=prof.degree,
        v_degree=1,
        u_knots=prof.knots,
        v_knots=v_knots,
        hom_grid=tuple(hom_grid),
    ).to_bspline_patch()


def _bernstein_product_1d_exact(
    a_seg: Sequence[tuple[Fraction, ...]],
    b_seg: Sequence[Fraction],
    /,
) -> tuple[tuple[Fraction, ...], ...]:
    """Exact Bernstein polynomial product of vector ``a_seg`` (deg p) and scalar ``b_seg`` (deg p)."""
    p = len(a_seg) - 1
    deg_out = 2 * p
    dim = len(a_seg[0])
    out: list[tuple[Fraction, ...]] = []
    for m in range(deg_out + 1):
        denom = math.comb(deg_out, m)
        acc = [_ZERO] * dim
        i_lo = max(0, m - p)
        i_hi = min(p, m)
        for i in range(i_lo, i_hi + 1):
            j = m - i
            coeff = Fraction(math.comb(p, i) * math.comb(p, j), denom)
            bj = b_seg[j]
            ai = a_seg[i]
            for d in range(dim):
                acc[d] += coeff * ai[d] * bj
        out.append(tuple(acc))
    return tuple(out)


def _ruled_compatible_unified_rails(
    patch: RuledSurface, u0: float, u1: float, /
) -> tuple[_ExactCurve, _ExactCurve]:
    """Validate identical rail parameterization family ``u(s)`` and unify both rails."""
    fam1 = _rail_param_family(patch.first)
    fam2 = _rail_param_family(patch.second)
    if fam1 is None or fam2 is None or fam1 != fam2:
        raise NotImplementedError(
            "RuledSurface with incompatible rail parameterizations is non-rational and cannot be converted losslessly to NURBS."
        )
    c1_raw = _curve_to_exact_nurbs(patch.first, (u0, u1), normalize_domain=True)
    c2_raw = _curve_to_exact_nurbs(patch.second, (u0, u1), normalize_domain=True)
    c1, c2 = _unify_exact_curves((c1_raw, c2_raw))
    return c1, c2


def _ruled_proportional_ratio(c1: _ExactCurve, c2: _ExactCurve, /) -> Fraction | None:
    w1 = c1.exact_weights()
    w2 = c2.exact_weights()
    ratio = w1[0] / w2[0]
    if all(w1[i] == ratio * w2[i] for i in range(len(w1))):
        return ratio
    return None


def _ruled_bezier_common_denominator_spans(
    c1: _ExactCurve, c2: _ExactCurve, /
) -> tuple[
    int,
    tuple[tuple[Fraction, int], ...],
    list[tuple[tuple[Fraction, ...], tuple[Fraction, ...], tuple[Fraction, ...]]],
]:
    """Decompose ``c1, c2`` to Bezier spans and compute ``(a1*w2, a2*w1, w1*w2)``."""
    p = c1.degree
    interior = _distinct_interior_knots(c1.knots, p, c1.num_control_points)
    b1, b2 = c1, c2
    for u_val, mult in interior:
        if mult < p:
            b1 = _insert_knot(b1, u_val, p - mult)
            b2 = _insert_knot(b2, u_val, p - mult)
    num_spans = len(interior) + 1
    deg_out = 2 * p
    spans: list[
        tuple[tuple[Fraction, ...], tuple[Fraction, ...], tuple[Fraction, ...]]
    ] = []
    for sp_idx in range(num_spans):
        seg1 = b1.hom_points[sp_idx * p : sp_idx * p + p + 1]
        seg2 = b2.hom_points[sp_idx * p : sp_idx * p + p + 1]
        a1_w2 = _bernstein_product_1d_exact(
            tuple(pt[:3] for pt in seg1), tuple(pt[3] for pt in seg2)
        )
        a2_w1 = _bernstein_product_1d_exact(
            tuple(pt[:3] for pt in seg2), tuple(pt[3] for pt in seg1)
        )
        w_prod = _bernstein_product_1d_exact(
            tuple((pt[3],) for pt in seg1), tuple(pt[3] for pt in seg2)
        )
        start_k = 0 if sp_idx == 0 else 1
        for k in range(start_k, deg_out + 1):
            spans.append((a1_w2[k], a2_w1[k], w_prod[k]))
    return deg_out, interior, spans


def _common_denominator_knots(
    deg_out: int,
    interior: tuple[tuple[Fraction, int], ...],
    u0: float,
    u1: float,
    /,
    *,
    normalize_domain: bool,
) -> tuple[Fraction, ...]:
    knot_list: list[Fraction] = [_ZERO] * (deg_out + 1)
    for u_val, _ in interior:
        knot_list.extend([u_val] * deg_out)
    knot_list.extend([_ONE] * (deg_out + 1))
    u_knots = tuple(knot_list)
    if not normalize_domain:
        return _remap_exact_knots(u_knots, _float_to_fraction(u0), _float_to_fraction(u1))
    return u_knots


def _blend_ruled_curves_1d(
    c1: _ExactCurve,
    c2: _ExactCurve,
    fv: Fraction,
    u0: float,
    u1: float,
    /,
    *,
    normalize_domain: bool,
) -> _ExactCurve:
    """Exact rational 1D blend ``(1 - fv) * c1 + fv * c2``."""
    om = _ONE - fv
    ratio = _ruled_proportional_ratio(c1, c2)
    if ratio is not None:
        c2_scaled = _scale_hom_curve(c2, ratio)
        u_knots = (
            c1.knots
            if normalize_domain
            else _remap_exact_knots(
                c1.knots, _float_to_fraction(u0), _float_to_fraction(u1)
            )
        )
        hom_pts = tuple(
            (
                om * p1[0] + fv * p2[0],
                om * p1[1] + fv * p2[1],
                om * p1[2] + fv * p2[2],
                p1[3],
            )
            for p1, p2 in zip(c1.hom_points, c2_scaled.hom_points, strict=True)
        )
        return _ExactCurve(degree=c1.degree, knots=u_knots, hom_points=hom_pts, dim=3)
    deg_out, interior, spans = _ruled_bezier_common_denominator_spans(c1, c2)
    u_knots = _common_denominator_knots(
        deg_out, interior, u0, u1, normalize_domain=normalize_domain
    )
    hom_pts = tuple(
        (
            om * a1[0] + fv * a2[0],
            om * a1[1] + fv * a2[1],
            om * a1[2] + fv * a2[2],
            wp[0],
        )
        for a1, a2, wp in spans
    )
    return _ExactCurve(degree=deg_out, knots=u_knots, hom_points=hom_pts, dim=3)


def _ruled_to_nurbs(
    patch: RuledSurface,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> BSplineSurfacePatch:
    if v0 < -_BOUND_SNAP_TOL or v1 > 1.0 + _BOUND_SNAP_TOL:
        raise ValueError("RuledSurface v parameter bounds must lie in [0, 1].")
    c1, c2 = _ruled_compatible_unified_rails(patch, u0, u1)
    fv0 = _float_to_fraction(max(0.0, min(1.0, v0)))
    fv1 = _float_to_fraction(max(0.0, min(1.0, v1)))
    v_knots = (_ZERO, _ZERO, _ONE, _ONE) if normalize_domain else (fv0, fv0, fv1, fv1)
    om0, om1 = _ONE - fv0, _ONE - fv1

    ratio = _ruled_proportional_ratio(c1, c2)
    if ratio is not None:
        c2_scaled = _scale_hom_curve(c2, ratio)
        u_knots = (
            c1.knots
            if normalize_domain
            else _remap_exact_knots(
                c1.knots, _float_to_fraction(u0), _float_to_fraction(u1)
            )
        )
        hom_grid = tuple(
            (
                (
                    om0 * p1[0] + fv0 * p2[0],
                    om0 * p1[1] + fv0 * p2[1],
                    om0 * p1[2] + fv0 * p2[2],
                    p1[3],
                ),
                (
                    om1 * p1[0] + fv1 * p2[0],
                    om1 * p1[1] + fv1 * p2[1],
                    om1 * p1[2] + fv1 * p2[2],
                    p1[3],
                ),
            )
            for p1, p2 in zip(c1.hom_points, c2_scaled.hom_points, strict=True)
        )
        return _ExactSurface(
            u_degree=c1.degree,
            v_degree=1,
            u_knots=u_knots,
            v_knots=v_knots,
            hom_grid=hom_grid,
        ).to_bspline_patch()

    deg_out, interior, spans = _ruled_bezier_common_denominator_spans(c1, c2)
    u_knots = _common_denominator_knots(
        deg_out, interior, u0, u1, normalize_domain=normalize_domain
    )
    prod_rows = tuple(
        (
            (
                om0 * a1[0] + fv0 * a2[0],
                om0 * a1[1] + fv0 * a2[1],
                om0 * a1[2] + fv0 * a2[2],
                wp[0],
            ),
            (
                om1 * a1[0] + fv1 * a2[0],
                om1 * a1[1] + fv1 * a2[1],
                om1 * a1[2] + fv1 * a2[2],
                wp[0],
            ),
        )
        for a1, a2, wp in spans
    )
    return _ExactSurface(
        u_degree=deg_out,
        v_degree=1,
        u_knots=u_knots,
        v_knots=v_knots,
        hom_grid=prod_rows,
    ).to_bspline_patch()


def _revolution_to_nurbs(
    patch: RevolutionSurface,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> BSplineSurfacePatch:
    """Exact NURBS for RevolutionSurface (axis 0 = angle u, axis 1 = profile v)."""
    prof = _curve_to_exact_nurbs(patch.curve, (v0, v1), normalize_domain=normalize_domain)
    arc_u = _unit_circle_arc_exact_2d(u0, u1, normalize_domain=normalize_domain)
    ax_o = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(patch.axis_origin, dtype=np.float64)
    )
    ax_d = tuple(
        _float_to_fraction(float(x))
        for x in np.asarray(patch.axis_direction, dtype=np.float64)
    )
    # Precompute profile Euclidean points, axial projections, radial vectors, and cross terms.
    prof_data: list[
        tuple[
            tuple[Fraction, Fraction, Fraction],
            tuple[Fraction, Fraction, Fraction],
            tuple[Fraction, Fraction, Fraction],
            Fraction,
        ]
    ] = []
    for hx, hy, hz, wv in prof.hom_points:
        q = (hx / wv, hy / wv, hz / wv)
        rel = (q[0] - ax_o[0], q[1] - ax_o[1], q[2] - ax_o[2])
        dot_ax = rel[0] * ax_d[0] + rel[1] * ax_d[1] + rel[2] * ax_d[2]
        base = (
            ax_o[0] + dot_ax * ax_d[0],
            ax_o[1] + dot_ax * ax_d[1],
            ax_o[2] + dot_ax * ax_d[2],
        )
        rad = (q[0] - base[0], q[1] - base[1], q[2] - base[2])
        crs = (
            ax_d[1] * rad[2] - ax_d[2] * rad[1],
            ax_d[2] * rad[0] - ax_d[0] * rad[2],
            ax_d[0] * rad[1] - ax_d[1] * rad[0],
        )
        prof_data.append((base, rad, crs, wv))

    hom_grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for hcu, hsu, wu in arc_u.hom_points:
        cu, su = hcu / wu, hsu / wu
        row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for base, rad, crs, wv in prof_data:
            w = wu * wv
            px = (base[0] + cu * rad[0] + su * crs[0]) * w
            py = (base[1] + cu * rad[1] + su * crs[1]) * w
            pz = (base[2] + cu * rad[2] + su * crs[2]) * w
            row.append((px, py, pz, w))
        hom_grid.append(tuple(row))
    return _ExactSurface(
        u_degree=arc_u.degree,
        v_degree=prof.degree,
        u_knots=arc_u.knots,
        v_knots=prof.knots,
        hom_grid=tuple(hom_grid),
    ).to_bspline_patch()


def _transform_bspline_patch_affine(
    patch: BSplineSurfacePatch, matrix: tuple[tuple[Fraction, ...], ...], /
) -> BSplineSurfacePatch:
    """Apply exact 3D affine placement matrix ``(4, 4)`` to a BSplineSurfacePatch."""
    surf = _bspline_surface_to_exact_raw(patch)
    hom_grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
    for row in surf.hom_grid:
        new_row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
        for hx, hy, hz, w in row:
            nx = (
                matrix[0][0] * hx
                + matrix[0][1] * hy
                + matrix[0][2] * hz
                + matrix[0][3] * w
            )
            ny = (
                matrix[1][0] * hx
                + matrix[1][1] * hy
                + matrix[1][2] * hz
                + matrix[1][3] * w
            )
            nz = (
                matrix[2][0] * hx
                + matrix[2][1] * hy
                + matrix[2][2] * hz
                + matrix[2][3] * w
            )
            new_row.append((nx, ny, nz, w))
        hom_grid.append(tuple(new_row))
    return _ExactSurface(
        u_degree=surf.u_degree,
        v_degree=surf.v_degree,
        u_knots=surf.u_knots,
        v_knots=surf.v_knots,
        hom_grid=tuple(hom_grid),
    ).to_bspline_patch()


def _tspline_to_nurbs(
    patch: TSplineSurfacePatch,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> tuple[BSplineSurfacePatch, ...]:
    """Convert each intersecting bicubic T-spline Bezier span into a BSplineSurfacePatch."""
    prepared = patch.prepare_spans()
    emitted: list[BSplineSurfacePatch] = []
    for span in prepared.spans:
        (raw_su0, raw_su1), (raw_sv0, raw_sv1) = span.parameter_bounds
        su0_f, _ = _exact_scalar_to_fraction_with_error(raw_su0)
        su1_f, _ = _exact_scalar_to_fraction_with_error(raw_su1)
        sv0_f, _ = _exact_scalar_to_fraction_with_error(raw_sv0)
        sv1_f, _ = _exact_scalar_to_fraction_with_error(raw_sv1)
        iu0 = max(float(su0_f), u0)
        iu1 = min(float(su1_f), u1)
        iv0 = max(float(sv0_f), v0)
        iv1 = min(float(sv1_f), v1)
        if iu1 <= iu0 + 1.0e-14 or iv1 <= iv0 + 1.0e-14:
            continue
        p_u, p_v = span.degrees
        hom_coeffs = span.homogeneous_bernstein_coefficients
        hom_grid: list[tuple[tuple[Fraction, Fraction, Fraction, Fraction], ...]] = []
        for i in range(p_u + 1):
            row: list[tuple[Fraction, Fraction, Fraction, Fraction]] = []
            for j in range(p_v + 1):
                entry = hom_coeffs[i][j]
                c0, _ = _exact_scalar_to_fraction_with_error(entry[0])
                c1, _ = _exact_scalar_to_fraction_with_error(entry[1])
                c2, _ = _exact_scalar_to_fraction_with_error(entry[2])
                cw, _ = _exact_scalar_to_fraction_with_error(entry[3])
                row.append((c0, c1, c2, cw))
            hom_grid.append(tuple(row))
        span_surf = _ExactSurface(
            u_degree=p_u,
            v_degree=p_v,
            u_knots=(su0_f,) * (p_u + 1) + (su1_f,) * (p_u + 1),
            v_knots=(sv0_f,) * (p_v + 1) + (sv1_f,) * (p_v + 1),
            hom_grid=tuple(hom_grid),
        )
        clipped = _extract_exact_surface_subbox(
            span_surf, iu0, iu1, iv0, iv1, normalize_domain=normalize_domain
        )
        emitted.append(clipped.to_bspline_patch())
    if not emitted:
        raise ValueError(
            "TSplineSurfacePatch parameter_bounds did not intersect any active Bezier span."
        )
    return tuple(emitted)


def _convert_patch_unoriented(
    patch: AbstractSurfacePatch,
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    /,
    *,
    normalize_domain: bool,
) -> tuple[BSplineSurfacePatch, ...]:
    if isinstance(patch, BSplineSurfacePatch):
        raw = _bspline_surface_to_exact_raw(patch)
        clipped = _extract_exact_surface_subbox(
            raw, u0, u1, v0, v1, normalize_domain=normalize_domain
        )
        return (clipped.to_bspline_patch(),)
    if isinstance(patch, PlanePatch):
        return (
            _plane_to_nurbs(patch, u0, u1, v0, v1, normalize_domain=normalize_domain),
        )
    if isinstance(patch, CylinderPatch):
        return (
            _cylinder_to_nurbs(patch, u0, u1, v0, v1, normalize_domain=normalize_domain),
        )
    if isinstance(patch, ConePatch):
        return (_cone_to_nurbs(patch, u0, u1, v0, v1, normalize_domain=normalize_domain),)
    if isinstance(patch, SpherePatch):
        return (
            _sphere_to_nurbs(patch, u0, u1, v0, v1, normalize_domain=normalize_domain),
        )
    if isinstance(patch, TorusPatch):
        return (
            _torus_to_nurbs(patch, u0, u1, v0, v1, normalize_domain=normalize_domain),
        )
    if isinstance(patch, ExtrusionSurface):
        return (
            _extrusion_to_nurbs(patch, u0, u1, v0, v1, normalize_domain=normalize_domain),
        )
    if isinstance(patch, RuledSurface):
        return (
            _ruled_to_nurbs(patch, u0, u1, v0, v1, normalize_domain=normalize_domain),
        )
    if isinstance(patch, RevolutionSurface):
        return (
            _revolution_to_nurbs(
                patch, u0, u1, v0, v1, normalize_domain=normalize_domain
            ),
        )
    if isinstance(patch, PlacedSurface):
        base_patches = _convert_patch_unoriented(
            patch.definition, u0, u1, v0, v1, normalize_domain=normalize_domain
        )
        return tuple(
            _transform_bspline_patch_affine(item, patch.affine.matrix)
            for item in base_patches
        )
    if isinstance(patch, OffsetSurface):
        equiv = patch.analytic_equivalent()
        if equiv is None:
            raise NotImplementedError(
                "OffsetSurface without an exact analytic equivalent cannot be converted losslessly to NURBS."
            )
        return _convert_patch_unoriented(
            equiv, u0, u1, v0, v1, normalize_domain=normalize_domain
        )
    if isinstance(patch, TSplineSurfacePatch):
        return _tspline_to_nurbs(patch, u0, u1, v0, v1, normalize_domain=normalize_domain)
    raise NotImplementedError(
        f"Cannot convert surface patch of type {type(patch).__name__} losslessly to NURBS."
    )


@checked
def surface_patch_to_nurbs(
    patch: AbstractSurfacePatch,
    parameter_bounds: ConvertibleToArray,
    /,
    *,
    orientation: int = 1,
    normalize_domain: bool = True,
) -> tuple[BSplineSurfacePatch, ...]:
    """Convert a native surface patch over ``parameter_bounds`` into exact NURBS patch(es).

    When ``orientation == -1``, axis 0 (``u``) of every emitted patch is flipped so
    that ``dS/du x dS/dv`` aligns with the positive outward normal ``orientation * N``.
    """
    if isinstance(orientation, bool) or not isinstance(orientation, int):
        raise TypeError("orientation must be an integer (+1 or -1).")
    if orientation not in (-1, 1):
        raise ValueError(f"orientation must be +1 or -1; got {orientation!r}.")
    if not isinstance(normalize_domain, bool):
        raise TypeError("normalize_domain must be a boolean.")
    box = _validate_parameter_bounds(parameter_bounds)
    u0, v0 = float(box[0, 0]), float(box[0, 1])
    u1, v1 = float(box[1, 0]), float(box[1, 1])
    patches = _convert_patch_unoriented(
        patch, u0, u1, v0, v1, normalize_domain=normalize_domain
    )
    if orientation == -1:
        return tuple(_flip_bspline_patch_u(item) for item in patches)
    return patches


__all__ = [
    "curve_to_nurbs",
    "surface_patch_to_nurbs",
]
