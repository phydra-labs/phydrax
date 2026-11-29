#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host curve/surface evaluation, zero-JAX curve inversion, and p-curve recovery."""

from __future__ import annotations

from fractions import Fraction
from math import atan2, isfinite, pi
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from .._meshcore import meshcore_available
from ..discretization._exact_algebraic_geometry import ExactScalar, RadicalElement
from ..geometry._interval_enclosure import prepare_interval_function
from ..geometry.brep._boolean_core import AffinePCurve, PeriodicPCurve
from ..geometry.brep._carrier_pieces import carrier_payload
from ..geometry.brep._correspondence import (
    _affine_surface_frame,
    _plane_parameter_vector,
    native_edge_pcurve,
    torus_circle_pcurve,
)
from ..geometry.brep._intersection import TrimIntersectionRoot, TrimRootEndpoint
from ..geometry.brep._intersection_curve import CurveTrimSegment, IntersectionSide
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
    HyperbolaCurve,
    LineCurve,
    OffsetCurve,
    OffsetSurface,
    ParabolaCurve,
    PlanePatch,
    RevolutionSurface,
    RuledSurface,
    SpherePatch,
    surface_differential,
    SurfaceIsoparametricCurve,
    TorusPatch,
)
from ..geometry.brep._placed import PlacedCurve, PlacedSurface
from ..geometry.brep._source_correspondence import (
    _affine_curve_coefficients,
    _harmonic_coefficients,
)
from ..typing import checked
from ._cad_policy import (
    _AUTHORED_DECIMAL_RELATIVE,
    _TWO_PI,
    _ZERO_UV,
    CadCurveFitPolicy,
)


# ---------------------------------------- host NumPy / C++20 B-spline kernels


def _bspline_basis_derivs_host(
    knots: np.ndarray,
    degree: int,
    n_ctrl: int,
    params: np.ndarray,
    max_order: int,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute span indices ``(N,)`` and basis/derivatives ``(N, max_order + 1, p + 1)``."""
    t_arr = np.asarray(params, dtype=np.float64).reshape((-1,))
    count = t_arr.shape[0]
    p = degree
    spans = np.empty((count,), dtype=np.int64)
    ders = np.zeros((count, max_order + 1, p + 1), dtype=np.float64)
    if count == 0:
        return spans, ders
    k_lo = float(knots[p])
    k_hi = float(knots[n_ctrl])
    t_clamped = np.clip(t_arr, k_lo, k_hi)
    raw_spans = np.searchsorted(knots, t_clamped, side="right") - 1
    spans = np.clip(raw_spans, p, n_ctrl - 1)
    if max_order == 0:
        basis = np.zeros((count, p + 1), dtype=np.float64)
        basis[:, 0] = 1.0
        left = np.zeros((count, p + 1), dtype=np.float64)
        right = np.zeros((count, p + 1), dtype=np.float64)
        for j in range(1, p + 1):
            left[:, j] = t_clamped - knots[spans + 1 - j]
            right[:, j] = knots[spans + j] - t_clamped
            saved = np.zeros((count,), dtype=np.float64)
            for r in range(j):
                denom = right[:, r + 1] + left[:, j - r]
                temp = np.where(denom != 0.0, basis[:, r] / denom, 0.0)
                basis[:, r] = saved + right[:, r + 1] * temp
                saved = left[:, j - r] * temp
            basis[:, j] = saved
        ders[:, 0, :] = basis
        return spans, ders

    order_cap = min(max_order, p)
    ndu = np.zeros((count, p + 1, p + 1), dtype=np.float64)
    ndu[:, 0, 0] = 1.0
    left = np.zeros((count, p + 1), dtype=np.float64)
    right = np.zeros((count, p + 1), dtype=np.float64)
    for j in range(1, p + 1):
        left[:, j] = t_clamped - knots[spans + 1 - j]
        right[:, j] = knots[spans + j] - t_clamped
        saved = np.zeros((count,), dtype=np.float64)
        for r in range(j):
            ndu[:, j, r] = right[:, r + 1] + left[:, j - r]
            denom = ndu[:, j, r]
            temp = np.where(denom != 0.0, ndu[:, r, j - 1] / denom, 0.0)
            ndu[:, r, j] = saved + right[:, r + 1] * temp
            saved = left[:, j - r] * temp
        ndu[:, j, j] = saved
    ders[:, 0, :] = ndu[:, :, p]
    a = np.zeros((count, 2, p + 1), dtype=np.float64)
    for r in range(p + 1):
        s1 = 0
        s2 = 1
        a[:, 0, 0] = 1.0
        for k in range(1, order_cap + 1):
            d = np.zeros((count,), dtype=np.float64)
            rk = r - k
            pk = p - k
            if r >= k:
                denom = ndu[:, pk + 1, rk]
                a[:, s2, 0] = np.where(denom != 0.0, a[:, s1, 0] / denom, 0.0)
                d = a[:, s2, 0] * ndu[:, rk, pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if (r - 1) <= pk else p - r
            for j in range(j1, j2 + 1):
                denom = ndu[:, pk + 1, rk + j]
                a[:, s2, j] = np.where(
                    denom != 0.0, (a[:, s1, j] - a[:, s1, j - 1]) / denom, 0.0
                )
                d = d + a[:, s2, j] * ndu[:, rk + j, pk]
            if r <= pk:
                denom = ndu[:, pk + 1, r]
                a[:, s2, k] = np.where(denom != 0.0, -a[:, s1, k - 1] / denom, 0.0)
                d = d + a[:, s2, k] * ndu[:, r, pk]
            ders[:, k, r] = d
            s1, s2 = s2, s1
    factor = float(p)
    for k in range(1, order_cap + 1):
        ders[:, k, :] *= factor
        factor *= float(p - k)
    return spans, ders


def eval_bspline_curve_host(
    curve: BSplineCurve,
    params: np.ndarray,
    /,
    *,
    max_order: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate a B-spline/NURBS curve and optional 1st/2nd derivatives on host."""
    t_arr = np.asarray(params, dtype=np.float64).reshape((-1,))
    count = t_arr.shape[0]
    dim = curve.ambient_dimension
    if count == 0:
        empty = np.empty((0, dim), dtype=np.float64)
        return (
            empty,
            empty.copy() if max_order >= 1 else None,
            empty.copy() if max_order >= 2 else None,
        )
    knots = np.asarray(curve.knots, dtype=np.float64)
    ctrl = np.asarray(curve.control_points, dtype=np.float64)
    weights = np.asarray(curve.weights, dtype=np.float64)
    is_rational = bool(np.any(weights != 1.0))
    if meshcore_available():
        from .._meshcore import cad_eval_bspline_batch

        res = cad_eval_bspline_batch(
            1,
            curve.degree,
            None,
            knots,
            None,
            ctrl,
            t_arr,
            weights=weights if is_rational else None,
            max_order=max_order,
        )
        return res.positions, res.d1_u, res.d2_uu

    p = curve.degree
    n_ctrl = ctrl.shape[0]
    spans, ders = _bspline_basis_derivs_host(knots, p, n_ctrl, t_arr, max_order)
    offsets = spans[:, None] - p + np.arange(p + 1, dtype=np.int64)[None, :]
    local_ctrl = ctrl[offsets]
    if not is_rational:
        pos = np.sum(ders[:, 0, :, None] * local_ctrl, axis=1)
        d1 = np.sum(ders[:, 1, :, None] * local_ctrl, axis=1) if max_order >= 1 else None
        d2 = np.sum(ders[:, 2, :, None] * local_ctrl, axis=1) if max_order >= 2 else None
        return pos, d1, d2

    local_w = weights[offsets]
    weighted_ctrl = local_ctrl * local_w[:, :, None]
    w0 = np.sum(ders[:, 0, :] * local_w, axis=1, keepdims=True)
    a0 = np.sum(ders[:, 0, :, None] * weighted_ctrl, axis=1)
    pos = a0 / w0
    if max_order == 0:
        return pos, None, None
    w1 = np.sum(ders[:, 1, :] * local_w, axis=1, keepdims=True)
    a1 = np.sum(ders[:, 1, :, None] * weighted_ctrl, axis=1)
    d1 = (a1 - w1 * pos) / w0
    if max_order == 1:
        return pos, d1, None
    w2 = np.sum(ders[:, 2, :] * local_w, axis=1, keepdims=True)
    a2 = np.sum(ders[:, 2, :, None] * weighted_ctrl, axis=1)
    d2 = (a2 - 2.0 * w1 * d1 - w2 * pos) / w0
    return pos, d1, d2


def eval_bspline_surface_host(
    patch: BSplineSurfacePatch,
    uv: np.ndarray,
    /,
    *,
    max_order: int = 0,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate a B-spline/NURBS surface and optional ``(du, dv)`` tangents on host."""
    uv_arr = np.asarray(uv, dtype=np.float64).reshape((-1, 2))
    count = uv_arr.shape[0]
    if count == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return (
            empty,
            empty.copy() if max_order >= 1 else None,
            empty.copy() if max_order >= 1 else None,
        )
    u_knots = np.asarray(patch.u_knots, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    weights = np.asarray(patch.weights, dtype=np.float64)
    is_rational = bool(np.any(weights != 1.0))
    if meshcore_available():
        from .._meshcore import cad_eval_bspline_batch

        res = cad_eval_bspline_batch(
            2,
            patch.u_degree,
            patch.v_degree,
            u_knots,
            v_knots,
            ctrl,
            uv_arr,
            weights=weights if is_rational else None,
            max_order=max_order,
        )
        return res.positions, res.d1_u, res.d1_v

    pu, pv = patch.u_degree, patch.v_degree
    nu, nv = ctrl.shape[0], ctrl.shape[1]
    u_spans, u_ders = _bspline_basis_derivs_host(u_knots, pu, nu, uv_arr[:, 0], max_order)
    v_spans, v_ders = _bspline_basis_derivs_host(v_knots, pv, nv, uv_arr[:, 1], max_order)
    u_idx = u_spans[:, None] - pu + np.arange(pu + 1, dtype=np.int64)[None, :]
    v_idx = v_spans[:, None] - pv + np.arange(pv + 1, dtype=np.int64)[None, :]
    local_ctrl = ctrl[u_idx[:, :, None], v_idx[:, None, :], :]
    nu0 = u_ders[:, 0, :]
    nv0 = v_ders[:, 0, :]
    if not is_rational:
        temp0 = np.sum(nu0[:, :, None, None] * local_ctrl, axis=1)
        pos = np.sum(nv0[:, :, None] * temp0, axis=1)
        if max_order == 0:
            return pos, None, None
        temp_du = np.sum(u_ders[:, 1, :, None, None] * local_ctrl, axis=1)
        du = np.sum(nv0[:, :, None] * temp_du, axis=1)
        dv = np.sum(v_ders[:, 1, :, None] * temp0, axis=1)
        return pos, du, dv

    local_w = weights[u_idx[:, :, None], v_idx[:, None, :]]
    w_ctrl = local_ctrl * local_w[:, :, :, None]
    tw0 = np.sum(nu0[:, :, None] * local_w, axis=1)
    w0 = np.sum(nv0 * tw0, axis=1, keepdims=True)
    ta0 = np.sum(nu0[:, :, None, None] * w_ctrl, axis=1)
    a0 = np.sum(nv0[:, :, None] * ta0, axis=1)
    pos = a0 / w0
    if max_order == 0:
        return pos, None, None
    tw_du = np.sum(u_ders[:, 1, :, None] * local_w, axis=1)
    w_du = np.sum(nv0 * tw_du, axis=1, keepdims=True)
    ta_du = np.sum(u_ders[:, 1, :, None, None] * w_ctrl, axis=1)
    a_du = np.sum(nv0[:, :, None] * ta_du, axis=1)
    du = (a_du - w_du * pos) / w0
    w_dv = np.sum(v_ders[:, 1, :] * tw0, axis=1, keepdims=True)
    a_dv = np.sum(v_ders[:, 1, :, None] * ta0, axis=1)
    dv = (a_dv - w_dv * pos) / w0
    return pos, du, dv


def _eval_curve_with_tangent_host(
    curve: AbstractCurve, params: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray] | None:
    """Evaluate host curve positions and 1st derivatives for common native carriers."""
    t_arr = np.asarray(params, dtype=np.float64).reshape((-1,))
    if isinstance(curve, LineCurve):
        orig = np.asarray(curve.origin, dtype=np.float64)
        direc = np.asarray(curve.direction, dtype=np.float64)
        pos = orig[None, :] + t_arr[:, None] * direc[None, :]
        d1 = np.broadcast_to(direc[None, :], pos.shape).copy()
        return pos, d1
    if isinstance(curve, ExactLineCurve):
        first = np.asarray(curve.first, dtype=np.float64)
        direc = np.asarray(curve.last, dtype=np.float64) - first
        pos = first[None, :] + t_arr[:, None] * direc[None, :]
        d1 = np.broadcast_to(direc[None, :], pos.shape).copy()
        return pos, d1
    if isinstance(curve, CircleCurve):
        ctr = np.asarray(curve.center, dtype=np.float64)
        e1 = float(curve.radius) * np.asarray(curve.first_axis, dtype=np.float64)
        e2 = float(curve.radius) * np.asarray(curve.second_axis, dtype=np.float64)
        ct = np.cos(t_arr)[:, None]
        st = np.sin(t_arr)[:, None]
        pos = ctr[None, :] + ct * e1[None, :] + st * e2[None, :]
        d1 = -st * e1[None, :] + ct * e2[None, :]
        return pos, d1
    if isinstance(curve, EllipseCurve):
        ctr = np.asarray(curve.center, dtype=np.float64)
        e1 = float(curve.first_radius) * np.asarray(curve.first_axis, dtype=np.float64)
        e2 = float(curve.second_radius) * np.asarray(curve.second_axis, dtype=np.float64)
        ct = np.cos(t_arr)[:, None]
        st = np.sin(t_arr)[:, None]
        pos = ctr[None, :] + ct * e1[None, :] + st * e2[None, :]
        d1 = -st * e1[None, :] + ct * e2[None, :]
        return pos, d1
    if isinstance(curve, ParabolaCurve):
        vtx = np.asarray(curve.vertex, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)
        inv_2f = 1.0 / (2.0 * float(curve.focal_length))
        pos = (
            vtx[None, :]
            + (0.5 * inv_2f * (t_arr * t_arr))[:, None] * e1[None, :]
            + t_arr[:, None] * e2[None, :]
        )
        d1 = (inv_2f * t_arr)[:, None] * e1[None, :] + e2[None, :]
        return pos, d1
    if isinstance(curve, HyperbolaCurve):
        ctr = np.asarray(curve.center, dtype=np.float64)
        e1 = float(curve.first_radius) * np.asarray(curve.first_axis, dtype=np.float64)
        e2 = float(curve.second_radius) * np.asarray(curve.second_axis, dtype=np.float64)
        cht = np.cosh(t_arr)[:, None]
        sht = np.sinh(t_arr)[:, None]
        pos = ctr[None, :] + cht * e1[None, :] + sht * e2[None, :]
        d1 = sht * e1[None, :] + cht * e2[None, :]
        return pos, d1
    if isinstance(curve, BSplineCurve):
        pos, d1, _ = eval_bspline_curve_host(curve, t_arr, max_order=1)
        if d1 is not None:
            return pos, d1
        return None
    if isinstance(curve, PeriodicPCurve):
        inner = _eval_curve_with_tangent_host(curve.source_curve, t_arr)
        if inner is None:
            return None
        off = np.asarray(curve.offset_value, dtype=np.float64)
        return inner[0] + off[None, :], inner[1]
    if isinstance(curve, AffinePCurve):
        inner = _eval_curve_with_tangent_host(curve.curve, t_arr)
        if inner is None:
            return None
        mat = np.asarray(curve.matrix_value, dtype=np.float64)
        off = np.asarray(curve.offset_value, dtype=np.float64)
        return inner[0] @ mat.T + off[None, :], inner[1] @ mat.T
    if isinstance(curve, PlacedCurve):
        inner = _eval_curve_with_tangent_host(curve.definition, t_arr)
        if inner is None:
            return None
        rot = np.asarray(curve.rotation, dtype=np.float64)
        trans = np.asarray(curve.translation, dtype=np.float64)
        return inner[0] @ rot.T + trans[None, :], inner[1] @ rot.T
    return None


def eval_curve_host(curve: AbstractCurve, params: np.ndarray | float, /) -> np.ndarray:
    """Zero-JAX host evaluator for native curves, preserving scalar vs batch rank."""
    arr = np.asarray(params, dtype=np.float64)
    is_scalar = arr.ndim == 0
    flat = arr.reshape((-1,))
    dim = curve.ambient_dimension
    if flat.shape[0] == 0:
        return np.empty((*arr.shape, dim), dtype=np.float64)

    result: np.ndarray | None = None
    if isinstance(curve, LineCurve):
        result = (
            np.asarray(curve.origin, dtype=np.float64)[None, :]
            + flat[:, None] * np.asarray(curve.direction, dtype=np.float64)[None, :]
        )
    elif isinstance(curve, ExactLineCurve):
        first = np.asarray(curve.first, dtype=np.float64)
        direc = np.asarray(curve.last, dtype=np.float64) - first
        result = first[None, :] + flat[:, None] * direc[None, :]
    elif isinstance(curve, CircleCurve):
        ctr = np.asarray(curve.center, dtype=np.float64)
        r = float(curve.radius)
        e1 = r * np.asarray(curve.first_axis, dtype=np.float64)
        e2 = r * np.asarray(curve.second_axis, dtype=np.float64)
        result = (
            ctr[None, :]
            + np.cos(flat)[:, None] * e1[None, :]
            + np.sin(flat)[:, None] * e2[None, :]
        )
    elif isinstance(curve, EllipseCurve):
        ctr = np.asarray(curve.center, dtype=np.float64)
        e1 = float(curve.first_radius) * np.asarray(curve.first_axis, dtype=np.float64)
        e2 = float(curve.second_radius) * np.asarray(curve.second_axis, dtype=np.float64)
        result = (
            ctr[None, :]
            + np.cos(flat)[:, None] * e1[None, :]
            + np.sin(flat)[:, None] * e2[None, :]
        )
    elif isinstance(curve, ParabolaCurve):
        vtx = np.asarray(curve.vertex, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)
        result = (
            vtx[None, :]
            + ((flat * flat) / (4.0 * float(curve.focal_length)))[:, None] * e1[None, :]
            + flat[:, None] * e2[None, :]
        )
    elif isinstance(curve, HyperbolaCurve):
        ctr = np.asarray(curve.center, dtype=np.float64)
        e1 = float(curve.first_radius) * np.asarray(curve.first_axis, dtype=np.float64)
        e2 = float(curve.second_radius) * np.asarray(curve.second_axis, dtype=np.float64)
        result = (
            ctr[None, :]
            + np.cosh(flat)[:, None] * e1[None, :]
            + np.sinh(flat)[:, None] * e2[None, :]
        )
    elif isinstance(curve, BSplineCurve):
        result = eval_bspline_curve_host(curve, flat, max_order=0)[0]
    elif isinstance(curve, PeriodicPCurve):
        result = (
            eval_curve_host(curve.source_curve, flat)
            + np.asarray(curve.offset_value, dtype=np.float64)[None, :]
        )
    elif isinstance(curve, AffinePCurve):
        mat = np.asarray(curve.matrix_value, dtype=np.float64)
        off = np.asarray(curve.offset_value, dtype=np.float64)
        result = eval_curve_host(curve.curve, flat) @ mat.T + off[None, :]
    elif isinstance(curve, PlacedCurve):
        rot = np.asarray(curve.rotation, dtype=np.float64)
        trans = np.asarray(curve.translation, dtype=np.float64)
        result = eval_curve_host(curve.definition, flat) @ rot.T + trans[None, :]
    elif isinstance(curve, SurfaceIsoparametricCurve):
        uv = np.empty((flat.shape[0], 2), dtype=np.float64)
        uv[:, curve.fixed_axis] = float(curve.fixed_value)
        uv[:, 1 - curve.fixed_axis] = flat
        result = eval_surface_host(curve.surface, uv)
    elif isinstance(curve, OffsetCurve) and not isinstance(curve.base, OffsetCurve):
        base_eval = _eval_curve_with_tangent_host(curve.base, flat)
        if base_eval is not None:
            base_pos, base_tan = base_eval
            dist = float(curve.distance)
            if curve.ambient_dimension == 2:
                raw_n = np.stack((base_tan[:, 1], -base_tan[:, 0]), axis=1)
            else:
                if curve.direction is None:
                    raw_n = None
                else:
                    direc = np.asarray(curve.direction, dtype=np.float64)
                    raw_n = np.cross(base_tan, direc[None, :])
            if raw_n is not None:
                norms = np.linalg.norm(raw_n, axis=1, keepdims=True)
                if np.all(norms > 0.0):
                    result = base_pos + dist * (raw_n / norms)

    if result is None:
        result = np.asarray(
            curve.evaluate(jnp.asarray(flat, dtype=jnp.float64)), dtype=np.float64
        ).reshape((flat.shape[0], dim))
    if is_scalar:
        return result[0]
    return result.reshape((*arr.shape, dim))


def eval_surface_host(patch: AbstractSurfacePatch, uv: np.ndarray, /) -> np.ndarray:
    """Zero-JAX host evaluator for native surface patches on ``(..., 2)`` parameters."""
    uv_arr = np.asarray(uv, dtype=np.float64)
    lead = uv_arr.shape[:-1]
    flat = uv_arr.reshape((-1, 2))
    if flat.shape[0] == 0:
        return np.empty((*lead, 3), dtype=np.float64)
    u = flat[:, 0]
    v = flat[:, 1]
    result: np.ndarray | None = None
    if isinstance(patch, PlanePatch):
        orig = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        result = orig[None, :] + u[:, None] * e1[None, :] + v[:, None] * e2[None, :]
    elif isinstance(patch, CylinderPatch):
        orig = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(patch.radius)
        radial = np.cos(u)[:, None] * e1[None, :] + np.sin(u)[:, None] * e2[None, :]
        result = orig[None, :] + r * radial + v[:, None] * ax[None, :]
    elif isinstance(patch, ConePatch):
        orig = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        rad = float(patch.reference_radius) + v * float(np.tan(float(patch.semi_angle)))
        radial = np.cos(u)[:, None] * e1[None, :] + np.sin(u)[:, None] * e2[None, :]
        result = orig[None, :] + v[:, None] * ax[None, :] + rad[:, None] * radial
    elif isinstance(patch, SpherePatch):
        ctr = np.asarray(patch.center, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(patch.radius)
        radial = np.cos(u)[:, None] * e1[None, :] + np.sin(u)[:, None] * e2[None, :]
        result = ctr[None, :] + r * (
            np.cos(v)[:, None] * radial + np.sin(v)[:, None] * ax[None, :]
        )
    elif isinstance(patch, TorusPatch):
        ctr = np.asarray(patch.center, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        major = float(patch.major_radius)
        minor = float(patch.minor_radius)
        ring = major + minor * np.cos(v)
        radial = np.cos(u)[:, None] * e1[None, :] + np.sin(u)[:, None] * e2[None, :]
        result = (
            ctr[None, :]
            + ring[:, None] * radial
            + (minor * np.sin(v))[:, None] * ax[None, :]
        )
    elif isinstance(patch, BSplineSurfacePatch):
        result = eval_bspline_surface_host(patch, flat, max_order=0)[0]
    elif isinstance(patch, ExtrusionSurface):
        direc = np.asarray(patch.direction, dtype=np.float64)
        result = eval_curve_host(patch.curve, u) + v[:, None] * direc[None, :]
    elif isinstance(patch, RevolutionSurface):
        ax_orig = np.asarray(patch.axis_origin, dtype=np.float64)
        ax_dir = np.asarray(patch.axis_direction, dtype=np.float64)
        rel = eval_curve_host(patch.curve, v) - ax_orig[None, :]
        proj = np.sum(rel * ax_dir[None, :], axis=1, keepdims=True)
        axial = proj * ax_dir[None, :]
        radial = rel - axial
        perp = np.cross(ax_dir[None, :], radial)
        result = (
            ax_orig[None, :]
            + axial
            + np.cos(u)[:, None] * radial
            + np.sin(u)[:, None] * perp
        )
    elif isinstance(patch, RuledSurface):
        p1 = eval_curve_host(patch.first, u)
        p2 = eval_curve_host(patch.second, u)
        result = (1.0 - v)[:, None] * p1 + v[:, None] * p2
    elif isinstance(patch, PlacedSurface):
        rot = np.asarray(patch.rotation, dtype=np.float64)
        trans = np.asarray(patch.translation, dtype=np.float64)
        result = eval_surface_host(patch.definition, flat) @ rot.T + trans[None, :]
    elif isinstance(patch, OffsetSurface):
        analytic = patch.analytic_equivalent()
        if analytic is not None:
            result = eval_surface_host(analytic, flat)

    if result is None:
        result = np.asarray(
            patch.evaluate(jnp.asarray(flat, dtype=jnp.float64)), dtype=np.float64
        ).reshape((flat.shape[0], 3))
    return result.reshape((*lead, 3))


def eval_surface_with_tangents_host(
    patch: AbstractSurfacePatch, uv: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate surface positions ``(N, 3)`` and partial derivatives ``(du, dv)`` on host."""
    uv_arr = np.asarray(uv, dtype=np.float64)
    lead = uv_arr.shape[:-1]
    flat = uv_arr.reshape((-1, 2))
    n = flat.shape[0]
    if n == 0:
        empty = np.empty((*lead, 3), dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    u = flat[:, 0]
    v = flat[:, 1]
    out: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if isinstance(patch, PlanePatch):
        orig = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        pos = orig[None, :] + u[:, None] * e1[None, :] + v[:, None] * e2[None, :]
        du = np.broadcast_to(e1[None, :], (n, 3)).copy()
        dv = np.broadcast_to(e2[None, :], (n, 3)).copy()
        out = (pos, du, dv)
    elif isinstance(patch, CylinderPatch):
        orig = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(patch.radius)
        cu, su = np.cos(u)[:, None], np.sin(u)[:, None]
        radial = cu * e1[None, :] + su * e2[None, :]
        pos = orig[None, :] + r * radial + v[:, None] * ax[None, :]
        du = r * (-su * e1[None, :] + cu * e2[None, :])
        dv = np.broadcast_to(ax[None, :], (n, 3)).copy()
        out = (pos, du, dv)
    elif isinstance(patch, ConePatch):
        orig = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        tan_s = float(np.tan(float(patch.semi_angle)))
        rad = (float(patch.reference_radius) + v * tan_s)[:, None]
        cu, su = np.cos(u)[:, None], np.sin(u)[:, None]
        radial = cu * e1[None, :] + su * e2[None, :]
        pos = orig[None, :] + v[:, None] * ax[None, :] + rad * radial
        du = rad * (-su * e1[None, :] + cu * e2[None, :])
        dv = ax[None, :] + tan_s * radial
        out = (pos, du, dv)
    elif isinstance(patch, SpherePatch):
        ctr = np.asarray(patch.center, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(patch.radius)
        cu, su = np.cos(u)[:, None], np.sin(u)[:, None]
        cv, sv = np.cos(v)[:, None], np.sin(v)[:, None]
        radial = cu * e1[None, :] + su * e2[None, :]
        d_radial = -su * e1[None, :] + cu * e2[None, :]
        pos = ctr[None, :] + r * (cv * radial + sv * ax[None, :])
        du = r * cv * d_radial
        dv = r * (-sv * radial + cv * ax[None, :])
        out = (pos, du, dv)
    elif isinstance(patch, TorusPatch):
        ctr = np.asarray(patch.center, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        major = float(patch.major_radius)
        minor = float(patch.minor_radius)
        cu, su = np.cos(u)[:, None], np.sin(u)[:, None]
        cv, sv = np.cos(v)[:, None], np.sin(v)[:, None]
        ring = major + minor * cv
        radial = cu * e1[None, :] + su * e2[None, :]
        d_radial = -su * e1[None, :] + cu * e2[None, :]
        pos = ctr[None, :] + ring * radial + minor * sv * ax[None, :]
        du = ring * d_radial
        dv = -minor * sv * radial + minor * cv * ax[None, :]
        out = (pos, du, dv)
    elif isinstance(patch, BSplineSurfacePatch):
        pos, du, dv = eval_bspline_surface_host(patch, flat, max_order=1)
        if du is not None and dv is not None:
            out = (pos, du, dv)
    elif isinstance(patch, ExtrusionSurface):
        c_eval = _eval_curve_with_tangent_host(patch.curve, u)
        if c_eval is not None:
            direc = np.asarray(patch.direction, dtype=np.float64)
            pos = c_eval[0] + v[:, None] * direc[None, :]
            du = c_eval[1]
            dv = np.broadcast_to(direc[None, :], (n, 3)).copy()
            out = (pos, du, dv)
    elif isinstance(patch, RevolutionSurface):
        c_eval = _eval_curve_with_tangent_host(patch.curve, v)
        if c_eval is not None:
            ax_orig = np.asarray(patch.axis_origin, dtype=np.float64)
            ax_dir = np.asarray(patch.axis_direction, dtype=np.float64)
            rel = c_eval[0] - ax_orig[None, :]
            drel = c_eval[1]
            axial = np.sum(rel * ax_dir[None, :], axis=1, keepdims=True) * ax_dir[None, :]
            radial = rel - axial
            perp = np.cross(ax_dir[None, :], radial)
            d_axial = (
                np.sum(drel * ax_dir[None, :], axis=1, keepdims=True) * ax_dir[None, :]
            )
            d_radial = drel - d_axial
            d_perp = np.cross(ax_dir[None, :], d_radial)
            cu, su = np.cos(u)[:, None], np.sin(u)[:, None]
            pos = ax_orig[None, :] + axial + cu * radial + su * perp
            du = -su * radial + cu * perp
            dv = d_axial + cu * d_radial + su * d_perp
            out = (pos, du, dv)
    elif isinstance(patch, RuledSurface):
        c1 = _eval_curve_with_tangent_host(patch.first, u)
        c2 = _eval_curve_with_tangent_host(patch.second, u)
        if c1 is not None and c2 is not None:
            v_col = v[:, None]
            pos = (1.0 - v_col) * c1[0] + v_col * c2[0]
            du = (1.0 - v_col) * c1[1] + v_col * c2[1]
            dv = c2[0] - c1[0]
            out = (pos, du, dv)
    elif isinstance(patch, PlacedSurface):
        p0, du0, dv0 = eval_surface_with_tangents_host(patch.definition, flat)
        rot = np.asarray(patch.rotation, dtype=np.float64)
        trans = np.asarray(patch.translation, dtype=np.float64)
        out = (p0 @ rot.T + trans[None, :], du0 @ rot.T, dv0 @ rot.T)
    elif isinstance(patch, OffsetSurface):
        analytic = patch.analytic_equivalent()
        if analytic is not None:
            out = eval_surface_with_tangents_host(analytic, flat)

    if out is None:
        uv_j = jnp.asarray(flat, dtype=jnp.float64)
        pos = np.asarray(patch.evaluate(uv_j), dtype=np.float64).reshape((n, 3))
        jac = np.asarray(
            jax.vmap(lambda q: surface_differential(patch, q))(uv_j), dtype=np.float64
        ).reshape((n, 3, 2))
        out = (pos, jac[:, :, 0], jac[:, :, 1])
    return (
        out[0].reshape((*lead, 3)),
        out[1].reshape((*lead, 3)),
        out[2].reshape((*lead, 3)),
    )


# -------------------------------------------------------------- 2D carriers


@checked
def transform_pcurve(
    curve: AbstractCurve,
    axis_factors: tuple[float, float],
    parameter_factor: float,
    offset: tuple[float, float] = (0.0, 0.0),
    /,
) -> AbstractCurve:
    """Map a p-curve by ``uv -> axis_factors * uv + offset`` with ``t -> t * parameter_factor``."""
    factors = np.asarray(axis_factors, dtype=np.float64)
    shift = np.asarray(offset, dtype=np.float64)
    identity = bool(np.all(factors == 1.0) and np.all(shift == 0.0))
    if identity and parameter_factor == 1.0:
        return curve
    match curve:
        case LineCurve():
            return LineCurve(
                np.asarray(curve.origin) * factors + shift,
                np.asarray(curve.direction) * factors / parameter_factor,
            )
        case BSplineCurve():
            return BSplineCurve(
                np.asarray(curve.control_points) * factors + shift,
                curve.weights,
                np.asarray(curve.knots) * parameter_factor,
                curve.degree,
            )
        case CircleCurve() if factors[0] == factors[1] and parameter_factor == 1.0:
            return CircleCurve(
                np.asarray(curve.center) * factors + shift,
                curve.first_axis,
                curve.second_axis,
                float(curve.radius) * float(factors[0]),
            )
        case EllipseCurve() if factors[0] == factors[1] and parameter_factor == 1.0:
            return EllipseCurve(
                np.asarray(curve.center) * factors + shift,
                curve.first_axis,
                curve.second_axis,
                float(curve.first_radius) * float(factors[0]),
                float(curve.second_radius) * float(factors[0]),
            )
        case ParabolaCurve() if (
            factors[0] == factors[1] == parameter_factor and parameter_factor > 0.0
        ):
            return ParabolaCurve(
                np.asarray(curve.vertex) * factors + shift,
                curve.first_axis,
                curve.second_axis,
                float(curve.focal_length) * parameter_factor,
            )
        case HyperbolaCurve() if (
            factors[0] == factors[1] and factors[0] > 0.0 and parameter_factor == 1.0
        ):
            return HyperbolaCurve(
                np.asarray(curve.center) * factors + shift,
                curve.first_axis,
                curve.second_axis,
                float(curve.first_radius) * factors[0],
                float(curve.second_radius) * factors[0],
            )
        case OffsetCurve() if factors[0] == factors[1] and factors[0] > 0.0:
            return OffsetCurve(
                transform_pcurve(curve.base, axis_factors, parameter_factor, offset),
                curve.distance_exact * Fraction.from_float(float(factors[0])),
                curve.direction,
            )
        case CircleCurve() | EllipseCurve() if parameter_factor == 1.0:
            first_radius = float(
                curve.radius if isinstance(curve, CircleCurve) else curve.first_radius
            )
            second_radius = float(
                curve.radius if isinstance(curve, CircleCurve) else curve.second_radius
            )
            first = factors * np.asarray(curve.first_axis) * first_radius
            second = factors * np.asarray(curve.second_axis) * second_radius
            radii = (float(np.linalg.norm(first)), float(np.linalg.norm(second)))
            if min(radii) > 0.0 and abs(first @ second) <= 1.0e-12 * radii[0] * radii[1]:
                return EllipseCurve(
                    np.asarray(curve.center) * factors + shift,
                    first / radii[0],
                    second / radii[1],
                    radii[0],
                    radii[1],
                )
            raise ValueError(
                f"transform_pcurve.axis_factors must preserve orthogonal conic Fourier axes; got factors={axis_factors!r}, parameter_factor={parameter_factor!r}"
            )
        case _:
            raise ValueError(
                f"transform_pcurve.parameter_factor must have a parameter-preserving native carrier; got {type(curve).__name__}"
            )


_EXPLICIT_CARRIERS = (
    LineCurve,
    CircleCurve,
    EllipseCurve,
    ParabolaCurve,
    HyperbolaCurve,
    OffsetCurve,
    BSplineCurve,
)


@checked
def explicit_carrier(curve: AbstractCurve, /) -> AbstractCurve:
    """Line, conic or B-spline carrier with the same parameterization as ``curve``."""
    match curve:
        case ExactLineCurve() as line:
            direction_exact = tuple(
                last - first
                for first, last in zip(line.first_exact, line.last_exact, strict=True)
            )
            try:
                return LineCurve(
                    np.asarray(line.first_exact, dtype=np.float64),
                    np.asarray(direction_exact, dtype=np.float64),
                    origin_exact=line.first_exact,
                    direction_exact=direction_exact,
                )
            except (OverflowError, ValueError):
                return curve
        case PeriodicPCurve() | AffinePCurve():
            inner = (
                curve.source_curve if isinstance(curve, PeriodicPCurve) else curve.curve
            )
            source = (
                explicit_carrier(inner) if isinstance(inner, AbstractCurve) else inner
            )
            if not isinstance(source, _EXPLICIT_CARRIERS):
                return curve
            if isinstance(curve, PeriodicPCurve):
                factors = (1.0, 1.0)
            else:
                (a, b), (c, d) = curve.matrix
                if b or c:
                    return curve
                factors = (float(a), float(d))
            offset = np.asarray(curve.offset_value)
            try:
                return transform_pcurve(
                    source, factors, 1.0, (float(offset[0]), float(offset[1]))
                )
            except ValueError:
                return curve
        case SurfaceIsoparametricCurve(surface=CylinderPatch() as cylinder):
            first = np.asarray(cylinder.first_axis)
            second = np.asarray(cylinder.second_axis)
            axis = np.asarray(cylinder.axis)
            origin = np.asarray(cylinder.origin)
            if curve.fixed_axis == 0:
                radial = (
                    np.cos(curve.fixed_value) * first + np.sin(curve.fixed_value) * second
                )
                return LineCurve(origin + float(cylinder.radius) * radial, axis)
            return CircleCurve(
                origin + curve.fixed_value * axis,
                first,
                second,
                cylinder.radius,
            )
        case SurfaceIsoparametricCurve(surface=SpherePatch() as sphere) if (
            curve.fixed_axis == 0
        ):
            first, second = np.asarray(sphere.first_axis), np.asarray(sphere.second_axis)
            meridian = (
                np.cos(curve.fixed_value) * first + np.sin(curve.fixed_value) * second
            )
            return CircleCurve(
                np.asarray(sphere.center),
                meridian,
                np.asarray(sphere.axis),
                sphere.radius,
            )
        case SurfaceIsoparametricCurve(surface=TorusPatch() as torus):
            first, second = np.asarray(torus.first_axis), np.asarray(torus.second_axis)
            axis, center = np.asarray(torus.axis), np.asarray(torus.center)
            major, minor = float(torus.major_radius), float(torus.minor_radius)
            angle = curve.fixed_value
            if curve.fixed_axis == 0:
                radial = np.cos(angle) * first + np.sin(angle) * second
                return CircleCurve(center + major * radial, radial, axis, minor)
            return CircleCurve(
                center + minor * np.sin(angle) * axis,
                first,
                second,
                major + minor * np.cos(angle),
            )
        case _:
            return curve


# ------------------------------------------------------------ curve inversion


def _invert_bspline_curve_host(
    curve: BSplineCurve,
    target: np.ndarray,
    domain: tuple[float, float],
    /,
) -> float:
    """Zero-JAX closest-point inversion for a B-spline/NURBS curve."""
    knots = np.asarray(curve.knots, dtype=np.float64)
    ctrl = np.asarray(curve.control_points, dtype=np.float64)
    weights = np.asarray(curve.weights, dtype=np.float64)
    is_rational = bool(np.any(weights != 1.0))
    sample_count = 8 * ctrl.shape[0] + 1

    if meshcore_available():
        from .._meshcore import cad_invert_bspline_curve_batch

        inv = cad_invert_bspline_curve_batch(
            curve.degree,
            knots,
            ctrl,
            domain[0],
            domain[1],
            target.reshape((1, -1)),
            weights=weights if is_rational else None,
            sample_count=sample_count,
            max_newton_iters=24,
        )
        param = float(inv.params[0])
        if isfinite(param):
            return min(max(param, domain[0]), domain[1])

    samples = np.linspace(domain[0], domain[1], sample_count, dtype=np.float64)
    values = eval_bspline_curve_host(curve, samples, max_order=0)[0]
    if values.shape != (sample_count, curve.ambient_dimension) or not np.all(
        np.isfinite(values)
    ):
        raise ValueError(
            "BSplineCurve.evaluate must return finite source points during inversion."
        )
    parameter = float(samples[int(np.argmin(np.linalg.norm(values - target, axis=1)))])
    for _ in range(32):
        pos, d1, d2 = eval_bspline_curve_host(
            curve, np.asarray([parameter], dtype=np.float64), max_order=2
        )
        if d1 is None or d2 is None:
            return parameter
        residual = pos[0] - target
        distance = float(np.linalg.norm(residual))
        gradient = float(residual @ d1[0])
        curvature = float(d1[0] @ d1[0] + residual @ d2[0])
        if not isfinite(curvature) or curvature <= 0.0:
            return parameter
        step = gradient / curvature
        candidate = min(max(parameter - step, domain[0]), domain[1])
        if not isfinite(candidate) or candidate == parameter:
            return parameter
        cand_pos = eval_bspline_curve_host(
            curve, np.asarray([candidate], dtype=np.float64), max_order=0
        )[0][0]
        candidate_distance = float(np.linalg.norm(cand_pos - target))
        if not isfinite(candidate_distance) or candidate_distance >= distance:
            return parameter
        parameter = candidate
    return parameter


@checked
def curve_parameter(curve: AbstractCurve, point: np.ndarray, /) -> tuple[float, float]:
    """Return a nearest carrier parameter and its physical endpoint distance."""
    target = np.asarray(point, dtype=np.float64)
    match curve:
        case OffsetCurve():
            base = curve.base
            while isinstance(base, OffsetCurve):
                base = base.base
            if isinstance(base, (LineCurve, ExactLineCurve)):
                origin = eval_curve_host(curve, 0.0)
                direction = eval_curve_host(curve, 1.0) - origin
                parameter = float((target - origin) @ direction / (direction @ direction))
                if isinstance(base, ExactLineCurve):
                    parameter = min(max(parameter, 0.0), 1.0)
            else:
                parameter = _sampled_curve_parameter(curve, target)
        case ExactLineCurve():
            origin = np.asarray(curve.first, dtype=np.float64)
            direction = np.asarray(curve.last, dtype=np.float64) - origin
            parameter = float((target - origin) @ direction / (direction @ direction))
            parameter = min(max(parameter, 0.0), 1.0)
        case LineCurve():
            origin = np.asarray(curve.origin, dtype=np.float64)
            direction = np.asarray(curve.direction, dtype=np.float64)
            parameter = float((target - origin) @ direction / (direction @ direction))
        case CircleCurve() | EllipseCurve():
            relative = target - np.asarray(curve.center, dtype=np.float64)
            first = float(relative @ np.asarray(curve.first_axis, dtype=np.float64))
            second = float(relative @ np.asarray(curve.second_axis, dtype=np.float64))
            if isinstance(curve, EllipseCurve):
                first /= float(curve.first_radius)
                second /= float(curve.second_radius)
            parameter = atan2(second, first)
        case BSplineCurve():
            parameter = _sampled_curve_parameter(curve, target)
        case _:
            raise TypeError(
                f"curve_parameter.curve must support parameter inversion; got {type(curve).__name__}"
            )
    distance = float(np.linalg.norm(eval_curve_host(curve, parameter) - target))
    return parameter, distance


def _sampled_curve_parameter(curve: AbstractCurve, target: np.ndarray, /) -> float:
    domain = curve.parameter_domain
    if domain is None:
        period = curve.period
        if period is None or not isfinite(period) or period <= 0.0:
            raise ValueError(
                f"{type(curve).__name__}.parameter_domain must be finite or periodic for sampled inversion."
            )
        domain = (0.0, period)
    if not all(isfinite(value) for value in domain) or not domain[0] < domain[1]:
        raise ValueError(
            f"{type(curve).__name__}.parameter_domain must be finite and increasing."
        )
    if isinstance(curve, BSplineCurve):
        return _invert_bspline_curve_host(curve, target, domain)

    base = curve
    while isinstance(base, OffsetCurve):
        base = base.base
    sample_count = (
        8 * base.control_points.shape[0] + 1 if isinstance(base, BSplineCurve) else 65
    )
    samples = np.linspace(domain[0], domain[1], sample_count, dtype=np.float64)
    values = eval_curve_host(curve, samples)
    if values.shape != (sample_count, curve.ambient_dimension) or not np.all(
        np.isfinite(values)
    ):
        raise ValueError(
            f"{type(curve).__name__}.evaluate must return finite source points during inversion."
        )
    parameter = float(samples[int(np.argmin(np.linalg.norm(values - target, axis=1)))])
    derivative = jax.jacfwd(curve.evaluate)
    second = jax.jacfwd(derivative)

    def value_jets(row: jax.Array) -> jax.Array:
        parameter_ = row[0]
        return jnp.stack(
            (curve.evaluate(parameter_), derivative(parameter_), second(parameter_)),
            axis=-1,
        )

    prepared = prepare_interval_function(value_jets, 1, batch_capacity=1)
    while True:
        jets = prepared.evaluate_host_points(np.asarray([[parameter]], dtype=np.float64))[
            0
        ]
        value, first_, second_ = jets[:, 0], jets[:, 1], jets[:, 2]
        residual = value - target
        distance = float(np.linalg.norm(residual))
        gradient = float(residual @ first_)
        curvature = float(first_ @ first_ + residual @ second_)
        if not np.isfinite(curvature) or curvature <= 0.0:
            return parameter
        step = gradient / curvature
        candidate = min(max(parameter - step, domain[0]), domain[1])
        if not np.isfinite(candidate) or candidate == parameter:
            return parameter
        candidate_value = eval_curve_host(curve, candidate)
        candidate_distance = float(np.linalg.norm(candidate_value - target))
        if not np.isfinite(candidate_distance) or candidate_distance >= distance:
            return parameter
        parameter = candidate


def _authored_turn_end(first: float, last: float, /) -> float:
    """Return the binary64 end of one authored turn written as a rounded decimal."""
    turn = float(first) + _TWO_PI
    last = float(last)
    if last != turn and abs(last - turn) <= _AUTHORED_DECIMAL_RELATIVE * max(
        1.0, abs(turn)
    ):
        return turn
    return last


@checked
def edge_range(
    curve: AbstractCurve,
    start: np.ndarray,
    end: np.ndarray,
    closed: bool,
    tolerance: float,
    /,
) -> tuple[float, float]:
    """Increasing carrier range from ``start`` to ``end`` within physical tolerance."""
    if not isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            f"edge_range.tolerance must be finite and nonnegative; got {tolerance!r}"
        )
    period = curve.period
    if period is not None:
        period = float(period)
        if not isfinite(period) or period <= 0.0:
            raise ValueError(
                f"edge_range.curve.period must be finite and positive; got {period!r}"
            )
    if closed:
        if period is not None:
            first, gap = curve_parameter(curve, start)
            if not isfinite(first) or not isfinite(gap) or gap > tolerance:
                raise ValueError(
                    f"edge_range.start must lie on the periodic carrier within tolerance={tolerance}; got parameter={first!r}, deviation={gap!r}"
                )
            try:
                last = float(Fraction.from_float(first) + Fraction.from_float(period))
            except OverflowError as error:
                raise ValueError(
                    "edge_range.periodic range exceeds finite parameters."
                ) from error
            if not isfinite(last) or not last > first:
                raise ValueError("edge_range.periodic range is not representable.")
            return first, last
        domain = curve.parameter_domain
        if domain is None:
            raise ValueError(
                "edge_range.curve.parameter_domain must be finite for a nonperiodic closed edge; got None"
            )
        ends = eval_curve_host(curve, np.asarray(domain, dtype=np.float64))
        gaps = np.linalg.norm(ends - start, axis=1)
        if not np.all(np.isfinite(gaps)) or np.max(gaps) > tolerance:
            raise ValueError(
                f"edge_range.start must lie on both bounded carrier endpoints within tolerance={tolerance}; got distances={gaps!r}"
            )
        return domain
    first, first_gap = curve_parameter(curve, start)
    last, last_gap = curve_parameter(curve, end)
    if (
        not (isfinite(first) and isfinite(last))
        or not (isfinite(first_gap) and isfinite(last_gap))
        or max(first_gap, last_gap) > tolerance
    ):
        raise ValueError(
            f"edge_range endpoints must lie within carrier tolerance={tolerance}; got parameters=({first!r},{last!r}), deviations=({first_gap!r},{last_gap!r})"
        )
    if period is not None:
        difference = Fraction.from_float(last) - Fraction.from_float(first)
        exact_period = Fraction.from_float(period)
        if difference <= 0:
            _, remainder = divmod(-difference, exact_period)
            width = exact_period - remainder if remainder else exact_period
        elif difference > exact_period:
            _, remainder = divmod(difference, exact_period)
            width = exact_period if remainder == 0 else remainder
        else:
            width = difference
        try:
            last = float(Fraction.from_float(first) + width)
        except OverflowError as error:
            raise ValueError(
                "edge_range.periodic range exceeds finite parameters."
            ) from error
        if (
            not isfinite(last)
            or not last > first
            or Fraction.from_float(last) - Fraction.from_float(first) > exact_period
        ):
            raise ValueError(
                "edge_range.periodic range cannot be represented by finite binary parameters."
            )
    if not last > first:
        raise ValueError(
            f"edge_range.end must increase from start to end; got first={first}, last={last}"
        )
    return first, last


def _window_root_endpoint(
    root: TrimIntersectionRoot, operand: IntersectionSide, window: CurveTrimSegment, /
) -> TrimRootEndpoint:
    """Bind a window-local trim root to its coedge's edge parameter exactly."""
    scale = window.last - window.first
    if window.reversed or Fraction(scale) != Fraction(window.last) - Fraction(
        window.first
    ):
        raise ValueError(
            f"CadStage incidence window must have an exact forward affine chart; got first={window.first!r}, last={window.last!r}, reversed={window.reversed!r}"
        )
    return TrimRootEndpoint(
        root,
        operand,
        affine_parameter_offset=window.first,
        affine_parameter_scale=scale,
    )


# -------------------------------------------------------- surface inversion


def _angle(value: np.ndarray, /) -> np.ndarray:
    return np.arctan2(value[..., 1], value[..., 0])


@checked
def natural_box(patch: AbstractSurfacePatch, /) -> np.ndarray:
    """Finite parameter domain limits of a carrier (infinite where unbounded)."""
    match patch:
        case OffsetSurface():
            return natural_box(patch.base)
        case PlacedSurface():
            return natural_box(patch.definition)
        case _:
            pass
    box = np.asarray(((-np.inf, -np.inf), (np.inf, np.inf)), dtype=np.float64)
    match patch:
        case SpherePatch():
            box[:, 1] = (-0.5 * pi, 0.5 * pi)
        case BSplineSurfacePatch():
            for axis, (knots, degree) in enumerate(
                ((patch.u_knots, patch.u_degree), (patch.v_knots, patch.v_degree))
            ):
                host = np.asarray(knots)
                box[:, axis] = (host[degree], host[-degree - 1])
        case RuledSurface():
            box[:, 1] = (0.0, 1.0)
        case _:
            pass
    for axis in (0, 1):
        domain = _sweep_domain(patch, axis)
        if domain is not None:
            box[:, axis] = domain
    return box


def _aligned_period_axis(
    patch: AbstractSurfacePatch, pcurve: AbstractCurve, /
) -> Literal[0, 1] | None:
    """Declared 2pi axis of ``patch`` along which an affine p-curve source moves."""
    source = pcurve.source_curve if isinstance(pcurve, PeriodicPCurve) else pcurve
    if not isinstance(source, AbstractCurve):
        return None
    affine = _affine_curve_coefficients(explicit_carrier(source), _ZERO_UV)
    if affine is None:
        return None
    direction = affine[1]
    for axis, period in enumerate(patch.native_period_symbols()):
        unit = tuple(Fraction(int(component == axis)) for component in range(2))
        if period == "two_pi" and (
            direction == unit or direction == tuple(-value for value in unit)
        ):
            return 0 if axis == 0 else 1
    return None


def _coedge_period_binding(
    face_patch: AbstractSurfacePatch,
    patch: AbstractSurfacePatch | None,
    axis: int | None,
    pcurve: AbstractCurve,
    /,
) -> tuple[AbstractSurfacePatch | None, int | None] | None:
    """Bind a native-turn coedge endpoint to the period of its own face."""
    if patch is not None and carrier_payload(face_patch) == carrier_payload(patch):
        return patch, axis
    aligned = _aligned_period_axis(face_patch, pcurve)
    if aligned is not None:
        return face_patch, aligned
    if pcurve.native_period_symbol() == "two_pi":
        return None, None
    return None


def _sweep_domain(
    patch: AbstractSurfacePatch, axis: int, /
) -> tuple[float, float] | None:
    match patch:
        case OffsetSurface():
            return _sweep_domain(patch.base, axis)
        case PlacedSurface():
            return _sweep_domain(patch.definition, axis)
        case ExtrusionSurface() if axis == 0:
            return patch.curve.parameter_domain
        case RevolutionSurface() if axis == 1:
            return patch.curve.parameter_domain
        case RuledSurface() if axis == 0:
            first, second = patch.first.parameter_domain, patch.second.parameter_domain
            if first is None or second is None:
                return first or second
            return max(first[0], second[0]), min(first[1], second[1])
        case _:
            return None


def _representative_pcurve_box(
    patch: AbstractSurfacePatch, pcurve: AbstractCurve, first: float, last: float, /
) -> np.ndarray:
    """UV box of a p-curve in the native representative chart."""
    if isinstance(pcurve, PeriodicPCurve) and pcurve.patch is patch:
        symbols = patch.native_period_symbols()
        periods = patch.periods
        offset = np.zeros(2, dtype=np.float64)
        for axis, shift in enumerate(pcurve.period_shifts):
            period = periods[axis]
            if not shift:
                continue
            if symbols[axis] != "two_pi" or period is None:
                return np.asarray(pcurve.bounding_box(first, last), dtype=np.float64)
            offset[axis] = shift * float(period)
        source = np.asarray(
            pcurve.source_curve.bounding_box(first, last), dtype=np.float64
        )
        return source + offset
    return np.asarray(pcurve.bounding_box(first, last), dtype=np.float64)


# ------------------------------------------------------------ p-curve recovery


def _fit_basis(knots: np.ndarray, count: int, parameters: np.ndarray, /) -> np.ndarray:
    basis = BSplineCurve(
        np.eye(count, dtype=np.float64),
        np.ones(count, dtype=np.float64),
        knots,
        3,
    )
    return eval_bspline_curve_host(
        basis, np.asarray(parameters, dtype=np.float64), max_order=0
    )[0]


def _segment_knots(breakpoints: np.ndarray, spans: int, /) -> np.ndarray:
    """Cubic knots: ``spans`` uniform spans per segment, C0 at interior breakpoints."""
    knots = [np.full(4, breakpoints[0], dtype=np.float64)]
    for index, (lower, upper) in enumerate(
        zip(breakpoints[:-1], breakpoints[1:], strict=True)
    ):
        knots.append(np.linspace(lower, upper, spans + 1, dtype=np.float64)[1:-1])
        last = index == breakpoints.shape[0] - 2
        knots.append(np.full(4 if last else 3, upper, dtype=np.float64))
    return np.concatenate(knots)


@checked
def recover_pcurve(
    patch: AbstractSurfacePatch,
    curve: AbstractCurve,
    policy: CadCurveFitPolicy | None,
    /,
) -> AbstractCurve:
    """Recover only a p-curve whose complete source map is algebraically known."""
    candidate = native_edge_pcurve(curve, patch)
    if candidate is None and isinstance(curve, CircleCurve):
        candidate = _parallel_plane_circle_pcurve(patch, curve)
    if (
        candidate is None
        and isinstance(curve, CircleCurve)
        and isinstance(patch, TorusPatch)
    ):
        candidate = torus_circle_pcurve(curve, patch)
    if candidate is not None:
        return candidate
    if policy is not None:
        raise ValueError(
            f"CadCurveFitPolicy.tolerance={policy.tolerance!r} requests bounded p-curve fitting, but no continuous source/topology certificate exists for surface={type(patch).__name__}, curve={type(curve).__name__}."
        )
    raise ValueError(
        f"No exact p-curve source map exists for surface={type(patch).__name__}, curve={type(curve).__name__}."
    )


def _parallel_plane_circle_pcurve(
    patch: AbstractSurfacePatch, curve: CircleCurve, /
) -> CircleCurve | None:
    """Chart circle of a 3D circle whose radial harmonics lie exactly in a plane chart."""
    frame = _affine_surface_frame(patch)
    if frame is None or curve.ambient_dimension != 3:
        return None
    origin, first, second = frame
    center, cosine, sine = _harmonic_coefficients(curve)
    chart = (
        _plane_parameter_vector(
            frame, tuple(value - base for value, base in zip(center, origin, strict=True))
        ),
        _plane_parameter_vector(frame, cosine),
        _plane_parameter_vector(frame, sine),
    )
    chart_center, chart_cosine, chart_sine = chart
    if chart_center is None or chart_cosine is None or chart_sine is None:
        return None
    for vector, target in ((chart_cosine, cosine), (chart_sine, sine)):
        image = tuple(first[i] * vector[0] + second[i] * vector[1] for i in range(3))
        if image != target:
            return None
    radius = curve.radius_exact

    def dot(
        left: tuple[ExactScalar, ...], right: tuple[ExactScalar, ...], /
    ) -> ExactScalar:
        return sum((a * b for a, b in zip(left, right, strict=True)), Fraction(0))

    squared = radius * radius
    if (
        dot(chart_cosine, chart_cosine) != squared
        or dot(chart_sine, chart_sine) != squared
        or dot(chart_cosine, chart_sine) != 0
    ):
        return None
    inverse = radius.reciprocal() if isinstance(radius, RadicalElement) else 1 / radius
    first_axis = tuple(value * inverse for value in chart_cosine)
    second_axis = tuple(value * inverse for value in chart_sine)
    return CircleCurve(
        tuple(float(value) for value in chart_center),
        tuple(float(value) for value in first_axis),
        tuple(float(value) for value in second_axis),
        float(radius),
        center_exact=chart_center,
        first_axis_exact=first_axis,
        second_axis_exact=second_axis,
        radius_exact=radius,
    )


def _validate_curve_parameter_range(
    curve: AbstractCurve,
    first: float,
    last: float,
    label: str,
    /,
) -> None:
    """Validate an authored interval against the carrier's source domain."""
    if not np.isfinite(first) or not np.isfinite(last) or not first < last:
        raise ValueError(
            f"{label}.parameter_range must be finite and increasing; got {(first, last)!r}."
        )
    domain = curve.parameter_domain
    if domain is not None and (first < domain[0] or last > domain[1]):
        raise ValueError(
            f"{label}.parameter_range must lie in the source parameter_domain; "
            f"got range={(first, last)!r}, domain={domain!r}."
        )
