#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Shared host and JAX B-spline basis, evaluation, knot, and Bézier utilities.

Consolidates Cox-de Boor basis/derivative evaluation, analytic host surface
evaluation and Jacobians (avoiding eager per-call JAX AD and ``opt_einsum``
overhead), Greville abscissae, knot insertion/refinement, Bézier span
extraction, degree elevation, and piecewise-linear lookup across ``brep``.
"""

from __future__ import annotations

from bisect import bisect_right
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..._meshcore import (
    cad_eval_bspline_batch,
    cad_invert_bspline_curve_batch,
    meshcore_available,
)


if TYPE_CHECKING:
    from ._patches import (
        AbstractCurve,
        AbstractSurfacePatch,
        BSplineSurfacePatch,
    )


# ---------------------------------------------------------------------------
# Knot vectors, span search, and Cox-de Boor basis evaluation


def clamped_uniform_knots(
    n_ctrl: int, degree: int, u0: float = 0.0, u1: float = 1.0, /
) -> np.ndarray:
    """Return a clamped uniform knot vector over ``[u0, u1]``."""
    n_interior = n_ctrl - degree - 1
    if n_interior <= 0:
        interior = np.empty((0,), dtype=np.float64)
    else:
        interior = np.linspace(u0, u1, n_interior + 2, dtype=np.float64)[1:-1]
    return np.concatenate(
        (
            np.full((degree + 1,), float(u0), dtype=np.float64),
            interior,
            np.full((degree + 1,), float(u1), dtype=np.float64),
        )
    )


def greville_abscissae(knots: np.ndarray, degree: int, /) -> np.ndarray:
    """Return clamped Greville abscissae for a knot vector and degree."""
    n_ctrl = knots.shape[0] - degree - 1
    grev = np.asarray(
        [float(np.mean(knots[i + 1 : i + degree + 1])) for i in range(n_ctrl)],
        dtype=np.float64,
    )
    grev[0] = float(knots[degree])
    grev[-1] = float(knots[n_ctrl])
    return grev


def find_knot_span(knots: np.ndarray, degree: int, n_ctrl: int, u: float, /) -> int:
    """Find knot span index ``i`` with ``knots[i] <= u < knots[i+1]`` in O(log n)."""
    if u >= float(knots[n_ctrl]):
        return n_ctrl - 1
    if u <= float(knots[degree]):
        return degree
    span = int(np.searchsorted(knots, u, side="right")) - 1
    return max(degree, min(span, n_ctrl - 1))


def bspline_basis_row(
    knots: np.ndarray, degree: int, n_ctrl: int, u: float, /
) -> np.ndarray:
    """Evaluate all ``n_ctrl`` B-spline basis functions at scalar parameter ``u``."""
    row = np.zeros((n_ctrl,), dtype=np.float64)
    if u >= float(knots[n_ctrl]):
        row[n_ctrl - 1] = 1.0
        return row
    if u <= float(knots[degree]):
        row[0] = 1.0
        return row
    span = find_knot_span(knots, degree, n_ctrl, u)
    basis = np.zeros((degree + 1,), dtype=np.float64)
    left = np.zeros((degree + 1,), dtype=np.float64)
    right = np.zeros((degree + 1,), dtype=np.float64)
    basis[0] = 1.0
    for j in range(1, degree + 1):
        left[j] = u - float(knots[span + 1 - j])
        right[j] = float(knots[span + j]) - u
        saved = 0.0
        for r in range(j):
            denom = right[r + 1] + left[j - r]
            temp = 0.0 if denom == 0.0 else basis[r] / denom
            basis[r] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        basis[j] = saved
    row[span - degree : span + 1] = basis
    return row


def bspline_basis_derivs(
    knots: np.ndarray,
    degree: int,
    n_ctrl: int,
    u: float,
    max_order: int = 1,
    /,
) -> np.ndarray:
    """Piegl & Tiller A2.3: return basis and derivatives of shape ``(max_order+1, n_ctrl)``."""
    order = min(max_order, degree)
    out = np.zeros((max_order + 1, n_ctrl), dtype=np.float64)
    u_clamped = float(np.clip(u, float(knots[degree]), float(knots[n_ctrl])))
    span = find_knot_span(knots, degree, n_ctrl, u_clamped)

    ndu = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    left = np.zeros((degree + 1,), dtype=np.float64)
    right = np.zeros((degree + 1,), dtype=np.float64)
    ndu[0, 0] = 1.0
    for j in range(1, degree + 1):
        left[j] = u_clamped - float(knots[span + 1 - j])
        right[j] = float(knots[span + j]) - u_clamped
        saved = 0.0
        for r in range(j):
            ndu[j, r] = right[r + 1] + left[j - r]
            temp = 0.0 if ndu[j, r] == 0.0 else ndu[r, j - 1] / ndu[j, r]
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved

    ders = np.zeros((order + 1, degree + 1), dtype=np.float64)
    ders[0, :] = ndu[:, degree]
    a_buf = np.zeros((2, degree + 1), dtype=np.float64)
    for r in range(degree + 1):
        s1, s2 = 0, 1
        a_buf[0, 0] = 1.0
        for k in range(1, order + 1):
            d_val = 0.0
            rk = r - k
            pk = degree - k
            if r >= k:
                denom = ndu[pk + 1, rk]
                a_buf[s2, 0] = 0.0 if denom == 0.0 else a_buf[s1, 0] / denom
                d_val = a_buf[s2, 0] * ndu[rk, pk]
            j1 = 1 if rk >= -1 else -rk
            j2 = k - 1 if (r - 1) <= pk else degree - r
            for j in range(j1, j2 + 1):
                denom = ndu[pk + 1, rk + j]
                a_buf[s2, j] = (
                    0.0 if denom == 0.0 else (a_buf[s1, j] - a_buf[s1, j - 1]) / denom
                )
                d_val += a_buf[s2, j] * ndu[rk + j, pk]
            if r <= pk:
                denom = ndu[pk + 1, r]
                a_buf[s2, k] = 0.0 if denom == 0.0 else -a_buf[s1, k - 1] / denom
                d_val += a_buf[s2, k] * ndu[r, pk]
            ders[k, r] = d_val
            s1, s2 = s2, s1

    factor = float(degree)
    for k in range(1, order + 1):
        ders[k, :] *= factor
        factor *= float(degree - k)

    out[: order + 1, span - degree : span + 1] = ders
    return out


def bspline_basis_deriv1_row(
    knots: np.ndarray, degree: int, n_ctrl: int, u: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate B-spline basis values and first derivatives at scalar ``u``."""
    ders = bspline_basis_derivs(knots, degree, n_ctrl, u, 1)
    return ders[0], ders[1]


def bspline_basis_matrix(
    knots: np.ndarray, degree: int, n_ctrl: int, params: np.ndarray, /
) -> np.ndarray:
    """Evaluate the ``(M, n_ctrl)`` B-spline basis collocation matrix for ``params``."""
    pts = np.asarray(params, dtype=np.float64).reshape((-1,))
    if pts.shape[0] == 0:
        return np.empty((0, n_ctrl), dtype=np.float64)
    return np.stack(
        [bspline_basis_row(knots, degree, n_ctrl, float(u)) for u in pts.tolist()],
        axis=0,
    )


def bspline_basis_deriv1_matrices(
    knots: np.ndarray, degree: int, n_ctrl: int, params: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(B0, B1)`` collocation and 1st-derivative matrices of shape ``(M, n_ctrl)``."""
    pts = np.asarray(params, dtype=np.float64).reshape((-1,))
    m = pts.shape[0]
    b0 = np.empty((m, n_ctrl), dtype=np.float64)
    b1 = np.empty((m, n_ctrl), dtype=np.float64)
    for idx, u in enumerate(pts.tolist()):
        d0, d1 = bspline_basis_deriv1_row(knots, degree, n_ctrl, float(u))
        b0[idx] = d0
        b1[idx] = d1
    return b0, b1


# ---------------------------------------------------------------------------
# Fast host B-spline & analytic surface evaluation with exact derivatives


def eval_bspline_curve_host(
    knots: np.ndarray,
    ctrl: np.ndarray,
    weights: np.ndarray,
    degree: int,
    params: np.ndarray,
    /,
    *,
    max_order: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate a rational B-spline curve and optional 1st derivative on host."""
    pts = np.asarray(params, dtype=np.float64).reshape((-1,))
    n_ctrl, amb = ctrl.shape
    m = pts.shape[0]
    if m == 0:
        empty = np.empty((0, amb), dtype=np.float64)
        return empty, (empty.copy() if max_order >= 1 else None)
    if meshcore_available() and m >= 4 and degree <= 31:
        is_poly = bool(np.all(weights == 1.0))
        res = cad_eval_bspline_batch(
            1,
            degree,
            None,
            knots,
            None,
            ctrl,
            pts,
            weights=None if is_poly else weights,
            max_order=1 if max_order >= 1 else 0,
        )
        return res.positions, res.d1_u
    hw = ctrl * weights[:, None]
    if max_order == 0:
        b0 = bspline_basis_matrix(knots, degree, n_ctrl, pts)
        w_val = b0 @ weights
        pos = (b0 @ hw) / w_val[:, None]
        return pos, None
    b0, b1 = bspline_basis_deriv1_matrices(knots, degree, n_ctrl, pts)
    w_val = b0 @ weights
    dw_val = b1 @ weights
    pos = (b0 @ hw) / w_val[:, None]
    d1 = ((b1 @ hw) - dw_val[:, None] * pos) / w_val[:, None]
    return pos, d1


def eval_bspline_surface_point_and_normal(
    patch: BSplineSurfacePatch, uv: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast scalar host evaluation of ``(point, dS/du, dS/dv, unit_normal)`` via direct ``@``."""
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    w = np.asarray(patch.weights, dtype=np.float64)
    u_kn = np.asarray(patch.u_knots, dtype=np.float64)
    v_kn = np.asarray(patch.v_knots, dtype=np.float64)
    nu, nv = ctrl.shape[0], ctrl.shape[1]
    bu0, bu1 = bspline_basis_deriv1_row(u_kn, patch.u_degree, nu, float(uv[0]))
    bv0, bv1 = bspline_basis_deriv1_row(v_kn, patch.v_degree, nv, float(uv[1]))
    hw_flat = (ctrl * w[:, :, None]).reshape((nu, nv * 3))
    w_bu0 = bu0 @ w
    w_val = float(w_bu0 @ bv0)
    dw_du = float((bu1 @ w) @ bv0)
    dw_dv = float(w_bu0 @ bv1)
    hu0 = (bu0 @ hw_flat).reshape((nv, 3))
    hu1 = (bu1 @ hw_flat).reshape((nv, 3))
    a_val = bv0 @ hu0
    da_du = bv0 @ hu1
    da_dv = bv1 @ hu0
    pt = a_val / w_val
    du = (da_du - dw_du * pt) / w_val
    dv = (da_dv - dw_dv * pt) / w_val
    cross = np.cross(du, dv)
    norm = float(np.linalg.norm(cross))
    unit_n = (
        cross / norm if norm > 1.0e-15 else np.asarray((0.0, 0.0, 0.0), dtype=np.float64)
    )
    return pt, du, dv, unit_n


def eval_bspline_surface_host(
    u_knots: np.ndarray,
    v_knots: np.ndarray,
    ctrl: np.ndarray,
    weights: np.ndarray,
    u_degree: int,
    v_degree: int,
    uv: np.ndarray,
    /,
    *,
    max_order: int = 0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Batch host rational B-spline surface evaluation with optional ``(N, 3, 2)`` Jacobian."""
    params = np.asarray(uv, dtype=np.float64).reshape((-1, 2))
    n_pts = params.shape[0]
    if n_pts == 0:
        empty_p = np.empty((0, 3), dtype=np.float64)
        return empty_p, (
            np.empty((0, 3, 2), dtype=np.float64) if max_order >= 1 else None
        )
    if meshcore_available() and n_pts >= 4 and u_degree <= 31 and v_degree <= 31:
        is_poly = bool(np.all(weights == 1.0))
        res = cad_eval_bspline_batch(
            2,
            u_degree,
            v_degree,
            u_knots,
            v_knots,
            ctrl,
            params,
            weights=None if is_poly else weights,
            max_order=1 if max_order >= 1 else 0,
        )
        if max_order == 0:
            return res.positions, None
        if res.d1_u is None or res.d1_v is None:
            raise RuntimeError(
                "Native B-spline batch evaluation omitted 1st derivatives."
            )
        return res.positions, np.stack((res.d1_u, res.d1_v), axis=-1)
    nu, nv = ctrl.shape[0], ctrl.shape[1]
    hw_flat = (ctrl * weights[:, :, None]).reshape((nu, nv * 3))
    if max_order == 0:
        bu0 = bspline_basis_matrix(u_knots, u_degree, nu, params[:, 0])
        bv0 = bspline_basis_matrix(v_knots, v_degree, nv, params[:, 1])
        w_val = np.sum((bu0 @ weights) * bv0, axis=1)
        hu0 = (bu0 @ hw_flat).reshape((n_pts, nv, 3))
        a_val = np.sum(hu0 * bv0[:, :, None], axis=1)
        return a_val / w_val[:, None], None

    bu0, bu1 = bspline_basis_deriv1_matrices(u_knots, u_degree, nu, params[:, 0])
    bv0, bv1 = bspline_basis_deriv1_matrices(v_knots, v_degree, nv, params[:, 1])
    wb0 = bu0 @ weights
    wb1 = bu1 @ weights
    w_val = np.sum(wb0 * bv0, axis=1)
    dw_du = np.sum(wb1 * bv0, axis=1)
    dw_dv = np.sum(wb0 * bv1, axis=1)
    hu0 = (bu0 @ hw_flat).reshape((n_pts, nv, 3))
    hu1 = (bu1 @ hw_flat).reshape((n_pts, nv, 3))
    a_val = np.sum(hu0 * bv0[:, :, None], axis=1)
    da_du = np.sum(hu1 * bv0[:, :, None], axis=1)
    da_dv = np.sum(hu0 * bv1[:, :, None], axis=1)
    pos = a_val / w_val[:, None]
    du = (da_du - dw_du[:, None] * pos) / w_val[:, None]
    dv = (da_dv - dw_dv[:, None] * pos) / w_val[:, None]
    jac = np.stack((du, dv), axis=-1)
    return pos, jac


def eval_bspline_surface_grid_and_normals(
    patch: BSplineSurfacePatch,
    orient: int,
    u_vals: np.ndarray,
    v_vals: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytic tensor-product grid points and oriented unit normals on host."""
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    weights = np.asarray(patch.weights, dtype=np.float64)
    u_knots = np.asarray(patch.u_knots, dtype=np.float64)
    v_knots = np.asarray(patch.v_knots, dtype=np.float64)
    nu, nv = ctrl.shape[0], ctrl.shape[1]
    bu0, bu1 = bspline_basis_deriv1_matrices(u_knots, patch.u_degree, nu, u_vals)
    bv0, bv1 = bspline_basis_deriv1_matrices(v_knots, patch.v_degree, nv, v_vals)
    mu = bu0.shape[0]
    mv = bv0.shape[0]
    w_val = (bu0 @ weights) @ bv0.T
    dw_du = (bu1 @ weights) @ bv0.T
    dw_dv = (bu0 @ weights) @ bv1.T
    hw_flat = (ctrl * weights[:, :, None]).reshape((nu, nv * 3))
    hu0 = (bu0 @ hw_flat).reshape((mu, nv, 3))
    hu1 = (bu1 @ hw_flat).reshape((mu, nv, 3))
    a_val = np.swapaxes(
        (np.swapaxes(hu0, 1, 2).reshape((mu * 3, nv)) @ bv0.T).reshape((mu, 3, mv)),
        1,
        2,
    )
    da_du = np.swapaxes(
        (np.swapaxes(hu1, 1, 2).reshape((mu * 3, nv)) @ bv0.T).reshape((mu, 3, mv)),
        1,
        2,
    )
    da_dv = np.swapaxes(
        (np.swapaxes(hu0, 1, 2).reshape((mu * 3, nv)) @ bv1.T).reshape((mu, 3, mv)),
        1,
        2,
    )
    pts = a_val / w_val[:, :, None]
    su = (da_du - dw_du[:, :, None] * pts) / w_val[:, :, None]
    sv = (da_dv - dw_dv[:, :, None] * pts) / w_val[:, :, None]
    n_raw = float(orient) * np.cross(su, sv)
    n_norms = np.linalg.norm(n_raw, axis=-1, keepdims=True)
    return pts, n_raw / n_norms


@eqx.filter_jit
def _jit_patch_eval_and_jacobian(
    patch: AbstractSurfacePatch, uv: Array, /
) -> tuple[Array, Array]:
    pts = patch.evaluate(uv)
    jac = jax.vmap(jax.jacfwd(patch.evaluate))(uv)
    return pts, jac


@eqx.filter_jit
def _jit_patch_jacobian(patch: AbstractSurfacePatch, uv: Array, /) -> Array:
    return jax.vmap(jax.jacfwd(patch.evaluate))(uv)


def eval_surface_patch_host(patch: AbstractSurfacePatch, uv: np.ndarray, /) -> np.ndarray:
    """Fast host batch position evaluation for any surface patch."""
    from ._patches import (
        BSplineSurfacePatch,
        ConePatch,
        CylinderPatch,
        PlanePatch,
        SpherePatch,
        TorusPatch,
    )

    params = np.asarray(uv, dtype=np.float64).reshape((-1, 2))
    n = params.shape[0]
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)
    if isinstance(patch, PlanePatch):
        origin = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        return (
            origin[None, :] + params[:, 0:1] * e1[None, :] + params[:, 1:2] * e2[None, :]
        )
    if isinstance(patch, CylinderPatch):
        origin = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(patch.radius)
        c = np.cos(params[:, 0])[:, None]
        s = np.sin(params[:, 0])[:, None]
        return (
            origin[None, :]
            + r * (c * e1[None, :] + s * e2[None, :])
            + params[:, 1:2] * ax[None, :]
        )
    if isinstance(patch, ConePatch):
        origin = np.asarray(patch.origin, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r0 = float(patch.reference_radius)
        tan_a = float(np.tan(float(patch.semi_angle)))
        c = np.cos(params[:, 0])[:, None]
        s = np.sin(params[:, 0])[:, None]
        rad = r0 + params[:, 1:2] * tan_a
        return (
            origin[None, :]
            + params[:, 1:2] * ax[None, :]
            + rad * (c * e1[None, :] + s * e2[None, :])
        )
    if isinstance(patch, SpherePatch):
        center = np.asarray(patch.center, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(patch.radius)
        cu = np.cos(params[:, 0])[:, None]
        su = np.sin(params[:, 0])[:, None]
        cv = np.cos(params[:, 1])[:, None]
        sv = np.sin(params[:, 1])[:, None]
        eq = cu * e1[None, :] + su * e2[None, :]
        return center[None, :] + r * (cv * eq + sv * ax[None, :])
    if isinstance(patch, TorusPatch):
        center = np.asarray(patch.center, dtype=np.float64)
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        rmaj = float(patch.major_radius)
        rmin = float(patch.minor_radius)
        cu = np.cos(params[:, 0])[:, None]
        su = np.sin(params[:, 0])[:, None]
        cv = np.cos(params[:, 1])[:, None]
        sv = np.sin(params[:, 1])[:, None]
        radial = cu * e1[None, :] + su * e2[None, :]
        return center[None, :] + (rmaj + rmin * cv) * radial + (rmin * sv) * ax[None, :]
    if isinstance(patch, BSplineSurfacePatch):
        pos, _ = eval_bspline_surface_host(
            np.asarray(patch.u_knots, dtype=np.float64),
            np.asarray(patch.v_knots, dtype=np.float64),
            np.asarray(patch.control_points, dtype=np.float64),
            np.asarray(patch.weights, dtype=np.float64),
            patch.u_degree,
            patch.v_degree,
            params,
            max_order=0,
        )
        return pos
    return np.asarray(
        patch.evaluate(jnp.asarray(params, dtype=jnp.float64)), dtype=np.float64
    ).reshape((n, 3))


def eval_surface_patch_jacobian_host(
    patch: AbstractSurfacePatch, uv: np.ndarray, /
) -> np.ndarray:
    """Fast host batch ``(N, 3, 2)`` Jacobian evaluation avoiding eager JAX AD."""
    from ._patches import (
        BSplineSurfacePatch,
        ConePatch,
        CylinderPatch,
        PlanePatch,
        SpherePatch,
        TorusPatch,
    )

    params = np.asarray(uv, dtype=np.float64).reshape((-1, 2))
    n = params.shape[0]
    if n == 0:
        return np.empty((0, 3, 2), dtype=np.float64)
    if isinstance(patch, PlanePatch):
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        base = np.stack((e1, e2), axis=-1)
        return np.broadcast_to(base[None, :, :], (n, 3, 2)).copy()
    if isinstance(patch, CylinderPatch):
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(patch.radius)
        c = np.cos(params[:, 0])[:, None]
        s = np.sin(params[:, 0])[:, None]
        du = r * (-s * e1[None, :] + c * e2[None, :])
        dv = np.broadcast_to(ax[None, :], (n, 3))
        return np.stack((du, dv), axis=-1)
    if isinstance(patch, ConePatch):
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r0 = float(patch.reference_radius)
        tan_a = float(np.tan(float(patch.semi_angle)))
        c = np.cos(params[:, 0])[:, None]
        s = np.sin(params[:, 0])[:, None]
        rad = r0 + params[:, 1:2] * tan_a
        radial = c * e1[None, :] + s * e2[None, :]
        du = rad * (-s * e1[None, :] + c * e2[None, :])
        dv = ax[None, :] + tan_a * radial
        return np.stack((du, dv), axis=-1)
    if isinstance(patch, SpherePatch):
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        r = float(patch.radius)
        cu = np.cos(params[:, 0])[:, None]
        su = np.sin(params[:, 0])[:, None]
        cv = np.cos(params[:, 1])[:, None]
        sv = np.sin(params[:, 1])[:, None]
        eq = cu * e1[None, :] + su * e2[None, :]
        du = (r * cv) * (-su * e1[None, :] + cu * e2[None, :])
        dv = r * (-sv * eq + cv * ax[None, :])
        return np.stack((du, dv), axis=-1)
    if isinstance(patch, TorusPatch):
        e1 = np.asarray(patch.first_axis, dtype=np.float64)
        e2 = np.asarray(patch.second_axis, dtype=np.float64)
        ax = np.asarray(patch.axis, dtype=np.float64)
        rmaj = float(patch.major_radius)
        rmin = float(patch.minor_radius)
        cu = np.cos(params[:, 0])[:, None]
        su = np.sin(params[:, 0])[:, None]
        cv = np.cos(params[:, 1])[:, None]
        sv = np.sin(params[:, 1])[:, None]
        radial = cu * e1[None, :] + su * e2[None, :]
        du = (rmaj + rmin * cv) * (-su * e1[None, :] + cu * e2[None, :])
        dv = rmin * (-sv * radial + cv * ax[None, :])
        return np.stack((du, dv), axis=-1)
    if isinstance(patch, BSplineSurfacePatch):
        _, jac = eval_bspline_surface_host(
            np.asarray(patch.u_knots, dtype=np.float64),
            np.asarray(patch.v_knots, dtype=np.float64),
            np.asarray(patch.control_points, dtype=np.float64),
            np.asarray(patch.weights, dtype=np.float64),
            patch.u_degree,
            patch.v_degree,
            params,
            max_order=1,
        )
        if jac is None:
            raise RuntimeError("B-spline surface Jacobian evaluation returned None.")
        return jac
    return np.asarray(
        _jit_patch_jacobian(patch, jnp.asarray(params, dtype=jnp.float64)),
        dtype=np.float64,
    )


def eval_curve_point_and_tangent_host(
    curve: AbstractCurve, t: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Fast host evaluation of ``(C(t), C'(t))`` for analytic and B-spline curves."""
    from ._patches import (
        BSplineCurve,
        CircleCurve,
        EllipseCurve,
        ExactLineCurve,
        LineCurve,
    )

    if isinstance(curve, LineCurve):
        o = np.asarray(curve.origin, dtype=np.float64)
        d = np.asarray(curve.direction, dtype=np.float64)
        return o + float(t) * d, d.copy()
    if isinstance(curve, ExactLineCurve):
        p0 = np.asarray(curve.first, dtype=np.float64)
        p1 = np.asarray(curve.last, dtype=np.float64)
        d = p1 - p0
        return p0 + float(t) * d, d
    if isinstance(curve, CircleCurve):
        c = np.asarray(curve.center, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)
        r = float(curve.radius)
        ct, st = float(np.cos(t)), float(np.sin(t))
        return c + r * (ct * e1 + st * e2), r * (-st * e1 + ct * e2)
    if isinstance(curve, EllipseCurve):
        c = np.asarray(curve.center, dtype=np.float64)
        e1 = np.asarray(curve.first_axis, dtype=np.float64)
        e2 = np.asarray(curve.second_axis, dtype=np.float64)
        r1 = float(curve.first_radius)
        r2 = float(curve.second_radius)
        ct, st = float(np.cos(t)), float(np.sin(t))
        return c + (r1 * ct) * e1 + (r2 * st) * e2, (-r1 * st) * e1 + (r2 * ct) * e2
    if isinstance(curve, BSplineCurve):
        pos, d1 = eval_bspline_curve_host(
            np.asarray(curve.knots, dtype=np.float64),
            np.asarray(curve.control_points, dtype=np.float64),
            np.asarray(curve.weights, dtype=np.float64),
            curve.degree,
            np.asarray([float(t)], dtype=np.float64),
            max_order=1,
        )
        if d1 is None:
            raise RuntimeError("B-spline curve derivative evaluation returned None.")
        return pos[0], d1[0]
    t_j = jnp.asarray(float(t), dtype=jnp.float64)
    return (
        np.asarray(curve.evaluate(t_j), dtype=np.float64),
        np.asarray(jax.jacfwd(curve.evaluate)(t_j), dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Knot insertion, Bézier extraction, degree elevation, piecewise lookup


def insert_knot_1d(
    homo: np.ndarray, knots: np.ndarray, degree: int, u_new: float, /
) -> tuple[np.ndarray, np.ndarray]:
    """Boehm single knot insertion along axis 0 of homogeneous control array ``homo``."""
    n_ctrl = homo.shape[0]
    span = find_knot_span(knots, degree, n_ctrl, u_new)
    new_knots = np.insert(knots, span + 1, float(u_new))
    new_homo = np.empty((n_ctrl + 1, *homo.shape[1:]), dtype=np.float64)
    new_homo[: span - degree + 1] = homo[: span - degree + 1]
    new_homo[span + 1 :] = homo[span:]
    for i in range(span - degree + 1, span + 1):
        denom = float(knots[i + degree] - knots[i])
        alpha = 0.0 if denom == 0.0 else (u_new - float(knots[i])) / denom
        new_homo[i] = alpha * homo[i] + (1.0 - alpha) * homo[i - 1]
    return new_homo, new_knots


def extract_bezier_spans_1d(
    homo: np.ndarray, knots: np.ndarray, degree: int, /
) -> list[tuple[float, float, np.ndarray]]:
    """Extract exact Bézier segments along axis 0 via Boehm knot insertion."""
    n_ctrl = homo.shape[0]
    t_lo = float(knots[degree])
    t_hi = float(knots[n_ctrl])
    unique_breaks: list[float] = [t_lo]
    for k in knots[degree + 1 : n_ctrl]:
        kf = float(k)
        if kf > unique_breaks[-1] + 1.0e-14 and kf < t_hi - 1.0e-14:
            unique_breaks.append(kf)
    unique_breaks.append(t_hi)
    cur_h = homo.copy()
    cur_k = knots.copy()
    for brk in unique_breaks[1:-1]:
        mult = int(np.sum(np.abs(cur_k - brk) <= 1.0e-14))
        for _ in range(max(0, degree - mult)):
            cur_h, cur_k = insert_knot_1d(cur_h, cur_k, degree, brk)
    spans: list[tuple[float, float, np.ndarray]] = []
    for idx in range(len(unique_breaks) - 1):
        a, b = unique_breaks[idx], unique_breaks[idx + 1]
        start = idx * degree
        spans.append((a, b, cur_h[start : start + degree + 1].copy()))
    return spans


def extract_bezier_spans_2d(
    patch: BSplineSurfacePatch, /
) -> list[tuple[float, float, float, float, np.ndarray, np.ndarray]]:
    """Extract all 2D rational Bézier spans ``(u0, u1, v0, v1, ctrl, weights)``."""
    ctrl = np.asarray(patch.control_points, dtype=np.float64)
    w = np.asarray(patch.weights, dtype=np.float64)
    u_kn = np.asarray(patch.u_knots, dtype=np.float64)
    v_kn = np.asarray(patch.v_knots, dtype=np.float64)
    homo = np.concatenate((ctrl * w[:, :, None], w[:, :, None]), axis=-1)
    u_spans = extract_bezier_spans_1d(homo, u_kn, patch.u_degree)
    out: list[tuple[float, float, float, float, np.ndarray, np.ndarray]] = []
    for u0, u1, uh in u_spans:
        uh_v = np.swapaxes(uh, 0, 1)
        v_spans = extract_bezier_spans_1d(uh_v, v_kn, patch.v_degree)
        for v0, v1, vh in v_spans:
            bh = np.swapaxes(vh, 0, 1)
            bw = bh[:, :, 3]
            if not np.all(bw > 0.0):
                return []
            bc = bh[:, :, :3] / bw[:, :, None]
            out.append((u0, u1, v0, v1, bc, bw))
    return out


def elevate_bezier_1d(ctrl: np.ndarray, to_degree: int, /) -> np.ndarray:
    """Elevate a 1D Bézier control polygon along axis 0 to ``to_degree``."""
    from .._bernstein_interval import bernstein_elevation_matrix

    from_degree = ctrl.shape[0] - 1
    if from_degree == to_degree:
        return ctrl.copy()
    mat = bernstein_elevation_matrix(from_degree, to_degree)
    tail = ctrl.shape[1:]
    return (mat @ ctrl.reshape((from_degree + 1, -1))).reshape((to_degree + 1, *tail))


def piecewise_linear_eval(x: float, xs: np.ndarray, ys: np.ndarray, /) -> float:
    """Clamped piecewise-linear interpolation on strictly increasing ``xs``."""
    n = xs.shape[0]
    if n == 0:
        raise ValueError("piecewise_linear_eval requires at least one knot.")
    if n == 1 or x <= float(xs[0]):
        return float(ys[0])
    if x >= float(xs[-1]):
        return float(ys[-1])
    idx = bisect_right(xs.tolist(), x) - 1
    idx = max(0, min(idx, n - 2))
    x0, x1 = float(xs[idx]), float(xs[idx + 1])
    denom = x1 - x0
    if denom <= 0.0:
        return float(ys[idx])
    alpha = (x - x0) / denom
    return float(ys[idx]) + alpha * (float(ys[idx + 1]) - float(ys[idx]))


def invert_bspline_curve_host(
    knots: np.ndarray,
    ctrl: np.ndarray,
    weights: np.ndarray,
    degree: int,
    t_lo: float,
    t_hi: float,
    targets: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Batch closest-point B-spline curve inversion via native meshcore when available."""
    if not meshcore_available() or degree > 31:
        return None
    is_poly = bool(np.all(weights == 1.0))
    res = cad_invert_bspline_curve_batch(
        degree,
        knots,
        ctrl,
        t_lo,
        t_hi,
        targets,
        weights=None if is_poly else weights,
    )
    return res.params, res.distances, res.gap_upper, res.certified


__all__ = [
    "bspline_basis_deriv1_matrices",
    "bspline_basis_deriv1_row",
    "bspline_basis_derivs",
    "bspline_basis_matrix",
    "bspline_basis_row",
    "clamped_uniform_knots",
    "elevate_bezier_1d",
    "eval_bspline_curve_host",
    "eval_bspline_surface_grid_and_normals",
    "eval_bspline_surface_host",
    "eval_bspline_surface_point_and_normal",
    "eval_curve_point_and_tangent_host",
    "eval_surface_patch_host",
    "eval_surface_patch_jacobian_host",
    "extract_bezier_spans_1d",
    "extract_bezier_spans_2d",
    "find_knot_span",
    "greville_abscissae",
    "insert_knot_1d",
    "invert_bspline_curve_host",
    "piecewise_linear_eval",
]
