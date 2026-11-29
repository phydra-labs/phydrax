#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...ein import contract
from ...linalg import SmallLinearSolvePlan, solve_small_linear
from ...typing import parse
from ._bipartite_neighborhood import BipartiteNeighborhoodState
from ._pairwise import ParticleBox
from ._smoothing import (
    AbstractSPHSmoothingKernel,
    CubicSplineSPHKernel,
    WendlandC2SPHKernel,
)
from ._wall import WallSlipPolicy


BoundaryMapMode: TypeAlias = Literal["tube-map", "volume-map"]


@final
class SDFCurvatureQuery(StrictModule):
    """Differential-geometric query of a signed distance field.

    Sign convention:
    - ``signed_distance > 0`` in the fluid interior;
    - ``signed_distance == 0`` on the solid wall surface;
    - ``signed_distance < 0`` inside the solid wall.

    The unit normal ``normal`` points inward into the fluid domain (aligned with
    ``+grad(phi)``). The shape operator is
    ``S = -(I - n n^T) H(phi) (I - n n^T) / ||grad(phi)||``, giving mean
    curvature ``H = tr(S) / (d - 1)`` (in 2D, ``kappa = tr(S)``) and Gaussian
    curvature ``K = 0.5 * (tr(S)^2 - tr(S^2))`` in 3D (``0`` in 2D).
    """

    signed_distance: Array
    normal: Array
    mean_curvature: Array
    gaussian_curvature: Array
    gradient_norm: Array
    valid: Array

    @classmethod
    def from_arrays(
        cls,
        signed_distance: ArrayLike,
        normal: ArrayLike,
        mean_curvature: ArrayLike,
        gaussian_curvature: ArrayLike | None = None,
        /,
        *,
        gradient_tolerance: float = 1e-10,
    ) -> SDFCurvatureQuery:
        """Build a curvature query from analytical distance, normal, and curvatures."""
        phi = jnp.asarray(signed_distance)
        if not jnp.issubdtype(phi.dtype, jnp.inexact):
            phi = phi.astype(jnp.float64)
        dtype = phi.dtype
        n_raw = jnp.asarray(normal, dtype=dtype)
        if phi.ndim != 1:
            raise ValueError("signed_distance must have shape (particles,).")
        if n_raw.ndim != 2 or n_raw.shape[0] != phi.shape[0]:
            raise ValueError("normal must have shape (particles, dimension).")
        dimension = n_raw.shape[1]
        if dimension not in (2, 3):
            raise ValueError("SDFCurvatureQuery supports 2D and 3D geometries.")
        mean_h = jnp.asarray(mean_curvature, dtype=dtype)
        if mean_h.shape != phi.shape:
            raise ValueError("mean_curvature must match signed_distance shape.")
        if gaussian_curvature is None:
            gauss_k = jnp.zeros_like(phi)
        else:
            gauss_k = jnp.asarray(gaussian_curvature, dtype=dtype)
            if gauss_k.shape != phi.shape:
                raise ValueError("gaussian_curvature must match signed_distance shape.")
        grad_norm_sq = jnp.sum(n_raw * n_raw, axis=-1)
        safe_norm_sq = jnp.where(grad_norm_sq > 0.0, grad_norm_sq, 1.0)
        grad_norm = jnp.where(grad_norm_sq > 0.0, jnp.sqrt(safe_norm_sq), 0.0)
        tol = jnp.asarray(gradient_tolerance, dtype=dtype)
        norm_ok = grad_norm > tol
        unit_n = jnp.where(
            norm_ok[:, None], n_raw / jnp.where(norm_ok, grad_norm, 1.0)[:, None], 0.0
        )
        valid = (
            norm_ok
            & jnp.isfinite(phi)
            & jnp.all(jnp.isfinite(unit_n), axis=-1)
            & jnp.isfinite(mean_h)
            & jnp.isfinite(gauss_k)
        )
        return cls(phi, unit_n, mean_h, gauss_k, grad_norm, valid)


def query_sdf_curvature(
    sdf: Callable[[Array], Array],
    positions: ArrayLike,
    /,
    *,
    gradient_tolerance: float = 1e-10,
) -> SDFCurvatureQuery:
    """Evaluate SDF value, unit inward normal, and curvatures via autodiff.

    Parameters
    ----------
    sdf:
        JAX-differentiable scalar callable ``sdf(x)`` taking a single point
        ``x`` of shape ``(d,)`` with ``d in (2, 3)`` and returning a scalar
        signed distance (``> 0`` fluid interior, ``0`` wall, ``< 0`` solid).
    positions:
        Particle coordinates of shape ``(particles, d)``.
    gradient_tolerance:
        Minimum gradient norm required for a well-defined wall normal.
    """
    if not callable(sdf):
        raise TypeError("sdf must be callable.")
    tol_host = float(gradient_tolerance)
    if not np.isfinite(tol_host) or tol_host <= 0.0:
        raise ValueError("gradient_tolerance must be finite and positive.")
    points = jnp.asarray(positions)
    if not jnp.issubdtype(points.dtype, jnp.inexact):
        points = points.astype(jnp.float64)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("positions must have shape (particles, d) with d in (2, 3).")
    dimension = points.shape[1]
    dtype = points.dtype
    tol = jnp.asarray(tol_host, dtype=dtype)
    eye = jnp.eye(dimension, dtype=dtype)

    def _single(point: Array) -> tuple[Array, Array, Array, Array, Array, Array]:
        phi = jnp.asarray(sdf(point), dtype=dtype).reshape(())
        grad = jnp.asarray(jax.grad(sdf)(point), dtype=dtype)
        hess = jnp.asarray(jax.hessian(sdf)(point), dtype=dtype)
        g_sq = jnp.sum(grad * grad)
        safe_g_sq = jnp.where(g_sq > 0.0, g_sq, 1.0)
        g_norm = jnp.where(g_sq > 0.0, jnp.sqrt(safe_g_sq), 0.0)
        norm_ok = g_norm > tol
        safe_g_norm = jnp.where(norm_ok, g_norm, 1.0)
        unit_n = jnp.where(norm_ok, grad / safe_g_norm, 0.0)
        projector = eye - unit_n[:, None] * unit_n[None, :]
        shape_op = -(projector @ hess @ projector) / safe_g_norm
        shape_op = jnp.where(norm_ok, shape_op, 0.0)
        trace_s = jnp.trace(shape_op)
        if dimension == 2:
            mean_h = trace_s
            gauss_k = jnp.zeros((), dtype=dtype)
        else:
            mean_h = jnp.asarray(0.5, dtype=dtype) * trace_s
            trace_s2 = jnp.sum(shape_op * shape_op)
            gauss_k = jnp.asarray(0.5, dtype=dtype) * (trace_s * trace_s - trace_s2)
        valid = (
            norm_ok
            & jnp.isfinite(phi)
            & jnp.all(jnp.isfinite(unit_n))
            & jnp.isfinite(mean_h)
            & jnp.isfinite(gauss_k)
        )
        return phi, unit_n, mean_h, gauss_k, g_norm, valid

    phi, normal, mean_h, gauss_k, g_norm, valid = jax.vmap(_single)(points)
    return SDFCurvatureQuery(phi, normal, mean_h, gauss_k, g_norm, valid)


def _wendland_c2_3d_slab(abs_q: Array) -> Array:
    """Exact dimensionless 3D slab integral h * S_3(h * |q|) for Wendland C2."""
    dtype = abs_q.dtype
    inside = abs_q < jnp.asarray(2.0, dtype=dtype)
    t = jnp.maximum(
        jnp.asarray(1.0, dtype=dtype) - jnp.asarray(0.5, dtype=dtype) * abs_q, 0.0
    )
    t5 = t**5
    poly = (
        jnp.asarray(10.5, dtype=dtype) * t5
        - jnp.asarray(15.75, dtype=dtype) * t5 * t
        + jnp.asarray(6.0, dtype=dtype) * t5 * t * t
    )
    return jnp.where(inside, poly, 0.0)


def _wendland_c2_3d_flat_halfspace(phi: Array, h: Array) -> Array:
    """Exact analytic flat-wall boundary integral V_b(phi) for 3D Wendland C2."""
    dtype = phi.dtype
    q = jnp.abs(phi) / h
    t = jnp.maximum(
        jnp.asarray(1.0, dtype=dtype) - jnp.asarray(0.5, dtype=dtype) * q, 0.0
    )
    pos_val = (
        jnp.asarray(0.5, dtype=dtype)
        * (t**6)
        * (
            jnp.asarray(7.0, dtype=dtype)
            - jnp.asarray(9.0, dtype=dtype) * t
            + jnp.asarray(3.0, dtype=dtype) * t * t
        )
    )
    pos_val = jnp.where(q < jnp.asarray(2.0, dtype=dtype), pos_val, 0.0)
    return jnp.where(phi >= 0.0, pos_val, jnp.asarray(1.0, dtype=dtype) - pos_val)


def _cubic_spline_3d_slab(abs_q: Array) -> Array:
    """Exact dimensionless 3D slab integral h * S_3(h * |q|) for Cubic Spline."""
    dtype = abs_q.dtype
    y = jnp.maximum(jnp.asarray(2.0, dtype=dtype) - abs_q, 0.0)
    outer = jnp.asarray(0.25, dtype=dtype) * (y**4) - jnp.asarray(0.1, dtype=dtype) * (
        y**5
    )
    q2 = abs_q * abs_q
    q4 = q2 * q2
    inner = (
        jnp.asarray(0.7, dtype=dtype)
        - q2
        + jnp.asarray(0.75, dtype=dtype) * q4
        - jnp.asarray(0.3, dtype=dtype) * q4 * abs_q
    )
    return jnp.where(
        abs_q < jnp.asarray(1.0, dtype=dtype),
        inner,
        jnp.where(abs_q < jnp.asarray(2.0, dtype=dtype), outer, 0.0),
    )


def _cubic_spline_3d_flat_halfspace(phi: Array, h: Array) -> Array:
    """Exact analytic flat-wall boundary integral V_b(phi) for 3D Cubic Spline."""
    dtype = phi.dtype
    q = jnp.abs(phi) / h
    y = jnp.maximum(jnp.asarray(2.0, dtype=dtype) - q, 0.0)
    outer = (y**5) * (jnp.asarray(3.0, dtype=dtype) - y) / jnp.asarray(60.0, dtype=dtype)
    inner = jnp.asarray(0.5, dtype=dtype) - (
        jnp.asarray(0.7, dtype=dtype) * q
        - (q**3) / jnp.asarray(3.0, dtype=dtype)
        + jnp.asarray(0.15, dtype=dtype) * (q**5)
        - jnp.asarray(0.05, dtype=dtype) * (q**6)
    )
    pos_val = jnp.where(
        q < jnp.asarray(1.0, dtype=dtype),
        inner,
        jnp.where(q < jnp.asarray(2.0, dtype=dtype), outer, 0.0),
    )
    return jnp.where(phi >= 0.0, pos_val, jnp.asarray(1.0, dtype=dtype) - pos_val)


def _slab_integral_3d(
    kernel: AbstractSPHSmoothingKernel,
    s_nodes: Array,
    h: Array,
    support_radius: Array,
    gl_nodes: Array,
    gl_weights: Array,
) -> Array:
    """Evaluate 3D radial slab integral S_3(s) = 2*pi * int_{|s|}^R W(u, h) u du."""
    dtype = s_nodes.dtype
    abs_s = jnp.abs(s_nodes)
    if isinstance(kernel, WendlandC2SPHKernel):
        return _wendland_c2_3d_slab(abs_s / h) / h
    if isinstance(kernel, CubicSplineSPHKernel):
        return _cubic_spline_3d_slab(abs_s / h) / h
    u_lo = jnp.minimum(abs_s, support_radius)
    half = jnp.asarray(0.5, dtype=dtype) * (support_radius - u_lo)
    mid = jnp.asarray(0.5, dtype=dtype) * (support_radius + u_lo)
    u = half[..., None] * gl_nodes + mid[..., None]
    w_u = half[..., None] * gl_weights
    vals = kernel.value(u, h) * u
    return jnp.asarray(2.0 * np.pi, dtype=dtype) * jnp.sum(w_u * vals, axis=-1)


def _integrate_subinterval_1d(
    lo: Array,
    hi: Array,
    gl_nodes: Array,
    gl_weights: Array,
    integrand: Callable[[Array], Array],
) -> Array:
    """Integrate ``integrand(s)`` over ``[lo, hi]`` with zero contribution if ``hi <= lo``."""
    dtype = lo.dtype
    active = hi > lo
    width = jnp.where(active, hi - lo, 0.0)
    half = jnp.asarray(0.5, dtype=dtype) * width
    mid = jnp.asarray(0.5, dtype=dtype) * (hi + lo)
    nodes = half[..., None] * gl_nodes + mid[..., None]
    weights = half[..., None] * gl_weights
    return jnp.where(active, jnp.sum(weights * integrand(nodes), axis=-1), 0.0)


def _piecewise_knots(kernel: AbstractSPHSmoothingKernel, h: Array) -> tuple[Array, ...]:
    """Return sorted interior smoothness knots in ``(-R, R)`` for the radial profile."""
    zero = jnp.zeros((), dtype=h.dtype)
    if isinstance(kernel, CubicSplineSPHKernel):
        return (-h, zero, h)
    return (zero,)


def _integrate_segmented_1d(
    lo: Array,
    hi: Array,
    knots: tuple[Array, ...],
    gl_nodes: Array,
    gl_weights: Array,
    integrand: Callable[[Array], Array],
) -> Array:
    """Piecewise Gauss-Legendre integration over ``[lo, hi]`` split at smoothness knots."""
    # Use strict inequalities so boundary derivatives at exact knots route 100% to the active side.
    clamped = tuple(
        jnp.where(knot < hi, jnp.where(knot > lo, knot, lo), hi) for knot in knots
    )
    boundaries = (lo, *clamped, hi)
    total = jnp.zeros_like(lo)
    for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True):
        total = total + _integrate_subinterval_1d(
            start, stop, gl_nodes, gl_weights, integrand
        )
    return total


def _tube_integral_2d_scalar(
    kernel: AbstractSPHSmoothingKernel,
    phi: Array,
    kappa: Array,
    h: Array,
    support_radius: Array,
    gl_nodes: Array,
    gl_weights: Array,
    focal_margin: Array,
) -> Array:
    """Evaluate curvature-corrected 2D tube integral V_b(phi, kappa) for one point."""
    dtype = phi.dtype
    phi_eff = jnp.clip(phi, -support_radius, support_radius)
    lo = -support_radius
    hi = -phi_eff
    knots = _piecewise_knots(kernel, h)
    half_unit = jnp.asarray(0.5, dtype=dtype) * (gl_nodes + jnp.asarray(1.0, dtype=dtype))
    half_w = jnp.asarray(0.5, dtype=dtype) * gl_weights
    is_cubic = isinstance(kernel, CubicSplineSPHKernel)

    def _slab_subinterval(
        s_nodes: Array, tau_lo: Array, tau_hi: Array, jac_safe: Array
    ) -> Array:
        active = tau_hi > tau_lo
        width = jnp.where(active, tau_hi - tau_lo, 0.0)
        tau = tau_lo[:, None] + width[:, None] * half_unit[None, :]
        tau_w = width[:, None] * half_w[None, :]
        r_sq = s_nodes[:, None] * s_nodes[:, None] + tau * tau
        safe_r_sq = jnp.where(r_sq > 0.0, r_sq, 1.0)
        r = jnp.where(r_sq > 0.0, jnp.sqrt(safe_r_sq), 0.0)
        chord_arg = jnp.asarray(1.0, dtype=dtype) - (kappa * kappa * tau * tau) / (
            jnp.asarray(4.0, dtype=dtype) * jac_safe[:, None]
        )
        chord_safe = jnp.maximum(chord_arg, focal_margin)
        val = jnp.asarray(2.0, dtype=dtype) * jnp.sum(
            tau_w * kernel.value(r, h) / jnp.sqrt(chord_safe), axis=-1
        )
        return jnp.where(active, val, 0.0)

    def _integrand(s_nodes: Array) -> Array:
        rad_sq = jnp.maximum(support_radius * support_radius - s_nodes * s_nodes, 0.0)
        safe_rad_sq = jnp.where(rad_sq > 0.0, rad_sq, 1.0)
        half_len = jnp.where(rad_sq > 0.0, jnp.sqrt(safe_rad_sq), 0.0)
        jac_raw = jnp.asarray(1.0, dtype=dtype) - kappa * s_nodes
        jac_safe = jnp.maximum(jac_raw, focal_margin)
        zero_s = jnp.zeros_like(s_nodes)
        if is_cubic:
            knot_sq = jnp.maximum(h * h - s_nodes * s_nodes, 0.0)
            safe_knot_sq = jnp.where(knot_sq > 0.0, knot_sq, 1.0)
            tau_knot = jnp.where(knot_sq > 0.0, jnp.sqrt(safe_knot_sq), 0.0)
            tau_mid = jnp.minimum(tau_knot, half_len)
            slab = _slab_subinterval(
                s_nodes, zero_s, tau_mid, jac_safe
            ) + _slab_subinterval(s_nodes, tau_mid, half_len, jac_safe)
        else:
            slab = _slab_subinterval(s_nodes, zero_s, half_len, jac_safe)
        return jnp.sqrt(jac_safe) * slab

    integral = _integrate_segmented_1d(lo, hi, knots, gl_nodes, gl_weights, _integrand)
    return jnp.where(phi >= support_radius, 0.0, integral)


def _tube_integral_3d_scalar(
    kernel: AbstractSPHSmoothingKernel,
    phi: Array,
    mean_h: Array,
    gauss_k: Array,
    h: Array,
    support_radius: Array,
    gl_nodes: Array,
    gl_weights: Array,
    focal_margin: Array,
) -> Array:
    """Evaluate curvature-corrected 3D tube integral V_b(phi, H, K) for one point."""
    dtype = phi.dtype
    phi_eff = jnp.clip(phi, -support_radius, support_radius)
    lo = -support_radius
    hi = -phi_eff
    knots = _piecewise_knots(kernel, h)

    def _integrand(s_nodes: Array) -> Array:
        slab = _slab_integral_3d(kernel, s_nodes, h, support_radius, gl_nodes, gl_weights)
        jac_raw = (
            jnp.asarray(1.0, dtype=dtype)
            - jnp.asarray(2.0, dtype=dtype) * mean_h * s_nodes
            + gauss_k * s_nodes * s_nodes
        )
        jac_safe = jnp.maximum(jac_raw, focal_margin)
        return jnp.sqrt(jac_safe) * slab

    integral = _integrate_segmented_1d(lo, hi, knots, gl_nodes, gl_weights, _integrand)
    return jnp.where(phi >= support_radius, 0.0, integral)


def flat_wall_kernel_integral(
    kernel: AbstractSPHSmoothingKernel,
    signed_distance: ArrayLike,
    smoothing_length: ArrayLike,
    /,
    *,
    quadrature_order: int = 16,
) -> tuple[Array, Array]:
    """Evaluate flat-wall boundary integral ``V_b(phi)`` and derivative ``dV_b/dphi``.

    Uses exact closed-form polynomials in 3D for ``WendlandC2SPHKernel`` and
    ``CubicSplineSPHKernel``, and segmented Gauss-Legendre integration in 2D or
    for general kernels.
    """
    order = int(quadrature_order)
    if order < 2:
        raise ValueError("quadrature_order must be at least 2.")
    if kernel.dimension not in (2, 3):
        raise ValueError("flat_wall_kernel_integral supports 2D and 3D kernels.")
    phi = jnp.asarray(signed_distance)
    if not jnp.issubdtype(phi.dtype, jnp.inexact):
        phi = phi.astype(jnp.float64)
    dtype = phi.dtype
    h = jnp.asarray(smoothing_length, dtype=dtype)
    support_radius = kernel.support_radius(h)
    nodes_np, weights_np = np.polynomial.legendre.leggauss(order)
    gl_nodes = jnp.asarray(nodes_np, dtype=dtype)
    gl_weights = jnp.asarray(weights_np, dtype=dtype)
    zero = jnp.zeros((), dtype=dtype)
    margin = jnp.asarray(1e-3, dtype=dtype)

    def _eval_one(phi_i: Array) -> tuple[Array, Array]:
        if kernel.dimension == 3 and isinstance(kernel, WendlandC2SPHKernel):
            val, dv = jax.value_and_grad(_wendland_c2_3d_flat_halfspace)(phi_i, h)
            return val, dv
        if kernel.dimension == 3 and isinstance(kernel, CubicSplineSPHKernel):
            val, dv = jax.value_and_grad(_cubic_spline_3d_flat_halfspace)(phi_i, h)
            return val, dv
        if kernel.dimension == 2:
            val, dv = jax.value_and_grad(
                lambda p: _tube_integral_2d_scalar(
                    kernel, p, zero, h, support_radius, gl_nodes, gl_weights, margin
                )
            )(phi_i)
            return val, dv
        val, dv = jax.value_and_grad(
            lambda p: _tube_integral_3d_scalar(
                kernel, p, zero, zero, h, support_radius, gl_nodes, gl_weights, margin
            )
        )(phi_i)
        return val, dv

    flat_phi = phi.reshape((-1,))
    values, derivs = jax.vmap(_eval_one)(flat_phi)
    return values.reshape(phi.shape), derivs.reshape(phi.shape)


def _focal_admissibility(
    dimension: int,
    phi: Array,
    mean_h: Array,
    gauss_k: Array,
    support_radius: Array,
    focal_margin: Array,
    query_valid: Array,
) -> tuple[Array, Array]:
    """Compute minimum tube Jacobian factor and focal-surface admissibility mask."""
    dtype = phi.dtype
    phi_eff = jnp.clip(phi, -support_radius, support_radius)
    if dimension == 2:
        kappa = mean_h
        kappa_max = jnp.abs(kappa)
        j_at_r = jnp.asarray(1.0, dtype=dtype) + kappa * support_radius
        j_at_phi = jnp.asarray(1.0, dtype=dtype) + kappa * phi_eff
        min_jac = jnp.minimum(j_at_r, j_at_phi)
        # Bound minimum chord factor 1 - kappa^2 (R^2 - s^2) / (4 J(s)) over s in [-R, -phi].
        # Worst-case numerator <= R^2 - min(phi_eff, 0)^2 <= R^2, worst denominator = min_jac.
        safe_min_jac = jnp.maximum(min_jac, focal_margin)
        max_tau_sq = jnp.where(
            phi_eff >= 0.0,
            jnp.maximum(support_radius * support_radius - phi_eff * phi_eff, 0.0),
            support_radius * support_radius,
        )
        min_chord = jnp.asarray(1.0, dtype=dtype) - (kappa * kappa * max_tau_sq) / (
            jnp.asarray(4.0, dtype=dtype) * safe_min_jac
        )
        outside_support = phi >= support_radius
        focal_ok = (
            (jnp.abs(phi) * kappa_max < jnp.asarray(1.0, dtype=dtype) - focal_margin)
            & (min_jac > focal_margin)
            & (min_chord > focal_margin)
        )
        return jnp.where(outside_support, jnp.ones_like(min_jac), min_jac), (
            outside_support | (query_valid & focal_ok)
        )

    disc = jnp.maximum(mean_h * mean_h - gauss_k, 0.0)
    safe_disc = jnp.where(disc > 0.0, disc, 1.0)
    sqrt_disc = jnp.where(disc > 0.0, jnp.sqrt(safe_disc), 0.0)
    k1 = mean_h + sqrt_disc
    k2 = mean_h - sqrt_disc
    kappa_max = jnp.abs(mean_h) + sqrt_disc
    min_k_r = jnp.minimum(
        jnp.asarray(1.0, dtype=dtype) + k1 * support_radius,
        jnp.asarray(1.0, dtype=dtype) + k2 * support_radius,
    )
    min_k_phi = jnp.minimum(
        jnp.asarray(1.0, dtype=dtype) + k1 * phi_eff,
        jnp.asarray(1.0, dtype=dtype) + k2 * phi_eff,
    )
    min_jac = jnp.minimum(min_k_r, min_k_phi)
    outside_support = phi >= support_radius
    focal_ok = (
        jnp.abs(phi) * kappa_max < jnp.asarray(1.0, dtype=dtype) - focal_margin
    ) & (min_jac > focal_margin)
    return jnp.where(outside_support, jnp.ones_like(min_jac), min_jac), (
        outside_support | (query_valid & focal_ok)
    )


def _wall_forces_from_map(
    kernel_gradient: Array,
    signed_distance: Array,
    normal: Array,
    fluid_mass: Array,
    fluid_density: Array,
    fluid_pressure: Array,
    wall_pressure: Array,
    fluid_velocity: Array | None,
    wall_velocity: Array | None,
    reference_density: Array,
    smoothing_length: Array,
    kinematic_viscosity: float,
    slip: WallSlipPolicy,
) -> tuple[Array, Array | None, Array]:
    """Compute conservative normal pressure and viscous wall forces from boundary gradient."""
    dtype = kernel_gradient.dtype
    safe_rho = jnp.where(fluid_density > 0.0, fluid_density, 1.0)
    pressure_coeff = fluid_pressure / (safe_rho * safe_rho) + wall_pressure / (
        reference_density * reference_density
    )
    pressure_force = (
        -(fluid_mass * reference_density * pressure_coeff)[:, None] * kernel_gradient
    )
    if fluid_velocity is None:
        return pressure_force, None, pressure_force
    wall_v = jnp.zeros_like(fluid_velocity) if wall_velocity is None else wall_velocity
    if kinematic_viscosity == 0.0:
        viscous_force = jnp.zeros_like(fluid_velocity)
        return pressure_force, viscous_force, pressure_force
    relative_v = fluid_velocity - wall_v
    match slip:
        case "no-slip":
            damped_v = relative_v
        case "free-slip":
            damped_v = jnp.sum(relative_v * normal, axis=-1)[:, None] * normal
        case _:
            assert_never(slip)
    # Effective normal separation for Morris-style wall drag stays positive as phi -> 0.
    eff_dist = jnp.maximum(
        signed_distance, jnp.asarray(0.25, dtype=dtype) * smoothing_length
    )
    grad_dot_n = jnp.sum(kernel_gradient * normal, axis=-1)
    denom = (
        eff_dist * eff_dist
        + jnp.asarray(0.01, dtype=dtype) * smoothing_length * smoothing_length
    )
    visc_scalar = (
        jnp.asarray(2.0 * kinematic_viscosity, dtype=dtype)
        * fluid_mass
        * (reference_density / safe_rho)
        * (eff_dist * grad_dot_n / denom)
    )
    viscous_force = visc_scalar[:, None] * damped_v
    return pressure_force, viscous_force, pressure_force + viscous_force


@final
class TubeMapBoundaryResult(StrictModule):
    """Analytic boundary integral, gradient, contact geometry, and optional wall forces."""

    kernel_integral: Array
    boundary_density: Array
    kernel_gradient: Array
    contact_position: Array
    boundary_volume: Array
    pressure_force: Array | None
    viscous_force: Array | None
    total_force: Array | None
    admissible: Array
    minimum_jacobian: Array
    query: SDFCurvatureQuery
    successful: Array


@final
class TubeMapBoundaryPlan(StrictModule, NonTrainableState):
    """Analytic SDF boundary integrals via Nogina-Sellan (2026) tube maps or Bender (2019) volume maps.

    In ``"tube-map"`` mode, integrates the compact SPH kernel over the curved
    normal tube ``s in [-R, -phi]`` using the exact tube Jacobian
    ``J(s) = 1 - s * kappa`` (2D) or ``J(s) = 1 - 2 H s + K s^2`` (3D) and
    returns the exact total boundary gradient ``gradW_b = (dV_b / dphi) * n``
    accounting for normal evolution of level-set curvature.

    In ``"volume-map"`` mode, evaluates the curvature-free SDF volume map
    (exact polynomial in 3D for Wendland C2 / Cubic Spline) with virtual
    closest-point contact position ``x_b = x - phi * n`` and volume
    ``V_map = V_b / max(W(0, h), eps)``.
    """

    kernel: AbstractSPHSmoothingKernel
    smoothing_length: float = eqx.field(static=True)
    reference_density: float = eqx.field(static=True)
    mode: BoundaryMapMode = eqx.field(static=True)
    quadrature_order: int = eqx.field(static=True)
    focal_margin: float = eqx.field(static=True)
    kinematic_viscosity: float = eqx.field(static=True)
    slip: WallSlipPolicy = eqx.field(static=True)
    gl_nodes: Array
    gl_weights: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: float,
        /,
        *,
        reference_density: float = 1000.0,
        mode: BoundaryMapMode = "tube-map",
        quadrature_order: int = 16,
        focal_margin: float = 1e-3,
        kinematic_viscosity: float = 0.0,
        slip: WallSlipPolicy = "no-slip",
    ) -> None:
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        if kernel.dimension not in (2, 3):
            raise ValueError("TubeMapBoundaryPlan supports 2D and 3D kernels.")
        h = float(smoothing_length)
        rho0 = float(reference_density)
        order = int(quadrature_order)
        margin = float(focal_margin)
        nu = float(kinematic_viscosity)
        mode = parse(mode, BoundaryMapMode, "mode")
        slip = parse(slip, WallSlipPolicy, "slip")
        if not np.isfinite(h) or h <= 0.0:
            raise ValueError("smoothing_length must be finite and positive.")
        if not np.isfinite(rho0) or rho0 <= 0.0:
            raise ValueError("reference_density must be finite and positive.")
        if order < 2:
            raise ValueError("quadrature_order must be at least 2.")
        if not np.isfinite(margin) or not 0.0 < margin < 1.0:
            raise ValueError("focal_margin must be in (0, 1).")
        if not np.isfinite(nu) or nu < 0.0:
            raise ValueError("kinematic_viscosity must be finite and non-negative.")
        nodes_np, weights_np = np.polynomial.legendre.leggauss(order)
        self.kernel = kernel
        self.smoothing_length = h
        self.reference_density = rho0
        self.mode = mode
        self.quadrature_order = order
        self.focal_margin = margin
        self.kinematic_viscosity = nu
        self.slip = slip
        self.gl_nodes = jnp.asarray(nodes_np, dtype=jnp.float64)
        self.gl_weights = jnp.asarray(weights_np, dtype=jnp.float64)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "tube-map-boundary-plan",
                "kernel": kernel.kernel_id,
                "smoothing_length": h,
                "reference_density": rho0,
                "mode": mode,
                "quadrature_order": order,
                "focal_margin": margin,
                "kinematic_viscosity": nu,
                "slip": slip,
            }
        )

    def _evaluate_tube_map_arrays(
        self, query: SDFCurvatureQuery
    ) -> tuple[Array, Array, Array, Array]:
        dtype = query.signed_distance.dtype
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        support_radius = self.kernel.support_radius(h)
        gl_nodes = self.gl_nodes.astype(dtype)
        gl_weights = self.gl_weights.astype(dtype)
        margin = jnp.asarray(self.focal_margin, dtype=dtype)
        dimension = self.kernel.dimension

        min_jac, admissible = _focal_admissibility(
            dimension,
            query.signed_distance,
            query.mean_curvature,
            query.gaussian_curvature,
            support_radius,
            margin,
            query.valid,
        )

        if dimension == 2:

            def _eval_2d(phi_i: Array, kappa_i: Array) -> tuple[Array, Array]:
                val, (dv_dphi, dv_dk) = jax.value_and_grad(
                    lambda p, k: _tube_integral_2d_scalar(
                        self.kernel, p, k, h, support_radius, gl_nodes, gl_weights, margin
                    ),
                    argnums=(0, 1),
                )(phi_i, kappa_i)
                # Along an SDF normal ray, d(kappa)/d(phi) = kappa^2.
                total_deriv = dv_dphi + dv_dk * (kappa_i * kappa_i)
                return val, total_deriv

            v_b, dv_dphi = jax.vmap(_eval_2d)(query.signed_distance, query.mean_curvature)
            return v_b, dv_dphi, min_jac, admissible

        def _eval_3d(phi_i: Array, mean_i: Array, gauss_i: Array) -> tuple[Array, Array]:
            val, (dv_dp, dv_dh, dv_dk) = jax.value_and_grad(
                lambda p, mh, gk: _tube_integral_3d_scalar(
                    self.kernel,
                    p,
                    mh,
                    gk,
                    h,
                    support_radius,
                    gl_nodes,
                    gl_weights,
                    margin,
                ),
                argnums=(0, 1, 2),
            )(phi_i, mean_i, gauss_i)
            # Along an SDF normal ray, dH/dphi = 2 H^2 - K and dK/dphi = 2 H K.
            two = jnp.asarray(2.0, dtype=dtype)
            total_deriv = (
                dv_dp
                + dv_dh * (two * mean_i * mean_i - gauss_i)
                + dv_dk * (two * mean_i * gauss_i)
            )
            return val, total_deriv

        v_b, dv_dphi = jax.vmap(_eval_3d)(
            query.signed_distance, query.mean_curvature, query.gaussian_curvature
        )
        return v_b, dv_dphi, min_jac, admissible

    def _evaluate_volume_map_arrays(
        self, query: SDFCurvatureQuery
    ) -> tuple[Array, Array, Array, Array]:
        dtype = query.signed_distance.dtype
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        support_radius = self.kernel.support_radius(h)
        gl_nodes = self.gl_nodes.astype(dtype)
        gl_weights = self.gl_weights.astype(dtype)
        margin = jnp.asarray(self.focal_margin, dtype=dtype)
        zero = jnp.zeros((), dtype=dtype)

        def _eval_flat(phi_i: Array) -> tuple[Array, Array]:
            if self.kernel.dimension == 3 and isinstance(
                self.kernel, WendlandC2SPHKernel
            ):
                return jax.value_and_grad(_wendland_c2_3d_flat_halfspace)(phi_i, h)
            if self.kernel.dimension == 3 and isinstance(
                self.kernel, CubicSplineSPHKernel
            ):
                return jax.value_and_grad(_cubic_spline_3d_flat_halfspace)(phi_i, h)
            if self.kernel.dimension == 2:
                return jax.value_and_grad(
                    lambda p: _tube_integral_2d_scalar(
                        self.kernel,
                        p,
                        zero,
                        h,
                        support_radius,
                        gl_nodes,
                        gl_weights,
                        margin,
                    )
                )(phi_i)
            return jax.value_and_grad(
                lambda p: _tube_integral_3d_scalar(
                    self.kernel,
                    p,
                    zero,
                    zero,
                    h,
                    support_radius,
                    gl_nodes,
                    gl_weights,
                    margin,
                )
            )(phi_i)

        v_b, dv_dphi = jax.vmap(_eval_flat)(query.signed_distance)
        outside = query.signed_distance >= support_radius
        admissible = outside | query.valid
        min_jac = jnp.ones_like(query.signed_distance)
        return v_b, dv_dphi, min_jac, admissible

    def evaluate(
        self,
        positions: ArrayLike,
        /,
        *,
        sdf: Callable[[Array], Array] | None = None,
        query: SDFCurvatureQuery | None = None,
        fluid_mass: ArrayLike | None = None,
        fluid_density: ArrayLike | None = None,
        fluid_pressure: ArrayLike | None = None,
        fluid_velocity: ArrayLike | None = None,
        wall_pressure: ArrayLike | None = None,
        wall_velocity: ArrayLike | None = None,
        gradient_tolerance: float = 1e-10,
    ) -> TubeMapBoundaryResult:
        """Evaluate boundary integral, gradient, contact geometry, and optional wall forces."""
        if (sdf is None) == (query is None):
            raise ValueError("Provide exactly one of sdf or query.")
        points = jnp.asarray(positions)
        if not jnp.issubdtype(points.dtype, jnp.inexact):
            points = points.astype(jnp.float64)
        if points.ndim != 2 or points.shape[1] != self.kernel.dimension:
            raise ValueError("positions must have shape (particles, kernel.dimension).")
        dtype = points.dtype
        query_ = (
            query_sdf_curvature(sdf, points, gradient_tolerance=gradient_tolerance)
            if query is None and sdf is not None
            else query
        )
        if query_ is None:
            raise ValueError("Boundary curvature query could not be constructed.")
        if (
            query_.signed_distance.shape != (points.shape[0],)
            or query_.normal.shape != points.shape
        ):
            raise ValueError("query shapes must match positions.")

        match self.mode:
            case "tube-map":
                v_b, dv_dphi, min_jac, admissible = self._evaluate_tube_map_arrays(query_)
            case "volume-map":
                v_b, dv_dphi, min_jac, admissible = self._evaluate_volume_map_arrays(
                    query_
                )
            case _:
                assert_never(self.mode)

        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        rho0 = jnp.asarray(self.reference_density, dtype=dtype)
        eps = jnp.asarray(1e-30, dtype=dtype)
        w0 = self.kernel.value(jnp.zeros((), dtype=dtype), h)
        boundary_density = rho0 * v_b
        kernel_gradient = dv_dphi[:, None] * query_.normal
        contact_position = points - query_.signed_distance[:, None] * query_.normal
        boundary_volume = v_b / jnp.maximum(w0, eps)

        pressure_force: Array | None = None
        viscous_force: Array | None = None
        total_force: Array | None = None
        force_inputs = (fluid_mass, fluid_density, fluid_pressure)
        if any(item is not None for item in force_inputs):
            if any(item is None for item in force_inputs):
                raise ValueError(
                    "fluid_mass, fluid_density, and fluid_pressure must all be provided together."
                )
            mass_ = jnp.asarray(fluid_mass, dtype=dtype)
            density_ = jnp.asarray(fluid_density, dtype=dtype)
            pressure_ = jnp.asarray(fluid_pressure, dtype=dtype)
            wall_p = (
                pressure_
                if wall_pressure is None
                else jnp.asarray(wall_pressure, dtype=dtype)
            )
            vel_ = (
                None
                if fluid_velocity is None
                else jnp.asarray(fluid_velocity, dtype=dtype)
            )
            wall_v = (
                None if wall_velocity is None else jnp.asarray(wall_velocity, dtype=dtype)
            )
            pressure_force, viscous_force, total_force = _wall_forces_from_map(
                kernel_gradient,
                query_.signed_distance,
                query_.normal,
                mass_,
                density_,
                pressure_,
                wall_p,
                vel_,
                wall_v,
                rho0,
                h,
                self.kinematic_viscosity,
                self.slip,
            )

        successful = (
            jnp.all(admissible)
            & jnp.all(jnp.isfinite(v_b))
            & jnp.all(jnp.isfinite(kernel_gradient))
        )
        return TubeMapBoundaryResult(
            kernel_integral=v_b,
            boundary_density=boundary_density,
            kernel_gradient=kernel_gradient,
            contact_position=contact_position,
            boundary_volume=boundary_volume,
            pressure_force=pressure_force,
            viscous_force=viscous_force,
            total_force=total_force,
            admissible=admissible,
            minimum_jacobian=min_jac,
            query=query_,
            successful=successful,
        )


def _hermite_ramp(value: Array, lower: Array, width: Array) -> Array:
    """Smooth C1 Hermite step from 0 at ``lower`` to 1 at ``lower + width``."""
    dtype = value.dtype
    safe_width = jnp.where(width > 0.0, width, 1.0)
    t = jnp.clip((value - lower) / safe_width, 0.0, 1.0)
    smooth = t * t * (jnp.asarray(3.0, dtype=dtype) - jnp.asarray(2.0, dtype=dtype) * t)
    return jnp.where(width > 0.0, smooth, jnp.where(value >= lower, 1.0, 0.0))


def _assemble_mdbc2_dense(
    ghost_positions: Array,
    boundary_positions: Array,
    fluid_positions: Array,
    fluid_volumes: Array,
    fluid_density: Array,
    fluid_pressure: Array,
    kernel: AbstractSPHSmoothingKernel,
    h: Array,
    gravity: Array,
    sound_speed: Array | None,
    box: ParticleBox | None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Assemble dimensionless mDBC2 Taylor systems and hydrostatic Shepard sums (dense)."""
    # disp_gj = x_g - x_j (for kernel.gradient wrt x_g), xi = (x_j - x_g) / h.
    disp_gj = ghost_positions[:, None, :] - fluid_positions[None, :, :]
    if box is not None:
        disp_gj = box.minimum_image(disp_gj)
    dist_sq = jnp.sum(disp_gj * disp_gj, axis=-1)
    safe_dist_sq = jnp.where(dist_sq > 0.0, dist_sq, 1.0)
    dist = jnp.where(dist_sq > 0.0, jnp.sqrt(safe_dist_sq), 0.0)
    valid = dist < kernel.support_radius(h)
    w_gj = jnp.where(valid, kernel.value(dist, h), 0.0)
    grad_w = jnp.where(valid[:, :, None], kernel.gradient(disp_gj, dist, h), 0.0)
    vw = fluid_volumes[None, :] * w_gj
    v_grad_w_dimless = fluid_volumes[None, :, None] * (h * grad_w)
    xi = -disp_gj / h

    m00 = jnp.sum(vw, axis=1)
    m01 = jnp.sum(vw[:, :, None] * xi, axis=1)
    m10 = jnp.sum(v_grad_w_dimless, axis=1)
    m11 = contract("bja,bjc->bac", v_grad_w_dimless, xi)

    top = jnp.concatenate((m00[:, None, None], m01[:, None, :]), axis=2)
    bottom = jnp.concatenate((m10[:, :, None], m11), axis=2)
    matrix = jnp.concatenate((top, bottom), axis=1)

    fields = jnp.stack((fluid_density, fluid_pressure), axis=-1)
    rhs_top = contract("bj,jf->bf", vw, fields)
    rhs_bot = contract("bja,jf->baf", v_grad_w_dimless, fields)
    rhs = jnp.concatenate((rhs_top[:, None, :], rhs_bot), axis=1)

    disp_bj = boundary_positions[:, None, :] - fluid_positions[None, :, :]
    if box is not None:
        disp_bj = box.minimum_image(disp_bj)
    g_dot_dbj = contract("a,bja->bj", gravity, disp_bj)
    p_hydro = fluid_pressure[None, :] + fluid_density[None, :] * g_dot_dbj
    if sound_speed is not None:
        rho_hydro = (
            fluid_density[None, :]
            + (fluid_density[None, :] / (sound_speed * sound_speed)) * g_dot_dbj
        )
    else:
        rho_hydro = jnp.broadcast_to(fluid_density[None, :], w_gj.shape)
    shepard_rho_num = jnp.sum(vw * rho_hydro, axis=1)
    shepard_p_num = jnp.sum(vw * p_hydro, axis=1)
    return matrix, rhs, m00, shepard_rho_num, shepard_p_num


def _assemble_mdbc2_bipartite(
    relation_state: BipartiteNeighborhoodState,
    ghost_positions: Array,
    boundary_positions: Array,
    fluid_positions: Array,
    fluid_volumes: Array,
    fluid_density: Array,
    fluid_pressure: Array,
    kernel: AbstractSPHSmoothingKernel,
    h: Array,
    gravity: Array,
    sound_speed: Array | None,
    box: ParticleBox | None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Assemble dimensionless mDBC2 Taylor systems from a bipartite neighborhood relation.

    Matches ``_wall.py`` indexing: ``relation.source_indices`` index boundary
    particles and ``relation.target_indices`` index fluid particles. Callers must
    build ``relation_state`` over neighborhoods of the reflected ``ghost_positions``
    (``boundary_positions + 2 * boundary_distances * boundary_normals``), not
    only ``boundary_positions``.
    """
    relation = relation_state.relation
    boundary_count, dimension = ghost_positions.shape
    fluid_count = fluid_positions.shape[0]
    if (
        relation.relation.source_size != boundary_count
        or relation.relation.target_size != fluid_count
    ):
        raise ValueError(
            "BipartiteNeighborhoodState sizes must match boundary (source) and fluid (target)."
        )
    dtype = ghost_positions.dtype
    b_idx = relation.source_indices
    f_idx = relation.target_indices
    disp_gj = ghost_positions[b_idx] - fluid_positions[f_idx]
    if box is not None:
        disp_gj = box.minimum_image(disp_gj)
    dist_sq = jnp.sum(disp_gj * disp_gj, axis=-1)
    safe_dist_sq = jnp.where(dist_sq > 0.0, dist_sq, 1.0)
    dist = jnp.where(dist_sq > 0.0, jnp.sqrt(safe_dist_sq), 0.0)
    valid = (
        jnp.asarray(relation_state.successful, dtype=jnp.bool_)
        & relation.valid
        & (dist < kernel.support_radius(h))
    )
    w_gj = jnp.where(valid, kernel.value(dist, h), 0.0)
    grad_w = jnp.where(valid[:, None], kernel.gradient(disp_gj, dist, h), 0.0)
    vw = fluid_volumes[f_idx] * w_gj
    v_grad_w = fluid_volumes[f_idx, None] * (h * grad_w)
    xi = -disp_gj / h

    m00 = jnp.zeros((boundary_count,), dtype=dtype).at[b_idx].add(vw)
    m01 = (
        jnp.zeros((boundary_count, dimension), dtype=dtype)
        .at[b_idx]
        .add(vw[:, None] * xi)
    )
    m10 = jnp.zeros((boundary_count, dimension), dtype=dtype).at[b_idx].add(v_grad_w)
    outer = v_grad_w[:, :, None] * xi[:, None, :]
    m11 = (
        jnp.zeros((boundary_count, dimension, dimension), dtype=dtype)
        .at[b_idx]
        .add(outer)
    )

    top = jnp.concatenate((m00[:, None, None], m01[:, None, :]), axis=2)
    bottom = jnp.concatenate((m10[:, :, None], m11), axis=2)
    matrix = jnp.concatenate((top, bottom), axis=1)

    fields_f = jnp.stack((fluid_density[f_idx], fluid_pressure[f_idx]), axis=-1)
    rhs_top = (
        jnp.zeros((boundary_count, 2), dtype=dtype).at[b_idx].add(vw[:, None] * fields_f)
    )
    rhs_bot = (
        jnp.zeros((boundary_count, dimension, 2), dtype=dtype)
        .at[b_idx]
        .add(v_grad_w[:, :, None] * fields_f[:, None, :])
    )
    rhs = jnp.concatenate((rhs_top[:, None, :], rhs_bot), axis=1)

    disp_bj = boundary_positions[b_idx] - fluid_positions[f_idx]
    if box is not None:
        disp_bj = box.minimum_image(disp_bj)
    g_dot_dbj = jnp.sum(gravity[None, :] * disp_bj, axis=-1)
    p_hydro = fluid_pressure[f_idx] + fluid_density[f_idx] * g_dot_dbj
    if sound_speed is not None:
        rho_hydro = (
            fluid_density[f_idx]
            + (fluid_density[f_idx] / (sound_speed * sound_speed)) * g_dot_dbj
        )
    else:
        rho_hydro = fluid_density[f_idx]
    shepard_rho_num = (
        jnp.zeros((boundary_count,), dtype=dtype).at[b_idx].add(vw * rho_hydro)
    )
    shepard_p_num = jnp.zeros((boundary_count,), dtype=dtype).at[b_idx].add(vw * p_hydro)
    return matrix, rhs, m00, shepard_rho_num, shepard_p_num


@final
class MDBC2Result(StrictModule):
    """mDBC2 extrapolated boundary state with conditioning and submergence gate evidence."""

    density: Array
    pressure: Array
    density_gradient: Array
    pressure_gradient: Array
    ghost_positions: Array
    completeness: Array
    condition_number: Array
    taylor_active: Array
    gate_weight: Array
    conditioning_failed: Array
    submergence_failed: Array
    solve_status: Array
    successful: Array


@final
class MDBC2BoundaryPlan(StrictModule, NonTrainableState):
    """Modified Dynamic Boundary Conditions 2 (English et al. 2022) with conditioning and submergence gates.

    For each boundary particle ``b`` with reflected ghost node
    ``x_g = x_b + 2 * d_b * n_b`` inside the fluid, assembles the dimensionless
    ``(d + 1) x (d + 1)`` first-order Taylor correction system, solves it with
    ``phydrax.linalg.solve_small_linear``, and gates between first-order Taylor
    extrapolation and hydrostatic Shepard fallback using both the dimensionless
    ``kappa_inf`` condition number and kernel completeness ``sum_j V_j W_gj``.
    """

    kernel: AbstractSPHSmoothingKernel
    solve_plan: SmallLinearSolvePlan
    smoothing_length: float = eqx.field(static=True)
    max_condition: float = eqx.field(static=True)
    min_completeness: float = eqx.field(static=True)
    transition_width: float = eqx.field(static=True)
    reference_density: float = eqx.field(static=True)
    reference_pressure: float = eqx.field(static=True)
    sound_speed: float | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        kernel: AbstractSPHSmoothingKernel,
        smoothing_length: float,
        /,
        *,
        max_condition: float = 1e3,
        min_completeness: float = 0.5,
        singular_tolerance: float = 1e-12,
        transition_width: float = 0.0,
        reference_density: float = 1000.0,
        reference_pressure: float = 0.0,
        sound_speed: float | None = None,
        refinement_iterations: int = 1,
    ) -> None:
        if not isinstance(kernel, AbstractSPHSmoothingKernel):
            raise TypeError("kernel must be an AbstractSPHSmoothingKernel.")
        if kernel.dimension not in (1, 2, 3):
            raise ValueError("MDBC2BoundaryPlan supports dimensions 1, 2, and 3.")
        h = float(smoothing_length)
        max_cond = float(max_condition)
        min_comp = float(min_completeness)
        trans = float(transition_width)
        rho0 = float(reference_density)
        p0 = float(reference_pressure)
        c0 = None if sound_speed is None else float(sound_speed)
        if not np.isfinite(h) or h <= 0.0:
            raise ValueError("smoothing_length must be finite and positive.")
        if not np.isfinite(max_cond) or max_cond <= 1.0:
            raise ValueError("max_condition must be finite and greater than 1.")
        if not np.isfinite(min_comp) or not 0.0 < min_comp <= 1.0:
            raise ValueError("min_completeness must be in (0, 1].")
        if not np.isfinite(trans) or trans < 0.0:
            raise ValueError("transition_width must be finite and non-negative.")
        if not np.isfinite(rho0) or rho0 <= 0.0 or not np.isfinite(p0):
            raise ValueError(
                "reference_density must be positive and reference_pressure finite."
            )
        if c0 is not None and (not np.isfinite(c0) or c0 <= 0.0):
            raise ValueError("sound_speed must be finite and positive or None.")
        solve_plan = SmallLinearSolvePlan(
            kernel.dimension + 1,
            singular_tolerance=singular_tolerance,
            maximum_condition=max_cond,
            refinement_iterations=refinement_iterations,
        )
        self.kernel = kernel
        self.solve_plan = solve_plan
        self.smoothing_length = h
        self.max_condition = max_cond
        self.min_completeness = min_comp
        self.transition_width = trans
        self.reference_density = rho0
        self.reference_pressure = p0
        self.sound_speed = c0
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mdbc2-boundary-plan",
                "kernel": kernel.kernel_id,
                "solve_plan": solve_plan.plan_id,
                "smoothing_length": h,
                "max_condition": max_cond,
                "min_completeness": min_comp,
                "transition_width": trans,
                "reference_density": rho0,
                "reference_pressure": p0,
                "sound_speed": c0,
            }
        )

    def evaluate(
        self,
        boundary_positions: ArrayLike,
        boundary_normals: ArrayLike,
        boundary_distances: ArrayLike,
        fluid_positions: ArrayLike,
        fluid_volumes: ArrayLike,
        fluid_density: ArrayLike,
        fluid_pressure: ArrayLike,
        /,
        *,
        relation_state: BipartiteNeighborhoodState | None = None,
        gravity: ArrayLike | None = None,
        box: ParticleBox | None = None,
    ) -> MDBC2Result:
        """Extrapolate boundary density and pressure with conditioning and submergence gates.

        When ``relation_state`` is provided, its bipartite pairs must cover fluid
        neighbors of the reflected ``ghost_positions = boundary_positions +
        2 * boundary_distances * boundary_normals``, not merely ``boundary_positions``.
        """
        b_pos = jnp.asarray(boundary_positions)
        if not jnp.issubdtype(b_pos.dtype, jnp.inexact):
            b_pos = b_pos.astype(jnp.float64)
        dtype = b_pos.dtype
        dimension = self.kernel.dimension
        b_norm = jnp.asarray(boundary_normals, dtype=dtype)
        b_dist = jnp.asarray(boundary_distances, dtype=dtype)
        f_pos = jnp.asarray(fluid_positions, dtype=dtype)
        f_vol = jnp.asarray(fluid_volumes, dtype=dtype)
        f_rho = jnp.asarray(fluid_density, dtype=dtype)
        f_p = jnp.asarray(fluid_pressure, dtype=dtype)
        if b_pos.ndim != 2 or b_pos.shape[1] != dimension:
            raise ValueError("boundary_positions must have shape (boundary, dimension).")
        if b_norm.shape != b_pos.shape or b_dist.shape != (b_pos.shape[0],):
            raise ValueError(
                "boundary_normals and boundary_distances must match boundary_positions."
            )
        if f_pos.ndim != 2 or f_pos.shape[1] != dimension:
            raise ValueError("fluid_positions must have shape (fluid, dimension).")
        if (
            f_vol.shape != (f_pos.shape[0],)
            or f_rho.shape != f_vol.shape
            or f_p.shape != f_vol.shape
        ):
            raise ValueError(
                "Fluid volumes, density, and pressure must have shape (fluid,)."
            )

        g_vec = (
            jnp.zeros((dimension,), dtype=dtype)
            if gravity is None
            else jnp.asarray(gravity, dtype=dtype)
        )
        if g_vec.shape != (dimension,):
            raise ValueError("gravity must have shape (dimension,).")
        h = jnp.asarray(self.smoothing_length, dtype=dtype)
        c0 = (
            None
            if self.sound_speed is None
            else jnp.asarray(self.sound_speed, dtype=dtype)
        )

        ghost_positions = b_pos + jnp.asarray(2.0, dtype=dtype) * b_dist[:, None] * b_norm
        if relation_state is None:
            matrix, rhs, completeness, shepard_rho_num, shepard_p_num = (
                _assemble_mdbc2_dense(
                    ghost_positions,
                    b_pos,
                    f_pos,
                    f_vol,
                    f_rho,
                    f_p,
                    self.kernel,
                    h,
                    g_vec,
                    c0,
                    box,
                )
            )
            relation_ok = jnp.asarray(True, dtype=jnp.bool_)
        else:
            matrix, rhs, completeness, shepard_rho_num, shepard_p_num = (
                _assemble_mdbc2_bipartite(
                    relation_state,
                    ghost_positions,
                    b_pos,
                    f_pos,
                    f_vol,
                    f_rho,
                    f_p,
                    self.kernel,
                    h,
                    g_vec,
                    c0,
                    box,
                )
            )
            relation_ok = jnp.asarray(relation_state.successful, dtype=jnp.bool_)

        solve_result = solve_small_linear(self.solve_plan, matrix, rhs)
        cond_est = solve_result.condition_estimate
        conditioning_ok = solve_result.successful & (
            cond_est <= jnp.asarray(self.max_condition, dtype=dtype)
        )
        submergence_ok = completeness >= jnp.asarray(self.min_completeness, dtype=dtype)
        taylor_active = relation_ok & conditioning_ok & submergence_ok

        delta_bg_dimless = (b_pos - ghost_positions) / h
        rho_ghost = solve_result.value[:, 0, 0]
        p_ghost = solve_result.value[:, 0, 1]
        grad_rho_dimless = solve_result.value[:, 1:, 0]
        grad_p_dimless = solve_result.value[:, 1:, 1]
        taylor_rho = rho_ghost + jnp.sum(grad_rho_dimless * delta_bg_dimless, axis=-1)
        taylor_p = p_ghost + jnp.sum(grad_p_dimless * delta_bg_dimless, axis=-1)

        has_support = completeness > jnp.asarray(1e-15, dtype=dtype)
        safe_comp = jnp.where(has_support, completeness, 1.0)
        fallback_rho = jnp.where(
            has_support,
            shepard_rho_num / safe_comp,
            jnp.asarray(self.reference_density, dtype=dtype),
        )
        fallback_p = jnp.where(
            has_support,
            shepard_p_num / safe_comp,
            jnp.asarray(self.reference_pressure, dtype=dtype),
        )

        ramp_comp = _hermite_ramp(
            completeness,
            jnp.asarray(self.min_completeness, dtype=dtype),
            jnp.asarray(self.transition_width, dtype=dtype),
        )
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        gate_weight = jnp.where(taylor_active, ramp_comp, zero)
        safe_taylor_rho = jnp.where(taylor_active, taylor_rho, fallback_rho)
        safe_taylor_p = jnp.where(taylor_active, taylor_p, fallback_p)
        density = gate_weight * safe_taylor_rho + (one - gate_weight) * fallback_rho
        pressure = gate_weight * safe_taylor_p + (one - gate_weight) * fallback_p
        safe_grad_rho = jnp.where(taylor_active[:, None], grad_rho_dimless, zero)
        safe_grad_p = jnp.where(taylor_active[:, None], grad_p_dimless, zero)
        density_grad = gate_weight[:, None] * (safe_grad_rho / h)
        pressure_grad = gate_weight[:, None] * (safe_grad_p / h)

        successful = (
            relation_ok & jnp.all(jnp.isfinite(density)) & jnp.all(jnp.isfinite(pressure))
        )
        return MDBC2Result(
            density=density,
            pressure=pressure,
            density_gradient=density_grad,
            pressure_gradient=pressure_grad,
            ghost_positions=ghost_positions,
            completeness=completeness,
            condition_number=cond_est,
            taylor_active=taylor_active,
            gate_weight=gate_weight,
            conditioning_failed=~conditioning_ok,
            submergence_failed=~submergence_ok,
            solve_status=solve_result.status,
            successful=successful,
        )


__all__ = [
    "BoundaryMapMode",
    "MDBC2BoundaryPlan",
    "MDBC2Result",
    "SDFCurvatureQuery",
    "TubeMapBoundaryPlan",
    "TubeMapBoundaryResult",
    "flat_wall_kernel_integral",
    "query_sdf_curvature",
]
