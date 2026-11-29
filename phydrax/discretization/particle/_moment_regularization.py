#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Universal smooth branchless cubic ridge regularization for moment matrices."""

from __future__ import annotations

from math import isfinite
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg import SmallLinearSolvePlan, SmallLinearSolveResult, solve_small_linear


@final
class CubicRidgeRegularizationPlan(StrictModule, NonTrainableState):
    """Static configuration for branchless cubic ridge moment regularization."""

    quality_target: float = eqx.field(static=True)
    newton_iterations: int = eqx.field(static=True)
    minimum_trace_scale: float = eqx.field(static=True)
    minimum_unscaled_trace: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        quality_target: float = 0.1,
        newton_iterations: int = 8,
        minimum_trace_scale: float = 1.0e-12,
        minimum_unscaled_trace: float = 0.0,
    ) -> None:
        if (
            isinstance(newton_iterations, bool)
            or not isinstance(newton_iterations, int)
            or newton_iterations < 1
        ):
            raise ValueError("newton_iterations must be a positive integer.")
        target = float(quality_target)
        trace_scale = float(minimum_trace_scale)
        unscaled_trace = float(minimum_unscaled_trace)
        if (
            not isfinite(target)
            or not (0.0 < target < 1.0)
            or not isfinite(trace_scale)
            or trace_scale <= 0.0
            or not isfinite(unscaled_trace)
            or unscaled_trace < 0.0
        ):
            raise ValueError(
                "CubicRidgeRegularizationPlan requires quality_target in (0, 1), "
                "a positive finite minimum_trace_scale, and a non-negative finite "
                "minimum_unscaled_trace."
            )
        self.quality_target = target
        self.newton_iterations = newton_iterations
        self.minimum_trace_scale = trace_scale
        self.minimum_unscaled_trace = unscaled_trace
        payload: dict[str, object] = {
            "kind": "cubic-ridge-regularization-plan",
            "quality_target": target,
            "newton_iterations": newton_iterations,
            "minimum_trace_scale": trace_scale,
        }
        if unscaled_trace > 0.0:
            payload["minimum_unscaled_trace"] = unscaled_trace
        self.plan_id = canonical_fingerprint(payload)


@final
class CubicRidgeRegularizationResult(StrictModule):
    """Regularized moment matrices and per-matrix quality diagnostics."""

    regularized_matrix: Array
    shift: Array
    initial_quality: Array
    final_quality: Array
    scale_factor: Array
    successful: Array


@final
class RegularizedMomentInverseResult(StrictModule):
    """Inverse of a cubic-ridge-regularized moment matrix with solve evidence."""

    inverse: Array
    regularization: CubicRidgeRegularizationResult
    solve: SmallLinearSolveResult
    successful: Array


def _binary_exponent_scale(matrix: Array, /) -> tuple[Array, Array, Array]:
    """Compute exact power-of-two pre-scaling factors immune to FP32 overflow."""
    dtype = matrix.dtype
    finfo = jnp.finfo(dtype)
    max_abs = jax.lax.stop_gradient(jnp.max(jnp.abs(matrix), axis=(-2, -1)))
    is_zero = max_abs <= finfo.tiny
    safe_max = jnp.where(is_zero, jnp.asarray(1.0, dtype=dtype), max_abs)
    _, exponent = jnp.frexp(safe_max)
    max_exp = finfo.maxexp - 8
    clamped_exp = jnp.clip(exponent, -max_exp, max_exp)
    one = jnp.asarray(1.0, dtype=dtype)
    scale = jnp.where(is_zero, one, jnp.ldexp(one, clamped_exp))
    inv_scale = jnp.where(is_zero, one, jnp.ldexp(one, -clamped_exp))
    return (
        jax.lax.stop_gradient(scale),
        jax.lax.stop_gradient(inv_scale),
        is_zero,
    )


def _small_determinant(matrix: Array, dimension: int, /) -> Array:
    """Evaluate exact batched determinants for 1x1, 2x2, and 3x3 matrices."""
    if dimension == 1:
        return matrix[..., 0, 0]
    if dimension == 2:
        return (
            matrix[..., 0, 0] * matrix[..., 1, 1] - matrix[..., 0, 1] * matrix[..., 1, 0]
        )
    a00 = matrix[..., 0, 0]
    a01 = matrix[..., 0, 1]
    a02 = matrix[..., 0, 2]
    a10 = matrix[..., 1, 0]
    a11 = matrix[..., 1, 1]
    a12 = matrix[..., 1, 2]
    a20 = matrix[..., 2, 0]
    a21 = matrix[..., 2, 1]
    a22 = matrix[..., 2, 2]
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def _scaled_quality(scaled_matrix: Array, dimension: int, /) -> Array:
    """Compute normalized determinant quality det(M) / (tr(M) / d)^d safely."""
    dtype = scaled_matrix.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    trace = jnp.trace(scaled_matrix, axis1=-2, axis2=-1)
    mean_diag = trace / jnp.asarray(dimension, dtype=dtype)
    denom = mean_diag**dimension
    positive = (mean_diag > zero) & (denom > jnp.finfo(dtype).tiny)
    safe_denom = jnp.where(positive, denom, one)
    determinant = _small_determinant(scaled_matrix, dimension)
    return jnp.where(positive, determinant / safe_denom, zero)


def _depressed_cubic_largest_root(
    c1: Array,
    c0: Array,
    one_minus_q: Array,
    newton_iterations: int,
    /,
) -> Array:
    """Solve (1 - q) t^3 + c1 t + c0 = 0 for its largest positive root via Newton."""
    dtype = c1.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    three = jnp.asarray(3.0, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)

    abs_c1 = jnp.abs(c1)
    abs_c0 = jnp.abs(c0)
    has_c1 = abs_c1 > zero
    has_c0 = abs_c0 > zero
    scale1 = jnp.where(
        has_c1, jnp.sqrt(jnp.where(has_c1, abs_c1 / one_minus_q, one)), zero
    )
    scale0 = jnp.where(
        has_c0, jnp.cbrt(jnp.where(has_c0, abs_c0 / one_minus_q, one)), zero
    )
    root_scale = jax.lax.stop_gradient(jnp.maximum(scale1, scale0))
    significant = root_scale > eps
    safe_scale = jnp.where(significant, root_scale, one)

    c1_hat = jnp.where(
        significant,
        (c1 / one_minus_q) / (safe_scale * safe_scale),
        zero,
    )
    c0_hat = jnp.where(
        significant,
        ((c0 / one_minus_q) / (safe_scale * safe_scale)) / safe_scale,
        zero,
    )

    neg_c1 = c1_hat < zero
    u_min = jnp.where(
        neg_c1,
        jnp.sqrt(jnp.where(neg_c1, -c1_hat / three, one)),
        zero,
    )
    g_min = u_min * (u_min * u_min + c1_hat) + c0_hat
    has_root = significant & (g_min < zero)

    neg_c0 = c0_hat < zero
    t1_hat = jnp.where(neg_c1, jnp.sqrt(jnp.where(neg_c1, -c1_hat, one)), zero)
    t2_hat = jnp.where(neg_c0, jnp.cbrt(jnp.where(neg_c0, -c0_hat, one)), zero)
    pos_c1_upper = jnp.where(
        (~neg_c1) & (c1_hat > zero) & neg_c0,
        jnp.minimum(t2_hat, -c0_hat / jnp.where(c1_hat > zero, c1_hat, one)),
        t1_hat + t2_hat,
    )
    hi_init = jnp.where(has_root, pos_c1_upper, one)
    lo_init = jnp.where(has_root, u_min, zero)
    u_init = hi_init

    u, lo, hi = u_init, lo_init, hi_init
    half = jnp.asarray(0.5, dtype=dtype)
    for _ in range(newton_iterations):
        f_val = (u * u + c1_hat) * u + c0_hat
        df_val = three * u * u + c1_hat
        lo = jnp.where(f_val <= zero, u, lo)
        hi = jnp.where(f_val >= zero, u, hi)
        safe_df = jnp.where(df_val > zero, df_val, one)
        newton_u = u - jnp.where(df_val > zero, f_val / safe_df, zero)
        accept = (df_val > zero) & (newton_u >= lo) & (newton_u <= hi)
        u = jnp.where(accept, newton_u, half * (lo + hi))
    return jnp.where(has_root, safe_scale * u, zero)


def _solve_scaled_shift(
    scaled_matrix: Array,
    dimension: int,
    quality_target: float,
    newton_iterations: int,
    minimum_scaled_trace: Array,
    /,
) -> Array:
    """Compute minimal non-negative scaled ridge shift for 1D, 2D, or 3D matrices."""
    dtype = scaled_matrix.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    one_minus_q = jnp.asarray(1.0 - quality_target, dtype=dtype)
    mean_diag = jnp.trace(scaled_matrix, axis1=-2, axis2=-1) / jnp.asarray(
        dimension, dtype=dtype
    )

    if dimension == 1:
        t_required = minimum_scaled_trace
    else:
        batch_ndim = scaled_matrix.ndim - 2
        eye = jnp.eye(dimension, dtype=dtype).reshape(
            (1,) * batch_ndim + (dimension, dimension)
        )
        deviatoric = scaled_matrix - mean_diag[..., None, None] * eye
        if dimension == 2:
            p2 = -_small_determinant(deviatoric, 2)
            positive_p2 = p2 > zero
            t_star = jnp.where(
                positive_p2,
                jnp.sqrt(jnp.where(positive_p2, p2 / one_minus_q, one)),
                zero,
            )
        else:
            d00 = deviatoric[..., 0, 0]
            d01 = deviatoric[..., 0, 1]
            d02 = deviatoric[..., 0, 2]
            d10 = deviatoric[..., 1, 0]
            d11 = deviatoric[..., 1, 1]
            d12 = deviatoric[..., 1, 2]
            d20 = deviatoric[..., 2, 0]
            d21 = deviatoric[..., 2, 1]
            d22 = deviatoric[..., 2, 2]
            c1 = (
                (d00 * d11 - d01 * d10)
                + (d00 * d22 - d02 * d20)
                + (d11 * d22 - d12 * d21)
            )
            c0 = _small_determinant(deviatoric, 3)
            t_star = _depressed_cubic_largest_root(c1, c0, one_minus_q, newton_iterations)
        t_required = jnp.maximum(t_star, minimum_scaled_trace)

    return jnp.maximum(t_required - mean_diag, zero)


def _resolve_regularization_plan(
    plan: CubicRidgeRegularizationPlan | None,
    quality_target: float,
    newton_iterations: int,
    minimum_trace_scale: float,
    minimum_unscaled_trace: float,
    /,
) -> CubicRidgeRegularizationPlan:
    if plan is not None:
        if not isinstance(plan, CubicRidgeRegularizationPlan):
            raise TypeError("plan must be a CubicRidgeRegularizationPlan.")
        return plan
    return CubicRidgeRegularizationPlan(
        quality_target=quality_target,
        newton_iterations=newton_iterations,
        minimum_trace_scale=minimum_trace_scale,
        minimum_unscaled_trace=minimum_unscaled_trace,
    )


def regularize_moment_matrix_cubic(
    matrix: ArrayLike,
    /,
    *,
    quality_target: float = 0.1,
    newton_iterations: int = 8,
    minimum_trace_scale: float = 1.0e-12,
    minimum_unscaled_trace: float = 0.0,
    plan: CubicRidgeRegularizationPlan | None = None,
) -> CubicRidgeRegularizationResult:
    """Regularize batched 1D, 2D, or 3D moment matrices via cubic ridge shift."""
    active_plan = _resolve_regularization_plan(
        plan,
        quality_target,
        newton_iterations,
        minimum_trace_scale,
        minimum_unscaled_trace,
    )
    value = jnp.asarray(matrix)
    if not jnp.issubdtype(value.dtype, jnp.inexact):
        value = value.astype(jnp.float64)
    if not jnp.issubdtype(value.dtype, jnp.floating):
        raise ValueError("Moment matrix regularization requires real floating arrays.")
    if value.ndim < 2 or value.shape[-1] != value.shape[-2]:
        raise ValueError("Moment matrices must have square trailing axes (..., d, d).")
    dimension = value.shape[-1]
    if dimension not in (1, 2, 3):
        raise ValueError(
            "regularize_moment_matrix_cubic supports dimensions 1, 2, and 3."
        )

    dtype = value.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    finite_input = jnp.all(jnp.isfinite(value), axis=(-2, -1))
    safe_matrix = jnp.where(finite_input[..., None, None], value, zero)

    scale_factor, inv_scale, is_zero = _binary_exponent_scale(safe_matrix)
    scaled_matrix = safe_matrix * inv_scale[..., None, None]
    initial_quality = _scaled_quality(scaled_matrix, dimension)

    min_scaled_trace = jnp.maximum(
        jnp.asarray(active_plan.minimum_trace_scale, dtype=dtype),
        jnp.sqrt(jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)),
    )
    scaled_shift = _solve_scaled_shift(
        scaled_matrix,
        dimension,
        active_plan.quality_target,
        active_plan.newton_iterations,
        min_scaled_trace,
    )
    zero_fallback = jnp.asarray(
        active_plan.minimum_unscaled_trace
        if active_plan.minimum_unscaled_trace > 0.0
        else active_plan.minimum_trace_scale,
        dtype=dtype,
    )
    shift = jnp.where(is_zero, zero_fallback, scaled_shift * scale_factor)
    if active_plan.minimum_unscaled_trace > 0.0:
        unscaled_floor = jnp.asarray(active_plan.minimum_unscaled_trace, dtype=dtype)
        mean_diag_unscaled = jnp.trace(safe_matrix, axis1=-2, axis2=-1) / jnp.asarray(
            dimension, dtype=dtype
        )
        floor_shift = jnp.maximum(unscaled_floor - mean_diag_unscaled, zero)
        shift = jnp.maximum(shift, floor_shift)
    shift = jnp.where(finite_input, shift, zero)

    batch_ndim = value.ndim - 2
    eye = jnp.eye(dimension, dtype=dtype).reshape(
        (1,) * batch_ndim + (dimension, dimension)
    )
    regularized_matrix = safe_matrix + shift[..., None, None] * eye

    reg_scale, reg_inv_scale, _ = _binary_exponent_scale(regularized_matrix)
    del reg_scale
    final_quality = _scaled_quality(
        regularized_matrix * reg_inv_scale[..., None, None],
        dimension,
    )
    quality_tol = jnp.asarray(64.0, dtype=dtype) * jnp.asarray(
        jnp.finfo(dtype).eps, dtype=dtype
    )
    finite_output = (
        jnp.all(jnp.isfinite(regularized_matrix), axis=(-2, -1))
        & jnp.isfinite(shift)
        & jnp.isfinite(final_quality)
    )
    successful = (
        finite_input
        & finite_output
        & (
            final_quality
            >= jnp.asarray(active_plan.quality_target, dtype=dtype) - quality_tol
        )
    )
    return CubicRidgeRegularizationResult(
        regularized_matrix=regularized_matrix,
        shift=shift,
        initial_quality=initial_quality,
        final_quality=final_quality,
        scale_factor=scale_factor,
        successful=successful,
    )


def invert_regularized_moment_matrix(
    matrix: ArrayLike,
    /,
    *,
    quality_target: float = 0.1,
    newton_iterations: int = 8,
    minimum_trace_scale: float = 1.0e-12,
    minimum_unscaled_trace: float = 0.0,
    plan: CubicRidgeRegularizationPlan | None = None,
    solve_plan: SmallLinearSolvePlan | None = None,
) -> RegularizedMomentInverseResult:
    """Regularize moment matrices and invert them through ``solve_small_linear``."""
    regularization = regularize_moment_matrix_cubic(
        matrix,
        quality_target=quality_target,
        newton_iterations=newton_iterations,
        minimum_trace_scale=minimum_trace_scale,
        minimum_unscaled_trace=minimum_unscaled_trace,
        plan=plan,
    )
    dimension = regularization.regularized_matrix.shape[-1]
    if solve_plan is None:
        active_solve_plan = SmallLinearSolvePlan(dimension)
    else:
        if not isinstance(solve_plan, SmallLinearSolvePlan):
            raise TypeError("solve_plan must be a SmallLinearSolvePlan.")
        if solve_plan.dimension != dimension:
            raise ValueError("solve_plan dimension must match moment matrix dimension.")
        active_solve_plan = solve_plan
    identity = jnp.broadcast_to(
        jnp.eye(dimension, dtype=regularization.regularized_matrix.dtype),
        regularization.regularized_matrix.shape,
    )
    solve_result = solve_small_linear(
        active_solve_plan,
        regularization.regularized_matrix,
        identity,
    )
    successful = regularization.successful & solve_result.successful
    return RegularizedMomentInverseResult(
        inverse=solve_result.value,
        regularization=regularization,
        solve=solve_result,
        successful=successful,
    )


__all__ = [
    "CubicRidgeRegularizationPlan",
    "CubicRidgeRegularizationResult",
    "RegularizedMomentInverseResult",
    "invert_regularized_moment_matrix",
    "regularize_moment_matrix_cubic",
]
