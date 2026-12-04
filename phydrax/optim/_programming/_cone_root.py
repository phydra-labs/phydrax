#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from operator import index
from typing import final

import jax
import jax.numpy as jnp
from jax import Array

from ..._strict import StrictModule


type _RootCarry = tuple[Array, Array, Array, Array]


@final
class SafeguardedRootResult(StrictModule):
    root: Array
    residual: Array
    bracket_width: Array
    iterations: Array
    finite: Array
    converged: Array


def _validate_root_inputs(
    lower: Array,
    upper: Array,
    absolute_tolerance: Array,
    relative_tolerance: Array,
    maximum_steps: int,
    /,
) -> tuple[Array, Array, Array, Array, int]:
    if isinstance(maximum_steps, bool):
        raise TypeError("maximum_steps must be an integer.")
    steps = index(maximum_steps)
    if steps < 1:
        raise ValueError("maximum_steps must be positive.")
    lower_ = jnp.asarray(lower)
    upper_ = jnp.asarray(upper)
    absolute = jnp.asarray(absolute_tolerance)
    relative = jnp.asarray(relative_tolerance)
    if (
        not jnp.issubdtype(lower_.dtype, jnp.floating)
        or upper_.dtype != lower_.dtype
        or absolute.dtype != lower_.dtype
        or relative.dtype != lower_.dtype
    ):
        raise TypeError("Root brackets and tolerances must share a real floating dtype.")
    if lower_.shape != upper_.shape:
        raise ValueError("Root lower and upper brackets must share shape.")
    if absolute.shape not in ((), lower_.shape) or relative.shape not in (
        (),
        lower_.shape,
    ):
        raise ValueError("Root tolerances must be scalar or match the bracket shape.")
    broadcast_shape = jnp.broadcast_shapes(
        lower_.shape,
        absolute.shape,
        relative.shape,
    )
    return (
        jnp.broadcast_to(lower_, broadcast_shape),
        jnp.broadcast_to(upper_, broadcast_shape),
        jnp.broadcast_to(absolute, broadcast_shape),
        jnp.broadcast_to(relative, broadcast_shape),
        steps,
    )


def _tolerances(
    f_lower: Array,
    f_upper: Array,
    point: Array,
    derivative: Array,
    absolute: Array,
    relative: Array,
    /,
) -> tuple[Array, Array]:
    eps = jnp.asarray(jnp.finfo(point.dtype).eps, dtype=point.dtype)
    point_scale = jnp.maximum(jnp.abs(point), 1.0)
    value_scale = jnp.maximum(jnp.maximum(jnp.abs(f_lower), jnp.abs(f_upper)), 1.0)
    ulp_floor = jnp.where(
        jnp.isfinite(derivative),
        2.0 * eps * jnp.abs(derivative) * point_scale,
        0.0,
    )
    residual_tolerance = absolute + relative * value_scale + ulp_floor
    width_tolerance = absolute + relative * point_scale
    return residual_tolerance, width_tolerance


def _initialize_root_state(
    function: Callable[[Array], tuple[Array, Array]],
    lower: Array,
    upper: Array,
    absolute: Array,
    relative: Array,
    /,
) -> tuple[_RootCarry, Array]:
    invalid = (
        ~jnp.isfinite(lower)
        | ~jnp.isfinite(upper)
        | ~jnp.isfinite(absolute)
        | ~jnp.isfinite(relative)
        | (lower > upper)
        | (absolute < 0.0)
        | (relative < 0.0)
    )
    lower_ = jnp.where(invalid, jnp.nan, lower)
    f_lower, d_lower = function(lower_)
    f_upper, d_upper = function(upper)
    endpoint_finite = (
        jnp.isfinite(lower_)
        & jnp.isfinite(upper)
        & jnp.isfinite(f_lower)
        & jnp.isfinite(f_upper)
        & (lower_ <= upper)
    )
    bracketed = endpoint_finite & (
        (f_lower == 0.0)
        | (f_upper == 0.0)
        | (jnp.signbit(f_lower) != jnp.signbit(f_upper))
    )
    midpoint = 0.5 * lower_ + 0.5 * upper
    f_mid, d_mid = function(midpoint)
    endpoint_exact = (f_lower == 0.0) | (f_upper == 0.0)
    choose_lower = jnp.abs(f_lower) <= jnp.abs(f_upper)
    endpoint_root = jnp.where(choose_lower, lower_, upper)
    endpoint_deriv = jnp.where(choose_lower, d_lower, d_upper)
    root = jnp.where(endpoint_exact, endpoint_root, midpoint)
    f_root = jnp.where(endpoint_exact, 0.0, f_mid)
    d_root = jnp.where(endpoint_exact, endpoint_deriv, d_mid)
    lower_ = jnp.where(endpoint_exact, endpoint_root, lower_)
    upper_ = jnp.where(endpoint_exact, endpoint_root, upper)
    f_lower = jnp.where(endpoint_exact, 0.0, f_lower)
    f_upper = jnp.where(endpoint_exact, 0.0, f_upper)
    # Pack floating carry leaves into one contiguous trailing axis so XLA:CPU
    # loop-carry lowering under vmap cannot desynchronize bracket endpoints
    # from their endpoint residuals and carried function/derivative values.
    packed_state = jnp.stack(
        (lower_, upper_, f_lower, f_upper, root, f_root, d_root),
        axis=-1,
    )
    zeros = jnp.zeros_like(lower_, dtype=jnp.int32)
    return (packed_state, zeros, bracketed, zeros), bracketed


def _root_step(
    function: Callable[[Array], tuple[Array, Array]],
    current: _RootCarry,
    absolute: Array,
    relative: Array,
    /,
) -> _RootCarry:
    packed, iterations, active, bisect_budget = current
    lo = packed[..., 0]
    hi = packed[..., 1]
    flo = packed[..., 2]
    fhi = packed[..., 3]
    point = packed[..., 4]
    value = packed[..., 5]
    derivative = packed[..., 6]
    exact = value == 0.0
    lo = jnp.where(exact, point, lo)
    hi = jnp.where(exact, point, hi)
    flo = jnp.where(exact, 0.0, flo)
    fhi = jnp.where(exact, 0.0, fhi)
    residual_tolerance, width_tolerance = _tolerances(
        flo, fhi, point, derivative, absolute, relative
    )
    converged = (jnp.abs(value) <= residual_tolerance) & (hi - lo <= width_tolerance)
    eps = jnp.asarray(jnp.finfo(point.dtype).eps, dtype=point.dtype)
    derivative_floor = jnp.sqrt(eps) * jnp.maximum(jnp.abs(value), 1.0)
    newton = point - value / jnp.where(derivative != 0.0, derivative, 1.0)
    newton_valid = (
        jnp.isfinite(newton)
        & jnp.isfinite(derivative)
        & (jnp.abs(derivative) > derivative_floor)
        & (newton > lo)
        & (newton < hi)
    )
    bisected = 0.5 * lo + 0.5 * hi
    use_newton = (bisect_budget == 0) & newton_valid
    candidate = jnp.where(use_newton, newton, bisected)
    cand_value, cand_deriv = function(candidate)
    candidate_exact = cand_value == 0.0
    lower_side = (flo < 0.0) != (cand_value < 0.0)
    keep_lo = lower_side & ~candidate_exact
    keep_hi = ~lower_side & ~candidate_exact
    next_lo = jnp.where(keep_lo, lo, candidate)
    next_flo = jnp.where(keep_lo, flo, cand_value)
    next_hi = jnp.where(keep_hi, hi, candidate)
    next_fhi = jnp.where(keep_hi, fhi, cand_value)
    update = active & ~converged & jnp.isfinite(value) & jnp.isfinite(cand_value)
    newton_progress = (jnp.abs(cand_value) <= 0.5 * jnp.abs(value)) | (
        (next_hi - next_lo) <= 0.5 * (hi - lo)
    )
    next_budget = jnp.where(
        update,
        jnp.where(
            use_newton,
            jnp.where(newton_progress, 0, 2),
            jnp.maximum(bisect_budget - 1, 0),
        ),
        jnp.where(
            active & ~converged & use_newton & ~jnp.isfinite(cand_value),
            2,
            bisect_budget,
        ),
    ).astype(jnp.int32)
    next_packed = jnp.stack(
        (
            jnp.where(update, next_lo, lo),
            jnp.where(update, next_hi, hi),
            jnp.where(update, next_flo, flo),
            jnp.where(update, next_fhi, fhi),
            jnp.where(update, candidate, point),
            jnp.where(update, cand_value, value),
            jnp.where(update, cand_deriv, derivative),
        ),
        axis=-1,
    )
    return (
        next_packed,
        iterations + update.astype(jnp.int32),
        active & ~converged,
        next_budget,
    )


def safeguarded_newton_bisection(
    function: Callable[[Array], tuple[Array, Array]],
    lower: Array,
    upper: Array,
    /,
    *,
    absolute_tolerance: Array,
    relative_tolerance: Array,
    maximum_steps: int = 64,
) -> SafeguardedRootResult:
    """Solve one bracketed scalar root with static Newton-bisection control flow."""

    lower_, upper_, absolute, relative, steps = _validate_root_inputs(
        lower, upper, absolute_tolerance, relative_tolerance, maximum_steps
    )
    state, bracketed = _initialize_root_state(
        function, lower_, upper_, absolute, relative
    )
    final_packed, iterations, _, _ = jax.lax.fori_loop(
        0,
        steps,
        lambda _, current: _root_step(function, current, absolute, relative),
        state,
    )
    final_lo = final_packed[..., 0]
    final_hi = final_packed[..., 1]
    final_flo = final_packed[..., 2]
    final_fhi = final_packed[..., 3]
    root = final_packed[..., 4]
    residual = final_packed[..., 5]
    derivative = final_packed[..., 6]
    bracket_width = final_hi - final_lo
    residual_tolerance, width_tolerance = _tolerances(
        final_flo, final_fhi, root, derivative, absolute, relative
    )
    finite = (
        bracketed
        & jnp.isfinite(root)
        & jnp.isfinite(residual)
        & jnp.isfinite(bracket_width)
    )
    converged = (
        finite
        & (jnp.abs(residual) <= residual_tolerance)
        & (bracket_width <= width_tolerance)
    )
    return SafeguardedRootResult(
        root,
        jnp.abs(residual),
        bracket_width,
        iterations,
        finite,
        converged,
    )


__all__ = ["SafeguardedRootResult", "safeguarded_newton_bisection"]
