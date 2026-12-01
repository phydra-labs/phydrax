#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import assert_never, final

import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike

from ._policies import ResidualScalingKind


@final
class CollectiveInner:
    """A Hermitian pairing reduced across a collective, with its agreed scale.

    A collective pairing sums local contributions over every member, so a
    member-local rescaling changes the sum. ``scale_all`` reduces a member's
    scale to the one value every member uses.
    """

    __slots__ = ("inner", "scale_all")

    def __init__(
        self,
        inner: Callable[[Array, Array], Array],
        scale_all: Callable[[Array], Array],
        /,
    ) -> None:
        if not callable(inner) or not callable(scale_all):
            raise TypeError("A collective pairing needs callable inner and scale_all.")
        self.inner = inner
        self.scale_all = scale_all

    def __call__(self, left: Array, right: Array, /) -> Array:
        return self.inner(left, right)


def scaled_norm(
    vector: Array, inner: Callable[[Array, Array], Array] | None = None
) -> Array:
    """Compute a whole-array norm without squaring the unscaled coordinates.

    An explicit Hermitian inner product defines the metric. Scaling protects
    the coordinate arithmetic, but cannot prevent overflow or underflow inside
    an arbitrary inner product (for example, from extreme metric weights).
    A ``CollectiveInner`` supplies the scale agreed by its collective.
    """
    # A compiler may evaluate one traced vector in several fused kernels and
    # contract them differently: a product with one use becomes a fused
    # multiply-add, the same product with two uses does not. The scale and the
    # normalized coordinates must come from one evaluation; a residual that is
    # exactly zero in one copy and roundoff in the other would otherwise give
    # a unit norm.
    vector = jax.lax.optimization_barrier(vector)
    # Component magnitudes avoid overflowing complex abs before scaling.
    real = jnp.real(vector)
    # Eager JAX lowers weak scalars as parameters before NumPy promotion.
    zero = jnp.asarray(0, dtype=real.dtype)
    scale = jnp.max(jnp.abs(real), initial=zero)
    if jnp.iscomplexobj(vector):
        imaginary = jnp.imag(vector)
        scale = jnp.maximum(scale, jnp.max(jnp.abs(imaginary), initial=zero))
    if isinstance(inner, CollectiveInner):
        scale = inner.scale_all(scale)
        zero = jnp.asarray(zero, dtype=scale.dtype)
    scale = jax.lax.stop_gradient(scale)
    # A nonfinite coordinate must reach the inner product rather than being
    # hidden by division by infinity; zero similarly needs a safe divisor.
    one = jnp.asarray(1, dtype=scale.dtype)
    divisor = jnp.where((scale == zero) | ~jnp.isfinite(scale), one, scale)
    if jnp.iscomplexobj(vector):
        normalized = jax.lax.complex(real / divisor, imaginary / divisor)
    else:
        normalized = vector / divisor
    squared = jnp.real(
        jnp.vdot(normalized, normalized)
        if inner is None
        else inner(normalized, normalized)
    )
    zero = jnp.asarray(zero, dtype=squared.dtype)
    one = jnp.asarray(one, dtype=squared.dtype)
    squared = jnp.maximum(squared, zero)
    is_zero = squared == zero
    # Avoid sqrt's singular derivative at exact zero in both JVP and VJP.
    magnitude = jnp.where(is_zero, zero, jnp.sqrt(jnp.where(is_zero, one, squared)))
    return divisor * magnitude


def _safe_sqrt(value: Array, /) -> Array:
    """Square root of ``max(value, 0)`` with finite zero derivative at ``<= 0``."""
    zero = jnp.asarray(0.0, dtype=value.dtype)
    one = jnp.asarray(1.0, dtype=value.dtype)
    positive = value > zero
    clamped = jnp.where(jnp.isnan(value), value, zero)
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, one)), clamped)


def _safe_abs(value: Array, /) -> Array:
    """Elementwise magnitude ``|value|`` with finite zero derivative at zero."""
    zero_in = jnp.asarray(0, dtype=value.dtype)
    one_in = jnp.asarray(1, dtype=value.dtype)
    zero_out = jnp.asarray(0, dtype=value.real.dtype)
    nonzero = value != zero_in
    return jnp.where(nonzero, jnp.abs(jnp.where(nonzero, value, one_in)), zero_out)


def _l1_norm_floor(dtype: DTypeLike, /) -> Array:
    """Precision-appropriate positive denominator floor for L1 residual scaling."""
    real_dtype = jnp.empty((), dtype=dtype).real.dtype
    if real_dtype == jnp.dtype(jnp.float64):
        value = 1e-20
    elif real_dtype == jnp.dtype(jnp.float32):
        value = 1e-12
    else:
        value = 1e-6
    return jnp.asarray(value, dtype=real_dtype)


def coordinate_l1_norm(
    vector: Array,
    *,
    collective_sum: Callable[[Array], Array] | None = None,
) -> Array:
    """Compute the AD-safe coordinate L1 norm ``sum_i |vector_i|``."""
    total = jnp.sum(_safe_abs(vector), dtype=vector.real.dtype)
    if collective_sum is not None:
        total = collective_sum(total)
    return total


def l1_mean_shifted_norm_factor(
    action: Callable[[Array], Array],
    rhs: Array,
    initial_guess: Array,
    initial_residual: Array,
    *,
    collective_sum: Callable[[Array], Array] | None = None,
    global_size: int | None = None,
) -> Array:
    """Compute the shift-invariant L1 normalization factor with one operator action.

    For ``x_bar = mean(initial_guess) * 1`` and ``r_0 = rhs - A x_0``, uses the
    identity ``A x_0 - A x_bar = (rhs - A x_bar) - r_0`` to evaluate
    ``||A x_0 - A x_bar||_1 + ||rhs - A x_bar||_1 + floor`` without a second SpMV.
    """
    size = initial_guess.size if global_size is None else global_size
    if size == 0:
        mean_value = jnp.asarray(0, dtype=initial_guess.dtype)
    else:
        local_sum = jnp.sum(initial_guess, dtype=initial_guess.dtype)
        total_sum = local_sum if collective_sum is None else collective_sum(local_sum)
        mean_value = total_sum / jnp.asarray(size, dtype=initial_guess.dtype)
    x_bar = jnp.full_like(initial_guess, mean_value)
    a_xbar = action(x_bar)
    b_minus = rhs - a_xbar
    ax_minus = b_minus - initial_residual
    floor = _l1_norm_floor(rhs.real.dtype)
    return (
        coordinate_l1_norm(ax_minus, collective_sum=collective_sum)
        + coordinate_l1_norm(b_minus, collective_sum=collective_sum)
        + floor
    )


def residual_measure(
    scaling: ResidualScalingKind,
    residual: Array,
    *,
    inner: Callable[[Array, Array], Array] | None = None,
    norm_factor: Array | None = None,
    collective_sum: Callable[[Array], Array] | None = None,
) -> Array:
    """Compute the scalar residual convergence quantity for ``scaling``."""
    match scaling:
        case "rhs-norm" | "initial-residual":
            return scaled_norm(residual, inner)
        case "l1-mean-shifted":
            if norm_factor is None:
                raise ValueError("l1-mean-shifted residual measure requires norm_factor.")
            l1_norm = coordinate_l1_norm(residual, collective_sum=collective_sum)
            zero = jnp.asarray(0, dtype=l1_norm.dtype)
            one = jnp.asarray(1, dtype=l1_norm.dtype)
            valid_factor = jnp.isfinite(norm_factor) & (norm_factor > zero)
            safe_factor = jnp.where(valid_factor, norm_factor, one)
            nan = jnp.asarray(jnp.nan, dtype=l1_norm.dtype)
            return jnp.where(valid_factor, l1_norm / safe_factor, nan)
        case _:
            assert_never(scaling)


def convergence_threshold(
    scaling: ResidualScalingKind,
    *,
    atol: Array,
    rtol: Array,
    rhs_norm: Array,
    init_measure: Array,
    norm_factor: Array | None = None,
) -> Array:
    """Compute the scalar convergence threshold for ``scaling``."""
    match scaling:
        case "rhs-norm":
            return atol + rtol * rhs_norm
        case "initial-residual":
            return atol + rtol * init_measure
        case "l1-mean-shifted":
            threshold = jnp.maximum(atol, rtol * init_measure)
            if norm_factor is None:
                return threshold
            nan = jnp.asarray(jnp.nan, dtype=threshold.dtype)
            return jnp.where(jnp.isfinite(norm_factor), threshold, nan)
        case _:
            assert_never(scaling)
