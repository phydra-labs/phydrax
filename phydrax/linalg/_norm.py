#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import final

import jax
import jax.numpy as jnp
from jax import Array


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
