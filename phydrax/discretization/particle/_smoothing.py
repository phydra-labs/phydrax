#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
import math
import operator
from collections.abc import Mapping
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState


def _resolve_dimension(
    dimension: int,
    normalizations: Mapping[int, float],
    kernel_name: str,
    /,
) -> tuple[int, float]:
    if isinstance(dimension, bool):
        raise ValueError(f"{kernel_name} supports dimensions 1, 2, and 3.")
    dimension_ = operator.index(dimension)
    if dimension_ not in normalizations:
        raise ValueError(f"{kernel_name} supports dimensions 1, 2, and 3.")
    return dimension_, normalizations[dimension_]


class AbstractSPHSmoothingKernel(StrictModule, NonTrainableState):
    """Normalized compact radial kernel with q = distance / smoothing_length."""

    dimension: int = eqx.field(static=True)
    support_factor: float = eqx.field(static=True)
    normalization: float = eqx.field(static=True)
    regularity: str = eqx.field(static=True)
    kernel_id: str = eqx.field(static=True)

    @abc.abstractmethod
    def _profile(self, q: Array, /) -> Array:
        raise NotImplementedError

    @abc.abstractmethod
    def _profile_derivative(self, q: Array, /) -> Array:
        raise NotImplementedError

    @abc.abstractmethod
    def _profile_second_derivative(self, q: Array, /) -> Array:
        raise NotImplementedError

    def _profile_radial_slope(self, q: Array, /) -> Array:
        """Return regularized profile'(q) / q with exact limit profile''(0) at q = 0."""
        small = q <= jnp.sqrt(jnp.finfo(q.dtype).eps)
        safe_q = jnp.where(small, 1.0, q)
        return jnp.where(
            small,
            self._profile_second_derivative(jnp.zeros_like(q)),
            self._profile_derivative(q) / safe_q,
        )

    def _arguments(
        self, distance: ArrayLike, smoothing_length: ArrayLike, /
    ) -> tuple[Array, Array, Array]:
        distance_ = jnp.asarray(distance)
        if not jnp.issubdtype(distance_.dtype, jnp.inexact):
            distance_ = distance_.astype(jnp.float32)
        smoothing_ = jnp.asarray(smoothing_length, dtype=distance_.dtype)
        distance_ = eqx.error_if(
            distance_,
            jnp.any(~jnp.isfinite(distance_) | (distance_ < 0.0)),
            "SPH kernel distances must be finite and non-negative.",
        )
        smoothing_ = eqx.error_if(
            smoothing_,
            jnp.any(~jnp.isfinite(smoothing_) | (smoothing_ <= 0.0)),
            "SPH smoothing lengths must be finite and positive.",
        )
        return distance_, smoothing_, distance_ / smoothing_

    def value(self, distance: ArrayLike, smoothing_length: ArrayLike, /) -> Array:
        distance_, smoothing_, q = self._arguments(distance, smoothing_length)
        del distance_
        scale = (
            jnp.asarray(self.normalization, dtype=q.dtype) / smoothing_**self.dimension
        )
        return scale * self._profile(q)

    def radial_derivative(
        self, distance: ArrayLike, smoothing_length: ArrayLike, /
    ) -> Array:
        distance_, smoothing_, q = self._arguments(distance, smoothing_length)
        del distance_
        scale = jnp.asarray(self.normalization, dtype=q.dtype) / smoothing_ ** (
            self.dimension + 1
        )
        return scale * self._profile_derivative(q)

    def radial_second_derivative(
        self, distance: ArrayLike, smoothing_length: ArrayLike, /
    ) -> Array:
        distance_, smoothing_, q = self._arguments(distance, smoothing_length)
        del distance_
        scale = jnp.asarray(self.normalization, dtype=q.dtype) / smoothing_ ** (
            self.dimension + 2
        )
        return scale * self._profile_second_derivative(q)

    def regularized_radial_slope(
        self, distance: ArrayLike, smoothing_length: ArrayLike, /
    ) -> Array:
        """Return regularized W'(r) / r with finite limit W''(0) as r -> 0."""
        distance_, smoothing_, q = self._arguments(distance, smoothing_length)
        del distance_
        scale = jnp.asarray(self.normalization, dtype=q.dtype) / smoothing_ ** (
            self.dimension + 2
        )
        return scale * self._profile_radial_slope(q)

    def gradient(
        self,
        displacement: ArrayLike,
        distance: ArrayLike,
        smoothing_length: ArrayLike,
        /,
    ) -> Array:
        displacement_ = jnp.asarray(displacement)
        distance_ = jnp.asarray(distance, dtype=displacement_.dtype)
        if displacement_.ndim < 1 or displacement_.shape[-1] != self.dimension:
            raise ValueError("SPH displacement must end in the kernel dimension.")
        if distance_.shape != displacement_.shape[:-1]:
            raise ValueError("SPH distances must match displacement leading axes.")
        derivative = self.radial_derivative(distance_, smoothing_length)
        positive = distance_ > 0.0
        safe_distance = jnp.where(positive, distance_, 1.0)
        direction = jnp.where(
            positive[..., None],
            displacement_ / safe_distance[..., None],
            0.0,
        )
        return derivative[..., None] * direction

    def hessian(
        self,
        displacement: ArrayLike,
        smoothing_length: ArrayLike,
        /,
    ) -> Array:
        """Evaluate analytical NaN-free kernel Hessian nabla^2 W(displacement, h)."""
        displacement_ = jnp.asarray(displacement)
        if not jnp.issubdtype(displacement_.dtype, jnp.inexact):
            displacement_ = displacement_.astype(jnp.float32)
        if displacement_.ndim < 1 or displacement_.shape[-1] != self.dimension:
            raise ValueError("SPH displacement must end in the kernel dimension.")
        smoothing_ = jnp.asarray(smoothing_length, dtype=displacement_.dtype)
        displacement_ = eqx.error_if(
            displacement_,
            jnp.any(~jnp.isfinite(displacement_)),
            "SPH displacement vectors must be finite.",
        )
        smoothing_ = eqx.error_if(
            smoothing_,
            jnp.any(~jnp.isfinite(smoothing_) | (smoothing_ <= 0.0)),
            "SPH smoothing lengths must be finite and positive.",
        )
        dtype = displacement_.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        r_squared = jnp.sum(displacement_ * displacement_, axis=-1)
        positive = r_squared > zero
        safe_r_squared = jnp.where(positive, r_squared, one)
        distance = jnp.where(positive, jnp.sqrt(safe_r_squared), zero)
        q = distance / smoothing_
        slope = self._profile_radial_slope(q)
        second = self._profile_second_derivative(q)
        scale = jnp.asarray(self.normalization, dtype=dtype) / smoothing_ ** (
            self.dimension + 2
        )
        batch_ndim = displacement_.ndim - 1
        eye = jnp.eye(self.dimension, dtype=dtype).reshape(
            (1,) * batch_ndim + (self.dimension, self.dimension)
        )
        isotropic = (scale * slope)[..., None, None] * eye
        anisotropic_weight = scale * (second - slope)
        unit_outer = jnp.where(
            positive[..., None, None],
            (displacement_[..., :, None] * displacement_[..., None, :])
            / safe_r_squared[..., None, None],
            zero,
        )
        return isotropic + anisotropic_weight[..., None, None] * unit_outer

    def smoothing_length_derivative(
        self, distance: ArrayLike, smoothing_length: ArrayLike, /
    ) -> Array:
        distance_, smoothing_, q = self._arguments(distance, smoothing_length)
        del distance_
        profile = self._profile(q)
        derivative = self._profile_derivative(q)
        scale = jnp.asarray(self.normalization, dtype=q.dtype) / smoothing_ ** (
            self.dimension + 1
        )
        return scale * (-self.dimension * profile - q * derivative)

    def support_radius(self, smoothing_length: ArrayLike, /) -> Array:
        smoothing_ = jnp.asarray(smoothing_length)
        smoothing_ = eqx.error_if(
            smoothing_,
            jnp.any(~jnp.isfinite(smoothing_) | (smoothing_ <= 0.0)),
            "SPH smoothing lengths must be finite and positive.",
        )
        return self.support_factor * smoothing_


@final
class WendlandC2SPHKernel(AbstractSPHSmoothingKernel):
    """Wendland C2 kernel with compact support radius 2h."""

    def __init__(self, dimension: int, /) -> None:
        normalizations = {
            1: 3.0 / 4.0,
            2: 7.0 / (4.0 * np.pi),
            3: 21.0 / (16.0 * np.pi),
        }
        dimension_, normalization = _resolve_dimension(
            dimension, normalizations, "WendlandC2SPHKernel"
        )
        self.dimension = dimension_
        self.support_factor = 2.0
        self.normalization = normalization
        self.regularity = "C2"
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "wendland-c2-sph-kernel",
                "dimension": dimension_,
                "support_factor": 2.0,
                "normalization": normalization,
            }
        )

    def _profile(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        factor = jnp.maximum(1.0 - 0.5 * q, 0.0)
        return jnp.where(inside, factor**4 * (2.0 * q + 1.0), 0.0)

    def _profile_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        factor = jnp.maximum(1.0 - 0.5 * q, 0.0)
        return jnp.where(inside, -5.0 * q * factor**3, 0.0)

    def _profile_radial_slope(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        factor = jnp.maximum(1.0 - 0.5 * q, 0.0)
        return jnp.where(inside, -5.0 * factor**3, 0.0)

    def _profile_second_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        factor = jnp.maximum(1.0 - 0.5 * q, 0.0)
        return jnp.where(inside, -5.0 * factor**2 * (1.0 - 2.0 * q), 0.0)


@final
class WendlandC4SPHKernel(AbstractSPHSmoothingKernel):
    """Dehnen-Aly (2012) Wendland C4 kernel with compact support radius 2h."""

    def __init__(self, dimension: int, /) -> None:
        normalizations = {
            1: 3.0 / 4.0,
            2: 9.0 / (4.0 * np.pi),
            3: 495.0 / (256.0 * np.pi),
        }
        dimension_, normalization = _resolve_dimension(
            dimension, normalizations, "WendlandC4SPHKernel"
        )
        self.dimension = dimension_
        self.support_factor = 2.0
        self.normalization = normalization
        self.regularity = "C4"
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "wendland-c4-sph-kernel",
                "dimension": dimension_,
                "support_factor": 2.0,
                "normalization": normalization,
            }
        )

    def _profile(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        u = 0.5 * q
        factor = jnp.maximum(1.0 - u, 0.0)
        if self.dimension == 1:
            poly = 1.0 + 5.0 * u + 8.0 * u**2
            return jnp.where(inside, factor**5 * poly, 0.0)
        poly = 1.0 + 6.0 * u + (35.0 / 3.0) * u**2
        return jnp.where(inside, factor**6 * poly, 0.0)

    def _profile_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        u = 0.5 * q
        factor = jnp.maximum(1.0 - u, 0.0)
        if self.dimension == 1:
            return jnp.where(inside, -7.0 * u * (1.0 + 4.0 * u) * factor**4, 0.0)
        return jnp.where(inside, -(28.0 / 3.0) * u * (1.0 + 5.0 * u) * factor**5, 0.0)

    def _profile_radial_slope(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        u = 0.5 * q
        factor = jnp.maximum(1.0 - u, 0.0)
        if self.dimension == 1:
            return jnp.where(inside, -3.5 * (1.0 + 4.0 * u) * factor**4, 0.0)
        return jnp.where(inside, -(14.0 / 3.0) * (1.0 + 5.0 * u) * factor**5, 0.0)

    def _profile_second_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        u = 0.5 * q
        factor = jnp.maximum(1.0 - u, 0.0)
        if self.dimension == 1:
            return jnp.where(
                inside, -3.5 * (1.0 + 3.0 * u - 24.0 * u**2) * factor**3, 0.0
            )
        return jnp.where(
            inside,
            -(14.0 / 3.0) * (1.0 + 4.0 * u - 35.0 * u**2) * factor**4,
            0.0,
        )


@final
class WendlandC6SPHKernel(AbstractSPHSmoothingKernel):
    """Dehnen-Aly (2012) Wendland C6 kernel with compact support radius 2h."""

    def __init__(self, dimension: int, /) -> None:
        normalizations = {
            1: 55.0 / 64.0,
            2: 39.0 / (14.0 * np.pi),
            3: 1365.0 / (512.0 * np.pi),
        }
        dimension_, normalization = _resolve_dimension(
            dimension, normalizations, "WendlandC6SPHKernel"
        )
        self.dimension = dimension_
        self.support_factor = 2.0
        self.normalization = normalization
        self.regularity = "C6"
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "wendland-c6-sph-kernel",
                "dimension": dimension_,
                "support_factor": 2.0,
                "normalization": normalization,
            }
        )

    def _profile(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        u = 0.5 * q
        u2 = u * u
        factor = jnp.maximum(1.0 - u, 0.0)
        if self.dimension == 1:
            poly = 1.0 + 7.0 * u + 19.0 * u2 + 21.0 * u2 * u
            return jnp.where(inside, factor**7 * poly, 0.0)
        poly = 1.0 + 8.0 * u + 25.0 * u2 + 32.0 * u2 * u
        return jnp.where(inside, factor**8 * poly, 0.0)

    def _profile_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        u = 0.5 * q
        u2 = u * u
        factor = jnp.maximum(1.0 - u, 0.0)
        if self.dimension == 1:
            return jnp.where(
                inside, -3.0 * u * (3.0 + 18.0 * u + 35.0 * u2) * factor**6, 0.0
            )
        return jnp.where(inside, -11.0 * u * (1.0 + 7.0 * u + 16.0 * u2) * factor**7, 0.0)

    def _profile_radial_slope(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        u = 0.5 * q
        u2 = u * u
        factor = jnp.maximum(1.0 - u, 0.0)
        if self.dimension == 1:
            return jnp.where(inside, -1.5 * (3.0 + 18.0 * u + 35.0 * u2) * factor**6, 0.0)
        return jnp.where(inside, -5.5 * (1.0 + 7.0 * u + 16.0 * u2) * factor**7, 0.0)

    def _profile_second_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        u = 0.5 * q
        u2 = u * u
        factor = jnp.maximum(1.0 - u, 0.0)
        if self.dimension == 1:
            poly = 1.0 + 5.0 * u - 13.0 * u2 - 105.0 * u2 * u
            return jnp.where(inside, -4.5 * poly * factor**5, 0.0)
        poly = 1.0 + 6.0 * u - 15.0 * u2 - 160.0 * u2 * u
        return jnp.where(inside, -5.5 * poly * factor**6, 0.0)


@final
class CubicSplineSPHKernel(AbstractSPHSmoothingKernel):
    """Cubic B-spline SPH kernel with compact support radius 2h."""

    def __init__(self, dimension: int, /) -> None:
        normalizations = {
            1: 2.0 / 3.0,
            2: 10.0 / (7.0 * np.pi),
            3: 1.0 / np.pi,
        }
        dimension_, normalization = _resolve_dimension(
            dimension, normalizations, "CubicSplineSPHKernel"
        )
        self.dimension = dimension_
        self.support_factor = 2.0
        self.normalization = normalization
        self.regularity = "C2-piecewise"
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "cubic-spline-sph-kernel",
                "dimension": dimension_,
                "support_factor": 2.0,
                "normalization": normalization,
            }
        )

    def _profile(self, q: Array, /) -> Array:
        lower = 1.0 - 1.5 * q**2 + 0.75 * q**3
        upper = 0.25 * (2.0 - q) ** 3
        return jnp.where(
            (q >= 0.0) & (q < 1.0),
            lower,
            jnp.where((q >= 1.0) & (q < 2.0), upper, 0.0),
        )

    def _profile_derivative(self, q: Array, /) -> Array:
        lower = -3.0 * q + 2.25 * q**2
        upper = -0.75 * (2.0 - q) ** 2
        return jnp.where(
            (q >= 0.0) & (q < 1.0),
            lower,
            jnp.where((q >= 1.0) & (q < 2.0), upper, 0.0),
        )

    def _profile_radial_slope(self, q: Array, /) -> Array:
        upper_mask = (q >= 1.0) & (q < 2.0)
        safe_q = jnp.where(upper_mask, q, 1.0)
        lower = -3.0 + 2.25 * q
        upper = -0.75 * (2.0 - q) ** 2 / safe_q
        return jnp.where(
            (q >= 0.0) & (q < 1.0),
            lower,
            jnp.where(upper_mask, upper, 0.0),
        )

    def _profile_second_derivative(self, q: Array, /) -> Array:
        lower = -3.0 + 4.5 * q
        upper = 1.5 * (2.0 - q)
        return jnp.where(
            (q >= 0.0) & (q < 1.0),
            lower,
            jnp.where((q >= 1.0) & (q < 2.0), upper, 0.0),
        )


@final
class QuinticSplineSPHKernel(AbstractSPHSmoothingKernel):
    """Morris (1997) M6 quintic B-spline kernel with compact support radius 3h."""

    def __init__(self, dimension: int, /) -> None:
        normalizations = {
            1: 1.0 / 120.0,
            2: 7.0 / (478.0 * np.pi),
            3: 1.0 / (120.0 * np.pi),
        }
        dimension_, normalization = _resolve_dimension(
            dimension, normalizations, "QuinticSplineSPHKernel"
        )
        self.dimension = dimension_
        self.support_factor = 3.0
        self.normalization = normalization
        self.regularity = "C4-piecewise"
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "quintic-spline-sph-kernel",
                "dimension": dimension_,
                "support_factor": 3.0,
                "normalization": normalization,
            }
        )

    def _profile(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        t3 = jnp.maximum(3.0 - q, 0.0)
        t2 = jnp.maximum(2.0 - q, 0.0)
        t1 = jnp.maximum(1.0 - q, 0.0)
        return jnp.where(inside, t3**5 - 6.0 * t2**5 + 15.0 * t1**5, 0.0)

    def _profile_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        t3 = jnp.maximum(3.0 - q, 0.0)
        t2 = jnp.maximum(2.0 - q, 0.0)
        t1 = jnp.maximum(1.0 - q, 0.0)
        return jnp.where(inside, -5.0 * t3**4 + 30.0 * t2**4 - 75.0 * t1**4, 0.0)

    def _profile_radial_slope(self, q: Array, /) -> Array:
        lower_mask = (q >= 0.0) & (q < 1.0)
        upper_mask = (q >= 1.0) & (q < self.support_factor)
        safe_q = jnp.where(upper_mask, q, 1.0)
        lower = -120.0 + 120.0 * q**2 - 50.0 * q**3
        upper = self._profile_derivative(q) / safe_q
        return jnp.where(lower_mask, lower, jnp.where(upper_mask, upper, 0.0))

    def _profile_second_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        t3 = jnp.maximum(3.0 - q, 0.0)
        t2 = jnp.maximum(2.0 - q, 0.0)
        t1 = jnp.maximum(1.0 - q, 0.0)
        return jnp.where(inside, 20.0 * t3**3 - 120.0 * t2**3 + 300.0 * t1**3, 0.0)


@final
class B7SPHKernel(AbstractSPHSmoothingKernel):
    """Schoenberg M8 septic (7th-order) B-spline kernel with support radius 4h."""

    def __init__(self, dimension: int, /) -> None:
        normalizations = {
            1: 1.0 / 5040.0,
            2: 9.0 / (29740.0 * np.pi),
            3: 1.0 / (6720.0 * np.pi),
        }
        dimension_, normalization = _resolve_dimension(
            dimension, normalizations, "B7SPHKernel"
        )
        self.dimension = dimension_
        self.support_factor = 4.0
        self.normalization = normalization
        self.regularity = "C6-piecewise"
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "b7-sph-kernel",
                "dimension": dimension_,
                "support_factor": 4.0,
                "normalization": normalization,
            }
        )

    def _profile(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        t4 = jnp.maximum(4.0 - q, 0.0)
        t3 = jnp.maximum(3.0 - q, 0.0)
        t2 = jnp.maximum(2.0 - q, 0.0)
        t1 = jnp.maximum(1.0 - q, 0.0)
        return jnp.where(
            inside,
            t4**7 - 8.0 * t3**7 + 28.0 * t2**7 - 56.0 * t1**7,
            0.0,
        )

    def _profile_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        t4 = jnp.maximum(4.0 - q, 0.0)
        t3 = jnp.maximum(3.0 - q, 0.0)
        t2 = jnp.maximum(2.0 - q, 0.0)
        t1 = jnp.maximum(1.0 - q, 0.0)
        return jnp.where(
            inside,
            -7.0 * t4**6 + 56.0 * t3**6 - 196.0 * t2**6 + 392.0 * t1**6,
            0.0,
        )

    def _profile_radial_slope(self, q: Array, /) -> Array:
        lower_mask = (q >= 0.0) & (q < 1.0)
        upper_mask = (q >= 1.0) & (q < self.support_factor)
        safe_q = jnp.where(upper_mask, q, 1.0)
        q2 = q * q
        lower = -3360.0 + 2240.0 * q2 - 840.0 * q2 * q2 + 245.0 * q2 * q2 * q
        upper = self._profile_derivative(q) / safe_q
        return jnp.where(lower_mask, lower, jnp.where(upper_mask, upper, 0.0))

    def _profile_second_derivative(self, q: Array, /) -> Array:
        inside = (q >= 0.0) & (q < self.support_factor)
        t4 = jnp.maximum(4.0 - q, 0.0)
        t3 = jnp.maximum(3.0 - q, 0.0)
        t2 = jnp.maximum(2.0 - q, 0.0)
        t1 = jnp.maximum(1.0 - q, 0.0)
        return jnp.where(
            inside,
            42.0 * t4**5 - 336.0 * t3**5 + 1176.0 * t2**5 - 2352.0 * t1**5,
            0.0,
        )


@final
class CohesionSPHKernel(AbstractSPHSmoothingKernel):
    """Normalized Akinci et al. (2013) surface-tension cohesion kernel (support 2h)."""

    def __init__(self, dimension: int, /) -> None:
        normalizations = {
            1: 1120.0 / 13.0,
            2: 8960.0 / (209.0 * np.pi),
            3: 1344.0 / (79.0 * np.pi),
        }
        dimension_, normalization = _resolve_dimension(
            dimension, normalizations, "CohesionSPHKernel"
        )
        self.dimension = dimension_
        self.support_factor = 2.0
        self.normalization = normalization
        self.regularity = "C1-piecewise"
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "cohesion-sph-kernel",
                "dimension": dimension_,
                "support_factor": 2.0,
                "normalization": normalization,
            }
        )

    def _profile(self, q: Array, /) -> Array:
        u = 0.5 * q
        base = ((1.0 - u) * u) ** 3
        lower = 2.0 * base - 1.0 / 64.0
        return jnp.where(
            (q >= 0.0) & (q < 1.0),
            lower,
            jnp.where((q >= 1.0) & (q < self.support_factor), base, 0.0),
        )

    def _profile_derivative(self, q: Array, /) -> Array:
        u = 0.5 * q
        # d/du [(1 - u)^3 u^3] = 3 u^2 (1 - u)^2 (1 - 2u); du/dq = 1/2.
        base_du = 3.0 * (u * (1.0 - u)) ** 2 * (1.0 - 2.0 * u)
        return jnp.where(
            (q >= 0.0) & (q < 1.0),
            base_du,
            jnp.where((q >= 1.0) & (q < self.support_factor), 0.5 * base_du, 0.0),
        )

    def _profile_radial_slope(self, q: Array, /) -> Array:
        u = 0.5 * q
        base_slope = 1.5 * u * (1.0 - u) ** 2 * (1.0 - 2.0 * u)
        return jnp.where(
            (q >= 0.0) & (q < 1.0),
            base_slope,
            jnp.where((q >= 1.0) & (q < self.support_factor), 0.5 * base_slope, 0.0),
        )

    def _profile_second_derivative(self, q: Array, /) -> Array:
        u = 0.5 * q
        # d^2/du^2 [(1 - u)^3 u^3] = 6 u (1 - u) (1 - 5u + 5u^2); (du/dq)^2 = 1/4.
        base_d2 = 3.0 * u * (1.0 - u) * (1.0 - 5.0 * u + 5.0 * u**2)
        return jnp.where(
            (q >= 0.0) & (q < 1.0),
            base_d2,
            jnp.where((q >= 1.0) & (q < self.support_factor), 0.5 * base_d2, 0.0),
        )


@final
class AdhesionSPHKernel(AbstractSPHSmoothingKernel):
    """Normalized Akinci et al. (2013) wall adhesion kernel (support 2h)."""

    def __init__(self, dimension: int, /) -> None:
        beta_five_fourths = math.gamma(1.25) ** 2 / math.gamma(2.5)
        normalizations = {
            1: 1.0 / (2.0 * beta_five_fourths),
            2: 1.0 / (3.0 * np.pi * beta_five_fourths),
            3: 7.0 / (65.0 * np.pi * beta_five_fourths),
        }
        dimension_, normalization = _resolve_dimension(
            dimension, normalizations, "AdhesionSPHKernel"
        )
        self.dimension = dimension_
        self.support_factor = 2.0
        self.normalization = normalization
        self.regularity = "C0-compact"
        self.kernel_id = canonical_fingerprint(
            {
                "kind": "adhesion-sph-kernel",
                "dimension": dimension_,
                "support_factor": 2.0,
                "normalization": normalization,
            }
        )

    def _profile(self, q: Array, /) -> Array:
        inside = (q > 1.0) & (q < self.support_factor)
        u = 0.5 * q
        inner = 2.0 * (1.0 - u) * (2.0 * u - 1.0)
        safe_inner = jnp.where(inside, inner, 1.0)
        return jnp.where(inside, safe_inner**0.25, 0.0)

    def _profile_derivative(self, q: Array, /) -> Array:
        inside = (q > 1.0) & (q < self.support_factor)
        u = 0.5 * q
        inner = 2.0 * (1.0 - u) * (2.0 * u - 1.0)
        safe_inner = jnp.where(inside, inner, 1.0)
        return jnp.where(
            inside,
            0.25 * (3.0 - 4.0 * u) * safe_inner ** (-0.75),
            0.0,
        )

    def _profile_radial_slope(self, q: Array, /) -> Array:
        inside = (q > 1.0) & (q < self.support_factor)
        safe_q = jnp.where(inside, q, 1.0)
        return jnp.where(inside, self._profile_derivative(q) / safe_q, 0.0)

    def _profile_second_derivative(self, q: Array, /) -> Array:
        inside = (q > 1.0) & (q < self.support_factor)
        u = 0.5 * q
        inner = 2.0 * (1.0 - u) * (2.0 * u - 1.0)
        safe_inner = jnp.where(inside, inner, 1.0)
        return jnp.where(
            inside,
            -0.5 * safe_inner ** (-0.75)
            - 0.1875 * (3.0 - 4.0 * u) ** 2 * safe_inner ** (-1.75),
            0.0,
        )


__all__ = [
    "AbstractSPHSmoothingKernel",
    "AdhesionSPHKernel",
    "B7SPHKernel",
    "CohesionSPHKernel",
    "CubicSplineSPHKernel",
    "QuinticSplineSPHKernel",
    "WendlandC2SPHKernel",
    "WendlandC4SPHKernel",
    "WendlandC6SPHKernel",
]
