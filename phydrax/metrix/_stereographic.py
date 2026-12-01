#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import comb, factorial
from typing import final

import equinox as eqx
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ._manifold import (
    _array_with_trailing_shape,
    _same_shape,
    AbstractGeodesicManifold,
)


_DISTANCE_SERIES = tuple(comb(2 * n, n) / (4**n * (2 * n + 1)) for n in range(15))
_COS_SERIES = tuple((-1) ** n / factorial(2 * n) for n in range(8))
_SINC_SERIES = tuple((-1) ** n / factorial(2 * n + 1) for n in range(8))


def _require_real(value: Array, name: str, /) -> None:
    if not (
        jnp.issubdtype(value.dtype, jnp.floating)
        or jnp.issubdtype(value.dtype, jnp.integer)
    ):
        raise TypeError(f"{name} must have real numeric dtype.")


def _dot(left: Array, right: Array, /) -> Array:
    return jnp.sum(left * right, axis=-1, keepdims=True)


def _series(argument: Array, coefficients: tuple[float, ...], /) -> Array:
    result = jnp.asarray(coefficients[-1], dtype=argument.dtype)
    for index in range(len(coefficients) - 2, -1, -1):
        result = coefficients[index] + argument * result
    return result


def _finite(value: Array, name: str, /) -> Array:
    return eqx.error_if(value, jnp.any(~jnp.isfinite(value)), f"{name} is not finite.")


def _distance_ratio(argument: Array, complement: Array, /) -> Array:
    # asin(sqrt(q))/sqrt(q) and asinh(sqrt(-q))/sqrt(-q) are the same
    # analytic series at q=0. Cutoffs balance truncation and division error
    # in the first two derivatives, not just error in the primal ratio.
    wide = argument.dtype == jnp.float64
    cutoff = 0.0625 if wide else 0.125
    near = jnp.abs(argument) <= cutoff
    small = jnp.where(near, argument, 0.0)
    coefficients = _DISTANCE_SERIES if wide else _DISTANCE_SERIES[:9]
    positive = argument > cutoff
    sine = jnp.sqrt(jnp.where(positive, argument, 1.0))
    cosine = jnp.sqrt(jnp.where(positive, complement, 1.0))
    sinh = jnp.sqrt(jnp.where(argument < -cutoff, -argument, 1.0))
    return jnp.where(
        near,
        _series(small, coefficients),
        jnp.where(positive, jnp.arctan2(sine, cosine) / sine, jnp.arcsinh(sinh) / sinh),
    )


def _exp_ratios(argument: Array, /) -> tuple[Array, Array]:
    # Return homogeneous (cos, sinc), using (1, tanhc) on the far negative
    # branch. Their quotient is unchanged and neither term overflows there.
    wide = argument.dtype == jnp.float64
    cutoff = 0.0625 if wide else 0.125
    near = jnp.abs(argument) <= cutoff
    small = jnp.where(near, argument, 0.0)
    positive = argument > cutoff
    angle = jnp.sqrt(jnp.where(positive, argument, 1.0))
    hyperbolic_angle = jnp.sqrt(jnp.where(argument < -cutoff, -argument, 1.0))
    cosine = jnp.where(
        near,
        _series(small, _COS_SERIES if wide else _COS_SERIES[:5]),
        jnp.where(positive, jnp.cos(angle), 1.0),
    )
    sinc = jnp.where(
        near,
        _series(small, _SINC_SERIES if wide else _SINC_SERIES[:5]),
        jnp.where(
            positive,
            jnp.sin(angle) / angle,
            jnp.tanh(hyperbolic_angle) / hyperbolic_angle,
        ),
    )
    return cosine, sinc


def _half_angle_complement(
    x: Array, y: Array, a: Array, b: Array, argument: Array, c: Array, /
) -> Array:
    # Near the spherical cut locus, 1 - q would subtract nearly equal terms.
    # Use ||embed(x) + embed(y)||² / 4 on the unit-radius sphere instead.
    near_cut = argument > 0.5
    inv_a = 1.0 / jnp.where(near_cut, a, 1.0)
    inv_b = 1.0 / jnp.where(near_cut, b, 1.0)
    center = jnp.where(near_cut, x, 0.0) * inv_a + jnp.where(near_cut, y, 0.0) * inv_b
    height = inv_a + inv_b - 1.0
    return jnp.where(near_cut, _dot(c * center, center) + height**2, 1.0 - argument)


def _check_exp_path(x: Array, u: Array, argument: Array, c: Array, /) -> Array:
    # A positive-curvature geodesic meets the missing pole iff its plane
    # contains the radial line. For a radial direction the first pole is at
    # t = atan2(1, sqrt(c) * <x, u/||u||>), where t is the half angle.
    positive = argument > 0.0
    angle = jnp.sqrt(jnp.where(positive, argument, 1.0))
    root_c = jnp.sqrt(jnp.where(c > 0.0, c, 1.0))
    radial_x = root_c * jnp.where(positive, x, 0.0)
    direction = (root_c * jnp.where(positive, u, 0.0)) / angle
    eps = jnp.finfo(x.dtype).eps
    rho = _dot(radial_x, direction)
    transverse = radial_x - direction * rho
    radial = _dot(transverse, transverse) <= (8.0 * eps) ** 2 * _dot(radial_x, radial_x)
    first_pole = jnp.arctan2(jnp.ones_like(rho), rho)
    return eqx.error_if(
        argument,
        jnp.any(positive & radial & (angle >= first_pole - 8.0 * eps)),
        "The stereographic exponential path reaches the missing pole.",
    )


def _require_connecting_arc(x: Array, y: Array, complement: Array, c: Array, /) -> Array:
    eps = jnp.finfo(x.dtype).eps
    complement = eqx.error_if(
        complement,
        jnp.any((c > 0.0) & (complement <= (8.0 * eps) ** 2)),
        "The stereographic geodesic is unresolved at the spherical cut locus.",
    )
    # Two opposite radial points with c*<x,y> < -1 have a shorter arc
    # through the missing pole. That arc is not a chart geodesic.
    root_c = jnp.sqrt(jnp.where(c > 0.0, c, 1.0))
    radial_x = root_c * jnp.where(c > 0.0, x, 0.0)
    radial_y = root_c * jnp.where(c > 0.0, y, 0.0)
    dot = _dot(radial_x, radial_y)
    opposed = dot < -1.0
    residual = jnp.where(opposed, radial_y, 0.0) - radial_x * (
        jnp.where(opposed, dot, 0.0) / jnp.where(opposed, _dot(radial_x, radial_x), 1.0)
    )
    radial = _dot(residual, residual) <= (8.0 * eps) ** 2 * _dot(radial_y, radial_y)
    return eqx.error_if(
        complement,
        jnp.any(opposed & radial),
        "The shortest stereographic geodesic passes through the missing pole.",
    )


@final
class StereographicSpaceForm(AbstractGeodesicManifold):
    """Signed sectional curvature in the fixed, origin-normalized chart.

    The metric is ``I / (1 + curvature * ||x||² / 4)²``. The real scalar
    curvature is a dynamic leaf; the dimension and chart gauge are static.
    Leading axes describe independent factors of the same space form.
    """

    curvature: Array
    dimension: int = eqx.field(static=True)
    point_shape: tuple[int, ...] = eqx.field(static=True)
    manifold_id: str = eqx.field(static=True)
    retraction_method: str = eqx.field(static=True)
    transport_method: str = eqx.field(static=True)
    transport_is_isometric: bool = eqx.field(static=True)
    transport_is_parallel: bool = eqx.field(static=True)

    def __init__(self, dimension: int, /, *, curvature: ArrayLike = 0.0) -> None:
        if not isinstance(dimension, int) or isinstance(dimension, bool):
            raise TypeError("Stereographic dimension must be an integer.")
        if dimension < 1:
            raise ValueError("Stereographic dimension must be positive.")
        value = jnp.asarray(curvature)
        _require_real(value, "Stereographic curvature")
        if value.shape != ():
            raise ValueError("Stereographic curvature must be a scalar.")
        dtype = jnp.result_type(value.dtype, jnp.float32)
        self.curvature = _finite(
            jnp.asarray(value, dtype=dtype), "Stereographic curvature"
        )
        self.dimension = dimension
        self.point_shape = (dimension,)
        self.manifold_id = f"manifold:stereographic-space-form:origin-unit:{dimension}"
        self.retraction_method = "exponential"
        self.transport_method = "geodesic-parallel"
        self.transport_is_isometric = True
        self.transport_is_parallel = True

    def _point(self, value: ArrayLike, name: str, /) -> Array:
        point = _array_with_trailing_shape(value, self.point_shape, name)
        _require_real(point, name)
        return point

    def _coordinates(
        self, point: ArrayLike, /, *vectors: ArrayLike
    ) -> tuple[Array, Array, tuple[Array, ...]]:
        x = self._point(point, "Stereographic point")
        operands = tuple(self._point(item, "Stereographic operand") for item in vectors)
        for operand in operands:
            _same_shape(operand, x, "Stereographic operand")
        dtype = jnp.result_type(self.curvature, x, *operands, jnp.float32)
        c = self.curvature.astype(dtype) * 0.25
        return x.astype(dtype), c, tuple(item.astype(dtype) for item in operands)

    @staticmethod
    def _denominator(x: Array, c: Array, /) -> Array:
        return 1.0 + _dot(c * x, x)

    @staticmethod
    def _chart_margin(denominator: Array, /) -> float:
        return 8.0 * float(jnp.finfo(denominator.dtype).eps)

    def _chart_valid(self, x: Array, denominator: Array, /) -> Array:
        return (
            jnp.all(jnp.isfinite(x))
            & jnp.all(jnp.isfinite(denominator))
            & jnp.all(denominator > self._chart_margin(denominator))
        )

    def _conformal_denominator(self, x: Array, c: Array, /) -> Array:
        denominator = self._denominator(x, c)
        return eqx.error_if(
            denominator,
            ~self._chart_valid(x, denominator),
            "Stereographic point must be finite and resolved inside the chart; "
            "the negative-curvature ball boundary is excluded.",
        )

    def contains(self, point: ArrayLike, /) -> Array:
        x, c, _ = self._coordinates(point)
        return self._chart_valid(x, self._denominator(x, c))

    def constraint_residual(self, point: ArrayLike, /) -> Array:
        x, c, _ = self._coordinates(point)
        denominator = self._denominator(x, c)
        margin = self._chart_margin(denominator)
        defect = jnp.where(
            denominator > margin, 0.0, jnp.maximum(margin - denominator, margin)
        )
        return jnp.where(
            jnp.all(jnp.isfinite(x)) & jnp.all(jnp.isfinite(denominator)),
            jnp.max(defect, initial=0.0),
            jnp.inf,
        )

    def project_tangent(self, point: ArrayLike, ambient_vector: ArrayLike, /) -> Array:
        x, c, (vector,) = self._coordinates(point, ambient_vector)
        denominator = self._denominator(x, c)
        return eqx.error_if(
            vector,
            jnp.any(~jnp.isfinite(vector)) | ~self._chart_valid(x, denominator),
            "Stereographic tangent projection requires a finite in-chart point and vector.",
        )

    def egrad_to_rgrad(self, point: ArrayLike, ambient_cotangent: ArrayLike, /) -> Array:
        x, c, (cotangent,) = self._coordinates(point, ambient_cotangent)
        denominator = self._conformal_denominator(x, c)
        return _finite((cotangent * denominator) * denominator, "Stereographic gradient")

    def inner(
        self, point: ArrayLike, left_tangent: ArrayLike, right_tangent: ArrayLike, /
    ) -> Array:
        x, c, (left, right) = self._coordinates(point, left_tangent, right_tangent)
        denominator = self._conformal_denominator(x, c)
        return _finite(
            jnp.sum(_dot(left / denominator, right / denominator)),
            "Stereographic inner product",
        )

    def exp(self, point: ArrayLike, tangent: ArrayLike, /) -> Array:
        x, c, (step,) = self._coordinates(point, tangent)
        a = self._conformal_denominator(x, c)
        u = step / a
        argument = _finite(_dot(c * u, u), "Stereographic exponential argument")
        argument = _check_exp_path(x, u, argument, c)
        cosine, sinc = _exp_ratios(argument)
        b = sinc * u
        b_squared = argument * sinc**2
        # Homogeneous form of the translated geodesic. Keeping cos and sinc
        # separate lets nonradial geodesics cross half angle pi/2 without a
        # fictitious tangent singularity.
        shift = cosine * b - b_squared * x
        dot = _dot(c * x, b)
        radial = _dot(c * x, x)
        sphere_den = cosine**2 - 2.0 * cosine * dot + radial * b_squared
        # On the ball this sum of nonnegative terms remains reliable when
        # translation nearly cancels. Reject a saturated hyperbolic step.
        ball_step_den = cosine**2 + b_squared
        ball_shift = jnp.where(c < 0.0, cosine * x + b, 0.0)
        ball_den = a * ball_step_den - _dot(c * ball_shift, ball_shift)
        denominator = jnp.where(c < 0.0, ball_den, sphere_den)
        margin = self._chart_margin(denominator)
        sphere_scale = (
            cosine**2 + jnp.abs(2.0 * cosine * dot) + jnp.abs(radial * b_squared)
        )
        denominator = eqx.error_if(
            denominator,
            jnp.any(~jnp.isfinite(denominator) | (denominator <= 0.0))
            | jnp.any((c < 0.0) & (ball_step_den <= margin))
            | jnp.any(
                (c > 0.0)
                & ((denominator <= margin * sphere_scale) | (argument >= 1.0 / margin))
            ),
            "Stereographic exponential is unresolved near the ball boundary, "
            "pole, or at this phase.",
        )
        endpoint = x + a * shift / denominator
        endpoint_den = self._denominator(endpoint, c)
        return eqx.error_if(
            endpoint,
            jnp.any(~jnp.isfinite(endpoint))
            | jnp.any(~jnp.isfinite(endpoint_den) | (endpoint_den <= margin)),
            "Stereographic exponential endpoint is outside the resolved chart.",
        )

    def retract(self, point: ArrayLike, tangent_step: ArrayLike, /) -> Array:
        return self.exp(point, tangent_step)

    def _separation(
        self, x: Array, y: Array, a: Array, b: Array, c: Array, /
    ) -> tuple[Array, Array, Array, Array]:
        delta = y - x
        scaled = (delta / jnp.sqrt(a)) / jnp.sqrt(b)
        length_squared = _dot(scaled, scaled)
        argument = _finite(c * length_squared, "Stereographic endpoint argument")
        complement = _half_angle_complement(x, y, a, b, argument, c)
        return delta, length_squared, argument, complement

    def log(self, point: ArrayLike, destination: ArrayLike, /) -> Array:
        x, c, (y,) = self._coordinates(point, destination)
        a = self._conformal_denominator(x, c)
        b = self._conformal_denominator(y, c)
        delta, _, argument, complement = self._separation(x, y, a, b, c)
        complement = _require_connecting_arc(x, y, complement, c)
        ratio = _distance_ratio(argument, complement)
        step = (delta / b + argument * x) * (a * ratio / jnp.sqrt(complement))
        return _finite(step, "Stereographic logarithm")

    def squared_distance(self, left: ArrayLike, right: ArrayLike, /) -> Array:
        """Squared space-form distance, smooth at coincidence and through flatness."""
        x, c, (y,) = self._coordinates(left, right)
        a = self._conformal_denominator(x, c)
        b = self._conformal_denominator(y, c)
        delta, length_squared, argument, complement = self._separation(x, y, a, b, c)
        ratio = _distance_ratio(argument, complement)
        distances = length_squared * ratio**2
        result = jnp.sum(distances)
        return eqx.error_if(
            result,
            ~jnp.isfinite(result)
            | jnp.any((distances == 0.0) & jnp.any(delta != 0.0, axis=-1, keepdims=True)),
            "Stereographic squared distance is not representable.",
        )

    def distance(self, left: ArrayLike, right: ArrayLike, /) -> Array:
        """Space-form distance, finite but not differentiable at spherical antipodes."""
        return jnp.sqrt(self.squared_distance(left, right))

    def transport(
        self,
        point: ArrayLike,
        tangent_step: ArrayLike,
        destination: ArrayLike,
        tangent: ArrayLike,
        /,
    ) -> Array:
        """Parallel transport along the unique admitted shortest endpoint arc."""
        x, c, (step, y, vector) = self._coordinates(
            point, tangent_step, destination, tangent
        )
        a = self._conformal_denominator(x, c)
        b = self._conformal_denominator(y, c)
        delta, _, _, complement = self._separation(x, y, a, b, c)
        complement = _require_connecting_arc(x, y, complement, c)
        vector = eqx.error_if(
            vector,
            jnp.any(~jnp.isfinite(step)) | jnp.any(~jnp.isfinite(vector)),
            "Stereographic transport requires finite tangents.",
        )
        # The endpoint gyration is a rotation in span(x,y). With W the
        # normalized skew wedge of x and y, it is I + 2*(t W + W²)/h.
        root_a, root_b = jnp.sqrt(a), jnp.sqrt(b)
        u, v = x / root_a, delta / root_b
        t = (1.0 / root_a) / root_b + _dot(c * u, y / root_b)

        def wedge(w: Array, /) -> Array:
            return v * _dot(c * u, w) - u * _dot(c * v, w)

        first = wedge(vector)
        rotated = vector + 2.0 * (t * first + wedge(first)) / complement
        return _finite((rotated / a) * b, "Stereographic parallel transport")


__all__ = ["StereographicSpaceForm"]
