#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""One-dimensional boundary-layer and two-sided structured grid stretching plans."""

from __future__ import annotations

import abc
import math
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState


def _require_count(count: int, owner: str, /) -> int:
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"{owner} count must be an integer.")
    if count < 2:
        raise ValueError(f"{owner} requires count >= 2.")
    return count


def _require_real_scalar(value: float, name: str, /) -> float:
    if (
        isinstance(value, bool)
        or isinstance(value, (complex, np.complexfloating))
        or not isinstance(value, (int, float, np.integer, np.floating))
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite.")
    return scalar


def _geometric_unit_nodes_host(count: int, log_ratio: float, /) -> np.ndarray:
    indices = np.arange(count + 1, dtype=np.float64)
    if log_ratio == 0.0:
        values = indices / float(count)
    else:
        values = np.expm1(indices * log_ratio) / math.expm1(count * log_ratio)
    values[0] = 0.0
    values[-1] = 1.0
    return values


def _tanh_unit_nodes_host(count: int, beta: float, /) -> np.ndarray:
    xi = np.linspace(0.0, 1.0, count + 1, dtype=np.float64)
    two_beta = 2.0 * beta
    decay = np.exp(-two_beta * (1.0 - xi))
    values = (
        2.0
        * decay
        * (-np.expm1(-two_beta * xi))
        / ((-math.expm1(-two_beta)) * (1.0 + decay))
    )
    values[0] = 0.0
    values[-1] = 1.0
    return values


def _vinokur_u_hyperbolic_host(xi: np.ndarray, delta: float, /) -> np.ndarray:
    shifted = 2.0 * xi - 1.0
    decay = np.exp(-delta * np.maximum(0.0, -shifted))
    return (
        decay
        * (-np.expm1(-2.0 * delta * xi))
        / ((-math.expm1(-delta)) * (1.0 + np.exp(-delta * np.abs(shifted))))
    )


def _vinokur_u_trigonometric_host(xi: np.ndarray, delta: float, /) -> np.ndarray:
    half_delta = 0.5 * delta
    return np.sin(delta * xi) / (
        2.0 * math.sin(half_delta) * np.cos(half_delta * (2.0 * xi - 1.0))
    )


def _vinokur_unit_nodes_host(
    count: int,
    asymmetry: float,
    parameter: float,
    hyperbolic: bool,
    /,
) -> np.ndarray:
    xi = np.linspace(0.0, 1.0, count + 1, dtype=np.float64)
    if parameter == 0.0:
        u = xi
        one_minus_u = 1.0 - xi
    elif hyperbolic:
        u = _vinokur_u_hyperbolic_host(xi, parameter)
        one_minus_u = _vinokur_u_hyperbolic_host(1.0 - xi, parameter)
    else:
        u = _vinokur_u_trigonometric_host(xi, parameter)
        one_minus_u = _vinokur_u_trigonometric_host(1.0 - xi, parameter)
    values = u / (asymmetry * one_minus_u + u)
    values[0] = 0.0
    values[-1] = 1.0
    return values


def _require_strictly_increasing_nodes(
    unit_nodes: np.ndarray,
    length: float,
    owner: str,
    /,
) -> None:
    nodes = length * unit_nodes
    if not bool(np.all(np.isfinite(nodes))) or not bool(np.all(np.diff(nodes) > 0.0)):
        raise ValueError(
            f"{owner} parameters underflow float64 strictly increasing node resolution."
        )


def _solve_geometric_log_ratio(
    count: int, first_spacing: float, length: float, /
) -> float:
    """Solve ``expm1(count * x) / expm1(x) = length / first_spacing`` in log-ratio ``x``."""
    target = length / first_spacing
    count_f = float(count)
    if abs(target - count_f) <= 1.0e-14 * count_f:
        return 0.0

    def residual(log_r: float) -> float:
        if log_r == 0.0:
            return count_f - target
        return math.expm1(count_f * log_r) / math.expm1(log_r) - target

    max_log_r = 700.0 / count_f
    if target > count_f:
        low = 0.0
        high = min(1.0 / count_f, max_log_r)
        while high < max_log_r and residual(high) < 0.0:
            high = min(2.0 * high, max_log_r)
        if residual(high) < 0.0:
            raise ValueError("Geometric stretching ratio exceeds representable bounds.")
    else:
        high = 0.0
        low = -1.0 / count_f
        while residual(low) > 0.0:
            low *= 2.0
            if low < -700.0:
                raise ValueError(
                    "Geometric stretching ratio underflows representable bounds."
                )
    for _ in range(100):
        mid = 0.5 * (low + high)
        value = residual(mid)
        if abs(value) <= 1.0e-15 * target or (high - low) <= 1.0e-15 * max(1.0, abs(mid)):
            return mid
        if value < 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _solve_sinh_over_x(target: float, /) -> float:
    """Solve ``sinh(x) / x = target`` for ``target > 1``."""
    max_x = 700.0
    low = 0.0
    high = 1.0
    while high < max_x and math.sinh(high) / high < target:
        high = min(high * 2.0, max_x)
    if math.sinh(high) / high < target:
        raise ValueError("Vinokur stretching exceeds hyperbolic representable range.")
    for _ in range(100):
        mid = 0.5 * (low + high)
        value = 1.0 if mid == 0.0 else math.sinh(mid) / mid
        if abs(value - target) <= 1.0e-14 * target or (high - low) <= 1.0e-15 * max(
            1.0, mid
        ):
            return mid
        if value < target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _solve_sin_over_x(target: float, /) -> float:
    """Solve ``sin(x) / x = target`` for ``0 < target < 1`` on ``(0, pi)``."""
    low = 0.0
    high = math.pi
    for _ in range(100):
        mid = 0.5 * (low + high)
        value = 1.0 if mid == 0.0 else math.sin(mid) / mid
        if abs(value - target) <= 1.0e-14 * target or (high - low) <= 1.0e-15 * max(
            1.0, mid
        ):
            return mid
        if value > target:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


class AbstractStretchingPlan(StrictModule, NonTrainableState, abc.ABC):
    """Canonical monotonic one-dimensional node distribution on ``[0, length]``."""

    count: int = eqx.field(static=True)
    length: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @abc.abstractmethod
    def unit_nodes(self, /) -> Array:
        """Return ``count + 1`` strictly increasing coordinates on ``[0, 1]``."""
        raise NotImplementedError

    def nodes(self, /) -> Array:
        """Return ``count + 1`` strictly increasing coordinates on ``[0, length]``."""
        return self.length * self.unit_nodes()

    def widths(self, /) -> Array:
        """Return ``count`` positive interval widths summing to ``length``."""
        coordinates = self.nodes()
        return coordinates[1:] - coordinates[:-1]


@final
class GeometricStretchingPlan(AbstractStretchingPlan):
    """One-sided geometric progression matching exact first interval width."""

    first_spacing: float = eqx.field(static=True)
    growth_ratio: float = eqx.field(static=True)
    log_growth_ratio: float = eqx.field(static=True)

    def __init__(
        self,
        count: int,
        first_spacing: float,
        /,
        *,
        length: float = 1.0,
    ) -> None:
        count_ = _require_count(count, "GeometricStretchingPlan")
        spacing = _require_real_scalar(first_spacing, "first_spacing")
        span = _require_real_scalar(length, "length")
        if spacing <= 0.0 or span <= 0.0 or spacing >= span:
            raise ValueError(
                "GeometricStretchingPlan requires 0 < first_spacing < length."
            )
        log_ratio = _solve_geometric_log_ratio(count_, spacing, span)
        ratio = math.exp(log_ratio)
        _require_strictly_increasing_nodes(
            _geometric_unit_nodes_host(count_, log_ratio),
            span,
            "GeometricStretchingPlan",
        )
        self.count = count_
        self.length = span
        self.first_spacing = spacing
        self.growth_ratio = ratio
        self.log_growth_ratio = log_ratio
        self.plan_id = canonical_fingerprint(
            {
                "kind": "geometric-stretching",
                "count": count_,
                "first_spacing": spacing,
                "length": span,
            }
        )

    def unit_nodes(self, /) -> Array:
        indices = jnp.arange(self.count + 1, dtype=jnp.float64)
        if self.log_growth_ratio == 0.0:
            values = indices / jnp.asarray(float(self.count), dtype=jnp.float64)
        else:
            log_r = jnp.asarray(self.log_growth_ratio, dtype=jnp.float64)
            denom = jnp.asarray(
                math.expm1(float(self.count) * self.log_growth_ratio), dtype=jnp.float64
            )
            values = jnp.expm1(indices * log_r) / denom
        return values.at[0].set(0.0).at[-1].set(1.0)


@final
class TanhStretchingPlan(AbstractStretchingPlan):
    """One-sided hyperbolic-tangent boundary-layer clustering near zero."""

    beta: float = eqx.field(static=True)

    def __init__(
        self,
        count: int,
        beta: float,
        /,
        *,
        length: float = 1.0,
    ) -> None:
        count_ = _require_count(count, "TanhStretchingPlan")
        beta_ = _require_real_scalar(beta, "beta")
        span = _require_real_scalar(length, "length")
        if beta_ <= 0.0 or span <= 0.0:
            raise ValueError(
                "TanhStretchingPlan requires finite positive beta and length."
            )
        _require_strictly_increasing_nodes(
            _tanh_unit_nodes_host(count_, beta_),
            span,
            "TanhStretchingPlan",
        )
        self.count = count_
        self.length = span
        self.beta = beta_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "tanh-stretching",
                "count": count_,
                "beta": beta_,
                "length": span,
            }
        )

    def unit_nodes(self, /) -> Array:
        xi = jnp.linspace(0.0, 1.0, self.count + 1, dtype=jnp.float64)
        two_beta = jnp.asarray(2.0 * self.beta, dtype=jnp.float64)
        decay = jnp.exp(-two_beta * (1.0 - xi))
        denom_scale = jnp.asarray(-math.expm1(-2.0 * self.beta), dtype=jnp.float64)
        values = (
            2.0 * decay * (-jnp.expm1(-two_beta * xi)) / (denom_scale * (1.0 + decay))
        )
        return values.at[0].set(0.0).at[-1].set(1.0)


@final
class VinokurStretchingPlan(AbstractStretchingPlan):
    """Two-sided Vinokur (1983) stretching matching both endpoint spacings."""

    start_spacing: float = eqx.field(static=True)
    end_spacing: float = eqx.field(static=True)
    asymmetry: float = eqx.field(static=True)
    parameter: float = eqx.field(static=True)
    hyperbolic: bool = eqx.field(static=True)

    def __init__(
        self,
        count: int,
        start_spacing: float,
        end_spacing: float,
        /,
        *,
        length: float = 1.0,
    ) -> None:
        count_ = _require_count(count, "VinokurStretchingPlan")
        ds0 = _require_real_scalar(start_spacing, "start_spacing")
        ds1 = _require_real_scalar(end_spacing, "end_spacing")
        span = _require_real_scalar(length, "length")
        if ds0 <= 0.0 or ds1 <= 0.0 or span <= 0.0 or (ds0 + ds1) >= span:
            raise ValueError(
                "VinokurStretchingPlan requires positive endpoint spacings summing below length."
            )
        s0 = span / (float(count_) * ds0)
        s1 = span / (float(count_) * ds1)
        asymmetry = math.sqrt(s0 / s1)
        product = math.sqrt(s0 * s1)
        if abs(product - 1.0) <= 1.0e-12:
            hyperbolic = True
            parameter = 0.0
        elif product > 1.0:
            hyperbolic = True
            parameter = _solve_sinh_over_x(product)
        else:
            hyperbolic = False
            parameter = _solve_sin_over_x(product)
        _require_strictly_increasing_nodes(
            _vinokur_unit_nodes_host(count_, asymmetry, parameter, hyperbolic),
            span,
            "VinokurStretchingPlan",
        )
        self.count = count_
        self.length = span
        self.start_spacing = ds0
        self.end_spacing = ds1
        self.asymmetry = asymmetry
        self.parameter = parameter
        self.hyperbolic = hyperbolic
        self.plan_id = canonical_fingerprint(
            {
                "kind": "vinokur-stretching",
                "count": count_,
                "start_spacing": ds0,
                "end_spacing": ds1,
                "length": span,
            }
        )

    def unit_nodes(self, /) -> Array:
        xi = jnp.linspace(0.0, 1.0, self.count + 1, dtype=jnp.float64)
        if self.parameter == 0.0:
            u = xi
            one_minus_u = 1.0 - xi
        elif self.hyperbolic:
            delta = jnp.asarray(self.parameter, dtype=jnp.float64)
            denom = jnp.asarray(-math.expm1(-self.parameter), dtype=jnp.float64)

            def _u_hyp(coord: Array) -> Array:
                shifted = 2.0 * coord - 1.0
                decay = jnp.exp(-delta * jnp.maximum(0.0, -shifted))
                return (
                    decay
                    * (-jnp.expm1(-2.0 * delta * coord))
                    / (denom * (1.0 + jnp.exp(-delta * jnp.abs(shifted))))
                )

            u = _u_hyp(xi)
            one_minus_u = _u_hyp(1.0 - xi)
        else:
            delta = jnp.asarray(self.parameter, dtype=jnp.float64)
            half_delta = jnp.asarray(0.5 * self.parameter, dtype=jnp.float64)
            two_sin = jnp.asarray(2.0 * math.sin(0.5 * self.parameter), dtype=jnp.float64)
            cos_term = jnp.cos(half_delta * (2.0 * xi - 1.0))
            u = jnp.sin(delta * xi) / (two_sin * cos_term)
            one_minus_u = jnp.sin(delta * (1.0 - xi)) / (two_sin * cos_term)
        a = jnp.asarray(self.asymmetry, dtype=jnp.float64)
        values = u / (a * one_minus_u + u)
        return values.at[0].set(0.0).at[-1].set(1.0)


__all__ = [
    "AbstractStretchingPlan",
    "GeometricStretchingPlan",
    "TanhStretchingPlan",
    "VinokurStretchingPlan",
]
