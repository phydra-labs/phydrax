#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""SVI/eSSVI volatility surfaces and static-arbitrage evidence."""

from __future__ import annotations

from collections.abc import Sequence
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax._interpolation import linear_interpolate

from ..._strict import StrictModule
from ...typing import checked


def _scalar(value: ArrayLike, name: str, /) -> Array:
    array = jnp.asarray(value, dtype=jnp.float64)
    if array.shape != ():
        raise ValueError(f"{name} must be scalar.")
    return eqx.error_if(array, ~jnp.isfinite(array), f"{name} must be finite.")


def _ordered(value: ArrayLike, name: str, /, *, positive: bool = False) -> Array:
    array = jnp.asarray(value, dtype=jnp.float64)
    if array.ndim != 1 or array.size < 1:
        raise ValueError(f"{name} must be a non-empty vector.")
    invalid = jnp.any(~jnp.isfinite(array))
    if array.size > 1:
        invalid = invalid | jnp.any(jnp.diff(array) <= 0.0)
    if positive:
        invalid = invalid | jnp.any(array <= 0.0)
    return eqx.error_if(array, invalid, f"{name} must be finite and strictly increasing.")


@final
class SVIParameters(StrictModule):
    """Raw-SVI total-variance parameters with non-negative global minimum."""

    level: Array
    slope: Array
    correlation: Array
    center: Array
    width: Array

    def __init__(
        self,
        level: ArrayLike,
        slope: ArrayLike,
        correlation: ArrayLike,
        center: ArrayLike,
        width: ArrayLike,
        /,
    ) -> None:
        level, slope, correlation, center, width = tuple(
            _scalar(value, name)
            for value, name in zip(
                (level, slope, correlation, center, width),
                ("level", "slope", "correlation", "center", "width"),
                strict=True,
            )
        )
        slope = eqx.error_if(slope, slope <= 0.0, "SVI slope must be strictly positive.")
        correlation = eqx.error_if(
            correlation,
            jnp.abs(correlation) >= 1.0,
            "SVI correlation must lie strictly in (-1, 1).",
        )
        width = eqx.error_if(width, width <= 0.0, "SVI width must be strictly positive.")
        minimum = level + slope * width * jnp.sqrt(1.0 - correlation**2)
        level = eqx.error_if(
            level,
            minimum < 0.0,
            "SVI global minimum total variance must be non-negative.",
        )
        self.level, self.slope, self.correlation, self.center, self.width = (
            level,
            slope,
            correlation,
            center,
            width,
        )

    def total_variance(self, log_moneyness: ArrayLike, /) -> Array:
        k = jnp.asarray(log_moneyness, dtype=jnp.float64)
        shifted = k - self.center
        return self.level + self.slope * (
            self.correlation * shifted + jnp.sqrt(shifted**2 + self.width**2)
        )

    def first_derivative(self, log_moneyness: ArrayLike, /) -> Array:
        shifted = jnp.asarray(log_moneyness, dtype=jnp.float64) - self.center
        return self.slope * (
            self.correlation + shifted / jnp.sqrt(shifted**2 + self.width**2)
        )

    def second_derivative(self, log_moneyness: ArrayLike, /) -> Array:
        shifted = jnp.asarray(log_moneyness, dtype=jnp.float64) - self.center
        return self.slope * self.width**2 / (shifted**2 + self.width**2) ** 1.5


@final
class SVISlice(StrictModule):
    expiry: Array
    parameters: SVIParameters

    @checked
    def __init__(self, expiry: ArrayLike, parameters: SVIParameters, /) -> None:
        expiry_ = _scalar(expiry, "expiry")
        self.expiry = eqx.error_if(
            expiry_, expiry_ <= 0.0, "SVI expiry must be positive."
        )
        self.parameters = parameters

    def total_variance(self, log_moneyness: ArrayLike, /) -> Array:
        return self.parameters.total_variance(log_moneyness)

    def implied_volatility(self, log_moneyness: ArrayLike, /) -> Array:
        return jnp.sqrt(self.total_variance(log_moneyness) / self.expiry)


@final
class SVISurface(StrictModule):
    slices: tuple[SVISlice, ...]
    expiries: Array
    slice_count: int = eqx.field(static=True)

    def __init__(self, slices: Sequence[SVISlice], /) -> None:
        slices_ = tuple(slices)
        if not slices_ or any(not isinstance(value, SVISlice) for value in slices_):
            raise TypeError("slices must contain at least one SVISlice.")
        ordered = tuple(sorted(slices_, key=lambda value: float(value.expiry)))
        expiries = jnp.stack(tuple(value.expiry for value in ordered))
        expiries = eqx.error_if(
            expiries,
            jnp.any(jnp.diff(expiries) <= 0.0),
            "SVI slice expiries must be unique.",
        )
        self.slices, self.expiries, self.slice_count = ordered, expiries, len(ordered)

    def total_variance(self, expiry: ArrayLike, log_moneyness: ArrayLike, /) -> Array:
        expiry_, k = jnp.broadcast_arrays(
            jnp.asarray(expiry, dtype=jnp.float64),
            jnp.asarray(log_moneyness, dtype=jnp.float64),
        )
        stacked = jnp.stack(
            tuple(value.total_variance(k) for value in self.slices), axis=0
        )
        below = expiry_ < self.expiries[0]
        scaled_first = (jnp.maximum(expiry_, 0.0) / self.expiries[0]) * stacked[0]
        if self.slice_count == 1:
            return jnp.where(below, scaled_first, stacked[0])
        upper = jnp.clip(
            jnp.searchsorted(self.expiries, expiry_, side="right"),
            1,
            self.slice_count - 1,
        )
        lower = jnp.maximum(upper - 1, 0)
        raw_weight = (expiry_ - self.expiries[lower]) / (
            self.expiries[upper] - self.expiries[lower]
        )
        weight = jnp.where(
            below,
            0.0,
            jnp.where(expiry_ > self.expiries[-1], 1.0, raw_weight),
        )
        lower_value = jnp.take_along_axis(stacked, lower[None, ...], axis=0)[0]
        upper_value = jnp.take_along_axis(stacked, upper[None, ...], axis=0)[0]
        interpolated = (1.0 - weight) * lower_value + weight * upper_value
        return jnp.where(below, scaled_first, interpolated)

    def implied_volatility(self, expiry: ArrayLike, log_moneyness: ArrayLike, /) -> Array:
        expiry_ = jnp.asarray(expiry, dtype=jnp.float64)
        expiry_ = eqx.error_if(
            expiry_,
            jnp.any(~jnp.isfinite(expiry_)) | jnp.any(expiry_ <= 0.0),
            "expiry must be finite and positive.",
        )
        return jnp.sqrt(self.total_variance(expiry_, log_moneyness) / expiry_)


@final
class ESSVISurface(StrictModule):
    """Extended SSVI surface with monotone ATM variance and sufficient bounds."""

    expiries: Array
    atm_total_variances: Array
    correlations: Array
    eta: Array
    gamma: Array
    expiry_count: int = eqx.field(static=True)

    def __init__(
        self,
        expiries: ArrayLike,
        atm_total_variances: ArrayLike,
        correlations: ArrayLike,
        eta: ArrayLike,
        gamma: ArrayLike,
        /,
    ) -> None:
        expiries_ = _ordered(expiries, "expiries", positive=True)
        theta = jnp.asarray(atm_total_variances, dtype=jnp.float64)
        rho = jnp.asarray(correlations, dtype=jnp.float64)
        if theta.shape != expiries_.shape or rho.shape != expiries_.shape:
            raise ValueError(
                "ATM total variance and correlations must align with expiries."
            )
        theta = eqx.error_if(
            theta,
            jnp.any(~jnp.isfinite(theta))
            | jnp.any(theta <= 0.0)
            | jnp.any(jnp.diff(theta) < 0.0),
            "ATM total variance must be positive, finite and nondecreasing.",
        )
        rho = eqx.error_if(
            rho,
            jnp.any(~jnp.isfinite(rho)) | jnp.any(jnp.abs(rho) >= 1.0),
            "eSSVI correlations must lie strictly in (-1, 1).",
        )
        eta_ = _scalar(eta, "eta")
        eta_ = eqx.error_if(eta_, eta_ <= 0.0, "eta must be positive.")
        gamma_ = _scalar(gamma, "gamma")
        gamma_ = eqx.error_if(
            gamma_, (gamma_ < 0.0) | (gamma_ > 1.0), "gamma must lie in [0, 1]."
        )
        phi = eta_ / (theta**gamma_ * (1.0 + theta) ** (1.0 - gamma_))
        psi = theta * phi
        eta_ = eqx.error_if(
            eta_,
            jnp.any(psi * (1.0 + jnp.abs(rho)) >= 4.0)
            | jnp.any(psi * phi * (1.0 + jnp.abs(rho)) > 4.0),
            "eSSVI parameters violate sufficient butterfly-arbitrage bounds.",
        )
        # Hendriks-Martini (2019) Theorem 3.1 calendar no-arbitrage condition on slices:
        # psi_i * (1 +/- rho_i) must be nondecreasing across expiries (with phi_i nonincreasing).
        if expiries_.size > 1:
            calendar_violation = (
                jnp.any(jnp.diff(psi * (1.0 + rho)) < -1.0e-12)
                | jnp.any(jnp.diff(psi * (1.0 - rho)) < -1.0e-12)
                | jnp.any(jnp.diff(phi) > 1.0e-12)
            )
            eta_ = eqx.error_if(
                eta_,
                calendar_violation,
                "eSSVI parameters violate Hendriks-Martini calendar no-arbitrage conditions.",
            )
        self.expiries, self.atm_total_variances, self.correlations = expiries_, theta, rho
        self.eta, self.gamma, self.expiry_count = eta_, gamma_, expiries_.size

    def _theta_rho(self, expiry: ArrayLike) -> tuple[Array, Array]:
        expiry_ = jnp.asarray(expiry, dtype=jnp.float64)
        expiry_ = eqx.error_if(
            expiry_,
            jnp.any(~jnp.isfinite(expiry_)) | jnp.any(expiry_ <= 0.0),
            "expiry must be finite and positive.",
        )
        theta_ext = linear_interpolate(
            self.expiries, self.atm_total_variances, expiry_, bounds="extrapolate"
        ).values
        rho_ext = linear_interpolate(
            self.expiries, self.correlations, expiry_, bounds="extrapolate"
        ).values
        below = expiry_ < self.expiries[0]
        above = expiry_ > self.expiries[-1]
        theta = jnp.where(
            below,
            self.atm_total_variances[0],
            jnp.where(above, self.atm_total_variances[-1], theta_ext),
        )
        rho = jnp.where(
            below,
            self.correlations[0],
            jnp.where(above, self.correlations[-1], rho_ext),
        )
        return theta, rho

    def total_variance(self, expiry: ArrayLike, log_moneyness: ArrayLike, /) -> Array:
        expiry_ = jnp.asarray(expiry, dtype=jnp.float64)
        theta, rho = self._theta_rho(expiry_)
        k = jnp.asarray(log_moneyness, dtype=jnp.float64)
        expiry_, theta, rho, k = jnp.broadcast_arrays(expiry_, theta, rho, k)
        phi = self.eta / (theta**self.gamma * (1.0 + theta) ** (1.0 - self.gamma))
        raw = (
            0.5
            * theta
            * (1.0 + rho * phi * k + jnp.sqrt((phi * k + rho) ** 2 + 1.0 - rho**2))
        )
        below = expiry_ < self.expiries[0]
        return jnp.where(below, (expiry_ / self.expiries[0]) * raw, raw)

    def implied_volatility(self, expiry: ArrayLike, log_moneyness: ArrayLike, /) -> Array:
        expiry_ = jnp.asarray(expiry, dtype=jnp.float64)
        return jnp.sqrt(self.total_variance(expiry_, log_moneyness) / expiry_)


@final
class VolatilityObservationSet(StrictModule):
    expiries: Array
    log_moneyness: Array
    implied_volatilities: Array
    weights: Array
    valid: Array
    observation_count: int = eqx.field(static=True)

    def __init__(
        self,
        expiries: ArrayLike,
        log_moneyness: ArrayLike,
        implied_volatilities: ArrayLike,
        /,
        *,
        weights: ArrayLike | None = None,
        valid: ArrayLike | None = None,
    ) -> None:
        expiries_, k, volatility = tuple(
            jnp.asarray(value, dtype=jnp.float64)
            for value in (expiries, log_moneyness, implied_volatilities)
        )
        if (
            expiries_.ndim != 1
            or expiries_.size < 5
            or k.shape != expiries_.shape
            or volatility.shape != expiries_.shape
        ):
            raise ValueError(
                "volatility observations must be aligned vectors with at least five entries."
            )
        mask = (
            jnp.ones_like(expiries_, dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        weight = (
            jnp.ones_like(expiries_)
            if weights is None
            else jnp.asarray(weights, dtype=jnp.float64)
        )
        if mask.shape != expiries_.shape or weight.shape != expiries_.shape:
            raise ValueError("weights and valid must align with observations.")
        expiries_ = eqx.error_if(
            expiries_,
            jnp.any(mask & (~jnp.isfinite(expiries_) | (expiries_ <= 0.0)))
            | jnp.any(~mask & (expiries_ != 0.0)),
            "active expiries must be finite/positive and inactive expiries zero.",
        )
        k = eqx.error_if(
            k,
            jnp.any(mask & ~jnp.isfinite(k)) | jnp.any(~mask & (k != 0.0)),
            "active log-moneyness must be finite and inactive values zero.",
        )
        volatility = eqx.error_if(
            volatility,
            jnp.any(mask & (~jnp.isfinite(volatility) | (volatility <= 0.0)))
            | jnp.any(~mask & (volatility != 0.0)),
            "active implied volatility must be finite/positive and inactive values zero.",
        )
        weight = eqx.error_if(
            weight,
            jnp.any(mask & (~jnp.isfinite(weight) | (weight <= 0.0)))
            | jnp.any(~mask & (weight != 0.0)),
            "active weights must be finite/positive and inactive values zero.",
        )
        self.expiries, self.log_moneyness, self.implied_volatilities = (
            expiries_,
            k,
            volatility,
        )
        self.weights, self.valid, self.observation_count = (
            weight,
            mask,
            expiries_.size,
        )

    @property
    def total_variances(self) -> Array:
        return self.implied_volatilities**2 * self.expiries


@final
class SurfaceArbitrageEvidence(StrictModule):
    minimum_total_variance: Array
    minimum_density_factor: Array
    minimum_calendar_increment: Array
    maximum_wing_slope: Array
    butterfly_free: Array
    calendar_free: Array
    wing_admissible: Array
    finite: Array
    valid: Array


def _surface_values(
    surface: SVISlice | SVISurface | ESSVISurface, expiry: ArrayLike, k: ArrayLike
) -> Array:
    if isinstance(surface, SVISlice):
        return surface.total_variance(k)
    return surface.total_variance(expiry, k)


def evaluate_surface_arbitrage(
    surface: SVISlice | SVISurface | ESSVISurface,
    /,
    *,
    log_moneyness_grid: ArrayLike | None = None,
) -> SurfaceArbitrageEvidence:
    if not isinstance(surface, (SVISlice, SVISurface, ESSVISurface)):
        raise TypeError("surface must be an SVI/eSSVI surface record.")
    k = (
        jnp.linspace(-5.0, 5.0, 401)
        if log_moneyness_grid is None
        else _ordered(log_moneyness_grid, "log_moneyness_grid")
    )
    expiries = surface.expiry[None] if isinstance(surface, SVISlice) else surface.expiries

    def one_slice(expiry: Array) -> tuple[Array, Array, Array]:
        function = lambda point: _surface_values(surface, expiry, point)
        w = jax.vmap(function)(k)
        first = jax.vmap(jax.grad(function))(k)
        second = jax.vmap(jax.grad(jax.grad(function)))(k)
        safe_w = jnp.maximum(w, jnp.finfo(w.dtype).eps)
        density = (
            (1.0 - k * first / (2.0 * safe_w)) ** 2
            - 0.25 * first**2 * (1.0 / safe_w + 0.25)
            + 0.5 * second
        )
        return w, density, first

    variances, densities, slopes = jax.vmap(one_slice)(expiries)
    calendar = jnp.diff(variances, axis=0)
    minimum_calendar = jnp.min(calendar) if expiries.size > 1 else jnp.asarray(jnp.inf)
    minimum_variance = jnp.min(variances)
    minimum_density = jnp.min(densities)
    maximum_wing = jnp.max(jnp.abs(jnp.stack((slopes[:, 0], slopes[:, -1]), axis=0)))
    finite = (
        jnp.all(jnp.isfinite(variances))
        & jnp.all(jnp.isfinite(densities))
        & jnp.all(jnp.isfinite(slopes))
    )
    butterfly = minimum_density >= -1.0e-8
    calendar_free = minimum_calendar >= -1.0e-8
    wing = maximum_wing <= 2.0 + 1.0e-8
    return SurfaceArbitrageEvidence(
        minimum_variance,
        minimum_density,
        minimum_calendar,
        maximum_wing,
        butterfly,
        calendar_free,
        wing,
        finite,
        finite & (minimum_variance >= 0.0) & butterfly & calendar_free & wing,
    )


__all__ = [
    "ESSVISurface",
    "SVIParameters",
    "SVISlice",
    "SVISurface",
    "SurfaceArbitrageEvidence",
    "VolatilityObservationSet",
    "evaluate_surface_arbitrage",
]
