#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Reference execution-impact models with explicit manipulation diagnostics."""

from __future__ import annotations

from math import isfinite
from typing import final

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._strict import StrictModule
from ...dynamics._grid import TimeGrid
from ...linalg import HermitianSpectrum


def _validate_identifier(value: str, owner: str, /) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{owner} must be a non-empty string.")
    return value


def _validate_finite(value: float, owner: str, /) -> float:
    resolved = float(value)
    if not isfinite(resolved):
        raise ValueError(f"{owner} must be finite.")
    return resolved


def _validate_nonnegative(value: float, owner: str, /) -> float:
    resolved = _validate_finite(value, owner)
    if resolved < 0.0:
        raise ValueError(f"{owner} must be nonnegative.")
    return resolved


def _validate_positive(value: float, owner: str, /) -> float:
    resolved = _validate_finite(value, owner)
    if resolved <= 0.0:
        raise ValueError(f"{owner} must be positive.")
    return resolved


def _validate_host_or_traced(array: Array, invalid: Array, message: str, /) -> Array:
    if isinstance(invalid, jax_core.Tracer):
        return eqx.error_if(array, invalid, message)
    if bool(np.asarray(invalid)):
        raise ValueError(message)
    return array


def _validate_finite_vector(value: ArrayLike, owner: str, /) -> Array:
    array = jnp.asarray(value)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{owner} must be a nonempty rank-one vector.")
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{owner} must be real-valued.")
    array = array.astype(inexact_result_type(array))
    return _validate_host_or_traced(
        array,
        ~jnp.all(jnp.isfinite(array)),
        f"{owner} must be finite.",
    )


def _dynamic_finite_vector(value: ArrayLike, owner: str, /) -> Array:
    array = jnp.asarray(value)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{owner} must be a nonempty rank-one vector.")
    if jnp.issubdtype(array.dtype, jnp.complexfloating):
        raise TypeError(f"{owner} must be real-valued.")
    array = array.astype(inexact_result_type(array))
    return eqx.error_if(
        array,
        ~jnp.all(jnp.isfinite(array)),
        f"{owner} must be finite.",
    )


@final
class AlmgrenChrissModel(StrictModule):
    """Linear permanent and quadratic temporary impact liquidation reference."""

    volatility: float = eqx.field(static=True)
    risk_aversion: float = eqx.field(static=True)
    temporary_impact: float = eqx.field(static=True)
    permanent_impact: float = eqx.field(static=True)
    model_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        volatility: float,
        risk_aversion: float,
        temporary_impact: float,
        permanent_impact: float = 0.0,
        model_id: str,
    ) -> None:
        self.volatility = _validate_nonnegative(volatility, "volatility")
        self.risk_aversion = _validate_nonnegative(risk_aversion, "risk_aversion")
        self.temporary_impact = _validate_positive(temporary_impact, "temporary_impact")
        self.permanent_impact = _validate_nonnegative(
            permanent_impact, "permanent_impact"
        )
        self.model_id = _validate_identifier(model_id, "model_id")


@final
class AlmgrenChrissSchedule(StrictModule):
    """Analytic finite-grid inventory and rate schedule with cost decomposition."""

    time_grid: TimeGrid
    inventory: Array
    trading_rates: Array
    temporary_cost: Array
    permanent_cost: Array
    inventory_risk: Array
    objective: Array
    conservation_residual: Array
    model_id: str = eqx.field(static=True)
    method: str = eqx.field(static=True)


def solve_almgren_chriss_schedule(
    model: AlmgrenChrissModel,
    time_grid: TimeGrid,
    parent_quantity: ArrayLike,
    /,
) -> AlmgrenChrissSchedule:
    """Return the continuous-time AC optimum sampled on a supplied time grid."""

    if not isinstance(model, AlmgrenChrissModel):
        raise TypeError("model must be an AlmgrenChrissModel.")
    if not isinstance(time_grid, TimeGrid):
        raise TypeError("time_grid must be a TimeGrid.")
    quantity = jnp.asarray(parent_quantity)
    if quantity.shape != () or jnp.issubdtype(quantity.dtype, jnp.complexfloating):
        raise ValueError("parent_quantity must be a real scalar.")
    dtype = inexact_result_type(quantity, time_grid.times)
    quantity = quantity.astype(dtype)
    quantity = eqx.error_if(
        quantity,
        ~jnp.isfinite(quantity),
        "parent_quantity must be finite.",
    )
    elapsed = (time_grid.times - time_grid.times[0]).astype(dtype)
    horizon = (time_grid.times[-1] - time_grid.times[0]).astype(dtype)
    durations = time_grid.durations.astype(dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    kappa_squared = (
        model.risk_aversion * model.volatility * model.volatility / model.temporary_impact
    )
    linear_inventory = quantity * (one - elapsed / horizon)
    if kappa_squared <= 1.0e-14:
        inventory = linear_inventory
    else:
        kappa = jnp.sqrt(jnp.asarray(kappa_squared, dtype=dtype))
        # Overflow-free identity for sinh(kappa * (T - t)) / sinh(kappa * T):
        # exp(-kappa * t) * (-expm1(-2 * kappa * (T - t))) / (-expm1(-2 * kappa * T))
        numerator = -jnp.expm1(-two * kappa * (horizon - elapsed))
        denominator = -jnp.expm1(-two * kappa * horizon)
        inventory = quantity * jnp.exp(-kappa * elapsed) * (numerator / denominator)
    rates = (inventory[:-1] - inventory[1:]) / durations
    temp_impact = jnp.asarray(model.temporary_impact, dtype=dtype)
    perm_impact = jnp.asarray(model.permanent_impact, dtype=dtype)
    risk_var = jnp.asarray(
        model.risk_aversion * model.volatility * model.volatility, dtype=dtype
    )
    temporary_cost = temp_impact * jnp.sum(rates * rates * durations)
    permanent_cost = half * perm_impact * quantity * quantity
    inventory_risk = risk_var * jnp.sum(inventory[:-1] * inventory[:-1] * durations)
    conservation = jnp.abs(quantity - jnp.sum(rates * durations) - inventory[-1])
    return AlmgrenChrissSchedule(
        time_grid=time_grid,
        inventory=inventory,
        trading_rates=rates,
        temporary_cost=temporary_cost,
        permanent_cost=permanent_cost,
        inventory_risk=inventory_risk,
        objective=temporary_cost + permanent_cost + inventory_risk,
        conservation_residual=conservation,
        model_id=model.model_id,
        method="continuous-time-linear-impact-analytic-reference-on-supplied-grid",
    )


@final
class TransientPropagatorModel(StrictModule):
    """Causal sum-of-exponentials transient impact kernel."""

    weights: Array
    decay_rates: Array
    model_id: str = eqx.field(static=True)

    def __init__(
        self,
        weights: ArrayLike,
        decay_rates: ArrayLike,
        /,
        *,
        model_id: str,
    ) -> None:
        weights_array = _validate_finite_vector(weights, "weights")
        rates = _validate_finite_vector(decay_rates, "decay_rates")
        if weights_array.shape != rates.shape:
            raise ValueError("weights and decay_rates must have equal shape.")
        rates = _validate_host_or_traced(
            rates,
            jnp.any(rates <= jnp.asarray(0.0, dtype=rates.dtype)),
            "decay_rates must be strictly positive.",
        )
        self.weights = weights_array
        self.decay_rates = rates
        self.model_id = _validate_identifier(model_id, "model_id")

    @property
    def num_components(self) -> int:
        return self.weights.size

    def kernel(self, lag: ArrayLike, /) -> Array:
        lag_array = jnp.asarray(lag)
        if jnp.issubdtype(lag_array.dtype, jnp.complexfloating):
            raise TypeError("Transient kernel lags must be real-valued.")
        lag_array = lag_array.astype(inexact_result_type(lag_array))
        lag_array = eqx.error_if(
            lag_array,
            jnp.any(lag_array < jnp.asarray(0.0, dtype=lag_array.dtype)),
            "Transient kernel lags must be nonnegative.",
        )
        return jnp.sum(
            self.weights * jnp.exp(-lag_array[..., None] * self.decay_rates),
            axis=-1,
        )


@final
class ImpactManipulationEvidence(StrictModule):
    """Finite-grid positive-semidefinite kernel evidence only."""

    minimum_kernel_eigenvalue: Array
    symmetry_residual: Array
    threshold: Array
    finite: Array
    passed: Array
    model_id: str = eqx.field(static=True)
    scope: str = eqx.field(static=True)


def diagnose_transient_manipulation(
    model: TransientPropagatorModel,
    time_grid: TimeGrid,
    /,
    *,
    tolerance: float = 1.0e-10,
) -> ImpactManipulationEvidence:
    """Check the sampled symmetric cost kernel; no continuous-time claim is made."""

    if not isinstance(model, TransientPropagatorModel):
        raise TypeError("model must be a TransientPropagatorModel.")
    if not isinstance(time_grid, TimeGrid):
        raise TypeError("time_grid must be a TimeGrid.")
    threshold_value = _validate_nonnegative(tolerance, "tolerance")
    dtype = jnp.result_type(
        model.weights.dtype, model.decay_rates.dtype, time_grid.times.dtype
    )
    times = time_grid.times[:-1].astype(dtype)
    lags = jnp.abs(times[:, None] - times[None, :])
    kernel = jnp.sum(
        model.weights.astype(dtype)[None, None, :]
        * jnp.exp(-lags[:, :, None] * model.decay_rates.astype(dtype)[None, None, :]),
        axis=-1,
    )
    duration = time_grid.durations.astype(dtype)
    weighted = duration[:, None] * kernel * duration[None, :]
    symmetry = jnp.max(jnp.abs(weighted - weighted.T))
    finite = jnp.all(jnp.isfinite(weighted))
    symmetric = jnp.asarray(0.5, dtype=dtype) * (weighted + weighted.T)
    minimum = HermitianSpectrum(symmetric).minimum_eigenvalue
    threshold = jnp.asarray(threshold_value, dtype=dtype)
    passed = finite & (symmetry <= threshold) & (minimum >= -threshold)
    return ImpactManipulationEvidence(
        minimum_kernel_eigenvalue=minimum,
        symmetry_residual=symmetry,
        threshold=threshold,
        finite=finite,
        passed=passed,
        model_id=model.model_id,
        scope="supplied-grid-symmetric-quadratic-cost-kernel-only",
    )


@final
class TransientImpactPath(StrictModule):
    """Causal component states and aggregate impact for supplied signed rates."""

    time_grid: TimeGrid
    component_states: Array
    impact: Array
    trading_rates: Array
    model_id: str = eqx.field(static=True)


def transient_impact_path(
    model: TransientPropagatorModel,
    time_grid: TimeGrid,
    trading_rates: ArrayLike,
    /,
) -> TransientImpactPath:
    """Propagate exponential memory using only past interval flow."""

    if not isinstance(model, TransientPropagatorModel):
        raise TypeError("model must be a TransientPropagatorModel.")
    if not isinstance(time_grid, TimeGrid):
        raise TypeError("time_grid must be a TimeGrid.")
    rates = _dynamic_finite_vector(trading_rates, "trading_rates")
    if rates.shape != (time_grid.num_steps,):
        raise ValueError(f"trading_rates must have shape ({time_grid.num_steps},).")
    state_dtype = jnp.result_type(
        model.weights.dtype,
        model.decay_rates.dtype,
        rates.dtype,
        time_grid.durations.dtype,
    )
    weights = model.weights.astype(state_dtype)
    decay_rates = model.decay_rates.astype(state_dtype)
    durations = time_grid.durations.astype(state_dtype)
    rates_cast = rates.astype(state_dtype)
    initial_state = jnp.zeros_like(weights)

    def _step(state: Array, step_data: tuple[Array, Array]) -> tuple[Array, Array]:
        rate, duration = step_data
        decay = jnp.exp(-decay_rates * duration)
        signed_quantity = rate * duration
        next_state = decay * (state + weights * signed_quantity)
        return next_state, next_state

    _, evolved = jax.lax.scan(_step, initial_state, (rates_cast, durations))
    components = jnp.concatenate((initial_state[None, :], evolved), axis=0)
    return TransientImpactPath(
        time_grid=time_grid,
        component_states=components,
        impact=jnp.sum(components, axis=-1),
        trading_rates=rates,
        model_id=model.model_id,
    )


@final
class ObizhaevaWangModel(StrictModule):
    """One-level block-book displacement reference without venue simulation."""

    depth: float = eqx.field(static=True)
    resilience: float = eqx.field(static=True)
    maximum_trade_quantity: float = eqx.field(static=True)
    model_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        depth: float,
        resilience: float,
        maximum_trade_quantity: float,
        model_id: str,
    ) -> None:
        self.depth = _validate_positive(depth, "depth")
        self.resilience = _validate_positive(resilience, "resilience")
        self.maximum_trade_quantity = _validate_positive(
            maximum_trade_quantity, "maximum_trade_quantity"
        )
        self.model_id = _validate_identifier(model_id, "model_id")


@final
class ObizhaevaWangPath(StrictModule):
    """Pre/post-trade displacement and resilience recovery decomposition."""

    time_grid: TimeGrid
    signed_quantities: Array
    pre_trade_displacement: Array
    post_trade_displacement: Array
    recovered_displacement: Array
    execution_cost: Array
    model_id: str = eqx.field(static=True)


def obizhaeva_wang_path(
    model: ObizhaevaWangModel,
    time_grid: TimeGrid,
    signed_quantities: ArrayLike,
    /,
) -> ObizhaevaWangPath:
    """Evaluate causal block-book displacement for supplied interval quantities."""

    if not isinstance(model, ObizhaevaWangModel):
        raise TypeError("model must be an ObizhaevaWangModel.")
    if not isinstance(time_grid, TimeGrid):
        raise TypeError("time_grid must be a TimeGrid.")
    quantities = _dynamic_finite_vector(signed_quantities, "signed_quantities")
    if quantities.shape != (time_grid.num_steps,):
        raise ValueError(f"signed_quantities must have shape ({time_grid.num_steps},).")
    state_dtype = jnp.result_type(quantities.dtype, time_grid.durations.dtype)
    max_qty = jnp.asarray(model.maximum_trade_quantity, dtype=quantities.dtype)
    quantities = eqx.error_if(
        quantities,
        jnp.any(jnp.abs(quantities) > max_qty),
        "signed_quantities exceed the declared block-book consumption bound.",
    )
    quantities_cast = quantities.astype(state_dtype)
    durations = time_grid.durations.astype(state_dtype)
    depth = jnp.asarray(model.depth, dtype=state_dtype)
    resilience = jnp.asarray(model.resilience, dtype=state_dtype)
    half = jnp.asarray(0.5, dtype=state_dtype)
    zero = jnp.asarray(0.0, dtype=state_dtype)

    def _step(
        carry: tuple[Array, Array], step_data: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array], tuple[Array, Array, Array]]:
        displacement, total_cost = carry
        quantity, duration = step_data
        post = displacement + quantity / depth
        next_cost = total_cost + quantity * (displacement + half * quantity / depth)
        next_displacement = post * jnp.exp(-resilience * duration)
        recovered = post - next_displacement
        return (next_displacement, next_cost), (displacement, post, recovered)

    (_, total_cost), (before, after, recovered) = jax.lax.scan(
        _step, (zero, zero), (quantities_cast, durations)
    )
    return ObizhaevaWangPath(
        time_grid=time_grid,
        signed_quantities=quantities,
        pre_trade_displacement=before,
        post_trade_displacement=after,
        recovered_displacement=recovered,
        execution_cost=total_cost,
        model_id=model.model_id,
    )


__all__ = [
    "AlmgrenChrissModel",
    "AlmgrenChrissSchedule",
    "ImpactManipulationEvidence",
    "ObizhaevaWangModel",
    "ObizhaevaWangPath",
    "TransientImpactPath",
    "TransientPropagatorModel",
    "diagnose_transient_manipulation",
    "obizhaeva_wang_path",
    "solve_almgren_chriss_schedule",
    "transient_impact_path",
]
