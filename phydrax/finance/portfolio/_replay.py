#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import assert_never, final

import equinox as eqx
import jax
import jax.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._strict import StrictModule
from ..core import AssetReference, Currency
from ..risk._measures import (
    _entropic_risk_from_radius,
    _validate_confidence,
    cvar_atoms,
    expected_shortfall,
    spectral_risk,
)
from ._ledger import LedgerTrade, PortfolioLedger
from ._objectives import (
    BlackLittermanObjective,
    CVaRObjective,
    DrawdownRiskObjective,
    EVaRObjective,
    FiniteScenarioKellyObjective,
    KLDivergenceRobustObjective,
    MeanVarianceObjective,
    SpectralRiskObjective,
    TrackingErrorObjective,
    WassersteinDROObjective,
)
from ._problem import PortfolioProblem


def _validate_host_or_traced(array: Array, invalid: Array, message: str, /) -> Array:
    if isinstance(invalid, jax_core.Tracer):
        return eqx.error_if(array, invalid, message)
    if bool(np.asarray(invalid)):
        raise ValueError(message)
    return array


def _validate_array(
    value: ArrayLike,
    name: str,
    /,
    *,
    ndim: int,
    allow_empty: bool = False,
) -> Array:
    result = jnp.asarray(value)
    if result.ndim != ndim or (not allow_empty and 0 in result.shape):
        qualifier = "" if allow_empty else "non-empty "
        raise ValueError(f"{name} must be a {qualifier}rank-{ndim} array.")
    if not (
        jnp.issubdtype(result.dtype, jnp.floating)
        or jnp.issubdtype(result.dtype, jnp.integer)
    ):
        raise TypeError(f"{name} must be real-valued.")
    if not jnp.issubdtype(result.dtype, jnp.floating):
        result = result.astype(jnp.result_type(result.dtype, jnp.float32))
    return _validate_host_or_traced(
        result,
        ~jnp.all(jnp.isfinite(result)),
        f"{name} must be finite.",
    )


@final
class PortfolioReplayMarket(StrictModule):
    """Fixed-shape realized market and financing inputs for independent replay."""

    prices: Array
    fx_to_base: Array
    funding_rates: Array
    cash_borrow_rates: Array
    asset_borrow_rates: Array
    transaction_cost_rates: Array
    benchmark_returns: Array | None
    assets: tuple[AssetReference, ...] = eqx.field(static=True)
    currencies: tuple[Currency, ...] = eqx.field(static=True)
    asset_currency_index: tuple[int, ...] = eqx.field(static=True)
    base_currency_index: int = eqx.field(static=True)

    def __init__(
        self,
        assets: tuple[AssetReference, ...],
        currencies: tuple[Currency, ...],
        prices: ArrayLike,
        fx_to_base: ArrayLike,
        funding_rates: ArrayLike,
        cash_borrow_rates: ArrayLike,
        asset_borrow_rates: ArrayLike,
        transaction_cost_rates: ArrayLike,
        /,
        *,
        base_currency: Currency,
        benchmark_returns: ArrayLike | None = None,
    ) -> None:
        assets_ = tuple(assets)
        currencies_ = tuple(currencies)
        if not assets_ or any(not isinstance(item, AssetReference) for item in assets_):
            raise TypeError("assets must be a non-empty tuple of AssetReference values.")
        if not currencies_ or any(not isinstance(item, Currency) for item in currencies_):
            raise TypeError("currencies must be a non-empty tuple of Currency values.")
        asset_ids = tuple(item.asset_id for item in assets_)
        currency_ids = tuple(item.currency_id for item in currencies_)
        if len(set(asset_ids)) != len(asset_ids) or len(set(currency_ids)) != len(
            currency_ids
        ):
            raise ValueError("Replay assets and currencies must have unique identities.")
        if (
            not isinstance(base_currency, Currency)
            or base_currency.currency_id not in currency_ids
        ):
            raise ValueError("base_currency must be present in currencies.")
        prices_ = _validate_array(prices, "prices", ndim=2)
        dtype = prices_.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        fx = _validate_array(fx_to_base, "fx_to_base", ndim=2).astype(dtype)
        times, asset_count = prices_.shape
        currency_count = len(currencies_)
        if asset_count != len(assets_) or fx.shape != (times, currency_count):
            raise ValueError("Price and FX axes must match assets, currencies, and time.")
        prices_ = _validate_host_or_traced(
            prices_,
            jnp.any(prices_ <= zero),
            "Prices and FX rates must be strictly positive.",
        )
        fx = _validate_host_or_traced(
            fx,
            jnp.any(fx <= zero),
            "Prices and FX rates must be strictly positive.",
        )
        rate_shape_cash = (max(times - 1, 0), currency_count)
        rate_shape_asset = (max(times - 1, 0), asset_count)
        funding = _validate_array(
            funding_rates, "funding_rates", ndim=2, allow_empty=True
        ).astype(dtype)
        cash_borrow = _validate_array(
            cash_borrow_rates, "cash_borrow_rates", ndim=2, allow_empty=True
        ).astype(dtype)
        asset_borrow = _validate_array(
            asset_borrow_rates, "asset_borrow_rates", ndim=2, allow_empty=True
        ).astype(dtype)
        costs = _validate_array(
            transaction_cost_rates, "transaction_cost_rates", ndim=2
        ).astype(dtype)
        if funding.shape != rate_shape_cash or cash_borrow.shape != rate_shape_cash:
            raise ValueError(f"Cash-rate inputs must both have shape {rate_shape_cash}.")
        if asset_borrow.shape != rate_shape_asset:
            raise ValueError(f"asset_borrow_rates must have shape {rate_shape_asset}.")
        if costs.shape != prices_.shape:
            raise ValueError("transaction_cost_rates must match prices.")
        funding = _validate_host_or_traced(
            funding, jnp.any(funding < zero), "Replay rates must be non-negative."
        )
        cash_borrow = _validate_host_or_traced(
            cash_borrow, jnp.any(cash_borrow < zero), "Replay rates must be non-negative."
        )
        asset_borrow = _validate_host_or_traced(
            asset_borrow,
            jnp.any(asset_borrow < zero),
            "Replay rates must be non-negative.",
        )
        costs = _validate_host_or_traced(
            costs, jnp.any(costs < zero), "Replay rates must be non-negative."
        )
        base_index = currency_ids.index(base_currency.currency_id)
        tolerance = jnp.asarray(64.0 * jnp.finfo(dtype).eps, dtype=dtype)
        fx = _validate_host_or_traced(
            fx,
            jnp.max(jnp.abs(fx[:, base_index] - one)) > tolerance,
            "The base-currency FX series must equal one.",
        )
        asset_currency = tuple(
            currency_ids.index(asset.currency.currency_id)
            if asset.currency.currency_id in currency_ids
            else -1
            for asset in assets_
        )
        if any(index < 0 for index in asset_currency):
            raise ValueError("Every asset currency must be present in currencies.")
        benchmark = (
            None
            if benchmark_returns is None
            else _validate_array(
                benchmark_returns, "benchmark_returns", ndim=1, allow_empty=True
            ).astype(dtype)
        )
        if benchmark is not None and benchmark.shape != (max(times - 1, 0),):
            raise ValueError("benchmark_returns must have one entry per realized period.")
        self.prices, self.fx_to_base = prices_, fx
        self.funding_rates, self.cash_borrow_rates = funding, cash_borrow
        self.asset_borrow_rates, self.transaction_cost_rates = asset_borrow, costs
        self.benchmark_returns = benchmark
        self.assets, self.currencies = assets_, currencies_
        self.asset_currency_index = asset_currency
        self.base_currency_index = base_index


@final
class ReplayCostInputs(StrictModule):
    """Caller-supplied realized commissions and tax costs, in trade currencies."""

    commissions: Array
    tax_costs: Array

    def __init__(self, commissions: ArrayLike, tax_costs: ArrayLike, /) -> None:
        commission = _validate_array(commissions, "commissions", ndim=1, allow_empty=True)
        dtype = commission.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        taxes = _validate_array(tax_costs, "tax_costs", ndim=1, allow_empty=True).astype(
            dtype
        )
        if taxes.shape != commission.shape:
            raise ValueError("commissions and tax_costs must have identical shapes.")
        commission = _validate_host_or_traced(
            commission, jnp.any(commission < zero), "Realized costs must be non-negative."
        )
        taxes = _validate_host_or_traced(
            taxes, jnp.any(taxes < zero), "Realized costs must be non-negative."
        )
        self.commissions, self.tax_costs = commission, taxes


@final
class RealizedPortfolioResult(StrictModule):
    """Independent accounting replay; contains no forecast or optimizer certificate."""

    net_asset_value: Array
    period_returns: Array
    holdings: Array
    cash: Array
    unsettled_payables: Array
    weights: Array
    market_and_fx_pnl: Array
    funding_pnl: Array
    asset_borrow_cost: Array
    transaction_cost: Array
    tax_cost: Array
    constraint_violation: Array
    self_financing_residual: Array
    realized_objective: Array
    realized_var: Array
    realized_expected_shortfall: Array
    valid: Array
    ledger_id: str = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)


def _constraint_violation(problem: PortfolioProblem, weights: Array, /) -> Array:
    constraints = problem.constraints
    dtype = weights.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    times = weights.shape[0]
    result = jnp.zeros((times,), dtype=dtype)
    result = jnp.maximum(
        result,
        jnp.abs(jnp.sum(weights, axis=1) - jnp.asarray(constraints.budget, dtype=dtype)),
    )
    if constraints.lower_weights is not None:
        lower = constraints.lower_weights.astype(dtype)
        result = jnp.maximum(
            result,
            jnp.max(jnp.maximum(lower[None, :] - weights, zero), axis=1),
        )
    if constraints.upper_weights is not None:
        upper = constraints.upper_weights.astype(dtype)
        result = jnp.maximum(
            result,
            jnp.max(jnp.maximum(weights - upper[None, :], zero), axis=1),
        )
    if (
        constraints.linear_matrix is not None
        and constraints.linear_lower is not None
        and constraints.linear_upper is not None
    ):
        exposure = weights @ constraints.linear_matrix.astype(dtype).T
        result = jnp.maximum(
            result,
            jnp.max(
                jnp.maximum(
                    constraints.linear_lower.astype(dtype)[None, :] - exposure, zero
                ),
                axis=1,
            ),
        )
        result = jnp.maximum(
            result,
            jnp.max(
                jnp.maximum(
                    exposure - constraints.linear_upper.astype(dtype)[None, :], zero
                ),
                axis=1,
            ),
        )
    if constraints.gross_limit is not None:
        gross_limit = jnp.asarray(constraints.gross_limit, dtype=dtype)
        result = jnp.maximum(
            result,
            jnp.maximum(jnp.sum(jnp.abs(weights), axis=1) - gross_limit, zero),
        )
    if constraints.turnover_limit is not None and problem.current_weights is not None:
        initial = problem.current_weights.astype(dtype)
        previous = jnp.concatenate((initial[None, :], weights[:-1]), axis=0)
        turnover_limit = jnp.asarray(constraints.turnover_limit, dtype=dtype)
        result = jnp.maximum(
            result,
            jnp.maximum(
                jnp.sum(jnp.abs(weights - previous), axis=1) - turnover_limit, zero
            ),
        )
    if constraints.lot_sizes is not None:
        ratios = weights / constraints.lot_sizes.astype(dtype)[None, :]
        result = jnp.maximum(result, jnp.max(jnp.abs(ratios - jnp.rint(ratios)), axis=1))
    if constraints.maximum_cardinality is not None:
        count = jnp.sum(
            jnp.abs(weights) > jnp.asarray(1.0e-10, dtype=dtype), axis=1
        ).astype(dtype)
        max_card = jnp.asarray(constraints.maximum_cardinality, dtype=dtype)
        result = jnp.maximum(result, jnp.maximum(count - max_card, zero))
    for robust in constraints.robust:
        sq = jnp.sum((weights @ robust.factor_loading.astype(dtype)) ** 2, axis=1)
        uncertain = jnp.where(sq > zero, jnp.sqrt(jnp.where(sq > zero, sq, one)), zero)
        value = (
            weights @ robust.nominal.astype(dtype)
            + jnp.asarray(robust.radius, dtype=dtype) * uncertain
        )
        result = jnp.maximum(
            result,
            jnp.maximum(value - jnp.asarray(robust.bound, dtype=dtype), zero),
        )
    return result


def _realized_wasserstein_objective(
    objective: WassersteinDROObjective,
    losses: Array,
    mean: Array,
    weights: Array,
    /,
) -> Array:
    dtype = weights.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    if losses.shape[0] == 0:
        return zero
    period_weights = weights[:-1]
    if objective.cvar_confidence is None:
        nominal_risk = -mean
    else:
        probabilities = jnp.full(losses.shape, 1.0 / losses.shape[0], dtype=dtype)
        nominal_risk = expected_shortfall(
            losses, probabilities, objective.cvar_confidence
        )
    match objective.metric:
        case "l1":
            per_period_norm = jnp.max(jnp.abs(period_weights), axis=1)
        case "l2":
            sq = jnp.sum(period_weights * period_weights, axis=1)
            nz = sq > zero
            per_period_norm = jnp.where(nz, jnp.sqrt(jnp.where(nz, sq, one)), zero)
        case unreachable:
            assert_never(unreachable)
    match objective.order:
        case 1:
            dual_penalty = jnp.mean(per_period_norm)
        case 2:
            mean_sq = jnp.mean(per_period_norm * per_period_norm)
            nz_sq = mean_sq > zero
            dual_penalty = jnp.where(
                nz_sq, jnp.sqrt(jnp.where(nz_sq, mean_sq, one)), zero
            )
        case unreachable:
            assert_never(unreachable)
    worst_case_risk = (
        nominal_risk + jnp.asarray(objective.effective_radius, dtype=dtype) * dual_penalty
    )
    return (
        jnp.asarray(objective.risk_weight, dtype=dtype) * worst_case_risk
        - jnp.asarray(objective.return_weight, dtype=dtype) * mean
    )


def _realized_objective(
    problem: PortfolioProblem,
    returns: Array,
    nav: Array,
    weights: Array,
    market: PortfolioReplayMarket,
    /,
) -> Array:
    objective = problem.objective
    dtype = nav.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    has_returns = returns.shape[0] > 0
    mean = jnp.mean(returns) if has_returns else zero
    variance = jnp.var(returns) if has_returns else zero
    if isinstance(objective, MeanVarianceObjective):
        return (
            jnp.asarray(objective.risk_aversion, dtype=dtype) * variance
            - jnp.asarray(objective.return_weight, dtype=dtype) * mean
        )
    if isinstance(objective, TrackingErrorObjective):
        if market.benchmark_returns is None:
            raise ValueError("Tracking replay requires benchmark_returns.")
        active = returns - market.benchmark_returns.astype(dtype)
        active_mse = jnp.mean(active * active) if has_returns else zero
        return (
            jnp.asarray(objective.tracking_aversion, dtype=dtype) * active_mse
            - jnp.asarray(objective.return_weight, dtype=dtype) * mean
        )
    if isinstance(objective, BlackLittermanObjective):
        return jnp.asarray(objective.risk_aversion, dtype=dtype) * variance - mean
    if isinstance(objective, FiniteScenarioKellyObjective):
        bankrupt = jnp.any(nav <= jnp.asarray(objective.bankruptcy_floor, dtype=dtype))
        if not has_returns:
            return jnp.where(bankrupt, jnp.asarray(jnp.inf, dtype=dtype), zero)
        safe_returns = jnp.where(returns > jnp.asarray(-1.0, dtype=dtype), returns, zero)
        return jnp.where(
            bankrupt,
            jnp.asarray(jnp.inf, dtype=dtype),
            -jnp.mean(jnp.log1p(safe_returns)),
        )
    losses = -returns
    if isinstance(objective, CVaRObjective):
        if not has_returns:
            return zero
        probabilities = jnp.full(losses.shape, 1.0 / losses.shape[0], dtype=dtype)
        tail = expected_shortfall(losses, probabilities, objective.confidence)
        return (
            jnp.asarray(objective.risk_weight, dtype=dtype) * tail
            - jnp.asarray(objective.return_weight, dtype=dtype) * mean
        )
    if isinstance(objective, SpectralRiskObjective):
        if not has_returns:
            return zero
        probabilities = jnp.full(losses.shape, 1.0 / losses.shape[0], dtype=dtype)
        risk = spectral_risk(
            losses, probabilities, objective.confidences, objective.weights
        )
        return (
            jnp.asarray(objective.risk_weight, dtype=dtype) * risk
            - jnp.asarray(objective.return_weight, dtype=dtype) * mean
        )
    if isinstance(objective, (EVaRObjective, KLDivergenceRobustObjective)):
        if not has_returns:
            return zero
        radius = (
            objective.relative_entropy_radius
            if isinstance(objective, EVaRObjective)
            else objective.radius
        )
        probabilities = jnp.full(losses.shape, 1.0 / losses.shape[0], dtype=dtype)
        risk, _ = _entropic_risk_from_radius(losses, probabilities, radius)
        return (
            jnp.asarray(objective.risk_weight, dtype=dtype) * risk
            - jnp.asarray(objective.return_weight, dtype=dtype) * mean
        )
    if isinstance(objective, DrawdownRiskObjective):
        peak = jnp.maximum.accumulate(nav)
        tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
        drawdown = jnp.max((peak - nav) / jnp.maximum(peak, tiny))
        return (
            jnp.asarray(objective.risk_weight, dtype=dtype) * drawdown
            - jnp.asarray(objective.return_weight, dtype=dtype) * mean
        )
    if isinstance(objective, WassersteinDROObjective):
        return _realized_wasserstein_objective(objective, losses, mean, weights)
    raise TypeError("Unsupported realized objective.")


def _initial_portfolio_state(
    ledger: PortfolioLedger,
    asset_index: dict[str, int],
    currency_index: dict[str, int],
    asset_count: int,
    currency_count: int,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array]:
    quantities = jnp.zeros((asset_count,), dtype=dtype)
    for holding in ledger.initial_holdings:
        if holding.asset.asset_id not in asset_index:
            raise ValueError(
                "Every initial holding must be present in the replay market."
            )
        quantities = quantities.at[asset_index[holding.asset.asset_id]].add(
            jnp.asarray(holding.quantity, dtype=dtype)
        )
    cash = jnp.zeros((currency_count,), dtype=dtype)
    for balance in ledger.initial_cash:
        key = balance.currency.currency_id
        if key not in currency_index:
            raise ValueError(
                "Every initial cash currency must be present in the replay market."
            )
        units = jnp.asarray(balance.amount.atoms, dtype=dtype) / jnp.asarray(
            balance.currency.atoms_per_unit, dtype=dtype
        )
        cash = cash.at[currency_index[key]].add(units)
    pending = jnp.zeros((currency_count,), dtype=dtype)
    return quantities, cash, pending


def _aggregate_trade_events(
    trades: tuple[LedgerTrade, ...],
    costs: ReplayCostInputs,
    market: PortfolioReplayMarket,
    asset_index: dict[str, int],
    asset_currency: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    times, asset_count = market.prices.shape
    currency_count = len(market.currencies)
    dtype = market.prices.dtype
    qty_delta = jnp.zeros((times, asset_count), dtype=dtype)
    exec_liability = jnp.zeros((times, currency_count), dtype=dtype)
    settle_liability = jnp.zeros((times, currency_count), dtype=dtype)
    tx_cost = jnp.zeros((times,), dtype=dtype)
    tax_cost = jnp.zeros((times,), dtype=dtype)
    if not trades:
        return qty_delta, exec_liability, settle_liability, tx_cost, tax_cost
    trade_qty = jnp.stack(
        tuple(jnp.asarray(trade.quantity, dtype=dtype) for trade in trades)
    )
    exec_t = jnp.asarray(
        tuple(trade.execution_index for trade in trades), dtype=jnp.int32
    )
    settle_t = jnp.asarray(
        tuple(trade.settlement_index for trade in trades), dtype=jnp.int32
    )
    trade_asset = jnp.asarray(
        tuple(asset_index[trade.asset.asset_id] for trade in trades), dtype=jnp.int32
    )
    trade_currency = asset_currency[trade_asset]
    exec_prices = market.prices[exec_t, trade_asset]
    exec_tc_rates = market.transaction_cost_rates[exec_t, trade_asset].astype(dtype)
    exec_fx = market.fx_to_base[exec_t, trade_currency].astype(dtype)
    impact = jnp.abs(trade_qty) * exec_prices * exec_tc_rates
    economic_cost = impact + costs.commissions.astype(dtype)
    tax_local = costs.tax_costs.astype(dtype)
    liabilities = trade_qty * exec_prices + economic_cost + tax_local
    qty_delta = qty_delta.at[exec_t, trade_asset].add(trade_qty)
    exec_liability = exec_liability.at[exec_t, trade_currency].add(liabilities)
    settle_liability = settle_liability.at[settle_t, trade_currency].add(liabilities)
    tx_cost = tx_cost.at[exec_t].add(economic_cost * exec_fx)
    tax_cost = tax_cost.at[exec_t].add(tax_local * exec_fx)
    return qty_delta, exec_liability, settle_liability, tx_cost, tax_cost


def _scan_accounting(
    initial_quantities: Array,
    initial_cash: Array,
    initial_pending: Array,
    market: PortfolioReplayMarket,
    asset_currency: Array,
    trade_deltas: tuple[Array, Array, Array, Array, Array],
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    times, asset_count = market.prices.shape
    currency_count = len(market.currencies)
    dtype = market.prices.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    qty_delta, exec_liability, settle_liability, tx_cost, tax_cost = trade_deltas
    funding_padded = jnp.concatenate(
        (jnp.zeros((1, currency_count), dtype=dtype), market.funding_rates.astype(dtype)),
        axis=0,
    )
    cash_borrow_padded = jnp.concatenate(
        (
            jnp.zeros((1, currency_count), dtype=dtype),
            market.cash_borrow_rates.astype(dtype),
        ),
        axis=0,
    )
    asset_borrow_padded = jnp.concatenate(
        (
            jnp.zeros((1, asset_count), dtype=dtype),
            market.asset_borrow_rates.astype(dtype),
        ),
        axis=0,
    )
    step_indices = jnp.arange(times, dtype=jnp.int32)

    def _step(
        carry: tuple[Array, Array, Array, Array],
        step_inputs: tuple[
            Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array
        ],
    ) -> tuple[
        tuple[Array, Array, Array, Array],
        tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
    ]:
        quantities, cash, pending, previous_nav = carry
        (
            step_index,
            price_t,
            fx_t,
            funding_t,
            cash_borrow_t,
            asset_borrow_t,
            qty_delta_t,
            exec_liab_t,
            settle_liab_t,
            tx_cost_t,
            tax_cost_t,
        ) = step_inputs
        current_asset_base = price_t * fx_t[asset_currency]
        pre_event_nav = jnp.sum(quantities * current_asset_base) + jnp.sum(
            (cash - pending) * fx_t
        )
        is_first = step_index == zero_i32
        prev_nav = jnp.where(is_first, pre_event_nav, previous_nav)
        revaluation_t = jnp.where(is_first, zero, pre_event_nav - prev_nav)

        positive = jnp.maximum(cash, zero) * funding_t
        negative = jnp.minimum(cash, zero) * cash_borrow_t
        accrual_local = positive + negative
        cash_after_accrual = cash + accrual_local

        asset_short_cost = jnp.maximum(-quantities, zero) * price_t * asset_borrow_t
        short_cost_local = (
            jnp.zeros((currency_count,), dtype=dtype)
            .at[asset_currency]
            .add(asset_short_cost)
        )
        cash_after_borrow = cash_after_accrual - short_cost_local
        funding_pnl_t = jnp.sum(accrual_local * fx_t)
        borrow_cost_t = jnp.sum(short_cost_local * fx_t)

        quantities_next = quantities + qty_delta_t
        pending_next = pending + exec_liab_t - settle_liab_t
        cash_next = cash_after_borrow - settle_liab_t

        nav_t = jnp.sum(quantities_next * current_asset_base) + jnp.sum(
            (cash_next - pending_next) * fx_t
        )
        expected_t = (
            prev_nav
            + revaluation_t
            + funding_pnl_t
            - borrow_cost_t
            - tx_cost_t
            - tax_cost_t
        )
        residual_t = nav_t - expected_t
        asset_values = quantities_next * current_asset_base
        positive_nav = nav_t > zero
        safe_nav = jnp.where(positive_nav, nav_t, one)
        weights_t = jnp.where(positive_nav, asset_values / safe_nav, zero)
        return (
            (quantities_next, cash_next, pending_next, nav_t),
            (
                nav_t,
                quantities_next,
                cash_next,
                pending_next,
                weights_t,
                revaluation_t,
                funding_pnl_t,
                borrow_cost_t,
                residual_t,
            ),
        )

    _, outputs = jax.lax.scan(
        _step,
        (initial_quantities, initial_cash, initial_pending, zero),
        (
            step_indices,
            market.prices,
            market.fx_to_base.astype(dtype),
            funding_padded,
            cash_borrow_padded,
            asset_borrow_padded,
            qty_delta,
            exec_liability,
            settle_liability,
            tx_cost,
            tax_cost,
        ),
    )
    return outputs


def replay_self_financing(
    ledger: PortfolioLedger,
    market: PortfolioReplayMarket,
    problem: PortfolioProblem,
    costs: ReplayCostInputs,
    /,
    *,
    risk_confidence: float = 0.95,
) -> RealizedPortfolioResult:
    """Replay realized accounting without consulting compiled optimization matrices."""

    if not isinstance(ledger, PortfolioLedger) or not isinstance(
        market, PortfolioReplayMarket
    ):
        raise TypeError("ledger and market have incorrect types.")
    if not isinstance(problem, PortfolioProblem) or not isinstance(
        costs, ReplayCostInputs
    ):
        raise TypeError("problem and costs have incorrect types.")
    confidence = _validate_confidence(risk_confidence, "risk_confidence")
    trades = ledger.trades
    if costs.commissions.shape != (len(trades),) or costs.tax_costs.shape != (
        len(trades),
    ):
        raise ValueError("Replay costs must have one entry per ledger trade.")
    asset_ids = tuple(asset.asset_id for asset in market.assets)
    if problem.forecast.asset_ids != asset_ids:
        raise ValueError("Problem forecast and replay asset ordering must match exactly.")
    currency_ids = tuple(currency.currency_id for currency in market.currencies)
    asset_index = {identifier: index for index, identifier in enumerate(asset_ids)}
    currency_index = {identifier: index for index, identifier in enumerate(currency_ids)}
    times, asset_count = market.prices.shape
    if any(trade.asset.asset_id not in asset_index for trade in trades):
        raise ValueError("Every ledger trade asset must be present in the replay market.")
    if any(
        trade.execution_index >= times or trade.settlement_index >= times
        for trade in trades
    ):
        raise ValueError(
            "Every trade execution and settlement must lie in the replay horizon."
        )
    dtype = market.prices.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    asset_currency = jnp.asarray(market.asset_currency_index, dtype=jnp.int32)
    initial_quantities, initial_cash, initial_pending = _initial_portfolio_state(
        ledger, asset_index, currency_index, asset_count, len(currency_ids), dtype
    )
    trade_deltas = _aggregate_trade_events(
        trades, costs, market, asset_index, asset_currency
    )
    _, _, _, transaction_cost, tax_cost = trade_deltas
    (
        nav,
        holdings_history,
        cash_history,
        pending_history,
        weight_history,
        revaluation,
        funding_pnl,
        borrow_cost,
        residual,
    ) = _scan_accounting(
        initial_quantities,
        initial_cash,
        initial_pending,
        market,
        asset_currency,
        trade_deltas,
    )
    nav = eqx.error_if(
        nav,
        ~jnp.isfinite(nav[0]) | (nav[0] <= zero),
        "Replay requires strictly positive initial post-event net asset value.",
    )
    solvent_prev = nav[:-1] > zero
    safe_prev = jnp.where(solvent_prev, nav[:-1], one)
    raw_returns = nav[1:] / safe_prev - one
    nan_scalar = jnp.asarray(jnp.nan, dtype=dtype)
    period_returns = jnp.where(solvent_prev, raw_returns, nan_scalar)
    all_solvent = jnp.all(nav > zero)
    safe_returns = jnp.where(solvent_prev, raw_returns, zero)
    if period_returns.shape[0] > 0:
        probabilities = jnp.full(
            period_returns.shape, 1.0 / period_returns.shape[0], dtype=dtype
        )
        atoms = cvar_atoms(-safe_returns, probabilities, confidence)
        value_at_risk = jnp.where(all_solvent, atoms.value_at_risk, nan_scalar)
        realized_es = jnp.where(all_solvent, atoms.expected_shortfall, nan_scalar)
    else:
        value_at_risk = zero
        realized_es = zero
    violations = _constraint_violation(problem, weight_history)
    raw_objective = _realized_objective(
        problem, safe_returns, nav, weight_history, market
    )
    objective = (
        raw_objective
        if isinstance(problem.objective, FiniteScenarioKellyObjective)
        else jnp.where(all_solvent, raw_objective, nan_scalar)
    )
    tolerance = jnp.asarray(256.0 * jnp.finfo(dtype).eps, dtype=dtype) * jnp.maximum(
        jnp.abs(nav), one
    )
    valid = (
        jnp.all(jnp.isfinite(nav)) & all_solvent & jnp.all(jnp.abs(residual) <= tolerance)
    )
    return RealizedPortfolioResult(
        net_asset_value=nav,
        period_returns=period_returns,
        holdings=holdings_history,
        cash=cash_history,
        unsettled_payables=pending_history,
        weights=weight_history,
        market_and_fx_pnl=revaluation,
        funding_pnl=funding_pnl,
        asset_borrow_cost=borrow_cost,
        transaction_cost=transaction_cost,
        tax_cost=tax_cost,
        constraint_violation=violations,
        self_financing_residual=residual,
        realized_objective=objective,
        realized_var=value_at_risk,
        realized_expected_shortfall=realized_es,
        valid=valid,
        ledger_id=ledger.ledger_id,
        problem_id=problem.problem_id,
    )


__all__ = [
    "PortfolioReplayMarket",
    "RealizedPortfolioResult",
    "ReplayCostInputs",
    "replay_self_financing",
]
