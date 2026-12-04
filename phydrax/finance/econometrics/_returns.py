#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._validation import finite_real_scalar, positive_integer
from ...typing import checked, parse
from ..core import Currency, FinancialTimestamp
from ..market import DataLineage, QuoteTiePolicy
from ..market._status import MarketStatus
from ..market._transforms import (
    adjust_for_corporate_actions,
    CorporateActionAdjustment,
    CorporateActionSeries,
    price_returns,
    RealizedMeasure,
    RealizedMeasureKind as MarketRealizedMeasureKind,
    ReturnBatch,
    ReturnKind as MarketReturnKind,
)
from ._datasets import PreparedPointInTimePanel


type ReturnKind = Literal["simple", "log"]
type RealizedMeasureKind = Literal["variance", "volatility", "bipower-variation"]


@final
class CorporateActionBinding(StrictModule):
    """Bind canonical market corporate actions to one econometric panel channel."""

    series: CorporateActionSeries
    price_currency: Currency = eqx.field(static=True)
    input_lineage: DataLineage
    decision_time: FinancialTimestamp = eqx.field(static=True)
    tie_policy: QuoteTiePolicy = eqx.field(static=True)
    quote_key_id: str = eqx.field(static=True)
    binding_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        quote_key_id: str,
        series: CorporateActionSeries,
        price_currency: Currency,
        input_lineage: DataLineage,
        decision_time: FinancialTimestamp,
        /,
        *,
        tie_policy: QuoteTiePolicy = QuoteTiePolicy.REJECT,
    ) -> None:
        if not isinstance(quote_key_id, str) or not quote_key_id.strip():
            raise ValueError("quote_key_id must be nonempty.")
        tie_policy = parse(tie_policy, QuoteTiePolicy, "tie_policy")
        self.series = series
        self.price_currency = price_currency
        self.input_lineage = input_lineage
        self.decision_time = decision_time
        self.tie_policy = tie_policy
        self.quote_key_id = quote_key_id.strip()
        self.binding_id = canonical_fingerprint(
            {
                "kind": "econometric-corporate-action-binding",
                "quote_key": self.quote_key_id,
                "series": series.series_id,
                "currency": price_currency.code,
                "lineage": input_lineage.lineage_id,
                "decision_time_ns": int(decision_time.epoch_nanoseconds),
                "tie_policy": tie_policy.value,
            }
        )


@final
class CorporateActionAdjustmentResult(StrictModule):
    """Fixed-shape aggregation of canonical per-channel market adjustments."""

    adjusted_values: Array
    adjusted_valid_mask: Array
    status: Array
    adjustments: tuple[CorporateActionAdjustment, ...]
    source_panel_id: str = eqx.field(static=True)
    binding_ids: tuple[str, ...] = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


def _observation_count(observation_ids: Sequence[str], /) -> int:
    count = 0
    saw_empty = False
    for identifier in observation_ids:
        if identifier:
            if saw_empty:
                raise ValueError("market transform inputs require an observation prefix.")
            count += 1
        else:
            saw_empty = True
    return count


def apply_corporate_actions(
    panel: PreparedPointInTimePanel,
    bindings: Sequence[CorporateActionBinding],
    /,
) -> CorporateActionAdjustmentResult:
    """Call the canonical market adjustment separately for every bound panel channel."""

    if not isinstance(panel, PreparedPointInTimePanel):
        raise TypeError("panel must be a PreparedPointInTimePanel.")
    bindings_ = tuple(bindings)
    if not all(isinstance(binding, CorporateActionBinding) for binding in bindings_):
        raise TypeError("bindings must contain CorporateActionBinding values.")
    bindings_ = tuple(sorted(bindings_, key=lambda binding: binding.quote_key_id))
    if len({binding.quote_key_id for binding in bindings_}) != len(bindings_):
        raise ValueError("each quote channel may have at most one action binding.")
    by_key = {binding.quote_key_id: binding for binding in bindings_}
    unknown = set(by_key) - set(panel.quote_key_ids)
    if unknown:
        raise ValueError("every corporate-action binding must reference the panel.")
    values = panel.values
    valid = panel.valid_mask
    status = jnp.zeros(panel.values.shape, dtype=jnp.int32)
    adjustments = []
    for channel, key_id in enumerate(panel.quote_key_ids):
        if key_id not in by_key:
            continue
        binding = by_key[key_id]
        count = _observation_count(panel.observation_ids[channel])
        if count < 1:
            continue
        adjustment = adjust_for_corporate_actions(
            panel.event_times_ns[channel, :count],
            panel.values[channel, :count],
            panel.valid_mask[channel, :count],
            binding.series,
            binding.decision_time,
            binding.input_lineage,
            price_currency=binding.price_currency,
            tie_policy=binding.tie_policy,
        )
        values = values.at[channel, :count].set(adjustment.adjusted_prices)
        valid = valid.at[channel, :count].set(adjustment.valid_mask)
        status = status.at[channel, :count].set(adjustment.status)
        adjustments.append(adjustment)
    result_id = canonical_fingerprint(
        {
            "kind": "econometric-corporate-action-adjustment",
            "panel": panel.prepared_id,
            "bindings": [binding.binding_id for binding in bindings_],
            "adjustments": [adjustment.adjustment_id for adjustment in adjustments],
        }
    )
    return CorporateActionAdjustmentResult(
        adjusted_values=values,
        adjusted_valid_mask=valid,
        status=status,
        adjustments=tuple(adjustments),
        source_panel_id=panel.prepared_id,
        binding_ids=tuple(binding.binding_id for binding in bindings_),
        result_id=result_id,
    )


@final
class ReturnDefinition(StrictModule):
    """Econometric panel return convention layered over canonical market returns."""

    kind: ReturnKind = eqx.field(static=True)
    maximum_gap_ns: int | None = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self, *, kind: ReturnKind = "simple", maximum_gap_ns: int | None = None
    ) -> None:
        kind = parse(kind, ReturnKind, "kind")
        gap = (
            None
            if maximum_gap_ns is None
            else positive_integer(maximum_gap_ns, "maximum_gap_ns")
        )
        self.kind = kind
        self.maximum_gap_ns = gap
        self.definition_id = canonical_fingerprint(
            {
                "kind": "econometric-return-definition",
                "return_kind": kind,
                "maximum_gap_ns": gap,
            }
        )


@final
class ReturnResult(StrictModule):
    """Fixed-shape panel of canonical market ReturnBatch results."""

    values: Array
    valid_mask: Array
    status: Array
    interval_start_ns: Array
    interval_end_ns: Array
    batches: tuple[ReturnBatch, ...]
    batch_channels: tuple[int, ...] = eqx.field(static=True)
    source_panel_id: str = eqx.field(static=True)
    adjustment_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)
    kind: ReturnKind = eqx.field(static=True)


def compute_returns(
    panel: PreparedPointInTimePanel,
    definition: ReturnDefinition,
    lineages: Sequence[DataLineage],
    /,
    *,
    adjustment: CorporateActionAdjustmentResult | None = None,
) -> ReturnResult:
    """Call canonical price returns per channel and preserve fixed panel capacity."""

    if not isinstance(panel, PreparedPointInTimePanel):
        raise TypeError("panel must be a PreparedPointInTimePanel.")
    if not isinstance(definition, ReturnDefinition):
        raise TypeError("definition must be a ReturnDefinition.")
    lineages_ = tuple(lineages)
    if len(lineages_) != panel.series_count or not all(
        isinstance(lineage, DataLineage) for lineage in lineages_
    ):
        raise TypeError("lineages must contain one DataLineage per panel channel.")
    if adjustment is not None and (
        not isinstance(adjustment, CorporateActionAdjustmentResult)
        or adjustment.source_panel_id != panel.prepared_id
    ):
        raise ValueError("adjustment must be bound to this panel or None.")
    prices = panel.values if adjustment is None else adjustment.adjusted_values
    source_valid = (
        panel.valid_mask if adjustment is None else adjustment.adjusted_valid_mask
    )
    edge_capacity = panel.capacity - 1
    values = jnp.zeros((panel.series_count, edge_capacity), dtype=prices.dtype)
    valid = jnp.zeros((panel.series_count, edge_capacity), dtype=jnp.bool_)
    status = jnp.full(
        (panel.series_count, edge_capacity),
        MarketStatus.MISSING_FACTOR.value,
        dtype=jnp.int32,
    )
    starts = jnp.zeros((panel.series_count, edge_capacity), dtype=jnp.int64)
    ends = jnp.zeros((panel.series_count, edge_capacity), dtype=jnp.int64)
    batches = []
    batch_channels = []
    market_kind = (
        MarketReturnKind.SIMPLE if definition.kind == "simple" else MarketReturnKind.LOG
    )
    stale_code = jnp.asarray(MarketStatus.STALE.value, dtype=jnp.int32)
    for channel in range(panel.series_count):
        count = _observation_count(panel.observation_ids[channel])
        if count < 2:
            continue
        batch = price_returns(
            panel.event_times_ns[channel, :count],
            prices[channel, :count],
            source_valid[channel, :count],
            lineages_[channel],
            kind=market_kind,
        )
        batch_valid = batch.valid_mask
        batch_status = batch.status
        if definition.maximum_gap_ns is not None:
            within_gap = (
                batch.interval_end_ns - batch.interval_start_ns
                <= definition.maximum_gap_ns
            )
            batch_valid = batch_valid & within_gap
            batch_status = jnp.where(
                within_gap,
                batch_status,
                jnp.bitwise_or(batch_status, stale_code),
            )
        size = count - 1
        values = values.at[channel, :size].set(jnp.where(batch_valid, batch.values, 0.0))
        valid = valid.at[channel, :size].set(batch_valid)
        status = status.at[channel, :size].set(batch_status)
        starts = starts.at[channel, :size].set(batch.interval_start_ns)
        ends = ends.at[channel, :size].set(batch.interval_end_ns)
        batches.append(batch)
        batch_channels.append(channel)
    adjustment_id = "raw" if adjustment is None else adjustment.result_id
    result_id = canonical_fingerprint(
        {
            "kind": "econometric-return-result",
            "panel": panel.prepared_id,
            "definition": definition.definition_id,
            "adjustment": adjustment_id,
            "batches": [batch.return_id for batch in batches],
        }
    )
    return ReturnResult(
        values=values,
        valid_mask=valid,
        status=status,
        interval_start_ns=starts,
        interval_end_ns=ends,
        batches=tuple(batches),
        batch_channels=tuple(batch_channels),
        source_panel_id=panel.prepared_id,
        adjustment_id=adjustment_id,
        definition_id=definition.definition_id,
        result_id=result_id,
        kind=definition.kind,
    )


@final
class RealizedMeasureDefinition(StrictModule):
    kind: RealizedMeasureKind = eqx.field(static=True)
    window: int = eqx.field(static=True)
    annualization: float = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        kind: RealizedMeasureKind = "variance",
        window: int,
        annualization: float = 1.0,
    ) -> None:
        kind = parse(kind, RealizedMeasureKind, "kind")
        window_ = positive_integer(window, "window")
        annualization_ = finite_real_scalar(annualization, "annualization")
        if window_ < 2 or annualization_ <= 0.0:
            raise ValueError(
                "window must be at least two and annualization positive/finite."
            )
        self.kind = kind
        self.window = window_
        self.annualization = annualization_
        self.definition_id = canonical_fingerprint(
            {
                "kind": "econometric-realized-measure-definition",
                "measure": kind,
                "window": window_,
                "annualization": annualization_,
            }
        )


@final
class RealizedMeasureResult(StrictModule):
    values: Array
    valid_mask: Array
    status: Array
    effective_counts: Array
    window_start_ns: Array
    window_end_ns: Array
    measures: tuple[RealizedMeasure, ...]
    return_result_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)
    kind: RealizedMeasureKind = eqx.field(static=True)


def _market_realized_measure_kind(
    kind: RealizedMeasureKind, /
) -> MarketRealizedMeasureKind:
    match kind:
        case "variance":
            return MarketRealizedMeasureKind.VARIANCE
        case "volatility":
            return MarketRealizedMeasureKind.VOLATILITY
        case "bipower-variation":
            return MarketRealizedMeasureKind.BIPOWER_VARIATION
        case _:
            assert_never(kind)


def _vectorized_windowed_measures(
    values: Array,
    valid_mask: Array,
    status: Array,
    has_batch: Array,
    kind: RealizedMeasureKind,
    window: int,
    annualization: float,
    /,
) -> tuple[Array, Array, Array, Array]:
    edge_count = values.shape[1]
    output_count = edge_count - window + 1
    dtype = values.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    success_code = jnp.asarray(MarketStatus.SUCCESS.value, dtype=jnp.int32)
    missing_code = jnp.asarray(MarketStatus.MISSING_FACTOR.value, dtype=jnp.int32)
    scale = jnp.asarray(annualization, dtype=dtype)
    bipower_scale = jnp.asarray(jnp.pi / 2.0, dtype=dtype) * scale
    starts = jnp.arange(output_count, dtype=jnp.int32)

    def _window_measure(
        channel_values: Array,
        channel_valid: Array,
        channel_status: Array,
        start: Array,
    ) -> tuple[Array, Array, Array, Array]:
        val_w = jax.lax.dynamic_slice(channel_values, (start,), (window,))
        valid_w = jax.lax.dynamic_slice(channel_valid, (start,), (window,))
        status_w = jax.lax.dynamic_slice(channel_status, (start,), (window,))
        accepted = valid_w & (status_w == success_code)
        complete = jnp.all(accepted)
        safe_val_w = jnp.where(accepted, val_w, zero)
        variance = jnp.sum(jnp.where(accepted, safe_val_w * safe_val_w, zero)) * scale
        match kind:
            case "variance":
                raw_value = variance
            case "volatility":
                safe_var = jnp.where(variance > zero, variance, one)
                raw_value = jnp.where(variance > zero, jnp.sqrt(safe_var), zero)
            case "bipower-variation":
                products = jnp.abs(safe_val_w[1:] * safe_val_w[:-1])
                pair_valid = accepted[1:] & accepted[:-1]
                complete = complete & jnp.all(pair_valid)
                raw_value = jnp.sum(jnp.where(pair_valid, products, zero)) * bipower_scale
            case _:
                assert_never(kind)
        out_status = jnp.where(complete, success_code, missing_code)
        out_value = jnp.where(complete, raw_value, zero)
        obs_count = jnp.sum(accepted.astype(jnp.int32))
        return out_value, complete, out_status, obs_count

    def _channel_measures(
        channel_values: Array, channel_valid: Array, channel_status: Array
    ) -> tuple[Array, Array, Array, Array]:
        return jax.vmap(
            lambda start: _window_measure(
                channel_values, channel_valid, channel_status, start
            )
        )(starts)

    active = has_batch[:, None]
    safe_values = jnp.where(active, values, zero)
    raw_values, raw_valid, raw_status, raw_counts = jax.vmap(_channel_measures)(
        safe_values, valid_mask, status
    )
    return (
        jnp.where(active, raw_values, zero),
        jnp.where(active, raw_valid, jnp.asarray(False, dtype=jnp.bool_)),
        jnp.where(active, raw_status, zero_i32),
        jnp.where(active, raw_counts, zero_i32),
    )


def compute_realized_measures(
    returns: ReturnResult,
    definition: RealizedMeasureDefinition,
    /,
) -> RealizedMeasureResult:
    """Apply the canonical realized measure to every complete trailing panel window."""

    if not isinstance(returns, ReturnResult):
        raise TypeError("returns must be a ReturnResult.")
    if not isinstance(definition, RealizedMeasureDefinition):
        raise TypeError("definition must be a RealizedMeasureDefinition.")
    series_count, edge_count = returns.values.shape
    if edge_count < definition.window:
        raise ValueError("return capacity is smaller than the realized-measure window.")
    output_count = edge_count - definition.window + 1
    market_kind = _market_realized_measure_kind(definition.kind)
    by_channel = {
        channel: batch
        for channel, batch in zip(returns.batch_channels, returns.batches, strict=True)
    }
    has_batch = jnp.asarray(
        tuple(channel in by_channel for channel in range(series_count)),
        dtype=jnp.bool_,
    )
    values, valid, status, counts = _vectorized_windowed_measures(
        returns.values,
        returns.valid_mask,
        returns.status,
        has_batch,
        definition.kind,
        definition.window,
        definition.annualization,
    )
    channel_measures: list[RealizedMeasure] = []
    for channel in sorted(by_channel):
        batch = by_channel[channel]
        derived = DataLineage.derived(
            f"realized-{market_kind.value}",
            (batch.lineage,),
            source_id="phydrax.finance.econometrics",
            dataset_id=canonical_fingerprint(
                {
                    "kind": "econometric-realized-measure-channel",
                    "returns": returns.result_id,
                    "batch": batch.return_id,
                    "channel": channel,
                    "window": definition.window,
                    "output_count": output_count,
                    "measure_kind": market_kind.value,
                    "annualization": definition.annualization,
                }
            ),
        )
        measure_id = canonical_fingerprint(
            {
                "kind": "econometric-realized-measure-channel-result",
                "lineage": derived.lineage_id,
                "measure_kind": market_kind.value,
            }
        )
        channel_measures.append(
            RealizedMeasure(
                values[channel],
                valid[channel],
                status[channel],
                market_kind,
                counts[channel],
                derived,
                measure_id,
            )
        )
    result_id = canonical_fingerprint(
        {
            "kind": "econometric-realized-measure-result",
            "returns": returns.result_id,
            "definition": definition.definition_id,
            "measures": [measure.measure_id for measure in channel_measures],
        }
    )
    return RealizedMeasureResult(
        values=values,
        valid_mask=valid,
        status=status,
        effective_counts=counts,
        window_start_ns=returns.interval_start_ns[:, :output_count],
        window_end_ns=returns.interval_end_ns[:, definition.window - 1 :],
        measures=tuple(channel_measures),
        return_result_id=returns.result_id,
        definition_id=definition.definition_id,
        result_id=result_id,
        kind=definition.kind,
    )


__all__ = [
    "CorporateActionAdjustmentResult",
    "CorporateActionBinding",
    "RealizedMeasureDefinition",
    "RealizedMeasureKind",
    "RealizedMeasureResult",
    "ReturnDefinition",
    "ReturnKind",
    "ReturnResult",
    "apply_corporate_actions",
    "compute_realized_measures",
    "compute_returns",
]
