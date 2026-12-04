#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import assert_never, cast, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._fingerprint import canonical_fingerprint, compact_array_tree_fingerprint
from ..._numerics import solve_weighted_least_squares
from ..._strict import StrictModule
from ..._validation import nonnegative_integer, positive_integer
from ...ein import contract
from ...typing import checked, parse
from ..core import FinanceEvidenceBinding
from ._features import PreparedFeatureLabelDataset


type WalkForwardEstimator = Literal["linear", "mean"]
type WalkForwardLoss = Literal["squared", "absolute"]
type _FoldEstimatorCallable = Callable[
    [Array, Array, Array], ArrayLike | WalkForwardFoldFit
]


@final
class WalkForwardFoldFit(StrictModule):
    """Per-fold fit outputs returned by a pluggable walk-forward estimator."""

    predictions: Array
    coefficients: Array | None = None
    intercept: Array | None = None
    rank: Array | None = None
    condition_number: Array | None = None
    numerical_status: Array | None = None


class AbstractWalkForwardEstimator(StrictModule):
    """Abstract strict-module fold estimator for chronological walk-forward evaluation."""

    estimator_id: eqx.AbstractVar[str]

    @abstractmethod
    def __call__(
        self,
        features: Array,
        labels: Array,
        train_mask: Array,
        /,
    ) -> Array | WalkForwardFoldFit:
        """Fit on ``train_mask`` rows only and return predictions across all rows."""


@final
class WalkForwardDefinition(StrictModule):
    """Chronological train/validation/test spans with timestamp purge and embargo."""

    training_span_ns: int = eqx.field(static=True)
    validation_span_ns: int = eqx.field(static=True)
    test_span_ns: int = eqx.field(static=True)
    step_ns: int = eqx.field(static=True)
    purge_ns: int = eqx.field(static=True)
    embargo_ns: int = eqx.field(static=True)
    minimum_training_rows: int = eqx.field(static=True)
    fold_capacity: int = eqx.field(static=True)
    expanding: bool = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        training_span_ns: int,
        validation_span_ns: int,
        test_span_ns: int,
        step_ns: int,
        fold_capacity: int,
        purge_ns: int = 0,
        embargo_ns: int = 0,
        minimum_training_rows: int = 8,
        expanding: bool = True,
    ) -> None:
        training = positive_integer(training_span_ns, "training_span_ns")
        validation = positive_integer(validation_span_ns, "validation_span_ns")
        test = positive_integer(test_span_ns, "test_span_ns")
        step = positive_integer(step_ns, "step_ns")
        purge = nonnegative_integer(purge_ns, "purge_ns")
        embargo = nonnegative_integer(embargo_ns, "embargo_ns")
        minimum = positive_integer(minimum_training_rows, "minimum_training_rows")
        capacity = positive_integer(fold_capacity, "fold_capacity")
        if not isinstance(expanding, bool):
            raise TypeError("expanding must be a boolean.")
        self.training_span_ns = training
        self.validation_span_ns = validation
        self.test_span_ns = test
        self.step_ns = step
        self.purge_ns = purge
        self.embargo_ns = embargo
        self.minimum_training_rows = minimum
        self.fold_capacity = capacity
        self.expanding = expanding
        self.definition_id = canonical_fingerprint(
            {
                "kind": "walk-forward-definition",
                "training_span_ns": training,
                "validation_span_ns": validation,
                "test_span_ns": test,
                "step_ns": step,
                "purge_ns": purge,
                "embargo_ns": embargo,
                "minimum_training_rows": minimum,
                "fold_capacity": capacity,
                "expanding": expanding,
            }
        )


@final
class WalkForwardFold(StrictModule):
    """One materialized chronological fold and its removal evidence."""

    train_mask: Array
    validation_mask: Array
    test_mask: Array
    purged_mask: Array
    embargoed_mask: Array
    bounds_ns: Array
    training_count: Array
    validation_count: Array
    test_count: Array
    valid: Array
    index: int = eqx.field(static=True)


@final
class WalkForwardPlan(StrictModule):
    """Fixed-fold split masks preserving all train, validation, and test roles."""

    train_mask: Array
    validation_mask: Array
    test_mask: Array
    purged_mask: Array
    embargoed_mask: Array
    fold_valid: Array
    fold_bounds_ns: Array
    training_counts: Array
    validation_counts: Array
    test_counts: Array
    dataset_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    fold_capacity: int = eqx.field(static=True)
    row_capacity: int = eqx.field(static=True)

    def fold(self, index: int, /) -> WalkForwardFold:
        fold_index = int(index)
        if not 0 <= fold_index < self.fold_capacity:
            raise IndexError("fold index is outside fold capacity.")
        return WalkForwardFold(
            train_mask=self.train_mask[fold_index],
            validation_mask=self.validation_mask[fold_index],
            test_mask=self.test_mask[fold_index],
            purged_mask=self.purged_mask[fold_index],
            embargoed_mask=self.embargoed_mask[fold_index],
            bounds_ns=self.fold_bounds_ns[fold_index],
            training_count=self.training_counts[fold_index],
            validation_count=self.validation_counts[fold_index],
            test_count=self.test_counts[fold_index],
            valid=self.fold_valid[fold_index],
            index=fold_index,
        )


@final
class ExperimentEvidence(StrictModule):
    """Observable chronology, overlap, purge, embargo, and replay evidence."""

    train_validation_disjoint: Array
    train_test_disjoint: Array
    validation_test_disjoint: Array
    chronological: Array
    label_overlap_removed: Array
    embargo_respected: Array
    purged_counts: Array
    embargoed_counts: Array
    active_fold_count: Array
    replay_equal: Array
    dataset_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


@final
class WalkForwardResult(StrictModule):
    """Out-of-sample predictions and losses; no portfolio or trade semantics."""

    predictions: Array
    losses: Array
    forecast_mask: Array
    validation_mask: Array
    test_mask: Array
    coefficients: Array
    intercepts: Array
    training_log_likelihood: Array
    training_rank: Array
    training_condition_number: Array
    training_count: Array
    fold_valid: Array
    numerical_status: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    dataset_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)
    estimator: str = eqx.field(static=True)
    loss: WalkForwardLoss = eqx.field(static=True)


def prepare_walk_forward(
    dataset: PreparedFeatureLabelDataset,
    definition: WalkForwardDefinition,
    /,
) -> tuple[WalkForwardPlan, ExperimentEvidence]:
    """Prepare chronological folds using full label intervals for overlap removal."""

    if not isinstance(dataset, PreparedFeatureLabelDataset):
        raise TypeError("dataset must be a PreparedFeatureLabelDataset.")
    if not isinstance(definition, WalkForwardDefinition):
        raise TypeError("definition must be a WalkForwardDefinition.")
    valid_times = jnp.where(
        dataset.row_valid,
        dataset.decision_times_ns,
        jnp.iinfo(jnp.int64).max,
    )
    first_time = jnp.min(valid_times)
    first_time = jnp.where(
        jnp.any(dataset.row_valid), first_time, jnp.asarray(0, dtype=jnp.int64)
    )
    fold_indices = jnp.arange(definition.fold_capacity, dtype=jnp.int64)
    training_span = jnp.asarray(definition.training_span_ns, dtype=jnp.int64)
    validation_span = jnp.asarray(definition.validation_span_ns, dtype=jnp.int64)
    test_span = jnp.asarray(definition.test_span_ns, dtype=jnp.int64)
    step_span = jnp.asarray(definition.step_ns, dtype=jnp.int64)
    purge_span = jnp.asarray(definition.purge_ns, dtype=jnp.int64)
    embargo_span = jnp.asarray(definition.embargo_ns, dtype=jnp.int64)

    train_end = first_time + training_span + fold_indices * step_span
    train_start = (
        jnp.broadcast_to(first_time, (definition.fold_capacity,))
        if definition.expanding
        else train_end - training_span
    )
    validation_start = train_end
    validation_end = validation_start + validation_span
    test_start = validation_end
    test_end = test_start + test_span
    embargo_boundary = validation_start - embargo_span
    evaluation_start = validation_start - purge_span

    row_valid = dataset.row_valid[None, :]
    decision = dataset.decision_times_ns[None, :]
    feature_start = dataset.feature_start_times_ns[None, :]
    label_end = dataset.label_end_times_ns[None, :]

    raw_train = (
        row_valid & (decision >= train_start[:, None]) & (decision < train_end[:, None])
    )
    purged_masks = raw_train & (
        (feature_start < test_end[:, None]) & (label_end > evaluation_start[:, None])
    )
    embargoed_masks = raw_train & ~purged_masks & (decision >= embargo_boundary[:, None])
    train_masks = raw_train & ~purged_masks & ~embargoed_masks
    validation_masks = (
        row_valid
        & (decision >= validation_start[:, None])
        & (decision < validation_end[:, None])
    )
    test_masks = (
        row_valid & (decision >= test_start[:, None]) & (decision < test_end[:, None])
    )
    train_counts = jnp.sum(train_masks, axis=-1).astype(jnp.int32)
    validation_counts = jnp.sum(validation_masks, axis=-1).astype(jnp.int32)
    test_counts = jnp.sum(test_masks, axis=-1).astype(jnp.int32)
    fold_valid = (
        (train_counts >= definition.minimum_training_rows)
        & (validation_counts > 0)
        & (test_counts > 0)
    )
    bounds = jnp.stack(
        (
            train_start,
            train_end,
            validation_start,
            validation_end,
            test_start,
            test_end,
        ),
        axis=-1,
    )
    plan_id = canonical_fingerprint(
        {
            "kind": "walk-forward-plan",
            "dataset": dataset.dataset_id,
            "definition": definition.definition_id,
        }
    )
    plan = WalkForwardPlan(
        train_mask=train_masks,
        validation_mask=validation_masks,
        test_mask=test_masks,
        purged_mask=purged_masks,
        embargoed_mask=embargoed_masks,
        fold_valid=fold_valid,
        fold_bounds_ns=bounds,
        training_counts=train_counts,
        validation_counts=validation_counts,
        test_counts=test_counts,
        dataset_id=dataset.dataset_id,
        definition_id=definition.definition_id,
        plan_id=plan_id,
        fold_capacity=definition.fold_capacity,
        row_capacity=dataset.row_capacity,
    )
    train_validation_disjoint = ~jnp.any(train_masks & validation_masks, axis=-1)
    train_test_disjoint = ~jnp.any(train_masks & test_masks, axis=-1)
    validation_test_disjoint = ~jnp.any(validation_masks & test_masks, axis=-1)
    chronological = bounds[:, 1] <= bounds[:, 2]
    overlap_remaining = train_masks & (
        (dataset.feature_start_times_ns[None, :] < bounds[:, 5, None])
        & (dataset.label_end_times_ns[None, :] > bounds[:, 2, None] - definition.purge_ns)
    )
    embargo_remaining = train_masks & (
        dataset.decision_times_ns[None, :] >= bounds[:, 2, None] - definition.embargo_ns
    )
    evidence = ExperimentEvidence(
        train_validation_disjoint=train_validation_disjoint,
        train_test_disjoint=train_test_disjoint,
        validation_test_disjoint=validation_test_disjoint,
        chronological=chronological,
        label_overlap_removed=~jnp.any(overlap_remaining, axis=-1),
        embargo_respected=~jnp.any(embargo_remaining, axis=-1),
        purged_counts=jnp.sum(purged_masks, axis=-1).astype(jnp.int32),
        embargoed_counts=jnp.sum(embargoed_masks, axis=-1).astype(jnp.int32),
        active_fold_count=jnp.sum(fold_valid).astype(jnp.int32),
        replay_equal=jnp.asarray(True),
        dataset_id=dataset.dataset_id,
        plan_id=plan_id,
    )
    return plan, evidence


def _resolve_walk_forward_estimator(
    estimator: WalkForwardEstimator | StrictModule,
    /,
) -> tuple[WalkForwardEstimator | None, _FoldEstimatorCallable | None, str, str]:
    if isinstance(estimator, StrictModule):
        if not callable(estimator):
            raise TypeError(
                "Custom walk-forward estimator must be a callable StrictModule."
            )
        if isinstance(estimator, AbstractWalkForwardEstimator):
            if not isinstance(estimator.estimator_id, str) or not estimator.estimator_id:
                raise ValueError("estimator_id must be a non-empty string.")
            label = estimator.estimator_id
        else:
            label = f"{type(estimator).__module__}.{type(estimator).__qualname__}"
        fingerprint = canonical_fingerprint(
            {
                "kind": "custom-walk-forward-estimator",
                "label": label,
                "type": f"{type(estimator).__module__}.{type(estimator).__qualname__}",
                "structure": str(jax.tree_util.tree_structure(estimator)),
                "arrays": compact_array_tree_fingerprint(estimator),
            }
        )
        return None, cast(_FoldEstimatorCallable, estimator), label, fingerprint
    parsed = parse(estimator, WalkForwardEstimator, "estimator")
    return parsed, None, parsed, parsed


def _fit_linear_fold(
    dataset: PreparedFeatureLabelDataset,
    train: Array,
    ridge: float,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    design = jnp.concatenate(
        (
            jnp.ones((dataset.row_capacity, 1), dtype=dataset.features.dtype),
            dataset.features,
        ),
        axis=-1,
    )
    fit = solve_weighted_least_squares(
        design,
        dataset.labels,
        mask=train,
        ridge=ridge,
        min_samples=dataset.feature_count + 2,
        max_features=dataset.feature_count + 1,
    )
    parameter = fit.raw_coefficients
    prediction = design @ parameter
    return (
        prediction,
        parameter[1:],
        parameter[0],
        fit.rank,
        fit.condition_number,
        fit.status,
    )


def _fit_mean_fold(
    dataset: PreparedFeatureLabelDataset,
    train: Array,
    training_count: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    count = jnp.maximum(jnp.sum(train), 1).astype(dataset.labels.dtype)
    mean = jnp.sum(jnp.where(train, dataset.labels, 0.0)) / count
    prediction = jnp.full(dataset.labels.shape, mean)
    slope = jnp.zeros((dataset.feature_count,), dtype=dataset.features.dtype)
    rank = jnp.asarray(1, dtype=jnp.int32)
    condition = jnp.asarray(1.0, dtype=dataset.labels.dtype)
    numerical_status = jnp.where(training_count > 0, 0, 1).astype(jnp.int32)
    return prediction, slope, mean, rank, condition, numerical_status


def _fit_custom_fold(
    custom_estimator: _FoldEstimatorCallable,
    dataset: PreparedFeatureLabelDataset,
    train: Array,
    forecast: Array,
    training_count: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    # Zero out non-training labels so custom estimators cannot inspect validation/test targets.
    masked_labels = jnp.where(
        train, dataset.labels, jnp.asarray(0.0, dtype=dataset.labels.dtype)
    )
    raw_fit = custom_estimator(dataset.features, masked_labels, train)
    if isinstance(raw_fit, WalkForwardFoldFit):
        prediction = jnp.asarray(raw_fit.predictions, dtype=dataset.labels.dtype)
        slope = (
            jnp.zeros((dataset.feature_count,), dtype=dataset.features.dtype)
            if raw_fit.coefficients is None
            else jnp.asarray(raw_fit.coefficients, dtype=dataset.features.dtype)
        )
        intercept = (
            jnp.asarray(0.0, dtype=dataset.labels.dtype)
            if raw_fit.intercept is None
            else jnp.asarray(raw_fit.intercept, dtype=dataset.labels.dtype)
        )
        rank = (
            jnp.asarray(0, dtype=jnp.int32)
            if raw_fit.rank is None
            else jnp.asarray(raw_fit.rank, dtype=jnp.int32)
        )
        condition = (
            jnp.asarray(jnp.nan, dtype=dataset.labels.dtype)
            if raw_fit.condition_number is None
            else jnp.asarray(raw_fit.condition_number, dtype=dataset.labels.dtype)
        )
        explicit_status = (
            None
            if raw_fit.numerical_status is None
            else jnp.asarray(raw_fit.numerical_status, dtype=jnp.int32)
        )
    else:
        prediction = jnp.asarray(raw_fit, dtype=dataset.labels.dtype)
        slope = jnp.zeros((dataset.feature_count,), dtype=dataset.features.dtype)
        intercept = jnp.asarray(0.0, dtype=dataset.labels.dtype)
        rank = jnp.asarray(0, dtype=jnp.int32)
        condition = jnp.asarray(jnp.nan, dtype=dataset.labels.dtype)
        explicit_status = None
    if prediction.shape != dataset.labels.shape:
        raise ValueError(
            "Custom walk-forward estimator predictions must match dataset.labels shape."
        )
    if slope.shape != (dataset.feature_count,):
        raise ValueError(
            "Custom walk-forward estimator coefficients must have shape (feature_count,)."
        )
    if intercept.shape != () or rank.shape != () or condition.shape != ():
        raise ValueError(
            "Custom walk-forward estimator scalar diagnostics must have shape ()."
        )
    if explicit_status is None:
        pred_finite = jnp.all(jnp.where(train | forecast, jnp.isfinite(prediction), True))
        numerical_status = jnp.where((training_count > 0) & pred_finite, 0, 1).astype(
            jnp.int32
        )
    else:
        if explicit_status.shape != ():
            raise ValueError(
                "Custom walk-forward estimator numerical_status must be a scalar."
            )
        numerical_status = explicit_status
    return prediction, slope, intercept, rank, condition, numerical_status


def _fold_training_log_likelihood(
    labels: Array,
    prediction: Array,
    train: Array,
    training_count: Array,
    /,
) -> Array:
    training_residual = labels - prediction
    denom = jnp.maximum(
        training_count, jnp.asarray(1, dtype=training_count.dtype)
    ).astype(labels.dtype)
    variance = jnp.sum(jnp.where(train, jnp.square(training_residual), 0.0)) / denom
    variance = jnp.maximum(variance, jnp.finfo(labels.dtype).tiny)
    return jnp.sum(
        jnp.where(
            train,
            -0.5
            * (
                jnp.log(2.0 * jnp.pi * variance)
                + jnp.square(training_residual) / variance
            ),
            0.0,
        )
    )


def evaluate_walk_forward(
    dataset: PreparedFeatureLabelDataset,
    plan: WalkForwardPlan,
    /,
    *,
    estimator: WalkForwardEstimator | StrictModule = "linear",
    loss: WalkForwardLoss = "squared",
    ridge: float = 0.0,
) -> WalkForwardResult:
    """Fit each fold on training rows and retain validation/test forecasts separately."""

    if not isinstance(dataset, PreparedFeatureLabelDataset):
        raise TypeError("dataset must be a PreparedFeatureLabelDataset.")
    if not isinstance(plan, WalkForwardPlan):
        raise TypeError("plan must be a WalkForwardPlan.")
    if plan.dataset_id != dataset.dataset_id or plan.row_capacity != dataset.row_capacity:
        raise ValueError("plan and dataset identities/shapes must match.")
    builtin_estimator, custom_estimator, estimator_label, estimator_key = (
        _resolve_walk_forward_estimator(estimator)
    )
    loss = parse(loss, WalkForwardLoss, "loss")
    ridge_ = float(ridge)
    if ridge_ < 0.0:
        raise ValueError("ridge must be nonnegative.")
    predictions = jnp.zeros(
        (plan.fold_capacity, plan.row_capacity), dtype=dataset.labels.dtype
    )
    losses = jnp.zeros_like(predictions)
    forecast_mask = jnp.zeros_like(plan.train_mask)
    coefficients = jnp.zeros(
        (plan.fold_capacity, dataset.feature_count), dtype=dataset.features.dtype
    )
    intercepts = jnp.zeros((plan.fold_capacity,), dtype=dataset.labels.dtype)
    likelihood = jnp.zeros((plan.fold_capacity,), dtype=dataset.labels.dtype)
    ranks = jnp.zeros((plan.fold_capacity,), dtype=jnp.int32)
    conditions = jnp.full((plan.fold_capacity,), jnp.inf, dtype=dataset.labels.dtype)
    statuses = jnp.ones((plan.fold_capacity,), dtype=jnp.int32)
    for fold in range(plan.fold_capacity):
        train = plan.train_mask[fold]
        forecast = (plan.validation_mask[fold] | plan.test_mask[fold]) & plan.fold_valid[
            fold
        ]
        if custom_estimator is not None:
            prediction, slope, intercept, rank, condition, numerical_status = (
                _fit_custom_fold(
                    custom_estimator,
                    dataset,
                    train,
                    forecast,
                    plan.training_counts[fold],
                )
            )
        else:
            if builtin_estimator is None:
                raise RuntimeError("Unresolved walk-forward estimator.")
            match builtin_estimator:
                case "linear":
                    prediction, slope, intercept, rank, condition, numerical_status = (
                        _fit_linear_fold(dataset, train, ridge_)
                    )
                case "mean":
                    prediction, slope, intercept, rank, condition, numerical_status = (
                        _fit_mean_fold(dataset, train, plan.training_counts[fold])
                    )
                case _:
                    assert_never(builtin_estimator)
        log_likelihood = _fold_training_log_likelihood(
            dataset.labels, prediction, train, plan.training_counts[fold]
        )
        error = prediction - dataset.labels
        match loss:
            case "squared":
                fold_loss = jnp.square(error)
            case "absolute":
                fold_loss = jnp.abs(error)
            case _:
                assert_never(loss)
        predictions = predictions.at[fold].set(jnp.where(forecast, prediction, 0.0))
        losses = losses.at[fold].set(jnp.where(forecast, fold_loss, 0.0))
        forecast_mask = forecast_mask.at[fold].set(forecast)
        coefficients = coefficients.at[fold].set(slope)
        intercepts = intercepts.at[fold].set(intercept)
        likelihood = likelihood.at[fold].set(log_likelihood)
        ranks = ranks.at[fold].set(rank)
        conditions = conditions.at[fold].set(condition)
        statuses = statuses.at[fold].set(numerical_status)
    result_id = canonical_fingerprint(
        {
            "kind": "walk-forward-result",
            "dataset": dataset.dataset_id,
            "plan": plan.plan_id,
            "estimator": estimator_key,
            "loss": loss,
            "ridge": ridge_,
        }
    )
    return WalkForwardResult(
        predictions=predictions,
        losses=losses,
        forecast_mask=forecast_mask,
        validation_mask=plan.validation_mask & plan.fold_valid[:, None],
        test_mask=plan.test_mask & plan.fold_valid[:, None],
        coefficients=coefficients,
        intercepts=intercepts,
        training_log_likelihood=likelihood,
        training_rank=ranks,
        training_condition_number=conditions,
        training_count=plan.training_counts,
        fold_valid=plan.fold_valid,
        numerical_status=statuses,
        evidence=FinanceEvidenceBinding(
            (
                canonical_fingerprint(
                    {"kind": "walk-forward-data-evidence", "dataset": dataset.dataset_id}
                ),
            ),
            (
                canonical_fingerprint(
                    {
                        "kind": "walk-forward-model-evidence",
                        "estimator": estimator_key,
                        "loss": loss,
                    }
                ),
            ),
            (
                canonical_fingerprint(
                    {
                        "kind": "walk-forward-numerical-evidence",
                        "statuses": tuple(statuses.tolist()),
                    }
                ),
            ),
            (
                canonical_fingerprint(
                    {"kind": "walk-forward-use-evidence", "trade_emission": False}
                ),
            ),
        ),
        dataset_id=dataset.dataset_id,
        plan_id=plan.plan_id,
        result_id=result_id,
        estimator=estimator_label,
        loss=loss,
    )


@final
class IndexWalkForwardPlan(StrictModule):
    """Index-based rolling or anchored walk-forward schedule with embargo."""

    training_window: int = eqx.field(static=True)
    test_window: int = eqx.field(static=True)
    step: int = eqx.field(static=True)
    embargo: int = eqx.field(static=True)
    anchored: bool = eqx.field(static=True)

    def __init__(
        self,
        training_window: int,
        test_window: int,
        /,
        *,
        step: int | None = None,
        embargo: int = 0,
        anchored: bool = False,
    ) -> None:
        raw_step = test_window if step is None else step
        if any(
            isinstance(value, bool)
            for value in (training_window, test_window, raw_step, embargo)
        ):
            raise TypeError("Backtest window sizes must be integers.")
        if not isinstance(anchored, bool):
            raise TypeError("anchored must be a boolean.")
        training = int(training_window)
        test = int(test_window)
        step_ = int(raw_step)
        embargo_ = int(embargo)
        if training <= 0 or test <= 0 or step_ < test or embargo_ < 0:
            raise ValueError(
                "Backtest windows must be positive, step must prevent overlapping tests, "
                "and embargo must be non-negative."
            )
        self.training_window, self.test_window = training, test
        self.step, self.embargo, self.anchored = step_, embargo_, bool(anchored)


@final
class WalkForwardSplit(StrictModule):
    """Half-open index bounds ``[train_start, train_stop)`` and ``[test_start, test_stop)``."""

    train_start: int = eqx.field(static=True)
    train_stop: int = eqx.field(static=True)
    test_start: int = eqx.field(static=True)
    test_stop: int = eqx.field(static=True)

    def __init__(
        self, train_start: int, train_stop: int, test_start: int, test_stop: int, /
    ) -> None:
        raw = (train_start, train_stop, test_start, test_stop)
        if any(isinstance(value, bool) for value in raw):
            raise TypeError("Split indices must be integers.")
        values = tuple(int(value) for value in raw)
        if values[0] < 0 or not values[0] < values[1] <= values[2] < values[3]:
            raise ValueError(
                "Split indices require train_start < train_stop <= test_start < test_stop."
            )
        self.train_start, self.train_stop, self.test_start, self.test_stop = values


@final
class BacktestDecisions(StrictModule):
    """Precomputed portfolio weights with explicit training information cutoffs."""

    weights: Array
    information_end_indices: Array

    def __init__(self, weights: ArrayLike, information_end_indices: ArrayLike, /) -> None:
        weights_ = jnp.asarray(weights)
        information = jnp.asarray(information_end_indices)
        if weights_.ndim != 2 or 0 in weights_.shape:
            raise ValueError("weights must have shape (split, asset).")
        if information.shape != (weights_.shape[0],) or not jnp.issubdtype(
            information.dtype, jnp.integer
        ):
            raise TypeError("information_end_indices must be one integer per split.")
        weights_ = weights_.astype(inexact_result_type(weights_))
        if not np.all(np.isfinite(np.asarray(weights_))):
            raise ValueError("Backtest decision weights must be finite.")
        self.weights = weights_
        self.information_end_indices = information.astype(jnp.int32)


@final
class IndexWalkForwardResult(StrictModule):
    """Realized out-of-sample return path and wealth for an index walk-forward plan."""

    out_of_sample_returns: Array
    wealth: Array
    observation_indices: Array
    split_index: Array
    split_returns: Array
    valid: Array
    splits: tuple[WalkForwardSplit, ...] = eqx.field(static=True)


@final
class NestedBacktestPlan(StrictModule):
    """Outer/inner index walk-forward topology for leakage-free model selection."""

    outer: IndexWalkForwardPlan
    inner: IndexWalkForwardPlan

    @checked
    def __init__(
        self, outer: IndexWalkForwardPlan, inner: IndexWalkForwardPlan, /
    ) -> None:
        self.outer, self.inner = outer, inner


@final
class NestedBacktestSplits(StrictModule):
    """Materialized outer splits and inner splits strictly contained in outer training windows."""

    outer: tuple[WalkForwardSplit, ...] = eqx.field(static=True)
    inner: tuple[tuple[WalkForwardSplit, ...], ...] = eqx.field(static=True)


@final
class NestedBacktestDecisions(StrictModule):
    """Precomputed inner candidates and outer refits with explicit information cutoffs."""

    inner_weights: Array
    inner_information_end_indices: Array
    outer_candidate_weights: Array
    outer_information_end_indices: Array

    def __init__(
        self,
        inner_weights: ArrayLike,
        inner_information_end_indices: ArrayLike,
        outer_candidate_weights: ArrayLike,
        outer_information_end_indices: ArrayLike,
        /,
    ) -> None:
        inner = jnp.asarray(inner_weights)
        inner_information = jnp.asarray(inner_information_end_indices)
        outer = jnp.asarray(outer_candidate_weights, dtype=inner.dtype)
        outer_information = jnp.asarray(outer_information_end_indices)
        if inner.ndim != 4 or 0 in inner.shape:
            raise ValueError(
                "inner_weights must have shape (outer, inner, candidate, asset)."
            )
        if inner_information.shape != inner.shape[:-1] or not jnp.issubdtype(
            inner_information.dtype, jnp.integer
        ):
            raise TypeError("inner information cutoffs must match inner candidates.")
        expected_outer = (inner.shape[0], inner.shape[2], inner.shape[3])
        if outer.shape != expected_outer:
            raise ValueError(
                "outer_candidate_weights must have shape (outer, candidate, asset)."
            )
        if outer_information.shape != expected_outer[:-1] or not jnp.issubdtype(
            outer_information.dtype, jnp.integer
        ):
            raise TypeError("outer information cutoffs must match outer candidates.")
        inner = inner.astype(inexact_result_type(inner, outer))
        outer = outer.astype(inner.dtype)
        if not np.all(np.isfinite(np.asarray(inner))) or not np.all(
            np.isfinite(np.asarray(outer))
        ):
            raise ValueError("Nested decision weights must be finite.")
        self.inner_weights, self.outer_candidate_weights = inner, outer
        self.inner_information_end_indices = inner_information.astype(jnp.int32)
        self.outer_information_end_indices = outer_information.astype(jnp.int32)


@final
class NestedBacktestResult(StrictModule):
    """Outer out-of-sample returns, inner scores, and selected candidate indices."""

    out_of_sample_returns: Array
    wealth: Array
    selected_candidate: Array
    inner_scores: Array
    observation_indices: Array
    valid: Array
    splits: NestedBacktestSplits = eqx.field(static=True)


def _validate_asset_returns(asset_returns: ArrayLike, /) -> Array:
    returns = jnp.asarray(asset_returns)
    if returns.ndim != 2 or 0 in returns.shape:
        raise ValueError("asset_returns must have shape (observation, asset).")
    returns = returns.astype(inexact_result_type(returns))
    if not np.all(np.isfinite(np.asarray(returns))):
        raise ValueError("asset_returns must be finite.")
    return returns


@checked
def walk_forward_splits(
    length: int, plan: IndexWalkForwardPlan, /
) -> tuple[WalkForwardSplit, ...]:
    """Construct deterministic, non-overlapping, embargoed out-of-sample splits."""

    observations = int(length)
    if isinstance(length, bool) or observations <= 0:
        raise ValueError("length must be a positive integer.")
    splits: list[WalkForwardSplit] = []
    train_stop = plan.training_window
    while train_stop + plan.embargo + plan.test_window <= observations:
        train_start = 0 if plan.anchored else train_stop - plan.training_window
        test_start = train_stop + plan.embargo
        splits.append(
            WalkForwardSplit(
                train_start,
                train_stop,
                test_start,
                test_start + plan.test_window,
            )
        )
        train_stop += plan.step
    if not splits:
        raise ValueError("The series is too short for one requested walk-forward split.")
    return tuple(splits)


@checked
def validate_no_lookahead(
    splits: tuple[WalkForwardSplit, ...],
    decisions: BacktestDecisions,
    /,
) -> None:
    """Reject decisions whose information cutoff reaches beyond their train window."""

    if any(not isinstance(split, WalkForwardSplit) for split in splits):
        raise TypeError("splits must contain WalkForwardSplit values.")
    if decisions.weights.shape[0] != len(splits):
        raise ValueError("There must be one decision per split.")
    information = np.asarray(decisions.information_end_indices)
    for index, split in enumerate(splits):
        if (
            information[index] < split.train_start
            or information[index] >= split.train_stop
        ):
            raise ValueError(
                "Decision information must end inside its training window and before test data."
            )


@checked
def evaluate_index_walk_forward(
    asset_returns: ArrayLike,
    plan: IndexWalkForwardPlan,
    decisions: BacktestDecisions,
    /,
    *,
    initial_wealth: float = 1.0,
) -> IndexWalkForwardResult:
    """Evaluate externally produced decisions strictly on their held-out index windows."""

    returns = _validate_asset_returns(asset_returns)
    if decisions.weights.shape[1] != returns.shape[1]:
        raise ValueError("Decision and return asset axes must match.")
    wealth0 = float(initial_wealth)
    if not np.isfinite(wealth0) or wealth0 <= 0.0:
        raise ValueError("initial_wealth must be finite and positive.")
    splits = walk_forward_splits(returns.shape[0], plan)
    validate_no_lookahead(splits, decisions)
    dtype = inexact_result_type(returns, decisions.weights)
    returns_ = returns.astype(dtype)
    weights_ = decisions.weights.astype(dtype)
    windows = jnp.stack(
        tuple(returns_[split.test_start : split.test_stop] for split in splits)
    )
    segments = contract("sta,sa->st", windows, weights_)
    out = segments.reshape(-1)
    one = jnp.asarray(1.0, dtype=dtype)
    split_returns = jnp.prod(one + segments, axis=1) - one
    indices = jnp.concatenate(
        tuple(
            jnp.arange(split.test_start, split.test_stop, dtype=jnp.int32)
            for split in splits
        )
    )
    labels = jnp.repeat(
        jnp.arange(len(splits), dtype=jnp.int32),
        plan.test_window,
    )
    wealth = jnp.asarray(wealth0, dtype=dtype) * jnp.cumprod(one + out)
    valid = jnp.all(jnp.isfinite(wealth)) & jnp.all(
        one + out > jnp.asarray(0.0, dtype=dtype)
    )
    return IndexWalkForwardResult(
        out_of_sample_returns=out,
        wealth=wealth,
        observation_indices=indices,
        split_index=labels,
        split_returns=split_returns,
        valid=valid,
        splits=splits,
    )


@checked
def nested_backtest_splits(
    length: int, plan: NestedBacktestPlan, /
) -> NestedBacktestSplits:
    """Create inner splits contained wholly inside each outer training window."""

    outer = walk_forward_splits(length, plan.outer)
    all_inner: list[tuple[WalkForwardSplit, ...]] = []
    for split in outer:
        local_length = split.train_stop - split.train_start
        local = walk_forward_splits(local_length, plan.inner)
        translated = tuple(
            WalkForwardSplit(
                item.train_start + split.train_start,
                item.train_stop + split.train_start,
                item.test_start + split.train_start,
                item.test_stop + split.train_start,
            )
            for item in local
        )
        if any(item.test_stop > split.train_stop for item in translated):
            raise ValueError("An inner split escaped its outer training window.")
        all_inner.append(translated)
    return NestedBacktestSplits(outer=outer, inner=tuple(all_inner))


def _validate_nested_inner_cutoffs(
    splits: NestedBacktestSplits,
    inner_information: np.ndarray,
    /,
) -> None:
    for outer_index, inner_group in enumerate(splits.inner):
        for inner_index, inner in enumerate(inner_group):
            cutoffs = inner_information[outer_index, inner_index]
            if np.any((cutoffs < inner.train_start) | (cutoffs >= inner.train_stop)):
                raise ValueError(
                    "An inner candidate uses information outside its inner training window."
                )


@checked
def evaluate_nested_backtest(
    asset_returns: ArrayLike,
    plan: NestedBacktestPlan,
    decisions: NestedBacktestDecisions,
    /,
    *,
    initial_wealth: float = 1.0,
) -> NestedBacktestResult:
    """Select each outer candidate on inner holdouts, then evaluate outer holdouts."""

    wealth0 = float(initial_wealth)
    if not np.isfinite(wealth0) or wealth0 <= 0.0:
        raise ValueError("initial_wealth must be finite and positive.")
    returns = _validate_asset_returns(asset_returns)
    splits = nested_backtest_splits(returns.shape[0], plan)
    outer_count = len(splits.outer)
    inner_counts = tuple(len(group) for group in splits.inner)
    if len(set(inner_counts)) != 1:
        raise ValueError(
            "Nested decision tensors require equal inner split counts; use rolling outer windows."
        )
    inner_count = inner_counts[0]
    if decisions.inner_weights.shape[:2] != (outer_count, inner_count):
        raise ValueError("Nested decisions do not match the generated split topology.")
    if decisions.inner_weights.shape[-1] != returns.shape[1]:
        raise ValueError("Nested decision and return asset axes must match.")
    if decisions.outer_candidate_weights.shape[0] != outer_count:
        raise ValueError("There must be one outer candidate bank per outer split.")

    inner_information = np.asarray(decisions.inner_information_end_indices)
    outer_information = np.asarray(decisions.outer_information_end_indices)
    _validate_nested_inner_cutoffs(splits, inner_information)

    dtype = inexact_result_type(
        returns, decisions.inner_weights, decisions.outer_candidate_weights
    )
    returns_ = returns.astype(dtype)
    inner_weights = decisions.inner_weights.astype(dtype)
    outer_candidate_weights = decisions.outer_candidate_weights.astype(dtype)

    inner_windows = jnp.stack(
        tuple(
            jnp.stack(
                tuple(
                    returns_[inner.test_start : inner.test_stop] for inner in inner_group
                )
            )
            for inner_group in splits.inner
        )
    )
    inner_paths = contract("oita,oica->oitc", inner_windows, inner_weights)
    inner_scores = jnp.mean(jnp.mean(inner_paths, axis=2), axis=1)
    selected = jnp.argmax(inner_scores, axis=-1).astype(jnp.int32)
    selected_host = np.asarray(selected)
    for outer_index, outer in enumerate(splits.outer):
        cutoff = int(outer_information[outer_index, int(selected_host[outer_index])])
        if cutoff < outer.train_start or cutoff >= outer.train_stop:
            raise ValueError(
                "An outer refit uses information outside its outer training window."
            )

    chosen_weights = outer_candidate_weights[
        jnp.arange(outer_count, dtype=jnp.int32), selected
    ]
    outer_windows = jnp.stack(
        tuple(returns_[outer.test_start : outer.test_stop] for outer in splits.outer)
    )
    out = contract("ota,oa->ot", outer_windows, chosen_weights).reshape(-1)
    observation_indices = jnp.concatenate(
        tuple(
            jnp.arange(outer.test_start, outer.test_stop, dtype=jnp.int32)
            for outer in splits.outer
        )
    )
    one = jnp.asarray(1.0, dtype=dtype)
    wealth = jnp.asarray(wealth0, dtype=dtype) * jnp.cumprod(one + out)
    valid = jnp.all(jnp.isfinite(wealth)) & jnp.all(
        one + out > jnp.asarray(0.0, dtype=dtype)
    )
    return NestedBacktestResult(
        out_of_sample_returns=out,
        wealth=wealth,
        selected_candidate=selected,
        inner_scores=inner_scores,
        observation_indices=observation_indices,
        valid=valid,
        splits=splits,
    )


__all__ = [
    "AbstractWalkForwardEstimator",
    "BacktestDecisions",
    "ExperimentEvidence",
    "IndexWalkForwardPlan",
    "IndexWalkForwardResult",
    "NestedBacktestDecisions",
    "NestedBacktestPlan",
    "NestedBacktestResult",
    "NestedBacktestSplits",
    "WalkForwardDefinition",
    "WalkForwardEstimator",
    "WalkForwardFold",
    "WalkForwardFoldFit",
    "WalkForwardLoss",
    "WalkForwardPlan",
    "WalkForwardResult",
    "WalkForwardSplit",
    "evaluate_index_walk_forward",
    "evaluate_nested_backtest",
    "evaluate_walk_forward",
    "nested_backtest_splits",
    "prepare_walk_forward",
    "validate_no_lookahead",
    "walk_forward_splits",
]
