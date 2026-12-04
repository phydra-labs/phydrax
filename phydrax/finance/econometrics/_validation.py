#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Anti-overfitting validation, multiple-testing checks, and causal-clock auditing.

Provides market-agnostic statistical validation primitives for historical (P-law)
evaluation:

- Combinatorial Purged Cross-Validation (CPCV) with exact label-interval purging,
  post-test embargo, and exact backtest path reconstruction;
- Probability of Backtest Overfitting (PBO; Bailey, Borwein, Lopez de Prado, Zhu 2015);
- Deflated Sharpe Ratio (DSR; Bailey & Lopez de Prado 2014) with Lo (2002)
  autocorrelation adjustment and ``HypothesisFamilyDefinition`` integration;
- Stationary block-bootstrap multiple-testing reality checks: White's Reality Check
  (White 2000), Hansen's Superior Predictive Ability test (Hansen 2005), and the
  Model Confidence Set (Hansen, Lunde & Nason 2011);
- Structural causal-clock trace and future-perturbation causality auditors.

All outputs are diagnostic statistical evidence under a physical/statistical law
and carry explicit non-trade-emission bindings.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import assert_never, cast, final, Literal

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.scipy.special import ndtr, ndtri
from jax.typing import ArrayLike

from ..._dtype_names import inexact_result_type
from ..._fingerprint import canonical_fingerprint, compact_array_tree_fingerprint
from ..._strict import StrictModule
from ..._validation import (
    finite_real_scalar,
    nonnegative_integer,
    positive_integer,
    unique_identifiers,
)
from ...typing import checked, parse, PRNGKey
from ..core import FinanceEvidenceBinding, PhysicalLaw
from ._experiments import WalkForwardFoldFit, WalkForwardLoss
from ._inference import HypothesisFamilyDefinition


type CPCVScoreMetric = Literal["sharpe", "mean", "sum"]
type CPCVEvaluationMode = Literal["matrix", "estimator"]
type RealityCheckMethod = Literal["white_rc", "hansen_spa"]
type MCSStatistic = Literal["range", "max"]
type CausalAuditKind = Literal["clock_trace", "estimator_perturbation"]
type _CPCVEstimatorCallable = Callable[
    [Array, Array, Array], ArrayLike | WalkForwardFoldFit
]

VALIDATION_STATUS_OK = 0
VALIDATION_STATUS_DEGENERATE = 1
VALIDATION_STATUS_NONFINITE = 2

_EULER_MASCHERONI = 0.5772156649015328606
_EULER_E = math.e
_MCS_BATCH_SIZE = 32


# ---------------------------------------------------------------------------
# Shared validation & evidence helpers
# ---------------------------------------------------------------------------


def _validation_evidence(
    route: str,
    data_payload: dict[str, object],
    model_payload: dict[str, object],
    numerical_payload: dict[str, object],
    law: PhysicalLaw | None,
    /,
) -> FinanceEvidenceBinding:
    law_id = None if law is None else law.law_id
    return FinanceEvidenceBinding(
        (
            canonical_fingerprint(
                {
                    "kind": "validation-data-evidence",
                    "route": route,
                    "law_id": law_id,
                    **data_payload,
                }
            ),
        ),
        (
            canonical_fingerprint(
                {
                    "kind": "validation-model-evidence",
                    "route": route,
                    **model_payload,
                }
            ),
        ),
        (
            canonical_fingerprint(
                {
                    "kind": "validation-numerical-evidence",
                    "route": route,
                    **numerical_payload,
                }
            ),
        ),
        (
            canonical_fingerprint(
                {
                    "kind": "validation-use-evidence",
                    "route": route,
                    "trade_emission": False,
                    "candidate_non_claim": True,
                }
            ),
        ),
    )


def _as_real_float_array(value: ArrayLike, name: str, /) -> Array:
    raw = jnp.asarray(value)
    if jnp.issubdtype(raw.dtype, jnp.complexfloating) or raw.dtype == jnp.dtype(
        jnp.bool_
    ):
        raise TypeError(f"{name} must be a real numeric array.")
    dtype = inexact_result_type(raw)
    return raw.astype(dtype)


def _as_int64_timestamps(value: ArrayLike, name: str, /) -> Array:
    raw = jnp.asarray(value)
    if raw.dtype == jnp.dtype(jnp.bool_) or not jnp.issubdtype(raw.dtype, jnp.integer):
        raise TypeError(f"{name} must be an integer timestamp array.")
    return raw.astype(jnp.int64)


def _require_bool(value: object, name: str, /) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a boolean.")
    return value


def _positive_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return resolved


def _nonnegative_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return resolved


def _open_unit_interval(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if not 0.0 < resolved < 1.0:
        raise ValueError(f"{name} must lie strictly between zero and one.")
    return resolved


def _validate_bootstrap_params(
    num_bootstrap: int,
    mean_block_length: float,
    /,
) -> tuple[int, float]:
    draws = positive_integer(num_bootstrap, "num_bootstrap")
    block_length = finite_real_scalar(mean_block_length, "mean_block_length")
    if block_length < 1.0:
        raise ValueError("mean_block_length must be at least 1.0.")
    return draws, block_length


def _next_power_of_two(n: int, /) -> int:
    power = 1
    while power < n:
        power <<= 1
    return power


# ---------------------------------------------------------------------------
# 1. Combinatorial Purged Cross-Validation (CPCV)
# ---------------------------------------------------------------------------


@final
class CPCVPlan(StrictModule):
    """Specification for Combinatorial Purged Cross-Validation (CPCV)."""

    n_groups: int = eqx.field(static=True)
    n_test_groups: int = eqx.field(static=True)
    embargo_ns: int = eqx.field(static=True)
    embargo_bars: int = eqx.field(static=True)
    purge_ns: int = eqx.field(static=True)
    minimum_training_rows: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        n_groups: int = 6,
        n_test_groups: int = 2,
        embargo_ns: int = 0,
        embargo_bars: int = 0,
        purge_ns: int = 0,
        minimum_training_rows: int = 1,
    ) -> None:
        groups = positive_integer(n_groups, "n_groups")
        test_groups = positive_integer(n_test_groups, "n_test_groups")
        if groups < 2:
            raise ValueError("n_groups must be at least 2.")
        if not 1 <= test_groups < groups:
            raise ValueError("n_test_groups must satisfy 1 <= n_test_groups < n_groups.")
        embargo_time = nonnegative_integer(embargo_ns, "embargo_ns")
        embargo_count = nonnegative_integer(embargo_bars, "embargo_bars")
        purge_time = nonnegative_integer(purge_ns, "purge_ns")
        min_train = positive_integer(minimum_training_rows, "minimum_training_rows")
        self.n_groups = groups
        self.n_test_groups = test_groups
        self.embargo_ns = embargo_time
        self.embargo_bars = embargo_count
        self.purge_ns = purge_time
        self.minimum_training_rows = min_train
        self.plan_id = canonical_fingerprint(
            {
                "kind": "cpcv-plan",
                "n_groups": groups,
                "n_test_groups": test_groups,
                "embargo_ns": embargo_time,
                "embargo_bars": embargo_count,
                "purge_ns": purge_time,
                "minimum_training_rows": min_train,
            }
        )

    @property
    def num_splits(self) -> int:
        """Exact number of combinatorial splits C(N, k)."""
        return math.comb(self.n_groups, self.n_test_groups)

    @property
    def num_paths(self) -> int:
        """Exact number of reconstructed backtest paths (k / N) * C(N, k)."""
        return (self.num_splits * self.n_test_groups) // self.n_groups


@final
class CPCVSplit(StrictModule):
    """One materialized combinatorial split with purge and embargo masks."""

    train_mask: Array
    test_mask: Array
    purged_mask: Array
    embargoed_mask: Array
    train_count: Array
    test_count: Array
    purged_count: Array
    embargoed_count: Array
    valid: Array
    index: int = eqx.field(static=True)
    test_groups: tuple[int, ...] = eqx.field(static=True)


@final
class PreparedCPCV(StrictModule):
    """Materialized CPCV masks, path reconstruction map, and leakage checks."""

    observation_times_ns: Array
    label_end_times_ns: Array
    row_valid: Array
    group_ids: Array
    train_mask: Array
    test_mask: Array
    purged_mask: Array
    embargoed_mask: Array
    train_counts: Array
    test_counts: Array
    purged_counts: Array
    embargoed_counts: Array
    split_valid: Array
    path_split_map: Array
    path_observation_split_map: Array
    train_test_disjoint: Array
    label_overlap_removed: Array
    embargo_respected: Array
    plan: CPCVPlan = eqx.field(static=True)
    group_bounds: tuple[tuple[int, int], ...] = eqx.field(static=True)
    test_group_combinations: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    num_observations: int = eqx.field(static=True)
    num_splits: int = eqx.field(static=True)
    num_paths: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    def split(self, index: int, /) -> CPCVSplit:
        """Return the materialized masks and counts for split ``index``."""
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("split index must be an integer.")
        if not 0 <= index < self.num_splits:
            raise IndexError("split index is outside num_splits.")
        return CPCVSplit(
            train_mask=self.train_mask[index],
            test_mask=self.test_mask[index],
            purged_mask=self.purged_mask[index],
            embargoed_mask=self.embargoed_mask[index],
            train_count=self.train_counts[index],
            test_count=self.test_counts[index],
            purged_count=self.purged_counts[index],
            embargoed_count=self.embargoed_counts[index],
            valid=self.split_valid[index],
            index=index,
            test_groups=self.test_group_combinations[index],
        )


@final
class CPCVResult(StrictModule):
    """In-sample/out-of-sample CPCV scores and reconstructed backtest paths."""

    is_scores: Array
    oos_scores: Array
    selected_trial_indices: Array
    reconstructed_paths: Array
    path_scores: Array
    split_predictions: Array | None
    purged_counts: Array
    embargoed_counts: Array
    train_counts: Array
    test_counts: Array
    split_valid: Array
    path_valid: Array
    numerical_status: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)
    mode: CPCVEvaluationMode = eqx.field(static=True)
    metric: CPCVScoreMetric | WalkForwardLoss = eqx.field(static=True)
    higher_is_better: bool = eqx.field(static=True)
    num_splits: int = eqx.field(static=True)
    num_paths: int = eqx.field(static=True)
    num_trials: int = eqx.field(static=True)


def _partition_contiguous_groups(
    num_observations: int,
    n_groups: int,
    /,
) -> tuple[tuple[tuple[int, int], ...], Array]:
    base, remainder = divmod(num_observations, n_groups)
    bounds: list[tuple[int, int]] = []
    group_id_host = np.empty((num_observations,), dtype=np.int32)
    cursor = 0
    for group in range(n_groups):
        width = base + (1 if group < remainder else 0)
        stop = cursor + width
        bounds.append((cursor, stop))
        group_id_host[cursor:stop] = group
        cursor = stop
    return tuple(bounds), jnp.asarray(group_id_host, dtype=jnp.int32)


def _build_cpcv_path_maps(
    n_groups: int,
    combinations: tuple[tuple[int, ...], ...],
    group_ids: Array,
    /,
) -> tuple[Array, Array]:
    splits_per_group: list[list[int]] = [[] for _ in range(n_groups)]
    for split_index, test_groups in enumerate(combinations):
        for group in test_groups:
            splits_per_group[group].append(split_index)
    # Transpose (n_groups, num_paths) -> (num_paths, n_groups): path p stitches
    # the p-th split containing each group g in exact chronological order.
    path_split_host = np.asarray(splits_per_group, dtype=np.int32).T
    path_split_map = jnp.asarray(path_split_host, dtype=jnp.int32)
    path_obs_split_map = path_split_map[:, group_ids]
    return path_split_map, path_obs_split_map


def _per_group_purge_embargo_masks(
    obs_times: Array,
    end_times: Array,
    row_valid: Array,
    group_ids: Array,
    plan: CPCVPlan,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    num_obs = obs_times.shape[0]
    indices = jnp.arange(num_obs, dtype=jnp.int32)
    int64_max = jnp.asarray(jnp.iinfo(jnp.int64).max, dtype=jnp.int64)
    int64_min = jnp.asarray(jnp.iinfo(jnp.int64).min, dtype=jnp.int64)
    purge_ns = jnp.asarray(plan.purge_ns, dtype=jnp.int64)
    embargo_ns = jnp.asarray(plan.embargo_ns, dtype=jnp.int64)
    has_duration = end_times > obs_times

    def for_group(group_idx: Array) -> tuple[Array, Array, Array, Array, Array]:
        in_group = row_valid & (group_ids == group_idx)
        has_valid = jnp.any(in_group)
        raw_start = jnp.min(jnp.where(in_group, obs_times, int64_max))
        raw_end = jnp.max(jnp.where(in_group, end_times, int64_min))
        g_start = jnp.where(has_valid, raw_start, jnp.asarray(0, dtype=jnp.int64))
        g_end = jnp.where(has_valid, raw_end, jnp.asarray(0, dtype=jnp.int64))
        g_last_idx = jnp.max(jnp.where(in_group, indices, -1))

        # Exact interval overlap against group envelope [g_start, g_end].
        # Valid because obs_times is non-decreasing and each group is contiguous.
        interval_overlap = (obs_times < g_end + purge_ns) & (
            end_times > g_start - purge_ns
        )
        point_overlap = (obs_times >= g_start - purge_ns) & (
            obs_times <= g_end + purge_ns
        )
        overlaps = has_valid & jnp.where(has_duration, interval_overlap, point_overlap)

        after_group = indices > g_last_idx
        time_embargo = (
            has_valid
            & (plan.embargo_ns > 0)
            & after_group
            & (obs_times < g_end + purge_ns + embargo_ns)
        )
        return in_group, overlaps, time_embargo, has_valid, g_last_idx

    group_indices = jnp.arange(plan.n_groups, dtype=jnp.int32)
    return jax.vmap(for_group)(group_indices)


def _validate_cpcv_timestamps(
    obs_times: Array,
    end_times: Array,
    valid: Array,
    /,
) -> None:
    obs_host = np.asarray(jax.device_get(obs_times))
    end_host = np.asarray(jax.device_get(end_times))
    valid_host = np.asarray(jax.device_get(valid))
    if np.any(valid_host & (end_host < obs_host)):
        raise ValueError(
            "label_end_times_ns must be greater than or equal to observation_times_ns "
            "on all valid rows."
        )
    active_obs = obs_host[valid_host]
    if active_obs.size >= 2 and np.any(active_obs[1:] < active_obs[:-1]):
        raise ValueError("observation_times_ns must be non-decreasing on valid rows.")


@checked
def prepare_cpcv(
    observation_times_ns: ArrayLike,
    label_end_times_ns: ArrayLike,
    plan: CPCVPlan,
    /,
    *,
    row_valid: ArrayLike | None = None,
) -> PreparedCPCV:
    """Prepare all C(N, k) purged/embargoed CPCV splits and phi(N, k) backtest paths."""
    obs_times = _as_int64_timestamps(observation_times_ns, "observation_times_ns")
    end_times = _as_int64_timestamps(label_end_times_ns, "label_end_times_ns")
    if obs_times.ndim != 1 or end_times.ndim != 1 or obs_times.shape != end_times.shape:
        raise ValueError(
            "observation_times_ns and label_end_times_ns must be 1D arrays of "
            "equal length."
        )
    num_obs = obs_times.shape[0]
    if num_obs < plan.n_groups:
        raise ValueError(
            f"Number of observations ({num_obs}) must be at least "
            f"n_groups ({plan.n_groups})."
        )
    if row_valid is None:
        valid = jnp.ones((num_obs,), dtype=jnp.bool_)
    else:
        valid = jnp.asarray(row_valid, dtype=jnp.bool_)
        if valid.shape != (num_obs,):
            raise ValueError(
                "row_valid must have the same shape as observation_times_ns."
            )
    _validate_cpcv_timestamps(obs_times, end_times, valid)

    group_bounds, group_ids = _partition_contiguous_groups(num_obs, plan.n_groups)
    combinations = tuple(itertools.combinations(range(plan.n_groups), plan.n_test_groups))
    combo_array = jnp.asarray(combinations, dtype=jnp.int32)

    (
        group_test,
        group_overlap,
        group_time_embargo,
        group_has_valid,
        group_last_idx,
    ) = _per_group_purge_embargo_masks(obs_times, end_times, valid, group_ids, plan)
    indices = jnp.arange(num_obs, dtype=jnp.int32)
    embargo_bars = jnp.asarray(plan.embargo_bars, dtype=jnp.int32)

    def build_split(test_group_idx: Array) -> tuple[Array, Array, Array, Array]:
        test_m = jnp.any(group_test[test_group_idx], axis=0)
        raw_train = valid & ~test_m
        purged_m = raw_train & jnp.any(group_overlap[test_group_idx], axis=0)
        remaining = raw_train & ~purged_m
        time_embargo_m = remaining & jnp.any(group_time_embargo[test_group_idx], axis=0)

        def bar_embargo_for_group(g_idx: Array) -> Array:
            post_remaining = remaining & (indices > group_last_idx[g_idx])
            post_rank = jnp.cumsum(post_remaining.astype(jnp.int32))
            return (
                group_has_valid[g_idx]
                & (plan.embargo_bars > 0)
                & post_remaining
                & (post_rank <= embargo_bars)
            )

        bar_embargo_m = jnp.any(jax.vmap(bar_embargo_for_group)(test_group_idx), axis=0)
        embargoed_m = time_embargo_m | bar_embargo_m
        train_m = remaining & ~embargoed_m
        return train_m, test_m, purged_m, embargoed_m

    train_masks, test_masks, purged_masks, embargoed_masks = jax.vmap(build_split)(
        combo_array
    )
    train_counts = jnp.sum(train_masks, axis=-1).astype(jnp.int32)
    test_counts = jnp.sum(test_masks, axis=-1).astype(jnp.int32)
    purged_counts = jnp.sum(purged_masks, axis=-1).astype(jnp.int32)
    embargoed_counts = jnp.sum(embargoed_masks, axis=-1).astype(jnp.int32)
    split_valid = (train_counts >= plan.minimum_training_rows) & (test_counts > 0)

    def verify_split(
        train_m: Array, embargoed_m: Array, test_group_idx: Array
    ) -> tuple[Array, Array]:
        any_overlap = jnp.any(train_m & jnp.any(group_overlap[test_group_idx], axis=0))
        any_time_embargo = jnp.any(
            train_m & jnp.any(group_time_embargo[test_group_idx], axis=0)
        )
        any_embargo_overlap = jnp.any(train_m & embargoed_m)
        return ~any_overlap, ~(any_time_embargo | any_embargo_overlap)

    label_overlap_removed, embargo_respected = jax.vmap(verify_split)(
        train_masks, embargoed_masks, combo_array
    )
    train_test_disjoint = ~jnp.any(train_masks & test_masks, axis=-1)
    path_split_map, path_obs_split_map = _build_cpcv_path_maps(
        plan.n_groups, combinations, group_ids
    )
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-cpcv",
            "plan_id": plan.plan_id,
            "num_observations": num_obs,
            "obs_times": compact_array_tree_fingerprint(obs_times),
            "end_times": compact_array_tree_fingerprint(end_times),
            "row_valid": compact_array_tree_fingerprint(valid),
        }
    )
    return PreparedCPCV(
        observation_times_ns=obs_times,
        label_end_times_ns=end_times,
        row_valid=valid,
        group_ids=group_ids,
        train_mask=train_masks,
        test_mask=test_masks,
        purged_mask=purged_masks,
        embargoed_mask=embargoed_masks,
        train_counts=train_counts,
        test_counts=test_counts,
        purged_counts=purged_counts,
        embargoed_counts=embargoed_counts,
        split_valid=split_valid,
        path_split_map=path_split_map,
        path_observation_split_map=path_obs_split_map,
        train_test_disjoint=train_test_disjoint,
        label_overlap_removed=label_overlap_removed,
        embargo_respected=embargo_respected,
        plan=plan,
        group_bounds=group_bounds,
        test_group_combinations=combinations,
        num_observations=num_obs,
        num_splits=plan.num_splits,
        num_paths=plan.num_paths,
        prepared_id=prepared_id,
    )


@checked
def prepare_cpcv_from_indices(
    num_observations: int,
    plan: CPCVPlan,
    /,
    *,
    label_horizon: int = 1,
    step_ns: int = 1,
    row_valid: ArrayLike | None = None,
) -> PreparedCPCV:
    """Index-based CPCV preparation for uniformly spaced bars with fixed label horizon."""
    count = positive_integer(num_observations, "num_observations")
    horizon = positive_integer(label_horizon, "label_horizon")
    step = positive_integer(step_ns, "step_ns")
    obs_times = jnp.arange(count, dtype=jnp.int64) * jnp.asarray(step, dtype=jnp.int64)
    end_times = obs_times + jnp.asarray(horizon * step, dtype=jnp.int64)
    return prepare_cpcv(obs_times, end_times, plan, row_valid=row_valid)


def _masked_series_metric(
    values: Array,
    mask: Array,
    metric: CPCVScoreMetric,
    annualization_scale: Array,
    /,
) -> Array:
    """Compute a masked metric over leading time axis; values shape ``(T, ...)``."""
    dtype = values.dtype
    expand_shape = (mask.shape[0],) + (1,) * (values.ndim - 1)
    mask_nd = mask.reshape(expand_shape)
    count = jnp.sum(mask).astype(dtype)
    safe_count = jnp.maximum(count, jnp.asarray(1.0, dtype=dtype))
    zero = jnp.asarray(0.0, dtype=dtype)
    masked_vals = jnp.where(mask_nd, values, zero)
    total = jnp.sum(masked_vals, axis=0)
    match metric:
        case "sum":
            return jnp.where(count > zero, total, jnp.asarray(jnp.nan, dtype=dtype))
        case "mean":
            return jnp.where(
                count > zero, total / safe_count, jnp.asarray(jnp.nan, dtype=dtype)
            )
        case "sharpe":
            mean = total / safe_count
            diff = jnp.where(mask_nd, values - mean[None, ...], zero)
            ddof = jnp.maximum(
                count - jnp.asarray(1.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype)
            )
            variance = jnp.sum(jnp.square(diff), axis=0) / ddof
            std = jnp.sqrt(jnp.maximum(variance, zero))
            tol = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
            safe_std = jnp.where(std > tol, std, jnp.asarray(1.0, dtype=dtype))
            raw_sharpe = jnp.where(
                std > tol, (mean / safe_std) * annualization_scale, zero
            )
            return jnp.where(
                count >= jnp.asarray(2.0, dtype=dtype),
                raw_sharpe,
                jnp.asarray(jnp.nan, dtype=dtype),
            )
        case _:
            assert_never(metric)


def _evaluate_cpcv_matrix(
    prepared: PreparedCPCV,
    raw_matrix: ArrayLike,
    metric: CPCVScoreMetric,
    annualization_factor: float,
    higher_is_better: bool,
    law: PhysicalLaw | None,
    /,
) -> CPCVResult:
    matrix = _as_real_float_array(raw_matrix, "strategy_returns_matrix")
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if (
        matrix.ndim != 2
        or matrix.shape[0] != prepared.num_observations
        or matrix.shape[1] < 1
    ):
        raise ValueError(
            "strategy_returns_matrix must have shape (num_observations, num_trials) "
            "with num_trials >= 1."
        )
    dtype = matrix.dtype
    ann_scale = jnp.sqrt(jnp.asarray(annualization_factor, dtype=dtype))

    def score_split(train_m: Array, test_m: Array) -> tuple[Array, Array]:
        return (
            _masked_series_metric(matrix, train_m, metric, ann_scale),
            _masked_series_metric(matrix, test_m, metric, ann_scale),
        )

    is_scores, oos_scores = jax.vmap(score_split)(prepared.train_mask, prepared.test_mask)
    zero = jnp.asarray(0.0, dtype=dtype)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    finite_splits = jnp.all(jnp.isfinite(is_scores) & jnp.isfinite(oos_scores), axis=-1)
    effective_valid = prepared.split_valid & finite_splits

    oriented_is = is_scores if higher_is_better else -is_scores
    safe_is = jnp.where(
        jnp.isfinite(oriented_is),
        oriented_is,
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    selected_trials = jnp.argmax(safe_is, axis=-1).astype(jnp.int32)
    # Reconstruct all phi(N, k) OOS backtest return paths of the IS-selected winner,
    # masking observations from invalid splits fail-closed.
    chosen_trial_per_path_obs = selected_trials[prepared.path_observation_split_map]
    time_idx = jnp.arange(prepared.num_observations, dtype=jnp.int32)[None, :]
    raw_reconstructed = matrix[time_idx, chosen_trial_per_path_obs]
    obs_split_valid = effective_valid[prepared.path_observation_split_map]
    reconstructed_paths = jnp.where(obs_split_valid, raw_reconstructed, nan)
    obs_valid = prepared.row_valid[None, :] & obs_split_valid
    raw_path_scores = jax.vmap(
        lambda path, mask: _masked_series_metric(path, mask, metric, ann_scale)
    )(jnp.where(obs_split_valid, raw_reconstructed, zero), obs_valid)
    path_valid = jnp.all(
        effective_valid[prepared.path_split_map], axis=-1
    ) & jnp.isfinite(raw_path_scores)
    path_scores = jnp.where(path_valid, raw_path_scores, nan)

    status = jnp.where(
        effective_valid,
        VALIDATION_STATUS_OK,
        jnp.where(
            finite_splits, VALIDATION_STATUS_DEGENERATE, VALIDATION_STATUS_NONFINITE
        ),
    ).astype(jnp.int32)

    result_id = canonical_fingerprint(
        {
            "kind": "cpcv-result",
            "mode": "matrix",
            "prepared_id": prepared.prepared_id,
            "metric": metric,
            "annualization_factor": annualization_factor,
            "higher_is_better": higher_is_better,
            "num_trials": matrix.shape[1],
            "matrix": compact_array_tree_fingerprint(matrix),
        }
    )
    evidence = _validation_evidence(
        "cpcv-matrix",
        {"prepared_id": prepared.prepared_id, "num_trials": matrix.shape[1]},
        {"mode": "matrix", "metric": metric, "higher_is_better": higher_is_better},
        {"num_splits": prepared.num_splits, "num_paths": prepared.num_paths},
        law,
    )
    return CPCVResult(
        is_scores=is_scores,
        oos_scores=oos_scores,
        selected_trial_indices=selected_trials,
        reconstructed_paths=reconstructed_paths,
        path_scores=path_scores,
        split_predictions=None,
        purged_counts=prepared.purged_counts,
        embargoed_counts=prepared.embargoed_counts,
        train_counts=prepared.train_counts,
        test_counts=prepared.test_counts,
        split_valid=effective_valid,
        path_valid=path_valid,
        numerical_status=status,
        evidence=evidence,
        prepared_id=prepared.prepared_id,
        result_id=result_id,
        mode="matrix",
        metric=metric,
        higher_is_better=higher_is_better,
        num_splits=prepared.num_splits,
        num_paths=prepared.num_paths,
        num_trials=matrix.shape[1],
    )


def _pointwise_loss(error: Array, loss: WalkForwardLoss, /) -> Array:
    match loss:
        case "squared":
            return jnp.square(error)
        case "absolute":
            return jnp.abs(error)
        case _:
            assert_never(loss)


def _evaluate_cpcv_estimator(
    prepared: PreparedCPCV,
    estimator: _CPCVEstimatorCallable,
    features: ArrayLike | None,
    labels: ArrayLike | None,
    loss: WalkForwardLoss,
    law: PhysicalLaw | None,
    /,
) -> CPCVResult:
    if features is None or labels is None:
        raise ValueError(
            "features and labels are required when evaluating an estimator under CPCV."
        )
    feat = _as_real_float_array(features, "features")
    targ = _as_real_float_array(labels, "labels")
    if feat.ndim < 1 or feat.shape[0] != prepared.num_observations:
        raise ValueError(
            "features must have leading length matching prepared.num_observations."
        )
    if targ.shape != (prepared.num_observations,):
        raise ValueError("labels must have shape (num_observations,).")
    dtype = targ.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    def run_split(
        carry: None,
        masks: tuple[Array, Array],
    ) -> tuple[None, tuple[Array, Array, Array, Array]]:
        train_m, test_m = masks
        # Zero non-training labels so the estimator cannot inspect held-out targets.
        masked_labels = jnp.where(train_m, targ, zero)
        raw_fit = estimator(feat, masked_labels, train_m)
        if isinstance(raw_fit, WalkForwardFoldFit):
            preds = jnp.asarray(raw_fit.predictions, dtype=dtype)
            explicit_status = (
                None
                if raw_fit.numerical_status is None
                else jnp.asarray(raw_fit.numerical_status, dtype=jnp.int32)
            )
        else:
            preds = jnp.asarray(raw_fit, dtype=dtype)
            explicit_status = None
        if preds.shape != targ.shape:
            raise ValueError(
                "CPCV estimator predictions must match labels shape (num_observations,)."
            )
        point_loss = _pointwise_loss(preds - targ, loss)
        train_count = jnp.sum(train_m).astype(dtype)
        test_count = jnp.sum(test_m).astype(dtype)
        is_loss = jnp.where(
            train_count > zero,
            jnp.sum(jnp.where(train_m, point_loss, zero)) / jnp.maximum(train_count, one),
            jnp.asarray(jnp.nan, dtype=dtype),
        )
        oos_loss = jnp.where(
            test_count > zero,
            jnp.sum(jnp.where(test_m, point_loss, zero)) / jnp.maximum(test_count, one),
            jnp.asarray(jnp.nan, dtype=dtype),
        )
        active_finite = jnp.all(jnp.where(train_m | test_m, jnp.isfinite(preds), True))
        if explicit_status is None:
            split_status = jnp.where(
                active_finite,
                VALIDATION_STATUS_OK,
                VALIDATION_STATUS_NONFINITE,
            ).astype(jnp.int32)
        else:
            split_status = explicit_status
        return carry, (preds, is_loss, oos_loss, split_status)

    _, (split_preds, is_loss_vec, oos_loss_vec, raw_status) = jax.lax.scan(
        run_split,
        None,
        (prepared.train_mask, prepared.test_mask),
    )
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    finite_splits = jnp.isfinite(is_loss_vec) & jnp.isfinite(oos_loss_vec)
    effective_valid = (
        prepared.split_valid & finite_splits & (raw_status == VALIDATION_STATUS_OK)
    )
    time_idx = jnp.arange(prepared.num_observations, dtype=jnp.int32)[None, :]
    raw_reconstructed = split_preds[prepared.path_observation_split_map, time_idx]
    obs_split_valid = effective_valid[prepared.path_observation_split_map]
    reconstructed_paths = jnp.where(obs_split_valid, raw_reconstructed, nan)
    safe_reconstructed = jnp.where(obs_split_valid, raw_reconstructed, zero)
    path_losses = _pointwise_loss(safe_reconstructed - targ[None, :], loss)
    obs_valid = prepared.row_valid[None, :] & obs_split_valid
    valid_count = jnp.sum(obs_valid, axis=-1).astype(dtype)
    raw_path_scores = jnp.where(
        valid_count > zero,
        jnp.sum(jnp.where(obs_valid, path_losses, zero), axis=-1)
        / jnp.maximum(valid_count, one),
        nan,
    )
    path_valid = jnp.all(
        effective_valid[prepared.path_split_map], axis=-1
    ) & jnp.isfinite(raw_path_scores)
    path_scores = jnp.where(path_valid, raw_path_scores, nan)
    status = jnp.where(
        effective_valid,
        VALIDATION_STATUS_OK,
        jnp.where(
            raw_status != VALIDATION_STATUS_OK,
            raw_status,
            jnp.where(
                finite_splits, VALIDATION_STATUS_DEGENERATE, VALIDATION_STATUS_NONFINITE
            ),
        ),
    ).astype(jnp.int32)
    estimator_name = f"{type(estimator).__module__}.{type(estimator).__qualname__}"
    result_id = canonical_fingerprint(
        {
            "kind": "cpcv-result",
            "mode": "estimator",
            "prepared_id": prepared.prepared_id,
            "estimator": estimator_name,
            "loss": loss,
            "features": compact_array_tree_fingerprint(feat),
            "labels": compact_array_tree_fingerprint(targ),
        }
    )
    evidence = _validation_evidence(
        "cpcv-estimator",
        {
            "prepared_id": prepared.prepared_id,
            "num_observations": prepared.num_observations,
        },
        {"mode": "estimator", "estimator": estimator_name, "loss": loss},
        {"num_splits": prepared.num_splits, "num_paths": prepared.num_paths},
        law,
    )
    return CPCVResult(
        is_scores=is_loss_vec[:, None],
        oos_scores=oos_loss_vec[:, None],
        selected_trial_indices=jnp.zeros((prepared.num_splits,), dtype=jnp.int32),
        reconstructed_paths=reconstructed_paths,
        path_scores=path_scores,
        split_predictions=split_preds,
        purged_counts=prepared.purged_counts,
        embargoed_counts=prepared.embargoed_counts,
        train_counts=prepared.train_counts,
        test_counts=prepared.test_counts,
        split_valid=effective_valid,
        path_valid=path_valid,
        numerical_status=status,
        evidence=evidence,
        prepared_id=prepared.prepared_id,
        result_id=result_id,
        mode="estimator",
        metric=loss,
        higher_is_better=False,
        num_splits=prepared.num_splits,
        num_paths=prepared.num_paths,
        num_trials=1,
    )


@checked
def evaluate_cpcv(
    prepared: PreparedCPCV,
    strategy_returns_matrix_or_estimator: ArrayLike | _CPCVEstimatorCallable,
    /,
    *,
    features: ArrayLike | None = None,
    labels: ArrayLike | None = None,
    metric: CPCVScoreMetric = "sharpe",
    loss: WalkForwardLoss = "squared",
    annualization_factor: float = 1.0,
    higher_is_better: bool = True,
    law: PhysicalLaw | None = None,
) -> CPCVResult:
    """Evaluate candidate return matrix or estimator across all purged CPCV splits."""
    resolved_metric = parse(metric, CPCVScoreMetric, "metric")
    resolved_loss = parse(loss, WalkForwardLoss, "loss")
    ann_factor = _positive_real(annualization_factor, "annualization_factor")
    higher = _require_bool(higher_is_better, "higher_is_better")
    if callable(strategy_returns_matrix_or_estimator):
        return _evaluate_cpcv_estimator(
            prepared,
            cast(_CPCVEstimatorCallable, strategy_returns_matrix_or_estimator),
            features,
            labels,
            resolved_loss,
            law,
        )
    return _evaluate_cpcv_matrix(
        prepared,
        strategy_returns_matrix_or_estimator,
        resolved_metric,
        ann_factor,
        higher,
        law,
    )


# ---------------------------------------------------------------------------
# 2. Probability of Backtest Overfitting (PBO)
# ---------------------------------------------------------------------------


@final
class PBOResult(StrictModule):
    """Probability of Backtest Overfitting and rank-degradation diagnostics."""

    pbo: Array
    logits: Array
    relative_ranks: Array
    selected_trial_indices: Array
    is_winner_scores: Array
    oos_winner_scores: Array
    probability_oos_loss: Array
    performance_degradation_slope: Array
    performance_degradation_intercept: Array
    rank_degradation_slope: Array
    first_order_dominance_min_gap: Array
    first_order_dominance_mean_gap: Array
    second_order_dominance_min_gap: Array
    valid_split_count: Array
    valid: Array
    status: Array
    num_splits: int = eqx.field(static=True)
    num_trials: int = eqx.field(static=True)
    higher_is_better: bool = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


def _midranks_1d(row: Array, /) -> Array:
    dtype = row.dtype
    ordered = jnp.sort(row)
    left = jnp.searchsorted(ordered, row, side="left").astype(dtype)
    right = jnp.searchsorted(ordered, row, side="right").astype(dtype)
    return jnp.asarray(0.5, dtype=dtype) * (left + right + jnp.asarray(1.0, dtype=dtype))


def _midranks_along_last(scores: Array, /) -> Array:
    """Exact average (mid-)ranks in ``[1, N]`` along the last axis in O(N log N)."""
    flat = scores.reshape((-1, scores.shape[-1]))
    return jax.vmap(_midranks_1d)(flat).reshape(scores.shape)


def _masked_ols(x: Array, y: Array, mask: Array, /) -> tuple[Array, Array]:
    dtype = x.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    count = jnp.sum(mask).astype(dtype)
    safe_count = jnp.maximum(count, one)
    x_mean = jnp.sum(jnp.where(mask, x, zero)) / safe_count
    y_mean = jnp.sum(jnp.where(mask, y, zero)) / safe_count
    dx = jnp.where(mask, x - x_mean, zero)
    dy = jnp.where(mask, y - y_mean, zero)
    var_x = jnp.sum(dx * dx)
    cov_xy = jnp.sum(dx * dy)
    tol = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype) * safe_count
    safe_var = jnp.where(var_x > tol, var_x, one)
    slope = jnp.where(
        (count >= jnp.asarray(2.0, dtype=dtype)) & (var_x > tol), cov_xy / safe_var, zero
    )
    intercept = y_mean - slope * x_mean
    return slope, intercept


def _stochastic_dominance_diagnostics(
    winner_oos: Array,
    all_oos: Array,
    valid: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Exact step-function FSD and SSD of IS-winners vs all trials in O(SM log(SM))."""
    dtype = winner_oos.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    pos_inf = jnp.asarray(jnp.inf, dtype=dtype)
    valid_count = jnp.maximum(jnp.sum(valid).astype(dtype), one)
    num_trials = jnp.asarray(all_oos.shape[1], dtype=dtype)
    total_all = valid_count * num_trials

    # Sorted active winner scores and sorted union of all active OOS scores.
    sorted_opt = jnp.sort(jnp.where(valid, winner_oos, pos_inf))
    all_active = jnp.broadcast_to(valid[:, None], all_oos.shape).reshape((-1,))
    grid = jnp.sort(jnp.where(all_active, all_oos.reshape((-1,)), pos_inf))
    grid_active = jnp.isfinite(grid)
    safe_grid = jnp.where(grid_active, grid, zero)

    # Exact right-continuous empirical CDFs F_opt(z) and F_all(z) via searchsorted.
    # Because inactive entries are +inf, finite queries count only active points <= z.
    f_opt = (
        jnp.searchsorted(sorted_opt, safe_grid, side="right").astype(dtype) / valid_count
    )
    f_all = jnp.searchsorted(grid, safe_grid, side="right").astype(dtype) / total_all
    gap = f_all - f_opt

    fsd_min = jnp.min(jnp.where(grid_active, gap, pos_inf))
    fsd_mean = jnp.sum(jnp.where(grid_active, gap, zero)) / total_all

    # Exact integral of right-continuous step function gap(t) = F_all(t) - F_opt(t):
    # constant equal to gap[k-1] on [grid[k-1], grid[k)), hence exact left-Riemann sum.
    dz = jnp.diff(safe_grid, prepend=safe_grid[:1])
    dz = jnp.where(grid_active, jnp.maximum(dz, zero), zero)
    prev_gap = jnp.concatenate((zero[None], gap[:-1]))
    ssd_curve = jnp.cumsum(prev_gap * dz)
    ssd_min = jnp.min(jnp.where(grid_active, ssd_curve, pos_inf))
    return fsd_min, fsd_mean, ssd_min


@checked
def probability_of_backtest_overfitting(
    is_scores: ArrayLike,
    oos_scores: ArrayLike,
    /,
    *,
    higher_is_better: bool = True,
    split_valid: ArrayLike | None = None,
    law: PhysicalLaw | None = None,
) -> PBOResult:
    """Compute Probability of Backtest Overfitting (Bailey et al. 2015)."""
    is_arr = _as_real_float_array(is_scores, "is_scores")
    oos_arr = _as_real_float_array(oos_scores, "oos_scores")
    higher = _require_bool(higher_is_better, "higher_is_better")
    if is_arr.ndim != 2 or oos_arr.ndim != 2 or is_arr.shape != oos_arr.shape:
        raise ValueError(
            "is_scores and oos_scores must be 2D arrays with identical shape."
        )
    num_splits, num_trials = is_arr.shape
    if num_splits < 1 or num_trials < 2:
        raise ValueError("PBO requires num_splits >= 1 and num_trials >= 2.")
    dtype = inexact_result_type(is_arr, oos_arr)
    is_arr = is_arr.astype(dtype)
    oos_arr = oos_arr.astype(dtype)
    if split_valid is None:
        valid_mask = jnp.ones((num_splits,), dtype=jnp.bool_)
    else:
        valid_mask = jnp.asarray(split_valid, dtype=jnp.bool_)
        if valid_mask.shape != (num_splits,):
            raise ValueError("split_valid must have shape (num_splits,).")

    is_oriented = is_arr if higher else -is_arr
    oos_oriented = oos_arr if higher else -oos_arr
    finite_per_split = jnp.all(
        jnp.isfinite(is_oriented) & jnp.isfinite(oos_oriented), axis=-1
    )
    all_active_finite = jnp.all(jnp.where(valid_mask, finite_per_split, True))
    active_valid = valid_mask & finite_per_split
    valid_count = jnp.sum(active_valid).astype(jnp.int32)

    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    safe_is = jnp.where(active_valid[:, None], is_oriented, zero)
    safe_oos = jnp.where(active_valid[:, None], oos_oriented, zero)

    is_spread = jnp.max(safe_is, axis=-1) - jnp.min(safe_is, axis=-1)
    oos_spread = jnp.max(safe_oos, axis=-1) - jnp.min(safe_oos, axis=-1)
    tol = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    has_is_spread = jnp.any(active_valid & (is_spread > tol))
    has_oos_spread = jnp.any(active_valid & (oos_spread > tol))
    overall_valid = all_active_finite & (valid_count > 0) & has_is_spread & has_oos_spread
    status = jnp.where(
        ~all_active_finite,
        VALIDATION_STATUS_NONFINITE,
        jnp.where(overall_valid, VALIDATION_STATUS_OK, VALIDATION_STATUS_DEGENERATE),
    ).astype(jnp.int32)

    split_idx = jnp.arange(num_splits, dtype=jnp.int32)
    selected = jnp.argmax(safe_is, axis=-1).astype(jnp.int32)
    is_winners = safe_is[split_idx, selected]
    oos_winners = safe_oos[split_idx, selected]

    less_count = jnp.sum(safe_oos < oos_winners[:, None], axis=-1).astype(dtype)
    equal_count = jnp.sum(safe_oos == oos_winners[:, None], axis=-1).astype(dtype)
    midrank = less_count + jnp.asarray(0.5, dtype=dtype) * (equal_count + one)
    denom_rank = jnp.asarray(num_trials + 1, dtype=dtype)
    omega = midrank / denom_rank
    logits = jnp.log(omega / (one - omega))

    safe_valid_f = jnp.maximum(valid_count.astype(dtype), one)
    pbo_raw = (
        jnp.sum(jnp.where(active_valid & (logits <= zero), one, zero)) / safe_valid_f
    )
    prob_loss_raw = (
        jnp.sum(jnp.where(active_valid & (oos_winners < zero), one, zero)) / safe_valid_f
    )
    perf_slope, perf_intercept = _masked_ols(is_winners, oos_winners, active_valid)

    # Cross-trial IS-to-OOS rank regression slope averaged across valid splits.
    is_ranks = _midranks_along_last(safe_is) / denom_rank
    oos_ranks = _midranks_along_last(safe_oos) / denom_rank
    is_r_centered = is_ranks - jnp.mean(is_ranks, axis=-1, keepdims=True)
    oos_r_centered = oos_ranks - jnp.mean(oos_ranks, axis=-1, keepdims=True)
    r_var = jnp.sum(is_r_centered * is_r_centered, axis=-1)
    r_cov = jnp.sum(is_r_centered * oos_r_centered, axis=-1)
    safe_r_var = jnp.where(r_var > tol, r_var, one)
    per_split_rank_slope = jnp.where(r_var > tol, r_cov / safe_r_var, zero)
    rank_slope_raw = (
        jnp.sum(jnp.where(active_valid, per_split_rank_slope, zero)) / safe_valid_f
    )

    fsd_min, fsd_mean, ssd_min = _stochastic_dominance_diagnostics(
        oos_winners, safe_oos, active_valid
    )

    pbo = jnp.where(overall_valid, pbo_raw, nan)
    out_logits = jnp.where(overall_valid & active_valid, logits, nan)
    out_omega = jnp.where(overall_valid & active_valid, omega, nan)
    out_prob_loss = jnp.where(overall_valid, prob_loss_raw, nan) if higher else nan
    out_perf_slope = jnp.where(overall_valid, perf_slope, nan)
    out_perf_intercept = jnp.where(overall_valid, perf_intercept, nan)
    out_rank_slope = jnp.where(overall_valid, rank_slope_raw, nan)
    out_fsd_min = jnp.where(overall_valid, fsd_min, nan)
    out_fsd_mean = jnp.where(overall_valid, fsd_mean, nan)
    out_ssd_min = jnp.where(overall_valid, ssd_min, nan)

    result_id = canonical_fingerprint(
        {
            "kind": "pbo-result",
            "num_splits": num_splits,
            "num_trials": num_trials,
            "higher_is_better": higher,
        }
    )
    evidence = _validation_evidence(
        "pbo",
        {"num_splits": num_splits, "num_trials": num_trials},
        {"higher_is_better": higher},
        {"formula": "bailey-borwein-lopez-de-prado-zhu-2015"},
        law,
    )
    return PBOResult(
        pbo=pbo,
        logits=out_logits,
        relative_ranks=out_omega,
        selected_trial_indices=selected,
        is_winner_scores=jnp.where(active_valid, is_winners, nan),
        oos_winner_scores=jnp.where(active_valid, oos_winners, nan),
        probability_oos_loss=out_prob_loss,
        performance_degradation_slope=out_perf_slope,
        performance_degradation_intercept=out_perf_intercept,
        rank_degradation_slope=out_rank_slope,
        first_order_dominance_min_gap=out_fsd_min,
        first_order_dominance_mean_gap=out_fsd_mean,
        second_order_dominance_min_gap=out_ssd_min,
        valid_split_count=valid_count,
        valid=overall_valid,
        status=status,
        num_splits=num_splits,
        num_trials=num_trials,
        higher_is_better=higher,
        evidence=evidence,
        result_id=result_id,
    )


# ---------------------------------------------------------------------------
# 3. Deflated Sharpe Ratio (DSR)
# ---------------------------------------------------------------------------


@final
class DeflatedSharpeResult(StrictModule):
    """Deflated Sharpe Ratio, Probabilistic Sharpe Ratio, and MinTRL diagnostics."""

    sample_sharpe: Array
    annualized_sharpe: Array
    expected_max_sharpe: Array
    annualized_expected_max_sharpe: Array
    sharpe_standard_error: Array
    z_statistic: Array
    dsr: Array
    psr: Array
    min_track_record_length: Array
    skewness: Array
    excess_kurtosis: Array
    autocorrelation_multiplier: Array
    cross_sectional_variance: Array
    sample_size: Array
    valid: Array
    status: Array
    num_trials: int = eqx.field(static=True)
    annualization_factor: float = eqx.field(static=True)
    autocorrelation_lags: int = eqx.field(static=True)
    benchmark_sharpe: float = eqx.field(static=True)
    target_confidence: float = eqx.field(static=True)
    hypothesis_family_id: str | None = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


def _resolve_dsr_trials(
    num_trials: int | None,
    hypothesis_family: HypothesisFamilyDefinition | None,
    panel_width: int,
    /,
) -> tuple[int, str | None]:
    family_count = (
        None if hypothesis_family is None else len(hypothesis_family.hypothesis_ids)
    )
    family_id = None if hypothesis_family is None else hypothesis_family.family_id
    if num_trials is not None:
        resolved_n = positive_integer(num_trials, "num_trials")
        if family_count is not None and resolved_n != family_count:
            raise ValueError(
                "num_trials must match len(hypothesis_family.hypothesis_ids) "
                "when both are provided."
            )
    elif family_count is not None:
        resolved_n = family_count
    else:
        resolved_n = panel_width
    if resolved_n < panel_width:
        raise ValueError(
            "num_trials cannot be smaller than the number of supplied return columns."
        )
    return resolved_n, family_id


def _lo_autocorrelation_multiplier(
    centered: Array,
    m2: Array,
    lags: int,
    /,
) -> Array:
    """Bartlett/Newey-West long-run variance multiplier eta(q) via linear FFT."""
    dtype = centered.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    if lags == 0:
        return jnp.ones(m2.shape, dtype=dtype)
    num_obs = centered.shape[0]
    t_float = jnp.asarray(num_obs, dtype=dtype)
    tol = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    n_fft = _next_power_of_two(2 * num_obs)
    spectrum = jnp.fft.rfft(centered, n=n_fft, axis=0)
    acov = (
        jnp.fft.irfft(jnp.real(spectrum * jnp.conj(spectrum)), n=n_fft, axis=0)[
            1 : lags + 1
        ]
        / t_float
    )
    weights = one - jnp.arange(1, lags + 1, dtype=dtype) / jnp.asarray(
        lags + 1.0, dtype=dtype
    )
    if centered.ndim == 2:
        weights_b = weights[:, None]
        m2_b = m2[None, :]
    else:
        weights_b = weights
        m2_b = m2
    safe_m2_b = jnp.where(m2_b > tol, m2_b, one)
    rho = jnp.where(m2_b > tol, acov / safe_m2_b, jnp.asarray(0.0, dtype=dtype))
    accum = jnp.sum(weights_b * rho, axis=0)
    eta = one + jnp.asarray(2.0, dtype=dtype) * accum
    return jnp.maximum(eta, tol)


def _expected_max_null_z_factor(num_trials: int, dtype: np.dtype, /) -> Array:
    if num_trials <= 1:
        return jnp.asarray(0.0, dtype=dtype)
    n_f = jnp.asarray(num_trials, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    em = jnp.asarray(_EULER_MASCHERONI, dtype=dtype)
    z1 = ndtri(one - one / n_f)
    z2 = ndtri(one - one / (n_f * jnp.asarray(_EULER_E, dtype=dtype)))
    return (one - em) * z1 + em * z2


def _sharpe_moments_and_se(
    arr: Array,
    lags: int,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Compute sample Sharpe, skewness, excess kurtosis, Lo HAC eta, and SE."""
    num_obs = arr.shape[0]
    is_panel = arr.ndim == 2
    dtype = arr.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tol = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)

    finite_mask = jnp.all(jnp.isfinite(arr), axis=0)
    safe_arr = jnp.where(finite_mask[None, ...] if is_panel else finite_mask, arr, zero)

    mean = jnp.mean(safe_arr, axis=0)
    centered = safe_arr - mean[None, ...] if is_panel else safe_arr - mean
    m2 = jnp.mean(jnp.square(centered), axis=0)
    sample_var = m2 * (
        jnp.asarray(num_obs, dtype=dtype) / jnp.asarray(num_obs - 1, dtype=dtype)
    )
    std = jnp.sqrt(jnp.maximum(sample_var, zero))
    positive_vol = std > tol
    safe_std = jnp.where(positive_vol, std, one)
    safe_m2 = jnp.where(m2 > tol, m2, one)

    sample_sharpe = mean / safe_std
    m3 = jnp.mean(centered**3, axis=0)
    m4 = jnp.mean(centered**4, axis=0)
    skew = m3 / jnp.power(safe_m2, jnp.asarray(1.5, dtype=dtype))
    raw_kurt = m4 / jnp.square(safe_m2)
    excess_kurt = raw_kurt - jnp.asarray(3.0, dtype=dtype)

    eta = _lo_autocorrelation_multiplier(centered, m2, lags)
    # Mertens (2002) / Bailey & Lopez de Prado (2014) Eq. (1) variance factor,
    # multiplied by Lo (2002) Bartlett HAC autocorrelation multiplier eta(q).
    moment_factor = (
        one
        - skew * sample_sharpe
        + jnp.asarray(0.25, dtype=dtype) * (raw_kurt - one) * jnp.square(sample_sharpe)
    )
    moment_factor = jnp.maximum(moment_factor, tol)
    se = jnp.sqrt(eta * moment_factor / jnp.asarray(num_obs - 1, dtype=dtype))
    return (
        finite_mask,
        positive_vol,
        sample_sharpe,
        skew,
        excess_kurt,
        eta,
        moment_factor,
        se,
    )


def _resolve_cross_sectional_variance(
    cross_sectional_variance: float | ArrayLike | None,
    sample_sharpe: Array,
    col_valid: Array,
    eta: Array,
    num_obs: int,
    is_panel: bool,
    dtype: np.dtype,
    /,
) -> tuple[Array, Array]:
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    if cross_sectional_variance is not None:
        if isinstance(cross_sectional_variance, (int, float, np.integer, np.floating)):
            resolved = _nonnegative_real(
                cross_sectional_variance, "cross_sectional_variance"
            )
            return jnp.asarray(resolved, dtype=dtype), jnp.asarray(True)
        cs_var = _as_real_float_array(
            cross_sectional_variance, "cross_sectional_variance"
        ).astype(dtype)
        if cs_var.ndim != 0:
            raise ValueError("cross_sectional_variance must be a scalar.")
        if not isinstance(cs_var, jax.core.Tracer):
            host_val = float(jax.device_get(cs_var))
            if not math.isfinite(host_val) or host_val < 0.0:
                raise ValueError(
                    "cross_sectional_variance must be finite and nonnegative."
                )
        cs_valid = jnp.isfinite(cs_var) & (cs_var >= zero)
        return jnp.where(cs_valid, cs_var, nan), cs_valid
    if is_panel and sample_sharpe.shape[0] >= 2:
        valid_int = jnp.sum(col_valid, dtype=jnp.int32)
        enough = valid_int >= jnp.asarray(2, dtype=jnp.int32)
        valid_f = valid_int.astype(dtype)
        safe_count = jnp.maximum(valid_f, one)
        cs_mean = jnp.sum(jnp.where(col_valid, sample_sharpe, zero)) / safe_count
        cs_diff = jnp.where(col_valid, sample_sharpe - cs_mean, zero)
        ddof_denom = jnp.maximum(valid_f - one, one)
        cs_var = jnp.sum(jnp.square(cs_diff)) / ddof_denom
        cs_valid = enough & jnp.isfinite(cs_var)
        return jnp.where(cs_valid, cs_var, nan), cs_valid
    return eta / jnp.asarray(num_obs - 1, dtype=dtype), jnp.asarray(True)


@checked
def deflated_sharpe_ratio(
    returns: ArrayLike,
    /,
    *,
    num_trials: int | None = None,
    hypothesis_family: HypothesisFamilyDefinition | None = None,
    cross_sectional_variance: float | ArrayLike | None = None,
    benchmark_sharpe: float = 0.0,
    annualization_factor: float = 252.0,
    autocorrelation_lags: int = 0,
    target_confidence: float = 0.95,
    law: PhysicalLaw | None = None,
) -> DeflatedSharpeResult:
    """Compute Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) and MinTRL.

    ``benchmark_sharpe`` and ``cross_sectional_variance`` are expressed in
    per-period Sharpe units matching ``returns``; annualized counterparts are
    reported using ``sqrt(annualization_factor)``.
    """
    arr = _as_real_float_array(returns, "returns")
    if arr.ndim not in (1, 2):
        raise ValueError("returns must be a 1D (time,) or 2D (time, trials) array.")
    num_obs = arr.shape[0]
    if num_obs < 2:
        raise ValueError("returns must contain at least 2 observations.")
    lags = nonnegative_integer(autocorrelation_lags, "autocorrelation_lags")
    if lags >= num_obs - 1:
        raise ValueError("autocorrelation_lags must be strictly less than T - 1.")
    bench_sr = finite_real_scalar(benchmark_sharpe, "benchmark_sharpe")
    ann_factor = _positive_real(annualization_factor, "annualization_factor")
    confidence = _open_unit_interval(target_confidence, "target_confidence")

    is_panel = arr.ndim == 2
    panel_width = arr.shape[1] if is_panel else 1
    resolved_trials, family_id = _resolve_dsr_trials(
        num_trials, hypothesis_family, panel_width
    )
    dtype = arr.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    tol = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)

    (
        finite_mask,
        positive_vol,
        sample_sharpe,
        skew,
        excess_kurt,
        eta,
        moment_factor,
        se,
    ) = _sharpe_moments_and_se(arr, lags)

    cs_var, cs_valid = _resolve_cross_sectional_variance(
        cross_sectional_variance,
        sample_sharpe,
        finite_mask & positive_vol,
        eta,
        num_obs,
        is_panel,
        dtype,
    )
    z_max_null = _expected_max_null_z_factor(resolved_trials, dtype)
    sr0 = (
        jnp.asarray(bench_sr, dtype=dtype)
        + jnp.sqrt(jnp.maximum(jnp.where(cs_valid, cs_var, zero), zero)) * z_max_null
    )

    safe_se = jnp.where(se > tol, se, one)
    z_dsr = (sample_sharpe - sr0) / safe_se
    z_psr = (sample_sharpe - jnp.asarray(bench_sr, dtype=dtype)) / safe_se
    dsr_raw = ndtr(z_dsr)
    psr_raw = ndtr(z_psr)

    z_alpha = jnp.maximum(ndtri(jnp.asarray(confidence, dtype=dtype)), zero)
    excess_sr = sample_sharpe - sr0
    safe_excess = jnp.where(excess_sr > zero, excess_sr, one)
    mintrl_raw = jnp.where(
        excess_sr > zero,
        one + eta * moment_factor * jnp.square(z_alpha / safe_excess),
        jnp.asarray(jnp.inf, dtype=dtype),
    )

    entry_valid = (
        finite_mask & cs_valid & positive_vol & jnp.isfinite(se) & jnp.isfinite(dsr_raw)
    )
    status = jnp.where(
        ~finite_mask,
        VALIDATION_STATUS_NONFINITE,
        jnp.where(entry_valid, VALIDATION_STATUS_OK, VALIDATION_STATUS_DEGENERATE),
    ).astype(jnp.int32)
    ann_scale = jnp.sqrt(jnp.asarray(ann_factor, dtype=dtype))

    result_id = canonical_fingerprint(
        {
            "kind": "deflated-sharpe-result",
            "num_observations": num_obs,
            "num_trials": resolved_trials,
            "annualization_factor": ann_factor,
            "autocorrelation_lags": lags,
            "benchmark_sharpe": bench_sr,
            "target_confidence": confidence,
            "hypothesis_family_id": family_id,
        }
    )
    evidence = _validation_evidence(
        "deflated-sharpe-ratio",
        {"num_observations": num_obs, "panel_width": panel_width},
        {
            "num_trials": resolved_trials,
            "hypothesis_family_id": family_id,
            "benchmark_sharpe": bench_sr,
        },
        {
            "autocorrelation_lags": lags,
            "annualization_factor": ann_factor,
            "target_confidence": confidence,
        },
        law,
    )
    return DeflatedSharpeResult(
        sample_sharpe=jnp.where(entry_valid, sample_sharpe, nan),
        annualized_sharpe=jnp.where(entry_valid, sample_sharpe * ann_scale, nan),
        expected_max_sharpe=jnp.where(entry_valid, sr0, nan),
        annualized_expected_max_sharpe=jnp.where(entry_valid, sr0 * ann_scale, nan),
        sharpe_standard_error=jnp.where(entry_valid, se, nan),
        z_statistic=jnp.where(entry_valid, z_dsr, nan),
        dsr=jnp.where(entry_valid, dsr_raw, nan),
        psr=jnp.where(entry_valid, psr_raw, nan),
        min_track_record_length=jnp.where(entry_valid, mintrl_raw, nan),
        skewness=jnp.where(entry_valid, skew, nan),
        excess_kurtosis=jnp.where(entry_valid, excess_kurt, nan),
        autocorrelation_multiplier=jnp.where(entry_valid, eta, nan),
        cross_sectional_variance=jnp.broadcast_to(cs_var, sample_sharpe.shape),
        sample_size=jnp.asarray(num_obs, dtype=jnp.int32),
        valid=entry_valid,
        status=status,
        num_trials=resolved_trials,
        annualization_factor=ann_factor,
        autocorrelation_lags=lags,
        benchmark_sharpe=bench_sr,
        target_confidence=confidence,
        hypothesis_family_id=family_id,
        evidence=evidence,
        result_id=result_id,
    )


# ---------------------------------------------------------------------------
# 4. Stationary Block Bootstrap, White RC, Hansen SPA, and Model Confidence Set
# ---------------------------------------------------------------------------


def _stationary_bootstrap_weights(
    num_obs: int,
    num_bootstrap: int,
    mean_block_length: float,
    key: Array,
    dtype: np.dtype,
    /,
) -> Array:
    """Pure-JAX Politis-Romano stationary bootstrap weight matrix ``(B, T)``.

    Uses an ``O(log T)`` associative scan over geometric restarts so each draw
    has exact mean block length ``mean_block_length`` with circular wrap-around.
    Multiplying ``weights @ data`` computes all ``B`` bootstrap sample means
    in one BLAS GEMM without materializing ``(B, T, M)`` tensors.
    """
    restart_prob = 1.0 / mean_block_length
    start_key, restart_key = jr.split(key, 2)
    starts = jr.randint(
        start_key,
        shape=(num_bootstrap, num_obs),
        minval=0,
        maxval=num_obs,
        dtype=jnp.int32,
    )
    restarts = jr.bernoulli(restart_key, p=restart_prob, shape=(num_bootstrap, num_obs))
    restarts = restarts.at[:, 0].set(True)
    positions = jnp.arange(num_obs, dtype=jnp.int32)[None, :]
    last_restart = jax.lax.associative_scan(
        jnp.maximum,
        jnp.where(restarts, positions, jnp.asarray(0, dtype=jnp.int32)),
        axis=1,
    )
    batch_idx = jnp.arange(num_bootstrap, dtype=jnp.int32)[:, None]
    block_starts = starts[batch_idx, last_restart]
    indices = (block_starts + (positions - last_restart)) % num_obs

    def row_weights(row_idx: Array) -> Array:
        return jnp.bincount(row_idx, length=num_obs).astype(dtype) / jnp.asarray(
            num_obs, dtype=dtype
        )

    return jax.vmap(row_weights)(indices)


def _politis_romano_long_run_variance(
    data: Array,
    mean_block_length: float,
    /,
) -> Array:
    """Exact Politis-Romano / Hansen (2005) Eq. (7) stationary-bootstrap variance."""
    num_obs = data.shape[0]
    dtype = data.dtype
    centered = data - jnp.mean(data, axis=0, keepdims=True)
    n_fft = _next_power_of_two(2 * num_obs)
    spectrum = jnp.fft.rfft(centered, n=n_fft, axis=0)
    acov = jnp.fft.irfft(jnp.real(spectrum * jnp.conj(spectrum)), n=n_fft, axis=0)[
        :num_obs
    ] / jnp.asarray(num_obs, dtype=dtype)
    if mean_block_length <= 1.0:
        return jnp.maximum(acov[0], jnp.asarray(0.0, dtype=dtype))
    q = 1.0 / mean_block_length
    stay = jnp.asarray(1.0 - q, dtype=dtype)
    lags = jnp.arange(1, num_obs, dtype=dtype)
    t_f = jnp.asarray(num_obs, dtype=dtype)
    kappa = ((t_f - lags) / t_f) * jnp.power(stay, lags) + (lags / t_f) * jnp.power(
        stay, t_f - lags
    )
    lrv = acov[0] + jnp.asarray(2.0, dtype=dtype) * jnp.sum(
        kappa[:, None] * acov[1:], axis=0
    )
    return jnp.maximum(lrv, jnp.asarray(0.0, dtype=dtype))


def _prepare_relative_panel(
    values: ArrayLike,
    name: str,
    higher_is_better: bool,
    /,
) -> tuple[Array, Array]:
    arr = _as_real_float_array(values, name)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 1:
        raise ValueError(
            f"{name} must have shape (time, models) with time >= 2 and models >= 1."
        )
    oriented = arr if higher_is_better else -arr
    all_finite = jnp.all(jnp.isfinite(oriented))
    safe = jnp.where(all_finite, oriented, jnp.asarray(0.0, dtype=oriented.dtype))
    return safe, all_finite


@final
class RealityCheckResult(StrictModule):
    """Result of White's Reality Check (2000) or Hansen's SPA Test (2005)."""

    test_statistic: Array
    p_value: Array
    p_lower: Array
    p_consistent: Array
    p_upper: Array
    model_means: Array
    model_statistics: Array
    long_run_std: Array
    bootstrap_statistics: Array
    best_model_index: Array
    valid: Array
    status: Array
    method: RealityCheckMethod = eqx.field(static=True)
    num_models: int = eqx.field(static=True)
    sample_size: int = eqx.field(static=True)
    num_bootstrap: int = eqx.field(static=True)
    mean_block_length: float = eqx.field(static=True)
    higher_is_better: bool = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


@checked
def white_reality_check(
    benchmark_relative_losses_or_returns: ArrayLike,
    /,
    *,
    key: PRNGKey,
    num_bootstrap: int = 500,
    mean_block_length: float = 5.0,
    higher_is_better: bool = True,
    law: PhysicalLaw | None = None,
) -> RealityCheckResult:
    """White (2000) Reality Check for data snooping via stationary block bootstrap."""
    higher = _require_bool(higher_is_better, "higher_is_better")
    draws, block_length = _validate_bootstrap_params(num_bootstrap, mean_block_length)
    data, all_finite = _prepare_relative_panel(
        benchmark_relative_losses_or_returns,
        "benchmark_relative_losses_or_returns",
        higher,
    )
    num_obs, num_models = data.shape
    dtype = data.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    sqrt_t = jnp.sqrt(jnp.asarray(num_obs, dtype=dtype))

    weights = _stationary_bootstrap_weights(num_obs, draws, block_length, key, dtype)
    means = jnp.mean(data, axis=0)
    boot_means = weights @ data
    lrv = _politis_romano_long_run_variance(data, block_length)
    lrv_std = jnp.sqrt(lrv)

    model_stats = sqrt_t * means
    test_stat = jnp.maximum(zero, jnp.max(model_stats))
    boot_centered = sqrt_t * (boot_means - means[None, :])
    boot_stats = jnp.maximum(zero, jnp.max(boot_centered, axis=1))

    p_raw = (one + jnp.sum((boot_stats >= test_stat).astype(dtype))) / jnp.asarray(
        draws + 1, dtype=dtype
    )
    best_idx = jnp.argmax(model_stats).astype(jnp.int32)
    status = jnp.where(
        all_finite, VALIDATION_STATUS_OK, VALIDATION_STATUS_NONFINITE
    ).astype(jnp.int32)

    result_id = canonical_fingerprint(
        {
            "kind": "reality-check-result",
            "method": "white_rc",
            "sample_size": num_obs,
            "num_models": num_models,
            "num_bootstrap": draws,
            "mean_block_length": block_length,
            "higher_is_better": higher,
        }
    )
    evidence = _validation_evidence(
        "white-reality-check",
        {"sample_size": num_obs, "num_models": num_models},
        {"method": "white_rc", "higher_is_better": higher},
        {"num_bootstrap": draws, "mean_block_length": block_length},
        law,
    )
    p_out = jnp.where(all_finite, p_raw, nan)
    return RealityCheckResult(
        test_statistic=jnp.where(all_finite, test_stat, nan),
        p_value=p_out,
        p_lower=p_out,
        p_consistent=p_out,
        p_upper=p_out,
        model_means=jnp.where(all_finite, means, nan),
        model_statistics=jnp.where(all_finite, model_stats, nan),
        long_run_std=jnp.where(all_finite, lrv_std, nan),
        bootstrap_statistics=jnp.where(all_finite, boot_stats, nan),
        best_model_index=best_idx,
        valid=all_finite,
        status=status,
        method="white_rc",
        num_models=num_models,
        sample_size=num_obs,
        num_bootstrap=draws,
        mean_block_length=block_length,
        higher_is_better=higher,
        evidence=evidence,
        result_id=result_id,
    )


@checked
def hansen_spa_test(
    benchmark_relative_returns: ArrayLike,
    /,
    *,
    key: PRNGKey,
    num_bootstrap: int = 500,
    mean_block_length: float = 5.0,
    higher_is_better: bool = True,
    law: PhysicalLaw | None = None,
) -> RealityCheckResult:
    """Hansen (2005) Superior Predictive Ability test (lower, consistent, upper p)."""
    higher = _require_bool(higher_is_better, "higher_is_better")
    draws, block_length = _validate_bootstrap_params(num_bootstrap, mean_block_length)
    data, all_finite = _prepare_relative_panel(
        benchmark_relative_returns,
        "benchmark_relative_returns",
        higher,
    )
    num_obs, num_models = data.shape
    dtype = data.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    tol = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    sqrt_t = jnp.sqrt(jnp.asarray(num_obs, dtype=dtype))

    weights = _stationary_bootstrap_weights(num_obs, draws, block_length, key, dtype)
    means = jnp.mean(data, axis=0)
    boot_means = weights @ data
    lrv = _politis_romano_long_run_variance(data, block_length)
    lrv_std = jnp.sqrt(lrv)

    positive_std = lrv_std > tol
    safe_std = jnp.where(positive_std, lrv_std, one)
    model_t = jnp.where(
        positive_std,
        sqrt_t * means / safe_std,
        jnp.where(
            jnp.abs(means) <= tol,
            zero,
            jnp.copysign(jnp.asarray(jnp.inf, dtype=dtype), means),
        ),
    )
    test_stat = jnp.maximum(zero, jnp.max(model_t))

    # Hansen (2005) recentering thresholds: mu_lower <= mu_consistent <= mu_upper = 0.
    log_log_t = jnp.maximum(
        jnp.log(jnp.maximum(jnp.log(jnp.asarray(num_obs, dtype=dtype)), one)), zero
    )
    consistent_threshold = -jnp.sqrt(jnp.asarray(2.0, dtype=dtype) * log_log_t)
    mu_lower = jnp.minimum(means, zero)
    mu_consistent = jnp.where(model_t < consistent_threshold, means, zero)

    centered_boot = sqrt_t * (boot_means - means[None, :])
    boot_upper_z = jnp.where(
        positive_std[None, :], centered_boot / safe_std[None, :], zero
    )
    boot_consistent_z = jnp.where(
        positive_std[None, :],
        (centered_boot + sqrt_t * mu_consistent[None, :]) / safe_std[None, :],
        zero,
    )
    boot_lower_z = jnp.where(
        positive_std[None, :],
        (centered_boot + sqrt_t * mu_lower[None, :]) / safe_std[None, :],
        zero,
    )
    boot_upper = jnp.maximum(zero, jnp.max(boot_upper_z, axis=1))
    boot_consistent = jnp.maximum(zero, jnp.max(boot_consistent_z, axis=1))
    boot_lower = jnp.maximum(zero, jnp.max(boot_lower_z, axis=1))

    denom = jnp.asarray(draws + 1, dtype=dtype)
    p_lower = (one + jnp.sum((boot_lower >= test_stat).astype(dtype))) / denom
    p_consistent = (one + jnp.sum((boot_consistent >= test_stat).astype(dtype))) / denom
    p_upper = (one + jnp.sum((boot_upper >= test_stat).astype(dtype))) / denom

    best_idx = jnp.argmax(model_t).astype(jnp.int32)
    status = jnp.where(
        all_finite, VALIDATION_STATUS_OK, VALIDATION_STATUS_NONFINITE
    ).astype(jnp.int32)

    result_id = canonical_fingerprint(
        {
            "kind": "reality-check-result",
            "method": "hansen_spa",
            "sample_size": num_obs,
            "num_models": num_models,
            "num_bootstrap": draws,
            "mean_block_length": block_length,
            "higher_is_better": higher,
        }
    )
    evidence = _validation_evidence(
        "hansen-spa",
        {"sample_size": num_obs, "num_models": num_models},
        {"method": "hansen_spa", "higher_is_better": higher},
        {"num_bootstrap": draws, "mean_block_length": block_length},
        law,
    )
    return RealityCheckResult(
        test_statistic=jnp.where(all_finite, test_stat, nan),
        p_value=jnp.where(all_finite, p_consistent, nan),
        p_lower=jnp.where(all_finite, p_lower, nan),
        p_consistent=jnp.where(all_finite, p_consistent, nan),
        p_upper=jnp.where(all_finite, p_upper, nan),
        model_means=jnp.where(all_finite, means, nan),
        model_statistics=jnp.where(all_finite, model_t, nan),
        long_run_std=jnp.where(all_finite, lrv_std, nan),
        bootstrap_statistics=jnp.where(all_finite, boot_consistent, nan),
        best_model_index=best_idx,
        valid=all_finite,
        status=status,
        method="hansen_spa",
        num_models=num_models,
        sample_size=num_obs,
        num_bootstrap=draws,
        mean_block_length=block_length,
        higher_is_better=higher,
        evidence=evidence,
        result_id=result_id,
    )


@final
class ModelConfidenceSetResult(StrictModule):
    """Hansen, Lunde & Nason (2011) Model Confidence Set sequential elimination output."""

    included_mask: Array
    elimination_order: Array
    mcs_pvalues: Array
    step_pvalues: Array
    test_statistic_trace: Array
    mean_losses: Array
    valid: Array
    status: Array
    alpha: float = eqx.field(static=True)
    statistic: MCSStatistic = eqx.field(static=True)
    num_models: int = eqx.field(static=True)
    sample_size: int = eqx.field(static=True)
    num_bootstrap: int = eqx.field(static=True)
    mean_block_length: float = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


def _mcs_range_step(
    active: Array,
    mean_losses: Array,
    boot_delta: Array,
    pair_se: Array,
    /,
) -> tuple[Array, Array, Array]:
    dtype = mean_losses.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tol = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    pair_active = active[:, None] & active[None, :]
    diff = mean_losses[:, None] - mean_losses[None, :]
    pos_se = pair_se > tol
    safe_se = jnp.where(pos_se, pair_se, one)
    t_obs_mat = jnp.where(
        pair_active,
        jnp.where(
            pos_se,
            diff / safe_se,
            jnp.where(
                jnp.abs(diff) <= tol,
                zero,
                jnp.copysign(jnp.asarray(jnp.inf, dtype=dtype), diff),
            ),
        ),
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    # Hansen-Lunde-Nason (2011) Eq. (8): eliminate active model i maximizing sup_j t_{ij}.
    per_model_max = jnp.max(t_obs_mat, axis=1)
    per_model_masked = jnp.where(
        active, per_model_max, jnp.asarray(-jnp.inf, dtype=dtype)
    )
    eliminated = jnp.argmax(per_model_masked).astype(jnp.int32)
    t_obs = jnp.maximum(zero, jnp.max(per_model_masked))

    inv_se = jnp.where(pair_active & pos_se, one / safe_se, zero)

    def boot_range_one(delta_b: Array) -> Array:
        pair_b = jnp.abs(delta_b[:, None] - delta_b[None, :]) * inv_se
        return jnp.max(pair_b)

    t_boot = jax.lax.map(boot_range_one, boot_delta, batch_size=_MCS_BATCH_SIZE)
    draws = boot_delta.shape[0]
    p_step = (one + jnp.sum((t_boot >= t_obs).astype(dtype))) / jnp.asarray(
        draws + 1, dtype=dtype
    )
    return eliminated, t_obs, p_step


def _mcs_max_step(
    active: Array,
    mean_losses: Array,
    boot_delta: Array,
    /,
) -> tuple[Array, Array, Array]:
    dtype = mean_losses.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    tol = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    active_count = jnp.maximum(jnp.sum(active).astype(dtype), one)
    active_mean_loss = jnp.sum(jnp.where(active, mean_losses, zero)) / active_count
    d_bar = mean_losses - active_mean_loss

    boot_active_mean = (
        jnp.sum(jnp.where(active[None, :], boot_delta, zero), axis=1, keepdims=True)
        / active_count
    )
    boot_d = boot_delta - boot_active_mean
    se = jnp.sqrt(jnp.maximum(jnp.mean(jnp.square(boot_d), axis=0), zero))
    pos_se = se > tol
    safe_se = jnp.where(pos_se, se, one)

    t_obs_vec = jnp.where(
        active,
        jnp.where(
            pos_se,
            d_bar / safe_se,
            jnp.where(
                jnp.abs(d_bar) <= tol,
                zero,
                jnp.copysign(jnp.asarray(jnp.inf, dtype=dtype), d_bar),
            ),
        ),
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    eliminated = jnp.argmax(t_obs_vec).astype(jnp.int32)
    t_obs = jnp.maximum(zero, jnp.max(t_obs_vec))

    t_boot_mat = jnp.where(
        active[None, :] & pos_se[None, :],
        boot_d / safe_se[None, :],
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    t_boot = jnp.maximum(zero, jnp.max(t_boot_mat, axis=1))
    draws = boot_delta.shape[0]
    p_step = (one + jnp.sum((t_boot >= t_obs).astype(dtype))) / jnp.asarray(
        draws + 1, dtype=dtype
    )
    return eliminated, t_obs, p_step


def _run_mcs_elimination(
    mean_losses: Array,
    boot_delta: Array,
    statistic: MCSStatistic,
    /,
) -> tuple[Array, Array, Array, Array]:
    num_models = mean_losses.shape[0]
    dtype = mean_losses.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    if num_models == 1:
        return (
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([1.0], dtype=dtype),
            jnp.zeros((0,), dtype=dtype),
            jnp.zeros((0,), dtype=dtype),
        )
    draws = boot_delta.shape[0]
    cov = (boot_delta.T @ boot_delta) / jnp.asarray(draws, dtype=dtype)
    diag = jnp.diag(cov)
    pair_var = jnp.maximum(
        diag[:, None] + diag[None, :] - jnp.asarray(2.0, dtype=dtype) * cov,
        jnp.asarray(0.0, dtype=dtype),
    )
    pair_se = jnp.sqrt(pair_var)

    def scan_step(
        carry: tuple[Array, Array],
        _: None,
    ) -> tuple[tuple[Array, Array], tuple[Array, Array, Array, Array]]:
        active, running_max_p = carry
        match statistic:
            case "range":
                eliminated, t_obs, p_step = _mcs_range_step(
                    active, mean_losses, boot_delta, pair_se
                )
            case "max":
                eliminated, t_obs, p_step = _mcs_max_step(active, mean_losses, boot_delta)
            case _:
                assert_never(statistic)
        mcs_p = jnp.maximum(running_max_p, p_step)
        next_active = active.at[eliminated].set(False)
        return (next_active, mcs_p), (eliminated, t_obs, p_step, mcs_p)

    init_active = jnp.ones((num_models,), dtype=jnp.bool_)
    (final_active, _), (elim_prefix, stat_trace, step_p, mcs_p_prefix) = jax.lax.scan(
        scan_step,
        (init_active, jnp.asarray(0.0, dtype=dtype)),
        None,
        length=num_models - 1,
    )
    survivor = jnp.argmax(final_active.astype(jnp.int32)).astype(jnp.int32)
    elimination_order = jnp.concatenate((elim_prefix, survivor[None]))
    ordered_pvalues = jnp.concatenate((mcs_p_prefix, one[None]))
    mcs_pvalues = (
        jnp.zeros((num_models,), dtype=dtype).at[elimination_order].set(ordered_pvalues)
    )
    return elimination_order, mcs_pvalues, step_p, stat_trace


@checked
def model_confidence_set(
    loss_matrix: ArrayLike,
    /,
    *,
    alpha: float = 0.10,
    key: PRNGKey,
    num_bootstrap: int = 500,
    mean_block_length: float = 5.0,
    statistic: MCSStatistic = "range",
    law: PhysicalLaw | None = None,
) -> ModelConfidenceSetResult:
    """Hansen, Lunde & Nason (2011) Model Confidence Set (lower loss is better)."""
    level = _open_unit_interval(alpha, "alpha")
    draws, block_length = _validate_bootstrap_params(num_bootstrap, mean_block_length)
    resolved_stat = parse(statistic, MCSStatistic, "statistic")
    losses = _as_real_float_array(loss_matrix, "loss_matrix")
    if losses.ndim != 2 or losses.shape[0] < 2 or losses.shape[1] < 1:
        raise ValueError(
            "loss_matrix must have shape (time, models) with time >= 2 and models >= 1."
        )
    num_obs, num_models = losses.shape
    dtype = losses.dtype
    nan = jnp.asarray(jnp.nan, dtype=dtype)
    all_finite = jnp.all(jnp.isfinite(losses))
    safe_losses = jnp.where(all_finite, losses, jnp.asarray(0.0, dtype=dtype))

    weights = _stationary_bootstrap_weights(num_obs, draws, block_length, key, dtype)
    mean_losses = jnp.mean(safe_losses, axis=0)
    boot_means = weights @ safe_losses
    boot_delta = boot_means - mean_losses[None, :]

    elim_order, mcs_p, step_p, stat_trace = _run_mcs_elimination(
        mean_losses, boot_delta, resolved_stat
    )
    included = all_finite & (mcs_p >= jnp.asarray(level, dtype=dtype))
    status = jnp.where(
        all_finite, VALIDATION_STATUS_OK, VALIDATION_STATUS_NONFINITE
    ).astype(jnp.int32)

    result_id = canonical_fingerprint(
        {
            "kind": "model-confidence-set-result",
            "sample_size": num_obs,
            "num_models": num_models,
            "alpha": level,
            "statistic": resolved_stat,
            "num_bootstrap": draws,
            "mean_block_length": block_length,
        }
    )
    evidence = _validation_evidence(
        "model-confidence-set",
        {"sample_size": num_obs, "num_models": num_models},
        {"alpha": level, "statistic": resolved_stat},
        {"num_bootstrap": draws, "mean_block_length": block_length},
        law,
    )
    return ModelConfidenceSetResult(
        included_mask=included,
        elimination_order=elim_order,
        mcs_pvalues=jnp.where(all_finite, mcs_p, nan),
        step_pvalues=jnp.where(all_finite, step_p, nan),
        test_statistic_trace=jnp.where(all_finite, stat_trace, nan),
        mean_losses=jnp.where(all_finite, mean_losses, nan),
        valid=all_finite,
        status=status,
        alpha=level,
        statistic=resolved_stat,
        num_models=num_models,
        sample_size=num_obs,
        num_bootstrap=draws,
        mean_block_length=block_length,
        evidence=evidence,
        result_id=result_id,
    )


# ---------------------------------------------------------------------------
# 5. Structural Causal-Clock Trace Auditor & Future-Perturbation Auditor
# ---------------------------------------------------------------------------


@final
class CausalClockAuditResult(StrictModule):
    """Causal-clock admissibility and future-perturbation sensitivity audit."""

    passed: Array
    violation_count: Array
    max_lookahead_ns: Array
    first_violation_index: Array
    step_violation_mask: Array
    feature_violation_mask: Array
    feature_violation_counts: Array
    max_future_sensitivity: Array
    step_future_sensitivity: Array
    chronological: Array
    audit_kind: CausalAuditKind = eqx.field(static=True)
    allow_equality: bool = eqx.field(static=True)
    num_steps: int = eqx.field(static=True)
    num_features: int = eqx.field(static=True)
    feature_names: tuple[str, ...] | None = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    result_id: str = eqx.field(static=True)


def _normalize_feature_names(
    feature_names: Sequence[str] | None,
    num_features: int,
    /,
) -> tuple[str, ...] | None:
    if feature_names is None:
        return None
    names = unique_identifiers(feature_names, "feature_names")
    if len(names) != num_features:
        raise ValueError(
            f"feature_names length ({len(names)}) must match "
            f"feature count ({num_features})."
        )
    return names


@checked
def audit_causal_clock_trace(
    decision_times_ns: ArrayLike,
    accessed_available_times_ns: ArrayLike,
    /,
    *,
    feature_names: Sequence[str] | None = None,
    allow_equality: bool = True,
    row_valid: ArrayLike | None = None,
    law: PhysicalLaw | None = None,
) -> CausalClockAuditResult:
    """Verify accessed availability timestamps never exceed decision timestamps."""
    allow_eq = _require_bool(allow_equality, "allow_equality")
    decision = _as_int64_timestamps(decision_times_ns, "decision_times_ns")
    accessed = _as_int64_timestamps(
        accessed_available_times_ns, "accessed_available_times_ns"
    )
    if decision.ndim != 1 or decision.shape[0] < 1:
        raise ValueError("decision_times_ns must be a non-empty 1D integer array.")
    num_steps = decision.shape[0]
    if accessed.ndim == 1:
        accessed_2d = accessed[:, None]
    elif accessed.ndim == 2:
        accessed_2d = accessed
    else:
        raise ValueError(
            "accessed_available_times_ns must have shape (steps,) or (steps, features)."
        )
    if accessed_2d.shape[0] != num_steps or accessed_2d.shape[1] < 1:
        raise ValueError(
            "accessed_available_times_ns leading axis must match decision_times_ns "
            "and have at least one feature column."
        )
    num_features = accessed_2d.shape[1]
    names = _normalize_feature_names(feature_names, num_features)
    if row_valid is None:
        valid = jnp.ones((num_steps,), dtype=jnp.bool_)
    else:
        valid = jnp.asarray(row_valid, dtype=jnp.bool_)
        if valid.shape != (num_steps,):
            raise ValueError("row_valid must match decision_times_ns shape.")

    lookahead = accessed_2d - decision[:, None]
    viol_matrix = valid[:, None] & (
        (accessed_2d > decision[:, None])
        if allow_eq
        else (accessed_2d >= decision[:, None])
    )
    violation_count = jnp.sum(viol_matrix).astype(jnp.int32)
    passed = violation_count == jnp.asarray(0, dtype=jnp.int32)
    step_viol = jnp.any(viol_matrix, axis=1)
    feature_viol = jnp.any(viol_matrix, axis=0)
    feature_counts = jnp.sum(viol_matrix, axis=0).astype(jnp.int32)
    zero_ns = jnp.asarray(0, dtype=jnp.int64)
    max_lookahead = jnp.max(
        jnp.where(viol_matrix, jnp.maximum(lookahead, zero_ns), zero_ns)
    ).astype(jnp.int64)
    first_viol = jnp.where(
        jnp.any(step_viol),
        jnp.argmax(step_viol).astype(jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
    )
    if num_steps >= 2:
        int64_min = jnp.asarray(jnp.iinfo(jnp.int64).min, dtype=jnp.int64)
        running_max = jax.lax.associative_scan(
            jnp.maximum, jnp.where(valid, decision, int64_min)
        )
        chronological = jnp.all(
            jnp.where(valid[1:], decision[1:] >= running_max[:-1], True)
        )
    else:
        chronological = jnp.asarray(True)

    result_id = canonical_fingerprint(
        {
            "kind": "causal-clock-audit-result",
            "audit_kind": "clock_trace",
            "num_steps": num_steps,
            "num_features": num_features,
            "allow_equality": allow_eq,
            "feature_names": names,
        }
    )
    evidence = _validation_evidence(
        "causal-clock-trace-audit",
        {"num_steps": num_steps, "num_features": num_features},
        {"audit_kind": "clock_trace", "allow_equality": allow_eq},
        {"feature_names": names},
        law,
    )
    return CausalClockAuditResult(
        passed=passed,
        violation_count=violation_count,
        max_lookahead_ns=max_lookahead,
        first_violation_index=first_viol,
        step_violation_mask=step_viol,
        feature_violation_mask=feature_viol,
        feature_violation_counts=feature_counts,
        max_future_sensitivity=jnp.asarray(0.0, dtype=jnp.float64),
        step_future_sensitivity=jnp.zeros((num_steps,), dtype=jnp.float64),
        chronological=chronological,
        audit_kind="clock_trace",
        allow_equality=allow_eq,
        num_steps=num_steps,
        num_features=num_features,
        feature_names=names,
        evidence=evidence,
        result_id=result_id,
    )


def _perturbation_sensitivity_matrix(
    estimator_fn: Callable[[Array, Array], ArrayLike],
    times: Array,
    feat: Array,
    baseline: Array,
    delta: Array,
    /,
) -> Array:
    """Compute ``(T - 1, T)`` max absolute output change when perturbing suffix ``k:``."""
    num_steps = times.shape[0]
    dtype = baseline.dtype
    row_indices = jnp.arange(num_steps, dtype=jnp.int32)
    reduce_axes = tuple(range(1, baseline.ndim))
    mask_shape = (num_steps,) + (1,) * (feat.ndim - 1)

    def probe_suffix(carry: None, k: Array) -> tuple[None, Array]:
        suffix_mask = (row_indices >= k).reshape(mask_shape)
        pert_pos = jnp.where(suffix_mask, feat + delta, feat)
        pert_neg = jnp.where(suffix_mask, feat - delta, feat)
        out_pos = jnp.asarray(estimator_fn(times, pert_pos), dtype=dtype)
        out_neg = jnp.asarray(estimator_fn(times, pert_neg), dtype=dtype)
        if out_pos.shape != baseline.shape or out_neg.shape != baseline.shape:
            raise ValueError(
                "estimator_fn must return a consistent shape across perturbed inputs."
            )
        diff = jnp.maximum(jnp.abs(out_pos - baseline), jnp.abs(out_neg - baseline))
        if reduce_axes:
            step_diff = jnp.max(diff, axis=reduce_axes)
        else:
            step_diff = diff
        return carry, step_diff

    suffix_starts = jnp.arange(1, num_steps, dtype=jnp.int32)
    _, sensitivity = jax.lax.scan(probe_suffix, None, suffix_starts)
    return sensitivity


@checked
def audit_estimator_causality(
    estimator_fn: Callable[[Array, Array], ArrayLike],
    times_ns: ArrayLike,
    features: ArrayLike,
    /,
    *,
    perturbation_scale: float = 1.0,
    tolerance: float = 1e-10,
    feature_names: Sequence[str] | None = None,
    per_feature: bool = False,
    law: PhysicalLaw | None = None,
) -> CausalClockAuditResult:
    """Structurally perturb future suffix rows ``(t+1):`` to certify causal predictions.

    ``estimator_fn`` accepts ``(times_ns, features)`` and returns predictions
    whose leading axis matches ``times_ns``. For every suffix start ``k = 1..T-1``,
    both positive and negative non-constant perturbations are applied to rows
    ``k:`` so linear cancellation and one-sided saturation cannot mask lookahead.
    """
    scale = _positive_real(perturbation_scale, "perturbation_scale")
    tol = _nonnegative_real(tolerance, "tolerance")
    by_feature = _require_bool(per_feature, "per_feature")

    times = _as_int64_timestamps(times_ns, "times_ns")
    feat = _as_real_float_array(features, "features")
    if times.ndim != 1 or times.shape[0] < 2:
        raise ValueError("times_ns must be a 1D integer array with at least 2 steps.")
    num_steps = times.shape[0]
    if feat.ndim < 1 or feat.shape[0] != num_steps:
        raise ValueError("features leading dimension must match times_ns length.")
    num_features = 1 if feat.ndim == 1 else math.prod(feat.shape[1:])
    names = _normalize_feature_names(feature_names, num_features)

    baseline = _as_real_float_array(estimator_fn(times, feat), "estimator output")
    if baseline.ndim < 1 or baseline.shape[0] != num_steps:
        raise ValueError(
            "estimator_fn output must have leading axis matching times_ns length."
        )
    dtype = baseline.dtype
    tol_arr = jnp.asarray(tol, dtype=dtype)
    zero_ns = jnp.asarray(0, dtype=jnp.int64)

    # Non-constant deterministic perturbation defeats difference-based cancellations.
    base_noise = jr.normal(jr.key(0), shape=feat.shape, dtype=feat.dtype)
    delta = jnp.asarray(scale, dtype=feat.dtype) * (
        base_noise + jnp.copysign(jnp.asarray(0.5, dtype=feat.dtype), base_noise)
    )

    t_idx = jnp.arange(num_steps, dtype=jnp.int32)[None, :]
    k_idx = jnp.arange(1, num_steps, dtype=jnp.int32)[:, None]
    strictly_past = t_idx < k_idx
    horizon_matrix = jnp.maximum(times[k_idx] - times[t_idx], zero_ns)

    if by_feature and feat.ndim == 2:
        feature_sens = []
        feature_viols = []
        feature_counts = []
        max_lookahead = zero_ns
        for col in range(feat.shape[1]):
            col_mask = (jnp.arange(feat.shape[1], dtype=jnp.int32) == col)[None, :]
            col_delta = jnp.where(col_mask, delta, jnp.asarray(0.0, dtype=feat.dtype))
            sens_mat = _perturbation_sensitivity_matrix(
                estimator_fn, times, feat, baseline, col_delta
            )
            past_sens = jnp.where(strictly_past, sens_mat, jnp.asarray(0.0, dtype=dtype))
            leaked_mat = strictly_past & ((sens_mat > tol_arr) | ~jnp.isfinite(sens_mat))
            step_leaked = jnp.any(leaked_mat, axis=0)
            feature_sens.append(jnp.max(past_sens, axis=0))
            feature_viols.append(jnp.any(step_leaked))
            feature_counts.append(jnp.sum(step_leaked).astype(jnp.int32))
            col_lookahead = jnp.max(jnp.where(leaked_mat, horizon_matrix, zero_ns))
            max_lookahead = jnp.maximum(max_lookahead, col_lookahead)
        step_sensitivity = jnp.max(jnp.stack(feature_sens, axis=0), axis=0)
        step_viol = (step_sensitivity > tol_arr) | ~jnp.isfinite(step_sensitivity)
        feature_viol_mask = jnp.stack(feature_viols, axis=0)
        feature_viol_counts = jnp.stack(feature_counts, axis=0)
    else:
        sens_mat = _perturbation_sensitivity_matrix(
            estimator_fn, times, feat, baseline, delta
        )
        past_sens = jnp.where(strictly_past, sens_mat, jnp.asarray(0.0, dtype=dtype))
        leaked_mat = strictly_past & ((sens_mat > tol_arr) | ~jnp.isfinite(sens_mat))
        step_sensitivity = jnp.max(past_sens, axis=0)
        step_viol = jnp.any(leaked_mat, axis=0)
        max_lookahead = jnp.max(jnp.where(leaked_mat, horizon_matrix, zero_ns)).astype(
            jnp.int64
        )
        any_viol = jnp.any(step_viol)
        viol_total = jnp.sum(step_viol).astype(jnp.int32)
        feature_viol_mask = jnp.full((num_features,), any_viol, dtype=jnp.bool_)
        feature_viol_counts = jnp.full((num_features,), viol_total, dtype=jnp.int32)

    violation_count = jnp.sum(step_viol).astype(jnp.int32)
    baseline_finite = jnp.all(jnp.isfinite(baseline))
    passed = baseline_finite & (violation_count == jnp.asarray(0, dtype=jnp.int32))
    first_viol = jnp.where(
        jnp.any(step_viol),
        jnp.argmax(step_viol).astype(jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
    )
    max_sens = jnp.max(step_sensitivity).astype(jnp.float64)
    chronological = jnp.all(times[1:] >= times[:-1])

    result_id = canonical_fingerprint(
        {
            "kind": "causal-clock-audit-result",
            "audit_kind": "estimator_perturbation",
            "num_steps": num_steps,
            "num_features": num_features,
            "perturbation_scale": scale,
            "tolerance": tol,
            "per_feature": by_feature,
            "feature_names": names,
        }
    )
    evidence = _validation_evidence(
        "causal-estimator-perturbation-audit",
        {"num_steps": num_steps, "num_features": num_features},
        {
            "audit_kind": "estimator_perturbation",
            "perturbation_scale": scale,
            "tolerance": tol,
        },
        {"per_feature": by_feature, "feature_names": names},
        law,
    )
    return CausalClockAuditResult(
        passed=passed,
        violation_count=violation_count,
        max_lookahead_ns=max_lookahead.astype(jnp.int64),
        first_violation_index=first_viol,
        step_violation_mask=step_viol,
        feature_violation_mask=feature_viol_mask,
        feature_violation_counts=feature_viol_counts,
        max_future_sensitivity=max_sens,
        step_future_sensitivity=step_sensitivity.astype(jnp.float64),
        chronological=chronological,
        audit_kind="estimator_perturbation",
        allow_equality=True,
        num_steps=num_steps,
        num_features=num_features,
        feature_names=names,
        evidence=evidence,
        result_id=result_id,
    )


__all__ = [
    "CPCVEvaluationMode",
    "CPCVPlan",
    "CPCVResult",
    "CPCVScoreMetric",
    "CPCVSplit",
    "CausalAuditKind",
    "CausalClockAuditResult",
    "DeflatedSharpeResult",
    "MCSStatistic",
    "ModelConfidenceSetResult",
    "PBOResult",
    "PreparedCPCV",
    "RealityCheckMethod",
    "RealityCheckResult",
    "VALIDATION_STATUS_DEGENERATE",
    "VALIDATION_STATUS_NONFINITE",
    "VALIDATION_STATUS_OK",
    "audit_causal_clock_trace",
    "audit_estimator_causality",
    "deflated_sharpe_ratio",
    "evaluate_cpcv",
    "hansen_spa_test",
    "model_confidence_set",
    "prepare_cpcv",
    "prepare_cpcv_from_indices",
    "probability_of_backtest_overfitting",
    "white_reality_check",
]
