#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._strict import StrictModule
from ..._validation import finite_real_scalar, positive_integer


def _as_real_floating(value: ArrayLike, name: str, /) -> Array:
    result = jnp.asarray(value)
    if not (
        jnp.issubdtype(result.dtype, jnp.floating)
        or jnp.issubdtype(result.dtype, jnp.integer)
    ):
        raise TypeError(f"{name} must contain real numeric values.")
    if not jnp.issubdtype(result.dtype, jnp.floating):
        result = result.astype(jnp.result_type(result.dtype, jnp.float32))
    return result


def _finite_array(value: ArrayLike, name: str, /, *, ndim: int) -> Array:
    result = _as_real_floating(value, name)
    if result.ndim != ndim or 0 in result.shape:
        kind = "vector" if ndim == 1 else "matrix"
        raise ValueError(f"{name} must be a non-empty {kind}.")
    if not bool(np.all(np.isfinite(np.asarray(result)))):
        raise ValueError(f"{name} must be finite.")
    return result


def _bound_vector(value: ArrayLike, name: str, /, *, lower: bool) -> Array:
    result = _as_real_floating(value, name)
    if result.ndim != 1 or result.shape[0] == 0:
        raise ValueError(f"{name} must be a non-empty vector.")
    host = np.asarray(result)
    invalid_infinity = np.isposinf(host) if lower else np.isneginf(host)
    if np.any(np.isnan(host)) or np.any(invalid_infinity):
        direction = "positive" if lower else "negative"
        raise ValueError(f"{name} cannot contain NaN or {direction} infinity.")
    return result


def _validate_weight_bounds(
    lower_weights: ArrayLike | None,
    upper_weights: ArrayLike | None,
    /,
) -> tuple[Array | None, Array | None]:
    lower = (
        None
        if lower_weights is None
        else _bound_vector(lower_weights, "lower_weights", lower=True)
    )
    upper = (
        None
        if upper_weights is None
        else _bound_vector(upper_weights, "upper_weights", lower=False)
    )
    if lower is not None and upper is not None:
        if lower.shape != upper.shape:
            raise ValueError("Weight bounds must have identical shapes.")
        if bool(np.any(np.asarray(lower) > np.asarray(upper))):
            raise ValueError("lower_weights must not exceed upper_weights.")
    return lower, upper


def _validate_linear_constraints(
    linear_matrix: ArrayLike | None,
    linear_lower: ArrayLike | None,
    linear_upper: ArrayLike | None,
    /,
) -> tuple[Array | None, Array | None, Array | None]:
    supplied = (linear_matrix, linear_lower, linear_upper)
    if all(value is None for value in supplied):
        return None, None, None
    if any(value is None for value in supplied):
        raise ValueError(
            "linear_matrix, linear_lower, and linear_upper must be supplied together."
        )
    if linear_matrix is None or linear_lower is None or linear_upper is None:
        raise RuntimeError("Linear constraint components unexpectedly missing.")
    matrix = _finite_array(linear_matrix, "linear_matrix", ndim=2)
    linear_lo = _bound_vector(linear_lower, "linear_lower", lower=True).astype(
        matrix.dtype
    )
    linear_hi = _bound_vector(linear_upper, "linear_upper", lower=False).astype(
        matrix.dtype
    )
    rows = matrix.shape[0]
    if linear_lo.shape != (rows,) or linear_hi.shape != (rows,):
        raise ValueError(f"Linear bounds must both have shape ({rows},).")
    if bool(np.any(np.asarray(linear_lo) > np.asarray(linear_hi))):
        raise ValueError("Linear bounds must be ordered.")
    return matrix, linear_lo, linear_hi


def _validate_optional_limit(
    value: float | None, name: str, /, *, allow_zero: bool
) -> float | None:
    if value is None:
        return None
    scalar = finite_real_scalar(value, name)
    valid = scalar >= 0.0 if allow_zero else scalar > 0.0
    if not valid:
        relation = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {relation}.")
    return scalar


def _validate_optional_vector(
    value: ArrayLike | None, name: str, /, *, strictly_positive: bool
) -> Array | None:
    if value is None:
        return None
    array = _finite_array(value, name, ndim=1)
    host = np.asarray(array)
    invalid = np.any(host <= 0.0) if strictly_positive else np.any(host < 0.0)
    if bool(invalid):
        relation = "strictly positive" if strictly_positive else "non-negative"
        raise ValueError(f"{name} must be {relation}.")
    return array


@final
class RobustSOCConstraint(StrictModule):
    """Ellipsoidal robust bound ``nominal·w + radius ||Lᵀw||₂ <= bound``."""

    nominal: Array
    factor_loading: Array
    radius: float = eqx.field(static=True)
    bound: float = eqx.field(static=True)
    constraint_id: str = eqx.field(static=True)

    def __init__(
        self,
        nominal: ArrayLike,
        factor_loading: ArrayLike,
        /,
        *,
        radius: float,
        bound: float,
        constraint_id: str = "robust-soc",
    ) -> None:
        nominal_ = _finite_array(nominal, "nominal", ndim=1)
        loading = _finite_array(factor_loading, "factor_loading", ndim=2).astype(
            nominal_.dtype
        )
        if loading.shape[0] != nominal_.shape[0]:
            raise ValueError(
                "factor_loading must have one row per nominal exposure coordinate."
            )
        radius_ = finite_real_scalar(radius, "radius")
        bound_ = finite_real_scalar(bound, "bound")
        identifier = str(constraint_id)
        if radius_ < 0.0:
            raise ValueError("radius must be finite and non-negative.")
        if not identifier:
            raise ValueError("constraint_id must be non-empty.")
        self.nominal = nominal_
        self.factor_loading = loading
        self.radius = radius_
        self.bound = bound_
        self.constraint_id = identifier


@final
class ScenarioTree(StrictModule):
    """Finite scenario histories used to compile deterministic nonanticipativity."""

    history_labels: Array
    scenario_count: int = eqx.field(static=True)
    stage_count: int = eqx.field(static=True)
    tree_id: str = eqx.field(static=True)

    def __init__(
        self, history_labels: ArrayLike, /, *, tree_id: str = "scenario-tree"
    ) -> None:
        labels = np.asarray(history_labels)
        if labels.ndim != 2 or 0 in labels.shape:
            raise ValueError(
                "history_labels must be a non-empty (scenario, stage) matrix."
            )
        if not np.issubdtype(labels.dtype, np.integer):
            raise TypeError("history_labels must contain integers.")
        if np.any(labels < 0):
            raise ValueError("history_labels must be non-negative.")
        scenarios, stages = map(int, labels.shape)
        if np.unique(labels[:, 0]).size != 1:
            raise ValueError("Every scenario must share the root history at stage zero.")
        for stage in range(1, stages):
            previous = labels[:, stage - 1]
            current = labels[:, stage]
            for history in np.unique(current):
                members = previous[current == history]
                if np.unique(members).size != 1:
                    raise ValueError(
                        "Scenario histories cannot reconverge after becoming distinct."
                    )
        identifier = str(tree_id)
        if not identifier:
            raise ValueError("tree_id must be non-empty.")
        self.history_labels = jnp.asarray(labels, dtype=jnp.int32)
        self.scenario_count = scenarios
        self.stage_count = stages
        self.tree_id = identifier

    def _nonanticipativity_pairs(
        self, asset_count: int, /
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return deterministic ``(left_col, right_col, asset)`` index triplets."""

        assets = positive_integer(asset_count, "asset_count")
        labels = np.asarray(self.history_labels)
        asset_range = np.arange(assets, dtype=np.int32)
        left_chunks: list[np.ndarray] = []
        right_chunks: list[np.ndarray] = []
        asset_chunks: list[np.ndarray] = []
        for stage in range(self.stage_count):
            for history in np.unique(labels[:, stage]):
                members = np.flatnonzero(labels[:, stage] == history)
                representative = int(members[0])
                right_base = (representative * self.stage_count + stage) * assets
                for scenario in members[1:]:
                    left_base = (int(scenario) * self.stage_count + stage) * assets
                    left_chunks.append(left_base + asset_range)
                    right_chunks.append(right_base + asset_range)
                    asset_chunks.append(asset_range)
        if not left_chunks:
            empty = np.empty((0,), dtype=np.int32)
            return empty, empty, empty
        return (
            np.concatenate(left_chunks),
            np.concatenate(right_chunks),
            np.concatenate(asset_chunks),
        )

    def nonanticipativity_matrix(self, asset_count: int, /) -> Array:
        """Return deterministic equality rows for equal observed histories."""

        left, right, _ = self._nonanticipativity_pairs(asset_count)
        assets = positive_integer(asset_count, "asset_count")
        variables = self.scenario_count * self.stage_count * assets
        count = left.size
        if count == 0:
            return jnp.asarray(np.empty((0, variables), dtype=np.float64))
        matrix = np.zeros((count, variables), dtype=np.float64)
        row_ids = np.arange(count, dtype=np.int32)
        matrix[row_ids, left] = 1.0
        matrix[row_ids, right] = -1.0
        return jnp.asarray(matrix)


@final
class PortfolioConstraints(StrictModule):
    """Validated portfolio feasibility contract, independent of an objective law."""

    lower_weights: Array | None
    upper_weights: Array | None
    budget: float = eqx.field(static=True)
    linear_matrix: Array | None
    linear_lower: Array | None
    linear_upper: Array | None
    turnover_limit: float | None = eqx.field(static=True)
    gross_limit: float | None = eqx.field(static=True)
    lot_sizes: Array | None
    maximum_cardinality: int | None = eqx.field(static=True)
    fixed_fees: Array | None
    robust: tuple[RobustSOCConstraint, ...]
    scenario_tree: ScenarioTree | None

    def __init__(
        self,
        *,
        lower_weights: ArrayLike | None = None,
        upper_weights: ArrayLike | None = None,
        budget: float = 1.0,
        linear_matrix: ArrayLike | None = None,
        linear_lower: ArrayLike | None = None,
        linear_upper: ArrayLike | None = None,
        turnover_limit: float | None = None,
        gross_limit: float | None = None,
        lot_sizes: ArrayLike | None = None,
        maximum_cardinality: int | None = None,
        fixed_fees: ArrayLike | None = None,
        robust: tuple[RobustSOCConstraint, ...] = (),
        scenario_tree: ScenarioTree | None = None,
    ) -> None:
        lower, upper = _validate_weight_bounds(lower_weights, upper_weights)
        budget_ = finite_real_scalar(budget, "budget")
        matrix, linear_lo, linear_hi = _validate_linear_constraints(
            linear_matrix, linear_lower, linear_upper
        )
        turnover = _validate_optional_limit(
            turnover_limit, "turnover_limit", allow_zero=True
        )
        gross = _validate_optional_limit(gross_limit, "gross_limit", allow_zero=False)
        lots = _validate_optional_vector(lot_sizes, "lot_sizes", strictly_positive=True)
        cardinality = (
            None
            if maximum_cardinality is None
            else positive_integer(maximum_cardinality, "maximum_cardinality")
        )
        fees = _validate_optional_vector(
            fixed_fees, "fixed_fees", strictly_positive=False
        )
        robust_ = tuple(robust)
        if any(not isinstance(item, RobustSOCConstraint) for item in robust_):
            raise TypeError("robust entries must be RobustSOCConstraint values.")
        if scenario_tree is not None and not isinstance(scenario_tree, ScenarioTree):
            raise TypeError("scenario_tree must be a ScenarioTree or None.")
        self.lower_weights, self.upper_weights = lower, upper
        self.budget = budget_
        self.linear_matrix, self.linear_lower, self.linear_upper = (
            matrix,
            linear_lo,
            linear_hi,
        )
        self.turnover_limit, self.gross_limit = turnover, gross
        self.lot_sizes = lots
        self.maximum_cardinality = cardinality
        self.fixed_fees = fees
        self.robust = robust_
        self.scenario_tree = scenario_tree


__all__ = ["PortfolioConstraints", "RobustSOCConstraint", "ScenarioTree"]
