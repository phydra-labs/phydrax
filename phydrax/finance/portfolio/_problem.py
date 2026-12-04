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
from ..._validation import finite_real_scalar, integer, unique_identifiers
from ...typing import checked
from ..core import FinanceEvidenceBinding, PhysicalLaw
from ._constraints import PortfolioConstraints
from ._objectives import (
    BlackLittermanObjective,
    CVaRObjective,
    DrawdownRiskObjective,
    EVaRObjective,
    FiniteScenarioKellyObjective,
    KLDivergenceRobustObjective,
    MeanVarianceObjective,
    PortfolioObjective,
    PowerImpactTerm,
    SpectralRiskObjective,
    TrackingErrorObjective,
    WassersteinDROObjective,
)


def _real_array(value: ArrayLike, name: str, /, *, ndim: int) -> Array:
    result = jnp.asarray(value)
    if result.ndim != ndim or 0 in result.shape:
        raise ValueError(f"{name} must be a non-empty rank-{ndim} array.")
    if not (
        jnp.issubdtype(result.dtype, jnp.floating)
        or jnp.issubdtype(result.dtype, jnp.integer)
    ):
        raise TypeError(f"{name} must contain real numeric values.")
    if not jnp.issubdtype(result.dtype, jnp.floating):
        result = result.astype(jnp.result_type(result.dtype, jnp.float32))
    if not bool(np.all(np.isfinite(np.asarray(result)))):
        raise ValueError(f"{name} must be finite.")
    return result


def _validate_psd_matrix(
    matrix: Array,
    size: int,
    name: str,
    /,
    *,
    dtype: jnp.dtype,
) -> Array:
    converted = matrix.astype(dtype)
    if converted.shape != (size, size):
        raise ValueError(f"{name} must have shape ({size}, {size}).")
    host = np.asarray(converted)
    symmetry_tolerance = (
        64.0 * np.finfo(host.dtype).eps * max(float(np.max(np.abs(host))), 1.0)
    )
    if np.max(np.abs(host - host.T)) > symmetry_tolerance:
        raise ValueError(f"{name} must be symmetric.")
    symmetric = 0.5 * host + 0.5 * host.T
    if float(np.min(np.linalg.eigvalsh(symmetric))) < -symmetry_tolerance:
        raise ValueError(f"{name} must be positive semidefinite; singular is allowed.")
    return jnp.asarray(symmetric, dtype=dtype)


def _validate_scenarios(
    scenario_returns: ArrayLike | None,
    scenario_probabilities: ArrayLike | None,
    count: int,
    dtype: jnp.dtype,
    /,
) -> tuple[Array | None, Array | None]:
    supplied = scenario_returns is not None
    if supplied != (scenario_probabilities is not None):
        raise ValueError(
            "scenario_returns and scenario_probabilities must be supplied together."
        )
    if scenario_returns is None or scenario_probabilities is None:
        return None, None
    raw_scenarios = jnp.asarray(scenario_returns)
    if not (
        jnp.issubdtype(raw_scenarios.dtype, jnp.floating)
        or jnp.issubdtype(raw_scenarios.dtype, jnp.integer)
    ):
        raise TypeError("scenario_returns must contain real numeric values.")
    scenarios = raw_scenarios.astype(dtype)
    if scenarios.ndim not in (2, 3) or scenarios.shape[-1] != count:
        raise ValueError(
            "scenario_returns must have shape (scenario, asset) or (scenario, stage, asset)."
        )
    if 0 in scenarios.shape or not bool(np.all(np.isfinite(np.asarray(scenarios)))):
        raise ValueError("scenario_returns must be non-empty and finite.")
    probabilities = _real_array(
        scenario_probabilities, "scenario_probabilities", ndim=1
    ).astype(dtype)
    if probabilities.shape != (scenarios.shape[0],):
        raise ValueError("There must be one probability per scenario.")
    probabilities_host = np.asarray(probabilities)
    if np.any(probabilities_host < 0.0) or not np.any(probabilities_host > 0.0):
        raise ValueError(
            "Scenario probabilities must be non-negative with positive mass."
        )
    tolerance = 128.0 * np.finfo(probabilities_host.dtype).eps
    if abs(float(np.sum(probabilities_host)) - 1.0) > tolerance:
        raise ValueError("Scenario probabilities must sum to one.")
    return scenarios, probabilities


def _validate_factor_covariance(
    factor_loadings: ArrayLike | None,
    factor_covariance: ArrayLike | None,
    idiosyncratic_variance: ArrayLike | None,
    count: int,
    dtype: jnp.dtype,
    /,
) -> tuple[Array | None, Array | None, Array | None]:
    supplied = (factor_loadings, factor_covariance, idiosyncratic_variance)
    if all(item is None for item in supplied):
        return None, None, None
    if any(item is None for item in supplied):
        raise ValueError(
            "factor_loadings, factor_covariance, and idiosyncratic_variance must be supplied together."
        )
    if (
        factor_loadings is None
        or factor_covariance is None
        or idiosyncratic_variance is None
    ):
        raise RuntimeError("Factor covariance components unexpectedly missing.")
    loadings = _real_array(factor_loadings, "factor_loadings", ndim=2).astype(dtype)
    if loadings.shape[0] != count:
        raise ValueError(f"factor_loadings must have {count} rows.")
    factors = loadings.shape[1]
    factor_cov = _validate_psd_matrix(
        _real_array(factor_covariance, "factor_covariance", ndim=2),
        factors,
        "factor_covariance",
        dtype=dtype,
    )
    idiosyncratic = _real_array(
        idiosyncratic_variance, "idiosyncratic_variance", ndim=1
    ).astype(dtype)
    if idiosyncratic.shape != (count,):
        raise ValueError(f"idiosyncratic_variance must have shape ({count},).")
    if bool(np.any(np.asarray(idiosyncratic) < 0.0)):
        raise ValueError("idiosyncratic_variance must be non-negative.")
    return loadings, factor_cov, idiosyncratic


@final
class ForecastLaw(StrictModule):
    """Decision-time portfolio forecast, separate from solve and realization evidence."""

    expected_returns: Array
    covariance: Array | None
    scenario_returns: Array | None
    scenario_probabilities: Array | None
    evidence: FinanceEvidenceBinding
    law: PhysicalLaw = eqx.field(static=True)
    asset_ids: tuple[str, ...] = eqx.field(static=True)
    as_of_time_ns: int = eqx.field(static=True)
    available_time_ns: int = eqx.field(static=True)
    factor_loadings: Array | None
    factor_covariance: Array | None
    idiosyncratic_variance: Array | None

    @checked
    def __init__(
        self,
        asset_ids: tuple[str, ...],
        expected_returns: ArrayLike,
        covariance: ArrayLike | None = None,
        /,
        *,
        law: PhysicalLaw,
        as_of_time_ns: int,
        available_time_ns: int,
        evidence: FinanceEvidenceBinding,
        scenario_returns: ArrayLike | None = None,
        scenario_probabilities: ArrayLike | None = None,
        factor_loadings: ArrayLike | None = None,
        factor_covariance: ArrayLike | None = None,
        idiosyncratic_variance: ArrayLike | None = None,
    ) -> None:
        assets = unique_identifiers(asset_ids, "asset_ids")
        expected = _real_array(expected_returns, "expected_returns", ndim=1)
        count = len(assets)
        if expected.shape != (count,):
            raise ValueError(f"expected_returns must have shape ({count},).")
        loadings, factor_cov, idiosyncratic = _validate_factor_covariance(
            factor_loadings,
            factor_covariance,
            idiosyncratic_variance,
            count,
            expected.dtype,
        )
        if covariance is None and loadings is None:
            raise ValueError(
                "Supply either dense covariance or factor covariance components."
            )
        if covariance is not None and loadings is not None:
            raise ValueError(
                "Supply either dense covariance or factor covariance components, not both."
            )
        cov_matrix: Array | None = None
        if covariance is not None:
            raw_cov = _real_array(covariance, "covariance", ndim=2)
            cov_matrix = _validate_psd_matrix(
                raw_cov, count, "covariance", dtype=expected.dtype
            )
        scenarios, probabilities = _validate_scenarios(
            scenario_returns, scenario_probabilities, count, expected.dtype
        )
        as_of = integer(as_of_time_ns, "as_of_time_ns")
        available = integer(available_time_ns, "available_time_ns")
        if available < as_of:
            raise ValueError("available_time_ns cannot precede as_of_time_ns.")
        self.expected_returns = expected
        self.covariance = cov_matrix
        self.scenario_returns, self.scenario_probabilities = scenarios, probabilities
        self.evidence = evidence
        self.law, self.asset_ids = law, assets
        self.as_of_time_ns, self.available_time_ns = as_of, available
        self.factor_loadings = loadings
        self.factor_covariance = factor_cov
        self.idiosyncratic_variance = idiosyncratic

    @property
    def law_id(self) -> str:
        return self.law.law_id

    @property
    def asset_count(self) -> int:
        return len(self.asset_ids)

    @property
    def scenario_count(self) -> int:
        return 0 if self.scenario_returns is None else self.scenario_returns.shape[0]

    @property
    def has_factor_covariance(self) -> bool:
        return self.factor_loadings is not None

    @property
    def factor_count(self) -> int:
        return 0 if self.factor_loadings is None else self.factor_loadings.shape[1]

    def dense_covariance(self) -> Array:
        """Materialize the dense asset covariance matrix on explicit request."""

        if self.covariance is not None:
            return self.covariance
        if (
            self.factor_loadings is None
            or self.factor_covariance is None
            or self.idiosyncratic_variance is None
        ):
            raise RuntimeError("ForecastLaw is missing both dense and factor covariance.")
        reconstructed = (
            self.factor_loadings @ self.factor_covariance @ self.factor_loadings.T
            + jnp.diag(self.idiosyncratic_variance)
        )
        return 0.5 * (reconstructed + reconstructed.T)


@final
class PortfolioScaling(StrictModule):
    """Explicit diagonal decision scaling and scalar canonical row/objective scaling."""

    weight_scale: Array
    objective_scale: float = eqx.field(static=True)
    constraint_scale: float = eqx.field(static=True)

    def __init__(
        self,
        weight_scale: ArrayLike,
        /,
        *,
        objective_scale: float = 1.0,
        constraint_scale: float = 1.0,
    ) -> None:
        scale = _real_array(weight_scale, "weight_scale", ndim=1)
        if bool(np.any(np.asarray(scale) <= 0.0)):
            raise ValueError("weight_scale must be strictly positive.")
        objective = finite_real_scalar(objective_scale, "objective_scale")
        constraint = finite_real_scalar(constraint_scale, "constraint_scale")
        if objective <= 0.0:
            raise ValueError("objective_scale must be finite and positive.")
        if constraint <= 0.0:
            raise ValueError("constraint_scale must be finite and positive.")
        self.weight_scale = scale
        self.objective_scale = objective
        self.constraint_scale = constraint


def _validate_constraints_against_universe(
    forecast: ForecastLaw,
    constraints: PortfolioConstraints,
    count: int,
    /,
) -> None:
    arrays = (
        (constraints.lower_weights, "lower_weights"),
        (constraints.upper_weights, "upper_weights"),
        (constraints.lot_sizes, "lot_sizes"),
        (constraints.fixed_fees, "fixed_fees"),
    )
    for value, name in arrays:
        if value is not None and value.shape != (count,):
            raise ValueError(f"{name} must have shape ({count},).")
    if (
        constraints.linear_matrix is not None
        and constraints.linear_matrix.shape[1] != count
    ):
        raise ValueError("linear_matrix must have one column per asset.")
    if any(item.nominal.shape != (count,) for item in constraints.robust):
        raise ValueError("Every robust nominal vector must have one entry per asset.")
    if (
        constraints.maximum_cardinality is not None
        and constraints.maximum_cardinality > count
    ):
        raise ValueError("maximum_cardinality cannot exceed the asset count.")
    tree = constraints.scenario_tree
    if tree is not None:
        returns = forecast.scenario_returns
        if returns is None or returns.ndim != 3:
            raise ValueError("A scenario tree requires rank-3 scenario_returns.")
        if returns.shape[:2] != (tree.scenario_count, tree.stage_count):
            raise ValueError("Scenario returns and tree history shapes disagree.")
    elif forecast.scenario_returns is not None and forecast.scenario_returns.ndim == 3:
        raise ValueError("Rank-3 scenario returns require an explicit scenario_tree.")


def _validate_objective_against_forecast(
    forecast: ForecastLaw,
    objective: PortfolioObjective,
    constraints: PortfolioConstraints,
    count: int,
    /,
) -> None:
    scenario_objectives = (
        FiniteScenarioKellyObjective,
        CVaRObjective,
        EVaRObjective,
        KLDivergenceRobustObjective,
        SpectralRiskObjective,
        DrawdownRiskObjective,
        WassersteinDROObjective,
    )
    scenario_returns = forecast.scenario_returns
    if isinstance(objective, scenario_objectives) and scenario_returns is None:
        raise ValueError("The selected objective requires finite scenarios.")
    if (
        isinstance(objective, DrawdownRiskObjective)
        and scenario_returns is not None
        and scenario_returns.ndim != 3
    ):
        raise ValueError("Drawdown risk requires scenario paths with a stage axis.")
    if isinstance(objective, TrackingErrorObjective) and (
        objective.benchmark_weights.shape != (count,)
    ):
        raise ValueError(
            f"benchmark_weights must have shape ({count},); "
            f"got {objective.benchmark_weights.shape}."
        )
    if isinstance(objective, BlackLittermanObjective):
        if objective.equilibrium_returns.shape != (count,):
            raise ValueError("Black--Litterman moments must match the asset universe.")
        if constraints.scenario_tree is not None:
            raise ValueError(
                "BlackLittermanObjective is not supported with a multi-stage ScenarioTree."
            )
    if (
        isinstance(objective, WassersteinDROObjective)
        and constraints.scenario_tree is not None
        and objective.order == 2
        and (objective.cvar_confidence is not None or objective.metric != "l2")
    ):
        raise ValueError(
            "Order-2 WassersteinDROObjective on a ScenarioTree currently supports "
            "expected-loss (cvar_confidence=None) with metric='l2' only."
        )


@final
class PortfolioProblem(StrictModule):
    """One typed portfolio definition before deterministic canonical compilation."""

    forecast: ForecastLaw
    objective: PortfolioObjective
    constraints: PortfolioConstraints
    scaling: PortfolioScaling
    current_weights: Array | None
    problem_id: str = eqx.field(static=True)
    decision_time_ns: int = eqx.field(static=True)
    impact_term: PowerImpactTerm | None

    @checked
    def __init__(
        self,
        forecast: ForecastLaw,
        objective: PortfolioObjective,
        constraints: PortfolioConstraints,
        /,
        *,
        problem_id: str,
        decision_time_ns: int,
        scaling: PortfolioScaling | None = None,
        current_weights: ArrayLike | None = None,
        impact_term: PowerImpactTerm | None = None,
    ) -> None:
        objective_types = (
            BlackLittermanObjective,
            DrawdownRiskObjective,
            FiniteScenarioKellyObjective,
            KLDivergenceRobustObjective,
            MeanVarianceObjective,
            SpectralRiskObjective,
            TrackingErrorObjective,
            CVaRObjective,
            EVaRObjective,
            WassersteinDROObjective,
        )
        if not isinstance(objective, objective_types):
            raise TypeError("objective is not a supported portfolio objective.")
        count = forecast.asset_count
        scale = (
            PortfolioScaling(jnp.ones((count,), dtype=forecast.expected_returns.dtype))
            if scaling is None
            else scaling
        )
        if scale.weight_scale.shape != (count,):
            raise ValueError(f"scaling.weight_scale must have shape ({count},).")
        current = (
            None
            if current_weights is None
            else _real_array(current_weights, "current_weights", ndim=1).astype(
                forecast.expected_returns.dtype
            )
        )
        if current is not None and current.shape != (count,):
            raise ValueError(f"current_weights must have shape ({count},).")
        if impact_term is not None and impact_term.impact_coefficients.shape != (count,):
            raise ValueError(
                f"impact_term.impact_coefficients must have shape ({count},)."
            )
        if (
            constraints.turnover_limit is not None
            or constraints.fixed_fees is not None
            or impact_term is not None
        ) and current is None:
            raise ValueError(
                "current_weights are required for turnover, fixed-fee, or power-impact terms."
            )
        _validate_constraints_against_universe(forecast, constraints, count)
        _validate_objective_against_forecast(forecast, objective, constraints, count)
        identifier = str(problem_id)
        decision = integer(decision_time_ns, "decision_time_ns")
        if not identifier:
            raise ValueError("problem_id must be non-empty.")
        if forecast.available_time_ns > decision:
            raise ValueError(
                "Forecast information was not available at decision_time_ns."
            )
        self.forecast, self.objective, self.constraints = forecast, objective, constraints
        self.scaling, self.current_weights = scale, current
        self.problem_id, self.decision_time_ns = identifier, decision
        self.impact_term = impact_term


__all__ = ["ForecastLaw", "PortfolioProblem", "PortfolioScaling"]
