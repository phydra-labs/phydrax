#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._strict import StrictModule
from ..._validation import finite_real_scalar
from ...linalg import (
    DenseLinearOperator,
    DenseSVD,
    FailurePolicy,
    LeastSquaresProblem,
    LinearSolvePolicy,
    prepare,
    solve,
)
from ...typing import parse


def _positive(value: float, name: str, /, *, allow_zero: bool = False) -> float:
    result = finite_real_scalar(value, name)
    valid = result >= 0.0 if allow_zero else result > 0.0
    if not valid:
        relation = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {relation}.")
    return result


def _probability(value: float, name: str, /) -> float:
    result = finite_real_scalar(value, name)
    if not 0.0 < result < 1.0:
        raise ValueError(f"{name} must lie strictly between zero and one.")
    return result


def _as_real_floating_array(value: ArrayLike, name: str, /) -> Array:
    result = jnp.asarray(value)
    if not (
        jnp.issubdtype(result.dtype, jnp.floating)
        or jnp.issubdtype(result.dtype, jnp.integer)
    ):
        raise TypeError(f"{name} must contain real numeric values.")
    if not jnp.issubdtype(result.dtype, jnp.floating):
        result = result.astype(jnp.result_type(result.dtype, jnp.float32))
    return result


def _vector(value: ArrayLike, name: str, /, *, nonempty: bool = True) -> Array:
    result = _as_real_floating_array(value, name)
    if result.ndim != 1 or (nonempty and result.shape[0] == 0):
        raise ValueError(f"{name} must be a{' non-empty' if nonempty else ''} vector.")
    if not bool(np.all(np.isfinite(np.asarray(result)))):
        raise ValueError(f"{name} must be finite.")
    return result


def _matrix(value: ArrayLike, name: str, /) -> Array:
    result = _as_real_floating_array(value, name)
    if result.ndim != 2 or 0 in result.shape:
        raise ValueError(f"{name} must be a non-empty matrix.")
    if not bool(np.all(np.isfinite(np.asarray(result)))):
        raise ValueError(f"{name} must be finite.")
    return result


def _validate_symmetric_psd(matrix: Array, size: int, name: str, /) -> Array:
    if matrix.shape != (size, size):
        raise ValueError(f"{name} must have shape ({size}, {size}); got {matrix.shape}.")
    host = np.asarray(matrix)
    tolerance = 64.0 * np.finfo(host.dtype).eps * max(float(np.max(np.abs(host))), 1.0)
    if float(np.max(np.abs(host - host.T))) > tolerance:
        raise ValueError(f"{name} must be symmetric.")
    symmetric = 0.5 * host + 0.5 * host.T
    if float(np.min(np.linalg.eigvalsh(symmetric))) < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite.")
    return jnp.asarray(symmetric, dtype=matrix.dtype)


def _solve_verified_psd_system(matrix: Array, rhs: Array, name: str, /) -> Array:
    sym = 0.5 * (matrix + matrix.T)
    prepared = prepare(
        LeastSquaresProblem(
            DenseLinearOperator(sym),
            problem_id="black-litterman-innovation",
        ),
        LinearSolvePolicy(DenseSVD(), failure=FailurePolicy("status")),
    )
    solved = solve(prepared, rhs)
    if not bool(np.all(np.asarray(solved.successful))) or not bool(
        np.all(np.isfinite(np.asarray(solved.value)))
    ):
        raise ValueError(f"{name} linear solve failed or returned non-finite values.")
    residual = float(np.max(np.abs(np.asarray(sym @ solved.value - rhs))))
    scale = max(
        float(np.max(np.abs(np.asarray(rhs)))),
        float(np.max(np.abs(np.asarray(sym)))),
        1.0,
    )
    tolerance = float(np.sqrt(np.finfo(np.asarray(sym).dtype).eps)) * scale
    if residual > tolerance:
        raise ValueError(f"{name} system is singular and inconsistent.")
    return solved.value


@final
class MeanVarianceObjective(StrictModule):
    """Expected-return reward with a positive-semidefinite variance penalty."""

    risk_aversion: float = eqx.field(static=True)
    return_weight: float = eqx.field(static=True)

    def __init__(self, risk_aversion: float, /, *, return_weight: float = 1.0) -> None:
        self.risk_aversion = _positive(risk_aversion, "risk_aversion", allow_zero=True)
        self.return_weight = _positive(return_weight, "return_weight", allow_zero=True)
        if self.risk_aversion == 0.0 and self.return_weight == 0.0:
            raise ValueError("At least one objective weight must be positive.")


@final
class TrackingErrorObjective(StrictModule):
    """Quadratic active-risk penalty around an explicit benchmark."""

    benchmark_weights: Array
    tracking_aversion: float = eqx.field(static=True)
    return_weight: float = eqx.field(static=True)

    def __init__(
        self,
        benchmark_weights: ArrayLike,
        /,
        *,
        tracking_aversion: float = 1.0,
        return_weight: float = 0.0,
    ) -> None:
        self.benchmark_weights = _vector(benchmark_weights, "benchmark_weights")
        self.tracking_aversion = _positive(tracking_aversion, "tracking_aversion")
        self.return_weight = _positive(return_weight, "return_weight", allow_zero=True)


@final
class BlackLittermanObjective(StrictModule):
    """Mean-variance allocation under an explicit Black--Litterman view law."""

    equilibrium_returns: Array
    pick_matrix: Array
    view_returns: Array
    view_covariance: Array
    tau: float = eqx.field(static=True)
    risk_aversion: float = eqx.field(static=True)

    def __init__(
        self,
        equilibrium_returns: ArrayLike,
        pick_matrix: ArrayLike,
        view_returns: ArrayLike,
        view_covariance: ArrayLike,
        /,
        *,
        tau: float = 0.05,
        risk_aversion: float = 1.0,
    ) -> None:
        equilibrium = _vector(equilibrium_returns, "equilibrium_returns")
        pick = _matrix(pick_matrix, "pick_matrix")
        views = _vector(view_returns, "view_returns")
        covariance = _matrix(view_covariance, "view_covariance")
        assets = equilibrium.shape[0]
        count = views.shape[0]
        if pick.shape != (count, assets):
            raise ValueError(
                f"pick_matrix must have shape ({count}, {assets}); got {pick.shape}."
            )
        validated_cov = _validate_symmetric_psd(covariance, count, "view_covariance")
        self.equilibrium_returns = equilibrium
        self.pick_matrix = pick.astype(equilibrium.dtype)
        self.view_returns = views.astype(equilibrium.dtype)
        self.view_covariance = validated_cov.astype(equilibrium.dtype)
        self.tau = _positive(tau, "tau")
        self.risk_aversion = _positive(risk_aversion, "risk_aversion")

    def posterior(self, covariance: ArrayLike, /) -> tuple[Array, Array]:
        """Return posterior mean and covariance using the shared rank-safe solver."""

        dtype = self.equilibrium_returns.dtype
        assets = self.equilibrium_returns.shape[0]
        prior = _validate_symmetric_psd(
            _matrix(covariance, "covariance").astype(dtype),
            assets,
            "covariance",
        )
        scaled = self.tau * prior
        innovation_covariance = (
            self.pick_matrix @ scaled @ self.pick_matrix.T + self.view_covariance
        )
        innovation = self.view_returns - self.pick_matrix @ self.equilibrium_returns
        solved_mean = _solve_verified_psd_system(
            innovation_covariance, innovation, "Black--Litterman innovation_covariance"
        )
        posterior_mean = (
            self.equilibrium_returns + scaled @ self.pick_matrix.T @ solved_mean
        )
        gain_rhs = self.pick_matrix @ scaled
        solved_covariance = _solve_verified_psd_system(
            innovation_covariance, gain_rhs, "Black--Litterman innovation_covariance"
        )
        posterior_covariance = (
            prior + scaled - scaled @ self.pick_matrix.T @ solved_covariance
        )
        return posterior_mean, 0.5 * (posterior_covariance + posterior_covariance.T)

    def _factor_posterior_mean(
        self,
        loadings: Array,
        factor_covariance: Array,
        idiosyncratic_variance: Array,
        /,
    ) -> Array:
        """Compute posterior mean in ``O(N K_f K_v + K_v^3)`` without forming ``Sigma``."""
        dtype = self.equilibrium_returns.dtype
        b_mat = loadings.astype(dtype)
        f_cov = factor_covariance.astype(dtype)
        idio = idiosyncratic_variance.astype(dtype)
        # G = Sigma @ P^T = B @ (F @ (B^T @ P^T)) + diag(idio) @ P^T
        pick_t = self.pick_matrix.T
        sigma_pick_t = b_mat @ (f_cov @ (b_mat.T @ pick_t)) + idio[:, None] * pick_t
        scaled_sigma_pick_t = self.tau * sigma_pick_t
        innovation_covariance = (
            self.pick_matrix @ scaled_sigma_pick_t + self.view_covariance
        )
        innovation = self.view_returns - self.pick_matrix @ self.equilibrium_returns
        solved = _solve_verified_psd_system(
            innovation_covariance, innovation, "Black--Litterman innovation_covariance"
        )
        return self.equilibrium_returns + scaled_sigma_pick_t @ solved


@final
class FiniteScenarioKellyObjective(StrictModule):
    """Expected logarithmic growth over a finite return law."""

    initial_wealth: float = eqx.field(static=True)
    bankruptcy_floor: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        initial_wealth: float = 1.0,
        bankruptcy_floor: float = 1e-8,
    ) -> None:
        wealth = _positive(initial_wealth, "initial_wealth")
        floor = _positive(bankruptcy_floor, "bankruptcy_floor")
        if floor >= wealth:
            raise ValueError("bankruptcy_floor must be below initial_wealth.")
        self.initial_wealth = wealth
        self.bankruptcy_floor = floor


@final
class CVaRObjective(StrictModule):
    """Expected shortfall of finite-scenario losses with optional return reward."""

    confidence: float = eqx.field(static=True)
    risk_weight: float = eqx.field(static=True)
    return_weight: float = eqx.field(static=True)

    def __init__(
        self,
        confidence: float,
        /,
        *,
        risk_weight: float = 1.0,
        return_weight: float = 0.0,
    ) -> None:
        self.confidence = _probability(confidence, "confidence")
        self.risk_weight = _positive(risk_weight, "risk_weight")
        self.return_weight = _positive(return_weight, "return_weight", allow_zero=True)


@final
class EVaRObjective(StrictModule):
    """Entropic value-at-risk represented by exponential-cone perspectives."""

    confidence: float = eqx.field(static=True)
    risk_weight: float = eqx.field(static=True)
    return_weight: float = eqx.field(static=True)

    def __init__(
        self,
        confidence: float,
        /,
        *,
        risk_weight: float = 1.0,
        return_weight: float = 0.0,
    ) -> None:
        self.confidence = _probability(confidence, "confidence")
        self.risk_weight = _positive(risk_weight, "risk_weight")
        self.return_weight = _positive(return_weight, "return_weight", allow_zero=True)

    @property
    def relative_entropy_radius(self) -> float:
        return -float(np.log1p(-self.confidence))


@final
class KLDivergenceRobustObjective(StrictModule):
    """Worst-case expected loss over a KL ball around scenario probabilities."""

    radius: float = eqx.field(static=True)
    risk_weight: float = eqx.field(static=True)
    return_weight: float = eqx.field(static=True)

    def __init__(
        self,
        radius: float,
        /,
        *,
        risk_weight: float = 1.0,
        return_weight: float = 0.0,
    ) -> None:
        self.radius = _positive(radius, "radius")
        self.risk_weight = _positive(risk_weight, "risk_weight")
        self.return_weight = _positive(return_weight, "return_weight", allow_zero=True)


@final
class SpectralRiskObjective(StrictModule):
    """Positive mixture of expected-shortfall atoms."""

    confidences: Array
    weights: Array
    risk_weight: float = eqx.field(static=True)
    return_weight: float = eqx.field(static=True)

    def __init__(
        self,
        confidences: ArrayLike,
        weights: ArrayLike,
        /,
        *,
        risk_weight: float = 1.0,
        return_weight: float = 0.0,
    ) -> None:
        levels = _vector(confidences, "confidences")
        masses = _vector(weights, "weights").astype(levels.dtype)
        if masses.shape != levels.shape:
            raise ValueError("confidences and weights must have identical shapes.")
        if bool(np.any((np.asarray(levels) <= 0.0) | (np.asarray(levels) >= 1.0))):
            raise ValueError("Every spectral confidence must lie in (0, 1).")
        if bool(np.any(np.asarray(masses) < 0.0)):
            raise ValueError("Spectral weights must be non-negative.")
        total = float(np.sum(np.asarray(masses)))
        tolerance = 64.0 * np.finfo(np.asarray(masses).dtype).eps
        if abs(total - 1.0) > tolerance:
            raise ValueError("Spectral weights must sum to one.")
        self.confidences = levels
        self.weights = masses
        self.risk_weight = _positive(risk_weight, "risk_weight")
        self.return_weight = _positive(return_weight, "return_weight", allow_zero=True)


@final
class DrawdownRiskObjective(StrictModule):
    """Expected maximum additive drawdown over finite scenario paths."""

    risk_weight: float = eqx.field(static=True)
    return_weight: float = eqx.field(static=True)

    def __init__(self, *, risk_weight: float = 1.0, return_weight: float = 0.0) -> None:
        self.risk_weight = _positive(risk_weight, "risk_weight")
        self.return_weight = _positive(return_weight, "return_weight", allow_zero=True)


type WassersteinMetric = Literal["l1", "l2"]
type WassersteinOrder = Literal[1, 2]


@final
class PowerImpactTerm(StrictModule):
    """Convex p-power market impact ``sum_i c_i |Δw_i|^p`` with optional linear spread."""

    impact_coefficients: Array
    spread_costs: Array | None
    exponent: float = eqx.field(static=True)

    def __init__(
        self,
        impact_coefficients: ArrayLike,
        /,
        *,
        exponent: float = 1.5,
        spread_costs: ArrayLike | None = None,
    ) -> None:
        coeffs = _vector(impact_coefficients, "impact_coefficients")
        if bool(np.any(np.asarray(coeffs) <= 0.0)):
            raise ValueError("impact_coefficients must be strictly positive.")
        power = finite_real_scalar(exponent, "exponent")
        if not 1.0 < power <= 2.0:
            raise ValueError("exponent must be finite and lie in (1, 2].")
        spread: Array | None = None
        if spread_costs is not None:
            spread = _vector(spread_costs, "spread_costs").astype(coeffs.dtype)
            if spread.shape != coeffs.shape:
                raise ValueError(
                    "spread_costs must have the same shape as impact_coefficients."
                )
            if bool(np.any(np.asarray(spread) < 0.0)):
                raise ValueError("spread_costs must be non-negative.")
        self.impact_coefficients = coeffs
        self.spread_costs = spread
        self.exponent = power

    @property
    def power_cone_exponent(self) -> float:
        """Return ``1 / p in [0.5, 1)`` for ``(t_i, 1, Δw_i) in PowerCone(1 / p)``."""

        return 1.0 / self.exponent


@final
class WassersteinDROObjective(StrictModule):
    """Worst-case expected loss or CVaR over a finite-support Wasserstein ball."""

    radius: float = eqx.field(static=True)
    metric: WassersteinMetric = eqx.field(static=True)
    order: WassersteinOrder = eqx.field(static=True)
    risk_weight: float = eqx.field(static=True)
    return_weight: float = eqx.field(static=True)
    cvar_confidence: float | None = eqx.field(static=True)

    def __init__(
        self,
        radius: float,
        /,
        *,
        metric: WassersteinMetric = "l2",
        order: WassersteinOrder | None = None,
        risk_weight: float = 1.0,
        return_weight: float = 0.0,
        cvar_confidence: float | None = None,
    ) -> None:
        self.radius = _positive(radius, "radius")
        parsed_metric = parse(metric, WassersteinMetric, "metric")
        self.metric = parsed_metric
        if order is None:
            match parsed_metric:
                case "l1":
                    resolved_order: WassersteinOrder = 1
                case "l2":
                    resolved_order = 2
                case _:
                    assert_never(parsed_metric)
        else:
            if isinstance(order, bool):
                raise TypeError("order must be an integer in {1, 2}.")
            resolved_order = parse(order, WassersteinOrder, "order")
        self.order = resolved_order
        self.risk_weight = _positive(risk_weight, "risk_weight")
        self.return_weight = _positive(return_weight, "return_weight", allow_zero=True)
        self.cvar_confidence = (
            None
            if cvar_confidence is None
            else _probability(cvar_confidence, "cvar_confidence")
        )

    @property
    def effective_radius(self) -> float:
        """Exact dual-norm penalty coefficient for expected loss or CVaR."""

        if self.cvar_confidence is None:
            return self.radius
        tail = 1.0 - self.cvar_confidence
        match self.order:
            case 1:
                return self.radius / tail
            case 2:
                return self.radius / float(np.sqrt(tail))
            case _:
                assert_never(self.order)


type PortfolioObjective = (
    MeanVarianceObjective
    | TrackingErrorObjective
    | BlackLittermanObjective
    | FiniteScenarioKellyObjective
    | CVaRObjective
    | EVaRObjective
    | KLDivergenceRobustObjective
    | SpectralRiskObjective
    | DrawdownRiskObjective
    | WassersteinDROObjective
)


__all__ = [
    "BlackLittermanObjective",
    "CVaRObjective",
    "DrawdownRiskObjective",
    "EVaRObjective",
    "FiniteScenarioKellyObjective",
    "KLDivergenceRobustObjective",
    "MeanVarianceObjective",
    "PortfolioObjective",
    "PowerImpactTerm",
    "SpectralRiskObjective",
    "TrackingErrorObjective",
    "WassersteinDROObjective",
    "WassersteinMetric",
    "WassersteinOrder",
]
