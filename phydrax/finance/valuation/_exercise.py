#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Regression Monte Carlo and reflected-BSDE early-exercise routes."""

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from math import isfinite
from numbers import Integral
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.typing import ArrayLike

from ..._strict import StrictModule
from ...linalg import DenseLinearOperator, LinearSystem, solve
from ...stochastic._bsde import BSDEPathBatch
from ...stochastic._martingale import MartingaleIncrements, MartingaleProblem
from ...stochastic._path_dependent_bsde import ReflectedPathDependentBSDEProblem
from ...stochastic._trajectory import StochasticTrajectory
from ...stochastic._wiener import WienerRealization
from ...typing import checked, parse, PRNGKey
from ...uq._gaussian_factor import gaussian_factor_from_covariance
from ...uq._martingale import martingale_diagnostics, MartingaleDiagnostics
from ..contracts._options import BasketPayoff, BermudanPayoff, OptionType
from ..core._currency import Currency
from ..core._evidence import FinanceEvidenceBinding
from ..core._laws import PricingLaw
from ._monte_carlo import MonteCarloPathBatch
from ._types import ValuationEvidence, ValuationResult


type BermudanBasisKind = Literal["polynomial", "laguerre", "interaction"]
type BermudanPayoffLike = Callable[[Array], ArrayLike] | BermudanPayoff | BasketPayoff
type TransitionStepper = Callable[[PRNGKey, Array, Array, Array], Array]


@final
class LSMPlan(StrictModule):
    polynomial_degree: int = eqx.field(static=True)
    ridge: float = eqx.field(static=True)
    minimum_in_the_money_paths: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        polynomial_degree: int = 3,
        ridge: float = 1.0e-10,
        minimum_in_the_money_paths: int = 16,
    ) -> None:
        if (
            isinstance(polynomial_degree, bool)
            or not isinstance(polynomial_degree, int)
            or polynomial_degree < 1
        ):
            raise ValueError("polynomial_degree must be a positive integer.")
        if (
            isinstance(minimum_in_the_money_paths, bool)
            or not isinstance(minimum_in_the_money_paths, int)
            or minimum_in_the_money_paths < polynomial_degree + 1
        ):
            raise ValueError(
                "minimum_in_the_money_paths must exceed the regression basis size."
            )
        ridge_ = float(ridge)
        if not isfinite(ridge_) or ridge_ <= 0.0:
            raise ValueError("ridge must be finite and strictly positive.")
        self.polynomial_degree = polynomial_degree
        self.ridge = ridge_
        self.minimum_in_the_money_paths = minimum_in_the_money_paths


@final
class LSMProblem(StrictModule):
    paths: MonteCarloPathBatch
    exercise_mask: Array
    payoff: BermudanPayoff
    rate: Array
    currency: Currency | None = eqx.field(static=True)
    evidence_binding: FinanceEvidenceBinding | None
    pricing_law: PricingLaw | None

    @checked
    def __init__(
        self,
        paths: MonteCarloPathBatch,
        exercise_mask: ArrayLike,
        payoff: BermudanPayoff,
        rate: ArrayLike,
        /,
        *,
        currency: Currency | None = None,
        evidence_binding: FinanceEvidenceBinding | None = None,
        pricing_law: PricingLaw | None = None,
    ) -> None:
        if paths.asset_count != 1:
            raise ValueError("LSM requires a one-asset MonteCarloPathBatch.")
        mask = jnp.asarray(exercise_mask, dtype=jnp.bool_)
        if mask.shape != (paths.time_count,):
            raise ValueError("exercise_mask must contain one flag per path time.")
        mask = eqx.error_if(
            mask,
            ~mask[-1] | (jnp.sum(mask) < 2),
            "Bermudan LSM requires maturity and at least one earlier exercise date.",
        )
        rate_ = jnp.asarray(rate, dtype=jnp.float64)
        if rate_.shape != ():
            raise ValueError("rate must be scalar.")
        rate_ = eqx.error_if(rate_, ~jnp.isfinite(rate_), "rate must be finite.")
        self.paths, self.exercise_mask, self.payoff, self.rate = (
            paths,
            mask,
            payoff,
            rate_,
        )
        self.currency, self.evidence_binding, self.pricing_law = (
            currency,
            evidence_binding,
            pricing_law,
        )


@final
class LSMDiagnostics(StrictModule):
    exercise_time_index: Array
    exercise_counts: Array
    regression_successful: Array
    standard_error: Array
    basis_size: int = eqx.field(static=True)


def _intrinsic(payoff: BermudanPayoff, spots: Array) -> Array:
    sign = 1.0 if payoff.option_type is OptionType.CALL else -1.0
    return payoff.notional * jnp.maximum(sign * (spots - payoff.strike), 0.0)


def _polynomial_basis(spots: Array, strike: Array, degree: int) -> Array:
    scaled = spots / strike
    powers = jnp.arange(degree + 1, dtype=spots.dtype)
    return scaled[:, None] ** powers[None, :]


def _masked_regression(
    features: Array, targets: Array, mask: Array, ridge: float
) -> tuple[Array, Array]:
    weights = mask.astype(features.dtype)
    gram = features.T @ (weights[:, None] * features) + ridge * jnp.eye(
        features.shape[1], dtype=features.dtype
    )
    rhs = features.T @ (weights * targets)
    result = solve(LinearSystem(DenseLinearOperator(gram)), rhs)
    return features @ result.value, result.successful


def evaluate_bermudan_lsm(problem: LSMProblem, plan: LSMPlan, /) -> ValuationResult:
    """Longstaff-Schwartz stopping with native dense regression solves."""

    if not isinstance(problem, LSMProblem) or not isinstance(plan, LSMPlan):
        raise TypeError("problem and plan must be LSM records.")
    spots = problem.paths.values[:, :, 0]
    valid_paths = problem.paths.path_valid
    maturity_index = problem.paths.time_count - 1
    cashflow = _intrinsic(problem.payoff, spots[:, maturity_index])
    exercise_index = jnp.full(
        (problem.paths.path_count,), maturity_index, dtype=jnp.int32
    )
    regression_successful = jnp.asarray(True, dtype=jnp.bool_)
    valid_count_i32 = jnp.sum(valid_paths, dtype=jnp.int32)
    valid_count_safe = jnp.maximum(valid_count_i32, 1).astype(cashflow.dtype)
    for time_index in range(maturity_index - 1, -1, -1):
        intrinsic = _intrinsic(problem.payoff, spots[:, time_index])
        itm = valid_paths & (intrinsic > 0.0)
        discount_to_time = jnp.exp(
            -problem.rate
            * (problem.paths.times[exercise_index] - problem.paths.times[time_index])
        )
        target = cashflow * discount_to_time
        itm_count = jnp.sum(itm, dtype=jnp.int32)
        has_itm = itm_count > 0
        if time_index == 0:
            # All paths share the initial spot at t=0, making a polynomial
            # Vandermonde collinear; use the valid mean discounted cashflow.
            mean_target = jnp.sum(jnp.where(valid_paths, target, 0.0)) / valid_count_safe
            continuation = jnp.full_like(target, mean_target)
            solved = jnp.asarray(True, dtype=jnp.bool_)
            enough = jnp.asarray(True, dtype=jnp.bool_)
        else:
            features = _polynomial_basis(
                spots[:, time_index], problem.payoff.strike, plan.polynomial_degree
            )
            continuation, solved = _masked_regression(features, target, itm, plan.ridge)
            enough = itm_count >= plan.minimum_in_the_money_paths
        regression_ok = ~has_itm | (enough & solved)
        allowed = problem.exercise_mask[time_index] & enough & solved
        exercise = allowed & itm & (intrinsic > continuation)
        cashflow = jnp.where(exercise, intrinsic, cashflow)
        exercise_index = jnp.where(
            exercise, jnp.asarray(time_index, dtype=jnp.int32), exercise_index
        )
        regression_successful = regression_successful & (
            ~problem.exercise_mask[time_index] | regression_ok
        )
    time_indices = jnp.arange(problem.paths.time_count, dtype=jnp.int32)
    exercise_counts = jax.vmap(
        lambda idx: jnp.sum(valid_paths & (exercise_index == idx), dtype=jnp.int32)
    )(time_indices)
    discounted = cashflow * jnp.exp(
        -problem.rate * (problem.paths.times[exercise_index] - problem.paths.times[0])
    )
    valid_count_f = valid_count_i32.astype(discounted.dtype)
    dof_f = jnp.maximum(valid_count_i32 - 1, 1).astype(discounted.dtype)
    value = jnp.sum(jnp.where(valid_paths, discounted, 0.0)) / valid_count_f
    centered = jnp.where(valid_paths, discounted - value, 0.0)
    sample_variance = jnp.sum(centered**2) / dof_f
    standard_error = jnp.sqrt(sample_variance / valid_count_f)
    value = eqx.error_if(
        value,
        ~regression_successful | ~jnp.isfinite(value) | ~jnp.isfinite(standard_error),
        "Bermudan LSM regression was singular or undersampled.",
    )
    evidence = ValuationEvidence(
        route="bermudan-longstaff-schwartz",
        finite=jnp.isfinite(value),
        converged=regression_successful,
        exercise_consistent=jnp.all(problem.exercise_mask[exercise_index]),
        error_estimate=standard_error,
        binding=problem.evidence_binding,
        pricing_law=problem.pricing_law,
    )
    diagnostics = LSMDiagnostics(
        exercise_index,
        exercise_counts,
        regression_successful,
        standard_error,
        plan.polynomial_degree + 1,
    )
    return ValuationResult(
        value,
        evidence,
        standard_error=standard_error,
        currency=problem.currency,
        diagnostics=diagnostics,
    )


@final
class ReflectedBSDEPlan(StrictModule):
    ridge: float = eqx.field(static=True)
    minimum_paths: int = eqx.field(static=True)
    residual_tolerance: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        ridge: float = 1.0e-8,
        minimum_paths: int = 32,
        residual_tolerance: float = 1.0e-4,
    ) -> None:
        ridge_, tolerance = float(ridge), float(residual_tolerance)
        if (
            not isfinite(ridge_)
            or ridge_ <= 0.0
            or not isfinite(tolerance)
            or tolerance <= 0.0
        ):
            raise ValueError(
                "reflected-BSDE ridge and residual_tolerance must be finite and positive."
            )
        if (
            isinstance(minimum_paths, bool)
            or not isinstance(minimum_paths, int)
            or minimum_paths < 2
        ):
            raise ValueError("minimum_paths must be an integer at least two.")
        self.ridge, self.minimum_paths, self.residual_tolerance = (
            ridge_,
            minimum_paths,
            tolerance,
        )


@final
class PreparedReflectedBSDE(StrictModule):
    problem: ReflectedPathDependentBSDEProblem
    paths: BSDEPathBatch
    plan: ReflectedBSDEPlan
    currency: Currency | None = eqx.field(static=True)
    evidence_binding: FinanceEvidenceBinding | None
    pricing_law: PricingLaw | None


@final
class ReflectedBSDEDiagnostics(StrictModule):
    values: Array
    controls: Array
    lower_reflections: Array
    upper_reflections: Array
    maximum_dynamic_residual: Array
    regression_successful: Array


def prepare_reflected_bsde(
    problem: ReflectedPathDependentBSDEProblem,
    paths: BSDEPathBatch,
    plan: ReflectedBSDEPlan,
    /,
    *,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> PreparedReflectedBSDE:
    if (
        not isinstance(problem, ReflectedPathDependentBSDEProblem)
        or not isinstance(paths, BSDEPathBatch)
        or not isinstance(plan, ReflectedBSDEPlan)
    ):
        raise TypeError("problem, paths and plan must be reflected-BSDE records.")
    if (
        paths.process_id != problem.process_id
        or paths.state_shape != problem.state_shape
        or paths.noise_shape != problem.noise_shape
    ):
        raise ValueError("reflected-BSDE problem and paths are incompatible.")
    if (
        len(paths.sample_shape) != 1
        or problem.output_shape != (1,)
        or problem.noise_shape != (1,)
    ):
        raise ValueError(
            "this reflected-BSDE regression route supports one path axis and scalar output/noise only."
        )
    if paths.num_paths < plan.minimum_paths:
        raise ValueError("reflected-BSDE path batch is undersampled for the plan.")
    return PreparedReflectedBSDE(
        problem, paths, plan, currency, evidence_binding, pricing_law
    )


def _feature_regression(
    features: Array, targets: Array, valid: Array, ridge: float
) -> tuple[Array, Array]:
    design = jnp.concatenate(
        (jnp.ones((features.shape[0], 1), dtype=features.dtype), features), axis=1
    )
    prediction, successful = _masked_regression(design, targets, valid, ridge)
    return prediction, successful


def evaluate_reflected_bsde(prepared: PreparedReflectedBSDE, /) -> ValuationResult:
    """Backward Euler/regression solution of a scalar reflected path-dependent BSDE."""

    if not isinstance(prepared, PreparedReflectedBSDE):
        raise TypeError("evaluate_reflected_bsde requires PreparedReflectedBSDE.")
    problem, paths, plan = prepared.problem, prepared.paths, prepared.plan
    states = paths.states
    times = paths.times
    valid_paths = paths.path_valid
    terminal_time = times[-1]
    terminal = jax.vmap(
        lambda path: jnp.asarray(
            problem.terminal(terminal_time, path, problem.args)
        ).reshape(())
    )(states)
    y = jnp.where(valid_paths, terminal, 0.0)
    value_history = (
        jnp.zeros((paths.num_paths, paths.num_steps + 1), dtype=y.dtype).at[:, -1].set(y)
    )
    control_history = jnp.zeros((paths.num_paths, paths.num_steps, 1), dtype=y.dtype)
    lower_history = jnp.zeros_like(value_history)
    upper_history = jnp.zeros_like(value_history)
    maximum_residual = jnp.asarray(0.0, dtype=y.dtype)
    regression_successful = jnp.asarray(True, dtype=jnp.bool_)
    lower_obstacle, upper_obstacle = problem.lower_obstacle, problem.upper_obstacle
    valid_count_i32 = jnp.sum(valid_paths, dtype=jnp.int32)
    valid_count_safe = jnp.maximum(valid_count_i32, 1).astype(y.dtype)
    for time_index in range(paths.num_steps - 1, -1, -1):
        time = times[time_index]
        dt = times[time_index + 1] - time
        prefixes = states[:, : time_index + 1]
        features = jax.vmap(
            lambda prefix: jnp.asarray(
                problem.path_features(time, prefix, problem.args)
            ).reshape((-1,))
        )(prefixes)
        conditional_y, solved_y = _feature_regression(
            features, y, valid_paths, plan.ridge
        )
        dw = paths.wiener_increments[:, time_index, 0]
        # Subtract F_t-measurable conditional_y control variate to avoid O(1/dt) variance blowup.
        conditional_z, solved_z = _feature_regression(
            features, (y - conditional_y) * dw / dt, valid_paths, plan.ridge
        )
        generators = jax.vmap(
            lambda prefix, feature, y_value, z_value: jnp.asarray(
                problem.generator(
                    time, prefix, feature, y_value[None], z_value[None], problem.args
                )
            ).reshape(())
        )(prefixes, features, conditional_y, conditional_z)
        unreflected = conditional_y + dt * generators
        lower = (
            jnp.full_like(unreflected, -jnp.inf)
            if lower_obstacle is None
            else jax.vmap(
                lambda prefix, feature: jnp.asarray(
                    lower_obstacle(time, prefix, feature, problem.args)
                ).reshape(())
            )(prefixes, features)
        )
        upper = (
            jnp.full_like(unreflected, jnp.inf)
            if upper_obstacle is None
            else jax.vmap(
                lambda prefix, feature: jnp.asarray(
                    upper_obstacle(time, prefix, feature, problem.args)
                ).reshape(())
            )(prefixes, features)
        )
        lower_reflection = jnp.maximum(lower - unreflected, 0.0)
        after_lower = jnp.maximum(unreflected, lower)
        upper_reflection = jnp.maximum(after_lower - upper, 0.0)
        next_y = jnp.minimum(after_lower, upper)
        # Measure genuine discrete reflected-BSDE Bellman/martingale residual plus obstacle infeasibility.
        bellman_residual = (
            y
            - next_y
            + dt * generators
            + lower_reflection
            - upper_reflection
            - conditional_z * dw
        )
        step_rms = jnp.sqrt(
            jnp.sum(jnp.where(valid_paths, bellman_residual**2, 0.0)) / valid_count_safe
        )
        obstacle_violation = jnp.maximum(lower - next_y, 0.0) + jnp.maximum(
            next_y - upper, 0.0
        )
        step_obstacle = jnp.max(jnp.where(valid_paths, obstacle_violation, 0.0))
        maximum_residual = jnp.maximum(
            maximum_residual, jnp.maximum(step_rms, step_obstacle)
        )
        regression_successful = (
            regression_successful & solved_y & solved_z & jnp.all(lower <= upper)
        )
        y = jnp.where(valid_paths, next_y, 0.0)
        value_history = value_history.at[:, time_index].set(y)
        control_history = control_history.at[:, time_index, 0].set(conditional_z)
        lower_history = lower_history.at[:, time_index].set(lower_reflection)
        upper_history = upper_history.at[:, time_index].set(upper_reflection)
    valid_count_f = valid_count_i32.astype(y.dtype)
    dof_f = jnp.maximum(valid_count_i32 - 1, 1).astype(y.dtype)
    value = jnp.sum(jnp.where(valid_paths, y, 0.0)) / valid_count_f
    centered = jnp.where(valid_paths, y - value, 0.0)
    sample_variance = jnp.sum(centered**2) / dof_f
    standard_error = jnp.sqrt(sample_variance / valid_count_f)
    converged = regression_successful & (maximum_residual <= plan.residual_tolerance)
    value = eqx.error_if(
        value,
        ~converged | ~jnp.isfinite(value),
        "reflected-BSDE route did not satisfy regression and reflection residual tolerances.",
    )
    evidence = ValuationEvidence(
        route="reflected-path-dependent-bsde",
        finite=jnp.isfinite(value),
        converged=converged,
        exercise_consistent=jnp.all(lower_history >= 0.0) & jnp.all(upper_history >= 0.0),
        error_estimate=standard_error,
        residual_norm=maximum_residual,
        binding=prepared.evidence_binding,
        pricing_law=prepared.pricing_law,
    )
    diagnostics = ReflectedBSDEDiagnostics(
        value_history,
        control_history,
        lower_history,
        upper_history,
        maximum_residual,
        regression_successful,
    )
    return ValuationResult(
        value,
        evidence,
        standard_error=standard_error,
        currency=prepared.currency,
        diagnostics=diagnostics,
    )


def _positive_int(value: int, name: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}.")
    return int(value)


@final
class MultiAssetGBMTransition(StrictModule):
    """Exact log-normal multi-asset GBM transition kernel with PSD correlation root."""

    rate: Array
    dividend_yields: Array
    volatilities: Array
    correlation_factor: Array
    asset_count: int = eqx.field(static=True)

    def __init__(
        self,
        rate: ArrayLike,
        volatilities: ArrayLike,
        /,
        *,
        dividend_yields: ArrayLike | None = None,
        correlation: ArrayLike | None = None,
    ) -> None:
        rate_ = jnp.asarray(rate, dtype=jnp.float64)
        vols_ = jnp.asarray(volatilities, dtype=jnp.float64)
        if rate_.shape != ():
            raise ValueError("rate must be scalar.")
        if vols_.ndim != 1 or vols_.shape[0] < 1:
            raise ValueError("volatilities must be a nonempty 1D vector.")
        dim = vols_.shape[0]
        divs_ = (
            jnp.zeros((dim,), dtype=jnp.float64)
            if dividend_yields is None
            else jnp.asarray(dividend_yields, dtype=jnp.float64)
        )
        if divs_.shape != (dim,):
            raise ValueError(
                f"dividend_yields must have shape {(dim,)}; got {divs_.shape}."
            )
        corr_ = (
            jnp.eye(dim, dtype=jnp.float64)
            if correlation is None
            else jnp.asarray(correlation, dtype=jnp.float64)
        )
        if corr_.shape != (dim, dim):
            raise ValueError(
                f"correlation must have shape {(dim, dim)}; got {corr_.shape}."
            )
        factor = gaussian_factor_from_covariance(corr_, hermitian_tolerance=1.0e-10)
        diag_ok = jnp.allclose(
            jnp.diag(corr_), jnp.ones((dim,), dtype=jnp.float64), atol=1.0e-10
        )
        invalid = (
            ~jnp.isfinite(rate_)
            | jnp.any(~jnp.isfinite(vols_))
            | jnp.any(vols_ <= 0.0)
            | jnp.any(~jnp.isfinite(divs_))
            | ~factor.valid
            | (factor.numerical_rank < dim)
            | ~diag_ok
        )
        rate_ = eqx.error_if(
            rate_,
            invalid,
            "MultiAssetGBMTransition requires finite parameters, positive volatilities, and SPD correlation.",
        )
        self.rate = rate_
        self.dividend_yields = divs_
        self.volatilities = vols_
        self.correlation_factor = factor.factor
        self.asset_count = dim

    def step_from_normal(
        self, normal: Array, state: Array, t_from: Array, t_to: Array, /
    ) -> Array:
        dt = jnp.maximum(t_to - t_from, 0.0)
        drift = (self.rate - self.dividend_yields - 0.5 * self.volatilities**2) * dt
        correlated = self.correlation_factor @ normal
        diffusion = jnp.sqrt(dt) * (self.volatilities * correlated)
        return state * jnp.exp(drift + diffusion)

    def __call__(
        self, key: PRNGKey, state: Array, t_from: Array, t_to: Array, /
    ) -> Array:
        normal = jr.normal(key, (self.asset_count,), dtype=jnp.float64)
        return self.step_from_normal(normal, state, t_from, t_to)


@final
class PrimalDualBermudanPlan(StrictModule):
    """Static simulation, basis, and martingale-audit policy for primal-dual Bermudan."""

    basis: BermudanBasisKind = eqx.field(static=True)
    polynomial_degree: int = eqx.field(static=True)
    training_paths: int = eqx.field(static=True)
    primal_paths: int = eqx.field(static=True)
    dual_outer_paths: int = eqx.field(static=True)
    dual_inner_paths: int = eqx.field(static=True)
    ridge: float = eqx.field(static=True)
    minimum_in_the_money_paths: int = eqx.field(static=True)
    martingale_confidence: float = eqx.field(static=True)
    antithetic: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        basis: BermudanBasisKind = "interaction",
        polynomial_degree: int = 3,
        training_paths: int = 4096,
        primal_paths: int = 4096,
        dual_outer_paths: int = 256,
        dual_inner_paths: int = 128,
        ridge: float = 1.0e-8,
        minimum_in_the_money_paths: int = 16,
        martingale_confidence: float = 0.99,
        antithetic: bool = True,
    ) -> None:
        basis_ = parse(basis, BermudanBasisKind, "basis")
        degree = _positive_int(polynomial_degree, "polynomial_degree", minimum=1)
        train_n = _positive_int(training_paths, "training_paths", minimum=16)
        primal_n = _positive_int(primal_paths, "primal_paths", minimum=16)
        outer_n = _positive_int(dual_outer_paths, "dual_outer_paths", minimum=8)
        inner_n = _positive_int(dual_inner_paths, "dual_inner_paths", minimum=4)
        min_itm = _positive_int(
            minimum_in_the_money_paths, "minimum_in_the_money_paths", minimum=degree + 1
        )
        ridge_ = float(ridge)
        confidence_ = float(martingale_confidence)
        if not isfinite(ridge_) or ridge_ <= 0.0:
            raise ValueError("ridge must be finite and strictly positive.")
        if not isfinite(confidence_) or not 0.0 < confidence_ < 1.0:
            raise ValueError("martingale_confidence must lie strictly in (0, 1).")
        self.basis = basis_
        self.polynomial_degree = degree
        self.training_paths = train_n
        self.primal_paths = primal_n
        self.dual_outer_paths = outer_n
        self.dual_inner_paths = inner_n
        self.ridge = ridge_
        self.minimum_in_the_money_paths = min_itm
        self.martingale_confidence = confidence_
        self.antithetic = bool(antithetic)


@final
class PrimalDualBermudanResult(StrictModule):
    """Certified primal-dual Bermudan bracket, standard errors, and martingale audit."""

    lower_bound: Array
    upper_bound: Array
    point_estimate: Array
    duality_gap: Array
    lower_standard_error: Array
    upper_standard_error: Array
    point_standard_error: Array
    martingale_diagnostics: MartingaleDiagnostics
    martingale_increments: MartingaleIncrements
    martingale_mean: Array
    regression_coefficients: Array
    regression_successful: Array
    exercise_probabilities: Array
    evidence: ValuationEvidence
    currency: Currency | None = eqx.field(static=True)
    plan: PrimalDualBermudanPlan
    candidate_only: bool = eqx.field(static=True, default=True)
    live_trading: bool = eqx.field(static=True, default=False)


def _resolve_bermudan_payoff(
    payoff: BermudanPayoffLike, asset_count: int, /
) -> Callable[[Array], Array]:
    if isinstance(payoff, BermudanPayoff):
        if asset_count != 1:
            raise ValueError("BermudanPayoff supports one underlying asset only.")
        sign = 1.0 if payoff.option_type is OptionType.CALL else -1.0

        def eval_bermudan(spot: Array) -> Array:
            return payoff.notional * jnp.maximum(sign * (spot[0] - payoff.strike), 0.0)

        return eval_bermudan
    if isinstance(payoff, BasketPayoff):
        if asset_count != payoff.asset_count:
            raise ValueError(
                "BasketPayoff asset_count must match initial_spots dimension."
            )
        sign = 1.0 if payoff.option_type is OptionType.CALL else -1.0

        def eval_basket(spot: Array) -> Array:
            basket = jnp.dot(spot, payoff.weights)
            return payoff.notional * jnp.maximum(sign * (basket - payoff.strike), 0.0)

        return eval_basket
    if callable(payoff):

        def eval_callable(spot: Array) -> Array:
            return jnp.asarray(payoff(spot), dtype=jnp.float64).reshape(())

        return eval_callable
    raise TypeError(
        "payoff must be a BermudanPayoff, BasketPayoff, or callable(spot) -> scalar."
    )


def _weighted_laguerre_1d(scaled: Array, degree: int, /) -> list[Array]:
    weight = jnp.exp(-0.5 * jnp.clip(scaled, 0.0, 20.0))
    l0 = jnp.ones_like(scaled)
    polys = [weight * l0]
    if degree >= 1:
        l1 = 1.0 - scaled
        polys.append(weight * l1)
        prev2, prev1 = l0, l1
        for order in range(2, degree + 1):
            curr = ((2.0 * order - 1.0 - scaled) * prev1 - (order - 1.0) * prev2) / order
            polys.append(weight * curr)
            prev2, prev1 = prev1, curr
    return polys


def _bermudan_basis_single(
    spot: Array,
    spot_scale: Array,
    intrinsic: Array,
    payoff_scale: Array,
    kind: BermudanBasisKind,
    degree: int,
    exponents: tuple[tuple[int, ...], ...],
    /,
) -> Array:
    scaled = spot / spot_scale
    dim = spot.shape[0]
    match kind:
        case "polynomial":
            centered = scaled - 1.0
            powers = jnp.asarray(exponents, dtype=jnp.int32)
            factors = jnp.where(powers == 0, 1.0, centered[None, :] ** powers)
            return jnp.prod(factors, axis=-1)
        case "laguerre":
            features: list[Array] = [jnp.asarray(1.0, dtype=jnp.float64)]
            per_asset = [_weighted_laguerre_1d(scaled[i], degree) for i in range(dim)]
            for asset_polys in per_asset:
                features.extend(asset_polys)
            for first in range(dim):
                for second in range(first + 1, dim):
                    features.append(per_asset[first][1] * per_asset[second][1])
            return jnp.stack(features)
        case "interaction":
            features = [jnp.asarray(1.0, dtype=jnp.float64)]
            per_asset = [_weighted_laguerre_1d(scaled[i], degree) for i in range(dim)]
            for asset_polys in per_asset:
                features.extend(asset_polys)
            for first in range(dim):
                for second in range(first + 1, dim):
                    features.append(scaled[first] * scaled[second])
            if dim >= 2:
                features.append(jnp.max(scaled))
                features.append(jnp.min(scaled))
                features.append(jnp.mean(scaled))
            h_norm = intrinsic / payoff_scale
            features.append(h_norm)
            features.append(h_norm**2)
            return jnp.stack(features)
        case _:
            assert_never(kind)


def _build_antithetic_normals(
    key: PRNGKey, num_paths: int, num_steps: int, asset_count: int, antithetic: bool, /
) -> Array:
    if not antithetic or num_paths < 2:
        return jr.normal(key, (num_paths, num_steps, asset_count), dtype=jnp.float64)
    half = num_paths // 2
    key_main, key_extra = jr.split(key)
    half_draws = jr.normal(key_main, (half, num_steps, asset_count), dtype=jnp.float64)
    paired = jnp.concatenate((half_draws, -half_draws), axis=0)
    if num_paths % 2 == 1:
        extra = jr.normal(key_extra, (1, num_steps, asset_count), dtype=jnp.float64)
        return jnp.concatenate((paired, extra), axis=0)
    return paired


def _simulate_bermudan_paths(
    initial_spots: Array,
    times: Array,
    transition_stepper: TransitionStepper,
    num_paths: int,
    key: PRNGKey,
    /,
    *,
    antithetic: bool,
    wiener_realization: WienerRealization | None = None,
) -> Array:
    num_steps = times.shape[0] - 1
    asset_count = initial_spots.shape[0]
    init_batch = jnp.broadcast_to(initial_spots[None, :], (num_paths, asset_count))
    t_left = times[:-1]
    t_right = times[1:]

    if isinstance(transition_stepper, MultiAssetGBMTransition):
        if wiener_realization is not None:
            dw = wiener_realization.increments(t_left, t_right)
            dt = jnp.diff(times)
            normals = dw / jnp.sqrt(dt)[None, :, None]
        else:
            normals = _build_antithetic_normals(
                key, num_paths, num_steps, asset_count, antithetic
            )

        def gbm_step(
            state_batch: Array, inputs: tuple[Array, Array, Array]
        ) -> tuple[Array, Array]:
            t0, t1, z_batch = inputs
            next_batch = jax.vmap(
                lambda z, s: transition_stepper.step_from_normal(z, s, t0, t1)
            )(z_batch, state_batch)
            return next_batch, next_batch

        _, future = jax.lax.scan(
            gbm_step, init_batch, (t_left, t_right, jnp.moveaxis(normals, 1, 0))
        )
        return jnp.concatenate(
            (init_batch[:, None, :], jnp.moveaxis(future, 0, 1)), axis=1
        )

    step_keys = jr.split(key, num_steps)

    def generic_step(
        state_batch: Array, inputs: tuple[Array, Array, Array]
    ) -> tuple[Array, Array]:
        t0, t1, step_key = inputs
        path_keys = jr.split(step_key, num_paths)
        next_batch = jax.vmap(lambda pk, s: transition_stepper(pk, s, t0, t1))(
            path_keys, state_batch
        )
        return next_batch, next_batch

    _, future = jax.lax.scan(generic_step, init_batch, (t_left, t_right, step_keys))
    return jnp.concatenate((init_batch[:, None, :], jnp.moveaxis(future, 0, 1)), axis=1)


def _train_primal_policy(
    train_paths: Array,
    discounts: Array,
    exercise_mask: Array,
    payoff_fn: Callable[[Array], Array],
    basis_single_fn: Callable[[Array, Array], Array],
    plan: PrimalDualBermudanPlan,
    /,
) -> tuple[Array, Array, Array]:
    num_steps = train_paths.shape[1] - 1
    intrinsic_all = jax.vmap(jax.vmap(payoff_fn))(train_paths)
    discounted_intrinsic = intrinsic_all * discounts[None, :]
    basis_size = basis_single_fn(train_paths[0, 0], intrinsic_all[0, 0]).shape[0]
    eye_basis = plan.ridge * jnp.eye(basis_size, dtype=jnp.float64)

    rev_indices = jnp.arange(num_steps - 1, -1, -1, dtype=jnp.int32)
    rev_paths = jnp.moveaxis(train_paths[:, :-1, :], 1, 0)[::-1]
    rev_intrinsic = jnp.moveaxis(intrinsic_all[:, :-1], 1, 0)[::-1]
    rev_disc_intrinsic = jnp.moveaxis(discounted_intrinsic[:, :-1], 1, 0)[::-1]
    rev_allowed = exercise_mask[:-1][::-1]

    def backward_step(
        carry: tuple[Array, Array],
        inputs: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        cashflow, ok_so_far = carry
        step_idx, spots_t, raw_h_t, disc_h_t, can_exercise = inputs
        features = jax.vmap(basis_single_fn)(spots_t, raw_h_t)
        itm = disc_h_t > 0.0
        itm_count = jnp.sum(itm, dtype=jnp.int32)
        weights = itm.astype(jnp.float64)
        gram = features.T @ (weights[:, None] * features) + eye_basis
        rhs = features.T @ (weights * cashflow)
        solved_res = solve(LinearSystem(DenseLinearOperator(gram)), rhs)
        reg_coeffs = solved_res.value
        reg_cont = features @ reg_coeffs

        mean_cf = jnp.mean(cashflow)
        init_coeffs = jnp.zeros((basis_size,), dtype=jnp.float64).at[0].set(mean_cf)
        is_t0 = step_idx == 0
        coeffs = jnp.where(is_t0, init_coeffs, reg_coeffs)
        continuation = jnp.where(is_t0, jnp.full_like(cashflow, mean_cf), reg_cont)
        enough = is_t0 | (itm_count >= plan.minimum_in_the_money_paths)
        solved_ok = is_t0 | solved_res.successful
        has_itm = itm_count > 0
        step_reg_ok = (~can_exercise) | (~has_itm) | (enough & solved_ok)
        step_active = can_exercise & enough & solved_ok
        exercise_now = step_active & itm & (disc_h_t >= continuation)
        next_cashflow = jnp.where(exercise_now, disc_h_t, cashflow)
        return (next_cashflow, ok_so_far & step_reg_ok), (coeffs, step_active)

    (_, all_ok), (rev_coeffs, rev_active) = jax.lax.scan(
        backward_step,
        (discounted_intrinsic[:, -1], jnp.asarray(True, dtype=jnp.bool_)),
        (rev_indices, rev_paths, rev_intrinsic, rev_disc_intrinsic, rev_allowed),
    )
    return rev_coeffs[::-1], rev_active[::-1], all_ok


def _evaluate_out_of_sample_primal(
    primal_paths: Array,
    discounts: Array,
    coeffs: Array,
    step_active: Array,
    payoff_fn: Callable[[Array], Array],
    basis_single_fn: Callable[[Array, Array], Array],
    /,
    *,
    pair_antithetic: bool,
) -> tuple[Array, Array, Array]:
    num_paths, num_times, _ = primal_paths.shape
    num_steps = num_times - 1
    intrinsic_all = jax.vmap(jax.vmap(payoff_fn))(primal_paths)
    disc_all = intrinsic_all * discounts[None, :]

    def forward_step(
        carry: tuple[Array, Array, Array],
        inputs: tuple[Array, Array, Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array], None]:
        stopped, realized, stop_idx = carry
        step_idx, spots_t, raw_h_t, disc_h_t, beta_t, active_t = inputs
        features = jax.vmap(basis_single_fn)(spots_t, raw_h_t)
        continuation = features @ beta_t
        exercise_now = (
            (~stopped) & active_t & (disc_h_t > 0.0) & (disc_h_t >= continuation)
        )
        realized = jnp.where(exercise_now, disc_h_t, realized)
        stop_idx = jnp.where(exercise_now, step_idx, stop_idx)
        stopped = stopped | exercise_now
        return (stopped, realized, stop_idx), None

    init_carry = (
        jnp.zeros((num_paths,), dtype=jnp.bool_),
        jnp.zeros((num_paths,), dtype=jnp.float64),
        jnp.full((num_paths,), num_steps, dtype=jnp.int32),
    )
    (stopped, realized, stop_idx), _ = jax.lax.scan(
        forward_step,
        init_carry,
        (
            jnp.arange(num_steps, dtype=jnp.int32),
            jnp.moveaxis(primal_paths[:, :-1, :], 1, 0),
            jnp.moveaxis(intrinsic_all[:, :-1], 1, 0),
            jnp.moveaxis(disc_all[:, :-1], 1, 0),
            coeffs,
            step_active,
        ),
    )
    realized = jnp.where(stopped, realized, disc_all[:, -1])
    counts = jax.vmap(lambda idx: jnp.mean(stop_idx == idx, dtype=jnp.float64))(
        jnp.arange(num_times, dtype=jnp.int32)
    )
    if pair_antithetic and num_paths >= 4 and (num_paths % 2 == 0):
        half = num_paths // 2
        samples = 0.5 * (realized[:half] + realized[half:])
    else:
        samples = realized
    mean = jnp.mean(samples)
    se = jnp.std(samples, ddof=1) / jnp.sqrt(
        jnp.asarray(samples.shape[0], dtype=jnp.float64)
    )
    return mean, se, counts


def _andersen_broadie_dual(
    outer_paths: Array,
    times: Array,
    discounts: Array,
    exercise_mask: Array,
    coeffs: Array,
    step_active: Array,
    transition_stepper: TransitionStepper,
    payoff_fn: Callable[[Array], Array],
    basis_single_fn: Callable[[Array, Array], Array],
    plan: PrimalDualBermudanPlan,
    sub_key: PRNGKey,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    num_outer, num_times, asset_count = outer_paths.shape
    num_steps = num_times - 1
    num_inner = plan.dual_inner_paths
    t_left = times[:-1]
    t_right = times[1:]
    step_indices = jnp.arange(num_steps, dtype=jnp.int32)

    def rollout_single_subpath(
        start_state: Array,
        start_k: Array,
        normals_or_keys: Array,
    ) -> Array:
        def inner_step(
            carry: tuple[Array, Array, Array],
            inputs: tuple[Array, Array, Array, Array],
        ) -> tuple[tuple[Array, Array, Array], None]:
            state, stopped, value = carry
            m, t0, t1, draw = inputs
            active = m >= start_k
            if isinstance(transition_stepper, MultiAssetGBMTransition):
                candidate = transition_stepper.step_from_normal(draw, state, t0, t1)
            else:
                candidate = transition_stepper(draw, state, t0, t1)
            next_state = jnp.where(active, candidate, state)
            next_idx = m + 1
            raw_h = payoff_fn(next_state)
            disc_h = discounts[next_idx] * raw_h
            safe_idx = jnp.minimum(next_idx, num_steps - 1)
            features = basis_single_fn(next_state, raw_h)
            cont_est = jnp.dot(features, coeffs[safe_idx])
            is_maturity = next_idx == num_steps
            policy_stop = is_maturity | (
                step_active[safe_idx] & (disc_h > 0.0) & (disc_h >= cont_est)
            )
            exercise_now = active & (~stopped) & policy_stop
            value = jnp.where(exercise_now, disc_h, value)
            stopped = stopped | exercise_now
            return (next_state, stopped, value), None

        init = (
            start_state,
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(0.0, dtype=jnp.float64),
        )
        (_, _, payoff_out), _ = jax.lax.scan(
            inner_step, init, (step_indices, t_left, t_right, normals_or_keys)
        )
        return payoff_out

    def continuation_at_step(
        _: None, inputs: tuple[Array, Array, Array]
    ) -> tuple[None, Array]:
        k, outer_states_k, step_key = inputs
        outer_keys = jr.split(step_key, num_outer)

        def one_outer(state_i: Array, key_i: Array) -> Array:
            if isinstance(transition_stepper, MultiAssetGBMTransition):
                draws = _build_antithetic_normals(
                    key_i, num_inner, num_steps, asset_count, plan.antithetic
                )
            else:
                draws = jr.split(key_i, num_inner * num_steps).reshape(
                    (num_inner, num_steps) + key_i.shape
                )
            sub_values = jax.vmap(
                lambda sub_draws: rollout_single_subpath(state_i, k, sub_draws)
            )(draws)
            return jnp.mean(sub_values)

        cont_k = jax.vmap(one_outer)(outer_states_k, outer_keys)
        return None, cont_k

    outer_step_keys = jr.split(sub_key, num_steps)
    _, cont_by_step = jax.lax.scan(
        continuation_at_step,
        None,
        (step_indices, jnp.moveaxis(outer_paths[:, :-1, :], 1, 0), outer_step_keys),
    )
    cont_hat = jnp.moveaxis(cont_by_step, 0, 1)

    outer_raw_h = jax.vmap(jax.vmap(payoff_fn))(outer_paths)
    outer_disc_h = outer_raw_h * discounts[None, :]

    def outer_policy_exercise_k(k_idx: Array) -> Array:
        spots_k = outer_paths[:, k_idx, :]
        raw_k = outer_raw_h[:, k_idx]
        disc_k = outer_disc_h[:, k_idx]
        feats = jax.vmap(basis_single_fn)(spots_k, raw_k)
        cont_pred = feats @ coeffs[k_idx]
        return step_active[k_idx] & (disc_k > 0.0) & (disc_k >= cont_pred)

    policy_ex = jnp.moveaxis(jax.vmap(outer_policy_exercise_k)(step_indices), 0, 1)
    l_internal = jnp.where(policy_ex, outer_disc_h[:, :-1], cont_hat)
    l_hat = jnp.concatenate((l_internal, outer_disc_h[:, -1:]), axis=1)
    delta_m = l_hat[:, 1:] - cont_hat
    cumulative_m = jnp.concatenate(
        (
            jnp.zeros((num_outer, 1), dtype=jnp.float64),
            jnp.cumsum(delta_m, axis=1),
        ),
        axis=1,
    )
    dual_scores = jnp.where(
        exercise_mask[None, :],
        outer_disc_h - cumulative_m,
        -jnp.inf,
    )
    pathwise_upper = jnp.max(dual_scores, axis=1)
    upper_bound = jnp.mean(pathwise_upper)
    upper_se = jnp.std(pathwise_upper, ddof=1) / jnp.sqrt(
        jnp.asarray(num_outer, dtype=jnp.float64)
    )
    return upper_bound, upper_se, l_hat, delta_m, cumulative_m


def _validate_primal_dual_inputs(
    initial_spots: ArrayLike,
    times: ArrayLike,
    exercise_mask: ArrayLike,
    rate: ArrayLike,
    /,
) -> tuple[Array, Array, Array, Array]:
    spots_ = jnp.asarray(initial_spots, dtype=jnp.float64)
    if spots_.ndim != 1 or spots_.shape[0] < 1:
        raise ValueError("initial_spots must be a nonempty 1D vector.")
    times_ = jnp.asarray(times, dtype=jnp.float64)
    if times_.ndim != 1 or times_.shape[0] < 2:
        raise ValueError("times must be a 1D vector with at least two nodes.")
    mask_ = jnp.asarray(exercise_mask, dtype=jnp.bool_)
    if mask_.shape != times_.shape:
        raise ValueError("exercise_mask must have the same shape as times.")
    rate_ = jnp.asarray(rate, dtype=jnp.float64)
    if rate_.shape != ():
        raise ValueError("rate must be scalar.")
    spots_ = eqx.error_if(
        spots_,
        jnp.any(~jnp.isfinite(spots_))
        | jnp.any(spots_ <= 0.0)
        | jnp.any(~jnp.isfinite(times_))
        | jnp.any(jnp.diff(times_) <= 0.0)
        | ~jnp.isfinite(rate_)
        | (~mask_[-1])
        | (jnp.sum(mask_) < 2),
        "Primal-dual Bermudan inputs are invalid or missing exercise dates.",
    )
    return spots_, times_, mask_, rate_


def _audit_primal_dual_martingale(
    spots: Array,
    times: Array,
    outer_paths: Array,
    outer_realization: WienerRealization,
    l_hat: Array,
    delta_m: Array,
    cumulative_m: Array,
    payoff_fn: Callable[[Array], Array],
    plan: PrimalDualBermudanPlan,
    /,
) -> tuple[MartingaleIncrements, MartingaleDiagnostics]:
    trajectory = StochasticTrajectory(
        times,
        outer_paths,
        realization_axes=("path",),
        realization_shape=(plan.dual_outer_paths,),
        state_axes=("asset",),
        realizations=(outer_realization,),
        case_ids=("bermudan-dual",),
    )
    compensator = (l_hat[:, 1:] - l_hat[:, :-1]) - delta_m
    martingale_problem = MartingaleProblem(
        lambda state: jnp.asarray(payoff_fn(state), dtype=jnp.float64),
        lambda state, _time: jnp.asarray(0.0, dtype=jnp.float64),
        observable_shape=(),
        label="andersen-broadie-dual-martingale",
    )
    residuals = MartingaleIncrements(
        observable_values=l_hat,
        generator_values=jnp.zeros_like(l_hat),
        compensator_increments=compensator,
        increments=delta_m,
        cumulative=cumulative_m,
        interval_valid=jnp.isfinite(delta_m),
        trajectory=trajectory,
        problem=martingale_problem,
        observable_shape=(),
        quadrature="left",
    )
    last_idx = times.shape[0] - 1
    if last_idx >= 2:
        mid_idx = last_idx // 2
        source_idx = jnp.asarray([0, mid_idx], dtype=jnp.int32)
        target_idx = jnp.asarray([last_idx, last_idx], dtype=jnp.int32)
    else:
        source_idx = jnp.asarray([0], dtype=jnp.int32)
        target_idx = jnp.asarray([last_idx], dtype=jnp.int32)
    mg_diag = martingale_diagnostics(
        residuals,
        {
            "constant": lambda _state, _time: jnp.asarray(1.0, dtype=jnp.float64),
            "scaled_spot": lambda state, _time: jnp.mean(state / spots),
        },
        source_indices=source_idx,
        target_indices=target_idx,
        confidence=plan.martingale_confidence,
        minimum_clusters=2,
    )
    return residuals, mg_diag


def _assemble_primal_dual_result(
    plan: PrimalDualBermudanPlan,
    bounds: tuple[Array, Array, Array, Array],
    primal_aux: tuple[Array, Array, Array],
    dual_audit: tuple[MartingaleIncrements, MartingaleDiagnostics, Array],
    *,
    currency: Currency | None,
    evidence_binding: FinanceEvidenceBinding | None,
    pricing_law: PricingLaw | None,
) -> PrimalDualBermudanResult:
    lower_bound, upper_bound, lower_se, upper_se = bounds
    coeffs, regression_ok, exercise_probs = primal_aux
    residuals, mg_diag, cumulative_m = dual_audit
    point_estimate = 0.5 * (lower_bound + upper_bound)
    duality_gap = upper_bound - lower_bound
    point_se = 0.5 * jnp.sqrt(lower_se**2 + upper_se**2)
    martingale_mean = jnp.mean(cumulative_m[:, -1])
    finite = (
        jnp.isfinite(lower_bound)
        & jnp.isfinite(upper_bound)
        & jnp.isfinite(lower_se)
        & jnp.isfinite(upper_se)
        & jnp.isfinite(martingale_mean)
    )
    evidence = ValuationEvidence(
        route="bermudan-primal-dual-andersen-broadie",
        finite=finite,
        converged=regression_ok & finite & jnp.asarray(mg_diag.passed, dtype=jnp.bool_),
        exercise_consistent=jnp.all(exercise_probs >= 0.0)
        & jnp.isclose(jnp.sum(exercise_probs), 1.0, atol=1.0e-10),
        error_estimate=jnp.maximum(jnp.abs(duality_gap), point_se),
        residual_norm=jnp.abs(martingale_mean),
        binding=evidence_binding,
        pricing_law=pricing_law,
    )
    return PrimalDualBermudanResult(
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        point_estimate=point_estimate,
        duality_gap=duality_gap,
        lower_standard_error=lower_se,
        upper_standard_error=upper_se,
        point_standard_error=point_se,
        martingale_diagnostics=mg_diag,
        martingale_increments=residuals,
        martingale_mean=martingale_mean,
        regression_coefficients=coeffs,
        regression_successful=regression_ok,
        exercise_probabilities=exercise_probs,
        evidence=evidence,
        currency=currency,
        plan=plan,
        candidate_only=True,
        live_trading=False,
    )


@checked
def evaluate_primal_dual_bermudan(
    initial_spots: ArrayLike,
    times: ArrayLike,
    exercise_mask: ArrayLike,
    payoff: BermudanPayoffLike,
    rate: ArrayLike,
    transition_stepper: TransitionStepper,
    plan: PrimalDualBermudanPlan,
    /,
    *,
    key: PRNGKey,
    currency: Currency | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
    pricing_law: PricingLaw | None = None,
) -> PrimalDualBermudanResult:
    """Multi-asset Bermudan primal-dual pricing with Andersen-Broadie martingale audit."""
    spots_, times_, mask_, rate_ = _validate_primal_dual_inputs(
        initial_spots, times, exercise_mask, rate
    )
    asset_count = spots_.shape[0]
    payoff_fn = _resolve_bermudan_payoff(payoff, asset_count)
    discounts = jnp.exp(-rate_ * (times_ - times_[0]))
    exponents = (
        tuple(
            powers
            for powers in product(range(plan.polynomial_degree + 1), repeat=asset_count)
            if sum(powers) <= plan.polynomial_degree
        )
        if plan.basis == "polynomial"
        else ()
    )
    payoff_scale = jnp.maximum(jnp.mean(spots_), 1.0)

    def basis_single_fn(spot: Array, raw_intrinsic: Array) -> Array:
        return _bermudan_basis_single(
            spot,
            spots_,
            raw_intrinsic,
            payoff_scale,
            plan.basis,
            plan.polynomial_degree,
            exponents,
        )

    train_key, primal_key, dual_outer_key, dual_sub_key = jr.split(key, 4)
    train_paths = _simulate_bermudan_paths(
        spots_,
        times_,
        transition_stepper,
        plan.training_paths,
        train_key,
        antithetic=plan.antithetic,
    )
    coeffs, step_active, regression_ok = _train_primal_policy(
        train_paths, discounts, mask_, payoff_fn, basis_single_fn, plan
    )
    primal_paths = _simulate_bermudan_paths(
        spots_,
        times_,
        transition_stepper,
        plan.primal_paths,
        primal_key,
        antithetic=plan.antithetic,
    )
    pair_antithetic = plan.antithetic and isinstance(
        transition_stepper, MultiAssetGBMTransition
    )
    lower_bound, lower_se, exercise_probs = _evaluate_out_of_sample_primal(
        primal_paths,
        discounts,
        coeffs,
        step_active,
        payoff_fn,
        basis_single_fn,
        pair_antithetic=pair_antithetic,
    )
    outer_realization = WienerRealization(
        dual_outer_key,
        (asset_count,),
        support=(float(times_[0]), float(times_[-1])),
        sample_shape=(plan.dual_outer_paths,),
        tolerance=min(1.0e-3, 0.25 * float(jnp.min(jnp.diff(times_)))),
        noise_id="primal-dual-bermudan-outer",
        label="primal-dual-bermudan-outer",
    )
    outer_paths = _simulate_bermudan_paths(
        spots_,
        times_,
        transition_stepper,
        plan.dual_outer_paths,
        dual_outer_key,
        antithetic=False,
        wiener_realization=(
            outer_realization
            if isinstance(transition_stepper, MultiAssetGBMTransition)
            else None
        ),
    )
    upper_bound, upper_se, l_hat, delta_m, cumulative_m = _andersen_broadie_dual(
        outer_paths,
        times_,
        discounts,
        mask_,
        coeffs,
        step_active,
        transition_stepper,
        payoff_fn,
        basis_single_fn,
        plan,
        dual_sub_key,
    )
    residuals, mg_diag = _audit_primal_dual_martingale(
        spots_,
        times_,
        outer_paths,
        outer_realization,
        l_hat,
        delta_m,
        cumulative_m,
        payoff_fn,
        plan,
    )
    return _assemble_primal_dual_result(
        plan,
        (lower_bound, upper_bound, lower_se, upper_se),
        (coeffs, regression_ok, exercise_probs),
        (residuals, mg_diag, cumulative_m),
        currency=currency,
        evidence_binding=evidence_binding,
        pricing_law=pricing_law,
    )


__all__ = [
    "BermudanBasisKind",
    "BermudanPayoffLike",
    "LSMDiagnostics",
    "LSMPlan",
    "LSMProblem",
    "MultiAssetGBMTransition",
    "PreparedReflectedBSDE",
    "PrimalDualBermudanPlan",
    "PrimalDualBermudanResult",
    "ReflectedBSDEDiagnostics",
    "ReflectedBSDEPlan",
    "TransitionStepper",
    "evaluate_bermudan_lsm",
    "evaluate_primal_dual_bermudan",
    "evaluate_reflected_bsde",
    "prepare_reflected_bsde",
]
