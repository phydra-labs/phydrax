# Copyright © 2026 PHYDRA, Inc. All rights reserved.
"""Typed finance binding to the native BSDE evaluation substrate."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from numbers import Integral
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._interpolation import linear_interpolate
from ..._strict import StrictModule
from ..._trainable import fixed_field, parameter_field
from ...domain import DomainFunction, Interval1d, TimeInterval
from ...linalg import DenseLinearOperator, LinearSystem, solve
from ...optim._adam import adam
from ...solver._deep_bsde import DeepBSDEResult, solve_deep_bsde
from ...solver._deep_splitting import DeepSplittingResult, solve_deep_splitting
from ...solver._functional_solver import FunctionalSolver
from ...stochastic import (
    BSDEEvaluation,
    BSDEPathBatch,
    BSDEProblem,
    CompositeStochasticRealization,
    EmpiricalMeanField,
    evaluate_bsde,
    evaluate_jump_bsde,
    jump_bsde_diagnostics,
    JUMP_MAX_EVENTS,
    JUMP_SUCCESS,
    JumpBSDEDiagnostics,
    JumpBSDEEvaluation,
    JumpBSDEProblem,
    JumpEventBatch,
    MeanFieldBSDEProblem,
    MeanFieldSnapshot,
    PoissonClockRealization,
    WienerRealization,
)
from ...terms._deep_bsde import DeepBSDESamplingMode
from ...typing import checked, parse, PRNGKey
from ...uq._gaussian_factor import gaussian_factor_from_covariance
from ..core import PricingLaw


type BSDEControlMode = Literal["explicit", "autodiff"]
type BSDEQuadrature = Literal["left", "trapezoid"]
type XVABSDEDriverRoute = Literal["brownian", "jump_to_default", "mean_field"]
type XVABSDESolverRoute = Literal["deep_bsde", "deep_splitting"]
type XVAFundingMode = Literal["bergman", "fva_asymmetric"]


def _identifier(value: str, name: str, /) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a canonical non-empty string.")
    return value


@final
class ExposureBSDERoute(StrictModule):
    """One finance-labeled native BSDE problem and exact pricing-law binding."""

    problem: BSDEProblem
    pricing_law: PricingLaw = eqx.field(static=True)
    factor_layout_id: str = eqx.field(static=True)
    closeout_convention_id: str = eqx.field(static=True)
    control_mode: BSDEControlMode = eqx.field(static=True)
    quadrature: BSDEQuadrature = eqx.field(static=True)
    route_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        problem: BSDEProblem,
        pricing_law: PricingLaw,
        /,
        *,
        factor_layout_id: str,
        closeout_convention_id: str,
        control_mode: BSDEControlMode,
        quadrature: BSDEQuadrature,
        route_id: str,
    ) -> None:
        layout = _identifier(factor_layout_id, "factor_layout_id")
        if pricing_law.factor_layout_id != layout:
            raise ValueError(
                "Pricing-law factor layout is incompatible with the BSDE route."
            )
        control_mode = parse(control_mode, BSDEControlMode, "control_mode")
        quadrature = parse(quadrature, BSDEQuadrature, "quadrature")
        self.problem = problem
        self.pricing_law = pricing_law
        self.factor_layout_id = layout
        self.closeout_convention_id = _identifier(
            closeout_convention_id, "closeout_convention_id"
        )
        self.control_mode = control_mode
        self.quadrature = quadrature
        self.route_id = _identifier(route_id, "route_id")


@final
class ExposureBSDEEvaluation(StrictModule):
    """Native BSDE residuals retained with their finance semantic identities."""

    evaluation: BSDEEvaluation
    pricing_law_id: str = eqx.field(static=True)
    closeout_convention_id: str = eqx.field(static=True)
    route_id: str = eqx.field(static=True)
    path_id: str = eqx.field(static=True)


def evaluate_exposure_bsde(
    route: ExposureBSDERoute,
    paths: BSDEPathBatch,
    value_model: DomainFunction,
    /,
    *,
    control_model: DomainFunction | None = None,
    key: PRNGKey,
) -> ExposureBSDEEvaluation:
    """Evaluate a typed BSDE route without introducing a second BSDE solver API."""

    if not isinstance(route, ExposureBSDERoute):
        raise TypeError("route must be an ExposureBSDERoute.")
    if not isinstance(paths, BSDEPathBatch):
        raise TypeError("paths must be a BSDEPathBatch.")
    if not isinstance(value_model, DomainFunction):
        raise TypeError("value_model must be a DomainFunction, not an opaque callable.")
    if control_model is not None and not isinstance(control_model, DomainFunction):
        raise TypeError("control_model must be a DomainFunction or None.")
    if paths.process_id != route.problem.process_id:
        raise ValueError("BSDE paths and route process identities differ.")
    if route.control_mode == "explicit" and control_model is None:
        raise ValueError("Explicit BSDE control requires a typed control_model.")
    if route.control_mode == "autodiff" and control_model is not None:
        raise ValueError("Autodiff BSDE control does not accept a control_model.")
    evaluation = evaluate_bsde(
        route.problem,
        paths,
        value_model,
        control_predictor=control_model,
        control_mode=route.control_mode,
        quadrature=route.quadrature,
        key=key,
    )
    return ExposureBSDEEvaluation(
        evaluation,
        route.pricing_law.law_id,
        route.closeout_convention_id,
        route.route_id,
        paths.path_id,
    )


def _positive_int(value: int, name: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}.")
    return int(value)


def _finite_float(
    value: float, name: str, /, *, minimum: float | None = None, strict: bool = False
) -> float:
    resolved = float(value)
    if not isfinite(resolved):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None:
        if strict and resolved <= minimum:
            raise ValueError(f"{name} must exceed {minimum}.")
        if not strict and resolved < minimum:
            raise ValueError(f"{name} must be at least {minimum}.")
    return resolved


@final
class NonlinearXVABSDEPlan(StrictModule):
    """Static discretization, solver, and resource policy for nonlinear XVA BSDEs."""

    driver_route: XVABSDEDriverRoute = eqx.field(static=True)
    solver_route: XVABSDESolverRoute = eqx.field(static=True)
    funding_mode: XVAFundingMode = eqx.field(static=True)
    time_steps: int = eqx.field(static=True)
    training_paths: int = eqx.field(static=True)
    validation_paths: int = eqx.field(static=True)
    num_iter: int = eqx.field(static=True)
    learning_rate: float = eqx.field(static=True)
    hidden_width: int = eqx.field(static=True)
    hidden_depth: int = eqx.field(static=True)
    collateral_fraction: float = eqx.field(static=True)
    jump_max_events: int = eqx.field(static=True)
    linear_limit_tolerance: float = eqx.field(static=True)
    sampling_mode: DeepBSDESamplingMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        driver_route: XVABSDEDriverRoute = "brownian",
        solver_route: XVABSDESolverRoute = "deep_bsde",
        funding_mode: XVAFundingMode = "bergman",
        time_steps: int = 16,
        training_paths: int = 512,
        validation_paths: int = 512,
        num_iter: int = 200,
        learning_rate: float = 2.0e-2,
        hidden_width: int = 24,
        hidden_depth: int = 2,
        collateral_fraction: float = 0.0,
        jump_max_events: int = 8,
        linear_limit_tolerance: float = 5.0e-2,
        sampling_mode: DeepBSDESamplingMode = "fixed",
    ) -> None:
        driver = parse(driver_route, XVABSDEDriverRoute, "driver_route")
        solver = parse(solver_route, XVABSDESolverRoute, "solver_route")
        funding = parse(funding_mode, XVAFundingMode, "funding_mode")
        sampling = parse(sampling_mode, DeepBSDESamplingMode, "sampling_mode")
        steps = _positive_int(time_steps, "time_steps", minimum=2)
        train_n = _positive_int(training_paths, "training_paths", minimum=8)
        val_n = _positive_int(validation_paths, "validation_paths", minimum=8)
        iters = _positive_int(num_iter, "num_iter", minimum=1)
        lr = _finite_float(learning_rate, "learning_rate", minimum=0.0, strict=True)
        width = _positive_int(hidden_width, "hidden_width", minimum=4)
        depth = _positive_int(hidden_depth, "hidden_depth", minimum=1)
        collateral = _finite_float(
            collateral_fraction, "collateral_fraction", minimum=0.0
        )
        if collateral > 1.0:
            raise ValueError("collateral_fraction must lie in [0, 1].")
        jump_cap = _positive_int(jump_max_events, "jump_max_events", minimum=1)
        lin_tol = _finite_float(
            linear_limit_tolerance, "linear_limit_tolerance", minimum=0.0
        )
        self.driver_route = driver
        self.solver_route = solver
        self.funding_mode = funding
        self.time_steps = steps
        self.training_paths = train_n
        self.validation_paths = val_n
        self.num_iter = iters
        self.learning_rate = lr
        self.hidden_width = width
        self.hidden_depth = depth
        self.collateral_fraction = collateral
        self.jump_max_events = jump_cap
        self.linear_limit_tolerance = lin_tol
        self.sampling_mode = sampling
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finance-nonlinear-xva-bsde-plan",
                "driver_route": driver,
                "solver_route": solver,
                "funding_mode": funding,
                "time_steps": steps,
                "training_paths": train_n,
                "validation_paths": val_n,
                "num_iter": iters,
                "learning_rate": lr,
                "hidden_width": width,
                "hidden_depth": depth,
                "collateral_fraction": collateral,
                "jump_max_events": jump_cap,
                "linear_limit_tolerance": lin_tol,
                "sampling_mode": sampling,
            }
        )


@final
class NonlinearXVABSDEResult(StrictModule):
    """Candidate-only nonlinear XVA BSDE value, control gradient, and audit evidence."""

    initial_value: Array
    initial_control: Array
    linear_limit_reference: Array
    xva_adjustment: Array
    linear_limit_active: bool = eqx.field(static=True)
    linear_limit_validation_error: Array | None
    terminal_rmse: Array
    terminal_bias: Array
    control_rms: Array
    valid_fraction: Array
    converged: Array
    deep_bsde_result: DeepBSDEResult | None
    deep_splitting_result: DeepSplittingResult | None
    jump_evaluation: JumpBSDEEvaluation | None
    jump_diagnostics: JumpBSDEDiagnostics | None
    mean_field_id: str | None = eqx.field(static=True)
    mean_field_terminal_mean: Array | None
    pricing_law_id: str = eqx.field(static=True)
    closeout_convention_id: str = eqx.field(static=True)
    plan: NonlinearXVABSDEPlan
    candidate_only: bool = eqx.field(static=True, default=True)
    live_trading: bool = eqx.field(static=True, default=False)


@final
class _ScaledMLPField(StrictModule):
    """Smooth trainable space-time MLP wrapped in DomainFunction for BSDE solvers."""

    weights: tuple[Array, ...] = parameter_field()
    biases: tuple[Array, ...] = parameter_field()
    maturity: Array = fixed_field()
    state_center: Array = fixed_field()
    state_scale: Array = fixed_field()
    output_scale: Array = fixed_field()
    output_offset: Array = fixed_field()
    output_shape: tuple[int, ...] = eqx.field(static=True)

    def __init__(
        self,
        key: PRNGKey,
        state_dim: int,
        output_shape: tuple[int, ...],
        width: int,
        depth: int,
        *,
        maturity: Array,
        state_center: Array,
        state_scale: Array,
        output_scale: Array,
        output_offset: Array,
    ) -> None:
        out_size = 1
        for dim_size in output_shape:
            out_size *= dim_size
        dims = [state_dim + 1] + [width] * depth + [out_size]
        keys = jr.split(key, len(dims) - 1)
        weights: list[Array] = []
        biases: list[Array] = []
        for idx, (fan_in, fan_out) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
            scale = (
                0.05 / np.sqrt(fan_in) if idx == len(dims) - 2 else 1.0 / np.sqrt(fan_in)
            )
            w = scale * jr.normal(keys[idx], (fan_out, fan_in), dtype=jnp.float64)
            b = jnp.zeros((fan_out,), dtype=jnp.float64)
            weights.append(w)
            biases.append(b)
        self.weights = tuple(weights)
        self.biases = tuple(biases)
        self.maturity = maturity
        self.state_center = state_center
        self.state_scale = state_scale
        self.output_scale = output_scale
        self.output_offset = output_offset
        self.output_shape = output_shape

    def __call__(self, time: Array, state: Array, *, key: PRNGKey | None = None) -> Array:
        del key
        t_norm = 2.0 * (time / self.maturity) - 1.0
        x_norm = (state - self.state_center) / self.state_scale
        h = jnp.concatenate((t_norm.reshape((1,)), x_norm.reshape((-1,))), axis=0)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1], strict=True):
            h = jnp.tanh(weight @ h + bias)
        raw = self.weights[-1] @ h + self.biases[-1]
        return raw.reshape(self.output_shape) * self.output_scale + self.output_offset


@final
class _PiecewiseQuadraticValue(StrictModule):
    """Lightweight slice-wise quadratic projection of Deep-BSDE rollout values."""

    times: Array
    coefficients: Array
    state_center: Array
    state_scale: Array

    def __call__(self, time: Array, state: Array) -> Array:
        t = jnp.asarray(time, dtype=jnp.float64)
        x = (jnp.asarray(state, dtype=jnp.float64) - self.state_center) / self.state_scale
        features = jnp.concatenate((jnp.ones((1,), dtype=jnp.float64), x, x**2), axis=0)
        upper = jnp.clip(
            jnp.searchsorted(self.times, t, side="right"), 1, self.times.shape[0] - 1
        )
        lower = upper - 1
        alpha = jnp.clip(
            (t - self.times[lower]) / (self.times[upper] - self.times[lower]), 0.0, 1.0
        )
        coeff = (1.0 - alpha) * self.coefficients[lower] + alpha * self.coefficients[
            upper
        ]
        return jnp.asarray([jnp.dot(features, coeff)], dtype=jnp.float64)


def _fit_rollout_value_field(
    times: Array,
    states: Array,
    values: Array,
    state_center: Array,
    state_scale: Array,
    /,
) -> _PiecewiseQuadraticValue:
    norm_x = (states - state_center[None, None, :]) / state_scale[None, None, :]
    ones = jnp.ones((states.shape[0], states.shape[1], 1), dtype=jnp.float64)
    design_all = jnp.concatenate((ones, norm_x, norm_x**2), axis=-1)
    feat_dim = design_all.shape[-1]
    ridge = 1.0e-6 * jnp.eye(feat_dim, dtype=jnp.float64)

    def fit_slice(design: Array, target: Array) -> Array:
        gram = design.T @ design + ridge
        rhs = design.T @ target
        return solve(LinearSystem(DenseLinearOperator(gram)), rhs).value

    coeffs = jax.vmap(fit_slice)(
        jnp.moveaxis(design_all, 1, 0),
        jnp.moveaxis(values[..., 0], 1, 0),
    )
    return _PiecewiseQuadraticValue(times, coeffs, state_center, state_scale)


def _validate_xva_parameters(
    spots: ArrayLike,
    maturity: ArrayLike,
    volatilities: ArrayLike,
    rate_lending: ArrayLike,
    rate_borrowing: ArrayLike | None,
    dividend_yields: ArrayLike | None,
    correlation: ArrayLike | None,
    collateral_rate: ArrayLike | None,
    counterparty_intensity: ArrayLike,
    counterparty_recovery: ArrayLike,
    own_intensity: ArrayLike,
    own_recovery: ArrayLike,
    jump_intensity: ArrayLike,
    wrong_way_sensitivity: ArrayLike,
    mean_field_feedback: ArrayLike,
    /,
) -> dict[str, Array]:
    spots_ = jnp.asarray(spots, dtype=jnp.float64)
    vols_ = jnp.asarray(volatilities, dtype=jnp.float64)
    if spots_.ndim != 1 or spots_.shape[0] < 1:
        raise ValueError("spots must be a nonempty 1D vector.")
    dim = spots_.shape[0]
    if vols_.shape != (dim,):
        raise ValueError(f"volatilities must have shape {(dim,)}; got {vols_.shape}.")
    divs_ = (
        jnp.zeros((dim,), dtype=jnp.float64)
        if dividend_yields is None
        else jnp.asarray(dividend_yields, dtype=jnp.float64)
    )
    if divs_.shape != (dim,):
        raise ValueError(f"dividend_yields must have shape {(dim,)}; got {divs_.shape}.")
    corr_ = (
        jnp.eye(dim, dtype=jnp.float64)
        if correlation is None
        else jnp.asarray(correlation, dtype=jnp.float64)
    )
    if corr_.shape != (dim, dim):
        raise ValueError(f"correlation must have shape {(dim, dim)}; got {corr_.shape}.")
    corr_factor = gaussian_factor_from_covariance(corr_, hermitian_tolerance=1.0e-10)
    diag_ok = jnp.allclose(
        jnp.diag(corr_), jnp.ones((dim,), dtype=jnp.float64), atol=1.0e-10
    )

    scalars = {
        "maturity": jnp.asarray(maturity, dtype=jnp.float64),
        "rate_lending": jnp.asarray(rate_lending, dtype=jnp.float64),
        "rate_borrowing": jnp.asarray(
            rate_lending if rate_borrowing is None else rate_borrowing,
            dtype=jnp.float64,
        ),
        "collateral_rate": jnp.asarray(
            rate_lending if collateral_rate is None else collateral_rate,
            dtype=jnp.float64,
        ),
        "counterparty_intensity": jnp.asarray(counterparty_intensity, dtype=jnp.float64),
        "counterparty_recovery": jnp.asarray(counterparty_recovery, dtype=jnp.float64),
        "own_intensity": jnp.asarray(own_intensity, dtype=jnp.float64),
        "own_recovery": jnp.asarray(own_recovery, dtype=jnp.float64),
        "jump_intensity": jnp.asarray(jump_intensity, dtype=jnp.float64),
        "wrong_way_sensitivity": jnp.asarray(wrong_way_sensitivity, dtype=jnp.float64),
        "mean_field_feedback": jnp.asarray(mean_field_feedback, dtype=jnp.float64),
    }
    for name, value in scalars.items():
        if value.shape != ():
            raise ValueError(f"{name} must be scalar.")
    invalid = (
        jnp.any(~jnp.isfinite(spots_))
        | jnp.any(spots_ <= 0.0)
        | jnp.any(~jnp.isfinite(vols_))
        | jnp.any(vols_ <= 0.0)
        | jnp.any(~jnp.isfinite(divs_))
        | ~corr_factor.valid
        | (corr_factor.numerical_rank < dim)
        | ~diag_ok
        | ~jnp.isfinite(scalars["maturity"])
        | (scalars["maturity"] <= 0.0)
        | ~jnp.isfinite(scalars["rate_lending"])
        | ~jnp.isfinite(scalars["rate_borrowing"])
        | ~jnp.isfinite(scalars["collateral_rate"])
        | ~jnp.isfinite(scalars["counterparty_intensity"])
        | (scalars["counterparty_intensity"] < 0.0)
        | ~jnp.isfinite(scalars["counterparty_recovery"])
        | (scalars["counterparty_recovery"] < 0.0)
        | (scalars["counterparty_recovery"] > 1.0)
        | ~jnp.isfinite(scalars["own_intensity"])
        | (scalars["own_intensity"] < 0.0)
        | ~jnp.isfinite(scalars["own_recovery"])
        | (scalars["own_recovery"] < 0.0)
        | (scalars["own_recovery"] > 1.0)
        | ~jnp.isfinite(scalars["jump_intensity"])
        | (scalars["jump_intensity"] < 0.0)
        | ~jnp.isfinite(scalars["wrong_way_sensitivity"])
        | (scalars["wrong_way_sensitivity"] < 0.0)
        | ~jnp.isfinite(scalars["mean_field_feedback"])
        | (scalars["mean_field_feedback"] < 0.0)
    )
    spots_ = eqx.error_if(
        spots_,
        invalid,
        "Nonlinear XVA BSDE parameters failed admissibility validation.",
    )
    rel_diffusion = vols_[:, None] * corr_factor.factor
    hedge_solve = solve(
        LinearSystem(DenseLinearOperator(rel_diffusion)),
        jnp.ones((dim,), dtype=jnp.float64),
    )
    hedge_weights = eqx.error_if(
        hedge_solve.value,
        ~hedge_solve.successful | jnp.any(~jnp.isfinite(hedge_solve.value)),
        "Failed to invert relative volatility matrix for Bergman funding driver.",
    )
    return {
        **scalars,
        "spots": spots_,
        "volatilities": vols_,
        "dividend_yields": divs_,
        "corr_factor": corr_factor.factor,
        "rel_diffusion": rel_diffusion,
        "hedge_weights": hedge_weights,
    }


def _simulate_xva_paths(
    params: dict[str, Array],
    times: Array,
    num_paths: int,
    key: PRNGKey,
    /,
    *,
    process_id: str,
    path_id: str,
    include_jumps: bool,
    jump_process_id: str,
    jump_max_events: int,
    payoff_fn: Callable[[Array], Array],
    payoff_scale: Array,
) -> BSDEPathBatch:
    spots = params["spots"]
    vols = params["volatilities"]
    divs = params["dividend_yields"]
    rate_l = params["rate_lending"]
    corr_factor = params["corr_factor"]
    dim = spots.shape[0]
    dt = jnp.diff(times)
    wiener_key, jump_key = jr.split(key)
    wiener = WienerRealization(
        wiener_key,
        (dim,),
        support=(float(times[0]), float(times[-1])),
        sample_shape=(num_paths,),
        tolerance=min(1.0e-3, 0.25 * float(jnp.min(dt))),
        noise_id=process_id,
        label=path_id,
    )
    dw = wiener.increments(times[:-1], times[1:])
    drift_rate = rate_l - divs - 0.5 * vols**2
    init_batch = jnp.broadcast_to(spots[None, :], (num_paths, dim))

    def step(state_batch: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
        dt_k, dw_k = inputs
        correlated = dw_k @ corr_factor.T
        next_batch = state_batch * jnp.exp(
            drift_rate[None, :] * dt_k + vols[None, :] * correlated
        )
        return next_batch, next_batch

    _, future = jax.lax.scan(step, init_batch, (dt, jnp.moveaxis(dw, 1, 0)))
    states = jnp.concatenate((init_batch[:, None, :], jnp.moveaxis(future, 0, 1)), axis=1)

    if not include_jumps:
        return BSDEPathBatch(
            times,
            states,
            dw,
            sample_shape=(num_paths,),
            state_shape=(dim,),
            noise_shape=(dim,),
            path_id=path_id,
            process_id=process_id,
            realization=wiener,
        )

    poisson = PoissonClockRealization(
        jump_key,
        1,
        support=(float(times[0]), float(times[-1])),
        max_events_per_channel=jump_max_events,
        sample_shape=(num_paths,),
        process_id=jump_process_id,
        label="default",
    )
    lam0 = params["jump_intensity"]
    wwr = params["wrong_way_sensitivity"]
    left_payoffs = jax.vmap(jax.vmap(payoff_fn))(states[:, :-1, :])
    intensities = lam0 * (1.0 + wwr * jnp.maximum(left_payoffs, 0.0) / payoff_scale)
    hazard_inc = intensities * dt[None, :]
    cum_hazard = jnp.concatenate(
        (jnp.zeros((num_paths, 1), dtype=jnp.float64), jnp.cumsum(hazard_inc, axis=1)),
        axis=1,
    )
    thresholds = poisson.thresholds[:, 0, :]
    total_hazard = cum_hazard[:, -1:]
    valid_events = (total_hazard > 0.0) & (thresholds < total_hazard)
    overflow = (total_hazard[:, 0] > 0.0) & (thresholds[:, -1] < total_hazard[:, 0])
    status = jnp.where(overflow, JUMP_MAX_EVENTS, JUMP_SUCCESS).astype(jnp.int32)

    def invert_path(th: Array, ch: Array, path_states: Array) -> tuple[Array, Array]:
        safe_ch = ch + 1.0e-15 * jnp.arange(ch.shape[0], dtype=jnp.float64)
        ev_times = linear_interpolate(safe_ch, times, th, bounds="clip").values
        ev_states = linear_interpolate(
            times, path_states, ev_times, axis=0, bounds="clip"
        ).values
        return ev_times, ev_states

    event_times, pre_states = jax.vmap(invert_path)(thresholds, cum_hazard, states)
    events = JumpEventBatch(
        event_times,
        jnp.zeros((num_paths, jump_max_events), dtype=jnp.int32),
        jnp.ones((num_paths, jump_max_events), dtype=jnp.float64),
        valid_events,
        status,
        state_shape=(dim,),
        pre_states=pre_states,
        post_states=pre_states,
    )
    composite = CompositeStochasticRealization({"wiener": wiener, "default": poisson})
    return BSDEPathBatch(
        times,
        states,
        dw,
        sample_shape=(num_paths,),
        state_shape=(dim,),
        noise_shape=(dim,),
        path_id=path_id,
        process_id=process_id,
        realization=composite,
        jump_events={"default": events},
    )


def _xva_driver_term(
    plan: NonlinearXVABSDEPlan,
    params: dict[str, Array],
    payoff_fn: Callable[[Array], Array],
    payoff_scale: Array,
    state: Array,
    value: Array,
    control: Array,
    extra_spread: Array,
    /,
    *,
    include_jump_charge: bool = True,
) -> Array:
    y = value[0]
    z = control[0]
    r_l = params["rate_lending"]
    r_b = params["rate_borrowing"] + extra_spread
    r_c = params["collateral_rate"]
    uncoll = 1.0 - plan.collateral_fraction
    match plan.funding_mode:
        case "bergman":
            hedge_notional = jnp.dot(params["hedge_weights"], z)
            funding = -r_l * y + (r_b - r_l) * jnp.maximum(hedge_notional - y, 0.0)
        case "fva_asymmetric":
            # Piterbarg / Burgard-Kjaer funding driver: collateral accrues at r_c,
            # uncollateralized asset borrows at r_b, uncollateralized liability lends at r_l.
            funding = (
                -r_l * y
                - (r_c - r_l) * plan.collateral_fraction * y
                - (r_b - r_l) * uncoll * jnp.maximum(y, 0.0)
            )
        case _:
            assert_never(plan.funding_mode)
    lgd_c = 1.0 - params["counterparty_recovery"]
    lgd_b = 1.0 - params["own_recovery"]
    credit = -params["counterparty_intensity"] * lgd_c * uncoll * jnp.maximum(
        y, 0.0
    ) + params["own_intensity"] * lgd_b * uncoll * jnp.maximum(-y, 0.0)
    jump_charge = jnp.asarray(0.0, dtype=jnp.float64)
    if include_jump_charge and plan.driver_route == "jump_to_default":
        exposure = jnp.maximum(payoff_fn(state), 0.0) / payoff_scale
        lam_j = params["jump_intensity"] * (
            1.0 + params["wrong_way_sensitivity"] * exposure
        )
        jump_charge = -lam_j * lgd_c * uncoll * jnp.maximum(y, 0.0)
    return jnp.asarray([funding + credit + jump_charge], dtype=jnp.float64)


def _build_xva_bsde_problem(
    plan: NonlinearXVABSDEPlan,
    params: dict[str, Array],
    payoff_scalar: Callable[[Array], Array],
    payoff_scale: Array,
    forward_sampler: Callable[[PRNGKey], BSDEPathBatch],
    train_paths: BSDEPathBatch,
    problem_id: str,
    process_id: str,
    /,
) -> tuple[BSDEProblem, str | None, Array | None]:
    rate_l = params["rate_lending"]
    divs_ = params["dividend_yields"]
    rel_diff = params["rel_diffusion"]
    maturity_ = params["maturity"]
    dim = params["spots"].shape[0]

    def drift_fn(_time: Array, state: Array, _args: Any) -> Array:
        return (rate_l - divs_) * state

    def diffusion_fn(_time: Array, state: Array, _args: Any) -> Array:
        return state[:, None] * rel_diff

    def terminal_fn(state: Array, _args: Any) -> Array:
        return jnp.asarray([payoff_scalar(state)], dtype=jnp.float64)

    match plan.driver_route:
        case "brownian" | "jump_to_default":

            def generator_fn(
                _time: Array, state: Array, value: Array, control: Array, _args: Any
            ) -> Array:
                return _xva_driver_term(
                    plan,
                    params,
                    payoff_scalar,
                    payoff_scale,
                    state,
                    value,
                    control,
                    jnp.asarray(0.0, dtype=jnp.float64),
                )

            problem = BSDEProblem(
                forward_sampler,
                drift_fn,
                diffusion_fn,
                generator_fn,
                terminal_fn,
                state_shape=(dim,),
                noise_shape=(dim,),
                output_shape=(1,),
                problem_id=problem_id,
                process_id=process_id,
            )
            return problem, None, None
        case "mean_field":
            empirical_mf = EmpiricalMeanField.from_paths(
                train_paths, mean_field_id=f"xva-mf:{plan.plan_id}"
            )
            mf_terminal_mean = empirical_mf.snapshot(maturity_).mean

            def mf_drift(
                time: Array, state: Array, _law: MeanFieldSnapshot, args: Any
            ) -> Array:
                return drift_fn(time, state, args)

            def mf_diffusion(
                time: Array, state: Array, _law: MeanFieldSnapshot, args: Any
            ) -> Array:
                return diffusion_fn(time, state, args)

            def mf_generator(
                _time: Array,
                state: Array,
                law: MeanFieldSnapshot,
                value: Array,
                control: Array,
                _args: Any,
            ) -> Array:
                systemic = (
                    law.expectation(lambda s: jnp.maximum(payoff_scalar(s), 0.0))
                    / payoff_scale
                )
                extra_spread = params["mean_field_feedback"] * systemic
                return _xva_driver_term(
                    plan,
                    params,
                    payoff_scalar,
                    payoff_scale,
                    state,
                    value,
                    control,
                    extra_spread,
                )

            def mf_terminal(state: Array, _law: MeanFieldSnapshot, args: Any) -> Array:
                return terminal_fn(state, args)

            mf_problem = MeanFieldBSDEProblem(
                forward_sampler,
                empirical_mf,
                mf_drift,
                mf_diffusion,
                mf_generator,
                mf_terminal,
                state_shape=(dim,),
                noise_shape=(dim,),
                output_shape=(1,),
                problem_id=problem_id,
                process_id=process_id,
            )
            return (
                mf_problem.as_bsde_problem(),
                empirical_mf.mean_field_id,
                mf_terminal_mean,
            )
        case _:
            assert_never(plan.driver_route)


def _run_xva_solver(
    plan: NonlinearXVABSDEPlan,
    bsde_problem: BSDEProblem,
    times: Array,
    train_paths: BSDEPathBatch,
    val_paths: BSDEPathBatch,
    spots: Array,
    maturity: Array,
    state_scale: Array,
    value_scale: Array,
    control_scale: Array,
    init_guess: Array,
    net_key: PRNGKey,
    solve_key: PRNGKey,
    eval_key: PRNGKey,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    DeepBSDEResult | None,
    DeepSplittingResult | None,
    Callable[[Array, Array], Array],
    Callable[[Array, Array], Array],
]:
    dim = spots.shape[0]
    space_time = Interval1d(0.0, 1.0) @ TimeInterval(0.0, float(maturity))
    seed_int = int(np.asarray(jr.key_data(solve_key))[0]) & 0x7FFFFFFF
    match plan.solver_route:
        case "deep_bsde":
            control_field = _ScaledMLPField(
                net_key,
                dim,
                (1, dim),
                plan.hidden_width,
                plan.hidden_depth,
                maturity=maturity,
                state_center=spots,
                state_scale=state_scale,
                output_scale=control_scale,
                output_offset=jnp.zeros((1, dim), dtype=jnp.float64),
            )
            solver = FunctionalSolver(
                functions={
                    "initial": space_time.Parameter(
                        jnp.asarray([init_guess], dtype=jnp.float64)
                    ),
                    "control": DomainFunction(
                        domain=space_time, deps=("t", "x"), func=control_field
                    ),
                },
                terms=(),
            )
            deep_bsde_res = solve_deep_bsde(
                solver,
                bsde_problem,
                initial_value_name="initial",
                control_name="control",
                num_iter=plan.num_iter,
                optim=adam(plan.learning_rate),
                sampling_mode=plan.sampling_mode,
                fixed_paths=train_paths if plan.sampling_mode == "fixed" else None,
                validation_paths=val_paths,
                seed=seed_int,
                jit=True,
                keep_best=True,
                log_every=0,
            )
            trained_fns = deep_bsde_res.solver.ansatz_functions()
            initial_value = deep_bsde_res.diagnostics.initial_mean[0]
            initial_control = jnp.asarray(
                trained_fns["control"].func(times[0], spots, key=eval_key),
                dtype=jnp.float64,
            )[0]
            terminal_rmse = deep_bsde_res.diagnostics.terminal_rmse
            terminal_bias = deep_bsde_res.diagnostics.terminal_bias[0]
            control_rms = deep_bsde_res.diagnostics.control_rms
            valid_fraction = deep_bsde_res.diagnostics.valid_fraction
            base_converged = deep_bsde_res.diagnostics.finite & (valid_fraction > 0.0)
            value_predictor: Callable[[Array, Array], Array] = _fit_rollout_value_field(
                times,
                val_paths.states,
                deep_bsde_res.rollout.values,
                spots,
                state_scale,
            )
            control_fn = trained_fns["control"]

            def _deep_control(time: Array, state: Array) -> Array:
                return jnp.asarray(
                    control_fn.func(time, state, key=eval_key), dtype=jnp.float64
                )

            return (
                initial_value,
                initial_control,
                terminal_rmse,
                terminal_bias,
                control_rms,
                valid_fraction,
                base_converged,
                deep_bsde_res,
                None,
                value_predictor,
                _deep_control,
            )
        case "deep_splitting":
            value_field = _ScaledMLPField(
                net_key,
                dim,
                (1,),
                plan.hidden_width,
                plan.hidden_depth,
                maturity=maturity,
                state_center=spots,
                state_scale=state_scale,
                output_scale=value_scale,
                output_offset=jnp.asarray([init_guess], dtype=jnp.float64),
            )
            solver = FunctionalSolver(
                functions={
                    "value": DomainFunction(
                        domain=space_time, deps=("t", "x"), func=value_field
                    ),
                },
                terms=(),
            )
            deep_split_res = solve_deep_splitting(
                solver,
                bsde_problem,
                value_name="value",
                inner_num_iter=max(10, plan.num_iter // plan.time_steps),
                time_grid=times,
                optim=adam(plan.learning_rate),
                sampling_mode=plan.sampling_mode,
                fixed_paths=train_paths if plan.sampling_mode == "fixed" else None,
                validation_paths=val_paths,
                warm_start=True,
                interpolation="linear",
                seed=seed_int,
                jit=True,
                keep_best=True,
                log_every=0,
            )
            solution = deep_split_res.solution
            initial_value = solution.at_node(0, spots, key=eval_key)[0]
            initial_control = solution.control(times[0], spots, key=eval_key)[0]
            terminal_rmse = jnp.max(deep_split_res.diagnostics.one_step_rmse)
            terminal_bias = jnp.asarray(0.0, dtype=jnp.float64)
            control_rms = jnp.sqrt(jnp.mean(initial_control**2))
            valid_fraction = jnp.min(deep_split_res.diagnostics.valid_fraction)
            base_converged = jnp.all(deep_split_res.diagnostics.finite) & (
                valid_fraction > 0.0
            )

            def _split_control(time: Array, state: Array) -> Array:
                return solution.control(time, state, key=eval_key)

            return (
                initial_value,
                initial_control,
                terminal_rmse,
                terminal_bias,
                control_rms,
                valid_fraction,
                base_converged,
                None,
                deep_split_res,
                solution,
                _split_control,
            )
        case _:
            assert_never(plan.solver_route)


def _evaluate_xva_jump_audit(
    plan: NonlinearXVABSDEPlan,
    params: dict[str, Array],
    bsde_problem: BSDEProblem,
    val_paths: BSDEPathBatch,
    payoff_scalar: Callable[[Array], Array],
    payoff_scale: Array,
    value_predictor: Callable[[Array, Array], Array],
    control_predictor: Callable[[Array, Array], Array],
    jump_process_id: str,
    problem_id: str,
    eval_key: PRNGKey,
    /,
) -> tuple[JumpBSDEEvaluation, JumpBSDEDiagnostics]:
    lgd_c = 1.0 - params["counterparty_recovery"]
    uncoll = 1.0 - plan.collateral_fraction

    def jump_control_fn(
        _label: str,
        time: Array,
        state: Array,
        _channel: Array,
        _mark: Array,
        _args: Any,
        *,
        key: PRNGKey,
    ) -> Array:
        del key
        val = value_predictor(time, state)[0]
        return jnp.asarray([-lgd_c * uncoll * jnp.maximum(val, 0.0)], dtype=jnp.float64)

    def compensator_rate_fn(
        label: str,
        time: Array,
        state: Array,
        j_ctrl: Callable[..., Array],
        args: Any,
    ) -> Array:
        exposure = jnp.maximum(payoff_scalar(state), 0.0) / payoff_scale
        lam_j = params["jump_intensity"] * (
            1.0 + params["wrong_way_sensitivity"] * exposure
        )
        jump_size = j_ctrl(
            label,
            time,
            state,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(1.0, dtype=jnp.float64),
            args,
            key=eval_key,
        )
        return lam_j * jump_size

    def audit_generator_fn(
        _time: Array, state: Array, value: Array, control: Array, _args: Any
    ) -> Array:
        # Exclude jump_charge from the base BSDE generator because evaluate_jump_bsde
        # adds the jump compensator term directly via compensator_rate_fn.
        return _xva_driver_term(
            plan,
            params,
            payoff_scalar,
            payoff_scale,
            state,
            value,
            control,
            jnp.asarray(0.0, dtype=jnp.float64),
            include_jump_charge=False,
        )

    audit_base_problem = BSDEProblem(
        bsde_problem.forward_sampler,
        bsde_problem.drift,
        bsde_problem.diffusion,
        audit_generator_fn,
        bsde_problem.terminal,
        state_shape=bsde_problem.state_shape,
        noise_shape=bsde_problem.noise_shape,
        output_shape=bsde_problem.output_shape,
        problem_id=f"jump-base-{problem_id}",
        process_id=bsde_problem.process_id,
    )
    jump_problem = JumpBSDEProblem(
        audit_base_problem,
        compensator_rate_fn,
        {"default": jump_process_id},
        problem_id=f"jump-{problem_id}",
    )
    jump_eval = evaluate_jump_bsde(
        jump_problem,
        val_paths,
        value_predictor,
        jump_control_fn,
        control_predictor=control_predictor,
        control_mode="explicit",
        quadrature="left",
        key=eval_key,
    )
    return jump_eval, jump_bsde_diagnostics(jump_eval)


def _is_xva_linear_limit(plan: NonlinearXVABSDEPlan, params: dict[str, Array], /) -> bool:
    rate_l = float(np.asarray(params["rate_lending"]))
    rate_b = float(np.asarray(params["rate_borrowing"]))
    rate_c = float(np.asarray(params["collateral_rate"]))
    zero_credit = (
        float(np.asarray(params["counterparty_intensity"])) == 0.0
        and float(np.asarray(params["own_intensity"])) == 0.0
    )
    zero_jump = (
        plan.driver_route != "jump_to_default"
        or float(np.asarray(params["jump_intensity"])) == 0.0
    )
    zero_mf = (
        plan.driver_route != "mean_field"
        or float(np.asarray(params["mean_field_feedback"])) == 0.0
    )
    return bool(
        np.isclose(rate_b, rate_l, atol=1.0e-12)
        and np.isclose(rate_c, rate_l, atol=1.0e-12)
        and zero_credit
        and zero_jump
        and zero_mf
    )


def _prepare_xva_problem_and_paths(
    plan: NonlinearXVABSDEPlan,
    params: dict[str, Array],
    payoff_scalar: Callable[[Array], Array],
    analytic_linear_reference: ArrayLike | None,
    train_key: PRNGKey,
    val_key: PRNGKey,
    /,
) -> tuple[
    Array,
    Array,
    BSDEPathBatch,
    BSDEPathBatch,
    BSDEProblem,
    str | None,
    Array | None,
    Array,
    Array,
    Array,
    Array,
    Array,
    str,
    str,
]:
    spots_ = params["spots"]
    vols_ = params["volatilities"]
    maturity_ = params["maturity"]
    rate_l = params["rate_lending"]
    times = jnp.linspace(0.0, maturity_, plan.time_steps + 1, dtype=jnp.float64)
    payoff_scale = jnp.maximum(jnp.mean(spots_), 1.0)
    process_id = f"xva-bsde-wiener:{plan.plan_id}"
    jump_process_id = f"xva-bsde-default:{plan.plan_id}"
    problem_id = f"xva-bsde-problem:{plan.plan_id}"
    include_jumps = plan.driver_route == "jump_to_default"

    train_paths = _simulate_xva_paths(
        params,
        times,
        plan.training_paths,
        train_key,
        process_id=process_id,
        path_id=f"xva-train:{plan.plan_id}",
        include_jumps=include_jumps,
        jump_process_id=jump_process_id,
        jump_max_events=plan.jump_max_events,
        payoff_fn=payoff_scalar,
        payoff_scale=payoff_scale,
    )
    val_paths = _simulate_xva_paths(
        params,
        times,
        plan.validation_paths,
        val_key,
        process_id=process_id,
        path_id=f"xva-val:{plan.plan_id}",
        include_jumps=include_jumps,
        jump_process_id=jump_process_id,
        jump_max_events=plan.jump_max_events,
        payoff_fn=payoff_scalar,
        payoff_scale=payoff_scale,
    )

    def forward_sampler(sample_key: PRNGKey) -> BSDEPathBatch:
        return _simulate_xva_paths(
            params,
            times,
            plan.training_paths,
            sample_key,
            process_id=process_id,
            path_id=f"xva-resample:{plan.plan_id}",
            include_jumps=include_jumps,
            jump_process_id=jump_process_id,
            jump_max_events=plan.jump_max_events,
            payoff_fn=payoff_scalar,
            payoff_scale=payoff_scale,
        )

    bsde_problem, mean_field_id, mean_field_terminal_mean = _build_xva_bsde_problem(
        plan,
        params,
        payoff_scalar,
        payoff_scale,
        forward_sampler,
        train_paths,
        problem_id,
        process_id,
    )
    train_terminal = jax.vmap(payoff_scalar)(train_paths.states[:, -1, :])
    init_guess = jnp.exp(-rate_l * maturity_) * jnp.mean(train_terminal)
    val_terminal = jax.vmap(payoff_scalar)(val_paths.states[:, -1, :])
    mc_linear_ref = jnp.exp(-rate_l * maturity_) * jnp.mean(val_terminal)
    linear_ref = (
        mc_linear_ref
        if analytic_linear_reference is None
        else jnp.asarray(analytic_linear_reference, dtype=jnp.float64).reshape(())
    )
    state_scale = jnp.maximum(spots_ * vols_ * jnp.sqrt(maturity_), 1.0e-3)
    value_scale = jnp.maximum(jnp.std(train_terminal), jnp.abs(init_guess) + 1.0)
    control_scale = jnp.maximum(value_scale * jnp.mean(vols_), 1.0e-2)
    return (
        times,
        payoff_scale,
        train_paths,
        val_paths,
        bsde_problem,
        mean_field_id,
        mean_field_terminal_mean,
        init_guess,
        linear_ref,
        state_scale,
        value_scale,
        control_scale,
        jump_process_id,
        problem_id,
    )


def _assemble_xva_bsde_result(
    plan: NonlinearXVABSDEPlan,
    pricing_law: PricingLaw,
    closeout_id: str,
    params: dict[str, Array],
    linear_ref: Array,
    solver_output: tuple[
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        DeepBSDEResult | None,
        DeepSplittingResult | None,
    ],
    jump_audit: tuple[JumpBSDEEvaluation | None, JumpBSDEDiagnostics | None],
    mean_field_meta: tuple[str | None, Array | None],
) -> NonlinearXVABSDEResult:
    (
        initial_value,
        initial_control,
        terminal_rmse,
        terminal_bias,
        control_rms,
        valid_fraction,
        base_converged,
        deep_bsde_res,
        deep_split_res,
    ) = solver_output
    jump_eval, jump_diag = jump_audit
    mean_field_id, mean_field_terminal_mean = mean_field_meta
    linear_limit_active = _is_xva_linear_limit(plan, params)
    xva_adjustment = initial_value - linear_ref
    linear_error = jnp.abs(initial_value - linear_ref) if linear_limit_active else None
    linear_ok = (
        jnp.asarray(True, dtype=jnp.bool_)
        if linear_error is None
        else (
            linear_error
            <= plan.linear_limit_tolerance * jnp.maximum(jnp.abs(linear_ref), 1.0)
        )
    )
    jump_ok = jnp.asarray(
        True if jump_diag is None else jump_diag.passed, dtype=jnp.bool_
    )
    converged = (
        base_converged
        & jump_ok
        & linear_ok
        & jnp.isfinite(initial_value)
        & jnp.all(jnp.isfinite(initial_control))
    )
    return NonlinearXVABSDEResult(
        initial_value=initial_value,
        initial_control=initial_control,
        linear_limit_reference=linear_ref,
        xva_adjustment=xva_adjustment,
        linear_limit_active=linear_limit_active,
        linear_limit_validation_error=linear_error,
        terminal_rmse=terminal_rmse,
        terminal_bias=terminal_bias,
        control_rms=control_rms,
        valid_fraction=valid_fraction,
        converged=converged,
        deep_bsde_result=deep_bsde_res,
        deep_splitting_result=deep_split_res,
        jump_evaluation=jump_eval,
        jump_diagnostics=jump_diag,
        mean_field_id=mean_field_id,
        mean_field_terminal_mean=mean_field_terminal_mean,
        pricing_law_id=pricing_law.law_id,
        closeout_convention_id=closeout_id,
        plan=plan,
        candidate_only=True,
        live_trading=False,
    )


@checked
def solve_nonlinear_xva_bsde(
    plan: NonlinearXVABSDEPlan,
    pricing_law: PricingLaw,
    /,
    *,
    spots: ArrayLike,
    maturity: ArrayLike,
    volatilities: ArrayLike,
    payoff: Callable[[Array], ArrayLike],
    rate_lending: ArrayLike,
    rate_borrowing: ArrayLike | None = None,
    dividend_yields: ArrayLike | None = None,
    correlation: ArrayLike | None = None,
    collateral_rate: ArrayLike | None = None,
    counterparty_intensity: ArrayLike = 0.0,
    counterparty_recovery: ArrayLike = 0.4,
    own_intensity: ArrayLike = 0.0,
    own_recovery: ArrayLike = 0.4,
    jump_intensity: ArrayLike = 0.0,
    wrong_way_sensitivity: ArrayLike = 0.0,
    mean_field_feedback: ArrayLike = 0.0,
    analytic_linear_reference: ArrayLike | None = None,
    closeout_convention_id: str = "nonlinear-xva-closeout",
    key: PRNGKey | None = None,
) -> NonlinearXVABSDEResult:
    """Solve a nonlinear XVA / Bergman / jump-to-default / mean-field BSDE."""
    closeout_id = _identifier(closeout_convention_id, "closeout_convention_id")
    params = _validate_xva_parameters(
        spots,
        maturity,
        volatilities,
        rate_lending,
        rate_borrowing,
        dividend_yields,
        correlation,
        collateral_rate,
        counterparty_intensity,
        counterparty_recovery,
        own_intensity,
        own_recovery,
        jump_intensity,
        wrong_way_sensitivity,
        mean_field_feedback,
    )

    def payoff_scalar(state: Array) -> Array:
        return jnp.asarray(payoff(state), dtype=jnp.float64).reshape(())

    resolved_key = jr.key(0) if key is None else key
    train_key, val_key, net_key, solve_key, eval_key = jr.split(resolved_key, 5)
    (
        times,
        payoff_scale,
        train_paths,
        val_paths,
        bsde_problem,
        mean_field_id,
        mean_field_terminal_mean,
        init_guess,
        linear_ref,
        state_scale,
        value_scale,
        control_scale,
        jump_process_id,
        problem_id,
    ) = _prepare_xva_problem_and_paths(
        plan,
        params,
        payoff_scalar,
        analytic_linear_reference,
        train_key,
        val_key,
    )
    (
        initial_value,
        initial_control,
        terminal_rmse,
        terminal_bias,
        control_rms,
        valid_fraction,
        base_converged,
        deep_bsde_res,
        deep_split_res,
        value_predictor,
        control_predictor,
    ) = _run_xva_solver(
        plan,
        bsde_problem,
        times,
        train_paths,
        val_paths,
        params["spots"],
        params["maturity"],
        state_scale,
        value_scale,
        control_scale,
        init_guess,
        net_key,
        solve_key,
        eval_key,
    )
    jump_audit = (
        _evaluate_xva_jump_audit(
            plan,
            params,
            bsde_problem,
            val_paths,
            payoff_scalar,
            payoff_scale,
            value_predictor,
            control_predictor,
            jump_process_id,
            problem_id,
            eval_key,
        )
        if plan.driver_route == "jump_to_default"
        else (None, None)
    )
    return _assemble_xva_bsde_result(
        plan,
        pricing_law,
        closeout_id,
        params,
        linear_ref,
        (
            initial_value,
            initial_control,
            terminal_rmse,
            terminal_bias,
            control_rms,
            valid_fraction,
            base_converged,
            deep_bsde_res,
            deep_split_res,
        ),
        jump_audit,
        (mean_field_id, mean_field_terminal_mean),
    )


__all__ = [
    "BSDEControlMode",
    "BSDEQuadrature",
    "ExposureBSDEEvaluation",
    "ExposureBSDERoute",
    "NonlinearXVABSDEPlan",
    "NonlinearXVABSDEResult",
    "XVABSDEDriverRoute",
    "XVABSDESolverRoute",
    "XVAFundingMode",
    "evaluate_exposure_bsde",
    "solve_nonlinear_xva_bsde",
]
