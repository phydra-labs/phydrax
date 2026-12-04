#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Theta finite-difference PDE, finite-activity PIDE, and 2D ADI Heston/LSV routes."""

from __future__ import annotations

from math import isfinite
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax._interpolation import cubic_hermite_interpolate, linear_interpolate

from ..._numerics._quadrature_rules import gauss_legendre_data
from ..._strict import StrictModule
from ...linalg._tridiagonal_lines import (
    solve_tridiagonal_lines,
    TridiagonalLineSolveResult,
)
from ...typing import checked, parse
from ..contracts._options import OptionType, VanillaPayoff
from ..core._currency import Currency
from ..core._evidence import FinanceEvidenceBinding
from ..core._laws import PricingLaw
from ..models._diffusion import (
    BlackScholesModel,
    HestonModel,
    LocalStochasticVolatilityModel,
    LocalVolatilityModel,
)
from ..models._jump import KouJumpDiffusionModel, MertonJumpDiffusionModel
from ._types import ValuationEvidence, ValuationResult


type ExerciseRoute = Literal["european", "american"]
type GridKind = Literal["uniform_spot", "log_spot"]
type ExerciseSolver = Literal["projection", "penalty"]
type ADIModel = HestonModel | LocalStochasticVolatilityModel
type _ThetaCarry = tuple[Array, Array, Array, Array]
type _ADICarry = tuple[Array, Array, Array, Array, Array]
type _PenaltyCarry = tuple[Array, Array, Array, Array, Array, Array]


def _positive_int(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer at least {minimum}.")
    return value


@final
class FiniteDifferencePlan(StrictModule):
    space_steps: int = eqx.field(static=True)
    time_steps: int = eqx.field(static=True)
    theta: float = eqx.field(static=True)
    spot_minimum: float = eqx.field(static=True)
    spot_maximum: float = eqx.field(static=True)
    pivot_tolerance: float = eqx.field(static=True)
    grid_kind: GridKind = eqx.field(static=True)
    exercise_solver: ExerciseSolver = eqx.field(static=True)
    penalty_factor: float = eqx.field(static=True)
    penalty_iterations: int = eqx.field(static=True)
    rannacher_steps: int = eqx.field(static=True)
    strike_smoothing: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        space_steps: int = 400,
        time_steps: int = 400,
        theta: float = 0.5,
        spot_minimum: float = 0.0,
        spot_maximum: float,
        pivot_tolerance: float = 1.0e-13,
        grid_kind: GridKind = "uniform_spot",
        exercise_solver: ExerciseSolver = "projection",
        penalty_factor: float = 1.0e6,
        penalty_iterations: int = 8,
        rannacher_steps: int | None = None,
        strike_smoothing: bool = True,
    ) -> None:
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 4
            for value in (space_steps, time_steps)
        ):
            raise ValueError(
                "finite-difference step counts must be integers at least four."
            )
        grid_kind_ = parse(grid_kind, GridKind, "grid_kind")
        exercise_solver_ = parse(exercise_solver, ExerciseSolver, "exercise_solver")
        if not isinstance(strike_smoothing, bool):
            raise TypeError("strike_smoothing must be a boolean.")
        theta_, minimum, maximum, tolerance, penalty_ = map(
            float, (theta, spot_minimum, spot_maximum, pivot_tolerance, penalty_factor)
        )
        if not all(
            isfinite(value) for value in (theta_, minimum, maximum, tolerance, penalty_)
        ):
            raise ValueError("finite-difference scalar plan values must be finite.")
        if not 0.5 <= theta_ <= 1.0:
            raise ValueError("theta must lie in [0.5, 1].")
        if grid_kind_ == "log_spot" and minimum <= 0.0:
            raise ValueError("log_spot grid requires strictly positive spot_minimum.")
        if minimum < 0.0 or maximum <= minimum or tolerance <= 0.0 or penalty_ <= 0.0:
            raise ValueError(
                "spot bounds must be ordered/non-negative and tolerances/penalty positive."
            )
        penalty_iters = _positive_int(penalty_iterations, "penalty_iterations", 1)
        default_rannacher = 2 if theta_ < 1.0 else 0
        rannacher = (
            default_rannacher
            if rannacher_steps is None
            else _positive_int(rannacher_steps, "rannacher_steps", 0)
        )
        self.space_steps = space_steps
        self.time_steps = time_steps
        self.theta = theta_
        self.spot_minimum = minimum
        self.spot_maximum = maximum
        self.pivot_tolerance = tolerance
        self.grid_kind = grid_kind_
        self.exercise_solver = exercise_solver_
        self.penalty_factor = penalty_
        self.penalty_iterations = penalty_iters
        self.rannacher_steps = rannacher
        self.strike_smoothing = strike_smoothing


@final
class PDEProblem(StrictModule):
    model: BlackScholesModel | LocalVolatilityModel
    payoff: VanillaPayoff
    spot: Array
    maturity: Array
    rate: Array
    dividend_yield: Array
    exercise_route: ExerciseRoute = eqx.field(static=True)
    currency: Currency | None = eqx.field(static=True)
    evidence_binding: FinanceEvidenceBinding | None
    pricing_law: PricingLaw | None

    @checked
    def __init__(
        self,
        model: BlackScholesModel | LocalVolatilityModel,
        payoff: VanillaPayoff,
        spot: ArrayLike,
        maturity: ArrayLike,
        rate: ArrayLike,
        /,
        *,
        dividend_yield: ArrayLike = 0.0,
        exercise_route: ExerciseRoute = "european",
        currency: Currency | None = None,
        evidence_binding: FinanceEvidenceBinding | None = None,
        pricing_law: PricingLaw | None = None,
    ) -> None:
        exercise_route = parse(exercise_route, ExerciseRoute, "exercise_route")
        spot_, maturity_, rate_, dividend = tuple(
            jnp.asarray(value, dtype=jnp.float64)
            for value in (spot, maturity, rate, dividend_yield)
        )
        if any(value.shape != () for value in (spot_, maturity_, rate_, dividend)):
            raise ValueError("PDE market inputs must be scalar.")
        spot_ = eqx.error_if(
            spot_,
            ~jnp.isfinite(spot_)
            | (spot_ <= 0.0)
            | ~jnp.isfinite(maturity_)
            | (maturity_ <= 0.0)
            | ~jnp.isfinite(rate_)
            | ~jnp.isfinite(dividend),
            "PDE market inputs are invalid.",
        )
        self.model, self.payoff = model, payoff
        self.spot, self.maturity, self.rate, self.dividend_yield = (
            spot_,
            maturity_,
            rate_,
            dividend,
        )
        self.exercise_route, self.currency = exercise_route, currency
        self.evidence_binding, self.pricing_law = evidence_binding, pricing_law


@final
class PreparedPDE(StrictModule):
    problem: PDEProblem
    plan: FiniteDifferencePlan
    spot_grid: Array
    terminal_values: Array


@final
class PIDEPlan(StrictModule):
    finite_difference: FiniteDifferencePlan
    jump_quadrature_nodes: int = eqx.field(static=True)
    jump_truncation: float = eqx.field(static=True)

    @checked
    def __init__(
        self,
        finite_difference: FiniteDifferencePlan,
        /,
        *,
        jump_quadrature_nodes: int = 48,
        jump_truncation: float = 10.0,
    ) -> None:
        jump_nodes = _positive_int(jump_quadrature_nodes, "jump_quadrature_nodes", 8)
        truncation = float(jump_truncation)
        if not isfinite(truncation) or truncation <= 2.0:
            raise ValueError("jump_truncation must be finite and greater than two.")
        self.finite_difference = finite_difference
        self.jump_quadrature_nodes = jump_nodes
        self.jump_truncation = truncation


@final
class PIDEProblem(StrictModule):
    diffusion_problem: PDEProblem
    jump_model: MertonJumpDiffusionModel | KouJumpDiffusionModel

    @checked
    def __init__(
        self,
        diffusion_problem: PDEProblem,
        jump_model: MertonJumpDiffusionModel | KouJumpDiffusionModel,
        /,
    ) -> None:
        if not isinstance(diffusion_problem.model, BlackScholesModel):
            raise ValueError(
                "finite-activity PIDE currently requires constant diffusion."
            )
        self.diffusion_problem = diffusion_problem
        self.jump_model = jump_model


@final
class PreparedPIDE(StrictModule):
    problem: PIDEProblem
    plan: PIDEPlan
    prepared_pde: PreparedPDE
    jump_nodes: Array
    jump_weights: Array


@final
class FiniteDifferenceDiagnostics(StrictModule):
    maximum_linear_residual: Array
    minimum_pivot: Array
    all_linear_solves_successful: Array
    space_step: Array
    time_step: Array
    space_steps: int = eqx.field(static=True)
    time_steps: int = eqx.field(static=True)
    route: str = eqx.field(static=True)


@final
class ADIPlan(StrictModule):
    """Craig-Sneyd 2D ADI operator-splitting discretization plan."""

    spot_steps: int = eqx.field(static=True)
    variance_steps: int = eqx.field(static=True)
    time_steps: int = eqx.field(static=True)
    theta: float = eqx.field(static=True)
    spot_minimum: float | None = eqx.field(static=True)
    spot_maximum: float | None = eqx.field(static=True)
    variance_maximum: float | None = eqx.field(static=True)
    spot_clustering: float = eqx.field(static=True)
    variance_clustering: float = eqx.field(static=True)
    pivot_tolerance: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        spot_steps: int = 160,
        variance_steps: int = 60,
        time_steps: int = 60,
        theta: float = 0.5,
        spot_minimum: float | None = None,
        spot_maximum: float | None = None,
        variance_maximum: float | None = None,
        spot_clustering: float = 0.14,
        variance_clustering: float = 0.05,
        pivot_tolerance: float = 1.0e-13,
    ) -> None:
        s_steps = _positive_int(spot_steps, "spot_steps", 8)
        v_steps = _positive_int(variance_steps, "variance_steps", 6)
        t_steps = _positive_int(time_steps, "time_steps", 4)
        theta_, s_clust, v_clust, tol = map(
            float, (theta, spot_clustering, variance_clustering, pivot_tolerance)
        )
        if not all(isfinite(v) for v in (theta_, s_clust, v_clust, tol)):
            raise ValueError("ADI scalar plan parameters must be finite.")
        if not 0.5 <= theta_ <= 1.0:
            raise ValueError("theta must lie in [0.5, 1] for Craig-Sneyd stability.")
        if s_clust <= 0.0 or v_clust <= 0.0 or tol <= 0.0:
            raise ValueError(
                "clustering parameters and pivot_tolerance must be strictly positive."
            )
        if (spot_minimum is None) != (spot_maximum is None):
            raise ValueError("spot_minimum and spot_maximum must be specified together.")
        s_min: float | None = None
        s_max: float | None = None
        if spot_minimum is not None and spot_maximum is not None:
            s_min, s_max = float(spot_minimum), float(spot_maximum)
            if (
                not (isfinite(s_min) and isfinite(s_max))
                or s_min <= 0.0
                or s_max <= s_min
            ):
                raise ValueError("ADI spot bounds must be finite, positive, and ordered.")
        v_max: float | None = None
        if variance_maximum is not None:
            v_max = float(variance_maximum)
            if not isfinite(v_max) or v_max <= 0.0:
                raise ValueError("variance_maximum must be finite and strictly positive.")
        self.spot_steps = s_steps
        self.variance_steps = v_steps
        self.time_steps = t_steps
        self.theta = theta_
        self.spot_minimum = s_min
        self.spot_maximum = s_max
        self.variance_maximum = v_max
        self.spot_clustering = s_clust
        self.variance_clustering = v_clust
        self.pivot_tolerance = tol


@final
class HestonPDEProblem(StrictModule):
    """2D stochastic-volatility or local-stochastic-volatility backward PDE problem."""

    model: ADIModel
    payoff: VanillaPayoff
    spot: Array
    maturity: Array
    rate: Array
    dividend_yield: Array
    exercise_route: ExerciseRoute = eqx.field(static=True)
    currency: Currency | None = eqx.field(static=True)
    evidence_binding: FinanceEvidenceBinding | None
    pricing_law: PricingLaw | None

    @checked
    def __init__(
        self,
        model: ADIModel,
        payoff: VanillaPayoff,
        spot: ArrayLike,
        maturity: ArrayLike,
        rate: ArrayLike,
        /,
        *,
        dividend_yield: ArrayLike = 0.0,
        exercise_route: ExerciseRoute = "european",
        currency: Currency | None = None,
        evidence_binding: FinanceEvidenceBinding | None = None,
        pricing_law: PricingLaw | None = None,
    ) -> None:
        exercise_route = parse(exercise_route, ExerciseRoute, "exercise_route")
        spot_, maturity_, rate_, dividend = tuple(
            jnp.asarray(value, dtype=jnp.float64)
            for value in (spot, maturity, rate, dividend_yield)
        )
        if any(value.shape != () for value in (spot_, maturity_, rate_, dividend)):
            raise ValueError("HestonPDEProblem market inputs must be scalar.")
        spot_ = eqx.error_if(
            spot_,
            ~jnp.isfinite(spot_)
            | (spot_ <= 0.0)
            | ~jnp.isfinite(maturity_)
            | (maturity_ <= 0.0)
            | ~jnp.isfinite(rate_)
            | ~jnp.isfinite(dividend),
            "HestonPDEProblem market inputs are invalid.",
        )
        self.model, self.payoff = model, payoff
        self.spot, self.maturity, self.rate, self.dividend_yield = (
            spot_,
            maturity_,
            rate_,
            dividend,
        )
        self.exercise_route, self.currency = exercise_route, currency
        self.evidence_binding, self.pricing_law = evidence_binding, pricing_law


@final
class PreparedADIPDE(StrictModule):
    problem: HestonPDEProblem
    plan: ADIPlan
    log_spot_grid: Array
    spot_grid: Array
    variance_grid: Array
    terminal_values: Array


@final
class ADIDiagnostics(StrictModule):
    maximum_linear_residual: Array
    minimum_pivot: Array
    all_linear_solves_successful: Array
    time_step: Array
    spot_steps: int = eqx.field(static=True)
    variance_steps: int = eqx.field(static=True)
    time_steps: int = eqx.field(static=True)
    route: str = eqx.field(static=True)


def _intrinsic(payoff: VanillaPayoff, spot: Array) -> Array:
    sign = 1.0 if payoff.option_type is OptionType.CALL else -1.0
    return payoff.notional * jnp.maximum(sign * (spot - payoff.strike), 0.0)


def _cell_averaged_uniform_payoff(payoff: VanillaPayoff, spot_grid: Array) -> Array:
    """Point payoff with exact dual-cell averaging on uniform cells straddling strike."""
    point_payoff = _intrinsic(payoff, spot_grid)
    ds = spot_grid[1] - spot_grid[0]
    spots_int = spot_grid[1:-1]
    cell_left = spots_int - 0.5 * ds
    cell_right = spots_int + 0.5 * ds
    straddles = (cell_left < payoff.strike) & (payoff.strike < cell_right)
    if payoff.option_type is OptionType.CALL:
        averaged = payoff.notional * 0.5 * ((cell_right - payoff.strike) ** 2) / ds
    else:
        averaged = payoff.notional * 0.5 * ((payoff.strike - cell_left) ** 2) / ds
    interior = jnp.where(straddles, averaged, point_payoff[1:-1])
    return point_payoff.at[1:-1].set(interior)


@checked
def prepare_pde(problem: PDEProblem, plan: FiniteDifferencePlan, /) -> PreparedPDE:
    match plan.grid_kind:
        case "uniform_spot":
            grid = jnp.linspace(
                plan.spot_minimum,
                plan.spot_maximum,
                plan.space_steps + 1,
                dtype=jnp.float64,
            )
        case "log_spot":
            log_grid = jnp.linspace(
                jnp.log(plan.spot_minimum),
                jnp.log(plan.spot_maximum),
                plan.space_steps + 1,
                dtype=jnp.float64,
            )
            grid = jnp.exp(log_grid)
        case _:
            assert_never(plan.grid_kind)
    grid = eqx.error_if(
        grid,
        (problem.spot <= plan.spot_minimum)
        | (problem.spot >= plan.spot_maximum)
        | (problem.payoff.strike >= plan.spot_maximum)
        | (problem.payoff.strike <= plan.spot_minimum),
        "valuation spot and strike must lie strictly inside the PDE spot grid.",
    )
    point_terminal = _intrinsic(problem.payoff, grid)
    if plan.strike_smoothing:
        match plan.grid_kind:
            case "uniform_spot":
                terminal = _cell_averaged_uniform_payoff(problem.payoff, grid)
            case "log_spot":
                terminal = _cell_averaged_log_payoff(problem.payoff, jnp.log(grid))
            case _:
                assert_never(plan.grid_kind)
        if problem.exercise_route == "american":
            terminal = jnp.maximum(terminal, point_terminal)
    else:
        terminal = point_terminal
    return PreparedPDE(problem, plan, grid, terminal)


def _asymptotic_option_value(
    payoff: VanillaPayoff,
    rate: Array,
    dividend_yield: Array,
    exercise_route: ExerciseRoute,
    tau: Array,
    spot: Array,
) -> Array:
    carry = jnp.exp(-dividend_yield * tau)
    discount = jnp.exp(-rate * tau)
    sign = 1.0 if payoff.option_type is OptionType.CALL else -1.0
    value = payoff.notional * jnp.maximum(
        sign * (spot * carry - payoff.strike * discount), 0.0
    )
    match exercise_route:
        case "american":
            return jnp.maximum(value, _intrinsic(payoff, spot))
        case "european":
            return value
        case _:
            assert_never(exercise_route)


def _boundaries_for_payoff(
    payoff: VanillaPayoff,
    rate: Array,
    dividend_yield: Array,
    exercise_route: ExerciseRoute,
    tau: Array,
    spot_left: Array,
    spot_right: Array,
) -> tuple[Array, Array]:
    left = _asymptotic_option_value(
        payoff, rate, dividend_yield, exercise_route, tau, spot_left
    )
    right = _asymptotic_option_value(
        payoff, rate, dividend_yield, exercise_route, tau, spot_right
    )
    return left, right


def _local_variance(
    problem: PDEProblem, calendar_time: Array, interior_spots: Array
) -> Array:
    if isinstance(problem.model, BlackScholesModel):
        return jnp.full_like(interior_spots, problem.model.volatility**2)
    forward_at_t = problem.spot * jnp.exp(
        (problem.rate - problem.dividend_yield) * calendar_time
    )
    log_moneyness = jnp.log(interior_spots / forward_at_t)
    variance = problem.model.variance(calendar_time, log_moneyness)
    return eqx.error_if(
        variance,
        jnp.any(~jnp.isfinite(variance)) | jnp.any(variance <= 0.0),
        "local variance became non-positive on the PDE grid.",
    )


def _m_matrix_uniform_1d(
    diffusion: Array,
    advection: Array,
    reaction: Array,
    spacing: Array,
) -> tuple[Array, Array, Array]:
    """Central 2nd-order 1D FD with M-matrix upwinding whenever Peclet > 2."""
    inv_h = 1.0 / spacing
    inv_h2 = inv_h * inv_h
    diff_term = diffusion * inv_h2
    a_c = diff_term - 0.5 * advection * inv_h
    b_c = -2.0 * diff_term + reaction
    c_c = diff_term + 0.5 * advection * inv_h

    adv_pos = advection >= 0.0
    adv_h = advection * inv_h
    a_u = diff_term + jnp.where(adv_pos, 0.0, -adv_h)
    b_u = -2.0 * diff_term + jnp.where(adv_pos, -adv_h, adv_h) + reaction
    c_u = diff_term + jnp.where(adv_pos, adv_h, 0.0)

    use_upwind = (a_c < 0.0) | (c_c < 0.0)
    return (
        jnp.where(use_upwind, a_u, a_c),
        jnp.where(use_upwind, b_u, b_c),
        jnp.where(use_upwind, c_u, c_c),
    )


def _spatial_operator_coefficients(
    plan: FiniteDifferencePlan,
    grid: Array,
    variance: Array,
    drift: Array,
    rate: Array,
) -> tuple[Array, Array, Array]:
    match plan.grid_kind:
        case "uniform_spot":
            ds = grid[1] - grid[0]
            spots = grid[1:-1]
            return _m_matrix_uniform_1d(
                0.5 * variance * (spots**2),
                drift * spots,
                jnp.full_like(spots, -rate),
                ds,
            )
        case "log_spot":
            dx = jnp.log(grid[1] / grid[0])
            log_drift = drift - 0.5 * variance
            return _m_matrix_uniform_1d(
                0.5 * variance,
                log_drift,
                jnp.full_like(variance, -rate),
                dx,
            )
        case _:
            assert_never(plan.grid_kind)


def _solve_penalty_american(
    lhs_lower: Array,
    lhs_diagonal: Array,
    lhs_upper: Array,
    rhs: Array,
    intrinsic_interior: Array,
    plan: FiniteDifferencePlan,
) -> tuple[Array, Array, Array, Array]:
    """Forsyth-Vetzal semi-smooth Newton penalty iteration with active-set audit."""
    initial_solve = solve_tridiagonal_lines(
        lhs_lower, lhs_diagonal, lhs_upper, rhs, -1, pivot_tolerance=plan.pivot_tolerance
    )
    init_carry: _PenaltyCarry = (
        initial_solve.value,
        initial_solve.residual_norm,
        initial_solve.minimum_pivot,
        initial_solve.successful,
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.asarray(jnp.inf, dtype=jnp.float64),
    )

    def penalty_step(_: Array, carry: _PenaltyCarry) -> _PenaltyCarry:
        current_value, _, _, successful, _, _ = carry
        active = current_value < intrinsic_interior
        penalty = jnp.where(active, plan.penalty_factor, 0.0)
        solve = solve_tridiagonal_lines(
            lhs_lower,
            lhs_diagonal + penalty,
            lhs_upper,
            rhs + penalty * intrinsic_interior,
            -1,
            pivot_tolerance=plan.pivot_tolerance,
        )
        next_active = solve.value < intrinsic_interior
        active_matched = ~jnp.any(active != next_active)
        step_delta = jnp.max(jnp.abs(solve.value - current_value))
        return (
            solve.value,
            solve.residual_norm,
            solve.minimum_pivot,
            successful & solve.successful,
            active_matched,
            step_delta,
        )

    value, residual, pivot, successful, active_matched, step_delta = jax.lax.fori_loop(
        0, plan.penalty_iterations, penalty_step, init_carry
    )
    v_left = jnp.concatenate((jnp.zeros((1,), dtype=value.dtype), value[:-1]))
    v_right = jnp.concatenate((value[1:], jnp.zeros((1,), dtype=value.dtype)))
    lhs_v = lhs_lower * v_left + lhs_diagonal * value + lhs_upper * v_right
    final_penalty = jnp.where(value < intrinsic_interior, plan.penalty_factor, 0.0)
    pen_res = (lhs_v + final_penalty * value) - (rhs + final_penalty * intrinsic_interior)
    rhs_scale = jnp.maximum(jnp.linalg.norm(rhs), 1.0)
    lcp_residual = jnp.linalg.norm(pen_res) / rhs_scale
    active_converged = active_matched | (
        step_delta <= 1.0e-10 * jnp.maximum(1.0, jnp.max(jnp.abs(value)))
    )
    return (
        jnp.maximum(value, intrinsic_interior),
        jnp.maximum(residual, lcp_residual),
        pivot,
        successful & active_converged,
    )


def _theta_step(
    problem: PDEProblem,
    plan: FiniteDifferencePlan,
    grid: Array,
    current: Array,
    tau_next: Array,
    dt: Array,
    theta: float,
    drift: Array,
    explicit_source: Array,
) -> tuple[Array, Array, Array, Array]:
    tau_eff = tau_next - (1.0 - theta) * dt
    calendar_time = jnp.maximum(problem.maturity - tau_eff, 0.0)
    spots = grid[1:-1]
    variance = _local_variance(problem, calendar_time, spots)
    a, b, c = _spatial_operator_coefficients(plan, grid, variance, drift, problem.rate)
    old = current[1:-1]
    applied = a * current[:-2] + b * old + c * current[2:]
    rhs = old + (1.0 - theta) * dt * applied + dt * explicit_source
    lower_boundary, upper_boundary = _boundaries_for_payoff(
        problem.payoff,
        problem.rate,
        problem.dividend_yield,
        problem.exercise_route,
        tau_next,
        grid[0],
        grid[-1],
    )
    lhs_lower_raw = -theta * dt * a
    lhs_diagonal = 1.0 - theta * dt * b
    lhs_upper_raw = -theta * dt * c
    rhs = rhs.at[0].add(-lhs_lower_raw[0] * lower_boundary)
    rhs = rhs.at[-1].add(-lhs_upper_raw[-1] * upper_boundary)
    lhs_lower = lhs_lower_raw.at[0].set(0.0)
    lhs_upper = lhs_upper_raw.at[-1].set(0.0)

    match problem.exercise_route:
        case "european":
            solve: TridiagonalLineSolveResult = solve_tridiagonal_lines(
                lhs_lower,
                lhs_diagonal,
                lhs_upper,
                rhs,
                -1,
                pivot_tolerance=plan.pivot_tolerance,
            )
            interior_value = solve.value
            residual, pivot, successful = (
                solve.residual_norm,
                solve.minimum_pivot,
                solve.successful,
            )
        case "american":
            intrinsic_interior = _intrinsic(problem.payoff, spots)
            match plan.exercise_solver:
                case "projection":
                    solve = solve_tridiagonal_lines(
                        lhs_lower,
                        lhs_diagonal,
                        lhs_upper,
                        rhs,
                        -1,
                        pivot_tolerance=plan.pivot_tolerance,
                    )
                    interior_value = jnp.maximum(solve.value, intrinsic_interior)
                    residual, pivot, successful = (
                        solve.residual_norm,
                        solve.minimum_pivot,
                        solve.successful,
                    )
                case "penalty":
                    interior_value, residual, pivot, successful = _solve_penalty_american(
                        lhs_lower, lhs_diagonal, lhs_upper, rhs, intrinsic_interior, plan
                    )
                case _:
                    assert_never(plan.exercise_solver)
        case _:
            assert_never(problem.exercise_route)

    updated = jnp.concatenate(
        (lower_boundary[None], interior_value, upper_boundary[None])
    )
    return updated, residual, pivot, successful


def _interpolate_spot_value(
    plan: FiniteDifferencePlan, spot_grid: Array, values: Array, spot: Array
) -> Array:
    match plan.grid_kind:
        case "uniform_spot":
            return linear_interpolate(spot_grid, values, spot).values
        case "log_spot":
            return linear_interpolate(jnp.log(spot_grid), values, jnp.log(spot)).values
        case _:
            assert_never(plan.grid_kind)


def _space_step_diagnostic(plan: FiniteDifferencePlan, spot_grid: Array) -> Array:
    match plan.grid_kind:
        case "uniform_spot":
            return spot_grid[1] - spot_grid[0]
        case "log_spot":
            return jnp.log(spot_grid[1] / spot_grid[0])
        case _:
            assert_never(plan.grid_kind)


def evaluate_pde(
    problem_or_prepared: PDEProblem | PreparedPDE,
    plan: FiniteDifferencePlan | None = None,
    /,
) -> ValuationResult:
    if isinstance(problem_or_prepared, PreparedPDE):
        if plan is not None:
            raise ValueError("plan must be omitted with PreparedPDE.")
        prepared = problem_or_prepared
    elif isinstance(problem_or_prepared, PDEProblem) and isinstance(
        plan, FiniteDifferencePlan
    ):
        prepared = prepare_pde(problem_or_prepared, plan)
    else:
        raise TypeError(
            "evaluate_pde requires PreparedPDE or PDEProblem plus FiniteDifferencePlan."
        )
    problem, plan_ = prepared.problem, prepared.plan
    dt = problem.maturity / plan_.time_steps
    zero_source = jnp.zeros(
        (plan_.space_steps - 1,), dtype=prepared.terminal_values.dtype
    )
    drift = problem.rate - problem.dividend_yield
    carry: _ThetaCarry = (
        prepared.terminal_values,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(jnp.inf, dtype=jnp.float64),
        jnp.asarray(True, dtype=jnp.bool_),
    )
    if plan_.rannacher_steps > 0:
        sub_dt = dt / plan_.rannacher_steps

        def rannacher_body(sub_idx: Array, state: _ThetaCarry) -> _ThetaCarry:
            current, max_res, min_piv, ok = state
            tau_next = (sub_idx + 1) * sub_dt
            updated, s_res, s_piv, s_ok = _theta_step(
                problem,
                plan_,
                prepared.spot_grid,
                current,
                tau_next,
                sub_dt,
                1.0,
                drift,
                zero_source,
            )
            return (
                updated,
                jnp.maximum(max_res, s_res),
                jnp.minimum(min_piv, s_piv),
                ok & s_ok,
            )

        carry = jax.lax.fori_loop(0, plan_.rannacher_steps, rannacher_body, carry)
        start_step = 1
        main_steps = plan_.time_steps - 1
    else:
        start_step = 0
        main_steps = plan_.time_steps

    def body(iteration: Array, state: _ThetaCarry) -> _ThetaCarry:
        current, maximum_residual, minimum_pivot, successful = state
        tau_next = (iteration + start_step + 1) * dt
        updated, step_residual, step_pivot, step_ok = _theta_step(
            problem,
            plan_,
            prepared.spot_grid,
            current,
            tau_next,
            dt,
            plan_.theta,
            drift,
            zero_source,
        )
        return (
            updated,
            jnp.maximum(maximum_residual, step_residual),
            jnp.minimum(minimum_pivot, step_pivot),
            successful & step_ok,
        )

    values, residual, pivot, successful = jax.lax.fori_loop(0, main_steps, body, carry)
    value = _interpolate_spot_value(plan_, prepared.spot_grid, values, problem.spot)
    lower, upper = _valuation_bounds_terms(
        problem.payoff,
        problem.spot,
        problem.maturity,
        problem.rate,
        problem.dividend_yield,
        problem.exercise_route,
    )
    evidence = ValuationEvidence(
        route=f"finite-difference-pde:{problem.exercise_route}",
        finite=jnp.isfinite(value),
        converged=successful,
        residual_norm=residual,
        binding=problem.evidence_binding,
        pricing_law=problem.pricing_law,
    )
    diagnostics = FiniteDifferenceDiagnostics(
        residual,
        pivot,
        successful,
        _space_step_diagnostic(plan_, prepared.spot_grid),
        dt,
        plan_.space_steps,
        plan_.time_steps,
        "pde",
    )
    return ValuationResult(
        value,
        evidence,
        lower_bound=lower,
        upper_bound=upper,
        currency=problem.currency,
        diagnostics=diagnostics,
    )


def _valuation_bounds_terms(
    payoff: VanillaPayoff,
    spot: Array,
    maturity: Array,
    rate: Array,
    dividend_yield: Array,
    exercise_route: ExerciseRoute,
) -> tuple[Array, Array]:
    discount = jnp.exp(-rate * maturity)
    carry = jnp.exp(-dividend_yield * maturity)
    if payoff.option_type is OptionType.CALL:
        european = payoff.notional * jnp.maximum(
            spot * carry - payoff.strike * discount, 0.0
        )
        match exercise_route:
            case "american":
                lower = jnp.maximum(_intrinsic(payoff, spot), european)
            case "european":
                lower = european
            case _:
                assert_never(exercise_route)
        upper = payoff.notional * jnp.maximum(spot * carry, spot)
    else:
        european = payoff.notional * jnp.maximum(
            payoff.strike * discount - spot * carry, 0.0
        )
        match exercise_route:
            case "american":
                lower = jnp.maximum(_intrinsic(payoff, spot), european)
            case "european":
                lower = european
            case _:
                assert_never(exercise_route)
        upper = payoff.notional * jnp.maximum(payoff.strike * discount, payoff.strike)
    return lower, upper


@checked
def prepare_pide(problem: PIDEProblem, plan: PIDEPlan, /) -> PreparedPIDE:
    prepared = prepare_pde(problem.diffusion_problem, plan.finite_difference)
    jump = problem.jump_model
    if isinstance(jump, MertonJumpDiffusionModel):
        rule = gauss_legendre_data(plan.jump_quadrature_nodes)
        base_nodes = jnp.asarray(rule.nodes, dtype=jnp.float64)
        base_weights = jnp.asarray(rule.weights, dtype=jnp.float64)
        nodes = jump.jump_mean + plan.jump_truncation * jump.jump_volatility * base_nodes
        density = jnp.exp(
            -0.5 * ((nodes - jump.jump_mean) / jump.jump_volatility) ** 2
        ) / (jnp.sqrt(2.0 * jnp.pi) * jump.jump_volatility)
        weights = base_weights * plan.jump_truncation * jump.jump_volatility * density
        weights = weights / jnp.sum(weights)
    else:
        # Split Kou double-exponential quadrature at y = 0 to eliminate cusp discontinuity error.
        n_neg = plan.jump_quadrature_nodes // 2
        n_pos = plan.jump_quadrature_nodes - n_neg
        neg_rule = gauss_legendre_data(n_neg)
        pos_rule = gauss_legendre_data(n_pos)
        l_neg = jnp.minimum(
            plan.jump_truncation / jnp.maximum(jump.downward_rate, 0.25), 40.0
        )
        l_pos = jnp.minimum(
            plan.jump_truncation / jnp.maximum(jump.upward_rate - 1.0, 0.25), 40.0
        )
        y_neg = 0.5 * l_neg * (jnp.asarray(neg_rule.nodes, dtype=jnp.float64) - 1.0)
        w_neg_raw = (
            0.5
            * l_neg
            * jnp.asarray(neg_rule.weights, dtype=jnp.float64)
            * jump.downward_rate
            * jnp.exp(jump.downward_rate * y_neg)
        )
        w_neg = (1.0 - jump.upward_probability) * w_neg_raw / jnp.sum(w_neg_raw)
        y_pos = 0.5 * l_pos * (jnp.asarray(pos_rule.nodes, dtype=jnp.float64) + 1.0)
        w_pos_raw = (
            0.5
            * l_pos
            * jnp.asarray(pos_rule.weights, dtype=jnp.float64)
            * jump.upward_rate
            * jnp.exp(-jump.upward_rate * y_pos)
        )
        w_pos = jump.upward_probability * w_pos_raw / jnp.sum(w_pos_raw)
        nodes = jnp.concatenate((y_neg, y_pos))
        weights = jnp.concatenate((w_neg, w_pos))
    return PreparedPIDE(problem, plan, prepared, nodes, weights)


def _pide_jump_source(
    problem: PDEProblem,
    grid: Array,
    current: Array,
    jump_nodes: Array,
    jump_weights: Array,
    intensity: Array,
    tau_curr: Array,
) -> Array:
    """Explicit jump integral using asymptotic payoff values outside the spot domain."""
    shifted_spots = grid[1:-1, None] * jnp.exp(jump_nodes[None, :])
    inside = (shifted_spots >= grid[0]) & (shifted_spots <= grid[-1])
    interp_values = jax.vmap(lambda row: linear_interpolate(grid, current, row).values)(
        shifted_spots
    )
    asymp_values = _asymptotic_option_value(
        problem.payoff,
        problem.rate,
        problem.dividend_yield,
        problem.exercise_route,
        tau_curr,
        shifted_spots,
    )
    shifted_values = jnp.where(inside, interp_values, asymp_values)
    expectation = jnp.sum(shifted_values * jump_weights[None, :], axis=1)
    return intensity * (expectation - current[1:-1])


def evaluate_pide(
    problem_or_prepared: PIDEProblem | PreparedPIDE,
    plan: PIDEPlan | None = None,
    /,
) -> ValuationResult:
    if isinstance(problem_or_prepared, PreparedPIDE):
        if plan is not None:
            raise ValueError("plan must be omitted with PreparedPIDE.")
        prepared = problem_or_prepared
    elif isinstance(problem_or_prepared, PIDEProblem) and isinstance(plan, PIDEPlan):
        prepared = prepare_pide(problem_or_prepared, plan)
    else:
        raise TypeError(
            "evaluate_pide requires PreparedPIDE or PIDEProblem plus PIDEPlan."
        )
    problem = prepared.problem.diffusion_problem
    jump = prepared.problem.jump_model
    fd = prepared.plan.finite_difference
    grid = prepared.prepared_pde.spot_grid
    intensity = jump.jump_intensity
    # Match discrete quadrature compensator lambda * sum_j w_j (exp(y_j) - 1) for exact martingale parity.
    discrete_compensator = intensity * jnp.sum(
        prepared.jump_weights * jnp.expm1(prepared.jump_nodes)
    )
    drift = problem.rate - problem.dividend_yield - discrete_compensator
    dt = problem.maturity / fd.time_steps
    carry: _ThetaCarry = (
        prepared.prepared_pde.terminal_values,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(jnp.inf, dtype=jnp.float64),
        jnp.asarray(True, dtype=jnp.bool_),
    )
    if fd.rannacher_steps > 0:
        sub_dt = dt / fd.rannacher_steps

        def rannacher_body(sub_idx: Array, state: _ThetaCarry) -> _ThetaCarry:
            current, max_res, min_piv, ok = state
            tau_curr = sub_idx * sub_dt
            tau_next = (sub_idx + 1) * sub_dt
            source = _pide_jump_source(
                problem,
                grid,
                current,
                prepared.jump_nodes,
                prepared.jump_weights,
                intensity,
                tau_curr,
            )
            updated, s_res, s_piv, s_ok = _theta_step(
                problem, fd, grid, current, tau_next, sub_dt, 1.0, drift, source
            )
            return (
                updated,
                jnp.maximum(max_res, s_res),
                jnp.minimum(min_piv, s_piv),
                ok & s_ok,
            )

        carry = jax.lax.fori_loop(0, fd.rannacher_steps, rannacher_body, carry)
        start_step = 1
        main_steps = fd.time_steps - 1
    else:
        start_step = 0
        main_steps = fd.time_steps

    def body(iteration: Array, state: _ThetaCarry) -> _ThetaCarry:
        current, maximum_residual, minimum_pivot, successful = state
        tau_curr = (iteration + start_step) * dt
        tau_next = (iteration + start_step + 1) * dt
        source = _pide_jump_source(
            problem,
            grid,
            current,
            prepared.jump_nodes,
            prepared.jump_weights,
            intensity,
            tau_curr,
        )
        updated, step_residual, step_pivot, step_ok = _theta_step(
            problem, fd, grid, current, tau_next, dt, fd.theta, drift, source
        )
        return (
            updated,
            jnp.maximum(maximum_residual, step_residual),
            jnp.minimum(minimum_pivot, step_pivot),
            successful & step_ok,
        )

    values, residual, pivot, successful = jax.lax.fori_loop(0, main_steps, body, carry)
    value = _interpolate_spot_value(fd, grid, values, problem.spot)
    lower, upper = _valuation_bounds_terms(
        problem.payoff,
        problem.spot,
        problem.maturity,
        problem.rate,
        problem.dividend_yield,
        problem.exercise_route,
    )
    evidence = ValuationEvidence(
        route=f"finite-activity-pide:{problem.exercise_route}",
        finite=jnp.isfinite(value),
        converged=successful,
        residual_norm=residual,
        binding=problem.evidence_binding,
        pricing_law=problem.pricing_law,
    )
    diagnostics = FiniteDifferenceDiagnostics(
        residual,
        pivot,
        successful,
        _space_step_diagnostic(fd, grid),
        dt,
        fd.space_steps,
        fd.time_steps,
        "pide",
    )
    return ValuationResult(
        value,
        evidence,
        lower_bound=lower,
        upper_bound=upper,
        currency=problem.currency,
        diagnostics=diagnostics,
    )


def _heston_component(model: ADIModel) -> HestonModel:
    if isinstance(model, HestonModel):
        return model
    return model.variance_model


def _nonuniform_fd_weights(
    grid: Array,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Second-order central 1st/2nd derivative and spacing arrays on interior nodes."""
    h_minus = grid[1:-1] - grid[:-2]
    h_plus = grid[2:] - grid[1:-1]
    h_sum = h_minus + h_plus
    d1_m = -h_plus / (h_minus * h_sum)
    d1_0 = (h_plus - h_minus) / (h_minus * h_plus)
    d1_p = h_minus / (h_plus * h_sum)
    d2_m = 2.0 / (h_minus * h_sum)
    d2_0 = -2.0 / (h_minus * h_plus)
    d2_p = 2.0 / (h_plus * h_sum)
    return d1_m, d1_0, d1_p, d2_m, d2_0, d2_p, h_minus, h_plus


def _sinh_grid_centered(
    lower: Array, upper: Array, center: Array, scale: Array, steps: int
) -> Array:
    xi_min = jnp.arcsinh((lower - center) / scale)
    xi_max = jnp.arcsinh((upper - center) / scale)
    xi = jnp.linspace(xi_min, xi_max, steps + 1, dtype=jnp.float64)
    grid = center + scale * jnp.sinh(xi)
    return grid.at[0].set(lower).at[-1].set(upper)


def _sinh_variance_grid(upper: Array, scale: Array, steps: int) -> Array:
    eta_max = jnp.arcsinh(upper / scale)
    eta = jnp.linspace(0.0, eta_max, steps + 1, dtype=jnp.float64)
    grid = scale * jnp.sinh(eta)
    return grid.at[0].set(0.0).at[-1].set(upper)


def _cell_averaged_log_payoff(payoff: VanillaPayoff, log_spot_grid: Array) -> Array:
    """Point payoff with exact dual-cell averaging on cells straddling log(strike)."""
    spot_grid = jnp.exp(log_spot_grid)
    point_payoff = _intrinsic(payoff, spot_grid)
    log_strike = jnp.log(payoff.strike)
    midpoints = 0.5 * (log_spot_grid[:-1] + log_spot_grid[1:])
    cell_left = midpoints[:-1]
    cell_right = midpoints[1:]
    cell_width = cell_right - cell_left
    straddles = (cell_left < log_strike) & (log_strike < cell_right)
    if payoff.option_type is OptionType.CALL:
        averaged_interior = (
            payoff.notional
            * (
                jnp.exp(cell_right)
                - payoff.strike
                - payoff.strike * (cell_right - log_strike)
            )
            / cell_width
        )
    else:
        averaged_interior = (
            payoff.notional
            * (
                payoff.strike * (log_strike - cell_left)
                - (payoff.strike - jnp.exp(cell_left))
            )
            / cell_width
        )
    interior = jnp.where(straddles, averaged_interior, point_payoff[1:-1])
    return point_payoff.at[1:-1].set(interior)


@checked
def prepare_adi_pde(problem: HestonPDEProblem, plan: ADIPlan, /) -> PreparedADIPDE:
    """Build sinh-clustered 2D (log-spot, variance) grids and terminal payoff."""
    heston = _heston_component(problem.model)
    log_spot = jnp.log(problem.spot)
    log_strike = jnp.log(problem.payoff.strike)
    eff_var = jnp.maximum(heston.initial_variance, heston.long_run_variance)
    if isinstance(problem.model, LocalStochasticVolatilityModel):
        lv_max = jnp.max(problem.model.leverage_surface.local_variance)
        eff_var = jnp.maximum(eff_var, lv_max)
    vol_scale = jnp.sqrt(jnp.maximum(eff_var * problem.maturity, 0.04))
    if plan.spot_minimum is None or plan.spot_maximum is None:
        half_span = jnp.maximum(6.0 * vol_scale + 0.5, 2.0)
        x_min = jnp.minimum(log_spot, log_strike) - half_span
        x_max = jnp.maximum(log_spot, log_strike) + half_span
    else:
        x_min = jnp.asarray(jnp.log(plan.spot_minimum), dtype=jnp.float64)
        x_max = jnp.asarray(jnp.log(plan.spot_maximum), dtype=jnp.float64)
    v_max = (
        jnp.maximum(
            1.5,
            6.0 * jnp.maximum(heston.initial_variance, heston.long_run_variance)
            + 4.0 * heston.volatility_of_variance**2 * problem.maturity,
        )
        if plan.variance_maximum is None
        else jnp.asarray(plan.variance_maximum, dtype=jnp.float64)
    )
    x_scale = plan.spot_clustering * (x_max - x_min)
    var_anchor = jnp.maximum(
        jnp.maximum(heston.initial_variance, heston.long_run_variance), 0.02
    )
    v_scale = jnp.minimum(plan.variance_clustering * v_max, var_anchor)
    log_spot_grid = _sinh_grid_centered(
        x_min, x_max, log_strike, x_scale, plan.spot_steps
    )
    spot_grid = jnp.exp(log_spot_grid)
    variance_grid = _sinh_variance_grid(v_max, v_scale, plan.variance_steps)
    log_spot_grid = eqx.error_if(
        log_spot_grid,
        (log_spot <= x_min)
        | (log_spot >= x_max)
        | (log_strike <= x_min)
        | (log_strike >= x_max)
        | (heston.initial_variance >= v_max),
        "valuation spot, strike, and initial variance must lie inside the ADI grid.",
    )
    payoff_1d = _cell_averaged_log_payoff(problem.payoff, log_spot_grid)
    terminal = jnp.broadcast_to(
        payoff_1d[:, None], (plan.spot_steps + 1, plan.variance_steps + 1)
    )
    return PreparedADIPDE(
        problem, plan, log_spot_grid, spot_grid, variance_grid, terminal
    )


def _adi_leverage_factor(
    problem: HestonPDEProblem, calendar_time: Array, interior_spots: Array
) -> Array:
    """Return spot-leverage multiplier ell(t, k) (1.0 for Heston, sqrt(L^2 / v_ref) for LSV)."""
    if isinstance(problem.model, HestonModel):
        return jnp.ones_like(interior_spots)
    forward_at_t = problem.spot * jnp.exp(
        (problem.rate - problem.dividend_yield) * calendar_time
    )
    log_moneyness = jnp.log(interior_spots / forward_at_t)
    lev_var = problem.model.leverage_surface.variance(calendar_time, log_moneyness)
    ratio = lev_var / problem.model.reference_variance
    ratio = eqx.error_if(
        ratio,
        jnp.any(~jnp.isfinite(ratio)) | jnp.any(ratio <= 0.0),
        "LSV leverage variance became non-positive on the ADI grid.",
    )
    return jnp.sqrt(ratio)


def _m_matrix_tridiagonal_1d(
    diffusion: Array,
    drift: Array,
    reaction: Array,
    d1_m: Array,
    d1_0: Array,
    d1_p: Array,
    d2_m: Array,
    d2_0: Array,
    d2_p: Array,
    h_minus: Array,
    h_plus: Array,
) -> tuple[Array, Array, Array]:
    """Central 2nd-order FD with automatic upwind fallback where off-diagonals turn negative."""
    a_c = diffusion * d2_m + drift * d1_m
    b_c = diffusion * d2_0 + drift * d1_0 + reaction
    c_c = diffusion * d2_p + drift * d1_p

    drift_pos = drift >= 0.0
    a_u = diffusion * d2_m + jnp.where(drift_pos, 0.0, -drift / h_minus)
    b_u = (
        diffusion * d2_0
        + jnp.where(drift_pos, -drift / h_plus, drift / h_minus)
        + reaction
    )
    c_u = diffusion * d2_p + jnp.where(drift_pos, drift / h_plus, 0.0)

    use_upwind = (a_c < 0.0) | (c_c < 0.0)
    return (
        jnp.where(use_upwind, a_u, a_c),
        jnp.where(use_upwind, b_u, b_c),
        jnp.where(use_upwind, c_u, c_c),
    )


def _adi_build_a2(
    heston: HestonModel, rate: Array, variance_grid: Array
) -> tuple[Array, Array, Array]:
    """Build 1D variance operator A2 across all j = 0..Nv (inflow at v=0, Neumann at v_max)."""
    d1_m, d1_0, d1_p, d2_m, d2_0, d2_p, h_minus, h_plus = _nonuniform_fd_weights(
        variance_grid
    )
    v_int = variance_grid[1:-1]
    diffusion = 0.5 * heston.volatility_of_variance**2 * v_int
    drift = heston.mean_reversion * (heston.long_run_variance - v_int)
    reaction = jnp.full_like(v_int, -0.5 * rate)
    a_int, b_int, c_int = _m_matrix_tridiagonal_1d(
        diffusion, drift, reaction, d1_m, d1_0, d1_p, d2_m, d2_0, d2_p, h_minus, h_plus
    )
    # v = 0 inflow boundary: kappa * theta * dU/dv - 0.5 * r * U
    hv0 = variance_grid[1] - variance_grid[0]
    inflow_rate = heston.mean_reversion * heston.long_run_variance / hv0
    a0 = jnp.asarray(0.0, dtype=jnp.float64)
    b0 = -inflow_rate - 0.5 * rate
    c0 = inflow_rate
    # v = v_max Neumann boundary (dU/dv = 0 via reflected ghost node)
    hvn = variance_grid[-1] - variance_grid[-2]
    neumann_diff = heston.volatility_of_variance**2 * variance_grid[-1] / (hvn**2)
    an = neumann_diff
    bn = -neumann_diff - 0.5 * rate
    cn = jnp.asarray(0.0, dtype=jnp.float64)
    return (
        jnp.concatenate((a0[None], a_int, an[None])),
        jnp.concatenate((b0[None], b_int, bn[None])),
        jnp.concatenate((c0[None], c_int, cn[None])),
    )


def _adi_build_a1(
    problem: HestonPDEProblem,
    calendar_time: Array,
    interior_spots: Array,
    variance_grid: Array,
    x_weights: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
) -> tuple[Array, Array, Array, Array]:
    """Build 2D spot operator A1(x, v) of shape (Nx-1, Nv+1) and leverage ell(t, x)."""
    d1_m, d1_0, d1_p, d2_m, d2_0, d2_p, h_minus, h_plus = x_weights
    leverage = _adi_leverage_factor(problem, calendar_time, interior_spots)
    spot_var = (leverage[:, None] ** 2) * variance_grid[None, :]
    diffusion = 0.5 * spot_var
    drift = (problem.rate - problem.dividend_yield) - 0.5 * spot_var
    reaction = jnp.full_like(spot_var, -0.5 * problem.rate)
    a1, b1, c1 = _m_matrix_tridiagonal_1d(
        diffusion,
        drift,
        reaction,
        d1_m[:, None],
        d1_0[:, None],
        d1_p[:, None],
        d2_m[:, None],
        d2_0[:, None],
        d2_p[:, None],
        h_minus[:, None],
        h_plus[:, None],
    )
    return a1, b1, c1, leverage


def _apply_a1(
    a1: Array,
    b1: Array,
    c1: Array,
    u_int: Array,
    left_boundary: Array,
    right_boundary: Array,
) -> Array:
    u_full = jnp.concatenate(
        (
            jnp.broadcast_to(left_boundary, (1, u_int.shape[1])),
            u_int,
            jnp.broadcast_to(right_boundary, (1, u_int.shape[1])),
        ),
        axis=0,
    )
    return a1 * u_full[:-2, :] + b1 * u_int + c1 * u_full[2:, :]


def _apply_a2(a2: Array, b2: Array, c2: Array, u_int: Array) -> Array:
    left_shift = jnp.concatenate(
        (jnp.zeros((u_int.shape[0], 1), dtype=u_int.dtype), u_int[:, :-1]), axis=1
    )
    right_shift = jnp.concatenate(
        (u_int[:, 1:], jnp.zeros((u_int.shape[0], 1), dtype=u_int.dtype)), axis=1
    )
    return a2[None, :] * left_shift + b2[None, :] * u_int + c2[None, :] * right_shift


def _apply_a0(
    heston: HestonModel,
    leverage: Array,
    variance_grid: Array,
    x_d1: tuple[Array, Array, Array],
    v_d1: tuple[Array, Array, Array],
    u_int: Array,
    left_boundary: Array,
    right_boundary: Array,
) -> Array:
    d1x_m, d1x_0, d1x_p = x_d1
    d1v_m, d1v_0, d1v_p = v_d1
    u_full = jnp.concatenate(
        (
            jnp.broadcast_to(left_boundary, (1, u_int.shape[1])),
            u_int,
            jnp.broadcast_to(right_boundary, (1, u_int.shape[1])),
        ),
        axis=0,
    )
    ux = (
        d1x_m[:, None] * u_full[:-2, :]
        + d1x_0[:, None] * u_int
        + d1x_p[:, None] * u_full[2:, :]
    )
    uxv_int = (
        d1v_m[None, :] * ux[:, :-2]
        + d1v_0[None, :] * ux[:, 1:-1]
        + d1v_p[None, :] * ux[:, 2:]
    )
    uxv = jnp.pad(uxv_int, ((0, 0), (1, 1)))
    return (
        heston.correlation
        * heston.volatility_of_variance
        * leverage[:, None]
        * variance_grid[None, :]
        * uxv
    )


def _craig_sneyd_step(
    problem: HestonPDEProblem,
    plan: ADIPlan,
    spot_grid: Array,
    variance_grid: Array,
    x_weights: tuple[Array, Array, Array, Array, Array, Array, Array, Array],
    v_d1: tuple[Array, Array, Array],
    a2: Array,
    b2: Array,
    c2: Array,
    intrinsic_interior: Array,
    u_int: Array,
    multiplier: Array,
    tau_prev: Array,
    dt: Array,
    theta_step: float,
) -> tuple[Array, Array, Array, Array, Array]:
    """Single Craig-Sneyd 2D ADI step using native solve_tridiagonal_lines."""
    heston = _heston_component(problem.model)
    tau_next = tau_prev + dt
    calendar_time = jnp.maximum(problem.maturity - (tau_prev + 0.5 * dt), 0.0)
    a1, b1, c1, leverage = _adi_build_a1(
        problem, calendar_time, spot_grid[1:-1], variance_grid, x_weights
    )
    g_left_prev, g_right_prev = _boundaries_for_payoff(
        problem.payoff,
        problem.rate,
        problem.dividend_yield,
        problem.exercise_route,
        tau_prev,
        spot_grid[0],
        spot_grid[-1],
    )
    g_left_next, g_right_next = _boundaries_for_payoff(
        problem.payoff,
        problem.rate,
        problem.dividend_yield,
        problem.exercise_route,
        tau_next,
        spot_grid[0],
        spot_grid[-1],
    )
    x_d1 = (x_weights[0], x_weights[1], x_weights[2])
    f0 = _apply_a0(
        heston, leverage, variance_grid, x_d1, v_d1, u_int, g_left_prev, g_right_prev
    )
    f1 = _apply_a1(a1, b1, c1, u_int, g_left_prev, g_right_prev)
    f2 = _apply_a2(a2, b2, c2, u_int)
    y0 = u_int + dt * (f0 + f1 + f2 + multiplier)

    lhs_a1 = (-theta_step * dt * a1).at[0, :].set(0.0)
    lhs_b1 = 1.0 - theta_step * dt * b1
    lhs_c1 = (-theta_step * dt * c1).at[-1, :].set(0.0)
    b1_next_top = theta_step * dt * a1[0, :] * g_left_next
    b1_next_bot = theta_step * dt * c1[-1, :] * g_right_next

    lhs_a2 = jnp.broadcast_to(
        (-theta_step * dt * a2).at[0].set(0.0)[None, :], u_int.shape
    )
    lhs_b2 = jnp.broadcast_to((1.0 - theta_step * dt * b2)[None, :], u_int.shape)
    lhs_c2 = jnp.broadcast_to(
        (-theta_step * dt * c2).at[-1].set(0.0)[None, :], u_int.shape
    )

    rhs1 = (
        (y0 - theta_step * dt * f1).at[0, :].add(b1_next_top).at[-1, :].add(b1_next_bot)
    )
    s1 = solve_tridiagonal_lines(
        lhs_a1, lhs_b1, lhs_c1, rhs1, 0, pivot_tolerance=plan.pivot_tolerance
    )
    s2 = solve_tridiagonal_lines(
        lhs_a2,
        lhs_b2,
        lhs_c2,
        s1.value - theta_step * dt * f2,
        1,
        pivot_tolerance=plan.pivot_tolerance,
    )
    f0_corr = _apply_a0(
        heston, leverage, variance_grid, x_d1, v_d1, s2.value, g_left_next, g_right_next
    )
    y0_tilde = y0 + 0.5 * dt * (f0_corr - f0)
    rhs3 = (
        (y0_tilde - theta_step * dt * f1)
        .at[0, :]
        .add(b1_next_top)
        .at[-1, :]
        .add(b1_next_bot)
    )
    s3 = solve_tridiagonal_lines(
        lhs_a1, lhs_b1, lhs_c1, rhs3, 0, pivot_tolerance=plan.pivot_tolerance
    )
    s4 = solve_tridiagonal_lines(
        lhs_a2,
        lhs_b2,
        lhs_c2,
        s3.value - theta_step * dt * f2,
        1,
        pivot_tolerance=plan.pivot_tolerance,
    )
    provisional = s4.value
    match problem.exercise_route:
        case "european":
            u_next = provisional
            mult_next = multiplier
        case "american":
            # Ikonen-Toivanen operator splitting for American complementarity
            u_star = provisional - dt * multiplier
            u_next = jnp.maximum(u_star, intrinsic_interior)
            mult_next = jnp.maximum(
                multiplier + (intrinsic_interior - provisional) / dt, 0.0
            )
        case _:
            assert_never(problem.exercise_route)

    step_residual = jnp.maximum(
        jnp.maximum(s1.residual_norm, s2.residual_norm),
        jnp.maximum(s3.residual_norm, s4.residual_norm),
    )
    step_pivot = jnp.minimum(
        jnp.minimum(s1.minimum_pivot, s2.minimum_pivot),
        jnp.minimum(s3.minimum_pivot, s4.minimum_pivot),
    )
    step_ok = s1.successful & s2.successful & s3.successful & s4.successful
    return u_next, mult_next, step_residual, step_pivot, step_ok


def evaluate_adi_pde(
    problem_or_prepared: HestonPDEProblem | PreparedADIPDE,
    plan: ADIPlan | None = None,
    /,
) -> ValuationResult:
    """Evaluate a 2D Heston or LSV European/American option via Craig-Sneyd ADI PDE."""
    if isinstance(problem_or_prepared, PreparedADIPDE):
        if plan is not None:
            raise ValueError("plan must be omitted with PreparedADIPDE.")
        prepared = problem_or_prepared
    elif isinstance(problem_or_prepared, HestonPDEProblem) and isinstance(plan, ADIPlan):
        prepared = prepare_adi_pde(problem_or_prepared, plan)
    else:
        raise TypeError(
            "evaluate_adi_pde requires PreparedADIPDE or HestonPDEProblem plus ADIPlan."
        )
    problem, plan_ = prepared.problem, prepared.plan
    heston = _heston_component(problem.model)
    x_weights = _nonuniform_fd_weights(prepared.log_spot_grid)
    v_weights = _nonuniform_fd_weights(prepared.variance_grid)
    v_d1 = (v_weights[0], v_weights[1], v_weights[2])
    a2, b2, c2 = _adi_build_a2(heston, problem.rate, prepared.variance_grid)
    intrinsic_interior = jnp.broadcast_to(
        _intrinsic(problem.payoff, prepared.spot_grid[1:-1])[:, None],
        (plan_.spot_steps - 1, plan_.variance_steps + 1),
    )
    dt = problem.maturity / plan_.time_steps
    half_dt = 0.5 * dt

    # Two Rannacher damping half-steps with theta = 1.0 smooth the payoff kink at strike.
    u_int = prepared.terminal_values[1:-1, :]
    mult = jnp.zeros_like(u_int)
    u_int, mult, r1, p1, ok1 = _craig_sneyd_step(
        problem,
        plan_,
        prepared.spot_grid,
        prepared.variance_grid,
        x_weights,
        v_d1,
        a2,
        b2,
        c2,
        intrinsic_interior,
        u_int,
        mult,
        jnp.asarray(0.0, dtype=jnp.float64),
        half_dt,
        1.0,
    )
    u_int, mult, r2, p2, ok2 = _craig_sneyd_step(
        problem,
        plan_,
        prepared.spot_grid,
        prepared.variance_grid,
        x_weights,
        v_d1,
        a2,
        b2,
        c2,
        intrinsic_interior,
        u_int,
        mult,
        half_dt,
        half_dt,
        1.0,
    )
    initial_carry: _ADICarry = (
        u_int,
        mult,
        jnp.maximum(r1, r2),
        jnp.minimum(p1, p2),
        ok1 & ok2,
    )

    def body(step: Array, carry: _ADICarry) -> _ADICarry:
        current_u, current_mult, max_res, min_piv, ok = carry
        tau_prev = (step + 1) * dt
        next_u, next_mult, step_res, step_piv, step_ok = _craig_sneyd_step(
            problem,
            plan_,
            prepared.spot_grid,
            prepared.variance_grid,
            x_weights,
            v_d1,
            a2,
            b2,
            c2,
            intrinsic_interior,
            current_u,
            current_mult,
            tau_prev,
            dt,
            plan_.theta,
        )
        return (
            next_u,
            next_mult,
            jnp.maximum(max_res, step_res),
            jnp.minimum(min_piv, step_piv),
            ok & step_ok,
        )

    final_u_int, _, residual, pivot, successful = jax.lax.fori_loop(
        0, plan_.time_steps - 1, body, initial_carry
    )
    g_left, g_right = _boundaries_for_payoff(
        problem.payoff,
        problem.rate,
        problem.dividend_yield,
        problem.exercise_route,
        problem.maturity,
        prepared.spot_grid[0],
        prepared.spot_grid[-1],
    )
    full_values = jnp.concatenate(
        (
            jnp.broadcast_to(g_left, (1, final_u_int.shape[1])),
            final_u_int,
            jnp.broadcast_to(g_right, (1, final_u_int.shape[1])),
        ),
        axis=0,
    )
    at_spot = cubic_hermite_interpolate(
        prepared.log_spot_grid,
        full_values,
        jnp.log(problem.spot),
        axis=0,
        bounds="clip",
    ).values
    value = cubic_hermite_interpolate(
        prepared.variance_grid,
        at_spot,
        heston.initial_variance,
        axis=0,
        bounds="clip",
    ).values
    lower, upper = _valuation_bounds_terms(
        problem.payoff,
        problem.spot,
        problem.maturity,
        problem.rate,
        problem.dividend_yield,
        problem.exercise_route,
    )
    model_tag = "heston" if isinstance(problem.model, HestonModel) else "lsv"
    evidence = ValuationEvidence(
        route=f"craig-sneyd-adi-{model_tag}:{problem.exercise_route}",
        finite=jnp.isfinite(value),
        converged=successful,
        residual_norm=residual,
        binding=problem.evidence_binding,
        pricing_law=problem.pricing_law,
    )
    diagnostics = ADIDiagnostics(
        residual,
        pivot,
        successful,
        dt,
        plan_.spot_steps,
        plan_.variance_steps,
        plan_.time_steps,
        f"adi-{model_tag}",
    )
    return ValuationResult(
        value,
        evidence,
        lower_bound=lower,
        upper_bound=upper,
        currency=problem.currency,
        diagnostics=diagnostics,
    )


__all__ = [
    "ADIDiagnostics",
    "ADIModel",
    "ADIPlan",
    "ExerciseRoute",
    "ExerciseSolver",
    "FiniteDifferenceDiagnostics",
    "FiniteDifferencePlan",
    "GridKind",
    "HestonPDEProblem",
    "PDEProblem",
    "PIDEPlan",
    "PIDEProblem",
    "PreparedADIPDE",
    "PreparedPDE",
    "PreparedPIDE",
    "evaluate_adi_pde",
    "evaluate_pde",
    "evaluate_pide",
    "prepare_adi_pde",
    "prepare_pde",
    "prepare_pide",
]
