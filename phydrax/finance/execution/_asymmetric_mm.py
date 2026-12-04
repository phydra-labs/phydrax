#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bayesian adverse-selection and multi-asset Greek-tensor market making."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from operator import index
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._dtype_names import inexact_result_type
from ..._strict import StrictModule
from ..._validation import positive_finite_float
from ...control.games._coupled_hjb import (
    CoupledHJBPolicyIterationPlan,
    CoupledHJBUpdate,
    DiscreteCoupledHJBProblem,
    DiscreteCoupledHJBResult,
    solve_coupled_hjb_reference,
)
from ...control.games._information import (
    CommonInformationBayesEvidence,
    CommonInformationEquilibriumSelector,
    CommonInformationGameResult,
    CommonInformationStageEquilibria,
    FiniteStateCommonInformationGame,
    GaussianBelief,
    solve_common_information_game,
)
from ...control.stochastic._hjb import BoundedUniformGrid1D
from ...control.stochastic._impulse_qvi import (
    BoundedImpulseQVIProblem,
    ImpulseQVIPlan,
    ImpulseQVIResult,
    solve_impulse_qvi_reference,
)
from ...dynamics._grid import TimeGrid
from ...linalg import (
    DenseLinearOperator,
    DenseLU,
    FailurePolicy,
    HermitianSpectrum,
    LinearSolvePolicy,
    LinearSystem,
    RHSLayout,
    solve,
)
from ...typing import checked, parse
from ..core import PhysicalLaw


type BayesianQuoteTieBreak = Literal["tightest", "widest", "lowest_cost"]
type GreekQuotingModel = Literal["avellaneda_stoikov", "glft"]

_BAYESIAN_RESULT_LABEL = "BAYESIAN_MARKET_MAKING_CANDIDATE"
_GREEK_RESULT_LABEL = "GREEK_TENSOR_MARKET_MAKING_CANDIDATE"


def _identifier(value: str, owner: str, /) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{owner} must be a non-empty string.")
    return value


def _identifiers(
    values: Sequence[str] | None,
    count: int,
    prefix: str,
    owner: str,
    /,
) -> tuple[str, ...]:
    if values is None:
        return tuple(f"{prefix}_{position}" for position in range(count))
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{owner} must be a sequence of non-empty identifiers.")
    resolved = tuple(_identifier(item, owner) for item in values)
    if len(resolved) != count:
        raise ValueError(f"{owner} must contain exactly {count} entries.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{owner} entries must be unique.")
    return resolved


def _nonnegative_float(value: float, owner: str, /) -> float:
    resolved = float(value)
    if not isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{owner} must be finite and nonnegative.")
    return resolved


def _probability(
    value: float,
    owner: str,
    /,
    *,
    strict_interior: bool = False,
) -> float:
    resolved = float(value)
    if not isfinite(resolved):
        raise ValueError(f"{owner} must be finite.")
    if strict_interior:
        if not 0.0 < resolved < 1.0:
            raise ValueError(f"{owner} must lie strictly in (0, 1).")
    elif not 0.0 <= resolved <= 1.0:
        raise ValueError(f"{owner} must lie in [0, 1].")
    return resolved


def _positive_int(value: int, owner: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{owner} must be an integer, not a boolean.")
    resolved = index(value)
    if resolved < minimum:
        raise ValueError(f"{owner} must be at least {minimum}.")
    return resolved


def _real_array(value: ArrayLike, owner: str, /) -> Array:
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or array.dtype == jnp.dtype(
        jnp.bool_
    ):
        raise TypeError(f"{owner} must be real-valued numeric.")
    return array.astype(inexact_result_type(array))


def _strictly_increasing_positive_grid(value: ArrayLike, owner: str, /) -> Array:
    grid = _real_array(value, owner)
    if grid.ndim != 1 or grid.size == 0:
        raise ValueError(f"{owner} must be a nonempty rank-one array.")
    host = np.asarray(jax.device_get(grid), dtype=np.float64)
    if not np.all(np.isfinite(host)) or np.any(host <= 0.0):
        raise ValueError(f"{owner} must contain finite strictly positive values.")
    if host.size > 1 and np.any(np.diff(host) <= 0.0):
        raise ValueError(f"{owner} must be strictly increasing.")
    return grid


def _vector_parameter(
    value: ArrayLike,
    size: int,
    owner: str,
    /,
    *,
    strictly_positive: bool,
) -> Array:
    array = _real_array(value, owner)
    if array.ndim == 0:
        array = jnp.broadcast_to(array, (size,))
    elif array.shape != (size,):
        raise ValueError(f"{owner} must be scalar or have shape ({size},).")
    host = np.asarray(jax.device_get(array), dtype=np.float64)
    if not np.all(np.isfinite(host)):
        raise ValueError(f"{owner} must be finite.")
    if strictly_positive and np.any(host <= 0.0):
        raise ValueError(f"{owner} must be strictly positive.")
    if not strictly_positive and np.any(host < 0.0):
        raise ValueError(f"{owner} must be nonnegative.")
    return array


def _symmetric_psd_matrix(
    value: ArrayLike,
    size: int,
    owner: str,
    /,
    *,
    tolerance: float = 1.0e-10,
) -> Array:
    matrix = _real_array(value, owner)
    if matrix.shape != (size, size):
        raise ValueError(f"{owner} must have shape ({size}, {size}); got {matrix.shape}.")
    host = np.asarray(jax.device_get(matrix), dtype=np.float64)
    if not np.all(np.isfinite(host)):
        raise ValueError(f"{owner} must be finite.")
    if not np.allclose(host, host.T, rtol=0.0, atol=tolerance):
        raise ValueError(f"{owner} must be symmetric.")
    symmetrized = 0.5 * (host + host.T)
    if float(np.min(np.linalg.eigvalsh(symmetrized))) < -tolerance:
        raise ValueError(f"{owner} must be positive semidefinite.")
    return 0.5 * (matrix + jnp.swapaxes(matrix, -1, -2))


def _kalman_drift_update(
    belief: GaussianBelief,
    observation: Array,
    observation_noise_variance: float,
    dt: float,
    /,
    *,
    belief_id: str,
) -> tuple[GaussianBelief, Array]:
    """Apply an exact conjugate Gaussian Kalman update via native linear solve."""
    dim = belief.dimension
    dtype = inexact_result_type(belief.mean, belief.covariance, observation)
    mean = belief.mean.astype(dtype)
    cov = belief.covariance.astype(dtype)
    obs = observation.astype(dtype)
    eye = jnp.eye(dim, dtype=dtype)
    obs_cov = (observation_noise_variance / dt) * eye
    innovation_cov = 0.5 * ((cov + obs_cov) + jnp.swapaxes(cov + obs_cov, -1, -2))
    policy = LinearSolvePolicy(DenseLU(), failure=FailurePolicy("status"))
    solve_result = solve(
        LinearSystem(
            DenseLinearOperator(
                innovation_cov,
                operator_id=f"{belief_id}:innovation-cov",
            ),
            problem_id=f"{belief_id}:kalman-gain",
        ),
        cov,
        policy=policy,
        rhs_layout=RHSLayout((dim,), names=("state-dimension",)),
    )
    kalman_gain = jnp.swapaxes(solve_result.value, -1, -2)
    posterior_mean = mean + kalman_gain @ (obs - mean)
    residual_factor = eye - kalman_gain
    joseph_cov = residual_factor @ cov @ jnp.swapaxes(
        residual_factor, -1, -2
    ) + kalman_gain @ obs_cov @ jnp.swapaxes(kalman_gain, -1, -2)
    posterior_cov = 0.5 * (joseph_cov + jnp.swapaxes(joseph_cov, -1, -2))
    solve_valid = (
        jnp.all(solve_result.successful)
        & jnp.all(jnp.isfinite(posterior_mean))
        & jnp.all(jnp.isfinite(posterior_cov))
    )
    if not bool(jax.device_get(solve_valid)):
        return belief, jnp.asarray(False, dtype=jnp.bool_)
    return GaussianBelief(posterior_mean, posterior_cov, belief_id=belief_id), solve_valid


def _informed_belief_probability(
    prior: float,
    uninformed_signal: float,
    informed_signal: float,
    effective_stage: int,
    aggressive_count: int,
    /,
) -> float:
    """Compute exact log-space Bernoulli-mixture posterior for informed order flow."""
    if prior <= 0.0:
        return 0.0
    if prior >= 1.0:
        return 1.0
    passive_count = effective_stage - aggressive_count
    log_uninformed = (
        np.log(1.0 - prior)
        + passive_count * np.log(1.0 - uninformed_signal)
        + aggressive_count * np.log(uninformed_signal)
    )
    log_informed = (
        np.log(prior)
        + passive_count * np.log(1.0 - informed_signal)
        + aggressive_count * np.log(informed_signal)
    )
    logit = float(log_informed - log_uninformed)
    if logit >= 0.0:
        return float(1.0 / (1.0 + np.exp(-logit)))
    exp_logit = float(np.exp(logit))
    return float(exp_logit / (1.0 + exp_logit))


def _build_bayesian_common_information_game(
    problem: BayesianMarketMakingProblem,
    posterior_drift_beliefs: tuple[GaussianBelief, ...],
    /,
) -> tuple[FiniteStateCommonInformationGame, Array, Array]:
    """Construct the exact Bayes-consistent finite common-information quoting game."""
    horizon = problem.time_grid.num_steps
    num_states = horizon + 1
    num_quotes = problem.half_spread_grid.shape[0]
    num_joint_actions = num_quotes * 2
    times = np.asarray(jax.device_get(problem.time_grid.times), dtype=np.float64)
    spreads = np.asarray(jax.device_get(problem.half_spread_grid), dtype=np.float64)
    p0 = problem.uninformed_signal_probability
    p1 = problem.informed_signal_probability
    gamma = problem.risk_aversion
    decay = problem.arrival_decay
    scale = problem.arrival_scale
    sigma_sq = problem.volatility * problem.volatility
    adverse = problem.adverse_selection_cost

    beliefs = np.empty((horizon + 1, num_states, 2), dtype=np.float64)
    for stage in range(horizon + 1):
        for state in range(num_states):
            eff_stage = max(stage, state)
            pi = _informed_belief_probability(
                problem.initial_informed_probability, p0, p1, eff_stage, state
            )
            beliefs[stage, state, 0] = 1.0 - pi
            beliefs[stage, state, 1] = pi

    type_transitions = np.zeros(
        (horizon, num_states, 2, num_joint_actions, 2), dtype=np.float64
    )
    type_transitions[:, :, 0, :, 0] = 1.0
    type_transitions[:, :, 1, :, 1] = 1.0

    obs_transitions = np.zeros(
        (horizon, num_states, 2, num_joint_actions, 2, num_states), dtype=np.float64
    )
    for stage in range(horizon):
        for state in range(num_states):
            if state <= stage:
                obs_transitions[stage, state, :, :, 0, state] = 1.0 - p0
                obs_transitions[stage, state, :, :, 0, state + 1] = p0
                obs_transitions[stage, state, :, :, 1, state] = 1.0 - p1
                obs_transitions[stage, state, :, :, 1, state + 1] = p1
            else:
                obs_transitions[stage, state, :, :, :, state] = 1.0

    as_base = (
        0.0 if gamma <= 1.0e-12 else float(np.log1p(gamma / decay) / gamma - 1.0 / decay)
    )
    stage_costs = np.zeros(
        (horizon, num_states, 2, num_joint_actions, 2), dtype=np.float64
    )
    baseline_half_spreads = np.empty((horizon,), dtype=np.float64)
    drift_quote_skews = np.empty((horizon,), dtype=np.float64)
    fill_rates = scale * np.exp(-decay * spreads)
    informed_surplus = (
        adverse * np.exp(-spreads / adverse)
        if adverse > 0.0
        else np.full_like(spreads, 1.0e-3)
    )

    for stage in range(horizon):
        dt = float(times[stage + 1] - times[stage])
        remaining = float(times[-1] - times[stage])
        # Use pre-action Kalman posterior incorporating drift_observations[0..stage].
        stage_belief = posterior_drift_beliefs[stage + 1]
        drift_mean = np.asarray(jax.device_get(stage_belief.mean), dtype=np.float64)
        drift_trace = float(
            np.trace(
                np.asarray(jax.device_get(stage_belief.covariance), dtype=np.float64)
            )
        )
        signed_drift = float(np.mean(drift_mean))
        drift_norm = float(np.linalg.norm(drift_mean))
        # Reservation-price skew and directional adverse-selection widening from posterior drift.
        drift_quote_skews[stage] = 0.5 * signed_drift * remaining
        drift_adverse = 0.5 * drift_norm * remaining
        risk_cost = (
            as_base + 0.5 * gamma * (sigma_sq + drift_trace) * remaining + drift_adverse
        )
        uninformed_mm_cost = -dt * fill_rates * (spreads - risk_cost)
        informed_mm_cost = -dt * fill_rates * (spreads - risk_cost - adverse)
        baseline_half_spreads[stage] = float(spreads[int(np.argmin(uninformed_mm_cost))])
        for quote_idx in range(num_quotes):
            passive_action = 2 * quote_idx
            aggressive_action = 2 * quote_idx + 1
            # Player 0 (market_maker) stage cost: adverse selection hits when flow is aggressive.
            stage_costs[stage, :, :, passive_action, 0] = uninformed_mm_cost[quote_idx]
            stage_costs[stage, :, :, aggressive_action, 0] = informed_mm_cost[quote_idx]
            # Player 1 (order_flow) stage cost: uninformed prefers passive; informed prefers aggressive.
            stage_costs[stage, :, 0, passive_action, 1] = 0.0
            stage_costs[stage, :, 0, aggressive_action, 1] = 1.0
            stage_costs[stage, :, 1, passive_action, 1] = 0.0
            stage_costs[stage, :, 1, aggressive_action, 1] = (
                -dt * informed_surplus[quote_idx]
            )

    terminal_costs = np.zeros((num_states, 2, 2), dtype=np.float64)
    game = FiniteStateCommonInformationGame(
        ("market_maker", "order_flow"),
        (1, 2),
        (num_quotes, 2),
        jnp.asarray(beliefs, dtype=jnp.float64),
        jnp.asarray(type_transitions, dtype=jnp.float64),
        jnp.asarray(obs_transitions, dtype=jnp.float64),
        jnp.asarray(stage_costs, dtype=jnp.float64),
        jnp.asarray(terminal_costs, dtype=jnp.float64),
        game_id=f"{problem.problem_id}:common-information-game",
    )
    return (
        game,
        jnp.asarray(baseline_half_spreads, dtype=jnp.float64),
        jnp.asarray(drift_quote_skews, dtype=jnp.float64),
    )


def _bayesian_equilibrium_selector(
    tie_break: BayesianQuoteTieBreak,
    problem_id: str,
    /,
) -> CommonInformationEquilibriumSelector:
    """Build a deterministic selector over pure Bayesian quoting equilibria."""

    def select(equilibria: CommonInformationStageEquilibria) -> int:
        candidates = np.asarray(
            jax.device_get(equilibria.equilibrium_indices), dtype=np.int64
        )
        mm_actions = np.asarray(
            jax.device_get(equilibria.prescriptions[0]), dtype=np.int64
        )[candidates, 0]
        mm_costs = np.asarray(
            jax.device_get(equilibria.expected_costs), dtype=np.float64
        )[candidates, 0]
        match tie_break:
            case "tightest":
                order = np.lexsort((candidates, mm_actions))
                return int(candidates[int(order[0])])
            case "widest":
                order = np.lexsort((candidates, -mm_actions))
                return int(candidates[int(order[0])])
            case "lowest_cost":
                order = np.lexsort((candidates, mm_costs))
                return int(candidates[int(order[0])])
            case _ as unreachable:
                assert_never(unreachable)

    return CommonInformationEquilibriumSelector(
        select,
        selector_id=f"{problem_id}:selector:{tie_break}",
    )


@final
class BayesianMarketMakingProblem(StrictModule):
    """Finite-horizon adverse-selection-aware Bayesian market-making problem."""

    time_grid: TimeGrid
    half_spread_grid: Array
    initial_drift_belief: GaussianBelief
    physical_law: PhysicalLaw | None
    initial_informed_probability: float = eqx.field(static=True)
    uninformed_signal_probability: float = eqx.field(static=True)
    informed_signal_probability: float = eqx.field(static=True)
    adverse_selection_cost: float = eqx.field(static=True)
    risk_aversion: float = eqx.field(static=True)
    volatility: float = eqx.field(static=True)
    arrival_scale: float = eqx.field(static=True)
    arrival_decay: float = eqx.field(static=True)
    drift_observation_noise: float = eqx.field(static=True)
    tie_break: BayesianQuoteTieBreak = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        time_grid: TimeGrid,
        half_spread_grid: ArrayLike,
        /,
        *,
        initial_informed_probability: float,
        uninformed_signal_probability: float = 0.25,
        informed_signal_probability: float = 0.75,
        adverse_selection_cost: float,
        risk_aversion: float = 0.1,
        volatility: float = 0.2,
        arrival_scale: float = 5.0,
        arrival_decay: float = 1.5,
        initial_drift_belief: GaussianBelief | None = None,
        drift_observation_noise: float = 1.0,
        tie_break: BayesianQuoteTieBreak = "lowest_cost",
        physical_law: PhysicalLaw | None = None,
        problem_id: str = "finance:execution:bayesian-market-making",
    ) -> None:
        if time_grid.num_steps < 1:
            raise ValueError("time_grid must contain at least one quoting stage.")
        grid = _strictly_increasing_positive_grid(half_spread_grid, "half_spread_grid")
        prior = _probability(initial_informed_probability, "initial_informed_probability")
        p0 = _probability(
            uninformed_signal_probability,
            "uninformed_signal_probability",
            strict_interior=True,
        )
        p1 = _probability(
            informed_signal_probability,
            "informed_signal_probability",
            strict_interior=True,
        )
        if p1 <= p0:
            raise ValueError(
                "informed_signal_probability must strictly exceed uninformed_signal_probability."
            )
        adverse = _nonnegative_float(adverse_selection_cost, "adverse_selection_cost")
        gamma = _nonnegative_float(risk_aversion, "risk_aversion")
        vol = _nonnegative_float(volatility, "volatility")
        scale = positive_finite_float(arrival_scale, "arrival_scale")
        decay = positive_finite_float(arrival_decay, "arrival_decay")
        obs_noise = positive_finite_float(
            drift_observation_noise, "drift_observation_noise"
        )
        selector_mode = parse(tie_break, BayesianQuoteTieBreak, "tie_break")
        identifier = _identifier(problem_id, "problem_id")
        drift_belief = (
            GaussianBelief(
                jnp.zeros((1,), dtype=jnp.float64),
                jnp.asarray([[0.01]], dtype=jnp.float64),
                belief_id=f"{identifier}:drift-prior",
            )
            if initial_drift_belief is None
            else initial_drift_belief
        )

        self.time_grid = time_grid
        self.half_spread_grid = grid
        self.initial_drift_belief = drift_belief
        self.physical_law = physical_law
        self.initial_informed_probability = prior
        self.uninformed_signal_probability = p0
        self.informed_signal_probability = p1
        self.adverse_selection_cost = adverse
        self.risk_aversion = gamma
        self.volatility = vol
        self.arrival_scale = scale
        self.arrival_decay = decay
        self.drift_observation_noise = obs_noise
        self.tie_break = selector_mode
        self.problem_id = identifier


@final
class BayesianMarketMakingResult(StrictModule):
    """Equilibrium quoting schedule, Bayesian posteriors, and native game evidence."""

    problem: BayesianMarketMakingProblem
    game_result: CommonInformationGameResult
    bayes_evidence: CommonInformationBayesEvidence
    posterior_drift_beliefs: tuple[GaussianBelief, ...]
    equilibrium_half_spreads: Array
    equilibrium_full_spreads: Array
    drift_quote_skews: Array
    equilibrium_bid_offsets: Array
    equilibrium_ask_offsets: Array
    baseline_uninformed_half_spreads: Array
    adverse_selection_spread_widening: Array
    posterior_informed_probabilities: Array
    initial_stage_half_spread: Array
    valid: Array
    problem_id: str = eqx.field(static=True)
    selector_id: str = eqx.field(static=True)
    physical_law_id: str | None = eqx.field(static=True)
    result_label: str = eqx.field(static=True)
    scope: str = eqx.field(static=True)
    candidate_evaluation_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    trade_emission: bool = eqx.field(static=True)


@checked
def solve_bayesian_market_making(
    problem: BayesianMarketMakingProblem,
    /,
    *,
    drift_observations: ArrayLike | None = None,
    incentive_tolerance: float = 1.0e-10,
    bayes_tolerance: float = 1.0e-7,
) -> BayesianMarketMakingResult:
    """Solve finite-horizon Bayesian adverse-selection quoting via common-information game."""
    horizon = problem.time_grid.num_steps
    drift_dim = problem.initial_drift_belief.dimension
    times = np.asarray(jax.device_get(problem.time_grid.times), dtype=np.float64)
    if drift_observations is None:
        obs_sequence = jnp.broadcast_to(
            problem.initial_drift_belief.mean[None, :], (horizon, drift_dim)
        )
    else:
        obs_sequence = _real_array(drift_observations, "drift_observations")
        if obs_sequence.shape != (horizon, drift_dim):
            raise ValueError(
                f"drift_observations must have shape ({horizon}, {drift_dim}); "
                f"got {obs_sequence.shape}."
            )
        if not bool(jnp.all(jnp.isfinite(obs_sequence))):
            raise ValueError("drift_observations must be finite.")

    beliefs_list: list[GaussianBelief] = [problem.initial_drift_belief]
    kalman_valid = jnp.asarray(True, dtype=jnp.bool_)
    for stage in range(horizon):
        dt = float(times[stage + 1] - times[stage])
        updated, stage_valid = _kalman_drift_update(
            beliefs_list[-1],
            obs_sequence[stage],
            problem.drift_observation_noise,
            dt,
            belief_id=f"{problem.problem_id}:drift-posterior:{stage + 1}",
        )
        kalman_valid = kalman_valid & stage_valid
        beliefs_list.append(updated)
    posterior_drift_beliefs = tuple(beliefs_list)

    game, baseline_half_spreads, drift_quote_skews = (
        _build_bayesian_common_information_game(problem, posterior_drift_beliefs)
    )
    selector = _bayesian_equilibrium_selector(problem.tie_break, problem.problem_id)
    game_result = solve_common_information_game(
        game,
        selector,
        incentive_tolerance=incentive_tolerance,
        bayes_tolerance=bayes_tolerance,
    )
    mm_action_indices = game_result.policy.prescriptions[0][..., 0]
    equilibrium_half_spreads = problem.half_spread_grid[mm_action_indices]
    equilibrium_full_spreads = 2.0 * equilibrium_half_spreads
    skew_broadcast = drift_quote_skews.astype(equilibrium_half_spreads.dtype)[:, None]
    equilibrium_bid_offsets = equilibrium_half_spreads - skew_broadcast
    equilibrium_ask_offsets = equilibrium_half_spreads + skew_broadcast
    adverse_widening = equilibrium_half_spreads - baseline_half_spreads[:, None]
    posterior_informed = game.common_beliefs[:, :, 1]
    bayes_consistent = jnp.all(game_result.bayes_evidence.common_belief_consistent)
    finite = (
        jnp.all(jnp.isfinite(equilibrium_half_spreads))
        & jnp.all(jnp.isfinite(equilibrium_bid_offsets))
        & jnp.all(jnp.isfinite(equilibrium_ask_offsets))
        & jnp.all(jnp.isfinite(adverse_widening))
        & jnp.all(jnp.isfinite(posterior_informed))
    )
    valid = game_result.valid & bayes_consistent & kalman_valid & finite
    return BayesianMarketMakingResult(
        problem=problem,
        game_result=game_result,
        bayes_evidence=game_result.bayes_evidence,
        posterior_drift_beliefs=posterior_drift_beliefs,
        equilibrium_half_spreads=equilibrium_half_spreads,
        equilibrium_full_spreads=equilibrium_full_spreads,
        drift_quote_skews=drift_quote_skews,
        equilibrium_bid_offsets=equilibrium_bid_offsets,
        equilibrium_ask_offsets=equilibrium_ask_offsets,
        baseline_uninformed_half_spreads=baseline_half_spreads,
        adverse_selection_spread_widening=adverse_widening,
        posterior_informed_probabilities=posterior_informed,
        initial_stage_half_spread=equilibrium_half_spreads[0, 0],
        valid=valid,
        problem_id=problem.problem_id,
        selector_id=selector.selector_id,
        physical_law_id=(
            None if problem.physical_law is None else problem.physical_law.law_id
        ),
        result_label=_BAYESIAN_RESULT_LABEL,
        scope="finite-horizon-pure-common-information-bayesian-quoting-candidate-only",
        candidate_evaluation_only=True,
        live_trading=False,
        trade_emission=False,
    )


@final
class GreekHedgeBandSpec(StrictModule):
    """Specification for discrete impulse-QVI Greek hedging band optimization."""

    impulse_targets: Array
    hedge_direction: Array | None
    exposure_bound: float = eqx.field(static=True)
    num_exposure_points: int = eqx.field(static=True)
    num_time_steps: int = eqx.field(static=True)
    fixed_hedge_cost: float = eqx.field(static=True)
    proportional_hedge_cost: float = eqx.field(static=True)
    terminal_penalty: float = eqx.field(static=True)
    exposure_diffusion_scale: float = eqx.field(static=True)
    residual_tolerance: float = eqx.field(static=True)
    refinement_absolute_tolerance: float = eqx.field(static=True)
    refinement_relative_tolerance: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        exposure_bound: float,
        num_exposure_points: int = 11,
        num_time_steps: int = 8,
        fixed_hedge_cost: float = 0.05,
        proportional_hedge_cost: float = 0.01,
        terminal_penalty: float = 0.5,
        exposure_diffusion_scale: float = 0.1,
        impulse_targets: ArrayLike | None = None,
        hedge_direction: ArrayLike | None = None,
        residual_tolerance: float = 1.0e-8,
        refinement_absolute_tolerance: float = 5.0e-2,
        refinement_relative_tolerance: float = 5.0e-2,
        spec_id: str = "finance:execution:greek-hedge-band",
    ) -> None:
        bound = positive_finite_float(exposure_bound, "exposure_bound")
        points = _positive_int(num_exposure_points, "num_exposure_points", minimum=5)
        steps = _positive_int(num_time_steps, "num_time_steps", minimum=1)
        fixed_cost = _nonnegative_float(fixed_hedge_cost, "fixed_hedge_cost")
        prop_cost = _nonnegative_float(proportional_hedge_cost, "proportional_hedge_cost")
        terminal = _nonnegative_float(terminal_penalty, "terminal_penalty")
        diffusion = _nonnegative_float(
            exposure_diffusion_scale, "exposure_diffusion_scale"
        )
        targets = (
            jnp.asarray([0.0], dtype=jnp.float64)
            if impulse_targets is None
            else _real_array(impulse_targets, "impulse_targets")
        )
        if targets.ndim != 1 or targets.size == 0:
            raise ValueError("impulse_targets must be a nonempty rank-one array.")
        host_targets = np.asarray(jax.device_get(targets), dtype=np.float64)
        if not np.all(np.isfinite(host_targets)) or np.any(np.abs(host_targets) > bound):
            raise ValueError(
                "impulse_targets must be finite and lie inside [-exposure_bound, exposure_bound]."
            )
        direction: Array | None
        if hedge_direction is None:
            direction = None
        else:
            direction = _real_array(hedge_direction, "hedge_direction")
            if direction.ndim != 1 or direction.size == 0:
                raise ValueError("hedge_direction must be a nonempty rank-one vector.")
            host_dir = np.asarray(jax.device_get(direction), dtype=np.float64)
            norm = float(np.linalg.norm(host_dir))
            if not np.all(np.isfinite(host_dir)) or norm <= 0.0:
                raise ValueError("hedge_direction must be finite with positive norm.")
            direction = direction / norm

        self.impulse_targets = targets
        self.hedge_direction = direction
        self.exposure_bound = bound
        self.num_exposure_points = points
        self.num_time_steps = steps
        self.fixed_hedge_cost = fixed_cost
        self.proportional_hedge_cost = prop_cost
        self.terminal_penalty = terminal
        self.exposure_diffusion_scale = diffusion
        self.residual_tolerance = _nonnegative_float(
            residual_tolerance, "residual_tolerance"
        )
        self.refinement_absolute_tolerance = _nonnegative_float(
            refinement_absolute_tolerance, "refinement_absolute_tolerance"
        )
        self.refinement_relative_tolerance = _nonnegative_float(
            refinement_relative_tolerance, "refinement_relative_tolerance"
        )
        self.spec_id = _identifier(spec_id, "spec_id")


@final
class TwoDealerCompetitionSpec(StrictModule):
    """Specification for coupled two-dealer feedback quoting equilibrium."""

    dealer_quote_grids: tuple[Array, Array]
    inventory_bound: float = eqx.field(static=True)
    num_inventory_points: int = eqx.field(static=True)
    num_time_steps: int = eqx.field(static=True)
    competition_intensity: float = eqx.field(static=True)
    inventory_diffusion: float = eqx.field(static=True)
    inventory_mean_reversion: float = eqx.field(static=True)
    terminal_penalty: float = eqx.field(static=True)
    update: CoupledHJBUpdate = eqx.field(static=True)
    maximum_iterations: int = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    fixed_point_tolerance: float = eqx.field(static=True)
    residual_tolerance: float = eqx.field(static=True)
    refinement_absolute_tolerance: float = eqx.field(static=True)
    refinement_relative_tolerance: float = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        dealer_quote_grids: Sequence[ArrayLike],
        /,
        *,
        inventory_bound: float = 1.0,
        num_inventory_points: int = 7,
        num_time_steps: int = 6,
        competition_intensity: float = 1.0,
        inventory_diffusion: float = 0.05,
        inventory_mean_reversion: float = 0.05,
        terminal_penalty: float = 0.25,
        update: CoupledHJBUpdate = "gauss_seidel",
        maximum_iterations: int = 20,
        damping: float = 1.0,
        fixed_point_tolerance: float = 0.0,
        residual_tolerance: float = 1.0e-8,
        refinement_absolute_tolerance: float = 5.0e-2,
        refinement_relative_tolerance: float = 5.0e-2,
        spec_id: str = "finance:execution:two-dealer-competition",
    ) -> None:
        raw_grids = tuple(dealer_quote_grids)
        if len(raw_grids) != 2:
            raise ValueError("dealer_quote_grids must provide exactly two dealer grids.")
        grid_0 = _strictly_increasing_positive_grid(raw_grids[0], "dealer_quote_grids[0]")
        grid_1 = _strictly_increasing_positive_grid(raw_grids[1], "dealer_quote_grids[1]")
        bound = positive_finite_float(inventory_bound, "inventory_bound")
        points = _positive_int(num_inventory_points, "num_inventory_points", minimum=5)
        steps = _positive_int(num_time_steps, "num_time_steps", minimum=2)
        beta = _nonnegative_float(competition_intensity, "competition_intensity")
        diffusion = _nonnegative_float(inventory_diffusion, "inventory_diffusion")
        reversion = _nonnegative_float(
            inventory_mean_reversion, "inventory_mean_reversion"
        )
        terminal = _nonnegative_float(terminal_penalty, "terminal_penalty")
        update_mode = parse(update, CoupledHJBUpdate, "update")
        max_iter = _positive_int(maximum_iterations, "maximum_iterations", minimum=1)
        damp = float(damping)
        if not isfinite(damp) or not 0.0 < damp <= 1.0:
            raise ValueError("damping must be finite and lie in (0, 1].")

        self.dealer_quote_grids = (grid_0, grid_1)
        self.inventory_bound = bound
        self.num_inventory_points = points
        self.num_time_steps = steps
        self.competition_intensity = beta
        self.inventory_diffusion = diffusion
        self.inventory_mean_reversion = reversion
        self.terminal_penalty = terminal
        self.update = update_mode
        self.maximum_iterations = max_iter
        self.damping = damp
        self.fixed_point_tolerance = _nonnegative_float(
            fixed_point_tolerance, "fixed_point_tolerance"
        )
        self.residual_tolerance = _nonnegative_float(
            residual_tolerance, "residual_tolerance"
        )
        self.refinement_absolute_tolerance = _nonnegative_float(
            refinement_absolute_tolerance, "refinement_absolute_tolerance"
        )
        self.refinement_relative_tolerance = _nonnegative_float(
            refinement_relative_tolerance, "refinement_relative_tolerance"
        )
        self.spec_id = _identifier(spec_id, "spec_id")


@final
class GreekTensorMarketMakingProblem(StrictModule):
    """Multi-asset/multi-strike quoting with full portfolio Greek risk tensor."""

    time_grid: TimeGrid
    greek_sensitivities: Array
    greek_covariance: Array
    inventories: Array
    arrival_scale: Array
    arrival_decay: Array
    adverse_selection_widening: Array
    hedge_band_spec: GreekHedgeBandSpec | None
    competition_spec: TwoDealerCompetitionSpec | None
    physical_law: PhysicalLaw | None
    risk_aversion: float = eqx.field(static=True)
    model: GreekQuotingModel = eqx.field(static=True)
    greek_names: tuple[str, ...] = eqx.field(static=True)
    instrument_ids: tuple[str, ...] = eqx.field(static=True)
    num_greeks: int = eqx.field(static=True)
    num_instruments: int = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        time_grid: TimeGrid,
        greek_sensitivities: ArrayLike,
        greek_covariance: ArrayLike,
        inventories: ArrayLike,
        /,
        *,
        risk_aversion: float,
        arrival_scale: ArrayLike,
        arrival_decay: ArrayLike,
        adverse_selection_widening: ArrayLike = 0.0,
        model: GreekQuotingModel = "avellaneda_stoikov",
        greek_names: Sequence[str] | None = None,
        instrument_ids: Sequence[str] | None = None,
        hedge_band_spec: GreekHedgeBandSpec | None = None,
        competition_spec: TwoDealerCompetitionSpec | None = None,
        physical_law: PhysicalLaw | None = None,
        problem_id: str = "finance:execution:greek-tensor-market-making",
    ) -> None:
        model_mode = parse(model, GreekQuotingModel, "model")
        sensitivities = _real_array(greek_sensitivities, "greek_sensitivities")
        if sensitivities.ndim != 2 or 0 in sensitivities.shape:
            raise ValueError(
                "greek_sensitivities must be a nonempty (num_greeks, num_instruments) matrix."
            )
        if not bool(jnp.all(jnp.isfinite(sensitivities))):
            raise ValueError("greek_sensitivities must be finite.")
        num_greeks = sensitivities.shape[0]
        num_instruments = sensitivities.shape[1]
        cov = _symmetric_psd_matrix(greek_covariance, num_greeks, "greek_covariance")
        inv = _real_array(inventories, "inventories")
        if inv.ndim < 1 or inv.shape[-1] != num_instruments:
            raise ValueError(
                f"inventories must have trailing axis ({num_instruments},); got {inv.shape}."
            )
        if not bool(jnp.all(jnp.isfinite(inv))):
            raise ValueError("inventories must be finite.")
        gamma = (
            positive_finite_float(risk_aversion, "risk_aversion")
            if model_mode == "glft"
            else _nonnegative_float(risk_aversion, "risk_aversion")
        )
        scale = _vector_parameter(
            arrival_scale, num_instruments, "arrival_scale", strictly_positive=True
        )
        decay = _vector_parameter(
            arrival_decay, num_instruments, "arrival_decay", strictly_positive=True
        )
        adverse = _vector_parameter(
            adverse_selection_widening,
            num_instruments,
            "adverse_selection_widening",
            strictly_positive=False,
        )
        if (
            hedge_band_spec is not None
            and hedge_band_spec.hedge_direction is not None
            and hedge_band_spec.hedge_direction.shape != (num_greeks,)
        ):
            raise ValueError(
                f"hedge_band_spec.hedge_direction must have shape ({num_greeks},)."
            )
        dtype = inexact_result_type(sensitivities, cov, inv, scale, decay, adverse)
        self.time_grid = time_grid
        self.greek_sensitivities = sensitivities.astype(dtype)
        self.greek_covariance = cov.astype(dtype)
        self.inventories = inv.astype(dtype)
        self.arrival_scale = scale.astype(dtype)
        self.arrival_decay = decay.astype(dtype)
        self.adverse_selection_widening = adverse.astype(dtype)
        self.hedge_band_spec = hedge_band_spec
        self.competition_spec = competition_spec
        self.physical_law = physical_law
        self.risk_aversion = gamma
        self.model = model_mode
        self.greek_names = _identifiers(greek_names, num_greeks, "greek", "greek_names")
        self.instrument_ids = _identifiers(
            instrument_ids, num_instruments, "instrument", "instrument_ids"
        )
        self.num_greeks = num_greeks
        self.num_instruments = num_instruments
        self.problem_id = _identifier(problem_id, "problem_id")


@final
class GreekTensorMarketMakingResult(StrictModule):
    """Multi-asset Greek-tensor quotes with optional impulse-QVI and coupled-HJB evidence."""

    problem: GreekTensorMarketMakingProblem
    portfolio_greeks: Array
    portfolio_risk_variance: Array
    inventory_risk_matrix: Array
    skew_matrix: Array
    reservation_price_adjustments: Array
    half_spreads: Array
    bid_offsets: Array
    ask_offsets: Array
    bid_intensities: Array
    ask_intensities: Array
    hedge_band_result: ImpulseQVIResult | None
    lower_hedge_thresholds: Array | None
    upper_hedge_thresholds: Array | None
    hedge_no_trade_widths: Array | None
    competition_result: DiscreteCoupledHJBResult | None
    finite: Array
    admissible: Array
    valid: Array
    model: GreekQuotingModel = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    physical_law_id: str | None = eqx.field(static=True)
    result_label: str = eqx.field(static=True)
    scope: str = eqx.field(static=True)
    candidate_evaluation_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    trade_emission: bool = eqx.field(static=True)


def _glft_riccati_matrix(
    omega: Array,
    gamma: float,
    arrival_scale: Array,
    arrival_decay: Array,
    /,
) -> Array:
    """Compute the symmetric PSD multi-asset GLFT stationary matrix M with M D M = Omega."""
    liquidity_capacity = (
        2.0
        * arrival_decay
        * arrival_scale
        / gamma
        * jnp.power(1.0 + gamma / arrival_decay, -(1.0 + arrival_decay / gamma))
    )
    sqrt_d = jnp.sqrt(liquidity_capacity)
    inv_sqrt_d = 1.0 / sqrt_d
    scaled = sqrt_d[:, None] * omega * sqrt_d[None, :]
    scaled = 0.5 * (scaled + jnp.swapaxes(scaled, -1, -2))
    spectrum = HermitianSpectrum(scaled)
    sqrt_eigenvalues = jnp.sqrt(
        jnp.maximum(spectrum.eigenvalues, jnp.asarray(0.0, dtype=scaled.dtype))
    )
    scaled_sqrt = (spectrum.eigenvectors * sqrt_eigenvalues[None, :]) @ jnp.swapaxes(
        spectrum.eigenvectors, -1, -2
    )
    matrix = inv_sqrt_d[:, None] * scaled_sqrt * inv_sqrt_d[None, :]
    return 0.5 * (matrix + jnp.swapaxes(matrix, -1, -2))


def _solve_greek_hedge_band(
    problem: GreekTensorMarketMakingProblem,
    spec: GreekHedgeBandSpec,
    /,
) -> tuple[ImpulseQVIResult, Array, Array, Array]:
    """Solve the 1D projected Greek-exposure discrete hedging-band QVI."""
    cov_host = np.asarray(jax.device_get(problem.greek_covariance), dtype=np.float64)
    if spec.hedge_direction is None:
        eigvals, eigvecs = np.linalg.eigh(cov_host)
        direction = eigvecs[:, -1]
        risk_variance = max(float(eigvals[-1]), 0.0)
    else:
        direction = np.asarray(jax.device_get(spec.hedge_direction), dtype=np.float64)
        risk_variance = max(float(direction @ cov_host @ direction), 0.0)

    spatial_grid = BoundedUniformGrid1D(
        -spec.exposure_bound, spec.exposure_bound, spec.num_exposure_points
    )
    dx = spatial_grid.spacing
    horizon_duration = float(
        jax.device_get(problem.time_grid.times[-1] - problem.time_grid.times[0])
    )
    diffusion_amp = spec.exposure_diffusion_scale * float(np.sqrt(risk_variance))
    min_cfl_steps = (
        int(np.ceil(horizon_duration * (diffusion_amp * diffusion_amp) / (0.8 * dx * dx)))
        if diffusion_amp > 0.0
        else 1
    )
    resolved_steps = max(spec.num_time_steps, min_cfl_steps, 1)
    qvi_times = jnp.linspace(
        problem.time_grid.t0,
        problem.time_grid.t1,
        resolved_steps + 1,
        dtype=jnp.float64,
    )
    qvi_time_grid = TimeGrid(qvi_times, time_id=f"{spec.spec_id}:time")
    points = np.asarray(jax.device_get(spatial_grid.points), dtype=np.float64)
    times_host = np.asarray(jax.device_get(qvi_times), dtype=np.float64)
    remaining = times_host[-1] - times_host
    holding_rate = 0.5 * problem.risk_aversion * risk_variance
    terminal = 0.5 * spec.terminal_penalty * np.square(points)
    boundary_base = 0.5 * spec.terminal_penalty * (spec.exposure_bound**2)
    boundary_profile = boundary_base + holding_rate * (spec.exposure_bound**2) * remaining
    boundary = np.column_stack((boundary_profile, boundary_profile))

    def drift(time: Array, state: Array, action: Array, args: object) -> float:
        del time, state, action, args
        return 0.0

    def diffusion(time: Array, state: Array, action: Array, args: object) -> float:
        del time, state, action, args
        return diffusion_amp

    def running_cost(time: Array, state: Array, action: Array, args: object) -> Array:
        del time, action, args
        return holding_rate * state * state

    def intervention_state(
        time: Array, state: Array, impulse: Array, args: object
    ) -> Array:
        del time, state, args
        return impulse

    def intervention_cost(
        time: Array, state: Array, impulse: Array, args: object
    ) -> Array:
        del time, args
        return spec.fixed_hedge_cost + spec.proportional_hedge_cost * jnp.abs(
            state - impulse
        )

    qvi_problem = BoundedImpulseQVIProblem(
        spatial_grid,
        qvi_time_grid,
        jnp.asarray([0.0], dtype=jnp.float64),
        spec.impulse_targets,
        jnp.asarray(terminal, dtype=jnp.float64),
        jnp.asarray(boundary, dtype=jnp.float64),
        drift,
        diffusion,
        running_cost,
        intervention_state,
        intervention_cost,
        problem_id=f"{problem.problem_id}:{spec.spec_id}",
    )
    qvi_plan = ImpulseQVIPlan(
        residual_tolerance=spec.residual_tolerance,
        refinement_absolute_tolerance=spec.refinement_absolute_tolerance,
        refinement_relative_tolerance=spec.refinement_relative_tolerance,
        plan_id=f"{problem.problem_id}:{spec.spec_id}:plan",
    )
    result = solve_impulse_qvi_reference(qvi_problem, qvi_plan)

    region = result.intervention_region[:, 1:-1]
    interior_points = spatial_grid.points[1:-1]
    no_trade = ~region
    any_no_trade = jnp.any(no_trade, axis=-1)
    lower_threshold = jnp.where(
        any_no_trade,
        jnp.min(jnp.where(no_trade, interior_points[None, :], jnp.inf), axis=-1),
        jnp.nan,
    )
    upper_threshold = jnp.where(
        any_no_trade,
        jnp.max(jnp.where(no_trade, interior_points[None, :], -jnp.inf), axis=-1),
        jnp.nan,
    )
    widths = upper_threshold - lower_threshold
    return result, lower_threshold, upper_threshold, widths


def _solve_two_dealer_competition(
    problem: GreekTensorMarketMakingProblem,
    omega: Array,
    spec: TwoDealerCompetitionSpec,
    /,
) -> DiscreteCoupledHJBResult:
    """Solve the coupled two-dealer strategic quoting equilibrium on a 1D inventory grid."""
    spatial_grid = BoundedUniformGrid1D(
        -spec.inventory_bound, spec.inventory_bound, spec.num_inventory_points
    )
    dx = spatial_grid.spacing
    horizon_duration = float(
        jax.device_get(problem.time_grid.times[-1] - problem.time_grid.times[0])
    )
    effective_variance = float(jax.device_get(jnp.mean(jnp.diag(omega))))
    arrival_scale = float(jax.device_get(jnp.mean(problem.arrival_scale)))
    arrival_decay = float(jax.device_get(jnp.mean(problem.arrival_decay)))
    adverse = float(jax.device_get(jnp.mean(problem.adverse_selection_widening)))
    gamma = problem.risk_aversion
    beta = spec.competition_intensity
    reversion = spec.inventory_mean_reversion
    diff_amp = spec.inventory_diffusion

    min_quote = min(
        float(jax.device_get(jnp.min(spec.dealer_quote_grids[0]))),
        float(jax.device_get(jnp.min(spec.dealer_quote_grids[1]))),
    )
    max_share = 2.0 if beta > 0.0 else 1.0
    max_fill_rate = arrival_scale * float(np.exp(-arrival_decay * min_quote)) * max_share
    max_drift = (reversion + max_fill_rate) * spec.inventory_bound
    cfl_rate = max_drift / dx + (diff_amp * diff_amp) / (dx * dx)
    min_cfl_steps = (
        int(np.ceil(horizon_duration * cfl_rate / 0.8)) if cfl_rate > 0.0 else 2
    )
    resolved_steps = max(spec.num_time_steps, min_cfl_steps, 2)
    hjb_times = jnp.linspace(
        problem.time_grid.t0,
        problem.time_grid.t1,
        resolved_steps + 1,
        dtype=jnp.float64,
    )
    hjb_time_grid = TimeGrid(hjb_times, time_id=f"{spec.spec_id}:time")

    points = np.asarray(jax.device_get(spatial_grid.points), dtype=np.float64)
    terminal_row = 0.5 * spec.terminal_penalty * np.square(points)
    terminal_values = np.stack((terminal_row, terminal_row), axis=0)
    boundary_val = 0.5 * spec.terminal_penalty * (spec.inventory_bound**2)
    boundary_values = np.full(
        (2, hjb_time_grid.num_times, 2), boundary_val, dtype=np.float64
    )

    def _dealer_fill_rate(player: int, joint_action: Array) -> Array:
        own = joint_action[player]
        rival = joint_action[1 - player]
        share = 2.0 / (1.0 + jnp.exp(beta * (own - rival)))
        return arrival_scale * jnp.exp(-arrival_decay * own) * share

    def drift(
        player: int, time: Array, state: Array, joint_action: Array, args: object
    ) -> Array:
        del time, args
        # Tighter quotes increase fill intensity and accelerate inventory unwinding,
        # coupling equilibrium dealer quotes directly to inventory state and horizon.
        fill_rate = _dealer_fill_rate(player, joint_action)
        return -(reversion + fill_rate) * state

    def diffusion(
        player: int, time: Array, state: Array, joint_action: Array, args: object
    ) -> float:
        del player, time, state, joint_action, args
        return diff_amp

    def running_cost(
        player: int, time: Array, state: Array, joint_action: Array, args: object
    ) -> Array:
        del time, args
        own = joint_action[player]
        fill_rate = _dealer_fill_rate(player, joint_action)
        return 0.5 * gamma * effective_variance * state * state - fill_rate * (
            own - adverse
        )

    hjb_problem = DiscreteCoupledHJBProblem(
        spatial_grid,
        hjb_time_grid,
        spec.dealer_quote_grids,
        jnp.asarray(terminal_values, dtype=jnp.float64),
        jnp.asarray(boundary_values, dtype=jnp.float64),
        drift,
        diffusion,
        running_cost,
        problem_id=f"{problem.problem_id}:{spec.spec_id}",
    )
    hjb_plan = CoupledHJBPolicyIterationPlan(
        maximum_iterations=spec.maximum_iterations,
        fixed_point_tolerance=spec.fixed_point_tolerance,
        damping=spec.damping,
        update=spec.update,
        plan_id=f"{problem.problem_id}:{spec.spec_id}:plan",
    )
    return solve_coupled_hjb_reference(
        hjb_problem,
        hjb_plan,
        residual_tolerance=spec.residual_tolerance,
        refinement_absolute_tolerance=spec.refinement_absolute_tolerance,
        refinement_relative_tolerance=spec.refinement_relative_tolerance,
    )


@checked
def solve_greek_tensor_market_making(
    problem: GreekTensorMarketMakingProblem,
    /,
) -> GreekTensorMarketMakingResult:
    """Compute multi-asset Greek-tensor optimal quotes with optional QVI/HJB coupling."""
    sensitivities = problem.greek_sensitivities
    cov = problem.greek_covariance
    inventories = problem.inventories
    gamma = problem.risk_aversion
    scale = problem.arrival_scale
    decay = problem.arrival_decay
    adverse = problem.adverse_selection_widening

    omega = sensitivities.T @ cov @ sensitivities
    omega = 0.5 * (omega + jnp.swapaxes(omega, -1, -2))
    portfolio_greeks = ein.contract("gn,...n->...g", sensitivities, inventories)
    portfolio_risk_variance = ein.contract(
        "...g,gh,...h->...", portfolio_greeks, cov, portfolio_greeks
    )
    remaining = (problem.time_grid.times[-1] - problem.time_grid.times).astype(
        omega.dtype
    )
    batch_shape = inventories.shape[:-1]
    batch_expand = (1,) * len(batch_shape)

    match problem.model:
        case "avellaneda_stoikov":
            skew_matrix = omega
            marginal_risk = ein.contract("ij,...j->...i", omega, inventories)
            if gamma <= 1.0e-12:
                base_spread = 1.0 / decay
                half_spreads = jnp.broadcast_to(
                    base_spread[None, :], (remaining.shape[0], problem.num_instruments)
                )
            else:
                base_spread = jnp.log1p(gamma / decay) / gamma
                half_spreads = (
                    base_spread[None, :]
                    + 0.5 * gamma * remaining[:, None] * jnp.diag(omega)[None, :]
                )
            reservation_adjustments = (
                -gamma
                * remaining.reshape((remaining.shape[0],) + batch_expand + (1,))
                * marginal_risk[None, ...]
            )
            effective_half = (half_spreads + adverse[None, :]).reshape(
                (remaining.shape[0],) + batch_expand + (problem.num_instruments,)
            )
            bid_offsets = effective_half - reservation_adjustments
            ask_offsets = effective_half + reservation_adjustments
        case "glft":
            skew_matrix = _glft_riccati_matrix(omega, gamma, scale, decay)
            base_spread = jnp.log1p(gamma / decay) / gamma
            half_row = base_spread + 0.5 * jnp.diag(skew_matrix)
            half_spreads = jnp.broadcast_to(
                half_row[None, :], (remaining.shape[0], problem.num_instruments)
            )
            skew_term = ein.contract("ij,...j->...i", skew_matrix, inventories)
            reservation_adjustments = jnp.broadcast_to(
                -skew_term[None, ...],
                (remaining.shape[0],) + batch_shape + (problem.num_instruments,),
            )
            effective_half = (half_spreads + adverse[None, :]).reshape(
                (remaining.shape[0],) + batch_expand + (problem.num_instruments,)
            )
            bid_offsets = effective_half - reservation_adjustments
            ask_offsets = effective_half + reservation_adjustments
        case _ as unreachable:
            assert_never(unreachable)

    decay_view = decay.reshape((1,) + batch_expand + (problem.num_instruments,))
    scale_view = scale.reshape((1,) + batch_expand + (problem.num_instruments,))
    bid_intensities = scale_view * jnp.exp(-decay_view * bid_offsets)
    ask_intensities = scale_view * jnp.exp(-decay_view * ask_offsets)

    hedge_band_result: ImpulseQVIResult | None = None
    lower_thresholds: Array | None = None
    upper_thresholds: Array | None = None
    no_trade_widths: Array | None = None
    if problem.hedge_band_spec is not None:
        (
            hedge_band_result,
            lower_thresholds,
            upper_thresholds,
            no_trade_widths,
        ) = _solve_greek_hedge_band(problem, problem.hedge_band_spec)

    competition_result: DiscreteCoupledHJBResult | None = None
    if problem.competition_spec is not None:
        competition_result = _solve_two_dealer_competition(
            problem, omega, problem.competition_spec
        )

    finite = (
        jnp.all(jnp.isfinite(portfolio_greeks))
        & jnp.all(jnp.isfinite(portfolio_risk_variance))
        & jnp.all(jnp.isfinite(reservation_adjustments))
        & jnp.all(jnp.isfinite(bid_offsets))
        & jnp.all(jnp.isfinite(ask_offsets))
        & jnp.all(jnp.isfinite(bid_intensities))
        & jnp.all(jnp.isfinite(ask_intensities))
    )
    admissible = jnp.all(bid_offsets >= 0.0) & jnp.all(ask_offsets >= 0.0)
    valid = finite
    if hedge_band_result is not None:
        valid = valid & hedge_band_result.successful
    if competition_result is not None:
        valid = valid & competition_result.successful

    return GreekTensorMarketMakingResult(
        problem=problem,
        portfolio_greeks=portfolio_greeks,
        portfolio_risk_variance=portfolio_risk_variance,
        inventory_risk_matrix=omega,
        skew_matrix=skew_matrix,
        reservation_price_adjustments=reservation_adjustments,
        half_spreads=half_spreads,
        bid_offsets=bid_offsets,
        ask_offsets=ask_offsets,
        bid_intensities=bid_intensities,
        ask_intensities=ask_intensities,
        hedge_band_result=hedge_band_result,
        lower_hedge_thresholds=lower_thresholds,
        upper_hedge_thresholds=upper_thresholds,
        hedge_no_trade_widths=no_trade_widths,
        competition_result=competition_result,
        finite=finite,
        admissible=admissible,
        valid=valid,
        model=problem.model,
        problem_id=problem.problem_id,
        physical_law_id=(
            None if problem.physical_law is None else problem.physical_law.law_id
        ),
        result_label=_GREEK_RESULT_LABEL,
        scope="greek-tensor-closed-form-and-optional-bounded-qvi-coupled-hjb-candidate-only",
        candidate_evaluation_only=True,
        live_trading=False,
        trade_emission=False,
    )


__all__ = [
    "BayesianMarketMakingProblem",
    "BayesianMarketMakingResult",
    "BayesianQuoteTieBreak",
    "GreekHedgeBandSpec",
    "GreekQuotingModel",
    "GreekTensorMarketMakingProblem",
    "GreekTensorMarketMakingResult",
    "TwoDealerCompetitionSpec",
    "solve_bayesian_market_making",
    "solve_greek_tensor_market_making",
]
