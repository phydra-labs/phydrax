#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Multi-desk crowding equilibria versus centralized Central Risk Book (CRB) planner."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from operator import index
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._dtype_names import inexact_result_type
from ..._strict import StrictModule
from ..._validation import positive_finite_float
from ...control._dynamics import DiscreteControlDynamics
from ...control._lqr import (
    AffineFeedbackPolicy,
    finite_horizon_lqr,
    FiniteHorizonLQRResult,
)
from ...control._trajectory_optimization import (
    BoundedPathConstraint,
    TrajectoryOptimizationView,
)
from ...control.games._constraints import (
    evaluate_game_feasibility,
    GameConstraintBlock,
    GameConstraintScope,
    GameConstraintSite,
    OpenLoopGameConstraints,
)
from ...control.games._generalized_nash import (
    FiniteHorizonLQOpenLoopGNEProblem,
    OpenLoopGNEResult,
    solve_open_loop_gne,
)
from ...control.games._ilq import LocalNominalNashResult, solve_ilq_feedback_game
from ...control.games._layout import PlayerControlPartition
from ...control.games._linear_quadratic import (
    finite_horizon_lq_feedback_nash,
    FiniteHorizonLQFeedbackNashResult,
)
from ...control.games._mean_field import (
    FrozenLawBestResponseProblem,
    FrozenLawBestResponseResult,
    solve_frozen_law_best_response,
)
from ...control.games._mean_field_common_noise import (
    CommonNoiseMeanFieldPlan,
    CommonNoiseMeanFieldProblem,
    CommonNoiseMeanFieldResult,
    solve_common_noise_mean_field_fixed_point,
)
from ...control.games._mean_field_constraints import (
    ConstrainedMeanFieldGamePlan,
    ConstrainedMeanFieldGameProblem,
    ConstrainedMeanFieldGameResult,
    MeanFieldAggregateConstraintDerivativeEvidence,
    MeanFieldConstraintConcept,
    MeanFieldIndividualConstraintEvidence,
    solve_constrained_mean_field_game,
)
from ...control.games._mean_field_fixed_point import MeanFieldGameFixedPointProblem
from ...control.games._multiplicative_lq import (
    finite_horizon_multiplicative_lq_feedback_nash,
    FiniteHorizonMultiplicativeLQFeedbackNashResult,
)
from ...control.games._nonlinear import (
    DeterministicFeedbackGameProblem,
    ILQGameScaling,
)
from ...control.stochastic._mean_field_control import (
    evaluate_mean_field_control_planner,
    MeanFieldControlProblem,
    MeanFieldControlResult,
    MeanFieldExternality,
)
from ...dynamics import (
    DiscreteStepContext,
    DiscreteSystem,
    InputLayout,
    StateLayout,
    TimeGrid,
)
from ...linalg import (
    DenseLinearOperator,
    DenseLU,
    FailurePolicy,
    LinearSolvePolicy,
    LinearSystem,
    solve,
)
from ...optim import (
    ConvexProgramResult,
    ConvexSolvePolicy,
    ConvexTermination,
    QuadraticProgram,
    solve_quadratic_program,
)
from ...stochastic import (
    adapt_mean_field_control_bsde,
    BSDEPathBatch,
    EmpiricalMeanField,
    MeanFieldBSDEControlAdapter,
    MeanFieldBSDEProblem,
    MeanFieldSnapshot,
)
from ...typing import checked, parse
from ..core import PhysicalLaw


type CrowdingEquilibriumMode = Literal[
    "open_loop_gne",
    "feedback_nash",
    "common_noise_mfg",
    "constrained_mfg",
    "ilq_feedback",
]
type _ILQStageCostFn = Callable[[DiscreteStepContext, Array, Array, object], Array]
type _ILQTerminalCostFn = Callable[[Array, Array, object], Array]

_RESULT_LABEL = "CRB_VS_CROWDING_EQUILIBRIUM_CANDIDATE"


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


def _positive_int(value: int, owner: str, /, *, minimum: int = 1) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{owner} must be an integer, not a boolean.")
    resolved = index(value)
    if resolved < minimum:
        raise ValueError(f"{owner} must be at least {minimum}.")
    return resolved


def _real_vector(value: ArrayLike, owner: str, /, *, minimum_size: int = 1) -> Array:
    array = jnp.asarray(value)
    if jnp.issubdtype(array.dtype, jnp.complexfloating) or array.dtype == jnp.dtype(
        jnp.bool_
    ):
        raise TypeError(f"{owner} must be real-valued numeric.")
    array = array.astype(inexact_result_type(array))
    if array.ndim != 1 or array.shape[0] < minimum_size:
        raise ValueError(
            f"{owner} must be a rank-one vector of length at least {minimum_size}."
        )
    if not bool(jnp.all(jnp.isfinite(array))):
        raise ValueError(f"{owner} must be finite.")
    return array


def _solve_dense_vector(
    matrix: Array, rhs: Array, problem_id: str, /
) -> tuple[Array, Array]:
    policy = LinearSolvePolicy(DenseLU(), failure=FailurePolicy("status"))
    result = solve(
        LinearSystem(
            DenseLinearOperator(matrix, operator_id=f"{problem_id}:operator"),
            problem_id=problem_id,
        ),
        rhs,
        policy=policy,
    )
    ok = jnp.all(result.successful) & jnp.all(jnp.isfinite(result.value))
    return result.value, ok


def _safe_ratio(
    numerator: Array,
    denominator: Array,
    /,
    *,
    tol: float = 1.0e-12,
) -> Array:
    """Compute elementwise numerator / denominator while guarding denominator -> 0."""
    dtype = inexact_result_type(numerator, denominator)
    num = numerator.astype(dtype)
    den = denominator.astype(dtype)
    threshold = jnp.asarray(tol, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    safe = jnp.abs(den) > threshold
    safe_den = jnp.where(safe, den, one)
    return jnp.where(safe, num / safe_den, zero)


def _qp_policy() -> ConvexSolvePolicy:
    return ConvexSolvePolicy(
        termination=ConvexTermination(
            absolute=1.0e-10, relative=1.0e-10, maximum_steps=400
        )
    )


@final
class CommonNoiseFireSaleDiagnostics(StrictModule):
    """Per-scenario conditional execution cost and fire-sale sensitivity evidence."""

    scenario_shocks: Array
    scenario_probabilities: Array
    scenario_selfish_costs: Array
    scenario_crb_costs: Array
    scenario_peak_rates: Array
    scenario_price_of_anarchy: Array
    fire_sale_cost_sensitivity: Array
    fire_sale_crb_sensitivity: Array
    fire_sale_poa_amplification: Array
    scenario_ids: tuple[str, ...] = eqx.field(static=True)


@final
class MultiDeskCrowdingProblem(StrictModule):
    """Multi-desk liquidation/rebalancing game with cross-impact crowding externalities."""

    time_grid: TimeGrid
    initial_inventories: Array
    common_noise_shocks: Array
    common_noise_probabilities: Array
    physical_law: PhysicalLaw | None
    own_impact: float = eqx.field(static=True)
    cross_impact: float = eqx.field(static=True)
    permanent_impact: float = eqx.field(static=True)
    inventory_risk: float = eqx.field(static=True)
    crowding_risk: float = eqx.field(static=True)
    terminal_penalty: float = eqx.field(static=True)
    aggregate_flow_cap: float | None = eqx.field(static=True)
    desk_flow_cap: float | None = eqx.field(static=True)
    multiplicative_state_volatility: float = eqx.field(static=True)
    multiplicative_control_volatility: float = eqx.field(static=True)
    nonlinear_impact_weight: float = eqx.field(static=True)
    num_mfg_particles: int = eqx.field(static=True)
    desk_ids: tuple[str, ...] = eqx.field(static=True)
    scenario_ids: tuple[str, ...] = eqx.field(static=True)
    num_desks: int = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        time_grid: TimeGrid,
        initial_inventories: ArrayLike,
        /,
        *,
        own_impact: float = 1.0,
        cross_impact: float = 0.5,
        permanent_impact: float = 0.2,
        inventory_risk: float = 1.0,
        crowding_risk: float = 0.2,
        terminal_penalty: float = 4.0,
        aggregate_flow_cap: float | None = None,
        desk_flow_cap: float | None = None,
        multiplicative_state_volatility: float = 0.0,
        multiplicative_control_volatility: float = 0.0,
        nonlinear_impact_weight: float = 0.0,
        common_noise_shocks: ArrayLike | None = None,
        common_noise_probabilities: ArrayLike | None = None,
        num_mfg_particles: int = 6,
        desk_ids: Sequence[str] | None = None,
        scenario_ids: Sequence[str] | None = None,
        physical_law: PhysicalLaw | None = None,
        problem_id: str = "finance:execution:multi-desk-crowding",
    ) -> None:
        if time_grid.num_steps < 1:
            raise ValueError("time_grid must contain at least one execution interval.")
        inventories = _real_vector(
            initial_inventories, "initial_inventories", minimum_size=2
        )
        num_desks = inventories.shape[0]
        eta = positive_finite_float(own_impact, "own_impact")
        cross = _nonnegative_float(cross_impact, "cross_impact")
        if cross >= eta:
            raise ValueError(
                "cross_impact must be strictly smaller than own_impact for social convexity."
            )
        perm = _nonnegative_float(permanent_impact, "permanent_impact")
        inv_risk = positive_finite_float(inventory_risk, "inventory_risk")
        crowd_risk = _nonnegative_float(crowding_risk, "crowding_risk")
        if crowd_risk >= inv_risk:
            raise ValueError(
                "crowding_risk must be strictly smaller than inventory_risk for PSD state risk."
            )
        term = positive_finite_float(terminal_penalty, "terminal_penalty")
        if term < perm:
            raise ValueError(
                "terminal_penalty must be at least permanent_impact for convex liquidation."
            )
        agg_cap = (
            None
            if aggregate_flow_cap is None
            else positive_finite_float(aggregate_flow_cap, "aggregate_flow_cap")
        )
        local_cap = (
            None
            if desk_flow_cap is None
            else positive_finite_float(desk_flow_cap, "desk_flow_cap")
        )
        mult_state = _nonnegative_float(
            multiplicative_state_volatility, "multiplicative_state_volatility"
        )
        mult_control = _nonnegative_float(
            multiplicative_control_volatility, "multiplicative_control_volatility"
        )
        nl_weight = _nonnegative_float(nonlinear_impact_weight, "nonlinear_impact_weight")
        shocks = (
            jnp.asarray([0.0, 0.3], dtype=jnp.float64)
            if common_noise_shocks is None
            else _real_vector(common_noise_shocks, "common_noise_shocks", minimum_size=2)
        )
        probs = (
            jnp.asarray([0.5, 0.5], dtype=jnp.float64)
            if common_noise_probabilities is None
            else _real_vector(
                common_noise_probabilities,
                "common_noise_probabilities",
                minimum_size=2,
            )
        )
        if probs.shape != shocks.shape:
            raise ValueError(
                "common_noise_probabilities must match common_noise_shocks shape."
            )
        probs_host = np.asarray(jax.device_get(probs), dtype=np.float64)
        if np.any(probs_host < 0.0) or not np.isclose(
            float(np.sum(probs_host)), 1.0, rtol=1.0e-6, atol=1.0e-8
        ):
            raise ValueError(
                "common_noise_probabilities must be nonnegative and sum to one."
            )
        probs = (probs / jnp.sum(probs)).astype(jnp.float64)
        particles = _positive_int(num_mfg_particles, "num_mfg_particles", minimum=4)
        dtype = inexact_result_type(inventories, shocks, probs)

        self.time_grid = time_grid
        self.initial_inventories = inventories.astype(dtype)
        self.common_noise_shocks = shocks.astype(dtype)
        self.common_noise_probabilities = probs.astype(dtype)
        self.physical_law = physical_law
        self.own_impact = eta
        self.cross_impact = cross
        self.permanent_impact = perm
        self.inventory_risk = inv_risk
        self.crowding_risk = crowd_risk
        self.terminal_penalty = term
        self.aggregate_flow_cap = agg_cap
        self.desk_flow_cap = local_cap
        self.multiplicative_state_volatility = mult_state
        self.multiplicative_control_volatility = mult_control
        self.nonlinear_impact_weight = nl_weight
        self.num_mfg_particles = particles
        self.desk_ids = _identifiers(desk_ids, num_desks, "desk", "desk_ids")
        self.scenario_ids = _identifiers(
            scenario_ids, shocks.shape[0], "scenario", "scenario_ids"
        )
        self.num_desks = num_desks
        self.problem_id = _identifier(problem_id, "problem_id")


@final
class CRBInternalizationResult(StrictModule):
    """Selfish multi-desk equilibrium versus CRB planner, PoA, and Pigouvian transfer prices."""

    problem: MultiDeskCrowdingProblem
    selfish_controls: Array
    selfish_inventories: Array
    selfish_desk_costs: Array
    selfish_total_cost: Array
    crb_controls: Array
    crb_inventories: Array
    crb_desk_costs: Array
    crb_total_cost: Array
    price_of_anarchy: Array
    crowding_tax: Array
    pigouvian_transfer_prices: Array
    internalized_controls: Array
    internalized_total_cost: Array
    internalized_cost_reduction: Array
    open_loop_gne_result: OpenLoopGNEResult | None
    feedback_nash_result: (
        FiniteHorizonLQFeedbackNashResult
        | FiniteHorizonMultiplicativeLQFeedbackNashResult
        | None
    )
    common_noise_mfg_result: CommonNoiseMeanFieldResult | None
    constrained_mfg_result: ConstrainedMeanFieldGameResult | None
    ilq_feedback_result: LocalNominalNashResult | None
    crb_lqr_result: FiniteHorizonLQRResult | None
    crb_qp_result: ConvexProgramResult | None
    crb_ilq_result: LocalNominalNashResult | None
    crb_mfc_result: MeanFieldControlResult | None
    fire_sale_diagnostics: CommonNoiseFireSaleDiagnostics | None
    valid: Array
    mode: CrowdingEquilibriumMode = eqx.field(static=True)
    problem_id: str = eqx.field(static=True)
    physical_law_id: str | None = eqx.field(static=True)
    result_label: str = eqx.field(static=True)
    scope: str = eqx.field(static=True)
    candidate_evaluation_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    trade_emission: bool = eqx.field(static=True)


def _step_durations(time_grid: TimeGrid, dtype: jnp.dtype, /) -> Array:
    return jnp.diff(time_grid.times).astype(dtype)


def _rollout_linear_inventories(q0: Array, controls: Array, dt: Array, /) -> Array:
    """Pure-JAX linear inventory rollout q[k+1] = q[k] - dt[k] * u[k]."""

    def step(q: Array, inputs: tuple[Array, Array]) -> tuple[Array, Array]:
        u_k, dt_k = inputs
        q_next = q - dt_k * u_k
        return q_next, q_next

    _, next_states = jax.lax.scan(step, q0, (controls, dt))
    return jnp.concatenate((q0[None, ...], next_states), axis=0)


def _rollout_affine_policy(
    q0: Array,
    feedback_gain: Array,
    feedforward: Array,
    dt: Array,
    /,
) -> tuple[Array, Array]:
    """Pure-JAX closed-loop rollout of affine policy u[k] = K[k] q[k] + k[k]."""

    def step(
        q: Array, inputs: tuple[Array, Array, Array]
    ) -> tuple[Array, tuple[Array, Array]]:
        gain_k, bias_k, dt_k = inputs
        u_k = gain_k @ q + bias_k
        q_next = q - dt_k * u_k
        return q_next, (u_k, q_next)

    _, (controls, next_states) = jax.lax.scan(step, q0, (feedback_gain, feedforward, dt))
    inventories = jnp.concatenate((q0[None, :], next_states), axis=0)
    return controls, inventories


def _finite_desk_costs(
    problem: MultiDeskCrowdingProblem,
    controls: Array,
    /,
    *,
    include_nonlinear: bool = False,
) -> Array:
    """Evaluate exact per-desk execution costs J_i(u) for all N desks (pure JAX)."""
    dt = _step_durations(problem.time_grid, controls.dtype)
    inventories = _rollout_linear_inventories(problem.initial_inventories, controls, dt)
    q_stage = inventories[:-1]
    q_terminal = inventories[-1]
    n = problem.num_desks
    peer_denom = float(n - 1)
    desk_denom = float(n)
    q_sum = jnp.sum(q_stage, axis=-1, keepdims=True)
    u_sum = jnp.sum(controls, axis=-1, keepdims=True)
    q_peer_mean = (q_sum - q_stage) / peer_denom
    u_peer_mean = (u_sum - controls) / peer_denom
    u_avg = u_sum / desk_denom

    stage_cost = dt[:, None] * (
        0.5 * problem.inventory_risk * jnp.square(q_stage)
        + 0.5 * problem.crowding_risk * q_stage * q_peer_mean
        + problem.own_impact * jnp.square(controls)
        + problem.cross_impact * controls * u_peer_mean
        + problem.permanent_impact * q_stage * u_avg
    )
    if include_nonlinear and problem.nonlinear_impact_weight > 0.0:
        ratio = problem.cross_impact / problem.own_impact
        stage_cost = stage_cost + dt[:, None] * (
            0.25 * problem.nonlinear_impact_weight * jnp.power(controls, 4)
            + 0.5
            * problem.nonlinear_impact_weight
            * ratio
            * jnp.square(controls)
            * jnp.square(u_peer_mean)
        )
    terminal_cost = 0.5 * problem.terminal_penalty * jnp.square(q_terminal)
    return jnp.sum(stage_cost, axis=0) + terminal_cost


def _finite_pigouvian_prices(
    problem: MultiDeskCrowdingProblem,
    crb_controls: Array,
    /,
    *,
    include_nonlinear: bool = False,
) -> Array:
    """Compute exact Pigouvian marginal externality tau_{k,i} = (1/dt_k) sum_{j!=i} dJ_j/du_{k,i}."""
    dt = _step_durations(problem.time_grid, crb_controls.dtype)
    jacobian = jax.jacrev(
        lambda u: _finite_desk_costs(problem, u, include_nonlinear=include_nonlinear)
    )(crb_controls)
    total_grad = jnp.sum(jacobian, axis=0)
    own_grad = ein.contract("iki->ki", jacobian)
    externality = total_grad - own_grad
    return externality / dt[:, None]


def _build_finite_lq_matrices(
    problem: MultiDeskCrowdingProblem,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Assemble exact per-desk and social CRB finite-horizon LQ matrices."""
    dtype = problem.initial_inventories.dtype
    dt = _step_durations(problem.time_grid, dtype)
    horizon = problem.time_grid.num_steps
    n = problem.num_desks
    eye = jnp.eye(n, dtype=dtype)
    ones = jnp.ones((n, n), dtype=dtype)
    off_diag = ones - eye

    a = jnp.broadcast_to(eye[None, :, :], (horizon, n, n))
    b = -dt[:, None, None] * eye[None, :, :]

    q_players = np.zeros((n, horizon, n, n), dtype=np.float64)
    r_players = np.zeros((n, horizon, n, n), dtype=np.float64)
    cross_players = np.zeros((n, horizon, n, n), dtype=np.float64)
    q_term_players = np.zeros((n, n, n), dtype=np.float64)
    dt_host = np.asarray(jax.device_get(dt), dtype=np.float64)
    peer_scale = 1.0 / float(n - 1)
    desk_scale = 1.0 / float(n)
    for player in range(n):
        q_term_players[player, player, player] = problem.terminal_penalty
        for step in range(horizon):
            step_dt = dt_host[step]
            q_players[player, step, player, player] = problem.inventory_risk * step_dt
            r_players[player, step, player, player] = 2.0 * problem.own_impact * step_dt
            for other in range(n):
                cross_players[player, step, player, other] = (
                    problem.permanent_impact * desk_scale * step_dt
                )
                if other != player:
                    q_players[player, step, player, other] = (
                        0.5 * problem.crowding_risk * peer_scale * step_dt
                    )
                    q_players[player, step, other, player] = (
                        0.5 * problem.crowding_risk * peer_scale * step_dt
                    )
                    r_players[player, step, player, other] = (
                        problem.cross_impact * peer_scale * step_dt
                    )
                    r_players[player, step, other, player] = (
                        problem.cross_impact * peer_scale * step_dt
                    )

    # Exact social CRB matrices using the telescoping permanent-impact identity
    # (zero state-control cross term, strictly PD Q_crb and R_crb, PSD Q_T_crb).
    q_crb = (
        dt[:, None, None]
        * (
            problem.inventory_risk * eye + (problem.crowding_risk * peer_scale) * off_diag
        )[None, :, :]
    )
    r_crb = (
        dt[:, None, None]
        * (
            2.0 * problem.own_impact * eye
            + (2.0 * problem.cross_impact * peer_scale) * off_diag
        )[None, :, :]
        + (problem.permanent_impact * desk_scale)
        * jnp.square(dt)[:, None, None]
        * ones[None, :, :]
    )
    q_term_crb = (
        problem.terminal_penalty * eye - (problem.permanent_impact * desk_scale) * ones
    )
    terminal_const_crb = (
        0.5
        * problem.permanent_impact
        * desk_scale
        * jnp.square(jnp.sum(problem.initial_inventories))
    )
    return (
        a,
        b,
        jnp.asarray(q_players, dtype=dtype),
        jnp.asarray(r_players, dtype=dtype),
        jnp.asarray(q_term_players, dtype=dtype),
        jnp.asarray(cross_players, dtype=dtype),
        q_crb,
        r_crb,
        q_term_crb,
        terminal_const_crb,
    )


def _build_gne_constraints(
    problem: MultiDeskCrowdingProblem,
    partition: PlayerControlPartition,
    /,
) -> OpenLoopGameConstraints:
    """Build declared shared aggregate-flow and individual desk-flow cap blocks."""
    blocks: list[GameConstraintBlock] = []
    n = problem.num_desks
    if problem.desk_flow_cap is not None:
        desk_cap = problem.desk_flow_cap
        for idx, desk_id in enumerate(problem.desk_ids):
            blocks.append(
                GameConstraintBlock(
                    BoundedPathConstraint(
                        lambda time, state, control, args, i=idx, c=desk_cap: (
                            control[i] - c
                        ),
                        lower=-jnp.inf,
                        upper=0.0,
                        constraint_id=f"{desk_id}-upper-cap",
                    ),
                    scope=GameConstraintScope.PLAYER_LOCAL,
                    participants=(desk_id,),
                    owner=desk_id,
                    site=GameConstraintSite.PATH,
                    equality=False,
                    residual_shape=(),
                    time_dependent=False,
                    state_dependent=False,
                    control_dependencies=(desk_id,),
                )
            )
            blocks.append(
                GameConstraintBlock(
                    BoundedPathConstraint(
                        lambda time, state, control, args, i=idx, c=desk_cap: (
                            -control[i] - c
                        ),
                        lower=-jnp.inf,
                        upper=0.0,
                        constraint_id=f"{desk_id}-lower-cap",
                    ),
                    scope=GameConstraintScope.PLAYER_LOCAL,
                    participants=(desk_id,),
                    owner=desk_id,
                    site=GameConstraintSite.PATH,
                    equality=False,
                    residual_shape=(),
                    time_dependent=False,
                    state_dependent=False,
                    control_dependencies=(desk_id,),
                )
            )
    if problem.aggregate_flow_cap is not None:
        agg_cap = problem.aggregate_flow_cap
        blocks.append(
            GameConstraintBlock(
                BoundedPathConstraint(
                    lambda time, state, control, args, c=agg_cap, denom=float(n): (
                        jnp.sum(control) / denom - c
                    ),
                    lower=-jnp.inf,
                    upper=0.0,
                    constraint_id="shared-aggregate-flow-cap",
                ),
                scope=GameConstraintScope.SHARED,
                participants=problem.desk_ids,
                owner=None,
                site=GameConstraintSite.PATH,
                equality=False,
                residual_shape=(),
                time_dependent=False,
                state_dependent=False,
                control_dependencies=problem.desk_ids,
            )
        )
    return OpenLoopGameConstraints(partition, tuple(blocks))


def _solve_finite_crb_planner(
    problem: MultiDeskCrowdingProblem,
    a: Array,
    b: Array,
    q_crb: Array,
    r_crb: Array,
    q_term_crb: Array,
    terminal_const_crb: Array,
    /,
    *,
    constrained: bool,
) -> tuple[
    Array, Array, Array, FiniteHorizonLQRResult | None, ConvexProgramResult | None, Array
]:
    """Solve centralized CRB via exact LQR (unconstrained) or exact convex QP (constrained)."""
    dtype = problem.initial_inventories.dtype
    dt = _step_durations(problem.time_grid, dtype)
    horizon = problem.time_grid.num_steps
    n = problem.num_desks

    if not constrained or (
        problem.aggregate_flow_cap is None and problem.desk_flow_cap is None
    ):
        lqr = finite_horizon_lqr(
            a,
            b,
            q_crb,
            r_crb,
            q_term_crb,
            terminal_constant=terminal_const_crb,
            time_grid=problem.time_grid,
            policy_id=f"{problem.problem_id}:crb-lqr",
        )
        controls, inventories = _rollout_affine_policy(
            problem.initial_inventories, lqr.feedback_gain, lqr.feedforward, dt
        )
        desk_costs = _finite_desk_costs(problem, controls)
        return controls, inventories, desk_costs, lqr, None, lqr.valid

    def total_social_cost(flat_u: Array) -> Array:
        u = flat_u.reshape((horizon, n))
        return jnp.sum(_finite_desk_costs(problem, u))

    zero_u = jnp.zeros((horizon * n,), dtype=dtype)
    hessian = jax.hessian(total_social_cost)(zero_u)
    hessian = 0.5 * (hessian + hessian.T)
    linear = jax.grad(total_social_cost)(zero_u)

    ineq_rows: list[Array] = []
    ineq_rhs: list[Array] = []
    if problem.aggregate_flow_cap is not None:
        g_agg = np.zeros((horizon, horizon * n), dtype=np.float64)
        for step in range(horizon):
            g_agg[step, step * n : (step + 1) * n] = 1.0 / float(n)
        ineq_rows.append(jnp.asarray(g_agg, dtype=dtype))
        ineq_rhs.append(jnp.full((horizon,), problem.aggregate_flow_cap, dtype=dtype))
    if problem.desk_flow_cap is not None:
        eye_all = jnp.eye(horizon * n, dtype=dtype)
        ineq_rows.extend((eye_all, -eye_all))
        ineq_rhs.extend(
            (
                jnp.full((horizon * n,), problem.desk_flow_cap, dtype=dtype),
                jnp.full((horizon * n,), problem.desk_flow_cap, dtype=dtype),
            )
        )
    qp = QuadraticProgram(
        hessian,
        linear,
        inequality_matrix=jnp.concatenate(ineq_rows, axis=0),
        inequality_rhs=jnp.concatenate(ineq_rhs, axis=0),
        problem_id=f"{problem.problem_id}:crb-constrained-qp",
    )
    qp_result = solve_quadratic_program(qp, policy=_qp_policy())
    controls = qp_result.primal.reshape((horizon, n))
    inventories = _rollout_linear_inventories(problem.initial_inventories, controls, dt)
    desk_costs = _finite_desk_costs(problem, controls)
    return controls, inventories, desk_costs, None, qp_result, qp_result.valid


def _solve_open_loop_gne_route(
    problem: MultiDeskCrowdingProblem,
    /,
    *,
    audit_best_responses: bool,
) -> CRBInternalizationResult:
    dtype = problem.initial_inventories.dtype
    dt = _step_durations(problem.time_grid, dtype)
    partition = PlayerControlPartition(problem.desk_ids, (1,) * problem.num_desks)
    (
        a,
        b,
        q_players,
        r_players,
        q_term_players,
        cross_players,
        q_crb,
        r_crb,
        q_term_crb,
        terminal_const_crb,
    ) = _build_finite_lq_matrices(problem)
    constraints = _build_gne_constraints(problem, partition)
    gne_problem = FiniteHorizonLQOpenLoopGNEProblem(
        a,
        b,
        problem.initial_inventories,
        q_players,
        r_players,
        q_term_players,
        partition,
        constraints=constraints,
        state_control_cross=cross_players,
        time_grid=problem.time_grid,
        problem_id=f"{problem.problem_id}:open-loop-gne",
    )
    gne_result = solve_open_loop_gne(
        gne_problem, audit_best_responses=audit_best_responses
    )
    selfish_controls = gne_result.controls
    selfish_inventories = gne_result.states
    selfish_desk_costs = gne_result.player_costs
    selfish_total = jnp.sum(selfish_desk_costs)

    (
        crb_controls,
        crb_inventories,
        crb_desk_costs,
        crb_lqr,
        crb_qp,
        crb_valid,
    ) = _solve_finite_crb_planner(
        problem,
        a,
        b,
        q_crb,
        r_crb,
        q_term_crb,
        terminal_const_crb,
        constrained=True,
    )
    crb_total = jnp.sum(crb_desk_costs)
    pigou = _finite_pigouvian_prices(problem, crb_controls)

    # Re-solve decentralized open-loop GNE with Pigouvian internalization transfer prices.
    control_linear_pigou = jnp.zeros(
        (problem.num_desks, problem.time_grid.num_steps, problem.num_desks), dtype=dtype
    )
    for player in range(problem.num_desks):
        control_linear_pigou = control_linear_pigou.at[player, :, player].set(
            dt * pigou[:, player]
        )
    internalized_problem = FiniteHorizonLQOpenLoopGNEProblem(
        a,
        b,
        problem.initial_inventories,
        q_players,
        r_players,
        q_term_players,
        partition,
        constraints=constraints,
        state_control_cross=cross_players,
        control_linear=control_linear_pigou,
        time_grid=problem.time_grid,
        problem_id=f"{problem.problem_id}:open-loop-gne-internalized",
    )
    internalized_gne = solve_open_loop_gne(internalized_problem, crb_controls)
    internalized_controls = internalized_gne.controls
    internalized_total = jnp.sum(_finite_desk_costs(problem, internalized_controls))

    poa = jnp.where(crb_total > 0.0, selfish_total / crb_total, jnp.nan)
    valid = gne_result.valid & crb_valid & internalized_gne.valid & jnp.isfinite(poa)
    return _assemble_result(
        problem=problem,
        mode="open_loop_gne",
        selfish_controls=selfish_controls,
        selfish_inventories=selfish_inventories,
        selfish_desk_costs=selfish_desk_costs,
        selfish_total_cost=selfish_total,
        crb_controls=crb_controls,
        crb_inventories=crb_inventories,
        crb_desk_costs=crb_desk_costs,
        crb_total_cost=crb_total,
        pigouvian_transfer_prices=pigou,
        internalized_controls=internalized_controls,
        internalized_total_cost=internalized_total,
        valid=valid,
        scope="finite-horizon-open-loop-gne-vs-crb-candidate-only",
        open_loop_gne_result=gne_result,
        crb_lqr_result=crb_lqr,
        crb_qp_result=crb_qp,
    )


def _pigouvian_control_linear(
    pigou: Array, dt: Array, num_desks: int, horizon: int, dtype: jnp.dtype, /
) -> Array:
    """Place per-desk Pigouvian transfer costs along each desk's owned control slots."""
    control_linear = jnp.zeros((num_desks, horizon, num_desks), dtype=dtype)
    for player in range(num_desks):
        control_linear = control_linear.at[player, :, player].set(dt * pigou[:, player])
    return control_linear


def _solve_multiplicative_feedback_nash(
    problem: MultiDeskCrowdingProblem,
    partition: PlayerControlPartition,
    matrices: tuple[Array, ...],
    dt: Array,
    /,
) -> CRBInternalizationResult:
    """Solve predatory feedback Nash and exact CRB under multiplicative state/control noise."""
    a, b, q_players, r_players, q_term_players, cross_players = matrices[:6]
    dtype = problem.initial_inventories.dtype
    horizon = problem.time_grid.num_steps
    n = problem.num_desks
    t0 = problem.time_grid.times[0]
    q0 = problem.initial_inventories
    eye = jnp.eye(n, dtype=dtype)
    sqrt_dt = jnp.sqrt(dt)
    state_noise = (
        problem.multiplicative_state_volatility
        * sqrt_dt[:, None, None, None]
        * eye[None, None, :, :]
    )
    control_noise = (
        problem.multiplicative_control_volatility
        * sqrt_dt[:, None, None, None]
        * eye[None, None, :, :]
    )
    noise_cov = jnp.ones((horizon, 1, 1), dtype=dtype)
    nash_result = finite_horizon_multiplicative_lq_feedback_nash(
        a,
        b,
        q_players,
        r_players,
        q_term_players,
        partition,
        state_noise_matrices=state_noise,
        control_noise_matrices=control_noise,
        noise_covariances=noise_cov,
        state_control_cross=cross_players,
        time_grid=problem.time_grid,
        policy_id=f"{problem.problem_id}:multiplicative-feedback-nash",
    )
    selfish_desk_costs = jnp.stack(
        tuple(value.evaluate(t0, q0) for value in nash_result.values)
    )
    selfish_controls, selfish_inventories = _rollout_affine_policy(
        q0, nash_result.feedback_gain, nash_result.feedforward, dt
    )
    crb_partition = PlayerControlPartition(("crb_planner",), (n,))
    crb_mult = finite_horizon_multiplicative_lq_feedback_nash(
        a,
        b,
        jnp.sum(q_players, axis=0, keepdims=True),
        jnp.sum(r_players, axis=0, keepdims=True),
        jnp.sum(q_term_players, axis=0, keepdims=True),
        crb_partition,
        state_noise_matrices=state_noise,
        control_noise_matrices=control_noise,
        noise_covariances=noise_cov,
        state_control_cross=jnp.sum(cross_players, axis=0, keepdims=True),
        time_grid=problem.time_grid,
        policy_id=f"{problem.problem_id}:crb-multiplicative-lqr",
    )
    crb_controls, crb_inventories = _rollout_affine_policy(
        q0, crb_mult.feedback_gain, crb_mult.feedforward, dt
    )
    crb_total = crb_mult.values[0].evaluate(t0, q0)
    # Exact per-desk expected CRB costs under multiplicative noise (sum == crb_total).
    crb_desk_costs = jax.vmap(
        lambda q_i, r_i, c_i, qt_i: _expected_multiplicative_social_cost(
            problem,
            a,
            b,
            q_i,
            r_i,
            c_i,
            qt_i,
            state_noise,
            control_noise,
            crb_mult.feedback_gain,
            crb_mult.feedforward,
        )
    )(q_players, r_players, cross_players, q_term_players)
    pigou = _finite_pigouvian_prices(problem, crb_controls)
    control_linear_pigou = _pigouvian_control_linear(pigou, dt, n, horizon, dtype)
    internalized_nash = finite_horizon_multiplicative_lq_feedback_nash(
        a,
        b,
        q_players,
        r_players,
        q_term_players,
        partition,
        state_noise_matrices=state_noise,
        control_noise_matrices=control_noise,
        noise_covariances=noise_cov,
        state_control_cross=cross_players,
        control_linear=control_linear_pigou,
        time_grid=problem.time_grid,
        policy_id=f"{problem.problem_id}:multiplicative-feedback-internalized",
    )
    internalized_controls, _ = _rollout_affine_policy(
        q0, internalized_nash.feedback_gain, internalized_nash.feedforward, dt
    )
    internalized_total = _expected_multiplicative_social_cost(
        problem,
        a,
        b,
        jnp.sum(q_players, axis=0),
        jnp.sum(r_players, axis=0),
        jnp.sum(cross_players, axis=0),
        jnp.sum(q_term_players, axis=0),
        state_noise,
        control_noise,
        internalized_nash.feedback_gain,
        internalized_nash.feedforward,
    )
    selfish_total = jnp.sum(selfish_desk_costs)
    poa = jnp.where(crb_total > 0.0, selfish_total / crb_total, jnp.nan)
    valid = (
        nash_result.valid & crb_mult.valid & internalized_nash.valid & jnp.isfinite(poa)
    )
    return _assemble_result(
        problem=problem,
        mode="feedback_nash",
        selfish_controls=selfish_controls,
        selfish_inventories=selfish_inventories,
        selfish_desk_costs=selfish_desk_costs,
        selfish_total_cost=selfish_total,
        crb_controls=crb_controls,
        crb_inventories=crb_inventories,
        crb_desk_costs=crb_desk_costs,
        crb_total_cost=crb_total,
        pigouvian_transfer_prices=pigou,
        internalized_controls=internalized_controls,
        internalized_total_cost=internalized_total,
        valid=valid,
        scope="finite-horizon-multiplicative-lq-feedback-nash-vs-crb-candidate-only",
        feedback_nash_result=nash_result,
    )


def _solve_deterministic_feedback_nash(
    problem: MultiDeskCrowdingProblem,
    partition: PlayerControlPartition,
    matrices: tuple[Array, ...],
    dt: Array,
    /,
) -> CRBInternalizationResult:
    """Solve deterministic predatory feedback Nash versus centralized CRB LQR."""
    (
        a,
        b,
        q_players,
        r_players,
        q_term_players,
        cross_players,
        q_crb,
        r_crb,
        q_term_crb,
        terminal_const_crb,
    ) = matrices
    dtype = problem.initial_inventories.dtype
    horizon = problem.time_grid.num_steps
    n = problem.num_desks
    t0 = problem.time_grid.times[0]
    q0 = problem.initial_inventories
    nash_result = finite_horizon_lq_feedback_nash(
        a,
        b,
        q_players,
        r_players,
        q_term_players,
        partition,
        state_control_cross=cross_players,
        time_grid=problem.time_grid,
        policy_id=f"{problem.problem_id}:feedback-nash",
    )
    selfish_controls, selfish_inventories = _rollout_affine_policy(
        q0, nash_result.feedback_gain, nash_result.feedforward, dt
    )
    selfish_desk_costs = jnp.stack(
        tuple(value.evaluate(t0, q0) for value in nash_result.values)
    )
    crb_controls, crb_inventories, crb_desk_costs, crb_lqr, _, crb_valid = (
        _solve_finite_crb_planner(
            problem,
            a,
            b,
            q_crb,
            r_crb,
            q_term_crb,
            terminal_const_crb,
            constrained=False,
        )
    )
    crb_total = jnp.sum(crb_desk_costs)
    pigou = _finite_pigouvian_prices(problem, crb_controls)
    control_linear_pigou = _pigouvian_control_linear(pigou, dt, n, horizon, dtype)
    internalized_nash = finite_horizon_lq_feedback_nash(
        a,
        b,
        q_players,
        r_players,
        q_term_players,
        partition,
        state_control_cross=cross_players,
        control_linear=control_linear_pigou,
        time_grid=problem.time_grid,
        policy_id=f"{problem.problem_id}:feedback-nash-internalized",
    )
    internalized_controls, _ = _rollout_affine_policy(
        q0, internalized_nash.feedback_gain, internalized_nash.feedforward, dt
    )
    internalized_total = jnp.sum(_finite_desk_costs(problem, internalized_controls))
    selfish_total = jnp.sum(selfish_desk_costs)
    poa = jnp.where(crb_total > 0.0, selfish_total / crb_total, jnp.nan)
    valid = nash_result.valid & crb_valid & internalized_nash.valid & jnp.isfinite(poa)
    return _assemble_result(
        problem=problem,
        mode="feedback_nash",
        selfish_controls=selfish_controls,
        selfish_inventories=selfish_inventories,
        selfish_desk_costs=selfish_desk_costs,
        selfish_total_cost=selfish_total,
        crb_controls=crb_controls,
        crb_inventories=crb_inventories,
        crb_desk_costs=crb_desk_costs,
        crb_total_cost=crb_total,
        pigouvian_transfer_prices=pigou,
        internalized_controls=internalized_controls,
        internalized_total_cost=internalized_total,
        valid=valid,
        scope="finite-horizon-lq-feedback-nash-vs-crb-candidate-only",
        feedback_nash_result=nash_result,
        crb_lqr_result=crb_lqr,
    )


def _solve_feedback_nash_route(
    problem: MultiDeskCrowdingProblem,
    /,
) -> CRBInternalizationResult:
    dt = _step_durations(problem.time_grid, problem.initial_inventories.dtype)
    partition = PlayerControlPartition(problem.desk_ids, (1,) * problem.num_desks)
    matrices = _build_finite_lq_matrices(problem)
    has_mult_noise = (
        problem.multiplicative_state_volatility > 0.0
        or problem.multiplicative_control_volatility > 0.0
    )
    if has_mult_noise:
        return _solve_multiplicative_feedback_nash(problem, partition, matrices, dt)
    return _solve_deterministic_feedback_nash(problem, partition, matrices, dt)


def _expected_multiplicative_social_cost(
    problem: MultiDeskCrowdingProblem,
    a: Array,
    b: Array,
    q_soc: Array,
    r_soc: Array,
    cross_soc: Array,
    q_term_soc: Array,
    state_noise: Array,
    control_noise: Array,
    feedback_gain: Array,
    feedforward: Array,
    /,
) -> Array:
    """Exact backward Bellman policy evaluation of an affine policy under multiplicative noise."""
    dtype = problem.initial_inventories.dtype
    n = problem.num_desks
    q0 = problem.initial_inventories

    def backward_step(
        carry: tuple[Array, Array, Array],
        inputs: tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array],
    ) -> tuple[tuple[Array, Array, Array], None]:
        z_next, lin_next, const_next = carry
        a_k, b_k, q_k, r_k, n_k, c_noise, d_noise, k_gain, k_bias = inputs
        cl = a_k + b_k @ k_gain
        cb = b_k @ k_bias
        cn = c_noise[0] + d_noise[0] @ k_gain
        cnb = d_noise[0] @ k_bias
        z_curr = (
            q_k
            + n_k @ k_gain
            + k_gain.T @ n_k.T
            + k_gain.T @ r_k @ k_gain
            + cl.T @ z_next @ cl
            + cn.T @ z_next @ cn
        )
        z_curr = 0.5 * (z_curr + z_curr.T)
        lin_curr = (
            n_k @ k_bias
            + k_gain.T @ (r_k @ k_bias)
            + cl.T @ (z_next @ cb + lin_next)
            + cn.T @ (z_next @ cnb)
        )
        const_curr = (
            const_next
            + 0.5 * (k_bias @ r_k @ k_bias)
            + 0.5 * (cb @ z_next @ cb)
            + (lin_next @ cb)
            + 0.5 * (cnb @ z_next @ cnb)
        )
        return (z_curr, lin_curr, const_curr), None

    init_carry = (
        q_term_soc,
        jnp.zeros((n,), dtype=dtype),
        jnp.asarray(0.0, dtype=dtype),
    )
    (z0, lin0, const0), _ = jax.lax.scan(
        backward_step,
        init_carry,
        (
            a,
            b,
            q_soc,
            r_soc,
            cross_soc,
            state_noise,
            control_noise,
            feedback_gain,
            feedforward,
        ),
        reverse=True,
    )
    return 0.5 * (q0 @ z0 @ q0) + (lin0 @ q0) + const0


def _mfg_integration_matrices(dt: Array, /) -> tuple[Array, Array]:
    """Lower-triangular integration operator L0 (H x H) and terminal vector lT (H,)."""
    horizon = dt.shape[0]
    row = jnp.arange(horizon)[:, None]
    col = jnp.arange(horizon)[None, :]
    l0 = jnp.where(col < row, dt[None, :], 0.0)
    return l0, dt


def _mfg_individual_system(
    problem: MultiDeskCrowdingProblem,
    dt: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Constant PD Hessian H_indiv, L0, and terminal vector lT for 1D continuum desk."""
    l0, lt = _mfg_integration_matrices(dt)
    h_indiv = (
        jnp.diag(2.0 * problem.own_impact * dt)
        + problem.inventory_risk * (l0.T @ (dt[:, None] * l0))
        + problem.terminal_penalty * jnp.outer(lt, lt)
    )
    h_indiv = 0.5 * (h_indiv + h_indiv.T)
    return h_indiv, l0, lt


def _mfg_individual_linear(
    problem: MultiDeskCrowdingProblem,
    dt: Array,
    l0: Array,
    lt: Array,
    q0: Array,
    bar_q: Array,
    bar_u: Array,
    shock: Array,
    pigou: Array | None = None,
    /,
) -> Array:
    """Linear gradient offset b_indiv(q0, bar_q, bar_u, shock) of J_MFG."""
    effective_u = bar_u + shock
    transfer = jnp.zeros_like(dt) if pigou is None else pigou
    return (
        -problem.inventory_risk * q0 * (l0.T @ dt)
        - problem.terminal_penalty * q0 * lt
        + dt * (problem.cross_impact * effective_u + transfer)
        - l0.T
        @ (
            dt
            * (
                0.5 * problem.crowding_risk * bar_q
                + problem.permanent_impact * effective_u
            )
        )
    )


def _mfg_continuum_cost(
    problem: MultiDeskCrowdingProblem,
    dt: Array,
    q0: Array,
    u: Array,
    bar_q: Array,
    bar_u: Array,
    shock: Array,
    /,
) -> Array:
    """Evaluate exact 1D continuum desk execution cost J(u; bar_q, bar_u, shock)."""
    q = _rollout_linear_inventories(q0, u, dt)
    effective_u = bar_u + shock
    stage = dt * (
        0.5 * problem.inventory_risk * jnp.square(q[:-1])
        + 0.5 * problem.crowding_risk * q[:-1] * bar_q
        + problem.own_impact * jnp.square(u)
        + problem.cross_impact * u * effective_u
        + problem.permanent_impact * q[:-1] * effective_u
    )
    return jnp.sum(stage) + 0.5 * problem.terminal_penalty * jnp.square(q[-1])


def _mfc_adjoint_backward(
    problem: MultiDeskCrowdingProblem,
    dt: Array,
    q_path: Array,
    bar_q_stage: Array,
    bar_u_stage: Array,
    shock: Array,
    /,
    *,
    include_mean_terms: bool,
) -> Array:
    """Backward discrete Pontryagin adjoint Y_k for the continuum CRB planner."""
    y_term = problem.terminal_penalty * q_path[-1]

    def bstep(
        y_next: Array, inputs: tuple[Array, Array, Array, Array]
    ) -> tuple[Array, Array]:
        dt_k, q_k, bq_k, bu_k = inputs
        forcing = (
            problem.inventory_risk * q_k
            + problem.crowding_risk * bq_k
            + problem.permanent_impact * (bu_k + shock)
            if include_mean_terms
            else problem.inventory_risk * q_k
        )
        y_curr = y_next + dt_k * forcing
        return y_curr, y_curr

    _, y_rev = jax.lax.scan(
        bstep, y_term, (dt, q_path[:-1], bar_q_stage, bar_u_stage), reverse=True
    )
    return jnp.concatenate((y_rev, y_term[None]), axis=0)


def _evaluate_crb_mfc_planner(
    problem: MultiDeskCrowdingProblem,
    dt: Array,
    particle_states: Array,
    bar_q: Array,
    bar_u: Array,
    bar_y: Array,
    u_slope: Array,
    y_slope: Array,
    cap_multipliers: Array,
    shock: Array,
    /,
) -> MeanFieldControlResult:
    """Construct and evaluate Phydrax's native MeanFieldControlProblem for the CRB."""
    dtype = dt.dtype
    horizon = dt.shape[0]
    num_particles = particle_states.shape[0]
    times = problem.time_grid.times.astype(dtype)
    shock_tag = f"{float(jax.device_get(shock)):.6g}"
    paths = BSDEPathBatch(
        times,
        particle_states[:, :, None],
        jnp.zeros((num_particles, horizon, 1), dtype=dtype),
        sample_shape=(num_particles,),
        state_shape=(1,),
        noise_shape=(1,),
        path_id=f"{problem.problem_id}:crb-mfc-paths:{shock_tag}",
        process_id=f"{problem.problem_id}:crb-mfc-process",
    )
    flow = EmpiricalMeanField.from_paths(
        paths, mean_field_id=f"{problem.problem_id}:crb-mfc-law:{shock_tag}"
    )

    def _time_index(time: Array) -> Array:
        return jnp.clip(jnp.searchsorted(times, time, side="right") - 1, 0, horizon - 1)

    def _node_index(time: Array) -> Array:
        return jnp.clip(jnp.argmin(jnp.abs(times - time)), 0, horizon)

    def value_predictor(time: Array, state: Array) -> Array:
        idx = _node_index(time)
        return (bar_y[idx] + y_slope[idx] * (state[0] - bar_q[idx])).reshape((1,))

    def control_predictor(time: Array, state: Array) -> Array:
        idx = _time_index(time)
        return (bar_u[idx] + u_slope[idx] * (state[0] - bar_q[idx])).reshape((1, 1))

    adapter = MeanFieldBSDEControlAdapter(
        lambda time, state, law, value, control, args: control.reshape((1,)),
        lambda time, state, law, action, args: jnp.zeros((1,), dtype=dtype),
        lambda time, state, law, action, args: -action,
        control_shape=(1,),
        output_shape=(1,),
        noise_shape=(1,),
        adapter_id=f"{problem.problem_id}:crb-mfc-adapter",
    )

    def bsde_generator(
        time: Array,
        state: Array,
        law: MeanFieldSnapshot,
        value: Array,
        control: Array,
        args: object,
    ) -> Array:
        del value, control, args
        idx = _time_index(time)
        return (
            problem.inventory_risk * state[0]
            + 0.5 * problem.crowding_risk * law.mean[0]
            + problem.permanent_impact * (bar_u[idx] + shock)
        ).reshape((1,))

    base_bsde = MeanFieldBSDEProblem(
        lambda key: paths,
        flow,
        lambda time, state, law, args: jnp.zeros((1,), dtype=dtype),
        lambda time, state, law, args: jnp.zeros((1, 1), dtype=dtype),
        bsde_generator,
        lambda state, law, args: (problem.terminal_penalty * state[0]).reshape((1,)),
        state_shape=(1,),
        noise_shape=(1,),
        output_shape=(1,),
        problem_id=f"{problem.problem_id}:crb-mfc-bsde",
        process_id=paths.process_id,
        control_adapter=adapter,
    )
    externality = MeanFieldExternality(
        lambda time, state, law, value, control, action, args: (
            0.5 * problem.crowding_risk * law.mean[0]
        ).reshape((1,)),
        lambda state, law, args: jnp.zeros((1,), dtype=dtype),
        mode="analytic-lions",
        externality_id=f"{problem.problem_id}:crb-lions-externality",
        running_id=f"{problem.problem_id}:crb-lions-running",
        terminal_id=f"{problem.problem_id}:crb-lions-terminal",
    )

    def welfare_running(
        time: Array, state: Array, law: MeanFieldSnapshot, action: Array, args: object
    ) -> Array:
        del args
        eff_bar_u = bar_u[_time_index(time)] + shock
        return (
            0.5 * problem.inventory_risk * jnp.square(state[0])
            + 0.5 * problem.crowding_risk * state[0] * law.mean[0]
            + problem.own_impact * jnp.square(action[0])
            + problem.cross_impact * action[0] * eff_bar_u
            + problem.permanent_impact * state[0] * eff_bar_u
        )

    def hamiltonian_stationarity(
        time: Array,
        state: Array,
        law: MeanFieldSnapshot,
        value: Array,
        control: Array,
        action: Array,
        args: object,
    ) -> Array:
        del control, args
        idx = _time_index(time)
        dt_k = dt[idx]
        eff_bar_u = bar_u[idx] + shock
        y_next = value[0] - dt_k * (
            problem.inventory_risk * state[0]
            + problem.crowding_risk * law.mean[0]
            + problem.permanent_impact * eff_bar_u
        )
        grad = (
            2.0 * problem.own_impact * action[0]
            + 2.0 * problem.cross_impact * bar_u[idx]
            + problem.cross_impact * shock
            + problem.permanent_impact * law.mean[0]
            - y_next
            + cap_multipliers[idx] / dt_k
        )
        return grad.reshape((1,))

    mfc_problem = MeanFieldControlProblem(
        base_bsde,
        externality,
        welfare_running,
        lambda state, law, args: 0.5 * problem.terminal_penalty * jnp.square(state[0]),
        hamiltonian_stationarity,
        welfare_running_id=f"{problem.problem_id}:crb-welfare-running",
        welfare_terminal_id=f"{problem.problem_id}:crb-welfare-terminal",
        stationarity_id=f"{problem.problem_id}:crb-stationarity",
        problem_id=f"{problem.problem_id}:crb-mfc-planner",
    )
    return evaluate_mean_field_control_planner(
        mfc_problem,
        paths,
        value_predictor,
        control_predictor=control_predictor,
        control_mode="explicit",
        quadrature="left",
        key=jr.key(11),
    )


def _solve_continuum_mfc_crb(
    problem: MultiDeskCrowdingProblem,
    dt: Array,
    q0_particles: Array,
    shock: Array,
    /,
    *,
    apply_cap: bool,
) -> tuple[
    Array, Array, Array, Array, ConvexProgramResult | None, MeanFieldControlResult, Array
]:
    """Solve continuum CRB MFC optimum and evaluate native MeanFieldControlProblem."""
    dtype = dt.dtype
    horizon = dt.shape[0]
    h_indiv, l0, lt = _mfg_individual_system(problem, dt)
    q0_mean = jnp.mean(q0_particles)
    q0_dev = q0_particles - q0_mean

    h_mfc = (
        jnp.diag(
            2.0 * (problem.own_impact + problem.cross_impact) * dt
            + problem.permanent_impact * jnp.square(dt)
        )
        + (problem.inventory_risk + problem.crowding_risk) * (l0.T @ (dt[:, None] * l0))
        + (problem.terminal_penalty - problem.permanent_impact) * jnp.outer(lt, lt)
    )
    h_mfc = 0.5 * (h_mfc + h_mfc.T)
    b_mfc = (
        -(problem.inventory_risk + problem.crowding_risk) * q0_mean * (l0.T @ dt)
        - (problem.terminal_penalty - problem.permanent_impact) * q0_mean * lt
        + dt * (problem.cross_impact * shock)
        - l0.T @ (dt * (problem.permanent_impact * shock))
    )
    crb_qp: ConvexProgramResult | None = None
    if apply_cap and problem.aggregate_flow_cap is not None:
        qp = QuadraticProgram(
            h_mfc,
            b_mfc,
            inequality_matrix=jnp.eye(horizon, dtype=dtype),
            inequality_rhs=jnp.full((horizon,), problem.aggregate_flow_cap, dtype=dtype),
            problem_id=f"{problem.problem_id}:crb-mfc-qp",
        )
        crb_qp = solve_quadratic_program(qp, policy=_qp_policy())
        bar_u = crb_qp.primal
        cap_multipliers = crb_qp.inequality_dual
        mean_solve_ok = crb_qp.valid
    else:
        bar_u, mean_solve_ok = _solve_dense_vector(
            h_mfc, -b_mfc, f"{problem.problem_id}:crb-mfc"
        )
        cap_multipliers = jnp.zeros((horizon,), dtype=dtype)

    bar_q = _rollout_linear_inventories(q0_mean, bar_u, dt)
    b_unit = -problem.inventory_risk * (l0.T @ dt) - problem.terminal_penalty * lt
    u_unit, unit_solve_ok = _solve_dense_vector(
        h_indiv, -b_unit, f"{problem.problem_id}:mfc-unit-dev"
    )
    q_unit = _rollout_linear_inventories(jnp.asarray(1.0, dtype=dtype), u_unit, dt)
    particle_states = bar_q[None, :] + q0_dev[:, None] * q_unit[None, :]

    bar_y = _mfc_adjoint_backward(
        problem, dt, bar_q, bar_q[:-1], bar_u, shock, include_mean_terms=True
    )
    zeros_h = jnp.zeros((horizon,), dtype=dtype)
    y_unit = _mfc_adjoint_backward(
        problem, dt, q_unit, zeros_h, zeros_h, shock, include_mean_terms=False
    )
    mfc_result = _evaluate_crb_mfc_planner(
        problem,
        dt,
        particle_states,
        bar_q,
        bar_u,
        bar_y,
        _safe_ratio(u_unit, q_unit[:-1]),
        _safe_ratio(y_unit, q_unit),
        cap_multipliers,
        shock,
    )
    mfg_grad_at_crb = h_indiv @ bar_u + _mfg_individual_linear(
        problem, dt, l0, lt, q0_mean, bar_q[:-1], bar_u, shock
    )
    pigou = ((h_mfc @ bar_u + b_mfc) - mfg_grad_at_crb) / dt
    solves_valid = mean_solve_ok & unit_solve_ok
    return bar_u, bar_q, pigou, mfc_result.welfare, crb_qp, mfc_result, solves_valid


def _mfg_initial_particles(problem: MultiDeskCrowdingProblem, /) -> Array:
    """Create deterministic symmetric idiosyncratic initial inventories centered at mean(q0)."""
    dtype = problem.initial_inventories.dtype
    mean_q0 = jnp.mean(problem.initial_inventories)
    spread = jnp.std(problem.initial_inventories)
    offsets = jnp.linspace(-1.0, 1.0, problem.num_mfg_particles, dtype=dtype)
    offsets = offsets - jnp.mean(offsets)
    scale = jnp.where(spread > 1.0e-8, spread, 0.05 * jnp.maximum(jnp.abs(mean_q0), 1.0))
    return mean_q0 + scale * offsets


def _mfg_flow_mean_state_and_rate(
    flow: EmpiricalMeanField, dt: Array, /
) -> tuple[Array, Array]:
    means = jnp.stack(tuple(flow.snapshot(time).mean[0] for time in flow.times))
    rates = (means[:-1] - means[1:]) / dt
    return means, rates


def _mfg_frozen_best_response(
    problem: MultiDeskCrowdingProblem,
    flow: EmpiricalMeanField,
    q0_particles: Array,
    dt: Array,
    shock: Array,
    /,
    *,
    tag: str,
    apply_cap: bool,
    pigou: Array | None = None,
) -> tuple[FrozenLawBestResponseResult, Array, Array, Array, Array, Array]:
    """Evaluate exact frozen-law MFG best response and wrap in FrozenLawBestResponseResult."""
    dtype = dt.dtype
    horizon = dt.shape[0]
    num_particles = q0_particles.shape[0]
    h_indiv, l0, lt = _mfg_individual_system(problem, dt)
    bar_q_all, bar_u_frozen = _mfg_flow_mean_state_and_rate(flow, dt)
    q0_mean = jnp.mean(q0_particles)
    q0_dev = q0_particles - q0_mean

    b_mean = _mfg_individual_linear(
        problem, dt, l0, lt, q0_mean, bar_q_all[:-1], bar_u_frozen, shock, pigou
    )
    if apply_cap and problem.aggregate_flow_cap is not None:
        qp = QuadraticProgram(
            h_indiv,
            b_mean,
            inequality_matrix=jnp.eye(horizon, dtype=dtype),
            inequality_rhs=jnp.full((horizon,), problem.aggregate_flow_cap, dtype=dtype),
            problem_id=f"{tag}:best-response-qp",
        )
        qp_res = solve_quadratic_program(qp, policy=_qp_policy())
        u_mean = qp_res.primal
        mu = qp_res.inequality_dual
        mean_solve_ok = qp_res.valid
    else:
        u_mean, mean_solve_ok = _solve_dense_vector(
            h_indiv, -b_mean, f"{tag}:best-response"
        )
        mu = jnp.zeros((horizon,), dtype=dtype)

    original_stationarity = h_indiv @ u_mean + b_mean
    b_unit = -problem.inventory_risk * (l0.T @ dt) - problem.terminal_penalty * lt
    u_unit, unit_solve_ok = _solve_dense_vector(h_indiv, -b_unit, f"{tag}:unit-dev")
    q_mean = _rollout_linear_inventories(q0_mean, u_mean, dt)
    q_unit = _rollout_linear_inventories(jnp.asarray(1.0, dtype=dtype), u_unit, dt)
    u_slope = _safe_ratio(u_unit, q_unit[:-1])
    particle_states = q_mean[None, :] + q0_dev[:, None] * q_unit[None, :]
    particle_controls = u_mean[None, :] + q0_dev[:, None] * u_unit[None, :]

    times = flow.times.astype(dtype)
    paths = BSDEPathBatch(
        times,
        particle_states[:, :, None],
        jnp.zeros((num_particles, horizon, 1), dtype=dtype),
        sample_shape=(num_particles,),
        state_shape=(1,),
        noise_shape=(1,),
        path_id=f"{tag}:br-paths:{flow.mean_field_id}",
        process_id=f"{problem.problem_id}:mfg-process",
    )

    def _time_index(time: Array) -> Array:
        return jnp.clip(jnp.searchsorted(times, time, side="right") - 1, 0, horizon - 1)

    adapter = MeanFieldBSDEControlAdapter(
        lambda time, state, law, value, z, args: z.reshape((1,)),
        lambda time, state, law, action, args: problem.own_impact * jnp.square(action),
        lambda time, state, law, action, args: -action,
        control_shape=(1,),
        output_shape=(1,),
        noise_shape=(1,),
        adapter_id=f"{problem.problem_id}:mfg-br-adapter",
    )
    base = adapt_mean_field_control_bsde(
        lambda key: paths,
        flow,
        lambda time, state, law, args: jnp.zeros((1,), dtype=dtype),
        lambda time, state, law, args: jnp.ones((1, 1), dtype=dtype),
        lambda state, law, args: (problem.terminal_penalty * state[0]).reshape((1,)),
        adapter,
        state_shape=(1,),
        problem_id=f"{tag}:base:{flow.mean_field_id}",
        process_id=paths.process_id,
    )
    frozen = FrozenLawBestResponseProblem(
        base,
        adapter,
        supplied_law_id=f"{tag}:supplied:{flow.mean_field_id}",
        problem_id=f"{tag}:frozen:{flow.mean_field_id}",
    )
    response = solve_frozen_law_best_response(
        frozen,
        paths,
        lambda time, state: jnp.zeros((1,), dtype=dtype),
        control_predictor=lambda time, state: (
            u_mean[_time_index(time)]
            + u_slope[_time_index(time)] * (state[0] - q_mean[_time_index(time)])
        ).reshape((1, 1)),
        key=jr.key(29),
        minimum_effective_sample_size=2.0,
    )
    solves_valid = mean_solve_ok & unit_solve_ok
    return (
        response,
        particle_states,
        particle_controls,
        original_stationarity,
        mu,
        solves_valid,
    )


def _damped_mfg_mean_fixed_point(
    problem: MultiDeskCrowdingProblem,
    q0_mean: Array,
    dt: Array,
    shock: Array,
    /,
    *,
    apply_cap: bool,
    maximum_iterations: int,
    consistency_tolerance: float,
    damping: float,
    tag: str,
) -> tuple[Array, Array, Array]:
    """Solve continuum MFG mean trajectory via damped Krasnoselskii iteration."""
    dtype = dt.dtype
    horizon = dt.shape[0]
    h_indiv, l0, lt = _mfg_individual_system(problem, dt)
    eye_h = jnp.eye(horizon, dtype=dtype)
    cap_rhs = (
        jnp.full((horizon,), problem.aggregate_flow_cap, dtype=dtype)
        if (apply_cap and problem.aggregate_flow_cap is not None)
        else None
    )
    alpha = jnp.asarray(damping, dtype=dtype)
    one_minus_alpha = jnp.asarray(1.0 - damping, dtype=dtype)

    bar_u = jnp.zeros((horizon,), dtype=dtype)
    bar_q = _rollout_linear_inventories(q0_mean, bar_u, dt)
    solves_ok = True
    for iteration in range(maximum_iterations):
        b_mean = _mfg_individual_linear(
            problem, dt, l0, lt, q0_mean, bar_q[:-1], bar_u, shock
        )
        if cap_rhs is not None:
            qp = QuadraticProgram(
                h_indiv,
                b_mean,
                inequality_matrix=eye_h,
                inequality_rhs=cap_rhs,
                problem_id=f"{tag}:damped-fp-qp:{iteration}",
            )
            qp_res = solve_quadratic_program(qp, policy=_qp_policy())
            if not bool(jax.device_get(qp_res.valid)):
                solves_ok = False
                break
            cand_u = qp_res.primal
        else:
            cand_u, step_ok = _solve_dense_vector(
                h_indiv, -b_mean, f"{tag}:damped-fp:{iteration}"
            )
            if not bool(jax.device_get(step_ok)):
                solves_ok = False
                break
        cand_q = _rollout_linear_inventories(q0_mean, cand_u, dt)
        dist = float(jax.device_get(jnp.max(jnp.abs(cand_q - bar_q))))
        if isfinite(dist) and dist <= consistency_tolerance:
            break
        bar_u = one_minus_alpha * bar_u + alpha * cand_u
        bar_q = _rollout_linear_inventories(q0_mean, bar_u, dt)
    return bar_u, bar_q, jnp.asarray(solves_ok, dtype=jnp.bool_)


def _run_common_noise_mfg_fixed_point(
    problem: MultiDeskCrowdingProblem,
    q0_particles: Array,
    dt: Array,
    /,
    *,
    maximum_iterations: int,
    consistency_tolerance: float,
    damping: float,
) -> tuple[CommonNoiseMeanFieldResult, Array]:
    """Solve damped conditional-law common-noise MFG and certify via native verifier."""
    dtype = problem.initial_inventories.dtype
    times = problem.time_grid.times.astype(dtype)
    num_particles = q0_particles.shape[0]
    num_scenarios = problem.common_noise_shocks.shape[0]
    q0_mean = jnp.mean(q0_particles)
    q0_dev = q0_particles - q0_mean
    h_indiv, l0, lt = _mfg_individual_system(problem, dt)
    b_unit = -problem.inventory_risk * (l0.T @ dt) - problem.terminal_penalty * lt
    u_unit, unit_ok = _solve_dense_vector(
        h_indiv, -b_unit, f"{problem.problem_id}:cn-fp-unit"
    )
    q_unit = _rollout_linear_inventories(jnp.asarray(1.0, dtype=dtype), u_unit, dt)

    damped_flows: list[EmpiricalMeanField] = []
    solve_valid_flags: list[Array] = [unit_ok]
    for s_idx, sid in enumerate(problem.scenario_ids):
        _, bar_q_s, damped_ok = _damped_mfg_mean_fixed_point(
            problem,
            q0_mean,
            dt,
            problem.common_noise_shocks[s_idx],
            apply_cap=False,
            maximum_iterations=maximum_iterations,
            consistency_tolerance=consistency_tolerance,
            damping=damping,
            tag=f"{problem.problem_id}:{sid}",
        )
        solve_valid_flags.append(damped_ok)
        particle_states = bar_q_s[None, :] + q0_dev[:, None] * q_unit[None, :]
        damped_flows.append(
            EmpiricalMeanField(
                times,
                particle_states[:, :, None],
                sample_shape=(num_particles,),
                state_shape=(1,),
                mean_field_id=f"{problem.problem_id}:damped-init:{sid}",
                source_path_id=f"{problem.problem_id}:damped-init-paths:{sid}",
            )
        )
    initial_flows = tuple(damped_flows)
    cluster_labels = tuple(tuple(range(num_particles)) for _ in range(num_scenarios))
    histories = tuple(
        (sid, problem.common_noise_shocks[i])
        for i, sid in enumerate(problem.scenario_ids)
    )
    induced_cache: dict[str, Array] = {}
    counter = {"seq": 0}

    def best_response(
        flow: EmpiricalMeanField, history: tuple[str, Array], args: object
    ) -> FrozenLawBestResponseResult:
        del args
        sid, shock = history
        response, states, _, _, _, br_ok = _mfg_frozen_best_response(
            problem,
            flow,
            q0_particles,
            dt,
            shock,
            tag=f"{problem.problem_id}:{sid}",
            apply_cap=False,
        )
        induced_cache[response.flow_id] = states
        solve_valid_flags.append(br_ok)
        return response

    def induced_flow(
        response: FrozenLawBestResponseResult, history: tuple[str, Array], args: object
    ) -> EmpiricalMeanField:
        del args
        sid, _ = history
        counter["seq"] += 1
        seq = counter["seq"]
        states = induced_cache[response.flow_id]
        return EmpiricalMeanField(
            times,
            states[:, :, None],
            sample_shape=(num_particles,),
            state_shape=(1,),
            mean_field_id=f"{problem.problem_id}:induced:{sid}:{seq}",
            source_path_id=f"{problem.problem_id}:forward-paths:{sid}:{seq}",
        )

    def law_distance(
        current: EmpiricalMeanField,
        candidate: EmpiricalMeanField,
        history: tuple[str, Array],
        args: object,
    ) -> Array:
        del history, args
        m_curr, _ = _mfg_flow_mean_state_and_rate(current, dt)
        m_cand, _ = _mfg_flow_mean_state_and_rate(candidate, dt)
        return jnp.max(jnp.abs(m_curr - m_cand))

    cn_problem = CommonNoiseMeanFieldProblem(
        initial_flows,
        histories,
        problem.common_noise_probabilities,
        cluster_labels,
        best_response,
        induced_flow,
        law_distance,
        scenario_ids=problem.scenario_ids,
        common_history_ids=tuple(
            f"{problem.problem_id}:history:{sid}" for sid in problem.scenario_ids
        ),
        best_response_id=f"{problem.problem_id}:cn-mfg-br",
        induced_flow_id=f"{problem.problem_id}:cn-mfg-induced",
        law_distance_id=f"{problem.problem_id}:cn-mfg-mean-distance",
        problem_id=f"{problem.problem_id}:common-noise-mfg",
    )
    cn_plan = CommonNoiseMeanFieldPlan(
        maximum_iterations=1,
        consistency_tolerance=consistency_tolerance,
        damping=1.0,
        minimum_effective_sample_size=2.0,
        minimum_independent_clusters=2,
        problem_id=cn_problem.problem_id,
    )
    result = solve_common_noise_mean_field_fixed_point(cn_problem, cn_plan)
    solves_ok = jnp.all(jnp.stack(tuple(solve_valid_flags)))
    return result, solves_ok


def _evaluate_common_noise_scenario(
    problem: MultiDeskCrowdingProblem,
    flow: EmpiricalMeanField,
    q0_particles: Array,
    dt: Array,
    shock: Array,
    u_unit: Array,
    scenario_index: int,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    MeanFieldControlResult,
    Array,
]:
    """Compute selfish, CRB MFC, and Pigouvian-internalized metrics for one shock scenario."""
    h_indiv, l0, lt = _mfg_individual_system(problem, dt)
    q0_mean = jnp.mean(q0_particles)
    q0_dev = q0_particles - q0_mean
    bar_q_s, bar_u_s = _mfg_flow_mean_state_and_rate(flow, dt)
    selfish_cost_s = jnp.mean(
        jax.vmap(
            lambda q_i, dq_i: _mfg_continuum_cost(
                problem, dt, q_i, bar_u_s + dq_i * u_unit, bar_q_s[:-1], bar_u_s, shock
            )
        )(q0_particles, q0_dev)
    )
    crb_u_s, crb_q_s, pigou_s, crb_cost_s, _, mfc_res, crb_solve_ok = (
        _solve_continuum_mfc_crb(problem, dt, q0_particles, shock, apply_cap=False)
    )
    h_mfg_eq = (
        h_indiv
        + jnp.diag(problem.cross_impact * dt)
        + l0.T @ (dt[:, None] * (0.5 * problem.crowding_risk * l0))
        - problem.permanent_impact * (l0.T @ jnp.diag(dt))
    )
    b_mfg_eq = (
        -(problem.inventory_risk + 0.5 * problem.crowding_risk) * q0_mean * (l0.T @ dt)
        - problem.terminal_penalty * q0_mean * lt
        + dt * (problem.cross_impact * shock + pigou_s)
        - l0.T @ (dt * (problem.permanent_impact * shock))
    )
    int_u_s, int_solve_ok = _solve_dense_vector(
        h_mfg_eq, -b_mfg_eq, f"{problem.problem_id}:cn-internalized:{scenario_index}"
    )
    int_q_s = _rollout_linear_inventories(q0_mean, int_u_s, dt)
    int_cost_s = jnp.mean(
        jax.vmap(
            lambda q_i, dq_i: _mfg_continuum_cost(
                problem, dt, q_i, int_u_s + dq_i * u_unit, int_q_s[:-1], int_u_s, shock
            )
        )(q0_particles, q0_dev)
    )
    return (
        selfish_cost_s,
        crb_cost_s,
        jnp.max(jnp.abs(bar_u_s)),
        bar_u_s,
        bar_q_s,
        crb_u_s,
        crb_q_s,
        pigou_s,
        int_u_s,
        int_cost_s,
        mfc_res,
        crb_solve_ok & int_solve_ok,
    )


def _solve_common_noise_mfg_route(
    problem: MultiDeskCrowdingProblem,
    /,
    *,
    maximum_iterations: int,
    consistency_tolerance: float,
    damping: float,
) -> CRBInternalizationResult:
    dtype = problem.initial_inventories.dtype
    dt = _step_durations(problem.time_grid, dtype)
    q0_particles = _mfg_initial_particles(problem)
    cn_result, fp_solves_ok = _run_common_noise_mfg_fixed_point(
        problem,
        q0_particles,
        dt,
        maximum_iterations=maximum_iterations,
        consistency_tolerance=consistency_tolerance,
        damping=damping,
    )
    h_indiv, l0, lt = _mfg_individual_system(problem, dt)
    b_unit = -problem.inventory_risk * (l0.T @ dt) - problem.terminal_penalty * lt
    u_unit, unit_ok = _solve_dense_vector(
        h_indiv, -b_unit, f"{problem.problem_id}:cn-unit"
    )

    per_scenario = tuple(
        _evaluate_common_noise_scenario(
            problem,
            cn_result.conditional_flows[s_idx],
            q0_particles,
            dt,
            problem.common_noise_shocks[s_idx],
            u_unit,
            s_idx,
        )
        for s_idx in range(problem.common_noise_shocks.shape[0])
    )
    probs = problem.common_noise_probabilities
    sc_selfish = jnp.stack(tuple(item[0] for item in per_scenario))
    sc_crb = jnp.stack(tuple(item[1] for item in per_scenario))
    sc_peak = jnp.stack(tuple(item[2] for item in per_scenario))
    sc_poa = jnp.where(sc_crb > 0.0, sc_selfish / sc_crb, jnp.nan)
    min_idx = jnp.argmin(problem.common_noise_shocks)
    max_idx = jnp.argmax(problem.common_noise_shocks)
    shock_span = (
        problem.common_noise_shocks[max_idx] - problem.common_noise_shocks[min_idx]
    )
    fire_sale_diag = CommonNoiseFireSaleDiagnostics(
        scenario_shocks=problem.common_noise_shocks,
        scenario_probabilities=probs,
        scenario_selfish_costs=sc_selfish,
        scenario_crb_costs=sc_crb,
        scenario_peak_rates=sc_peak,
        scenario_price_of_anarchy=sc_poa,
        fire_sale_cost_sensitivity=jnp.where(
            shock_span > 0.0,
            (sc_selfish[max_idx] - sc_selfish[min_idx]) / shock_span,
            0.0,
        ),
        fire_sale_crb_sensitivity=jnp.where(
            shock_span > 0.0,
            (sc_crb[max_idx] - sc_crb[min_idx]) / shock_span,
            0.0,
        ),
        fire_sale_poa_amplification=sc_poa[max_idx] - sc_poa[min_idx],
        scenario_ids=problem.scenario_ids,
    )
    selfish_total = jnp.sum(probs * sc_selfish)
    crb_total = jnp.sum(probs * sc_crb)
    internalized_total = jnp.sum(
        probs * jnp.stack(tuple(item[9] for item in per_scenario))
    )
    selfish_u = ein.contract(
        "s,sk->k", probs, jnp.stack(tuple(item[3] for item in per_scenario))
    )[:, None]
    selfish_q = ein.contract(
        "s,sk->k", probs, jnp.stack(tuple(item[4] for item in per_scenario))
    )[:, None]
    crb_u = ein.contract(
        "s,sk->k", probs, jnp.stack(tuple(item[5] for item in per_scenario))
    )[:, None]
    crb_q = ein.contract(
        "s,sk->k", probs, jnp.stack(tuple(item[6] for item in per_scenario))
    )[:, None]
    pigou = ein.contract(
        "s,sk->k", probs, jnp.stack(tuple(item[7] for item in per_scenario))
    )[:, None]
    int_u = ein.contract(
        "s,sk->k", probs, jnp.stack(tuple(item[8] for item in per_scenario))
    )[:, None]
    mfc_valid = jnp.all(jnp.stack(tuple(item[10].valid for item in per_scenario)))
    solves_valid = (
        fp_solves_ok
        & unit_ok
        & jnp.all(jnp.stack(tuple(item[11] for item in per_scenario)))
    )
    poa = jnp.where(crb_total > 0.0, selfish_total / crb_total, jnp.nan)
    return _assemble_result(
        problem=problem,
        mode="common_noise_mfg",
        selfish_controls=selfish_u,
        selfish_inventories=selfish_q,
        selfish_desk_costs=jnp.asarray([selfish_total], dtype=dtype),
        selfish_total_cost=selfish_total,
        crb_controls=crb_u,
        crb_inventories=crb_q,
        crb_desk_costs=jnp.asarray([crb_total], dtype=dtype),
        crb_total_cost=crb_total,
        pigouvian_transfer_prices=pigou,
        internalized_controls=int_u,
        internalized_total_cost=internalized_total,
        valid=cn_result.valid & mfc_valid & solves_valid & jnp.isfinite(poa),
        scope="common-noise-conditional-mfg-vs-crb-mfc-candidate-only",
        common_noise_mfg_result=cn_result,
        crb_mfc_result=per_scenario[0][10],
        fire_sale_diagnostics=fire_sale_diag,
    )


def _build_cmfg_constraints(
    horizon: int, cap: float, /
) -> tuple[
    OpenLoopGameConstraints,
    OpenLoopGameConstraints,
    tuple[str, ...],
]:
    """Build shared aggregate-flow cap and empty individual constraint sets for CMFG."""
    population_partition = PlayerControlPartition(("representative_population",), (1,))
    agg_block = GameConstraintBlock(
        BoundedPathConstraint(
            lambda time, state, control, args, c=cap: control[0] - c,
            lower=-jnp.inf,
            upper=0.0,
            constraint_id="aggregate-liquidity-cap",
        ),
        scope=GameConstraintScope.SHARED,
        participants=("representative_population",),
        owner=None,
        site=GameConstraintSite.PATH,
        equality=False,
        residual_shape=(),
        time_dependent=False,
        state_dependent=False,
        control_dependencies=("representative_population",),
    )
    constraints = OpenLoopGameConstraints(population_partition, (agg_block,))
    individual_constraints = OpenLoopGameConstraints(population_partition, ())
    multiplier_ids = tuple(
        f"aggregate-liquidity-cap:step-{step}" for step in range(horizon)
    )
    return constraints, individual_constraints, multiplier_ids


def _build_constrained_mfg_problem(
    problem: MultiDeskCrowdingProblem,
    q0_particles: Array,
    initial_particle_states: Array,
    dt: Array,
    cap: float,
    /,
) -> tuple[ConstrainedMeanFieldGameProblem, list[Array]]:
    """Assemble the aggregate-variational ConstrainedMeanFieldGameProblem."""
    dtype = problem.initial_inventories.dtype
    times = problem.time_grid.times.astype(dtype)
    num_particles = q0_particles.shape[0]
    horizon = dt.shape[0]
    zero_shock = jnp.asarray(0.0, dtype=dtype)
    initial_flow = EmpiricalMeanField(
        times,
        initial_particle_states[:, :, None],
        sample_shape=(num_particles,),
        state_shape=(1,),
        mean_field_id=f"{problem.problem_id}:cmfg-init",
        source_path_id=f"{problem.problem_id}:cmfg-init-paths",
    )
    constraints, individual_constraints, multiplier_ids = _build_cmfg_constraints(
        horizon, cap
    )
    multiplier_layout = constraints.layout(num_path_sites=horizon).multiplier_layout(
        variational=True
    )
    br_cache: dict[str, tuple[Array, Array, Array]] = {}
    solve_valid_flags: list[Array] = []
    counter = {"seq": 0}

    def best_response(
        flow: EmpiricalMeanField, args: object
    ) -> FrozenLawBestResponseResult:
        del args
        response, states, _, orig_stat, mu, br_ok = _mfg_frozen_best_response(
            problem,
            flow,
            q0_particles,
            dt,
            zero_shock,
            tag=f"{problem.problem_id}:cmfg",
            apply_cap=True,
        )
        br_cache[response.flow_id] = (states, orig_stat, mu)
        solve_valid_flags.append(br_ok)
        return response

    def induced_flow(
        response: FrozenLawBestResponseResult, args: object
    ) -> EmpiricalMeanField:
        del args
        counter["seq"] += 1
        seq = counter["seq"]
        states, _, _ = br_cache[response.flow_id]
        return EmpiricalMeanField(
            times,
            states[:, :, None],
            sample_shape=(num_particles,),
            state_shape=(1,),
            mean_field_id=f"{problem.problem_id}:cmfg-induced:{seq}",
            source_path_id=f"{problem.problem_id}:cmfg-forward:{seq}",
        )

    def law_distance(
        current: EmpiricalMeanField, candidate: EmpiricalMeanField, args: object
    ) -> Array:
        del args
        m_curr, _ = _mfg_flow_mean_state_and_rate(current, dt)
        m_cand, _ = _mfg_flow_mean_state_and_rate(candidate, dt)
        return jnp.max(jnp.abs(m_curr - m_cand))

    fp_problem = MeanFieldGameFixedPointProblem(
        initial_flow,
        best_response,
        induced_flow,
        law_distance,
        best_response_id=f"{problem.problem_id}:cmfg-br",
        induced_flow_id=f"{problem.problem_id}:cmfg-induced",
        law_distance_id=f"{problem.problem_id}:cmfg-distance",
        problem_id=f"{problem.problem_id}:cmfg-fp",
    )

    def individual_evidence(
        response: FrozenLawBestResponseResult, args: object
    ) -> MeanFieldIndividualConstraintEvidence:
        del args
        states, orig_stat, _ = br_cache[response.flow_id]
        mean_states = jnp.mean(states, axis=0)
        mean_controls = (mean_states[:-1] - mean_states[1:]) / dt
        view = TrajectoryOptimizationView(
            times,
            mean_states[:, None],
            mean_controls[:, None],
            case_shape=(),
            state_shape=(1,),
            control_shape=(1,),
            approximation_id=f"{problem.problem_id}:cmfg-view",
        )
        feas = evaluate_game_feasibility(individual_constraints, view)
        return MeanFieldIndividualConstraintEvidence(
            feas,
            orig_stat,
            best_response_flow_id=response.flow_id,
            best_response_path_id=response.paths.path_id,
            evidence_id=f"{problem.problem_id}:cmfg-individual-kkt",
        )

    def aggregate_derivative_evidence(
        response: FrozenLawBestResponseResult,
        induced: EmpiricalMeanField,
        prices: Array,
        args: object,
    ) -> MeanFieldAggregateConstraintDerivativeEvidence:
        del args
        return MeanFieldAggregateConstraintDerivativeEvidence(
            jnp.eye(horizon, dtype=dtype),
            prices,
            best_response_flow_id=response.flow_id,
            best_response_path_id=response.paths.path_id,
            induced_flow_id=induced.mean_field_id,
            aggregate_law_constraints_id=f"{problem.problem_id}:cmfg-agg-cap",
            multiplier_ids=multiplier_ids,
            evidence_id=f"{problem.problem_id}:cmfg-agg-jacobian",
        )

    cmfg_problem = ConstrainedMeanFieldGameProblem(
        fp_problem,
        constraints,
        concept=MeanFieldConstraintConcept.AGGREGATE_VARIATIONAL,
        multiplier_layout=multiplier_layout,
        multiplier_ids=multiplier_ids,
        individual_evidence=individual_evidence,
        aggregate_law_residuals=lambda induced, args: (
            _mfg_flow_mean_state_and_rate(induced, dt)[1] - cap,
        ),
        aggregate_derivative_evidence=aggregate_derivative_evidence,
        multipliers=lambda response, induced, args: br_cache[response.flow_id][2],
        individual_evidence_id=f"{problem.problem_id}:cmfg-individual-kkt",
        aggregate_law_constraints_id=f"{problem.problem_id}:cmfg-agg-cap",
        aggregate_derivative_evidence_id=f"{problem.problem_id}:cmfg-agg-jacobian",
        multiplier_callback_id=f"{problem.problem_id}:cmfg-multipliers",
        problem_id=f"{problem.problem_id}:constrained-mfg",
    )
    return cmfg_problem, solve_valid_flags


def _solve_internalized_constrained_mfg_fixed_point(
    problem: MultiDeskCrowdingProblem,
    h_indiv: Array,
    l0: Array,
    lt: Array,
    q0_mean: Array,
    crb_u: Array,
    pigou: Array,
    dt: Array,
    cap: float,
    /,
    *,
    maximum_iterations: int,
    consistency_tolerance: float,
    damping: float,
) -> tuple[Array, Array]:
    """Solve Pigouvian-internalized constrained MFG via damped fixed-point QP iteration."""
    dtype = dt.dtype
    horizon = dt.shape[0]
    zero_shock = jnp.asarray(0.0, dtype=dtype)
    eye_h = jnp.eye(horizon, dtype=dtype)
    cap_rhs = jnp.full((horizon,), cap, dtype=dtype)
    alpha = jnp.asarray(damping, dtype=dtype)
    one_minus_alpha = jnp.asarray(1.0 - damping, dtype=dtype)

    int_u = crb_u
    converged = False
    qp_valid = True
    for iteration in range(maximum_iterations):
        int_q = _rollout_linear_inventories(q0_mean, int_u, dt)
        b_int = _mfg_individual_linear(
            problem, dt, l0, lt, q0_mean, int_q[:-1], int_u, zero_shock, pigou
        )
        qp_int = QuadraticProgram(
            h_indiv,
            b_int,
            inequality_matrix=eye_h,
            inequality_rhs=cap_rhs,
            problem_id=f"{problem.problem_id}:cmfg-int-qp:{iteration}",
        )
        qp_res = solve_quadratic_program(qp_int, policy=_qp_policy())
        if not bool(jax.device_get(qp_res.valid)):
            qp_valid = False
            break
        candidate_u = qp_res.primal
        delta = float(jax.device_get(jnp.max(jnp.abs(candidate_u - int_u))))
        int_u = one_minus_alpha * int_u + alpha * candidate_u
        if isfinite(delta) and delta <= consistency_tolerance:
            converged = True
            break
    return int_u, jnp.asarray(qp_valid and converged, dtype=jnp.bool_)


def _solve_constrained_mfg_route(
    problem: MultiDeskCrowdingProblem,
    /,
    *,
    maximum_iterations: int,
    consistency_tolerance: float,
    damping: float,
) -> CRBInternalizationResult:
    if problem.aggregate_flow_cap is None:
        raise ValueError(
            "mode='constrained_mfg' requires aggregate_flow_cap to be specified on MultiDeskCrowdingProblem."
        )
    dtype = problem.initial_inventories.dtype
    dt = _step_durations(problem.time_grid, dtype)
    q0_particles = _mfg_initial_particles(problem)
    cap = problem.aggregate_flow_cap
    zero_shock = jnp.asarray(0.0, dtype=dtype)
    h_indiv, l0, lt = _mfg_individual_system(problem, dt)
    q0_mean = jnp.mean(q0_particles)
    q0_dev = q0_particles - q0_mean
    b_unit = -problem.inventory_risk * (l0.T @ dt) - problem.terminal_penalty * lt
    u_unit, unit_ok = _solve_dense_vector(
        h_indiv, -b_unit, f"{problem.problem_id}:cmfg-unit"
    )
    q_unit = _rollout_linear_inventories(jnp.asarray(1.0, dtype=dtype), u_unit, dt)
    _, damped_bar_q, damped_ok = _damped_mfg_mean_fixed_point(
        problem,
        q0_mean,
        dt,
        zero_shock,
        apply_cap=True,
        maximum_iterations=maximum_iterations,
        consistency_tolerance=consistency_tolerance,
        damping=damping,
        tag=f"{problem.problem_id}:cmfg",
    )
    init_particle_states = damped_bar_q[None, :] + q0_dev[:, None] * q_unit[None, :]

    cmfg_problem, fp_solve_flags = _build_constrained_mfg_problem(
        problem, q0_particles, init_particle_states, dt, cap
    )
    cmfg_plan = ConstrainedMeanFieldGamePlan(
        maximum_iterations=1,
        consistency_tolerance=consistency_tolerance,
        feasibility_tolerance=1.0e-6,
        kkt_tolerance=1.0e-5,
        damping=1.0,
        minimum_effective_sample_size=2.0,
        problem_id=cmfg_problem.problem_id,
    )
    cmfg_result = solve_constrained_mean_field_game(cmfg_problem, cmfg_plan)

    bar_q, bar_u = _mfg_flow_mean_state_and_rate(cmfg_result.flow, dt)
    selfish_total = jnp.mean(
        jax.vmap(
            lambda q_i, dq_i: _mfg_continuum_cost(
                problem, dt, q_i, bar_u + dq_i * u_unit, bar_q[:-1], bar_u, zero_shock
            )
        )(q0_particles, q0_dev)
    )
    crb_u, crb_q, pigou, crb_total, crb_qp, mfc_result, crb_solve_ok = (
        _solve_continuum_mfc_crb(problem, dt, q0_particles, zero_shock, apply_cap=True)
    )

    int_u, int_valid = _solve_internalized_constrained_mfg_fixed_point(
        problem,
        h_indiv,
        l0,
        lt,
        q0_mean,
        crb_u,
        pigou,
        dt,
        cap,
        maximum_iterations=maximum_iterations,
        consistency_tolerance=consistency_tolerance,
        damping=damping,
    )
    int_q = _rollout_linear_inventories(q0_mean, int_u, dt)
    internalized_total = jnp.mean(
        jax.vmap(
            lambda q_i, dq_i: _mfg_continuum_cost(
                problem, dt, q_i, int_u + dq_i * u_unit, int_q[:-1], int_u, zero_shock
            )
        )(q0_particles, q0_dev)
    )
    poa = jnp.where(crb_total > 0.0, selfish_total / crb_total, jnp.nan)
    fp_solves_ok = damped_ok & (
        jnp.all(jnp.stack(tuple(fp_solve_flags)))
        if fp_solve_flags
        else jnp.asarray(True, dtype=jnp.bool_)
    )
    crb_valid = (
        mfc_result.valid
        & crb_solve_ok
        & (jnp.asarray(True, dtype=jnp.bool_) if crb_qp is None else crb_qp.valid)
    )
    return _assemble_result(
        problem=problem,
        mode="constrained_mfg",
        selfish_controls=bar_u[:, None],
        selfish_inventories=bar_q[:, None],
        selfish_desk_costs=jnp.asarray([selfish_total], dtype=dtype),
        selfish_total_cost=selfish_total,
        crb_controls=crb_u[:, None],
        crb_inventories=crb_q[:, None],
        crb_desk_costs=jnp.asarray([crb_total], dtype=dtype),
        crb_total_cost=crb_total,
        pigouvian_transfer_prices=pigou[:, None],
        internalized_controls=int_u[:, None],
        internalized_total_cost=internalized_total,
        valid=(
            cmfg_result.valid
            & fp_solves_ok
            & unit_ok
            & crb_valid
            & int_valid
            & jnp.isfinite(poa)
        ),
        scope="constrained-variational-mfg-kkt-vs-crb-mfc-candidate-only",
        constrained_mfg_result=cmfg_result,
        crb_qp_result=crb_qp,
        crb_mfc_result=mfc_result,
    )


def _lifted_stage_costs_from_state(
    problem: MultiDeskCrowdingProblem,
    state: Array,
    flat_control: Array,
    dt: Array,
    /,
) -> Array:
    """Evaluate multi-stage nonlinear crowding stage costs per desk from lifted controls."""
    horizon = dt.shape[0]
    n = problem.num_desks
    controls = flat_control.reshape((n, horizon)).T
    inventories = _rollout_linear_inventories(state, controls, dt)
    q_stage = inventories[:-1]
    peer_denom = float(n - 1)
    desk_denom = float(n)
    q_sum = jnp.sum(q_stage, axis=-1, keepdims=True)
    u_sum = jnp.sum(controls, axis=-1, keepdims=True)
    q_peer = (q_sum - q_stage) / peer_denom
    u_peer = (u_sum - controls) / peer_denom
    u_avg = u_sum / desk_denom
    stage = dt[:, None] * (
        0.5 * problem.inventory_risk * jnp.square(q_stage)
        + 0.5 * problem.crowding_risk * q_stage * q_peer
        + problem.own_impact * jnp.square(controls)
        + problem.cross_impact * controls * u_peer
        + problem.permanent_impact * q_stage * u_avg
    )
    if problem.nonlinear_impact_weight > 0.0:
        ratio = problem.cross_impact / problem.own_impact
        stage = stage + dt[:, None] * (
            0.25 * problem.nonlinear_impact_weight * jnp.power(controls, 4)
            + 0.5
            * problem.nonlinear_impact_weight
            * ratio
            * jnp.square(controls)
            * jnp.square(u_peer)
        )
    return jnp.sum(stage, axis=0)


def _solve_lifted_ilq_game(
    problem: MultiDeskCrowdingProblem,
    dynamics: DiscreteControlDynamics,
    lifted_grid: TimeGrid,
    partition: PlayerControlPartition,
    stage_costs: tuple[_ILQStageCostFn, ...],
    terminal_costs: tuple[_ILQTerminalCostFn, ...],
    warm_controls: Array,
    /,
    *,
    maximum_iterations: int,
    problem_id: str,
    policy_id: str,
) -> LocalNominalNashResult:
    """Solve one lifted multi-stage nonlinear game via residual-globalized iLQ."""
    dtype = problem.initial_inventories.dtype
    n = problem.num_desks
    joint_size = n * problem.time_grid.num_steps
    ilq_problem = DeterministicFeedbackGameProblem(
        dynamics,
        lifted_grid,
        problem.initial_inventories,
        partition,
        stage_costs=stage_costs,
        terminal_costs=terminal_costs,
        problem_id=problem_id,
    )
    scaling = ILQGameScaling(
        jnp.ones((n,), dtype=dtype),
        jnp.ones((joint_size,), dtype=dtype),
        jnp.ones((partition.num_players,), dtype=dtype),
    )
    warm_policy = AffineFeedbackPolicy(
        jnp.zeros((1, joint_size, n), dtype=dtype),
        warm_controls.T.reshape((1, joint_size)),
        time_grid=lifted_grid,
        state_size=n,
        policy_id=policy_id,
    )
    return solve_ilq_feedback_game(
        ilq_problem,
        scaling,
        warm_policy,
        maximum_iterations=maximum_iterations,
        residual_tolerance=1.0e-7,
        step_tolerance=1.0e-7,
        dynamics_tolerance=1.0e-8,
    )


def _build_ilq_lifted_context(
    problem: MultiDeskCrowdingProblem,
    dt: Array,
    /,
) -> tuple[TimeGrid, DiscreteControlDynamics, PlayerControlPartition, Array]:
    """Assemble lifted horizon grid, multi-stage trajectory dynamics, and LQR warm start."""
    dtype = problem.initial_inventories.dtype
    horizon = problem.time_grid.num_steps
    n = problem.num_desks
    joint_size = n * horizon
    lifted_grid = TimeGrid(
        jnp.asarray([problem.time_grid.t0, problem.time_grid.t1], dtype=dtype),
        time_id=f"{problem.problem_id}:ilq-lifted-grid",
    )
    system = DiscreteSystem(
        lambda context, state, control, args: _rollout_linear_inventories(
            state, control.reshape((n, horizon)).T, dt
        )[-1],
        state_layout=StateLayout((n,)),
        input_layout=InputLayout((joint_size,), roles="control"),
        system_id=f"{problem.problem_id}:ilq-lifted-system",
    )
    dynamics = DiscreteControlDynamics(system)
    partition = PlayerControlPartition(problem.desk_ids, (horizon,) * n)
    a, b, _, _, _, _, q_crb, r_crb, q_term_crb, terminal_const_crb = (
        _build_finite_lq_matrices(problem)
    )
    lqr_warm = finite_horizon_lqr(
        a,
        b,
        q_crb,
        r_crb,
        q_term_crb,
        terminal_constant=terminal_const_crb,
        time_grid=problem.time_grid,
        policy_id=f"{problem.problem_id}:ilq-warm-crb",
    )
    warm_controls, _ = _rollout_affine_policy(
        problem.initial_inventories, lqr_warm.feedback_gain, lqr_warm.feedforward, dt
    )
    return lifted_grid, dynamics, partition, warm_controls


def _solve_ilq_feedback_route(
    problem: MultiDeskCrowdingProblem,
    /,
    *,
    maximum_iterations: int,
) -> CRBInternalizationResult:
    """Solve nonlinear crowding Nash & CRB via residual-globalized iLQ over problem.time_grid.

    The full multi-stage inventory rollout and per-step nonlinear crowding costs on
    ``problem.time_grid`` are lifted onto a single horizon macro-step so that
    ``solve_ilq_feedback_game``'s open-loop ``nominal_nash_residual`` certifies exact
    multi-stage trajectory Nash stationarity (matching ``open_loop_gne`` when
    ``nonlinear_impact_weight == 0``).
    """
    dtype = problem.initial_inventories.dtype
    dt = _step_durations(problem.time_grid, dtype)
    horizon = problem.time_grid.num_steps
    n = problem.num_desks
    joint_size = n * horizon
    lifted_grid, dynamics, partition, warm_controls = _build_ilq_lifted_context(
        problem, dt
    )

    def _unpack(flat_control: Array) -> Array:
        return flat_control.reshape((n, horizon)).T

    def _desk_stage(
        desk_index: int, transfer_prices: Array | None = None
    ) -> _ILQStageCostFn:
        def stage_cost(
            context: DiscreteStepContext, state: Array, control: Array, args: object
        ) -> Array:
            del context, args
            base = _lifted_stage_costs_from_state(problem, state, control, dt)[desk_index]
            if transfer_prices is None:
                return base
            return base + jnp.sum(
                dt * transfer_prices[:, desk_index] * _unpack(control)[:, desk_index]
            )

        return stage_cost

    def _desk_terminal(desk_index: int) -> _ILQTerminalCostFn:
        def terminal_cost(time: Array, state: Array, args: object) -> Array:
            del time, args
            return 0.5 * problem.terminal_penalty * jnp.square(state[desk_index])

        return terminal_cost

    desk_terminals = tuple(_desk_terminal(i) for i in range(n))
    selfish_ilq = _solve_lifted_ilq_game(
        problem,
        dynamics,
        lifted_grid,
        partition,
        tuple(_desk_stage(i) for i in range(n)),
        desk_terminals,
        warm_controls,
        maximum_iterations=maximum_iterations,
        problem_id=f"{problem.problem_id}:ilq-feedback",
        policy_id=f"{problem.problem_id}:ilq-warm-selfish",
    )
    selfish_controls = _unpack(selfish_ilq.trajectory.controls[0])
    selfish_inventories = _rollout_linear_inventories(
        problem.initial_inventories, selfish_controls, dt
    )
    selfish_desk_costs = selfish_ilq.player_costs
    selfish_total = jnp.sum(selfish_desk_costs)

    crb_partition = PlayerControlPartition(("crb_planner",), (joint_size,))
    crb_ilq = _solve_lifted_ilq_game(
        problem,
        dynamics,
        lifted_grid,
        crb_partition,
        (
            lambda context, state, control, args: jnp.sum(
                _lifted_stage_costs_from_state(problem, state, control, dt)
            ),
        ),
        (
            lambda time, state, args: (
                0.5 * problem.terminal_penalty * jnp.sum(jnp.square(state))
            ),
        ),
        warm_controls,
        maximum_iterations=maximum_iterations,
        problem_id=f"{problem.problem_id}:crb-ilq-planner",
        policy_id=f"{problem.problem_id}:ilq-warm-crb-policy",
    )
    crb_controls = _unpack(crb_ilq.trajectory.controls[0])
    crb_inventories = _rollout_linear_inventories(
        problem.initial_inventories, crb_controls, dt
    )
    crb_desk_costs = _finite_desk_costs(problem, crb_controls, include_nonlinear=True)
    crb_total = jnp.sum(crb_desk_costs)

    pigou = _finite_pigouvian_prices(problem, crb_controls, include_nonlinear=True)
    internalized_ilq = _solve_lifted_ilq_game(
        problem,
        dynamics,
        lifted_grid,
        partition,
        tuple(_desk_stage(i, pigou) for i in range(n)),
        desk_terminals,
        crb_controls,
        maximum_iterations=maximum_iterations,
        problem_id=f"{problem.problem_id}:ilq-feedback-internalized",
        policy_id=f"{problem.problem_id}:ilq-internalized-warm",
    )
    internalized_controls = _unpack(internalized_ilq.trajectory.controls[0])
    internalized_total = jnp.sum(
        _finite_desk_costs(problem, internalized_controls, include_nonlinear=True)
    )
    poa = jnp.where(crb_total > 0.0, selfish_total / crb_total, jnp.nan)
    return _assemble_result(
        problem=problem,
        mode="ilq_feedback",
        selfish_controls=selfish_controls,
        selfish_inventories=selfish_inventories,
        selfish_desk_costs=selfish_desk_costs,
        selfish_total_cost=selfish_total,
        crb_controls=crb_controls,
        crb_inventories=crb_inventories,
        crb_desk_costs=crb_desk_costs,
        crb_total_cost=crb_total,
        pigouvian_transfer_prices=pigou,
        internalized_controls=internalized_controls,
        internalized_total_cost=internalized_total,
        valid=(
            selfish_ilq.successful
            & crb_ilq.successful
            & internalized_ilq.successful
            & jnp.isfinite(poa)
        ),
        scope="nonlinear-ilq-local-nominal-nash-vs-crb-candidate-only",
        ilq_feedback_result=selfish_ilq,
        crb_ilq_result=crb_ilq,
    )


def _assemble_result(
    *,
    problem: MultiDeskCrowdingProblem,
    mode: CrowdingEquilibriumMode,
    selfish_controls: Array,
    selfish_inventories: Array,
    selfish_desk_costs: Array,
    selfish_total_cost: Array,
    crb_controls: Array,
    crb_inventories: Array,
    crb_desk_costs: Array,
    crb_total_cost: Array,
    pigouvian_transfer_prices: Array,
    internalized_controls: Array,
    internalized_total_cost: Array,
    valid: Array,
    scope: str,
    open_loop_gne_result: OpenLoopGNEResult | None = None,
    feedback_nash_result: (
        FiniteHorizonLQFeedbackNashResult
        | FiniteHorizonMultiplicativeLQFeedbackNashResult
        | None
    ) = None,
    common_noise_mfg_result: CommonNoiseMeanFieldResult | None = None,
    constrained_mfg_result: ConstrainedMeanFieldGameResult | None = None,
    ilq_feedback_result: LocalNominalNashResult | None = None,
    crb_lqr_result: FiniteHorizonLQRResult | None = None,
    crb_qp_result: ConvexProgramResult | None = None,
    crb_ilq_result: LocalNominalNashResult | None = None,
    crb_mfc_result: MeanFieldControlResult | None = None,
    fire_sale_diagnostics: CommonNoiseFireSaleDiagnostics | None = None,
) -> CRBInternalizationResult:
    poa = jnp.where(crb_total_cost > 0.0, selfish_total_cost / crb_total_cost, jnp.nan)
    crowding_tax = selfish_total_cost - crb_total_cost
    reduction = selfish_total_cost - internalized_total_cost
    return CRBInternalizationResult(
        problem=problem,
        selfish_controls=selfish_controls,
        selfish_inventories=selfish_inventories,
        selfish_desk_costs=selfish_desk_costs,
        selfish_total_cost=selfish_total_cost,
        crb_controls=crb_controls,
        crb_inventories=crb_inventories,
        crb_desk_costs=crb_desk_costs,
        crb_total_cost=crb_total_cost,
        price_of_anarchy=poa,
        crowding_tax=crowding_tax,
        pigouvian_transfer_prices=pigouvian_transfer_prices,
        internalized_controls=internalized_controls,
        internalized_total_cost=internalized_total_cost,
        internalized_cost_reduction=reduction,
        open_loop_gne_result=open_loop_gne_result,
        feedback_nash_result=feedback_nash_result,
        common_noise_mfg_result=common_noise_mfg_result,
        constrained_mfg_result=constrained_mfg_result,
        ilq_feedback_result=ilq_feedback_result,
        crb_lqr_result=crb_lqr_result,
        crb_qp_result=crb_qp_result,
        crb_ilq_result=crb_ilq_result,
        crb_mfc_result=crb_mfc_result,
        fire_sale_diagnostics=fire_sale_diagnostics,
        valid=valid,
        mode=mode,
        problem_id=problem.problem_id,
        physical_law_id=(
            None if problem.physical_law is None else problem.physical_law.law_id
        ),
        result_label=_RESULT_LABEL,
        scope=scope,
        candidate_evaluation_only=True,
        live_trading=False,
        trade_emission=False,
    )


@checked
def solve_crb_vs_crowding_equilibrium(
    problem: MultiDeskCrowdingProblem,
    /,
    *,
    mode: CrowdingEquilibriumMode = "open_loop_gne",
    audit_best_responses: bool = False,
    maximum_iterations: int = 40,
    consistency_tolerance: float = 1.0e-7,
    damping: float = 0.5,
) -> CRBInternalizationResult:
    """Solve selfish multi-desk crowding equilibrium and centralized CRB planner."""
    resolved_mode = parse(mode, CrowdingEquilibriumMode, "mode")
    if not isinstance(audit_best_responses, bool):
        raise TypeError("audit_best_responses must be a bool.")
    max_iter = _positive_int(maximum_iterations, "maximum_iterations", minimum=1)
    tol = positive_finite_float(consistency_tolerance, "consistency_tolerance")
    if isinstance(damping, (bool, np.bool_)):
        raise TypeError("damping must be a real float, not a boolean.")
    damp = float(damping)
    if not isfinite(damp) or not 0.0 < damp <= 1.0:
        raise ValueError("damping must be finite and lie in (0, 1].")

    match resolved_mode:
        case "open_loop_gne":
            return _solve_open_loop_gne_route(
                problem, audit_best_responses=audit_best_responses
            )
        case "feedback_nash":
            return _solve_feedback_nash_route(problem)
        case "common_noise_mfg":
            return _solve_common_noise_mfg_route(
                problem,
                maximum_iterations=max_iter,
                consistency_tolerance=tol,
                damping=damp,
            )
        case "constrained_mfg":
            return _solve_constrained_mfg_route(
                problem,
                maximum_iterations=max_iter,
                consistency_tolerance=tol,
                damping=damp,
            )
        case "ilq_feedback":
            return _solve_ilq_feedback_route(problem, maximum_iterations=max_iter)
        case _ as unreachable:
            assert_never(unreachable)


__all__ = [
    "CRBInternalizationResult",
    "CommonNoiseFireSaleDiagnostics",
    "CrowdingEquilibriumMode",
    "MultiDeskCrowdingProblem",
    "solve_crb_vs_crowding_equilibrium",
]
