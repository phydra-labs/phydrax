#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Financial rare-event path sampling (TPS/TIS/RETIS), committors, and Girsanov tilting."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._validation import (
    finite_real_scalar,
    nonnegative_integer,
    positive_integer,
)
from ...linalg import (
    DenseLinearOperator,
    DensePropertyVerificationPolicy,
    FactorizationPolicy,
    factorize,
    verify_dense_properties,
)
from ...stochastic._measure_change import (
    diffusion_measure_change,
    DiffusionMeasureChange,
)
from ...stochastic.path_sampling import (
    block_mean_uncertainty,
    CommittorFitPlan,
    CommittorFitResult,
    CorrelatedUncertainty,
    DynamicsKernelCapabilities,
    DynamicsStep,
    estimate_reactive_flux,
    factorize_tis_rate,
    FirstPassagePathEnsemble,
    fit_committor,
    FunctionalDynamicsKernel,
    initialize_retis,
    initialize_tis,
    initialize_tps,
    InterfaceNetworkPlan,
    moving_block_bootstrap_uncertainty,
    NormalizedStochasticPathAction,
    PATH_PROPAGATION_OVERFLOW,
    PATH_PROPAGATION_SUCCESS,
    PathBuffer,
    predict_committor,
    prepare_retis,
    prepare_tis,
    prepare_tps,
    PreparedRETIS,
    PreparedTIS,
    PreparedTPS,
    ReactiveFluxEstimate,
    retis_step,
    RETISPlan,
    RETISState,
    StateRegionPlan,
    tis_step,
    TISPlan,
    TISRateFactorization,
    TISState,
    tps_step,
    TPSPlan,
    TPSState,
    UniformShootingSelector,
)
from ...typing import checked, parse, PRNGKey
from ..core._evidence import FinanceEvidenceBinding
from ..core._laws import PhysicalLaw, StressLaw


type RareEventSamplerKind = Literal["tps", "tis", "retis"]
type RareEventScenarioKind = Literal[
    "drawdown_cascade",
    "barrier_knock_in",
    "margin_spiral",
    "correlated_default",
]
type RareEventMoveKind = Literal["one-way-shooting", "two-way-shooting"]
type RareEventUncertaintyMethod = Literal["moving_block_bootstrap", "block_means"]
type RareEventLaw = PhysicalLaw | StressLaw


def _positive_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive.")
    return resolved


def _nonnegative_real(value: object, name: str, /) -> float:
    resolved = finite_real_scalar(value, name)
    if resolved < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return resolved


def _default_rare_event_evidence(
    law_id: str,
    spec_id: str,
    route_id: str,
    /,
) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (canonical_fingerprint({"kind": "rare-event-data-evidence", "law_id": law_id}),),
        (
            canonical_fingerprint(
                {"kind": "rare-event-model-evidence", "spec_id": spec_id}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "rare-event-numerical-evidence", "route_id": route_id}
            ),
        ),
        (
            canonical_fingerprint(
                {
                    "kind": "rare-event-use-evidence",
                    "support_tier": "candidate",
                    "pricing_law_relabeling": False,
                    "live_trading": False,
                }
            ),
        ),
    )


def _scenario_order_parameter(
    states: Array,
    weights: Array,
    scenario_kind: RareEventScenarioKind,
    /,
) -> Array:
    match scenario_kind:
        case "barrier_knock_in":
            return ein.contract("...d,d->...", states, weights)
        case "drawdown_cascade":
            return -ein.contract("...d,d->...", states, weights)
        case "margin_spiral":
            return -ein.contract("...d,d->...", states, weights)
        case "correlated_default":
            return jnp.max(-states, axis=-1)
        case _:
            assert_never(scenario_kind)


def _scenario_order_gradient(
    weights: Array,
    scenario_kind: RareEventScenarioKind,
    /,
) -> Array:
    match scenario_kind:
        case "barrier_knock_in":
            return weights
        case "drawdown_cascade" | "margin_spiral":
            return -weights
        case "correlated_default":
            return -jnp.ones_like(weights)
        case _:
            assert_never(scenario_kind)


def _scenario_ascent_direction(
    weights: Array,
    scenario_kind: RareEventScenarioKind,
    /,
) -> Array:
    norm_sq = jnp.maximum(jnp.sum(weights * weights), jnp.finfo(jnp.float64).tiny)
    match scenario_kind:
        case "barrier_knock_in":
            return weights / norm_sq
        case "drawdown_cascade" | "margin_spiral":
            return -weights / norm_sq
        case "correlated_default":
            return -jnp.ones_like(weights)
        case _:
            assert_never(scenario_kind)


def _validate_rare_event_arrays(
    initial_state: ArrayLike,
    drift: ArrayLike,
    covariance: ArrayLike,
    asset_weights: ArrayLike | None,
    /,
) -> tuple[Array, Array, Array, Array]:
    init_host = np.atleast_1d(np.asarray(initial_state, dtype=np.float64))
    drift_host = np.atleast_1d(np.asarray(drift, dtype=np.float64))
    cov_host = np.atleast_2d(np.asarray(covariance, dtype=np.float64))
    if init_host.ndim != 1 or init_host.shape[0] < 1:
        raise ValueError("initial_state must be a non-empty 1D state vector.")
    dim = init_host.shape[0]
    if drift_host.shape != (dim,):
        raise ValueError("drift must have the same shape as initial_state.")
    if cov_host.shape != (dim, dim):
        raise ValueError("covariance must have shape (state_dim, state_dim).")
    if (
        not np.all(np.isfinite(init_host))
        or not np.all(np.isfinite(drift_host))
        or not np.all(np.isfinite(cov_host))
    ):
        raise ValueError("initial_state, drift, and covariance must be finite.")
    if not np.allclose(cov_host, cov_host.T, atol=1.0e-10, rtol=1.0e-10):
        raise ValueError("covariance must be symmetric.")
    cov_sym = jnp.asarray(0.5 * (cov_host + cov_host.T), dtype=jnp.float64)
    cov_evidence = verify_dense_properties(
        cov_sym,
        policy=DensePropertyVerificationPolicy(require_positive_definite=True),
    )
    cov_factor = factorize(
        DenseLinearOperator(cov_evidence.matrix, properties=cov_evidence.properties),
        FactorizationPolicy("cholesky"),
    )
    chol_arr = jnp.asarray(cov_factor.prepared_solve.state.factor, dtype=jnp.float64)
    cov_pd = (
        cov_evidence.successful
        & (cov_factor.rank() == dim)
        & jnp.all(jnp.isfinite(chol_arr))
    )
    if not bool(jax.device_get(cov_pd)):
        raise ValueError("covariance must be strictly positive definite.")
    if asset_weights is None:
        weights_host = np.full((dim,), 1.0 / float(dim), dtype=np.float64)
    else:
        weights_host = np.atleast_1d(np.asarray(asset_weights, dtype=np.float64))
        if weights_host.shape != (dim,) or not np.all(np.isfinite(weights_host)):
            raise ValueError("asset_weights must be finite and align with initial_state.")
        if float(np.linalg.norm(weights_host)) <= 0.0:
            raise ValueError("asset_weights must be non-zero.")
    return (
        jnp.asarray(init_host, dtype=jnp.float64),
        jnp.asarray(drift_host, dtype=jnp.float64),
        chol_arr,
        jnp.asarray(weights_host, dtype=jnp.float64),
    )


def _stationary_a_density_params(
    spec: FinancialRareEventSpec,
    /,
) -> tuple[Array, Array]:
    if spec.state_dim != 1:
        raise ValueError(
            "use_stationary_a_density=True is supported only for 1D specifications."
        )
    if spec.drift_fn is not None:
        raise ValueError(
            "use_stationary_a_density=True is not supported with a custom drift_fn."
        )
    if spec.order_parameter_fn is not None:
        grad_lambda = jax.grad(lambda s: spec.order_parameter(s))(spec.initial_state)
    else:
        grad_lambda = _scenario_order_gradient(spec.asset_weights, spec.scenario_kind)
    mu_lambda = jnp.sum(grad_lambda * spec.drift)
    lt_g = ein.contract("ji,j->i", spec.covariance_cholesky, grad_lambda)
    sigma_lambda_sq = jnp.sum(lt_g * lt_g)
    mu_host = float(jax.device_get(mu_lambda))
    sigma_sq_host = float(jax.device_get(sigma_lambda_sq))
    if not np.isfinite(mu_host) or not np.isfinite(sigma_sq_host) or sigma_sq_host <= 0.0:
        raise ValueError(
            "use_stationary_a_density=True requires finite drift and strictly positive "
            "diffusion variance in order-parameter space."
        )
    if mu_host >= 0.0:
        raise ValueError(
            "use_stationary_a_density=True requires strictly restoring drift in "
            "order-parameter space (mu_lambda < 0)."
        )
    rate_param = -2.0 * mu_lambda / sigma_lambda_sq
    log_jacobian = jnp.log(jnp.abs(grad_lambda[0]))
    return rate_param, log_jacobian


def _validate_interface_ladder(
    calm_threshold: float,
    crisis_threshold: float,
    interfaces: Sequence[float],
    /,
) -> tuple[float, float, tuple[float, ...]]:
    calm = finite_real_scalar(calm_threshold, "calm_threshold")
    crisis = finite_real_scalar(crisis_threshold, "crisis_threshold")
    if crisis <= calm:
        raise ValueError("crisis_threshold must exceed calm_threshold.")
    levels = tuple(finite_real_scalar(level, "interface") for level in interfaces)
    if not levels:
        raise ValueError("interfaces must contain at least one level.")
    if levels[0] < calm or levels[-1] >= crisis:
        raise ValueError(
            "interfaces must satisfy calm_threshold <= lambda_0 < ... < lambda_{M-1} < crisis_threshold."
        )
    if any(right <= left for left, right in zip(levels[:-1], levels[1:], strict=True)):
        raise ValueError("interfaces must be strictly increasing.")
    return calm, crisis, levels


@final
class FinancialRareEventSpec(StrictModule):
    """P-law or stress-law specification for financial rare-event path sampling."""

    initial_state: Array
    drift: Array
    covariance_cholesky: Array
    asset_weights: Array
    law: RareEventLaw = eqx.field(static=True)
    scenario_kind: RareEventScenarioKind = eqx.field(static=True)
    time_step: float = eqx.field(static=True)
    calm_threshold: float = eqx.field(static=True)
    crisis_threshold: float = eqx.field(static=True)
    interfaces: tuple[float, ...] = eqx.field(static=True)
    feedback_strength: float = eqx.field(static=True)
    initial_density_scale: float = eqx.field(static=True)
    use_stationary_a_density: bool = eqx.field(static=True)
    order_parameter_fn: Callable[[Array], Array] | None = eqx.field(static=True)
    drift_fn: Callable[[Array], Array] | None = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        law: RareEventLaw,
        *,
        scenario_kind: RareEventScenarioKind = "drawdown_cascade",
        initial_state: ArrayLike,
        drift: ArrayLike,
        covariance: ArrayLike,
        time_step: float,
        calm_threshold: float,
        crisis_threshold: float,
        interfaces: Sequence[float],
        asset_weights: ArrayLike | None = None,
        feedback_strength: float = 0.0,
        initial_density_scale: float = 0.35,
        use_stationary_a_density: bool = False,
        order_parameter_fn: Callable[[Array], Array] | None = None,
        drift_fn: Callable[[Array], Array] | None = None,
    ) -> None:
        resolved_scenario = parse(scenario_kind, RareEventScenarioKind, "scenario_kind")
        dt = _positive_real(time_step, "time_step")
        calm, crisis, levels = _validate_interface_ladder(
            calm_threshold,
            crisis_threshold,
            interfaces,
        )
        feedback = _nonnegative_real(feedback_strength, "feedback_strength")
        density_scale = _positive_real(initial_density_scale, "initial_density_scale")
        if not isinstance(use_stationary_a_density, bool):
            raise TypeError("use_stationary_a_density must be boolean.")
        init_arr, drift_arr, chol_arr, weights_arr = _validate_rare_event_arrays(
            initial_state,
            drift,
            covariance,
            asset_weights,
        )
        dim = init_arr.shape[0]
        self.initial_state = init_arr
        self.drift = drift_arr
        self.covariance_cholesky = chol_arr
        self.asset_weights = weights_arr
        self.law = law
        self.scenario_kind = resolved_scenario
        self.time_step = dt
        self.calm_threshold = calm
        self.crisis_threshold = crisis
        self.interfaces = levels
        self.feedback_strength = feedback
        self.initial_density_scale = density_scale
        self.use_stationary_a_density = use_stationary_a_density
        self.order_parameter_fn = order_parameter_fn
        self.drift_fn = drift_fn
        self.spec_id = canonical_fingerprint(
            {
                "kind": "finance-rare-event-spec",
                "law_type": type(law).__name__,
                "law_id": law.law_id,
                "scenario_kind": resolved_scenario,
                "state_dim": dim,
                "time_step": dt,
                "calm_threshold": calm,
                "crisis_threshold": crisis,
                "interfaces": list(levels),
                "feedback_strength": feedback,
                "initial_density_scale": density_scale,
                "use_stationary_a_density": use_stationary_a_density,
                "custom_order_parameter": order_parameter_fn is not None,
                "custom_drift": drift_fn is not None,
            }
        )
        initial_coord = float(jax.device_get(self.order_parameter(self.initial_state)))
        if not np.isfinite(initial_coord) or initial_coord >= calm:
            raise ValueError(
                "initial_state must lie strictly inside calm region A (order_parameter < calm_threshold)."
            )
        if use_stationary_a_density:
            _stationary_a_density_params(self)

    @property
    def state_dim(self) -> int:
        return self.initial_state.shape[0]

    def order_parameter(self, states: ArrayLike, /) -> Array:
        values = jnp.asarray(states, dtype=jnp.float64)
        if self.order_parameter_fn is not None:
            return jnp.asarray(self.order_parameter_fn(values), dtype=jnp.float64)
        return _scenario_order_parameter(values, self.asset_weights, self.scenario_kind)

    def effective_drift(self, state: Array, /) -> Array:
        if self.drift_fn is not None:
            return jnp.asarray(self.drift_fn(state), dtype=jnp.float64)
        if self.feedback_strength == 0.0:
            return self.drift
        coord = self.order_parameter(state)
        excess = jnp.maximum(coord - self.calm_threshold, 0.0)
        ascent = _scenario_ascent_direction(self.asset_weights, self.scenario_kind)
        return self.drift + self.feedback_strength * excess * ascent


@final
class RareEventPathPlan(StrictModule):
    """Immutable execution policy for TPS, TIS, or RETIS rare-event sampling."""

    sampler: RareEventSamplerKind = eqx.field(static=True)
    move_kind: RareEventMoveKind = eqx.field(static=True)
    path_capacity: int = eqx.field(static=True)
    num_rounds: int = eqx.field(static=True)
    steps_per_round: int = eqx.field(static=True)
    burn_in_steps: int = eqx.field(static=True)
    flux_trajectories: int = eqx.field(static=True)
    flux_steps: int = eqx.field(static=True)
    uncertainty_method: RareEventUncertaintyMethod = eqx.field(static=True)
    uncertainty_block_length: int = eqx.field(static=True)
    uncertainty_resamples: int = eqx.field(static=True)
    committor_max_iterations: int = eqx.field(static=True)
    committor_learning_rate: float = eqx.field(static=True)
    committor_l2_regularization: float = eqx.field(static=True)
    committor_shoot_trials: int = eqx.field(static=True)
    lineage_capacity: int = eqx.field(static=True)
    support_tier: Literal["candidate"] = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        sampler: RareEventSamplerKind = "retis",
        move_kind: RareEventMoveKind = "one-way-shooting",
        path_capacity: int = 128,
        num_rounds: int = 30,
        steps_per_round: int = 15,
        burn_in_steps: int = 90,
        flux_trajectories: int = 128,
        flux_steps: int = 64,
        uncertainty_method: RareEventUncertaintyMethod = "moving_block_bootstrap",
        uncertainty_block_length: int = 16,
        uncertainty_resamples: int = 256,
        committor_max_iterations: int = 2000,
        committor_learning_rate: float = 0.5,
        committor_l2_regularization: float = 1.0e-4,
        committor_shoot_trials: int = 16,
        lineage_capacity: int | None = None,
    ) -> None:
        resolved_sampler = parse(sampler, RareEventSamplerKind, "sampler")
        resolved_move = parse(move_kind, RareEventMoveKind, "move_kind")
        cap = positive_integer(path_capacity, "path_capacity")
        if cap < 8:
            raise ValueError("path_capacity must be at least 8.")
        rounds = positive_integer(num_rounds, "num_rounds")
        per_round = positive_integer(steps_per_round, "steps_per_round")
        burn = nonnegative_integer(burn_in_steps, "burn_in_steps")
        total_steps = rounds * per_round
        if burn >= total_steps - 3:
            raise ValueError(
                "burn_in_steps must leave at least four post-burn-in steps per replica."
            )
        flux_n = positive_integer(flux_trajectories, "flux_trajectories")
        flux_len = positive_integer(flux_steps, "flux_steps")
        unc_method = parse(
            uncertainty_method,
            RareEventUncertaintyMethod,
            "uncertainty_method",
        )
        block_len = positive_integer(
            uncertainty_block_length,
            "uncertainty_block_length",
        )
        resamples = positive_integer(uncertainty_resamples, "uncertainty_resamples")
        if resamples < 2:
            raise ValueError("uncertainty_resamples must be at least two.")
        comm_iters = positive_integer(
            committor_max_iterations,
            "committor_max_iterations",
        )
        comm_lr = _positive_real(committor_learning_rate, "committor_learning_rate")
        comm_l2 = _nonnegative_real(
            committor_l2_regularization,
            "committor_l2_regularization",
        )
        comm_trials = positive_integer(committor_shoot_trials, "committor_shoot_trials")
        min_lineage = rounds * (per_round + 4) + 16
        lineage = (
            min_lineage
            if lineage_capacity is None
            else positive_integer(lineage_capacity, "lineage_capacity")
        )
        if lineage < min_lineage:
            raise ValueError(
                f"lineage_capacity must be at least {min_lineage} to hold all sampler moves."
            )
        self.sampler = resolved_sampler
        self.move_kind = resolved_move
        self.path_capacity = cap
        self.num_rounds = rounds
        self.steps_per_round = per_round
        self.burn_in_steps = burn
        self.flux_trajectories = flux_n
        self.flux_steps = flux_len
        self.uncertainty_method = unc_method
        self.uncertainty_block_length = block_len
        self.uncertainty_resamples = resamples
        self.committor_max_iterations = comm_iters
        self.committor_learning_rate = comm_lr
        self.committor_l2_regularization = comm_l2
        self.committor_shoot_trials = comm_trials
        self.lineage_capacity = lineage
        self.support_tier = "candidate"
        self.candidate_only = True
        self.live_trading = False
        self.plan_id = canonical_fingerprint(
            {
                "kind": "finance-rare-event-path-plan",
                "sampler": resolved_sampler,
                "move_kind": resolved_move,
                "path_capacity": cap,
                "num_rounds": rounds,
                "steps_per_round": per_round,
                "burn_in_steps": burn,
                "flux_trajectories": flux_n,
                "flux_steps": flux_len,
                "uncertainty_method": unc_method,
                "uncertainty_block_length": block_len,
                "uncertainty_resamples": resamples,
                "committor_max_iterations": comm_iters,
                "committor_learning_rate": comm_lr,
                "committor_l2_regularization": comm_l2,
                "committor_shoot_trials": comm_trials,
                "lineage_capacity": lineage,
                "support_tier": "candidate",
                "live_trading": False,
            }
        )


@final
class RareEventPathResult(StrictModule):
    """Candidate-only rare-event crossing probabilities, flux, committor, and crisis path."""

    crossing_probability: Array
    conditional_crossing_probabilities: Array
    reactive_flux: ReactiveFluxEstimate
    rate_factorization: TISRateFactorization
    crossing_uncertainties: tuple[CorrelatedUncertainty, ...]
    log_probability_standard_error: Array
    probability_standard_error: Array
    most_probable_crisis_path: PathBuffer
    most_probable_log_weight: Array
    committor: CommittorFitResult
    acceptance_rates: Array
    exchange_acceptance_rate: Array
    overflow_count: Array
    evidence_binding: FinanceEvidenceBinding
    valid: Array
    sampler: RareEventSamplerKind = eqx.field(static=True)
    scenario_kind: RareEventScenarioKind = eqx.field(static=True)
    law: RareEventLaw = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    kernel_id: str = eqx.field(static=True)
    action_id: str = eqx.field(static=True)
    network_id: str = eqx.field(static=True)
    support_tier: Literal["candidate"] = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.valid & self.committor.valid & self.reactive_flux.valid


@final
class TiltedRareEventResult(StrictModule):
    """Candidate-only Girsanov exponential-tilting rare-event probability estimate."""

    probability: Array
    standard_error: Array
    relative_standard_error: Array
    effective_sample_size: Array
    hit_fraction_proposal: Array
    crude_mc_variance_ratio: Array
    measure_change: DiffusionMeasureChange
    most_probable_crisis_path: Array
    evidence_binding: FinanceEvidenceBinding
    valid: Array
    law: RareEventLaw = eqx.field(static=True)
    scenario_kind: RareEventScenarioKind = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)
    support_tier: Literal["candidate"] = eqx.field(static=True)
    candidate_only: bool = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.valid


def _euler_maruyama_next_state(
    spec: FinancialRareEventSpec,
    chol_step: Array,
    key: PRNGKey,
    state: Array,
    direction: Array,
    /,
) -> Array:
    drift_vec = spec.effective_drift(state)
    mean = state + direction.astype(state.dtype) * (drift_vec * spec.time_step)
    noise = jax.random.normal(key, state.shape, dtype=state.dtype)
    return mean + ein.contract("ij,j->i", chol_step, noise)


def _build_dynamics_kernel(spec: FinancialRareEventSpec, /) -> FunctionalDynamicsKernel:
    chol_step = jnp.sqrt(spec.time_step) * spec.covariance_cholesky
    cov_step = ein.contract("ik,jk->ij", chol_step, chol_step)
    cov_step_evidence = verify_dense_properties(
        cov_step,
        policy=DensePropertyVerificationPolicy(require_positive_definite=True),
    )
    cov_step_factor = factorize(
        DenseLinearOperator(
            cov_step_evidence.matrix,
            properties=cov_step_evidence.properties,
        ),
        FactorizationPolicy("cholesky"),
    )
    log_norm_const = (
        -0.5 * spec.state_dim * jnp.log(2.0 * jnp.pi)
        - 0.5 * cov_step_factor.log_abs_determinant()
    )

    def transition_log_density(
        source: Array,
        destination: Array,
        direction: Array,
    ) -> Array:
        drift_vec = spec.effective_drift(source)
        mean = source + direction.astype(source.dtype) * (drift_vec * spec.time_step)
        diff = destination - mean
        solved = jnp.asarray(cov_step_factor.solve(diff).value, dtype=source.dtype)
        return -0.5 * jnp.sum(diff * solved) + log_norm_const

    def step(key: PRNGKey, state: Array, direction: Array) -> DynamicsStep:
        drift_vec = spec.effective_drift(state)
        mean = state + direction.astype(state.dtype) * (drift_vec * spec.time_step)
        noise = jax.random.normal(key, state.shape, dtype=state.dtype)
        proposed = mean + ein.contract("ij,j->i", chol_step, noise)
        return DynamicsStep(
            proposed,
            -0.5 * jnp.sum(noise * noise) + log_norm_const,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(PATH_PROPAGATION_SUCCESS, dtype=jnp.int32),
        )

    capabilities = DynamicsKernelCapabilities(
        stochastic=True,
        reversible=False,
        supports_backward=True,
        normalized_transition_density=True,
        fixed_step=True,
    )
    return FunctionalDynamicsKernel(
        step,
        transition_log_density,
        capabilities,
        time_step=spec.time_step,
        kernel_id=f"finance-rare-event-kernel:{spec.spec_id}",
    )


def _build_path_action(
    spec: FinancialRareEventSpec,
    kernel: FunctionalDynamicsKernel,
    /,
) -> NormalizedStochasticPathAction:
    if spec.use_stationary_a_density:
        rate_param, log_jacobian = _stationary_a_density_params(spec)

        def stationary_log_density(state: Array) -> Array:
            coord = spec.order_parameter(state)
            return (
                jnp.log(rate_param)
                + log_jacobian
                - rate_param * jnp.abs(spec.calm_threshold - coord)
            )

        return NormalizedStochasticPathAction(
            kernel,
            stationary_log_density,
            initial_density_id=f"stationary-calm-basin:{spec.spec_id}",
        )

    center = spec.initial_state
    scale = spec.initial_density_scale
    log_norm = -0.5 * spec.state_dim * jnp.log(2.0 * jnp.pi * scale * scale)

    def gaussian_log_density(state: Array) -> Array:
        residual = (state - center) / scale
        return -0.5 * jnp.sum(residual * residual) + log_norm

    return NormalizedStochasticPathAction(
        kernel,
        gaussian_log_density,
        initial_density_id=f"calm-basin-gaussian:{spec.spec_id}",
    )


def _build_regions_and_network(
    spec: FinancialRareEventSpec,
    /,
) -> tuple[StateRegionPlan, StateRegionPlan, InterfaceNetworkPlan]:
    region_a = StateRegionPlan.from_predicate(
        lambda states: spec.order_parameter(states) < spec.calm_threshold,
        region_id=f"calm-region:{spec.spec_id}",
    )
    region_b = StateRegionPlan.from_predicate(
        lambda states: spec.order_parameter(states) >= spec.crisis_threshold,
        region_id=f"crisis-region:{spec.spec_id}",
    )
    network = InterfaceNetworkPlan(
        region_a,
        region_b,
        lambda states: spec.order_parameter(states),
        spec.interfaces,
        coordinate_id=f"order-parameter:{spec.spec_id}",
    )
    return region_a, region_b, network


def _ascent_ray_direction(spec: FinancialRareEventSpec, /) -> Array:
    if spec.order_parameter_fn is None:
        return _scenario_ascent_direction(spec.asset_weights, spec.scenario_kind)
    grad_vec = jax.grad(lambda s: spec.order_parameter(s))(spec.initial_state)
    norm_sq = jnp.sum(grad_vec * grad_vec)
    norm_sq_host = float(jax.device_get(norm_sq))
    if not np.isfinite(norm_sq_host) or norm_sq_host <= 1.0e-18:
        raise ValueError(
            "Custom order_parameter_fn has zero or non-finite gradient at initial_state; "
            "provide initial_paths explicitly."
        )
    return grad_vec / norm_sq


def _find_ray_state_at_level(
    spec: FinancialRareEventSpec,
    base: Array,
    direction: Array,
    target_level: Array,
    /,
) -> Array:
    base_level = spec.order_parameter(base)
    init_high = jnp.maximum(jnp.abs(target_level - base_level) * 1.5, 0.5)

    def bracket_body(_: Array, high: Array) -> Array:
        level = spec.order_parameter(base + high * direction)
        return jnp.where(level >= target_level, high, high * 2.0)

    high = jax.lax.fori_loop(0, 40, bracket_body, init_high)

    def bisect_body(_: Array, carry: tuple[Array, Array]) -> tuple[Array, Array]:
        low, hi = carry
        mid = 0.5 * (low + hi)
        level = spec.order_parameter(base + mid * direction)
        below = level < target_level
        return jnp.where(below, mid, low), jnp.where(below, hi, mid)

    _, final_high = jax.lax.fori_loop(
        0,
        50,
        bisect_body,
        (jnp.asarray(0.0, dtype=jnp.float64), high),
    )
    return base + final_high * direction


def _build_seed_paths(
    spec: FinancialRareEventSpec,
    capacity: int,
    /,
) -> tuple[PathBuffer, PathBuffer]:
    base = spec.initial_state
    direction = _ascent_ray_direction(spec)
    first_target = min(
        spec.interfaces[0] + 0.15 * (spec.crisis_threshold - spec.interfaces[0]),
        0.5 * (spec.interfaces[0] + spec.crisis_threshold),
    )
    if len(spec.interfaces) > 1:
        first_target = min(
            first_target,
            0.5 * (spec.interfaces[0] + spec.interfaces[1]),
        )
    first_target = max(first_target, spec.interfaces[0] + 1.0e-3)
    cross0_state = _find_ray_state_at_level(
        spec,
        base,
        direction,
        jnp.asarray(first_target, dtype=jnp.float64),
    )
    minus_positions = jnp.stack((base, cross0_state, base), axis=0)
    minus_times = jnp.arange(3, dtype=jnp.float64) * spec.time_step
    minus_path = PathBuffer.from_trajectory(
        minus_positions,
        minus_times,
        capacity=capacity,
    )

    ramp_length = min(max(6, len(spec.interfaces) + 5), max(6, capacity // 4))
    span = spec.crisis_threshold - spec.interfaces[0]
    interior_levels = jnp.linspace(
        first_target,
        spec.crisis_threshold - 0.05 * span,
        ramp_length - 2,
        dtype=jnp.float64,
    )
    crisis_level = jnp.asarray([spec.crisis_threshold + 0.08 * span], dtype=jnp.float64)
    target_levels = jnp.concatenate((interior_levels, crisis_level), axis=0)
    ramp_tail = jax.vmap(
        lambda lvl: _find_ray_state_at_level(spec, base, direction, lvl)
    )(target_levels)
    ramp_positions = jnp.concatenate((base[None, :], ramp_tail), axis=0)
    ramp_times = jnp.arange(ramp_length, dtype=jnp.float64) * spec.time_step
    reactive_path = PathBuffer.from_trajectory(
        ramp_positions,
        ramp_times,
        capacity=capacity,
    )
    return minus_path, reactive_path


@eqx.filter_jit
def _simulate_basin_flux_trajectories(
    spec: FinancialRareEventSpec,
    traj_keys: Array,
    flux_steps: int,
    /,
) -> tuple[Array, Array]:
    lam0 = spec.interfaces[0]
    crisis = spec.crisis_threshold
    calm = spec.calm_threshold
    chol_step = jnp.sqrt(spec.time_step) * spec.covariance_cholesky
    direction = jnp.asarray(1, dtype=jnp.int8)

    def simulate_one(traj_key: PRNGKey) -> tuple[Array, Array]:
        step_keys = jax.random.split(traj_key, flux_steps)

        def body(
            carry: tuple[Array, Array],
            step_key: PRNGKey,
        ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
            state, from_calm = carry
            next_state = _euler_maruyama_next_state(
                spec, chol_step, step_key, state, direction
            )
            prev_coord = spec.order_parameter(state)
            next_coord = spec.order_parameter(next_state)
            crossed = from_calm & (prev_coord < lam0) & (next_coord >= lam0)
            in_calm = next_coord < calm
            in_crisis = next_coord >= crisis
            next_from_calm = jnp.where(
                in_calm,
                jnp.asarray(True, dtype=jnp.bool_),
                jnp.where(
                    crossed | in_crisis,
                    jnp.asarray(False, dtype=jnp.bool_),
                    from_calm,
                ),
            )
            return (next_state, next_from_calm), (crossed, from_calm)

        _, (crossings, in_a_flags) = jax.lax.scan(
            body,
            (spec.initial_state, jnp.asarray(True, dtype=jnp.bool_)),
            step_keys,
        )
        return crossings, in_a_flags

    return jax.vmap(simulate_one)(traj_keys)


def _estimate_basin_flux(
    spec: FinancialRareEventSpec,
    plan: RareEventPathPlan,
    key: PRNGKey,
    /,
) -> ReactiveFluxEstimate:
    all_crossings, all_in_a = _simulate_basin_flux_trajectories(
        spec,
        jax.random.split(key, plan.flux_trajectories),
        plan.flux_steps,
    )
    steps_in_a = jnp.sum(all_in_a, dtype=jnp.int32).astype(jnp.float64)
    dt = jnp.asarray(spec.time_step, dtype=jnp.float64)
    observation_time = jnp.where(steps_in_a > 0.0, steps_in_a * dt, 0.0)
    return estimate_reactive_flux(all_crossings.reshape((-1,)), observation_time)


def _extract_post_crossing_committor_sample(
    path: PathBuffer,
    spec: FinancialRareEventSpec,
    interface_level: float,
    /,
) -> tuple[Array, Array, Array]:
    coords = spec.order_parameter(path.positions)
    active = path.mask
    last_idx = jnp.clip(path.length - 1, 0, path.capacity - 1)
    ended_in_crisis = (coords[last_idx] >= spec.crisis_threshold).astype(jnp.float64)
    crossed_mask = active & (coords >= interface_level)
    has_crossed = jnp.cumsum(crossed_mask.astype(jnp.int32)) > 0
    indices = jnp.arange(path.capacity, dtype=jnp.int32)
    interior_post = (
        active
        & has_crossed
        & (indices < last_idx)
        & (coords >= spec.calm_threshold)
        & (coords < spec.crisis_threshold)
    )
    count = jnp.sum(interior_post, dtype=jnp.int32)
    # Pick the midpoint of the post-crossing interior segment for low within-path correlation.
    rank = jnp.cumsum(interior_post.astype(jnp.int32))
    target_rank = jnp.maximum((count + 1) // 2, 1)
    chosen_mask = interior_post & (rank == target_rank)
    chosen_idx = jnp.argmax(chosen_mask.astype(jnp.int32))
    chosen_coord = coords[chosen_idx]
    sample_valid = (count > 0) & jnp.isfinite(chosen_coord)
    return chosen_coord, ended_in_crisis, sample_valid


def _correlated_uncertainty(
    indicator: Array,
    plan: RareEventPathPlan,
    key: PRNGKey,
    /,
) -> CorrelatedUncertainty:
    sample_count = indicator.shape[0]
    effective_block = min(plan.uncertainty_block_length, max(1, sample_count // 2))
    match plan.uncertainty_method:
        case "moving_block_bootstrap":
            return moving_block_bootstrap_uncertainty(
                key,
                indicator,
                block_length=effective_block,
                resamples=plan.uncertainty_resamples,
            )
        case "block_means":
            return block_mean_uncertainty(indicator, block_size=effective_block)
        case _:
            assert_never(plan.uncertainty_method)


def _committor_feature_basis(
    coords: Array,
    spec: FinancialRareEventSpec,
    /,
) -> Array:
    span = max(spec.crisis_threshold - spec.calm_threshold, 1.0e-12)
    u = (coords - spec.calm_threshold) / span
    # Smooth monotone ramp capturing both bulk exponential slope and boundary steepening.
    boundary_ramp = 0.25 * jax.nn.softplus(4.0 * (u - 0.65))
    return jnp.stack((u, boundary_ramp), axis=-1)


def _fit_financial_committor(
    spec: FinancialRareEventSpec,
    plan: RareEventPathPlan,
    sample_coords: Array,
    sample_outcomes: Array,
    sample_valid: Array,
    /,
) -> CommittorFitResult:
    valid_host = np.asarray(sample_valid, dtype=np.bool_)
    coords_host = np.asarray(sample_coords, dtype=np.float64)[valid_host]
    outcomes_host = np.asarray(sample_outcomes, dtype=np.float64)[valid_host]
    # Anchor exact absorbing boundary conditions q(calm) = 0 and q(crisis) = 1.
    span = spec.crisis_threshold - spec.calm_threshold
    anchor_coords = np.asarray(
        [
            spec.calm_threshold - 0.05 * span,
            spec.calm_threshold,
            spec.crisis_threshold,
            spec.crisis_threshold + 0.05 * span,
        ],
        dtype=np.float64,
    )
    anchor_outcomes = np.asarray([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    if coords_host.size == 0:
        all_coords = anchor_coords
        all_outcomes = anchor_outcomes
        weights = np.ones((anchor_coords.size,), dtype=np.float64)
    else:
        all_coords = np.concatenate((coords_host, anchor_coords))
        all_outcomes = np.concatenate((outcomes_host, anchor_outcomes))
        anchor_weight = max(2.0, 0.12 * float(coords_host.size))
        weights = np.concatenate(
            (
                np.ones((coords_host.size,), dtype=np.float64),
                np.full((anchor_coords.size,), anchor_weight, dtype=np.float64),
            )
        )
    features = _committor_feature_basis(
        jnp.asarray(all_coords, dtype=jnp.float64),
        spec,
    )
    comm_plan = CommittorFitPlan(
        2,
        maximum_iterations=plan.committor_max_iterations,
        learning_rate=plan.committor_learning_rate,
        l2_regularization=plan.committor_l2_regularization,
    )
    return fit_committor(
        comm_plan,
        features,
        jnp.asarray(all_outcomes, dtype=jnp.float64),
        weights=jnp.asarray(weights, dtype=jnp.float64),
    )


@eqx.filter_jit
def _shoot_tps_committor_batch(
    spec: FinancialRareEventSpec,
    candidate_states: Array,
    state_keys: Array,
    shoot_trials: int,
    max_rollout: int,
    /,
) -> Array:
    direction = jnp.asarray(1, dtype=jnp.int8)
    chol_step = jnp.sqrt(spec.time_step) * spec.covariance_cholesky

    def shoot_from_state(state: Array, state_key: PRNGKey) -> Array:
        trial_keys = jax.random.split(state_key, shoot_trials)

        def one_trial(trial_key: PRNGKey) -> Array:
            step_keys = jax.random.split(trial_key, max_rollout)

            def body(
                carry: tuple[Array, Array, Array],
                step_key: PRNGKey,
            ) -> tuple[tuple[Array, Array, Array], None]:
                current, done, hit_b = carry
                proposed = _euler_maruyama_next_state(
                    spec, chol_step, step_key, current, direction
                )
                nxt = jnp.where(done, current, proposed)
                coord = spec.order_parameter(nxt)
                now_a = coord < spec.calm_threshold
                now_b = coord >= spec.crisis_threshold
                newly_hit_b = (~done) & now_b
                return (nxt, done | now_a | now_b, hit_b | newly_hit_b), None

            (_, _, hit_b), _ = jax.lax.scan(
                body,
                (
                    state,
                    jnp.asarray(False, dtype=jnp.bool_),
                    jnp.asarray(False, dtype=jnp.bool_),
                ),
                step_keys,
            )
            return hit_b.astype(jnp.float64)

        return jnp.mean(jax.vmap(one_trial)(trial_keys))

    return jax.vmap(shoot_from_state)(candidate_states, state_keys)


def _estimate_tps_committor_samples(
    spec: FinancialRareEventSpec,
    plan: RareEventPathPlan,
    candidate_states: Array,
    key: PRNGKey,
    /,
) -> tuple[Array, Array, Array]:
    state_keys = jax.random.split(key, candidate_states.shape[0])
    outcomes = _shoot_tps_committor_batch(
        spec,
        candidate_states,
        state_keys,
        plan.committor_shoot_trials,
        plan.path_capacity,
    )
    coords = spec.order_parameter(candidate_states)
    valid = jnp.isfinite(coords) & jnp.isfinite(outcomes)
    return coords, outcomes, valid


def _select_better_crisis_path(
    best_path: PathBuffer,
    best_log_weight: Array,
    candidate_path: PathBuffer,
    candidate_log_weight: Array,
    spec: FinancialRareEventSpec,
    /,
) -> tuple[PathBuffer, Array]:
    coords = spec.order_parameter(candidate_path.positions)
    last_idx = jnp.clip(candidate_path.length - 1, 0, candidate_path.capacity - 1)
    reaches_crisis = coords[last_idx] >= spec.crisis_threshold
    better = (
        reaches_crisis
        & jnp.isfinite(candidate_log_weight)
        & (candidate_log_weight > best_log_weight)
    )
    updated_path = jax.tree_util.tree_map(
        lambda new, old: jnp.where(better, new, old),
        candidate_path,
        best_path,
    )
    updated_weight = jnp.where(better, candidate_log_weight, best_log_weight)
    return updated_path, updated_weight


def _retis_shoot_replica_block(
    prepared: PreparedRETIS,
    spec: FinancialRareEventSpec,
    current_state: RETISState,
    best_path: PathBuffer,
    best_weight: Array,
    step_keys: Array,
    replica_index: int,
    iface_level: float,
    /,
) -> tuple[
    RETISState,
    PathBuffer,
    Array,
    tuple[Array, Array, Array, Array, Array],
]:
    def body(
        carry: tuple[RETISState, PathBuffer, Array],
        step_key: Array,
    ) -> tuple[
        tuple[RETISState, PathBuffer, Array],
        tuple[Array, Array, Array, Array, Array],
    ]:
        st, bp, bw = carry
        step_out = retis_step(
            prepared,
            st,
            step_key,
            move_kind="shooting",
            replica_index=replica_index,
        )
        nxt = step_out.state
        rep_state = nxt.replicas[replica_index]
        path = rep_state.path
        coords = spec.order_parameter(path.positions)
        max_coord = jnp.max(jnp.where(path.mask, coords, -jnp.inf))
        overflow = (
            rep_state.last_evaluation.propagation_status == PATH_PROPAGATION_OVERFLOW
        ).astype(jnp.int32)
        c_coord, c_out, c_valid = _extract_post_crossing_committor_sample(
            path,
            spec,
            iface_level,
        )
        bp, bw = _select_better_crisis_path(
            bp,
            bw,
            path,
            rep_state.log_target,
            spec,
        )
        return (nxt, bp, bw), (max_coord, overflow, c_coord, c_out, c_valid)

    (final_st, final_bp, final_bw), outputs = jax.lax.scan(
        body,
        (current_state, best_path, best_weight),
        step_keys,
    )
    return final_st, final_bp, final_bw, outputs


def _retis_exchange_sweep(
    prepared: PreparedRETIS,
    current_state: RETISState,
    pair_keys: Array,
    /,
) -> RETISState:
    num_replicas = len(prepared.replicas)
    st = current_state
    for idx in range(0, num_replicas - 1, 2):
        st = retis_step(
            prepared,
            st,
            pair_keys[idx],
            move_kind="exchange",
            replica_index=idx,
        ).state
    for idx in range(1, num_replicas - 1, 2):
        st = retis_step(
            prepared,
            st,
            pair_keys[idx],
            move_kind="exchange",
            replica_index=idx,
        ).state
    return st


@eqx.filter_jit
def _run_retis_rounds(
    prepared: PreparedRETIS,
    spec: FinancialRareEventSpec,
    initial_state: RETISState,
    initial_best_path: PathBuffer,
    initial_best_weight: Array,
    initial_key: PRNGKey,
    num_rounds: int,
    steps_per_round: int,
    /,
) -> tuple[
    RETISState,
    PathBuffer,
    Array,
    Array,
    tuple[Array, Array, Array, Array],
]:
    num_replicas = len(prepared.replicas)
    interfaces = spec.interfaces

    def one_round(
        carry: tuple[RETISState, PathBuffer, Array, Array, PRNGKey],
        _round_input: None,
    ) -> tuple[
        tuple[RETISState, PathBuffer, Array, Array, PRNGKey],
        tuple[Array, Array, Array, Array],
    ]:
        st, bp, bw, ovf_total, cur_key = carry
        split_keys = jax.random.split(cur_key, num_replicas + 2)
        next_key = split_keys[0]
        round_max: list[Array] = []
        round_cx: list[Array] = []
        round_cy: list[Array] = []
        round_cv: list[Array] = []
        for rep_idx in range(num_replicas):
            iface_level = interfaces[max(rep_idx - 1, 0)]
            step_keys = jax.random.split(split_keys[rep_idx + 1], steps_per_round)
            st, bp, bw, (mxs, ovf, c_x, c_y, c_v) = _retis_shoot_replica_block(
                prepared,
                spec,
                st,
                bp,
                bw,
                step_keys,
                rep_idx,
                iface_level,
            )
            ovf_total = ovf_total + jnp.sum(ovf, dtype=jnp.int32)
            if rep_idx >= 1:
                round_max.append(mxs)
                round_cx.append(c_x)
                round_cy.append(c_y)
                round_cv.append(c_v)
        pair_keys = jax.random.split(split_keys[-1], max(num_replicas - 1, 1))
        st = _retis_exchange_sweep(prepared, st, pair_keys)
        return (st, bp, bw, ovf_total, next_key), (
            jnp.stack(round_max, axis=0),
            jnp.stack(round_cx, axis=0),
            jnp.stack(round_cy, axis=0),
            jnp.stack(round_cv, axis=0),
        )

    init_carry = (
        initial_state,
        initial_best_path,
        initial_best_weight,
        jnp.asarray(0, dtype=jnp.int32),
        initial_key,
    )
    (final_st, final_bp, final_bw, overflow_total, _), outputs = jax.lax.scan(
        one_round,
        init_carry,
        None,
        length=num_rounds,
    )
    return final_st, final_bp, final_bw, overflow_total, outputs


def _run_retis_sampler(
    spec: FinancialRareEventSpec,
    plan: RareEventPathPlan,
    network: InterfaceNetworkPlan,
    kernel: FunctionalDynamicsKernel,
    action: NormalizedStochasticPathAction,
    seed_paths: Sequence[PathBuffer],
    key: PRNGKey,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    PathBuffer,
    Array,
    Array,
    Array,
    Array,
]:
    tis_plan = TISPlan(
        network,
        kernel,
        action,
        selector=UniformShootingSelector(endpoint_margin=1),
        move_kind=plan.move_kind,
        lineage_capacity=plan.lineage_capacity,
    )
    prepared = prepare_retis(RETISPlan(tis_plan), seed_paths)
    state = initialize_retis(prepared)
    best_path = seed_paths[-1]
    best_weight = action.log_weight(best_path)
    state, best_path, best_weight, overflow_total, outputs = _run_retis_rounds(
        prepared,
        spec,
        state,
        best_path,
        best_weight,
        key,
        plan.num_rounds,
        plan.steps_per_round,
    )
    round_max, round_cx, round_cy, round_cv = outputs
    num_interfaces = network.interface_count
    total_per_rep = plan.num_rounds * plan.steps_per_round
    post_start = plan.burn_in_steps
    max_history = jnp.transpose(round_max, (0, 2, 1)).reshape(
        (total_per_rep, num_interfaces)
    )
    flat_x = (
        jnp.transpose(round_cx, (1, 0, 2))
        .reshape((num_interfaces, total_per_rep))[:, post_start:]
        .reshape((-1,))
    )
    flat_y = (
        jnp.transpose(round_cy, (1, 0, 2))
        .reshape((num_interfaces, total_per_rep))[:, post_start:]
        .reshape((-1,))
    )
    flat_v = (
        jnp.transpose(round_cv, (1, 0, 2))
        .reshape((num_interfaces, total_per_rep))[:, post_start:]
        .reshape((-1,))
    )
    accept_rates = jnp.asarray(
        [
            rep.accepted_count.astype(jnp.float64)
            / jnp.maximum(rep.step_index.astype(jnp.float64), 1.0)
            for rep in state.replicas
        ],
        dtype=jnp.float64,
    )
    exchange_rate = state.accepted_exchange_count.astype(jnp.float64) / jnp.maximum(
        state.exchange_count.astype(jnp.float64),
        1.0,
    )
    return (
        max_history,
        flat_x,
        flat_y,
        flat_v,
        best_path,
        best_weight,
        accept_rates,
        exchange_rate,
        overflow_total,
    )


@eqx.filter_jit
def _run_tis_replicas(
    prepared: PreparedTIS,
    spec: FinancialRareEventSpec,
    initial_state: TISState,
    initial_best_path: PathBuffer,
    initial_best_weight: Array,
    replica_step_keys: Array,
    /,
) -> tuple[
    TISState,
    PathBuffer,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]:
    num_interfaces = len(prepared.replicas)
    interfaces = spec.interfaces
    state = initial_state
    best_path = initial_best_path
    best_weight = initial_best_weight
    max_columns: list[Array] = []
    comm_x_cols: list[Array] = []
    comm_y_cols: list[Array] = []
    comm_v_cols: list[Array] = []
    overflow_total = jnp.asarray(0, dtype=jnp.int32)

    for rep_idx in range(num_interfaces):
        iface_level = interfaces[rep_idx]

        def body(
            carry: tuple[TISState, PathBuffer, Array],
            step_key: Array,
        ) -> tuple[
            tuple[TISState, PathBuffer, Array],
            tuple[Array, Array, Array, Array, Array],
        ]:
            st, bp, bw = carry
            step_out = tis_step(
                prepared,
                st,
                step_key,
                replica_index=rep_idx,
            )
            nxt = step_out.state
            rep_state = nxt.replicas[rep_idx]
            path = rep_state.path
            coords = spec.order_parameter(path.positions)
            max_coord = jnp.max(jnp.where(path.mask, coords, -jnp.inf))
            overflow = (
                rep_state.last_evaluation.propagation_status == PATH_PROPAGATION_OVERFLOW
            ).astype(jnp.int32)
            c_coord, c_out, c_valid = _extract_post_crossing_committor_sample(
                path,
                spec,
                iface_level,
            )
            bp, bw = _select_better_crisis_path(
                bp,
                bw,
                path,
                rep_state.log_target,
                spec,
            )
            return (nxt, bp, bw), (max_coord, overflow, c_coord, c_out, c_valid)

        (state, best_path, best_weight), (mxs, ovf, c_x, c_y, c_v) = jax.lax.scan(
            body,
            (state, best_path, best_weight),
            replica_step_keys[rep_idx],
        )
        max_columns.append(mxs)
        comm_x_cols.append(c_x)
        comm_y_cols.append(c_y)
        comm_v_cols.append(c_v)
        overflow_total = overflow_total + jnp.sum(ovf, dtype=jnp.int32)

    return (
        state,
        best_path,
        best_weight,
        jnp.stack(max_columns, axis=1),
        jnp.stack(comm_x_cols, axis=0),
        jnp.stack(comm_y_cols, axis=0),
        jnp.stack(comm_v_cols, axis=0),
        overflow_total,
    )


def _run_tis_sampler(
    spec: FinancialRareEventSpec,
    plan: RareEventPathPlan,
    network: InterfaceNetworkPlan,
    kernel: FunctionalDynamicsKernel,
    action: NormalizedStochasticPathAction,
    seed_paths: Sequence[PathBuffer],
    key: PRNGKey,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    PathBuffer,
    Array,
    Array,
    Array,
    Array,
]:
    tis_plan = TISPlan(
        network,
        kernel,
        action,
        selector=UniformShootingSelector(endpoint_margin=1),
        move_kind=plan.move_kind,
        lineage_capacity=plan.lineage_capacity,
    )
    prepared = prepare_tis(tis_plan, seed_paths)
    state = initialize_tis(prepared)
    num_interfaces = network.interface_count
    total_steps = plan.num_rounds * plan.steps_per_round
    best_path = seed_paths[-1]
    best_weight = action.log_weight(best_path)
    replica_keys = jax.random.split(key, num_interfaces)
    replica_step_keys = jax.vmap(lambda rk: jax.random.split(rk, total_steps))(
        replica_keys
    )
    (
        state,
        best_path,
        best_weight,
        max_history,
        comm_x_all,
        comm_y_all,
        comm_v_all,
        overflow_total,
    ) = _run_tis_replicas(
        prepared,
        spec,
        state,
        best_path,
        best_weight,
        replica_step_keys,
    )
    accept_rates = jnp.asarray(
        [
            rep.accepted_count.astype(jnp.float64)
            / jnp.maximum(rep.step_index.astype(jnp.float64), 1.0)
            for rep in state.replicas
        ],
        dtype=jnp.float64,
    )
    post = plan.burn_in_steps
    return (
        max_history,
        comm_x_all[:, post:].reshape((-1,)),
        comm_y_all[:, post:].reshape((-1,)),
        comm_v_all[:, post:].reshape((-1,)),
        best_path,
        best_weight,
        accept_rates,
        jnp.asarray(0.0, dtype=jnp.float64),
        overflow_total,
    )


@eqx.filter_jit
def _run_tps_chain(
    prepared: PreparedTPS,
    spec: FinancialRareEventSpec,
    current_state: TPSState,
    best_path: PathBuffer,
    best_weight: Array,
    step_keys: Array,
    /,
) -> tuple[
    TPSState,
    PathBuffer,
    Array,
    tuple[Array, Array, Array],
]:
    def body(
        carry: tuple[TPSState, PathBuffer, Array],
        step_key: Array,
    ) -> tuple[tuple[TPSState, PathBuffer, Array], tuple[Array, Array, Array]]:
        st, bp, bw = carry
        step_out = tps_step(prepared, st, step_key)
        nxt = step_out.state
        path = nxt.path
        coords = spec.order_parameter(path.positions)
        max_coord = jnp.max(jnp.where(path.mask, coords, -jnp.inf))
        overflow = (
            nxt.last_evaluation.propagation_status == PATH_PROPAGATION_OVERFLOW
        ).astype(jnp.int32)
        mid_idx = jnp.clip(path.length // 2, 1, jnp.maximum(path.length - 2, 1))
        mid_state = path.positions[mid_idx]
        bp, bw = _select_better_crisis_path(bp, bw, path, nxt.log_target, spec)
        return (nxt, bp, bw), (max_coord, overflow, mid_state)

    (final_st, final_bp, final_bw), outputs = jax.lax.scan(
        body,
        (current_state, best_path, best_weight),
        step_keys,
    )
    return final_st, final_bp, final_bw, outputs


def _run_tps_sampler(
    spec: FinancialRareEventSpec,
    plan: RareEventPathPlan,
    region_a: StateRegionPlan,
    region_b: StateRegionPlan,
    kernel: FunctionalDynamicsKernel,
    action: NormalizedStochasticPathAction,
    seed_path: PathBuffer,
    key: PRNGKey,
    /,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    PathBuffer,
    Array,
    Array,
    Array,
    Array,
]:
    ensemble = FirstPassagePathEnsemble(region_a, region_b)
    tps_plan = TPSPlan(
        ensemble,
        kernel,
        action,
        selector=UniformShootingSelector(endpoint_margin=1),
        move_kind=plan.move_kind,
        lineage_capacity=plan.lineage_capacity,
    )
    prepared = prepare_tps(tps_plan, seed_path)
    state = initialize_tps(prepared)
    total_steps = plan.num_rounds * plan.steps_per_round
    run_key, comm_key = jax.random.split(key)
    best_path = seed_path
    best_weight = action.log_weight(seed_path)
    final_state, best_path, best_weight, (max_coords, overflows, mid_states) = (
        _run_tps_chain(
            prepared,
            spec,
            state,
            best_path,
            best_weight,
            jax.random.split(run_key, total_steps),
        )
    )
    post_mid = mid_states[plan.burn_in_steps :]
    stride = max(1, post_mid.shape[0] // 48)
    subsampled_states = post_mid[::stride]
    comm_x, comm_y, comm_v = _estimate_tps_committor_samples(
        spec,
        plan,
        subsampled_states,
        comm_key,
    )
    accept_rate = jnp.asarray(
        [
            final_state.accepted_count.astype(jnp.float64)
            / jnp.maximum(final_state.step_index.astype(jnp.float64), 1.0)
        ],
        dtype=jnp.float64,
    )
    return (
        max_coords[:, None],
        comm_x,
        comm_y,
        comm_v,
        best_path,
        best_weight,
        accept_rate,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.sum(overflows, dtype=jnp.int32),
    )


def _assemble_rare_event_statistics(
    spec: FinancialRareEventSpec,
    plan: RareEventPathPlan,
    post_max: Array,
    reactive_flux: ReactiveFluxEstimate,
    committor: CommittorFitResult,
    best_weight: Array,
    unc_key: PRNGKey,
    /,
) -> tuple[
    Array,
    Array,
    TISRateFactorization,
    tuple[CorrelatedUncertainty, ...],
    Array,
    Array,
    Array,
]:
    match plan.sampler:
        case "tps":
            # TPS samples paths already conditioned on reaching B; P(B | lambda_0) is not estimated.
            nan_scalar = jnp.asarray(jnp.nan, dtype=jnp.float64)
            nan_vec = jnp.asarray([jnp.nan], dtype=jnp.float64)
            rate_factorization = TISRateFactorization(
                rate=nan_scalar,
                log_rate=nan_scalar,
                reactive_flux=reactive_flux.flux,
                crossing_probabilities=nan_vec,
                log_factors=jnp.asarray([jnp.nan, jnp.nan], dtype=jnp.float64),
                valid=jnp.asarray(False, dtype=jnp.bool_),
                factorization_id=canonical_fingerprint(
                    {
                        "kind": "tps-rate-factorization-unestimated",
                        "spec_id": spec.spec_id,
                    }
                ),
            )
            valid = reactive_flux.valid & committor.valid & jnp.isfinite(best_weight)
            return (
                nan_scalar,
                nan_vec,
                rate_factorization,
                (),
                nan_scalar,
                nan_scalar,
                valid,
            )
        case "tis" | "retis":
            targets = jnp.asarray(
                spec.interfaces[1:] + (spec.crisis_threshold,),
                dtype=jnp.float64,
            )
            indicators = (post_max >= targets[None, :]).astype(jnp.float64)
            cond_probs = jnp.mean(indicators, axis=0)
            unc_keys = jax.random.split(unc_key, indicators.shape[1])
            uncertainties = tuple(
                _correlated_uncertainty(indicators[:, idx], plan, unc_keys[idx])
                for idx in range(indicators.shape[1])
            )
            rate_factorization = factorize_tis_rate(reactive_flux, cond_probs)
            crossing_prob = jnp.prod(cond_probs)
            ses = jnp.asarray(
                [item.standard_error for item in uncertainties],
                dtype=jnp.float64,
            )
            positive_probs = jnp.all(cond_probs > 0.0)
            safe_probs = jnp.where(cond_probs > 0.0, cond_probs, 1.0)
            log_prob_se = jnp.where(
                positive_probs,
                jnp.sqrt(jnp.sum((ses / safe_probs) ** 2)),
                jnp.nan,
            )
            prob_se = jnp.where(positive_probs, crossing_prob * log_prob_se, jnp.nan)
            all_unc_valid = jnp.all(
                jnp.asarray([item.valid for item in uncertainties], dtype=jnp.bool_)
            )
            valid = (
                rate_factorization.valid
                & reactive_flux.valid
                & committor.valid
                & all_unc_valid
                & jnp.isfinite(crossing_prob)
                & jnp.isfinite(best_weight)
            )
            return (
                crossing_prob,
                cond_probs,
                rate_factorization,
                uncertainties,
                log_prob_se,
                prob_se,
                valid,
            )
        case _:
            assert_never(plan.sampler)


@checked
def sample_financial_rare_events(
    spec: FinancialRareEventSpec,
    plan: RareEventPathPlan,
    *,
    key: PRNGKey,
    initial_paths: Sequence[PathBuffer] | None = None,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> RareEventPathResult:
    """Sample rare financial transition paths via TPS, TIS, or RETIS and fit committors."""
    kernel = _build_dynamics_kernel(spec)
    action = _build_path_action(spec, kernel)
    region_a, region_b, network = _build_regions_and_network(spec)
    sampler_key, flux_key, unc_key = jax.random.split(key, 3)

    if initial_paths is None:
        minus_seed, reactive_seed = _build_seed_paths(spec, plan.path_capacity)
        match plan.sampler:
            case "tps":
                seeds: tuple[PathBuffer, ...] = (reactive_seed,)
            case "tis":
                seeds = (reactive_seed,) * network.interface_count
            case "retis":
                seeds = (minus_seed,) + (reactive_seed,) * network.interface_count
            case _:
                assert_never(plan.sampler)
    else:
        seeds = tuple(initial_paths)

    match plan.sampler:
        case "retis":
            sampler_out = _run_retis_sampler(
                spec, plan, network, kernel, action, seeds, sampler_key
            )
        case "tis":
            sampler_out = _run_tis_sampler(
                spec, plan, network, kernel, action, seeds, sampler_key
            )
        case "tps":
            sampler_out = _run_tps_sampler(
                spec, plan, region_a, region_b, kernel, action, seeds[0], sampler_key
            )
        case _:
            assert_never(plan.sampler)

    (
        max_history,
        comm_x,
        comm_y,
        comm_v,
        best_path,
        best_weight,
        accept_rates,
        exchange_rate,
        overflow_count,
    ) = sampler_out

    reactive_flux = _estimate_basin_flux(spec, plan, flux_key)
    committor = _fit_financial_committor(spec, plan, comm_x, comm_y, comm_v)
    (
        crossing_prob,
        cond_probs,
        rate_factorization,
        uncertainties,
        log_prob_se,
        prob_se,
        valid,
    ) = _assemble_rare_event_statistics(
        spec,
        plan,
        max_history[plan.burn_in_steps :],
        reactive_flux,
        committor,
        best_weight,
        unc_key,
    )
    binding = (
        _default_rare_event_evidence(spec.law.law_id, spec.spec_id, plan.plan_id)
        if evidence_binding is None
        else evidence_binding
    )
    result_id = canonical_fingerprint(
        {
            "kind": "finance-rare-event-path-result",
            "sampler": plan.sampler,
            "scenario_kind": spec.scenario_kind,
            "spec_id": spec.spec_id,
            "plan_id": plan.plan_id,
            "kernel_id": kernel.kernel_id,
            "action_id": action.action_id,
            "network_id": network.network_id,
            "support_tier": "candidate",
            "live_trading": False,
        }
    )
    return RareEventPathResult(
        crossing_probability=crossing_prob,
        conditional_crossing_probabilities=cond_probs,
        reactive_flux=reactive_flux,
        rate_factorization=rate_factorization,
        crossing_uncertainties=uncertainties,
        log_probability_standard_error=log_prob_se,
        probability_standard_error=prob_se,
        most_probable_crisis_path=best_path,
        most_probable_log_weight=best_weight,
        committor=committor,
        acceptance_rates=accept_rates,
        exchange_acceptance_rate=exchange_rate,
        overflow_count=overflow_count,
        evidence_binding=binding,
        valid=valid,
        sampler=plan.sampler,
        scenario_kind=spec.scenario_kind,
        law=spec.law,
        spec_id=spec.spec_id,
        plan_id=plan.plan_id,
        kernel_id=kernel.kernel_id,
        action_id=action.action_id,
        network_id=network.network_id,
        support_tier="candidate",
        candidate_only=True,
        live_trading=False,
        result_id=result_id,
    )


@checked
def predict_rare_event_committor(
    result: RareEventPathResult,
    spec: FinancialRareEventSpec,
    states: ArrayLike,
    /,
) -> Array:
    """Evaluate the fitted early-warning committor field q(x) on candidate states."""
    coords = spec.order_parameter(states)
    features = _committor_feature_basis(coords, spec)
    return predict_committor(result.committor, features)


def _default_girsanov_control(
    spec: FinancialRareEventSpec,
    horizon_steps: int,
    /,
) -> Array:
    ascent = _ascent_ray_direction(spec)
    # Order-parameter gradient vector g such that d(lambda) ~ g^T dX.
    if spec.order_parameter_fn is not None:
        grad_vec = jax.grad(lambda s: spec.order_parameter(s))(spec.initial_state)
    else:
        grad_norm_sq = jnp.maximum(
            jnp.sum(ascent * ascent),
            jnp.finfo(jnp.float64).tiny,
        )
        grad_vec = ascent / grad_norm_sq
    mu_lambda = jnp.sum(grad_vec * spec.drift)
    lt_g = ein.contract("ji,j->i", spec.covariance_cholesky, grad_vec)
    sigma_lambda_sq = jnp.maximum(jnp.sum(lt_g * lt_g), jnp.finfo(jnp.float64).tiny)
    horizon = float(horizon_steps) * spec.time_step
    gap = spec.crisis_threshold - spec.order_parameter(spec.initial_state)
    min_target_drift = jnp.maximum(gap / horizon, 0.25 * jnp.sqrt(sigma_lambda_sq))
    desired_mu_lambda = jnp.where(
        mu_lambda < 0.0,
        jnp.maximum(-mu_lambda, min_target_drift),
        jnp.maximum(mu_lambda, min_target_drift),
    )
    alpha = (desired_mu_lambda - mu_lambda) / sigma_lambda_sq
    # Target drift = proposal drift + L @ control => proposal drift = target drift - L @ control.
    return -alpha * lt_g


def _brownian_bridge_sigma_sq(spec: FinancialRareEventSpec, /) -> Array:
    if spec.state_dim != 1:
        return jnp.asarray(1.0, dtype=jnp.float64)
    chol_00 = spec.covariance_cholesky[0, 0]
    match spec.scenario_kind:
        case "barrier_knock_in" | "drawdown_cascade" | "margin_spiral":
            lambda_scale = spec.asset_weights[0]
        case "correlated_default":
            lambda_scale = jnp.asarray(1.0, dtype=jnp.float64)
        case _:
            assert_never(spec.scenario_kind)
    return (lambda_scale * chol_00) ** 2


@eqx.filter_jit
def _simulate_tilted_paths(
    spec: FinancialRareEventSpec,
    base_control: Array,
    path_keys: Array,
    steps: int,
    brownian_bridge_correction: bool,
    stop_tilt_at_hit: bool,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    dt = jnp.asarray(spec.time_step, dtype=jnp.float64)
    sqrt_dt = jnp.sqrt(dt)
    chol = spec.covariance_cholesky
    chol_step = sqrt_dt * chol
    log_norm_const = -0.5 * spec.state_dim * jnp.log(2.0 * jnp.pi) - jnp.sum(
        jnp.log(jnp.diag(chol_step))
    )
    sigma_sq_lambda = _brownian_bridge_sigma_sq(spec)
    crisis = spec.crisis_threshold

    def simulate_path(path_key: PRNGKey) -> tuple[Array, Array, Array, Array, Array]:
        noise_key, bridge_key = jax.random.split(path_key)
        normals = jax.random.normal(
            noise_key,
            (steps, spec.state_dim),
            dtype=jnp.float64,
        )
        uniforms = jax.random.uniform(bridge_key, (steps,), dtype=jnp.float64)

        def body(
            carry: tuple[Array, Array],
            inputs: tuple[Array, Array],
        ) -> tuple[tuple[Array, Array], tuple[Array, Array, Array, Array]]:
            state, has_hit = carry
            z_step, u_bridge = inputs
            use_zero_ctrl = has_hit & stop_tilt_at_hit
            ctrl = jnp.where(use_zero_ctrl, jnp.zeros_like(base_control), base_control)
            target_drift = spec.effective_drift(state)
            proposal_drift = target_drift - ein.contract("ij,j->i", chol, ctrl)
            dw = sqrt_dt * z_step
            next_state = state + proposal_drift * dt + ein.contract("ij,j->i", chol, dw)
            # Under target law P: next_state - (state + target_drift * dt) = chol_step @ (z_step - sqrt_dt * ctrl).
            target_whitened = z_step - sqrt_dt * ctrl
            step_target_log_density = (
                -0.5 * jnp.sum(target_whitened * target_whitened) + log_norm_const
            )
            prev_coord = spec.order_parameter(state)
            next_coord = spec.order_parameter(next_state)
            # A Gaussian innovation alone does not establish a valid transition
            # when the drift or order-parameter callback leaves its domain.
            step_target_log_density = jnp.where(
                jnp.all(jnp.isfinite(next_state)) & jnp.isfinite(next_coord),
                step_target_log_density,
                jnp.nan,
            )
            discrete_hit = (prev_coord >= crisis) | (next_coord >= crisis)
            if brownian_bridge_correction:
                gap_prev = jnp.maximum(crisis - prev_coord, 0.0)
                gap_next = jnp.maximum(crisis - next_coord, 0.0)
                bridge_prob = jnp.exp(-2.0 * gap_prev * gap_next / (sigma_sq_lambda * dt))
                step_hit = discrete_hit | (u_bridge < bridge_prob)
            else:
                step_hit = discrete_hit
            next_hit = has_hit | step_hit
            return (next_state, next_hit), (
                next_state,
                dw,
                ctrl,
                step_target_log_density,
            )

        (_, final_hit), (traj_tail, dws, ctrls, step_log_ps) = jax.lax.scan(
            body,
            (spec.initial_state, jnp.asarray(False, dtype=jnp.bool_)),
            (normals, uniforms),
        )
        full_traj = jnp.concatenate((spec.initial_state[None, :], traj_tail), axis=0)
        return full_traj, dws, ctrls, final_hit, jnp.sum(step_log_ps)

    return jax.vmap(simulate_path)(path_keys)


@checked
def estimate_tilted_rare_event_probability(
    spec: FinancialRareEventSpec,
    *,
    key: PRNGKey,
    horizon_steps: int,
    num_paths: int = 4096,
    tilt_control: ArrayLike | None = None,
    brownian_bridge_correction: bool = False,
    stop_tilt_at_hit: bool = True,
    evidence_binding: FinanceEvidenceBinding | None = None,
) -> TiltedRareEventResult:
    """Estimate finite-horizon rare-event probability with Girsanov tilting.

    A non-finite simulated transition or likelihood invalidates the estimate;
    such a path is not treated as a non-hit.
    """
    steps = positive_integer(horizon_steps, "horizon_steps")
    paths_count = positive_integer(num_paths, "num_paths")
    if paths_count < 2:
        raise ValueError("num_paths must be at least 2.")
    if not isinstance(brownian_bridge_correction, bool) or not isinstance(
        stop_tilt_at_hit, bool
    ):
        raise TypeError(
            "brownian_bridge_correction and stop_tilt_at_hit must be booleans."
        )
    if brownian_bridge_correction and spec.state_dim != 1:
        raise ValueError(
            "brownian_bridge_correction is exact and supported only for 1D specifications."
        )
    if brownian_bridge_correction and spec.order_parameter_fn is not None:
        raise ValueError(
            "brownian_bridge_correction is not supported when a custom order_parameter_fn is provided."
        )
    if tilt_control is None:
        base_control = _default_girsanov_control(spec, steps)
    else:
        base_control = jnp.atleast_1d(jnp.asarray(tilt_control, dtype=jnp.float64))
        if base_control.shape != (spec.state_dim,):
            raise ValueError("tilt_control must have shape (state_dim,).")

    trajectories, increments, controls, hits, target_log_densities = (
        _simulate_tilted_paths(
            spec,
            base_control,
            jax.random.split(key, paths_count),
            steps,
            brownian_bridge_correction,
            stop_tilt_at_hit,
        )
    )
    durations = jnp.full((steps,), spec.time_step, dtype=jnp.float64)
    measure_change = diffusion_measure_change(
        controls,
        increments,
        durations,
        valid=jnp.isfinite(target_log_densities)[:, None],
        proposal_model_id=f"tilted-proposal:{spec.spec_id}",
        target_model_id=f"target:{spec.spec_id}",
    )
    ratios = jnp.where(measure_change.valid, measure_change.likelihood_ratio, 0.0)
    paths_valid = jnp.all(measure_change.valid & jnp.isfinite(ratios))
    weighted_hits = jnp.where(hits, ratios, 0.0)
    probability = jnp.where(paths_valid, jnp.mean(weighted_hits), jnp.nan)
    standard_error = jnp.where(
        paths_valid,
        jnp.std(weighted_hits, ddof=1) / jnp.sqrt(float(paths_count)),
        jnp.nan,
    )
    relative_se = jnp.where(
        probability > 0.0,
        standard_error / jnp.where(probability > 0.0, probability, 1.0),
        jnp.nan,
    )
    hit_fraction = jnp.where(paths_valid, jnp.mean(hits.astype(jnp.float64)), jnp.nan)
    sum_w = jnp.sum(weighted_hits)
    sum_w_sq = jnp.sum(weighted_hits * weighted_hits)
    ess = jnp.where(
        paths_valid, jnp.where(sum_w_sq > 0.0, (sum_w * sum_w) / sum_w_sq, 0.0), jnp.nan
    )
    crude_var = probability * jnp.maximum(1.0 - probability, 0.0) / float(paths_count)
    is_var = standard_error * standard_error
    variance_ratio = jnp.where(
        paths_valid, jnp.where(is_var > 0.0, crude_var / is_var, 1.0), jnp.nan
    )
    # Most probable crisis trajectory maximizes actual target path transition log-density under P.
    valid_hits = hits & measure_change.valid
    any_hit = jnp.any(valid_hits)
    crisis_scores = jnp.where(valid_hits, target_log_densities, -jnp.inf)
    best_idx = jnp.argmax(crisis_scores)
    most_probable_path = jnp.where(
        paths_valid & any_hit,
        trajectories[best_idx],
        jnp.full_like(trajectories[0], jnp.nan),
    )
    valid = (
        paths_valid
        & any_hit
        & jnp.isfinite(probability)
        & jnp.isfinite(standard_error)
        & (probability >= 0.0)
    )
    route_id = canonical_fingerprint(
        {
            "kind": "girsanov-tilted-rare-event",
            "spec_id": spec.spec_id,
            "horizon_steps": steps,
            "num_paths": paths_count,
            "brownian_bridge_correction": brownian_bridge_correction,
            "stop_tilt_at_hit": stop_tilt_at_hit,
        }
    )
    binding = (
        _default_rare_event_evidence(spec.law.law_id, spec.spec_id, route_id)
        if evidence_binding is None
        else evidence_binding
    )
    result_id = canonical_fingerprint(
        {
            "kind": "finance-tilted-rare-event-result",
            "spec_id": spec.spec_id,
            "route_id": route_id,
            "support_tier": "candidate",
            "live_trading": False,
        }
    )
    return TiltedRareEventResult(
        probability=probability,
        standard_error=standard_error,
        relative_standard_error=relative_se,
        effective_sample_size=ess,
        hit_fraction_proposal=hit_fraction,
        crude_mc_variance_ratio=variance_ratio,
        measure_change=measure_change,
        most_probable_crisis_path=most_probable_path,
        evidence_binding=binding,
        valid=valid,
        law=spec.law,
        scenario_kind=spec.scenario_kind,
        spec_id=spec.spec_id,
        support_tier="candidate",
        candidate_only=True,
        live_trading=False,
        result_id=result_id,
    )


__all__ = [
    "estimate_tilted_rare_event_probability",
    "FinancialRareEventSpec",
    "predict_rare_event_committor",
    "RareEventLaw",
    "RareEventMoveKind",
    "RareEventPathPlan",
    "RareEventPathResult",
    "RareEventSamplerKind",
    "RareEventScenarioKind",
    "RareEventUncertaintyMethod",
    "sample_financial_rare_events",
    "TiltedRareEventResult",
]
