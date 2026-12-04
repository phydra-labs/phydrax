#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Continuous-time latent-state SDE, nonlinear SV, HMM-EM, IMM, amortized, and GP inference."""

from __future__ import annotations

import dataclasses
import math
import types
from collections.abc import Callable, Sequence
from typing import Any, assert_never, final, Literal, TypeVar

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ...kernels import AbstractPositiveDefiniteKernel
from ...linalg import (
    DenseLinearOperator,
    FactorizationPolicy,
    factorize,
    hermitian_sqrt,
    HermitianSpectrum,
    OperatorProperties,
    RHSLayout,
)
from ...nn.parameters import ParameterSubspace
from ...optim import adam
from ...optim._transformation import GradientTransformationLike
from ...solver._jump import FiniteStateGenerator
from ...stochastic._solver_transition import FiniteStateTransitionKernel
from ...stochastic._state_space import (
    AbstractObservationModel,
    CallableObservationModel,
    CategoricalStatePrior,
    GaussianObservationModel,
    GaussianStatePrior,
    LinearGaussianTransitionKernel,
    ObservationSequence,
    StateSpaceModel,
    StateSpaceProblem,
    StateSpaceStepContext,
)
from ...typing import checked, parse, PRNGKey
from ...uq._continuous_discrete import (
    continuous_discrete_gaussian_filter,
    continuous_discrete_gaussian_smoother,
    ContinuousDiscreteGaussianFilterResult,
    ContinuousDiscreteGaussianMethod,
    ContinuousDiscreteGaussianSmootherResult,
)
from ...uq._multi_target_tracking import (
    IMM_STATE_DIM,
    IMMFilterPlan,
    IMMFilterResult,
    KinematicModeSpec,
)
from ...uq._particle import (
    bootstrap_particle_filter,
    ParticleFilterResult,
    ResamplingMethod,
)
from ...uq._rao_blackwellized import (
    rao_blackwellized_particle_filter,
    RaoBlackwellizedFilterResult,
    RaoBlackwellizedStateSpaceModel,
    RaoBlackwellizedStateSpaceProblem,
)
from ...uq._rao_blackwellized_smoothing import (
    rao_blackwellized_particle_smoother,
    RaoBlackwellizedSmootherResult,
)
from ...uq._sing import (
    sing_smoother,
    SINGExecutionMethod,
    SINGExpectationMethod,
    SINGResult,
)
from ...uq._sing_gp import SINGSparseGPDrift
from ...uq._sing_learning import fit_sing, SINGLearningPolicy, SINGLearningResult
from ...uq._sing_transition import SINGTransitionPlan
from ...uq._state_space_amortized import (
    AmortizedGaussianMarkovEncoder,
    AmortizedGaussianMarkovFamily,
    AmortizedStateSpaceVariationalConfig,
    AmortizedStateSpaceVariationalResult,
    fit_amortized_state_space_variational,
)
from ...uq._state_space_gp import (
    compile_state_space_kernel,
    fit_state_space_gaussian_process,
    StateSpaceGaussianProcessDesign,
    StateSpaceGaussianProcessPlan,
    StateSpaceGaussianProcessResult,
)
from ...uq._state_space_inference import (
    exact_state_space_log_likelihood,
    finite_state_backward_smoother,
    finite_state_expected_transition_counts,
    finite_state_viterbi,
    FiniteStateFilterResult,
)
from ...uq._variational import VariationalConfig
from ..core import FinanceEvidenceBinding, PhysicalLaw


type NonlinearSVMethod = Literal["rbpf", "bootstrap-pf", "cd-gaussian"]
type HMMEmissionKind = Literal["gaussian", "discrete"]
type StateSpaceGPTemporalMethod = Literal["sequential", "parallel", "auto"]
type StateSpaceGPCovarianceForm = Literal["square_root", "covariance"]

# Mean and variance of log(chi^2_1) for log-squared-return Gaussian approximation.
_LOG_CHI2_MEAN = -1.2703628454614782
_LOG_CHI2_VARIANCE = 0.5 * math.pi * math.pi


def _latent_evidence(data_id: str, model_id: str, route: str) -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        (
            canonical_fingerprint(
                {"kind": "latent-dynamics-data-evidence", "data": data_id}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "latent-dynamics-model-evidence", "model": model_id}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "latent-dynamics-numerical-evidence", "route": route}
            ),
        ),
        (
            canonical_fingerprint(
                {"kind": "latent-dynamics-use-evidence", "trade_emission": False}
            ),
        ),
    )


def _positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive.")
    return value


def _nonnegative_float(value: float, name: str, /) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return resolved


def _positive_float(value: float, name: str, /) -> float:
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return resolved


def _nonempty_token(value: str, name: str, /) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


# ---------------------------------------------------------------------------
# 1. SING Continuous-Time SDE Latent-State & Nonparametric GP Drift Inference
# ---------------------------------------------------------------------------


@final
class SINGDynamicsDefinition(StrictModule):
    """Declared continuous-time SDE variational inference and GP-drift route."""

    model_id: str = eqx.field(static=True)
    expectation_method: SINGExpectationMethod = eqx.field(static=True)
    execution_method: SINGExecutionMethod = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    step_size: float = eqx.field(static=True)
    posterior_steps: int = eqx.field(static=True)
    parameter_steps: int = eqx.field(static=True)
    max_outer_iterations: int = eqx.field(static=True)
    full_audit_every: int = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        model_id: str,
        /,
        *,
        expectation_method: SINGExpectationMethod = "cubature",
        execution_method: SINGExecutionMethod = "auto",
        max_iterations: int = 32,
        step_size: float = 1.0,
        posterior_steps: int = 8,
        parameter_steps: int = 4,
        max_outer_iterations: int = 4,
        full_audit_every: int = 1,
    ) -> None:
        resolved_model = _nonempty_token(model_id, "model_id")
        expectation = parse(
            expectation_method, SINGExpectationMethod, "expectation_method"
        )
        execution = parse(execution_method, SINGExecutionMethod, "execution_method")
        iters = _positive_int(max_iterations, "max_iterations")
        step = _positive_float(step_size, "step_size")
        post_steps = _positive_int(posterior_steps, "posterior_steps")
        param_steps = _positive_int(parameter_steps, "parameter_steps")
        outer_iters = _positive_int(max_outer_iterations, "max_outer_iterations")
        audit_every = _positive_int(full_audit_every, "full_audit_every")
        self.model_id = resolved_model
        self.expectation_method = expectation
        self.execution_method = execution
        self.max_iterations = iters
        self.step_size = step
        self.posterior_steps = post_steps
        self.parameter_steps = param_steps
        self.max_outer_iterations = outer_iters
        self.full_audit_every = audit_every
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-sing-dynamics-definition",
                "model_id": resolved_model,
                "expectation_method": expectation,
                "execution_method": execution,
                "max_iterations": iters,
                "step_size": step,
                "posterior_steps": post_steps,
                "parameter_steps": param_steps,
                "max_outer_iterations": outer_iters,
                "full_audit_every": audit_every,
            }
        )


@final
class SINGDynamicsFit(StrictModule):
    """Continuous-time SDE posterior and optional GP/parameter learning evidence."""

    posterior: SINGResult
    learning_result: SINGLearningResult | None
    gp_drift: SINGSparseGPDrift | None
    smoothed_means: Array
    smoothed_covariances: Array
    elbo: Array
    valid: Array
    status: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)
    route: str = eqx.field(static=True)


def build_sing_gp_drift(
    inducing_points: ArrayLike,
    kernels: Sequence[AbstractPositiveDefiniteKernel],
    /,
    *,
    whitened_mean: ArrayLike | None = None,
    whitened_factor: ArrayLike | None = None,
    output_mixing: ArrayLike | None = None,
    drift_id: str | None = None,
) -> SINGSparseGPDrift:
    """Construct a fixed-inducing sparse GP drift for continuous-time SDE inference."""
    points = jnp.asarray(inducing_points, dtype=jnp.float64)
    if points.ndim != 2 or points.shape[0] == 0:
        raise ValueError("inducing_points must have shape (inducing_count, state_dim).")
    kernel_tuple = tuple(kernels)
    if not kernel_tuple or any(
        not isinstance(item, AbstractPositiveDefiniteKernel) for item in kernel_tuple
    ):
        raise TypeError(
            "kernels must be a non-empty sequence of positive-definite kernels."
        )
    output_count = len(kernel_tuple)
    inducing_count = points.shape[0]
    mean = (
        jnp.zeros((output_count, inducing_count), dtype=points.dtype)
        if whitened_mean is None
        else jnp.asarray(whitened_mean, dtype=points.dtype)
    )
    factor = (
        jnp.broadcast_to(
            jnp.eye(inducing_count, dtype=points.dtype)[None, :, :],
            (output_count, inducing_count, inducing_count),
        )
        if whitened_factor is None
        else jnp.asarray(whitened_factor, dtype=points.dtype)
    )
    return SINGSparseGPDrift(
        points,
        kernel_tuple,
        mean,
        factor,
        output_mixing=output_mixing,
        drift_id=drift_id,
    )


def _find_gp_drifts(root: object, /) -> list[SINGSparseGPDrift]:
    """Collect SINGSparseGPDrift modules bound inside a StateSpaceProblem model tree."""
    found: list[SINGSparseGPDrift] = []
    seen: set[int] = set()
    stack: list[object] = [root]
    while stack:
        obj = stack.pop()
        obj_id = id(obj)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        if isinstance(obj, SINGSparseGPDrift):
            found.append(obj)
            continue
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            for field in dataclasses.fields(obj):
                stack.append(getattr(obj, field.name))
        elif isinstance(obj, (tuple, list)):
            stack.extend(obj)
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, types.FunctionType) and obj.__closure__ is not None:
            for cell in obj.__closure__:
                try:
                    stack.append(cell.cell_contents)
                except ValueError:
                    continue
    return found


@checked
def fit_sing_stochastic_dynamics(
    problem: StateSpaceProblem,
    data_id: str,
    definition: SINGDynamicsDefinition,
    law: PhysicalLaw,
    /,
    *,
    key: PRNGKey | None = None,
    parameter_subspace: ParameterSubspace | None = None,
    optimizer: GradientTransformationLike | None = None,
    transition_plan: SINGTransitionPlan | None = None,
    gp_drift: SINGSparseGPDrift | None = None,
) -> SINGDynamicsFit:
    """Fit continuous-time SDE latent paths and optional drift parameters via SING."""
    resolved_data = _nonempty_token(data_id, "data_id")
    if problem.model.model_id != definition.model_id:
        raise ValueError("problem model does not match SINGDynamicsDefinition.model_id.")
    if gp_drift is not None and not isinstance(gp_drift, SINGSparseGPDrift):
        raise TypeError("gp_drift must be SINGSparseGPDrift or None.")
    if transition_plan is not None and not isinstance(
        transition_plan, SINGTransitionPlan
    ):
        raise TypeError("transition_plan must be SINGTransitionPlan or None.")
    if gp_drift is not None:
        bound_drifts = _find_gp_drifts(problem.model)
        if not any(
            item is gp_drift or item.drift_id == gp_drift.drift_id
            for item in bound_drifts
        ):
            raise ValueError(
                "gp_drift was supplied to fit_sing_stochastic_dynamics but is not bound "
                "into problem.model; wire gp_drift into the transition system or omit gp_drift."
            )

    if parameter_subspace is None and optimizer is None:
        posterior = sing_smoother(
            problem,
            key=key,
            expectation_method=definition.expectation_method,
            method=definition.execution_method,
            max_iterations=definition.max_iterations,
            step_size=definition.step_size,
        )
        learning_result: SINGLearningResult | None = None
        route = "sing-smoother"
        valid = jnp.all(posterior.valid)
        status = jnp.max(posterior.status).astype(jnp.int32)
        resolved_gp_drift = gp_drift
    else:
        if key is None:
            raise ValueError("key is required for alternating SING parameter learning.")
        if parameter_subspace is not None and not isinstance(
            parameter_subspace, ParameterSubspace
        ):
            raise TypeError("parameter_subspace must be ParameterSubspace or None.")
        plan = (
            SINGTransitionPlan("euler-factor")
            if transition_plan is None
            else transition_plan
        )
        policy = SINGLearningPolicy(
            definition.posterior_steps,
            definition.parameter_steps,
            definition.max_outer_iterations,
            definition.full_audit_every,
            plan,
        )
        resolved_optimizer = adam(1.0e-2) if optimizer is None else optimizer
        learning_result = fit_sing(
            problem,
            policy=policy,
            parameter_subspace=parameter_subspace,
            optimizer=resolved_optimizer,
            key=key,
        )
        posterior = learning_result.posterior
        route = "sing-alternating-learning"
        valid = jnp.all(learning_result.valid)
        status = learning_result.status.astype(jnp.int32)
        resolved_gp_drift = gp_drift
        if gp_drift is not None:
            learned_drifts = _find_gp_drifts(learning_result.problem.model)
            for candidate in learned_drifts:
                if candidate.drift_id == gp_drift.drift_id:
                    resolved_gp_drift = candidate
                    break

    if resolved_gp_drift is not None:
        valid = valid & jnp.all(resolved_gp_drift.valid)
    return SINGDynamicsFit(
        posterior=posterior,
        learning_result=learning_result,
        gp_drift=resolved_gp_drift,
        smoothed_means=posterior.observation_means,
        smoothed_covariances=posterior.observation_covariances,
        elbo=posterior.elbo.total_elbo,
        valid=valid,
        status=status,
        evidence=_latent_evidence(resolved_data, definition.definition_id, route),
        data_id=resolved_data,
        definition_id=definition.definition_id,
        law_id=law.law_id,
        route=route,
    )


# ---------------------------------------------------------------------------
# 2. Nonlinear Stochastic Volatility Inference (RBPF / Bootstrap PF / CD-Gauss)
# ---------------------------------------------------------------------------


@final
class NonlinearSVDefinition(StrictModule):
    """Declared nonlinear log-stochastic-volatility filtering and smoothing route."""

    method: NonlinearSVMethod = eqx.field(static=True)
    mean_log_vol: float = eqx.field(static=True)
    persistence: float = eqx.field(static=True)
    vol_of_vol: float = eqx.field(static=True)
    drift_persistence: float = eqx.field(static=True)
    drift_innovation_std: float = eqx.field(static=True)
    num_particles: int = eqx.field(static=True)
    resampling_method: ResamplingMethod = eqx.field(static=True)
    resampling_threshold: float = eqx.field(static=True)
    smooth: bool = eqx.field(static=True)
    smoother_draws: int = eqx.field(static=True)
    cd_method: ContinuousDiscreteGaussianMethod = eqx.field(static=True)
    log_squared_offset: float | None = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        method: NonlinearSVMethod = "rbpf",
        mean_log_vol: float = -1.0,
        persistence: float = 0.95,
        vol_of_vol: float = 0.2,
        drift_persistence: float = 0.5,
        drift_innovation_std: float = 1.0e-2,
        num_particles: int = 64,
        resampling_method: ResamplingMethod = "systematic",
        resampling_threshold: float = 0.5,
        smooth: bool = True,
        smoother_draws: int = 16,
        cd_method: ContinuousDiscreteGaussianMethod = "unscented",
        log_squared_offset: float | None = None,
    ) -> None:
        resolved_method = parse(method, NonlinearSVMethod, "method")
        resolved_resample = parse(
            resampling_method, ResamplingMethod, "resampling_method"
        )
        resolved_cd = parse(cd_method, ContinuousDiscreteGaussianMethod, "cd_method")
        mu_h = float(mean_log_vol)
        phi_h = float(persistence)
        sigma_h = _positive_float(vol_of_vol, "vol_of_vol")
        phi_m = float(drift_persistence)
        sigma_m = _nonnegative_float(drift_innovation_std, "drift_innovation_std")
        particles = _positive_int(num_particles, "num_particles")
        threshold = float(resampling_threshold)
        draws = _positive_int(smoother_draws, "smoother_draws")
        offset = (
            None
            if log_squared_offset is None
            else _positive_float(log_squared_offset, "log_squared_offset")
        )
        if not math.isfinite(mu_h):
            raise ValueError("mean_log_vol must be finite.")
        if not math.isfinite(phi_h) or not (0.0 < phi_h < 1.0):
            raise ValueError("persistence must lie strictly in (0, 1).")
        if not math.isfinite(phi_m) or not (0.0 <= phi_m < 1.0):
            raise ValueError("drift_persistence must lie in [0, 1).")
        if not math.isfinite(threshold) or not (0.0 < threshold <= 1.0):
            raise ValueError("resampling_threshold must lie in (0, 1].")
        self.method = resolved_method
        self.mean_log_vol = mu_h
        self.persistence = phi_h
        self.vol_of_vol = sigma_h
        self.drift_persistence = phi_m
        self.drift_innovation_std = sigma_m
        self.num_particles = particles
        self.resampling_method = resolved_resample
        self.resampling_threshold = threshold
        self.smooth = bool(smooth)
        self.smoother_draws = draws
        self.cd_method = resolved_cd
        self.log_squared_offset = offset
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-nonlinear-sv-definition",
                "method": resolved_method,
                "mean_log_vol": mu_h,
                "persistence": phi_h,
                "vol_of_vol": sigma_h,
                "drift_persistence": phi_m,
                "drift_innovation_std": sigma_m,
                "num_particles": particles,
                "resampling_method": resolved_resample,
                "resampling_threshold": threshold,
                "smooth": bool(smooth),
                "smoother_draws": draws,
                "cd_method": resolved_cd,
                "log_squared_offset": offset,
            }
        )


@final
class NonlinearSVFit(StrictModule):
    """Nonlinear stochastic-volatility inference result with ESS and likelihood evidence."""

    filtered_log_vol_mean: Array
    filtered_log_vol_std: Array
    smoothed_log_vol_mean: Array | None
    filtered_drift_mean: Array | None
    smoothed_drift_mean: Array | None
    effective_sample_size: Array
    min_ess: Array
    log_marginal_likelihood: Array
    incremental_log_likelihood: Array
    backend_filter: (
        RaoBlackwellizedFilterResult
        | ParticleFilterResult
        | ContinuousDiscreteGaussianFilterResult
    )
    backend_smoother: (
        RaoBlackwellizedSmootherResult | ContinuousDiscreteGaussianSmootherResult | None
    )
    valid: Array
    status: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)
    method: NonlinearSVMethod = eqx.field(static=True)


def _prepare_sv_inputs(
    returns: ArrayLike,
    times: ArrayLike | None,
    valid_mask: ArrayLike | None,
    /,
) -> tuple[Array, Array, Array]:
    values = jnp.asarray(returns, dtype=jnp.float64)
    if values.ndim != 1 or values.shape[0] < 2:
        raise ValueError("returns must be a 1D vector with at least two observations.")
    steps = values.shape[0]
    if times is None:
        time_arr = jnp.arange(1, steps + 1, dtype=jnp.float64)
    else:
        time_arr = jnp.asarray(times, dtype=jnp.float64)
        if time_arr.shape != (steps,):
            raise ValueError("times must match returns length.")
        invalid_times = (~jnp.all(jnp.isfinite(time_arr))) | jnp.any(
            jnp.diff(time_arr) <= jnp.asarray(0.0, dtype=jnp.float64)
        )
        if isinstance(invalid_times, jax.core.Tracer):
            time_arr = eqx.error_if(
                time_arr,
                invalid_times,
                "times must be finite and strictly increasing.",
            )
        elif bool(invalid_times):
            raise ValueError("times must be finite and strictly increasing.")
    mask_arr = (
        jnp.ones((steps,), dtype=jnp.bool_)
        if valid_mask is None
        else jnp.asarray(valid_mask, dtype=jnp.bool_)
    )
    if mask_arr.shape != (steps,):
        raise ValueError("valid_mask must match returns length.")
    safe_values = jnp.where(mask_arr, values, jnp.asarray(0.0, dtype=jnp.float64))
    return safe_values, time_arr, mask_arr


def _sv_log_vol_prior_and_transition(
    definition: NonlinearSVDefinition, /
) -> tuple[GaussianStatePrior, LinearGaussianTransitionKernel]:
    phi = definition.persistence
    mu = definition.mean_log_vol
    sigma2 = definition.vol_of_vol * definition.vol_of_vol
    stat_var = sigma2 / (1.0 - phi * phi)
    prior = GaussianStatePrior(
        jnp.asarray([mu], dtype=jnp.float64),
        jnp.asarray([[stat_var]], dtype=jnp.float64),
        state_shape=(1,),
        prior_id="sv-log-vol-prior",
    )
    transition = LinearGaussianTransitionKernel(
        jnp.asarray([[phi]], dtype=jnp.float64),
        jnp.asarray([[sigma2]], dtype=jnp.float64),
        offset=jnp.asarray([(1.0 - phi) * mu], dtype=jnp.float64),
        state_shape=(1,),
        process_id="sv-log-vol-ar1",
    )
    return prior, transition


def _fit_sv_rbpf(
    values: Array,
    times: Array,
    mask: Array,
    data_id: str,
    definition: NonlinearSVDefinition,
    law: PhysicalLaw,
    key: PRNGKey,
    /,
) -> NonlinearSVFit:
    prior, transition = _sv_log_vol_prior_and_transition(definition)
    phi_m = jnp.asarray([[definition.drift_persistence]], dtype=jnp.float64)
    q_m_scalar = definition.drift_innovation_std**2
    q_m = jnp.asarray([[q_m_scalar]], dtype=jnp.float64)
    p0_m = jnp.asarray(
        [[q_m_scalar / (1.0 - definition.drift_persistence**2)]],
        dtype=jnp.float64,
    )
    zero_vec = jnp.zeros((1,), dtype=jnp.float64)
    obs_h = jnp.ones((1, 1), dtype=jnp.float64)

    def initial_linear(mode: Array, args: Any) -> tuple[Array, Array]:
        del mode, args
        return zero_vec, p0_m

    def linear_transition(
        prev_mode: Array,
        mode: Array,
        t0: Array,
        t1: Array,
        context: StateSpaceStepContext,
    ) -> tuple[Array, Array, Array]:
        del prev_mode, mode, t0, t1, context
        return phi_m, zero_vec, q_m

    def conditional_observation(
        mode: Array, time: Array, context: StateSpaceStepContext
    ) -> tuple[Array, Array, Array]:
        del time, context
        clipped_h = jnp.clip(mode[0], -20.0, 20.0)
        return obs_h, zero_vec, jnp.exp(clipped_h).reshape((1, 1))

    rb_model = RaoBlackwellizedStateSpaceModel(
        prior,
        transition,
        initial_linear,
        linear_transition,
        conditional_observation,
        linear_state_shape=(1,),
        observation_shape=(1,),
        model_id="finance-rbpf-nonlinear-sv",
    )
    sequence = ObservationSequence(
        times,
        values[:, None],
        observation_mask=mask[:, None],
        case_ids=("series",),
        sequence_id=f"sv-rbpf:{data_id}",
    )
    initial_time = times[0] - (times[1] - times[0])
    problem = RaoBlackwellizedStateSpaceProblem(
        rb_model,
        sequence,
        initial_time=initial_time,
        problem_id=f"sv-rbpf-problem:{data_id}",
    )
    filter_key, smooth_key = jr.split(key)
    filtered = rao_blackwellized_particle_filter(
        filter_key,
        problem,
        num_particles=definition.num_particles,
        resampling_method=definition.resampling_method,
        resampling_policy="ess",
        resampling_threshold=definition.resampling_threshold,
    )
    weights = jnp.exp(filtered.posterior_log_weights)
    h_particles = filtered.predicted_nonlinear_particles[..., 0]
    h_mean = jnp.sum(weights * h_particles, axis=-1)
    h_var = jnp.maximum(
        jnp.sum(weights * jnp.square(h_particles - h_mean[:, None]), axis=-1),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    drift_mean = jnp.sum(weights * filtered.posterior_linear_means[..., 0], axis=-1)

    smoother: RaoBlackwellizedSmootherResult | None = None
    smoothed_h: Array | None = None
    smoothed_drift: Array | None = None
    valid = jnp.all(filtered.successful)
    if definition.smooth:
        smoother = rao_blackwellized_particle_smoother(
            smooth_key,
            filtered,
            sample_shape=(definition.smoother_draws,),
        )
        smoothed_h = jnp.mean(
            smoother.backward_simulation.nonlinear_paths[..., 0], axis=0
        )
        smoothed_drift = jnp.mean(smoother.linear_means[..., 0], axis=0)
        valid = valid & jnp.all(smoother.successful)

    ess = filtered.effective_sample_sizes
    return NonlinearSVFit(
        filtered_log_vol_mean=h_mean,
        filtered_log_vol_std=jnp.sqrt(h_var),
        smoothed_log_vol_mean=smoothed_h,
        filtered_drift_mean=drift_mean,
        smoothed_drift_mean=smoothed_drift,
        effective_sample_size=ess,
        min_ess=jnp.min(ess),
        log_marginal_likelihood=filtered.final_state.log_likelihood,
        incremental_log_likelihood=filtered.incremental_log_likelihood,
        backend_filter=filtered,
        backend_smoother=smoother,
        valid=valid,
        status=filtered.final_state.status.astype(jnp.int32),
        evidence=_latent_evidence(data_id, definition.definition_id, "rbpf-nonlinear-sv"),
        data_id=data_id,
        definition_id=definition.definition_id,
        law_id=law.law_id,
        method="rbpf",
    )


def _fit_sv_bootstrap(
    values: Array,
    times: Array,
    mask: Array,
    data_id: str,
    definition: NonlinearSVDefinition,
    law: PhysicalLaw,
    key: PRNGKey,
    /,
) -> NonlinearSVFit:
    prior, transition = _sv_log_vol_prior_and_transition(definition)
    log_2pi = jnp.asarray(math.log(2.0 * math.pi), dtype=jnp.float64)

    def location_fn(state: Array, time: Array, context: StateSpaceStepContext) -> Array:
        del state, time, context
        return jnp.zeros((1,), dtype=jnp.float64)

    def log_prob_fn(
        value: Array,
        state: Array,
        time: Array,
        obs_mask: Array,
        context: StateSpaceStepContext,
    ) -> Array:
        del time, context
        h_val = jnp.clip(state[0], -20.0, 20.0)
        ll = -0.5 * (log_2pi + h_val + jnp.square(value[0]) * jnp.exp(-h_val))
        return jnp.where(obs_mask[0], ll, jnp.asarray(0.0, dtype=jnp.float64))

    def sample_fn(
        sample_key: PRNGKey,
        state: Array,
        time: Array,
        sample_shape: tuple[int, ...],
        context: StateSpaceStepContext,
    ) -> Array:
        del time, context
        h_val = jnp.clip(state[0], -20.0, 20.0)
        eps = jr.normal(sample_key, tuple(sample_shape) + (1,), dtype=jnp.float64)
        return jnp.exp(0.5 * h_val) * eps

    observation = CallableObservationModel(
        location_fn,
        log_prob_fn,
        sample_fn,
        state_shape=(1,),
        observation_shape=(1,),
        observation_id="sv-bootstrap-observation",
    )
    model = StateSpaceModel(
        prior, transition, observation, model_id="finance-bootstrap-sv"
    )
    sequence = ObservationSequence(
        times,
        values[:, None],
        observation_mask=mask[:, None],
        case_ids=("series",),
        sequence_id=f"sv-bootstrap:{data_id}",
    )
    initial_time = times[0] - (times[1] - times[0])
    problem = StateSpaceProblem(
        model, sequence, initial_time=initial_time, problem_id=f"sv-bootstrap:{data_id}"
    )
    filtered = bootstrap_particle_filter(
        key,
        problem,
        num_particles=definition.num_particles,
        resampling_method=definition.resampling_method,
        resampling_policy="ess",
        resampling_threshold=definition.resampling_threshold,
    )
    weights = jnp.exp(filtered.posterior_log_weights)
    h_particles = filtered.predicted_particles[..., 0]
    h_mean = jnp.sum(weights * h_particles, axis=-1)
    h_var = jnp.maximum(
        jnp.sum(weights * jnp.square(h_particles - h_mean[:, None]), axis=-1),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    ess = filtered.effective_sample_sizes
    return NonlinearSVFit(
        filtered_log_vol_mean=h_mean,
        filtered_log_vol_std=jnp.sqrt(h_var),
        smoothed_log_vol_mean=None,
        filtered_drift_mean=None,
        smoothed_drift_mean=None,
        effective_sample_size=ess,
        min_ess=jnp.min(ess),
        log_marginal_likelihood=filtered.final_state.log_likelihood,
        incremental_log_likelihood=filtered.incremental_log_likelihood,
        backend_filter=filtered,
        backend_smoother=None,
        valid=jnp.all(filtered.successful),
        status=filtered.final_state.status.astype(jnp.int32),
        evidence=_latent_evidence(
            data_id, definition.definition_id, "bootstrap-pf-nonlinear-sv"
        ),
        data_id=data_id,
        definition_id=definition.definition_id,
        law_id=law.law_id,
        method="bootstrap-pf",
    )


def _fit_sv_cd_gaussian(
    values: Array,
    times: Array,
    mask: Array,
    data_id: str,
    definition: NonlinearSVDefinition,
    law: PhysicalLaw,
    /,
) -> NonlinearSVFit:
    prior, transition = _sv_log_vol_prior_and_transition(definition)
    sq_returns = jnp.square(values)
    if definition.log_squared_offset is None:
        active_count = jnp.maximum(
            jnp.sum(mask.astype(jnp.float64)), jnp.asarray(1.0, dtype=jnp.float64)
        )
        mean_sq = jnp.sum(jnp.where(mask, sq_returns, 0.0)) / active_count
        offset = jnp.where(
            mean_sq > jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(1.0e-6, dtype=jnp.float64) * mean_sq,
            jnp.asarray(1.0e-12, dtype=jnp.float64),
        )
    else:
        offset = jnp.asarray(definition.log_squared_offset, dtype=jnp.float64)
    log_sq_returns = jnp.log(sq_returns + offset)

    def obs_location(state: Array, time: Array, context: StateSpaceStepContext) -> Array:
        del time, context
        return state + jnp.asarray(_LOG_CHI2_MEAN, dtype=jnp.float64)

    observation = GaussianObservationModel(
        obs_location,
        jnp.asarray([[_LOG_CHI2_VARIANCE]], dtype=jnp.float64),
        state_shape=(1,),
        observation_shape=(1,),
        observation_id="sv-cd-log-chi2-observation",
    )
    model = StateSpaceModel(prior, transition, observation, model_id="finance-cd-sv")
    sequence = ObservationSequence(
        times,
        log_sq_returns[:, None],
        observation_mask=mask[:, None],
        case_ids=("series",),
        sequence_id=f"sv-cd:{data_id}",
    )
    initial_time = times[0] - (times[1] - times[0])
    problem = StateSpaceProblem(
        model, sequence, initial_time=initial_time, problem_id=f"sv-cd:{data_id}"
    )
    filtered = continuous_discrete_gaussian_filter(problem, method=definition.cd_method)
    smoother: ContinuousDiscreteGaussianSmootherResult | None = None
    smoothed_h: Array | None = None
    valid = jnp.all(filtered.successful)
    if definition.smooth:
        smoother = continuous_discrete_gaussian_smoother(filtered)
        smoothed_h = smoother.smoothed_means[..., 0]
        valid = valid & jnp.all(smoother.successful)

    h_mean = filtered.filtered_means[..., 0]
    h_std = jnp.sqrt(
        jnp.maximum(
            filtered.filtered_covariances[..., 0, 0],
            jnp.asarray(0.0, dtype=jnp.float64),
        )
    )
    ess_placeholder = jnp.full((values.shape[0],), jnp.nan, dtype=jnp.float64)
    return NonlinearSVFit(
        filtered_log_vol_mean=h_mean,
        filtered_log_vol_std=h_std,
        smoothed_log_vol_mean=smoothed_h,
        filtered_drift_mean=None,
        smoothed_drift_mean=None,
        effective_sample_size=ess_placeholder,
        min_ess=jnp.asarray(jnp.nan, dtype=jnp.float64),
        log_marginal_likelihood=filtered.cumulative_log_likelihood[-1],
        incremental_log_likelihood=filtered.incremental_log_likelihood,
        backend_filter=filtered,
        backend_smoother=smoother,
        valid=valid,
        status=jnp.max(filtered.status).astype(jnp.int32),
        evidence=_latent_evidence(
            data_id, definition.definition_id, f"cd-gaussian-{definition.cd_method}-sv"
        ),
        data_id=data_id,
        definition_id=definition.definition_id,
        law_id=law.law_id,
        method="cd-gaussian",
    )


@checked
def fit_nonlinear_stochastic_volatility(
    returns: ArrayLike,
    data_id: str,
    definition: NonlinearSVDefinition,
    law: PhysicalLaw,
    /,
    *,
    key: PRNGKey,
    times: ArrayLike | None = None,
    valid_mask: ArrayLike | None = None,
) -> NonlinearSVFit:
    """Estimate nonlinear log-stochastic volatility via RBPF, bootstrap PF, or CD-Gaussian."""
    resolved_data = _nonempty_token(data_id, "data_id")
    values, time_arr, mask_arr = _prepare_sv_inputs(returns, times, valid_mask)
    match definition.method:
        case "rbpf":
            return _fit_sv_rbpf(
                values, time_arr, mask_arr, resolved_data, definition, law, key
            )
        case "bootstrap-pf":
            return _fit_sv_bootstrap(
                values, time_arr, mask_arr, resolved_data, definition, law, key
            )
        case "cd-gaussian":
            return _fit_sv_cd_gaussian(
                values, time_arr, mask_arr, resolved_data, definition, law
            )
        case _:
            assert_never(definition.method)


# ---------------------------------------------------------------------------
# 3. Genuine Baum–Welch EM Regime Model & Switching-LDS IMM Filter
# ---------------------------------------------------------------------------


def _spd_operator(matrix: Array, /) -> DenseLinearOperator:
    """Wrap a symmetric matrix as a self-adjoint positive-definite DenseLinearOperator."""
    return DenseLinearOperator(
        matrix,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
                "positive_semidefinite": "construction",
            },
        ),
    )


def _ctmc_transition_matrix(q_mat: Array, /) -> Array:
    """Compute dense non-Hermitian CTMC transition exp(Q) with exact reverse-mode AD.

    phydrax.linalg exposes ``hermitian_exp`` (Hermitian matrices only) and
    ``matrix_exponential_action`` (operator-vector action); Hobolth–Jensen CTMC EM
    requires the full non-Hermitian Padé matrix exponential and its exact Fréchet VJP.
    """
    return jsp.linalg.expm(q_mat)


@final
class _GaussianHMMEmissionModel(AbstractObservationModel):
    """State-indexed multivariate Gaussian emission law for finite-state EM."""

    means: Array
    covariances: Array
    state_shape: tuple[int, ...] = eqx.field(static=True)
    observation_shape: tuple[int, ...] = eqx.field(static=True)
    observation_id: str = eqx.field(static=True)

    def location(
        self, state: ArrayLike, time: ArrayLike, context: StateSpaceStepContext, /
    ) -> Array:
        del time, context
        index = jnp.asarray(state, dtype=jnp.int32).reshape(())
        return self.means[index]

    def log_prob(
        self,
        value: ArrayLike,
        state: ArrayLike,
        time: ArrayLike,
        mask: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> Array:
        del time, context
        index = jnp.asarray(state, dtype=jnp.int32).reshape(())
        obs = jnp.asarray(value, dtype=self.means.dtype).reshape((-1,))
        obs_mask = jnp.asarray(mask, dtype=jnp.bool_).reshape((-1,))
        mean = self.means[index]
        cov = self.covariances[index]
        dim = obs.shape[0]
        active = obs_mask.astype(self.means.dtype)
        effective_cov = cov * active[:, None] * active[None, :] + jnp.diag(
            jnp.asarray(1.0, dtype=self.means.dtype) - active
        )
        effective_cov = jnp.asarray(0.5, dtype=self.means.dtype) * (
            effective_cov + effective_cov.T
        )
        factored = factorize(
            _spd_operator(effective_cov), FactorizationPolicy("cholesky")
        )
        diff = jnp.where(obs_mask, obs - mean, jnp.asarray(0.0, dtype=self.means.dtype))
        solve_res = factored.solve(diff)
        log_det = factored.log_abs_determinant()
        quad = jnp.sum(diff * solve_res.value)
        valid = (
            solve_res.successful
            & (factored.rank() == dim)
            & jnp.isfinite(log_det)
            & jnp.isfinite(quad)
        )
        obs_count = jnp.sum(active)
        ll = -0.5 * (
            quad
            + log_det
            + obs_count * jnp.asarray(math.log(2.0 * math.pi), dtype=self.means.dtype)
        )
        return jnp.where(valid, ll, -jnp.inf)

    def sample(
        self,
        key: PRNGKey,
        state: ArrayLike,
        time: ArrayLike,
        context: StateSpaceStepContext,
        sample_shape: tuple[int, ...] = (),
    ) -> Array:
        del time, context
        index = jnp.asarray(state, dtype=jnp.int32).reshape(())
        root = hermitian_sqrt(self.covariances[index]).value
        z = jr.normal(
            key, tuple(sample_shape) + (self.means.shape[-1],), dtype=self.means.dtype
        )
        return self.means[index] + ein.contract("ij,...j->...i", root, z)


@final
class _DiscreteHMMEmissionModel(AbstractObservationModel):
    """State-indexed categorical emission law for discrete finite-state EM."""

    emission_probabilities: Array
    state_shape: tuple[int, ...] = eqx.field(static=True)
    observation_shape: tuple[int, ...] = eqx.field(static=True)
    observation_id: str = eqx.field(static=True)

    def location(
        self, state: ArrayLike, time: ArrayLike, context: StateSpaceStepContext, /
    ) -> Array:
        del time, context
        index = jnp.asarray(state, dtype=jnp.int32).reshape(())
        return jnp.argmax(self.emission_probabilities[index]).astype(jnp.float64)[None]

    def log_prob(
        self,
        value: ArrayLike,
        state: ArrayLike,
        time: ArrayLike,
        mask: ArrayLike,
        context: StateSpaceStepContext,
        /,
    ) -> Array:
        del time, context
        index = jnp.asarray(state, dtype=jnp.int32).reshape(())
        category = jnp.asarray(value, dtype=jnp.int32).reshape(())
        observed = jnp.asarray(mask, dtype=jnp.bool_).reshape(())
        prob = self.emission_probabilities[index, category]
        ll = jnp.where(
            prob > 0.0,
            jnp.log(jnp.where(prob > 0.0, prob, 1.0)),
            -jnp.inf,
        )
        return jnp.where(observed, ll, jnp.asarray(0.0, dtype=prob.dtype))

    def sample(
        self,
        key: PRNGKey,
        state: ArrayLike,
        time: ArrayLike,
        context: StateSpaceStepContext,
        sample_shape: tuple[int, ...] = (),
    ) -> Array:
        del time, context
        index = jnp.asarray(state, dtype=jnp.int32).reshape(())
        probs = self.emission_probabilities[index]
        logits = jnp.where(
            probs > 0.0, jnp.log(jnp.where(probs > 0.0, probs, 1.0)), -jnp.inf
        )
        return jr.categorical(key, logits, shape=tuple(sample_shape))[..., None].astype(
            jnp.int32
        )


@final
class BaumWelchDefinition(StrictModule):
    """Declared Baum–Welch EM specification for finite-state HMMs."""

    num_states: int = eqx.field(static=True)
    emission_kind: HMMEmissionKind = eqx.field(static=True)
    num_categories: int | None = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    covariance_floor: float = eqx.field(static=True)
    transition_smoothing: float = eqx.field(static=True)
    emission_smoothing: float = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        num_states: int,
        /,
        *,
        emission_kind: HMMEmissionKind = "gaussian",
        num_categories: int | None = None,
        max_iterations: int = 64,
        tolerance: float = 1.0e-6,
        covariance_floor: float = 1.0e-6,
        transition_smoothing: float = 0.0,
        emission_smoothing: float = 0.0,
    ) -> None:
        states = _positive_int(num_states, "num_states")
        if states < 2:
            raise ValueError("num_states must be at least 2.")
        kind = parse(emission_kind, HMMEmissionKind, "emission_kind")
        categories: int | None = None
        if kind == "discrete":
            if num_categories is None:
                raise ValueError("num_categories is required for discrete emissions.")
            categories = _positive_int(num_categories, "num_categories")
            if categories < 2:
                raise ValueError("num_categories must be at least 2.")
        elif num_categories is not None:
            raise ValueError("num_categories is only valid for discrete emissions.")
        iters = _positive_int(max_iterations, "max_iterations")
        tol = _nonnegative_float(tolerance, "tolerance")
        floor = _positive_float(covariance_floor, "covariance_floor")
        trans_smooth = _nonnegative_float(transition_smoothing, "transition_smoothing")
        emis_smooth = _nonnegative_float(emission_smoothing, "emission_smoothing")
        self.num_states = states
        self.emission_kind = kind
        self.num_categories = categories
        self.max_iterations = iters
        self.tolerance = tol
        self.covariance_floor = floor
        self.transition_smoothing = trans_smooth
        self.emission_smoothing = emis_smooth
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-baum-welch-definition",
                "num_states": states,
                "emission_kind": kind,
                "num_categories": categories,
                "max_iterations": iters,
                "tolerance": tol,
                "covariance_floor": floor,
                "transition_smoothing": trans_smooth,
                "emission_smoothing": emis_smooth,
            }
        )


@final
class BaumWelchFit(StrictModule):
    """Baum–Welch EM parameter estimates, exact posteriors, and monotonicity evidence."""

    initial_probabilities: Array
    transition_matrix: Array
    generator_matrix: Array
    emission_means: Array | None
    emission_covariances: Array | None
    emission_probabilities: Array | None
    filtered_probabilities: Array
    smoothed_probabilities: Array
    most_likely_states: Array
    expected_transition_counts: Array
    log_likelihood_history: Array
    final_log_likelihood: Array
    monotonic: Array
    converged: Array
    iterations: Array
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


def _normalize_rows(matrix: Array, smoothing: float, /) -> Array:
    shifted = matrix + jnp.asarray(smoothing, dtype=matrix.dtype)
    row_sums = jnp.sum(shifted, axis=-1, keepdims=True)
    k = matrix.shape[-1]
    uniform = jnp.full_like(matrix, 1.0 / float(k))
    return jnp.where(
        row_sums > 0.0, shifted / jnp.where(row_sums > 0.0, row_sums, 1.0), uniform
    )


def _generator_from_transition(trans: Array, /) -> Array:
    """Build a strictly positive off-diagonal Metzler CTMC generator Q with exp(Q) ≈ trans."""
    num_states = trans.shape[0]
    eye = jnp.eye(num_states, dtype=trans.dtype)
    off_mask = jnp.asarray(1.0, dtype=trans.dtype) - eye
    diag = jnp.clip(
        jnp.diag(trans),
        jnp.asarray(1.0e-4, dtype=trans.dtype),
        jnp.asarray(1.0 - 1.0e-4, dtype=trans.dtype),
    )
    total_exit = -jnp.log(diag)
    off_p = jnp.maximum(trans * off_mask, jnp.asarray(0.0, dtype=trans.dtype))
    off_sum = jnp.sum(off_p, axis=-1, keepdims=True)
    uniform_off = off_mask / jnp.asarray(float(num_states - 1), dtype=trans.dtype)
    jump_probs = jnp.where(
        off_sum > 0.0,
        off_p / jnp.where(off_sum > 0.0, off_sum, jnp.asarray(1.0, dtype=trans.dtype)),
        uniform_off,
    )
    jump_probs = jnp.maximum(
        jump_probs, jnp.asarray(1.0e-4, dtype=trans.dtype) * off_mask
    )
    jump_probs = (jump_probs * off_mask) / jnp.sum(
        jump_probs * off_mask, axis=-1, keepdims=True
    )
    off_q = total_exit[:, None] * jump_probs
    return off_q - jnp.diag(jnp.sum(off_q, axis=-1))


def _ctmc_em_update_generator(
    q_mat: Array, endpoint_counts: Array, smoothing: float, /
) -> Array:
    """Exact Hobolth–Jensen CTMC EM M-step via reverse-mode Fréchet derivative of expm."""
    num_states = q_mat.shape[0]
    eye = jnp.eye(num_states, dtype=q_mat.dtype)
    off_mask = jnp.asarray(1.0, dtype=q_mat.dtype) - eye
    trans = _ctmc_transition_matrix(q_mat)
    positive = trans > jnp.asarray(0.0, dtype=q_mat.dtype)
    weights = jnp.where(
        positive,
        endpoint_counts / jnp.where(positive, trans, jnp.asarray(1.0, dtype=q_mat.dtype)),
        jnp.asarray(0.0, dtype=q_mat.dtype),
    )
    weights = jax.lax.stop_gradient(weights)
    frechet_grad = jax.grad(lambda q: jnp.sum(weights * _ctmc_transition_matrix(q)))(
        q_mat
    )
    expected_holding = jnp.maximum(
        jnp.diag(frechet_grad), jnp.asarray(0.0, dtype=q_mat.dtype)
    )
    expected_jumps = jnp.maximum(
        q_mat * frechet_grad * off_mask, jnp.asarray(0.0, dtype=q_mat.dtype)
    )
    alpha = jnp.asarray(smoothing, dtype=q_mat.dtype)
    denom = expected_holding + alpha * jnp.asarray(
        float(num_states - 1), dtype=q_mat.dtype
    )
    row_has_mass = denom > jnp.asarray(1.0e-12, dtype=q_mat.dtype)
    safe_denom = jnp.where(row_has_mass, denom, jnp.asarray(1.0, dtype=q_mat.dtype))
    next_off = ((expected_jumps + alpha * off_mask) / safe_denom[:, None]) * off_mask
    next_off = jnp.minimum(next_off, jnp.asarray(1.0e4, dtype=q_mat.dtype))
    prev_off = jnp.maximum(q_mat * off_mask, jnp.asarray(0.0, dtype=q_mat.dtype))
    final_off = jnp.where(row_has_mass[:, None], next_off, prev_off)
    return final_off - jnp.diag(jnp.sum(final_off, axis=-1))


def _scan_finite_state_estep(
    init_pi: Array, trans: Array, log_emissions: Array, /
) -> tuple[Array, Array, Array, Array, Array]:
    """Pure-JAX lax.scan forward-backward E-step matching finite-state UQ semantics."""
    dtype = trans.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)

    pos_0 = init_pi > zero
    log_joint_0 = jnp.where(
        pos_0,
        jnp.log(jnp.where(pos_0, init_pi, one)) + log_emissions[0],
        -jnp.inf,
    )
    inc_0 = jsp.special.logsumexp(log_joint_0)
    filt_0 = jnp.where(
        jnp.isfinite(inc_0),
        jnp.exp(log_joint_0 - inc_0),
        jnp.zeros_like(init_pi),
    )

    def forward_step(
        prev_filt: Array, log_lik_t: Array
    ) -> tuple[Array, tuple[Array, Array, Array]]:
        pred_t = ein.contract("i,ij->j", prev_filt, trans)
        pos = pred_t > zero
        log_joint = jnp.where(
            pos,
            jnp.log(jnp.where(pos, pred_t, one)) + log_lik_t,
            -jnp.inf,
        )
        inc_t = jsp.special.logsumexp(log_joint)
        filt_t = jnp.where(
            jnp.isfinite(inc_t),
            jnp.exp(log_joint - inc_t),
            jnp.zeros_like(prev_filt),
        )
        return filt_t, (pred_t, filt_t, inc_t)

    _, (preds_rest, filts_rest, incs_rest) = jax.lax.scan(
        forward_step, filt_0, log_emissions[1:]
    )
    predicted = jnp.concatenate((init_pi[None, :], preds_rest), axis=0)
    filtered = jnp.concatenate((filt_0[None, :], filts_rest), axis=0)
    total_ll = inc_0 + jnp.sum(incs_rest)

    def backward_step(
        next_smoothed: Array, step_inputs: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        filt_t, pred_next = step_inputs
        pos = pred_next > zero
        ratio = jnp.where(pos, next_smoothed / jnp.where(pos, pred_next, one), zero)
        smoothed_t = filt_t * ein.contract("ij,j->i", trans, ratio)
        return smoothed_t, smoothed_t

    _, smoothed_prefix = jax.lax.scan(
        backward_step,
        filtered[-1],
        (filtered[:-1], predicted[1:]),
        reverse=True,
    )
    smoothed = jnp.concatenate((smoothed_prefix, filtered[-1:]), axis=0)
    pred_rest = predicted[1:]
    pos_rest = pred_rest > zero
    ratio_rest = jnp.where(
        pos_rest, smoothed[1:] / jnp.where(pos_rest, pred_rest, one), zero
    )
    endpoint_counts = jnp.maximum(
        ein.contract("ti,ij,tj->ij", filtered[:-1], trans, ratio_rest),
        zero,
    )
    valid = (
        jnp.isfinite(total_ll)
        & jnp.all(jnp.isfinite(smoothed))
        & jnp.all(jnp.isfinite(endpoint_counts))
    )
    return total_ll, smoothed, smoothed[0], endpoint_counts, valid


def _gaussian_log_emissions(
    obs: Array, mask: Array, means: Array, covs: Array, /
) -> Array:
    """Vectorized multivariate Gaussian log-likelihood table of shape (T, K)."""
    steps, dim = obs.shape
    const = jnp.asarray(float(dim) * math.log(2.0 * math.pi), dtype=obs.dtype)
    zero = jnp.asarray(0.0, dtype=obs.dtype)
    half = jnp.asarray(0.5, dtype=obs.dtype)

    def one_state(mean: Array, cov: Array) -> Array:
        sym = half * (cov + cov.T)
        factored = factorize(_spd_operator(sym), FactorizationPolicy("cholesky"))
        diff_t = (obs - mean[None, :]).T
        solve_res = factored.solve(diff_t, rhs_layout=RHSLayout((steps,)))
        log_det = factored.log_abs_determinant()
        quad = jnp.sum(diff_t * solve_res.value, axis=0)
        chol_ok = (
            jnp.all(solve_res.successful)
            & (factored.rank() == dim)
            & jnp.isfinite(log_det)
        )
        ll = -half * (quad + log_det + const)
        ll = jnp.where(chol_ok & jnp.isfinite(ll), ll, -jnp.inf)
        return jnp.where(mask, ll, zero)

    return jax.vmap(one_state)(means, covs).T


def _discrete_log_emissions(obs: Array, mask: Array, emis: Array, /) -> Array:
    """Vectorized categorical log-likelihood table of shape (T, K)."""
    zero = jnp.asarray(0.0, dtype=emis.dtype)
    one = jnp.asarray(1.0, dtype=emis.dtype)
    pos = emis > zero
    log_emis = jnp.where(pos, jnp.log(jnp.where(pos, emis, one)), -jnp.inf)
    ll = log_emis[:, obs].T
    return jnp.where(mask[:, None], ll, zero)


def _floor_spd_covariances(covariances: Array, floor: float, /) -> Array:
    sym = jnp.asarray(0.5, dtype=covariances.dtype) * (
        covariances + jnp.swapaxes(covariances, -1, -2)
    )
    spec = HermitianSpectrum(sym)
    evals = spec.eigenvalues
    evecs = spec.eigenvectors
    min_eval = jnp.asarray(floor, dtype=sym.dtype)
    needs_lift = jnp.any(evals < min_eval, axis=-1)
    lifted_evals = jnp.maximum(evals, min_eval)
    lifted = ein.contract("...ik,...k,...jk->...ij", evecs, lifted_evals, evecs)
    lifted = jnp.asarray(0.5, dtype=sym.dtype) * (lifted + jnp.swapaxes(lifted, -1, -2))
    return jnp.where(needs_lift[..., None, None], lifted, sym)


def _initial_transition_matrix(num_states: int, provided: ArrayLike | None, /) -> Array:
    if provided is None:
        stay = 0.85
        off = (1.0 - stay) / float(num_states - 1)
        mat = np.full((num_states, num_states), off, dtype=np.float64)
        np.fill_diagonal(mat, stay)
        return jnp.asarray(mat, dtype=jnp.float64)
    arr = jnp.asarray(provided, dtype=jnp.float64)
    if arr.shape != (num_states, num_states):
        raise ValueError("initial_transition_matrix must have shape (K, K).")
    return _normalize_rows(arr, 0.0)


def _initial_state_probs(num_states: int, provided: ArrayLike | None, /) -> Array:
    if provided is None:
        return jnp.full((num_states,), 1.0 / float(num_states), dtype=jnp.float64)
    arr = jnp.asarray(provided, dtype=jnp.float64)
    if arr.shape != (num_states,):
        raise ValueError("initial_probabilities must have shape (K,).")
    return arr / jnp.sum(arr)


def _default_gaussian_emissions(
    obs: Array, mask: Array, num_states: int, floor: float, /
) -> tuple[Array, Array]:
    dim = obs.shape[-1]
    active = mask.astype(jnp.float64)
    total = jnp.maximum(jnp.sum(active), jnp.asarray(1.0, dtype=jnp.float64))
    global_mean = jnp.sum(obs * active[:, None], axis=0) / total
    centered = jnp.where(mask[:, None], obs - global_mean[None, :], 0.0)
    global_cov = (centered.T @ centered) / total
    global_cov = _floor_spd_covariances(global_cov[None, :, :], floor)[0]
    std = jnp.sqrt(
        jnp.maximum(jnp.diag(global_cov), jnp.asarray(floor, dtype=jnp.float64))
    )
    offsets = jnp.linspace(-0.75, 0.75, num_states, dtype=jnp.float64)
    means = global_mean[None, :] + offsets[:, None] * std[None, :]
    covariances = jnp.broadcast_to(global_cov[None, :, :], (num_states, dim, dim))
    return means, covariances


def _default_discrete_emissions(num_states: int, num_categories: int, /) -> Array:
    base = np.full(
        (num_states, num_categories), 1.0 / float(num_categories), dtype=np.float64
    )
    for k in range(num_states):
        base[k, k % num_categories] += 0.35
        base[k] /= np.sum(base[k])
    return jnp.asarray(base, dtype=jnp.float64)


_EmisState = TypeVar("_EmisState")


def _run_baum_welch_em(
    init_pi: Array,
    init_q: Array,
    init_emission_state: _EmisState,
    definition: BaumWelchDefinition,
    log_emission_fn: Callable[[_EmisState], Array],
    m_step_emission_fn: Callable[[Array, _EmisState], _EmisState],
    /,
) -> tuple[Array, Array, Array, _EmisState, Array, Array, Array, Array, Array]:
    """Shared pure-JAX Baum–Welch EM loop with Hobolth–Jensen CTMC generator updates."""
    tol = jnp.asarray(definition.tolerance, dtype=jnp.float64)
    max_iters = definition.max_iterations
    trans_smooth = definition.transition_smoothing
    tiny = jnp.asarray(jnp.finfo(jnp.float64).tiny, dtype=jnp.float64)
    one = jnp.asarray(1.0, dtype=jnp.float64)
    mono_tol = jnp.asarray(1.0e-8, dtype=jnp.float64)

    type _Carry = tuple[
        Array, Array, Array, _EmisState, Array, Array, Array, Array, Array
    ]

    def cond_fn(carry: _Carry) -> Array:
        iteration, _, _, _, _, converged, ok, _, _ = carry
        return (iteration < max_iters) & (~converged) & ok

    def body_fn(carry: _Carry) -> _Carry:
        iteration, pi, q_mat, emis_state, prev_ll, _, ok, monotonic, history = carry
        trans = _ctmc_transition_matrix(q_mat)
        log_emis = log_emission_fn(emis_state)
        ll, smoothed, init_post, physical_counts, estep_ok = _scan_finite_state_estep(
            pi, trans, log_emis
        )
        step_ok = ok & estep_ok & jnp.isfinite(ll)
        delta = ll - prev_ll
        scale = one + jnp.abs(ll)
        step_monotone = jnp.where(
            iteration == 0,
            jnp.asarray(True, dtype=jnp.bool_),
            delta >= -mono_tol * scale,
        )
        next_monotone = monotonic & step_monotone
        next_converged = (iteration > 0) & (jnp.abs(delta) <= tol * scale)
        next_history = history.at[iteration].set(ll)

        next_pi = init_post / jnp.maximum(jnp.sum(init_post), tiny)
        next_q = _ctmc_em_update_generator(q_mat, physical_counts, trans_smooth)
        next_emis_state = m_step_emission_fn(smoothed, emis_state)

        keep_old = next_converged | (~step_ok)
        updated_emis = jax.tree.map(
            lambda old, new: jnp.where(keep_old, old, new),
            emis_state,
            next_emis_state,
        )
        return (
            iteration + jnp.int32(1),
            jnp.where(keep_old, pi, next_pi),
            jnp.where(keep_old, q_mat, next_q),
            updated_emis,
            ll,
            next_converged,
            step_ok,
            next_monotone,
            next_history,
        )

    init_carry: _Carry = (
        jnp.int32(0),
        init_pi,
        init_q,
        init_emission_state,
        jnp.asarray(-jnp.inf, dtype=jnp.float64),
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.full((max_iters,), jnp.nan, dtype=jnp.float64),
    )
    return jax.lax.while_loop(cond_fn, body_fn, init_carry)


def _finalize_baum_welch_fit(
    final_problem: StateSpaceProblem,
    *,
    final_pi: Array,
    final_q: Array,
    emission_means: Array | None,
    emission_covariances: Array | None,
    emission_probabilities: Array | None,
    em_ll: Array,
    iterations: Array,
    converged: Array,
    ok: Array,
    monotonic: Array,
    history: Array,
    input_valid: Array,
    route: str,
    data_id: str,
    definition: BaumWelchDefinition,
    law: PhysicalLaw,
) -> BaumWelchFit:
    """Evaluate exact final finite-state filter, smoother, Viterbi, and evidence."""
    final_likelihood = exact_state_space_log_likelihood(
        final_problem, method="finite-state"
    )
    backend = final_likelihood.backend
    if not isinstance(backend, FiniteStateFilterResult):
        raise TypeError(
            f"Expected FiniteStateFilterResult backend; got {type(backend).__name__}."
        )
    final_smoother = finite_state_backward_smoother(backend)
    final_viterbi = finite_state_viterbi(backend)
    final_counts = finite_state_expected_transition_counts(final_smoother)
    final_ll = final_likelihood.total_log_likelihood
    physical_final_counts = jnp.maximum(
        final_counts.total_counts - final_smoother.transition_probabilities[0],
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    final_trans = _ctmc_transition_matrix(final_q)
    ll_consistent = final_ll >= em_ll - jnp.asarray(1.0e-5, dtype=jnp.float64) * (
        jnp.asarray(1.0, dtype=jnp.float64) + jnp.abs(final_ll)
    )
    valid = (
        input_valid
        & ok
        & jnp.all(final_likelihood.successful)
        & jnp.isfinite(final_ll)
        & ll_consistent
    )
    return BaumWelchFit(
        initial_probabilities=final_pi,
        transition_matrix=final_trans,
        generator_matrix=final_q,
        emission_means=emission_means,
        emission_covariances=emission_covariances,
        emission_probabilities=emission_probabilities,
        filtered_probabilities=backend.filtered_probabilities,
        smoothed_probabilities=final_smoother.smoothed_probabilities,
        most_likely_states=final_viterbi.state_indices,
        expected_transition_counts=physical_final_counts,
        log_likelihood_history=history,
        final_log_likelihood=final_ll,
        monotonic=monotonic,
        converged=converged,
        iterations=iterations,
        valid=valid,
        evidence=_latent_evidence(data_id, definition.definition_id, route),
        data_id=data_id,
        definition_id=definition.definition_id,
        law_id=law.law_id,
    )


def _run_baum_welch_gaussian(
    obs: Array,
    mask: Array,
    definition: BaumWelchDefinition,
    data_id: str,
    law: PhysicalLaw,
    init_pi: Array,
    init_trans: Array,
    init_means: Array,
    init_covs: Array,
    /,
) -> BaumWelchFit:
    steps, dim = obs.shape
    num_states = definition.num_states
    states = jnp.arange(num_states, dtype=jnp.int32)[:, None]
    times = jnp.arange(steps, dtype=jnp.float64)
    sequence = ObservationSequence(
        times,
        obs,
        observation_mask=jnp.broadcast_to(mask[:, None], (steps, dim)),
        case_ids=("series",),
        sequence_id=f"bw-gaussian:{data_id}",
    )
    init_q = _generator_from_transition(init_trans)
    generator = FiniteStateGenerator(
        states=states,
        matrix=init_q,
        escaped_rates=jnp.zeros((num_states,), dtype=jnp.float64),
        process_id="baum-welch-ctmc-chain",
        boundary_policy="suppress",
    )
    template = StateSpaceProblem(
        StateSpaceModel(
            CategoricalStatePrior(states, init_pi, prior_id="bw-prior"),
            FiniteStateTransitionKernel(generator),
            _GaussianHMMEmissionModel(
                means=init_means,
                covariances=init_covs,
                state_shape=(1,),
                observation_shape=(dim,),
                observation_id="bw-gaussian-emission",
            ),
            model_id="finance-baum-welch-gaussian",
        ),
        sequence,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
        problem_id=f"bw-gaussian:{data_id}",
    )
    mask_f = mask.astype(jnp.float64)
    floor = definition.covariance_floor

    def m_step_gaussian(
        smoothed: Array, state: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        means, covs = state
        gamma = smoothed * mask_f[:, None]
        gamma_sum = jnp.sum(gamma, axis=0)
        safe_gamma = jnp.where(
            gamma_sum > 0.0, gamma_sum, jnp.asarray(1.0, dtype=jnp.float64)
        )
        next_means = ein.contract("tk,td->kd", gamma, obs) / safe_gamma[:, None]
        next_means = jnp.where(gamma_sum[:, None] > 0.0, next_means, means)
        diff = obs[:, None, :] - next_means[None, :, :]
        weighted_cov = (
            ein.contract("tk,tki,tkj->kij", gamma, diff, diff) / safe_gamma[:, None, None]
        )
        weighted_cov = jnp.where(gamma_sum[:, None, None] > 0.0, weighted_cov, covs)
        return next_means, _floor_spd_covariances(weighted_cov, floor)

    (
        iterations,
        final_pi,
        final_q,
        (final_means, final_covs),
        em_ll,
        converged,
        ok,
        monotonic,
        history,
    ) = _run_baum_welch_em(
        init_pi,
        init_q,
        (init_means, init_covs),
        definition,
        lambda state: _gaussian_log_emissions(obs, mask, state[0], state[1]),
        m_step_gaussian,
    )
    final_problem = eqx.tree_at(
        lambda p: (
            p.model.prior.probabilities,
            p.model.transition.generator.matrix,
            p.model.observation.means,
            p.model.observation.covariances,
        ),
        template,
        (final_pi, final_q, final_means, final_covs),
    )
    return _finalize_baum_welch_fit(
        final_problem,
        final_pi=final_pi,
        final_q=final_q,
        emission_means=final_means,
        emission_covariances=final_covs,
        emission_probabilities=None,
        em_ll=em_ll,
        iterations=iterations,
        converged=converged,
        ok=ok,
        monotonic=monotonic,
        history=history,
        input_valid=jnp.asarray(True, dtype=jnp.bool_),
        route="baum-welch-gaussian-em",
        data_id=data_id,
        definition=definition,
        law=law,
    )


def _run_baum_welch_discrete(
    obs: Array,
    mask: Array,
    definition: BaumWelchDefinition,
    data_id: str,
    law: PhysicalLaw,
    init_pi: Array,
    init_trans: Array,
    init_emission: Array,
    input_valid: Array,
    /,
) -> BaumWelchFit:
    steps = obs.shape[0]
    num_states = definition.num_states
    num_categories = definition.num_categories
    if num_categories is None:
        raise ValueError("num_categories must be set for discrete HMM.")
    states = jnp.arange(num_states, dtype=jnp.int32)[:, None]
    times = jnp.arange(steps, dtype=jnp.float64)
    sequence = ObservationSequence(
        times,
        obs[:, None],
        observation_mask=mask[:, None],
        case_ids=("series",),
        sequence_id=f"bw-discrete:{data_id}",
    )
    init_q = _generator_from_transition(init_trans)
    generator = FiniteStateGenerator(
        states=states,
        matrix=init_q,
        escaped_rates=jnp.zeros((num_states,), dtype=jnp.float64),
        process_id="baum-welch-ctmc-chain",
        boundary_policy="suppress",
    )
    template = StateSpaceProblem(
        StateSpaceModel(
            CategoricalStatePrior(states, init_pi, prior_id="bw-prior"),
            FiniteStateTransitionKernel(generator),
            _DiscreteHMMEmissionModel(
                emission_probabilities=init_emission,
                state_shape=(1,),
                observation_shape=(1,),
                observation_id="bw-discrete-emission",
            ),
            model_id="finance-baum-welch-discrete",
        ),
        sequence,
        initial_time=jnp.asarray(0.0, dtype=jnp.float64),
        problem_id=f"bw-discrete:{data_id}",
    )
    one_hot = (
        jax.nn.one_hot(obs, num_categories, dtype=jnp.float64)
        * mask.astype(jnp.float64)[:, None]
    )
    emis_smooth = definition.emission_smoothing

    def m_step_discrete(smoothed: Array, _: Array) -> Array:
        emission_counts = ein.contract("tk,tv->kv", smoothed, one_hot)
        return _normalize_rows(emission_counts, emis_smooth)

    (
        iterations,
        final_pi,
        final_q,
        final_emis,
        em_ll,
        converged,
        ok,
        monotonic,
        history,
    ) = _run_baum_welch_em(
        init_pi,
        init_q,
        init_emission,
        definition,
        lambda emis: _discrete_log_emissions(obs, mask, emis),
        m_step_discrete,
    )
    final_problem = eqx.tree_at(
        lambda p: (
            p.model.prior.probabilities,
            p.model.transition.generator.matrix,
            p.model.observation.emission_probabilities,
        ),
        template,
        (final_pi, final_q, final_emis),
    )
    return _finalize_baum_welch_fit(
        final_problem,
        final_pi=final_pi,
        final_q=final_q,
        emission_means=None,
        emission_covariances=None,
        emission_probabilities=final_emis,
        em_ll=em_ll,
        iterations=iterations,
        converged=converged,
        ok=ok,
        monotonic=monotonic,
        history=history,
        input_valid=input_valid,
        route="baum-welch-discrete-em",
        data_id=data_id,
        definition=definition,
        law=law,
    )


@checked
def fit_baum_welch_regime_model(
    observations: ArrayLike,
    data_id: str,
    definition: BaumWelchDefinition,
    law: PhysicalLaw,
    /,
    *,
    valid_mask: ArrayLike | None = None,
    initial_probabilities: ArrayLike | None = None,
    initial_transition_matrix: ArrayLike | None = None,
    initial_means: ArrayLike | None = None,
    initial_covariances: ArrayLike | None = None,
    initial_emission_probabilities: ArrayLike | None = None,
) -> BaumWelchFit:
    """Estimate finite-state Gaussian or discrete HMM parameters by pure-JAX Baum–Welch EM."""
    resolved_data = _nonempty_token(data_id, "data_id")
    init_pi = _initial_state_probs(definition.num_states, initial_probabilities)
    init_trans = _initial_transition_matrix(
        definition.num_states, initial_transition_matrix
    )
    match definition.emission_kind:
        case "gaussian":
            raw = jnp.asarray(observations, dtype=jnp.float64)
            if raw.ndim == 1:
                obs = raw[:, None]
            elif raw.ndim == 2:
                obs = raw
            else:
                raise ValueError(
                    "Gaussian HMM observations must have shape (T,) or (T, D)."
                )
            if obs.shape[0] < 2:
                raise ValueError("observations must contain at least two time steps.")
            mask = (
                jnp.ones((obs.shape[0],), dtype=jnp.bool_)
                if valid_mask is None
                else jnp.asarray(valid_mask, dtype=jnp.bool_)
            )
            if mask.shape != (obs.shape[0],):
                raise ValueError("valid_mask must align with the time axis.")
            obs = jnp.where(mask[:, None], obs, jnp.asarray(0.0, dtype=jnp.float64))
            default_means, default_covs = _default_gaussian_emissions(
                obs, mask, definition.num_states, definition.covariance_floor
            )
            means = (
                default_means
                if initial_means is None
                else jnp.asarray(initial_means, dtype=jnp.float64)
            )
            covs = (
                default_covs
                if initial_covariances is None
                else jnp.asarray(initial_covariances, dtype=jnp.float64)
            )
            if means.shape != (definition.num_states, obs.shape[1]):
                raise ValueError("initial_means must have shape (K, D).")
            if covs.shape != (definition.num_states, obs.shape[1], obs.shape[1]):
                raise ValueError("initial_covariances must have shape (K, D, D).")
            return _run_baum_welch_gaussian(
                obs,
                mask,
                definition,
                resolved_data,
                law,
                init_pi,
                init_trans,
                means,
                covs,
            )
        case "discrete":
            raw_disc = jnp.asarray(observations)
            if not jnp.issubdtype(raw_disc.dtype, jnp.integer):
                raise TypeError("Discrete HMM observations must have an integer dtype.")
            obs_int = raw_disc.reshape((-1,)).astype(jnp.int32)
            if obs_int.shape[0] < 2:
                raise ValueError("observations must contain at least two time steps.")
            num_cat = definition.num_categories
            if num_cat is None:
                raise ValueError("num_categories is required for discrete emissions.")
            mask = (
                jnp.ones((obs_int.shape[0],), dtype=jnp.bool_)
                if valid_mask is None
                else jnp.asarray(valid_mask, dtype=jnp.bool_)
            )
            if mask.shape != (obs_int.shape[0],):
                raise ValueError("valid_mask must align with the time axis.")
            in_range_mask = (obs_int >= jnp.int32(0)) & (obs_int < jnp.int32(num_cat))
            input_valid = jnp.all((~mask) | in_range_mask)
            obs_safe = jnp.where(mask & in_range_mask, obs_int, jnp.int32(0))
            emis = (
                _default_discrete_emissions(definition.num_states, num_cat)
                if initial_emission_probabilities is None
                else _normalize_rows(
                    jnp.asarray(initial_emission_probabilities, dtype=jnp.float64), 0.0
                )
            )
            if emis.shape != (definition.num_states, num_cat):
                raise ValueError(
                    "initial_emission_probabilities must have shape (K, num_categories)."
                )
            return _run_baum_welch_discrete(
                obs_safe,
                mask,
                definition,
                resolved_data,
                law,
                init_pi,
                init_trans,
                emis,
                input_valid,
            )
        case _:
            assert_never(definition.emission_kind)


@final
class IMMRegimeDefinition(StrictModule):
    """Switching-LDS Interacting Multiple Model (IMM) regime filter specification."""

    models: tuple[KinematicModeSpec, ...] = eqx.field(static=True)
    transition_matrix: Array
    observation_matrix: Array
    observation_covariance: Array
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        models: Sequence[KinematicModeSpec] = (
            KinematicModeSpec("cv", process_noise_std=0.15),
            KinematicModeSpec("ca", process_noise_std=0.6),
            KinematicModeSpec("ctrv", process_noise_std=0.3, turn_rate_noise_std=0.2),
        ),
        transition_matrix: ArrayLike | None = None,
        observation_matrix: ArrayLike | None = None,
        observation_covariance: ArrayLike | None = None,
    ) -> None:
        plan = IMMFilterPlan(
            models=models,
            transition_matrix=transition_matrix,
            observation_matrix=observation_matrix,
            observation_covariance=observation_covariance,
        )
        self.models = plan.models
        self.transition_matrix = plan.transition_matrix
        self.observation_matrix = plan.observation_matrix
        self.observation_covariance = plan.observation_covariance
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-imm-regime-definition",
                "plan_id": plan.plan_id,
            }
        )


@final
class IMMRegimeResult(StrictModule):
    """Switching-LDS IMM regime filter output with mode probabilities and likelihood."""

    imm_result: IMMFilterResult
    combined_means: Array
    combined_covariances: Array
    mode_probabilities: Array
    log_likelihoods: Array
    total_log_likelihood: Array
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@checked
def run_imm_regime_filter(
    measurements: ArrayLike,
    dt: ArrayLike,
    data_id: str,
    definition: IMMRegimeDefinition,
    law: PhysicalLaw,
    /,
    *,
    initial_mean: ArrayLike | None = None,
    initial_covariance: ArrayLike | None = None,
    initial_mode_probabilities: ArrayLike | None = None,
) -> IMMRegimeResult:
    """Filter multi-regime switching linear-Gaussian/nonlinear dynamics via native IMMFilterPlan."""
    resolved_data = _nonempty_token(data_id, "data_id")
    meas = jnp.asarray(measurements, dtype=jnp.float64)
    if meas.ndim == 1:
        meas = meas[:, None]
    if meas.ndim != 2 or meas.shape[0] < 1:
        raise ValueError("measurements must have shape (steps, obs_dim).")
    plan = IMMFilterPlan(
        models=definition.models,
        transition_matrix=definition.transition_matrix,
        observation_matrix=definition.observation_matrix,
        observation_covariance=definition.observation_covariance,
    )
    mean0 = (
        jnp.zeros((IMM_STATE_DIM,), dtype=jnp.float64)
        if initial_mean is None
        else jnp.asarray(initial_mean, dtype=jnp.float64)
    )
    cov0 = (
        jnp.eye(IMM_STATE_DIM, dtype=jnp.float64)
        if initial_covariance is None
        else jnp.asarray(initial_covariance, dtype=jnp.float64)
    )
    state0 = plan.initialize(
        mean0, cov0, initial_mode_probabilities=initial_mode_probabilities
    )
    imm_res = plan.filter(state0, meas, dt)
    total_ll = jnp.sum(imm_res.log_likelihoods)
    valid = imm_res.successful & jnp.all(jnp.isfinite(imm_res.log_likelihoods))
    return IMMRegimeResult(
        imm_result=imm_res,
        combined_means=imm_res.combined_means,
        combined_covariances=imm_res.combined_covariances,
        mode_probabilities=imm_res.mode_probabilities,
        log_likelihoods=imm_res.log_likelihoods,
        total_log_likelihood=total_ll,
        valid=valid,
        evidence=_latent_evidence(
            resolved_data, definition.definition_id, "imm-switching-lds"
        ),
        data_id=resolved_data,
        definition_id=definition.definition_id,
        law_id=law.law_id,
    )


# ---------------------------------------------------------------------------
# 4. Amortized Variational Financial Filter
# ---------------------------------------------------------------------------


@final
class AmortizedFilterDefinition(StrictModule):
    """Declared observation-conditioned amortized Gaussian-Markov filter specification."""

    model_id: str = eqx.field(static=True)
    hidden_size: int = eqx.field(static=True)
    scale_floor: float = eqx.field(static=True)
    num_steps: int = eqx.field(static=True)
    samples_per_step: int = eqx.field(static=True)
    learning_rate: float = eqx.field(static=True)
    num_posterior_samples: int = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    def __init__(
        self,
        model_id: str,
        /,
        *,
        hidden_size: int = 32,
        scale_floor: float = 1.0e-5,
        num_steps: int = 64,
        samples_per_step: int = 8,
        learning_rate: float = 5.0e-3,
        num_posterior_samples: int = 64,
    ) -> None:
        resolved_model = _nonempty_token(model_id, "model_id")
        hidden = _positive_int(hidden_size, "hidden_size")
        floor = _positive_float(scale_floor, "scale_floor")
        steps = _positive_int(num_steps, "num_steps")
        elbo_samples = _positive_int(samples_per_step, "samples_per_step")
        lr = _positive_float(learning_rate, "learning_rate")
        post_samples = _positive_int(num_posterior_samples, "num_posterior_samples")
        self.model_id = resolved_model
        self.hidden_size = hidden
        self.scale_floor = floor
        self.num_steps = steps
        self.samples_per_step = elbo_samples
        self.learning_rate = lr
        self.num_posterior_samples = post_samples
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-amortized-filter-definition",
                "model_id": resolved_model,
                "hidden_size": hidden,
                "scale_floor": floor,
                "num_steps": steps,
                "samples_per_step": elbo_samples,
                "learning_rate": lr,
                "num_posterior_samples": post_samples,
            }
        )


@final
class AmortizedFilterFit(StrictModule):
    """Fitted amortized Gaussian-Markov encoder and latent-path posterior summary."""

    variational_result: AmortizedStateSpaceVariationalResult
    encoder: AmortizedGaussianMarkovEncoder
    posterior_mean: Array
    posterior_std: Array
    elbo_estimate: Array
    valid: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@checked
def fit_amortized_financial_filter(
    problem: StateSpaceProblem,
    data_id: str,
    definition: AmortizedFilterDefinition,
    law: PhysicalLaw,
    /,
    *,
    key: PRNGKey,
    encoder: AmortizedGaussianMarkovEncoder | None = None,
) -> AmortizedFilterFit:
    """Fit a reusable amortized Gaussian-Markov filter encoder on a state-space problem."""
    resolved_data = _nonempty_token(data_id, "data_id")
    if problem.model.model_id != definition.model_id:
        raise ValueError(
            "problem model does not match AmortizedFilterDefinition.model_id."
        )
    config = AmortizedStateSpaceVariationalConfig(
        optimization=VariationalConfig(
            num_steps=definition.num_steps,
            samples_per_step=definition.samples_per_step,
            learning_rate=definition.learning_rate,
            record_every=max(1, definition.num_steps // 8),
        ),
        hidden_size=definition.hidden_size,
        scale_floor=definition.scale_floor,
    )
    family = (
        None
        if encoder is None
        else AmortizedGaussianMarkovFamily(
            encoder, problem, scale_floor=definition.scale_floor
        )
    )
    fitted = fit_amortized_state_space_variational(
        problem,
        key=key,
        family=family,
        config=config,
        num_samples=definition.num_posterior_samples,
    )
    posterior_mean = jnp.mean(fitted.states, axis=0)
    posterior_std = jnp.std(fitted.states, axis=0)
    elbo_est = jnp.mean(fitted.log_model - fitted.log_variational)
    valid = (
        jnp.all(fitted.diagnostics.finite)
        & jnp.isfinite(elbo_est)
        & jnp.all(jnp.isfinite(posterior_mean))
    )
    return AmortizedFilterFit(
        variational_result=fitted,
        encoder=fitted.family.encoder,
        posterior_mean=posterior_mean,
        posterior_std=posterior_std,
        elbo_estimate=elbo_est,
        valid=valid,
        evidence=_latent_evidence(
            resolved_data, definition.definition_id, "amortized-gaussian-markov-vi"
        ),
        data_id=resolved_data,
        definition_id=definition.definition_id,
        law_id=law.law_id,
    )


# ---------------------------------------------------------------------------
# 5. O(T) State-Space Gaussian Process Curve Inference
# ---------------------------------------------------------------------------


@final
class StateSpaceGPCurveDefinition(StrictModule):
    """Declared O(T) Markov state-space GP curve estimation route."""

    temporal_kernel: AbstractPositiveDefiniteKernel
    noise_scale: float = eqx.field(static=True)
    temporal_method: StateSpaceGPTemporalMethod = eqx.field(static=True)
    covariance_form: StateSpaceGPCovarianceForm = eqx.field(static=True)
    max_observations_per_time: int = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        temporal_kernel: AbstractPositiveDefiniteKernel,
        /,
        *,
        noise_scale: float = 1.0e-2,
        temporal_method: StateSpaceGPTemporalMethod = "sequential",
        covariance_form: StateSpaceGPCovarianceForm = "square_root",
        max_observations_per_time: int = 8,
    ) -> None:
        noise = _nonnegative_float(noise_scale, "noise_scale")
        t_method = parse(temporal_method, StateSpaceGPTemporalMethod, "temporal_method")
        c_form = parse(covariance_form, StateSpaceGPCovarianceForm, "covariance_form")
        max_obs = _positive_int(max_observations_per_time, "max_observations_per_time")
        if t_method == "parallel" and c_form == "square_root":
            raise ValueError(
                "Parallel square-root state-space GP filtering is unsupported."
            )
        self.temporal_kernel = temporal_kernel
        self.noise_scale = noise
        self.temporal_method = t_method
        self.covariance_form = c_form
        self.max_observations_per_time = max_obs
        self.definition_id = canonical_fingerprint(
            {
                "kind": "finance-state-space-gp-curve-definition",
                "kernel_id": temporal_kernel.kernel_id,
                "kernel_content": array_tree_fingerprint(temporal_kernel),
                "noise_scale": noise,
                "temporal_method": t_method,
                "covariance_form": c_form,
                "max_observations_per_time": max_obs,
            }
        )


@final
class StateSpaceGPCurveFit(StrictModule):
    """Exact O(T) state-space GP posterior curve with marginal likelihood evidence."""

    plan: StateSpaceGaussianProcessPlan
    gp_result: StateSpaceGaussianProcessResult
    query_times: Array
    posterior_mean: Array
    posterior_variance: Array
    log_marginal_likelihood: Array
    valid: Array
    status: Array
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    data_id: str = eqx.field(static=True)
    definition_id: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)


@checked
def fit_state_space_gp_curve(
    train_times: ArrayLike,
    train_values: ArrayLike,
    query_times: ArrayLike,
    data_id: str,
    definition: StateSpaceGPCurveDefinition,
    law: PhysicalLaw,
    /,
    *,
    train_mask: ArrayLike | None = None,
    noise_scale: ArrayLike | None = None,
    train_time_derivative_order: ArrayLike | None = None,
    query_time_derivative_order: ArrayLike | None = None,
) -> StateSpaceGPCurveFit:
    """Fit an O(T) Markov state-space GP curve (e.g., term structure or latent factor)."""
    resolved_data = _nonempty_token(data_id, "data_id")
    design = StateSpaceGaussianProcessDesign(
        train_times,
        query_times,
        train_mask=train_mask,
        train_time_derivative_order=train_time_derivative_order,
        query_time_derivative_order=query_time_derivative_order,
    )
    plan = compile_state_space_kernel(
        definition.temporal_kernel,
        design,
        max_observations_per_time=definition.max_observations_per_time,
    )
    resolved_noise = definition.noise_scale if noise_scale is None else noise_scale
    result = fit_state_space_gaussian_process(
        plan,
        train_values,
        noise_scale=resolved_noise,
        temporal_method=definition.temporal_method,
        covariance_form=definition.covariance_form,
    )
    return StateSpaceGPCurveFit(
        plan=plan,
        gp_result=result,
        query_times=result.posterior_times,
        posterior_mean=result.posterior_mean,
        posterior_variance=result.posterior_variance,
        log_marginal_likelihood=result.log_marginal_likelihood,
        valid=result.valid,
        status=result.status,
        evidence=_latent_evidence(
            resolved_data,
            definition.definition_id,
            f"state-space-gp:{definition.temporal_method}:{definition.covariance_form}",
        ),
        data_id=resolved_data,
        definition_id=definition.definition_id,
        law_id=law.law_id,
    )


__all__ = [
    "AmortizedFilterDefinition",
    "AmortizedFilterFit",
    "BaumWelchDefinition",
    "BaumWelchFit",
    "HMMEmissionKind",
    "IMMRegimeDefinition",
    "IMMRegimeResult",
    "NonlinearSVDefinition",
    "NonlinearSVFit",
    "NonlinearSVMethod",
    "SINGDynamicsDefinition",
    "SINGDynamicsFit",
    "StateSpaceGPCovarianceForm",
    "StateSpaceGPCurveDefinition",
    "StateSpaceGPCurveFit",
    "StateSpaceGPTemporalMethod",
    "build_sing_gp_drift",
    "fit_amortized_financial_filter",
    "fit_baum_welch_regime_model",
    "fit_nonlinear_stochastic_volatility",
    "fit_sing_stochastic_dynamics",
    "fit_state_space_gp_curve",
    "run_imm_regime_filter",
]
