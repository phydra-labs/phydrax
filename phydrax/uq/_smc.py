#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Portions adapted and modified from BlackJAX 1.7.1, Apache License 2.0.
# Copyright 2020- The Blackjax Authors.
#

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.scipy.special import logsumexp

from phydrax.typing import PRNGKey, PyTree

from .._fingerprint import array_tree_fingerprint
from .._frozendict import frozendict
from .._sampling._hamiltonian_primitives import (
    build_hmc_kernel,
    EuclideanMetric,
    gaussian_euclidean_metric,
    hmc_init,
    HMCInfo,
)
from .._strict import StrictModule
from ..integration import WeightedSampleTarget
from ..typing import parse
from ._checkpoint import (
    checkpoint_compatibility,
    CheckpointCorruptionError,
    pack_array_tree,
    read_checkpoint_archive,
    unpack_array_tree,
    write_checkpoint_archive,
)
from ._particle import resample_indices
from ._posterior import PosteriorProblem
from ._posterior_predictive import (
    predict_from_position_samples,
    sample_observations_from_position_samples,
)
from ._predictive import PredictiveField


ResamplingMethod: TypeAlias = Literal["systematic", "stratified"]


class TemperedSMCState(NamedTuple):
    """Canonical particle ensemble, normalized weights, and temperature."""

    particles: PyTree[Array]
    weights: Array
    tempering_param: Array


class SMCInfo(NamedTuple):
    """Transition diagnostics for one adaptive tempered SMC stage."""

    ancestors: Array
    log_likelihood_increment: Array
    valid_weights: Array
    update_info: HMCInfo


def _init_tempered_smc(particles: PyTree[Array]) -> TemperedSMCState:
    first_leaf = jnp.asarray(jax.tree_util.tree_leaves(particles)[0])
    num_particles = first_leaf.shape[0]
    dtype = (
        first_leaf.dtype
        if jnp.issubdtype(first_leaf.dtype, jnp.floating)
        else jnp.dtype(jnp.float64)
    )
    weights = jnp.full((num_particles,), 1.0 / num_particles, dtype=dtype)
    return TemperedSMCState(
        particles=particles,
        weights=weights,
        tempering_param=jnp.asarray(0.0, dtype=dtype),
    )


def _resample_weights(
    key: PRNGKey,
    weights: Array,
    method: ResamplingMethod,
) -> Array:
    log_weights = jnp.where(
        weights > 0.0,
        jnp.log(jnp.maximum(weights, jnp.finfo(weights.dtype).tiny)),
        jnp.asarray(-jnp.inf, dtype=weights.dtype),
    )
    indices = resample_indices(
        key,
        log_weights,
        method=method,
        decision_dtype=weights.dtype,
    )
    return jnp.clip(indices, 0, weights.shape[0] - 1)


def _log_ess(log_weights: Array) -> Array:
    return 2.0 * logsumexp(log_weights) - logsumexp(2.0 * log_weights)


def _dichotomy_solver(
    objective: Callable[[Array], Array],
    min_delta: Array,
    max_delta: Array,
    *,
    eps: float = 1e-4,
    max_iter: int = 100,
) -> Array:
    dtype = max_delta.dtype
    eps_arr = jnp.asarray(eps, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    f_min = objective(min_delta)
    f_max = objective(max_delta)

    def cond(carry: tuple[Array, Array, Array, Array, Array]) -> Array:
        iteration, _, _, f_a, f_b = carry
        return (iteration < max_iter) & ((f_a - f_b) > eps_arr)

    def body(
        carry: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        iteration, a, b, f_a, f_b = carry
        mid = half * (a + b)
        f_mid = objective(mid)
        next_a, next_b, next_f_a, next_f_b = jax.lax.cond(
            f_mid < 0.0,
            lambda _: (a, mid, f_a, f_mid),
            lambda _: (mid, b, f_mid, f_b),
            operand=None,
        )
        return (
            iteration + jnp.asarray(1, dtype=jnp.int32),
            next_a,
            next_b,
            next_f_a,
            next_f_b,
        )

    def solve_interior(_unused: None) -> Array:
        _, root_a, _, _, _ = jax.lax.while_loop(
            cond,
            body,
            (jnp.asarray(0, dtype=jnp.int32), min_delta, max_delta, f_min, f_max),
        )
        return root_a

    return jax.lax.cond(
        f_max >= 0.0,
        lambda _: max_delta,
        lambda _: jax.lax.cond(
            (f_min > 0.0) & ~jnp.isnan(f_max),
            solve_interior,
            lambda _: jnp.asarray(jnp.nan, dtype=dtype),
            operand=None,
        ),
        operand=None,
    )


def _map_particles(fn: Callable[[Any], Any], batch_size: int) -> Callable[[Any], Any]:
    if batch_size > 0:
        return lambda xs: jax.lax.map(fn, xs, batch_size=batch_size)
    return jax.vmap(fn)


def _map_particle_pair(
    fn: Callable[[PRNGKey, PyTree[Array]], Any], batch_size: int
) -> Callable[[Array, PyTree[Array]], Any]:
    if batch_size > 0:
        return lambda keys, particles: jax.lax.map(
            lambda pair: fn(pair[0], pair[1]),
            (keys, particles),
            batch_size=batch_size,
        )
    return jax.vmap(fn)


def _build_adaptive_tempered_smc_kernel(
    logprior_fn: Callable[[PyTree[Any]], Array],
    loglikelihood_fn: Callable[[PyTree[Any]], Array],
    *,
    resampling_method: ResamplingMethod,
    target_ess: float,
    num_mcmc_steps: int,
    step_size: Array,
    metric: EuclideanMetric,
    num_integration_steps: int,
    batch_size: int,
) -> Callable[[PRNGKey, TemperedSMCState], tuple[TemperedSMCState, SMCInfo]]:
    hmc_step = build_hmc_kernel()
    batched_loglikelihood = _map_particles(loglikelihood_fn, batch_size)
    target_ess_fraction = float(target_ess)
    mcmc_steps = int(num_mcmc_steps)
    integration_steps = int(num_integration_steps)

    def kernel(
        step_key: PRNGKey,
        state: TemperedSMCState,
    ) -> tuple[TemperedSMCState, SMCInfo]:
        dtype = state.tempering_param.dtype
        one = jnp.asarray(1.0, dtype=dtype)
        max_delta = one - state.tempering_param
        num_particles = state.weights.shape[0]

        updating_key, resampling_key = jr.split(step_key, 2)
        ancestors = _resample_weights(resampling_key, state.weights, resampling_method)
        resampled_particles = jax.tree_util.tree_map(
            lambda leaf: leaf[ancestors],
            state.particles,
        )

        def tempered_logposterior(position: PyTree[Any]) -> Array:
            logprior = logprior_fn(position)
            return jax.lax.cond(
                state.tempering_param == 0.0,
                lambda: logprior,
                lambda: logprior + state.tempering_param * loglikelihood_fn(position),
            )

        def rejuvenate_one(
            particle_key: PRNGKey, position: PyTree[Array]
        ) -> tuple[PyTree[Array], HMCInfo]:
            hmc_state = hmc_init(position, tempered_logposterior)
            step_keys = jr.split(particle_key, mcmc_steps)

            def body(carry: Any, transition_key: PRNGKey) -> tuple[Any, HMCInfo]:
                return hmc_step(
                    transition_key,
                    carry,
                    tempered_logposterior,
                    step_size,
                    metric,
                    integration_steps,
                )

            final_state, info = jax.lax.scan(body, hmc_state, step_keys)
            return final_state.position, info

        particle_keys = jr.split(updating_key, num_particles)
        rejuvenated_particles, update_info = _map_particle_pair(
            rejuvenate_one, batch_size
        )(particle_keys, resampled_particles)

        loglik = batched_loglikelihood(rejuvenated_particles)
        max_loglik = jnp.max(loglik)
        valid_weights = jnp.isfinite(max_loglik)
        # Fit the ESS schedule on the same unweighted ensemble we will reweight.
        # Center first to keep the ESS and normalized weights shift invariant.
        centered_loglik = loglik - max_loglik
        target_log_ess = jnp.log(
            jnp.asarray(num_particles * target_ess_fraction, dtype=dtype)
        )

        def incremental_log_weights(delta_candidate: Array) -> Array:
            return jnp.where(
                delta_candidate == 0.0, 0.0, delta_candidate * centered_loglik
            )

        def ess_gap(delta_candidate: Array) -> Array:
            return (
                _log_ess(incremental_log_weights(delta_candidate)).astype(dtype)
                - target_log_ess
            )

        delta = _dichotomy_solver(ess_gap, jnp.zeros_like(max_delta), max_delta)
        next_log_weights = incremental_log_weights(delta)
        logsum_weights = logsumexp(next_log_weights)
        log_evidence_increment = (
            delta * max_loglik
            + logsum_weights
            - jnp.log(jnp.asarray(num_particles, dtype=logsum_weights.dtype))
        )
        next_weights = jnp.exp(next_log_weights - logsum_weights)
        next_state = TemperedSMCState(
            particles=rejuvenated_particles,
            weights=next_weights.astype(state.weights.dtype),
            tempering_param=state.tempering_param + delta,
        )
        return next_state, SMCInfo(
            ancestors=ancestors,
            log_likelihood_increment=log_evidence_increment,
            valid_weights=valid_weights & jnp.isfinite(log_evidence_increment),
            update_info=update_info,
        )

    return jax.jit(kernel)


class TemperedSMCResult(StrictModule):
    """Adaptive likelihood-tempering particles and degeneracy diagnostics."""

    problem: PosteriorProblem
    state: Any
    samples: PyTree[Array]
    unconstrained_samples: PyTree[Array]
    final_weights: Array
    temperatures: Array
    effective_sample_sizes: Array
    acceptance_rates: Array
    divergence_rates: Array
    log_evidence: Array
    root_key: Array
    duration_seconds: float = eqx.field(static=True)
    sample_memory_bytes: int = eqx.field(static=True)
    num_unique_initial_particles: int = eqx.field(static=True)
    resampling_method: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        problem: PosteriorProblem,
        state: Any,
        samples: PyTree[Array],
        unconstrained_samples: PyTree[Array],
        final_weights: Array,
        temperatures: Array,
        effective_sample_sizes: Array,
        acceptance_rates: Array,
        divergence_rates: Array,
        log_evidence: Array,
        root_key: Array,
        duration_seconds: float,
        num_unique_initial_particles: int,
        resampling_method: ResamplingMethod,
    ) -> None:
        self.problem = problem
        self.state = state
        self.samples = samples
        self.unconstrained_samples = unconstrained_samples
        self.final_weights = jnp.asarray(final_weights)
        self.temperatures = jnp.asarray(temperatures)
        self.effective_sample_sizes = jnp.asarray(effective_sample_sizes)
        self.acceptance_rates = jnp.asarray(acceptance_rates)
        self.divergence_rates = jnp.asarray(divergence_rates)
        self.log_evidence = jnp.asarray(log_evidence)
        self.root_key = jnp.asarray(root_key)
        self.duration_seconds = float(duration_seconds)
        self.sample_memory_bytes = _tree_nbytes(samples) + _tree_nbytes(
            unconstrained_samples
        )
        self.num_unique_initial_particles = int(num_unique_initial_particles)
        self.resampling_method = str(resampling_method)

    @property
    def num_particles(self) -> int:
        return self.final_weights.shape[0]

    @property
    def num_tempering_steps(self) -> int:
        return self.temperatures.shape[0] - 1

    def posterior_measure(self) -> WeightedSampleTarget:
        """Expose final dependent particles as a normalized weighted measure."""
        log_weights = jnp.where(
            self.final_weights > 0.0,
            jnp.log(self.final_weights),
            -jnp.inf,
        )
        return WeightedSampleTarget(
            self.samples,
            log_weights,
            normalized=True,
            independent=False,
            sample_axes=0,
            provenance=f"tempered-smc:{self.resampling_method}",
        )

    def predict(
        self,
        *args: Any,
        batch_size: int | None = None,
        valid_policy: Literal["record", "raise"] = "record",
        **kwargs: Any,
    ) -> PredictiveField | frozendict[str, PredictiveField]:
        """Evaluate latent predictions while retaining the particle dimension."""
        return predict_from_position_samples(
            self.problem,
            self.unconstrained_samples,
            *args,
            sample_dims=("__phydra_uq_particle",),
            sample_sources=("epistemic",),
            batch_size=batch_size,
            valid_policy=valid_policy,
            **kwargs,
        )

    def predict_observations(
        self,
        key: Array,
        /,
        *args: Any,
        num_observation_samples: int = 1,
        batch_size: int | None = None,
        valid_policy: Literal["record", "raise"] = "record",
        observation_dim: str = "__phydra_uq_observation",
        **kwargs: Any,
    ) -> PredictiveField | frozendict[str, PredictiveField]:
        """Draw conditional measurements for every posterior particle."""
        return sample_observations_from_position_samples(
            self.problem,
            key,
            self.unconstrained_samples,
            *args,
            sample_dims=("__phydra_uq_particle",),
            sample_sources=("epistemic",),
            num_observation_samples=num_observation_samples,
            batch_size=batch_size,
            valid_policy=valid_policy,
            observation_dim=observation_dim,
            **kwargs,
        )


def sample_tempered_smc(
    problem: PosteriorProblem,
    /,
    *,
    key: Array,
    num_particles: int = 1_000,
    prior_position_sampler: Callable[[Array, int], PyTree[Array]] | None = None,
    target_ess: float = 0.8,
    num_mcmc_steps: int = 10,
    step_size: float = 0.1,
    num_integration_steps: int = 10,
    inverse_mass_matrix: Array | None = None,
    max_tempering_steps: int = 100,
    resampling_method: ResamplingMethod = "systematic",
    batch_size: int = 0,
    checkpoint_path: str | Path | None = None,
    checkpoint_id: str | None = None,
    resume_from: str | Path | None = None,
) -> TemperedSMCResult:
    """Run adaptive tempered SMC with resumable HMC rejuvenation stages."""
    if not isinstance(problem, PosteriorProblem):
        raise TypeError("problem must be a PosteriorProblem.")
    particles_count = int(num_particles)
    mcmc_steps = int(num_mcmc_steps)
    integration_steps = int(num_integration_steps)
    tempering_steps = int(max_tempering_steps)
    sequential_batch = int(batch_size)
    if particles_count < 2:
        raise ValueError("num_particles must be at least two.")
    if mcmc_steps <= 0 or integration_steps <= 0 or tempering_steps <= 0:
        raise ValueError(
            "num_mcmc_steps, num_integration_steps, and max_tempering_steps must be positive."
        )
    if not 0.0 < float(target_ess) < 1.0:
        raise ValueError("target_ess must lie strictly between zero and one.")
    if not jnp.isfinite(step_size) or float(step_size) <= 0.0:
        raise ValueError("step_size must be finite and positive.")
    if sequential_batch < 0:
        raise ValueError("batch_size must be non-negative.")
    resampling_method = parse(resampling_method, ResamplingMethod, "resampling_method")
    if prior_position_sampler is not None and not callable(prior_position_sampler):
        raise TypeError("prior_position_sampler must be callable or None.")

    destination = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else (Path(resume_from) if resume_from is not None else None)
    )
    if destination is not None and (checkpoint_id is None or not str(checkpoint_id)):
        raise ValueError("checkpoint_id is required for tempered SMC checkpointing.")

    dimension = sum(
        jnp.asarray(leaf).size
        for leaf in jax.tree_util.tree_leaves(problem.initial_position)
    )
    if inverse_mass_matrix is None:
        mass_matrix = jnp.ones(dimension, dtype=jnp.float64)
    else:
        mass_matrix = jnp.asarray(inverse_mass_matrix)
        if jnp.iscomplexobj(mass_matrix):
            raise TypeError("inverse_mass_matrix must be real.")
        mass_matrix = mass_matrix.astype(jnp.float64)
        if mass_matrix.shape not in ((dimension,), (dimension, dimension)):
            raise ValueError(
                "inverse_mass_matrix must have shape (dimension,) or (dimension, dimension)."
            )
        if not bool(jnp.all(jnp.isfinite(mass_matrix))):
            raise ValueError("inverse_mass_matrix must be finite.")
        if mass_matrix.ndim == 1:
            if bool(jnp.any(mass_matrix <= 0.0)):
                raise ValueError("inverse_mass_matrix must be strictly positive.")
        else:
            if not bool(jnp.allclose(mass_matrix, mass_matrix.T)):
                raise ValueError("Dense inverse_mass_matrix must be symmetric.")
            mass_matrix = 0.5 * (mass_matrix + mass_matrix.T)
            if not bool(jnp.all(jnp.isfinite(jnp.linalg.cholesky(mass_matrix)))):
                raise ValueError("Dense inverse_mass_matrix must be positive definite.")

    root_key = jnp.asarray(key)
    prior_key, transition_key, final_resampling_key = jr.split(root_key, 3)
    settings = {
        "tempering_scheme": "rejuvenated-ensemble-ess",
        "num_particles": particles_count,
        "target_ess": float(target_ess),
        "num_mcmc_steps": mcmc_steps,
        "step_size": float(step_size),
        "num_integration_steps": integration_steps,
        "inverse_mass_matrix": array_tree_fingerprint(mass_matrix),
        "resampling_method": resampling_method,
        "batch_size": sequential_batch,
        "custom_prior_position_sampler": prior_position_sampler is not None,
        "root_key": [int(value) for value in jr.key_data(root_key).reshape(-1)],
    }
    compatibility = (
        checkpoint_compatibility(
            problem,
            checkpoint_id=str(checkpoint_id),
            settings=settings,
        )
        if destination is not None
        else None
    )
    kernel = _build_adaptive_tempered_smc_kernel(
        problem.parameter_space.unconstrained_log_prior,
        lambda position: problem.log_likelihood(
            problem.parameter_space.constrain(position)
        ),
        resampling_method=resampling_method,
        target_ess=float(target_ess),
        num_mcmc_steps=mcmc_steps,
        step_size=jnp.asarray(step_size, dtype=jnp.float64),
        metric=gaussian_euclidean_metric(mass_matrix),
        num_integration_steps=integration_steps,
        batch_size=sequential_batch,
    )
    started = time.perf_counter()

    progress = _prepare_tempered_smc_run(
        resume_from,
        destination,
        compatibility,
        started,
        problem,
        prior_key,
        particles_count,
        prior_position_sampler,
        tempering_steps,
    )
    _advance_tempering(
        progress,
        kernel,
        transition_key,
        tempering_steps,
        destination,
        compatibility,
        started,
    )

    if float(progress.state.tempering_param) < 1.0:
        raise RuntimeError(
            f"Tempered SMC did not reach unit temperature within {tempering_steps} steps."
        )
    final_indices = _resample_weights(
        final_resampling_key,
        progress.state.weights,
        resampling_method,
    )
    unconstrained_samples = jax.tree_util.tree_map(
        lambda value: value[final_indices],
        progress.state.particles,
    )
    samples = problem.parameter_space.constrain(unconstrained_samples)
    lineage = progress.lineage[final_indices]
    jax.block_until_ready(jax.tree_util.tree_leaves(samples)[0])
    duration = progress.previous_duration + time.perf_counter() - started
    return TemperedSMCResult(
        problem=problem,
        state=progress.state,
        samples=samples,
        unconstrained_samples=unconstrained_samples,
        final_weights=jnp.full_like(progress.state.weights, 1.0 / particles_count),
        temperatures=progress.temperatures,
        effective_sample_sizes=progress.effective_sample_sizes,
        acceptance_rates=progress.acceptance_rates,
        divergence_rates=progress.divergence_rates,
        log_evidence=jnp.sum(progress.log_evidence_terms),
        root_key=root_key,
        duration_seconds=duration,
        num_unique_initial_particles=jnp.unique(lineage).size,
        resampling_method=resampling_method,
    )


@dataclass(slots=True)
class _TemperedSMCRunState:
    completed: int
    state: TemperedSMCState
    lineage: Array
    temperatures: Array
    effective_sample_sizes: Array
    acceptance_rates: Array
    divergence_rates: Array
    log_evidence_terms: Array
    previous_duration: float


def _prepare_tempered_smc_run(
    resume_from: str | Path | None,
    destination: Path | None,
    compatibility: Mapping[str, Any] | None,
    started: float,
    problem: PosteriorProblem,
    prior_key: Array,
    particles_count: int,
    prior_position_sampler: Callable[[Array, int], PyTree[Array]] | None,
    tempering_steps: int,
) -> _TemperedSMCRunState:
    if resume_from is None:
        if prior_position_sampler is None:
            initial_particles = problem.parameter_space.sample_prior(
                prior_key,
                num_samples=particles_count,
            )
        else:
            initial_particles = prior_position_sampler(prior_key, particles_count)
        _validate_particles(problem, initial_particles, particles_count)
        state = _init_tempered_smc(initial_particles)
        completed = 0
        temperatures = jnp.zeros((1,), dtype=state.tempering_param.dtype)
        effective_sample_sizes = jnp.asarray(
            [float(particles_count)], dtype=state.weights.dtype
        )
        acceptance_rates = jnp.empty((0,), dtype=state.weights.dtype)
        divergence_rates = jnp.empty((0,), dtype=state.weights.dtype)
        log_evidence_terms = jnp.empty((0,), dtype=state.weights.dtype)
        lineage = jnp.arange(particles_count, dtype=jnp.int32)
        previous_duration = 0.0
        progress = _TemperedSMCRunState(
            completed=completed,
            state=state,
            lineage=lineage,
            temperatures=temperatures,
            effective_sample_sizes=effective_sample_sizes,
            acceptance_rates=acceptance_rates,
            divergence_rates=divergence_rates,
            log_evidence_terms=log_evidence_terms,
            previous_duration=previous_duration,
        )
        _publish_tempered_smc_checkpoint(destination, compatibility, progress, started)
    else:
        if compatibility is None:
            raise RuntimeError("Tempered SMC resume compatibility was not initialized.")
        progress = _read_smc_checkpoint(
            Path(resume_from),
            compatibility=compatibility,
            problem=problem,
            particles_count=particles_count,
        )
        if progress.completed > tempering_steps:
            raise ValueError(
                "max_tempering_steps cannot be smaller than completed stages."
            )
    return progress


def _publish_tempered_smc_checkpoint(
    destination: Path | None,
    compatibility: Mapping[str, Any] | None,
    progress: _TemperedSMCRunState,
    started: float,
) -> None:
    if destination is not None and compatibility is not None:
        _write_smc_checkpoint(
            destination,
            compatibility=compatibility,
            completed=progress.completed,
            state=progress.state,
            lineage=progress.lineage,
            temperatures=progress.temperatures,
            effective_sample_sizes=progress.effective_sample_sizes,
            acceptance_rates=progress.acceptance_rates,
            divergence_rates=progress.divergence_rates,
            log_evidence_terms=progress.log_evidence_terms,
            duration_seconds=(progress.previous_duration + time.perf_counter() - started),
        )


def _advance_tempering(
    progress: _TemperedSMCRunState,
    kernel: Callable[[PRNGKey, TemperedSMCState], tuple[TemperedSMCState, SMCInfo]],
    transition_key: Array,
    tempering_steps: int,
    destination: Path | None,
    compatibility: Mapping[str, Any] | None,
    started: float,
) -> None:
    for step in range(progress.completed, tempering_steps):
        if float(progress.state.tempering_param) >= 1.0:
            break
        step_key = jr.fold_in(transition_key, step)
        next_state, info = kernel(step_key, progress.state)
        if not bool(info.valid_weights):
            raise FloatingPointError(
                "Tempered SMC requires finite likelihood mass and a finite evidence increment."
            )
        if not bool(next_state.tempering_param > progress.state.tempering_param):
            raise FloatingPointError(
                "Tempered SMC cannot increase temperature at the requested target_ess."
            )
        progress.state = next_state
        progress.temperatures = jnp.concatenate(
            (
                progress.temperatures,
                jnp.asarray(progress.state.tempering_param).reshape(1),
            )
        )
        progress.effective_sample_sizes = jnp.concatenate(
            (
                progress.effective_sample_sizes,
                (1.0 / jnp.sum(progress.state.weights**2)).reshape(1),
            )
        )
        progress.acceptance_rates = jnp.concatenate(
            (
                progress.acceptance_rates,
                jnp.mean(info.update_info.acceptance_rate).reshape(1),
            )
        )
        progress.divergence_rates = jnp.concatenate(
            (
                progress.divergence_rates,
                jnp.mean(
                    info.update_info.is_divergent.astype(progress.state.weights.dtype)
                ).reshape(1),
            )
        )
        progress.log_evidence_terms = jnp.concatenate(
            (
                progress.log_evidence_terms,
                jnp.asarray(info.log_likelihood_increment).reshape(1),
            )
        )
        progress.lineage = progress.lineage[info.ancestors]
        progress.completed = step + 1
        _publish_tempered_smc_checkpoint(destination, compatibility, progress, started)


def _write_smc_checkpoint(
    destination: Path,
    *,
    compatibility: Mapping[str, Any],
    completed: int,
    state: Any,
    lineage: Array,
    temperatures: Array,
    effective_sample_sizes: Array,
    acceptance_rates: Array,
    divergence_rates: Array,
    log_evidence_terms: Array,
    duration_seconds: float,
) -> None:
    arrays = {
        "lineage": lineage,
        "temperatures": temperatures,
        "effective_sample_sizes": effective_sample_sizes,
        "acceptance_rates": acceptance_rates,
        "divergence_rates": divergence_rates,
        "log_evidence_terms": log_evidence_terms,
    }
    checkpoint_state = {
        "completed_stages": int(completed),
        "duration_seconds": float(duration_seconds),
        "tempered_state_tree": pack_array_tree("tempered_state", state, arrays),
    }
    write_checkpoint_archive(
        destination,
        kind="tempered_smc",
        compatibility=compatibility,
        state=checkpoint_state,
        arrays=arrays,
    )


def _read_smc_checkpoint(
    source: Path,
    *,
    compatibility: Mapping[str, Any],
    problem: PosteriorProblem,
    particles_count: int,
) -> _TemperedSMCRunState:
    checkpoint_state, arrays = read_checkpoint_archive(
        source,
        kind="tempered_smc",
        compatibility=compatibility,
    )
    completed = int(checkpoint_state.get("completed_stages", -1))
    if completed < 0:
        raise CheckpointCorruptionError("Checkpoint completed stage count is invalid.")
    particle_template = jax.tree_util.tree_map(
        lambda value: jnp.empty(
            (particles_count, *value.shape),
            dtype=value.dtype,
        ),
        problem.initial_position,
    )
    state_template = _init_tempered_smc(particle_template)
    state = unpack_array_tree(
        checkpoint_state["tempered_state_tree"],
        arrays,
        state_template,
    )
    lineage = _smc_checkpoint_array(arrays, "lineage", shape=(particles_count,))
    temperatures = _smc_checkpoint_array(arrays, "temperatures", shape=(completed + 1,))
    effective_sample_sizes = _smc_checkpoint_array(
        arrays,
        "effective_sample_sizes",
        shape=(completed + 1,),
    )
    acceptance_rates = _smc_checkpoint_array(
        arrays, "acceptance_rates", shape=(completed,)
    )
    divergence_rates = _smc_checkpoint_array(
        arrays, "divergence_rates", shape=(completed,)
    )
    log_evidence_terms = _smc_checkpoint_array(
        arrays, "log_evidence_terms", shape=(completed,)
    )
    return _TemperedSMCRunState(
        completed,
        state,
        lineage,
        temperatures,
        effective_sample_sizes,
        acceptance_rates,
        divergence_rates,
        log_evidence_terms,
        float(checkpoint_state["duration_seconds"]),
    )


def _smc_checkpoint_array(
    arrays: Mapping[str, Array], name: str, *, shape: tuple[int, ...]
) -> Array:
    if name not in arrays:
        raise CheckpointCorruptionError(f"Checkpoint array {name!r} is missing.")
    value = jnp.asarray(arrays[name])
    if value.shape != shape:
        raise CheckpointCorruptionError(
            f"Checkpoint array {name!r} has an invalid shape."
        )
    return value


def _validate_particles(
    problem: PosteriorProblem,
    particles: PyTree[Array],
    expected_count: int,
) -> None:
    leaves = jax.tree_util.tree_leaves(particles)
    if not leaves or any(
        jnp.asarray(leaf).ndim == 0 or jnp.asarray(leaf).shape[0] != expected_count
        for leaf in leaves
    ):
        raise ValueError(
            "Prior particles must have a leading axis equal to num_particles."
        )
    one_particle = jax.tree_util.tree_map(lambda value: value[0], particles)
    problem.parameter_space.constrain(one_particle)
    finite = all(bool(jnp.all(jnp.isfinite(jnp.asarray(leaf)))) for leaf in leaves)
    if not finite:
        raise FloatingPointError("Prior particles must be finite.")


def _tree_nbytes(tree: PyTree[Any], /) -> int:
    return sum(
        jnp.asarray(leaf).nbytes
        for leaf in jax.tree_util.tree_leaves(tree)
        if eqx.is_array(leaf)
    )


__all__ = [
    "SMCInfo",
    "TemperedSMCResult",
    "TemperedSMCState",
    "sample_tempered_smc",
]
