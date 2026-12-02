#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from typing import Any, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._sampling import derive_key, SampleAddress
from .._strict import StrictModule
from ._minibatch_posterior import MinibatchPosteriorProblem, MinibatchSource


class SGMCMCStepSchedule(StrictModule):
    """Absolute-update fixed or polynomial SG-MCMC step schedule."""

    initial: float = eqx.field(static=True)
    offset: float = eqx.field(static=True)
    exponent: float = eqx.field(static=True)
    kind: Literal["constant", "polynomial"] = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(
        self,
        kind: Literal["constant", "polynomial"],
        initial: float,
        /,
        *,
        offset: float = 0.0,
        exponent: float = 0.0,
    ) -> None:
        rate = float(initial)
        offset_ = float(offset)
        exponent_ = float(exponent)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ValueError("SG-MCMC initial step_size must be finite and positive.")
        if kind == "constant":
            if offset_ != 0.0 or exponent_ != 0.0:
                raise ValueError("Constant schedules do not accept offset/exponent.")
        elif kind == "polynomial":
            if not math.isfinite(offset_) or offset_ <= 0.0:
                raise ValueError(
                    "Polynomial schedule offset must be finite and positive."
                )
            if not 0.5 < exponent_ <= 1.0:
                raise ValueError(
                    "Robbins-Monro polynomial exponent must satisfy 1/2 < exponent <= 1."
                )
        else:
            raise ValueError("Unknown SG-MCMC step schedule.")
        self.initial = rate
        self.offset = offset_
        self.exponent = exponent_
        self.kind = kind
        self.schedule_id = (
            f"constant:{rate:.17g}"
            if kind == "constant"
            else f"polynomial:{rate:.17g}:{offset_:.17g}:{exponent_:.17g}"
        )

    @classmethod
    def constant(cls, step_size: float, /) -> SGMCMCStepSchedule:
        return cls("constant", step_size)

    @classmethod
    def polynomial(
        cls,
        initial: float,
        offset: float,
        exponent: float,
        /,
    ) -> SGMCMCStepSchedule:
        return cls("polynomial", initial, offset=offset, exponent=exponent)

    def __call__(self, update: int | Array, /) -> Array:
        index = jnp.asarray(update, dtype=jnp.float64)
        if self.kind == "constant":
            return jnp.asarray(self.initial, dtype=jnp.float64)
        return self.initial * (self.offset + index) ** (-self.exponent)


class SGMCMCAdaptationConfig(StrictModule):
    """Finite pilot controls frozen before retained production draws."""

    num_pilot_steps: int = eqx.field(static=True)
    target_normalized_update_rms: float = eqx.field(static=True)

    def __init__(
        self,
        *,
        num_pilot_steps: int,
        target_normalized_update_rms: float,
    ) -> None:
        steps = int(num_pilot_steps)
        target = float(target_normalized_update_rms)
        if steps <= 0 or not math.isfinite(target) or target <= 0.0:
            raise ValueError("Pilot steps and normalized RMS target must be positive.")
        self.num_pilot_steps = steps
        self.target_normalized_update_rms = target


class GradientNoiseCovarianceConfig(StrictModule):
    """Online fixed-layout gradient-noise covariance declaration."""

    kind: Literal["diagonal", "blocks", "diagonal_low_rank"] = eqx.field(static=True)
    phase: Literal["pilot", "all"] = eqx.field(static=True)
    rank: int = eqx.field(static=True)

    def __init__(
        self,
        kind: Literal["diagonal", "blocks", "diagonal_low_rank"] = "diagonal",
        /,
        *,
        phase: Literal["pilot", "all"] = "pilot",
        rank: int = 0,
    ) -> None:
        if kind != "diagonal":
            raise ValueError(
                "Advanced SGHMC currently supports diagonal gradient-noise covariance only."
            )
        if phase not in ("pilot", "all"):
            raise ValueError("Gradient-noise phase must be 'pilot' or 'all'.")
        if int(rank) != 0:
            raise ValueError("rank is unavailable for diagonal covariance.")
        self.kind = kind
        self.phase = phase
        self.rank = 0


class SGMCMCNoiseCovarianceState(StrictModule):
    """Welford online diagonal covariance with explicit frozen status."""

    mean: Array
    m2: Array
    count: Array
    frozen: Array
    kind: str = eqx.field(static=True)
    phase: str = eqx.field(static=True)

    @classmethod
    def initialize(
        cls,
        dimension: int,
        /,
        *,
        config: GradientNoiseCovarianceConfig,
        dtype: Any,
    ) -> SGMCMCNoiseCovarianceState:
        return cls(
            mean=jnp.zeros((dimension,), dtype=dtype),
            m2=jnp.zeros((dimension,), dtype=dtype),
            count=jnp.asarray(0, dtype=jnp.int32),
            frozen=jnp.asarray(False),
            kind=config.kind,
            phase=config.phase,
        )

    @property
    def diagonal(self) -> Array:
        return jnp.where(self.count > 1, self.m2 / (self.count - 1), 0.0)

    def update(self, gradient: ArrayLike, /) -> SGMCMCNoiseCovarianceState:
        value = jnp.asarray(gradient, dtype=self.mean.dtype)
        if value.shape != self.mean.shape:
            raise ValueError("Gradient-noise layout changed.")
        count = self.count + 1
        delta = value - self.mean
        mean = self.mean + delta / count.astype(value.dtype)
        m2 = self.m2 + delta * (value - mean)
        return jax.lax.cond(
            self.frozen,
            lambda _: self,
            lambda _: eqx.tree_at(
                lambda state: (state.mean, state.m2, state.count),
                self,
                (mean, m2, count),
            ),
            operand=None,
        )

    def freeze(self) -> SGMCMCNoiseCovarianceState:
        return eqx.tree_at(lambda state: state.frozen, self, jnp.asarray(True))


class RMSPropGeometryConfig(StrictModule):
    """pSGLD RMSProp geometry and honest correction declaration."""

    decay: float = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    correction: Literal["frozen", "smooth_position"] = eqx.field(static=True)

    def __init__(
        self,
        *,
        decay: float = 0.99,
        regularization: float = 1e-8,
        correction: Literal["frozen", "smooth_position"] = "frozen",
    ) -> None:
        decay_ = float(decay)
        regularization_ = float(regularization)
        if not 0.0 <= decay_ < 1.0:
            raise ValueError("RMSProp decay must lie in [0, 1).")
        if not math.isfinite(regularization_) or regularization_ <= 0.0:
            raise ValueError("RMSProp regularization must be finite and positive.")
        if correction not in ("frozen", "smooth_position"):
            raise ValueError("Unknown pSGLD correction mode.")
        self.decay = decay_
        self.regularization = regularization_
        self.correction = correction


class SGHMCState(StrictModule):
    position: Array
    momentum: Array
    noise: SGMCMCNoiseCovarianceState


class PSGLDState(StrictModule):
    position: Array
    square_average: Array


class AdvancedSGMCMCResult(StrictModule):
    """Deterministic absolute-update SGHMC/pSGLD state and retained draws."""

    problem: MinibatchPosteriorProblem
    unconstrained_samples: PyTree[Array]
    samples: PyTree[Array]
    final_states: Any
    step_size_trace: Array
    root_key: Array
    final_update: int = eqx.field(static=True)
    algorithm: Literal["sghmc", "psgld"] = eqx.field(static=True)
    approximation: str = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)
    source_fingerprint: str = eqx.field(static=True)
    problem_fingerprint: str = eqx.field(static=True)


class _SGHMCSettings(NamedTuple):
    friction: Array
    noise: GradientNoiseCovarianceConfig


def _sghmc_step(
    state: SGHMCState,
    gradient: Array,
    key: Array,
    epsilon: Array,
    friction: Array,
    /,
    *,
    finish_pilot: bool,
) -> SGHMCState:
    friction_vector = jnp.broadcast_to(friction, state.position.shape)
    noise_state = state.noise.update(gradient)
    if noise_state.phase == "pilot" and finish_pilot:
        noise_state = noise_state.freeze()
    b_hat = 0.5 * epsilon * noise_state.diagonal
    diffusion = friction_vector - b_hat
    diffusion = eqx.error_if(
        diffusion,
        jnp.any(~jnp.isfinite(diffusion)) | jnp.any(diffusion < 0.0),
        "SGHMC friction minus estimated gradient noise is not PSD.",
    )
    random = jr.normal(key, state.position.shape, dtype=state.position.dtype)
    momentum = (
        state.momentum
        + epsilon * gradient
        - epsilon * friction_vector * state.momentum
        + jnp.sqrt(2.0 * epsilon * diffusion) * random
    )
    return SGHMCState(state.position + epsilon * momentum, momentum, noise_state)


def _psgld_step(
    state: PSGLDState,
    gradient: Array,
    key: Array,
    epsilon: Array,
    geometry: RMSPropGeometryConfig,
    /,
) -> PSGLDState:
    square_average = (
        geometry.decay * state.square_average + (1.0 - geometry.decay) * gradient**2
    )
    metric = 1.0 / (geometry.regularization + jnp.sqrt(square_average))
    random = jr.normal(key, state.position.shape, dtype=state.position.dtype)
    position = (
        state.position
        + 0.5 * epsilon * metric * gradient
        + jnp.sqrt(epsilon * metric) * random
    )
    return PSGLDState(position, square_average)


def sample_sghmc(
    problem: MinibatchPosteriorProblem,
    source: MinibatchSource,
    /,
    *,
    key: Array,
    schedule: SGMCMCStepSchedule,
    friction: ArrayLike,
    num_chains: int = 4,
    num_burnin: int = 1000,
    num_samples: int = 1000,
    steps_per_sample: int = 1,
    initial_position: PyTree[Any] | None = None,
    noise: GradientNoiseCovarianceConfig | None = None,
    continuation: AdvancedSGMCMCResult | None = None,
) -> AdvancedSGMCMCResult:
    """Run SGHMC with a certified nonnegative diagonal diffusion."""
    return _sample_advanced(
        problem,
        source,
        key=key,
        schedule=schedule,
        settings=_SGHMCSettings(
            jnp.asarray(friction, dtype=jnp.float64),
            GradientNoiseCovarianceConfig() if noise is None else noise,
        ),
        num_chains=num_chains,
        num_burnin=num_burnin,
        num_samples=num_samples,
        steps_per_sample=steps_per_sample,
        initial_position=initial_position,
        continuation=continuation,
    )


def sample_psgld(
    problem: MinibatchPosteriorProblem,
    source: MinibatchSource,
    /,
    *,
    key: Array,
    schedule: SGMCMCStepSchedule,
    geometry: RMSPropGeometryConfig | None = None,
    num_chains: int = 4,
    num_burnin: int = 1000,
    num_samples: int = 1000,
    steps_per_sample: int = 1,
    initial_position: PyTree[Any] | None = None,
    continuation: AdvancedSGMCMCResult | None = None,
) -> AdvancedSGMCMCResult:
    """Run pSGLD with history-based frozen/stopped RMSProp correction semantics."""
    geometry_ = RMSPropGeometryConfig() if geometry is None else geometry
    if geometry_.correction == "smooth_position":
        raise ValueError(
            "smooth_position correction requires an explicit position-geometry JVP; "
            "history-based RMSProp cannot supply it."
        )
    return _sample_advanced(
        problem,
        source,
        key=key,
        schedule=schedule,
        settings=geometry_,
        num_chains=num_chains,
        num_burnin=num_burnin,
        num_samples=num_samples,
        steps_per_sample=steps_per_sample,
        initial_position=initial_position,
        continuation=continuation,
    )


def _sample_advanced(
    problem: MinibatchPosteriorProblem,
    source: MinibatchSource,
    /,
    *,
    key: Array,
    schedule: SGMCMCStepSchedule,
    settings: _SGHMCSettings | RMSPropGeometryConfig,
    num_chains: int,
    num_burnin: int,
    num_samples: int,
    steps_per_sample: int,
    initial_position: PyTree[Any] | None,
    continuation: AdvancedSGMCMCResult | None,
) -> AdvancedSGMCMCResult:
    if not isinstance(problem, MinibatchPosteriorProblem):
        raise TypeError("problem must be MinibatchPosteriorProblem.")
    from ._sgmcmc import (
        _materialize_source_epoch,
        _problem_fingerprint,
        _validate_problem_source,
    )

    _, initial_batches = _validate_problem_source(problem, source)
    problem_fingerprint = _problem_fingerprint(problem, initial_batches[0])
    if not isinstance(schedule, SGMCMCStepSchedule):
        raise TypeError("schedule must be SGMCMCStepSchedule.")
    chains, burnin, draws, thinning = map(
        int, (num_chains, num_burnin, num_samples, steps_per_sample)
    )
    if chains <= 0 or burnin < 0 or draws <= 0 or thinning <= 0:
        raise ValueError(
            "Chain/draw/thinning counts must be positive; burnin nonnegative."
        )
    if (
        isinstance(settings, _SGHMCSettings)
        and settings.noise.phase == "all"
        and schedule.kind == "constant"
    ):
        raise ValueError("Online-all covariance requires a decreasing schedule.")
    algorithm = "sghmc" if isinstance(settings, _SGHMCSettings) else "psgld"
    reference = problem.initial_position if initial_position is None else initial_position
    flat_reference, unravel = ravel_pytree(reference)
    dimension = flat_reference.size
    if dimension == 0 or not jnp.issubdtype(flat_reference.dtype, jnp.floating):
        raise TypeError("Advanced SG-MCMC requires a nonempty real floating PyTree.")
    if continuation is not None:
        if continuation.algorithm != algorithm:
            raise ValueError("Continuation algorithm changed.")
        if continuation.problem_fingerprint != problem_fingerprint:
            raise ValueError("Continuation posterior problem changed.")
        if continuation.source_fingerprint != source.fingerprint:
            raise ValueError("Continuation minibatch source changed.")
        if continuation.schedule_id != schedule.schedule_id:
            raise ValueError("Continuation step schedule changed.")
        if not bool(jnp.array_equal(continuation.root_key, key)):
            raise ValueError("Continuation requires the original root key.")
        states = continuation.final_states
        expected_state = (
            SGHMCState if isinstance(settings, _SGHMCSettings) else PSGLDState
        )
        if any(not isinstance(state, expected_state) for state in states):
            raise ValueError("Continuation chain state does not match the algorithm.")
        start_update = continuation.final_update
    else:
        starts = jnp.broadcast_to(flat_reference, (chains, dimension))
        start_update = 0
        if isinstance(settings, _SGHMCSettings):
            states = tuple(
                SGHMCState(
                    starts[index],
                    jnp.zeros((dimension,), dtype=flat_reference.dtype),
                    SGMCMCNoiseCovarianceState.initialize(
                        dimension, config=settings.noise, dtype=flat_reference.dtype
                    ),
                )
                for index in range(chains)
            )
        else:
            states = tuple(
                PSGLDState(
                    starts[index],
                    jnp.zeros((dimension,), dtype=flat_reference.dtype),
                )
                for index in range(chains)
            )
    if len(states) != chains:
        raise ValueError("Continuation chain count changed.")
    batched_states = jax.tree.map(lambda *values: jnp.stack(values), *states)
    chain_indices = jnp.arange(chains, dtype=jnp.uint32)
    address = SampleAddress(
        "uq.sgmcmc", algorithm, target=source.fingerprint, role="transition"
    )
    total_updates = burnin + draws * thinning
    retained: list[Array] = []
    step_trace: list[Array] = []
    gradient_fn = jax.grad(problem.log_density_estimate)
    epoch_cache: dict[int, tuple[Any, ...]] = {0: initial_batches}
    for local_update in range(total_updates):
        update = start_update + local_update
        epoch = update // source.batches_per_epoch
        batch_index = update % source.batches_per_epoch
        if epoch not in epoch_cache:
            epoch_cache[epoch] = _materialize_source_epoch(source, epoch)
        batch = epoch_cache[epoch][batch_index]
        epsilon = schedule(update)
        step_trace.append(epsilon)
        transition_keys = jax.vmap(lambda chain: derive_key(key, address, chain, update))(
            chain_indices
        )

        def advance_chain(
            state: SGHMCState | PSGLDState, transition_key: Array
        ) -> SGHMCState | PSGLDState:
            position_tree = unravel(state.position)
            gradient_tree = gradient_fn(position_tree, batch)
            gradient, _ = ravel_pytree(gradient_tree)
            gradient = eqx.error_if(
                gradient,
                jnp.any(~jnp.isfinite(gradient)),
                "SG-MCMC gradient is nonfinite.",
            )
            if isinstance(settings, _SGHMCSettings):
                if not isinstance(state, SGHMCState):
                    raise RuntimeError(
                        "SGHMC requires momentum and noise covariance state."
                    )
                next_state = _sghmc_step(
                    state,
                    gradient,
                    transition_key,
                    epsilon,
                    settings.friction,
                    finish_pilot=local_update >= burnin,
                )
            else:
                if not isinstance(state, PSGLDState):
                    raise RuntimeError("pSGLD requires RMSProp history state.")
                next_state = _psgld_step(
                    state, gradient, transition_key, epsilon, settings
                )
            return eqx.tree_at(
                lambda value: value.position,
                next_state,
                eqx.error_if(
                    next_state.position,
                    jnp.any(~jnp.isfinite(next_state.position)),
                    "SG-MCMC transition produced nonfinite state.",
                ),
            )

        batched_states = eqx.filter_vmap(
            advance_chain,
            in_axes=(eqx.if_array(0), 0),
        )(batched_states, transition_keys)
        if local_update >= burnin and (local_update - burnin + 1) % thinning == 0:
            retained.append(batched_states.position)
    flat_samples = jnp.stack(retained, axis=1)
    unconstrained = jax.vmap(jax.vmap(unravel))(flat_samples)
    constrained = problem.parameter_space.constrain(unconstrained)
    approximation = (
        "decreasing_step_stochastic_approximation"
        if schedule.kind == "polynomial"
        else "unadjusted_fixed_step"
        if algorithm == "sghmc"
        else "rmsprop_psgld_frozen_geometry_correction"
    )
    final_states = tuple(
        jax.tree.map(lambda value, index=index: value[index], batched_states)
        for index in range(chains)
    )
    return AdvancedSGMCMCResult(
        problem=problem,
        unconstrained_samples=unconstrained,
        samples=constrained,
        final_states=final_states,
        step_size_trace=jnp.stack(step_trace),
        root_key=jnp.asarray(key),
        final_update=start_update + total_updates,
        algorithm=algorithm,
        approximation=approximation,
        schedule_id=schedule.schedule_id,
        source_fingerprint=source.fingerprint,
        problem_fingerprint=problem_fingerprint,
    )


__all__ = [
    "AdvancedSGMCMCResult",
    "GradientNoiseCovarianceConfig",
    "PSGLDState",
    "RMSPropGeometryConfig",
    "SGHMCState",
    "SGMCMCAdaptationConfig",
    "SGMCMCNoiseCovarianceState",
    "SGMCMCStepSchedule",
    "sample_psgld",
    "sample_sghmc",
]
