#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import prod
from operator import index
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from .._strict import StrictModule
from ..graph import segment_logsumexp
from ._covariance import _solve_covariance_system
from ._guided_particle import GuidedParticleFilterResult
from ._kalman import KalmanFilterResult
from ._particle import normalize_log_weights, ParticleFilterResult


class FixedLagParticleSmootherResult(StrictModule):
    """Particle marginals conditioned through at most ``lag`` future steps."""

    particles: Array
    log_weights: Array
    means: Array
    lineage_indices: Array
    horizons: Array
    valid: Array
    filter_result: Any
    lag: int = eqx.field(static=True)


class FixedLagKalmanSmootherResult(StrictModule):
    """Gaussian marginals conditioned through at most ``lag`` future steps."""

    means: Array
    covariances: Array
    horizons: Array
    valid: Array
    filter_result: KalmanFilterResult
    lag: int = eqx.field(static=True)


def _lag(value: int, /) -> int:
    lag = index(value)
    if lag < 0:
        raise ValueError("lag must be nonnegative.")
    return lag


def _windows(active: Array, valid: Array, lag: int, /) -> tuple[Array, Array]:
    targets = jnp.arange(active.size, dtype=jnp.int32)
    last = jnp.sum(active, dtype=jnp.int32) - 1
    horizons = jnp.where(active, jnp.minimum(targets + lag, last), targets)
    failures = jnp.concatenate(
        (jnp.zeros(1, jnp.int32), jnp.cumsum(~valid, dtype=jnp.int32))
    )
    return horizons, active & (failures[horizons + 1] == failures[targets])


def fixed_lag_particle_smoother(
    result: ParticleFilterResult | GuidedParticleFilterResult,
    lag: int,
    /,
) -> FixedLagParticleSmootherResult:
    """Trace descendants to form fixed-lag empirical smoothing marginals."""
    if not isinstance(result, (ParticleFilterResult, GuidedParticleFilterResult)):
        raise TypeError("result must be a bootstrap or guided particle-filter result.")
    resolved_lag = _lag(lag)
    case_shape = result.case_shape
    case_count = prod(case_shape) if case_shape else 1
    num_steps = result.problem.observations.num_steps
    count = result.num_particles
    state_shape = result.state_shape
    particles = result.particles.reshape((case_count, num_steps, count) + state_shape)
    log_weights = result.log_weights.reshape((case_count, num_steps, count))
    ancestors = result.ancestor_indices.reshape((case_count, num_steps, count))
    active = result.step_valid.reshape((case_count, num_steps))
    valid = result.valid.reshape((case_count, num_steps)) & active

    iterations = min(resolved_lag, num_steps - 1)
    targets = jnp.arange(num_steps, dtype=jnp.int32)
    identities = jnp.arange(count, dtype=jnp.int32)

    def smooth_case(case: Array) -> tuple[Array, Array, Array, Array]:
        horizons, supported = _windows(active[case], valid[case], iterations)

        def smooth_target(target: Array) -> tuple[Array, Array, Array]:
            horizon = horizons[target]

            def advance(offset: int, lineage: Array) -> Array:
                step = horizon - offset
                return jax.lax.cond(
                    step > target, lambda: ancestors[case, step, lineage], lambda: lineage
                )

            lineage = jax.lax.fori_loop(0, iterations, advance, identities)
            grouped = segment_logsumexp(log_weights[case, horizon], lineage, count)
            normalized, _, ok = normalize_log_weights(grouped)
            accepted = ok & supported[target]
            return (
                jnp.where(accepted, normalized, log_weights[case, target]),
                lineage,
                accepted,
            )

        weights, lineages, accepted = jax.lax.map(smooth_target, targets)
        return weights, lineages, horizons, accepted

    smoothed_weights, output_lineages, output_horizons, output_valid = jax.lax.map(
        smooth_case, jnp.arange(case_count, dtype=jnp.int32)
    )
    means = jnp.sum(
        jnp.exp(smoothed_weights)[..., *(None for _ in state_shape)] * particles,
        axis=2,
    )
    return FixedLagParticleSmootherResult(
        particles=result.particles,
        log_weights=smoothed_weights.reshape(case_shape + (num_steps, count)),
        means=means.reshape(case_shape + (num_steps,) + state_shape),
        lineage_indices=output_lineages.reshape(case_shape + (num_steps, count)),
        horizons=output_horizons.reshape(case_shape + (num_steps,)),
        valid=output_valid.reshape(case_shape + (num_steps,)),
        filter_result=result,
        lag=resolved_lag,
    )


def fixed_lag_kalman_smoother(
    result: KalmanFilterResult,
    lag: int,
    /,
) -> FixedLagKalmanSmootherResult:
    """Apply an RTS recursion independently over each finite lag window."""
    if not isinstance(result, KalmanFilterResult):
        raise TypeError("result must be a KalmanFilterResult.")
    resolved_lag = _lag(lag)
    case_shape = result.case_shape
    case_count = prod(case_shape) if case_shape else 1
    num_steps = result.filtered_means.shape[len(case_shape)]
    state_size = prod(result.state_shape) if result.state_shape else 1
    filtered_means = result.filtered_means.reshape((case_count, num_steps, state_size))
    filtered_covariances = result.filtered_covariances.reshape(
        (case_count, num_steps, state_size, state_size)
    )
    predicted_means = result.predicted_means.reshape((case_count, num_steps, state_size))
    predicted_covariances = result.predicted_covariances.reshape(
        (case_count, num_steps, state_size, state_size)
    )
    transitions = result.transition_matrices.reshape(
        (case_count, num_steps, state_size, state_size)
    )
    active = result.step_valid.reshape((case_count, num_steps))
    valid = result.valid.reshape((case_count, num_steps)) & active

    iterations = min(resolved_lag, num_steps - 1)
    targets = jnp.arange(num_steps, dtype=jnp.int32)

    def smooth_case(case: Array) -> tuple[Array, Array, Array, Array]:
        horizons, supported = _windows(active[case], valid[case], iterations)
        means, covs = filtered_means[case], filtered_covariances[case]
        if not iterations:
            return means, covs, horizons, supported

        def prepare(step: Array) -> tuple[Array, Array]:
            def gain() -> tuple[Array, Array]:
                cross = covs[step - 1] @ transitions[case, step].T
                result = _solve_covariance_system(
                    predicted_covariances[case, step], cross.T
                )
                return result.value.T, jnp.all(result.successful) & jnp.all(
                    jnp.isfinite(result.value)
                )

            return jax.lax.cond(
                (step > 0) & valid[case, step] & valid[case, step - 1],
                gain,
                lambda: (jnp.zeros_like(covs[step]), jnp.asarray(False)),
            )

        # Every overlapping window uses the same transition gain. Factor once
        # per active step and retain only the small state-space action.
        gains, admitted = jax.lax.map(prepare, targets)
        type Carry = tuple[Array, Array, Array]

        def smooth_target(target: Array) -> Carry:
            horizon = horizons[target]

            def advance(offset: int, carry: Carry) -> Carry:
                m, c, ok = carry
                step = horizon - offset

                def update() -> Carry:
                    gain = gains[step]
                    prev = step - 1
                    mean = means[prev] + gain @ (m - predicted_means[case, step])
                    covariance = (
                        covs[prev]
                        + gain @ (c - predicted_covariances[case, step]) @ gain.T
                    )
                    covariance = 0.5 * (covariance + covariance.T)
                    return (
                        mean,
                        covariance,
                        admitted[step]
                        & jnp.all(jnp.isfinite(mean))
                        & jnp.all(jnp.isfinite(covariance)),
                    )

                return jax.lax.cond((step > target) & ok, update, lambda: carry)

            m, c, ok = jax.lax.fori_loop(
                0, iterations, advance, (means[horizon], covs[horizon], supported[target])
            )
            return jnp.where(ok, m, means[target]), jnp.where(ok, c, covs[target]), ok

        m, c, ok = jax.lax.map(smooth_target, targets)
        return m, c, horizons, ok

    means, covariances, horizons, output_valid = jax.lax.map(
        smooth_case, jnp.arange(case_count, dtype=jnp.int32)
    )

    return FixedLagKalmanSmootherResult(
        means=means.reshape(case_shape + (num_steps,) + result.state_shape),
        covariances=covariances.reshape(case_shape + (num_steps, state_size, state_size)),
        horizons=horizons.reshape(case_shape + (num_steps,)),
        valid=output_valid.reshape(case_shape + (num_steps,)),
        filter_result=result,
        lag=resolved_lag,
    )


__all__ = [
    "FixedLagKalmanSmootherResult",
    "FixedLagParticleSmootherResult",
    "fixed_lag_kalman_smoother",
    "fixed_lag_particle_smoother",
]
