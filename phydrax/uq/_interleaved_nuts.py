#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple, Protocol, TypeAlias, TypeVar

import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._sampling._hamiltonian_primitives import (
    append_to_trajectory,
    gaussian_euclidean_metric,
    hmc_energy,
    HMCState,
    IntegratorState,
    iterative_uturn_numpyro,
    IterativeUTurnState,
    merge_trajectories,
    progressive_biased_sampling,
    progressive_uniform_sampling,
    Proposal,
    proposal_generator,
    reorder_trajectories,
    Trajectory,
    velocity_verlet,
)


_T = TypeVar("_T")


class HamiltonianMetric(Protocol):
    """Momentum sampler, kinetic energy, and U-turn test of a Euclidean metric."""

    @property
    def sample_momentum(self) -> Callable[..., Any]: ...

    @property
    def kinetic_energy(self) -> Callable[..., Any]: ...

    @property
    def check_turning(self) -> Callable[..., Any]: ...


_Integrator: TypeAlias = Callable[[IntegratorState, ArrayLike], IntegratorState]


class InterleavedNUTSStats(NamedTuple):
    """Execution statistics for one interleaved sampling chunk."""

    num_scheduler_steps: Array


class _NUTSContinuation(NamedTuple):
    current_state: Any
    integrator_key: Array
    initial_energy: Array
    expansion_index: Array
    global_proposal: Proposal
    global_trajectory: Trajectory
    termination_state: IterativeUTurnState
    local_step: Array
    local_proposal: Proposal
    local_trajectory: Trajectory


class _NUTSEmission(NamedTuple):
    state: Any
    logdensity: Array
    acceptance_rate: Array
    is_divergent: Array
    energy: Array
    num_integration_steps: Array
    num_trajectory_expansions: Array


class _NUTSBuffers(NamedTuple):
    position: PyTree[Array]
    logdensity: Array
    acceptance_rate: Array
    is_divergent: Array
    energy: Array
    num_integration_steps: Array
    num_trajectory_expansions: Array


class _SchedulerCarry(NamedTuple):
    continuations: _NUTSContinuation
    completed: Array
    buffers: _NUTSBuffers
    num_scheduler_steps: Array


# (continuation, whether a draw was emitted, emitted draw or placeholder).
_QuantumResult: TypeAlias = tuple[_NUTSContinuation, Array, _NUTSEmission]
InterleavedNUTSAdvancer: TypeAlias = Callable[
    [HMCState, Array, Array, Array],
    tuple[HMCState, PyTree[Array], dict[str, Array], InterleavedNUTSStats],
]


def build_interleaved_nuts_advancer(
    logdensity_fn: Callable[[PyTree[Any]], Array],
    /,
    *,
    max_num_doublings: int,
    divergence_threshold: float = 1000.0,
) -> InterleavedNUTSAdvancer:
    """Build one reusable, chunk-shaped interleaved NUTS executable."""
    doublings = int(max_num_doublings)
    if doublings <= 0:
        raise ValueError("max_num_doublings must be positive.")
    threshold = float(divergence_threshold)

    def run(
        current_states: HMCState,
        step_sizes: Array,
        inverse_mass_matrices: Array,
        draw_keys: Array,
    ) -> tuple[HMCState, PyTree[Array], dict[str, Array], InterleavedNUTSStats]:
        chains, count = draw_keys.shape

        def prepare_chain(
            state: HMCState, keys: Array, inverse_mass_matrix: Array
        ) -> tuple[PyTree[Array], Array, Array]:
            metric = gaussian_euclidean_metric(inverse_mass_matrix)
            split_keys = jax.vmap(lambda key: jr.split(key, 2))(keys)
            momentum_keys = split_keys[:, 0]
            integrator_keys = split_keys[:, 1]
            momenta = jax.vmap(metric.sample_momentum, in_axes=(0, None))(
                momentum_keys,
                state.position,
            )
            kinetic_energies = jnp.asarray(jax.vmap(metric.kinetic_energy)(momenta))
            return momenta, kinetic_energies, integrator_keys

        momenta, kinetic_energies, integrator_keys = jax.vmap(prepare_chain)(
            current_states,
            draw_keys,
            inverse_mass_matrices,
        )
        first_momenta = jax.tree_util.tree_map(lambda value: value[:, 0], momenta)
        continuations = jax.vmap(
            lambda state, momentum, kinetic_energy, integrator_key: (
                _initialize_transition(
                    state,
                    momentum,
                    kinetic_energy,
                    integrator_key,
                    max_num_doublings=doublings,
                )
            )
        )(
            current_states,
            first_momenta,
            kinetic_energies[:, 0],
            integrator_keys[:, 0],
        )
        scalar_shape = (chains, count)
        scalar_dtype = jnp.asarray(current_states.logdensity).dtype
        buffers = _NUTSBuffers(
            position=jax.tree_util.tree_map(
                lambda value: jnp.zeros(
                    (chains, count, *value.shape[1:]),
                    dtype=value.dtype,
                ),
                current_states.position,
            ),
            logdensity=jnp.zeros(scalar_shape, dtype=scalar_dtype),
            acceptance_rate=jnp.zeros(scalar_shape, dtype=scalar_dtype),
            is_divergent=jnp.zeros(scalar_shape, dtype=jnp.bool_),
            energy=jnp.zeros(scalar_shape, dtype=scalar_dtype),
            num_integration_steps=jnp.zeros(scalar_shape, dtype=jnp.int32),
            num_trajectory_expansions=jnp.zeros(scalar_shape, dtype=jnp.int32),
        )
        initial = _SchedulerCarry(
            continuations=continuations,
            completed=jnp.zeros((chains,), dtype=jnp.int32),
            buffers=buffers,
            num_scheduler_steps=jnp.asarray(0, dtype=jnp.int32),
        )

        def has_unfinished_chains(carry: _SchedulerCarry) -> Array:
            return jnp.any(carry.completed < count)

        def advance_chains(carry: _SchedulerCarry) -> _SchedulerCarry:
            raw_continuations, raw_emitted, emissions = jax.vmap(
                lambda continuation, step_size, inverse_mass_matrix: _advance_one_quantum(
                    continuation,
                    step_size,
                    inverse_mass_matrix,
                    logdensity_fn=logdensity_fn,
                    max_num_doublings=doublings,
                    divergence_threshold=threshold,
                )
            )(carry.continuations, step_sizes, inverse_mass_matrices)
            active = carry.completed < count
            emitted = raw_emitted & active
            continuations_after_work = jax.vmap(_choose_one)(
                active,
                raw_continuations,
                carry.continuations,
            )
            buffers_after_write = jax.vmap(_write_one)(
                carry.buffers,
                emissions,
                carry.completed,
                emitted,
            )
            completed = carry.completed + emitted.astype(jnp.int32)
            next_indices = jnp.minimum(completed, count - 1)
            next_momenta = jax.vmap(_dynamic_index_tree)(momenta, next_indices)
            next_kinetic_energies = jax.vmap(lambda values, index: values[index])(
                kinetic_energies, next_indices
            )
            next_integrator_keys = jax.vmap(lambda values, index: values[index])(
                integrator_keys, next_indices
            )
            next_continuations = jax.vmap(
                lambda state, momentum, kinetic_energy, integrator_key: (
                    _initialize_transition(
                        state,
                        momentum,
                        kinetic_energy,
                        integrator_key,
                        max_num_doublings=doublings,
                    )
                )
            )(
                emissions.state,
                next_momenta,
                next_kinetic_energies,
                next_integrator_keys,
            )
            needs_next_transition = emitted & (completed < count)
            continuations = jax.vmap(_choose_one)(
                needs_next_transition,
                next_continuations,
                continuations_after_work,
            )
            return _SchedulerCarry(
                continuations=continuations,
                completed=completed,
                buffers=buffers_after_write,
                num_scheduler_steps=carry.num_scheduler_steps + 1,
            )

        result = jax.lax.while_loop(has_unfinished_chains, advance_chains, initial)
        output_metrics = {
            "log_density": result.buffers.logdensity,
            "acceptance_rate": result.buffers.acceptance_rate,
            "divergent": result.buffers.is_divergent,
            "energy": result.buffers.energy,
            "num_integration_steps": result.buffers.num_integration_steps,
            "num_trajectory_expansions": result.buffers.num_trajectory_expansions,
        }
        return (
            result.continuations.current_state,
            result.buffers.position,
            output_metrics,
            InterleavedNUTSStats(result.num_scheduler_steps),
        )

    return jax.jit(run)


def _initialize_transition(
    state: HMCState,
    momentum: PyTree[Array],
    kinetic_energy: Array,
    integrator_key: Array,
    *,
    max_num_doublings: int,
) -> _NUTSContinuation:
    integrator_state = IntegratorState(
        state.position,
        momentum,
        state.logdensity,
        state.logdensity_grad,
    )
    initial_energy = -state.logdensity + kinetic_energy
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    initial_proposal = Proposal(
        integrator_state,
        initial_energy,
        jnp.zeros_like(initial_energy),
        jnp.full_like(initial_energy, -jnp.inf),
    )
    initial_trajectory = Trajectory(
        integrator_state,
        integrator_state,
        momentum,
        zero_i32,
    )
    continuation = _NUTSContinuation(
        current_state=state,
        integrator_key=integrator_key,
        initial_energy=initial_energy,
        expansion_index=zero_i32,
        global_proposal=initial_proposal,
        global_trajectory=initial_trajectory,
        termination_state=_new_termination_state(
            state.position,
            max_num_doublings=max_num_doublings,
        ),
        local_step=zero_i32,
        local_proposal=initial_proposal,
        local_trajectory=initial_trajectory,
    )
    return _initialize_subtrajectory(continuation)


def _new_termination_state(
    position: PyTree[Array], *, max_num_doublings: int
) -> IterativeUTurnState:
    flat_position, _ = ravel_pytree(position)
    checkpoints = jnp.zeros(
        (max_num_doublings, flat_position.shape[0]), dtype=flat_position.dtype
    )
    zero = jnp.asarray(0, dtype=jnp.int32)
    return IterativeUTurnState(checkpoints, checkpoints, zero, zero)


def _initialize_subtrajectory(continuation: _NUTSContinuation) -> _NUTSContinuation:
    expansion_key = jr.fold_in(
        continuation.integrator_key,
        continuation.expansion_index,
    )
    direction_key, _, _ = jr.split(expansion_key, 3)
    direction = jnp.where(
        jr.bernoulli(direction_key),
        jnp.asarray(1, dtype=jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
    )
    start_state = jax.lax.cond(
        direction > 0,
        lambda: continuation.global_trajectory.rightmost_state,
        lambda: continuation.global_trajectory.leftmost_state,
    )
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    local_proposal = Proposal(
        start_state,
        continuation.initial_energy,
        jnp.zeros_like(continuation.initial_energy),
        jnp.full_like(continuation.initial_energy, -jnp.inf),
    )
    local_trajectory = Trajectory(
        start_state,
        start_state,
        start_state.momentum,
        zero_i32,
    )
    return continuation._replace(
        local_step=zero_i32,
        local_proposal=local_proposal,
        local_trajectory=local_trajectory,
    )


def _advance_one_quantum(
    continuation: _NUTSContinuation,
    step_size: ArrayLike,
    inverse_mass_matrix: Array,
    *,
    logdensity_fn: Callable[[PyTree[Any]], Array],
    max_num_doublings: int,
    divergence_threshold: float,
    metric_override: HamiltonianMetric | None = None,
    integrator_override: _Integrator | None = None,
) -> _QuantumResult:
    metric = (
        gaussian_euclidean_metric(inverse_mass_matrix)
        if metric_override is None
        else metric_override
    )
    integrator = (
        velocity_verlet(logdensity_fn, metric.kinetic_energy)
        if integrator_override is None
        else integrator_override
    )
    _, generate_proposal = proposal_generator(hmc_energy(metric.kinetic_energy))
    _, update_termination_state, is_criterion_met = iterative_uturn_numpyro(
        metric.check_turning
    )
    expansion_key = jr.fold_in(
        continuation.integrator_key,
        continuation.expansion_index,
    )
    direction_key, trajectory_key, global_proposal_key = jr.split(expansion_key, 3)
    direction = jnp.where(
        jr.bernoulli(direction_key),
        jnp.asarray(1, dtype=jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
    )
    local_proposal_key = jr.fold_in(trajectory_key, continuation.local_step)
    new_state = integrator(
        continuation.local_trajectory.rightmost_state,
        direction * step_size,
    )
    new_proposal = generate_proposal(continuation.initial_energy, new_state)
    is_divergent = jnp.asarray(
        -new_proposal.weight > divergence_threshold, dtype=jnp.bool_
    )

    def initialize_local(_: None) -> tuple[Trajectory, Proposal]:
        return (
            Trajectory(
                new_state,
                new_state,
                new_state.momentum,
                jnp.asarray(1, dtype=jnp.int32),
            ),
            new_proposal,
        )

    def extend_local(_: None) -> tuple[Trajectory, Proposal]:
        return (
            append_to_trajectory(
                continuation.local_trajectory,
                new_state,
            ),
            progressive_uniform_sampling(
                local_proposal_key,
                continuation.local_proposal,
                new_proposal,
            ),
        )

    local_trajectory, local_proposal = jax.lax.cond(
        continuation.local_step == 0,
        initialize_local,
        extend_local,
        operand=None,
    )
    termination_state = update_termination_state(
        continuation.termination_state,
        local_trajectory.momentum_sum,
        new_state.momentum,
        continuation.local_step,
    )
    is_turning_subtree = is_criterion_met(
        termination_state,
        local_trajectory.momentum_sum,
        new_state.momentum,
    )
    next_local_step = continuation.local_step + jnp.asarray(1, dtype=jnp.int32)
    target_steps = jnp.left_shift(
        jnp.asarray(1, dtype=jnp.int32),
        continuation.expansion_index,
    )
    local_done = (next_local_step >= target_steps) | is_divergent | is_turning_subtree

    def keep_integrating(_: None) -> _QuantumResult:
        updated = continuation._replace(
            local_step=next_local_step,
            local_proposal=local_proposal,
            local_trajectory=local_trajectory,
            termination_state=termination_state,
        )
        return (
            updated,
            jnp.asarray(False, dtype=jnp.bool_),
            _placeholder_emission(updated),
        )

    def finish_subtrajectory(_: object) -> _QuantumResult:
        ordered_local_trajectory = jax.lax.cond(
            direction > 0,
            lambda: local_trajectory,
            lambda: Trajectory(
                local_trajectory.rightmost_state,
                local_trajectory.leftmost_state,
                local_trajectory.momentum_sum,
                local_trajectory.num_states,
            ),
        )

        def accumulate_acceptance(_: None) -> Proposal:
            return Proposal(
                continuation.global_proposal.state,
                continuation.global_proposal.energy,
                continuation.global_proposal.weight,
                jnp.logaddexp(
                    continuation.global_proposal.sum_log_p_accept,
                    local_proposal.sum_log_p_accept,
                ),
            )

        def sample_global_proposal(_: None) -> Proposal:
            return progressive_biased_sampling(
                global_proposal_key,
                continuation.global_proposal,
                local_proposal,
            )

        global_proposal = jax.lax.cond(
            is_divergent | is_turning_subtree,
            accumulate_acceptance,
            sample_global_proposal,
            operand=None,
        )
        left_trajectory, right_trajectory = reorder_trajectories(
            direction,
            continuation.global_trajectory,
            ordered_local_trajectory,
        )
        global_trajectory = merge_trajectories(
            left_trajectory,
            right_trajectory,
        )
        left_momentum, _ = ravel_pytree(global_trajectory.leftmost_state.momentum)
        right_momentum, _ = ravel_pytree(global_trajectory.rightmost_state.momentum)
        momentum_sum, _ = ravel_pytree(global_trajectory.momentum_sum)
        is_turning_global = metric.check_turning(
            left_momentum,
            right_momentum,
            momentum_sum,
        )
        next_expansion_index = continuation.expansion_index + jnp.asarray(
            1, dtype=jnp.int32
        )
        transition_done = (
            is_divergent
            | is_turning_subtree
            | is_turning_global
            | (next_expansion_index >= max_num_doublings)
        )
        updated = continuation._replace(
            expansion_index=next_expansion_index,
            global_proposal=global_proposal,
            global_trajectory=global_trajectory,
            termination_state=termination_state,
        )

        def finish_transition(_: None) -> _QuantumResult:
            sampled_state = global_proposal.state
            state = HMCState(
                sampled_state.position,
                sampled_state.logdensity,
                sampled_state.logdensity_grad,
            )
            final_continuation = updated._replace(current_state=state)
            emission = _NUTSEmission(
                state=state,
                logdensity=jnp.asarray(state.logdensity),
                acceptance_rate=(
                    jnp.exp(global_proposal.sum_log_p_accept)
                    / global_trajectory.num_states.astype(global_proposal.energy.dtype)
                ),
                is_divergent=is_divergent,
                energy=global_proposal.energy,
                num_integration_steps=global_trajectory.num_states,
                num_trajectory_expansions=next_expansion_index,
            )
            return final_continuation, jnp.asarray(True, dtype=jnp.bool_), emission

        def continue_transition(_: None) -> _QuantumResult:
            next_continuation = _initialize_subtrajectory(updated)
            return (
                next_continuation,
                jnp.asarray(False, dtype=jnp.bool_),
                _placeholder_emission(next_continuation),
            )

        return jax.lax.cond(
            transition_done,
            finish_transition,
            continue_transition,
            operand=None,
        )

    return jax.lax.cond(
        local_done,
        finish_subtrajectory,
        keep_integrating,
        operand=None,
    )


def _placeholder_emission(continuation: _NUTSContinuation) -> _NUTSEmission:
    zero = jnp.zeros_like(continuation.initial_energy)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    return _NUTSEmission(
        state=continuation.current_state,
        logdensity=continuation.current_state.logdensity,
        acceptance_rate=zero,
        is_divergent=jnp.asarray(False, dtype=jnp.bool_),
        energy=zero,
        num_integration_steps=zero_i32,
        num_trajectory_expansions=zero_i32,
    )


def _choose_one(condition: Array, when_true: _T, when_false: _T) -> _T:
    return jax.lax.cond(
        condition,
        lambda _: when_true,
        lambda _: when_false,
        operand=None,
    )


def _dynamic_index_tree(values: PyTree[Array], index: Array) -> PyTree[Array]:
    return jax.tree_util.tree_map(lambda value: value[index], values)


def _write_one(
    buffers: _NUTSBuffers, emission: _NUTSEmission, index: Array, should_write: Array
) -> _NUTSBuffers:
    safe_index = jnp.minimum(index, buffers.logdensity.shape[0] - 1)

    def write(_: None) -> _NUTSBuffers:
        return _NUTSBuffers(
            position=jax.tree_util.tree_map(
                lambda buffer, value: buffer.at[safe_index].set(value),
                buffers.position,
                emission.state.position,
            ),
            logdensity=buffers.logdensity.at[safe_index].set(emission.logdensity),
            acceptance_rate=buffers.acceptance_rate.at[safe_index].set(
                emission.acceptance_rate
            ),
            is_divergent=buffers.is_divergent.at[safe_index].set(emission.is_divergent),
            energy=buffers.energy.at[safe_index].set(emission.energy),
            num_integration_steps=buffers.num_integration_steps.at[safe_index].set(
                emission.num_integration_steps
            ),
            num_trajectory_expansions=buffers.num_trajectory_expansions.at[
                safe_index
            ].set(emission.num_trajectory_expansions),
        )

    return jax.lax.cond(
        should_write,
        write,
        lambda _: buffers,
        operand=None,
    )


__all__ = ["InterleavedNUTSStats", "build_interleaved_nuts_advancer"]
