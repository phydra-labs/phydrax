#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Public MCMC transition-kernel contract and generic multi-chain sampler."""

from __future__ import annotations

import time
from abc import abstractmethod
from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PRNGKey, PyTree

from .._strict import StrictModule
from ._chain import (
    _prepare_chain_positions,
    _split_chain_keys,
    _stack_trees,
    _unstack_tree,
    _validate_chain_method,
    ChainMethod,
)
from ._diagnostics import mcmc_diagnostics
from ._mcmc import MCMCResult
from ._posterior import PosteriorProblem


@final
class MCMCTransitionEvidence(StrictModule):
    """Canonical per-transition evidence emitted by an MCMC transition kernel."""

    acceptance_rate: Array
    divergent: Array
    energy: Array
    num_integration_steps: Array
    num_trajectory_expansions: Array
    log_density: Array

    def __init__(
        self,
        *,
        acceptance_rate: ArrayLike = jnp.nan,
        divergent: ArrayLike = False,
        energy: ArrayLike = jnp.nan,
        num_integration_steps: ArrayLike = 1,
        num_trajectory_expansions: ArrayLike = 0,
        log_density: ArrayLike = jnp.nan,
    ) -> None:
        self.acceptance_rate = jnp.asarray(acceptance_rate, dtype=jnp.float64).reshape(())
        self.divergent = jnp.asarray(divergent, dtype=jnp.bool_).reshape(())
        self.energy = jnp.asarray(energy, dtype=jnp.float64).reshape(())
        self.num_integration_steps = jnp.asarray(
            num_integration_steps, dtype=jnp.int32
        ).reshape(())
        self.num_trajectory_expansions = jnp.asarray(
            num_trajectory_expansions, dtype=jnp.int32
        ).reshape(())
        self.log_density = jnp.asarray(log_density, dtype=jnp.float64).reshape(())


class AbstractMCMCTransitionKernel(StrictModule):
    """Pluggable single-step MCMC transition kernel over unconstrained coordinates."""

    @property
    @abstractmethod
    def kernel_id(self) -> str:
        """Stable identifier for provenance and result reporting."""
        raise NotImplementedError

    @property
    def requires_init_key(self) -> bool:
        """Whether ``init`` requires a non-None PRNG key."""
        return False

    @abstractmethod
    def init(
        self,
        position: PyTree[Array],
        log_density: Callable[[PyTree[Any]], Array],
        /,
        *,
        key: PRNGKey | None = None,
    ) -> PyTree[Any]:
        """Construct the initial kernel state at an unconstrained ``position``."""
        raise NotImplementedError

    @abstractmethod
    def step(
        self,
        key: PRNGKey,
        state: PyTree[Any],
        log_density: Callable[[PyTree[Any]], Array],
        /,
    ) -> tuple[PyTree[Any], MCMCTransitionEvidence]:
        """Advance one chain state and return canonical transition evidence."""
        raise NotImplementedError

    @abstractmethod
    def position(self, state: PyTree[Any], /) -> PyTree[Array]:
        """Extract the unconstrained parameter position from a kernel state."""
        raise NotImplementedError


def sample_kernel(
    problem: PosteriorProblem,
    kernel: AbstractMCMCTransitionKernel,
    /,
    *,
    key: PRNGKey,
    num_chains: int = 4,
    num_warmup: int = 0,
    num_samples: int = 1000,
    initial_position: PyTree[Any] | None = None,
    initial_positions: PyTree[Any] | None = None,
    chain_method: ChainMethod = "sequential",
) -> MCMCResult:
    """Drive any ``AbstractMCMCTransitionKernel`` through Phydrax's UQ pipeline."""
    if not isinstance(problem, PosteriorProblem):
        raise TypeError("problem must be a PosteriorProblem.")
    if not isinstance(kernel, AbstractMCMCTransitionKernel):
        raise TypeError("kernel must implement AbstractMCMCTransitionKernel.")
    chains = int(num_chains)
    warmup_steps = int(num_warmup)
    draws = int(num_samples)
    if chains < 2:
        raise ValueError("num_chains must be at least two for convergence diagnostics.")
    if warmup_steps < 0:
        raise ValueError("num_warmup must be non-negative.")
    if draws < 4:
        raise ValueError("num_samples must be at least four.")
    method = _validate_chain_method(chain_method)

    _, chain_positions = _prepare_chain_positions(
        problem.initial_position,
        num_chains=chains,
        initial_position=initial_position,
        initial_positions=initial_positions,
    )
    if any(
        bool(jnp.any(~jnp.isfinite(jnp.asarray(leaf))))
        for leaf in jax.tree_util.tree_leaves(chain_positions)
    ):
        raise FloatingPointError("Initial MCMC positions must be finite.")
    initial_values = jax.vmap(problem.log_density)(chain_positions)
    if not bool(jnp.all(jnp.isfinite(initial_values))):
        raise FloatingPointError("Initial MCMC log density must be finite.")

    root_key, chain_keys = _split_chain_keys(key, chains)
    split_keys = jax.vmap(lambda chain_key: jr.split(chain_key, 3))(chain_keys)
    init_keys = split_keys[:, 0]
    warmup_base_keys = split_keys[:, 1]
    sample_base_keys = split_keys[:, 2]

    def logdensity_fn(position: PyTree[Any]) -> Array:
        return problem.log_density(position)

    def init_one(
        kernel_obj: AbstractMCMCTransitionKernel,
        pos: PyTree[Array],
        init_key: PRNGKey,
    ) -> PyTree[Any]:
        if kernel_obj.requires_init_key:
            return kernel_obj.init(pos, logdensity_fn, key=init_key)
        return kernel_obj.init(pos, logdensity_fn)

    def warmup_one(
        kernel_obj: AbstractMCMCTransitionKernel,
        state: PyTree[Any],
        warmup_keys: Array,
    ) -> PyTree[Any]:
        def body(carry: PyTree[Any], step_key: PRNGKey) -> tuple[PyTree[Any], None]:
            next_state, _ = kernel_obj.step(step_key, carry, logdensity_fn)
            return next_state, None

        final_state, _ = jax.lax.scan(body, state, warmup_keys)
        return final_state

    def sample_one(
        kernel_obj: AbstractMCMCTransitionKernel,
        state: PyTree[Any],
        draw_keys: Array,
    ) -> tuple[PyTree[Any], tuple[PyTree[Array], MCMCTransitionEvidence]]:
        def body(
            carry: PyTree[Any], step_key: PRNGKey
        ) -> tuple[PyTree[Any], tuple[PyTree[Array], MCMCTransitionEvidence]]:
            next_state, evidence = kernel_obj.step(step_key, carry, logdensity_fn)
            return next_state, (kernel_obj.position(next_state), evidence)

        return jax.lax.scan(body, state, draw_keys)

    started = time.perf_counter()

    # Initialize chains.
    if method == "vectorized":
        states = eqx.filter_jit(
            lambda kernel_obj, positions, keys: jax.vmap(
                lambda pos, init_key: init_one(kernel_obj, pos, init_key)
            )(positions, keys)
        )(kernel, chain_positions, init_keys)
    else:
        compiled_init = eqx.filter_jit(init_one)
        unstacked_positions = _unstack_tree(chain_positions, chains)
        states = _stack_trees(
            [
                compiled_init(kernel, pos, init_keys[index])
                for index, pos in enumerate(unstacked_positions)
            ]
        )

    # Optional warmup burn-in phase.
    adaptation_duration = 0.0
    if warmup_steps > 0:
        warmup_indices = jnp.arange(warmup_steps, dtype=jnp.uint32)
        warmup_keys = jax.vmap(
            lambda base_key: jax.vmap(lambda index: jr.fold_in(base_key, index))(
                warmup_indices
            )
        )(warmup_base_keys)
        warmup_started = time.perf_counter()
        if method == "vectorized":
            states = eqx.filter_jit(
                lambda kernel_obj, current_states, keys: jax.vmap(
                    lambda state, chain_warmup_keys: warmup_one(
                        kernel_obj, state, chain_warmup_keys
                    )
                )(current_states, keys)
            )(kernel, states, warmup_keys)
        else:
            compiled_warmup = eqx.filter_jit(warmup_one)
            unstacked_states = _unstack_tree(states, chains)
            states = _stack_trees(
                [
                    compiled_warmup(kernel, state, warmup_keys[index])
                    for index, state in enumerate(unstacked_states)
                ]
            )
        jax.block_until_ready(jax.tree_util.tree_leaves(states)[0])
        adaptation_duration = time.perf_counter() - warmup_started

    # Production sampling phase.
    draw_indices = jnp.arange(draws, dtype=jnp.uint32)
    draw_keys = jax.vmap(
        lambda base_key: jax.vmap(lambda index: jr.fold_in(base_key, index))(draw_indices)
    )(sample_base_keys)
    sampling_started = time.perf_counter()
    if method == "vectorized":
        final_states, (unconstrained_samples, evidence) = eqx.filter_jit(
            lambda kernel_obj, current_states, keys: jax.vmap(
                lambda state, chain_draw_keys: sample_one(
                    kernel_obj, state, chain_draw_keys
                )
            )(current_states, keys)
        )(kernel, states, draw_keys)
    else:
        compiled_sample = eqx.filter_jit(sample_one)
        unstacked_states = _unstack_tree(states, chains)
        final_list: list[Any] = []
        sample_list: list[PyTree[Array]] = []
        evidence_list: list[MCMCTransitionEvidence] = []
        for index, state in enumerate(unstacked_states):
            final_chain, (chain_samples, chain_evidence) = compiled_sample(
                kernel, state, draw_keys[index]
            )
            final_list.append(final_chain)
            sample_list.append(chain_samples)
            evidence_list.append(chain_evidence)
        final_states = _stack_trees(final_list)
        unconstrained_samples = _stack_trees(sample_list)
        evidence = _stack_trees(evidence_list)
    jax.block_until_ready(evidence.acceptance_rate)
    sampling_duration = max(time.perf_counter() - sampling_started, 1e-12)

    log_density = evidence.log_density
    if bool(jnp.all(jnp.isnan(log_density))):
        log_density = jax.vmap(jax.vmap(problem.log_density))(unconstrained_samples)

    samples = problem.parameter_space.constrain(unconstrained_samples)
    diagnostics = mcmc_diagnostics(
        samples,
        acceptance_rate=evidence.acceptance_rate,
        divergent=evidence.divergent,
    )
    jax.block_until_ready(diagnostics.max_rhat)
    duration = time.perf_counter() - started
    return MCMCResult(
        problem=problem,
        samples=samples,
        unconstrained_samples=unconstrained_samples,
        log_density=log_density,
        acceptance_rate=evidence.acceptance_rate,
        divergent=evidence.divergent,
        energy=evidence.energy,
        num_integration_steps=evidence.num_integration_steps,
        num_trajectory_expansions=evidence.num_trajectory_expansions,
        final_states=_unstack_tree(final_states, chains),
        warmup=(),
        diagnostics=diagnostics,
        root_key=root_key,
        chain_keys=chain_keys,
        algorithm=kernel.kernel_id,
        duration_seconds=duration,
        max_num_doublings=None,
        chain_method=method,
        adaptation_duration_seconds=adaptation_duration,
        sampling_duration_seconds=sampling_duration,
        trajectory_method="sequential",
    )


__all__ = [
    "AbstractMCMCTransitionKernel",
    "MCMCTransitionEvidence",
    "sample_kernel",
]
