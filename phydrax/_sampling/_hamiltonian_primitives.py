#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Portions adapted and modified from BlackJAX 1.7.1, Apache License 2.0.
# Copyright 2020- The Blackjax Authors.
# The iterative U-turn checkpointing also retains the NumPyro attribution below.
#

"""Native JAX Hamiltonian Monte Carlo, NUTS, and Stan window adaptation primitives."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal, NamedTuple, TypeAlias, TypeVar

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike

from phydrax.typing import PRNGKey, PyTree


_StateT = TypeVar("_StateT")
_LogDensityFn: TypeAlias = Callable[[PyTree[Any]], Array]
_KineticEnergyFn: TypeAlias = Callable[..., Array]
_CheckTurningFn: TypeAlias = Callable[..., Array]
_IntegratorFn: TypeAlias = Callable[[Any, ArrayLike], Any]


class HMCState(NamedTuple):
    """Canonical chain state for HMC and NUTS transitions."""

    position: PyTree[Array]
    logdensity: Array
    logdensity_grad: PyTree[Array]


class IntegratorState(NamedTuple):
    """Symplectic phase-space state carried across leapfrog steps."""

    position: PyTree[Array]
    momentum: PyTree[Array]
    logdensity: Array
    logdensity_grad: PyTree[Array]


class HMCInfo(NamedTuple):
    """Transition diagnostics emitted by fixed-trajectory HMC."""

    momentum: PyTree[Array]
    acceptance_rate: Array
    is_accepted: Array
    is_divergent: Array
    energy: Array
    proposal: IntegratorState
    num_integration_steps: Array


class NUTSInfo(NamedTuple):
    """Transition diagnostics emitted by dynamic-tree NUTS."""

    momentum: PyTree[Array]
    is_divergent: Array
    is_turning: Array
    energy: Array
    trajectory_leftmost_state: IntegratorState
    trajectory_rightmost_state: IntegratorState
    num_trajectory_expansions: Array
    num_integration_steps: Array
    acceptance_rate: Array


class Proposal(NamedTuple):
    """Progressive multinomial trajectory proposal."""

    state: Any
    energy: Array
    weight: Array
    sum_log_p_accept: Array


class Trajectory(NamedTuple):
    """Endpoints and momentum sum summarizing an integrated subtrajectory."""

    leftmost_state: Any
    rightmost_state: Any
    momentum_sum: PyTree[Array]
    num_states: Array


class IterativeUTurnState(NamedTuple):
    """Checkpoint buffers for iterative NumPyro-style U-turn termination."""

    momentum: Array
    momentum_sum: Array
    idx_min: Array
    idx_max: Array


class EuclideanMetric(NamedTuple):
    """Euclidean mass metric supplying momentum draws, kinetic energy, and U-turns."""

    sample_momentum: Callable[[PRNGKey, PyTree[Any]], PyTree[Array]]
    kinetic_energy: _KineticEnergyFn
    check_turning: _CheckTurningFn


class DualAveragingState(NamedTuple):
    """Nesterov primal-dual averaging state for step-size adaptation."""

    log_step_size: Array
    log_step_size_avg: Array
    step: Array
    avg_error: Array
    mu: Array


class WelfordState(NamedTuple):
    """Online Welford mean and sum-of-squares accumulator."""

    mean: Array
    m2: Array
    sample_size: Array


class MassMatrixAdaptationState(NamedTuple):
    """Current inverse mass matrix together with its active Welford window."""

    inverse_mass_matrix: Array
    welford_state: WelfordState


class WindowAdaptationState(NamedTuple):
    """Carry state for Stan three-stage window adaptation."""

    ss_state: DualAveragingState
    imm_state: MassMatrixAdaptationState
    step_size: Array
    inverse_mass_matrix: Array


class AdaptationResults(NamedTuple):
    """Adapted terminal chain state and tuned sampler parameters."""

    state: HMCState
    parameters: dict[str, Any]


class WindowAdaptation(NamedTuple):
    """Executable Stan window adaptation handle."""

    run: Callable[..., tuple[AdaptationResults, WindowAdaptationState]]


class _DynamicIntegrationState(NamedTuple):
    step: Array
    proposal: Proposal
    trajectory: Trajectory
    termination_state: IterativeUTurnState


class _DynamicExpansionState(NamedTuple):
    step: Array
    proposal: Proposal
    trajectory: Trajectory
    termination_state: IterativeUTurnState


def gaussian_euclidean_metric(
    inverse_mass_matrix: ArrayLike | EuclideanMetric, /
) -> EuclideanMetric:
    """Build a diagonal (1D) or dense Cholesky (2D) Gaussian Euclidean metric."""
    if isinstance(inverse_mass_matrix, EuclideanMetric):
        return inverse_mass_matrix
    inv_mass = jnp.asarray(inverse_mass_matrix)
    if inv_mass.ndim == 1:

        def sample_momentum_diag(
            rng_key: PRNGKey, position: PyTree[Any]
        ) -> PyTree[Array]:
            flat, unravel = ravel_pytree(position)
            scale = jnp.sqrt(inv_mass.astype(flat.dtype))
            noise = jr.normal(rng_key, shape=flat.shape, dtype=flat.dtype)
            return unravel(noise / scale)

        def kinetic_energy_diag(
            momentum: PyTree[Any], position: PyTree[Any] | None = None
        ) -> Array:
            del position
            p, _ = ravel_pytree(momentum)
            velocity = inv_mass.astype(p.dtype) * p
            return jnp.asarray(0.5, dtype=p.dtype) * jnp.dot(velocity, p)

        def check_turning_diag(
            momentum_left: PyTree[Any],
            momentum_right: PyTree[Any],
            momentum_sum: PyTree[Any],
            position_left: PyTree[Any] | None = None,
            position_right: PyTree[Any] | None = None,
        ) -> Array:
            del position_left, position_right
            m_left, _ = ravel_pytree(momentum_left)
            m_right, _ = ravel_pytree(momentum_right)
            m_sum, _ = ravel_pytree(momentum_sum)
            inv_m = inv_mass.astype(m_left.dtype)
            velocity_left = inv_m * m_left
            velocity_right = inv_m * m_right
            rho = m_sum - jnp.asarray(0.5, dtype=m_left.dtype) * (m_left + m_right)
            return (jnp.dot(velocity_left, rho) <= 0.0) | (
                jnp.dot(velocity_right, rho) <= 0.0
            )

        return EuclideanMetric(
            sample_momentum_diag, kinetic_energy_diag, check_turning_diag
        )

    if inv_mass.ndim == 2:
        if inv_mass.shape[0] != inv_mass.shape[1]:
            raise ValueError("Dense inverse_mass_matrix must be square.")
        # Factor M^{-1} = L L^T; solve L^T p = z so Cov(p) = L^{-T} L^{-1} = M.
        chol_lower = jsp.linalg.cholesky(inv_mass, lower=True)

        def sample_momentum_dense(
            rng_key: PRNGKey, position: PyTree[Any]
        ) -> PyTree[Array]:
            flat, unravel = ravel_pytree(position)
            noise = jr.normal(rng_key, shape=flat.shape, dtype=flat.dtype)
            momentum = jsp.linalg.solve_triangular(
                chol_lower.astype(flat.dtype),
                noise,
                lower=True,
                trans="T",
            )
            return unravel(momentum)

        def kinetic_energy_dense(
            momentum: PyTree[Any], position: PyTree[Any] | None = None
        ) -> Array:
            del position
            p, _ = ravel_pytree(momentum)
            velocity = inv_mass.astype(p.dtype) @ p
            return jnp.asarray(0.5, dtype=p.dtype) * jnp.dot(velocity, p)

        def check_turning_dense(
            momentum_left: PyTree[Any],
            momentum_right: PyTree[Any],
            momentum_sum: PyTree[Any],
            position_left: PyTree[Any] | None = None,
            position_right: PyTree[Any] | None = None,
        ) -> Array:
            del position_left, position_right
            m_left, _ = ravel_pytree(momentum_left)
            m_right, _ = ravel_pytree(momentum_right)
            m_sum, _ = ravel_pytree(momentum_sum)
            inv_m = inv_mass.astype(m_left.dtype)
            velocity_left = inv_m @ m_left
            velocity_right = inv_m @ m_right
            rho = m_sum - jnp.asarray(0.5, dtype=m_left.dtype) * (m_left + m_right)
            return (jnp.dot(velocity_left, rho) <= 0.0) | (
                jnp.dot(velocity_right, rho) <= 0.0
            )

        return EuclideanMetric(
            sample_momentum_dense, kinetic_energy_dense, check_turning_dense
        )

    raise ValueError(
        f"inverse_mass_matrix must be 1D or 2D, received ndim={inv_mass.ndim}."
    )


def velocity_verlet(
    logdensity_fn: _LogDensityFn,
    kinetic_energy_fn: _KineticEnergyFn,
) -> Callable[[IntegratorState, ArrayLike], IntegratorState]:
    """Build a single-step symplectic velocity-Verlet (leapfrog) integrator."""
    value_and_grad_logdensity = jax.value_and_grad(logdensity_fn)
    grad_kinetic = jax.grad(kinetic_energy_fn)

    def one_step(state: IntegratorState, step_size: ArrayLike) -> IntegratorState:
        position, momentum, _, logdensity_grad = state
        half_momentum = jax.tree_util.tree_map(
            lambda p, g: p + jnp.asarray(step_size, dtype=p.dtype) * (0.5 * g),
            momentum,
            logdensity_grad,
        )
        velocity = grad_kinetic(half_momentum)
        next_position = jax.tree_util.tree_map(
            lambda q, v: q + jnp.asarray(step_size, dtype=q.dtype) * v,
            position,
            velocity,
        )
        next_logdensity, next_logdensity_grad = value_and_grad_logdensity(next_position)
        next_momentum = jax.tree_util.tree_map(
            lambda p, g: p + jnp.asarray(step_size, dtype=p.dtype) * (0.5 * g),
            half_momentum,
            next_logdensity_grad,
        )
        return IntegratorState(
            next_position,
            next_momentum,
            next_logdensity,
            next_logdensity_grad,
        )

    return one_step


def hmc_energy(kinetic_energy_fn: _KineticEnergyFn) -> Callable[[Any], Array]:
    """Build the Hamiltonian energy function ``H(q, p) = -log p(q) + K(p)``."""

    def energy(state: Any) -> Array:
        return -jnp.asarray(state.logdensity) + jnp.asarray(
            kinetic_energy_fn(state.momentum, position=state.position)
        )

    return energy


def flip_momentum(state: IntegratorState) -> IntegratorState:
    """Negate momentum at trajectory endpoint to preserve time reversibility."""
    flipped = jax.tree_util.tree_map(lambda m: -m, state.momentum)
    return IntegratorState(
        state.position,
        flipped,
        state.logdensity,
        state.logdensity_grad,
    )


def safe_energy_diff(initial_energy: ArrayLike, new_energy: ArrayLike) -> Array:
    """Return ``H0 - H1`` or ``-inf`` if either energy or the difference is invalid."""
    delta = jnp.asarray(initial_energy) - jnp.asarray(new_energy)
    return jnp.where(jnp.isfinite(delta), delta, jnp.full_like(delta, -jnp.inf))


def proposal_generator(
    energy_fn: Callable[[Any], Array],
) -> tuple[Callable[[Any], Proposal], Callable[[ArrayLike, Any], Proposal]]:
    """Build initial and incremental proposal constructors for trajectory sampling."""

    def new(state: Any) -> Proposal:
        energy = energy_fn(state)
        return Proposal(
            state,
            energy,
            jnp.zeros_like(energy),
            jnp.full_like(energy, -jnp.inf),
        )

    def update(initial_energy: ArrayLike, new_state: Any) -> Proposal:
        new_energy = energy_fn(new_state)
        delta_energy = safe_energy_diff(initial_energy, new_energy)
        sum_log_p_accept = jnp.minimum(delta_energy, jnp.zeros_like(delta_energy))
        return Proposal(new_state, new_energy, delta_energy, sum_log_p_accept)

    return new, update


def progressive_uniform_sampling(
    rng_key: PRNGKey, proposal: Proposal, new_proposal: Proposal
) -> Proposal:
    """Multinomial reservoir update with uniform transition probabilities."""
    p_accept = jax.scipy.special.expit(new_proposal.weight - proposal.weight)
    do_accept = jr.bernoulli(rng_key, p_accept)
    new_weight = jnp.logaddexp(proposal.weight, new_proposal.weight)
    new_sum_log_p_accept = jnp.logaddexp(
        proposal.sum_log_p_accept, new_proposal.sum_log_p_accept
    )
    return jax.lax.cond(
        do_accept,
        lambda: Proposal(
            new_proposal.state,
            new_proposal.energy,
            new_weight,
            new_sum_log_p_accept,
        ),
        lambda: Proposal(
            proposal.state,
            proposal.energy,
            new_weight,
            new_sum_log_p_accept,
        ),
    )


def progressive_biased_sampling(
    rng_key: PRNGKey, proposal: Proposal, new_proposal: Proposal
) -> Proposal:
    """Biased progressive proposal update favoring newly expanded subtrajectories."""
    p_accept = jnp.clip(jnp.exp(new_proposal.weight - proposal.weight), max=1.0)
    do_accept = jr.bernoulli(rng_key, p_accept)
    new_weight = jnp.logaddexp(proposal.weight, new_proposal.weight)
    new_sum_log_p_accept = jnp.logaddexp(
        proposal.sum_log_p_accept, new_proposal.sum_log_p_accept
    )
    return jax.lax.cond(
        do_accept,
        lambda: Proposal(
            new_proposal.state,
            new_proposal.energy,
            new_weight,
            new_sum_log_p_accept,
        ),
        lambda: Proposal(
            proposal.state,
            proposal.energy,
            new_weight,
            new_sum_log_p_accept,
        ),
    )


def static_binomial_sampling(
    rng_key: PRNGKey,
    log_p_accept: ArrayLike,
    proposal: _StateT,
    new_proposal: _StateT,
) -> tuple[_StateT, tuple[Array, Array, None]]:
    """Standard Metropolis-Hastings accept/reject step on log acceptance ratio."""
    p_accept = jnp.clip(jnp.exp(jnp.asarray(log_p_accept)), max=1.0)
    do_accept = jr.bernoulli(rng_key, p_accept)
    selected = jax.lax.cond(do_accept, lambda: new_proposal, lambda: proposal)
    return selected, (do_accept, p_accept, None)


def append_to_trajectory(trajectory: Trajectory, state: Any) -> Trajectory:
    """Append one newly integrated state to the right endpoint of a trajectory."""
    momentum_sum = jax.tree_util.tree_map(
        jnp.add, trajectory.momentum_sum, state.momentum
    )
    return Trajectory(
        trajectory.leftmost_state,
        state,
        momentum_sum,
        trajectory.num_states + jnp.asarray(1, dtype=trajectory.num_states.dtype),
    )


def reorder_trajectories(
    direction: ArrayLike,
    trajectory: Trajectory,
    new_trajectory: Trajectory,
) -> tuple[Trajectory, Trajectory]:
    """Order an existing trajectory and a newly built subtrajectory by time."""
    return jax.lax.cond(
        jnp.asarray(direction) > 0,
        lambda: (trajectory, new_trajectory),
        lambda: (new_trajectory, trajectory),
    )


def merge_trajectories(
    left_trajectory: Trajectory, right_trajectory: Trajectory
) -> Trajectory:
    """Concatenate chronologically ordered left and right trajectories."""
    momentum_sum = jax.tree_util.tree_map(
        jnp.add, left_trajectory.momentum_sum, right_trajectory.momentum_sum
    )
    return Trajectory(
        left_trajectory.leftmost_state,
        right_trajectory.rightmost_state,
        momentum_sum,
        left_trajectory.num_states + right_trajectory.num_states,
    )


# Copyright Contributors to the Pyro project.
# Copyright Contributors to the Numpyro project.
# Copyright 2020- The Blackjax Authors
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
def iterative_uturn_numpyro(
    is_turning: _CheckTurningFn,
) -> tuple[
    Callable[[Any, int], IterativeUTurnState],
    Callable[
        [IterativeUTurnState, PyTree[Any], PyTree[Any], ArrayLike], IterativeUTurnState
    ],
    Callable[[IterativeUTurnState, PyTree[Any], PyTree[Any]], Array],
]:
    """NumPyro iterative O(log L) subtree U-turn checkpointing criterion."""

    def new_state(chain_state: Any, max_num_doublings: int) -> IterativeUTurnState:
        flat, _ = ravel_pytree(chain_state.position)
        checkpoints = jnp.zeros((max_num_doublings, flat.shape[0]), dtype=flat.dtype)
        zero = jnp.asarray(0, dtype=jnp.int32)
        return IterativeUTurnState(checkpoints, checkpoints, zero, zero)

    def _leaf_idx_to_ckpt_idxs(step_index: ArrayLike) -> tuple[Array, Array]:
        n = jnp.asarray(step_index, dtype=jnp.int32)
        idx_max = jnp.bitwise_count(n >> 1).astype(jnp.int32)
        num_subtrees = jnp.bitwise_count((~n & (n + 1)) - 1).astype(jnp.int32)
        idx_min = idx_max - num_subtrees + jnp.asarray(1, dtype=jnp.int32)
        return idx_min, idx_max

    def update_criterion_state(
        checkpoints: IterativeUTurnState,
        momentum_sum: PyTree[Any],
        momentum: PyTree[Any],
        step: ArrayLike,
    ) -> IterativeUTurnState:
        r_ckpts, r_sum_ckpts, _, _ = checkpoints
        ckpt_idx_min, ckpt_idx_max = _leaf_idx_to_ckpt_idxs(step)
        r, _ = ravel_pytree(momentum)
        r_sum, _ = ravel_pytree(momentum_sum)
        r_ckpts, r_sum_ckpts = jax.lax.cond(
            jnp.asarray(step, dtype=jnp.int32) % 2 == 0,
            lambda pair: (
                pair[0].at[ckpt_idx_max].set(r),
                pair[1].at[ckpt_idx_max].set(r_sum),
            ),
            lambda pair: pair,
            (r_ckpts, r_sum_ckpts),
        )
        return IterativeUTurnState(r_ckpts, r_sum_ckpts, ckpt_idx_min, ckpt_idx_max)

    def is_iterative_turning(
        checkpoints: IterativeUTurnState,
        momentum_sum: PyTree[Any],
        momentum: PyTree[Any],
    ) -> Array:
        r, _ = ravel_pytree(momentum)
        r_sum, _ = ravel_pytree(momentum_sum)
        r_ckpts, r_sum_ckpts, idx_min, idx_max = checkpoints

        def body(carry: tuple[Array, Array]) -> tuple[Array, Array]:
            idx, _ = carry
            subtree_r_sum = r_sum - r_sum_ckpts[idx] + r_ckpts[idx]
            turning_now = jnp.asarray(
                is_turning(r_ckpts[idx], r, subtree_r_sum), dtype=jnp.bool_
            )
            return idx - jnp.asarray(1, dtype=jnp.int32), turning_now

        _, turning = jax.lax.while_loop(
            lambda carry: (carry[0] >= idx_min) & ~carry[1],
            body,
            (idx_max, jnp.asarray(False, dtype=jnp.bool_)),
        )
        return turning

    return new_state, update_criterion_state, is_iterative_turning


def hmc_init(position: PyTree[Array], logdensity_fn: _LogDensityFn) -> HMCState:
    """Initialize an HMC or NUTS chain state by evaluating log density and gradient."""
    logdensity, logdensity_grad = jax.value_and_grad(logdensity_fn)(position)
    return HMCState(position, jnp.asarray(logdensity), logdensity_grad)


nuts_init = hmc_init


def build_hmc_kernel(
    *,
    integrator: Callable[
        [_LogDensityFn, _KineticEnergyFn],
        Callable[[IntegratorState, ArrayLike], IntegratorState],
    ] = velocity_verlet,
    divergence_threshold: float = 1000.0,
) -> Callable[
    [
        PRNGKey,
        HMCState,
        _LogDensityFn,
        ArrayLike,
        ArrayLike | EuclideanMetric,
        int | Array,
    ],
    tuple[HMCState, HMCInfo],
]:
    """Build a fixed-trajectory Euclidean HMC transition kernel."""
    threshold = float(divergence_threshold)

    def kernel(
        rng_key: PRNGKey,
        state: HMCState,
        logdensity_fn: _LogDensityFn,
        step_size: ArrayLike,
        inverse_mass_matrix: ArrayLike | EuclideanMetric,
        num_integration_steps: int | Array,
    ) -> tuple[HMCState, HMCInfo]:
        metric = gaussian_euclidean_metric(inverse_mass_matrix)
        step_fn = integrator(logdensity_fn, metric.kinetic_energy)
        energy_fn = hmc_energy(metric.kinetic_energy)

        key_momentum, key_accept = jr.split(rng_key, 2)
        momentum = metric.sample_momentum(key_momentum, state.position)
        initial_state = IntegratorState(
            state.position,
            momentum,
            state.logdensity,
            state.logdensity_grad,
        )
        end_state = jax.lax.fori_loop(
            0,
            num_integration_steps,
            lambda _, current: step_fn(current, step_size),
            initial_state,
        )
        end_state = flip_momentum(end_state)
        initial_energy = energy_fn(initial_state)
        new_energy = energy_fn(end_state)
        delta_energy = safe_energy_diff(initial_energy, new_energy)
        is_diverging = jnp.abs(delta_energy) > threshold
        sampled, (is_accepted, acceptance_rate, _) = static_binomial_sampling(
            key_accept,
            jnp.where(is_diverging, -jnp.inf, delta_energy),
            initial_state,
            end_state,
        )
        next_state = HMCState(
            sampled.position,
            jnp.asarray(sampled.logdensity),
            sampled.logdensity_grad,
        )
        info = HMCInfo(
            momentum=momentum,
            acceptance_rate=acceptance_rate,
            is_accepted=is_accepted,
            is_divergent=is_diverging,
            energy=new_energy,
            proposal=end_state,
            num_integration_steps=jnp.asarray(num_integration_steps, dtype=jnp.int32),
        )
        return next_state, info

    return kernel


def iterative_nuts_proposal(
    integrator: _IntegratorFn,
    kinetic_energy: _KineticEnergyFn,
    uturn_check_fn: _CheckTurningFn,
    max_num_expansions: int = 10,
    divergence_threshold: float = 1000.0,
) -> Callable[[PRNGKey, IntegratorState, ArrayLike], tuple[IntegratorState, NUTSInfo]]:
    """Build an iterative multinomial NUTS trajectory proposal generator."""
    max_expansions = int(max_num_expansions)
    if not 1 <= max_expansions <= 31:
        raise ValueError("max_num_expansions must be in [1, 31].")
    threshold = float(divergence_threshold)
    new_termination_state, update_termination_state, is_criterion_met = (
        iterative_uturn_numpyro(uturn_check_fn)
    )
    energy_fn = hmc_energy(kinetic_energy)
    _, generate_proposal = proposal_generator(energy_fn)

    def integrate_subtrajectory(
        rng_key: PRNGKey,
        initial_state: IntegratorState,
        direction: Array,
        termination_state: IterativeUTurnState,
        max_num_steps: Array,
        step_size: ArrayLike,
        initial_energy: Array,
    ) -> tuple[Proposal, Trajectory, IterativeUTurnState, Array, Array]:
        def keep_integrating(
            loop_state: tuple[_DynamicIntegrationState, tuple[Array, Array]],
        ) -> Array:
            integration_state, (is_diverging, has_terminated) = loop_state
            return (
                (integration_state.step < max_num_steps) & ~has_terminated & ~is_diverging
            )

        def add_one_state(
            loop_state: tuple[_DynamicIntegrationState, tuple[Array, Array]],
        ) -> tuple[_DynamicIntegrationState, tuple[Array, Array]]:
            integration_state, _ = loop_state
            step, current_proposal, current_traj, term_state = integration_state
            proposal_key = jr.fold_in(rng_key, step)
            new_state = integrator(
                current_traj.rightmost_state,
                direction * step_size,
            )
            new_proposal = generate_proposal(initial_energy, new_state)
            is_diverging = jnp.asarray(-new_proposal.weight > threshold, dtype=jnp.bool_)

            new_traj, sampled_proposal = jax.lax.cond(
                step == 0,
                lambda: (
                    Trajectory(
                        new_state,
                        new_state,
                        new_state.momentum,
                        jnp.asarray(1, dtype=jnp.int32),
                    ),
                    new_proposal,
                ),
                lambda: (
                    append_to_trajectory(current_traj, new_state),
                    progressive_uniform_sampling(
                        proposal_key, current_proposal, new_proposal
                    ),
                ),
            )
            next_term_state = update_termination_state(
                term_state,
                new_traj.momentum_sum,
                new_state.momentum,
                step,
            )
            has_terminated = is_criterion_met(
                next_term_state, new_traj.momentum_sum, new_state.momentum
            )
            next_integration = _DynamicIntegrationState(
                step + jnp.asarray(1, dtype=jnp.int32),
                sampled_proposal,
                new_traj,
                next_term_state,
            )
            return next_integration, (is_diverging, has_terminated)

        placeholder_proposal = generate_proposal(initial_energy, initial_state)
        placeholder_trajectory = Trajectory(
            initial_state,
            initial_state,
            initial_state.momentum,
            jnp.asarray(0, dtype=jnp.int32),
        )
        initial_loop = _DynamicIntegrationState(
            jnp.asarray(0, dtype=jnp.int32),
            placeholder_proposal,
            placeholder_trajectory,
            termination_state,
        )
        final_integration, (is_diverging, has_terminated) = jax.lax.while_loop(
            keep_integrating,
            add_one_state,
            (
                initial_loop,
                (
                    jnp.asarray(False, dtype=jnp.bool_),
                    jnp.asarray(False, dtype=jnp.bool_),
                ),
            ),
        )
        _, final_proposal, final_traj, final_term = final_integration
        ordered_traj = jax.lax.cond(
            direction > 0,
            lambda: final_traj,
            lambda: Trajectory(
                final_traj.rightmost_state,
                final_traj.leftmost_state,
                final_traj.momentum_sum,
                final_traj.num_states,
            ),
        )
        return final_proposal, ordered_traj, final_term, is_diverging, has_terminated

    def propose(
        rng_key: PRNGKey,
        initial_state: IntegratorState,
        step_size: ArrayLike,
    ) -> tuple[IntegratorState, NUTSInfo]:
        initial_term = new_termination_state(initial_state, max_expansions)
        initial_energy = energy_fn(initial_state)
        initial_proposal = Proposal(
            initial_state,
            initial_energy,
            jnp.zeros_like(initial_energy),
            jnp.full_like(initial_energy, -jnp.inf),
        )
        initial_trajectory = Trajectory(
            initial_state,
            initial_state,
            initial_state.momentum,
            jnp.asarray(0, dtype=jnp.int32),
        )
        initial_expansion = _DynamicExpansionState(
            jnp.asarray(0, dtype=jnp.int32),
            initial_proposal,
            initial_trajectory,
            initial_term,
        )

        def keep_expanding(
            loop_state: tuple[_DynamicExpansionState, tuple[Array, Array]],
        ) -> Array:
            expansion_state, (is_diverging, is_turning) = loop_state
            return (expansion_state.step < max_expansions) & ~is_diverging & ~is_turning

        def expand_once(
            loop_state: tuple[_DynamicExpansionState, tuple[Array, Array]],
        ) -> tuple[_DynamicExpansionState, tuple[Array, Array]]:
            expansion_state, _ = loop_state
            step, current_proposal, current_traj, term_state = expansion_state
            subkey = jr.fold_in(rng_key, step)
            direction_key, trajectory_key, proposal_key = jr.split(subkey, 3)
            direction = jnp.where(
                jr.bernoulli(direction_key),
                jnp.asarray(1, dtype=jnp.int32),
                jnp.asarray(-1, dtype=jnp.int32),
            )
            start_state = jax.lax.cond(
                direction > 0,
                lambda: current_traj.rightmost_state,
                lambda: current_traj.leftmost_state,
            )
            subtree_steps = jnp.left_shift(jnp.asarray(1, dtype=jnp.int32), step)
            (
                new_proposal,
                new_traj,
                next_term,
                is_diverging,
                is_turning_subtree,
            ) = integrate_subtrajectory(
                trajectory_key,
                start_state,
                direction,
                term_state,
                subtree_steps,
                step_size,
                initial_energy,
            )

            def keep_and_accumulate(_: None) -> Proposal:
                return Proposal(
                    current_proposal.state,
                    current_proposal.energy,
                    current_proposal.weight,
                    jnp.logaddexp(
                        current_proposal.sum_log_p_accept,
                        new_proposal.sum_log_p_accept,
                    ),
                )

            updated_proposal = jax.lax.cond(
                is_diverging | is_turning_subtree,
                keep_and_accumulate,
                lambda _: progressive_biased_sampling(
                    proposal_key, current_proposal, new_proposal
                ),
                operand=None,
            )
            left_traj, right_traj = reorder_trajectories(
                direction, current_traj, new_traj
            )
            merged_traj = merge_trajectories(left_traj, right_traj)
            is_turning_global = jnp.asarray(
                uturn_check_fn(
                    merged_traj.leftmost_state.momentum,
                    merged_traj.rightmost_state.momentum,
                    merged_traj.momentum_sum,
                ),
                dtype=jnp.bool_,
            )
            next_expansion = _DynamicExpansionState(
                step + jnp.asarray(1, dtype=jnp.int32),
                updated_proposal,
                merged_traj,
                next_term,
            )
            return next_expansion, (is_diverging, is_turning_subtree | is_turning_global)

        final_expansion, (is_diverging, is_turning) = jax.lax.while_loop(
            keep_expanding,
            expand_once,
            (
                initial_expansion,
                (
                    jnp.asarray(False, dtype=jnp.bool_),
                    jnp.asarray(False, dtype=jnp.bool_),
                ),
            ),
        )
        num_doublings, sampled_proposal, final_traj, _ = final_expansion
        acceptance_rate = jnp.exp(
            sampled_proposal.sum_log_p_accept
        ) / final_traj.num_states.astype(sampled_proposal.energy.dtype)
        info = NUTSInfo(
            momentum=initial_state.momentum,
            is_divergent=is_diverging,
            is_turning=is_turning,
            energy=sampled_proposal.energy,
            trajectory_leftmost_state=final_traj.leftmost_state,
            trajectory_rightmost_state=final_traj.rightmost_state,
            num_trajectory_expansions=num_doublings,
            num_integration_steps=final_traj.num_states,
            acceptance_rate=acceptance_rate,
        )
        return sampled_proposal.state, info

    return propose


def build_nuts_kernel(
    *,
    integrator: Callable[
        [_LogDensityFn, _KineticEnergyFn],
        Callable[[IntegratorState, ArrayLike], IntegratorState],
    ] = velocity_verlet,
    divergence_threshold: float = 1000.0,
) -> Callable[
    [PRNGKey, HMCState, _LogDensityFn, ArrayLike, ArrayLike | EuclideanMetric, int],
    tuple[HMCState, NUTSInfo],
]:
    """Build a dynamic-tree Euclidean NUTS transition kernel."""
    threshold = float(divergence_threshold)

    def kernel(
        rng_key: PRNGKey,
        state: HMCState,
        logdensity_fn: _LogDensityFn,
        step_size: ArrayLike,
        inverse_mass_matrix: ArrayLike | EuclideanMetric,
        max_num_doublings: int = 10,
    ) -> tuple[HMCState, NUTSInfo]:
        metric = gaussian_euclidean_metric(inverse_mass_matrix)
        step_fn = integrator(logdensity_fn, metric.kinetic_energy)
        propose = iterative_nuts_proposal(
            step_fn,
            metric.kinetic_energy,
            metric.check_turning,
            max_num_doublings,
            threshold,
        )
        key_momentum, key_integrator = jr.split(rng_key, 2)
        momentum = metric.sample_momentum(key_momentum, state.position)
        integrator_state = IntegratorState(
            state.position,
            momentum,
            state.logdensity,
            state.logdensity_grad,
        )
        proposed, info = propose(key_integrator, integrator_state, step_size)
        next_state = HMCState(
            proposed.position,
            jnp.asarray(proposed.logdensity),
            proposed.logdensity_grad,
        )
        return next_state, info

    return kernel


def build_schedule(
    num_steps: int,
    initial_buffer_size: int = 75,
    final_buffer_size: int = 50,
    first_window_size: int = 25,
) -> tuple[Array, Array]:
    """Build Stan's three-stage fast/slow/fast warmup schedule.

    Returns ``(stages, window_ends)`` with ``stages[t] in {0 (fast), 1 (slow)}``
    and ``window_ends[t] == True`` on the final step of each slow covariance window.
    """
    steps = int(num_steps)
    if steps < 0:
        raise ValueError("num_steps must be non-negative.")
    stages: list[int] = []
    ends: list[bool] = []
    if steps < 20:
        stages = [0] * steps
        ends = [False] * steps
    else:
        init_buf = int(initial_buffer_size)
        final_buf = int(final_buffer_size)
        first_win = int(first_window_size)
        if init_buf < 0 or final_buf < 0 or first_win <= 0:
            raise ValueError(
                "Warmup buffers must be non-negative and the first window positive."
            )
        if init_buf + first_win + final_buf > steps:
            init_buf = int(0.15 * steps)
            final_buf = int(0.10 * steps)
            first_win = steps - init_buf - final_buf

        stages.extend([0] * init_buf)
        ends.extend([False] * init_buf)

        final_buffer_start = steps - final_buf
        next_window_size = first_win
        next_window_start = init_buf
        while next_window_start < final_buffer_start:
            current_start = next_window_start
            current_size = next_window_size
            if 3 * current_size <= final_buffer_start - current_start:
                next_window_size = 2 * current_size
            else:
                current_size = final_buffer_start - current_start
            next_window_start = current_start + current_size
            stages.extend([1] * current_size)
            ends.extend([False] * (current_size - 1))
            ends.append(True)

        remaining = steps - final_buffer_start
        stages.extend([0] * remaining)
        ends.extend([False] * remaining)

    return (
        jnp.asarray(stages, dtype=jnp.int32),
        jnp.asarray(ends, dtype=jnp.bool_),
    )


def dual_averaging(
    target_acceptance_rate: float,
    *,
    t0: int = 10,
    gamma: float = 0.05,
    kappa: float = 0.75,
) -> tuple[
    Callable[[ArrayLike, jnp.dtype[Any]], DualAveragingState],
    Callable[[DualAveragingState, Array], DualAveragingState],
    Callable[[DualAveragingState], Array],
]:
    """Nesterov primal-dual averaging for Hamiltonian step-size adaptation."""
    target = float(target_acceptance_rate)
    t0_val = float(t0)
    gamma_val = float(gamma)
    kappa_val = float(kappa)

    def init(initial_step_size: ArrayLike, dtype: jnp.dtype[Any]) -> DualAveragingState:
        eps0 = jnp.asarray(initial_step_size, dtype=dtype)
        return DualAveragingState(
            log_step_size=jnp.log(eps0),
            log_step_size_avg=jnp.log(eps0),
            step=jnp.asarray(1, dtype=jnp.int32),
            avg_error=jnp.zeros((), dtype=dtype),
            mu=jnp.log(eps0) + jnp.asarray(math.log(10.0), dtype=dtype),
        )

    def update(
        da_state: DualAveragingState, acceptance_rate: Array
    ) -> DualAveragingState:
        dtype = da_state.log_step_size.dtype
        accept = jnp.where(
            jnp.isfinite(acceptance_rate),
            acceptance_rate.astype(dtype),
            jnp.zeros((), dtype=dtype),
        )
        gradient = jnp.asarray(target, dtype=dtype) - accept
        step_f = da_state.step.astype(dtype)
        reg_step = step_f + jnp.asarray(t0_val, dtype=dtype)
        eta_t = step_f ** jnp.asarray(-kappa_val, dtype=dtype)
        avg_error = (
            jnp.asarray(1.0, dtype=dtype) - jnp.asarray(1.0, dtype=dtype) / reg_step
        ) * da_state.avg_error + gradient / reg_step
        log_step_size = (
            da_state.mu
            - (jnp.sqrt(step_f) / jnp.asarray(gamma_val, dtype=dtype)) * avg_error
        )
        log_step_size_avg = (
            eta_t * log_step_size
            + (jnp.asarray(1.0, dtype=dtype) - eta_t) * da_state.log_step_size_avg
        )
        return DualAveragingState(
            log_step_size=log_step_size,
            log_step_size_avg=log_step_size_avg,
            step=da_state.step + jnp.asarray(1, dtype=jnp.int32),
            avg_error=avg_error,
            mu=da_state.mu,
        )

    def final(da_state: DualAveragingState) -> Array:
        return jnp.exp(da_state.log_step_size_avg)

    return init, update, final


def _welford_init(
    num_dims: int, *, is_diagonal: bool, dtype: jnp.dtype[Any]
) -> WelfordState:
    mean = jnp.zeros((num_dims,), dtype=dtype)
    m2 = (
        jnp.zeros((num_dims,), dtype=dtype)
        if is_diagonal
        else jnp.zeros((num_dims, num_dims), dtype=dtype)
    )
    return WelfordState(mean=mean, m2=m2, sample_size=jnp.asarray(0, dtype=jnp.int32))


def _welford_update(
    state: WelfordState, flat_position: Array, *, is_diagonal: bool
) -> WelfordState:
    next_count = state.sample_size + jnp.asarray(1, dtype=jnp.int32)
    count_f = next_count.astype(state.mean.dtype)
    delta = flat_position.astype(state.mean.dtype) - state.mean
    next_mean = state.mean + delta / count_f
    updated_delta = flat_position.astype(state.mean.dtype) - next_mean
    next_m2 = (
        state.m2 + delta * updated_delta
        if is_diagonal
        else state.m2 + jnp.outer(delta, delta) * (1.0 - 1.0 / count_f)
    )
    return WelfordState(mean=next_mean, m2=next_m2, sample_size=next_count)


def _welford_final(state: WelfordState, *, is_diagonal: bool) -> Array:
    dtype = state.mean.dtype
    num_dims = state.mean.shape[0]
    count_f = state.sample_size.astype(dtype)
    safe_dof = jnp.maximum(
        count_f - jnp.asarray(1.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype)
    )
    sample_cov = state.m2 / safe_dof
    denom = count_f + jnp.asarray(5.0, dtype=dtype)
    scaled_cov = (count_f / denom) * sample_cov
    shrink = (jnp.asarray(5.0, dtype=dtype) / denom) * jnp.asarray(1e-3, dtype=dtype)
    identity = (
        jnp.ones((num_dims,), dtype=dtype)
        if is_diagonal
        else jnp.eye(num_dims, dtype=dtype)
    )
    shrunk = scaled_cov + shrink * identity
    return jnp.where(state.sample_size > 1, shrunk, identity)


def window_adaptation(
    algorithm: Literal["nuts", "hmc"],
    logdensity_fn: _LogDensityFn,
    *,
    is_mass_matrix_diagonal: bool = True,
    initial_step_size: float = 1.0,
    target_acceptance_rate: float = 0.80,
    **extra_parameters: Any,
) -> WindowAdaptation:
    """Build a Stan three-stage window adaptation runner for HMC or NUTS."""
    if algorithm not in ("nuts", "hmc"):
        raise ValueError(f"Unsupported Hamiltonian algorithm {algorithm!r}.")
    is_diag = bool(is_mass_matrix_diagonal)
    da_init, da_update, da_final = dual_averaging(target_acceptance_rate)
    if algorithm == "nuts":
        nuts_kernel = build_nuts_kernel()
        max_doublings = int(extra_parameters.get("max_num_doublings", 10))

        def step_chain(
            rng_key: PRNGKey,
            state: HMCState,
            step_size: Array,
            inverse_mass_matrix: Array,
        ) -> tuple[HMCState, Array]:
            next_state, info = nuts_kernel(
                rng_key,
                state,
                logdensity_fn,
                step_size,
                inverse_mass_matrix,
                max_doublings,
            )
            return next_state, info.acceptance_rate

    else:
        hmc_kernel = build_hmc_kernel()
        num_integration_steps = int(extra_parameters["num_integration_steps"])

        def step_chain(
            rng_key: PRNGKey,
            state: HMCState,
            step_size: Array,
            inverse_mass_matrix: Array,
        ) -> tuple[HMCState, Array]:
            next_state, info = hmc_kernel(
                rng_key,
                state,
                logdensity_fn,
                step_size,
                inverse_mass_matrix,
                num_integration_steps,
            )
            return next_state, info.acceptance_rate

    def run(
        rng_key: PRNGKey,
        position: PyTree[Array],
        num_steps: int = 1000,
    ) -> tuple[AdaptationResults, WindowAdaptationState]:
        flat_pos, _ = ravel_pytree(position)
        num_dims = flat_pos.shape[0]
        dtype = (
            flat_pos.dtype
            if jnp.issubdtype(flat_pos.dtype, jnp.floating)
            else jnp.dtype(jnp.float64)
        )
        initial_imm = (
            jnp.ones((num_dims,), dtype=dtype)
            if is_diag
            else jnp.eye(num_dims, dtype=dtype)
        )
        init_imm_state = MassMatrixAdaptationState(
            inverse_mass_matrix=initial_imm,
            welford_state=_welford_init(num_dims, is_diagonal=is_diag, dtype=dtype),
        )
        init_ss_state = da_init(initial_step_size, dtype)
        init_adapt_state = WindowAdaptationState(
            ss_state=init_ss_state,
            imm_state=init_imm_state,
            step_size=jnp.asarray(initial_step_size, dtype=dtype),
            inverse_mass_matrix=initial_imm,
        )
        init_chain_state = hmc_init(position, logdensity_fn)

        def fast_update(
            adapt_state: WindowAdaptationState,
            flat_position: Array,
            acceptance_rate: Array,
        ) -> WindowAdaptationState:
            del flat_position
            next_ss = da_update(adapt_state.ss_state, acceptance_rate)
            return WindowAdaptationState(
                ss_state=next_ss,
                imm_state=adapt_state.imm_state,
                step_size=jnp.exp(next_ss.log_step_size),
                inverse_mass_matrix=adapt_state.inverse_mass_matrix,
            )

        def slow_update(
            adapt_state: WindowAdaptationState,
            flat_position: Array,
            acceptance_rate: Array,
        ) -> WindowAdaptationState:
            next_welford = _welford_update(
                adapt_state.imm_state.welford_state,
                flat_position,
                is_diagonal=is_diag,
            )
            next_imm_state = MassMatrixAdaptationState(
                inverse_mass_matrix=adapt_state.imm_state.inverse_mass_matrix,
                welford_state=next_welford,
            )
            next_ss = da_update(adapt_state.ss_state, acceptance_rate)
            return WindowAdaptationState(
                ss_state=next_ss,
                imm_state=next_imm_state,
                step_size=jnp.exp(next_ss.log_step_size),
                inverse_mass_matrix=adapt_state.inverse_mass_matrix,
            )

        def finalize_slow_window(
            adapt_state: WindowAdaptationState,
        ) -> WindowAdaptationState:
            next_imm = _welford_final(
                adapt_state.imm_state.welford_state, is_diagonal=is_diag
            )
            reset_welford = _welford_init(num_dims, is_diagonal=is_diag, dtype=dtype)
            next_imm_state = MassMatrixAdaptationState(
                inverse_mass_matrix=next_imm,
                welford_state=reset_welford,
            )
            next_ss = da_init(da_final(adapt_state.ss_state), dtype)
            return WindowAdaptationState(
                ss_state=next_ss,
                imm_state=next_imm_state,
                step_size=jnp.exp(next_ss.log_step_size),
                inverse_mass_matrix=next_imm,
            )

        def one_step(
            carry: tuple[HMCState, WindowAdaptationState],
            xs: tuple[PRNGKey, Array, Array],
        ) -> tuple[tuple[HMCState, WindowAdaptationState], None]:
            step_key, stage, is_window_end = xs
            chain_state, adapt_state = carry
            next_chain_state, acceptance_rate = step_chain(
                step_key,
                chain_state,
                adapt_state.step_size,
                adapt_state.inverse_mass_matrix,
            )
            flat_next, _ = ravel_pytree(next_chain_state.position)
            updated_adapt = jax.lax.switch(
                stage,
                (fast_update, slow_update),
                adapt_state,
                flat_next,
                acceptance_rate,
            )
            updated_adapt = jax.lax.cond(
                is_window_end,
                finalize_slow_window,
                lambda state: state,
                updated_adapt,
            )
            return (next_chain_state, updated_adapt), None

        stages, window_ends = build_schedule(num_steps)
        keys = jr.split(rng_key, int(num_steps))
        (final_chain_state, final_adapt_state), _ = jax.jit(
            lambda carry, inputs: jax.lax.scan(one_step, carry, inputs)
        )((init_chain_state, init_adapt_state), (keys, stages, window_ends))

        final_step_size = da_final(final_adapt_state.ss_state)
        final_imm = final_adapt_state.imm_state.inverse_mass_matrix
        parameters = {
            **extra_parameters,
            "step_size": final_step_size,
            "inverse_mass_matrix": final_imm,
        }
        return AdaptationResults(final_chain_state, parameters), final_adapt_state

    return WindowAdaptation(run=run)


__all__ = [
    "AdaptationResults",
    "DualAveragingState",
    "EuclideanMetric",
    "HMCInfo",
    "HMCState",
    "IntegratorState",
    "IterativeUTurnState",
    "MassMatrixAdaptationState",
    "NUTSInfo",
    "Proposal",
    "Trajectory",
    "WelfordState",
    "WindowAdaptation",
    "WindowAdaptationState",
    "append_to_trajectory",
    "build_hmc_kernel",
    "build_nuts_kernel",
    "build_schedule",
    "dual_averaging",
    "flip_momentum",
    "gaussian_euclidean_metric",
    "hmc_energy",
    "hmc_init",
    "iterative_nuts_proposal",
    "iterative_uturn_numpyro",
    "merge_trajectories",
    "nuts_init",
    "progressive_biased_sampling",
    "progressive_uniform_sampling",
    "proposal_generator",
    "reorder_trajectories",
    "safe_energy_diff",
    "static_binomial_sampling",
    "velocity_verlet",
    "window_adaptation",
]
