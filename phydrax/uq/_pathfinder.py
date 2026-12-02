#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Parts of the Pathfinder approximation adapted and modified from BlackJAX 1.7.1,
# Apache License 2.0. Copyright 2020- The Blackjax Authors.
#

"""Native JAX Pathfinder variational inference (Zhang et al. 2022)."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
from jax import Array
from jax.flatten_util import ravel_pytree

from phydrax.typing import PRNGKey, PyTree

from .._frozendict import frozendict
from .._strict import StrictModule
from ..optim._group_layout import OptimizerGroupLayout
from ..optim._iterative._globalization import (
    strong_wolfe_line_search,
    StrongWolfeLineSearch,
)
from ..optim._lbfgs_kernel import (
    admit_lbfgs_pair,
    append_lbfgs_pair,
    initial_lbfgs_history,
    lbfgs_direction,
    lbfgs_pair_curvature,
    LBFGSHistory,
    reset_lbfgs_history,
)
from ._posterior import PosteriorProblem
from ._posterior_predictive import (
    predict_from_position_samples,
    sample_observations_from_position_samples,
)
from ._predictive import PredictiveField


_SINGLE_GROUP = OptimizerGroupLayout()


class PathfinderState(NamedTuple):
    """Gaussian approximation along a Pathfinder L-BFGS trajectory."""

    elbo: Array
    position: PyTree[Array]
    grad_position: PyTree[Array]
    alpha: Array
    beta: Array
    gamma: Array


class PathfinderInfo(NamedTuple):
    """Full trajectory of candidate approximations explored by Pathfinder."""

    path: PathfinderState
    optimization_steps: Array


class _LBFGSPathRecord(NamedTuple):
    x: Array
    f: Array
    g: Array
    alpha: Array
    update_mask: Array


def _lbfgs_recover_alpha(
    alpha_prev: Array, s_l: Array, z_l: Array, /, *, epsilon: float = 1e-12
) -> tuple[Array, Array]:
    """Zhang et al. (2022) Algorithm 3 diagonal inverse-Hessian update."""

    def compute_next() -> Array:
        a = jnp.sum(alpha_prev * z_l * z_l)
        b = jnp.dot(z_l, s_l)
        c = jnp.sum((s_l * s_l) / alpha_prev)
        inv_alpha = (
            a / (b * alpha_prev)
            + (z_l * z_l) / b
            - (a * s_l * s_l) / (b * c * alpha_prev * alpha_prev)
        )
        return jnp.asarray(1.0, dtype=alpha_prev.dtype) / inv_alpha

    pred = jnp.dot(s_l, z_l) > (
        jnp.asarray(epsilon, dtype=alpha_prev.dtype) * jnp.linalg.norm(z_l)
    )
    candidate = jax.lax.cond(pred, compute_next, lambda: alpha_prev)
    valid = pred & jnp.all(jnp.isfinite(candidate)) & jnp.all(candidate > 0.0)
    alpha_next = jnp.where(valid, candidate, alpha_prev)
    return alpha_next, valid


def _lbfgs_inverse_hessian_factors(
    s_mat: Array, z_mat: Array, alpha: Array
) -> tuple[Array, Array]:
    """Zhang et al. (2022) Formula II.2 factored inverse Hessian without matrix inversion."""
    dtype = alpha.dtype
    history_width = s_mat.shape[-1]
    s_t_z = s_mat.T @ z_mat
    eta = jnp.diag(s_t_z)
    # Only inactive padded columns need an artificial pivot.
    diag_shift = (eta == 0.0).astype(dtype)
    r_mat = jnp.triu(s_t_z) + jnp.diag(diag_shift)

    beta = jnp.hstack((alpha[:, None] * z_mat, s_mat))
    eye_m = jnp.eye(history_width, dtype=dtype)
    minv_r = -jsp.linalg.solve_triangular(r_mat, eye_m, lower=False)
    sqrt_alpha_z = jnp.sqrt(alpha)[:, None] * z_mat
    block_dd = minv_r.T @ (sqrt_alpha_z.T @ sqrt_alpha_z + jnp.diag(eta)) @ minv_r
    zeros_m = jnp.zeros((history_width, history_width), dtype=dtype)
    gamma = jnp.block([[zeros_m, minv_r], [minv_r.T, block_dd]])
    return beta, gamma


def _bfgs_sample(
    rng_key: PRNGKey,
    num_samples: int,
    position: Array,
    grad_position: Array,
    alpha: Array,
    beta: Array,
    gamma: Array,
) -> tuple[Array, Array]:
    """Zhang et al. (2022) Algorithm 4 low-rank multivariate normal sampling."""
    dtype = alpha.dtype
    param_dims = beta.shape[0]
    sqrt_alpha = jnp.sqrt(alpha)
    q_mat, r_mat = jnp.linalg.qr(beta / sqrt_alpha[:, None], mode="reduced")
    rank = r_mat.shape[0]
    eye_r = jnp.eye(rank, dtype=dtype)
    inner = eye_r + r_mat @ gamma @ r_mat.T
    inner = jnp.asarray(0.5, dtype=dtype) * (inner + inner.T)
    chol = jsp.linalg.cholesky(inner, lower=True)

    logdet = jnp.sum(jnp.log(alpha)) + jnp.asarray(2.0, dtype=dtype) * jnp.sum(
        jnp.log(jnp.diag(chol))
    )
    mu = position + alpha * grad_position + beta @ (gamma @ (beta.T @ grad_position))

    u = jr.normal(rng_key, (num_samples, param_dims), dtype=dtype)
    transform = ((u @ q_mat) @ (chol - eye_r).T) @ q_mat.T + u
    phi = mu[None, :] + transform * sqrt_alpha[None, :]

    squared_norm = jnp.sum(u * u, axis=-1)
    log_two_pi = jnp.log(jnp.asarray(2.0 * jnp.pi, dtype=dtype))
    log_q = jnp.asarray(-0.5, dtype=dtype) * (
        logdet + squared_norm + jnp.asarray(param_dims, dtype=dtype) * log_two_pi
    )
    return phi, log_q


def _trace_lbfgs_path(
    objective_fn: Callable[[Array], Array],
    x0: Array,
    *,
    maxiter: int,
    maxcor: int,
    gtol: float,
    ftol: float,
    maxls: int,
) -> tuple[Array, _LBFGSPathRecord]:
    """Run native L-BFGS with strong-Wolfe globalization and record the full path."""
    dtype = x0.dtype
    value_and_grad = jax.value_and_grad(objective_fn)
    val0, grad0 = value_and_grad(x0)
    history0 = initial_lbfgs_history(x0, maxcor, _SINGLE_GROUP, dtype)
    policy = StrongWolfeLineSearch(maximum_steps=maxls)

    initial_record = _LBFGSPathRecord(
        x=x0,
        f=val0,
        g=grad0,
        alpha=jnp.ones_like(x0),
        update_mask=jnp.asarray(False),
    )
    initial_active = jnp.linalg.norm(grad0) > jnp.asarray(gtol, dtype=dtype)

    def active_step(
        carry: tuple[Array, Array, Array, LBFGSHistory, _LBFGSPathRecord, Array, Array],
    ) -> tuple[Array, Array, Array, LBFGSHistory, _LBFGSPathRecord, Array, Array]:
        x, val, grad, history, prev_record, iter_num, _ = carry
        raw_direction = lbfgs_direction(grad, history, _SINGLE_GROUP)
        directional = jnp.dot(grad, raw_direction)
        valid_dir = (
            jnp.all(jnp.isfinite(raw_direction))
            & jnp.isfinite(directional)
            & (directional < 0.0)
        )
        direction = jnp.where(valid_dir, raw_direction, -grad)
        history = reset_lbfgs_history(history, jnp.asarray([~valid_dir], dtype=jnp.bool_))
        search = strong_wolfe_line_search(
            value_and_grad,
            x,
            val,
            grad,
            direction,
            step=lambda p, d, rate: p + rate * d,
            contains=lambda p: jnp.all(jnp.isfinite(p)),
            policy=policy,
        )
        accepted = search.accepted
        x_next = jnp.where(accepted, search.parameters, x)
        val_next = jnp.where(accepted, search.value, val)
        grad_next = jnp.where(accepted, search.gradient, grad)
        s_l = x_next - x
        z_l = grad_next - grad

        curv, s_sq, z_sq = lbfgs_pair_curvature(s_l, z_l, _SINGLE_GROUP)
        admitted = jnp.broadcast_to(accepted, (1,)) & admit_lbfgs_pair(
            curv, s_sq, z_sq, 1e-12
        )
        next_history = append_lbfgs_pair(
            history, s_l, z_l, curv, z_sq, admitted, _SINGLE_GROUP
        )
        alpha_next, mask_next = _lbfgs_recover_alpha(prev_record.alpha, s_l, z_l)
        alpha_next = jnp.where(accepted, alpha_next, prev_record.alpha)
        mask_next = jnp.where(
            accepted, mask_next, jnp.zeros_like(prev_record.update_mask)
        )
        next_record = _LBFGSPathRecord(
            x=x_next,
            f=val_next,
            g=grad_next,
            alpha=alpha_next,
            update_mask=mask_next,
        )
        next_iter = iter_num + accepted.astype(jnp.int32)
        scale = jnp.maximum(
            jnp.maximum(jnp.abs(val), jnp.abs(val_next)),
            jnp.asarray(1.0, dtype=dtype),
        )
        f_delta = jnp.abs(val - val_next) / scale
        still_active = (
            accepted
            & (jnp.linalg.norm(grad_next) > jnp.asarray(gtol, dtype=dtype))
            & (f_delta > jnp.asarray(ftol, dtype=dtype))
        )
        return (
            x_next,
            val_next,
            grad_next,
            next_history,
            next_record,
            next_iter,
            still_active,
        )

    def scan_body(
        carry: tuple[Array, Array, Array, LBFGSHistory, _LBFGSPathRecord, Array, Array],
        _: None,
    ) -> tuple[
        tuple[Array, Array, Array, LBFGSHistory, _LBFGSPathRecord, Array, Array],
        _LBFGSPathRecord,
    ]:
        next_carry = jax.lax.cond(
            carry[6],
            active_step,
            lambda state: state,
            carry,
        )
        return next_carry, next_carry[4]

    final_carry, tail_records = jax.lax.scan(
        scan_body,
        (
            x0,
            val0,
            grad0,
            history0,
            initial_record,
            jnp.asarray(0, dtype=jnp.int32),
            initial_active,
        ),
        None,
        length=maxiter,
    )
    full_path = jax.tree_util.tree_map(
        lambda first, rest: jnp.concatenate((first[None, ...], rest), axis=0),
        initial_record,
        tail_records,
    )
    return final_carry[5], full_path


def _pathfinder_approximate(
    rng_key: PRNGKey,
    logdensity_fn: Callable[[PyTree[Any]], Array],
    initial_position: PyTree[Array],
    *,
    num_samples: int,
    maxiter: int,
    maxcor: int,
    maxls: int,
    gtol: float,
    ftol: float,
) -> tuple[PathfinderState, PathfinderInfo]:
    """Zhang et al. (2022) Algorithm 1 path-ELBO optimization and Gaussian selection."""
    x0, unravel_fn = ravel_pytree(initial_position)

    def objective_fn(flat_x: Array) -> Array:
        return -jnp.asarray(logdensity_fn(unravel_fn(flat_x)))

    iter_num, history = _trace_lbfgs_path(
        objective_fn,
        x0,
        maxiter=maxiter,
        maxcor=maxcor,
        gtol=gtol,
        ftol=ftol,
        maxls=maxls,
    )
    positions = history.x
    # Store target log-density gradient (negated objective gradient) per Algorithm 4.
    logdensity_grads = -history.g
    alphas = history.alpha
    admitted = history.update_mask[1:]
    included = jnp.concatenate(
        (jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(admitted, dtype=jnp.int32))
    )
    admitted_indices = jnp.nonzero(admitted, size=maxiter)[0]
    s_diffs = jnp.diff(positions, axis=0)
    z_diffs = jnp.diff(history.g, axis=0)
    offsets = jnp.arange(-maxcor, 0, dtype=jnp.int32)

    def evaluate_path_point(
        index: Array, point_key: PRNGKey
    ) -> tuple[Array, Array, Array]:
        slots = included[index] + offsets
        selected = admitted_indices[jnp.maximum(slots, 0)]
        s_win = jnp.where(slots[:, None] >= 0, s_diffs[selected], 0.0)
        z_win = jnp.where(slots[:, None] >= 0, z_diffs[selected], 0.0)
        theta = positions[index]
        theta_grad = logdensity_grads[index]
        alpha_l = alphas[index]

        beta, gamma = _lbfgs_inverse_hessian_factors(s_win.T, z_win.T, alpha_l)
        phi, log_q = _bfgs_sample(
            point_key,
            num_samples,
            theta,
            theta_grad,
            alpha_l,
            beta,
            gamma,
        )
        log_p = -jax.vmap(objective_fn)(phi)
        elbo = jnp.mean(log_p - log_q)
        return elbo, beta, gamma

    path_size = maxiter + 1
    point_keys = jr.split(rng_key, path_size)
    path_indices = jnp.arange(path_size, dtype=jnp.int32)
    elbos, betas, gammas = jax.vmap(evaluate_path_point)(path_indices, point_keys)
    valid_mask = (path_indices <= iter_num) & jnp.isfinite(elbos)
    masked_elbos = jnp.where(
        valid_mask,
        elbos,
        jnp.asarray(-jnp.inf, dtype=elbos.dtype),
    )

    unravel_mapped = jax.vmap(unravel_fn)
    path_state = PathfinderState(
        elbo=masked_elbos,
        position=unravel_mapped(positions),
        grad_position=unravel_mapped(logdensity_grads),
        alpha=alphas,
        beta=betas,
        gamma=gammas,
    )
    best_index = jnp.argmax(masked_elbos)
    best_state = jax.tree_util.tree_map(lambda leaf: leaf[best_index], path_state)
    return best_state, PathfinderInfo(path=path_state, optimization_steps=iter_num)


def _pathfinder_sample(
    rng_key: PRNGKey,
    state: PathfinderState,
    num_samples: int,
) -> tuple[PyTree[Array], Array]:
    flat_position, unravel_fn = ravel_pytree(state.position)
    flat_grad, _ = ravel_pytree(state.grad_position)
    phi, log_q = _bfgs_sample(
        rng_key,
        num_samples,
        flat_position,
        flat_grad,
        state.alpha,
        state.beta,
        state.gamma,
    )
    return jax.vmap(unravel_fn)(phi), log_q


class PathfinderResult(StrictModule):
    """L-BFGS-path Gaussian approximation and coherent posterior draws."""

    problem: PosteriorProblem
    state: Any
    path: Any
    samples: PyTree[Array]
    unconstrained_samples: PyTree[Array]
    log_density: Array
    log_approximation_density: Array
    root_key: Array
    approximation_duration_seconds: float = eqx.field(static=True)
    sampling_duration_seconds: float = eqx.field(static=True)
    sample_memory_bytes: int = eqx.field(static=True)
    optimization_steps: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        problem: PosteriorProblem,
        state: Any,
        path: Any,
        samples: PyTree[Array],
        unconstrained_samples: PyTree[Array],
        log_density: Array,
        log_approximation_density: Array,
        root_key: Array,
        approximation_duration_seconds: float,
        sampling_duration_seconds: float,
        optimization_steps: int,
    ) -> None:
        self.problem = problem
        self.state = state
        self.path = path
        self.samples = samples
        self.unconstrained_samples = unconstrained_samples
        self.log_density = jnp.asarray(log_density)
        self.log_approximation_density = jnp.asarray(log_approximation_density)
        self.root_key = jnp.asarray(root_key)
        self.approximation_duration_seconds = float(approximation_duration_seconds)
        self.sampling_duration_seconds = float(sampling_duration_seconds)
        self.sample_memory_bytes = _tree_nbytes(samples) + _tree_nbytes(
            unconstrained_samples
        )
        self.optimization_steps = int(optimization_steps)

    @property
    def elbo(self) -> Array:
        """Monte Carlo ELBO of the selected path location."""
        return jnp.asarray(self.state.elbo)

    @property
    def num_samples(self) -> int:
        return self.log_density.shape[0]

    @property
    def importance_log_weights(self) -> Array:
        """Unnormalized target-to-approximation log density ratios."""
        return self.log_density - self.log_approximation_density

    @property
    def duration_seconds(self) -> float:
        return self.approximation_duration_seconds + self.sampling_duration_seconds

    def sample_approximation(
        self,
        key: Array,
        /,
        *,
        num_samples: int,
        constrained: bool = True,
    ) -> PyTree[Array]:
        """Draw fresh samples from the selected Pathfinder approximation."""
        count = int(num_samples)
        if count <= 0:
            raise ValueError("num_samples must be positive.")
        positions, _ = _pathfinder_sample(key, self.state, count)
        if constrained:
            return self.problem.parameter_space.constrain(positions)
        return positions

    def predict(
        self,
        *args: Any,
        batch_size: int | None = None,
        valid_policy: Literal["record", "raise"] = "record",
        **kwargs: Any,
    ) -> PredictiveField | frozendict[str, PredictiveField]:
        """Evaluate latent predictions while retaining the draw dimension."""
        return predict_from_position_samples(
            self.problem,
            self.unconstrained_samples,
            *args,
            sample_dims=("__phydra_uq_draw",),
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
        """Draw conditional measurements for every Pathfinder parameter draw."""
        return sample_observations_from_position_samples(
            self.problem,
            key,
            self.unconstrained_samples,
            *args,
            sample_dims=("__phydra_uq_draw",),
            sample_sources=("epistemic",),
            num_observation_samples=num_observation_samples,
            batch_size=batch_size,
            valid_policy=valid_policy,
            observation_dim=observation_dim,
            **kwargs,
        )


def fit_pathfinder(
    problem: PosteriorProblem,
    /,
    *,
    key: Array,
    num_samples: int = 1_000,
    num_elbo_samples: int = 200,
    initial_position: PyTree[Array] | None = None,
    max_steps: int = 100,
    history_size: int = 10,
    max_line_search_steps: int = 1_000,
    gradient_tolerance: float = 1e-8,
    relative_objective_tolerance: float = 1e-5,
) -> PathfinderResult:
    """Fit native Pathfinder and draw from its best local Gaussian approximation."""
    if not isinstance(problem, PosteriorProblem):
        raise TypeError("problem must be a PosteriorProblem.")
    draws = int(num_samples)
    elbo_draws = int(num_elbo_samples)
    steps = int(max_steps)
    history = int(history_size)
    line_search_steps = int(max_line_search_steps)
    if draws <= 0:
        raise ValueError("num_samples must be positive.")
    if elbo_draws <= 0:
        raise ValueError("num_elbo_samples must be positive.")
    if steps <= 0 or history <= 0 or line_search_steps <= 0:
        raise ValueError(
            "max_steps, history_size, and max_line_search_steps must be positive."
        )
    gtol = float(gradient_tolerance)
    ftol = float(relative_objective_tolerance)
    if not math.isfinite(gtol) or gtol < 0.0:
        raise ValueError("gradient_tolerance must be finite and non-negative.")
    if not math.isfinite(ftol) or ftol < 0.0:
        raise ValueError("relative_objective_tolerance must be finite and non-negative.")

    position = problem.initial_position if initial_position is None else initial_position
    problem.parameter_space.constrain(position)
    initial_value, initial_gradient = jax.value_and_grad(problem.log_density)(position)
    if not bool(jnp.isfinite(initial_value)) or any(
        bool(jnp.any(~jnp.isfinite(jnp.asarray(leaf))))
        for leaf in jax.tree_util.tree_leaves(initial_gradient)
    ):
        raise FloatingPointError(
            "Initial Pathfinder log density and gradient must be finite."
        )

    approximation_key, sample_key = jr.split(key)
    started = time.perf_counter()
    state, info = jax.jit(
        lambda approx_key, init_pos: _pathfinder_approximate(
            approx_key,
            problem.log_density,
            init_pos,
            num_samples=elbo_draws,
            maxiter=steps,
            maxcor=history,
            maxls=line_search_steps,
            gtol=gtol,
            ftol=ftol,
        )
    )(approximation_key, position)
    jax.block_until_ready(state.elbo)
    approximation_duration = time.perf_counter() - started
    if not bool(jnp.isfinite(state.elbo)):
        raise FloatingPointError("Pathfinder did not produce a finite ELBO.")

    sampling_started = time.perf_counter()
    unconstrained_samples, log_q = jax.jit(
        lambda draw_key, current_state: _pathfinder_sample(draw_key, current_state, draws)
    )(sample_key, state)
    log_density = jax.vmap(problem.log_density)(unconstrained_samples)
    samples = problem.parameter_space.constrain(unconstrained_samples)
    jax.block_until_ready(log_density)
    sampling_duration = time.perf_counter() - sampling_started
    if not bool(jnp.all(jnp.isfinite(log_density))) or not bool(
        jnp.all(jnp.isfinite(log_q))
    ):
        raise FloatingPointError("Pathfinder produced non-finite posterior draws.")

    return PathfinderResult(
        problem=problem,
        state=state,
        path=info.path,
        samples=samples,
        unconstrained_samples=unconstrained_samples,
        log_density=log_density,
        log_approximation_density=log_q,
        root_key=key,
        approximation_duration_seconds=approximation_duration,
        sampling_duration_seconds=sampling_duration,
        optimization_steps=int(info.optimization_steps),
    )


def _tree_nbytes(tree: PyTree[Any], /) -> int:
    return sum(
        jnp.asarray(leaf).nbytes
        for leaf in jax.tree_util.tree_leaves(tree)
        if eqx.is_array(leaf)
    )


__all__ = [
    "PathfinderInfo",
    "PathfinderResult",
    "PathfinderState",
    "fit_pathfinder",
]
