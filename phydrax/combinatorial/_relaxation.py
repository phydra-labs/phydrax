#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Smooth Sinkhorn entropic assignment and Perturbed/I-MLE combinatorial estimators."""

from __future__ import annotations

from math import isfinite
from numbers import Integral
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
from jax import Array
from jax.typing import ArrayLike
from jaxtyping import PyTree

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..linalg import GMRES, LinearSolvePolicy, TolerancePolicy
from ..nonlinear import (
    FixedPointProblem,
    implicit_root_result,
    NewtonKrylov,
    NonlinearTermination,
)
from ..typing import checked, parse, PRNGKey
from ._method import AbstractLinearCombinatorialMethod, solve_combinatorial
from ._problem import AbstractCombinatorialSpace, LinearCombinatorialProblem
from ._types import CombinatorialCertification


type SinkhornDifferentiationMode = Literal["unrolled", "implicit"]
type PerturbationNoiseKind = Literal["gaussian", "gumbel"]
type PerturbationEstimatorKind = Literal["perturbed-optimizer", "i-mle"]


@final
class SinkhornAssignmentPlan(StrictModule, NonTrainableState):
    """Log-domain stabilized entropic optimal transport assignment plan."""

    epsilon: float = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    differentiation: SinkhornDifferentiationMode = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        epsilon: float = 0.05,
        max_iterations: int = 200,
        tolerance: float = 1e-10,
        differentiation: SinkhornDifferentiationMode = "implicit",
    ) -> None:
        eps = float(epsilon)
        tol = float(tolerance)
        mode = parse(differentiation, SinkhornDifferentiationMode, "differentiation")
        if not isfinite(eps) or eps <= 0.0:
            raise ValueError("epsilon must be finite and positive.")
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral):
            raise TypeError("max_iterations must be a positive integer.")
        iters = int(max_iterations)
        if iters < 1:
            raise ValueError("max_iterations must be positive.")
        if not isfinite(tol) or tol < 0.0:
            raise ValueError("tolerance must be finite and non-negative.")
        self.epsilon = eps
        self.max_iterations = iters
        self.tolerance = tol
        self.differentiation = mode
        self.plan_id = canonical_fingerprint(
            {
                "kind": "sinkhorn-assignment-plan",
                "epsilon": eps,
                "max_iterations": iters,
                "tolerance": tol,
                "differentiation": mode,
            }
        )


@final
class SinkhornAssignmentResult(StrictModule, NonTrainableState):
    """Smooth Sinkhorn transport plan, dual potentials, and marginal error evidence."""

    transport: Array
    log_u: Array
    log_v: Array
    objective_value: Array
    marginal_error: Array
    iterations_used: Array
    converged: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


def _sinkhorn_log_step(
    u: Array,
    v: Array,
    log_k: Array,
    log_r: Array,
    log_c: Array,
) -> tuple[Array, Array]:
    next_u = log_r - jsp.special.logsumexp(log_k + v[None, :], axis=-1)
    next_v = log_c - jsp.special.logsumexp(log_k + next_u[:, None], axis=-2)
    return next_u, next_v


def _sinkhorn_single(
    plan: SinkhornAssignmentPlan,
    costs: Array,
    row_marginals: Array,
    col_marginals: Array,
) -> SinkhornAssignmentResult:
    dtype = costs.dtype
    m_rows, n_cols = costs.shape
    eps = jnp.asarray(plan.epsilon, dtype=dtype)
    mass_r = jnp.sum(row_marginals)
    mass_c = jnp.sum(col_marginals)
    roundoff = jnp.asarray(8.0 * jnp.finfo(dtype).eps, dtype=dtype)
    tol = jnp.maximum(jnp.asarray(plan.tolerance, dtype=dtype), roundoff * mass_r)
    zero = jnp.asarray(0.0, dtype=dtype)
    input_ok = (
        jnp.all(jnp.isfinite(costs))
        & jnp.all(jnp.isfinite(row_marginals))
        & jnp.all(jnp.isfinite(col_marginals))
        & jnp.all(row_marginals > zero)
        & jnp.all(col_marginals > zero)
        & jnp.isfinite(mass_r)
        & jnp.isfinite(mass_c)
        & (jnp.abs(mass_r - mass_c) <= roundoff * jnp.maximum(mass_r, mass_c))
    )
    safe_c = jnp.where(jnp.isfinite(costs), costs, zero)
    safe_r = jnp.where(
        jnp.isfinite(row_marginals) & (row_marginals > zero),
        row_marginals,
        jnp.asarray(1.0, dtype=dtype),
    )
    safe_col = jnp.where(
        jnp.isfinite(col_marginals) & (col_marginals > zero),
        col_marginals,
        jnp.asarray(1.0, dtype=dtype),
    )
    # Rescale safe_col mass only when invalid so log-domain math stays finite
    safe_col = jnp.where(
        input_ok, safe_col, safe_col * (jnp.sum(safe_r) / jnp.sum(safe_col))
    )
    log_k = -safe_c / eps
    log_r = jnp.log(safe_r)
    log_c = jnp.log(safe_col)

    u_init = jnp.zeros((m_rows,), dtype=dtype)
    v_init = jnp.zeros((n_cols,), dtype=dtype)

    def scan_body(
        carry: tuple[Array, Array, Array, Array], _: None
    ) -> tuple[tuple[Array, Array, Array, Array], None]:
        cur_u, cur_v, active, iters = carry
        cand_u, cand_v = _sinkhorn_log_step(cur_u, cur_v, log_k, log_r, log_c)
        # Re-gauge v[0] = 0 so (u, v) stays bounded and unique
        shift = cand_v[0]
        cand_u = cand_u + shift
        cand_v = cand_v - shift
        next_u = jnp.where(active, cand_u, cur_u)
        next_v = jnp.where(active, cand_v, cur_v)
        p_cur = jnp.exp(log_k + next_u[:, None] + next_v[None, :])
        err = jnp.maximum(
            jnp.max(jnp.abs(jnp.sum(p_cur, axis=-1) - safe_r)),
            jnp.max(jnp.abs(jnp.sum(p_cur, axis=-2) - safe_col)),
        )
        next_active = active & (err > tol)
        return (next_u, next_v, next_active, iters + active.astype(jnp.int32)), None

    (u_scan, v_scan, _, iters_used), _ = jax.lax.scan(
        scan_body,
        (u_init, v_init, input_ok, jnp.asarray(0, dtype=jnp.int32)),
        xs=None,
        length=plan.max_iterations,
    )

    match plan.differentiation:
        case "unrolled":
            u_final, v_final = u_scan, v_scan
            derivative_valid = jnp.asarray(True)
        case "implicit":
            # Gauge-fixed fixed-point map on (u, v[1:]) via phydrax.nonlinear.implicit_root_result
            init_vec = jax.lax.stop_gradient(
                jnp.concatenate([u_scan, v_scan[1:]], axis=0)
            )

            def fp_map(vec: Array, args: tuple[Array, Array, Array]) -> Array:
                lk, lr, lc = args
                u_in = vec[:m_rows]
                v_in = jnp.concatenate(
                    [jnp.zeros((1,), dtype=dtype), vec[m_rows:]], axis=0
                )
                u_out, v_out = _sinkhorn_log_step(u_in, v_in, lk, lr, lc)
                sh = v_out[0]
                u_out = u_out + sh
                v_out = v_out - sh
                return jnp.concatenate([u_out, v_out[1:]], axis=0)

            problem = FixedPointProblem(
                fp_map,
                problem_id=f"sinkhorn-implicit:{plan.plan_id}",
            ).as_nonlinear_problem()
            method = NewtonKrylov(
                linear_policy=LinearSolvePolicy(
                    GMRES(restart=min(16, m_rows + n_cols)),
                    tolerance=TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=64),
                )
            )
            root_tolerance = max(
                min(plan.tolerance, 1e-11), 8.0 * float(jnp.finfo(dtype).eps)
            )
            term = NonlinearTermination(
                absolute_residual=root_tolerance,
                relative_residual=root_tolerance,
                maximum_steps=15,
            )
            root_res = implicit_root_result(
                problem,
                init_vec,
                method=method,
                termination=term,
                args=(log_k, log_r, log_c),
            )
            u_final = root_res.state[:m_rows]
            derivative_valid = root_res.successful
            v_final = jnp.concatenate(
                [jnp.zeros((1,), dtype=dtype), root_res.state[m_rows:]], axis=0
            )
        case unreachable:
            assert_never(unreachable)

    transport = jnp.exp(log_k + u_final[:, None] + v_final[None, :])
    row_err = jnp.max(jnp.abs(jnp.sum(transport, axis=-1) - safe_r))
    col_err = jnp.max(jnp.abs(jnp.sum(transport, axis=-2) - safe_col))
    marg_err = jnp.maximum(row_err, col_err)
    obj = jnp.sum(safe_c * transport)
    finite_out = (
        jnp.all(jnp.isfinite(transport)) & jnp.isfinite(marg_err) & jnp.isfinite(obj)
    )
    valid = input_ok & finite_out & derivative_valid
    converged = valid & (marg_err <= tol)
    return SinkhornAssignmentResult(
        transport=transport,
        log_u=u_final,
        log_v=v_final,
        objective_value=obj,
        marginal_error=marg_err,
        iterations_used=iters_used,
        converged=converged,
        valid=valid,
        plan_id=plan.plan_id,
    )


@checked
def solve_sinkhorn_assignment(
    plan: SinkhornAssignmentPlan,
    costs: ArrayLike,
    /,
    *,
    row_marginals: ArrayLike | None = None,
    col_marginals: ArrayLike | None = None,
) -> SinkhornAssignmentResult:
    """Solve log-domain stabilized entropic optimal transport assignment."""
    c_mat = jnp.asarray(costs)
    if jnp.iscomplexobj(c_mat):
        raise TypeError("Sinkhorn costs must be real-valued.")
    if not jnp.issubdtype(c_mat.dtype, jnp.inexact):
        c_mat = c_mat.astype(jnp.float64)
    if c_mat.ndim < 2 or c_mat.shape[-2] < 1 or c_mat.shape[-1] < 1:
        raise ValueError("costs must have shape (*batch, M, N) with M >= 1, N >= 1.")
    batch_shape = c_mat.shape[:-2]
    m_rows, n_cols = c_mat.shape[-2], c_mat.shape[-1]
    if row_marginals is None:
        r_vec = jnp.ones(batch_shape + (m_rows,), dtype=c_mat.dtype)
    else:
        r_vec = jnp.broadcast_to(
            jnp.asarray(row_marginals, dtype=c_mat.dtype), batch_shape + (m_rows,)
        )
    if col_marginals is None:
        c_vec = jnp.full(
            batch_shape + (n_cols,),
            jnp.asarray(float(m_rows) / float(n_cols), dtype=c_mat.dtype),
            dtype=c_mat.dtype,
        )
    else:
        c_vec = jnp.broadcast_to(
            jnp.asarray(col_marginals, dtype=c_mat.dtype), batch_shape + (n_cols,)
        )
    if not batch_shape:
        return _sinkhorn_single(plan, c_mat, r_vec, c_vec)
    flat_c = c_mat.reshape((-1, m_rows, n_cols))
    flat_r = r_vec.reshape((-1, m_rows))
    flat_col = c_vec.reshape((-1, n_cols))
    res = jax.vmap(lambda ci, ri, coli: _sinkhorn_single(plan, ci, ri, coli))(
        flat_c, flat_r, flat_col
    )
    return SinkhornAssignmentResult(
        transport=res.transport.reshape(batch_shape + (m_rows, n_cols)),
        log_u=res.log_u.reshape(batch_shape + (m_rows,)),
        log_v=res.log_v.reshape(batch_shape + (n_cols,)),
        objective_value=res.objective_value.reshape(batch_shape),
        marginal_error=res.marginal_error.reshape(batch_shape),
        iterations_used=res.iterations_used.reshape(batch_shape),
        converged=res.converged.reshape(batch_shape),
        valid=res.valid.reshape(batch_shape),
        plan_id=plan.plan_id,
    )


@final
class PerturbedCombinatorialPolicy(StrictModule, NonTrainableState):
    """Perturbed Optimizers / I-MLE differentiable gradient policy for linear hard oracles."""

    sigma: float = eqx.field(static=True)
    num_samples: int = eqx.field(static=True)
    noise: PerturbationNoiseKind = eqx.field(static=True)
    estimator: PerturbationEstimatorKind = eqx.field(static=True)
    imle_lambda: float = eqx.field(static=True)
    certification: CombinatorialCertification
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        sigma: float = 0.25,
        num_samples: int = 32,
        noise: PerturbationNoiseKind = "gaussian",
        estimator: PerturbationEstimatorKind = "perturbed-optimizer",
        imle_lambda: float = 1.0,
        certification: CombinatorialCertification | None = None,
    ) -> None:
        parsed_noise = parse(noise, PerturbationNoiseKind, "noise")
        parsed_est = parse(estimator, PerturbationEstimatorKind, "estimator")
        sig = float(sigma)
        lam = float(imle_lambda)
        if not isfinite(sig) or sig <= 0.0:
            raise ValueError("sigma must be finite and positive.")
        if isinstance(num_samples, bool) or not isinstance(num_samples, Integral):
            raise TypeError("num_samples must be a positive integer.")
        n_samp = int(num_samples)
        if n_samp < 1:
            raise ValueError("num_samples must be positive.")
        if not isfinite(lam) or lam <= 0.0:
            raise ValueError("imle_lambda must be finite and positive.")
        cert = CombinatorialCertification() if certification is None else certification
        if not isinstance(cert, CombinatorialCertification):
            raise TypeError("certification must be CombinatorialCertification or None.")
        self.sigma = sig
        self.num_samples = n_samp
        self.noise = parsed_noise
        self.estimator = parsed_est
        self.imle_lambda = lam
        self.certification = cert
        self.policy_id = canonical_fingerprint(
            {
                "kind": "perturbed-combinatorial-policy",
                "sigma": sig,
                "num_samples": n_samp,
                "noise": parsed_noise,
                "estimator": parsed_est,
                "imle_lambda": lam,
            }
        )


def _sample_noise_tree(
    costs: PyTree[Array],
    key: PRNGKey,
    num_samples: int,
    noise: PerturbationNoiseKind,
) -> PyTree[Array]:
    leaves, treedef = jax.tree_util.tree_flatten(costs)
    keys = jr.split(key, len(leaves))
    sampled: list[Array] = []
    for leaf, leaf_key in zip(leaves, keys, strict=True):
        shape = (num_samples,) + leaf.shape
        match noise:
            case "gaussian":
                z = jr.normal(leaf_key, shape, dtype=leaf.dtype)
            case "gumbel":
                u = jr.uniform(
                    leaf_key,
                    shape,
                    minval=jnp.finfo(leaf.dtype).eps,
                    maxval=1.0 - jnp.finfo(leaf.dtype).eps,
                    dtype=leaf.dtype,
                )
                z = -jnp.log(-jnp.log(u))
            case unreachable:
                assert_never(unreachable)
        sampled.append(z)
    return treedef.unflatten(sampled)


def _noise_score(z: Array, noise: PerturbationNoiseKind) -> Array:
    match noise:
        case "gaussian":
            return z
        case "gumbel":
            return jnp.asarray(1.0, dtype=z.dtype) - jnp.exp(-z)
        case unreachable:
            assert_never(unreachable)


def _solve_perturbed_samples(
    costs: PyTree[Array],
    noise_tree: PyTree[Array],
    space: AbstractCombinatorialSpace,
    method: AbstractLinearCombinatorialMethod,
    policy: PerturbedCombinatorialPolicy,
    problem_id: str,
) -> PyTree[Array]:
    perturbed_costs = jax.tree_util.tree_map(
        lambda c, z: c[None, ...] + jnp.asarray(policy.sigma, dtype=c.dtype) * z,
        costs,
        noise_tree,
    )
    prob = LinearCombinatorialProblem(space, perturbed_costs, problem_id=problem_id)
    res = solve_combinatorial(prob, method, certification=policy.certification)
    return res.features


@eqx.filter_custom_vjp
def _perturbed_features(
    costs: PyTree[Array],
    key: PRNGKey,
    space: AbstractCombinatorialSpace,
    method: AbstractLinearCombinatorialMethod,
    policy: PerturbedCombinatorialPolicy,
    problem_id: str,
) -> PyTree[Array]:
    z_tree = _sample_noise_tree(costs, key, policy.num_samples, policy.noise)
    samples = _solve_perturbed_samples(costs, z_tree, space, method, policy, problem_id)
    return jax.tree_util.tree_map(lambda s: jnp.mean(s, axis=0), samples)


@_perturbed_features.def_fwd
def _perturbed_features_fwd(
    perturbed: PyTree[bool],
    costs: PyTree[Array],
    key: PRNGKey,
    space: AbstractCombinatorialSpace,
    method: AbstractLinearCombinatorialMethod,
    policy: PerturbedCombinatorialPolicy,
    problem_id: str,
) -> tuple[PyTree[Array], tuple[PyTree[Array], PyTree[Array]]]:
    del perturbed
    z_tree = _sample_noise_tree(costs, key, policy.num_samples, policy.noise)
    samples = _solve_perturbed_samples(costs, z_tree, space, method, policy, problem_id)
    mean_features = jax.tree_util.tree_map(lambda s: jnp.mean(s, axis=0), samples)
    return mean_features, (samples, z_tree)


@_perturbed_features.def_bwd
def _perturbed_features_bwd(
    residuals: tuple[PyTree[Array], PyTree[Array]],
    grad_obj: PyTree[Array | None],
    perturbed: PyTree[bool],
    costs: PyTree[Array],
    key: PRNGKey,
    space: AbstractCombinatorialSpace,
    method: AbstractLinearCombinatorialMethod,
    policy: PerturbedCombinatorialPolicy,
    problem_id: str,
) -> PyTree[Array | None]:
    del perturbed, key
    samples, z_tree = residuals
    cotangent = jax.tree_util.tree_map(
        lambda g, c: jnp.zeros_like(c) if g is None else jnp.asarray(g, dtype=c.dtype),
        grad_obj,
        costs,
        is_leaf=lambda leaf: leaf is None,
    )
    match policy.estimator:
        case "perturbed-optimizer":
            # Compute scalar inner product <g, y_s> per sample and per batch element
            feature_spec = space.feature_spec()
            sample_leaves, treedef = jax.tree_util.tree_flatten(samples)
            cot_leaves = jax.tree_util.tree_leaves(cotangent)
            spec_leaves = jax.tree_util.tree_leaves(feature_spec)
            z_leaves = jax.tree_util.tree_leaves(z_tree)

            dot_total: Array | None = None
            for s_leaf, g_leaf, sp in zip(
                sample_leaves, cot_leaves, spec_leaves, strict=True
            ):
                feat_rank = len(sp.shape)
                prod = s_leaf * g_leaf[None, ...]
                contrib = (
                    jnp.sum(prod, axis=tuple(range(-feat_rank, 0))) if feat_rank else prod
                )
                dot_total = contrib if dot_total is None else dot_total + contrib
            if dot_total is None:
                raise RuntimeError("Perturbed combinatorial problem has no cost leaves.")

            grad_leaves: list[Array] = []
            denom = (
                float(max(policy.num_samples - 1, 1)) if policy.num_samples > 1 else 1.0
            )
            for z_leaf, sp in zip(z_leaves, spec_leaves, strict=True):
                score = _noise_score(z_leaf, policy.noise)
                if policy.num_samples > 1:
                    score = score - jnp.mean(score, axis=0, keepdims=True)
                expand_shape = dot_total.shape + (1,) * len(sp.shape)
                weighted = dot_total.reshape(expand_shape) * score
                g_c = jnp.sum(weighted, axis=0) / (
                    jnp.asarray(denom * policy.sigma, dtype=z_leaf.dtype)
                )
                grad_leaves.append(g_c)
            return treedef.unflatten(grad_leaves)

        case "i-mle":
            shifted_costs = jax.tree_util.tree_map(
                lambda c, g: c + jnp.asarray(policy.imle_lambda, dtype=c.dtype) * g,
                costs,
                cotangent,
            )
            shifted_samples = _solve_perturbed_samples(
                shifted_costs, z_tree, space, method, policy, problem_id
            )
            return jax.tree_util.tree_map(
                lambda y_p, y_0: (
                    jnp.mean(y_p - y_0, axis=0)
                    / jnp.asarray(policy.imle_lambda, dtype=y_0.dtype)
                ),
                shifted_samples,
                samples,
            )
        case unreachable:
            assert_never(unreachable)


@checked
def perturbed_combinatorial_solution(
    problem: LinearCombinatorialProblem,
    method: AbstractLinearCombinatorialMethod,
    key: PRNGKey,
    /,
    *,
    policy: PerturbedCombinatorialPolicy | None = None,
) -> PyTree[Array]:
    """Return noise-smoothed combinatorial features with Perturbed-Optimizer or I-MLE VJP."""
    selected = PerturbedCombinatorialPolicy() if policy is None else policy
    if not isinstance(selected, PerturbedCombinatorialPolicy):
        raise TypeError("policy must be PerturbedCombinatorialPolicy or None.")
    if not method.capabilities.signed_costs:
        raise ValueError(
            "Perturbed combinatorial differentiation requires signed-cost support."
        )
    if not method.capabilities.batched:
        raise ValueError(
            "Perturbed combinatorial differentiation requires batched solve support."
        )
    return _perturbed_features(
        problem.costs,
        key,
        problem.space,
        method,
        selected,
        problem.problem_id,
    )


__all__ = [
    "PerturbationEstimatorKind",
    "PerturbationNoiseKind",
    "PerturbedCombinatorialPolicy",
    "SinkhornAssignmentPlan",
    "SinkhornAssignmentResult",
    "SinkhornDifferentiationMode",
    "perturbed_combinatorial_solution",
    "solve_sinkhorn_assignment",
]
