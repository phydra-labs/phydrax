#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Stiff implicit RK stage solver with 3-tier Jacobian reuse and exact IFT AD."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import parse, PyTree

from .._custom_root import custom_root
from .._fingerprint import canonical_fingerprint
from .._numerics._online_checkpoint import unvmap_any
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._tree_math import tree_where, validate_inexact_tree
from .._validation import positive_finite_float, positive_integer
from ..linalg import (
    ArraySpace,
    AutoLinearMethod,
    ComplexCartesianCoordinates,
    DenseLinearOperator,
    DenseLU,
    FactorizationPolicy,
    factorize,
    FailurePolicy,
    FunctionLinearOperator,
    GMRES,
    LinearSolvePolicy,
    LinearSolveResult,
    LinearSolveStatus,
    LinearSystem,
    OperatorPreconditioner,
    PreconditioningPolicy,
    prepare_real_coordinate_tree,
    PreparedFactorization,
    PyTreeSpace,
    solve as linalg_solve,
    TolerancePolicy,
)
from ._temporal_status import temporal_status_array, TemporalStatus


ComplexJacobianMode: TypeAlias = Literal["real_split", "holomorphic"]
StageDifferentiationMode: TypeAlias = Literal["implicit", "unrolled"]
StageDerivativeRoute: TypeAlias = Literal["lu-preconditioned-gmres", "dense-lu", "krylov"]


def _stop_gradient_inexact[T](tree: T, /) -> T:
    """Stop gradients strictly on inexact array leaves so int/bool structure stays intact."""
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf,
        tree,
    )


def _real_dtype(dtype: Any, /) -> np.dtype[Any]:
    return np.empty((), dtype=jnp.dtype(dtype)).real.dtype


def _scalar_for_leaf(scalar: Array, leaf: Array, /) -> Array:
    real_dtype = _real_dtype(leaf.dtype)
    return scalar.astype(real_dtype).astype(leaf.dtype)


def _coord_wrms_norm(
    delta: Array,
    scale_ref: Array,
    rtol: float,
    atol: float,
    /,
) -> Array:
    real_dtype = _real_dtype(delta.dtype)
    mag_d = jnp.abs(delta).astype(real_dtype)
    mag_ref = jnp.abs(scale_ref).astype(real_dtype)
    scale = (
        jnp.asarray(atol, dtype=real_dtype)
        + jnp.asarray(rtol, dtype=real_dtype) * mag_ref
    )
    zero = jnp.asarray(0.0, dtype=real_dtype)
    one = jnp.asarray(1.0, dtype=real_dtype)
    safe_scale = jnp.where(scale == zero, one, scale)
    ratio = jnp.where(
        scale == zero,
        jnp.where(mag_d == zero, zero, jnp.asarray(jnp.inf, dtype=real_dtype)),
        mag_d / safe_scale,
    )
    max_r = jnp.max(ratio)
    degenerate = (max_r == zero) | ~jnp.isfinite(max_r)
    safe_max = jnp.where(degenerate, one, max_r)
    scaled = ratio / safe_max
    mean_sq = jnp.mean(scaled * scaled)
    return jnp.where(degenerate, max_r, safe_max * jnp.sqrt(mean_sq))


@final
class StageJacobianReusePolicy(StrictModule, NonTrainableState):
    """3-tier Jacobian and LU factorization reuse policy for implicit stages."""

    reuse_across_steps: bool = eqx.field(static=True)
    max_jacobian_age: int = eqx.field(static=True)
    factor_step_ratio_tol: float = eqx.field(static=True)
    rate_refresh_threshold: float = eqx.field(static=True)
    retry_on_stale_failure: bool = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        reuse_across_steps: bool = True,
        max_jacobian_age: int = 5,
        factor_step_ratio_tol: float = 0.2,
        rate_refresh_threshold: float = 0.3,
        retry_on_stale_failure: bool = True,
    ) -> None:
        if not isinstance(reuse_across_steps, bool):
            raise TypeError("reuse_across_steps must be a bool.")
        if not isinstance(retry_on_stale_failure, bool):
            raise TypeError("retry_on_stale_failure must be a bool.")
        max_age = positive_integer(max_jacobian_age, "max_jacobian_age")
        ratio_tol = positive_finite_float(factor_step_ratio_tol, "factor_step_ratio_tol")
        rate_thresh = positive_finite_float(
            rate_refresh_threshold, "rate_refresh_threshold"
        )
        if rate_thresh >= 1.0:
            raise ValueError("rate_refresh_threshold must lie in (0, 1).")
        self.reuse_across_steps = reuse_across_steps
        self.max_jacobian_age = max_age
        self.factor_step_ratio_tol = ratio_tol
        self.rate_refresh_threshold = rate_thresh
        self.retry_on_stale_failure = retry_on_stale_failure
        self.policy_id = canonical_fingerprint(
            {
                "kind": "stage-jacobian-reuse-policy",
                "reuse_across_steps": reuse_across_steps,
                "max_jacobian_age": max_age,
                "factor_step_ratio_tol": ratio_tol,
                "rate_refresh_threshold": rate_thresh,
                "retry_on_stale_failure": retry_on_stale_failure,
            }
        )


@final
class ImplicitStagePolicy(StrictModule, NonTrainableState):
    """Numerical, reuse, complex-coordinate, and AD policy for implicit RK stages."""

    linear_policy: LinearSolvePolicy | None
    dense_threshold: int = eqx.field(static=True)
    reuse_policy: StageJacobianReusePolicy
    complex_jacobian: ComplexJacobianMode = eqx.field(static=True)
    differentiation_mode: StageDifferentiationMode = eqx.field(static=True)
    derivative_route: StageDerivativeRoute = eqx.field(static=True)
    max_newton_steps: int = eqx.field(static=True)
    kappa: float = eqx.field(static=True)
    divergence_rate: float = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        linear_policy: LinearSolvePolicy | None = None,
        dense_threshold: int = 256,
        reuse_policy: StageJacobianReusePolicy | None = None,
        complex_jacobian: ComplexJacobianMode = "real_split",
        differentiation_mode: StageDifferentiationMode = "implicit",
        derivative_route: StageDerivativeRoute = "lu-preconditioned-gmres",
        max_newton_steps: int = 10,
        kappa: float = 0.01,
        divergence_rate: float = 1.0,
        rtol: float = 1e-6,
        atol: float = 1e-8,
    ) -> None:
        if linear_policy is not None and not isinstance(linear_policy, LinearSolvePolicy):
            raise TypeError("linear_policy must be a LinearSolvePolicy or None.")
        reuse = StageJacobianReusePolicy() if reuse_policy is None else reuse_policy
        if not isinstance(reuse, StageJacobianReusePolicy):
            raise TypeError("reuse_policy must be a StageJacobianReusePolicy or None.")
        threshold = positive_integer(dense_threshold, "dense_threshold")
        cplx_mode = parse(complex_jacobian, ComplexJacobianMode, "complex_jacobian")
        diff_mode = parse(
            differentiation_mode, StageDifferentiationMode, "differentiation_mode"
        )
        deriv_route = parse(derivative_route, StageDerivativeRoute, "derivative_route")
        max_steps = positive_integer(max_newton_steps, "max_newton_steps")
        kappa_val = positive_finite_float(kappa, "kappa")
        div_val = positive_finite_float(divergence_rate, "divergence_rate")
        rtol_val = positive_finite_float(rtol, "rtol")
        atol_val = positive_finite_float(atol, "atol")
        self.linear_policy = linear_policy
        self.dense_threshold = threshold
        self.reuse_policy = reuse
        self.complex_jacobian = cplx_mode
        self.differentiation_mode = diff_mode
        self.derivative_route = deriv_route
        self.max_newton_steps = max_steps
        self.kappa = kappa_val
        self.divergence_rate = div_val
        self.rtol = rtol_val
        self.atol = atol_val
        self.policy_id = canonical_fingerprint(
            {
                "kind": "implicit-stage-policy",
                "linear_method": (
                    None if linear_policy is None else linear_policy.method.name
                ),
                "dense_threshold": threshold,
                "reuse_policy": reuse.policy_id,
                "complex_jacobian": cplx_mode,
                "differentiation_mode": diff_mode,
                "derivative_route": deriv_route,
                "max_newton_steps": max_steps,
                "kappa": kappa_val,
                "divergence_rate": div_val,
                "rtol": rtol_val,
                "atol": atol_val,
            }
        )


@final
class StageLinearizationCache(StrictModule):
    """Device-resident cache of Jacobian and dense LU factors across stages/steps."""

    jacobian: Array | None
    prepared_factor: PreparedFactorization | None
    factor_h_gamma: Array
    age: Array
    last_rate: Array
    valid: Array
    jac_valid: Array


@final
class StageSolveResult(StrictModule):
    """Solution, updated linearization cache, and reuse telemetry of one stage."""

    dk: PyTree[Array]
    k: PyTree[Array]
    y_stage: PyTree[Array]
    cache: StageLinearizationCache
    status: Array
    iterations: Array
    jacobian_evals: Array
    lu_factorizations: Array
    linear_solves: Array
    stale_retries: Array
    reuse_tier: Array
    convergence_rate: Array


@final
class _StageCoordinates(StrictModule):
    """Coordinate isomorphism mapping arbitrary state PyTrees to a 1D ArraySpace."""

    space: ArraySpace
    real_tree: Any | None
    pytree_space: PyTreeSpace | None
    holomorphic: bool = eqx.field(static=True)

    def to_coords(self, tree: PyTree[Any], /) -> Array:
        if self.real_tree is not None:
            return self.real_tree.to_real_coordinates(tree)
        if self.pytree_space is None:
            raise RuntimeError("Stage coordinates missing coordinate projection.")
        return self.pytree_space.flatten(tree)

    def from_coords(self, coords: Array, /) -> PyTree[Array]:
        if self.real_tree is not None:
            return self.real_tree.from_real_coordinates(coords)
        if self.pytree_space is None:
            raise RuntimeError("Stage coordinates missing inverse projection.")
        return self.pytree_space.unflatten(coords)


def _build_stage_coordinates(
    template: PyTree[Any],
    complex_jacobian: ComplexJacobianMode,
    /,
) -> _StageCoordinates:
    validated = validate_inexact_tree(template, name="state")
    match complex_jacobian:
        case "real_split":
            maps = jax.tree.map(
                lambda leaf: (
                    ComplexCartesianCoordinates(ArraySpace(leaf.shape, dtype=leaf.dtype))
                    if jnp.issubdtype(leaf.dtype, jnp.complexfloating)
                    else None
                ),
                validated,
            )
            real_tree = prepare_real_coordinate_tree(validated, maps)
            coord_space = real_tree.coordinate_space
            if not isinstance(coord_space, ArraySpace):
                raise TypeError("Prepared real coordinate space must be an ArraySpace.")
            return _StageCoordinates(
                space=coord_space,
                real_tree=real_tree,
                pytree_space=None,
                holomorphic=False,
            )
        case "holomorphic":
            tree_space = PyTreeSpace(validated)
            coord_dtype = np.dtype(
                jnp.result_type(*(leaf.dtype for leaf in jax.tree.leaves(validated)))
            )
            array_space = ArraySpace((tree_space.size,), dtype=coord_dtype)
            is_complex = bool(np.issubdtype(coord_dtype, np.complexfloating))
            return _StageCoordinates(
                space=array_space,
                real_tree=None,
                pytree_space=tree_space,
                holomorphic=is_complex,
            )
        case _:
            assert_never(complex_jacobian)


def _should_use_dense(dof: int, policy: ImplicitStagePolicy, /) -> bool:
    if policy.linear_policy is None:
        return dof <= policy.dense_threshold
    method = policy.linear_policy.method
    if isinstance(method, DenseLU):
        return True
    if isinstance(method, AutoLinearMethod):
        return dof <= policy.dense_threshold
    return False


def _dense_factor_policy(policy: ImplicitStagePolicy, /) -> FactorizationPolicy:
    if policy.linear_policy is None:
        return FactorizationPolicy("lu", failure=FailurePolicy("status"))
    return FactorizationPolicy(
        "lu",
        rank=policy.linear_policy.rank,
        tolerance=policy.linear_policy.tolerance,
        materialization=policy.linear_policy.materialization,
        differentiation=policy.linear_policy.differentiation,
        derivative_solve=policy.linear_policy.derivative_solve,
        failure=FailurePolicy("status"),
        resources=policy.linear_policy.resources,
        precision=policy.linear_policy.precision,
    )


def _factorize_matrix(
    matrix: Array,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
    /,
) -> PreparedFactorization:
    operator = DenseLinearOperator(matrix, source=space, target=space)
    return factorize(operator, _dense_factor_policy(policy))


def _krylov_solve_policy(
    policy: ImplicitStagePolicy,
    *,
    preconditioner: OperatorPreconditioner | None = None,
    derivative_dtype: np.dtype[Any] | None = None,
) -> LinearSolvePolicy:
    base = policy.linear_policy
    if derivative_dtype is not None:
        roundoff = 10.0 * float(np.finfo(_real_dtype(derivative_dtype)).eps)
        tol = TolerancePolicy(relative=max(1e-12, roundoff), absolute=1e-14)
    elif base is not None:
        tol = base.tolerance
    else:
        tol = TolerancePolicy(
            relative=min(policy.rtol * 0.1, 1e-8),
            absolute=min(policy.atol * 0.1, 1e-10),
        )
    method = (
        base.method
        if (base is not None and not isinstance(base.method, (AutoLinearMethod, DenseLU)))
        else GMRES(restart=30)
    )
    preconditioning = (
        None
        if preconditioner is None
        else PreconditioningPolicy(preconditioner, side="right")
    )
    return LinearSolvePolicy(
        method,
        tolerance=tol,
        preconditioning=preconditioning,
        failure=FailurePolicy("status"),
    )


def init_stage_cache(
    y_template: PyTree[Any],
    policy: ImplicitStagePolicy | None = None,
    /,
) -> StageLinearizationCache:
    """Allocate a valid-typed empty ``StageLinearizationCache`` matching ``y_template``."""
    policy_ = ImplicitStagePolicy() if policy is None else policy
    if not isinstance(policy_, ImplicitStagePolicy):
        raise TypeError("policy must be an ImplicitStagePolicy or None.")
    coords = _build_stage_coordinates(y_template, policy_.complex_jacobian)
    cdtype = coords.space.dtype
    rdtype = _real_dtype(cdtype)
    if _should_use_dense(coords.space.size, policy_):
        size = coords.space.size
        jacobian: Array | None = jnp.zeros((size, size), dtype=cdtype)
        prepared_factor: PreparedFactorization | None = _factorize_matrix(
            jnp.eye(size, dtype=cdtype), coords.space, policy_
        )
    else:
        jacobian = None
        prepared_factor = None
    return _stop_gradient_inexact(
        StageLinearizationCache(
            jacobian=jacobian,
            prepared_factor=prepared_factor,
            factor_h_gamma=jnp.asarray(0.0, dtype=rdtype),
            age=jnp.asarray(0, dtype=jnp.int32),
            last_rate=jnp.asarray(0.0, dtype=rdtype),
            valid=jnp.asarray(False, dtype=jnp.bool_),
            jac_valid=jnp.asarray(False, dtype=jnp.bool_),
        )
    )


def _run_newton_loop(
    residual_fn: Callable[[Array], Array],
    solve_step: Callable[[Array, Array], tuple[Array, Array]],
    scale_ref: Array,
    policy: ImplicitStagePolicy,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Run increment-centered Newton loop permitting 1-iteration convergence."""
    cdtype = scale_ref.dtype
    rdtype = _real_dtype(cdtype)
    zero_vec = jnp.zeros_like(scale_ref)
    zero_r = jnp.asarray(0.0, dtype=rdtype)
    one_r = jnp.asarray(1.0, dtype=rdtype)
    kappa = jnp.asarray(policy.kappa, dtype=rdtype)
    div_rate = jnp.asarray(policy.divergence_rate, dtype=rdtype)
    max_iters = jnp.int32(policy.max_newton_steps)

    r0 = residual_fn(zero_vec)
    r0_finite = jnp.all(jnp.isfinite(r0))
    r0_norm = _coord_wrms_norm(r0, scale_ref, policy.rtol, policy.atol)
    already_conv = r0_finite & (r0_norm <= kappa * jnp.asarray(1e-2, dtype=rdtype))
    init_status = jnp.where(
        ~r0_finite,
        temporal_status_array(TemporalStatus.NONFINITE_STATE),
        temporal_status_array(TemporalStatus.SUCCESS),
    )

    type _Carry = tuple[Array, Array, Array, Array, Array, Array, Array, Array]
    init_carry: _Carry = (
        zero_vec,
        r0,
        jnp.int32(0),
        one_r,
        zero_r,
        already_conv,
        ~r0_finite,
        init_status,
    )

    def cond_fn(carry: _Carry) -> Array:
        _, _, iters, _, _, converged, failed, _ = carry
        return (~converged) & (~failed) & (iters < max_iters)

    def body_fn(carry: _Carry) -> _Carry:
        dk, res, iters, prev_step_norm, last_rate, _, _, _ = carry
        raw_delta, lin_ok = solve_step(dk, res)
        delta = jnp.where(lin_ok, raw_delta, zero_vec)
        dk_next = dk - delta
        dk_finite = jnp.all(jnp.isfinite(dk_next))
        step_norm = _coord_wrms_norm(delta, scale_ref, policy.rtol, policy.atol)

        has_prev = iters > jnp.int32(0)
        safe_prev = jnp.where(prev_step_norm <= zero_r, one_r, prev_step_norm)
        rate = jnp.where(has_prev, step_norm / safe_prev, zero_r)
        contracting = has_prev & (rate < one_r)
        safe_denom = jnp.where(contracting, one_r - rate, one_r)
        est_err = jnp.where(contracting, (rate / safe_denom) * step_norm, jnp.inf)

        conv_step = (contracting & (est_err <= kappa)) | (
            step_norm <= kappa * jnp.asarray(1e-2, dtype=rdtype)
        )
        # A small correction can still enter a region where the RHS is undefined.
        need_res = lin_ok & dk_finite
        res_next = jax.lax.cond(
            unvmap_any(need_res),
            lambda _: residual_fn(dk_next),
            lambda _: res,
            None,
        )
        res_finite = jnp.where(
            need_res,
            jnp.all(jnp.isfinite(res_next)),
            jnp.asarray(True, dtype=jnp.bool_),
        )
        state_finite = dk_finite & res_finite
        res_norm = jnp.where(
            need_res,
            _coord_wrms_norm(res_next, scale_ref, policy.rtol, policy.atol),
            jnp.asarray(jnp.inf, dtype=rdtype),
        )
        conv_res = need_res & (res_norm <= kappa)
        converged = lin_ok & state_finite & (conv_res | conv_step)
        diverged = (
            lin_ok
            & state_finite
            & has_prev
            & (rate >= div_rate)
            & (~conv_res)
            & (~conv_step)
        )
        failed = (~lin_ok) | (~state_finite) | diverged
        status = jnp.where(
            ~lin_ok,
            temporal_status_array(TemporalStatus.LINEAR_SOLVE_FAILED),
            jnp.where(
                ~state_finite,
                temporal_status_array(TemporalStatus.NONFINITE_STATE),
                jnp.where(
                    diverged,
                    temporal_status_array(TemporalStatus.NONLINEAR_SOLVE_FAILED),
                    temporal_status_array(TemporalStatus.SUCCESS),
                ),
            ),
        )
        return (
            jnp.where(lin_ok & state_finite, dk_next, dk),
            jnp.where(lin_ok & state_finite, res_next, res),
            iters + jnp.int32(1),
            jnp.where(step_norm > zero_r, step_norm, prev_step_norm),
            jnp.where(has_prev, rate, last_rate),
            converged,
            failed,
            status,
        )

    dk_out, _, iters_out, _, rate_out, converged_out, failed_out, status_out = (
        jax.lax.while_loop(cond_fn, body_fn, init_carry)
    )
    final_status = jnp.where(
        failed_out,
        status_out,
        jnp.where(
            converged_out,
            temporal_status_array(TemporalStatus.SUCCESS),
            temporal_status_array(TemporalStatus.NONLINEAR_SOLVE_FAILED),
        ),
    )
    return dk_out, final_status, iters_out, iters_out, rate_out


def _dense_newton_loop(
    residual_fn: Callable[[Array], Array],
    prepared_factor: PreparedFactorization,
    scale_ref: Array,
    policy: ImplicitStagePolicy,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    cdtype = scale_ref.dtype

    def solve_step(_: Array, res: Array) -> tuple[Array, Array]:
        lin = prepared_factor.solve(res)
        value = jnp.asarray(lin.value, dtype=cdtype)
        ok = (lin.status == jnp.int32(LinearSolveStatus.SUCCESS)) & jnp.all(
            jnp.isfinite(value)
        )
        return value, ok

    return _run_newton_loop(residual_fn, solve_step, scale_ref, policy)


def _select_dense_linearization(
    f_coords: Callable[[Array], Array],
    y_pred_coords: Array,
    h_gamma: Array,
    cache: StageLinearizationCache,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
    new_step: Array,
    force_refresh: Array,
    /,
) -> tuple[Array, PreparedFactorization, Array, Array, Array, Array, Array]:
    """Execute 3-tier reuse decision: Tier 0 (reuse LU), Tier 1 (refactor J), Tier 2 (fresh J+LU)."""
    reuse = policy.reuse_policy
    cdtype = space.dtype
    rdtype = h_gamma.dtype
    size = space.size
    eye = jnp.eye(size, dtype=cdtype)
    tiny = jnp.asarray(jnp.finfo(rdtype).tiny, dtype=rdtype)

    cached_j = (
        jnp.zeros((size, size), dtype=cdtype)
        if cache.jacobian is None
        else cache.jacobian
    )
    cached_fac = (
        _factorize_matrix(eye, space, policy)
        if cache.prepared_factor is None
        else cache.prepared_factor
    )

    step_denom = jnp.maximum(jnp.abs(cache.factor_h_gamma), tiny)
    ratio_mismatch = jnp.abs(h_gamma - cache.factor_h_gamma) / step_denom > jnp.asarray(
        reuse.factor_step_ratio_tol, dtype=rdtype
    )
    allow_step_reuse = jnp.asarray(reuse.reuse_across_steps, dtype=jnp.bool_) | (
        ~new_step
    )
    jac_fresh = (
        cache.jac_valid
        & allow_step_reuse
        & (cache.age < jnp.int32(reuse.max_jacobian_age))
        & (cache.last_rate <= jnp.asarray(reuse.rate_refresh_threshold, dtype=rdtype))
        & (~force_refresh)
    )
    tier0 = cache.valid & jac_fresh & (~ratio_mismatch)
    tier1 = (~tier0) & jac_fresh
    tier_idx = jnp.where(
        tier0, jnp.int32(0), jnp.where(tier1, jnp.int32(1), jnp.int32(2))
    )

    def do_tier0(_: None) -> tuple[Array, PreparedFactorization, Array]:
        return cached_j, cached_fac, cache.factor_h_gamma

    def do_tier1(_: None) -> tuple[Array, PreparedFactorization, Array]:
        w_mat = eye - _scalar_for_leaf(h_gamma, eye) * cached_j
        return cached_j, _factorize_matrix(w_mat, space, policy), h_gamma

    def do_tier2(_: None) -> tuple[Array, PreparedFactorization, Array]:
        jac = jax.jacfwd(
            f_coords, holomorphic=jnp.issubdtype(cdtype, jnp.complexfloating)
        )(y_pred_coords)
        w_mat = eye - _scalar_for_leaf(h_gamma, eye) * jac
        return jac, _factorize_matrix(w_mat, space, policy), h_gamma

    jac_out, fac_out, fac_hg = jax.lax.switch(
        tier_idx, (do_tier0, do_tier1, do_tier2), None
    )
    jac_evals = jnp.where(tier_idx == jnp.int32(2), jnp.int32(1), jnp.int32(0))
    lu_evals = jnp.where(tier_idx == jnp.int32(0), jnp.int32(0), jnp.int32(1))
    used_stale = tier_idx != jnp.int32(2)
    return jac_out, fac_out, fac_hg, tier_idx, jac_evals, lu_evals, used_stale


type _DenseAttemptState = tuple[
    Array,
    Array,
    PreparedFactorization,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]


def _maybe_retry_stale_dense(
    need_retry: Array,
    first_attempt: _DenseAttemptState,
    f_coords: Callable[[Array], Array],
    residual_fn: Callable[[Array], Array],
    y_pred_coords: Array,
    scale_ref: Array,
    h_gamma: Array,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
) -> _DenseAttemptState:
    _, _, _, _, _, iters, jac_evals, lu_evals, lin_solves, _, _ = first_attempt

    def run_retry(_: None) -> _DenseAttemptState:
        eye = jnp.eye(space.size, dtype=space.dtype)
        fresh_j = jax.jacfwd(
            f_coords, holomorphic=jnp.issubdtype(space.dtype, jnp.complexfloating)
        )(y_pred_coords)
        fresh_w = eye - _scalar_for_leaf(h_gamma, eye) * fresh_j
        fresh_fac = _factorize_matrix(fresh_w, space, policy)
        dk2, st2, it2, ls2, rt2 = _dense_newton_loop(
            residual_fn, fresh_fac, scale_ref, policy
        )
        return (
            dk2,
            fresh_j,
            fresh_fac,
            h_gamma,
            st2,
            iters + it2,
            jac_evals + jnp.int32(1),
            lu_evals + jnp.int32(1),
            lin_solves + ls2,
            jnp.int32(1),
            rt2,
        )

    def _run_retry_masked(
        _: None,
    ) -> tuple[
        Array,
        Array,
        PreparedFactorization,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
        Array,
    ]:
        cand = run_retry(None)
        cand_dyn, static = eqx.partition(cand, eqx.is_array)
        first_dyn, _ = eqx.partition(first_attempt, eqx.is_array)
        return eqx.combine(tree_where(need_retry, cand_dyn, first_dyn), static)

    return jax.lax.cond(
        unvmap_any(need_retry), _run_retry_masked, lambda _: first_attempt, None
    )


def _solve_dense_primal(
    f_coords: Callable[[Array], Array],
    residual_fn: Callable[[Array], Array],
    y_pred_coords: Array,
    scale_ref: Array,
    h_gamma: Array,
    cache: StageLinearizationCache,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
    new_step: Array,
    force_refresh: Array,
    /,
) -> tuple[
    Array, StageLinearizationCache, Array, Array, Array, Array, Array, Array, Array, Array
]:
    jac, fac, fac_hg, tier, jac_evals, lu_evals, used_stale = _select_dense_linearization(
        f_coords,
        y_pred_coords,
        h_gamma,
        cache,
        space,
        policy,
        new_step,
        force_refresh,
    )
    dk, status, iters, lin_solves, rate = _dense_newton_loop(
        residual_fn, fac, scale_ref, policy
    )
    need_retry = (
        (status != jnp.int32(TemporalStatus.SUCCESS))
        & used_stale
        & jnp.asarray(policy.reuse_policy.retry_on_stale_failure, dtype=jnp.bool_)
    )
    first_attempt: _DenseAttemptState = (
        dk,
        jac,
        fac,
        fac_hg,
        status,
        iters,
        jac_evals,
        lu_evals,
        lin_solves,
        jnp.int32(0),
        rate,
    )
    (
        dk_final,
        jac_final,
        fac_final,
        hg_final,
        status_final,
        iters_final,
        jac_evals_final,
        lu_evals_final,
        lin_solves_final,
        stale_retries,
        rate_final,
    ) = _maybe_retry_stale_dense(
        need_retry,
        first_attempt,
        f_coords,
        residual_fn,
        y_pred_coords,
        scale_ref,
        h_gamma,
        space,
        policy,
    )

    final_tier = jnp.where(need_retry, jnp.int32(2), tier)
    next_age = jnp.where(
        final_tier == jnp.int32(2),
        jnp.int32(0),
        cache.age + new_step.astype(jnp.int32),
    )
    succeeded = status_final == jnp.int32(TemporalStatus.SUCCESS)
    jac_ok = jnp.all(jnp.isfinite(jac_final))
    updated_cache = _stop_gradient_inexact(
        StageLinearizationCache(
            jacobian=jac_final,
            prepared_factor=fac_final,
            factor_h_gamma=hg_final,
            age=next_age,
            last_rate=jnp.where(succeeded, rate_final, jnp.ones_like(rate_final)),
            valid=succeeded & jac_ok,
            jac_valid=jac_ok,
        )
    )
    return (
        dk_final,
        updated_cache,
        status_final,
        iters_final,
        jac_evals_final,
        lu_evals_final,
        lin_solves_final,
        stale_retries,
        final_tier,
        rate_final,
    )


def _solve_krylov_primal(
    residual_fn: Callable[[Array], Array],
    scale_ref: Array,
    cache: StageLinearizationCache,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
    /,
) -> tuple[
    Array, StageLinearizationCache, Array, Array, Array, Array, Array, Array, Array, Array
]:
    """Matrix-free Newton-Krylov stage solver via ``phydrax.linalg.solve`` + JVP."""
    cdtype = scale_ref.dtype
    krylov_pol = _krylov_solve_policy(policy)

    def solve_step(dk: Array, res: Array) -> tuple[Array, Array]:
        def jvp_action(vec: PyTree[Array]) -> Array:
            return jax.jvp(residual_fn, (dk,), (jnp.asarray(vec, dtype=cdtype),))[1]

        op = FunctionLinearOperator(
            jvp_action, source=space, target=space, closure_convert=False
        )
        lin = linalg_solve(LinearSystem(op), res, policy=krylov_pol)
        value = jnp.asarray(lin.value, dtype=cdtype)
        ok = (lin.status == jnp.int32(LinearSolveStatus.SUCCESS)) & jnp.all(
            jnp.isfinite(value)
        )
        return value, ok

    dk_out, final_status, iters_out, lin_solves, rate_out = _run_newton_loop(
        residual_fn, solve_step, scale_ref, policy
    )
    updated_cache = _stop_gradient_inexact(
        StageLinearizationCache(
            jacobian=None,
            prepared_factor=None,
            factor_h_gamma=cache.factor_h_gamma,
            age=jnp.int32(0),
            last_rate=rate_out,
            valid=jnp.asarray(False, dtype=jnp.bool_),
            jac_valid=jnp.asarray(False, dtype=jnp.bool_),
        )
    )
    return (
        dk_out,
        updated_cache,
        final_status,
        iters_out,
        jnp.int32(0),
        jnp.int32(0),
        lin_solves,
        jnp.int32(0),
        jnp.int32(2),
        rate_out,
    )


def _solve_unrolled_newton(
    residual_fn: Callable[[Array], Array],
    f_coords: Callable[[Array], Array],
    y_pred_coords: Array,
    scale_ref: Array,
    h_gamma: Array,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
    use_dense: bool,
    /,
) -> tuple[Array, Array, Array]:
    """Differentiate the fixed Newton iteration budget, retaining failure evidence."""
    cdtype = space.dtype
    if use_dense:
        eye = jnp.eye(space.size, dtype=cdtype)
        jac = jax.jacfwd(
            f_coords, holomorphic=jnp.issubdtype(cdtype, jnp.complexfloating)
        )(y_pred_coords)
        w_mat = eye - _scalar_for_leaf(h_gamma, eye) * jac
        fac = _factorize_matrix(w_mat, space, policy)

        def dense_step(_: Array, res: Array) -> tuple[Array, Array]:
            linear = fac.solve(res)
            return jnp.asarray(linear.value, dtype=cdtype), linear.status

        solve_step = dense_step
    else:
        krylov_pol = _krylov_solve_policy(policy)

        def krylov_step(dk: Array, res: Array) -> tuple[Array, Array]:
            def jvp_action(vec: PyTree[Array]) -> Array:
                return jax.jvp(residual_fn, (dk,), (jnp.asarray(vec, dtype=cdtype),))[1]

            op = FunctionLinearOperator(
                jvp_action, source=space, target=space, closure_convert=False
            )
            linear = linalg_solve(LinearSystem(op), res, policy=krylov_pol)
            return jnp.asarray(linear.value, dtype=cdtype), linear.status

        solve_step = krylov_step

    success = temporal_status_array(TemporalStatus.SUCCESS)
    nonfinite = temporal_status_array(TemporalStatus.NONFINITE_STATE)
    linear_failed = temporal_status_array(TemporalStatus.LINEAR_SOLVE_FAILED)
    dk0 = jnp.zeros_like(y_pred_coords)
    res0 = residual_fn(dk0)
    status0 = jnp.where(jnp.all(jnp.isfinite(res0)), success, nonfinite)
    type Carry = tuple[Array, Array, Array, Array]

    def attempt(carry: Carry) -> Carry:
        dk, res, _, iterations = carry
        delta, lin_status = solve_step(dk, res)
        lin_ok = (lin_status == jnp.int32(LinearSolveStatus.SUCCESS)) & jnp.all(
            jnp.isfinite(delta)
        )
        dk_next = dk - jnp.where(lin_ok, delta, jnp.zeros_like(delta))
        res_next = residual_fn(dk_next)
        finite = jnp.all(jnp.isfinite(dk_next)) & jnp.all(jnp.isfinite(res_next))
        status = jnp.where(lin_ok, jnp.where(finite, success, nonfinite), linear_failed)
        return dk_next, res_next, status, iterations + jnp.int32(1)

    def body(_: Array, carry: Carry) -> Carry:
        return jax.lax.cond(carry[2] == success, attempt, lambda value: value, carry)

    dk, final_res, status, iterations = jax.lax.fori_loop(
        0, policy.max_newton_steps, body, (dk0, res0, status0, jnp.int32(0))
    )
    residual_norm = _coord_wrms_norm(final_res, scale_ref, policy.rtol, policy.atol)
    status = jnp.where(
        (status == success) & (residual_norm > policy.kappa),
        temporal_status_array(TemporalStatus.NONLINEAR_SOLVE_FAILED),
        status,
    )
    return dk, status, iterations


def _make_lu_preconditioner(
    prepared_factor: PreparedFactorization,
    space: ArraySpace,
    transpose_flag: bool,
    /,
) -> OperatorPreconditioner:
    def apply_inverse(vec: PyTree[Array]) -> Array:
        res = (
            prepared_factor.solve_transpose(vec)
            if transpose_flag
            else prepared_factor.solve(vec)
        )
        return jnp.asarray(res.value, dtype=space.dtype)

    inv_op = FunctionLinearOperator(
        apply_inverse, source=space, target=space, closure_convert=False
    )
    return OperatorPreconditioner(inv_op)


def _checked_derivative_value(result: LinearSolveResult, /) -> Array:
    value = jnp.asarray(result.value)
    return jnp.where(result.successful, value, jnp.full_like(value, jnp.nan))


def _solve_dense_lu_derivative(
    action: Callable[[Array], Array],
    safe_rhs: Array,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
    /,
) -> Array:
    if jnp.issubdtype(space.dtype, jnp.complexfloating):
        # Solve in R^{2n} Cartesian coordinates so dense-lu IFT is exact for both
        # holomorphic and non-holomorphic (Wirtinger / |y|^2 y) complex ODEs.
        size = space.size
        rdtype = _real_dtype(space.dtype)
        real_space = ArraySpace((2 * size,), dtype=rdtype)

        def to_real(vec: Array) -> Array:
            return jnp.concatenate((vec.real, vec.imag), axis=0)

        def from_real(vec: Array) -> Array:
            return jax.lax.complex(vec[:size], vec[size:])

        def real_action(vec: Array) -> Array:
            return to_real(action(from_real(vec)))

        matrix_r = jax.jacfwd(real_action)(jnp.zeros((2 * size,), dtype=rdtype))
        fac_r = _factorize_matrix(matrix_r, real_space, policy)
        solved_r = _checked_derivative_value(fac_r.solve(to_real(safe_rhs)))
        return from_real(solved_r.astype(rdtype)).astype(space.dtype)
    matrix = jax.jacfwd(action)(jnp.zeros_like(safe_rhs))
    fac = _factorize_matrix(matrix, space, policy)
    return _checked_derivative_value(fac.solve(safe_rhs)).astype(space.dtype)


def _solve_derivative_linear_system(
    action: Callable[[Array], Array],
    rhs: Array,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
    cached_factor: PreparedFactorization | None,
    transpose_flag: bool,
    /,
) -> Array:
    zero_rhs = jnp.all(rhs == jnp.asarray(0.0, dtype=rhs.dtype))
    safe_rhs = jnp.where(zero_rhs, jnp.ones_like(rhs), rhs)
    match policy.derivative_route:
        case "dense-lu":
            solved = _solve_dense_lu_derivative(action, safe_rhs, space, policy)
        case "lu-preconditioned-gmres" | "krylov":
            prec = (
                _make_lu_preconditioner(cached_factor, space, transpose_flag)
                if policy.derivative_route == "lu-preconditioned-gmres"
                and cached_factor is not None
                else None
            )
            op = FunctionLinearOperator(
                action, source=space, target=space, closure_convert=False
            )
            krylov_pol = _krylov_solve_policy(
                policy, preconditioner=prec, derivative_dtype=space.dtype
            )
            linear = linalg_solve(LinearSystem(op), safe_rhs, policy=krylov_pol)
            solved = _checked_derivative_value(linear).astype(space.dtype)
        case _:
            assert_never(policy.derivative_route)
    return jnp.where(zero_rhs, jnp.zeros_like(solved), solved)


def _attach_implicit_stage_root(
    residual_fn: Callable[[Array], Array],
    dk_primal: Array,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
    cached_factor: PreparedFactorization | None,
    /,
) -> Array:
    dk_stopped = jax.lax.stop_gradient(dk_primal)
    zero_guess = jnp.zeros_like(dk_stopped)

    def primal_solve(_: Callable[[PyTree[Any]], PyTree[Any]], __: PyTree[Any]) -> Array:
        return dk_stopped

    def tangent_solve(
        linearized: Callable[[PyTree[Any]], PyTree[Any]], rhs: PyTree[Any]
    ) -> Array:
        rhs_arr = jnp.asarray(rhs, dtype=space.dtype)
        return jax.lax.custom_linear_solve(
            linearized,
            rhs_arr,
            solve=lambda act, vec: _solve_derivative_linear_system(
                act, vec, space, policy, cached_factor, False
            ),
            transpose_solve=lambda act, vec: _solve_derivative_linear_system(
                act, vec, space, policy, cached_factor, True
            ),
        )

    return jnp.asarray(
        custom_root(
            residual_fn,
            zero_guess,
            primal_solve,
            tangent_solve,
            has_aux=False,
        ),
        dtype=space.dtype,
    )


def _solve_implicit_branch(
    f_imp: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    residual_coords: Callable[[Array], Array],
    t_arr: Array,
    h_arr: Array,
    aii_arr: Array,
    h_gamma: Array,
    args: Any,
    y_part_tree: PyTree[Array],
    k_pred_tree: PyTree[Array],
    y_part_coords: Array,
    k_pred_coords: Array,
    scale_coords: Array,
    coords: _StageCoordinates,
    cache: StageLinearizationCache,
    policy: ImplicitStagePolicy,
    use_dense: bool,
    new_step_flag: Array,
    force_flag: Array,
    /,
) -> tuple[
    Array, StageLinearizationCache, Array, Array, Array, Array, Array, Array, Array, Array
]:
    """Run stopped primal solve and attach exact IFT derivatives via ``custom_root``."""
    t_s = jax.lax.stop_gradient(t_arr)
    h_s = jax.lax.stop_gradient(h_arr)
    aii_s = jax.lax.stop_gradient(aii_arr)
    hg_s = jax.lax.stop_gradient(h_gamma)
    args_s = _stop_gradient_inexact(args)
    yp_s = _stop_gradient_inexact(y_part_tree)
    kp_s = _stop_gradient_inexact(k_pred_tree)
    scale_s = jax.lax.stop_gradient(scale_coords)
    y_pred_s = jax.lax.stop_gradient(
        y_part_coords + _scalar_for_leaf(aii_arr, y_part_coords) * k_pred_coords
    )

    def f_imp_coords_primal(y_vec: Array) -> Array:
        return coords.to_coords(f_imp(t_s, coords.from_coords(y_vec), args_s))

    def residual_primal(dk_vec: Array) -> Array:
        dk_tree = coords.from_coords(dk_vec)
        k_t = jax.tree.map(jnp.add, kp_s, dk_tree)
        y_t = jax.tree.map(
            lambda yp, kp: yp + _scalar_for_leaf(aii_s, yp) * kp,
            yp_s,
            k_t,
        )
        f_val = f_imp(t_s, y_t, args_s)
        res_tree = jax.tree.map(
            lambda k_l, f_l: k_l - _scalar_for_leaf(h_s, k_l) * f_l,
            k_t,
            f_val,
        )
        return coords.to_coords(res_tree)

    if use_dense:
        primal = _solve_dense_primal(
            f_imp_coords_primal,
            residual_primal,
            y_pred_s,
            scale_s,
            hg_s,
            cache,
            coords.space,
            policy,
            new_step_flag,
            force_flag,
        )
    else:
        primal = _solve_krylov_primal(
            residual_primal, scale_s, cache, coords.space, policy
        )
    dk_primal, updated_cache = primal[0], primal[1]
    dk_sol = _attach_implicit_stage_root(
        residual_coords,
        dk_primal,
        coords.space,
        policy,
        updated_cache.prepared_factor if use_dense else None,
    )
    return (dk_sol, updated_cache, *primal[2:])


def _solve_unrolled_branch(
    residual_coords: Callable[[Array], Array],
    f_imp_coords_diff: Callable[[Array], Array],
    y_part_coords: Array,
    k_pred_coords: Array,
    scale_coords: Array,
    aii_arr: Array,
    h_gamma: Array,
    cache: StageLinearizationCache,
    space: ArraySpace,
    policy: ImplicitStagePolicy,
    use_dense: bool,
    rdtype: np.dtype[Any],
) -> tuple[
    Array, StageLinearizationCache, Array, Array, Array, Array, Array, Array, Array, Array
]:
    y_pred_coords = (
        y_part_coords + _scalar_for_leaf(aii_arr, y_part_coords) * k_pred_coords
    )
    dk_sol, status, iters = _solve_unrolled_newton(
        residual_coords,
        f_imp_coords_diff,
        y_pred_coords,
        scale_coords,
        h_gamma,
        space,
        policy,
        use_dense,
    )
    return (
        dk_sol,
        cache,
        status,
        iters,
        jnp.int32(1 if use_dense else 0),
        jnp.int32(1 if use_dense else 0),
        iters,
        jnp.int32(0),
        jnp.int32(2),
        jnp.asarray(0.0, dtype=rdtype),
    )


def _prepare_stage_inputs(
    f_imp: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t_stage: ArrayLike,
    y_part: PyTree[Any],
    k_pred: PyTree[Any],
    h: ArrayLike,
    a_ii: ArrayLike,
    y_scale: PyTree[Any] | None,
    cache: StageLinearizationCache | None,
    policy: ImplicitStagePolicy | None,
    /,
) -> tuple[
    ImplicitStagePolicy,
    PyTree[Array],
    PyTree[Array],
    _StageCoordinates,
    bool,
    StageLinearizationCache,
    Array,
    Array,
    Array,
    np.dtype[Any],
    Array,
    Array,
    Array,
    Array,
]:
    if not callable(f_imp):
        raise TypeError("f_imp must be callable.")
    policy_ = ImplicitStagePolicy() if policy is None else policy
    if not isinstance(policy_, ImplicitStagePolicy):
        raise TypeError("policy must be an ImplicitStagePolicy or None.")
    y_part_tree = validate_inexact_tree(y_part, name="y_part")
    k_pred_tree = validate_inexact_tree(k_pred, name="k_pred")
    if jax.tree.structure(y_part_tree) != jax.tree.structure(k_pred_tree):
        raise ValueError("k_pred PyTree structure must match y_part.")
    scale_tree = (
        y_part_tree if y_scale is None else validate_inexact_tree(y_scale, name="y_scale")
    )
    coords = _build_stage_coordinates(y_part_tree, policy_.complex_jacobian)
    space = coords.space
    use_dense = _should_use_dense(space.size, policy_)
    cache_ = init_stage_cache(y_part_tree, policy_) if cache is None else cache
    if not isinstance(cache_, StageLinearizationCache):
        raise TypeError("cache must be a StageLinearizationCache or None.")
    t_arr = jnp.asarray(t_stage)
    rdtype = _real_dtype(space.dtype)
    h_arr = jnp.asarray(h)
    if jnp.issubdtype(h_arr.dtype, jnp.integer):
        h_arr = h_arr.astype(rdtype)
    aii_arr = jnp.asarray(a_ii, dtype=h_arr.dtype)
    h_gamma = (h_arr * aii_arr).astype(rdtype)
    return (
        policy_,
        y_part_tree,
        k_pred_tree,
        coords,
        use_dense,
        cache_,
        t_arr,
        h_arr,
        aii_arr,
        rdtype,
        h_gamma,
        coords.to_coords(y_part_tree),
        coords.to_coords(k_pred_tree),
        coords.to_coords(scale_tree),
    )


def solve_implicit_stage(
    f_imp: Callable[[Array, PyTree[Array], Any], PyTree[Array]],
    t_stage: ArrayLike,
    y_part: PyTree[Any],
    k_pred: PyTree[Any],
    h: ArrayLike,
    a_ii: ArrayLike,
    args: Any,
    *,
    y_scale: PyTree[Any] | None = None,
    cache: StageLinearizationCache | None = None,
    policy: ImplicitStagePolicy | None = None,
    new_step: ArrayLike = True,
    force_refresh: ArrayLike = False,
) -> StageSolveResult:
    """Solve increment-centered implicit stage ``G(dk) = (k_pred + dk) - h * f_imp(t, y_stage, args) = 0``."""
    (
        policy_,
        y_part_tree,
        k_pred_tree,
        coords,
        use_dense,
        cache_,
        t_arr,
        h_arr,
        aii_arr,
        rdtype,
        h_gamma,
        y_part_coords,
        k_pred_coords,
        scale_coords,
    ) = _prepare_stage_inputs(
        f_imp, t_stage, y_part, k_pred, h, a_ii, y_scale, cache, policy
    )
    space = coords.space

    def stage_state_from_dk(
        dk_tree: PyTree[Array],
    ) -> tuple[PyTree[Array], PyTree[Array]]:
        k_tree = jax.tree.map(jnp.add, k_pred_tree, dk_tree)
        y_stage_tree = jax.tree.map(
            lambda yp, kp: yp + _scalar_for_leaf(aii_arr, yp) * kp,
            y_part_tree,
            k_tree,
        )
        return k_tree, y_stage_tree

    def residual_coords(dk_vec: Array) -> Array:
        k_tree, y_stage_tree = stage_state_from_dk(coords.from_coords(dk_vec))
        f_val = f_imp(t_arr, y_stage_tree, args)
        res_tree = jax.tree.map(
            lambda k_l, f_l: k_l - _scalar_for_leaf(h_arr, k_l) * f_l, k_tree, f_val
        )
        return coords.to_coords(res_tree)

    def f_imp_coords_diff(y_vec: Array) -> Array:
        return coords.to_coords(f_imp(t_arr, coords.from_coords(y_vec), args))

    match policy_.differentiation_mode:
        case "unrolled":
            solved = _solve_unrolled_branch(
                residual_coords,
                f_imp_coords_diff,
                y_part_coords,
                k_pred_coords,
                scale_coords,
                aii_arr,
                h_gamma,
                cache_,
                space,
                policy_,
                use_dense,
                rdtype,
            )
        case "implicit":
            solved = _solve_implicit_branch(
                f_imp,
                residual_coords,
                t_arr,
                h_arr,
                aii_arr,
                h_gamma,
                args,
                y_part_tree,
                k_pred_tree,
                y_part_coords,
                k_pred_coords,
                scale_coords,
                coords,
                cache_,
                policy_,
                use_dense,
                jnp.asarray(new_step, dtype=jnp.bool_),
                jnp.asarray(force_refresh, dtype=jnp.bool_),
            )
        case _:
            assert_never(policy_.differentiation_mode)

    (
        dk_sol,
        updated_cache,
        status,
        iters,
        jac_evals,
        lu_evals,
        lin_solves,
        stale_retries,
        reuse_tier,
        conv_rate,
    ) = solved
    dk_tree = coords.from_coords(dk_sol)
    k_tree, y_stage_tree = stage_state_from_dk(dk_tree)
    return StageSolveResult(
        dk=dk_tree,
        k=k_tree,
        y_stage=y_stage_tree,
        cache=updated_cache,
        status=status,
        iterations=iters,
        jacobian_evals=jac_evals,
        lu_factorizations=lu_evals,
        linear_solves=lin_solves,
        stale_retries=stale_retries,
        reuse_tier=reuse_tier,
        convergence_rate=conv_rate,
    )


__all__ = [
    "ComplexJacobianMode",
    "ImplicitStagePolicy",
    "StageDerivativeRoute",
    "StageDifferentiationMode",
    "StageJacobianReusePolicy",
    "StageLinearizationCache",
    "StageSolveResult",
    "init_stage_cache",
    "solve_implicit_stage",
]
