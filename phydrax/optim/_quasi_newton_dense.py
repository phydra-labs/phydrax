#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Dense self-scaled Broyden (SSBroyden) and canonical dense BFGS optimizers."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any, assert_never, final, Literal, NamedTuple

import equinox as eqx
import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._iteration import IterationPlan
from .._linear_refresh import LinearRefreshState
from .._tree_math import (
    tree_add_scaled as _tree_add_scaled,
    tree_allfinite as _tree_allfinite,
    tree_norm as _tree_norm,
    tree_where as _tree_where,
    validate_real_inexact_tree as _validate_real_inexact_tree,
)
from ..linalg import HermitianSpectrum
from ..typing import checked, parse
from ._iterative._base import AbstractScalarIterativeMethod
from ._iterative._globalization import (
    strong_wolfe_line_search,
    StrongWolfeLineSearch,
)
from ._iterative._types import (
    IterativeStepMetrics,
    MinimizationProblem,
    MinimizationResult,
    OptimizationCapabilities,
    OptimizationStatus,
    OptimizationTermination,
)
from ._scalar import solve_scalar_iterative
from ._unconstrained import _AbstractScalarExtensionState


type SelfScalingPolicy = Literal["al-baali", "oren-luenberger", "none"]
type BroydenPhiPolicy = Literal["al-baali", "bfgs", "dfp"]
type _BranchResult = tuple[PyTree[Any], PyTree[Any], Array]


@final
class DenseQuasiNewtonState(_AbstractScalarExtensionState):
    """Persistent accepted-point state for dense inverse-Hessian quasi-Newton methods."""

    value: Array
    gradient: PyTree[Array]
    inverse_hessian: Array
    scaling_tau: Array
    broyden_phi: Array
    curvature_skips: Array
    hessian_resets: Array

    def __init__(
        self,
        *,
        value: ArrayLike,
        gradient: PyTree[Any],
        inverse_hessian: ArrayLike,
        scaling_tau: ArrayLike = 1.0,
        broyden_phi: ArrayLike = 1.0,
        curvature_skips: ArrayLike = 0,
        hessian_resets: ArrayLike = 0,
        iteration: ArrayLike = 0,
        initial_optimality_norm: ArrayLike = jnp.nan,
        accepted_steps: ArrayLike = 0,
        rejected_steps: ArrayLike = 0,
        objective_evaluations: ArrayLike = 0,
        gradient_evaluations: ArrayLike = 0,
        hvp_evaluations: ArrayLike = 0,
        linear_solves: ArrayLike = 0,
        linear_iterations: ArrayLike = 0,
        setup_refreshes: ArrayLike = 0,
        numeric_refreshes: ArrayLike = 0,
        linear_refresh_state: LinearRefreshState | None = None,
        direction_fallbacks: ArrayLike = 0,
        metrics: IterativeStepMetrics | None = None,
    ) -> None:
        hessian = jnp.asarray(inverse_hessian)
        if not jnp.issubdtype(hessian.dtype, jnp.floating):
            raise TypeError("inverse_hessian must have a real floating-point dtype.")
        if (
            hessian.ndim != 2
            or hessian.shape[0] != hessian.shape[1]
            or hessian.shape[0] < 1
        ):
            raise ValueError("inverse_hessian must be a non-empty square 2D matrix.")
        scalar_dtype = hessian.dtype
        value_ = jnp.asarray(value, dtype=scalar_dtype)
        if value_.shape != ():
            raise ValueError("value must be a scalar array.")
        scaling_tau_ = jnp.asarray(scaling_tau, dtype=scalar_dtype)
        if scaling_tau_.shape != ():
            raise ValueError("scaling_tau must be a scalar array.")
        broyden_phi_ = jnp.asarray(broyden_phi, dtype=scalar_dtype)
        if broyden_phi_.shape != ():
            raise ValueError("broyden_phi must be a scalar array.")
        curvature_skips_ = jnp.asarray(curvature_skips, dtype=jnp.int32)
        if curvature_skips_.shape != ():
            raise ValueError("curvature_skips must be a scalar array.")
        hessian_resets_ = jnp.asarray(hessian_resets, dtype=jnp.int32)
        if hessian_resets_.shape != ():
            raise ValueError("hessian_resets must be a scalar array.")
        initial_optimality_norm_ = jnp.asarray(
            initial_optimality_norm, dtype=scalar_dtype
        )
        if initial_optimality_norm_.shape != ():
            raise ValueError("initial_optimality_norm must be a scalar array.")
        resolved_metrics = (
            IterativeStepMetrics(objective=jnp.asarray(jnp.nan, dtype=scalar_dtype))
            if metrics is None
            else metrics
        )
        super().__init__(
            iteration=iteration,
            initial_optimality_norm=initial_optimality_norm_,
            accepted_steps=accepted_steps,
            rejected_steps=rejected_steps,
            objective_evaluations=objective_evaluations,
            gradient_evaluations=gradient_evaluations,
            hvp_evaluations=hvp_evaluations,
            linear_solves=linear_solves,
            linear_iterations=linear_iterations,
            setup_refreshes=setup_refreshes,
            numeric_refreshes=numeric_refreshes,
            linear_refresh_state=linear_refresh_state,
            direction_fallbacks=direction_fallbacks,
            metrics=resolved_metrics,
        )
        self.value = value_
        self.gradient = gradient
        self.inverse_hessian = hessian
        self.scaling_tau = scaling_tau_
        self.broyden_phi = broyden_phi_
        self.curvature_skips = curvature_skips_
        self.hessian_resets = hessian_resets_


def _validate_max_dimension(max_dimension: int, /) -> int:
    if isinstance(max_dimension, bool) or not isinstance(max_dimension, int):
        raise TypeError("max_dimension must be a positive integer.")
    if max_dimension < 1:
        raise ValueError("max_dimension must be positive.")
    return max_dimension


def _validate_quasi_newton_controls(
    *,
    curvature_tolerance: float,
    descent_safeguard: float,
    min_scaling: float,
    max_scaling: float,
    max_dimension: int,
) -> tuple[float, float, float, float, int]:
    curv = float(curvature_tolerance)
    safeguard = float(descent_safeguard)
    min_scale = float(min_scaling)
    max_scale = float(max_scaling)
    dimension = _validate_max_dimension(max_dimension)
    if not isfinite(curv) or not 0.0 <= curv < 1.0:
        raise ValueError("curvature_tolerance must be finite and lie in [0, 1).")
    if not isfinite(safeguard) or not 0.0 < safeguard < 1.0:
        raise ValueError("descent_safeguard must be finite and lie in (0, 1).")
    if not isfinite(min_scale) or min_scale <= 0.0:
        raise ValueError("min_scaling must be finite and positive.")
    if not isfinite(max_scale) or max_scale <= 0.0:
        raise ValueError("max_scaling must be finite and positive.")
    if min_scale > max_scale:
        raise ValueError("min_scaling must not exceed max_scaling.")
    return curv, safeguard, min_scale, max_scale, dimension


def _validate_initial_inverse_hessian(
    matrix: ArrayLike | None,
    /,
    *,
    max_dimension: int,
) -> Array | None:
    if matrix is None:
        return None
    array = jnp.asarray(matrix)
    if not jnp.issubdtype(array.dtype, jnp.floating):
        raise TypeError("initial_inverse_hessian must have a real floating-point dtype.")
    if array.ndim != 2 or array.shape[0] != array.shape[1] or array.shape[0] < 1:
        raise ValueError("initial_inverse_hessian must be a non-empty square 2D matrix.")
    if array.shape[0] > max_dimension:
        raise ValueError(
            f"initial_inverse_hessian dimension {array.shape[0]} exceeds "
            f"max_dimension={max_dimension}."
        )
    eps = float(np.finfo(np.dtype(array.dtype)).eps)
    base_tol = max(1e-10, 100.0 * eps)
    zero = jnp.asarray(0.0, dtype=array.dtype)
    one = jnp.asarray(1.0, dtype=array.dtype)
    half = jnp.asarray(0.5, dtype=array.dtype)
    finite = jnp.all(jnp.isfinite(array))
    max_abs = jnp.max(jnp.abs(array))
    safe_scale = jnp.where(finite & (max_abs > zero), max_abs, one)
    safe_normalized = jnp.where(
        finite,
        array / safe_scale,
        jnp.eye(array.shape[0], dtype=array.dtype),
    )
    if isinstance(array, jax.core.Tracer):
        spectrum = HermitianSpectrum(safe_normalized, tolerance=base_tol)
        zero_eig = jnp.asarray(0.0, dtype=spectrum.minimum_eigenvalue.dtype)
        positive_definite = (
            finite & spectrum.valid & (spectrum.minimum_eigenvalue > zero_eig)
        )
        checked_array = eqx.error_if(
            array,
            ~finite,
            "initial_inverse_hessian must be finite.",
        )
        checked_array = eqx.error_if(
            checked_array,
            ~spectrum.valid,
            "initial_inverse_hessian must be symmetric.",
        )
        checked_array = eqx.error_if(
            checked_array,
            ~positive_definite,
            "initial_inverse_hessian must be strictly positive definite.",
        )
        return half * (checked_array + checked_array.T)
    if not bool(finite):
        raise ValueError("initial_inverse_hessian must be finite.")
    spectrum = HermitianSpectrum(safe_normalized, tolerance=base_tol)
    if not bool(spectrum.valid):
        raise ValueError("initial_inverse_hessian must be symmetric.")
    zero_eig = jnp.asarray(0.0, dtype=spectrum.minimum_eigenvalue.dtype)
    if not bool(spectrum.minimum_eigenvalue > zero_eig):
        raise ValueError("initial_inverse_hessian must be strictly positive definite.")
    return half * (array + array.T)


def _resolve_initial_inverse_hessian(
    initial_inverse_hessian: Array | None,
    *,
    dimension: int,
    max_dimension: int,
    dtype: jnp.dtype[Any],
    method_name: str,
) -> Array:
    if dimension < 1:
        raise ValueError("parameters must contain at least one scalar entry.")
    if dimension > max_dimension:
        raise ValueError(
            f"{method_name} has {dimension} variables, exceeding "
            f"max_dimension={max_dimension}."
        )
    if initial_inverse_hessian is None:
        return jnp.eye(dimension, dtype=dtype)
    expected = (dimension, dimension)
    if initial_inverse_hessian.shape != expected:
        raise ValueError(
            f"initial_inverse_hessian must have shape {expected}, "
            f"got {initial_inverse_hessian.shape}."
        )
    return initial_inverse_hessian.astype(dtype)


def _initial_broyden_phi(phi_policy: BroydenPhiPolicy, dtype: jnp.dtype[Any]) -> Array:
    match phi_policy:
        case "dfp":
            return jnp.asarray(0.0, dtype=dtype)
        case "bfgs" | "al-baali":
            return jnp.asarray(1.0, dtype=dtype)
        case _:
            assert_never(phi_policy)


def _compute_self_scaling_tau(
    sy: Array,
    yhy: Array,
    yy: Array,
    *,
    scaling_policy: SelfScalingPolicy,
    min_tau: float,
    max_tau: float,
    step_index: Array,
    first_step_scale: bool,
) -> Array:
    dtype = sy.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    min_t = jnp.asarray(min_tau, dtype=dtype)
    max_t = jnp.asarray(max_tau, dtype=dtype)
    match scaling_policy:
        case "none":
            tau = one
        case "oren-luenberger":
            tau = jnp.clip(sy / yhy, min_t, max_t)
        case "al-baali":
            tau = jnp.clip(jnp.minimum(one, sy / yhy), min_t, max_t)
        case _:
            assert_never(scaling_policy)
    if first_step_scale:
        is_first = step_index == jnp.asarray(0, dtype=jnp.int32)
        first_tau = jnp.clip(sy / yy, min_t, max_t)
        return jnp.where(is_first, first_tau, tau)
    return tau


def _compute_broyden_phi(
    b_k: Array,
    h_k: Array,
    q_valid: Array,
    *,
    phi_policy: BroydenPhiPolicy,
) -> Array:
    """Compute the inverse-form Broyden convex combination parameter ``phi_k``.

    With ``b_k = (s_k^T H_k^{-1} s_k) / (s_k^T y_k)`` and
    ``h_k = (y_k^T H_k y_k) / (s_k^T y_k)``, Cauchy-Schwarz guarantees
    ``a_k = b_k * h_k >= 1`` (so ``1 - a_k <= 0`` with equality iff
    ``H_k y_k`` is collinear with ``s_k``). Under ``phi_policy='al-baali'``,
    ``theta_k = (1 - b_k) / (1 - a_k)`` is safeguarded to the convex Broyden
    class ``[0, 1]`` (retaining BFGS ``1.0`` when ``theta_k < 0`` or
    ``1 - a_k >= -guard``) so ``H_{k+1}`` remains strictly SPD whenever
    ``tau_k > 0`` and ``s_k^T y_k > 0``.
    """
    dtype = b_k.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    match phi_policy:
        case "bfgs":
            return one
        case "dfp":
            return zero
        case "al-baali":
            eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
            guard = jnp.maximum(
                jnp.asarray(1e-12, dtype=dtype),
                jnp.asarray(100.0, dtype=dtype) * eps,
            )
            denom = one - b_k * h_k
            denom_ok = denom < -guard
            safe_denom = jnp.where(denom_ok, denom, one)
            theta = jnp.where(denom_ok, (one - b_k) / safe_denom, one)
            return jnp.where(q_valid & (theta >= zero), jnp.minimum(theta, one), one)
        case _:
            assert_never(phi_policy)


def _dense_quasi_newton_update(
    inverse_hessian: Array,
    step_displacement: Array,
    gradient_difference: Array,
    *,
    scaling_policy: SelfScalingPolicy,
    phi_policy: BroydenPhiPolicy,
    curvature_tolerance: float,
    min_tau: float,
    max_tau: float,
    step_index: Array,
    old_gradient: Array | None = None,
    direction: Array | None = None,
    step_size: Array | None = None,
    first_step_scale: bool = False,
) -> tuple[Array, Array, Array, Array]:
    """Update a dense SPD inverse Hessian via the self-scaled Broyden family.

    Evaluates the dimensionless curvature ratios ``h_k = (y_k^T H_k y_k) /
    (s_k^T y_k)`` and ``b_k = (s_k^T H_k^{-1} s_k) / (s_k^T y_k) = q_k /
    (s_k^T y_k)`` (using ``q_k = -alpha_k^2 (g_k^T p_k)`` without inverting
    ``H_k``), which satisfy Cauchy-Schwarz ``a_k = b_k * h_k >= 1`` and
    objective-scale invariance. Updates::

        H_{k+1} = tau_k * (H_k - (1 - phi_k) (Hy Hy^T) / yHy
                           - phi_k (s Hy^T + Hy s^T) / sy)
                  + (1 + tau_k * phi_k * h_k) * (s s^T) / sy

    in cancellation-free expanded form with exact symmetrization. Returns
    ``(next_H, tau, phi, curvature_skipped)``.
    """
    dtype = inverse_hessian.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    eps = jnp.asarray(jnp.finfo(dtype).eps, dtype=dtype)
    tiny = eps * eps

    s = step_displacement
    y = gradient_difference
    sy = jnp.vdot(s, y).real
    hy = inverse_hessian @ y
    yhy = jnp.vdot(y, hy).real
    yy = jnp.vdot(y, y).real
    s_norm = jnp.linalg.norm(s)
    y_norm = jnp.linalg.norm(y)
    curv_tol = jnp.asarray(curvature_tolerance, dtype=dtype)
    curvature_ok = (
        jnp.isfinite(sy)
        & jnp.isfinite(yhy)
        & jnp.isfinite(yy)
        & jnp.isfinite(s_norm)
        & jnp.isfinite(y_norm)
        & jnp.all(jnp.isfinite(s))
        & jnp.all(jnp.isfinite(y))
        & jnp.all(jnp.isfinite(hy))
        & (sy > curv_tol * s_norm * y_norm)
        & (yhy > zero)
        & (yy > zero)
    )
    safe_sy = jnp.where(curvature_ok, sy, one)
    safe_yhy = jnp.where(curvature_ok, yhy, one)
    safe_yy = jnp.where(curvature_ok, yy, one)

    tau = _compute_self_scaling_tau(
        safe_sy,
        safe_yhy,
        safe_yy,
        scaling_policy=scaling_policy,
        min_tau=min_tau,
        max_tau=max_tau,
        step_index=step_index,
        first_step_scale=first_step_scale,
    )

    # Exact inverse-form identity: since s_k = alpha_k * p_k = -alpha_k * H_k g_k,
    # q_k = s_k^T H_k^{-1} s_k = -alpha_k^2 * (g_k^T p_k) > 0 without inverting H_k.
    if old_gradient is not None and direction is not None and step_size is not None:
        gp = jnp.vdot(old_gradient, direction).real
        q_raw = -(step_size * step_size) * gp
        q_valid = curvature_ok & jnp.isfinite(q_raw) & (q_raw > tiny)
        safe_q = jnp.where(q_valid, q_raw, safe_sy)
    else:
        q_valid = jnp.asarray(False, dtype=jnp.bool_)
        safe_q = safe_sy

    h_k = safe_yhy / safe_sy
    b_k = safe_q / safe_sy
    phi = _compute_broyden_phi(b_k, h_k, q_valid, phi_policy=phi_policy)

    # Expanded Broyden inverse update avoids subtracting and re-adding (Hy Hy^T)/yHy
    # when phi is near 1 (BFGS), preserving accuracy on ill-conditioned problems.
    hy_outer = hy[:, None] * hy[None, :]
    s_outer = s[:, None] * s[None, :]
    cross = s[:, None] * hy[None, :] + hy[:, None] * s[None, :]
    updated = tau * (
        inverse_hessian - (one - phi) * (hy_outer / safe_yhy) - phi * (cross / safe_sy)
    ) + (one + tau * phi * h_k) * (s_outer / safe_sy)
    updated = half * (updated + updated.T)

    update_finite = (
        curvature_ok
        & jnp.isfinite(tau)
        & (tau > zero)
        & jnp.isfinite(phi)
        & jnp.all(jnp.isfinite(updated))
    )
    next_hessian = jnp.where(update_finite, updated, inverse_hessian)
    next_tau = jnp.where(update_finite, tau, one)
    next_phi = jnp.where(update_finite, phi, _initial_broyden_phi(phi_policy, dtype))
    curvature_skipped = ~update_finite
    return next_hessian, next_tau, next_phi, curvature_skipped


def _init_dense_quasi_newton_state(
    parameters: PyTree[Any],
    *,
    initial_inverse_hessian: Array | None,
    phi_policy: BroydenPhiPolicy,
    max_dimension: int,
    method_name: str,
) -> DenseQuasiNewtonState:
    parameters_ = _validate_real_inexact_tree(parameters, name="parameters")
    flat, _ = ravel_pytree(parameters_)
    working_dtype = flat.dtype
    inverse_hessian = _resolve_initial_inverse_hessian(
        initial_inverse_hessian,
        dimension=flat.size,
        max_dimension=max_dimension,
        dtype=working_dtype,
        method_name=method_name,
    )
    zeros = jax.tree.map(jnp.zeros_like, parameters_)
    zero = jnp.asarray(0.0, dtype=working_dtype)
    metric_nan = jnp.asarray(jnp.nan, dtype=working_dtype)
    return DenseQuasiNewtonState(
        value=zero,
        gradient=zeros,
        inverse_hessian=inverse_hessian,
        scaling_tau=jnp.asarray(1.0, dtype=working_dtype),
        broyden_phi=_initial_broyden_phi(phi_policy, working_dtype),
        initial_optimality_norm=metric_nan,
        metrics=IterativeStepMetrics(objective=metric_nan),
    )


def _prepare_dense_quasi_newton_state(
    value_function: Callable[[PyTree[Any]], Any],
    parameters: PyTree[Any],
    *,
    initial_inverse_hessian: Array | None,
    phi_policy: BroydenPhiPolicy,
    max_dimension: int,
    method_name: str,
) -> DenseQuasiNewtonState:
    parameters_ = _validate_real_inexact_tree(parameters, name="parameters")
    flat, _ = ravel_pytree(parameters_)
    working_dtype = flat.dtype
    inverse_hessian = _resolve_initial_inverse_hessian(
        initial_inverse_hessian,
        dimension=flat.size,
        max_dimension=max_dimension,
        dtype=working_dtype,
        method_name=method_name,
    )
    raw_value, gradient = jax.value_and_grad(value_function)(parameters_)
    value = jnp.asarray(raw_value, dtype=working_dtype).reshape(())
    optimality = _tree_norm(gradient).astype(working_dtype)
    return DenseQuasiNewtonState(
        value=value,
        gradient=gradient,
        inverse_hessian=inverse_hessian,
        scaling_tau=jnp.asarray(1.0, dtype=working_dtype),
        broyden_phi=_initial_broyden_phi(phi_policy, working_dtype),
        initial_optimality_norm=optimality,
        objective_evaluations=1,
        gradient_evaluations=1,
        metrics=IterativeStepMetrics(
            objective=value,
            optimality_norm=optimality,
        ),
    )


def _select_descent_direction(
    inverse_hessian: Array,
    flat_gradient: Array,
    *,
    descent_safeguard: float,
) -> tuple[Array, Array, Array]:
    dtype = flat_gradient.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    safeguard = jnp.asarray(descent_safeguard, dtype=dtype)
    h_current = inverse_hessian.astype(dtype)
    proposed = -(h_current @ flat_gradient)
    grad_norm = jnp.linalg.norm(flat_gradient)
    prop_norm = jnp.linalg.norm(proposed)
    prop_dot = jnp.vdot(flat_gradient, proposed).real
    valid = (
        jnp.all(jnp.isfinite(h_current))
        & jnp.all(jnp.isfinite(proposed))
        & jnp.isfinite(prop_dot)
        & (
            (grad_norm == zero)
            | ((prop_norm > zero) & (prop_dot <= -safeguard * grad_norm * prop_norm))
        )
    )
    identity = jnp.eye(flat_gradient.size, dtype=dtype)
    h_work = jnp.where(valid, h_current, identity)
    direction = jnp.where(valid, proposed, -flat_gradient)
    return h_work, direction, ~valid


def _classify_quasi_newton_status(
    *,
    accepted: Array,
    post_converged: Array,
    stagnated: Array,
    budget_exhausted: Array,
    finite_candidate_seen: Array,
) -> Array:
    return jnp.where(
        post_converged,
        jnp.asarray(int(OptimizationStatus.SUCCESS), dtype=jnp.int32),
        jnp.where(
            stagnated,
            jnp.asarray(int(OptimizationStatus.STAGNATION), dtype=jnp.int32),
            jnp.where(
                accepted,
                jnp.asarray(int(OptimizationStatus.ITERATING), dtype=jnp.int32),
                jnp.where(
                    budget_exhausted,
                    jnp.asarray(
                        int(OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED),
                        dtype=jnp.int32,
                    ),
                    jnp.where(
                        finite_candidate_seen,
                        jnp.asarray(
                            int(OptimizationStatus.LINE_SEARCH_FAILED),
                            dtype=jnp.int32,
                        ),
                        jnp.asarray(
                            int(OptimizationStatus.NONFINITE_EVALUATION),
                            dtype=jnp.int32,
                        ),
                    ),
                ),
            ),
        ),
    )


class _QuasiNewtonConfig(NamedTuple):
    line_search: StrongWolfeLineSearch
    scaling_policy: SelfScalingPolicy
    phi_policy: BroydenPhiPolicy
    curvature_tolerance: float
    descent_safeguard: float
    min_scaling: float
    max_scaling: float
    max_dimension: int
    first_step_scale: bool
    method_name: str


class _CurrentEvaluation(NamedTuple):
    value: Array
    gradient: PyTree[Array]
    initial_optimality: Array
    optimality: Array
    objective_evals: Array
    gradient_evals: Array


def _resolve_active_step_status(
    *,
    accepted: Array,
    new_optimality: Array,
    step_norm: Array,
    candidate_parameters: PyTree[Array],
    initial_optimality: Array,
    total_objective_evals: Array,
    finite_candidate_seen: Array,
    termination: OptimizationTermination | None,
    working_dtype: jnp.dtype[Any],
) -> Array:
    threshold = (
        jnp.asarray(0.0, dtype=working_dtype)
        if termination is None
        else termination.optimality_threshold(initial_optimality).astype(working_dtype)
    )
    post_converged = (
        jnp.asarray(False, dtype=jnp.bool_)
        if termination is None
        else accepted & (new_optimality <= threshold)
    )
    stagnated = (
        jnp.asarray(False, dtype=jnp.bool_)
        if termination is None
        else accepted
        & (
            step_norm
            <= termination.step_threshold(_tree_norm(candidate_parameters)).astype(
                working_dtype
            )
        )
        & (new_optimality > threshold)
    )
    budget_exhausted = (
        jnp.asarray(False, dtype=jnp.bool_)
        if termination is None or termination.maximum_evaluations is None
        else total_objective_evals
        >= jnp.asarray(termination.maximum_evaluations, dtype=jnp.int32)
    )
    return _classify_quasi_newton_status(
        accepted=accepted,
        post_converged=post_converged,
        stagnated=stagnated,
        budget_exhausted=budget_exhausted,
        finite_candidate_seen=finite_candidate_seen,
    )


def _quasi_newton_terminal_branch(
    parameters: PyTree[Array],
    state: DenseQuasiNewtonState,
    current: _CurrentEvaluation,
    *,
    finite: Array,
    working_dtype: jnp.dtype[Any],
) -> _BranchResult:
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    status = jnp.where(
        finite,
        jnp.asarray(int(OptimizationStatus.SUCCESS), dtype=jnp.int32),
        jnp.asarray(int(OptimizationStatus.NONFINITE_EVALUATION), dtype=jnp.int32),
    )
    updated = DenseQuasiNewtonState(
        value=current.value,
        gradient=current.gradient,
        inverse_hessian=state.inverse_hessian.astype(working_dtype),
        scaling_tau=state.scaling_tau.astype(working_dtype),
        broyden_phi=state.broyden_phi.astype(working_dtype),
        curvature_skips=state.curvature_skips,
        hessian_resets=state.hessian_resets,
        iteration=state.iteration + one_i32,
        initial_optimality_norm=current.initial_optimality,
        accepted_steps=state.accepted_steps,
        rejected_steps=state.rejected_steps + (~finite).astype(jnp.int32),
        objective_evaluations=current.objective_evals,
        gradient_evaluations=current.gradient_evals,
        hvp_evaluations=state.hvp_evaluations,
        linear_solves=state.linear_solves,
        linear_iterations=state.linear_iterations,
        setup_refreshes=state.setup_refreshes,
        numeric_refreshes=state.numeric_refreshes,
        linear_refresh_state=state.linear_refresh_state,
        direction_fallbacks=state.direction_fallbacks,
        metrics=IterativeStepMetrics(
            objective=current.value,
            optimality_norm=current.optimality,
            accepted=finite,
            status=status,
        ),
    )
    dynamic, _ = eqx.partition(updated, eqx.is_array)
    return parameters, dynamic, current.value


def _quasi_newton_active_branch(
    value_function: Callable[[PyTree[Any]], Any],
    parameters: PyTree[Array],
    flat_parameters: Array,
    unravel: Callable[[Array], PyTree[Array]],
    state: DenseQuasiNewtonState,
    current: _CurrentEvaluation,
    *,
    termination: OptimizationTermination | None,
    config: _QuasiNewtonConfig,
    working_dtype: jnp.dtype[Any],
) -> _BranchResult:
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    flat_gradient, _ = ravel_pytree(current.gradient)
    h_work, flat_direction, reset_triggered = _select_descent_direction(
        state.inverse_hessian,
        flat_gradient,
        descent_safeguard=config.descent_safeguard,
    )
    remaining_evals = (
        None
        if termination is None or termination.maximum_evaluations is None
        else jnp.asarray(termination.maximum_evaluations, dtype=jnp.int32)
        - current.objective_evals
    )
    search = strong_wolfe_line_search(
        jax.value_and_grad(value_function),
        parameters,
        current.value,
        current.gradient,
        unravel(flat_direction),
        step=_tree_add_scaled,
        contains=_tree_allfinite,
        policy=config.line_search,
        maximum_evaluations=remaining_evals,
    )
    accepted = search.accepted
    step_size = search.rate.astype(working_dtype)
    flat_next_parameters, _ = ravel_pytree(search.parameters)
    flat_next_gradient, _ = ravel_pytree(search.gradient)
    candidate_hessian, candidate_tau, candidate_phi, update_skipped = (
        _dense_quasi_newton_update(
            h_work,
            flat_next_parameters - flat_parameters,
            flat_next_gradient - flat_gradient,
            scaling_policy=config.scaling_policy,
            phi_policy=config.phi_policy,
            curvature_tolerance=config.curvature_tolerance,
            min_tau=config.min_scaling,
            max_tau=config.max_scaling,
            step_index=state.accepted_steps,
            old_gradient=flat_gradient,
            direction=flat_direction,
            step_size=step_size,
            first_step_scale=config.first_step_scale,
        )
    )
    apply_update = accepted & (~update_skipped)
    next_parameters = _tree_where(accepted, search.parameters, parameters)
    next_gradient = _tree_where(accepted, search.gradient, current.gradient)
    next_value = jnp.where(accepted, search.value.astype(working_dtype), current.value)
    new_optimality = _tree_norm(search.gradient).astype(working_dtype)
    step_norm = step_size * jnp.linalg.norm(flat_direction)
    total_objective_evals = current.objective_evals + search.evaluations
    status = _resolve_active_step_status(
        accepted=accepted,
        new_optimality=new_optimality,
        step_norm=step_norm,
        candidate_parameters=search.parameters,
        initial_optimality=current.initial_optimality,
        total_objective_evals=total_objective_evals,
        finite_candidate_seen=search.finite_candidate_seen,
        termination=termination,
        working_dtype=working_dtype,
    )
    reset_increment = reset_triggered.astype(jnp.int32)
    updated = DenseQuasiNewtonState(
        value=next_value,
        gradient=next_gradient,
        inverse_hessian=jnp.where(apply_update, candidate_hessian, h_work),
        scaling_tau=jnp.where(
            apply_update, candidate_tau, state.scaling_tau.astype(working_dtype)
        ),
        broyden_phi=jnp.where(
            apply_update, candidate_phi, state.broyden_phi.astype(working_dtype)
        ),
        curvature_skips=(
            state.curvature_skips + (accepted & update_skipped).astype(jnp.int32)
        ),
        hessian_resets=state.hessian_resets + reset_increment,
        iteration=state.iteration + one_i32,
        initial_optimality_norm=current.initial_optimality,
        accepted_steps=state.accepted_steps + accepted.astype(jnp.int32),
        rejected_steps=state.rejected_steps + (~accepted).astype(jnp.int32),
        objective_evaluations=total_objective_evals,
        gradient_evaluations=current.gradient_evals + search.evaluations,
        hvp_evaluations=state.hvp_evaluations,
        linear_solves=state.linear_solves,
        linear_iterations=state.linear_iterations,
        setup_refreshes=state.setup_refreshes,
        numeric_refreshes=state.numeric_refreshes,
        linear_refresh_state=state.linear_refresh_state,
        direction_fallbacks=state.direction_fallbacks + reset_increment,
        metrics=IterativeStepMetrics(
            objective=next_value,
            optimality_norm=jnp.where(accepted, new_optimality, current.optimality),
            step_norm=step_norm,
            accepted_step_size=step_size,
            globalization_evaluations=search.evaluations,
            accepted=accepted,
            direction_fallback=reset_triggered,
            status=status,
        ),
    )
    dynamic, _ = eqx.partition(updated, eqx.is_array)
    return next_parameters, dynamic, next_value


def _dense_quasi_newton_step(
    value_function: Callable[[PyTree[Any]], Any],
    parameters: PyTree[Any],
    state: DenseQuasiNewtonState,
    *,
    termination: OptimizationTermination | None,
    config: _QuasiNewtonConfig,
) -> tuple[PyTree[Any], DenseQuasiNewtonState, Array]:
    parameters_ = _validate_real_inexact_tree(parameters, name="parameters")
    flat_parameters, unravel = ravel_pytree(parameters_)
    dimension = flat_parameters.size
    if dimension < 1:
        raise ValueError("parameters must contain at least one scalar entry.")
    if dimension > config.max_dimension:
        raise ValueError(
            f"{config.method_name} has {dimension} variables, exceeding "
            f"max_dimension={config.max_dimension}."
        )
    if state.inverse_hessian.shape != (dimension, dimension):
        raise ValueError(
            f"state.inverse_hessian must have shape {(dimension, dimension)}, "
            f"got {state.inverse_hessian.shape}."
        )

    _, static_state = eqx.partition(state, eqx.is_array)
    working_dtype = flat_parameters.dtype
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)

    def _reuse_cached(_unused: None) -> tuple[Array, PyTree[Array], Array, Array, Array]:
        return (
            state.value.astype(working_dtype),
            state.gradient,
            state.initial_optimality_norm.astype(working_dtype),
            state.objective_evaluations,
            state.gradient_evaluations,
        )

    def _evaluate_initial(
        _unused: None,
    ) -> tuple[Array, PyTree[Array], Array, Array, Array]:
        raw_value, raw_gradient = jax.value_and_grad(value_function)(parameters_)
        val = jnp.asarray(raw_value, dtype=working_dtype).reshape(())
        opt = _tree_norm(raw_gradient).astype(working_dtype)
        return (
            val,
            raw_gradient,
            opt,
            state.objective_evaluations + one_i32,
            state.gradient_evaluations + one_i32,
        )

    val, grad, init_opt, obj_evals, grad_evals = jax.lax.cond(
        state.objective_evaluations > zero_i32,
        _reuse_cached,
        _evaluate_initial,
        None,
    )
    optimality = _tree_norm(grad).astype(working_dtype)
    current = _CurrentEvaluation(val, grad, init_opt, optimality, obj_evals, grad_evals)
    finite = (
        jnp.isfinite(val)
        & jnp.isfinite(optimality)
        & _tree_allfinite(parameters_)
        & _tree_allfinite(grad)
    )
    converged = (
        jnp.asarray(False, dtype=jnp.bool_)
        if termination is None
        else optimality
        <= termination.optimality_threshold(init_opt).astype(working_dtype)
    )

    def _terminal_step(_unused: None) -> _BranchResult:
        return _quasi_newton_terminal_branch(
            parameters_, state, current, finite=finite, working_dtype=working_dtype
        )

    def _active_step(_unused: None) -> _BranchResult:
        return _quasi_newton_active_branch(
            value_function,
            parameters_,
            flat_parameters,
            unravel,
            state,
            current,
            termination=termination,
            config=config,
            working_dtype=working_dtype,
        )

    next_parameters, dynamic_state, objective = jax.lax.cond(
        (~finite) | converged,
        _terminal_step,
        _active_step,
        None,
    )
    return next_parameters, eqx.combine(dynamic_state, static_state), objective


@final
class SSBroyden(AbstractScalarIterativeMethod):
    """Dense self-scaled Broyden quasi-Newton method with Strong-Wolfe line search."""

    line_search: StrongWolfeLineSearch
    initial_inverse_hessian: Array | None
    scaling: SelfScalingPolicy = eqx.field(static=True)
    broyden_phi: BroydenPhiPolicy = eqx.field(static=True)
    first_step_scale: bool = eqx.field(static=True)
    curvature_tolerance: float = eqx.field(static=True)
    descent_safeguard: float = eqx.field(static=True)
    min_scaling: float = eqx.field(static=True)
    max_scaling: float = eqx.field(static=True)
    max_dimension: int = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        scaling: SelfScalingPolicy = "al-baali",
        broyden_phi: BroydenPhiPolicy = "al-baali",
        line_search: StrongWolfeLineSearch | None = None,
        initial_inverse_hessian: ArrayLike | None = None,
        first_step_scale: bool = True,
        curvature_tolerance: float = 1e-12,
        descent_safeguard: float = 1e-12,
        min_scaling: float = 1e-4,
        max_scaling: float = 1e4,
        max_dimension: int = 4096,
    ) -> None:
        scaling_ = parse(scaling, SelfScalingPolicy, "scaling")
        phi_ = parse(broyden_phi, BroydenPhiPolicy, "broyden_phi")
        search = StrongWolfeLineSearch() if line_search is None else line_search
        curv, safeguard, min_scale, max_scale, dimension = (
            _validate_quasi_newton_controls(
                curvature_tolerance=curvature_tolerance,
                descent_safeguard=descent_safeguard,
                min_scaling=min_scaling,
                max_scaling=max_scaling,
                max_dimension=max_dimension,
            )
        )
        validated_hessian = _validate_initial_inverse_hessian(
            initial_inverse_hessian,
            max_dimension=dimension,
        )
        self.line_search = search
        self.initial_inverse_hessian = validated_hessian
        self.scaling = scaling_
        self.broyden_phi = phi_
        self.first_step_scale = bool(first_step_scale)
        self.curvature_tolerance = curv
        self.descent_safeguard = safeguard
        self.min_scaling = min_scale
        self.max_scaling = max_scale
        self.max_dimension = dimension

    @property
    def method_id(self) -> str:
        return f"ss-broyden/{self.scaling}/{self.broyden_phi}"

    @property
    def globalization_id(self) -> str:
        return "strong-wolfe"

    @property
    def capabilities(self) -> OptimizationCapabilities:
        return OptimizationCapabilities(
            scalar_objective=True,
            residual_objective=False,
            matrix_free=False,
            prepared_refresh=False,
            implicit_differentiation=True,
        )

    def init(self, parameters: PyTree[Any], /) -> DenseQuasiNewtonState:
        return _init_dense_quasi_newton_state(
            parameters,
            initial_inverse_hessian=self.initial_inverse_hessian,
            phi_policy=self.broyden_phi,
            max_dimension=self.max_dimension,
            method_name="SSBroyden",
        )

    @checked
    def prepare_state(
        self,
        value_function: Callable[[PyTree[Any]], Any],
        parameters: PyTree[Any],
        /,
    ) -> DenseQuasiNewtonState:
        return _prepare_dense_quasi_newton_state(
            value_function,
            parameters,
            initial_inverse_hessian=self.initial_inverse_hessian,
            phi_policy=self.broyden_phi,
            max_dimension=self.max_dimension,
            method_name="SSBroyden",
        )

    @checked
    def step(
        self,
        value_function: Callable[[PyTree[Any]], Any],
        parameters: PyTree[Any],
        state: DenseQuasiNewtonState,
        /,
        *,
        termination: OptimizationTermination | None,
    ) -> tuple[PyTree[Any], DenseQuasiNewtonState, Array]:
        return _dense_quasi_newton_step(
            value_function,
            parameters,
            state,
            termination=termination,
            config=_QuasiNewtonConfig(
                line_search=self.line_search,
                scaling_policy=self.scaling,
                phi_policy=self.broyden_phi,
                curvature_tolerance=self.curvature_tolerance,
                descent_safeguard=self.descent_safeguard,
                min_scaling=self.min_scaling,
                max_scaling=self.max_scaling,
                max_dimension=self.max_dimension,
                first_step_scale=(
                    self.first_step_scale and self.initial_inverse_hessian is None
                ),
                method_name="SSBroyden",
            ),
        )

    @checked
    def step_metrics(self, state: DenseQuasiNewtonState, /) -> IterativeStepMetrics:
        return state.metrics

    def solve(
        self,
        problem: MinimizationProblem,
        initial_parameters: PyTree[Any],
        /,
        *,
        termination: OptimizationTermination,
        args: Any,
        iteration: IterationPlan | None = None,
    ) -> MinimizationResult:
        return solve_scalar_iterative(
            self,
            problem,
            initial_parameters,
            termination=termination,
            args=args,
            iteration=iteration,
        )


@final
class BFGS(AbstractScalarIterativeMethod):
    """Canonical dense BFGS quasi-Newton method with Strong-Wolfe line search."""

    line_search: StrongWolfeLineSearch
    initial_inverse_hessian: Array | None
    first_step_scale: bool = eqx.field(static=True)
    curvature_tolerance: float = eqx.field(static=True)
    descent_safeguard: float = eqx.field(static=True)
    max_dimension: int = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        line_search: StrongWolfeLineSearch | None = None,
        initial_inverse_hessian: ArrayLike | None = None,
        first_step_scale: bool = True,
        curvature_tolerance: float = 1e-12,
        descent_safeguard: float = 1e-12,
        max_dimension: int = 4096,
    ) -> None:
        search = StrongWolfeLineSearch() if line_search is None else line_search
        curv, safeguard, _, _, dimension = _validate_quasi_newton_controls(
            curvature_tolerance=curvature_tolerance,
            descent_safeguard=descent_safeguard,
            min_scaling=1.0,
            max_scaling=1.0,
            max_dimension=max_dimension,
        )
        validated_hessian = _validate_initial_inverse_hessian(
            initial_inverse_hessian,
            max_dimension=dimension,
        )
        self.line_search = search
        self.initial_inverse_hessian = validated_hessian
        self.first_step_scale = bool(first_step_scale)
        self.curvature_tolerance = curv
        self.descent_safeguard = safeguard
        self.max_dimension = dimension

    @property
    def method_id(self) -> str:
        return "bfgs"

    @property
    def globalization_id(self) -> str:
        return "strong-wolfe"

    @property
    def capabilities(self) -> OptimizationCapabilities:
        return OptimizationCapabilities(
            scalar_objective=True,
            residual_objective=False,
            matrix_free=False,
            prepared_refresh=False,
            implicit_differentiation=True,
        )

    def init(self, parameters: PyTree[Any], /) -> DenseQuasiNewtonState:
        return _init_dense_quasi_newton_state(
            parameters,
            initial_inverse_hessian=self.initial_inverse_hessian,
            phi_policy="bfgs",
            max_dimension=self.max_dimension,
            method_name="BFGS",
        )

    @checked
    def prepare_state(
        self,
        value_function: Callable[[PyTree[Any]], Any],
        parameters: PyTree[Any],
        /,
    ) -> DenseQuasiNewtonState:
        return _prepare_dense_quasi_newton_state(
            value_function,
            parameters,
            initial_inverse_hessian=self.initial_inverse_hessian,
            phi_policy="bfgs",
            max_dimension=self.max_dimension,
            method_name="BFGS",
        )

    @checked
    def step(
        self,
        value_function: Callable[[PyTree[Any]], Any],
        parameters: PyTree[Any],
        state: DenseQuasiNewtonState,
        /,
        *,
        termination: OptimizationTermination | None,
    ) -> tuple[PyTree[Any], DenseQuasiNewtonState, Array]:
        return _dense_quasi_newton_step(
            value_function,
            parameters,
            state,
            termination=termination,
            config=_QuasiNewtonConfig(
                line_search=self.line_search,
                scaling_policy="none",
                phi_policy="bfgs",
                curvature_tolerance=self.curvature_tolerance,
                descent_safeguard=self.descent_safeguard,
                min_scaling=1e-12,
                max_scaling=1e12,
                max_dimension=self.max_dimension,
                first_step_scale=(
                    self.first_step_scale and self.initial_inverse_hessian is None
                ),
                method_name="BFGS",
            ),
        )

    @checked
    def step_metrics(self, state: DenseQuasiNewtonState, /) -> IterativeStepMetrics:
        return state.metrics

    def solve(
        self,
        problem: MinimizationProblem,
        initial_parameters: PyTree[Any],
        /,
        *,
        termination: OptimizationTermination,
        args: Any,
        iteration: IterationPlan | None = None,
    ) -> MinimizationResult:
        return solve_scalar_iterative(
            self,
            problem,
            initial_parameters,
            termination=termination,
            args=args,
            iteration=iteration,
        )


__all__ = [
    "BFGS",
    "BroydenPhiPolicy",
    "DenseQuasiNewtonState",
    "SelfScalingPolicy",
    "SSBroyden",
]
