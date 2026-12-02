#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Alpha-fair utility allocation with implicit dual differentiation and WMMSE beamforming."""

from __future__ import annotations

from math import isfinite
from numbers import Integral
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..linalg import (
    DenseLinearOperator,
    FactorizationPolicy,
    factorize,
    FailurePolicy,
    GMRES,
    HermitianPrecisionPolicy,
    HermitianSpectrum,
    LinearSolvePolicy,
    LinearSolveStatus,
    OperatorProperties,
    RHSLayout,
    TolerancePolicy,
)
from ..nonlinear import (
    implicit_root_result,
    NewtonKrylov,
    NonlinearSystemProblem,
    NonlinearTermination,
)
from ..typing import checked


@final
class AlphaFairAllocationPlan(StrictModule, NonTrainableState):
    """Batched alpha-fair allocation via log-dual bisection and implicit root differentiation."""

    alpha: float = eqx.field(static=True)
    bisection_steps: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        bisection_steps: int = 64,
        tolerance: float = 1e-12,
    ) -> None:
        a_val = float(alpha)
        tol = float(tolerance)
        if not isfinite(a_val) or a_val <= 0.0:
            raise ValueError("alpha must be finite and strictly positive.")
        if isinstance(bisection_steps, bool) or not isinstance(bisection_steps, Integral):
            raise TypeError("bisection_steps must be a positive integer.")
        steps = int(bisection_steps)
        if steps < 1:
            raise ValueError("bisection_steps must be positive.")
        if not isfinite(tol) or tol < 0.0:
            raise ValueError("tolerance must be finite and non-negative.")
        self.alpha = a_val
        self.bisection_steps = steps
        self.tolerance = tol
        self.plan_id = canonical_fingerprint(
            {
                "kind": "alpha-fair-allocation-plan",
                "alpha": a_val,
                "bisection_steps": steps,
                "tolerance": tol,
            }
        )


@final
class AlphaFairAllocationResult(StrictModule, NonTrainableState):
    """Optimal alpha-fair resource allocation, dual multiplier, utility, and KKT evidence."""

    allocation: Array
    dual_multiplier: Array
    utility: Array
    budget_residual: Array
    budget_active: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


def _alpha_fair_primal(
    eta: Array,
    log_weights: Array,
    lower: Array,
    upper: Array,
    alpha: Array,
) -> Array:
    # Keep trial evaluations representable without imposing an allocation floor.
    dtype = log_weights.dtype
    max_log = jnp.nextafter(
        jnp.log(jnp.asarray(jnp.finfo(dtype).max, dtype=dtype)),
        jnp.asarray(-jnp.inf, dtype=dtype),
    )
    raw = jnp.exp(jnp.minimum((log_weights - eta) / alpha, max_log))
    return jnp.clip(raw, lower, upper)


def _alpha_fair_utility(
    allocation: Array,
    weights: Array,
    alpha: float,
) -> Array:
    dtype = allocation.dtype
    if alpha == 1.0:
        return jnp.sum(weights * jnp.log(allocation), axis=-1)
    one_minus_a = jnp.asarray(1.0 - alpha, dtype=dtype)
    return jnp.sum(weights * (allocation**one_minus_a) / one_minus_a, axis=-1)


def _solve_alpha_fair_single(
    plan: AlphaFairAllocationPlan,
    weights: Array,
    budget: Array,
    lower: Array,
    upper: Array,
) -> AlphaFairAllocationResult:
    dtype = weights.dtype
    n_items = weights.shape[0]
    zero = jnp.asarray(0.0, dtype=dtype)
    alpha_arr = jnp.asarray(plan.alpha, dtype=dtype)
    tol = jnp.asarray(max(plan.tolerance, 8.0 * jnp.finfo(dtype).eps), dtype=dtype)

    input_ok = (
        jnp.all(jnp.isfinite(weights))
        & jnp.all(weights > zero)
        & jnp.isfinite(budget)
        & (budget > zero)
        & jnp.all(jnp.isfinite(lower))
        & jnp.all(lower >= zero)
        & jnp.all(upper >= lower)
    )
    sum_lower = jnp.sum(lower)
    sum_upper = jnp.sum(upper)
    feasible = input_ok & (sum_lower <= budget)
    capped = sum_upper <= budget
    budget_active = feasible & ~capped & (sum_lower < budget)

    safe_w = jnp.where(
        jnp.isfinite(weights) & (weights > zero), weights, jnp.asarray(1.0, dtype=dtype)
    )
    safe_budget = jnp.where(
        jnp.isfinite(budget) & (budget > zero), budget, jnp.asarray(1.0, dtype=dtype)
    )
    safe_lo = jnp.where(jnp.isfinite(lower) & (lower >= zero), lower, zero)
    safe_hi = jnp.where(upper >= safe_lo, upper, safe_lo + jnp.asarray(1.0, dtype=dtype))
    log_w = jnp.log(safe_w)

    # At the lower endpoint every unclipped allocation is at least the budget.
    # At the upper endpoint it is at most the free budget per item.
    slack = jnp.where(budget_active, safe_budget - sum_lower, safe_budget)
    eta_lo_init = jnp.min(log_w) - alpha_arr * jnp.log(safe_budget)
    eta_hi_init = jnp.max(log_w) - alpha_arr * (
        jnp.log(slack) - jnp.log(jnp.asarray(n_items, dtype=dtype))
    )

    def bisect_step(
        carry: tuple[Array, Array], _: None
    ) -> tuple[tuple[Array, Array], None]:
        lo_e, hi_e = carry
        mid = jnp.asarray(0.5, dtype=dtype) * (lo_e + hi_e)
        x_mid = _alpha_fair_primal(mid, log_w, safe_lo, safe_hi, alpha_arr)
        go_right = jnp.sum(x_mid / safe_budget) > 1.0
        return (jnp.where(go_right, mid, lo_e), jnp.where(go_right, hi_e, mid)), None

    (final_lo, final_hi), _ = jax.lax.scan(
        bisect_step,
        (eta_lo_init, eta_hi_init),
        xs=None,
        length=plan.bisection_steps,
    )
    eta_bisect = jax.lax.stop_gradient(
        jnp.asarray(0.5, dtype=dtype) * (final_lo + final_hi)
    )

    # Exact implicit differentiation of the 1D dual root sum_i x_i(eta) - budget = 0
    # via phydrax.nonlinear.implicit_root_result (warm-started from bisection root).
    def dual_residual(
        eta_vec: Array, args: tuple[Array, Array, Array, Array, Array]
    ) -> Array:
        lw_a, bud_a, lo_a, hi_a, act_a = args
        e_scalar = eta_vec[0]
        alloc = _alpha_fair_primal(e_scalar, lw_a, lo_a, hi_a, alpha_arr)
        s_val = jnp.sum(alloc / bud_a) - 1.0
        # When budget constraint is inactive, use identity residual (eta - eta_bisect) = 0
        # so the 1x1 Jacobian is nonsingular and gradients through active allocation stay clean.
        res = jnp.where(act_a, s_val, e_scalar - eta_bisect)
        return res[None]

    problem = NonlinearSystemProblem(
        dual_residual,
        problem_id=f"alpha-fair-dual-root:{plan.plan_id}",
    )
    method = NewtonKrylov(
        linear_policy=LinearSolvePolicy(
            GMRES(restart=2),
            tolerance=TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=4),
        )
    )
    term = NonlinearTermination(
        absolute_residual=max(plan.tolerance, 1e-13),
        relative_residual=1e-13,
        maximum_steps=8,
    )
    root_res = implicit_root_result(
        problem,
        eta_bisect[None],
        method=method,
        termination=term,
        args=(log_w, safe_budget, safe_lo, safe_hi, budget_active),
    )
    eta_star = root_res.state[0]
    x_active = _alpha_fair_primal(eta_star, log_w, safe_lo, safe_hi, alpha_arr)
    x_capped = jnp.where(capped, safe_hi, safe_lo)
    allocation = jnp.where(budget_active, x_active, x_capped)
    lower_pinned = feasible & ~capped & (sum_lower == budget)
    free = safe_hi > safe_lo
    log_lo = jnp.log(jnp.where(safe_lo > zero, safe_lo, 1.0))
    lower_eta = jnp.max(
        jnp.where(
            free,
            jnp.where(safe_lo > zero, log_w - alpha_arr * log_lo, jnp.inf),
            -jnp.inf,
        )
    )
    dual_mu = jnp.where(
        budget_active,
        jnp.exp(eta_star),
        jnp.where(lower_pinned, jnp.exp(lower_eta), zero),
    )
    allocated = jnp.sum(allocation)
    budget_res = jnp.where(
        budget_active,
        jnp.abs(allocated - safe_budget),
        jnp.maximum(allocated - safe_budget, zero),
    )
    utility = _alpha_fair_utility(allocation, safe_w, plan.alpha)
    valid = (
        feasible & jnp.all(jnp.isfinite(allocation)) & (budget_res / safe_budget <= tol)
    )
    return AlphaFairAllocationResult(
        allocation=allocation,
        dual_multiplier=dual_mu,
        utility=utility,
        budget_residual=budget_res,
        budget_active=budget_active | lower_pinned,
        valid=valid,
        plan_id=plan.plan_id,
    )


@checked
def solve_alpha_fair_allocation(
    plan: AlphaFairAllocationPlan,
    weights: ArrayLike,
    budget: ArrayLike,
    /,
    *,
    lower_bounds: ArrayLike | None = None,
    upper_bounds: ArrayLike | None = None,
) -> AlphaFairAllocationResult:
    """Solve batched alpha-fair utility maximization with exact implicit dual derivatives."""
    w = jnp.asarray(weights)
    if jnp.iscomplexobj(w):
        raise TypeError("weights must be real-valued.")
    if not jnp.issubdtype(w.dtype, jnp.inexact):
        w = w.astype(jnp.float64)
    if w.ndim < 1 or w.shape[-1] < 1:
        raise ValueError("weights must have shape (*batch, N) with N >= 1.")
    batch_shape = w.shape[:-1]
    n_items = w.shape[-1]
    bud = jnp.broadcast_to(jnp.asarray(budget, dtype=w.dtype), batch_shape)
    lo = (
        jnp.zeros_like(w)
        if lower_bounds is None
        else jnp.broadcast_to(jnp.asarray(lower_bounds, dtype=w.dtype), w.shape)
    )
    hi = (
        jnp.full_like(w, jnp.inf)
        if upper_bounds is None
        else jnp.broadcast_to(jnp.asarray(upper_bounds, dtype=w.dtype), w.shape)
    )
    if not batch_shape:
        return _solve_alpha_fair_single(plan, w, bud, lo, hi)
    flat_w = w.reshape((-1, n_items))
    flat_b = bud.reshape((-1,))
    flat_lo = lo.reshape((-1, n_items))
    flat_hi = hi.reshape((-1, n_items))
    res = jax.vmap(
        lambda wi, bi, loi, hii: _solve_alpha_fair_single(plan, wi, bi, loi, hii)
    )(flat_w, flat_b, flat_lo, flat_hi)
    return AlphaFairAllocationResult(
        allocation=res.allocation.reshape(batch_shape + (n_items,)),
        dual_multiplier=res.dual_multiplier.reshape(batch_shape),
        utility=res.utility.reshape(batch_shape),
        budget_residual=res.budget_residual.reshape(batch_shape),
        budget_active=res.budget_active.reshape(batch_shape),
        valid=res.valid.reshape(batch_shape),
        plan_id=plan.plan_id,
    )


@final
class WMMSEBeamformingPlan(StrictModule, NonTrainableState):
    """Multi-user / multi-cell MIMO weighted sum-rate WMMSE beamforming plan."""

    max_iterations: int = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    dual_bisection_steps: int = eqx.field(static=True)
    regularization: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_iterations: int = 30,
        tolerance: float = 1e-8,
        dual_bisection_steps: int = 50,
        regularization: float = 1e-12,
    ) -> None:
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, Integral):
            raise TypeError("max_iterations must be a positive integer.")
        if isinstance(dual_bisection_steps, bool) or not isinstance(
            dual_bisection_steps, Integral
        ):
            raise TypeError("dual_bisection_steps must be a positive integer.")
        iters = int(max_iterations)
        d_steps = int(dual_bisection_steps)
        tol = float(tolerance)
        reg = float(regularization)
        if iters < 1 or d_steps < 1:
            raise ValueError("max_iterations and dual_bisection_steps must be positive.")
        if not isfinite(tol) or tol < 0.0:
            raise ValueError("tolerance must be finite and non-negative.")
        if not isfinite(reg) or reg <= 0.0:
            raise ValueError("regularization must be finite and positive.")
        self.max_iterations = iters
        self.tolerance = tol
        self.dual_bisection_steps = d_steps
        self.regularization = reg
        self.plan_id = canonical_fingerprint(
            {
                "kind": "wmmse-beamforming-plan",
                "max_iterations": iters,
                "tolerance": tol,
                "dual_bisection_steps": d_steps,
                "regularization": reg,
            }
        )


@final
class WMMSEBeamformingResult(StrictModule, NonTrainableState):
    """Optimized WMMSE beamformers, rates, monotonic objective history, and power evidence."""

    beamformers: Array
    receive_filters: Array
    mse_weights: Array
    dual_multipliers: Array
    user_rates: Array
    weighted_sum_rate: Array
    objective_history: Array
    power_used: Array
    power_violation: Array
    monotonic: Array
    iterations_used: Array
    converged: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


def _cholesky_solve_pd(
    matrix: Array,
    rhs: Array,
    reg: float,
) -> tuple[Array, Array, Array]:
    """Solve Hermitian PD system A X = B via phydrax.linalg Cholesky; return (X, logdet, ok)."""
    real_dtype = matrix.real.dtype
    dtype = matrix.dtype
    dim = matrix.shape[-1]
    herm = jnp.asarray(0.5, dtype=real_dtype) * (
        matrix + jnp.conj(jnp.swapaxes(matrix, -1, -2))
    ) + jnp.asarray(reg, dtype=dtype) * jnp.eye(dim, dtype=dtype)
    op = DenseLinearOperator(
        herm,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    fact = factorize(op, FactorizationPolicy("cholesky", failure=FailurePolicy("status")))
    solved = fact.solve(rhs, rhs_layout=RHSLayout((rhs.shape[-1],)))
    logdet = fact.log_abs_determinant()
    ok = jnp.all(solved.status == int(LinearSolveStatus.SUCCESS)) & jnp.all(
        jnp.isfinite(solved.value)
    )
    return solved.value, logdet, ok


def _update_bs_beamformers(
    a_mat: Array,
    b_list: Array,
    in_cell: Array,
    p_budget: Array,
    reg: float,
    bisection_steps: int,
) -> tuple[Array, Array, Array]:
    """Solve (A_b + mu I) V_k = B_k for all users k in cell b with sum ||V_k||_F^2 <= P_max."""
    dtype = a_mat.dtype
    real_dtype = a_mat.real.dtype
    n_t = a_mat.shape[-1]
    zero = jnp.asarray(0.0, dtype=real_dtype)
    herm_a = jnp.asarray(0.5, dtype=real_dtype) * (
        a_mat + jnp.conj(jnp.swapaxes(a_mat, -1, -2))
    )
    spectrum = HermitianSpectrum(herm_a, precision=HermitianPrecisionPolicy())
    evals = jnp.maximum(jnp.real(spectrum.eigenvalues), zero)  # (N_t,)
    q_mat = spectrum.eigenvectors  # (N_t, N_t)
    q_h = jnp.conj(jnp.swapaxes(q_mat, -1, -2))
    # Project B_k (K, N_t, d) onto eigenbasis: phi_k = Q^H B_k
    phi = jnp.matmul(q_h[None, :, :], b_list)  # (K, N_t, d)
    # Energy per eigenmode across users belonging to cell b:
    user_mode_energy = jnp.sum(jnp.real(phi * jnp.conj(phi)), axis=-1)  # (K, N_t)
    c_modes = jnp.sum(
        jnp.where(in_cell[:, None], user_mode_energy, zero), axis=0
    )  # (N_t,)

    reg_r = jnp.asarray(reg, dtype=real_dtype)
    total_c = jnp.sum(c_modes)
    p_at_zero = jnp.sum(c_modes / ((evals + reg_r) ** 2))
    needs_dual = (total_c > zero) & (p_at_zero > p_budget)

    # Upper bracket since each denominator is at least mu.
    mu_hi_init = jnp.sqrt(total_c) / jnp.sqrt(p_budget)

    def bisect_mu(
        carry: tuple[Array, Array], _: None
    ) -> tuple[tuple[Array, Array], None]:
        lo, hi = carry
        mid = jnp.asarray(0.5, dtype=real_dtype) * (lo + hi)
        p_mid = jnp.sum(c_modes / ((evals + mid + reg_r) ** 2))
        go_right = p_mid > p_budget
        return (jnp.where(go_right, mid, lo), jnp.where(go_right, hi, mid)), None

    (_, mu_hi), _ = jax.lax.scan(
        bisect_mu,
        (zero, mu_hi_init),
        xs=None,
        length=bisection_steps,
    )
    mu_star = jnp.where(needs_dual, mu_hi, zero)

    # Solve (A_b + (mu_star + reg) I) V_k = B_k via phydrax.linalg Cholesky for all users in cell
    k_users, _, n_streams = b_list.shape
    rhs_all = jnp.transpose(b_list, (1, 0, 2)).reshape((n_t, k_users * n_streams))
    a_shifted = herm_a + mu_star.astype(dtype) * jnp.eye(n_t, dtype=dtype)
    sol_all, _, solve_ok = _cholesky_solve_pd(a_shifted, rhs_all, reg)
    v_cell = jnp.transpose(sol_all.reshape((n_t, k_users, n_streams)), (1, 0, 2))
    return v_cell, mu_star, solve_ok & spectrum.valid


def _prepare_wmmse_inputs(
    channels: ArrayLike,
    power_budgets: ArrayLike,
    noise_variances: ArrayLike,
    /,
    *,
    user_weights: ArrayLike | None = None,
    user_cells: ArrayLike | None = None,
    num_streams: int | None = None,
    initial_beamformers: ArrayLike | None = None,
) -> tuple[Array, Array, Array, Array, Array, Array, Array]:
    h_raw = jnp.asarray(channels)
    if not jnp.issubdtype(h_raw.dtype, jnp.inexact):
        h_raw = h_raw.astype(jnp.complex128)
    if h_raw.ndim == 3:
        # Single-cell convenience shape (K, N_r, N_t) -> (K, 1, N_r, N_t)
        h_mat = h_raw[:, None, :, :]
    elif h_raw.ndim == 4:
        h_mat = h_raw
    else:
        raise ValueError("channels must have shape (K, N_r, N_t) or (K, B, N_r, N_t).")

    k_users, n_cells, n_r, n_t = h_mat.shape
    if min(k_users, n_cells, n_r, n_t) < 1:
        raise ValueError("All channels dimensions must be positive.")
    dtype = h_mat.dtype
    real_dtype = h_mat.real.dtype
    p_max = jnp.broadcast_to(jnp.asarray(power_budgets, dtype=real_dtype), (n_cells,))
    sigma2 = jnp.broadcast_to(jnp.asarray(noise_variances, dtype=real_dtype), (k_users,))
    alpha = (
        jnp.ones((k_users,), dtype=real_dtype)
        if user_weights is None
        else jnp.broadcast_to(jnp.asarray(user_weights, dtype=real_dtype), (k_users,))
    )
    if user_cells is None:
        if n_cells != 1:
            raise ValueError("user_cells is required when num_cells > 1.")
        u_cells = jnp.zeros((k_users,), dtype=jnp.int32)
        labels_valid = jnp.asarray(True)
    else:
        raw_cells = jnp.asarray(user_cells)
        if raw_cells.shape != (k_users,):
            raise ValueError(
                f"user_cells must have shape ({k_users},); got {raw_cells.shape}."
            )
        if not jnp.issubdtype(raw_cells.dtype, jnp.integer):
            raise TypeError("user_cells must have an integer dtype.")
        in_range = raw_cells >= 0
        if n_cells <= jnp.iinfo(raw_cells.dtype).max:
            in_range = in_range & (raw_cells < n_cells)
        u_cells = jnp.where(in_range, raw_cells, 0).astype(jnp.int32)
        labels_valid = jnp.all(in_range)
    if num_streams is None:
        d_streams = min(n_r, n_t)
    else:
        if isinstance(num_streams, bool) or not isinstance(num_streams, Integral):
            raise TypeError("num_streams must be an integer or None.")
        d_streams = int(num_streams)
    if d_streams < 1 or d_streams > min(n_r, n_t):
        raise ValueError(f"num_streams must lie in [1, {min(n_r, n_t)}].")

    input_ok = (
        jnp.all(jnp.isfinite(h_mat))
        & jnp.all(jnp.isfinite(p_max))
        & jnp.all(p_max > 0.0)
        & jnp.all(jnp.isfinite(sigma2))
        & jnp.all(sigma2 > 0.0)
        & jnp.all(jnp.isfinite(alpha))
        & jnp.all(alpha > 0.0)
        & labels_valid
    )

    cell_ids = jnp.arange(n_cells, dtype=jnp.int32)
    cell_membership = u_cells[None, :] == cell_ids[:, None]  # (B, K)

    if initial_beamformers is None:
        # Matched-filter initialization with a nonzero direction for zero rows.
        h_direct = h_mat[jnp.arange(k_users, dtype=jnp.int32), u_cells]
        v_raw = jnp.conj(jnp.swapaxes(h_direct[:, :d_streams, :], -1, -2))  # (K, N_t, d)
        zero_user = jnp.all(v_raw == 0, axis=(-2, -1))
        v_init = jnp.where(
            zero_user[:, None, None], jnp.eye(n_t, d_streams, dtype=dtype), v_raw
        )
    else:
        v_init = jnp.asarray(initial_beamformers, dtype=dtype)
        if v_init.shape != (k_users, n_t, d_streams):
            raise ValueError(
                f"initial_beamformers must have shape {(k_users, n_t, d_streams)}; got {v_init.shape}."
            )
        input_ok = input_ok & jnp.all(jnp.isfinite(v_init))

    # Use a feasible starting point, including when combining matched-filter and
    # fallback directions or when the supplied start exceeds a cell budget.
    init_power = jnp.sum(jnp.real(v_init * jnp.conj(v_init)), axis=(-2, -1))
    cell_power = jnp.sum(jnp.where(cell_membership, init_power[None, :], 0), axis=-1)
    denom = jnp.where(cell_power > 0, cell_power, 1)
    ratio = p_max / denom
    if initial_beamformers is not None:
        ratio = jnp.minimum(ratio, 1)
    v_init = v_init * jnp.sqrt(ratio)[u_cells, None, None].astype(dtype)
    return h_mat, p_max, sigma2, alpha, u_cells, v_init, input_ok


def _wmmse_interference(
    channels: Array, beamformers: Array, user_cells: Array, user_idx: Array
) -> Array:
    """Sum only other-user contributions, with one covariance per receiver."""
    k_users, _, n_r, _ = channels.shape

    def add_user(cov: Array, tx_user: Array) -> tuple[Array, None]:
        received = channels[:, user_cells[tx_user]] @ beamformers[tx_user]
        received = jnp.where((user_idx != tx_user)[:, None, None], received, 0)
        return cov + received @ jnp.conj(jnp.swapaxes(received, -1, -2)), None

    # The additive carry needs no prior covariances in the transpose. Recompute
    # each received signal there instead of saving a transmitter-by-receiver tape.
    cov, _ = jax.lax.scan(
        jax.checkpoint(add_user, prevent_cse=False),
        jnp.zeros((k_users, n_r, n_r), dtype=channels.dtype),
        user_idx,
    )
    return cov


def _run_wmmse_iterations(
    plan: WMMSEBeamformingPlan,
    h_mat: Array,
    p_max: Array,
    sigma2: Array,
    alpha: Array,
    u_cells: Array,
    v_init: Array,
    input_ok: Array,
) -> WMMSEBeamformingResult:
    k_users, n_cells, n_r, _ = h_mat.shape
    d_streams = v_init.shape[-1]
    dtype = h_mat.dtype
    real_dtype = h_mat.real.dtype
    cell_ids = jnp.arange(n_cells, dtype=jnp.int32)
    cell_membership = u_cells[None, :] == cell_ids[:, None]

    eye_nr = jnp.eye(n_r, dtype=dtype)
    eye_d = jnp.eye(d_streams, dtype=dtype)
    user_idx = jnp.arange(k_users, dtype=jnp.int32)
    direct_channels = h_mat[user_idx, u_cells]
    tol = jnp.asarray(plan.tolerance, dtype=real_dtype)

    def eval_u_w_rates(v_cur: Array) -> tuple[Array, Array, Array, Array]:
        interference = (
            _wmmse_interference(h_mat, v_cur, u_cells, user_idx)
            + sigma2[:, None, None].astype(dtype) * eye_nr
        )
        hv_direct = direct_channels @ v_cur

        def user_uw(interf: Array, signal: Array) -> tuple[Array, Array, Array, Array]:
            # Woodbury form: never form I - U^H S, which loses precision at high SNR.
            t, _, ok_t = _cholesky_solve_pd(interf, signal, 0.0)
            w_k = eye_d + jnp.conj(signal.T) @ t
            u_h, rate, ok_u = _cholesky_solve_pd(w_k, jnp.conj(t.T), 0.0)
            return jnp.conj(u_h.T), w_k, jnp.maximum(rate, 0), ok_t & ok_u

        u_all, w_all, rates, ok_all = jax.vmap(user_uw)(interference, hv_direct)
        return u_all, w_all, rates, jnp.all(ok_all)

    def wmmse_step(
        carry: tuple[Array, Array, Array, Array, Array, Array], _unused: None
    ) -> tuple[tuple[Array, Array, Array, Array, Array, Array], Array]:
        v_cur, prev_obj, prev_mu, active, iters, ok_so_far = carry
        u_cur, w_cur, _rates_cur, ok_uw = eval_u_w_rates(v_cur)
        # For each cell b: A_b = sum_j alpha_j H_{j, b}^H U_j W_j U_j^H H_{j, b}
        uw = jnp.matmul(u_cur, w_cur)  # (K, N_r, d)
        uwu = jnp.matmul(uw, jnp.conj(jnp.swapaxes(u_cur, -1, -2)))  # (K, N_r, N_r)
        weighted_uwu = alpha[:, None, None].astype(dtype) * uwu

        def update_cell(b_idx: Array) -> tuple[Array, Array, Array]:
            h_to_b = h_mat[:, b_idx, :, :]  # (K, N_r, N_t)
            h_h = jnp.conj(jnp.swapaxes(h_to_b, -1, -2))  # (K, N_t, N_r)
            a_b = jnp.sum(jnp.matmul(jnp.matmul(h_h, weighted_uwu), h_to_b), axis=0)
            b_k = alpha[:, None, None].astype(dtype) * jnp.matmul(h_h, uw)  # (K, N_t, d)
            in_cell = cell_membership[b_idx]
            # Proximal regularization stabilizes the cell solve without biasing
            # the MMSE receiver or changing the sum-rate objective.
            b_k = b_k + jnp.asarray(plan.regularization, dtype=dtype) * v_cur
            return _update_bs_beamformers(
                a_b,
                b_k,
                in_cell,
                p_max[b_idx],
                plan.regularization,
                plan.dual_bisection_steps,
            )

        v_by_cell, mu_by_cell, ok_cells = jax.vmap(update_cell)(cell_ids)
        v_cand = v_by_cell[u_cells, user_idx]  # (K, N_t, d)
        _u_cand, _w_cand, rates_after, ok_after = eval_u_w_rates(v_cand)
        obj_after = jnp.sum(alpha * rates_after)
        step_ok = ok_uw & jnp.all(ok_cells) & ok_after & jnp.isfinite(obj_after)
        do_update = active & step_ok
        next_v = jnp.where(do_update, v_cand, v_cur)
        next_obj = jnp.where(do_update, obj_after, prev_obj)
        next_mu = jnp.where(do_update, mu_by_cell, prev_mu)
        next_iters = iters + active.astype(jnp.int32)
        converged_step = (iters > 0) & (
            jnp.abs(obj_after - prev_obj)
            <= tol * jnp.maximum(jnp.abs(prev_obj), jnp.asarray(1.0, dtype=real_dtype))
        )
        next_active = active & step_ok & ~converged_step
        return (
            next_v,
            next_obj,
            next_mu,
            next_active,
            next_iters,
            ok_so_far & (~active | step_ok),
        ), next_obj

    _, _, init_rates, _ = eval_u_w_rates(v_init)
    init_obj = jnp.sum(alpha * init_rates)
    (final_v, final_obj, final_mu, final_active, iters_used, solve_ok), obj_hist = (
        jax.lax.scan(
            wmmse_step,
            (
                v_init,
                init_obj,
                jnp.zeros((n_cells,), dtype=real_dtype),
                input_ok,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(True, dtype=jnp.bool_),
            ),
            xs=None,
            length=plan.max_iterations,
        )
    )
    final_u, final_w, final_rates, final_eval_ok = eval_u_w_rates(final_v)
    full_hist = jnp.concatenate([init_obj[None], obj_hist], axis=0)
    diffs = full_hist[1:] - full_hist[:-1]
    monotonic = jnp.all(diffs >= -jnp.asarray(1e-7, dtype=real_dtype))

    user_power = jnp.sum(jnp.real(final_v * jnp.conj(final_v)), axis=(-2, -1))
    power_used = jnp.sum(
        jnp.where(
            cell_membership, user_power[None, :], jnp.asarray(0.0, dtype=real_dtype)
        ),
        axis=-1,
    )
    power_violation = jnp.maximum(
        jnp.max(power_used - p_max), jnp.asarray(0.0, dtype=real_dtype)
    )
    converged = input_ok & solve_ok & final_eval_ok & ~final_active
    valid = (
        input_ok
        & solve_ok
        & final_eval_ok
        & jnp.all(jnp.isfinite(final_v))
        & jnp.all((power_used - p_max) / p_max <= 1e-6)
    )
    return WMMSEBeamformingResult(
        beamformers=final_v,
        receive_filters=final_u,
        mse_weights=final_w,
        dual_multipliers=final_mu,
        user_rates=final_rates,
        weighted_sum_rate=final_obj,
        objective_history=full_hist,
        power_used=power_used,
        power_violation=power_violation,
        monotonic=monotonic,
        iterations_used=iters_used,
        converged=converged,
        valid=valid,
        plan_id=plan.plan_id,
    )


@checked
def solve_wmmse_beamforming(
    plan: WMMSEBeamformingPlan,
    channels: ArrayLike,
    power_budgets: ArrayLike,
    noise_variances: ArrayLike,
    /,
    *,
    user_weights: ArrayLike | None = None,
    user_cells: ArrayLike | None = None,
    num_streams: int | None = None,
    initial_beamformers: ArrayLike | None = None,
) -> WMMSEBeamformingResult:
    """Improve multi-user / multi-cell MIMO weighted sum-rate via WMMSE."""
    inputs = _prepare_wmmse_inputs(
        channels,
        power_budgets,
        noise_variances,
        user_weights=user_weights,
        user_cells=user_cells,
        num_streams=num_streams,
        initial_beamformers=initial_beamformers,
    )
    return _run_wmmse_iterations(plan, *inputs)


__all__ = [
    "AlphaFairAllocationPlan",
    "AlphaFairAllocationResult",
    "WMMSEBeamformingPlan",
    "WMMSEBeamformingResult",
    "solve_alpha_fair_allocation",
    "solve_wmmse_beamforming",
]
