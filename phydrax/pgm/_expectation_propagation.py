#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Generalized hybrid Gaussian-discrete Expectation Propagation and MMSE-PIC detection."""

from __future__ import annotations

from enum import IntEnum
from math import isfinite
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.scipy as jsp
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
    LinearSolveStatus,
    OperatorProperties,
    RHSLayout,
)
from ..typing import parse


type EPPriorKind = Literal["discrete", "bernoulli-gaussian"]


class ExpectationPropagationStatus(IntEnum):
    """Portable numerical status for Gaussian-discrete Expectation Propagation."""

    CONVERGED = 0
    MAXIMUM_ITERATIONS_REACHED = 1
    LINEAR_SOLVE_FAILED = 2
    NONFINITE_INPUT = 3


def _cholesky_mean_and_diag_cov(
    precision_matrix: Array,
    information_vector: Array,
) -> tuple[Array, Array, Array]:
    """Solve A mu = b and extract diag(A^-1) via phydrax.linalg Cholesky (no explicit inverse)."""
    n_dim = precision_matrix.shape[-1]
    dtype = precision_matrix.dtype
    real_dtype = precision_matrix.real.dtype
    hermitian_a = jnp.asarray(0.5, dtype=real_dtype) * (
        precision_matrix + jnp.conj(jnp.swapaxes(precision_matrix, -1, -2))
    )
    operator = DenseLinearOperator(
        hermitian_a,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    policy = FactorizationPolicy("cholesky", failure=FailurePolicy("status"))
    fact = factorize(operator, policy)
    eye = jnp.eye(n_dim, dtype=dtype)
    rhs = jnp.concatenate([information_vector[:, None], eye], axis=-1)
    solved = fact.solve(rhs, rhs_layout=RHSLayout((n_dim + 1,)))
    mean = solved.value[:, 0]
    inv_cols = solved.value[:, 1:]
    diag_cov = jnp.real(jnp.diagonal(inv_cols, axis1=-2, axis2=-1))
    solve_ok = (
        jnp.all(solved.status == int(LinearSolveStatus.SUCCESS))
        & jnp.all(jnp.isfinite(mean))
        & jnp.all(jnp.isfinite(diag_cov))
    )
    return mean, diag_cov, solve_ok


def _valid_discrete_prior(support: Array, log_weights: Array) -> Array:
    return (
        jnp.all(jnp.isfinite(support))
        & jnp.all(jnp.isfinite(log_weights) | jnp.isneginf(log_weights))
        & jnp.all(jnp.any(jnp.isfinite(log_weights), axis=-1))
    )


def _discrete_tilted_moments(
    cavity_mean: Array,
    cavity_var: Array,
    support: Array,
    prior_log_weights: Array,
    is_complex: bool,
    min_variance: float,
) -> tuple[Array, Array, Array]:
    real_dtype = cavity_var.dtype
    safe_var = jnp.maximum(cavity_var, jnp.asarray(min_variance, dtype=real_dtype))
    diff = support[None, :] - cavity_mean[:, None]
    sq_dist = jnp.real(diff * jnp.conj(diff))
    denom = (
        safe_var[:, None]
        if is_complex
        else jnp.asarray(2.0, dtype=real_dtype) * safe_var[:, None]
    )
    log_unnorm = prior_log_weights - sq_dist / denom
    log_norm = jsp.special.logsumexp(log_unnorm, axis=-1, keepdims=True)
    probs = jnp.exp(log_unnorm - log_norm)
    mean = jnp.sum(probs * support[None, :], axis=-1)
    centered = support[None, :] - mean[:, None]
    var = jnp.sum(probs * jnp.real(centered * jnp.conj(centered)), axis=-1)
    var = jnp.maximum(var, jnp.asarray(min_variance, dtype=real_dtype))
    return mean, var, probs


def _bernoulli_gaussian_tilted_moments(
    cavity_mean: Array,
    cavity_var: Array,
    nonzero_prob: float,
    slab_variance: float,
    is_complex: bool,
    min_variance: float,
) -> tuple[Array, Array, Array]:
    real_dtype = cavity_var.dtype
    v_c = jnp.maximum(cavity_var, jnp.asarray(min_variance, dtype=real_dtype))
    v_s = jnp.asarray(slab_variance, dtype=real_dtype)
    rho = jnp.asarray(nonzero_prob, dtype=real_dtype)
    v_tot = v_c + v_s
    v_slab = (v_c * v_s) / v_tot
    m_slab = cavity_mean * (v_s / v_tot)
    m_sq = jnp.real(cavity_mean * jnp.conj(cavity_mean))
    if is_complex:
        log_ratio = (
            jnp.log(rho)
            - jnp.log1p(-rho)
            + jnp.log(v_c)
            - jnp.log(v_tot)
            + m_sq
            * (
                jnp.asarray(1.0, dtype=real_dtype) / v_c
                - jnp.asarray(1.0, dtype=real_dtype) / v_tot
            )
        )
    else:
        half = jnp.asarray(0.5, dtype=real_dtype)
        log_ratio = (
            jnp.log(rho)
            - jnp.log1p(-rho)
            + half * (jnp.log(v_c) - jnp.log(v_tot))
            + half
            * m_sq
            * (
                jnp.asarray(1.0, dtype=real_dtype) / v_c
                - jnp.asarray(1.0, dtype=real_dtype) / v_tot
            )
        )
    active_prob = jax.nn.sigmoid(log_ratio)
    mean = active_prob * m_slab
    slab_sq = jnp.real(m_slab * jnp.conj(m_slab))
    mean_sq = jnp.real(mean * jnp.conj(mean))
    var = jnp.maximum(
        active_prob * (v_slab + slab_sq) - mean_sq,
        jnp.asarray(min_variance, dtype=real_dtype),
    )
    probs = jnp.stack(
        [jnp.asarray(1.0, dtype=real_dtype) - active_prob, active_prob], axis=-1
    )
    return mean, var, probs


@final
class ExpectationPropagationResult(StrictModule, NonTrainableState):
    """Posterior mean, variance, symbol/activity probabilities, and EP guard evidence."""

    posterior_mean: Array
    posterior_variance: Array
    symbol_probabilities: Array
    cavity_mean: Array
    cavity_variance: Array
    site_mean_precision: Array
    site_precision: Array
    cavity_guard_activations: Array
    site_guard_activations: Array
    iterations_used: Array
    final_residual: Array
    converged: Array
    status: Array
    valid: Array
    plan_id: str = eqx.field(static=True)


@final
class ExpectationPropagationPlan(StrictModule, NonTrainableState):
    """Damped Gaussian-discrete / sparse-prior Expectation Propagation for y = H x + n."""

    prior_kind: EPPriorKind = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    tolerance: float = eqx.field(static=True)
    min_variance: float = eqx.field(static=True)
    min_precision: float = eqx.field(static=True)
    max_precision: float = eqx.field(static=True)
    initial_precision: float = eqx.field(static=True)
    nonzero_prob: float = eqx.field(static=True)
    slab_variance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        prior_kind: EPPriorKind = "discrete",
        max_iterations: int = 15,
        damping: float = 0.3,
        tolerance: float = 1e-6,
        min_variance: float = 1e-10,
        min_precision: float = 1e-10,
        max_precision: float = 1e10,
        initial_precision: float = 1.0,
        nonzero_prob: float = 0.2,
        slab_variance: float = 1.0,
    ) -> None:
        parsed_prior = parse(prior_kind, EPPriorKind, "prior_kind")
        if (
            isinstance(max_iterations, bool)
            or not isinstance(max_iterations, int)
            or max_iterations < 1
        ):
            raise ValueError("max_iterations must be a positive integer.")
        damp = float(damping)
        tol = float(tolerance)
        min_v = float(min_variance)
        min_p = float(min_precision)
        max_p = float(max_precision)
        init_p = float(initial_precision)
        nz_p = float(nonzero_prob)
        slab_v = float(slab_variance)
        if not isfinite(damp) or not 0.0 < damp <= 1.0:
            raise ValueError("damping must lie in (0, 1].")
        if not isfinite(tol) or tol < 0.0:
            raise ValueError("tolerance must be finite and non-negative.")
        if not isfinite(min_v) or min_v <= 0.0:
            raise ValueError("min_variance must be finite and positive.")
        if not isfinite(min_p) or min_p <= 0.0 or not isfinite(max_p) or max_p <= min_p:
            raise ValueError(
                "min_precision and max_precision must satisfy 0 < min < max."
            )
        if not isfinite(init_p) or init_p <= 0.0:
            raise ValueError("initial_precision must be finite and positive.")
        if not isfinite(nz_p) or not 0.0 < nz_p < 1.0:
            raise ValueError("nonzero_prob must lie in (0, 1).")
        if not isfinite(slab_v) or slab_v <= 0.0:
            raise ValueError("slab_variance must be finite and positive.")
        self.prior_kind = parsed_prior
        self.max_iterations = max_iterations
        self.damping = damp
        self.tolerance = tol
        self.min_variance = min_v
        self.min_precision = min_p
        self.max_precision = max_p
        self.initial_precision = init_p
        self.nonzero_prob = nz_p
        self.slab_variance = slab_v
        self.plan_id = canonical_fingerprint(
            {
                "kind": "expectation-propagation-plan",
                "prior_kind": parsed_prior,
                "max_iterations": max_iterations,
                "damping": damp,
                "tolerance": tol,
                "min_variance": min_v,
                "min_precision": min_p,
                "max_precision": max_p,
                "initial_precision": init_p,
                "nonzero_prob": nz_p,
                "slab_variance": slab_v,
            }
        )

    def _solve_single(
        self,
        design: Array,
        observations: Array,
        noise_variance: Array,
        support: Array | None,
        prior_log_weights: Array | None,
        initial_site_precision: Array | None,
    ) -> ExpectationPropagationResult:
        is_complex = jnp.iscomplexobj(design)
        dtype = design.dtype
        real_dtype = design.real.dtype
        n_dim = design.shape[-1]
        input_finite = (
            jnp.all(jnp.isfinite(design))
            & jnp.all(jnp.isfinite(observations))
            & jnp.isfinite(noise_variance)
            & (noise_variance > jnp.asarray(0.0, dtype=real_dtype))
        )
        if support is not None and prior_log_weights is not None:
            input_finite = input_finite & _valid_discrete_prior(
                support, prior_log_weights
            )
        if initial_site_precision is not None:
            input_finite = input_finite & jnp.all(jnp.isfinite(initial_site_precision))
        safe_h = jnp.where(jnp.isfinite(design), design, jnp.asarray(0.0, dtype=dtype))
        safe_y = jnp.where(
            jnp.isfinite(observations), observations, jnp.asarray(0.0, dtype=dtype)
        )
        safe_nv = jnp.where(
            jnp.isfinite(noise_variance) & (noise_variance > 0.0),
            noise_variance,
            jnp.asarray(1.0, dtype=real_dtype),
        )
        inv_nv = jnp.asarray(1.0, dtype=real_dtype) / safe_nv
        hth = inv_nv * (jnp.conj(jnp.swapaxes(safe_h, -1, -2)) @ safe_h)
        hty = inv_nv * (jnp.conj(jnp.swapaxes(safe_h, -1, -2)) @ safe_y)

        if initial_site_precision is None:
            init_precision = min(
                max(self.initial_precision, self.min_precision), self.max_precision
            )
            lam_init = jnp.full((n_dim,), init_precision, dtype=real_dtype)
        else:
            lam_init = jnp.clip(
                initial_site_precision.astype(real_dtype),
                self.min_precision,
                self.max_precision,
            )
        gam_init = jnp.zeros((n_dim,), dtype=dtype)
        mu_init = jnp.zeros((n_dim,), dtype=dtype)
        var_init = jnp.ones((n_dim,), dtype=real_dtype) / lam_init
        num_probs = support.shape[0] if support is not None else 2
        probs_init = jnp.full((n_dim, num_probs), 1.0 / num_probs, dtype=real_dtype)
        damp = jnp.asarray(self.damping, dtype=real_dtype)
        one_minus = jnp.asarray(1.0, dtype=real_dtype) - damp
        min_p = jnp.asarray(self.min_precision, dtype=real_dtype)
        max_p = jnp.asarray(self.max_precision, dtype=real_dtype)
        min_v = jnp.asarray(self.min_variance, dtype=real_dtype)
        tol = jnp.asarray(self.tolerance, dtype=real_dtype)

        # Sites and reported posterior/cavity moments advance together only for
        # an active, successful solve; guard counts and residuals describe that
        # same accepted step. A failed attempt advances only iteration/status
        # bookkeeping. Keep this transition with its invariant model terms in
        # one fixed-length scan so forward and reverse differentiation see the
        # same commit masks and no iteration history is returned.

        def ep_step(
            carry: tuple[
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
            ],
            _: None,
        ) -> tuple[
            tuple[
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
                Array,
            ],
            None,
        ]:
            (
                gam,
                lam,
                prev_mu,
                prev_var,
                prev_probs,
                prev_cav_m,
                prev_cav_v,
                cav_guards,
                site_guards,
                iters,
                last_res,
                active,
                solve_ok_all,
            ) = carry
            precision_mat = hth + jnp.diag(lam.astype(dtype))
            info_vec = hty + gam
            gauss_mu, gauss_var, step_ok = _cholesky_mean_and_diag_cov(
                precision_mat, info_vec
            )
            safe_gvar = jnp.maximum(gauss_var, min_v)
            tau_cav_raw = jnp.asarray(1.0, dtype=real_dtype) / safe_gvar - lam
            cav_bad = (tau_cav_raw <= min_p) | ~jnp.isfinite(tau_cav_raw)
            tau_cav = jnp.where(cav_bad, min_p, tau_cav_raw)
            cav_v = jnp.asarray(1.0, dtype=real_dtype) / tau_cav
            cav_m = (gauss_mu / safe_gvar.astype(dtype) - gam) / tau_cav.astype(dtype)

            match self.prior_kind:
                case "discrete":
                    if support is None or prior_log_weights is None:
                        raise RuntimeError(
                            "Discrete EP requires support and prior_log_weights."
                        )
                    tilt_mu, tilt_var, tilt_probs = _discrete_tilted_moments(
                        cav_m,
                        cav_v,
                        support,
                        prior_log_weights,
                        is_complex,
                        self.min_variance,
                    )
                case "bernoulli-gaussian":
                    tilt_mu, tilt_var, tilt_probs = _bernoulli_gaussian_tilted_moments(
                        cav_m,
                        cav_v,
                        self.nonzero_prob,
                        self.slab_variance,
                        is_complex,
                        self.min_variance,
                    )
                case unreachable:
                    assert_never(unreachable)

            lam_prop = jnp.asarray(1.0, dtype=real_dtype) / tilt_var - tau_cav
            gam_prop = tilt_mu / tilt_var.astype(dtype) - tau_cav.astype(dtype) * cav_m
            site_bad = (
                cav_bad
                | (lam_prop <= min_p)
                | ~jnp.isfinite(lam_prop)
                | ~jnp.isfinite(gam_prop)
            )
            lam_cand = jnp.where(
                site_bad,
                lam,
                one_minus * lam + damp * jnp.clip(lam_prop, min_p, max_p),
            )
            gam_cand = jnp.where(site_bad, gam, one_minus * gam + damp * gam_prop)
            res = jnp.maximum(
                jnp.max(jnp.abs(tilt_mu - prev_mu)),
                jnp.max(jnp.abs(tilt_var - prev_var)),
            )
            do_update = active & step_ok
            next_gam = jnp.where(do_update, gam_cand, gam)
            next_lam = jnp.where(do_update, lam_cand, lam)
            next_mu = jnp.where(do_update, tilt_mu, prev_mu)
            next_var = jnp.where(do_update, tilt_var, prev_var)
            next_probs = jnp.where(do_update, tilt_probs, prev_probs)
            next_cav_m = jnp.where(do_update, cav_m, prev_cav_m)
            next_cav_v = jnp.where(do_update, cav_v, prev_cav_v)
            next_cav_g = cav_guards + jnp.where(
                do_update,
                jnp.sum(cav_bad.astype(jnp.int32), dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )
            next_site_g = site_guards + jnp.where(
                do_update,
                jnp.sum((site_bad & ~cav_bad).astype(jnp.int32), dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
            )
            next_iters = iters + active.astype(jnp.int32)
            next_res = jnp.where(do_update, res, last_res)
            converged_step = (iters > 0) & (res <= tol)
            next_active = active & step_ok & ~converged_step
            next_solve_ok = solve_ok_all & (~active | step_ok)
            return (
                next_gam,
                next_lam,
                next_mu,
                next_var,
                next_probs,
                next_cav_m,
                next_cav_v,
                next_cav_g,
                next_site_g,
                next_iters,
                next_res,
                next_active,
                next_solve_ok,
            ), None

        init_carry = (
            gam_init,
            lam_init,
            mu_init,
            var_init,
            probs_init,
            mu_init,
            var_init,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(jnp.inf, dtype=real_dtype),
            input_finite,
            jnp.asarray(True, dtype=jnp.bool_),
        )
        final_carry, _ = jax.lax.scan(
            ep_step, init_carry, xs=None, length=self.max_iterations
        )
        (
            f_gam,
            f_lam,
            f_mu,
            f_var,
            f_probs,
            f_cav_m,
            f_cav_v,
            f_cav_g,
            f_site_g,
            f_iters,
            f_res,
            f_active,
            f_solve_ok,
        ) = final_carry
        converged = input_finite & f_solve_ok & ~f_active
        valid = (
            input_finite
            & f_solve_ok
            & jnp.all(jnp.isfinite(f_mu))
            & jnp.all(jnp.isfinite(f_var))
            & jnp.all(jnp.isfinite(f_probs))
        )
        status = jnp.where(
            ~input_finite,
            jnp.asarray(
                int(ExpectationPropagationStatus.NONFINITE_INPUT), dtype=jnp.int32
            ),
            jnp.where(
                ~f_solve_ok,
                jnp.asarray(
                    int(ExpectationPropagationStatus.LINEAR_SOLVE_FAILED), dtype=jnp.int32
                ),
                jnp.where(
                    converged,
                    jnp.asarray(
                        int(ExpectationPropagationStatus.CONVERGED), dtype=jnp.int32
                    ),
                    jnp.asarray(
                        int(ExpectationPropagationStatus.MAXIMUM_ITERATIONS_REACHED),
                        dtype=jnp.int32,
                    ),
                ),
            ),
        )
        return ExpectationPropagationResult(
            posterior_mean=f_mu,
            posterior_variance=f_var,
            symbol_probabilities=f_probs,
            cavity_mean=f_cav_m,
            cavity_variance=f_cav_v,
            site_mean_precision=f_gam,
            site_precision=f_lam,
            cavity_guard_activations=f_cav_g,
            site_guard_activations=f_site_g,
            iterations_used=f_iters,
            final_residual=f_res,
            converged=converged,
            status=status,
            valid=valid,
            plan_id=self.plan_id,
        )

    def solve(
        self,
        design: ArrayLike,
        observations: ArrayLike,
        noise_variance: ArrayLike,
        /,
        *,
        support: ArrayLike | None = None,
        prior_log_weights: ArrayLike | None = None,
        initial_site_precision: ArrayLike | None = None,
    ) -> ExpectationPropagationResult:
        """Infer posterior moments for y = H x + n under discrete or sparse priors."""
        h_mat = jnp.asarray(design)
        if not jnp.issubdtype(h_mat.dtype, jnp.inexact):
            h_mat = h_mat.astype(jnp.float64)
        if h_mat.ndim < 2:
            raise ValueError("design matrix H must have shape (*batch, M, N).")
        y_vec = jnp.asarray(observations, dtype=h_mat.dtype)
        batch_shape = h_mat.shape[:-2]
        m_dim, n_dim = h_mat.shape[-2], h_mat.shape[-1]
        if y_vec.shape != batch_shape + (m_dim,):
            raise ValueError(
                f"observations must have shape {batch_shape + (m_dim,)}; got {y_vec.shape}."
            )
        real_dtype = h_mat.real.dtype
        nv = jnp.broadcast_to(jnp.asarray(noise_variance, dtype=real_dtype), batch_shape)

        sup: Array | None = None
        log_w: Array | None = None
        if self.prior_kind == "discrete":
            if support is None:
                raise ValueError(
                    "support constellation points are required for prior_kind='discrete'."
                )
            sup = jnp.asarray(support, dtype=h_mat.dtype)
            if sup.ndim != 1 or sup.shape[0] < 2:
                raise ValueError(
                    "support must be a 1D array with at least 2 constellation points."
                )
            q_size = sup.shape[0]
            if prior_log_weights is None:
                log_w = jnp.zeros(batch_shape + (n_dim, q_size), dtype=real_dtype)
            else:
                log_w = jnp.broadcast_to(
                    jnp.asarray(prior_log_weights, dtype=real_dtype),
                    batch_shape + (n_dim, q_size),
                )
        init_prec: Array | None = None
        if initial_site_precision is not None:
            init_prec = jnp.broadcast_to(
                jnp.asarray(initial_site_precision, dtype=real_dtype),
                batch_shape + (n_dim,),
            )

        if not batch_shape:
            return self._solve_single(h_mat, y_vec, nv, sup, log_w, init_prec)
        flat_h = h_mat.reshape((-1, m_dim, n_dim))
        flat_y = y_vec.reshape((-1, m_dim))
        flat_nv = nv.reshape((-1,))
        flat_lw = None if log_w is None else log_w.reshape((-1, n_dim, log_w.shape[-1]))
        flat_ip = None if init_prec is None else init_prec.reshape((-1, n_dim))
        if flat_lw is None and flat_ip is None:
            res = jax.vmap(
                lambda hi, yi, nvi: self._solve_single(hi, yi, nvi, sup, None, None)
            )(flat_h, flat_y, flat_nv)
        elif flat_lw is not None and flat_ip is None:
            res = jax.vmap(
                lambda hi, yi, nvi, lwi: self._solve_single(hi, yi, nvi, sup, lwi, None)
            )(flat_h, flat_y, flat_nv, flat_lw)
        elif flat_lw is None and flat_ip is not None:
            res = jax.vmap(
                lambda hi, yi, nvi, ipi: self._solve_single(hi, yi, nvi, sup, None, ipi)
            )(flat_h, flat_y, flat_nv, flat_ip)
        else:
            res = jax.vmap(
                lambda hi, yi, nvi, lwi, ipi: self._solve_single(
                    hi, yi, nvi, sup, lwi, ipi
                )
            )(flat_h, flat_y, flat_nv, flat_lw, flat_ip)
        q_out = res.symbol_probabilities.shape[-1]
        return ExpectationPropagationResult(
            posterior_mean=res.posterior_mean.reshape(batch_shape + (n_dim,)),
            posterior_variance=res.posterior_variance.reshape(batch_shape + (n_dim,)),
            symbol_probabilities=res.symbol_probabilities.reshape(
                batch_shape + (n_dim, q_out)
            ),
            cavity_mean=res.cavity_mean.reshape(batch_shape + (n_dim,)),
            cavity_variance=res.cavity_variance.reshape(batch_shape + (n_dim,)),
            site_mean_precision=res.site_mean_precision.reshape(batch_shape + (n_dim,)),
            site_precision=res.site_precision.reshape(batch_shape + (n_dim,)),
            cavity_guard_activations=res.cavity_guard_activations.reshape(batch_shape),
            site_guard_activations=res.site_guard_activations.reshape(batch_shape),
            iterations_used=res.iterations_used.reshape(batch_shape),
            final_residual=res.final_residual.reshape(batch_shape),
            converged=res.converged.reshape(batch_shape),
            status=res.status.reshape(batch_shape),
            valid=res.valid.reshape(batch_shape),
            plan_id=self.plan_id,
        )


@final
class MMSEPICResult(StrictModule, NonTrainableState):
    """Unbiased MMSE-PIC equalized estimates, post-equalization noise variances, and posteriors."""

    equalized_mean: Array
    equalized_variance: Array
    posterior_mean: Array
    posterior_variance: Array
    symbol_probabilities: Array | None
    valid: Array
    plan_id: str = eqx.field(static=True)


@final
class MMSEPICPlan(StrictModule, NonTrainableState):
    """Parallel-interference-cancelling LMMSE detector using phydrax.linalg Cholesky solves."""

    num_iterations: int = eqx.field(static=True)
    min_variance: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        num_iterations: int = 1,
        min_variance: float = 1e-10,
    ) -> None:
        if (
            isinstance(num_iterations, bool)
            or not isinstance(num_iterations, int)
            or num_iterations < 1
        ):
            raise ValueError("num_iterations must be a positive integer.")
        min_v = float(min_variance)
        if not isfinite(min_v) or min_v <= 0.0:
            raise ValueError("min_variance must be finite and positive.")
        self.num_iterations = num_iterations
        self.min_variance = min_v
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mmse-pic-plan",
                "num_iterations": num_iterations,
                "min_variance": min_v,
            }
        )

    def _solve_single(
        self,
        design: Array,
        observations: Array,
        noise_variance: Array,
        prior_mean: Array,
        prior_variance: Array,
        support: Array | None,
        prior_log_weights: Array | None,
    ) -> MMSEPICResult:
        is_complex = jnp.iscomplexobj(design)
        dtype = design.dtype
        real_dtype = design.real.dtype
        m_dim, n_dim = design.shape[-2], design.shape[-1]
        min_v = jnp.asarray(self.min_variance, dtype=real_dtype)
        input_finite = (
            jnp.all(jnp.isfinite(design))
            & jnp.all(jnp.isfinite(observations))
            & jnp.isfinite(noise_variance)
            & (noise_variance > 0.0)
            & jnp.all(jnp.isfinite(prior_mean))
            & jnp.all(jnp.isfinite(prior_variance))
            & jnp.all(prior_variance >= 0)
        )
        if support is not None and prior_log_weights is not None:
            input_finite = input_finite & _valid_discrete_prior(
                support, prior_log_weights
            )
        safe_h = jnp.where(jnp.isfinite(design), design, jnp.asarray(0.0, dtype=dtype))
        safe_y = jnp.where(
            jnp.isfinite(observations), observations, jnp.asarray(0.0, dtype=dtype)
        )
        safe_nv = jnp.where(
            jnp.isfinite(noise_variance) & (noise_variance > 0.0),
            noise_variance,
            jnp.asarray(1.0, dtype=real_dtype),
        )
        eye_m = jnp.eye(m_dim, dtype=dtype)
        policy = FactorizationPolicy("cholesky", failure=FailurePolicy("status"))

        def one_pic_step(
            cur_mean: Array, cur_var: Array
        ) -> tuple[Array, Array, Array, Array, Array | None, Array]:
            v_clamped = jnp.maximum(cur_var, min_v)
            h_v = safe_h * v_clamped[None, :].astype(dtype)
            sigma_y = (
                h_v @ jnp.conj(jnp.swapaxes(safe_h, -1, -2))
                + safe_nv.astype(dtype) * eye_m
            )
            sigma_y = jnp.asarray(0.5, dtype=real_dtype) * (
                sigma_y + jnp.conj(jnp.swapaxes(sigma_y, -1, -2))
            )
            op = DenseLinearOperator(
                sigma_y,
                properties=OperatorProperties(
                    self_adjoint=True,
                    positive_definite=True,
                    evidence={
                        "self_adjoint": "construction",
                        "positive_definite": "construction",
                    },
                ),
            )
            fact = factorize(op, policy)
            solved = fact.solve(safe_h, rhs_layout=RHSLayout((n_dim,)))
            w_mat = solved.value  # Sigma_y^-1 H, shape (M, N)
            solve_ok = jnp.all(solved.status == int(LinearSolveStatus.SUCCESS))
            mu_gain = jnp.maximum(
                jnp.real(jnp.sum(jnp.conj(safe_h) * w_mat, axis=-2)),
                min_v,
            )
            residual = safe_y - safe_h @ cur_mean
            eq_mean = cur_mean + (
                jnp.conj(jnp.swapaxes(w_mat, -1, -2)) @ residual
            ) / mu_gain.astype(dtype)
            eq_var = jnp.maximum(
                jnp.asarray(1.0, dtype=real_dtype) / mu_gain - v_clamped,
                min_v,
            )
            if support is not None and prior_log_weights is not None:
                post_m, post_v, probs = _discrete_tilted_moments(
                    eq_mean,
                    eq_var,
                    support,
                    prior_log_weights,
                    is_complex,
                    self.min_variance,
                )
            else:
                post_m, post_v, probs = eq_mean, eq_var, None
            return eq_mean, eq_var, post_m, post_v, probs, solve_ok

        def scan_body(
            carry: tuple[Array, Array, Array], _: None
        ) -> tuple[tuple[Array, Array, Array], tuple[Array, Array, Array | None]]:
            c_m, c_v, ok_all = carry
            eq_m, eq_v, next_m, next_v, probs, step_ok = one_pic_step(c_m, c_v)
            return (next_m, next_v, ok_all & step_ok), (eq_m, eq_v, probs)

        (final_pm, final_pv, solve_ok), (eq_ms, eq_vs, probs_hist) = jax.lax.scan(
            scan_body,
            (prior_mean, prior_variance, jnp.asarray(True, dtype=jnp.bool_)),
            xs=None,
            length=self.num_iterations,
        )
        final_eq_m = eq_ms[-1]
        final_eq_v = eq_vs[-1]
        final_probs = None if probs_hist is None else probs_hist[-1]
        valid = (
            input_finite
            & solve_ok
            & jnp.all(jnp.isfinite(final_eq_m))
            & jnp.all(jnp.isfinite(final_eq_v))
            & jnp.all(jnp.isfinite(final_pm))
            & jnp.all(jnp.isfinite(final_pv))
        )
        return MMSEPICResult(
            equalized_mean=final_eq_m,
            equalized_variance=final_eq_v,
            posterior_mean=final_pm,
            posterior_variance=final_pv,
            symbol_probabilities=final_probs,
            valid=valid,
            plan_id=self.plan_id,
        )

    def solve(
        self,
        design: ArrayLike,
        observations: ArrayLike,
        noise_variance: ArrayLike,
        /,
        *,
        prior_mean: ArrayLike | None = None,
        prior_variance: ArrayLike | None = None,
        support: ArrayLike | None = None,
        prior_log_weights: ArrayLike | None = None,
    ) -> MMSEPICResult:
        """Execute single-shot or iterative MMSE-PIC equalization and detection."""
        h_mat = jnp.asarray(design)
        if not jnp.issubdtype(h_mat.dtype, jnp.inexact):
            h_mat = h_mat.astype(jnp.float64)
        if h_mat.ndim < 2:
            raise ValueError("design matrix H must have shape (*batch, M, N).")
        y_vec = jnp.asarray(observations, dtype=h_mat.dtype)
        batch_shape = h_mat.shape[:-2]
        m_dim, n_dim = h_mat.shape[-2], h_mat.shape[-1]
        if y_vec.shape != batch_shape + (m_dim,):
            raise ValueError(
                f"observations must have shape {batch_shape + (m_dim,)}; got {y_vec.shape}."
            )
        real_dtype = h_mat.real.dtype
        nv = jnp.broadcast_to(jnp.asarray(noise_variance, dtype=real_dtype), batch_shape)
        pm = (
            jnp.zeros(batch_shape + (n_dim,), dtype=h_mat.dtype)
            if prior_mean is None
            else jnp.broadcast_to(
                jnp.asarray(prior_mean, dtype=h_mat.dtype), batch_shape + (n_dim,)
            )
        )
        sup: Array | None = None
        log_w: Array | None = None
        if support is not None:
            sup = jnp.asarray(support, dtype=h_mat.dtype)
            if sup.ndim != 1 or sup.shape[0] < 2:
                raise ValueError("support must be a 1D array with at least 2 points.")
            q_size = sup.shape[0]
            log_w = (
                jnp.zeros(batch_shape + (n_dim, q_size), dtype=real_dtype)
                if prior_log_weights is None
                else jnp.broadcast_to(
                    jnp.asarray(prior_log_weights, dtype=real_dtype),
                    batch_shape + (n_dim, q_size),
                )
            )
            default_var = jnp.mean(jnp.real(sup * jnp.conj(sup)))
        else:
            default_var = jnp.asarray(1.0, dtype=real_dtype)
        pv = (
            jnp.full(batch_shape + (n_dim,), default_var, dtype=real_dtype)
            if prior_variance is None
            else jnp.broadcast_to(
                jnp.asarray(prior_variance, dtype=real_dtype), batch_shape + (n_dim,)
            )
        )
        if not batch_shape:
            return self._solve_single(h_mat, y_vec, nv, pm, pv, sup, log_w)
        flat_h = h_mat.reshape((-1, m_dim, n_dim))
        flat_y = y_vec.reshape((-1, m_dim))
        flat_nv = nv.reshape((-1,))
        flat_pm = pm.reshape((-1, n_dim))
        flat_pv = pv.reshape((-1, n_dim))
        if log_w is None:
            res = jax.vmap(
                lambda hi, yi, nvi, pmi, pvi: self._solve_single(
                    hi, yi, nvi, pmi, pvi, sup, None
                )
            )(flat_h, flat_y, flat_nv, flat_pm, flat_pv)
            probs_out = None
        else:
            flat_lw = log_w.reshape((-1, n_dim, log_w.shape[-1]))
            res = jax.vmap(
                lambda hi, yi, nvi, pmi, pvi, lwi: self._solve_single(
                    hi, yi, nvi, pmi, pvi, sup, lwi
                )
            )(flat_h, flat_y, flat_nv, flat_pm, flat_pv, flat_lw)
            probs_out = (
                None
                if res.symbol_probabilities is None
                else res.symbol_probabilities.reshape(
                    batch_shape + (n_dim, log_w.shape[-1])
                )
            )
        return MMSEPICResult(
            equalized_mean=res.equalized_mean.reshape(batch_shape + (n_dim,)),
            equalized_variance=res.equalized_variance.reshape(batch_shape + (n_dim,)),
            posterior_mean=res.posterior_mean.reshape(batch_shape + (n_dim,)),
            posterior_variance=res.posterior_variance.reshape(batch_shape + (n_dim,)),
            symbol_probabilities=probs_out,
            valid=res.valid.reshape(batch_shape),
            plan_id=self.plan_id,
        )


__all__ = [
    "EPPriorKind",
    "ExpectationPropagationPlan",
    "ExpectationPropagationResult",
    "ExpectationPropagationStatus",
    "MMSEPICPlan",
    "MMSEPICResult",
]
