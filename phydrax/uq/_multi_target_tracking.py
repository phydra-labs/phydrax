#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bayesian multi-target tracking: IMM, JPDA, and fixed-capacity GM-PHD."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax import ein

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import positive_finite_float, positive_integer
from ..combinatorial._assignment import (
    BipartiteAssignmentSpace,
    HungarianAssignment,
)
from ..combinatorial._method import solve_combinatorial
from ..combinatorial._problem import LinearCombinatorialProblem
from ..typing import (
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float,
    Identifier,
    Int32,
    parse,
    Scalar,
)
from ._covariance import _factor_and_solve_covariance_system
from ._gaussian_factor import gaussian_factor_from_covariance
from ._nonlinear_gaussian import scaled_unscented_transform


type KinematicModelKind = Literal["cv", "ca", "ctrv"]
type JPDAAssociationMethod = Literal["exact", "bp"]

IMM_STATE_DIM: int = 7  # [px, py, vx, vy, ax, ay, omega]


class _ModeDim(Dim):
    """Number of interacting kinematic modes in an IMM filter."""


class _StateDim(Dim):
    """Kinematic state vector dimension."""


class _ObsDim(Dim):
    """Measurement vector dimension."""


class _TargetDim(Dim):
    """Number of tracked targets in JPDA."""


class _MeasDim(Dim):
    """Fixed-capacity measurement slot count."""


class _MeasPlusMissDim(Dim):
    """Measurement slots plus the missed-detection column."""


class _CompDim(Dim):
    """Fixed-capacity GM-PHD Gaussian mixture component slots."""


class _StepDim(Dim):
    """Time-step axis for filtered tracking trajectories."""


def _symmetrize(matrix: Array, /) -> Array:
    half = jnp.asarray(0.5, dtype=matrix.dtype)
    return half * (matrix + jnp.swapaxes(matrix, -1, -2))


def _gaussian_log_likelihood_from_cholesky(
    innovation: Array, cholesky_factor: Array, solved_inv_v: Array, /
) -> Array:
    """Return ``log N(0; innovation, L L^T)`` using Cholesky factor ``L``."""
    dtype = innovation.dtype
    dim = innovation.shape[-1]
    diag = jnp.diagonal(cholesky_factor, axis1=-2, axis2=-1)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    log_det = jnp.asarray(2.0, dtype=dtype) * jnp.sum(
        jnp.log(jnp.maximum(diag, tiny)), axis=-1
    )
    quad = jnp.sum(innovation * solved_inv_v, axis=-1)
    log_2pi = jnp.asarray(math.log(2.0 * math.pi), dtype=dtype)
    return jnp.asarray(-0.5, dtype=dtype) * (
        quad + log_det + jnp.asarray(float(dim), dtype=dtype) * log_2pi
    )


def _kalman_linear_update(
    pred_mean: Array,
    pred_cov: Array,
    measurement: Array,
    obs_matrix: Array,
    obs_cov: Array,
    /,
) -> tuple[Array, Array, Array, Array, Array]:
    """Joseph-form Kalman update using native Cholesky solve; no explicit inversion."""
    dtype = pred_mean.dtype
    n = pred_mean.shape[0]
    innovation = measurement - obs_matrix @ pred_mean
    ph_t = pred_cov @ obs_matrix.T  # (n, m)
    s_mat = _symmetrize(obs_matrix @ ph_t + obs_cov)  # (m, m)
    # Solve S X = [H P, innovation] via native DenseCholesky.
    rhs = jnp.concatenate((ph_t.T, innovation[:, None]), axis=1)
    solve_res, factor = _factor_and_solve_covariance_system(s_mat, rhs)
    sol = jnp.asarray(solve_res.value)
    gain = sol[:, :-1].T  # P H^T S^{-1}, shape (n, m)
    s_inv_v = sol[:, -1]
    upd_mean = pred_mean + gain @ innovation
    i_kh = jnp.eye(n, dtype=dtype) - gain @ obs_matrix
    upd_cov = _symmetrize(i_kh @ pred_cov @ i_kh.T + gain @ obs_cov @ gain.T)
    log_lik = _gaussian_log_likelihood_from_cholesky(innovation, factor, s_inv_v)
    return upd_mean, upd_cov, gain, log_lik, solve_res.successful


def _cv_matrices(dt: Array, accel_std: float, /) -> tuple[Array, Array]:
    dtype = dt.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    f_mat = jnp.zeros((IMM_STATE_DIM, IMM_STATE_DIM), dtype=dtype)
    f_mat = f_mat.at[0, 0].set(one).at[0, 2].set(dt)
    f_mat = f_mat.at[1, 1].set(one).at[1, 3].set(dt)
    f_mat = f_mat.at[2, 2].set(one).at[3, 3].set(one)
    # Mild damping on unused acceleration/turn-rate coordinates keeps Q SPD.
    decay = jnp.asarray(0.1, dtype=dtype)
    f_mat = f_mat.at[4, 4].set(decay).at[5, 5].set(decay).at[6, 6].set(decay)
    q_var = jnp.asarray(accel_std * accel_std, dtype=dtype)
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    q_mat = jnp.zeros((IMM_STATE_DIM, IMM_STATE_DIM), dtype=dtype)
    q_pos = jnp.asarray(0.25, dtype=dtype) * dt4 * q_var
    q_pv = jnp.asarray(0.5, dtype=dtype) * dt3 * q_var
    q_vel = dt2 * q_var
    q_mat = (
        q_mat.at[0, 0]
        .set(q_pos)
        .at[0, 2]
        .set(q_pv)
        .at[2, 0]
        .set(q_pv)
        .at[2, 2]
        .set(q_vel)
    )
    q_mat = (
        q_mat.at[1, 1]
        .set(q_pos)
        .at[1, 3]
        .set(q_pv)
        .at[3, 1]
        .set(q_pv)
        .at[3, 3]
        .set(q_vel)
    )
    small = jnp.asarray(1.0e-4, dtype=dtype)
    q_mat = q_mat.at[4, 4].set(small).at[5, 5].set(small).at[6, 6].set(small)
    del zero
    return f_mat, q_mat


def _ca_matrices(dt: Array, jerk_std: float, /) -> tuple[Array, Array]:
    dtype = dt.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    half_dt2 = jnp.asarray(0.5, dtype=dtype) * dt * dt
    f_mat = jnp.zeros((IMM_STATE_DIM, IMM_STATE_DIM), dtype=dtype)
    f_mat = f_mat.at[0, 0].set(one).at[0, 2].set(dt).at[0, 4].set(half_dt2)
    f_mat = f_mat.at[1, 1].set(one).at[1, 3].set(dt).at[1, 5].set(half_dt2)
    f_mat = f_mat.at[2, 2].set(one).at[2, 4].set(dt)
    f_mat = f_mat.at[3, 3].set(one).at[3, 5].set(dt)
    f_mat = f_mat.at[4, 4].set(one).at[5, 5].set(one)
    f_mat = f_mat.at[6, 6].set(jnp.asarray(0.1, dtype=dtype))
    q_var = jnp.asarray(jerk_std * jerk_std, dtype=dtype)
    g = jnp.asarray([0.5 * dt * dt, dt, one], dtype=dtype)
    block = q_var * (g[:, None] * g[None, :])
    q_mat = jnp.zeros((IMM_STATE_DIM, IMM_STATE_DIM), dtype=dtype)
    for axis_idx in (0, 1):
        slots = jnp.asarray([axis_idx, axis_idx + 2, axis_idx + 4], dtype=jnp.int32)
        q_mat = q_mat.at[jnp.ix_(slots, slots)].set(block)
    q_mat = q_mat.at[6, 6].set(jnp.asarray(1.0e-4, dtype=dtype))
    return f_mat, q_mat


def _ctrv_step_state(state: Array, dt: Array, /) -> Array:
    """Singularity-free Cartesian coordinated-turn transition on 7D kinematic state."""
    dtype = state.dtype
    px, py, vx, vy, _, _, omega = state
    w_dt = omega * dt
    small = jnp.abs(omega) < jnp.asarray(1.0e-6, dtype=dtype)
    safe_w = jnp.where(small, jnp.asarray(1.0, dtype=dtype), omega)
    s_coeff = jnp.where(small, dt, jnp.sin(w_dt) / safe_w)
    c_coeff = jnp.where(
        small,
        jnp.asarray(0.5, dtype=dtype) * omega * dt * dt,
        (jnp.asarray(1.0, dtype=dtype) - jnp.cos(w_dt)) / safe_w,
    )
    cos_w = jnp.cos(w_dt)
    sin_w = jnp.sin(w_dt)
    next_px = px + s_coeff * vx - c_coeff * vy
    next_py = py + c_coeff * vx + s_coeff * vy
    next_vx = cos_w * vx - sin_w * vy
    next_vy = sin_w * vx + cos_w * vy
    next_ax = -omega * next_vy
    next_ay = omega * next_vx
    return jnp.stack((next_px, next_py, next_vx, next_vy, next_ax, next_ay, omega))


def _ctrv_process_noise(dt: Array, accel_std: float, turn_rate_std: float, /) -> Array:
    dtype = dt.dtype
    q_a = jnp.asarray(accel_std * accel_std, dtype=dtype)
    q_w = jnp.asarray(turn_rate_std * turn_rate_std, dtype=dtype)
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    q_mat = jnp.zeros((IMM_STATE_DIM, IMM_STATE_DIM), dtype=dtype)
    q_pos = jnp.asarray(0.25, dtype=dtype) * dt4 * q_a
    q_pv = jnp.asarray(0.5, dtype=dtype) * dt3 * q_a
    q_vel = dt2 * q_a
    q_mat = (
        q_mat.at[0, 0]
        .set(q_pos)
        .at[0, 2]
        .set(q_pv)
        .at[2, 0]
        .set(q_pv)
        .at[2, 2]
        .set(q_vel)
    )
    q_mat = (
        q_mat.at[1, 1]
        .set(q_pos)
        .at[1, 3]
        .set(q_pv)
        .at[3, 1]
        .set(q_pv)
        .at[3, 3]
        .set(q_vel)
    )
    q_mat = (
        q_mat.at[4, 4]
        .set(q_a)
        .at[5, 5]
        .set(q_a)
        .at[6, 6]
        .set(dt2 * q_w + jnp.asarray(1.0e-6, dtype=dtype))
    )
    return q_mat


@final
class KinematicModeSpec(StrictModule, NonTrainableState):
    """Kinematic model specification (CV, CA, or CTRV) for an IMM filter."""

    kind: KinematicModelKind = eqx.field(static=True)
    process_noise_std: float = eqx.field(static=True)
    turn_rate_noise_std: float = eqx.field(static=True)

    def __init__(
        self,
        kind: KinematicModelKind,
        /,
        *,
        process_noise_std: float = 0.5,
        turn_rate_noise_std: float = 0.15,
    ) -> None:
        self.kind = parse(kind, KinematicModelKind, "kind")
        self.process_noise_std = positive_finite_float(
            process_noise_std, "process_noise_std"
        )
        self.turn_rate_noise_std = positive_finite_float(
            turn_rate_noise_std, "turn_rate_noise_std"
        )


def _predict_kinematic_mode(
    spec: KinematicModeSpec, mean: Array, cov: Array, dt: Array, /
) -> tuple[Array, Array]:
    match spec.kind:
        case "cv":
            f_mat, q_mat = _cv_matrices(dt, spec.process_noise_std)
            return f_mat @ mean, _symmetrize(f_mat @ cov @ f_mat.T + q_mat)
        case "ca":
            f_mat, q_mat = _ca_matrices(dt, spec.process_noise_std)
            return f_mat @ mean, _symmetrize(f_mat @ cov @ f_mat.T + q_mat)
        case "ctrv":
            factor = gaussian_factor_from_covariance(
                _symmetrize(cov), regularization=1.0e-9
            )
            ut = scaled_unscented_transform(
                lambda x: _ctrv_step_state(x, dt),
                mean,
                factor,
                alpha=0.5,
                beta=2.0,
                kappa=0.0,
                regularization=1.0e-9,
            )
            q_mat = _ctrv_process_noise(
                dt, spec.process_noise_std, spec.turn_rate_noise_std
            )
            pred_cov = _symmetrize(ut.factor.factor @ ut.factor.factor.T + q_mat)
            return jnp.asarray(ut.mean, dtype=mean.dtype), pred_cov
        case _:
            assert_never(spec.kind)


@final
class IMMFilterState(StrictModule, NonTrainableState):
    """Interacting Multiple Model (IMM) per-mode and combined Gaussian state."""

    __strict_contract__ = True

    mode_means: Float[_ModeDim, _StateDim]
    mode_covariances: Float[_ModeDim, _StateDim, _StateDim]
    mode_probabilities: Float[_ModeDim]
    combined_mean: Float[_StateDim]
    combined_covariance: Float[_StateDim, _StateDim]
    successful: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class IMMFilterResult(StrictModule, NonTrainableState):
    """Full IMM filtered trajectory and mode-probability history."""

    __strict_contract__ = True

    combined_means: Float[_StepDim, _StateDim]
    combined_covariances: Float[_StepDim, _StateDim, _StateDim]
    mode_probabilities: Float[_StepDim, _ModeDim]
    log_likelihoods: Float[_StepDim]
    final_state: IMMFilterState
    successful: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class IMMFilterPlan(StrictModule, NonTrainableState):
    """Interacting Multiple Model (IMM) filter over CV, CA, and CTRV dynamics."""

    models: tuple[KinematicModeSpec, ...] = eqx.field(static=True)
    transition_matrix: Array
    observation_matrix: Array
    observation_covariance: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        models: Sequence[KinematicModeSpec] = (
            KinematicModeSpec("cv", process_noise_std=0.2),
            KinematicModeSpec("ctrv", process_noise_std=0.5, turn_rate_noise_std=0.25),
        ),
        transition_matrix: ConvertibleToArray | None = None,
        observation_matrix: ConvertibleToArray | None = None,
        observation_covariance: ConvertibleToArray | None = None,
    ) -> None:
        model_tuple = tuple(models)
        if len(model_tuple) < 2:
            raise ValueError("IMMFilterPlan requires at least 2 kinematic modes.")
        for spec in model_tuple:
            if not isinstance(spec, KinematicModeSpec):
                raise TypeError("Every mode must be a KinematicModeSpec.")
        m = len(model_tuple)
        if transition_matrix is None:
            stay = 0.95
            switch = (1.0 - stay) / float(m - 1)
            pi = np.full((m, m), switch, dtype=np.float64)
            np.fill_diagonal(pi, stay)
        else:
            pi = np.asarray(transition_matrix, dtype=np.float64)
            if pi.shape != (m, m) or not np.all(np.isfinite(pi)) or np.any(pi < 0.0):
                raise ValueError("transition_matrix must be finite nonnegative (M, M).")
            if not np.allclose(np.sum(pi, axis=1), 1.0, atol=1.0e-6):
                raise ValueError("transition_matrix rows must sum to 1.")
        if observation_matrix is None:
            h_mat = np.zeros((2, IMM_STATE_DIM), dtype=np.float64)
            h_mat[0, 0] = 1.0
            h_mat[1, 1] = 1.0
        else:
            h_mat = np.asarray(observation_matrix, dtype=np.float64)
            if h_mat.ndim != 2 or h_mat.shape[1] != IMM_STATE_DIM:
                raise ValueError(
                    f"observation_matrix must have shape (obs_dim, {IMM_STATE_DIM})."
                )
        obs_dim = h_mat.shape[0]
        if observation_covariance is None:
            r_mat = np.eye(obs_dim, dtype=np.float64)
        else:
            r_mat = np.asarray(observation_covariance, dtype=np.float64)
            if r_mat.shape != (obs_dim, obs_dim) or not np.all(np.isfinite(r_mat)):
                raise ValueError(
                    "observation_covariance must be finite (obs_dim, obs_dim)."
                )
        self.models = model_tuple
        self.transition_matrix = jnp.asarray(pi, dtype=jnp.float64)
        self.observation_matrix = jnp.asarray(h_mat, dtype=jnp.float64)
        self.observation_covariance = jnp.asarray(r_mat, dtype=jnp.float64)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "imm-filter-plan",
                "models": [
                    (s.kind, s.process_noise_std, s.turn_rate_noise_std)
                    for s in model_tuple
                ],
                "pi": array_tree_fingerprint(pi),
                "h": array_tree_fingerprint(h_mat),
                "r": array_tree_fingerprint(r_mat),
            }
        )

    def initialize(
        self,
        initial_mean: ArrayLike,
        initial_covariance: ArrayLike,
        /,
        *,
        initial_mode_probabilities: ArrayLike | None = None,
    ) -> IMMFilterState:
        """Create an initial ``IMMFilterState`` replicated across all modes."""
        mean = jnp.asarray(initial_mean, dtype=jnp.float64)
        cov = jnp.asarray(initial_covariance, dtype=jnp.float64)
        if mean.shape != (IMM_STATE_DIM,):
            raise ValueError(f"initial_mean must have shape ({IMM_STATE_DIM},).")
        if cov.shape != (IMM_STATE_DIM, IMM_STATE_DIM):
            raise ValueError(
                f"initial_covariance must have shape ({IMM_STATE_DIM}, {IMM_STATE_DIM})."
            )
        m = len(self.models)
        if initial_mode_probabilities is None:
            probs = jnp.full((m,), 1.0 / float(m), dtype=jnp.float64)
        else:
            probs = jnp.asarray(initial_mode_probabilities, dtype=jnp.float64)
            if probs.shape != (m,):
                raise ValueError(f"initial_mode_probabilities must have shape ({m},).")
            probs = probs / jnp.sum(probs)
        return IMMFilterState(
            mode_means=jnp.broadcast_to(mean[None, :], (m, IMM_STATE_DIM)),
            mode_covariances=jnp.broadcast_to(
                cov[None, :, :], (m, IMM_STATE_DIM, IMM_STATE_DIM)
            ),
            mode_probabilities=probs,
            combined_mean=mean,
            combined_covariance=cov,
            successful=jnp.asarray(True, dtype=jnp.bool_),
            plan_id=self.plan_id,
        )

    @checked
    def step(
        self,
        state: IMMFilterState,
        measurement: ArrayLike,
        dt_s: ArrayLike,
        /,
    ) -> tuple[IMMFilterState, Array]:
        """Execute one IMM interaction, mode-matched filter, and combination cycle."""
        if state.plan_id != self.plan_id:
            raise ValueError("IMMFilterState was created by a different IMMFilterPlan.")
        z = jnp.asarray(measurement, dtype=jnp.float64)
        dt = jnp.asarray(dt_s, dtype=jnp.float64)
        if z.shape != (self.observation_matrix.shape[0],):
            raise ValueError("measurement shape does not match observation_matrix.")
        tiny = jnp.asarray(1.0e-30, dtype=jnp.float64)

        # 1. Interaction / mixing.
        c_bar = self.transition_matrix.T @ state.mode_probabilities  # (M,)
        safe_c = jnp.maximum(c_bar, tiny)
        mixing = (self.transition_matrix * state.mode_probabilities[:, None]) / safe_c[
            None, :
        ]
        mixed_means = ein.contract("ij,id->jd", mixing, state.mode_means)
        diffs = state.mode_means[:, None, :] - mixed_means[None, :, :]
        outer = diffs[:, :, :, None] * diffs[:, :, None, :]
        mixed_covs = ein.contract(
            "ij,ide->jde", mixing, state.mode_covariances
        ) + ein.contract("ij,ijde->jde", mixing, outer)

        # 2. Mode-matched prediction and Kalman update.
        upd_means_list: list[Array] = []
        upd_covs_list: list[Array] = []
        log_liks_list: list[Array] = []
        oks_list: list[Array] = []
        for idx, spec in enumerate(self.models):
            pm, pc = _predict_kinematic_mode(spec, mixed_means[idx], mixed_covs[idx], dt)
            um, uc, _, ll, ok = _kalman_linear_update(
                pm, pc, z, self.observation_matrix, self.observation_covariance
            )
            upd_means_list.append(um)
            upd_covs_list.append(uc)
            log_liks_list.append(ll)
            oks_list.append(ok)
        upd_means = jnp.stack(upd_means_list, axis=0)
        upd_covs = jnp.stack(upd_covs_list, axis=0)
        log_liks = jnp.stack(log_liks_list, axis=0)
        all_ok = state.successful & jnp.all(jnp.stack(oks_list))

        # 3. Mode probability update & marginal step log-likelihood.
        log_joint = jnp.log(safe_c) + log_liks
        step_log_lik = jax.scipy.special.logsumexp(log_joint)
        mode_probs = jax.nn.softmax(log_joint)

        # 4. Moment-matched combination.
        comb_mean = ein.contract("j,jd->d", mode_probs, upd_means)
        c_diff = upd_means - comb_mean[None, :]
        c_outer = c_diff[:, :, None] * c_diff[:, None, :]
        comb_cov = _symmetrize(ein.contract("j,jde->de", mode_probs, upd_covs + c_outer))

        next_state = IMMFilterState(
            mode_means=upd_means,
            mode_covariances=upd_covs,
            mode_probabilities=mode_probs,
            combined_mean=comb_mean,
            combined_covariance=comb_cov,
            successful=all_ok & jnp.all(jnp.isfinite(comb_mean)),
            plan_id=self.plan_id,
        )
        return next_state, step_log_lik

    @checked
    def filter(
        self,
        initial_state: IMMFilterState,
        measurements: ArrayLike,
        dt_s: ArrayLike,
        /,
    ) -> IMMFilterResult:
        """Filter a measurement sequence ``(T, obs_dim)`` with ``lax.scan``."""
        meas = jnp.asarray(measurements, dtype=jnp.float64)
        if meas.ndim != 2 or meas.shape[1] != self.observation_matrix.shape[0]:
            raise ValueError("measurements must have shape (steps, obs_dim).")
        dt_arr = jnp.asarray(dt_s, dtype=jnp.float64)
        dts = jnp.broadcast_to(dt_arr, (meas.shape[0],)) if dt_arr.ndim == 0 else dt_arr
        if dts.shape != (meas.shape[0],):
            raise ValueError("dt_s must be a scalar or match the number of steps.")

        def _body(
            carry: IMMFilterState, inputs: tuple[Array, Array]
        ) -> tuple[IMMFilterState, tuple[Array, Array, Array, Array]]:
            z_t, dt_t = inputs
            nxt, ll = self.step(carry, z_t, dt_t)
            return nxt, (
                nxt.combined_mean,
                nxt.combined_covariance,
                nxt.mode_probabilities,
                ll,
            )

        final_state, (means, covs, probs, lls) = jax.lax.scan(
            _body, initial_state, (meas, dts)
        )
        return IMMFilterResult(
            combined_means=means,
            combined_covariances=covs,
            mode_probabilities=probs,
            log_likelihoods=lls,
            final_state=final_state,
            successful=final_state.successful,
            plan_id=self.plan_id,
        )


def _jpda_marginals_exact(likelihood_ratios: Array, miss_weights: Array, /) -> Array:
    """Exact JPDA marginal probabilities ``beta[t, 0..M]`` via bitmask DP + autodiff."""
    n_t, n_m = likelihood_ratios.shape
    dtype = likelihood_ratios.dtype
    n_masks = 1 << n_t
    masks = jnp.arange(n_masks, dtype=jnp.int32)

    def _log_partition(a_mat: Array, miss: Array) -> Array:
        def _meas_step(dp: Array, col: Array) -> tuple[Array, None]:
            nxt = dp
            for t in range(n_t):
                bit = 1 << t
                has_bit = (masks & bit) != 0
                prev_idx = masks ^ bit
                nxt = nxt + jnp.where(
                    has_bit, dp[prev_idx] * col[t], jnp.asarray(0.0, dtype=dtype)
                )
            return nxt, None

        init_dp = (
            jnp.zeros((n_masks,), dtype=dtype).at[0].set(jnp.asarray(1.0, dtype=dtype))
        )
        final_dp, _ = jax.lax.scan(_meas_step, init_dp, a_mat.T)
        # Multiply each subset mask by miss_weights for unmatched targets.
        miss_prod = jnp.ones((n_masks,), dtype=dtype)
        for t in range(n_t):
            not_matched = (masks & (1 << t)) == 0
            miss_prod = miss_prod * jnp.where(
                not_matched, miss[t], jnp.asarray(1.0, dtype=dtype)
            )
        z_total = jnp.sum(final_dp * miss_prod)
        tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
        return jnp.log(jnp.maximum(z_total, tiny))

    grad_a, grad_miss = jax.grad(_log_partition, argnums=(0, 1))(
        likelihood_ratios, miss_weights
    )
    beta_meas = jnp.maximum(likelihood_ratios * grad_a, jnp.asarray(0.0, dtype=dtype))
    beta_miss = jnp.maximum(miss_weights * grad_miss, jnp.asarray(0.0, dtype=dtype))
    raw = jnp.concatenate((beta_miss[:, None], beta_meas), axis=1)
    row_sum = jnp.maximum(
        jnp.sum(raw, axis=1, keepdims=True),
        jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype),
    )
    return raw / row_sum


def _jpda_marginals_bp(
    likelihood_ratios: Array, miss_weights: Array, iterations: int, /
) -> Array:
    """Williams–Lau (2014) fixed-iteration belief-propagation JPDA marginals."""
    n_t, n_m = likelihood_ratios.shape
    dtype = likelihood_ratios.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    tiny = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    psi = likelihood_ratios / jnp.maximum(miss_weights[:, None], tiny)

    def _bp_step(mu_m_to_t: Array, _: None) -> tuple[Array, None]:
        # Target-to-measurement messages.
        prod_t = psi * mu_m_to_t
        sum_t = jnp.sum(prod_t, axis=1, keepdims=True)
        denom_t = one + sum_t - prod_t
        mu_t_to_m = psi / jnp.maximum(denom_t, tiny)
        # Measurement-to-target messages.
        sum_m = jnp.sum(mu_t_to_m, axis=0, keepdims=True)
        denom_m = one + sum_m - mu_t_to_m
        next_m_to_t = one / jnp.maximum(denom_m, tiny)
        return next_m_to_t, None

    mu_m_to_t, _ = jax.lax.scan(
        _bp_step, jnp.ones((n_t, n_m), dtype=dtype), xs=None, length=iterations
    )
    unnorm_meas = psi * mu_m_to_t
    raw = jnp.concatenate((jnp.ones((n_t, 1), dtype=dtype), unnorm_meas), axis=1)
    return raw / jnp.maximum(jnp.sum(raw, axis=1, keepdims=True), tiny)


@final
class JPDATrackerState(StrictModule, NonTrainableState):
    """Multi-target JPDA Gaussian posterior state."""

    __strict_contract__ = True

    means: Float[_TargetDim, _StateDim]
    covariances: Float[_TargetDim, _StateDim, _StateDim]
    successful: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class JPDAStepResult(StrictModule, NonTrainableState):
    """Single-step JPDA posterior and marginal association matrix."""

    __strict_contract__ = True

    state: JPDATrackerState
    association_probabilities: Float[_TargetDim, _MeasPlusMissDim]
    successful: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class JPDATrackerPlan(StrictModule, NonTrainableState):
    """Joint Probabilistic Data Association (JPDA) multi-target Bayesian tracker."""

    transition_matrix: Array
    process_covariance: Array
    observation_matrix: Array
    observation_covariance: Array
    detection_probability: float = eqx.field(static=True)
    clutter_rate: float = eqx.field(static=True)
    gate_threshold_sq: float = eqx.field(static=True)
    association_method: JPDAAssociationMethod = eqx.field(static=True)
    bp_iterations: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        transition_matrix: ArrayLike,
        process_covariance: ArrayLike,
        observation_matrix: ArrayLike,
        observation_covariance: ArrayLike,
        detection_probability: float = 0.9,
        clutter_rate: float = 1.0e-3,
        gate_threshold_sq: float = 16.0,
        association_method: JPDAAssociationMethod = "exact",
        bp_iterations: int = 25,
    ) -> None:
        f_mat = np.asarray(transition_matrix, dtype=np.float64)
        q_mat = np.asarray(process_covariance, dtype=np.float64)
        h_mat = np.asarray(observation_matrix, dtype=np.float64)
        r_mat = np.asarray(observation_covariance, dtype=np.float64)
        if f_mat.ndim != 2 or f_mat.shape[0] != f_mat.shape[1] or f_mat.shape[0] < 1:
            raise ValueError("transition_matrix must be nonempty square 2D.")
        n = f_mat.shape[0]
        if q_mat.shape != (n, n):
            raise ValueError("process_covariance must match transition_matrix shape.")
        if h_mat.ndim != 2 or h_mat.shape[1] != n or h_mat.shape[0] < 1:
            raise ValueError("observation_matrix must have shape (obs_dim, state_dim).")
        m = h_mat.shape[0]
        if r_mat.shape != (m, m):
            raise ValueError("observation_covariance must have shape (obs_dim, obs_dim).")
        p_d = positive_finite_float(detection_probability, "detection_probability")
        if p_d > 1.0:
            raise ValueError("detection_probability must lie in (0, 1].")
        lam_c = positive_finite_float(clutter_rate, "clutter_rate")
        gate = positive_finite_float(gate_threshold_sq, "gate_threshold_sq")
        method = parse(association_method, JPDAAssociationMethod, "association_method")
        iters = positive_integer(bp_iterations, "bp_iterations")
        self.transition_matrix = jnp.asarray(f_mat, dtype=jnp.float64)
        self.process_covariance = jnp.asarray(q_mat, dtype=jnp.float64)
        self.observation_matrix = jnp.asarray(h_mat, dtype=jnp.float64)
        self.observation_covariance = jnp.asarray(r_mat, dtype=jnp.float64)
        self.detection_probability = p_d
        self.clutter_rate = lam_c
        self.gate_threshold_sq = gate
        self.association_method = method
        self.bp_iterations = iters
        self.plan_id = canonical_fingerprint(
            {
                "kind": "jpda-tracker-plan",
                "f": array_tree_fingerprint(f_mat),
                "q": array_tree_fingerprint(q_mat),
                "h": array_tree_fingerprint(h_mat),
                "r": array_tree_fingerprint(r_mat),
                "p_d": p_d,
                "lam_c": lam_c,
                "gate": gate,
                "method": method,
                "bp_iterations": iters,
            }
        )

    def initialize(self, means: ArrayLike, covariances: ArrayLike, /) -> JPDATrackerState:
        m_arr = jnp.asarray(means, dtype=jnp.float64)
        c_arr = jnp.asarray(covariances, dtype=jnp.float64)
        n = self.transition_matrix.shape[0]
        if m_arr.ndim != 2 or m_arr.shape[1] != n:
            raise ValueError(f"means must have shape (num_targets, {n}).")
        if c_arr.shape != (m_arr.shape[0], n, n):
            raise ValueError(f"covariances must have shape (num_targets, {n}, {n}).")
        return JPDATrackerState(
            means=m_arr,
            covariances=c_arr,
            successful=jnp.asarray(True, dtype=jnp.bool_),
            plan_id=self.plan_id,
        )

    @checked
    def step(
        self,
        state: JPDATrackerState,
        measurements: ArrayLike,
        /,
        *,
        measurement_mask: ArrayLike | None = None,
    ) -> JPDAStepResult:
        """Execute one JPDA predict, gate, marginal-association, and moment-matched update."""
        if state.plan_id != self.plan_id:
            raise ValueError("JPDATrackerState belongs to a different JPDATrackerPlan.")
        z = jnp.asarray(measurements, dtype=jnp.float64)
        obs_dim = self.observation_matrix.shape[0]
        if z.ndim != 2 or z.shape[1] != obs_dim:
            raise ValueError(f"measurements must have shape (num_meas, {obs_dim}).")
        n_m = z.shape[0]
        n_t = state.means.shape[0]
        n_x = state.means.shape[1]
        mask = (
            jnp.ones((n_m,), dtype=jnp.bool_)
            if measurement_mask is None
            else jnp.asarray(measurement_mask, dtype=jnp.bool_)
        )
        if mask.shape != (n_m,):
            raise ValueError("measurement_mask length must match measurements.")

        # 1. Predict every target.
        pred_means = ein.contract("ij,tj->ti", self.transition_matrix, state.means)
        pred_covs = _symmetrize(
            ein.contract(
                "ij,tjk,lk->til",
                self.transition_matrix,
                state.covariances,
                self.transition_matrix,
            )
            + self.process_covariance[None, :, :]
        )

        # 2. Innovation covariances, Kalman gains, and gated Gaussian likelihoods.
        def _target_stats(
            pm: Array, pc: Array
        ) -> tuple[Array, Array, Array, Array, Array]:
            z_hat = self.observation_matrix @ pm
            innovs = z - z_hat[None, :]  # (M, obs_dim)
            ph_t = pc @ self.observation_matrix.T  # (n_x, obs_dim)
            s_mat = _symmetrize(
                self.observation_matrix @ ph_t + self.observation_covariance
            )
            rhs = jnp.concatenate((ph_t.T, innovs.T), axis=1)
            res, factor = _factor_and_solve_covariance_system(s_mat, rhs)
            sol = jnp.asarray(res.value)
            gain = sol[:, :n_x].T
            s_inv_v = sol[:, n_x:].T  # (M, obs_dim)
            maha_sq = jnp.sum(innovs * s_inv_v, axis=-1)
            diag = jnp.diagonal(factor)
            log_det = jnp.asarray(2.0, dtype=jnp.float64) * jnp.sum(
                jnp.log(jnp.maximum(diag, jnp.asarray(1.0e-300, dtype=jnp.float64)))
            )
            log_norm = jnp.asarray(-0.5, dtype=jnp.float64) * (
                log_det + float(obs_dim) * math.log(2.0 * math.pi)
            )
            liks = jnp.exp(log_norm - jnp.asarray(0.5, dtype=jnp.float64) * maha_sq)
            in_gate = mask & (
                maha_sq <= jnp.asarray(self.gate_threshold_sq, dtype=jnp.float64)
            )
            ratios = jnp.where(
                in_gate,
                jnp.asarray(
                    self.detection_probability / self.clutter_rate, dtype=jnp.float64
                )
                * liks,
                jnp.asarray(0.0, dtype=jnp.float64),
            )
            i_kh = jnp.eye(n_x, dtype=jnp.float64) - gain @ self.observation_matrix
            p_c = _symmetrize(
                i_kh @ pc @ i_kh.T + gain @ self.observation_covariance @ gain.T
            )
            return gain, p_c, innovs, ratios, res.successful

        gains, p_cs, all_innovs, ratios, solve_oks = jax.vmap(_target_stats)(
            pred_means, pred_covs
        )

        # 3. Marginal association probabilities beta[t, 0..M].
        miss_w = jnp.full(
            (n_t,), max(1.0 - self.detection_probability, 1.0e-12), dtype=jnp.float64
        )
        match self.association_method:
            case "exact":
                if n_t > 10:
                    raise ValueError(
                        "Exact JPDA supports up to 10 targets; use association_method='bp' for larger clusters."
                    )
                beta = _jpda_marginals_exact(ratios, miss_w)
            case "bp":
                beta = _jpda_marginals_bp(ratios, miss_w, self.bp_iterations)
            case _:
                assert_never(self.association_method)

        # 4. Moment-matched JPDA state update.
        beta_0 = beta[:, 0]
        beta_m = beta[:, 1:]  # (T, M)
        comb_innov = ein.contract("tm,tmo->to", beta_m, all_innovs)
        upd_means = pred_means + ein.contract("tno,to->tn", gains, comb_innov)
        weighted_outer = ein.contract("tm,tmi,tmj->tij", beta_m, all_innovs, all_innovs)
        spread_z = weighted_outer - comb_innov[:, :, None] * comb_innov[:, None, :]
        p_tilde = ein.contract("tni,tij,tmj->tnm", gains, spread_z, gains)
        one = jnp.asarray(1.0, dtype=jnp.float64)
        upd_covs = _symmetrize(
            beta_0[:, None, None] * pred_covs
            + (one - beta_0)[:, None, None] * p_cs
            + p_tilde
        )
        ok = state.successful & jnp.all(solve_oks) & jnp.all(jnp.isfinite(upd_means))
        next_state = JPDATrackerState(
            means=upd_means,
            covariances=upd_covs,
            successful=ok,
            plan_id=self.plan_id,
        )
        return JPDAStepResult(
            state=next_state,
            association_probabilities=beta,
            successful=ok,
            plan_id=self.plan_id,
        )


def label_tracks_hungarian(
    previous_means: ArrayLike,
    previous_valid: ArrayLike,
    previous_labels: ArrayLike,
    current_means: ArrayLike,
    current_valid: ArrayLike,
    /,
    *,
    gate_distance: float = 10.0,
    next_label: int | Array = 1,
) -> tuple[Array, Array, Array]:
    """Match current detections to prior tracks via Phydrax ``HungarianAssignment``."""
    prev_m = jnp.asarray(previous_means, dtype=jnp.float64)
    curr_m = jnp.asarray(current_means, dtype=jnp.float64)
    prev_v = jnp.asarray(previous_valid, dtype=jnp.bool_)
    curr_v = jnp.asarray(current_valid, dtype=jnp.bool_)
    prev_lbl = jnp.asarray(previous_labels, dtype=jnp.int32)
    if prev_m.ndim != 2 or curr_m.ndim != 2 or prev_m.shape[1] != curr_m.shape[1]:
        raise ValueError(
            "previous_means and current_means must be 2D with equal columns."
        )
    gate = positive_finite_float(gate_distance, "gate_distance")
    n_prev = prev_m.shape[0]
    n_curr = curr_m.shape[0]
    diff = curr_m[:, None, :] - prev_m[None, :, :]
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
    valid_pair = (
        curr_v[:, None] & prev_v[None, :] & (dist <= jnp.asarray(gate, dtype=jnp.float64))
    )
    big_cost = jnp.asarray(2.0 * gate + 1.0, dtype=jnp.float64)
    match_costs = jnp.where(valid_pair, dist, big_cost)
    dummy_costs = jnp.full((n_curr, n_curr), gate + 0.5, dtype=jnp.float64)
    cost_matrix = jnp.concatenate((match_costs, dummy_costs), axis=1)

    space = BipartiteAssignmentSpace(n_curr, n_prev + n_curr)
    result = solve_combinatorial(
        LinearCombinatorialProblem(space, cost_matrix),
        HungarianAssignment(),
    )
    assigned_col = result.decision.columns
    matched_prev = curr_v & (assigned_col >= 0) & (assigned_col < n_prev)
    safe_prev = jnp.clip(assigned_col, 0, max(n_prev - 1, 0))
    within_gate = jnp.take_along_axis(valid_pair, safe_prev[:, None], axis=1)[:, 0]
    keep_prev = matched_prev & within_gate

    is_new = curr_v & (~keep_prev)
    base_label = jnp.asarray(next_label, dtype=jnp.int32)
    new_offsets = jnp.cumsum(is_new.astype(jnp.int32)) - jnp.asarray(1, dtype=jnp.int32)
    assigned_labels = jnp.where(
        keep_prev,
        prev_lbl[safe_prev],
        jnp.where(is_new, base_label + new_offsets, jnp.asarray(-1, dtype=jnp.int32)),
    )
    updated_next = base_label + jnp.sum(is_new, dtype=jnp.int32)
    return assigned_labels, updated_next, result.valid


@final
class GMPhdState(StrictModule, NonTrainableState):
    """Fixed-capacity Gaussian Mixture PHD intensity representation."""

    __strict_contract__ = True

    weights: Float[_CompDim]
    means: Float[_CompDim, _StateDim]
    covariances: Float[_CompDim, _StateDim, _StateDim]
    labels: Int32[_CompDim]
    next_label: Int32[Scalar]
    estimated_cardinality: Float[Scalar]
    successful: Bool[Scalar]
    plan_id: Identifier = eqx.field(static=True)


@final
class GMPhdExtraction(StrictModule, NonTrainableState):
    """Extracted target estimates and persistent track IDs from a GM-PHD state."""

    __strict_contract__ = True

    valid_mask: Bool[_CompDim]
    means: Float[_CompDim, _StateDim]
    covariances: Float[_CompDim, _StateDim, _StateDim]
    weights: Float[_CompDim]
    labels: Int32[_CompDim]
    target_count: Int32[Scalar]


def _prune_and_merge_gm(
    weights: Array,
    means: Array,
    covs: Array,
    labels: Array,
    max_components: int,
    truncation_threshold: float,
    merge_threshold: float,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Fixed-capacity greedy Mahalanobis merging and pruning via ``lax.scan``."""
    dtype = weights.dtype
    state_dim = means.shape[1]
    zero = jnp.asarray(0.0, dtype=dtype)
    trunc = jnp.asarray(truncation_threshold, dtype=dtype)
    merge_t = jnp.asarray(merge_threshold, dtype=dtype)
    init_w = jnp.where(weights >= trunc, weights, zero)
    eye = jnp.eye(state_dim, dtype=dtype)

    def _merge_one(
        rem_w: Array, _: None
    ) -> tuple[Array, tuple[Array, Array, Array, Array]]:
        active = rem_w > zero
        has_any = jnp.any(active)
        best_idx = jnp.argmax(rem_w)
        best_mean = means[best_idx]
        best_cov = jnp.where(has_any, covs[best_idx], eye)
        best_label = labels[best_idx]
        diffs = means - best_mean[None, :]  # (J, D)
        res, _factor = _factor_and_solve_covariance_system(
            _symmetrize(best_cov + jnp.asarray(1.0e-9, dtype=dtype) * eye),
            diffs.T,
        )
        maha_sq = jnp.sum(diffs * jnp.asarray(res.value).T, axis=-1)
        in_cluster = active & (maha_sq <= merge_t)
        cluster_w = jnp.where(in_cluster, rem_w, zero)
        total_w = jnp.sum(cluster_w)
        safe_w = jnp.maximum(total_w, jnp.asarray(1.0e-30, dtype=dtype))
        merged_mean = ein.contract("j,jd->d", cluster_w, means) / safe_w
        c_diff = means - merged_mean[None, :]
        c_outer = c_diff[:, :, None] * c_diff[:, None, :]
        merged_cov = _symmetrize(
            ein.contract("j,jde->de", cluster_w, covs + c_outer) / safe_w
        )
        out_w = jnp.where(has_any, total_w, zero)
        out_mean = jnp.where(has_any, merged_mean, jnp.zeros((state_dim,), dtype=dtype))
        out_cov = jnp.where(has_any, merged_cov, eye)
        out_lbl = jnp.where(has_any, best_label, jnp.asarray(-1, dtype=jnp.int32))
        next_rem = jnp.where(in_cluster, zero, rem_w)
        return next_rem, (out_w, out_mean, out_cov, out_lbl)

    _, (out_w, out_m, out_c, out_l) = jax.lax.scan(
        _merge_one, init_w, xs=None, length=max_components
    )
    return out_w, out_m, out_c, out_l


@final
class GaussianMixturePHDPlan(StrictModule, NonTrainableState):
    """Fixed-capacity Random Finite Set GM-PHD filter with Hungarian track labeling."""

    transition_matrix: Array
    process_covariance: Array
    observation_matrix: Array
    observation_covariance: Array
    birth_weights: Array
    birth_means: Array
    birth_covariances: Array
    survival_probability: float = eqx.field(static=True)
    detection_probability: float = eqx.field(static=True)
    clutter_intensity: float = eqx.field(static=True)
    max_components: int = eqx.field(static=True)
    truncation_threshold: float = eqx.field(static=True)
    merge_threshold: float = eqx.field(static=True)
    extraction_threshold: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        transition_matrix: ConvertibleToArray,
        process_covariance: ConvertibleToArray,
        observation_matrix: ConvertibleToArray,
        observation_covariance: ConvertibleToArray,
        birth_weights: ConvertibleToArray,
        birth_means: ConvertibleToArray,
        birth_covariances: ConvertibleToArray,
        survival_probability: float = 0.99,
        detection_probability: float = 0.95,
        clutter_intensity: float = 1.0e-3,
        max_components: int = 32,
        truncation_threshold: float = 1.0e-4,
        merge_threshold: float = 4.0,
        extraction_threshold: float = 0.5,
    ) -> None:
        f_mat = np.asarray(transition_matrix, dtype=np.float64)
        q_mat = np.asarray(process_covariance, dtype=np.float64)
        h_mat = np.asarray(observation_matrix, dtype=np.float64)
        r_mat = np.asarray(observation_covariance, dtype=np.float64)
        bw = np.asarray(birth_weights, dtype=np.float64)
        bm = np.asarray(birth_means, dtype=np.float64)
        bc = np.asarray(birth_covariances, dtype=np.float64)
        if f_mat.ndim != 2 or f_mat.shape[0] != f_mat.shape[1] or f_mat.shape[0] < 1:
            raise ValueError("transition_matrix must be nonempty square 2D.")
        n = f_mat.shape[0]
        if q_mat.shape != (n, n):
            raise ValueError("process_covariance must match transition_matrix shape.")
        if h_mat.ndim != 2 or h_mat.shape[1] != n or h_mat.shape[0] < 1:
            raise ValueError("observation_matrix must have shape (obs_dim, state_dim).")
        if r_mat.shape != (h_mat.shape[0], h_mat.shape[0]):
            raise ValueError("observation_covariance must match observation_matrix rows.")
        if (
            bw.ndim != 1
            or bm.shape != (bw.shape[0], n)
            or bc.shape != (bw.shape[0], n, n)
        ):
            raise ValueError(
                "Birth component shapes are incompatible with state dimension."
            )
        p_s = positive_finite_float(survival_probability, "survival_probability")
        p_d = positive_finite_float(detection_probability, "detection_probability")
        if p_s > 1.0 or p_d > 1.0:
            raise ValueError(
                "survival_probability and detection_probability must lie in (0, 1]."
            )
        kappa = positive_finite_float(clutter_intensity, "clutter_intensity")
        cap = positive_integer(max_components, "max_components")
        trunc = positive_finite_float(truncation_threshold, "truncation_threshold")
        merge = positive_finite_float(merge_threshold, "merge_threshold")
        extract = positive_finite_float(extraction_threshold, "extraction_threshold")
        self.transition_matrix = jnp.asarray(f_mat, dtype=jnp.float64)
        self.process_covariance = jnp.asarray(q_mat, dtype=jnp.float64)
        self.observation_matrix = jnp.asarray(h_mat, dtype=jnp.float64)
        self.observation_covariance = jnp.asarray(r_mat, dtype=jnp.float64)
        self.birth_weights = jnp.asarray(bw, dtype=jnp.float64)
        self.birth_means = jnp.asarray(bm, dtype=jnp.float64)
        self.birth_covariances = jnp.asarray(bc, dtype=jnp.float64)
        self.survival_probability = p_s
        self.detection_probability = p_d
        self.clutter_intensity = kappa
        self.max_components = cap
        self.truncation_threshold = trunc
        self.merge_threshold = merge
        self.extraction_threshold = extract
        self.plan_id = canonical_fingerprint(
            {
                "kind": "gm-phd-plan",
                "f": array_tree_fingerprint(f_mat),
                "q": array_tree_fingerprint(q_mat),
                "h": array_tree_fingerprint(h_mat),
                "r": array_tree_fingerprint(r_mat),
                "bw": array_tree_fingerprint(bw),
                "p_s": p_s,
                "p_d": p_d,
                "kappa": kappa,
                "max_components": cap,
                "trunc": trunc,
                "merge": merge,
                "extract": extract,
            }
        )

    def empty_state(self) -> GMPhdState:
        """Create an empty fixed-capacity GM-PHD state."""
        n = self.transition_matrix.shape[0]
        cap = self.max_components
        return GMPhdState(
            weights=jnp.zeros((cap,), dtype=jnp.float64),
            means=jnp.zeros((cap, n), dtype=jnp.float64),
            covariances=jnp.broadcast_to(
                jnp.eye(n, dtype=jnp.float64)[None, :, :], (cap, n, n)
            ),
            labels=jnp.full((cap,), -1, dtype=jnp.int32),
            next_label=jnp.asarray(1, dtype=jnp.int32),
            estimated_cardinality=jnp.asarray(0.0, dtype=jnp.float64),
            successful=jnp.asarray(True, dtype=jnp.bool_),
            plan_id=self.plan_id,
        )

    @checked
    def step(
        self,
        state: GMPhdState,
        measurements: ArrayLike,
        /,
        *,
        measurement_mask: ArrayLike | None = None,
    ) -> GMPhdState:
        """Execute one GM-PHD predict, multi-measurement update, and prune/merge cycle."""
        if state.plan_id != self.plan_id:
            raise ValueError("GMPhdState belongs to a different GaussianMixturePHDPlan.")
        z = jnp.asarray(measurements, dtype=jnp.float64)
        obs_dim = self.observation_matrix.shape[0]
        if z.ndim != 2 or z.shape[1] != obs_dim:
            raise ValueError(f"measurements must have shape (num_meas, {obs_dim}).")
        n_m = z.shape[0]
        mask = (
            jnp.ones((n_m,), dtype=jnp.bool_)
            if measurement_mask is None
            else jnp.asarray(measurement_mask, dtype=jnp.bool_)
        )
        if mask.shape != (n_m,):
            raise ValueError("measurement_mask length must match measurements.")

        # 1. Predict surviving + birth components.
        surv_w = jnp.asarray(self.survival_probability, dtype=jnp.float64) * state.weights
        surv_m = ein.contract("ij,cj->ci", self.transition_matrix, state.means)
        surv_c = _symmetrize(
            ein.contract(
                "ij,cjk,lk->cil",
                self.transition_matrix,
                state.covariances,
                self.transition_matrix,
            )
            + self.process_covariance[None, :, :]
        )
        n_b = self.birth_weights.shape[0]
        birth_labels = state.next_label + jnp.arange(n_b, dtype=jnp.int32)
        next_label = state.next_label + jnp.asarray(n_b, dtype=jnp.int32)
        pred_w = jnp.concatenate((surv_w, self.birth_weights), axis=0)
        pred_m = jnp.concatenate((surv_m, self.birth_means), axis=0)
        pred_c = jnp.concatenate((surv_c, self.birth_covariances), axis=0)
        pred_l = jnp.concatenate((state.labels, birth_labels), axis=0)

        # 2. Missed-detection branch.
        miss_w = jnp.asarray(1.0 - self.detection_probability, dtype=jnp.float64) * pred_w

        # 3. Measurement-updated branches (M x J_pred).
        def _update_pair(
            meas: Array, is_valid: Array
        ) -> tuple[Array, Array, Array, Array, Array]:
            def _one_comp(
                pw: Array, pm: Array, pc: Array
            ) -> tuple[Array, Array, Array, Array]:
                um, uc, _, log_q, ok = _kalman_linear_update(
                    pm, pc, meas, self.observation_matrix, self.observation_covariance
                )
                num_w = jnp.where(
                    is_valid & (pw > jnp.asarray(0.0, dtype=jnp.float64)),
                    jnp.asarray(self.detection_probability, dtype=jnp.float64)
                    * pw
                    * jnp.exp(log_q),
                    jnp.asarray(0.0, dtype=jnp.float64),
                )
                return num_w, um, uc, ok

            num_w, um, uc, oks = jax.vmap(_one_comp)(pred_w, pred_m, pred_c)
            denom = jnp.asarray(self.clutter_intensity, dtype=jnp.float64) + jnp.sum(
                num_w
            )
            norm_w = jnp.where(
                is_valid, num_w / denom, jnp.asarray(0.0, dtype=jnp.float64)
            )
            return norm_w, um, uc, pred_l, jnp.all(oks)

        det_w, det_m, det_c, det_l, det_oks = jax.vmap(_update_pair)(z, mask)
        n_x = self.transition_matrix.shape[0]
        all_w = jnp.concatenate((miss_w, det_w.reshape((-1,))), axis=0)
        all_m = jnp.concatenate((pred_m, det_m.reshape((-1, n_x))), axis=0)
        all_c = jnp.concatenate((pred_c, det_c.reshape((-1, n_x, n_x))), axis=0)
        all_l = jnp.concatenate((pred_l, det_l.reshape((-1,))), axis=0)

        # 4. Fixed-capacity pruning and merging.
        pruned_w, pruned_m, pruned_c, pruned_l = _prune_and_merge_gm(
            all_w,
            all_m,
            all_c,
            all_l,
            self.max_components,
            self.truncation_threshold,
            self.merge_threshold,
        )
        cardinality = jnp.sum(pruned_w)
        ok = state.successful & jnp.all(det_oks) & jnp.all(jnp.isfinite(pruned_m))
        return GMPhdState(
            weights=pruned_w,
            means=pruned_m,
            covariances=pruned_c,
            labels=pruned_l,
            next_label=next_label,
            estimated_cardinality=cardinality,
            successful=ok,
            plan_id=self.plan_id,
        )

    @checked
    def extract_targets(
        self,
        state: GMPhdState,
        /,
        *,
        previous_extraction: GMPhdExtraction | None = None,
        gate_distance: float = 10.0,
    ) -> GMPhdExtraction:
        """Extract confirmed targets above ``extraction_threshold`` with Hungarian IDs."""
        valid = state.weights >= jnp.asarray(self.extraction_threshold, dtype=jnp.float64)
        labels = jnp.where(valid, state.labels, jnp.asarray(-1, dtype=jnp.int32))
        if previous_extraction is not None:
            labels, _, _ = label_tracks_hungarian(
                previous_extraction.means,
                previous_extraction.valid_mask,
                previous_extraction.labels,
                state.means,
                valid,
                gate_distance=gate_distance,
                next_label=state.next_label,
            )
        return GMPhdExtraction(
            valid_mask=valid,
            means=state.means,
            covariances=state.covariances,
            weights=state.weights,
            labels=labels,
            target_count=jnp.sum(valid, dtype=jnp.int32),
        )


__all__ = [
    "GMPhdExtraction",
    "GMPhdState",
    "GaussianMixturePHDPlan",
    "IMMFilterPlan",
    "IMMFilterResult",
    "IMMFilterState",
    "IMM_STATE_DIM",
    "JPDAAssociationMethod",
    "JPDAStepResult",
    "JPDATrackerPlan",
    "JPDATrackerState",
    "KinematicModeSpec",
    "KinematicModelKind",
    "label_tracks_hungarian",
]
