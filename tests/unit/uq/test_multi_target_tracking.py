#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Scientific unit tests for IMM, JPDA, and GM-PHD Bayesian multi-target tracking."""

from __future__ import annotations

import itertools
import math

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from phydrax.uq import (
    GaussianMixturePHDPlan,
    IMM_STATE_DIM,
    IMMFilterPlan,
    JPDATrackerPlan,
    KinematicModeSpec,
    label_tracks_hungarian,
)


def _cv_4d_system(
    dt: float, q_std: float, r_std: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    q = (q_std**2) * np.array(
        [
            [0.25 * dt**4, 0.0, 0.5 * dt**3, 0.0],
            [0.0, 0.25 * dt**4, 0.0, 0.5 * dt**3],
            [0.5 * dt**3, 0.0, dt**2, 0.0],
            [0.0, 0.5 * dt**3, 0.0, dt**2],
        ],
        dtype=np.float64,
    )
    h = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    r = (r_std**2) * np.eye(2, dtype=np.float64)
    return f, q, h, r


def test_imm_mode_switching_cv_ctrv_cv_and_three_mode() -> None:
    dt = 0.5
    # Generate ground-truth trajectory: CV (steps 0..19) -> CTRV turn (20..44) -> CV (45..64).
    px, py, vx, vy = 0.0, 0.0, 15.0, 0.0
    truth = []
    for step in range(65):
        omega = 0.25 if 20 <= step < 45 else 0.0
        if abs(omega) > 0.0:
            w_dt = omega * dt
            s = math.sin(w_dt) / omega
            c = (1.0 - math.cos(w_dt)) / omega
            px, py = px + s * vx - c * vy, py + c * vx + s * vy
            vx, vy = (
                math.cos(w_dt) * vx - math.sin(w_dt) * vy,
                math.sin(w_dt) * vx + math.cos(w_dt) * vy,
            )
        else:
            px, py = px + vx * dt, py + vy * dt
        truth.append([px, py])
    truth_arr = np.asarray(truth, dtype=np.float64)
    r_std = 0.4
    noise = r_std * np.asarray(jr.normal(jr.key(19), truth_arr.shape, dtype=jnp.float64))
    meas = jnp.asarray(truth_arr + noise, dtype=jnp.float64)

    imm = IMMFilterPlan(
        models=(
            KinematicModeSpec("cv", process_noise_std=0.05),
            KinematicModeSpec("ctrv", process_noise_std=0.25, turn_rate_noise_std=0.15),
        ),
        transition_matrix=[[0.94, 0.06], [0.06, 0.94]],
        observation_covariance=(r_std**2) * np.eye(2),
    )
    init_mean = jnp.asarray([0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    init_cov = jnp.diag(
        jnp.asarray([1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 0.2], dtype=jnp.float64)
    )
    state0 = imm.initialize(init_mean, init_cov)
    res = eqx.filter_jit(imm.filter)(state0, meas, dt)
    assert bool(res.successful)

    est_pos = np.asarray(res.combined_means[:, :2])
    rmse = float(np.sqrt(np.mean(np.sum((est_pos - truth_arr) ** 2, axis=-1))))
    assert rmse < 1.2

    probs = np.asarray(res.mode_probabilities)
    # CV probability dominates in initial & final straight legs; CTRV dominates mid-turn!
    assert float(np.mean(probs[5:18, 0])) > 0.65
    assert float(np.mean(probs[26:44, 1])) > 0.65
    assert float(np.mean(probs[52:64, 0])) > 0.65

    # 3-mode (CV, CA, CTRV) IMM smoke.
    imm3 = IMMFilterPlan(
        models=(
            KinematicModeSpec("cv", process_noise_std=0.1),
            KinematicModeSpec("ca", process_noise_std=0.3),
            KinematicModeSpec("ctrv", process_noise_std=0.25, turn_rate_noise_std=0.15),
        ),
        observation_covariance=(r_std**2) * np.eye(2),
    )
    res3 = imm3.filter(imm3.initialize(init_mean, init_cov), meas[:15], dt)
    assert bool(res3.successful)
    assert res3.mode_probabilities.shape == (15, 3)
    assert IMM_STATE_DIM == 7


def _brute_force_jpda_marginals(ratios: np.ndarray, miss: np.ndarray) -> np.ndarray:
    """Independent reference enumeration over all feasible 1-to-1 JPDA events."""
    n_t, n_m = ratios.shape
    weights = np.zeros((n_t, n_m + 1), dtype=np.float64)
    total = 0.0
    for assignment in itertools.product(range(n_m + 1), repeat=n_t):
        used = [m for m in assignment if m > 0]
        if len(used) != len(set(used)):
            continue
        w = 1.0
        for t, m in enumerate(assignment):
            w *= miss[t] if m == 0 else ratios[t, m - 1]
        total += w
        for t, m in enumerate(assignment):
            weights[t, m] += w
    return weights / total


def test_jpda_exact_oracle_bp_parity_and_crossing_targets() -> None:
    dt = 0.5
    f, q, h, r = _cv_4d_system(dt, q_std=0.15, r_std=0.3)
    p_d = 0.9
    lam_c = 1.0e-3
    jpda_exact = JPDATrackerPlan(
        transition_matrix=f,
        process_covariance=q,
        observation_matrix=h,
        observation_covariance=r,
        detection_probability=p_d,
        clutter_rate=lam_c,
        gate_threshold_sq=25.0,
        association_method="exact",
    )
    jpda_bp = JPDATrackerPlan(
        transition_matrix=f,
        process_covariance=q,
        observation_matrix=h,
        observation_covariance=r,
        detection_probability=p_d,
        clutter_rate=lam_c,
        gate_threshold_sq=25.0,
        association_method="bp",
        bp_iterations=40,
    )

    # Verify exact JPDA marginals against brute-force joint-event oracle on ambiguous overlap!
    means0 = np.array([[0.0, 0.0, 2.0, 0.5], [0.0, 1.0, 2.0, -0.5]], dtype=np.float64)
    covs0 = np.stack([0.5 * np.eye(4), 0.5 * np.eye(4)], axis=0)
    state0 = jpda_exact.initialize(means0, covs0)
    z_amb = np.array([[1.0, 0.35], [1.1, 0.65], [1.5, 0.5]], dtype=np.float64)
    step_ex = jpda_exact.step(state0, z_amb)
    step_bp = jpda_bp.step(jpda_bp.initialize(means0, covs0), z_amb)
    assert bool(step_ex.successful) and bool(step_bp.successful)

    # Independent reference likelihood ratios.
    pred_m = (f @ means0.T).T
    pred_p = f @ covs0[0] @ f.T + q
    s_mat = h @ pred_p @ h.T + r
    s_inv = np.linalg.inv(s_mat)
    norm_c = 1.0 / (2.0 * math.pi * math.sqrt(float(np.linalg.det(s_mat))))
    ratios_ref = np.zeros((2, 3), dtype=np.float64)
    for t_i in range(2):
        for m_i in range(3):
            v = z_amb[m_i] - h @ pred_m[t_i]
            d2 = float(v @ s_inv @ v)
            ratios_ref[t_i, m_i] = (
                (p_d / lam_c) * norm_c * math.exp(-0.5 * d2) if d2 <= 25.0 else 0.0
            )
    beta_ref = _brute_force_jpda_marginals(ratios_ref, np.array([1.0 - p_d, 1.0 - p_d]))
    np.testing.assert_allclose(
        np.asarray(step_ex.association_probabilities), beta_ref, atol=1.0e-12
    )
    np.testing.assert_allclose(
        np.asarray(step_bp.association_probabilities), beta_ref, atol=2.0e-2
    )

    # Crossing-target scenario with clutter and a missed detection (P_D < 1).
    t1 = np.array([-10.0, -5.0, 4.0, 2.0], dtype=np.float64)
    t2 = np.array([-10.0, 5.0, 4.0, -2.0], dtype=np.float64)
    st = jpda_exact.initialize(np.stack([t1, t2]), np.stack([0.2 * np.eye(4)] * 2))
    step_jit = eqx.filter_jit(jpda_exact.step)
    rng = np.random.default_rng(42)
    for k in range(12):
        t1 = f @ t1
        t2 = f @ t2
        meas_list = []
        if k != 5:  # deliberate missed detection on target 1 at crossing step!
            meas_list.append(t1[:2] + rng.normal(0.0, 0.25, size=2))
        meas_list.append(t2[:2] + rng.normal(0.0, 0.25, size=2))
        # Add 2 false-alarm clutter points.
        meas_list.append(rng.uniform(-15.0, 25.0, size=2))
        meas_list.append(rng.uniform(-15.0, 25.0, size=2))
        pad_m = np.zeros((5, 2), dtype=np.float64)
        pad_mask = np.zeros((5,), dtype=np.bool_)
        pad_m[: len(meas_list)] = np.asarray(meas_list)
        pad_mask[: len(meas_list)] = True
        st = step_jit(st, pad_m, measurement_mask=pad_mask).state
        assert bool(st.successful)

    # Both crossing targets remain cleanly tracked without track swap!
    assert float(np.linalg.norm(np.asarray(st.means[0, :2]) - t1[:2])) < 1.5
    assert float(np.linalg.norm(np.asarray(st.means[1, :2]) - t2[:2])) < 1.5


def test_gm_phd_cardinality_and_hungarian_track_labeling() -> None:
    dt = 0.5
    f, q, h, r = _cv_4d_system(dt, q_std=0.1, r_std=0.35)
    birth_means = np.array(
        [[-10.0, -5.0, 2.0, 0.0], [-10.0, 6.0, 2.0, 0.0]], dtype=np.float64
    )
    birth_covs = np.stack([np.diag([2.0, 2.0, 1.0, 1.0])] * 2, axis=0)
    phd = GaussianMixturePHDPlan(
        transition_matrix=f,
        process_covariance=q,
        observation_matrix=h,
        observation_covariance=r,
        birth_weights=[0.2, 0.2],
        birth_means=birth_means,
        birth_covariances=birth_covs,
        survival_probability=0.99,
        detection_probability=0.92,
        clutter_intensity=5.0e-4,
        max_components=24,
        truncation_threshold=1.0e-4,
        merge_threshold=4.0,
        extraction_threshold=0.5,
    )
    state = phd.empty_state()
    step_jit = eqx.filter_jit(phd.step)
    x1 = np.array([-10.0, -5.0, 2.0, 0.0], dtype=np.float64)
    x2 = np.array([-10.0, 6.0, 2.0, 0.0], dtype=np.float64)
    rng = np.random.default_rng(7)
    prev_ext = None
    label_history: list[set[int]] = []

    for k in range(10):
        x1 = f @ x1
        x2 = f @ x2
        meas_list = [x1[:2] + rng.normal(0.0, 0.25, size=2)]
        if k != 6:  # missed detection on target 2 at step 6
            meas_list.append(x2[:2] + rng.normal(0.0, 0.25, size=2))
        meas_list.append(np.array([25.0 + k, -20.0]))  # clutter
        pad_m = np.zeros((4, 2), dtype=np.float64)
        pad_mask = np.zeros((4,), dtype=np.bool_)
        pad_m[: len(meas_list)] = np.asarray(meas_list)
        pad_mask[: len(meas_list)] = True
        state = step_jit(state, pad_m, measurement_mask=pad_mask)
        assert bool(state.successful)
        ext = phd.extract_targets(state, previous_extraction=prev_ext, gate_distance=5.0)
        if int(ext.target_count) == 2:
            active_labels = set(
                int(lbl) for lbl in np.asarray(ext.labels)[np.asarray(ext.valid_mask)]
            )
            label_history.append(active_labels)
        prev_ext = ext

    # Cardinality converges accurately to 2 targets despite clutter and missed detection.
    assert abs(float(state.estimated_cardinality) - 2.0) < 0.45
    assert prev_ext is not None and int(prev_ext.target_count) == 2
    # Persistent Hungarian labels remain consistent across confirmed frames.
    assert len(label_history) >= 5
    assert label_history[-1] == label_history[-2]

    # Direct Hungarian labeling unit check (swapped order retains original IDs + new birth).
    prev_m = jnp.asarray([[0.0, 0.0], [10.0, 0.0], [0.0, 0.0]], dtype=jnp.float64)
    prev_v = jnp.asarray([True, True, False], dtype=jnp.bool_)
    prev_l = jnp.asarray([101, 202, -1], dtype=jnp.int32)
    curr_m = jnp.asarray([[10.1, 0.1], [0.2, -0.1], [30.0, 30.0]], dtype=jnp.float64)
    curr_v = jnp.asarray([True, True, True], dtype=jnp.bool_)
    new_l, nxt_id, valid_assign = label_tracks_hungarian(
        prev_m, prev_v, prev_l, curr_m, curr_v, gate_distance=3.0, next_label=300
    )
    assert bool(valid_assign)
    assert list(np.asarray(new_l)) == [202, 101, 300]
    assert int(nxt_id) == 301
