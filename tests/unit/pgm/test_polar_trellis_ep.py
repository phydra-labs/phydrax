import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _brute_force_polar_ml(spec: phx.pgm.PolarCodeSpec, llrs: np.ndarray) -> np.ndarray:
    k_payload = spec.payload_bits
    best_score = -np.inf
    best_msg = np.zeros((k_payload,), dtype=np.int32)
    for idx in range(1 << k_payload):
        msg = np.asarray([(idx >> b) & 1 for b in range(k_payload)], dtype=np.int32)
        cw = np.asarray(phx.pgm.polar_encode(spec, msg), dtype=np.int32)
        score = float(np.sum((1.0 - 2.0 * cw) * llrs))
        if score > best_score:
            best_score = score
            best_msg = msg
    return best_msg


def _brute_force_trellis_app_and_ml(
    spec: phx.pgm.BinaryTrellisSpec, channel_llrs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    t_len = channel_llrs.shape[0]
    ns = np.asarray(spec.next_state, dtype=np.int32)
    ob = np.asarray(spec.output_bits, dtype=np.int32)
    scores: list[float] = []
    seqs: list[np.ndarray] = []
    for mask in range(1 << t_len):
        u = np.asarray([(mask >> t) & 1 for t in range(t_len)], dtype=np.int32)
        state = 0
        total = 0.0
        for t in range(t_len):
            c = ob[state, u[t]]
            total += 0.5 * float(np.sum((1.0 - 2.0 * c) * channel_llrs[t]))
            state = int(ns[state, u[t]])
        if (not spec.terminated) or state == 0:
            scores.append(total)
            seqs.append(u)
    score_arr = np.asarray(scores, dtype=np.float64)
    seq_arr = np.asarray(seqs, dtype=np.int32)
    max_s = float(np.max(score_arr))
    probs = np.exp(score_arr - max_s)
    probs /= np.sum(probs)
    app_llrs = np.zeros((t_len,), dtype=np.float64)
    for t in range(t_len):
        p0 = float(np.sum(probs[seq_arr[:, t] == 0]))
        p1 = float(np.sum(probs[seq_arr[:, t] == 1]))
        if p1 == 0.0:
            app_llrs[t] = np.inf
        elif p0 == 0.0:
            app_llrs[t] = -np.inf
        else:
            app_llrs[t] = np.log(p0 / p1)
    best_idx = int(np.argmax(score_arr))
    return app_llrs, seq_arr[best_idx], float(score_arr[best_idx])


def test_polar_bp_fast_ssc_and_crc_scl_correctness_and_fusion_parity() -> None:
    spec8 = phx.pgm.polar_code_from_bhattacharyya(8, 4, design_snr_db=2.0)
    spec_rm = phx.pgm.polar_code_from_reed_muller(16, 5)
    assert spec_rm.payload_bits == 5

    msg = jnp.asarray([1, 0, 1, 1], dtype=jnp.int32)
    cw = phx.pgm.polar_encode(spec8, msg)
    # Polar transform is its own GF(2) inverse
    assert jnp.array_equal(
        phx.pgm.polar_transform(cw, spec8.stage_count)[spec8.info_indices], msg
    )

    # Noisy received LLRs (mild noise)
    rng = np.random.default_rng(7)
    rx = jnp.asarray((1.0 - 2.0 * np.asarray(cw)) * 3.0 + rng.normal(0.0, 0.8, size=8))
    ml_msg = _brute_force_polar_ml(spec8, np.asarray(rx))

    bp_plan = phx.pgm.PolarBeliefPropagationPlan(spec8, max_iterations=25, rule="exact")
    ssc_fused = phx.pgm.FastSSCPolarPlan(spec8, fuse_special_nodes=True)
    ssc_naive = phx.pgm.FastSSCPolarPlan(spec8, fuse_special_nodes=False)
    scl_fused = phx.pgm.CRCSCLPolarPlan(spec8, list_size=8, fuse_special_nodes=True)
    scl_naive = phx.pgm.CRCSCLPolarPlan(spec8, list_size=8, fuse_special_nodes=False)

    # Verify subtree fusion actually compressed the op list
    assert ssc_fused.compiled_ops.num_ops < ssc_naive.compiled_ops.num_ops
    assert (
        ssc_fused.compiled_ops.r0_count
        + ssc_fused.compiled_ops.r1_count
        + ssc_fused.compiled_ops.rep_count
        + ssc_fused.compiled_ops.spc_count
    ) >= 1

    res_bp = bp_plan.decode(rx)
    res_ssc_f = ssc_fused.decode(rx)
    res_ssc_n = ssc_naive.decode(rx)
    res_scl_f = scl_fused.decode(rx)
    res_scl_n = scl_naive.decode(rx)

    assert bool(res_bp.valid) and bool(res_ssc_f.valid) and bool(res_scl_f.valid)
    assert jnp.array_equal(res_bp.payload_bits, jnp.asarray(ml_msg, dtype=jnp.int32))
    assert jnp.array_equal(res_ssc_f.payload_bits, res_ssc_n.payload_bits)
    assert jnp.array_equal(res_scl_f.payload_bits, res_scl_n.payload_bits)
    assert jnp.array_equal(res_scl_f.payload_bits, jnp.asarray(ml_msg, dtype=jnp.int32))

    # CRC-SCL recovers a corrupted N=16 codeword where SC (L=1) fails
    crc_spec = phx.pgm.polar_code_from_bhattacharyya(
        16, 6, design_snr_db=1.5, crc_polynomial=(1, 0, 1, 1)
    )
    payload16 = jnp.asarray([1, 1, 0, 1, 0, 1], dtype=jnp.int32)
    cw16 = phx.pgm.polar_encode(crc_spec, payload16)
    sc16 = phx.pgm.FastSSCPolarPlan(crc_spec, fuse_special_nodes=True)
    scl16 = phx.pgm.CRCSCLPolarPlan(crc_spec, list_size=8, fuse_special_nodes=True)
    # Find a noise realization where SC fails and CRC-SCL succeeds
    recovered_when_sc_failed = False
    for seed in range(60):
        noise = np.random.default_rng(100 + seed).normal(0.0, 1.35, size=16)
        rx16 = jnp.asarray(
            (1.0 - 2.0 * np.asarray(cw16)) * 2.0 + noise, dtype=jnp.float64
        )
        out_sc = sc16.decode(rx16)
        out_scl = scl16.decode(rx16)
        if not bool(jnp.array_equal(out_sc.payload_bits, payload16)) and bool(
            jnp.array_equal(out_scl.payload_bits, payload16)
        ):
            assert bool(out_scl.crc_passed)
            recovered_when_sc_failed = True
            break
    assert recovered_when_sc_failed

    # Polar BP differentiability wrt channel LLRs (interior moderate-SNR regime)
    rx_smooth = jnp.asarray(
        [1.1, -0.7, 0.9, -1.2, 0.6, -0.8, 1.0, -0.5], dtype=jnp.float64
    )
    d_rx = jnp.linspace(-0.1, 0.1, 8, dtype=jnp.float64)
    bp_diff = phx.pgm.PolarBeliefPropagationPlan(spec8, max_iterations=6, rule="exact")

    def bp_obj(ch_in: jax.Array) -> jax.Array:
        out = bp_diff.decode(ch_in)
        assert out.info_llrs is not None
        return jnp.sum(out.info_llrs**2)

    _, jvp_val = jax.jvp(bp_obj, (rx_smooth,), (d_rx,))
    grad_val = jax.grad(bp_obj)(rx_smooth)
    fd_val = (bp_obj(rx_smooth + 1e-6 * d_rx) - bp_obj(rx_smooth - 1e-6 * d_rx)) / 2e-6
    assert float(jvp_val) == pytest.approx(float(fd_val), rel=1e-6, abs=1e-7)
    assert float(jnp.sum(grad_val * d_rx)) == pytest.approx(
        float(fd_val), rel=1e-6, abs=1e-7
    )


def test_polar_crc_matches_gf2_polynomial_remainder() -> None:
    spec = phx.pgm.PolarCodeSpec(
        jnp.asarray([True, True, False, False, False, False, False, False]),
        crc_polynomial=(1, 0, 1, 1),
    )
    payload = jnp.asarray([1, 0, 1], dtype=jnp.int32)
    # x^3 * (x^2 + 1) mod (x^3 + x + 1) = x^2.
    encoded = phx.pgm.polar_encode(spec, payload)
    unfolded = phx.pgm.polar_transform(encoded, spec.stage_count)
    np.testing.assert_array_equal(unfolded[spec.info_indices], [1, 0, 1, 1, 0, 0])


def test_trellis_bcjr_viterbi_exact_match_and_iterative_turbo() -> None:
    spec = phx.pgm.convolutional_trellis((0o7, 0o5), terminated=True)
    rng = np.random.default_rng(19)
    info = jnp.asarray([1, 0, 1, 1, 0, 1], dtype=jnp.int32)
    coded, final_state = phx.pgm.trellis_encode(spec, info, append_tail=True)
    assert int(final_state) == 0
    ch_llrs = jnp.asarray(
        (1.0 - 2.0 * np.asarray(coded)) * 1.6 + rng.normal(0.0, 0.7, size=coded.shape),
        dtype=jnp.float64,
    )

    expected_app, expected_ml, expected_metric = _brute_force_trellis_app_and_ml(
        spec, np.asarray(ch_llrs)
    )

    bcjr = phx.pgm.TrellisBCJRPlan(spec, mode="log-map")
    bcjr_res = bcjr.decode(ch_llrs)
    assert bool(bcjr_res.valid)
    # Information bits have finite exact APP LLRs; forced tail bits are +inf
    assert jnp.allclose(
        bcjr_res.posterior_llrs[:6], jnp.asarray(expected_app[:6]), atol=1e-10
    )
    assert jnp.all(jnp.isposinf(bcjr_res.posterior_llrs[6:]))

    viterbi = phx.pgm.TrellisViterbiPlan(spec)
    vit_res = viterbi.decode(ch_llrs)
    assert bool(vit_res.valid)
    assert jnp.array_equal(
        vit_res.decoded_bits, jnp.asarray(expected_ml, dtype=jnp.int32)
    )
    assert float(vit_res.path_metric) == pytest.approx(expected_metric, abs=1e-10)

    # Differentiability of BCJR over the finite information-bit posterior LLRs
    d_ch = jnp.ones_like(ch_llrs) * 0.05
    _, bcjr_jvp = jax.jvp(
        lambda x: jnp.sum(bcjr.decode(x).posterior_llrs[:6] ** 2), (ch_llrs,), (d_ch,)
    )
    fd = (
        jnp.sum(bcjr.decode(ch_llrs + 1e-6 * d_ch).posterior_llrs[:6] ** 2)
        - jnp.sum(bcjr.decode(ch_llrs - 1e-6 * d_ch).posterior_llrs[:6] ** 2)
    ) / 2e-6
    assert float(bcjr_jvp) == pytest.approx(float(fd), rel=1e-5, abs=1e-6)

    # Iterative Turbo decoding with RSC trellis
    rsc = phx.pgm.convolutional_trellis((0o7, 0o5), feedback=0o7, terminated=False)
    frame_len = 24
    perm = np.random.default_rng(3).permutation(frame_len).astype(np.int32)
    turbo = phx.pgm.IterativeTurboPlan(
        phx.pgm.TrellisBCJRPlan(rsc, mode="log-map"),
        phx.pgm.TrellisBCJRPlan(rsc, mode="log-map"),
        perm,
        num_iterations=6,
    )
    msg = jnp.asarray(
        np.random.default_rng(5).integers(0, 2, size=frame_len), dtype=jnp.int32
    )
    c1, _ = phx.pgm.trellis_encode(rsc, msg, append_tail=False)
    c2, _ = phx.pgm.trellis_encode(rsc, msg[perm], append_tail=False)
    noise_rng = np.random.default_rng(11)
    sys_llr = jnp.asarray(
        (1.0 - 2.0 * np.asarray(msg)) * 1.4 + noise_rng.normal(0.0, 0.8, frame_len)
    )
    p1_llr = jnp.asarray(
        (1.0 - 2.0 * np.asarray(c1[:, 1])) * 1.4 + noise_rng.normal(0.0, 0.8, frame_len)
    )
    p2_llr = jnp.asarray(
        (1.0 - 2.0 * np.asarray(c2[:, 1])) * 1.4 + noise_rng.normal(0.0, 0.8, frame_len)
    )
    turbo_res = turbo.decode(sys_llr, p1_llr, p2_llr)
    assert bool(turbo_res.valid)
    assert jnp.array_equal(turbo_res.hard_bits, msg)

    # Swapping each constituent's declared systematic and parity columns
    # leaves the Turbo posterior invariant.
    pfirst = phx.pgm.convolutional_trellis((0o5, 0o7), feedback=0o7, terminated=False)
    flipped = phx.pgm.TrellisBCJRPlan(pfirst, mode="log-map")
    reordered = phx.pgm.IterativeTurboPlan(flipped, flipped, perm, num_iterations=6)
    reordered_result = reordered.decode(sys_llr, p1_llr, p2_llr)
    np.testing.assert_allclose(reordered_result.posterior_llrs, turbo_res.posterior_llrs)


def test_trellis_empty_frames_have_unit_path_metric() -> None:
    spec = phx.pgm.convolutional_trellis((0o7, 0o5))
    frames = jnp.zeros((2, 0), dtype=jnp.int32)
    coded, states = jax.jit(phx.pgm.trellis_encode)(spec, frames)
    np.testing.assert_array_equal(states, [0, 0])
    observations = coded.astype(jnp.float64)
    bcjr = phx.pgm.TrellisBCJRPlan(spec).decode(observations)
    viterbi = phx.pgm.TrellisViterbiPlan(spec).decode(observations)
    assert bcjr.posterior_llrs.shape == viterbi.decoded_bits.shape == frames.shape
    np.testing.assert_array_equal(bcjr.valid & viterbi.valid, [True, True])
    np.testing.assert_array_equal(viterbi.path_metric, [0.0, 0.0])


def test_ep_and_mmse_pic_recovery_cavity_guard_and_ber_advantage() -> None:
    rng = np.random.default_rng(42)

    # 1. Exact recovery on noiseless complex QPSK MIMO
    qpsk = jnp.asarray(
        [1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=jnp.complex128
    ) / jnp.sqrt(2.0)
    h_mimo = jnp.asarray(
        (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) / np.sqrt(2.0),
        dtype=jnp.complex128,
    )
    x_true = qpsk[jnp.asarray([0, 2, 1, 3], dtype=jnp.int32)]
    y_clean = h_mimo @ x_true
    ep_plan = phx.pgm.ExpectationPropagationPlan(
        prior_kind="discrete", max_iterations=20, damping=0.4, tolerance=1e-7
    )
    ep_clean = ep_plan.solve(h_mimo, y_clean, 1e-4, support=qpsk)
    assert bool(ep_clean.valid)
    assert jnp.allclose(ep_clean.posterior_mean, x_true, atol=1e-2)

    # 2. Sparse Bernoulli-Gaussian recovery on compressed linear measurements (M=10, N=16, 3 nonzeros)
    h_cs = jnp.asarray(
        rng.normal(0.0, 1.0 / np.sqrt(10.0), size=(10, 16)), dtype=jnp.float64
    )
    x_sparse = (
        jnp.zeros((16,), dtype=jnp.float64)
        .at[jnp.asarray([2, 7, 13])]
        .set(jnp.asarray([1.8, -1.5, 2.1], dtype=jnp.float64))
    )
    y_cs = h_cs @ x_sparse
    ep_sparse = phx.pgm.ExpectationPropagationPlan(
        prior_kind="bernoulli-gaussian",
        max_iterations=35,
        damping=0.35,
        nonzero_prob=0.2,
        slab_variance=2.0,
    )
    res_sparse = ep_sparse.solve(h_cs, y_cs, 1e-4)
    assert bool(res_sparse.valid)
    assert float(jnp.linalg.norm(res_sparse.posterior_mean - x_sparse)) < 0.25

    # 3. Cavity / site positivity guard activates cleanly with zero NaNs under aggressive init
    h_ill = jnp.asarray(
        [
            [1.0, 0.999, 0.1, 0.0],
            [0.999, 1.0, 0.1, 0.0],
            [0.0, 0.0, 1.0, 0.999],
            [0.0, 0.0, 0.999, 1.0],
        ],
        dtype=jnp.float64,
    )
    bpsk = jnp.asarray([-1.0, 1.0], dtype=jnp.float64)
    y_ill = h_ill @ jnp.asarray([1.0, -1.0, 1.0, -1.0], dtype=jnp.float64) + 0.05
    ep_guard = phx.pgm.ExpectationPropagationPlan(
        prior_kind="discrete", max_iterations=15, damping=0.8, initial_precision=1e-4
    )
    res_guard = ep_guard.solve(
        h_ill,
        y_ill,
        0.1,
        support=bpsk,
        initial_site_precision=jnp.full((4,), 1e6, dtype=jnp.float64),
    )
    assert bool(res_guard.valid)
    assert jnp.all(jnp.isfinite(res_guard.posterior_mean))
    assert int(res_guard.cavity_guard_activations + res_guard.site_guard_activations) >= 1

    # 4. EP outperforms single-shot linear MMSE-PIC on noisy correlated BPSK MIMO
    n_trials = 40
    h_batch = jnp.asarray(
        rng.normal(0.0, 1.0 / np.sqrt(4.0), size=(n_trials, 4, 4)), dtype=jnp.float64
    )
    bits_true = jnp.asarray(rng.integers(0, 2, size=(n_trials, 4)), dtype=jnp.int32)
    x_batch = 1.0 - 2.0 * bits_true.astype(jnp.float64)
    noise_var = 0.18
    y_batch = jnp.matmul(h_batch, x_batch[..., None])[..., 0] + jnp.asarray(
        rng.normal(0.0, np.sqrt(noise_var), size=(n_trials, 4)), dtype=jnp.float64
    )
    mmse_res = phx.pgm.MMSEPICPlan(num_iterations=1).solve(
        h_batch, y_batch, noise_var, support=bpsk
    )
    ep_res = phx.pgm.ExpectationPropagationPlan(
        prior_kind="discrete", max_iterations=15, damping=0.35
    ).solve(h_batch, y_batch, noise_var, support=bpsk)
    assert bool(jnp.all(mmse_res.valid))
    assert bool(jnp.all(ep_res.valid))
    mmse_err = int(jnp.sum(jnp.sign(mmse_res.equalized_mean) != x_batch))
    ep_err = int(jnp.sum(jnp.sign(ep_res.posterior_mean) != x_batch))
    assert ep_err <= mmse_err


def test_discrete_detection_reports_impossible_prior() -> None:
    h = jnp.eye(1)
    y = jnp.zeros((1,))
    support = jnp.asarray([-1.0, 1.0])
    prior = jnp.asarray([[-jnp.inf, -jnp.inf]])
    for plan in (phx.pgm.ExpectationPropagationPlan(), phx.pgm.MMSEPICPlan()):
        result = plan.solve(h, y, 1.0, support=support, prior_log_weights=prior)
        assert not bool(result.valid)
        allowed = plan.solve(
            h, y, 1.0, support=support, prior_log_weights=prior.at[0, 1].set(0)
        )
        assert bool(allowed.valid)
        np.testing.assert_array_equal(allowed.symbol_probabilities, [[0.0, 1.0]])
