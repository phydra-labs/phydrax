#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Scientific unit tests for stochastic RF fading/clutter and differentiable discrete channels."""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy import special

from phydrax.stochastic import (
    BinaryErasureChannel,
    BinarySymmetricChannel,
    BinaryZChannel,
    ClusteredDelayLineChannel,
    DiscreteMemorylessChannel,
    exponential_correlation_matrix,
    FadingEnvelopeLaw,
    JakesDopplerProcess,
    KroneckerSpatialCorrelation,
    RadarClutterLaw,
    SwerlingRCSLaw,
    TappedDelayLineChannel,
)


def test_swerling_rcs_laws_moments_and_correlation() -> None:
    mean_rcs = 4.0
    for case in (0, 1, 2, 3, 4):
        law = SwerlingRCSLaw(case=case, mean_rcs=mean_rcs)
        draws = law.sample(jr.key(10 + case), (40000,))
        assert math.isclose(float(jnp.mean(draws)), law.theoretical_mean, rel_tol=0.04)
        if case == 0:
            assert float(jnp.var(draws)) == 0.0
            with pytest.raises(ValueError, match="deterministic"):
                law.log_pdf(draws[:4])
        else:
            assert math.isclose(
                float(jnp.var(draws)), law.theoretical_variance, rel_tol=0.06
            )
            lpdf = law.log_pdf(jnp.asarray([1.0, 4.0, -1.0], dtype=jnp.float64))
            assert bool(jnp.isfinite(lpdf[0])) and bool(jnp.isfinite(lpdf[1]))
            assert float(lpdf[2]) == -math.inf

    # Scan-to-scan (1, 3) are constant across pulses; pulse-to-pulse (2, 4) vary.
    s1 = SwerlingRCSLaw(case=1, mean_rcs=2.0).sample(jr.key(5), (16,), num_pulses=8)
    s2 = SwerlingRCSLaw(case=2, mean_rcs=2.0).sample(jr.key(5), (16,), num_pulses=8)
    assert float(jnp.max(jnp.abs(s1 - s1[:, :1]))) == 0.0
    assert float(jnp.mean(jnp.std(s2, axis=-1))) > 0.5


def test_radar_clutter_and_fading_envelope_laws() -> None:
    clutter_specs = [
        RadarClutterLaw(kind="rayleigh", scale_param=1.5),
        RadarClutterLaw(kind="weibull", shape_param=1.8, scale_param=2.0),
        RadarClutterLaw(kind="log-normal", location_param=0.2, scale_param=0.5),
        RadarClutterLaw(kind="k-distribution", shape_param=2.5, scale_param=3.0),
    ]
    for idx, law in enumerate(clutter_specs):
        amp = law.sample(jr.key(100 + idx), (60000,))
        pwr = amp * amp
        assert math.isclose(
            float(jnp.mean(amp)), law.theoretical_mean_amplitude, rel_tol=0.04
        )
        assert math.isclose(
            float(jnp.mean(pwr)), law.theoretical_mean_power, rel_tol=0.05
        )
        assert math.isclose(
            float(jnp.var(pwr)), law.theoretical_power_variance, rel_tol=0.10
        )
        z = law.sample_complex(jr.key(200 + idx), (1024,))
        assert jnp.issubdtype(z.dtype, jnp.complexfloating)
        assert bool(jnp.all(jnp.isfinite(z)))

    fading_specs = [
        FadingEnvelopeLaw(kind="rayleigh", mean_power=2.5),
        FadingEnvelopeLaw(kind="rician", mean_power=2.5, k_factor=5.0, los_phase_rad=0.4),
        FadingEnvelopeLaw(kind="nakagami-m", mean_power=2.5, nakagami_m=3.0),
    ]
    for idx, law in enumerate(fading_specs):
        env = law.sample_envelope(jr.key(300 + idx), (60000,))
        pwr = env * env
        assert math.isclose(
            float(jnp.mean(env)), law.theoretical_mean_amplitude, rel_tol=0.03
        )
        assert math.isclose(
            float(jnp.mean(pwr)), law.theoretical_mean_power, rel_tol=0.04
        )
        assert math.isclose(
            float(jnp.var(pwr)), law.theoretical_power_variance, rel_tol=0.08
        )


def test_jakes_autocorrelation_kronecker_tdl_and_cdl() -> None:
    # 1. Zheng-Xiao Jakes ensemble autocorrelation vs exact J_0(2 pi f_D tau).
    fd = 100.0
    jakes = JakesDopplerProcess(max_doppler_hz=fd, num_sinusoids=32, mean_power=1.0)
    lags = jnp.linspace(0.0, 0.012, 13, dtype=jnp.float64)
    paths = jakes.sample(jr.key(71), lags, batch_shape=(4096,))
    emp_acf = jnp.real(jnp.mean(paths[:, 0:1] * jnp.conj(paths), axis=0))
    theory_acf = jakes.theoretical_autocorrelation(lags)
    np.testing.assert_allclose(np.asarray(emp_acf), np.asarray(theory_acf), atol=0.05)

    # 2. Kronecker spatial correlation matches R_tx^T (x) R_rx.
    r_tx = exponential_correlation_matrix(3, 0.5 + 0.1j)
    r_rx = exponential_correlation_matrix(2, 0.4)
    kron = KroneckerSpatialCorrelation(r_tx, r_rx)
    assert bool(kron.successful)
    h_batch = kron.sample(jr.key(82), batch_shape=(12000,))
    # Vectorize columns (Fortran/vec order) or check RX marginal E[H H^H] = tr(R_tx) * R_rx.
    emp_rx = jnp.mean(h_batch @ jnp.swapaxes(jnp.conj(h_batch), -1, -2), axis=0)
    np.testing.assert_allclose(
        np.asarray(emp_rx), np.asarray(jnp.trace(r_tx) * r_rx), atol=0.08
    )

    # 3. TDL and CDL parametric channels.
    tdl = TappedDelayLineChannel(
        delays_s=[0.0, 1.0e-7, 3.0e-7],
        powers_linear=[0.6, 0.3, 0.1],
        k_factors=[4.0, 0.0, 0.0],
        max_doppler_hz=50.0,
    )
    taps = tdl.sample_taps(jr.key(91), jnp.linspace(0.0, 0.01, 8), batch_shape=(256,))
    assert taps.shape == (256, 3, 8)
    assert math.isclose(
        float(jnp.mean(jnp.sum(jnp.abs(taps) ** 2, axis=1))), 1.0, rel_tol=0.1
    )
    cfr = tdl.frequency_response(taps[:4], jnp.linspace(2.4e9, 2.42e9, 16))
    assert cfr.shape == (4, 16, 8) and bool(jnp.all(jnp.isfinite(cfr)))

    cdl = ClusteredDelayLineChannel(
        delays_s=[0.0, 2.0e-7],
        powers_linear=[0.7, 0.3],
        aod_azimuth_rad=[0.1, -0.4],
        aoa_azimuth_rad=[-0.2, 0.5],
        num_rays_per_cluster=6,
        max_doppler_hz=20.0,
    )
    tx_pos = jnp.asarray([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=jnp.float64)
    rx_pos = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64
    )
    h_cdl = cdl.sample_mimo_taps(jr.key(92), tx_pos, rx_pos, jnp.linspace(0.0, 0.005, 4))
    assert h_cdl.shape == (2, 3, 2, 4) and bool(jnp.all(jnp.isfinite(h_cdl)))


def test_differentiable_discrete_channels_statistics_and_ste_gradients() -> None:
    # 1. BSC empirical crossover rate, capacity, and straight-through gradients.
    bsc = BinarySymmetricChannel(0.15, temperature=0.4, straight_through=True)
    bits = jnp.zeros((20000,), dtype=jnp.float64)
    out_hard = bsc.sample(jr.key(1), bits)
    assert set(np.unique(np.asarray(out_hard)).tolist()).issubset({0.0, 1.0})
    assert math.isclose(float(jnp.mean(out_hard)), 0.15, abs_tol=0.015)
    expected_cap = 1.0 + 0.15 * math.log2(0.15) + 0.85 * math.log2(0.85)
    assert math.isclose(bsc.capacity_bits, expected_cap, rel_tol=1.0e-12)

    # Straight-through gradients agree with the relaxed Gumbel-Softmax gradients.
    key_g = jr.key(2)
    soft_x = jnp.asarray([0.2, 0.7, 0.4, 0.8], dtype=jnp.float64)
    grad_ste = jax.grad(lambda x: jnp.sum(bsc.sample(key_g, x, straight_through=True)))(
        soft_x
    )
    grad_soft = jax.grad(lambda x: jnp.sum(bsc.sample(key_g, x, straight_through=False)))(
        soft_x
    )
    np.testing.assert_allclose(np.asarray(grad_ste), np.asarray(grad_soft), atol=1.0e-12)
    assert float(jnp.linalg.norm(grad_ste)) > 0.0

    # 2. Binary Z-channel: 0 -> 0 deterministically, 1 -> 0 with probability p.
    z_ch = BinaryZChannel(0.2, temperature=0.4, straight_through=True)
    out_z0 = z_ch.sample(jr.key(3), jnp.zeros((4096,), dtype=jnp.float64))
    out_z1 = z_ch.sample(jr.key(4), jnp.ones((20000,), dtype=jnp.float64))
    assert float(jnp.max(out_z0)) == 0.0
    assert math.isclose(float(jnp.mean(out_z1)), 0.8, abs_tol=0.015)
    assert 0.5 < z_ch.capacity_bits < 1.0

    # 3. Binary Erasure Channel: exact erasure fraction & capacity 1 - e.
    bec = BinaryErasureChannel(0.25, temperature=0.4, straight_through=True)
    out_bec = bec.sample(jr.key(5), jnp.ones((20000,), dtype=jnp.float64))
    assert out_bec.shape == (20000, 3)
    assert float(jnp.mean(out_bec[:, 0])) == 0.0
    assert math.isclose(float(jnp.mean(out_bec[:, 1])), 0.75, abs_tol=0.015)
    assert math.isclose(float(jnp.mean(out_bec[:, 2])), 0.25, abs_tol=0.015)
    assert math.isclose(bec.capacity_bits, 0.75, rel_tol=1.0e-12)
    g_bec = jax.grad(lambda x: jnp.sum(bec.sample(jr.key(6), x)[..., 1]))(soft_x)
    assert bool(jnp.all(jnp.isfinite(g_bec))) and float(jnp.linalg.norm(g_bec)) > 0.0

    # 4. General DiscreteMemorylessChannel mutual information & STE gradient.
    w = jnp.asarray(
        [[0.8, 0.15, 0.05], [0.1, 0.7, 0.2], [0.05, 0.15, 0.8]], dtype=jnp.float64
    )
    dmc = DiscreteMemorylessChannel(w, temperature=0.5, straight_through=True)
    mi = float(
        dmc.mutual_information_bits(jnp.asarray([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]))
    )
    assert 0.5 < mi < math.log2(3.0)
    simplex = jnp.asarray([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3]], dtype=jnp.float64)
    g_dmc = jax.grad(
        lambda p: jnp.sum(dmc.sample(jr.key(8), p) * jnp.asarray([1.0, 2.0, 3.0]))
    )(simplex)
    assert bool(jnp.all(jnp.isfinite(g_dmc))) and float(jnp.linalg.norm(g_dmc)) > 0.0


@pytest.mark.strict_jax
def test_jakes_theoretical_autocorrelation_matches_bessel_value_and_derivative() -> None:
    fd = 10.0
    mean_power = 2.0
    process = JakesDopplerProcess(max_doppler_hz=fd, mean_power=mean_power)
    omega = 2.0 * math.pi * fd
    arguments = np.asarray([-1000.0, -70.0, 0.0, 1.0e-8, 0.99, 1.01, 10.0, 24.1, 200.0])
    lags = arguments / omega
    query = jnp.asarray(lags)
    value, derivative = jax.jit(
        lambda t: jax.jvp(process.theoretical_autocorrelation, (t,), (jnp.ones_like(t),))
    )(query)
    np.testing.assert_allclose(value, mean_power * special.j0(omega * lags), atol=1.0e-13)
    np.testing.assert_allclose(
        derivative, -mean_power * omega * special.j1(omega * lags), atol=1.0e-11
    )


def test_discrete_channel_rejects_invalid_indices_and_probability_mass() -> None:
    channel = DiscreteMemorylessChannel(np.eye(2))
    with pytest.raises(eqx.EquinoxRuntimeError, match="within the input alphabet"):
        channel.output_probabilities(jnp.asarray([-1, 2], dtype=jnp.int32))
    with pytest.raises(eqx.EquinoxRuntimeError, match="sum to one"):
        channel.output_probabilities(jnp.asarray([0.1, 0.2]))
    with pytest.raises(eqx.EquinoxRuntimeError, match="sum to one"):
        channel.mutual_information_bits(jnp.asarray([0.1, 0.2]))


@pytest.mark.strict_jax
def test_discrete_straight_through_jvp_preserves_support_and_relaxed_tangent() -> None:
    channel = BinaryZChannel(0.2)
    key = jr.key(1)
    # Even very high relaxation temperature cannot give weight to impossible events.
    impossible = channel.sample(
        key, jnp.zeros(()), temperature=1000.0, straight_through=False
    )
    np.testing.assert_equal(float(impossible), 0.0)
    bits = jnp.asarray([0.2, 0.7], dtype=jnp.float64)
    tangent = jnp.asarray([0.5, -0.25], dtype=jnp.float64)
    hard, hard_dot = jax.jvp(lambda x: channel.sample(key, x), (bits,), (tangent,))
    _, soft_dot = jax.jvp(
        lambda x: channel.sample(key, x, straight_through=False), (bits,), (tangent,)
    )
    np.testing.assert_array_equal(hard, np.round(hard))
    np.testing.assert_allclose(hard_dot, soft_dot, atol=1.0e-14)
