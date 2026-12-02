#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Scientific unit tests for differentiable SAR backprojection, NUFFT-PFA/ω-k, and PGA."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from phydrax.imaging.sar import (
    PhaseGradientAutofocusPlan,
    PolarFormatSARPlan,
    RangeMigrationSARPlan,
    regularized_sar_objective,
    SARAcquisitionContract,
    SARBackprojectionPlan,
    SARBackprojectionPolicy,
    SARImageAccumulator,
    SPEED_OF_LIGHT_MPS,
)


def _spotlight_geometry(
    *,
    num_pulses: int = 32,
    num_freqs: int = 32,
    image_shape: tuple[int, int] = (24, 24),
    pixel_spacing_m: tuple[float, float] = (0.25, 0.25),
    slant_range_m: float = 2000.0,
    center_freq_hz: float = 1.0e9,
    bandwidth_hz: float = 2.0e8,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    angles = jnp.linspace(-0.08, 0.08, num_pulses, dtype=jnp.float64)
    tx = jnp.stack(
        (
            slant_range_m * jnp.sin(angles),
            slant_range_m * jnp.cos(angles),
            jnp.zeros_like(angles),
        ),
        axis=-1,
    )
    freqs = jnp.linspace(
        center_freq_hz - 0.5 * bandwidth_hz,
        center_freq_hz + 0.5 * bandwidth_hz,
        num_freqs,
        dtype=jnp.float64,
    )
    ny, nx = image_shape
    dy, dx = pixel_spacing_m
    ys = (jnp.arange(ny, dtype=jnp.float64) - float(ny // 2)) * dy
    xs = (jnp.arange(nx, dtype=jnp.float64) - float(nx // 2)) * dx
    yy, xx = jnp.meshgrid(ys, xs, indexing="ij")
    pixels = jnp.stack((xx, yy, jnp.zeros_like(xx)), axis=-1)
    return tx, freqs, pixels


def test_sar_backprojection_direct_and_block_taylor_adjointness_and_psf() -> None:
    tx, freqs, pixels = _spotlight_geometry(
        num_pulses=24, num_freqs=24, image_shape=(16, 16), slant_range_m=1500.0
    )
    contract = SARAcquisitionContract(
        tx_positions=tx,
        frequencies_hz=freqs,
        pixel_coordinates=pixels,
        scene_center=jnp.zeros((3,), dtype=jnp.float64),
    )
    direct = SARBackprojectionPlan(
        contract, SARBackprojectionPolicy(route="direct-fp64", pulse_chunk_size=12)
    )
    taylor = SARBackprojectionPlan(
        contract,
        SARBackprojectionPolicy(
            route="block-taylor-two-leg", tile_shape=(4, 4), pulse_chunk_size=12
        ),
    )
    assert direct.evidence.admitted
    assert taylor.evidence.admitted
    assert taylor.evidence.radius_to_range_ratio <= 0.25

    # Exact adjointness <A x, y> == <x, A^H y> to < 1e-10 for both routes.
    k1, k2, k3, k4 = jr.split(jr.key(17), 4)
    x = jax.lax.complex(
        jr.normal(k1, contract.image_shape, dtype=jnp.float64),
        jr.normal(k2, contract.image_shape, dtype=jnp.float64),
    )
    y = jax.lax.complex(
        jr.normal(k3, contract.phase_history_shape, dtype=jnp.float64),
        jr.normal(k4, contract.phase_history_shape, dtype=jnp.float64),
    )
    for plan in (direct, taylor):
        ax = plan.forward(x)
        ahy = plan.adjoint(y)
        lhs = complex(jnp.vdot(ax, y))
        rhs = complex(jnp.vdot(x, ahy))
        assert abs(lhs - rhs) / max(abs(lhs), 1.0) < 1.0e-12

    # Point-target impulse response & phase coherence between direct and block-Taylor.
    target_img = (
        jnp.zeros(contract.image_shape, dtype=jnp.complex128)
        .at[10, 6]
        .set(1.5 * jnp.exp(1j * 0.4))
    )
    ph_direct = direct.forward(target_img)
    ph_taylor = taylor.forward(target_img)
    assert float(jnp.max(jnp.abs(ph_direct - ph_taylor))) < 1.0e-4

    recon_direct = direct.adjoint(ph_direct)
    recon_taylor = taylor.adjoint(ph_direct)
    peak_d = np.unravel_index(
        int(jnp.argmax(jnp.abs(recon_direct))), contract.image_shape
    )
    peak_t = np.unravel_index(
        int(jnp.argmax(jnp.abs(recon_taylor))), contract.image_shape
    )
    assert peak_d == (10, 6)
    assert peak_t == (10, 6)
    # Phase coherence at the peak matches injected scatterer phase 0.4 rad.
    assert abs(float(jnp.angle(recon_direct[10, 6])) - 0.4) < 1.0e-10

    # Rectangular aperture sinc sidelobe check (~ -13.26 dB) on an oversampled range cut.
    ny_cut = 128
    freqs_cut = jnp.linspace(1.0e9, 1.5e9, 32, dtype=jnp.float64)
    ys_cut = jnp.linspace(-4.0, 4.0, ny_cut, dtype=jnp.float64)
    pix_cut = jnp.stack(
        (jnp.zeros_like(ys_cut), ys_cut, jnp.zeros_like(ys_cut)), axis=-1
    )[:, None, :]
    contract_cut = SARAcquisitionContract(
        tx_positions=jnp.asarray([[0.0, 5000.0, 0.0]], dtype=jnp.float64),
        frequencies_hz=freqs_cut,
        pixel_coordinates=pix_cut,
        scene_center=jnp.zeros((3,), dtype=jnp.float64),
    )
    bp_cut = SARBackprojectionPlan(contract_cut)
    # Center scatterer at y = 0 produces flat phase history = 1 across frequencies.
    psf_cut = jnp.abs(bp_cut.adjoint(jnp.ones((1, 32), dtype=jnp.complex128))[:, 0])
    psf_db = 20.0 * np.log10(np.asarray(psf_cut) / float(jnp.max(psf_cut)) + 1.0e-15)
    # First sidelobe sits outside the mainlobe null (~c / (2 B) = 0.3 m).
    sidelobe_mask = np.abs(np.asarray(ys_cut)) > 0.35
    peak_sidelobe_db = float(np.max(psf_db[sidelobe_mask]))
    assert -14.0 <= peak_sidelobe_db <= -12.5


def test_block_taylor_remainder_admission_guard_and_accumulator() -> None:
    # Close range R_min = 2.0 m with 4 m wide tile -> D > R_min / 4 MUST be refused!
    tx, freqs, pixels = _spotlight_geometry(
        num_pulses=8,
        num_freqs=8,
        image_shape=(8, 8),
        pixel_spacing_m=(0.5, 0.5),
        slant_range_m=2.0,
    )
    contract = SARAcquisitionContract(
        tx_positions=tx,
        frequencies_hz=freqs,
        pixel_coordinates=pixels,
        scene_center=jnp.zeros((3,), dtype=jnp.float64),
    )
    with pytest.raises(ValueError, match="admission refused"):
        SARBackprojectionPlan(
            contract,
            SARBackprojectionPolicy(
                route="block-taylor-two-leg",
                tile_shape=(8, 8),
                admission_mode="error",
            ),
        )
    warn_plan = SARBackprojectionPlan(
        contract,
        SARBackprojectionPolicy(
            route="block-taylor-two-leg",
            tile_shape=(8, 8),
            admission_mode="warn",
        ),
    )
    assert not warn_plan.evidence.admitted
    assert warn_plan.evidence.radius_to_range_ratio > 0.25

    # Streaming SARImageAccumulator add/subtract/reset/snapshot coherence.
    acc = SARImageAccumulator.empty((4, 4), contract_id=contract.contract_id)
    delta1 = jnp.ones((4, 4), dtype=jnp.complex128) * (2.0 + 1.0j)
    delta2 = jnp.ones((4, 4), dtype=jnp.complex128) * (1.0 - 0.5j)
    acc = acc.add(delta1, 3).add(delta2, 2)
    assert int(acc.pulse_count) == 5
    np.testing.assert_allclose(
        np.asarray(acc.snapshot(normalize=True)),
        np.asarray((delta1 + delta2) / 5.0),
        atol=1.0e-12,
    )
    acc_sub = acc.subtract(delta2, 2)
    assert int(acc_sub.pulse_count) == 3
    np.testing.assert_allclose(
        np.asarray(acc_sub.snapshot()), np.asarray(delta1), atol=1.0e-12
    )
    acc_zero = acc_sub.reset()
    assert int(acc_zero.pulse_count) == 0
    assert float(jnp.max(jnp.abs(acc_zero.snapshot()))) == 0.0


def test_nufft_polar_format_and_range_migration_sar() -> None:
    # Choose spacing so normalized wavenumber |k| < pi (no aliasing).
    f0 = 1.0e9
    bw = 2.0e8
    dy, dx = 0.05, 0.05
    tx, freqs, pixels = _spotlight_geometry(
        num_pulses=24,
        num_freqs=24,
        image_shape=(20, 20),
        pixel_spacing_m=(dy, dx),
        slant_range_m=5000.0,
        center_freq_hz=f0,
        bandwidth_hz=bw,
    )
    pfa = PolarFormatSARPlan(
        tx_positions=tx,
        frequencies_hz=freqs,
        image_shape=(20, 20),
        pixel_spacing_m=(dy, dx),
        route="gridded",
        tolerance=1.0e-11,
    )
    k1, k2, k3, k4 = jr.split(jr.key(33), 4)
    x = jax.lax.complex(
        jr.normal(k1, pfa.image_shape, dtype=jnp.float64),
        jr.normal(k2, pfa.image_shape, dtype=jnp.float64),
    )
    y = jax.lax.complex(
        jr.normal(k3, pfa.phase_history_shape, dtype=jnp.float64),
        jr.normal(k4, pfa.phase_history_shape, dtype=jnp.float64),
    )
    lhs = complex(jnp.vdot(pfa.forward(x), y))
    rhs = complex(jnp.vdot(x, pfa.adjoint(y)))
    assert abs(lhs - rhs) / max(abs(lhs), 1.0) < 1.0e-10

    # Point target reconstruction with PFA matches direct backprojection peak.
    target = jnp.zeros(pfa.image_shape, dtype=jnp.complex128).at[13, 7].set(1.0 + 0.0j)
    ph_pfa = pfa.forward(target)
    img_pfa = pfa.adjoint(ph_pfa)
    assert np.unravel_index(int(jnp.argmax(jnp.abs(img_pfa))), pfa.image_shape) == (13, 7)

    # Differentiable compressed-sensing objective gradient check via PFA.
    loss_fn = regularized_sar_objective(pfa.forward, ph_pfa, sparsity_weight=1.0e-3)
    grad_img = jax.grad(lambda r: loss_fn(r.astype(jnp.complex128)))(
        jnp.zeros(pfa.image_shape, dtype=jnp.float64)
    )
    assert (
        bool(jnp.all(jnp.isfinite(grad_img))) and float(jnp.linalg.norm(grad_img)) > 0.0
    )

    # Range Migration (omega-k) SAR: adjointness + exact near-field spherical focusing!
    r0_wk = 4.0
    freqs_wk = jnp.linspace(1.0e9, 2.0e9, 32, dtype=jnp.float64)
    wk = RangeMigrationSARPlan(
        num_pulses=64,
        aperture_spacing_m=0.06,
        reference_range_m=r0_wk,
        frequencies_hz=freqs_wk,
        image_shape=(24, 24),
        pixel_spacing_m=(0.05, 0.05),
        route="gridded",
        tolerance=1.0e-11,
    )
    x_wk = jax.lax.complex(
        jr.normal(k1, wk.image_shape, dtype=jnp.float64),
        jr.normal(k2, wk.image_shape, dtype=jnp.float64),
    )
    y_wk = jax.lax.complex(
        jr.normal(k3, wk.phase_history_shape, dtype=jnp.float64),
        jr.normal(k4, wk.phase_history_shape, dtype=jnp.float64),
    )
    lhs_wk = complex(jnp.vdot(wk.forward(x_wk), y_wk))
    rhs_wk = complex(jnp.vdot(x_wk, wk.adjoint(y_wk)))
    assert abs(lhs_wk - rhs_wk) / max(abs(lhs_wk), 1.0) < 1.0e-10

    # Synthesize exact curved-wavefront stripmap phase history and focus with omega-k!
    pos = wk.aperture_positions()
    target_coord = wk.pixel_coordinates()[14, 9]
    two_way_r = 2.0 * jnp.linalg.norm(pos - target_coord[None, :], axis=-1)
    ph_stripmap = jnp.exp(
        -1j
        * (2.0 * np.pi / SPEED_OF_LIGHT_MPS)
        * (two_way_r[:, None] - 2.0 * r0_wk)
        * freqs_wk[None, :]
    )
    img_wk = wk.adjoint(ph_stripmap)
    peak_wk = np.unravel_index(int(jnp.argmax(jnp.abs(img_wk))), wk.image_shape)
    assert peak_wk == (14, 9)


def test_phase_gradient_autofocus_recovery_and_differentiability() -> None:
    n_rg, n_az = 32, 64
    key = jr.key(77)
    k1, k2, k3 = jr.split(key, 3)
    # Build sparse point-scatterer SAR scene with weak background clutter.
    true_img = 0.01 * jax.lax.complex(
        jr.normal(k1, (n_rg, n_az), dtype=jnp.float64),
        jr.normal(k2, (n_rg, n_az), dtype=jnp.float64),
    )
    rng_positions = [
        (4, 15, 4.0),
        (10, 42, 5.0),
        (18, 28, 4.5),
        (24, 51, 3.8),
        (28, 12, 4.2),
    ]
    for r_idx, a_idx, amp in rng_positions:
        true_img = true_img.at[r_idx, a_idx].add(amp * jnp.exp(1j * (0.3 * r_idx)))

    # Inject quadratic + cubic + bandlimited high-order random aperture phase error.
    u = jnp.linspace(-1.0, 1.0, n_az, dtype=jnp.float64)
    harmonics = jnp.arange(1, 7, dtype=jnp.float64)
    rand_weights = 0.25 * jr.normal(k3, (2, harmonics.shape[0]), dtype=jnp.float64)
    smooth_rand = jnp.sum(
        rand_weights[0, :, None] * jnp.cos(harmonics[:, None] * np.pi * u[None, :])
        + rand_weights[1, :, None] * jnp.sin(harmonics[:, None] * np.pi * u[None, :]),
        axis=0,
    )
    raw_err = 3.2 * (u**2) - 1.1 * (u**3) + smooth_rand
    # Detrend truth (constant + linear shift are unobservable in PGA).
    coords = jnp.arange(n_az, dtype=jnp.float64) - 0.5 * (n_az - 1)
    true_err = (
        raw_err
        - jnp.mean(raw_err)
        - (jnp.sum(coords * (raw_err - jnp.mean(raw_err))) / jnp.sum(coords**2)) * coords
    )

    aperture = jnp.fft.fftshift(jnp.fft.fft(true_img, axis=1), axes=1)
    defocused_ap = aperture * jnp.exp(1j * true_err)[None, :]
    defocused_img = jnp.fft.ifft(jnp.fft.ifftshift(defocused_ap, axes=1), axis=1)

    pga = PhaseGradientAutofocusPlan(
        max_iterations=12,
        convergence_rms_rad=1.0e-5,
        initial_window_fraction=0.7,
        window_decay=0.8,
        min_window_half_width=8,
        adaptive_window=True,
        adaptive_threshold_db=18.0,
    )
    res = jax.jit(pga.focus)(defocused_img)
    assert bool(res.finite)
    assert float(res.final_contrast) > float(res.initial_contrast)

    # Compare detrended recovered phase error against injected phase error (< 0.05 rad RMS!).
    residual = res.estimated_phase_error_rad - true_err
    residual = (
        residual
        - jnp.mean(residual)
        - (jnp.sum(coords * (residual - jnp.mean(residual))) / jnp.sum(coords**2))
        * coords
    )
    rms_rad = float(jnp.sqrt(jnp.mean(residual**2)))
    assert rms_rad < 0.05

    # Differentiable lax.scan gradient wrt defocused image intensity.
    grad_fn = jax.grad(
        lambda re: pga.focus(re + 1j * jnp.imag(defocused_img)).final_contrast
    )
    g = grad_fn(jnp.real(defocused_img))
    assert bool(jnp.all(jnp.isfinite(g)))
    assert float(jnp.linalg.norm(g)) > 0.0
    assert SPEED_OF_LIGHT_MPS > 2.99e8
