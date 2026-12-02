#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.signal import (
    estimate_rkhs_spectrum,
    prepare_rkhs_spectral,
    PreparedRKHSSpectral,
    RKHSSpectralPlan,
    RKHSSpectralResult,
)


@pytest.mark.strict_jax
def test_rkhs_1d_sparse_delay_recovery_overlapping_atoms_and_reuse() -> None:
    n_obs = 64
    n_grid = 128
    n = np.arange(n_obs, dtype=np.float64)
    # Two tones, one off-grid and one closely spaced (2.3 Rayleigh bins apart).
    f1 = 10.35 / n_grid
    f2 = 15.0 / n_grid
    truth = (1.2 - 0.5j) * np.exp(1.0j * 2.0 * np.pi * f1 * n) + (-0.7 + 0.9j) * np.exp(
        1.0j * 2.0 * np.pi * f2 * n
    )

    plan = RKHSSpectralPlan(
        (n_obs,),
        grid_shape=(n_grid,),
        max_ranks=(3,),
        max_atoms=8,
        stopping_snr=0.0,
        relative_tolerance=1.0e-12,
    )
    prepared = prepare_rkhs_spectral(plan)
    assert isinstance(prepared, PreparedRKHSSpectral)

    # First and repeated calls with the same prepared artifact must be bitwise identical.
    run = jax.jit(lambda y: estimate_rkhs_spectrum(prepared, y, noise_variance=0.0))
    res1 = run(jnp.asarray(truth))
    res2 = run(jnp.asarray(truth))
    assert isinstance(res1, RKHSSpectralResult)
    assert bool(res1.successful)
    assert int(res1.active_atom_count) >= 2
    assert float(res1.relative_residual) < 1.0e-3
    np.testing.assert_allclose(res1.reconstructed, truth, atol=6.0e-3)
    np.testing.assert_array_equal(res1.reconstructed, res2.reconstructed)
    np.testing.assert_array_equal(res1.atom_indices, res2.atom_indices)


@pytest.mark.strict_jax
def test_rkhs_3d_separable_delay_vertical_horizontal_recovery() -> None:
    obs_shape = (16, 6, 6)
    grid_shape = (32, 12, 12)
    n0 = np.arange(obs_shape[0], dtype=np.float64)[:, None, None]
    n1 = np.arange(obs_shape[1], dtype=np.float64)[None, :, None]
    n2 = np.arange(obs_shape[2], dtype=np.float64)[None, None, :]

    truth = (1.0 + 0.4j) * np.exp(
        1.0j
        * 2.0
        * np.pi
        * (
            (5.2 / grid_shape[0]) * n0
            + (2.0 / grid_shape[1]) * n1
            + (9.0 / grid_shape[2]) * n2
        )
    ) + (-0.6 + 0.8j) * np.exp(
        1.0j
        * 2.0
        * np.pi
        * (
            (18.0 / grid_shape[0]) * n0
            + (7.1 / grid_shape[1]) * n1
            + (3.0 / grid_shape[2]) * n2
        )
    )

    plan = RKHSSpectralPlan(
        obs_shape,
        grid_shape=grid_shape,
        max_ranks=(3, 3, 3),
        max_atoms=6,
        stopping_snr=0.0,
        relative_tolerance=1.0e-12,
    )
    prepared = prepare_rkhs_spectral(plan)
    result = jax.jit(lambda y: estimate_rkhs_spectrum(prepared, y, noise_variance=0.0))(
        jnp.asarray(truth)
    )
    assert bool(result.successful)
    assert result.reconstructed.shape == obs_shape
    assert result.atom_indices.shape == (6, 3)
    assert result.atom_frequencies.shape == (6, 3)
    assert int(result.active_atom_count) >= 2
    assert float(result.relative_residual) < 2.0e-3
    np.testing.assert_allclose(result.reconstructed, truth, atol=5.0e-3)


@pytest.mark.strict_jax
def test_rkhs_noise_floor_estimation_and_zero_signal_early_stop() -> None:
    rng = np.random.default_rng(123)
    n_obs = 64
    n_grid = 256
    sigma2 = 0.04
    n = np.arange(n_obs, dtype=np.float64)
    clean = 2.0 * np.exp(1.0j * 2.0 * np.pi * (20.0 / n_grid) * n)
    noise = np.sqrt(sigma2 / 2.0) * (
        rng.standard_normal(n_obs) + 1.0j * rng.standard_normal(n_obs)
    )
    noisy = clean + noise

    plan = RKHSSpectralPlan(
        (n_obs,),
        grid_shape=(n_grid,),
        max_ranks=(2,),
        max_atoms=6,
        stopping_snr=4.0,
    )
    prepared = prepare_rkhs_spectral(plan)

    # Quiet-region mask on bins [128:256] (far from bin 20) estimates noise floor accurately.
    quiet = np.zeros(n_grid, dtype=bool)
    quiet[128:] = True
    res_quiet = estimate_rkhs_spectrum(prepared, jnp.asarray(noisy), quiet_mask=quiet)
    assert bool(res_quiet.successful)
    assert 0.3 * sigma2 <= float(res_quiet.noise_variance) <= 3.0 * sigma2
    # Denoising substantially improves MSE over raw noisy observations.
    raw_mse = float(np.mean(np.abs(noisy - clean) ** 2))
    est_mse = float(np.mean(np.abs(np.asarray(res_quiet.reconstructed) - clean) ** 2))
    assert est_mse < 0.35 * raw_mse

    # Default median noise-floor estimator also works cleanly without explicit quiet_mask.
    res_auto = estimate_rkhs_spectrum(prepared, jnp.asarray(noisy))
    assert bool(res_auto.successful)
    assert float(res_auto.noise_variance) > 0.0
    assert (
        float(np.mean(np.abs(np.asarray(res_auto.reconstructed) - clean) ** 2))
        < 0.4 * raw_mse
    )

    # Zero signal stops immediately with 0 active atoms and exact zero reconstruction.
    zero_res = estimate_rkhs_spectrum(prepared, jnp.zeros((n_obs,), dtype=jnp.complex128))
    assert bool(zero_res.successful)
    assert int(zero_res.active_atom_count) == 0
    assert not bool(jnp.any(zero_res.atom_active))
    np.testing.assert_array_equal(
        zero_res.reconstructed, np.zeros(n_obs, dtype=np.complex128)
    )


def test_rkhs_validation_rejects_invalid_shapes_and_types() -> None:
    with pytest.raises(ValueError, match="length 1, 2, or 3"):
        RKHSSpectralPlan((4, 4, 4, 4))
    with pytest.raises(ValueError, match="grid_shape"):
        RKHSSpectralPlan((8,), grid_shape=(4,))
    with pytest.raises(ValueError, match="bandwidths"):
        RKHSSpectralPlan((8,), bandwidths=(0.75,))
    plan = RKHSSpectralPlan((8,))
    with pytest.raises(ValueError, match="observations must have shape"):
        estimate_rkhs_spectrum(plan, jnp.zeros((4,), dtype=jnp.complex128))
    with pytest.raises(TypeError, match="PreparedRKHSSpectral"):
        # ty: ignore[invalid-argument-type]
        estimate_rkhs_spectrum("bad", jnp.zeros((8,), dtype=jnp.complex128))


@pytest.mark.strict_jax
def test_rkhs_does_not_count_atoms_with_zero_wiener_gain() -> None:
    prepared = prepare_rkhs_spectral(
        RKHSSpectralPlan((8,), max_atoms=2, stopping_snr=0.0)
    )
    observation = jnp.ones((8,), dtype=jnp.complex128)
    result = estimate_rkhs_spectrum(prepared, observation, noise_variance=10.0)
    assert bool(result.successful)
    assert int(result.active_atom_count) == 0
    np.testing.assert_allclose(result.relative_residual, 1.0)
