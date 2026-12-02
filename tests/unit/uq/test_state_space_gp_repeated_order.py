# Copyright © 2026 PHYDRA, Inc. All rights reserved.

import jax.numpy as jnp
import numpy as np

import phydrax as phx


def test_unsorted_repeated_times_keep_mask_and_noise_bound_to_original_rows() -> None:
    kernel = phx.kernels.Matern32Kernel(length_scale=0.6)
    train = jnp.asarray([0.8, 0.0, 0.8, 0.8, 0.4])
    query = jnp.asarray([0.9, 0.2, 0.9])
    mask = jnp.asarray([True, True, False, True, True])
    values = jnp.asarray([1.7, -0.5, 100.0, -0.1, 0.4])
    noise = jnp.asarray([0.05, 0.2, 0.001, 0.3, 0.12])
    design = phx.uq.StateSpaceGaussianProcessDesign(train, query, train_mask=mask)
    plan = phx.uq.compile_state_space_kernel(kernel, design, max_observations_per_time=3)

    result = phx.uq.fit_state_space_gaussian_process(plan, values, noise_scale=noise)

    active_train = train[mask, None]
    active_query = query[:, None]
    gram = np.asarray(kernel.matrix(active_train, active_train)) + np.diag(
        np.asarray(noise[mask]) ** 2
    )
    cross = np.asarray(kernel.matrix(active_query, active_train))
    prior = np.asarray(kernel.matrix(active_query, active_query))
    expected_mean = cross @ np.linalg.solve(gram, np.asarray(values[mask]))
    expected_variance = np.diag(prior - cross @ np.linalg.solve(gram, cross.T))
    assert bool(result.successful)
    np.testing.assert_allclose(result.posterior_mean, expected_mean, atol=2e-4)
    np.testing.assert_allclose(result.posterior_variance, expected_variance, atol=2e-4)
