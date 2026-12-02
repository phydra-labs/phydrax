# Copyright © 2026 PHYDRA, Inc. All rights reserved.
"""Bounded square-root likelihood messages for marginalized backward simulation."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..linalg._dense_svd import economy_svd
from ..linalg._hermitian_spectral import HermitianSpectrum
from ._covariance import DiagonalCovariance
from ._gaussian_factor import gaussian_factor_from_covariance


class GaussianRows(NamedTuple):
    matrix: Array
    target: Array
    variance: Array


class SquareRootState(NamedTuple):
    mean: Array
    factor: Array
    log_density: Array
    valid: Array


def observation_rows(
    matrix: Array,
    offset: Array,
    noise: Array | DiagonalCovariance,
    value: Array,
    mask: Array,
    /,
) -> tuple[GaussianRows, Array]:
    active = mask.ravel()
    matrix = jnp.where(active[:, None], matrix, 0.0)
    target = jnp.where(active, value.ravel() - offset, 0.0)
    if isinstance(noise, DiagonalCovariance):
        variances = jnp.where(active, jnp.asarray(noise.variance).ravel(), 1.0)
        return GaussianRows(matrix, target, variances), jnp.all(
            jnp.isfinite(variances) & (variances >= 0.0)
        )
    restricted = jnp.where(active[:, None] & active[None, :], noise, 0.0) + jnp.diag(
        (~active).astype(matrix.dtype)
    )
    spectrum = HermitianSpectrum(restricted, tolerance=0.0)
    rotate = spectrum.eigenvectors.T
    return GaussianRows(
        rotate @ matrix, rotate @ target, spectrum.eigenvalues
    ), spectrum.valid & (spectrum.minimum_eigenvalue >= 0.0)


def append_rows(observation: GaussianRows, suffix: GaussianRows, /) -> GaussianRows:
    return GaussianRows(
        jnp.concatenate((observation.matrix, suffix.matrix)),
        jnp.concatenate((observation.target, suffix.target)),
        jnp.concatenate((observation.variance, suffix.variance)),
    )


def assimilate_rows(
    state: SquareRootState, rows: GaussianRows, /, *, reference_size: int = 0
) -> tuple[SquareRootState, tuple[Array, Array]]:
    """Condition on independent rows. A zero variance is an equality, not jitter.

    When reference coordinates precede the state, retain their covariances
    with the standardized innovations for likelihood compression.
    """

    def condition(
        prior: SquareRootState, row: GaussianRows
    ) -> tuple[SquareRootState, tuple[Array, Array]]:
        h, y, r = row
        projected = h @ prior.factor[reference_size:]
        variance = projected @ projected + r
        residual = y - h @ prior.mean[reference_size:]
        stochastic = variance > 0.0
        scale = jnp.sqrt(jnp.where(stochastic, variance, 1.0))
        direction = projected / scale
        cross = prior.factor @ direction
        z = residual / scale
        # The symmetric square root of I - wwᵀ, including the exact projector at r=0.
        factor = prior.factor - jnp.outer(cross, direction / (1.0 + jnp.sqrt(r) / scale))
        contribution = jnp.where(
            stochastic, -0.5 * (z * z + jnp.log(2.0 * jnp.pi) + 2.0 * jnp.log(scale)), 0.0
        )
        valid = (
            prior.valid
            & jnp.isfinite(variance)
            & (r >= 0.0)
            & jnp.isfinite(z)
            & (stochastic | ((variance == 0.0) & (residual == 0.0)))
        )
        return SquareRootState(
            prior.mean + cross * z, factor, prior.log_density + contribution, valid
        ), (cross[:reference_size], z)

    return jax.lax.scan(condition, state, rows)


def predicted_root(
    mean: Array, covariance: Array, matrix: Array, offset: Array, noise_root: Array, /
) -> SquareRootState:
    prior = gaussian_factor_from_covariance(covariance)
    root = jnp.concatenate((matrix @ prior.factor, noise_root), axis=1)
    return SquareRootState(
        matrix @ mean.ravel() + offset, root, jnp.zeros((), mean.dtype), prior.valid
    )


def pullback_message(
    rows: GaussianRows, matrix: Array, offset: Array, noise_root: Array, /
) -> tuple[GaussianRows, Array]:
    """Replace all suffix rows by at most d rows with the same likelihood up to scale.

    Under an auxiliary N(0,I) predecessor, whitened innovations are independent
    N(0,1). Only the left singular subspace of their cross covariance with the
    predecessor can change that predecessor's likelihood. The projected posterior
    root supplies the orthogonal rows' noise without subtracting nearly equal numbers.
    """
    d = matrix.shape[1]
    root = jnp.block(
        [
            [jnp.eye(d, dtype=matrix.dtype), jnp.zeros_like(noise_root)],
            [matrix, noise_root],
        ]
    )
    reference = SquareRootState(
        jnp.concatenate((jnp.zeros_like(offset), offset)),
        root,
        jnp.zeros((), matrix.dtype),
        jnp.asarray(True),
    )
    posterior, (cross, innovations) = assimilate_rows(reference, rows, reference_size=d)
    left, scales, right = economy_svd(cross)
    variance = jnp.sum((right @ posterior.factor[:d]) ** 2, axis=1)
    reduced = GaussianRows(scales[:, None] * right, left.T @ innovations, variance)
    return reduced, posterior.valid & jnp.all(jnp.isfinite(scales)) & jnp.all(
        jnp.isfinite(variance)
    )
