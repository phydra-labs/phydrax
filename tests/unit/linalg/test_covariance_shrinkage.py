#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.linalg import (
    CovarianceShrinkagePlan,
    CovarianceShrinkageResult,
    shrink_covariance,
    ShrinkageEstimatorKind,
)


def _reference_shrinkage(
    matrix: np.ndarray,
    sample_count: int,
    method: ShrinkageEstimatorKind,
    loading: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    n = matrix.shape[-1]
    t1 = float(np.real(np.trace(matrix)))
    t2 = float(np.sum(np.abs(matrix) ** 2))
    mu = t1 / n
    is_complex = np.iscomplexobj(matrix)
    if method == "diagonal-loading":
        rho = (
            0.0 if loading == 0.0 else float(np.clip(loading / (mu + loading), 0.0, 1.0))
        )
        return matrix + loading * np.eye(n, dtype=matrix.dtype), rho, mu
    denom = t2 - (t1 * t1) / n
    if denom <= 0.0:
        rho = 1.0 if t1 > 0.0 else 0.0
    elif method == "rblw":
        if is_complex:
            rho = (t1 * t1 - t2 / sample_count) / ((sample_count + 1.0) * denom)
        else:
            rho = (((sample_count - 2.0) / sample_count) * t2 + t1 * t1) / (
                (sample_count + 2.0) * denom
            )
        rho = float(np.clip(rho, 0.0, 1.0))
    else:
        if is_complex:
            rho = (t1 * t1 - t2 / n) / ((sample_count - 1.0 / n) * denom)
        else:
            rho = ((1.0 - 2.0 / n) * t2 + t1 * t1) / (
                (sample_count + 1.0 - 2.0 / n) * denom
            )
        rho = float(np.clip(rho, 0.0, 1.0))
    shrunk = (1.0 - rho) * matrix + (rho * mu + loading) * np.eye(n, dtype=matrix.dtype)
    return shrunk, rho, mu


@pytest.mark.strict_jax
@pytest.mark.parametrize("method", ("oas", "rblw", "diagonal-loading"))
@pytest.mark.parametrize("is_complex", (False, True), ids=("real", "complex"))
def test_covariance_shrinkage_matches_closed_form_reference(
    method: ShrinkageEstimatorKind, is_complex: bool
) -> None:
    rng = np.random.default_rng(17)
    dim, samples = 8, 5  # rank-deficient K < N
    if is_complex:
        raw = rng.standard_normal((dim, samples)) + 1.0j * rng.standard_normal(
            (dim, samples)
        )
        scm = (raw @ raw.conj().T) / samples
    else:
        raw = rng.standard_normal((dim, samples))
        scm = (raw @ raw.T) / samples
    loading = 0.25 if method == "diagonal-loading" else 0.0
    expected_cov, expected_rho, expected_mu = _reference_shrinkage(
        scm, samples, method, loading=loading
    )

    result = shrink_covariance(
        jnp.asarray(scm),
        samples,
        method=method,
        loading=loading,
        compute_cholesky=True,
    )
    assert isinstance(result, CovarianceShrinkageResult)
    assert bool(result.finite)
    assert bool(result.successful)
    np.testing.assert_allclose(
        result.shrunk_covariance, expected_cov, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        result.shrinkage_intensity, expected_rho, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        result.target_scale, expected_mu, rtol=1.0e-12, atol=1.0e-12
    )
    assert 0.0 <= float(result.shrinkage_intensity) <= 1.0
    assert result.cholesky_factor is not None
    reconstructed = result.cholesky_factor @ jnp.swapaxes(
        jnp.conj(result.cholesky_factor), -1, -2
    )
    np.testing.assert_allclose(
        reconstructed, result.shrunk_covariance, rtol=1.0e-11, atol=1.0e-11
    )

    # Verify native triangular whitening L^{-1} y without explicit inversion.
    rhs = jnp.asarray(raw[:, 0])
    whitened = result.whiten(rhs)
    assert int(whitened.status) == 0
    np.testing.assert_allclose(
        result.cholesky_factor @ whitened.value, rhs, rtol=1.0e-11, atol=1.0e-11
    )


@pytest.mark.strict_jax
def test_covariance_shrinkage_boundary_cases_k1_identity_zero_and_nonhermitian() -> None:
    # K = 1 rank-1 complex matrix: OAS shrinks fully to mu * I (PD), RBLW reports rho=0 (not PD).
    vec = jnp.asarray([1.0 + 0.5j, -0.5 + 1.0j, 0.25 - 0.75j], dtype=jnp.complex128)
    rank1 = vec[:, None] * jnp.conj(vec[None, :])
    oas_k1 = shrink_covariance(rank1, 1, method="oas", compute_cholesky=True)
    assert bool(oas_k1.successful)
    np.testing.assert_allclose(oas_k1.shrinkage_intensity, 1.0, atol=1.0e-12)
    np.testing.assert_allclose(
        oas_k1.shrunk_covariance,
        float(oas_k1.target_scale) * np.eye(3, dtype=np.complex128),
        atol=1.0e-12,
    )

    rblw_k1 = shrink_covariance(rank1, 1, method="rblw", compute_cholesky=False)
    assert bool(rblw_k1.finite)
    assert not bool(rblw_k1.successful)
    np.testing.assert_allclose(rblw_k1.shrinkage_intensity, 0.0, atol=1.0e-12)

    # Already scaled identity stays unchanged with rho = 1.0.
    iso = 2.5 * jnp.eye(4, dtype=jnp.float64)
    iso_res = shrink_covariance(iso, 10, method="oas")
    assert bool(iso_res.successful)
    np.testing.assert_allclose(iso_res.shrinkage_intensity, 1.0, atol=1.0e-12)
    np.testing.assert_allclose(iso_res.shrunk_covariance, iso, atol=1.0e-12)

    # Zero matrix is finite but unsuccessful (not PD) without silent repair.
    zero_mat = jnp.zeros((3, 3), dtype=jnp.float64)
    zero_res = shrink_covariance(zero_mat, 10, method="oas", compute_cholesky=True)
    assert bool(zero_res.finite)
    assert not bool(zero_res.successful)
    assert not bool(jnp.isfinite(zero_res.condition_number))

    # Non-Hermitian input is rejected via successful=False without silent symmetrization.
    non_herm = jnp.asarray([[2.0, 1.0], [0.0, 2.0]], dtype=jnp.float64)
    nh_res = shrink_covariance(non_herm, 10, method="oas")
    assert not bool(nh_res.successful)


@pytest.mark.strict_jax
def test_covariance_shrinkage_is_differentiable_and_supports_batches() -> None:
    plan = CovarianceShrinkagePlan(method="oas", compute_cholesky=True)
    base = jnp.asarray(
        [[2.0, 0.6, 0.2], [0.6, 1.5, 0.4], [0.2, 0.4, 1.2]], dtype=jnp.float64
    )

    def objective(matrix: jax.Array) -> jax.Array:
        sym = 0.5 * (matrix + matrix.T)
        res = plan.evaluate(sym, 6)
        assert res.cholesky_factor is not None
        return jnp.sum(jnp.diag(res.cholesky_factor) ** 2) + jnp.sum(
            res.shrunk_covariance**2
        )

    grad = jax.jit(jax.grad(objective))(base)
    assert bool(jnp.all(jnp.isfinite(grad)))

    eps = 1.0e-6
    direction = jnp.asarray(
        [[0.2, -0.1, 0.05], [-0.1, 0.3, -0.02], [0.05, -0.02, -0.15]], dtype=jnp.float64
    )
    fd = (objective(base + eps * direction) - objective(base - eps * direction)) / (
        2.0 * eps
    )
    np.testing.assert_allclose(jnp.sum(grad * direction), fd, rtol=1.0e-5, atol=1.0e-6)

    # Batched evaluation works cleanly under jit.
    batched = jnp.stack((base, 3.0 * base), axis=0)
    batch_res = jax.jit(lambda x: plan.evaluate(x, 6))(batched)
    assert batch_res.shrunk_covariance.shape == (2, 3, 3)
    assert batch_res.cholesky_factor is not None
    assert batch_res.cholesky_factor.shape == (2, 3, 3)
    assert bool(jnp.all(batch_res.successful))


@pytest.mark.strict_jax
@pytest.mark.parametrize("method", ("oas", "rblw"))
@pytest.mark.parametrize("is_complex", (False, True), ids=("real", "complex"))
def test_shrinkage_intensity_is_invariant_to_covariance_units(
    method: ShrinkageEstimatorKind,
    is_complex: bool,
) -> None:
    if is_complex:
        matrix = np.asarray([[4.0, 0.75 + 0.5j], [0.75 - 0.5j, 1.0]])
        covariance = jnp.asarray(matrix, dtype=jnp.complex64)
    else:
        matrix = np.asarray([[4.0, 0.75], [0.75, 1.0]])
        covariance = jnp.asarray(matrix, dtype=jnp.float32)
    scales = jnp.asarray([2.0**-70, 1.0, 2.0**70], dtype=jnp.float32)
    plan = CovarianceShrinkagePlan(method=method)
    scales = scales[:, None, None]
    result = jax.jit(lambda x: plan.evaluate(x, 32))(
        scales.astype(covariance.dtype) * covariance[None, :, :]
    )
    expected, rho, _ = _reference_shrinkage(matrix, 32, method)
    np.testing.assert_array_equal(result.successful, [True, True, True])
    np.testing.assert_allclose(result.shrinkage_intensity, rho, rtol=1.0e-6)
    np.testing.assert_allclose(
        result.shrunk_covariance / scales.astype(covariance.dtype),
        np.broadcast_to(expected, (3, 2, 2)),
        rtol=1.0e-6,
    )


@pytest.mark.strict_jax
def test_saturated_shrinkage_has_zero_derivative_near_sphericity() -> None:
    plan = CovarianceShrinkagePlan(method="oas")

    def intensity(correlation: jax.Array) -> jax.Array:
        covariance = jnp.eye(2, dtype=correlation.dtype)
        covariance = covariance.at[0, 1].set(correlation).at[1, 0].set(correlation)
        return plan.evaluate(covariance, 32).shrinkage_intensity

    rho, derivative = jax.jit(jax.value_and_grad(intensity))(
        jnp.asarray(1.0e-16, dtype=jnp.float32)
    )
    np.testing.assert_allclose(rho, 1.0)
    np.testing.assert_allclose(derivative, 0.0)


@pytest.mark.strict_jax
def test_covariance_shrinkage_rejects_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="method"):
        # ty: ignore[invalid-argument-type]
        CovarianceShrinkagePlan(method="invalid")
    with pytest.raises(ValueError, match="loading"):
        CovarianceShrinkagePlan(loading=-0.1)
    with pytest.raises(ValueError, match="sample_count"):
        shrink_covariance(jnp.eye(2, dtype=jnp.float64), 0)
    with pytest.raises(ValueError, match="square"):
        shrink_covariance(jnp.ones((2, 3), dtype=jnp.float64), 4)
    res_no_chol = shrink_covariance(
        jnp.eye(2, dtype=jnp.float64), 4, compute_cholesky=False
    )
    with pytest.raises(ValueError, match="compute_cholesky"):
        res_no_chol.whiten(jnp.ones((2,), dtype=jnp.float64))
