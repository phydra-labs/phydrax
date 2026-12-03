#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.linalg import HermitianPrecisionPolicy
from phydrax.metrix import (
    bures_wasserstein_fiber_gram,
    bures_wasserstein_geodesic_midpoint,
    bures_wasserstein_lyapunov,
    bures_wasserstein_squared_distance,
    bures_wasserstein_transport_map,
    bures_wasserstein_whitening_factor,
    BuresWassersteinSPDManifold,
    isometric_vec_to_sym,
    sym_to_isometric_vec,
)


def _spd_matrix(dimension: int, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=(dimension, dimension))
    matrix = factor @ factor.T + (0.75 + 0.1 * dimension) * np.eye(dimension)
    return jnp.asarray(0.5 * (matrix + matrix.T), dtype=jnp.float64)


def _spd_batch(batch_shape: tuple[int, ...], dimension: int, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    factors = rng.normal(size=(*batch_shape, dimension, dimension))
    eye = np.eye(dimension, dtype=np.float64)
    matrices = np.matmul(factors, np.swapaxes(factors, -1, -2)) + 0.8 * eye
    matrices = 0.5 * (matrices + np.swapaxes(matrices, -1, -2))
    return jnp.asarray(matrices, dtype=jnp.float64)


def _sym_matrix(dimension: int, seed: int, scale: float = 0.25) -> Array:
    rng = np.random.default_rng(seed)
    raw = scale * rng.normal(size=(dimension, dimension))
    return jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float64)


def _sym_batch(
    batch_shape: tuple[int, ...],
    dimension: int,
    seed: int,
    scale: float = 0.25,
) -> Array:
    rng = np.random.default_rng(seed)
    raw = scale * rng.normal(size=(*batch_shape, dimension, dimension))
    sym = 0.5 * (raw + np.swapaxes(raw, -1, -2))
    return jnp.asarray(sym, dtype=jnp.float64)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [1, 2, 3, 4], ids=["p1", "p2", "p3", "p4"])
def test_sym_isometric_vectorization_roundtrip_and_inner_product(
    dimension: int,
) -> None:
    left = _sym_matrix(dimension, seed=10 + dimension, scale=1.0)
    right = _sym_matrix(dimension, seed=20 + dimension, scale=1.0)

    vec_left = sym_to_isometric_vec(left)
    vec_right = sym_to_isometric_vec(right)
    expected_dim = dimension * (dimension + 1) // 2
    assert vec_left.shape == (expected_dim,)
    assert jnp.allclose(
        jnp.vdot(vec_left, vec_right),
        jnp.trace(left.T @ right),
        rtol=1e-13,
        atol=1e-13,
    )
    assert jnp.allclose(
        isometric_vec_to_sym(vec_left, dimension), left, rtol=1e-13, atol=1e-13
    )

    batched = _sym_batch((2, 3), dimension, seed=30 + dimension, scale=1.0)
    batched_vec = sym_to_isometric_vec(batched)
    assert batched_vec.shape == (2, 3, expected_dim)
    reconstructed = isometric_vec_to_sym(batched_vec, dimension)
    assert jnp.allclose(reconstructed, batched, rtol=1e-13, atol=1e-13)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3, 4], ids=["p2", "p3", "p4"])
def test_validate_manifold_unbatched_and_batched(dimension: int) -> None:
    manifold = BuresWassersteinSPDManifold(dimension)
    assert manifold.manifold_id == f"manifold:spd:{dimension}:bures-wasserstein"
    assert manifold.point_shape == (dimension, dimension)
    assert manifold.retraction_method == "bures-wasserstein-exponential"
    assert manifold.transport_method == "levi-civita-rk4"
    assert manifold.transport_is_isometric is True
    assert manifold.transport_is_parallel is True
    assert manifold.scalar_field == "real"

    point = _spd_matrix(dimension, seed=100 + dimension)
    ambient = jnp.asarray(
        np.random.default_rng(200 + dimension).normal(size=(dimension, dimension)) * 0.2,
        dtype=jnp.float64,
    )
    cotangent = jnp.asarray(
        np.random.default_rng(300 + dimension).normal(size=(dimension, dimension)) * 0.3,
        dtype=jnp.float64,
    )
    report = phx.metrix.validate_manifold(
        manifold,
        point,
        ambient,
        ambient_cotangent=cotangent,
        step_scale=1e-2,
        tolerance=1e-8,
    )
    assert bool(report.valid)

    batched_point = _spd_batch((3,), dimension, seed=400 + dimension)
    batched_ambient = jnp.asarray(
        np.random.default_rng(500 + dimension).normal(size=(3, dimension, dimension))
        * 0.2,
        dtype=jnp.float64,
    )
    batched_report = phx.metrix.validate_manifold(
        manifold,
        batched_point,
        batched_ambient,
        step_scale=1e-2,
        tolerance=1e-8,
    )
    assert bool(batched_report.valid)


@pytest.mark.strict_jax
def test_geodesic_roundtrips_self_transport_and_isometry() -> None:
    manifold = BuresWassersteinSPDManifold(3)
    source = _spd_matrix(3, seed=11)
    target = _spd_matrix(3, seed=12)
    tangent_u = _sym_matrix(3, seed=13, scale=0.3)
    tangent_v = _sym_matrix(3, seed=14, scale=0.3)

    # Monge map and midpoint invariants.
    monge = bures_wasserstein_transport_map(source, target)
    assert jnp.allclose(monge, monge.T, atol=1e-12)
    assert jnp.allclose(monge @ source @ monge, target, rtol=1e-11, atol=1e-11)

    midpoint_lr = bures_wasserstein_geodesic_midpoint(source, target)
    midpoint_rl = bures_wasserstein_geodesic_midpoint(target, source)
    assert jnp.allclose(midpoint_lr, midpoint_rl, rtol=1e-11, atol=1e-11)

    # Exp / Log roundtrips and squared_distance agreement.
    log_st = manifold.log(source, target)
    log_ts = manifold.log(target, source)
    assert jnp.allclose(manifold.exp(source, log_st), target, rtol=1e-11, atol=1e-11)
    assert jnp.allclose(
        manifold.exp(source, 0.5 * log_st), midpoint_lr, rtol=1e-11, atol=1e-11
    )

    small_step = 0.1 * tangent_u
    retracted = manifold.exp(source, small_step)
    assert jnp.allclose(
        manifold.log(source, retracted), small_step, rtol=1e-11, atol=1e-11
    )

    dist_sq = manifold.squared_distance(source, target)
    assert jnp.allclose(
        manifold.inner(source, log_st, log_st), dist_sq, rtol=1e-11, atol=1e-11
    )
    half_dist = jnp.sqrt(manifold.squared_distance(source, midpoint_lr))
    assert jnp.allclose(half_dist, 0.5 * jnp.sqrt(dist_sq), rtol=1e-10, atol=1e-10)

    # Geodesic self-transport: P_{s -> t}(log(s, t)) == -log(t, s).
    transported_log = manifold.transport(source, log_st, target, log_st)
    assert jnp.allclose(transported_log, -log_ts, rtol=1e-8, atol=1e-8)

    # Levi-Civita pairwise isometry and reverse roundtrip.
    trans_u = manifold.transport(source, log_st, target, tangent_u)
    trans_v = manifold.transport(source, log_st, target, tangent_v)
    assert jnp.allclose(
        manifold.inner(target, trans_u, trans_v),
        manifold.inner(source, tangent_u, tangent_v),
        rtol=1e-10,
        atol=1e-10,
    )
    roundtrip_u = manifold.transport(target, log_ts, source, trans_u)
    assert jnp.allclose(roundtrip_u, tangent_u, rtol=1e-9, atol=1e-9)

    # Exact Euclidean gradient of W_2^2(P, Q) wrt P is I - T(P, Q).
    grad_w2 = jax.grad(lambda p: bures_wasserstein_squared_distance(p, target)[0])(source)
    assert jnp.allclose(grad_w2, jnp.eye(3, dtype=jnp.float64) - monge, atol=1e-10)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3, 4], ids=["p2", "p3", "p4"])
def test_repeated_eigenvalue_autodiff_at_identity(dimension: int) -> None:
    manifold = BuresWassersteinSPDManifold(dimension)
    identity = jnp.eye(dimension, dtype=jnp.float64)
    tangent_u = _sym_matrix(dimension, seed=60 + dimension, scale=0.2)
    tangent_v = _sym_matrix(dimension, seed=70 + dimension, scale=0.2)
    perturbation = _sym_matrix(dimension, seed=80 + dimension, scale=0.3)

    # Exact fiber Gram and whitening factor at I: G_I = 0.25 I_m, R_I = 0.5 I_m.
    fiber_dim = dimension * (dimension + 1) // 2
    gram_i = bures_wasserstein_fiber_gram(identity)
    whitening_i = bures_wasserstein_whitening_factor(identity)
    assert jnp.allclose(gram_i, 0.25 * jnp.eye(fiber_dim, dtype=jnp.float64), atol=1e-13)
    assert jnp.allclose(
        whitening_i, 0.5 * jnp.eye(fiber_dim, dtype=jnp.float64), atol=1e-13
    )

    # squared_distance grad and jacfwd at (I, I) are finite exact zero.
    grad_d2 = jax.grad(lambda p: manifold.squared_distance(p, identity))(identity)
    jac_d2 = jax.jacfwd(lambda p: manifold.squared_distance(p, identity))(identity)
    assert bool(jnp.all(jnp.isfinite(grad_d2)))
    assert bool(jnp.all(jnp.isfinite(jac_d2)))
    assert jnp.allclose(grad_d2, 0.0, atol=1e-12)
    assert jnp.allclose(jac_d2, 0.0, atol=1e-12)

    # bures_wasserstein_squared_distance standalone grad at (I, I).
    grad_standalone = jax.grad(
        lambda p: bures_wasserstein_squared_distance(p, identity)[0]
    )(identity)
    assert bool(jnp.all(jnp.isfinite(grad_standalone)))
    assert jnp.allclose(grad_standalone, 0.0, atol=1e-12)

    # log jacfwd and grad at (I, I): d/dQ log_I(Q)[V] = V for symmetric V.
    _, jvp_log = jax.jvp(
        lambda q: manifold.log(identity, q), (identity,), (perturbation,)
    )
    jac_log_p = jax.jacfwd(lambda p: manifold.log(p, identity))(identity)
    grad_log = jax.grad(lambda q: jnp.sum(manifold.log(identity, q) * tangent_u))(
        identity
    )
    assert bool(jnp.all(jnp.isfinite(jac_log_p)))
    assert bool(jnp.all(jnp.isfinite(grad_log)))
    assert jnp.allclose(jvp_log, perturbation, atol=1e-12)

    # exp jacfwd and grad at (I, 0) and (I, U).
    zero = jnp.zeros_like(identity)
    _, jvp_exp_zero = jax.jvp(lambda v: manifold.exp(identity, v), (zero,), (tangent_u,))
    jac_exp_p = jax.jacfwd(lambda p: manifold.exp(p, tangent_u))(identity)
    grad_exp_p = jax.grad(lambda p: jnp.sum(manifold.exp(p, tangent_u) * tangent_v))(
        identity
    )
    assert bool(jnp.all(jnp.isfinite(jac_exp_p)))
    assert bool(jnp.all(jnp.isfinite(grad_exp_p)))
    assert jnp.allclose(jvp_exp_zero, tangent_u, atol=1e-12)

    # inner grad, jacfwd, and second-order AD at I.
    grad_inner = jax.grad(lambda p: manifold.inner(p, tangent_u, tangent_v))(identity)
    jac_inner = jax.jacfwd(lambda p: manifold.inner(p, tangent_u, tangent_v))(identity)
    _, hvp_inner = jax.jvp(
        jax.grad(lambda p: manifold.inner(p, tangent_u, tangent_v)),
        (identity,),
        (perturbation,),
    )
    assert bool(jnp.all(jnp.isfinite(grad_inner)))
    assert bool(jnp.all(jnp.isfinite(jac_inner)))
    assert bool(jnp.all(jnp.isfinite(hvp_inner)))
    assert jnp.allclose(grad_inner, jac_inner, atol=1e-12)

    # bures_wasserstein_fiber_gram jacfwd and grad at I match finite differences.
    jac_gram = jax.jacfwd(bures_wasserstein_fiber_gram)(identity)
    grad_gram = jax.grad(lambda p: jnp.sum(bures_wasserstein_fiber_gram(p)))(identity)
    assert bool(jnp.all(jnp.isfinite(jac_gram)))
    assert bool(jnp.all(jnp.isfinite(grad_gram)))
    _, jvp_gram = jax.jvp(bures_wasserstein_fiber_gram, (identity,), (perturbation,))
    eps = 1e-6
    fd_gram = (
        bures_wasserstein_fiber_gram(identity + eps * perturbation)
        - bures_wasserstein_fiber_gram(identity - eps * perturbation)
    ) / (2.0 * eps)
    assert jnp.allclose(jvp_gram, fd_gram, rtol=1e-7, atol=1e-8)


@pytest.mark.strict_jax
def test_geodesic_incompleteness_and_invalid_endpoint_refusals() -> None:
    manifold = BuresWassersteinSPDManifold(2)
    identity = jnp.eye(2, dtype=jnp.float64)

    # At P = I_2, V = -2 I_2 gives L = -I_2 so I + L = 0 (boundary of SPD cone).
    with pytest.raises(eqx.EquinoxRuntimeError, match="left the SPD cone"):
        manifold.exp(identity, -2.0 * identity)

    # Beyond the boundary (negative eigenvalue in I + L).
    with pytest.raises(eqx.EquinoxRuntimeError, match="left the SPD cone"):
        manifold.exp(identity, -2.5 * identity)

    # Strict SPD endpoint refusal on manifold operations.
    singular = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.float64)
    indefinite = jnp.array([[1.0, 0.0], [0.0, -0.5]], dtype=jnp.float64)
    assert not bool(manifold.contains(singular))
    assert not bool(manifold.contains(indefinite))
    assert float(manifold.constraint_residual(indefinite)) > 0.5

    with pytest.raises(eqx.EquinoxRuntimeError, match="strictly SPD"):
        manifold.squared_distance(identity, singular)
    with pytest.raises(eqx.EquinoxRuntimeError, match="strictly SPD"):
        manifold.log(identity, singular)
    with pytest.raises(eqx.EquinoxRuntimeError, match="strictly SPD"):
        manifold.transport(identity, jnp.zeros_like(identity), singular, identity)
    with pytest.raises(eqx.EquinoxRuntimeError, match="strictly SPD"):
        manifold.transport_matrix(identity, singular)
    with pytest.raises(eqx.EquinoxRuntimeError, match="strictly SPD"):
        bures_wasserstein_lyapunov(indefinite, identity)


@pytest.mark.strict_jax
def test_commuting_diagonal_analytical_oracle() -> None:
    manifold = BuresWassersteinSPDManifold(3)
    a = jnp.array([1.5, 2.5, 0.7], dtype=jnp.float64)
    b = jnp.array([3.2, 0.9, 2.1], dtype=jnp.float64)
    u = jnp.array([0.4, -0.3, 0.7], dtype=jnp.float64)
    v = jnp.array([-0.2, 0.5, 0.1], dtype=jnp.float64)

    mat_a = jnp.diag(a)
    mat_b = jnp.diag(b)
    mat_u = jnp.diag(u)
    mat_v = jnp.diag(v)

    expected_w2_sq = jnp.sum((jnp.sqrt(a) - jnp.sqrt(b)) ** 2)
    actual_w2_sq, valid = bures_wasserstein_squared_distance(mat_a, mat_b)
    assert bool(valid)
    assert jnp.allclose(actual_w2_sq, expected_w2_sq, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(
        manifold.squared_distance(mat_a, mat_b), expected_w2_sq, rtol=1e-12, atol=1e-12
    )

    expected_monge = jnp.diag(jnp.sqrt(b / a))
    assert jnp.allclose(
        bures_wasserstein_transport_map(mat_a, mat_b),
        expected_monge,
        rtol=1e-12,
        atol=1e-12,
    )

    expected_midpoint = jnp.diag((0.5 * (jnp.sqrt(a) + jnp.sqrt(b))) ** 2)
    assert jnp.allclose(
        bures_wasserstein_geodesic_midpoint(mat_a, mat_b),
        expected_midpoint,
        rtol=1e-12,
        atol=1e-12,
    )

    expected_inner = 0.25 * jnp.sum(u * v / a)
    assert jnp.allclose(
        manifold.inner(mat_a, mat_u, mat_v), expected_inner, rtol=1e-12, atol=1e-12
    )

    step = manifold.log(mat_a, mat_b)
    transported = manifold.transport(mat_a, step, mat_b, mat_u)
    expected_transported = jnp.diag(jnp.sqrt(b / a) * u)
    assert jnp.allclose(transported, expected_transported, rtol=1e-12, atol=1e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3, 4], ids=["p2", "p3", "p4"])
def test_transport_matrix_and_whitened_orthogonality(dimension: int) -> None:
    manifold = BuresWassersteinSPDManifold(dimension)
    fiber_dim = dimension * (dimension + 1) // 2
    source = _spd_matrix(dimension, seed=31 + dimension)
    target = _spd_matrix(dimension, seed=41 + dimension)
    tangent = _sym_matrix(dimension, seed=51 + dimension, scale=0.4)

    # Fiber Gram and upper-triangular whitening factor R^T R = G.
    gram_s = bures_wasserstein_fiber_gram(source)
    gram_t = bures_wasserstein_fiber_gram(target)
    factor_s = bures_wasserstein_whitening_factor(source)
    assert jnp.allclose(jnp.tril(factor_s, k=-1), 0.0, atol=1e-14)
    assert jnp.allclose(factor_s.T @ factor_s, gram_s, rtol=1e-12, atol=1e-12)

    vec = sym_to_isometric_vec(tangent)
    assert jnp.allclose(
        vec @ gram_s @ vec,
        manifold.inner(source, tangent, tangent),
        rtol=1e-12,
        atol=1e-12,
    )

    # Unwhitened transport matrix matches transport() and satisfies T^T G_Q T = G_P.
    t_lc = manifold.transport_matrix(source, target, whitened=False)
    assert t_lc.shape == (fiber_dim, fiber_dim)
    step = manifold.log(source, target)
    direct = sym_to_isometric_vec(manifold.transport(source, step, target, tangent))
    assert jnp.allclose(t_lc @ vec, direct, rtol=1e-10, atol=1e-10)
    assert jnp.allclose(t_lc.T @ gram_t @ t_lc, gram_s, rtol=1e-9, atol=1e-9)

    # Whitened transport matrix lies in O(m).
    t_whitened = manifold.transport_matrix(source, target, whitened=True)
    eye_m = jnp.eye(fiber_dim, dtype=jnp.float64)
    assert t_whitened.shape == (fiber_dim, fiber_dim)
    assert jnp.allclose(t_whitened.T @ t_whitened, eye_m, rtol=1e-8, atol=1e-8)
    assert jnp.allclose(t_whitened @ t_whitened.T, eye_m, rtol=1e-8, atol=1e-8)


@pytest.mark.strict_jax
def test_batched_leading_axes_across_all_methods() -> None:
    dimension = 3
    batch = (3,)
    fiber_dim = dimension * (dimension + 1) // 2
    manifold = BuresWassersteinSPDManifold(dimension)

    sources = _spd_batch(batch, dimension, seed=71)
    targets = _spd_batch(batch, dimension, seed=72)
    tangents_u = _sym_batch(batch, dimension, seed=73, scale=0.15)
    tangents_v = _sym_batch(batch, dimension, seed=74, scale=0.15)

    assert bool(manifold.contains(sources))
    assert manifold.constraint_residual(sources).shape == ()

    # Standalone batched helpers.
    d2_batch, valid_batch = jax.jit(bures_wasserstein_squared_distance)(sources, targets)
    assert d2_batch.shape == batch
    assert valid_batch.shape == batch
    assert bool(jnp.all(valid_batch))

    lyap_batch = jax.jit(bures_wasserstein_lyapunov)(sources, tangents_u)
    assert lyap_batch.shape == (*batch, dimension, dimension)
    assert jnp.allclose(
        lyap_batch @ sources + sources @ lyap_batch,
        tangents_u,
        rtol=1e-11,
        atol=1e-11,
    )

    monge_batch = jax.jit(bures_wasserstein_transport_map)(sources, targets)
    assert monge_batch.shape == (*batch, dimension, dimension)
    assert jnp.allclose(
        monge_batch @ sources @ monge_batch, targets, rtol=1e-11, atol=1e-11
    )

    mid_batch = jax.jit(bures_wasserstein_geodesic_midpoint)(sources, targets)
    assert mid_batch.shape == (*batch, dimension, dimension)

    gram_batch = jax.jit(bures_wasserstein_fiber_gram)(sources)
    factor_batch = jax.jit(bures_wasserstein_whitening_factor)(sources)
    assert gram_batch.shape == (*batch, fiber_dim, fiber_dim)
    assert factor_batch.shape == (*batch, fiber_dim, fiber_dim)
    assert jnp.allclose(
        jnp.swapaxes(factor_batch, -1, -2) @ factor_batch,
        gram_batch,
        rtol=1e-11,
        atol=1e-11,
    )

    # Manifold methods on batched points.
    assert jnp.allclose(
        manifold.squared_distance(sources, targets),
        jnp.sum(d2_batch),
        rtol=1e-12,
        atol=1e-12,
    )
    logs = jax.jit(manifold.log)(sources, targets)
    assert logs.shape == (*batch, dimension, dimension)
    assert jnp.allclose(jax.jit(manifold.exp)(sources, logs), targets, atol=1e-10)
    assert manifold.inner(sources, tangents_u, tangents_v).shape == ()

    transported = jax.jit(manifold.transport)(sources, logs, targets, tangents_u)
    assert transported.shape == (*batch, dimension, dimension)
    assert jnp.allclose(
        manifold.inner(targets, transported, transported),
        manifold.inner(sources, tangents_u, tangents_u),
        rtol=1e-9,
        atol=1e-9,
    )

    t_w_batch = jax.jit(lambda p, q: manifold.transport_matrix(p, q, whitened=True))(
        sources, targets
    )
    assert t_w_batch.shape == (*batch, fiber_dim, fiber_dim)
    eye_batch = jnp.broadcast_to(
        jnp.eye(fiber_dim, dtype=jnp.float64), (*batch, fiber_dim, fiber_dim)
    )
    assert jnp.allclose(
        jnp.swapaxes(t_w_batch, -1, -2) @ t_w_batch, eye_batch, rtol=1e-8, atol=1e-8
    )


@pytest.mark.strict_jax
def test_singular_psd_and_invalid_inputs_in_squared_distance() -> None:
    # Rank-1 2x2 PSD covariances: W_2^2(a a^T, b b^T) = ||a||^2 + ||b||^2 - 2 |a^T b|.
    vec_a = jnp.array([1.2, -0.5], dtype=jnp.float64)
    vec_b = jnp.array([0.4, 1.3], dtype=jnp.float64)
    rank1_a = jnp.outer(vec_a, vec_a)
    rank1_b = jnp.outer(vec_b, vec_b)

    dist_sq, valid = bures_wasserstein_squared_distance(rank1_a, rank1_b)
    expected = (
        jnp.dot(vec_a, vec_a)
        + jnp.dot(vec_b, vec_b)
        - 2.0 * jnp.abs(jnp.dot(vec_a, vec_b))
    )
    assert bool(valid)
    assert bool(jnp.isfinite(dist_sq))
    assert jnp.allclose(dist_sq, expected, rtol=1e-11, atol=1e-11)

    # Zero covariance vs rank-1 PSD covariance: W_2^2(0, B) = tr(B).
    zeros = jnp.zeros((2, 2), dtype=jnp.float64)
    zero_dist, zero_valid = bures_wasserstein_squared_distance(zeros, rank1_b)
    assert bool(zero_valid)
    assert jnp.allclose(zero_dist, jnp.trace(rank1_b), rtol=1e-12, atol=1e-12)

    # Indefinite, asymmetric, and non-finite matrices return (nan, False).
    eye = jnp.eye(2, dtype=jnp.float64)
    indefinite = jnp.array([[1.0, 0.0], [0.0, -0.25]], dtype=jnp.float64)
    asymmetric = jnp.array([[2.0, 1.0], [0.0, 2.0]], dtype=jnp.float64)
    nonfinite = jnp.array([[1.0, jnp.nan], [jnp.nan, 1.0]], dtype=jnp.float64)

    for bad in (indefinite, asymmetric, nonfinite):
        d_bad, v_bad = bures_wasserstein_squared_distance(eye, bad)
        assert not bool(v_bad)
        assert bool(jnp.isnan(d_bad))


def test_constructor_and_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="positive"):
        BuresWassersteinSPDManifold(0)
    with pytest.raises(ValueError, match="positive"):
        BuresWassersteinSPDManifold(2, tolerance=0.0)
    with pytest.raises(TypeError, match="finite real number"):
        # ty: ignore[invalid-argument-type]
        BuresWassersteinSPDManifold(2, tolerance="bad")
    with pytest.raises(ValueError, match="positive"):
        BuresWassersteinSPDManifold(2, transport_steps=0)
    with pytest.raises(TypeError, match="HermitianPrecisionPolicy"):
        # ty: ignore[invalid-argument-type]
        BuresWassersteinSPDManifold(2, precision="float64")
    with pytest.raises(TypeError, match="finite real number"):
        bures_wasserstein_squared_distance(
            jnp.eye(2, dtype=jnp.float64),
            jnp.eye(2, dtype=jnp.float64),
            tolerance="bad",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="trailing square"):
        sym_to_isometric_vec(jnp.ones((2, 3), dtype=jnp.float64))
    with pytest.raises(ValueError, match="trailing dimension"):
        isometric_vec_to_sym(jnp.ones((4,), dtype=jnp.float64), 2)
    with pytest.raises(TypeError, match="real floating or integer"):
        sym_to_isometric_vec(jnp.eye(2, dtype=jnp.complex128))
    with pytest.raises(TypeError, match="real floating or integer"):
        sym_to_isometric_vec(jnp.eye(2, dtype=jnp.bool_))
    with pytest.raises(TypeError, match="real floating or integer"):
        bures_wasserstein_squared_distance(
            jnp.eye(2, dtype=jnp.bool_),
            jnp.eye(2, dtype=jnp.float64),
        )
    with pytest.raises(TypeError, match="real floating or integer"):
        BuresWassersteinSPDManifold(2).contains(jnp.eye(2, dtype=jnp.bool_))
    with pytest.raises(TypeError, match="whitened"):
        manifold = BuresWassersteinSPDManifold(2)
        eye = jnp.eye(2, dtype=jnp.float64)
        # ty: ignore[invalid-argument-type]
        manifold.transport_matrix(eye, eye, whitened=1)

    policy = HermitianPrecisionPolicy(
        compute_dtype="float64",
        factorization_dtype="float64",
        accumulation_dtype="float64",
        output_dtype="float64",
    )
    manifold_with_policy = BuresWassersteinSPDManifold(2, precision=policy)
    assert manifold_with_policy.precision is policy
    point = _spd_matrix(2, seed=99)
    assert bool(manifold_with_policy.contains(point))


@pytest.mark.strict_jax
def test_self_distance_float32_and_large_scale_float64() -> None:
    rng = np.random.default_rng(2026)

    for idx in range(20):
        dim = 2 + (idx % 3)
        factor = rng.normal(size=(dim, dim))
        raw = factor @ factor.T + 0.3 * np.eye(dim)
        p_f32 = jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float32)
        d2_f32, valid_f32 = bures_wasserstein_squared_distance(p_f32, p_f32)
        assert bool(valid_f32)
        assert bool(jnp.isfinite(d2_f32))
        assert d2_f32.dtype == jnp.dtype(jnp.float32)
        assert float(d2_f32) <= 1e-4 * float(jnp.trace(p_f32))

    for idx in range(20):
        dim = 2 + (idx % 3)
        factor = rng.normal(size=(dim, dim))
        raw = 1e8 * (factor @ factor.T + 0.3 * np.eye(dim))
        p_large = jnp.asarray(0.5 * (raw + raw.T), dtype=jnp.float64)
        d2_large, valid_large = bures_wasserstein_squared_distance(p_large, p_large)
        assert bool(valid_large)
        assert bool(jnp.isfinite(d2_large))
        assert d2_large.dtype == jnp.dtype(jnp.float64)
        assert float(d2_large) <= 1e-10 * float(jnp.trace(p_large))

    # Rank-1 PSD self-distance remains valid and zero in both float32 and float64
    # (using dtype-appropriate PSD tolerance for singular float32 eigh roundoff).
    for dtype, psd_tol, check_tol in (
        (jnp.float32, 1e-5, 1e-3),
        (jnp.float64, 1e-10, 1e-7),
    ):
        vec = jnp.asarray([1.1, -0.7, 0.4], dtype=dtype)
        rank1 = jnp.outer(vec, vec)
        d2_rank1, valid_rank1 = bures_wasserstein_squared_distance(
            rank1, rank1, tolerance=psd_tol
        )
        assert bool(valid_rank1)
        assert float(d2_rank1) <= check_tol


@pytest.mark.strict_jax
def test_mixed_hermitian_precision_policy_and_mixed_dtypes() -> None:
    policy = HermitianPrecisionPolicy(
        factorization_dtype="float64",
        output_dtype="float32",
        accumulation_dtype=None,
    )
    p64 = _spd_matrix(3, seed=301)
    q64 = _spd_matrix(3, seed=302)
    u64 = _sym_matrix(3, seed=303, scale=0.15)
    v64 = _sym_matrix(3, seed=304, scale=0.15)
    p32 = p64.astype(jnp.float32)
    q32 = q64.astype(jnp.float32)
    u32 = u64.astype(jnp.float32)
    v32 = v64.astype(jnp.float32)

    d2_mixed, valid_mixed = bures_wasserstein_squared_distance(p32, q32, precision=policy)
    d2_ref, _ = bures_wasserstein_squared_distance(
        p32.astype(jnp.float64), q32.astype(jnp.float64)
    )
    assert bool(valid_mixed)
    assert d2_mixed.dtype == jnp.dtype(jnp.float32)
    assert jnp.allclose(d2_mixed.astype(jnp.float64), d2_ref, rtol=1e-5, atol=1e-6)

    manifold_mixed = BuresWassersteinSPDManifold(3, transport_steps=16, precision=policy)
    assert bool(manifold_mixed.contains(p32))
    assert manifold_mixed.constraint_residual(p32).dtype == jnp.dtype(jnp.float32)
    assert float(manifold_mixed.constraint_residual(p32)) == 0.0
    assert manifold_mixed.egrad_to_rgrad(p32, u32).dtype == jnp.dtype(jnp.float32)
    assert manifold_mixed.inner(p32, u32, v32).dtype == jnp.dtype(jnp.float32)
    exp_out = manifold_mixed.exp(p32, u32)
    log_out = manifold_mixed.log(p32, q32)
    assert exp_out.dtype == jnp.dtype(jnp.float32)
    assert log_out.dtype == jnp.dtype(jnp.float32)
    assert manifold_mixed.squared_distance(p32, q32).dtype == jnp.dtype(jnp.float32)
    assert manifold_mixed.transport(p32, log_out, q32, u32).dtype == jnp.dtype(
        jnp.float32
    )
    t_mat = manifold_mixed.transport_matrix(p32, q32, whitened=True)
    assert t_mat.dtype == jnp.dtype(jnp.float32)
    assert jnp.allclose(
        t_mat.T @ t_mat, jnp.eye(6, dtype=jnp.float32), rtol=1e-5, atol=1e-5
    )

    # Mixed float32 / float64 paired inputs promote cleanly to float64 under strict_jax.
    d2_pair, valid_pair = bures_wasserstein_squared_distance(p32, q64)
    assert bool(valid_pair)
    assert d2_pair.dtype == jnp.dtype(jnp.float64)
    assert bures_wasserstein_lyapunov(p32, u64).dtype == jnp.dtype(jnp.float64)
    assert bures_wasserstein_transport_map(p32, q64).dtype == jnp.dtype(jnp.float64)
    assert bures_wasserstein_geodesic_midpoint(p32, q64).dtype == jnp.dtype(jnp.float64)

    manifold = BuresWassersteinSPDManifold(3, transport_steps=16)
    assert manifold.egrad_to_rgrad(p32, u64).dtype == jnp.dtype(jnp.float64)
    assert manifold.inner(p32, u64, v32).dtype == jnp.dtype(jnp.float64)
    assert manifold.exp(p32, u64).dtype == jnp.dtype(jnp.float64)
    log_pair = manifold.log(p32, q64)
    assert log_pair.dtype == jnp.dtype(jnp.float64)
    assert manifold.squared_distance(p32, q64).dtype == jnp.dtype(jnp.float64)
    assert manifold.transport(p32, log_pair, q64, u32).dtype == jnp.dtype(jnp.float64)
    assert manifold.transport_matrix(p32, q64, whitened=True).dtype == jnp.dtype(
        jnp.float64
    )


@pytest.mark.strict_jax
def test_empty_batch_whitening_and_transport_matrix() -> None:
    manifold = BuresWassersteinSPDManifold(3)
    empty = jnp.zeros((0, 3, 3), dtype=jnp.float64)
    fiber_dim = 6

    gram = jax.jit(bures_wasserstein_fiber_gram)(empty)
    factor = jax.jit(bures_wasserstein_whitening_factor)(empty)
    assert gram.shape == (0, fiber_dim, fiber_dim)
    assert factor.shape == (0, fiber_dim, fiber_dim)

    assert bool(manifold.contains(empty))
    assert float(manifold.constraint_residual(empty)) == 0.0
    t_unwhitened = jax.jit(lambda p, q: manifold.transport_matrix(p, q, whitened=False))(
        empty, empty
    )
    t_whitened = jax.jit(lambda p, q: manifold.transport_matrix(p, q, whitened=True))(
        empty, empty
    )
    assert t_unwhitened.shape == (0, fiber_dim, fiber_dim)
    assert t_whitened.shape == (0, fiber_dim, fiber_dim)


@pytest.mark.strict_jax
def test_lyapunov_rejects_nonfinite_tangent() -> None:
    point = _spd_matrix(2, seed=401)
    manifold = BuresWassersteinSPDManifold(2)
    nan_tangent = jnp.asarray([[jnp.nan, 0.0], [0.0, 0.1]], dtype=jnp.float64)
    inf_tangent = jnp.asarray([[jnp.inf, 0.0], [0.0, 0.1]], dtype=jnp.float64)

    for bad_tangent in (nan_tangent, inf_tangent):
        with pytest.raises(eqx.EquinoxRuntimeError, match="non-finite"):
            bures_wasserstein_lyapunov(point, bad_tangent)
        with pytest.raises(eqx.EquinoxRuntimeError, match="non-finite"):
            manifold.inner(point, bad_tangent, jnp.eye(2, dtype=jnp.float64))
        with pytest.raises(eqx.EquinoxRuntimeError, match="non-finite"):
            manifold.exp(point, bad_tangent)
