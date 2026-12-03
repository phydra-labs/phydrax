#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Coifman-Lafon diffusion maps and connection spectral embeddings."""

from __future__ import annotations

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.typing import DTypeLike

import phydrax as phx
import phydrax.ein as ein
from phydrax import (
    DerivativeRegularity,
    DerivativeRoute,
    DerivativeSurface,
    GradientLevel,
)
from phydrax._trainable import ArrayRole, partition_parameters, require_parameter_roles
from phydrax.ml import (
    ML_INFEASIBLE,
    ML_INSUFFICIENT_DATA,
    ML_NONFINITE,
    ML_RANK_DEFICIENT,
    ML_SUCCESS,
    MLBatch,
)
from phydrax.ml.artifacts import load_ml_model, read_ml_artifact, save_ml_artifact
from phydrax.ml.manifold import (
    build_neighbor_graph,
    ConnectionSpectralEmbeddingModel,
    ConnectionSpectralEmbeddingRecipe,
    DiffusionMapModel,
    DiffusionMapRecipe,
)


def _uniform_circle(n: int, *, dtype: DTypeLike = jnp.float64) -> Array:
    theta = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
    return jnp.asarray(np.stack((np.cos(theta), np.sin(theta)), axis=-1), dtype=dtype)


def _nonuniform_circle(n: int, *, warp: float = 0.75) -> tuple[Array, np.ndarray]:
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False, dtype=np.float64)
    theta = t + warp * np.sin(t)
    points = jnp.asarray(
        np.stack((np.cos(theta), np.sin(theta)), axis=-1), dtype=jnp.float64
    )
    return points, theta


def _fibonacci_sphere(n: int, *, dtype: DTypeLike = jnp.float64) -> Array:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(n))
    lam = math.pi * (1.0 + math.sqrt(5.0)) * idx
    coords = np.stack(
        (np.sin(phi) * np.cos(lam), np.sin(phi) * np.sin(lam), np.cos(phi)),
        axis=-1,
    )
    return jnp.asarray(coords, dtype=dtype)


def _circle_geometry_errors(embedding: Array, true_circle: Array) -> tuple[float, float]:
    radii = jnp.linalg.norm(embedding, axis=-1)
    radius_cv = float(jnp.std(radii) / jnp.mean(radii))
    unit = embedding / jnp.linalg.norm(embedding, axis=-1, keepdims=True)
    u, _singular, vt = jnp.linalg.svd(unit.T @ true_circle, full_matrices=False)
    aligned = unit @ (u @ vt)
    angular_err = float(jnp.max(jnp.linalg.norm(aligned - true_circle, axis=-1)))
    return radius_cv, angular_err


def test_diffusion_map_coifman_lafon_density_invariance_on_nonuniform_circle() -> None:
    points, _theta = _nonuniform_circle(120, warp=0.75)
    res_alpha1 = phx.ml.fit(
        DiffusionMapRecipe(2, bandwidth=0.06, alpha=1.0, diffusion_time=1.0),
        points,
    )
    res_alpha0 = phx.ml.fit(
        DiffusionMapRecipe(2, bandwidth=0.06, alpha=0.0, diffusion_time=1.0),
        points,
    )
    model_alpha1 = res_alpha1.as_trainable(DiffusionMapModel)
    model_alpha0 = res_alpha0.as_trainable(DiffusionMapModel)

    assert bool(res_alpha1.valid)
    assert int(res_alpha1.status) == ML_SUCCESS
    assert bool(res_alpha0.valid)
    assert model_alpha1.embedding.shape == (120, 2)
    assert model_alpha1.eigenvalues.shape == (2,)
    assert bool(jnp.all(model_alpha1.eigenvalues > 0.0))
    assert bool(jnp.all(model_alpha1.eigenvalues < 1.0))

    cv1, err1 = _circle_geometry_errors(model_alpha1.embedding, points)
    cv0, err0 = _circle_geometry_errors(model_alpha0.embedding, points)
    assert cv1 < 0.08
    assert err1 < 0.15
    assert cv1 < 0.2 * cv0
    assert err1 < 0.35 * err0


def test_diffusion_map_smooth_nystrom_interpolation_and_exact_jacfwd() -> None:
    points = _uniform_circle(36)
    result = phx.ml.fit(
        DiffusionMapRecipe(2, bandwidth=0.15, alpha=1.0, diffusion_time=1.5),
        points,
    )
    model = result.as_trainable(DiffusionMapModel)

    assert bool(result.valid)
    assert model.n_neighbors is None
    assert model.embedding.shape == (36, 2)
    assert model.eigenvectors.shape == (36, 2)
    assert jnp.allclose(
        model.embedding,
        model.eigenvectors * jnp.power(model.eigenvalues, 1.5)[None, :],
        atol=1e-12,
        rtol=1e-12,
    )

    # Exact Nystrom reproduction of training embeddings.
    evaluated = model(points)
    assert evaluated.shape == (36, 2)
    assert float(jnp.max(jnp.abs(evaluated - model.embedding))) < 1e-10
    assert jnp.allclose(jax.jit(model)(points[:5]), model.embedding[:5], atol=1e-10)
    assert jnp.allclose(jax.vmap(model)(points[:5]), model.embedding[:5], atol=1e-10)

    # Smooth derivative contract and exact forward-mode Jacobian vs finite differences.
    contract = result.derivative_contract
    assert contract.route is DerivativeRoute.SPECTRAL
    assert contract.regularity == DerivativeRegularity.smooth()
    assert contract.level(DerivativeSurface.INPUT) is GradientLevel.SMOOTH
    assert contract.level(DerivativeSurface.MODEL_PARAMETER) is GradientLevel.SMOOTH
    assert model.model_execution_contract().regularity == DerivativeRegularity.smooth()

    query = jnp.asarray([0.82, 0.57], dtype=jnp.float64)
    jac = jax.jacfwd(model)(query)
    assert jac.shape == (2, 2)
    assert bool(jnp.all(jnp.isfinite(jac)))
    assert float(jnp.linalg.norm(jac)) > 1e-4

    eps = 1e-6
    fd_cols = []
    for axis in range(2):
        delta = jnp.zeros((2,), dtype=jnp.float64).at[axis].set(eps)
        fd_cols.append((model(query + delta) - model(query - delta)) / (2.0 * eps))
    fd_jac = jnp.stack(fd_cols, axis=-1)
    assert jnp.allclose(jac, fd_jac, atol=1e-6, rtol=1e-5)


def test_diffusion_map_knn_mode_contract_and_disconnected_status() -> None:
    points = _uniform_circle(32)
    result = phx.ml.fit(
        DiffusionMapRecipe(
            2,
            bandwidth=0.2,
            alpha=1.0,
            diffusion_time=1.0,
            n_neighbors=8,
        ),
        points,
    )
    model = result.as_trainable(DiffusionMapModel)
    queries = jnp.asarray([[0.9, 0.3], [-0.4, 0.85]], dtype=jnp.float64)
    out = model(queries)

    assert bool(result.valid)
    assert int(result.status) == ML_SUCCESS
    assert out.shape == (2, 2)
    assert bool(jnp.all(jnp.isfinite(out)))
    assert jax.jit(model)(queries).shape == (2, 2)
    assert jax.vmap(model)(queries).shape == (2, 2)

    contract = result.derivative_contract
    assert contract.level(DerivativeSurface.INPUT) is GradientLevel.NONE
    assert (
        contract.level(DerivativeSurface.MODEL_PARAMETER)
        is GradientLevel.ALMOST_EVERYWHERE
    )
    assert contract.regularity is not None
    assert contract.regularity.continuity == -1
    assert model.model_execution_contract().regularity == contract.regularity

    disconnected = jnp.asarray(
        [[0.0, 0.0], [0.1, 0.0], [10.0, 0.0], [10.1, 0.0]], dtype=jnp.float64
    )
    bad = DiffusionMapRecipe(1, bandwidth=0.5, n_neighbors=1).fit_batch(
        MLBatch(disconnected)
    )
    assert not bool(bad.valid)
    assert int(bad.status) == ML_INFEASIBLE
    assert int(bad.diagnostics.connected_components) == 2


def test_diffusion_map_case_shape_masks_and_status_codes() -> None:
    circle = _uniform_circle(16)
    batched = jnp.stack((circle, 1.25 * circle + 0.1), axis=0)
    sample_mask = jnp.ones((2, 16), dtype=jnp.bool_).at[0, 15].set(False)
    sample_mask = sample_mask.at[1, 14:].set(False)

    result = DiffusionMapRecipe(2, bandwidth=0.25, alpha=1.0).fit_batch(
        MLBatch(batched, sample_mask=sample_mask)
    )
    model = result.as_trainable(DiffusionMapModel)

    assert model.case_shape == (2,)
    assert model.embedding.shape == (2, 16, 2)
    assert model.eigenvalues.shape == (2, 2)
    assert jnp.array_equal(result.valid, jnp.asarray([True, True], dtype=jnp.bool_))
    assert jnp.array_equal(
        result.diagnostics.effective_samples, jnp.asarray([15, 14], dtype=jnp.int64)
    )
    assert bool(jnp.all(model.embedding[0, 15] == 0.0))
    assert bool(jnp.all(model.embedding[1, 14:] == 0.0))

    # Batched and broadcast queries preserve case_shape.
    assert model(batched[:, :4]).shape == (2, 4, 2)
    assert model(jnp.asarray([0.5, 0.5], dtype=jnp.float64)).shape == (2, 2)
    assert jnp.allclose(model(batched[0, :15])[0], model.embedding[0, :15], atol=1e-10)

    # Column-level feature_mask zeroes inactive features in both fit and queries.
    aug = jnp.concatenate((circle, jnp.linspace(-5.0, 5.0, 16)[:, None]), axis=-1)
    col_mask = jnp.asarray([True, True, False], dtype=jnp.bool_)
    masked_res = DiffusionMapRecipe(2, bandwidth=0.25, alpha=1.0).fit_batch(
        MLBatch(aug, feature_mask=col_mask)
    )
    masked_model = masked_res.as_trainable(DiffusionMapModel)
    ref_res = DiffusionMapRecipe(2, bandwidth=0.25, alpha=1.0).fit_batch(MLBatch(circle))
    ref_model = ref_res.as_trainable(DiffusionMapModel)
    assert bool(masked_res.valid)
    assert jnp.allclose(masked_model.eigenvalues, ref_model.eigenvalues, atol=1e-12)
    noisy_query = aug[:3].at[:, 2].set(999.0)
    assert jnp.allclose(masked_model(noisy_query), masked_model.embedding[:3], atol=1e-10)

    # Insufficient active samples -> ML_INSUFFICIENT_DATA.
    too_few_mask = jnp.zeros((16,), dtype=jnp.bool_).at[:2].set(True)
    insufficient = DiffusionMapRecipe(2, bandwidth=0.25).fit_batch(
        MLBatch(circle, sample_mask=too_few_mask)
    )
    assert not bool(insufficient.valid)
    assert int(insufficient.status) == ML_INSUFFICIENT_DATA

    # Active NaN entry -> ML_NONFINITE, while masked-out NaN stays valid.
    nan_pts = circle.at[3, 0].set(jnp.nan)
    nonfinite = DiffusionMapRecipe(2, bandwidth=0.25).fit_batch(MLBatch(nan_pts))
    assert not bool(nonfinite.valid)
    assert int(nonfinite.status) == ML_NONFINITE

    masked_nan = DiffusionMapRecipe(2, bandwidth=0.25).fit_batch(
        MLBatch(nan_pts, sample_mask=jnp.ones((16,), dtype=jnp.bool_).at[3].set(False))
    )
    assert bool(masked_nan.valid)
    assert int(masked_nan.status) == ML_SUCCESS


def test_connection_spectral_embedding_circle_and_sphere_modes() -> None:
    # S^1 subset R^2 (m = 1): flat tangent bundle has lambda_1 ~ 0 and constant norm.
    circle = _uniform_circle(48)
    res_s1 = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            3,
            intrinsic_dim=1,
            bandwidth=0.1,
            alpha=1.0,
            n_neighbors=6,
            frame_mode="local_pca",
            enforce_so=False,
        ),
        circle,
    )
    model_s1 = res_s1.as_trainable(ConnectionSpectralEmbeddingModel)
    assert bool(res_s1.valid)
    assert int(res_s1.status) == ML_SUCCESS
    assert model_s1.embedding.shape == (48, 3, 1)
    assert model_s1.invariant_embedding.shape == (48, 3)
    assert model_s1.frames is not None
    assert model_s1.frames.shape == (48, 2, 1)
    assert abs(float(model_s1.eigenvalues[0])) < 1e-10
    assert float(model_s1.eigenvalues[1]) > 1e-3
    assert float(jnp.std(model_s1.invariant_embedding[:, 0])) < 1e-10

    # S^2 subset R^3 (m = 2): curved tangent bundle has strictly positive gap.
    sphere = _fibonacci_sphere(80)
    res_s2 = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            4,
            intrinsic_dim=None,
            bandwidth=0.15,
            alpha=1.0,
            n_neighbors=8,
            frame_mode="local_pca",
            enforce_so=False,
        ),
        sphere,
    )
    model_s2 = res_s2.as_trainable(ConnectionSpectralEmbeddingModel)
    assert bool(res_s2.valid)
    assert model_s2.intrinsic_dim == 2
    assert model_s2.embedding.shape == (80, 4, 2)
    assert model_s2.invariant_embedding.shape == (80, 4)
    assert model_s2.frames is not None
    assert model_s2.frames.shape == (80, 3, 2)
    # Local PCA frames are orthonormal and tangent to S^2.
    gram = ein.contract("nai,naj->nij", model_s2.frames, model_s2.frames)
    assert jnp.allclose(gram, jnp.broadcast_to(jnp.eye(2), (80, 2, 2)), atol=1e-12)
    radial = ein.contract("na,nai->ni", sphere, model_s2.frames)
    assert float(jnp.max(jnp.abs(radial))) < 0.25
    assert float(model_s2.eigenvalues[0]) > 1e-2

    # SO(2) mode and identity frame mode.
    res_so = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            3,
            intrinsic_dim=2,
            bandwidth=0.15,
            alpha=1.0,
            n_neighbors=8,
            frame_mode="local_pca",
            enforce_so=True,
        ),
        sphere,
    )
    assert bool(res_so.valid)
    model_so = res_so.as_trainable(ConnectionSpectralEmbeddingModel)
    assert model_so.enforce_so is True
    assert model_so.embedding.shape == (80, 3, 2)

    res_id = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            3,
            intrinsic_dim=None,
            bandwidth=0.15,
            alpha=1.0,
            n_neighbors=8,
            frame_mode="identity",
        ),
        sphere,
    )
    model_id = res_id.as_trainable(ConnectionSpectralEmbeddingModel)
    assert bool(res_id.valid)
    assert model_id.intrinsic_dim == 1
    assert model_id.frames is None
    assert model_id.embedding.shape == (80, 3, 1)
    assert abs(float(model_id.eigenvalues[0])) < 1e-10

    # Vector Diffusion Map scaling for diffusion_time > 0.
    t_val = 2.5
    res_vdm = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            4,
            intrinsic_dim=2,
            bandwidth=0.15,
            alpha=1.0,
            n_neighbors=8,
            frame_mode="local_pca",
            diffusion_time=t_val,
        ),
        sphere,
    )
    model_vdm = res_vdm.as_trainable(ConnectionSpectralEmbeddingModel)
    expected_scales = jnp.exp(-t_val * jnp.maximum(model_s2.eigenvalues, 0.0))
    assert jnp.allclose(model_vdm.eigenvalues, model_s2.eigenvalues, atol=1e-12)
    assert jnp.allclose(
        model_vdm.invariant_embedding,
        model_s2.invariant_embedding * expected_scales[None, :],
        atol=1e-12,
    )


def test_connection_spectral_embedding_gauge_invariance_and_transductive_contract() -> (
    None
):
    # Slightly elliptical loop breaks symmetry so leading eigenvalues are simple.
    t = np.linspace(0.0, 2.0 * math.pi, 40, endpoint=False, dtype=np.float64)
    curve = jnp.asarray(
        np.stack((1.4 * np.cos(t), 0.75 * np.sin(t), 0.25 * np.sin(2.0 * t)), axis=-1),
        dtype=jnp.float64,
    )
    # Orthogonal ambient rotation induces arbitrary local frame gauge rotations.
    angle_a, angle_b = 0.73, -1.12
    rot_z = np.array(
        [
            [math.cos(angle_a), -math.sin(angle_a), 0.0],
            [math.sin(angle_a), math.cos(angle_a), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    rot_x = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(angle_b), -math.sin(angle_b)],
            [0.0, math.sin(angle_b), math.cos(angle_b)],
        ],
        dtype=np.float64,
    )
    rot = jnp.asarray(rot_z @ rot_x, dtype=jnp.float64)
    curve_rot = curve @ rot.T

    recipe = ConnectionSpectralEmbeddingRecipe(
        3,
        intrinsic_dim=1,
        bandwidth=0.25,
        alpha=1.0,
        n_neighbors=6,
        frame_mode="local_pca",
        diffusion_time=0.5,
    )
    res_orig = phx.ml.fit(recipe, curve)
    res_rot = phx.ml.fit(recipe, curve_rot)
    m_orig = res_orig.as_trainable(ConnectionSpectralEmbeddingModel)
    m_rot = res_rot.as_trainable(ConnectionSpectralEmbeddingModel)

    assert bool(res_orig.valid) and bool(res_rot.valid)
    assert bool(jnp.all(jnp.isfinite(m_orig.invariant_embedding)))
    assert bool(jnp.all(m_orig.invariant_embedding >= 0.0))
    assert jnp.allclose(
        m_orig.invariant_embedding,
        jnp.linalg.norm(m_orig.embedding, axis=-1),
        atol=1e-13,
    )
    # Eigenvalues and gauge-invariant fiber norms agree under ambient rotation.
    assert jnp.allclose(m_orig.eigenvalues, m_rot.eigenvalues, atol=1e-10)
    assert jnp.allclose(
        m_orig.invariant_embedding, m_rot.invariant_embedding, atol=1e-8, rtol=1e-7
    )

    # Transductive contract refuses out-of-sample calls.
    contract = res_orig.derivative_contract
    assert contract.route is DerivativeRoute.SPECTRAL
    assert contract.level(DerivativeSurface.INPUT) is GradientLevel.NONE
    assert contract.level(DerivativeSurface.MODEL_PARAMETER) is GradientLevel.NONE
    with pytest.raises(ValueError, match="transductive"):
        m_orig(curve[0])


def test_connection_spectral_embedding_case_shape_masks_and_status_codes() -> None:
    sphere = _fibonacci_sphere(30)
    batched = jnp.stack((sphere, sphere * jnp.asarray([1.1, 0.9, 1.0])), axis=0)
    sample_mask = jnp.ones((2, 30), dtype=jnp.bool_).at[0, 29].set(False)
    sample_mask = sample_mask.at[1, 28:].set(False)

    recipe = ConnectionSpectralEmbeddingRecipe(
        2,
        intrinsic_dim=2,
        bandwidth=0.25,
        alpha=1.0,
        n_neighbors=6,
        frame_mode="local_pca",
    )
    result = recipe.fit_batch(MLBatch(batched, sample_mask=sample_mask))
    model = result.as_trainable(ConnectionSpectralEmbeddingModel)

    assert model.case_shape == (2,)
    assert model.embedding.shape == (2, 30, 2, 2)
    assert model.invariant_embedding.shape == (2, 30, 2)
    assert model.frames is not None
    assert model.frames.shape == (2, 30, 3, 2)
    assert jnp.array_equal(result.valid, jnp.asarray([True, True], dtype=jnp.bool_))
    assert bool(jnp.all(model.embedding[0, 29] == 0.0))
    assert bool(jnp.all(model.invariant_embedding[1, 28:] == 0.0))
    assert bool(jnp.all(model.frames[0, 29] == 0.0))

    # Insufficient active samples -> ML_INSUFFICIENT_DATA.
    few_mask = jnp.zeros((30,), dtype=jnp.bool_).at[:4].set(True)
    insufficient = recipe.fit_batch(MLBatch(sphere, sample_mask=few_mask))
    assert not bool(insufficient.valid)
    assert int(insufficient.status) == ML_INSUFFICIENT_DATA

    # Active NaN -> ML_NONFINITE.
    nan_sphere = sphere.at[2, 1].set(jnp.nan)
    nonfinite = recipe.fit_batch(MLBatch(nan_sphere))
    assert not bool(nonfinite.valid)
    assert int(nonfinite.status) == ML_NONFINITE

    # Disconnected clusters -> ML_INFEASIBLE.
    cluster_a = _uniform_circle(10)
    cluster_b = cluster_a + jnp.asarray([20.0, 0.0], dtype=jnp.float64)
    disconnected = jnp.concatenate((cluster_a, cluster_b), axis=0)
    infeasible = ConnectionSpectralEmbeddingRecipe(
        2,
        intrinsic_dim=1,
        bandwidth=0.2,
        n_neighbors=3,
    ).fit_batch(MLBatch(disconnected))
    assert not bool(infeasible.valid)
    assert int(infeasible.status) == ML_INFEASIBLE
    assert int(infeasible.diagnostics.connected_components) == 2


def test_connection_spectral_embedding_large_matrix_free_lobpcg_path() -> None:
    # n * m = 520 * 2 = 1040 > 1024 triggers the matrix-free SheafLaplacianOperator LOBPCG path.
    sphere = _fibonacci_sphere(520)
    result = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            3,
            intrinsic_dim=2,
            bandwidth=0.05,
            alpha=1.0,
            n_neighbors=10,
            frame_mode="local_pca",
            diffusion_time=0.25,
        ),
        sphere,
    )
    model = result.as_trainable(ConnectionSpectralEmbeddingModel)
    assert bool(result.valid)
    assert int(result.status) == ML_SUCCESS
    assert model.embedding.shape == (520, 3, 2)
    assert model.invariant_embedding.shape == (520, 3)
    assert model.frames is not None
    assert model.frames.shape == (520, 3, 2)
    assert float(model.eigenvalues[0]) > 1e-3
    assert float(result.diagnostics.residual) < 1e-5
    assert jnp.allclose(
        model.invariant_embedding,
        jnp.linalg.norm(model.embedding, axis=-1),
        atol=1e-12,
    )


def test_diffusion_and_connection_artifacts_and_fixed_roles(tmp_path: Path) -> None:
    circle = _uniform_circle(24)
    sphere = _fibonacci_sphere(28)

    # 1. Smooth DiffusionMapModel artifact round-trip and role checks.
    res_dm = phx.ml.fit(DiffusionMapRecipe(2, bandwidth=0.2, alpha=1.0), circle)
    model_dm = res_dm.as_trainable(DiffusionMapModel)
    roles_dm = require_parameter_roles(model_dm, context="DiffusionMapModel")
    assert set(roles_dm.roles) == {ArrayRole.FIXED}
    assert jax.tree_util.tree_leaves(partition_parameters(model_dm)[0]) == []

    dm_path = tmp_path / "diffusion_map.phxml"
    save_ml_artifact(dm_path, model_dm, fit_result=res_dm)
    restored_dm_art = read_ml_artifact(dm_path)
    loaded_dm = load_ml_model(dm_path)
    assert isinstance(loaded_dm, DiffusionMapModel)
    assert restored_dm_art.manifest.derivative_contract == res_dm.derivative_contract
    assert jnp.allclose(loaded_dm(circle[:4]), model_dm(circle[:4]), atol=1e-12)
    assert jnp.allclose(loaded_dm.embedding, model_dm.embedding, atol=1e-12)

    # 2. kNN DiffusionMapModel artifact round-trip.
    res_knn = phx.ml.fit(
        DiffusionMapRecipe(2, bandwidth=0.2, alpha=0.5, n_neighbors=6), circle
    )
    model_knn = res_knn.as_trainable(DiffusionMapModel)
    knn_path = tmp_path / "diffusion_map_knn.phxml"
    save_ml_artifact(knn_path, model_knn, fit_result=res_knn)
    loaded_knn = load_ml_model(knn_path)
    assert isinstance(loaded_knn, DiffusionMapModel)
    assert loaded_knn.n_neighbors == 6
    assert jnp.allclose(loaded_knn(circle[:4]), model_knn(circle[:4]), atol=1e-12)

    # 3. ConnectionSpectralEmbeddingModel (local_pca) artifact round-trip and role checks.
    res_cs = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            2, intrinsic_dim=2, bandwidth=0.25, n_neighbors=6, frame_mode="local_pca"
        ),
        sphere,
    )
    model_cs = res_cs.as_trainable(ConnectionSpectralEmbeddingModel)
    roles_cs = require_parameter_roles(
        model_cs, context="ConnectionSpectralEmbeddingModel"
    )
    assert set(roles_cs.roles) == {ArrayRole.FIXED}
    assert jax.tree_util.tree_leaves(partition_parameters(model_cs)[0]) == []

    cs_path = tmp_path / "connection_pca.phxml"
    save_ml_artifact(cs_path, model_cs, fit_result=res_cs)
    restored_cs_art = read_ml_artifact(cs_path)
    loaded_cs = load_ml_model(cs_path)
    assert isinstance(loaded_cs, ConnectionSpectralEmbeddingModel)
    assert restored_cs_art.manifest.derivative_contract == res_cs.derivative_contract
    assert jnp.allclose(loaded_cs.embedding, model_cs.embedding, atol=1e-12)
    assert jnp.allclose(
        loaded_cs.invariant_embedding, model_cs.invariant_embedding, atol=1e-12
    )
    assert loaded_cs.frames is not None and model_cs.frames is not None
    assert jnp.allclose(loaded_cs.frames, model_cs.frames, atol=1e-12)

    # 4. ConnectionSpectralEmbeddingModel (identity, frames=None) artifact round-trip.
    res_id = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            2, bandwidth=0.25, n_neighbors=6, frame_mode="identity"
        ),
        sphere,
    )
    model_id = res_id.as_trainable(ConnectionSpectralEmbeddingModel)
    id_path = tmp_path / "connection_identity.phxml"
    save_ml_artifact(id_path, model_id, fit_result=res_id)
    loaded_id = load_ml_model(id_path)
    assert isinstance(loaded_id, ConnectionSpectralEmbeddingModel)
    assert loaded_id.frames is None
    assert jnp.allclose(loaded_id.embedding, model_id.embedding, atol=1e-12)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["f32", "f64"])
def test_diffusion_and_connection_preserve_explicit_dtypes(dtype: DTypeLike) -> None:
    circle = _uniform_circle(24, dtype=dtype)
    sphere = _fibonacci_sphere(28, dtype=dtype)

    dm_res = phx.ml.fit(DiffusionMapRecipe(2, bandwidth=0.2, alpha=1.0), circle)
    dm_model = dm_res.as_trainable(DiffusionMapModel)
    assert dm_model.embedding.dtype == dtype
    assert dm_model(circle[:3]).dtype == dtype

    cs_res = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            2, intrinsic_dim=2, bandwidth=0.25, n_neighbors=6
        ),
        sphere,
    )
    cs_model = cs_res.as_trainable(ConnectionSpectralEmbeddingModel)
    assert cs_model.embedding.dtype == dtype
    assert cs_model.invariant_embedding.dtype == dtype


def test_diffusion_and_connection_validation_contracts() -> None:
    with pytest.raises(ValueError, match="n_components"):
        DiffusionMapRecipe(0)
    with pytest.raises(ValueError, match="bandwidth"):
        DiffusionMapRecipe(2, bandwidth=0.0)
    with pytest.raises(ValueError, match="alpha"):
        DiffusionMapRecipe(2, alpha=1.5)
    with pytest.raises(ValueError, match="diffusion_time"):
        DiffusionMapRecipe(2, diffusion_time=-0.1)
    with pytest.raises(ValueError, match="n_neighbors"):
        DiffusionMapRecipe(2, n_neighbors=0)
    with pytest.raises(ValueError, match="eigenvector_eps"):
        DiffusionMapRecipe(2, eigenvector_eps=0.0)

    with pytest.raises(ValueError, match="frame_mode"):
        ConnectionSpectralEmbeddingRecipe(
            2,
            frame_mode="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(TypeError, match="enforce_so"):
        ConnectionSpectralEmbeddingRecipe(
            2,
            enforce_so=1,  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="intrinsic_dim"):
        ConnectionSpectralEmbeddingRecipe(
            2, intrinsic_dim=2, n_neighbors=3, frame_mode="local_pca"
        ).fit_batch(MLBatch(_uniform_circle(12)))
    with pytest.raises(TypeError, match="real features"):
        complex_pts = _uniform_circle(12) + 0.1j * _uniform_circle(12)
        ConnectionSpectralEmbeddingRecipe(2, intrinsic_dim=1, n_neighbors=3).fit_batch(
            MLBatch(complex_pts)
        )
    with pytest.raises(ValueError, match="n_neighbors"):
        ConnectionSpectralEmbeddingRecipe(
            2, intrinsic_dim=2, n_neighbors=1, frame_mode="local_pca"
        ).fit_batch(MLBatch(_fibonacci_sphere(12)))


def test_diffusion_map_negative_eigenvalue_nystrom_signed_clamping() -> None:
    points = _uniform_circle(10)
    result = phx.ml.fit(
        DiffusionMapRecipe(
            9,
            bandwidth=5.0,
            alpha=0.0,
            diffusion_time=0.0,
            n_neighbors=2,
        ),
        points,
    )
    model = result.as_trainable(DiffusionMapModel)

    assert bool(result.valid)
    assert int(result.status) == ML_SUCCESS
    assert bool(jnp.any(model.eigenvalues < -0.1))

    # Signed denominator clamping prevents 1e10 blowup when eigenvalues are negative.
    knn_out = model(points)
    assert bool(jnp.all(jnp.isfinite(knn_out)))
    assert float(jnp.max(jnp.abs(knn_out))) < 5.0

    # Evaluating over the exact 3-point training support (self + 2 circle neighbors)
    # reproduces every mode — including negative-eigenvalue modes — to machine precision.
    exact_support = DiffusionMapModel(
        model.training_points,
        model.training_mask,
        model.feature_mask,
        model.density,
        model.degree,
        model.eigenvalues,
        model.eigenvectors,
        model.embedding,
        bandwidth=model.bandwidth,
        alpha=model.alpha,
        diffusion_time=model.diffusion_time,
        n_neighbors=3,
        eigenvector_eps=model.eigenvector_eps,
        case_shape=model.case_shape,
    )
    interpolated = exact_support(points)
    assert bool(jnp.all(jnp.isfinite(interpolated)))
    assert jnp.allclose(interpolated, model.embedding, atol=1e-12, rtol=1e-12)


def test_diffusion_map_refuses_complex_queries_on_real_model() -> None:
    circle = _uniform_circle(16)
    model = phx.ml.fit(DiffusionMapRecipe(2, bandwidth=0.2), circle).as_trainable(
        DiffusionMapModel
    )
    complex_queries = circle[:3] + 0.1j * circle[:3]
    with pytest.raises(TypeError, match="complex"):
        model(complex_queries)


def test_connection_spectral_embedding_float32_large_lobpcg_converges() -> None:
    sphere = _fibonacci_sphere(520, dtype=jnp.float32)
    result = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            3,
            intrinsic_dim=2,
            bandwidth=0.05,
            alpha=1.0,
            n_neighbors=10,
            frame_mode="local_pca",
            diffusion_time=0.25,
        ),
        sphere,
    )
    model = result.as_trainable(ConnectionSpectralEmbeddingModel)
    assert bool(result.valid)
    assert int(result.status) == ML_SUCCESS
    assert bool(result.diagnostics.converged)
    assert model.embedding.dtype == jnp.float32
    assert model.embedding.shape == (520, 3, 2)
    assert float(model.eigenvalues[0]) > 1e-3
    assert float(result.diagnostics.residual) < 1e-4
    assert jnp.allclose(
        model.invariant_embedding,
        jnp.linalg.norm(model.embedding, axis=-1),
        atol=1e-5,
    )


def test_connection_spectral_embedding_zero_degree_underflow_reports_infeasible() -> None:
    # Tiny bandwidth underflows all edge weights to zero on both dense and large paths.
    dense_res = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            2,
            intrinsic_dim=2,
            bandwidth=1e-6,
            alpha=1.0,
            n_neighbors=6,
            frame_mode="local_pca",
        ),
        _fibonacci_sphere(40),
    )
    assert not bool(dense_res.valid)
    assert int(dense_res.status) == ML_INFEASIBLE

    large_res = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            2,
            intrinsic_dim=2,
            bandwidth=1e-6,
            alpha=1.0,
            n_neighbors=10,
            frame_mode="local_pca",
        ),
        _fibonacci_sphere(520),
    )
    assert not bool(large_res.valid)
    assert int(large_res.status) == ML_INFEASIBLE


def test_connection_spectral_embedding_rank_deficient_frames_report_status() -> None:
    t_dense = jnp.linspace(0.0, 1.0, 24, dtype=jnp.float64)
    line_dense = jnp.stack((t_dense, 2.0 * t_dense, -0.5 * t_dense), axis=-1)
    dense_res = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            2,
            intrinsic_dim=2,
            bandwidth=0.2,
            alpha=1.0,
            n_neighbors=4,
            frame_mode="local_pca",
        ),
        line_dense,
    )
    assert not bool(dense_res.valid)
    assert int(dense_res.status) == ML_RANK_DEFICIENT

    # Identity frames do not perform local PCA and remain valid on collinear points.
    id_res = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            2,
            intrinsic_dim=2,
            bandwidth=0.2,
            alpha=1.0,
            n_neighbors=4,
            frame_mode="identity",
        ),
        line_dense,
    )
    assert bool(id_res.valid)
    assert int(id_res.status) == ML_SUCCESS

    # Large matrix-free route also propagates frame rank deficiency.
    t_large = jnp.linspace(0.0, 1.0, 520, dtype=jnp.float64)
    line_large = jnp.stack((t_large, 2.0 * t_large, -0.5 * t_large), axis=-1)
    large_res = phx.ml.fit(
        ConnectionSpectralEmbeddingRecipe(
            2,
            intrinsic_dim=2,
            bandwidth=0.05,
            alpha=1.0,
            n_neighbors=10,
            frame_mode="local_pca",
        ),
        line_large,
    )
    assert not bool(large_res.valid)
    assert int(large_res.status) == ML_RANK_DEFICIENT


def test_connection_spectral_embedding_empty_case_shape_on_lobpcg_path() -> None:
    empty_large = jnp.zeros((0, 520, 3), dtype=jnp.float64)
    res_pca = ConnectionSpectralEmbeddingRecipe(
        3,
        intrinsic_dim=2,
        bandwidth=0.05,
        n_neighbors=10,
        frame_mode="local_pca",
    ).fit_batch(MLBatch(empty_large))
    model_pca = res_pca.as_trainable(ConnectionSpectralEmbeddingModel)
    assert model_pca.case_shape == (0,)
    assert model_pca.embedding.shape == (0, 520, 3, 2)
    assert model_pca.invariant_embedding.shape == (0, 520, 3)
    assert model_pca.frames is not None
    assert model_pca.frames.shape == (0, 520, 3, 2)
    assert res_pca.valid.shape == (0,)
    assert res_pca.status.shape == (0,)

    res_id = ConnectionSpectralEmbeddingRecipe(
        3,
        intrinsic_dim=2,
        bandwidth=0.05,
        n_neighbors=10,
        frame_mode="identity",
    ).fit_batch(MLBatch(empty_large))
    model_id = res_id.as_trainable(ConnectionSpectralEmbeddingModel)
    assert model_id.frames is None
    assert model_id.embedding.shape == (0, 520, 3, 2)


@pytest.mark.strict_jax
def test_batched_neighbor_graph_and_manifold_embeddings_under_strict_jax() -> None:
    sphere = _fibonacci_sphere(24)
    scale = jnp.asarray([[1.1, 0.9, 1.0]], dtype=jnp.float64)
    batched = jnp.stack((sphere, sphere * scale), axis=0)
    active = jnp.ones((2, 24), dtype=jnp.bool_)

    graph = build_neighbor_graph(batched, active, n_neighbors=6)
    assert graph.adjacency.shape == (2, 24, 24)
    assert jnp.array_equal(graph.components, jnp.asarray([1, 1], dtype=jnp.int32))

    dm_res = DiffusionMapRecipe(2, bandwidth=0.25, n_neighbors=6).fit_batch(
        MLBatch(batched)
    )
    assert jnp.array_equal(dm_res.valid, jnp.asarray([True, True], dtype=jnp.bool_))

    cs_res = ConnectionSpectralEmbeddingRecipe(
        2, intrinsic_dim=2, bandwidth=0.25, n_neighbors=6, frame_mode="local_pca"
    ).fit_batch(MLBatch(batched))
    assert jnp.array_equal(cs_res.valid, jnp.asarray([True, True], dtype=jnp.bool_))
