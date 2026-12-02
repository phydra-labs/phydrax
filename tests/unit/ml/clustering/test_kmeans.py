#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import jax
import jax.numpy as jnp
import pytest

from phydrax import (
    DERIVATIVE_UNSUPPORTED,
    DerivativeRoute,
    DerivativeSurface,
    DifferentiationRequest,
    GradientLevel,
)
from phydrax.ml import (
    fit,
    ML_INSUFFICIENT_DATA,
    ML_NONCONVERGED,
    ML_NONFINITE,
    ML_SUCCESS,
    MLBatch,
)
from phydrax.ml.clustering import (
    HardClusterModel,
    KMeans,
    KMedoids,
    MiniBatchKMeans,
    SoftClusterModel,
    SoftKMeans,
    StreamingKMeans,
)
from phydrax.sparse import RelationAccumulation


def test_kmeans_preserves_case_sample_feature_and_ignored_target_axes() -> None:
    features = jnp.array(
        [
            [[-3.0], [3.0], [-2.0], [2.0]],
            [[10.0], [20.0], [11.0], [19.0]],
        ]
    )
    targets = jnp.arange(16.0).reshape(2, 4, 2)
    recipe = KMeans(2, initialization="first", tolerance=1e-6)
    result = recipe.fit_batch(MLBatch(features, targets))
    model = result.as_trainable()

    assert result.status.shape == (2,)
    assert jnp.all(result.status == ML_SUCCESS)
    # ty: ignore[unresolved-attribute]
    assert model.centers.shape == (2, 2, 1)
    assert jnp.allclose(
        # ty: ignore[unresolved-attribute]
        model.centers,
        jnp.array([[[-2.5], [2.5]], [[10.5], [19.5]]]),
        atol=1e-5,
    )
    expected = jnp.array([[0, 1, 0, 1], [0, 1, 0, 1]], dtype=jnp.int32)
    assert jnp.array_equal(result.model(features), expected)
    assert jnp.array_equal(model(features), expected)
    assert recipe.cluster_count == 2


def test_kmeans_supports_complex_features_with_real_distances_and_centers() -> None:
    features = jnp.array([[-2.0 + 1.0j], [2.0 - 1.0j], [-1.0 + 1.0j], [1.0 - 1.0j]])
    result = KMeans(2, initialization="first").fit_batch(MLBatch(features))
    model = result.as_trainable()

    assert result.status == ML_SUCCESS
    # ty: ignore[unresolved-attribute]
    assert jnp.issubdtype(model.centers.dtype, jnp.complexfloating)
    # ty: ignore[unresolved-attribute]
    assert jnp.allclose(model.centers, jnp.array([[-1.5 + 1.0j], [1.5 - 1.0j]]))
    assert jnp.array_equal(model(features), jnp.array([0, 1, 0, 1]))


def test_kmeans_reports_empty_underfull_nonfinite_and_nonconverged_cases() -> None:
    constant = KMeans(
        2, initialization="first", empty_policy="error", max_iterations=3
    ).fit_batch(MLBatch(jnp.ones((3, 1))))
    empty = KMeans(1, initialization="first").fit_batch(
        MLBatch(jnp.arange(3.0)[:, None], sample_mask=jnp.zeros(3, dtype=jnp.bool_))
    )
    singleton = KMeans(1, initialization="first").fit_batch(MLBatch(jnp.array([[4.0]])))
    nonfinite = KMeans(1, initialization="first").fit_batch(
        MLBatch(jnp.array([[0.0], [jnp.nan], [1.0]]))
    )
    nonconverged = KMeans(
        2, initialization="first", max_iterations=1, tolerance=0.0
    ).fit_batch(MLBatch(jnp.array([[0.0], [10.0], [1.0], [9.0]])))

    assert constant.status == ML_INSUFFICIENT_DATA
    assert constant.diagnostics.empty_clusters_seen
    assert empty.status == ML_INSUFFICIENT_DATA
    assert singleton.status == ML_SUCCESS
    assert nonfinite.status == ML_NONFINITE
    assert nonconverged.status == ML_NONCONVERGED
    assert not nonconverged.diagnostics.converged

    with pytest.raises(ValueError, match="sample capacity"):
        KMeans(4, initialization="first").fit_batch(MLBatch(jnp.ones((3, 1))))


def test_kmeans_product_weights_sample_and_feature_masks_route_to_the_fit() -> None:
    features = jnp.array([[0.0], [10.0], [100.0], [999.0]])
    batch = MLBatch(
        features,
        jnp.arange(4.0),
        feature_mask=jnp.array([[True], [True], [True], [False]]),
        sample_mask=jnp.array([True, True, False, True]),
        sample_weight=jnp.array([1.0, 3.0, 99.0, 7.0]),
        measure_weight=jnp.array([2.0, 1.0, 5.0, 11.0]),
    )
    product = KMeans(1, initialization="first", weight_policy="product").fit_batch(batch)
    statistical = KMeans(
        1, initialization="first", weight_policy="statistical"
    ).fit_batch(batch)

    assert product.status == ML_SUCCESS
    # ty: ignore[unresolved-attribute]
    assert jnp.allclose(product.as_trainable().centers[0, 0], 6.0, atol=1e-6)
    # ty: ignore[unresolved-attribute]
    assert jnp.allclose(statistical.as_trainable().centers[0, 0], 7.5, atol=1e-6)
    assert jnp.allclose(product.diagnostics.cluster_mass, jnp.array([5.0]))
    assert jnp.allclose(product.diagnostics.effective_samples, 25.0 / 13.0)


def test_hard_and_soft_cluster_models_have_exact_ties_and_distinct_gradients() -> None:
    centers = jnp.array([[-1.0], [1.0]])
    active = jnp.array([True, True])
    hard = HardClusterModel(centers, active, method="test-hard")
    soft = SoftClusterModel(centers, active, 0.5, method="test-soft")
    midpoint = jnp.array([0.0])

    assert hard(midpoint) == 0
    assert jnp.array_equal(hard(jnp.array([[-0.2], [0.0], [0.2]])), jnp.array([0, 0, 1]))
    assert jnp.allclose(soft(midpoint), jnp.array([0.5, 0.5]), atol=1e-7)
    assert soft.hard_labels(midpoint) == 0
    assert jnp.array_equal(
        jax.grad(lambda point: hard(point).astype(jnp.float32))(midpoint),
        jnp.zeros_like(midpoint),
    )
    soft_gradient = jax.grad(lambda point: soft(point)[0])(midpoint)
    assert jnp.all(jnp.isfinite(soft_gradient))
    assert jnp.any(soft_gradient != 0.0)
    assert jnp.allclose(jax.jit(soft)(midpoint), soft(midpoint))
    assert jax.vmap(soft)(jnp.array([[-0.5], [0.5]])).shape == (2, 2)


def test_soft_kmeans_exercises_declared_prediction_and_fit_gradients() -> None:
    features = jnp.array([[-2.0], [2.0], [-1.5], [1.5]])
    weights = jnp.array([1.0, 1.2, 0.9, 1.1])
    point = jnp.array([0.25])
    recipe = SoftKMeans(
        2,
        temperature=0.8,
        max_iterations=5,
        tolerance=1e6,
        initialization="first",
    )
    result = recipe.fit_batch(MLBatch(features, sample_weight=weights))
    model = result.as_trainable()

    feature_gradient = jax.grad(
        lambda values: recipe.fit_batch(
            MLBatch(values, sample_weight=weights)
        ).as_trainable()(point)[0]
    )(features)
    weight_gradient = jax.grad(
        lambda value: recipe.fit_batch(
            MLBatch(features, sample_weight=value)
        ).as_trainable()(point)[0]
    )(weights)
    parameter_gradient = jax.grad(
        lambda centers: SoftClusterModel(
            centers,
            # ty: ignore[unresolved-attribute]
            model.active_clusters,
            # ty: ignore[unresolved-attribute]
            model.temperature,
            method="parameter-gradient",
        )(point)[0]
        # ty: ignore[unresolved-attribute]
    )(model.centers)
    temperature_gradient = jax.grad(
        lambda temperature: (
            SoftKMeans(
                2,
                temperature=temperature,
                max_iterations=5,
                tolerance=1e6,
                initialization="first",
            )
            .fit_batch(MLBatch(features, sample_weight=weights))
            .as_trainable()(point)[0]
        )
    )(jnp.asarray(0.8))

    assert result.status == ML_SUCCESS
    contract = result.derivative_contract
    assert contract.level(DerivativeSurface.INPUT) is GradientLevel.SMOOTH
    assert contract.level(DerivativeSurface.MODEL_PARAMETER) is GradientLevel.SMOOTH
    assert contract.level(DerivativeSurface.FIT_FEATURES) is GradientLevel.CONDITIONAL
    assert contract.level(DerivativeSurface.FIT_WEIGHTS) is GradientLevel.CONDITIONAL
    assert (
        contract.level(DerivativeSurface.FIT_HYPERPARAMETERS) is GradientLevel.CONDITIONAL
    )
    assert contract.route is DerivativeRoute.UNROLLED
    assert jnp.all(jnp.isfinite(jax.grad(lambda value: model(value)[0])(point)))
    assert jnp.all(jnp.isfinite(parameter_gradient))
    assert jnp.all(jnp.isfinite(feature_gradient))
    assert jnp.all(jnp.isfinite(weight_gradient))
    assert jnp.isfinite(temperature_gradient)


def test_derivative_admission_distinguishes_hard_and_soft_fits() -> None:
    features = jnp.asarray([[-2.0], [2.0], [-1.5], [1.5]])
    request = DifferentiationRequest((DerivativeSurface.FIT_FEATURES,))
    hard = KMeans(2, initialization="first").fit_batch(MLBatch(features))
    soft = SoftKMeans(
        2,
        temperature=0.8,
        max_iterations=4,
        tolerance=1e6,
        initialization="first",
    ).fit_batch(MLBatch(features))

    hard_admission = hard.derivative_admission(request)
    soft_admission = soft.require_derivative(request)

    assert not hard_admission.supported
    assert hard_admission.status == DERIVATIVE_UNSUPPORTED
    assert "surface-unsupported:fit-features" in hard_admission.reasons
    assert soft_admission.supported
    assert (
        soft_admission.level(DerivativeSurface.FIT_FEATURES) is GradientLevel.CONDITIONAL
    )
    assert soft_admission.route is DerivativeRoute.UNROLLED
    with pytest.raises(ValueError, match=DERIVATIVE_UNSUPPORTED):
        hard.require_derivative(request)
    with pytest.raises(ValueError, match=DERIVATIVE_UNSUPPORTED):
        fit(
            KMeans(2, initialization="first"),
            features,
            derivative_request=request,
        )


def test_kmedoids_returns_observations_and_uses_deterministic_manhattan_ties() -> None:
    features = jnp.array([[0.0], [9.0], [2.0], [10.0]])
    result = KMedoids(
        2, metric="manhattan", initialization="first", max_iterations=16
    ).fit_batch(MLBatch(features))
    model = result.as_trainable()

    assert result.status == ML_SUCCESS
    # ty: ignore[unresolved-attribute]
    assert jnp.allclose(model.centers, jnp.array([[0.0], [9.0]]))
    assert jnp.array_equal(model(features), jnp.array([0, 1, 0, 1]))
    assert jnp.all(
        # ty: ignore[unresolved-attribute]
        jnp.any(model.centers[:, None, :] == features[None, :, :], axis=(1, 2))
    )
    assert result.derivative_contract.route is DerivativeRoute.STOPPED
    assert result.derivative_contract.level(DerivativeSurface.INPUT) is (
        GradientLevel.NONE
    )


def test_minibatch_kmeans_requires_a_key_and_replays_it_exactly() -> None:
    features = jnp.array([[-3.0], [3.0], [-2.0], [2.0], [-1.0], [1.0]])
    recipe = MiniBatchKMeans(2, batch_size=3, initialization="random", tolerance=1.0)

    with pytest.raises(ValueError, match="explicit JAX key"):
        recipe.fit_batch(MLBatch(features))

    key = jax.random.key(17)
    first = recipe.fit_batch(MLBatch(features), key=key)
    second = recipe.fit_batch(MLBatch(features), key=key)

    assert first.status == ML_SUCCESS
    # ty: ignore[unresolved-attribute]
    assert jnp.array_equal(first.as_trainable().centers, second.as_trainable().centers)
    assert jnp.array_equal(first.model(features), second.model(features))
    assert first.derivative_contract.route is DerivativeRoute.STOPPED
    assert "explicit random key" in first.derivative_contract.conditions


def test_streaming_kmeans_updates_immutably_with_hard_and_soft_models() -> None:
    state = StreamingKMeans(jnp.array([[0.0], [10.0]]))
    updated = state.update(
        jnp.array([[2.0], [8.0], [100.0]]),
        weights=jnp.array([1.0, 1.0, 50.0]),
        mask=jnp.array([True, True, False]),
    )

    assert jnp.array_equal(state.centers, jnp.array([[0.0], [10.0]]))
    assert jnp.array_equal(state.cluster_mass, jnp.zeros(2))
    assert jnp.allclose(updated.centers, jnp.array([[2.0], [8.0]]))
    assert jnp.allclose(updated.cluster_mass, jnp.ones(2))
    assert updated.updates == 1
    assert jnp.array_equal(updated.model()(jnp.array([[1.0], [9.0]])), jnp.array([0, 1]))
    probability = updated.model(temperature=0.5)(jnp.array([[1.0], [9.0]]))
    assert probability.shape == (2, 2)
    assert jnp.allclose(jnp.sum(probability, axis=-1), 1.0)


def test_case_bound_models_reject_missing_or_wrong_case_axes() -> None:
    cases = jnp.array(
        [
            [[-2.0], [2.0], [-1.0], [1.0]],
            [[8.0], [12.0], [9.0], [11.0]],
        ]
    )
    model = KMeans(2, initialization="first").fit_batch(MLBatch(cases)).as_trainable()

    with pytest.raises(ValueError, match="case"):
        model(jnp.array([0.0]))
    with pytest.raises(ValueError, match="case"):
        model(jnp.zeros((3, 1)))


@pytest.mark.parametrize("accumulation", ["fast", "deterministic", "compensated"])
def test_kmeans_accumulation_modes(accumulation: RelationAccumulation) -> None:
    features = jnp.asarray([[-10.0], [10.0], [-9.0], [9.0]], dtype=jnp.float64)
    batch = MLBatch(features)
    baseline = KMeans(2, initialization="first").fit_batch(batch)
    recipe = KMeans(2, initialization="first", accumulation=accumulation)
    result = recipe.fit_batch(batch)
    repeat = recipe.fit_batch(batch)
    assert jnp.allclose(result.as_trainable().centers, baseline.as_trainable().centers)  # ty: ignore[unresolved-attribute]
    assert jnp.array_equal(result.model(features), baseline.model(features))
    if accumulation == "deterministic":
        assert jnp.array_equal(
            result.as_trainable().centers,  # ty: ignore[unresolved-attribute]
            repeat.as_trainable().centers,  # ty: ignore[unresolved-attribute]
        )


@pytest.mark.parametrize("accumulation", ["fast", "deterministic", "compensated"])
def test_streaming_accumulation_modes(accumulation: RelationAccumulation) -> None:
    state = StreamingKMeans(jnp.asarray([[0.0], [10.0]], dtype=jnp.float64))
    x = jnp.asarray([[1.0], [2.0], [8.0], [9.0]], dtype=jnp.float64)
    baseline = state.update(x)
    actual = state.update(x, accumulation=accumulation)
    assert jnp.allclose(actual.centers, baseline.centers)
    assert jnp.allclose(actual.cluster_mass, baseline.cluster_mass)


def test_hard_cluster_prediction_stable_and_masked_across_tiles() -> None:
    import numpy as np

    centers = np.arange(2048, dtype=np.float64)[:, None]
    centers[1] = centers[0]
    active = np.ones(2048, dtype=np.bool_)
    active[2] = False
    # 2048 queries against 2048 centers exceed one 64 MiB assignment tile.
    query = np.concatenate(
        (
            np.asarray([[0.0], [2.0], [1024.5], [2047.0]], dtype=np.float64),
            np.linspace(-3.0, 2050.0, 2044, dtype=np.float64)[:, None],
        )
    )
    model = HardClusterModel(jnp.asarray(centers), jnp.asarray(active), method="k-means")
    distance = np.square(query - centers.T)
    distance[:, ~active] = np.inf
    np.testing.assert_array_equal(model(jnp.asarray(query)), np.argmin(distance, axis=-1))
    np.testing.assert_array_equal(model.distances(jnp.asarray(query)), distance)
