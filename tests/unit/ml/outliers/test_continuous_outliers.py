#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

from phydrax import DerivativeSurface, GradientLevel
from phydrax.ml import ML_INSUFFICIENT_DATA, ML_NONCONVERGED, MLBatch, SparseFeatures
from phydrax.ml.outliers import (
    CovarianceOutlierModel,
    CovarianceOutlierRecipe,
    EllipticEnvelopeModel,
    EllipticEnvelopeRecipe,
    KernelDensityOutlierModel,
    KernelDensityOutlierRecipe,
    RobustNoveltyModel,
    RobustNoveltyRecipe,
)


def _features() -> Any:
    return jnp.array(
        [
            [-1.8, -0.4],
            [-1.0, 0.7],
            [-0.5, -0.8],
            [0.1, 0.2],
            [0.7, 0.9],
            [1.3, -0.5],
            [2.0, 0.4],
            [4.5, 4.0],
        ]
    )


def _recipes_and_models() -> Any:
    return [
        (
            CovarianceOutlierRecipe(contamination=0.25, shrinkage=0.1),
            CovarianceOutlierModel,
            GradientLevel.CONDITIONAL,
        ),
        (
            EllipticEnvelopeRecipe(contamination=0.25, iterations=3, tolerance=1e6),
            EllipticEnvelopeModel,
            GradientLevel.CONDITIONAL,
        ),
        (
            KernelDensityOutlierRecipe(bandwidth=0.8, contamination=0.25),
            KernelDensityOutlierModel,
            GradientLevel.SMOOTH,
        ),
        (
            RobustNoveltyRecipe(contamination=0.25, iterations=3, tolerance=1e6),
            RobustNoveltyModel,
            GradientLevel.CONDITIONAL,
        ),
    ]


def test_continuous_outlier_models_have_score_prediction_membership_and_frozen_execution_contracts() -> (
    None
):
    for recipe, model_type, hyper_gradient in _recipes_and_models():
        features = _features()
        result = recipe.fit_batch(MLBatch(features))
        model = result.as_trainable()
        points = jnp.array([[-0.2, 0.1], [5.0, 4.5]])
        scores = model(points)
        frozen_scores = result.model(points)
        predictions = model.predict(points)
        memberships = model.smooth_membership(points, temperature=0.4)

        assert isinstance(model, model_type)
        assert scores.shape == (2,)
        assert predictions.shape == (2,)
        assert predictions.dtype == jnp.bool_
        assert memberships.shape == (2,)
        assert jnp.all(jnp.isfinite(scores))
        assert jnp.all((memberships >= 0.0) & (memberships <= 1.0))
        assert jnp.array_equal(memberships > 0.5, predictions)
        assert jnp.allclose(frozen_scores, scores)
        assert result.diagnostics.threshold.shape == ()
        assert jnp.allclose(result.diagnostics.threshold, model.threshold)
        assert result.diagnostics.score_minimum <= result.diagnostics.threshold
        assert result.diagnostics.threshold <= result.diagnostics.score_maximum
        contract = result.derivative_contract
        assert contract.level(DerivativeSurface.INPUT) is GradientLevel.SMOOTH
        assert contract.level(DerivativeSurface.MODEL_PARAMETER) is GradientLevel.SMOOTH
        assert contract.level(DerivativeSurface.FIT_FEATURES) is GradientLevel.CONDITIONAL
        assert contract.level(DerivativeSurface.FIT_TARGETS) is GradientLevel.NONE
        assert contract.level(DerivativeSurface.FIT_WEIGHTS) is GradientLevel.CONDITIONAL
        assert contract.level(DerivativeSurface.FIT_HYPERPARAMETERS) is hyper_gradient
        assert "predict" in contract.nondifferentiable_outputs


def test_continuous_outlier_scores_are_jittable_and_vmappable() -> None:
    features = _features()
    points = jnp.array([[-0.2, 0.1], [0.8, -0.4], [3.0, 2.5]])

    for recipe, _model_type, _hyper_gradient in _recipes_and_models():
        model = recipe.fit_batch(MLBatch(features)).as_trainable()
        assert jax.jit(model)(points).shape == (3,)
        assert jax.vmap(model)(points).shape == (3,)
        assert jnp.all(jnp.isfinite(jax.jit(model)(points)))


def test_continuous_outlier_invalid_statuses_are_declared_values() -> None:
    features = _features()
    insufficient_mask = jnp.array([True, True, False, False, False, False, False, False])
    insufficient = CovarianceOutlierRecipe(contamination=0.25).fit_batch(
        MLBatch(features, sample_mask=insufficient_mask)
    )
    nonconverged = RobustNoveltyRecipe(
        contamination=0.25, iterations=1, tolerance=1e-30
    ).fit_batch(MLBatch(features))

    assert not insufficient.valid
    assert insufficient.status == ML_INSUFFICIENT_DATA
    assert not nonconverged.valid
    assert nonconverged.status == ML_NONCONVERGED


def test_continuous_outliers_support_complex_geometry_with_real_scores() -> None:
    base = _features()
    complex_features = base + 1j * jnp.flip(base, axis=-1) * 0.2
    point = jnp.array([0.2 + 0.1j, -0.3 + 0.05j])

    for recipe, _model_type, _hyper_gradient in _recipes_and_models():
        model = recipe.fit_batch(MLBatch(complex_features)).as_trainable()
        score = model(point)
        assert score.shape == ()
        assert jnp.isrealobj(score)
        assert jnp.isfinite(score)


def test_outlier_case_sample_feature_target_axes_masks_and_statistical_weight_policy() -> (
    None
):
    base = _features()
    features = jnp.stack((base, base * jnp.array([1.1, 0.9])), axis=0)
    targets = jnp.stack(
        (jnp.arange(16.0).reshape(2, 8), -jnp.arange(16.0).reshape(2, 8)), axis=-1
    )
    feature_mask = jnp.ones_like(features, dtype="bool").at[:, 2, 1].set(False)
    sample_mask = jnp.array([True, True, True, True, True, True, True, False])
    sample_weight = jnp.array([1.0, 2.0, 9.0, 1.0, 3.0, 1.0, 2.0, 8.0])
    common = dict(
        feature_mask=feature_mask,
        target_mask=jnp.ones_like(targets, dtype="bool").at[:, 0, 1].set(False),
        sample_mask=sample_mask,
        sample_weight=sample_weight,
    )
    recipe = CovarianceOutlierRecipe(contamination=0.25, shrinkage=0.1)

    # ty: ignore[invalid-argument-type]
    first = recipe.fit_batch(MLBatch(features, targets, measure_weight=1.0, **common))
    # ty: ignore[invalid-argument-type]
    second = recipe.fit_batch(MLBatch(features, targets, measure_weight=100.0, **common))
    model = first.as_trainable()
    active = sample_mask.at[2].set(False)
    effective_weights = jnp.where(active, sample_weight, 0.0)
    expected_location = jnp.sum(
        effective_weights[None, :, None] * features, axis=1
    ) / jnp.sum(effective_weights)

    # ty: ignore[unresolved-attribute]
    assert model.case_shape == (2,)
    # ty: ignore[unresolved-attribute]
    assert model.location.shape == (2, 2)
    # ty: ignore[unresolved-attribute]
    assert model.precision.shape == (2, 2, 2)
    assert model(features[:, :3]).shape == (2, 3)
    assert model(jnp.array([0.2, -0.1])).shape == (2,)
    assert first.diagnostics.effective_samples.shape == (2,)
    assert jnp.array_equal(first.diagnostics.effective_samples, jnp.array([6, 6]))
    # ty: ignore[unresolved-attribute]
    assert jnp.allclose(model.location, expected_location)
    # ty: ignore[unresolved-attribute]
    assert jnp.allclose(model.location, second.as_trainable().location)
    # ty: ignore[unresolved-attribute]
    assert jnp.allclose(model.precision, second.as_trainable().precision)


def test_sparse_outlier_features_are_explicitly_rejected() -> None:
    dense = _features()
    sparse = SparseFeatures(
        dense,
        jnp.broadcast_to(jnp.arange(2, dtype=jnp.int32), dense.shape),
        feature_count=2,
    )

    for recipe, _model_type, _hyper_gradient in _recipes_and_models():
        with pytest.raises(TypeError, match="requires dense features"):
            recipe.fit_batch(MLBatch(sparse))


def test_continuous_outlier_prediction_parameter_fit_feature_and_fit_weight_gradients() -> (
    None
):
    for recipe, model_type, hyper_gradient in _recipes_and_models():
        del model_type, hyper_gradient
        features = _features()
        weights = jnp.array([1.0, 1.3, 0.8, 1.5, 1.1, 0.9, 1.4, 1.05])
        point = jnp.array([0.35, -0.25])
        model = recipe.fit_batch(MLBatch(features, sample_weight=weights)).as_trainable()

        input_gradient = jax.grad(model)(point)

        parameter_gradient = eqx.filter_grad(lambda candidate: candidate(point))(model)
        parameter_leaves = [
            leaf
            for leaf in jax.tree_util.tree_leaves(parameter_gradient)
            if eqx.is_inexact_array(leaf)
        ]

        def feature_loss(value: Any) -> Any:
            fitted = recipe.fit_batch(
                MLBatch(value, sample_weight=weights)
            ).as_trainable()
            return fitted(point)

        def weight_loss(value: Any) -> Any:
            fitted = recipe.fit_batch(
                MLBatch(features, sample_weight=value)
            ).as_trainable()
            return fitted(point)

        feature_gradient = jax.grad(feature_loss)(features)
        weight_gradient = jax.grad(weight_loss)(weights)

        assert jnp.all(jnp.isfinite(input_gradient))
        assert jnp.any(jnp.abs(input_gradient) > 1e-8)
        assert parameter_leaves
        assert all(jnp.all(jnp.isfinite(leaf)) for leaf in parameter_leaves)
        assert any(jnp.any(jnp.abs(leaf) > 1e-8) for leaf in parameter_leaves)
        assert jnp.all(jnp.isfinite(feature_gradient))
        assert jnp.all(jnp.isfinite(weight_gradient))
