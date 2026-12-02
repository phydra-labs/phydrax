#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import phydrax.ein as ein
from phydrax import (
    DerivativeContract,
    DerivativeRoute,
    DerivativeSurface,
    GradientLevel,
    SurfaceDerivative,
)
from phydrax._model import AbstractArrayModel
from phydrax.ml import (
    AbstractRecipe,
    FitDiagnostics,
    FitResult,
    ML_SUCCESS,
    MLBatch,
)
from phydrax.ml.feature_selection import (
    ContinuousFeatureGateModel,
    ContinuousSparseGateRecipe,
    ExactFeatureSelectorModel,
    ModelBasedSelectionRecipe,
    MutualInformationFilterRecipe,
    RecursiveFeatureEliminationRecipe,
    ScoreFilterRecipe,
    SequentialFeatureSelectionRecipe,
    VarianceFilterRecipe,
)


class _LinearModel(AbstractArrayModel):
    coefficients: jax.Array
    in_size: int = eqx.field(static=True)
    out_size: Literal["scalar"] = eqx.field(static=True)

    def __init__(self, coefficients: Any) -> None:
        self.coefficients = jnp.asarray(coefficients)
        self.in_size = self.coefficients.shape[0]
        self.out_size = "scalar"

    def __call__(self, x: Any, /, *, key: Any = None) -> Any:
        del key
        return ein.contract("...f,f->...", jnp.asarray(x), self.coefficients)


_DIRECT_CONTRACT = DerivativeContract(
    (
        SurfaceDerivative(DerivativeSurface.INPUT, GradientLevel.SMOOTH),
        SurfaceDerivative(DerivativeSurface.MODEL_PARAMETER, GradientLevel.SMOOTH),
        SurfaceDerivative(DerivativeSurface.FIT_FEATURES, GradientLevel.CONDITIONAL),
        SurfaceDerivative(DerivativeSurface.FIT_TARGETS, GradientLevel.CONDITIONAL),
        SurfaceDerivative(DerivativeSurface.FIT_WEIGHTS, GradientLevel.CONDITIONAL),
        SurfaceDerivative(
            DerivativeSurface.FIT_HYPERPARAMETERS, GradientLevel.CONDITIONAL
        ),
    ),
    route=DerivativeRoute.DIRECT,
)


class _ImportanceRecipe(AbstractRecipe):
    def fit_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        del key
        x = batch.dense_features().reshape((-1, batch.feature_count))
        y = batch.require_targets().reshape((-1,))
        weight = batch.effective_weight().reshape((-1,))
        design = jnp.sqrt(weight)[:, None] * x
        target = jnp.sqrt(weight) * y
        coefficients = jnp.linalg.pinv(design) @ target
        valid = jnp.asarray(True)
        diagnostics = FitDiagnostics(
            valid=valid,
            status=ML_SUCCESS,
            effective_samples=jnp.sum(weight > 0),
            method="test-linear",
        )
        return FitResult(
            _LinearModel(coefficients),
            diagnostics,
            valid=valid,
            status=ML_SUCCESS,
            method="test-linear",
            derivative_contract=_DIRECT_CONTRACT,
        )


def _linear_importance(model: Any) -> Any:
    return model.coefficients


def _smooth_feature_scores(batch: Any) -> Any:
    features = batch.dense_features()
    targets = batch.require_targets()
    weights = batch.effective_weight("statistical")
    return jnp.sum(weights[:, None] * features * targets[:, None], axis=0) / jnp.sum(
        weights
    )


def _batch(case: Any = False) -> Any:
    base = jnp.array(
        [
            [0.0, 1.0, 2.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 1.0],
            [3.0, 1.0, 0.0],
            [4.0, 1.0, 2.0],
            [5.0, 1.0, 1.0],
        ]
    )
    x = jnp.stack((base, base + jnp.array([1.0, 0.0, 0.0]))) if case else base
    y = 2.0 * x[..., 0] + 0.1 * x[..., 2]
    feature_mask = jnp.ones_like(x, dtype="bool").at[..., 5, 2].set(False)
    return MLBatch(
        x,
        y,
        feature_mask=feature_mask,
        sample_mask=jnp.array([True, True, True, True, True, False]),
        sample_weight=jnp.array([1.0, 2.0, 1.0, 1.0, 3.0, 9.0]),
    )


def test_variance_and_score_filters_preserve_case_axes_masks_weights_and_gradients() -> (
    None
):
    batch = _batch(case=True)
    variance = VarianceFilterRecipe(1e-6, max_features=2).fit_batch(batch)
    score = ScoreFilterRecipe(threshold=0.2, max_features=1).fit_batch(batch)
    variance_model = variance.as_trainable()
    assert isinstance(variance_model, ExactFeatureSelectorModel)
    assert variance_model(batch.dense_features()).shape == (2, 6, 2)
    assert variance.diagnostics.selection.indices.shape == (2,)
    assert jnp.all(variance.diagnostics.selection.selected)
    assert score.diagnostics.selection.indices[0] == 0

    model = score.as_trainable()
    point = jnp.array([3.0, 1.0, 2.0])
    assert jnp.allclose(jax.jit(model)(point), jnp.array([3.0]))
    assert jnp.allclose(
        jax.grad(lambda x: jnp.sum(model(x)))(point), jnp.array([1.0, 0.0, 0.0])
    )
    assert jax.vmap(model)(batch.dense_features()[0]).shape == (6, 1)
    assert set(score.derivative_contract.nondifferentiable_outputs) == {
        "selected_indices",
        "selected_mask",
    }


def test_mutual_information_is_deterministic_fixed_capacity_and_fail_closed() -> None:
    batch = _batch()
    recipe = MutualInformationFilterRecipe(num_bins=3, threshold=0.0, max_features=2)
    first = recipe.fit_batch(batch, key=jax.random.key(1))
    second = recipe.fit_batch(batch, key=jax.random.key(9))
    assert jnp.array_equal(
        first.diagnostics.selection.indices, second.diagnostics.selection.indices
    )
    assert first.diagnostics.selection.indices.shape == (2,)
    complex_batch = MLBatch(
        batch.dense_features().astype(jnp.complex64), batch.require_targets()
    )
    with pytest.raises(TypeError, match="undefined for complex"):
        recipe.fit_batch(complex_batch)


def test_recursive_sequential_and_model_based_selection_find_signal() -> None:
    batch = _batch()
    estimator = _ImportanceRecipe()
    recursive = RecursiveFeatureEliminationRecipe(
        estimator,
        num_features=1,
        importance_getter=_linear_importance,
    ).fit_batch(batch, key=jax.random.key(2))
    sequential = SequentialFeatureSelectionRecipe(
        estimator,
        num_features=1,
        validation_fraction=1 / 3,
    ).fit_batch(batch, key=jax.random.key(3))
    model_based = ModelBasedSelectionRecipe(
        estimator,
        threshold=0.2,
        max_features=1,
        importance_getter=_linear_importance,
    ).fit_batch(batch)

    assert recursive.diagnostics.selection.indices[0] == 0
    assert sequential.diagnostics.selection.indices[0] == 0
    assert model_based.diagnostics.selection.indices[0] == 0
    assert recursive.diagnostics.estimator_status.shape[0] == 3
    assert sequential.diagnostics.estimator_status.shape[0] == batch.feature_count
    with pytest.raises(ValueError, match="explicit JAX key"):
        SequentialFeatureSelectionRecipe(estimator, num_features=1).fit_batch(batch)


def test_continuous_sparse_gate_is_distinct_smooth_jittable_and_vmap_safe() -> None:
    batch = _batch(case=True)
    result = ContinuousSparseGateRecipe(temperature=0.2, sparsity=0.4).fit_batch(batch)
    model = result.as_trainable()
    assert isinstance(model, ContinuousFeatureGateModel)
    assert result.diagnostics.selection is None
    assert result.diagnostics.relaxed_gates.shape == (3,)
    assert jnp.all((model.gates > 0.0) & (model.gates < 1.0))
    point = jnp.array([2.0, 1.0, 3.0])
    assert jnp.allclose(jax.jit(model)(point), model(point))
    assert jnp.allclose(jax.grad(lambda x: jnp.sum(model(x)))(point), model.gates)
    assert jax.vmap(model)(batch.dense_features()[0]).shape == (6, 3)
    assert result.derivative_contract.route is DerivativeRoute.RELAXED


def test_continuous_sparse_gate_preserves_values_and_stays_finite_at_degeneracy() -> None:
    scores = jnp.asarray([0.2, 0.5, 0.9])
    result = ContinuousSparseGateRecipe(
        temperature=0.25,
        sparsity=0.4,
        scorer=lambda _: scores,
    ).fit_batch(_batch())
    normalized = (scores - jnp.min(scores)) / (jnp.max(scores) - jnp.min(scores))
    expected = jax.nn.sigmoid((normalized - 0.4) / 0.25)
    # ty: ignore[missing-attribute]
    assert jnp.allclose(result.as_trainable().gates, expected)

    equal = ContinuousSparseGateRecipe(
        temperature=0.25,
        sparsity=0.4,
        scorer=lambda _: jnp.ones((3,)),
    ).fit_batch(_batch())
    constant_batch = MLBatch(
        jnp.ones((5, 3)),
        jnp.ones((5,)),
    )
    zero_variance = ContinuousSparseGateRecipe().fit_batch(constant_batch)
    # ty: ignore[missing-attribute]
    assert jnp.all(jnp.isfinite(equal.as_trainable().gates))
    # ty: ignore[missing-attribute]
    assert jnp.all(jnp.isfinite(zero_variance.as_trainable().gates))
    assert (
        equal.derivative_contract.level(DerivativeSurface.FIT_FEATURES)
        is GradientLevel.CONDITIONAL
    )
    assert (
        zero_variance.derivative_contract.level(DerivativeSurface.FIT_TARGETS)
        is GradientLevel.CONDITIONAL
    )


def test_continuous_sparse_gate_hyperparameters_are_validated_array_leaves() -> None:
    recipe = ContinuousSparseGateRecipe(
        temperature=jnp.asarray(0.2),
        sparsity=jnp.asarray(0.4),
    )
    leaves = jax.tree.leaves(recipe)

    assert recipe.temperature.shape == ()
    assert recipe.sparsity.shape == ()
    assert any(leaf is recipe.temperature for leaf in leaves)
    assert any(leaf is recipe.sparsity for leaf in leaves)

    eager_invalid = (
        {"temperature": 0.0, "sparsity": 0.4},
        {"temperature": jnp.inf, "sparsity": 0.4},
        {"temperature": 0.2, "sparsity": -0.1},
        {"temperature": 0.2, "sparsity": jnp.nan},
        {"temperature": 0.2, "sparsity": 1.1},
    )
    for configuration in eager_invalid:
        with pytest.raises(Exception, match="temperature|sparsity"):
            # ty: ignore[invalid-argument-type]
            invalid = ContinuousSparseGateRecipe(**configuration)
            jax.block_until_ready((invalid.temperature, invalid.sparsity))

    batch = _batch()
    with pytest.raises(Exception, match="temperature must be finite and positive"):
        invalid_gates = jax.jit(
            lambda temperature: (
                # ty: ignore[missing-attribute]
                ContinuousSparseGateRecipe(
                    temperature=temperature,
                    sparsity=0.4,
                )
                .fit_batch(batch)
                .as_trainable()
                .gates
            )
        )(jnp.asarray(0.0))
        jax.block_until_ready(invalid_gates)
    with pytest.raises(Exception, match=r"sparsity must be finite and lie in \[0, 1\]"):
        invalid_gates = jax.jit(
            lambda sparsity: (
                # ty: ignore[missing-attribute]
                ContinuousSparseGateRecipe(
                    temperature=0.2,
                    sparsity=sparsity,
                )
                .fit_batch(batch)
                .as_trainable()
                .gates
            )
        )(jnp.asarray(1.1))
        jax.block_until_ready(invalid_gates)


def test_selector_capacity_scores_weights_and_importance_fail_closed() -> None:
    batch = _batch()
    with pytest.raises(ValueError, match="positive"):
        VarianceFilterRecipe(max_features=0)
    with pytest.raises(ValueError, match="one score per feature"):
        ScoreFilterRecipe(lambda _: jnp.ones((2,))).fit_batch(batch)
    with pytest.raises(TypeError, match="real-valued scores"):
        ScoreFilterRecipe(lambda _: jnp.ones((3,), dtype=jnp.complex64)).fit_batch(batch)
    bad_weight = MLBatch(
        batch.dense_features(),
        batch.require_targets(),
        sample_weight=jnp.array([1.0, 1.0, -1.0, 1.0, 1.0, 1.0]),
    )
    with pytest.raises(Exception, match="nonnegative"):
        VarianceFilterRecipe().fit_batch(bad_weight)

    with pytest.raises(TypeError, match="importance_getter"):
        # ty: ignore[missing-argument]
        ModelBasedSelectionRecipe(_ImportanceRecipe())


def test_continuous_sparse_gate_gradients_match_its_conditional_contract() -> None:
    batch = _batch()
    features = batch.dense_features()
    targets = batch.require_targets()
    weights = jnp.asarray(batch.sample_weight)

    def objective(
        features_: Any, targets_: Any, weights_: Any, temperature: Any, sparsity: Any
    ) -> Any:
        candidate = MLBatch(
            features_,
            targets_,
            feature_mask=batch.feature_mask,
            sample_mask=batch.sample_mask,
            sample_weight=weights_,
        )
        gates = (
            # ty: ignore[missing-attribute]
            ContinuousSparseGateRecipe(
                temperature=temperature,
                sparsity=sparsity,
                scorer=_smooth_feature_scores,
            )
            .fit_batch(candidate)
            .as_trainable()
            .gates
        )
        return jnp.dot(gates, jnp.asarray([1.0, -0.5, 2.0]))

    gradients = jax.grad(objective, argnums=(0, 1, 2, 3, 4))(
        features,
        targets,
        weights,
        jnp.asarray(0.3),
        jnp.asarray(0.4),
    )
    for gradient in gradients:
        assert jnp.all(jnp.isfinite(gradient))
        assert jnp.linalg.norm(gradient) > 0.0

    result = ContinuousSparseGateRecipe(
        temperature=0.3,
        sparsity=0.4,
        scorer=_smooth_feature_scores,
    ).fit_batch(batch)
    contract = result.derivative_contract
    for surface in (
        DerivativeSurface.FIT_FEATURES,
        DerivativeSurface.FIT_TARGETS,
        DerivativeSurface.FIT_WEIGHTS,
        DerivativeSurface.FIT_HYPERPARAMETERS,
    ):
        assert contract.level(surface) is GradientLevel.CONDITIONAL
    assert contract.route is DerivativeRoute.RELAXED
    assert len(contract.conditions) == 4
