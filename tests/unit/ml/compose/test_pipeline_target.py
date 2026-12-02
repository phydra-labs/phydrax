#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from dataclasses import FrozenInstanceError
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax import (
    DerivativeContract,
    DerivativeRoute,
    DerivativeSurface,
    GradientLevel,
    SurfaceDerivative,
)
from phydrax._model import AbstractArrayModel
from phydrax.linalg.svd import RandomizedSVD, SVDTolerancePolicy
from phydrax.ml.compose import (
    FittedPipeline,
    FittedTransformedTargetRegressor,
    Pipeline,
    TransformedTargetRegressor,
)
from phydrax.ml.decomposition import ICA, ICAModel, PCA, SubspaceModel
from phydrax.ml.linear import OLSRecipe
from phydrax.ml.preprocessing import StandardScaler


def _contract(
    levels: Any, *, route: Any = DerivativeRoute.DIRECT, conditions: Any = ()
) -> Any:
    return DerivativeContract(
        (SurfaceDerivative(surface, level) for surface, level in levels.items()),
        route=route,
        conditions=conditions,
    )


_DIRECT_CONTRACT = _contract(
    {
        DerivativeSurface.INPUT: GradientLevel.SMOOTH,
        DerivativeSurface.MODEL_PARAMETER: GradientLevel.SMOOTH,
        DerivativeSurface.FIT_FEATURES: GradientLevel.CONDITIONAL,
        DerivativeSurface.FIT_TARGETS: GradientLevel.CONDITIONAL,
        DerivativeSurface.FIT_WEIGHTS: GradientLevel.CONDITIONAL,
        DerivativeSurface.FIT_HYPERPARAMETERS: GradientLevel.CONDITIONAL,
    }
)


class _AuditDiagnostics(eqx.Module):
    feature_mask: jax.Array
    sample_mask: jax.Array
    sample_weight: jax.Array
    measure_weight: jax.Array
    groups: jax.Array | None
    targets: jax.Array | None


class _IdentityModel(AbstractArrayModel):
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)

    def __init__(self, width: Any) -> None:
        self.in_size = int(width)
        self.out_size = int(width)

    def __call__(self, x: Any, /, *, key: Any = None) -> Any:
        del key
        return jnp.asarray(x)


class _AuditRecipe(phx.ml.AbstractRecipe):
    derivative_contract: DerivativeContract

    def __init__(self, derivative_contract: Any = _DIRECT_CONTRACT) -> None:
        self.derivative_contract = derivative_contract

    def fit_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        del key
        diagnostics = _AuditDiagnostics(
            batch.feature_mask,
            batch.sample_mask,
            batch.sample_weight,
            batch.measure_weight,
            batch.groups,
            batch.targets,
        )
        return phx.ml.FitResult(
            _IdentityModel(batch.feature_count),
            diagnostics,
            valid=True,
            status=phx.ml.ML_SUCCESS,
            method="audit",
            derivative_contract=self.derivative_contract,
        )


class _LeakageRejectingShift(AbstractArrayModel):
    shift: jax.Array
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)

    def __init__(self, shift: Any, width: Any) -> None:
        self.shift = jnp.asarray(shift)
        self.in_size = int(width)
        self.out_size = int(width)

    def __call__(self, x: Any, /, *, key: Any = None) -> Any:
        del key
        return jnp.asarray(x) + self.shift

    def transform_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        del key
        if batch.targets is not None:
            raise AssertionError("Fitted feature transforms must not receive targets.")
        return batch.with_features(
            self(batch.features),
            feature_schema=batch.feature_schema,
            feature_mask=batch.feature_mask,
        )


class _KeyedShiftRecipe(phx.ml.AbstractRecipe):
    def fit_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        if key is None:
            raise ValueError("_KeyedShiftRecipe requires an explicit key.")
        shift = jax.random.uniform(key, (), minval=-1.0, maxval=1.0)
        diagnostics = phx.ml.FitDiagnostics(
            valid=True,
            status=phx.ml.ML_SUCCESS,
            effective_samples=jnp.sum(batch.sample_mask),
            method="keyed-shift",
        )
        return phx.ml.FitResult(
            _LeakageRejectingShift(shift, batch.feature_count),
            diagnostics,
            valid=True,
            status=phx.ml.ML_SUCCESS,
            method="keyed-shift",
            derivative_contract=_contract(
                {
                    DerivativeSurface.INPUT: GradientLevel.SMOOTH,
                    DerivativeSurface.MODEL_PARAMETER: GradientLevel.SMOOTH,
                    DerivativeSurface.FIT_FEATURES: GradientLevel.CONDITIONAL,
                }
            ),
        )


class _MeanModel(AbstractArrayModel):
    mean: jax.Array
    in_size: int = eqx.field(static=True)
    out_size: str = eqx.field(static=True)

    def __init__(self, mean: Any, in_size: Any) -> None:
        self.mean = jnp.asarray(mean).reshape(())
        self.in_size = int(in_size)
        self.out_size = "scalar"

    def __call__(self, x: Any, /, *, key: Any = None) -> Any:
        del key
        values = jnp.asarray(x)
        return self.mean + jnp.asarray(0, dtype=values.dtype) * jnp.sum(values)


class _MeanRegressor(phx.ml.AbstractRecipe):
    def fit_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        del key
        targets = jnp.asarray(batch.require_targets())
        if targets.ndim != len(batch.case_shape) + 1:
            raise ValueError("_MeanRegressor expects scalar targets.")
        weights = batch.effective_weight()
        mean = jnp.sum(weights * targets, axis=-1) / jnp.sum(weights, axis=-1)
        if batch.case_shape:
            raise ValueError("The test mean regressor uses a single case.")
        diagnostics = phx.ml.FitDiagnostics(
            valid=True,
            status=phx.ml.ML_SUCCESS,
            effective_samples=jnp.sum(weights > 0),
            method="mean-regressor",
        )
        return phx.ml.FitResult(
            _MeanModel(mean, batch.feature_count),
            diagnostics,
            valid=True,
            status=phx.ml.ML_SUCCESS,
            method="mean-regressor",
            derivative_contract=_contract(
                {
                    DerivativeSurface.INPUT: GradientLevel.SMOOTH,
                    DerivativeSurface.MODEL_PARAMETER: GradientLevel.SMOOTH,
                    DerivativeSurface.FIT_FEATURES: GradientLevel.SMOOTH,
                    DerivativeSurface.FIT_TARGETS: GradientLevel.CONDITIONAL,
                    DerivativeSurface.FIT_WEIGHTS: GradientLevel.CONDITIONAL,
                },
                conditions=("Positive total sample weight is held fixed.",),
            ),
        )


class _StatusRecipe(phx.ml.AbstractRecipe):
    status: int = eqx.field(static=True)

    def __init__(self, status: Any) -> None:
        self.status = int(status)

    def fit_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        del key
        valid = self.status == phx.ml.ML_SUCCESS
        return phx.ml.FitResult(
            _IdentityModel(batch.feature_count),
            phx.ml.FitDiagnostics(
                valid=valid,
                status=self.status,
                method="status-test",
            ),
            valid=valid,
            status=self.status,
            method="status-test",
            derivative_contract=_contract(
                {
                    DerivativeSurface.INPUT: GradientLevel.SMOOTH,
                    DerivativeSurface.MODEL_PARAMETER: GradientLevel.SMOOTH,
                },
                route=DerivativeRoute.STOPPED,
            ),
        )


def _batch() -> Any:
    return phx.ml.MLBatch(
        jnp.array([[1.0, 2.0], [3.0, 5.0], [8.0, 13.0]]),
        jnp.array([2.0, 4.0, 9.0]),
        feature_mask=jnp.array([[True, True], [True, False], [True, True]]),
        sample_mask=jnp.array([True, True, False]),
        sample_weight=jnp.array([1.0, 3.0, 7.0]),
        measure_weight=jnp.array([0.5, 0.25, 2.0]),
        groups=jnp.array([4, 4, 9]),
        feature_schema=phx.ml.FeatureSchema(("x", "z")),
    )


def test_pipeline_is_leakage_safe_deterministic_and_preserves_batch_metadata() -> None:
    batch = _batch()
    contract = _contract(
        {
            DerivativeSurface.INPUT: GradientLevel.ALMOST_EVERYWHERE,
            DerivativeSurface.MODEL_PARAMETER: GradientLevel.SMOOTH,
        }
    )
    recipe = Pipeline((("shift", _KeyedShiftRecipe()), ("audit", _AuditRecipe(contract))))

    first = recipe.fit_batch(batch, key=jax.random.key(17))
    repeated = recipe.fit_batch(batch, key=jax.random.key(17))
    different = recipe.fit_batch(batch, key=jax.random.key(18))
    fitted = first.as_trainable()
    # ty: ignore[unresolved-attribute]
    audit = fitted.fit_results[1].diagnostics

    assert jnp.allclose(fitted(batch.features), repeated.as_trainable()(batch.features))
    assert not jnp.allclose(
        fitted(batch.features), different.as_trainable()(batch.features)
    )
    assert jnp.array_equal(audit.feature_mask, batch.feature_mask)
    assert jnp.array_equal(audit.sample_mask, batch.sample_mask)
    assert jnp.array_equal(audit.sample_weight, batch.sample_weight)
    assert jnp.array_equal(audit.measure_weight, batch.measure_weight)
    assert jnp.array_equal(audit.groups, batch.groups)
    assert jnp.array_equal(audit.targets, batch.targets)
    # ty: ignore[unresolved-attribute]
    assert fitted.feature_schema.names == ("x", "z")
    # ty: ignore[unresolved-attribute]
    assert fitted.final_feature_schema.names == ("x", "z")
    pipeline_contract = first.derivative_contract
    assert pipeline_contract.level(DerivativeSurface.INPUT) is (
        GradientLevel.ALMOST_EVERYWHERE
    )
    # The shift parameters reach the output through the almost-everywhere stage.
    assert pipeline_contract.level(DerivativeSurface.MODEL_PARAMETER) is (
        GradientLevel.ALMOST_EVERYWHERE
    )
    assert pipeline_contract.level(DerivativeSurface.FIT_FEATURES) is (GradientLevel.NONE)
    assert pipeline_contract.route is DerivativeRoute.DIRECT
    assert first.diagnostics.names == ("shift", "audit")
    # ty: ignore[unresolved-attribute]
    assert len(fitted.fit_results) == 2
    with pytest.raises(FrozenInstanceError, match="cannot assign to field 'steps'"):
        fitted.steps = ()

    point = jnp.array([2.0, 3.0])
    assert jnp.allclose(jax.jit(lambda value: fitted(value))(point), fitted(point))
    gradient = jax.grad(lambda value: jnp.sum(fitted(value)))(point)
    assert jnp.allclose(gradient, jnp.ones_like(point))


def test_pipeline_reports_the_most_severe_child_status() -> None:
    result = Pipeline(
        (
            ("first", _StatusRecipe(phx.ml.ML_INSUFFICIENT_DATA)),
            ("second", _StatusRecipe(phx.ml.ML_CAPACITY_EXHAUSTED)),
        )
    ).fit_batch(phx.ml.MLBatch(jnp.ones((3, 1))))

    assert int(result.status) == phx.ml.ML_CAPACITY_EXHAUSTED
    assert int(result.diagnostics.status) == phx.ml.ML_CAPACITY_EXHAUSTED


def test_pipeline_propagates_feature_masks_and_case_dependent_bindings() -> None:
    masked = phx.ml.MLBatch(
        jnp.asarray([[1.0, 2.0], [3.0, 99.0], [5.0, 6.0]]),
        feature_mask=jnp.asarray([[True, True], [True, False], [True, True]]),
    )
    imputed = Pipeline(
        (
            ("impute", phx.ml.preprocessing.SimpleImputer()),
            ("scale", StandardScaler()),
            ("audit", _AuditRecipe()),
        )
    ).fit_batch(masked)
    # ty: ignore[unresolved-attribute]
    audit = imputed.as_trainable().fit_results[-1].diagnostics
    # ty: ignore[unresolved-attribute]
    transformed = imputed.as_trainable().transform_batch(masked)

    assert jnp.all(audit.feature_mask)
    assert jnp.all(transformed.feature_mask)
    assert jnp.all(jnp.isfinite(transformed.features))

    case_batch = phx.ml.MLBatch(
        jnp.asarray(
            [
                [[1.0], [2.0], [3.0]],
                [[10.0], [20.0], [30.0]],
            ]
        )
    )
    case_result = Pipeline(
        (("scale", StandardScaler()), ("audit", _AuditRecipe()))
    ).fit_batch(case_batch)
    case_model = case_result.as_trainable()
    # ty: ignore[unresolved-attribute]
    expected = case_model.steps[0][1](case_batch.features)

    assert case_model.input_binding().batch_mode == "blockwise"
    assert jnp.allclose(case_model(case_batch.features), expected)


def test_transformed_target_regressor_uses_fitted_inverse_and_composes_contracts() -> (
    None
):
    features = jnp.array([[0.0], [1.0], [2.0], [3.0]])
    targets = jnp.array([2.0, 4.0, 8.0, 10.0])
    weights = jnp.array([1.0, 1.0, 2.0, 0.0])
    batch = phx.ml.MLBatch(
        features,
        targets,
        sample_weight=weights,
        feature_schema=phx.ml.FeatureSchema(("x",)),
    )
    result = TransformedTargetRegressor(_MeanRegressor(), StandardScaler()).fit_batch(
        batch, key=jax.random.key(3)
    )
    fitted = result.as_trainable()
    expected = jnp.sum(weights * targets) / jnp.sum(weights)

    assert jnp.allclose(fitted(jnp.array([7.0])), expected)
    assert jnp.allclose(jax.jit(lambda value: fitted(value))(jnp.array([5.0])), expected)
    assert jnp.allclose(
        jax.grad(lambda value: fitted(value))(jnp.array([5.0])),
        jnp.array([0.0]),
    )
    # ty: ignore[unresolved-attribute]
    assert fitted.transformer_result.method == "standard_scaler"
    # ty: ignore[unresolved-attribute]
    assert fitted.regressor_result.method == "mean-regressor"
    assert result.diagnostics.names == ("transformer", "regressor")
    contract = result.derivative_contract
    assert contract.level(DerivativeSurface.INPUT) is GradientLevel.SMOOTH
    assert contract.level(DerivativeSurface.FIT_FEATURES) is GradientLevel.SMOOTH
    assert contract.level(DerivativeSurface.FIT_TARGETS) is GradientLevel.CONDITIONAL
    assert contract.level(DerivativeSurface.FIT_WEIGHTS) is GradientLevel.CONDITIONAL
    assert contract.route is DerivativeRoute.DIRECT
    assert "Positive total sample weight is held fixed." in contract.conditions
    assert any("inverse_transform" in condition for condition in contract.conditions)


def test_transformed_target_regressor_rejects_non_regression_target_semantics() -> None:
    batch = phx.ml.MLBatch(
        jnp.ones((3, 1)),
        jnp.array([0, 1, 0]),
        target_schema=phx.ml.TargetSchema("binary", class_labels=(0, 1)),
    )
    with pytest.raises(ValueError, match="continuous or count"):
        TransformedTargetRegressor(_MeanRegressor(), StandardScaler()).fit_batch(
            batch, key=jax.random.key(0)
        )


def _subspace_batch() -> phx.ml.MLBatch:
    first, second = jnp.meshgrid(
        jnp.arange(-3.0, 4.0), jnp.array([-1.0, 0.0, 1.0]), indexing="ij"
    )
    sources = jnp.stack((first.ravel(), second.ravel()), axis=-1)
    features = sources @ jnp.array([[3.0, 0.5, -1.0], [0.2, 1.0, 0.5]])
    targets = 1.0 + features @ jnp.array([0.5, -1.0, 2.0])
    return phx.ml.MLBatch(
        features,
        targets,
        feature_schema=phx.ml.FeatureSchema(("x", "y", "z")),
    )


def test_keyed_dense_pca_linear_pipeline_preserves_affine_predictions() -> None:
    batch = _subspace_batch()
    recipe = Pipeline((("pca", PCA(2)), ("linear", OLSRecipe())))
    root = jax.random.key(29)
    keyed = recipe.fit_batch(batch, key=root)
    repeated = recipe.fit_batch(batch, key=root)
    key_free = recipe.fit_batch(batch)
    fitted = keyed.as_trainable()
    assert isinstance(fitted, FittedPipeline)
    assert bool(keyed.valid)
    assert int(keyed.status) == phx.ml.ML_SUCCESS
    assert jnp.allclose(
        fitted(batch.dense_features()), batch.require_targets(), atol=1e-6
    )
    assert jnp.allclose(
        fitted(batch.features), repeated.as_trainable()(batch.features), atol=1e-12
    )
    assert jnp.allclose(
        fitted(batch.features), key_free.as_trainable()(batch.features), atol=1e-12
    )
    point = jnp.array([0.4, -0.7, 0.2])
    pca = fitted.steps[0][1]
    assert isinstance(pca, SubspaceModel)
    expected_gradient = pca.projector() @ jnp.array([0.5, -1.0, 2.0])
    assert jnp.allclose(jax.grad(fitted)(point), expected_gradient, atol=1e-6)
    with pytest.raises(ValueError, match="Dense subspace"):
        PCA(2).fit_batch(batch, key=root)


def test_keyed_dense_pca_ica_pipeline_matches_addressed_numerical_fit() -> None:
    batch = _subspace_batch()
    root = jax.random.key(31)
    pca_recipe = PCA(2)
    ica_recipe = ICA(2, max_iterations=400, tolerance=1e-5)
    recipe = Pipeline((("pca", pca_recipe), ("ica", ica_recipe)))
    result = recipe.fit_batch(batch, key=root)
    repeated = recipe.fit_batch(batch, key=root)
    fitted = result.as_trainable()
    assert isinstance(fitted, FittedPipeline)
    assert bool(result.valid)
    direct_pca = pca_recipe.fit_batch(batch).as_trainable()
    assert isinstance(direct_pca, SubspaceModel)
    transformed = batch.with_features(
        direct_pca.transform(batch.dense_features()),
        feature_schema=fitted.stage_output_schemas[0],
    )
    direct_ica = ica_recipe.fit_batch(
        transformed, key=jax.random.split(root, 3)[2]
    ).as_trainable()
    assert isinstance(direct_ica, ICAModel)
    expected = direct_ica(transformed.dense_features())
    assert jnp.allclose(fitted(batch.features), expected, atol=1e-10)
    assert jnp.allclose(
        fitted(batch.features), repeated.as_trainable()(batch.features), atol=1e-10
    )
    recovered = direct_pca.inverse_transform(direct_ica.inverse_transform(expected))
    assert jnp.allclose(recovered, batch.dense_features(), atol=1e-6)
    with pytest.raises(ValueError, match="explicit JAX key"):
        recipe.fit_batch(batch)


def test_randomized_pca_pipeline_reuses_root_and_preserves_fit_address() -> None:
    batch = _subspace_batch()
    root = jax.random.key(37)
    pca_recipe = PCA(
        1,
        differentiate="none",
        method=RandomizedSVD(oversampling=0, power_iterations=0),
        tolerance=SVDTolerancePolicy(residual=1.0, orthogonality=1e-6),
    )
    recipe = Pipeline((("pca", pca_recipe), ("linear", OLSRecipe())))
    first = recipe.fit_batch(batch, key=root)
    repeated = recipe.fit_batch(batch, key=root)
    fitted = first.as_trainable()
    assert isinstance(fitted, FittedPipeline)
    assert bool(first.valid)
    direct_pca = pca_recipe.fit_batch(
        batch, key=jax.random.split(root, 3)[0]
    ).as_trainable()
    assert isinstance(direct_pca, SubspaceModel)
    actual_pca = fitted.steps[0][1]
    assert isinstance(actual_pca, SubspaceModel)
    assert jnp.allclose(
        actual_pca.weighted_components, direct_pca.weighted_components, atol=1e-12
    )
    transformed = batch.with_features(
        direct_pca.transform(batch.dense_features()),
        feature_schema=fitted.stage_output_schemas[0],
    )
    direct_linear = OLSRecipe().fit_batch(transformed).as_trainable()
    assert jnp.allclose(
        fitted(batch.features), direct_linear(transformed.features), atol=1e-10
    )
    assert jnp.allclose(
        fitted(batch.features), repeated.as_trainable()(batch.features), atol=1e-10
    )
    with pytest.raises(ValueError, match="explicit typed key"):
        recipe.fit_batch(batch)


@pytest.mark.parametrize("randomized", (False, True), ids=("dense", "randomized"))
def test_keyed_subspace_target_transform_restores_projected_targets(
    randomized: bool,
) -> None:
    source = _subspace_batch()
    targets = source.dense_features() + jnp.array([2.0, -3.0, 0.5])
    batch = phx.ml.MLBatch(
        source.features,
        targets,
        feature_schema=source.feature_schema,
        target_schema=phx.ml.TargetSchema("continuous", names=("u", "v", "w")),
    )
    # The targets have centered rank two. Cover that range before selecting one
    # component, so admission does not depend on a lucky rank-one sketch.
    transform_recipe = (
        PCA(
            1,
            differentiate="none",
            method=RandomizedSVD(oversampling=1, power_iterations=0),
            tolerance=SVDTolerancePolicy(residual=1.0, orthogonality=1e-6),
        )
        if randomized
        else PCA(2)
    )
    regressor = Pipeline((("pca", PCA(2)), ("linear", OLSRecipe())))
    recipe = TransformedTargetRegressor(regressor, transform_recipe)
    root = jax.random.key(41)
    result = recipe.fit_batch(batch, key=root)
    repeated = recipe.fit_batch(batch, key=root)
    fitted = result.as_trainable()
    assert isinstance(fitted, FittedTransformedTargetRegressor)
    assert bool(result.valid)
    target_model = fitted.transformer
    assert isinstance(target_model, SubspaceModel)
    expected = target_model.project(targets)
    centered_targets = np.asarray(targets - jnp.mean(targets, axis=0))
    _, _, right = np.linalg.svd(centered_targets, full_matrices=False)
    count = 1 if randomized else 2
    reference = centered_targets @ right[:count].T @ right[:count] + np.asarray(
        jnp.mean(targets, axis=0)
    )
    assert jnp.allclose(expected, reference, atol=1e-6)
    assert jnp.allclose(fitted(batch.features), expected, atol=1e-6)
    assert jnp.allclose(
        fitted(batch.features), repeated.as_trainable()(batch.features), atol=1e-10
    )
    assert fitted.target_shape == (3,)
    assert len(fitted.transform_output_schema.names) == (1 if randomized else 2)
    if randomized:
        target_batch = phx.ml.MLBatch(targets)
        direct = transform_recipe.fit_batch(
            target_batch, key=jax.random.split(root, 3)[0]
        ).as_trainable()
        assert isinstance(direct, SubspaceModel)
        assert jnp.allclose(
            target_model.weighted_components, direct.weighted_components, atol=1e-12
        )
        with pytest.raises(ValueError, match="explicit typed key"):
            recipe.fit_batch(batch)
    else:
        assert jnp.allclose(fitted(batch.features), targets, atol=1e-6)
        key_free = recipe.fit_batch(batch).as_trainable()
        assert jnp.allclose(fitted(batch.features), key_free(batch.features), atol=1e-10)
