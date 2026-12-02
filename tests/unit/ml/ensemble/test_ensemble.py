#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
    MLBatch,
)
from phydrax.ml.ensemble import (
    BaggingRecipe,
    HardVotingModel,
    HardVotingRecipe,
    HeterogeneousEnsembleModel,
    HomogeneousEnsembleModel,
    MixtureOfExpertsModel,
    MixtureOfExpertsRecipe,
    RandomSubspaceRecipe,
    SoftVotingModel,
    SoftVotingRecipe,
    StackingModel,
    StackingRecipe,
)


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


def _result(model: Any, batch: Any, method: Any) -> Any:
    valid = jnp.ones(batch.case_shape or (), dtype="bool")
    status = jnp.zeros(batch.case_shape or (), dtype=jnp.int32)
    diagnostics = FitDiagnostics(
        valid=valid,
        status=status,
        effective_samples=jnp.sum(batch.sample_mask, axis=-1),
        method=method,
    )
    return FitResult(
        model,
        diagnostics,
        valid=valid,
        status=status,
        method=method,
        derivative_contract=_DIRECT_CONTRACT,
    )


class _ConstantModel(AbstractArrayModel):
    value: jax.Array
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)

    def __init__(self, value: Any, in_size: Any) -> None:
        self.value = jnp.asarray(value, dtype="float64")
        self.in_size = int(in_size)
        self.out_size = 1

    def __call__(self, x: Any, /, *, key: Any = None) -> Any:
        del key
        return jnp.broadcast_to(self.value, jnp.asarray(x).shape[:-1] + (1,))


class _ConstantRecipe(AbstractRecipe):
    value: float = eqx.field(static=True)

    def __init__(self, value: Any) -> None:
        self.value = float(value)

    def fit_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        del key
        return _result(_ConstantModel(self.value, batch.feature_count), batch, "constant")


class _CountRecipe(AbstractRecipe):
    def fit_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        del key
        return _result(
            _ConstantModel(float(batch.sample_count), batch.feature_count),
            batch,
            "sample-count",
        )


class _FeatureMeanRecipe(AbstractRecipe):
    def fit_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        del key
        value = jnp.mean(batch.dense_features()[..., 0])
        return _result(_ConstantModel(value, batch.feature_count), batch, "feature-mean")


class _GateModel(AbstractArrayModel):
    logits: jax.Array
    in_size: int = eqx.field(static=True)
    out_size: int = eqx.field(static=True)

    def __init__(self, logits: Any, in_size: Any) -> None:
        self.logits = jnp.asarray(logits)
        self.in_size = int(in_size)
        self.out_size = self.logits.shape[0]

    def __call__(self, x: Any, /, *, key: Any = None) -> Any:
        del key
        return jnp.broadcast_to(
            self.logits, jnp.asarray(x).shape[:-1] + self.logits.shape
        )


class _GateRecipe(AbstractRecipe):
    count: int = eqx.field(static=True)

    def __init__(self, count: Any) -> None:
        self.count = int(count)

    def fit_batch(self, batch: Any, /, *, key: Any = None) -> Any:
        del key
        return _result(
            _GateModel(jnp.zeros((self.count,)), batch.feature_count), batch, "gate"
        )


def _batch(case: Any = False) -> Any:
    x = jnp.arange(24.0).reshape(2, 6, 2) if case else jnp.arange(12.0).reshape(6, 2)
    y = jnp.sum(x, axis=-1, keepdims=True)
    return MLBatch(
        x,
        y,
        sample_mask=jnp.array([True, True, True, False, True, True]),
        sample_weight=jnp.array([1.0, 2.0, 1.0, 0.0, 1.0, 3.0]),
    )


def test_bagging_homogeneous_uq_keys_case_axes_jit_vmap_and_grad() -> None:
    batch = _batch(case=True)
    recipe = BaggingRecipe(_CountRecipe(), num_members=3, sample_fraction=0.5)
    with pytest.raises(ValueError, match="explicit JAX key"):
        recipe.fit_batch(batch)

    first = recipe.fit_batch(batch, key=jax.random.key(7))
    second = recipe.fit_batch(batch, key=jax.random.key(7))
    model = first.as_trainable()
    assert isinstance(model, HomogeneousEnsembleModel)
    points = jnp.ones((2, 4, 2))
    assert jnp.allclose(model(points), 3.0)
    assert jnp.allclose(first.model(points), second.model(points))
    assert first.valid.shape == (2,)
    assert jnp.all(first.valid)

    predictive = model.predictive(points, key=jax.random.key(2))
    assert predictive.samples.data.shape == (3, 2, 4, 1)
    assert jnp.allclose(jnp.asarray(predictive.mean().data), model(points))
    assert jnp.allclose(jax.jit(model)(points), model(points))
    assert jnp.allclose(
        jax.grad(lambda value: jnp.sum(model(value)))(points), jnp.zeros_like(points)
    )
    assert jax.vmap(lambda point: model(point))(points[0]).shape == (4, 1)


def test_random_subspace_is_heterogeneous_deterministic_and_capacity_checked() -> None:
    batch = _batch()
    recipe = RandomSubspaceRecipe(_CountRecipe(), num_members=4, feature_count=1)
    first = recipe.fit_batch(batch, key=jax.random.key(11))
    second = recipe.fit_batch(batch, key=jax.random.key(11))
    model = first.as_trainable()
    assert isinstance(model, HeterogeneousEnsembleModel)
    assert jnp.allclose(
        model(batch.dense_features()), second.model(batch.dense_features())
    )
    assert (
        model.predictive(
            batch.dense_features(), key=jax.random.key(1)
        ).samples.data.shape[0]
        == 4
    )
    with pytest.raises(ValueError, match="cannot exceed"):
        RandomSubspaceRecipe(_CountRecipe(), num_members=2, feature_count=3).fit_batch(
            batch, key=jax.random.key(0)
        )


def test_soft_and_hard_voting_are_distinct_and_fail_closed_on_weights() -> None:
    batch = _batch()
    soft = SoftVotingRecipe(
        (_ConstantRecipe(1.0), _ConstantRecipe(3.0)),
        member_weights=jnp.array([1.0, 3.0]),
    ).fit_batch(batch, key=jax.random.key(0))
    hard = HardVotingRecipe(
        (_ConstantRecipe(2.0), _ConstantRecipe(2.0), _ConstantRecipe(9.0))
    ).fit_batch(batch, key=jax.random.key(0))
    assert isinstance(soft.as_trainable(), SoftVotingModel)
    assert isinstance(hard.as_trainable(), HardVotingModel)
    assert jnp.allclose(soft.model(batch.dense_features()), 2.5)
    assert jnp.all(hard.model(batch.dense_features()) == 2.0)
    assert hard.derivative_contract.level(DerivativeSurface.INPUT) is (GradientLevel.NONE)
    with pytest.raises(TypeError, match="real-valued"):
        SoftVotingRecipe((_ConstantRecipe(1),), member_weights=jnp.array([1.0j]))
    with pytest.raises(Exception, match="nonnegative"):
        SoftVotingRecipe(
            (_ConstantRecipe(1), _ConstantRecipe(2)),
            member_weights=jnp.array([1.0, -1.0]),
        )


def test_stacking_meta_features_are_strictly_out_of_fold() -> None:
    batch = _batch()
    result = StackingRecipe(
        (_CountRecipe(),), _FeatureMeanRecipe(), num_folds=3
    ).fit_batch(batch, key=jax.random.key(5))
    model = result.as_trainable()
    assert isinstance(model, StackingModel)
    # Each fold trains on four of six samples. A leaky full-data base fit would produce six.
    assert jnp.allclose(model(batch.dense_features()), 4.0)
    assert result.diagnostics.auxiliary_status.shape == (1, 3)
    assert result.derivative_contract.nondifferentiable_outputs == ("fold_assignment",)
    with pytest.raises(ValueError, match="cannot exceed"):
        StackingRecipe((_CountRecipe(),), _FeatureMeanRecipe(), num_folds=7).fit_batch(
            batch, key=jax.random.key(0)
        )


def test_mixture_of_experts_uses_smooth_gate_and_structured_diagnostics() -> None:
    batch = _batch(case=True)
    result = MixtureOfExpertsRecipe(
        (_ConstantRecipe(1.0), _ConstantRecipe(3.0)),
        _GateRecipe(2),
        temperature=0.5,
    ).fit_batch(batch, key=jax.random.key(9))
    model = result.as_trainable()
    assert isinstance(model, MixtureOfExpertsModel)
    assert jnp.allclose(model.gating_weights(batch.dense_features()), 0.5)
    assert jnp.allclose(model(batch.dense_features()), 2.0)
    assert result.valid.shape == (2,)
    assert result.diagnostics.member_status.shape == (3, 2)
    assert jnp.allclose(
        jax.grad(lambda x: jnp.sum(model(x)))(batch.dense_features()),
        jnp.zeros_like(batch.dense_features()),
    )


def test_ensemble_models_reject_misaligned_members() -> None:
    with pytest.raises(ValueError, match="identical input and output sizes"):
        HomogeneousEnsembleModel((_ConstantModel(1.0, 1), _ConstantModel(2.0, 2)))
    with pytest.raises(ValueError, match="identical input and output sizes"):
        HeterogeneousEnsembleModel((_ConstantModel(1.0, 1), _ConstantModel(2.0, 2)))


@pytest.mark.parametrize(
    "values",
    [
        (9.0, 2.0, 9.0, 2.0),
        (np.nan, 4.0, 4.0, np.nan),
        (np.nan, np.nan, np.nan),
        (-0.0, 0.0, 3.0),
        (np.inf, -np.inf, np.inf, -np.inf),
        (7.0,),
    ],
)
def test_hard_vote_matches_equality_reference(values: tuple[float, ...]) -> None:
    predictions = np.asarray(values, dtype=np.float64)
    counts = np.sum(predictions[:, None] == predictions[None, :], axis=1)
    expected = predictions[np.argmax(counts)]
    model = HardVotingModel(tuple(_ConstantModel(value, 1) for value in values))
    actual = jax.jit(model)(jnp.zeros((2, 3, 1), dtype=jnp.float64))
    np.testing.assert_array_equal(actual, np.full((2, 3, 1), expected))
    np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))


class _VotePrediction(AbstractArrayModel):
    value: jax.Array
    in_size: int = eqx.field(static=True, default=1)
    out_size: tuple[int, ...] = eqx.field(static=True)

    def __init__(self, value: jax.Array) -> None:
        self.value = value
        self.out_size = value.shape

    def __call__(self, x: Any, /, *, key: Any = None) -> jax.Array:
        del x, key
        return self.value


@pytest.mark.parametrize("dtype", (jnp.int32, jnp.float64, jnp.complex128))
def test_hard_vote_elementwise_reference(dtype: Any) -> None:
    values = np.random.default_rng(8).integers(-3, 4, size=(17, 2, 3))
    counts = np.sum(values[:, None] == values[None, :], axis=1)
    expected = np.take_along_axis(values, np.argmax(counts, axis=0)[None], axis=0)[0]
    model = HardVotingModel(
        tuple(_VotePrediction(jnp.asarray(value, dtype=dtype)) for value in values)
    )
    actual = jax.jit(model)(jnp.zeros((1,), dtype=jnp.float64))
    np.testing.assert_array_equal(actual, expected)
