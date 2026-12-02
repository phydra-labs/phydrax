#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import importlib.metadata
import json
from dataclasses import replace
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phydrax as phx
from phydrax.privacy._provider import (
    _add_gaussian_noise,
    _clipped_grad,
    _poisson_batches,
    _prepare_private_gradient,
)


@pytest.fixture
def dp_accounting_runtime() -> None:
    pytest.importorskip("dp_accounting")


class _LinearOperator(phx.nn.operator.AbstractOperatorModel):
    weight: jax.Array
    in_size: Literal["scalar"] = eqx.field(static=True)
    out_size: Literal["scalar"] = eqx.field(static=True)

    def __init__(self) -> None:
        self.weight = jnp.asarray([[1.0]], dtype=jnp.float32)
        self.in_size = "scalar"
        self.out_size = "scalar"

    @property
    def operator_contract(self) -> Any:
        return phx.nn.operator.operator_architecture_contract("DeepONet")

    def __call_operator_batch__(self, batch: Any, *, key: Any = None) -> Any:
        del key
        values = batch.input("state").values
        assert values is not None
        return (values[..., None] @ self.weight)[..., 0]

    def __call__(self, batch: Any, *, key: Any = None) -> Any:
        return self.__call_operator_batch__(batch, key=key)


def _dataset(cases: int = 4) -> Any:
    axis = phx.nn.operator.OperatorAxis(
        "x",
        jnp.linspace(0.0, 1.0, 8),
        quadrature_weights=jnp.full((8,), 1.0 / 8.0),
    )
    offsets = jnp.arange(cases, dtype="float64")[:, None]
    values = offsets + axis.nodes[None, :]
    return phx.nn.operator.training.operator_dataset_from_arrays(
        {"state": values},
        {"output": 2.0 * values},
        source_axes={"state": (axis,)},
        query_axes=(axis,),
    )


def _task() -> Any:
    return phx.nn.operator.OperatorTask(
        "private-map",
        dimension_basis=("length",),
        fields=(
            phx.nn.operator.OperatorFieldSpec(
                "input",
                role="source",
                source_name="state",
                dimension=phx.units.DIMENSIONLESS,
            ),
            phx.nn.operator.OperatorFieldSpec(
                "output",
                role="target",
                query_name="query",
                dimension=phx.units.DIMENSIONLESS,
            ),
        ),
        queries=(
            phx.nn.operator.OperatorQuerySpec(
                "query",
                geometry_kind="tensor_grid",
                coordinate_components=("x",),
                coordinate_dimensions=(phx.units.LENGTH,),
            ),
        ),
        problem=phx.nn.operator.OperatorProblemSpec(
            source_query_relation="coincident",
            query_is_fixed=False,
        ),
    )


def _privacy(iterations: int = 2) -> Any:
    definition = phx.privacy.PrivacyDefinition(
        phx.privacy.PrivacyUnit("operator-case"),
        phx.privacy.NeighboringRelation.ADD_OR_REMOVE_ONE,
    )
    scope = phx.privacy.PrivateDataScope("operator-study", definition)
    return phx.privacy.PrivateTrainingPlan(
        phx.privacy.DPSGDPlan(
            scope,
            phx.privacy.PrivacyBudget(5.0, 1e-5),
            sampling_probability=0.5,
            iterations=iterations,
            clipping_norm=1.0,
            normalize_by=2.0,
            dtype="float32",
        )
    )


def _fit(
    dataset: Any,
    privacy: Any,
    *,
    steps: Any,
    checkpoint_path: Any = None,
    resume: Any = False,
    key_seed: Any = 7,
) -> Any:
    task = _task()
    output_port = task.field_by_name["output"].value_port()
    return phx.nn.operator.training.fit_operator(
        _LinearOperator(),
        dataset,
        task=task,
        training_evidence=phx.nn.operator.OperatorTrainingEvidence("task_specific"),
        output_ports={"output": output_port},
        port_mapping=phx.PortMapping(
            outputs=((output_port.port_id, output_port.port_id),)
        ),
        steps=steps,
        privacy=privacy,
        include_model_losses=False,
        loss_terms=(phx.nn.operator.training.SupervisedOperatorLoss(),),
        key=jr.key(key_seed),
        checkpoint_path=checkpoint_path,
        checkpoint_every=1,
        resume=resume,
        jit=True,
    )


def _assert_models_equal(left: Any, right: Any) -> None:
    for left_leaf, right_leaf in zip(
        jax.tree.leaves(left), jax.tree.leaves(right), strict=True
    ):
        if isinstance(left_leaf, jax.Array):
            assert jnp.array_equal(left_leaf, right_leaf)


def test_native_provider_identity_and_qualification_profile() -> None:
    plan = _privacy(iterations=3).mechanism
    expected_version = importlib.metadata.version("phydrax")
    assert plan.provider_id == "phydrax-native"
    assert plan.provider_version == expected_version

    declaration = phx.qualification.builtin_capability_catalog().declaration(
        "privacy.control-plane"
    )
    (profile,) = declaration.profiles
    assert profile.provider == "phydrax-native"
    assert profile.version == expected_version
    assert all(
        dict(item.attributes)["provider-version"] == expected_version
        for item in profile.support_tuples
    )

    with pytest.raises(ValueError, match="phydrax-native"):
        phx.privacy.DPSGDPlan(
            plan.scope,
            plan.budget,
            sampling_probability=0.5,
            iterations=2,
            clipping_norm=1.0,
            provider_id="jax-privacy",
            provider_version="2.0.0",
        )


def test_native_clipped_grad_zeros_padding_and_nan_gradients() -> None:
    def loss(
        params: dict[str, jax.Array],
        batch: jax.Array,
        key: jax.Array,
    ) -> jax.Array:
        # keep_batch_dim=True delivers singleton shape (1, 2) per case.
        assert batch.shape == (1, 2)
        del key
        scale = batch[0, 0]
        offset = batch[0, 1]
        return jnp.sum(params["w"] * scale) + params["b"] * offset

    params = {
        "w": jnp.asarray([1.0, 2.0], dtype=jnp.float64),
        "b": jnp.asarray(0.5, dtype=jnp.float64),
    }
    # Case 0: grad_w = [3, 3], grad_b = 4 -> norm = sqrt(9+9+16) = sqrt(34) > 2.0
    # Case 1: grad_w = [0.3, 0.3], grad_b = 0.4 -> norm = sqrt(0.34) < 2.0 (unclipped)
    # Case 2: padding example with huge/NaN gradient -> must zero entire case
    # Case 3: non-padding example with NaN in one leaf -> nan_safe zeros ENTIRE case
    # Case 4: exact zero gradient -> must stay zero (no 0/0 NaN)
    batch = jnp.asarray(
        [
            [3.0, 4.0],
            [0.3, 0.4],
            [jnp.nan, 1e9],
            [5.0, jnp.nan],
            [0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    padding = jnp.asarray([False, False, True, False, False], dtype=jnp.bool_)
    clip_fn = _clipped_grad(
        loss,
        l2_clip_norm=2.0,
        normalize_by=2.5,
        microbatch_size=None,
        nan_safe=True,
        dtype=np.float64,
        argnums=0,
        batch_argnums=1,
        keep_batch_dim=True,
        prng_argnum=2,
    )
    actual = jax.jit(clip_fn)(params, batch, jr.key(11), is_padding_example=padding)

    norm0 = float(np.sqrt(3.0**2 + 3.0**2 + 4.0**2))
    scale0 = 2.0 / norm0
    expected_w = (np.asarray([3.0, 3.0]) * scale0 + np.asarray([0.3, 0.3])) / 2.5
    expected_b = (4.0 * scale0 + 0.4) / 2.5
    np.testing.assert_allclose(
        np.asarray(actual["w"]), expected_w, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(actual["b"]), expected_b, rtol=1e-12, atol=1e-12
    )
    assert actual["w"].dtype == jnp.float64
    assert actual["b"].dtype == jnp.float64

    all_padded = clip_fn(
        params,
        batch,
        jr.key(11),
        is_padding_example=jnp.ones((5,), dtype=jnp.bool_),
    )
    np.testing.assert_array_equal(np.asarray(all_padded["w"]), np.zeros(2))
    np.testing.assert_array_equal(np.asarray(all_padded["b"]), 0.0)


@pytest.mark.parametrize("microbatch_size", [None, 1], ids=["vectorized", "scan"])
def test_jitted_private_gradient_preserves_direction_at_float32_limit(
    microbatch_size: int | None,
) -> None:
    def loss(weight: jax.Array, example: jax.Array) -> jax.Array:
        return jnp.sum(weight * example[0])

    clipped = _clipped_grad(loss, l2_clip_norm=1.0, microbatch_size=microbatch_size)
    data = jnp.asarray([[3.0e38, -3.0e38]], dtype=jnp.float32)
    actual = jax.jit(clipped)(jnp.zeros(2, dtype=jnp.float32), data)
    np.testing.assert_allclose(actual, np.array([1.0, -1.0]) / np.sqrt(2.0), rtol=2e-7)


def test_native_clipped_grad_microbatch_equivalence_and_prng_splitting() -> None:
    def stochastic_loss(
        params: dict[str, jax.Array],
        batch: jax.Array,
        key: jax.Array,
    ) -> jax.Array:
        noise = jr.normal(key, (2,), dtype=jnp.float64)
        return jnp.sum(params["w"] * (batch[0] + 0.1 * noise)) + params["b"] * batch[0, 0]

    params = {
        "w": jnp.asarray([0.2, -0.4], dtype=jnp.float64),
        "b": jnp.asarray(1.0, dtype=jnp.float64),
    }
    batch = jnp.asarray(
        [
            [2.0, -3.0],
            [0.1, 0.2],
            [-4.0, 1.5],
            [0.5, -0.5],
            [3.0, 2.0],
        ],
        dtype=jnp.float64,
    )
    padding = jnp.asarray([False, True, False, False, False], dtype=jnp.bool_)
    key = jr.key(42)

    results = {}
    for microbatch_size in (None, 1, 2, 3):
        fn = _clipped_grad(
            stochastic_loss,
            l2_clip_norm=1.5,
            normalize_by=4.0,
            microbatch_size=microbatch_size,
            nan_safe=True,
            dtype=np.float64,
            argnums=0,
            batch_argnums=1,
            keep_batch_dim=True,
            prng_argnum=2,
        )
        results[microbatch_size] = jax.jit(fn)(
            params, batch, key, is_padding_example=padding
        )

    reference = results[None]
    for microbatch_size in (1, 2, 3):
        for leaf_name in ("w", "b"):
            np.testing.assert_allclose(
                np.asarray(results[microbatch_size][leaf_name]),
                np.asarray(reference[leaf_name]),
                rtol=1e-13,
                atol=1e-13,
            )


def test_private_preparation_refuses_legacy_noise_key() -> None:
    with pytest.raises(TypeError, match="typed PRNG key"):
        _prepare_private_gradient(
            _privacy(), noise_key=jr.key_data(jr.key(1)), sampler_seed=1
        )


def test_private_preparation_refuses_unrepresentable_aggregate(
    dp_accounting_runtime: None,
) -> None:
    training = _privacy(1)
    mechanism = replace(training.mechanism, clipping_norm=1.0e38, normalize_by=10.0)
    prepared = _prepare_private_gradient(
        replace(training, mechanism=mechanism), noise_key=jr.key(1), sampler_seed=2
    )
    with pytest.raises(ValueError, match="sum exceeds"):
        prepared.batch_iterator(8)


def test_native_gaussian_privatizer_is_stateless_and_typed() -> None:
    gradient = {
        "w": jnp.asarray([1.0, -2.0, 0.5], dtype=jnp.float32),
        "b": jnp.asarray(0.25, dtype=jnp.float32),
    }
    key_a = jr.key(101)
    key_b = jr.key(102)
    noisy_a1 = _add_gaussian_noise(
        gradient, key_a, stddev=0.5, dtype=np.dtype(np.float32)
    )
    noisy_a2 = _add_gaussian_noise(
        gradient, key_a, stddev=0.5, dtype=np.dtype(np.float32)
    )
    noisy_b = _add_gaussian_noise(gradient, key_b, stddev=0.5, dtype=np.dtype(np.float32))
    for name in ("w", "b"):
        assert noisy_a1[name].dtype == jnp.float32
        np.testing.assert_array_equal(
            np.asarray(noisy_a1[name]), np.asarray(noisy_a2[name])
        )
        assert not np.array_equal(np.asarray(noisy_a1[name]), np.asarray(noisy_b[name]))


def test_native_poisson_sampler_is_deterministic_across_checkpoint_resume() -> None:
    full = list(
        _poisson_batches(
            32,
            sampling_probability=0.35,
            iterations=10,
            seed=12345,
            start_step=0,
        )
    )
    assert len(full) == 10
    oracle = np.random.default_rng(12345)
    for batch in full:
        np.testing.assert_array_equal(batch, np.flatnonzero(oracle.random(32) < 0.35))
        assert batch.ndim == 1
        assert np.all(batch >= 0) and np.all(batch < 32)
        assert np.unique(batch).size == batch.size

    resumed = list(
        _poisson_batches(
            32,
            sampling_probability=0.35,
            iterations=10,
            seed=12345,
            start_step=4,
        )
    )
    assert len(resumed) == 6
    for expected, actual in zip(full[4:], resumed, strict=True):
        np.testing.assert_array_equal(actual, expected)

    finished = list(
        _poisson_batches(
            32,
            sampling_probability=0.35,
            iterations=10,
            seed=12345,
            start_step=10,
        )
    )
    assert finished == []


def test_private_operator_fit_resume_and_artifact_preserve_release_boundary(
    dp_accounting_runtime: None,
    tmp_path: Any,
) -> None:
    dataset = _dataset()
    privacy = _privacy()
    uninterrupted = _fit(dataset, privacy, steps=2)

    assert uninterrupted.completed_steps == 2
    assert uninterrupted.privacy_certificate is not None
    assert not uninterrupted.privacy_certificate.public_release_allowed
    assert uninterrupted.history.initial_metrics == {}
    assert uninterrupted.history.final_metrics == {}
    assert uninterrupted.history.train_metrics == ({}, {})
    with pytest.raises(ValueError, match="not released"):
        _ = uninterrupted.initial_loss

    checkpoint = tmp_path / "private-checkpoint"
    partial = _fit(dataset, privacy, steps=1, checkpoint_path=checkpoint)
    assert partial.privacy_certificate is not None
    assert partial.privacy_certificate.guarantee.epsilon < (
        uninterrupted.privacy_certificate.guarantee.epsilon
    )
    checkpoint_manifest = json.loads(
        (checkpoint / "manifest.json").read_text(encoding="utf-8")
    )
    assert checkpoint_manifest["metadata"]["privacy_classification"] == "restricted"
    resumed = _fit(
        dataset,
        privacy,
        steps=2,
        checkpoint_path=checkpoint,
        resume=True,
        key_seed=999,
    )
    assert resumed.resumed_from_step == 1
    _assert_models_equal(uninterrupted.execution_model, resumed.execution_model)
    assert resumed.privacy_certificate == uninterrupted.privacy_certificate

    trained = uninterrupted.trained_operator
    assert trained is not None
    assert trained.privacy_certificate == uninterrupted.privacy_certificate
    artifact = tmp_path / "private-operator"
    with pytest.raises(ValueError, match="restricted training state"):
        phx.nn.operator.training.save_operator_artifact(
            artifact,
            trained,
            training_state=jnp.asarray(1.0),
            portable=False,
            execution_model_factory_id="tests.private-linear",
        )
    with pytest.raises(PermissionError, match="not qualified"):
        phx.nn.operator.training.save_operator_artifact(
            tmp_path / "public-operator",
            trained,
            portable=False,
            execution_model_factory_id="tests.private-linear",
            public_release=True,
        )
    phx.nn.operator.training.save_operator_artifact(
        artifact,
        trained,
        portable=False,
        execution_model_factory_id="tests.private-linear",
    )
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    serialized = json.dumps(manifest, sort_keys=True)
    assert manifest["privacy_certificate"]["certificate_id"] == (
        uninterrupted.privacy_certificate.certificate_id
    )
    assert manifest["privacy_classification"] == "restricted"
    assert "train_metrics" not in serialized
    assert "sampler_seed" not in serialized
    assert "key_data" not in serialized
    manifest_path = artifact / "manifest.json"
    manifest["privacy_classification"] = "public"
    manifest_path.write_text(
        json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(PermissionError, match="not qualified"):
        phx.nn.operator.training.load_operator_artifact_manifest(artifact)
    manifest["privacy_classification"] = "restricted"
    manifest_path.write_text(
        json.dumps(manifest, allow_nan=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    restored = phx.nn.operator.training.load_trained_operator(
        artifact,
        execution_model_like=_LinearOperator(),
    )
    assert restored.privacy_certificate == uninterrupted.privacy_certificate


def test_private_operator_fit_rejects_unaccounted_surfaces(
    dp_accounting_runtime: None,
) -> None:
    dataset = _dataset()
    privacy = _privacy(iterations=1)
    common = {
        "privacy": privacy,
        "steps": 1,
        "include_model_losses": False,
        "loss_terms": (phx.nn.operator.training.SupervisedOperatorLoss(),),
        "jit": False,
    }
    with pytest.raises(ValueError, match="normalization"):
        phx.nn.operator.training.fit_operator(
            _LinearOperator(),
            dataset,
            normalization="fit",
            # ty: ignore[invalid-argument-type]
            **common,
        )
    with pytest.raises(ValueError, match="include_model_losses"):
        phx.nn.operator.training.fit_operator(
            _LinearOperator(),
            dataset,
            # ty: ignore[invalid-argument-type]
            **(common | {"include_model_losses": True}),
        )
    with pytest.raises(ValueError, match="explicitly public"):
        phx.nn.operator.training.fit_operator(
            _LinearOperator(),
            dataset,
            validation=dataset,
            # ty: ignore[invalid-argument-type]
            **common,
        )
