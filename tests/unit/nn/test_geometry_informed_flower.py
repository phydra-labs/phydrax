#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx


def _model(*, key: Any = jr.key(0), **overrides: Any) -> Any:
    options = {
        "in_channels": "scalar",
        "out_channels": "scalar",
        "coord_dim": 1,
        "latent_shape": (8,),
        "latent_channels": 4,
        "flower_width": 4,
        "flower_levels": 1,
        "flower_num_heads": 1,
        "flower_groups": 1,
        "encoder_neighbors": 4,
        "decoder_neighbors": 4,
        "transfer_width": 4,
        "transfer_depth": 1,
        "source_key": "u",
    }
    options.update(overrides)
    # ty: ignore[invalid-argument-type]
    return phx.nn.operator.architectures.GeometryInformedFlower(**options, key=key)


def _point_batch(
    *,
    cases: Any = 0,
    condition: Any = None,
    query_weights: Any = None,
    query_mask: Any = None,
) -> Any:
    nodes = jnp.linspace(0.0, 1.0, 8)
    query_nodes = jnp.linspace(0.05, 0.95, 5)
    values = 1.0 + jnp.sin(2.0 * jnp.pi * nodes)
    source_weights = jnp.array([0.05, 0.1, 0.15, 0.2, 0.2, 0.15, 0.1, 0.05])
    if cases:
        coordinates = jnp.broadcast_to(nodes[None, :, None], (cases, 8, 1))
        query_coordinates = jnp.broadcast_to(query_nodes[None, :, None], (cases, 5, 1))
        values = jnp.broadcast_to(values[None, :], (cases, 8))
        source_weights = jnp.broadcast_to(source_weights[None, :], (cases, 8))
        inputs = {
            "u": phx.nn.operator.FunctionSamples(
                values=values,
                coordinates=coordinates,
                quadrature_weights=source_weights,
            )
        }
        if condition is not None:
            inputs["dt"] = phx.nn.operator.FunctionSamples(values=condition)
        return phx.nn.operator.OperatorBatch(
            inputs=inputs,
            queries={
                "query": phx.nn.operator.FunctionSamples(
                    values=None,
                    coordinates=query_coordinates,
                    quadrature_weights=query_weights,
                    mask=query_mask,
                )
            },
            case_axes=("case",),
        )
    return phx.nn.operator.OperatorBatch(
        inputs={
            "u": phx.nn.operator.FunctionSamples(
                values=values,
                coordinates=nodes[:, None],
                quadrature_weights=source_weights,
            )
        },
        queries={
            "query": phx.nn.operator.FunctionSamples(
                values=None,
                coordinates=query_nodes[:, None],
                quadrature_weights=query_weights,
                mask=query_mask,
            )
        },
    )


def test_geometry_informed_flower_runs_jit_and_has_finite_gradients() -> None:
    model = _model(key=jr.key(1))
    batch = _point_batch()

    output = eqx.filter_jit(lambda current, data: current(data))(model, batch)
    loss, gradient = eqx.filter_value_and_grad(
        lambda current: jnp.mean(current(batch) ** 2)
    )(model)
    gradient_leaves = [
        leaf for leaf in jax.tree_util.tree_leaves(gradient) if eqx.is_inexact_array(leaf)
    ]

    assert output.shape == (5,)
    assert jnp.all(jnp.isfinite(output))
    assert jnp.isfinite(loss)
    assert gradient_leaves
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in gradient_leaves)


def test_geometry_informed_flower_enforces_end_to_end_conservation() -> None:
    query_weights = jnp.array([0.1, 0.2, 0.25, 0.25, 0.2])
    query_mask = jnp.array([True, True, False, True, True])
    batch = _point_batch(query_weights=query_weights, query_mask=query_mask)
    model = _model(key=jr.key(4), conserve_mass=True)

    output, diagnostics = model.evaluate_with_diagnostics(batch)
    source = batch.input("u")
    source_mass = jnp.sum(jnp.asarray(source.values) * source.weights())
    target_mass = jnp.sum(output * batch.require_single_query().weights())

    assert output[2] == 0.0
    assert jnp.allclose(target_mass, source_mass, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(diagnostics.source_mass[..., 0], source_mass)
    assert jnp.allclose(diagnostics.target_mass_after_projection[..., 0], source_mass)
    assert diagnostics.conservation_correction is not None

    missing_query_measure = _point_batch()
    with pytest.raises(ValueError, match="explicit query quadrature"):
        model(missing_query_measure)


def test_geometry_informed_flower_projects_explicit_hard_latent_support() -> None:
    for support_kind in ("occupancy", "sdf"):
        nodes = (jnp.arange(8, dtype="float64") + 0.5) / 8.0
        sdf = jnp.abs(nodes - 0.5) - 0.3
        expected_mask = sdf < 0.0
        support_values = (
            expected_mask.astype("float64") if support_kind == "occupancy" else sdf
        )
        batch = phx.nn.operator.OperatorBatch(
            inputs={
                "u": phx.nn.operator.FunctionSamples(
                    values=jnp.sin(2.0 * jnp.pi * nodes),
                    coordinates=nodes[:, None],
                    quadrature_weights=jnp.full((8,), 1.0 / 8.0),
                    mask=expected_mask,
                ),
                "support": phx.nn.operator.FunctionSamples(
                    values=support_values,
                    coordinates=nodes[:, None],
                ),
            },
            queries={
                "query": phx.nn.operator.FunctionSamples(
                    values=None,
                    coordinates=nodes[expected_mask, None],
                )
            },
        )
        model = _model(
            key=jr.key(2),
            flower_levels=2,
            latent_support_key="support",
            latent_support_kind=support_kind,
            latent_support_neighbors=1,
        )

        output, diagnostics = model.evaluate_with_diagnostics(batch)

        assert output.shape == (int(jnp.sum(expected_mask)),)
        assert jnp.all(jnp.isfinite(output))
        assert jnp.array_equal(diagnostics.latent_mask, expected_mask)
        assert jnp.allclose(diagnostics.latent_support, support_values)
        assert isinstance(
            diagnostics.processor, phx.nn.operator.architectures.FlowerDiagnostics
        )
        assert len(diagnostics.processor.blocks) == 3


def test_geometry_informed_flower_propagates_case_conditions_and_diagnostics() -> None:
    condition = jnp.array([[0.0], [1.0]])
    batch = _point_batch(cases=2, condition=condition)
    model = _model(
        key=jr.key(3),
        conditioning_channels={"dt": 1},
    )

    output, diagnostics = eqx.filter_jit(
        lambda current, data: current.evaluate_with_diagnostics(data)
    )(model, batch)

    assert output.shape == (2, 5)
    assert jnp.max(jnp.abs(output[0] - output[1])) > 1e-8
    assert isinstance(
        diagnostics, phx.nn.operator.architectures.GeometryOperatorDiagnostics
    )
    assert isinstance(
        diagnostics.processor, phx.nn.operator.architectures.FlowerDiagnostics
    )
    assert diagnostics.processor.level_shapes == ((8,),)
    assert jnp.allclose(model(batch), output)


def test_latent_inverse_distance_support_reproduces_constant_fields_far_away() -> None:
    nodes = (jnp.arange(8, dtype="float64") + 0.5) / 8.0
    support_coordinates = (100.0 + jnp.arange(8, dtype="float64"))[:, None]
    batch = phx.nn.operator.OperatorBatch(
        inputs={
            "u": phx.nn.operator.FunctionSamples(
                values=jnp.sin(2.0 * jnp.pi * nodes),
                coordinates=nodes[:, None],
                quadrature_weights=jnp.full((8,), 1.0 / 8.0),
            ),
            "support": phx.nn.operator.FunctionSamples(
                values=jnp.full((8,), 0.25),
                coordinates=support_coordinates,
            ),
        },
        queries={
            "query": phx.nn.operator.FunctionSamples(
                values=None,
                coordinates=nodes[:, None],
            )
        },
    )
    model = _model(
        key=jr.key(20),
        latent_support_key="support",
        latent_support_kind="occupancy",
        latent_support_neighbors=4,
        latent_support_threshold=0.1,
    )

    _output, diagnostics = model.evaluate_with_diagnostics(batch)

    assert jnp.allclose(diagnostics.latent_support, 0.25)
    assert jnp.all(diagnostics.latent_mask)


def test_flower_graph_tiles_roundtrip_with_matching_static_template(
    tmp_path: Any,
) -> None:
    model = _model(key=jr.key(21), query_chunk_size=3)
    path = tmp_path / "geometry-flower.eqx"
    eqx.tree_serialise_leaves(path, model)
    restored = eqx.tree_deserialise_leaves(
        path, _model(key=jr.key(21), query_chunk_size=3)
    )

    assert restored.core.encoders[0].target_chunk_size == 3
    assert restored.core.decoder.target_chunk_size == 3
    assert eqx.tree_equal(restored, model)
