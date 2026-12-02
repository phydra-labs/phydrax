from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx
from phydrax import AbstractConstructionCertificate
from phydrax.nn.models import (
    InputConvexCertificate,
    InputConvexNetwork,
    PartiallyInputConvexNetwork,
)
from phydrax.nn.parameters import PositiveTransform


def test_input_convex_network_has_positive_semidefinite_hessians() -> None:
    model = InputConvexNetwork(
        in_size=3,
        width_size=12,
        depth=3,
        activation="softplus",
        key=jr.key(0),
    )
    points = jr.normal(jr.key(1), (8, 3))
    hessians = jax.jit(jax.vmap(model.hessian))(points)
    eigenvalues = jax.vmap(jnp.linalg.eigvalsh)(hessians)

    assert jnp.min(eigenvalues) >= -1e-9
    assert jnp.all(jnp.isfinite(hessians))


def test_input_convex_gradient_is_monotone() -> None:
    model = InputConvexNetwork(in_size=2, width_size=10, depth=2, key=jr.key(2))
    first = jnp.asarray([-0.5, 0.8])
    second = jnp.asarray([0.7, -0.2])
    monotonicity = jnp.vdot(
        model.gradient(first) - model.gradient(second), first - second
    ).real

    assert monotonicity >= -1e-9


def test_input_convex_certificate_is_structural_construction_evidence() -> None:
    first = InputConvexNetwork(in_size=3, width_size=6, depth=2, key=jr.key(8))
    retrained = InputConvexNetwork(in_size=3, width_size=6, depth=2, key=jr.key(9))
    relu = InputConvexNetwork(
        in_size=3, width_size=6, depth=2, activation="relu", key=jr.key(8)
    )
    certificate = first.input_convex_certificate()

    assert isinstance(certificate, AbstractConstructionCertificate)
    assert certificate.capability_id == "input-convex"
    assert certificate.context_size is None
    assert certificate.convex_input_size == 3
    assert certificate.certificate_id == (
        retrained.input_convex_certificate().certificate_id
    )
    assert certificate.certificate_id != relu.input_convex_certificate().certificate_id


def test_input_convex_certificate_refuses_unconstrained_hidden_couplings() -> None:
    model = InputConvexNetwork(in_size=2, width_size=4, depth=2, key=jr.key(11))
    tampered = eqx.tree_at(
        lambda value: value.state_layers[0].weight_transform,
        model,
        None,
        is_leaf=lambda value: value is None,
    )

    with pytest.raises(ValueError, match="positive hidden-state couplings"):
        tampered.input_convex_certificate()


def test_positive_hidden_weights_survive_optimizer_style_raw_updates() -> None:
    model = InputConvexNetwork(in_size=2, width_size=8, depth=3, key=jr.key(3))
    updates = jax.tree.map(
        lambda leaf: -0.2 * jnp.ones_like(leaf) if eqx.is_array(leaf) else None,
        model,
    )
    updated = eqx.apply_updates(model, updates)

    for layer in updated.state_layers:
        effective = layer.weight_transform(layer.weight)
        assert jnp.all(effective > 0.0)
    assert (
        jnp.min(jnp.linalg.eigvalsh(updated.hessian(jnp.asarray([0.2, -0.4])))) >= -1e-9
    )


def test_partially_input_convex_network_is_convex_only_in_designated_input() -> None:
    model = PartiallyInputConvexNetwork(
        context_size=2,
        convex_size=3,
        width_size=11,
        depth=3,
        key=jr.key(5),
    )
    contexts = jr.normal(jr.key(6), (5, 2))
    convex_inputs = jr.normal(jr.key(7), (5, 3))
    hessians = jax.vmap(model.convex_hessian)(contexts, convex_inputs)
    eigenvalues = jax.vmap(jnp.linalg.eigvalsh)(hessians)
    outputs = jax.jit(jax.vmap(model))((contexts, convex_inputs))

    assert outputs.shape == (5,)
    assert jnp.min(eigenvalues) >= -1e-9
    assert jnp.all(jnp.isfinite(hessians))


def test_partial_input_convex_certificate_names_the_convex_argument() -> None:
    model = PartiallyInputConvexNetwork(
        context_size=2, convex_size=3, width_size=5, depth=2, key=jr.key(10)
    )
    certificate = model.input_convex_certificate()
    joint = InputConvexNetwork(in_size=3, width_size=5, depth=2, key=jr.key(10))

    assert certificate.construction == "partially-input-convex-network"
    assert (certificate.context_size, certificate.convex_input_size) == (2, 3)
    assert certificate.certificate_id != joint.input_convex_certificate().certificate_id


def test_bound_input_convex_field_carries_certificate_until_transformed() -> None:
    # ty: ignore[invalid-argument-type]
    domain = phx.domain.HyperRectangle((-1.0, -1.0), (1.0, 1.0))
    model = InputConvexNetwork(in_size=2, width_size=4, depth=2, key=jr.key(12))
    field = domain.Model("x")(model)
    attached = field.metadata["input_convex_certificate"]

    assert isinstance(attached, InputConvexCertificate)
    assert attached.certificate_id == model.input_convex_certificate().certificate_id
    assert "input_convex_certificate" not in (-field).metadata
    assert "input_convex_certificate" not in (field * field).metadata

    boundary = domain.component({"x": phx.domain.Boundary()})
    enforced = phx.enforcement.enforce_dirichlet(field, boundary, target=0.0)
    assert "input_convex_certificate" not in enforced.metadata


def test_negative_offset_coupling_cannot_certify_a_nonconvex_potential() -> None:
    model = InputConvexNetwork(
        in_size="scalar", width_size=1, depth=1, activation="softplus", key=jr.key(17)
    )
    invalid = eqx.tree_at(
        lambda value: (
            value.input_layers[0].weight,
            value.input_layers[0].bias,
            value.input_layers[1].weight,
            value.input_layers[1].bias,
            value.state_layers[0].weight,
            value.state_layers[0].weight_transform,
        ),
        model,
        (
            jnp.ones((1, 1)),
            jnp.zeros((1,)),
            jnp.zeros((1, 1)),
            jnp.zeros((1,)),
            jnp.full((1, 1), -20.0),
            PositiveTransform(minimum=-2.0),
        ),
    )
    # This is a physically negative curvature, not merely a different wrapper.
    assert float(invalid.hessian(jnp.asarray(0.0))) < -0.49
    with pytest.raises(ValueError):
        invalid.input_convex_certificate()
    with pytest.raises(ValueError):
        invalid.model_execution_contract()


def test_nondecreasing_input_convex_networks_stay_convex_under_convex_features() -> None:
    joint = InputConvexNetwork(
        in_size=3,
        width_size=6,
        depth=2,
        input_monotonicity="nondecreasing",
        key=jr.key(31),
    )
    partial = PartiallyInputConvexNetwork(
        context_size=2,
        convex_size=3,
        width_size=6,
        depth=2,
        input_monotonicity="nondecreasing",
        key=jr.key(32),
    )
    context = jnp.asarray([0.4, -1.3])
    points = jr.normal(jr.key(33), (16, 3)) * 2.0

    def composed(
        model_value: Callable[[jax.Array], jax.Array], x: jax.Array
    ) -> jax.Array:
        # Squared and shifted-squared features are convex but not affine.
        return model_value(jnp.stack((x[0] ** 2, (x[1] - x[2]) ** 2, x[2] ** 2)))

    for value in (joint, lambda features: partial((context, features))):
        gradients = jax.vmap(jax.grad(value))(points)
        assert bool(jnp.all(gradients >= 0.0))
        hessians = jax.vmap(jax.hessian(lambda x: composed(value, x)))(points)
        assert float(jnp.min(jnp.linalg.eigvalsh(hessians))) >= -1e-9
    certificate = joint.input_convex_certificate()
    assert certificate.input_monotonicity == "nondecreasing"
    unconstrained = InputConvexNetwork(in_size=3, width_size=6, depth=2, key=jr.key(31))
    assert unconstrained.input_convex_certificate().input_monotonicity == "unconstrained"
    assert certificate.certificate_id != (
        unconstrained.input_convex_certificate().certificate_id
    )
    tampered = eqx.tree_at(
        lambda model: model.input_layers[1].weight_transform,
        joint,
        PositiveTransform(minimum=-1.0),
    )
    with pytest.raises(ValueError, match="positive convex-input weights"):
        tampered.input_convex_certificate()
