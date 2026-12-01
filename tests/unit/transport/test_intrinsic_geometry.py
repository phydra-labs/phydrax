#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.axes as cx


def test_intrinsic_transport_cost_and_riemannian_flow_metric() -> None:
    sphere = phx.metrix.SphereManifold(3)
    cost = phx.transport.IntrinsicSquaredDistanceCost(sphere)
    points = jnp.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    matrix = cost.matrix(points, points)
    assert jnp.allclose(jnp.diag(matrix), 0.0)
    assert jnp.allclose(matrix[0, 1], (jnp.pi / 2.0) ** 2)

    chart = phx.metrix.CoordinateChart("plane", ("x", "y"))
    metric = phx.metrix.diagonal_metric(
        lambda q: jnp.asarray([2.0, 3.0]),
        chart=chart,
    )
    flow_metric = phx.terms.RiemannianFlowMatchingMetric(metric)
    value = flow_metric(
        jnp.asarray([0.2, -0.1]),
        jnp.asarray([1.0, 2.0]),
        jnp.asarray([0.0, 0.0]),
    )
    assert jnp.allclose(value, 14.0)


def test_compiled_intrinsic_cost_matrix_uses_live_signed_curvature() -> None:
    points = jnp.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float64)

    def pair(curvature: Array) -> Array:
        geometry = phx.metrix.StereographicSpaceForm(2, curvature=curvature)
        matrix = phx.transport.IntrinsicSquaredDistanceCost(geometry).matrix(
            points, points
        )
        return matrix[0, 1] + jnp.trace(matrix)

    # Include coincident entries in the differentiated scalar so that an
    # inactive singular branch in the cost kernel would fail this check.
    first = jax.grad(pair)
    second = jax.grad(first)

    @jax.jit
    def jet(curvature: Array) -> tuple[Array, Array, Array]:
        return pair(curvature), first(curvature), second(curvature)

    flat = jet(jnp.asarray(0.0, dtype=points.dtype))
    np.testing.assert_allclose(flat, (1.0, -1.0 / 6.0, 23.0 / 360.0), rtol=2e-13)
    for sign in (-1.0, 1.0):
        curvature = sign * 0.75
        root = math.sqrt(abs(curvature))
        radial = math.atan(root / 2) if sign > 0 else math.atanh(root / 2)
        value, gradient, hessian = jet(jnp.asarray(curvature, dtype=points.dtype))
        np.testing.assert_allclose(value, (2 * radial / root) ** 2, rtol=2e-13)
        assert bool(jnp.isfinite(gradient) & jnp.isfinite(hessian))


@pytest.mark.parametrize("unbalanced", [False, True])
def test_prepared_intrinsic_self_cost_refuses_changed_curvature(unbalanced: bool) -> None:
    points = jnp.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=jnp.float64)
    weights = cx.AxisArray(jnp.asarray([0.5, 0.5]), dims=("atom",))
    measure = phx.integration.discrete(points, weights, axes="atom", normalized=True)
    flat = phx.transport.IntrinsicSquaredDistanceCost(
        phx.metrix.StereographicSpaceForm(2, curvature=0.0)
    )
    curved = phx.transport.IntrinsicSquaredDistanceCost(
        phx.metrix.StereographicSpaceForm(2, curvature=0.75)
    )
    assert flat.cost_id == curved.cost_id
    assert not bool(
        jnp.allclose(flat.matrix(points, points), curved.matrix(points, points))
    )

    if unbalanced:
        reference = phx.transport.prepare_unbalanced_sinkhorn_reference(
            measure,
            cost=flat,
            solver=phx.transport.UnbalancedSinkhorn(0.4, max_iterations=80),
            source_marginal_penalty=1.0,
            target_marginal_penalty=1.0,
        )
        outcome = phx.transport.unbalanced_sinkhorn_divergence_against(measure, reference)
        stale = eqx.tree_at(lambda item: item.cost, reference, curved)
        with pytest.raises(eqx.EquinoxRuntimeError, match="intrinsic cost is stale"):
            phx.transport.unbalanced_sinkhorn_divergence_against(measure, stale)
    else:
        reference = phx.transport.prepare_sinkhorn_reference(
            measure, cost=flat, solver=phx.transport.Sinkhorn(0.4, max_iterations=20)
        )
        outcome = phx.transport.sinkhorn_divergence_against(measure, reference)
        stale = eqx.tree_at(lambda item: item.cost, reference, curved)
        with pytest.raises(eqx.EquinoxRuntimeError, match="intrinsic cost is stale"):
            phx.transport.sinkhorn_divergence_against(measure, stale)

    assert bool(outcome.converged)
    np.testing.assert_allclose(outcome.value, 0.0, atol=1e-13)
