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
from jax.typing import DTypeLike

from phydrax.metrix import PoincareBallManifold, SphereManifold, StereographicSpaceForm


def _radial_distance(curvature: float, /) -> float:
    if curvature == 0.0:
        return 1.0
    argument = math.sqrt(abs(curvature)) / 2.0
    ratio = math.atan(argument) if curvature > 0.0 else math.atanh(argument)
    return ratio / argument


def _unit_embed(point: Array, curvature: float, /) -> Array:
    radial = 0.25 * curvature * jnp.sum(point * point)
    return jnp.concatenate(
        (math.sqrt(curvature) * point, jnp.asarray([1.0 - radial]))
    ) / (1.0 + radial)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_compiled_radial_distance_is_twice_differentiable_at_flatness(
    dtype: DTypeLike,
) -> None:
    origin = jnp.zeros(2, dtype=dtype)
    radial = jnp.asarray([1.0, 0.0], dtype=dtype)

    def distance(curvature: Array) -> Array:
        return StereographicSpaceForm(2, curvature=curvature).distance(origin, radial)

    first = jax.grad(distance)
    second = jax.jacfwd(first)

    def jet(curvature: Array) -> tuple[Array, Array, Array]:
        return distance(curvature), first(curvature), second(curvature)

    curvatures = (-0.7, -1e-4, 0.0, 1e-4, 0.7)
    values, gradients, hessians = jax.jit(jax.vmap(jet))(
        jnp.asarray(curvatures, dtype=dtype)
    )
    assert values.dtype == jnp.dtype(dtype)
    rtol = 4e-6 if dtype == jnp.float32 else 2e-13
    np.testing.assert_allclose(
        values, [_radial_distance(k) for k in curvatures], rtol=rtol
    )
    np.testing.assert_allclose(gradients[2], -1 / 12, rtol=rtol)
    np.testing.assert_allclose(hessians[2], 1 / 40, rtol=rtol)
    np.testing.assert_allclose(gradients[1:4], -1 / 12, rtol=4e-5)
    np.testing.assert_allclose(hessians[1:4], 1 / 40, rtol=8e-5)
    assert bool(jnp.all(jnp.isfinite(gradients) & jnp.isfinite(hessians)))


@pytest.mark.parametrize(
    ("dtype", "cutoff"), [(jnp.float32, 1 / 8), (jnp.float64, 1 / 16)]
)
def test_radial_jet_agrees_on_both_sides_of_series_transition(
    dtype: DTypeLike, cutoff: float
) -> None:
    x = jnp.zeros(2, dtype=dtype)
    y = jnp.asarray([1.0, 0.0], dtype=dtype)

    def radial(curvature: Array) -> Array:
        return StereographicSpaceForm(2, curvature=curvature).distance(x, y)

    derivative = jax.grad(radial)
    second_derivative = jax.grad(derivative)
    for sign in (-1.0, 1.0):
        for side in (0.99, 1.01):
            # The algorithm's signed half-chord argument is K/(4+K) here.
            q = sign * side * cutoff
            k = 4.0 * q / (1.0 - q)
            t = k / 4.0
            exact = _radial_distance(k)
            first = (1.0 / (1.0 + t) - exact) / (2.0 * t)
            second = (-1.0 / (1.0 + t) ** 2 - 3.0 * first) / (2.0 * t)
            model_curvature = jnp.asarray(k, dtype=dtype)
            tol = 4e-6 if dtype == jnp.float32 else 5e-13
            np.testing.assert_allclose(
                (
                    radial(model_curvature),
                    derivative(model_curvature),
                    second_derivative(model_curvature),
                ),
                (exact, first / 4.0, second / 16.0),
                atol=tol,
                rtol=tol,
            )


def test_spherical_arc_exp_log_and_embedded_parallel_transport() -> None:
    curvature = 0.75
    manifold = StereographicSpaceForm(2, curvature=curvature)
    sphere = SphereManifold(3)
    x = jnp.asarray([-0.4, 0.25], dtype=jnp.float64)
    y = jnp.asarray([0.7, 0.5], dtype=jnp.float64)
    v = jnp.asarray([0.05, 0.3], dtype=jnp.float64)

    def embed(point: Array) -> Array:
        return _unit_embed(point, curvature)

    a, b = embed(x), embed(y)
    np.testing.assert_allclose(
        manifold.squared_distance(x, y),
        sphere.squared_distance(a, b) / curvature,
        rtol=2e-14,
    )
    step = manifold.log(x, y)
    np.testing.assert_allclose(manifold.exp(x, step), y, atol=2e-14)
    np.testing.assert_allclose(
        manifold.norm(x, step), manifold.distance(x, y), rtol=2e-14
    )
    transported = manifold.transport(x, step, y, v)
    ambient = jax.jvp(embed, (x,), (v,))[1]
    expected = ambient - jnp.vdot(ambient, b) / (1.0 + jnp.vdot(a, b)) * (a + b)
    np.testing.assert_allclose(
        jax.jvp(embed, (y,), (transported,))[1], expected, atol=2e-14
    )
    np.testing.assert_allclose(
        manifold.norm(x, v), manifold.norm(y, transported), rtol=2e-14
    )


def test_hyperbolic_metric_matches_the_existing_ball_at_half_coordinates() -> None:
    manifold = StereographicSpaceForm(2, curvature=-0.8)
    ball = PoincareBallManifold(2, curvature=0.8)
    x = jnp.asarray([-0.4, 0.25], dtype=jnp.float64)
    y = jnp.asarray([0.7, 0.5], dtype=jnp.float64)
    vector = jnp.asarray([0.1, -0.45], dtype=jnp.float64)
    step = manifold.log(x, y)
    np.testing.assert_allclose(
        manifold.squared_distance(x, y), ball.squared_distance(x / 2, y / 2), rtol=2e-14
    )
    np.testing.assert_allclose(step, 2 * ball.log(x / 2, y / 2), rtol=2e-14)
    np.testing.assert_allclose(
        manifold.exp(x, vector), 2 * ball.exp(x / 2, vector / 2), atol=2e-14
    )
    np.testing.assert_allclose(manifold.exp(x, step), y, atol=2e-14)
    transported = manifold.transport(x, step, y, vector)
    np.testing.assert_allclose(
        manifold.norm(y, transported), manifold.norm(x, vector), rtol=2e-14
    )
    np.testing.assert_allclose(
        manifold.transport(y, manifold.log(y, x), x, transported), vector, atol=2e-14
    )


def test_product_metric_cotangent_and_independent_point_operations() -> None:
    manifold = StereographicSpaceForm(2, curvature=0.6)
    points = jnp.asarray([[[0.5, 0.7], [-0.4, 0.2]]], dtype=jnp.float64)
    tangent = jnp.asarray([[[0.1, -0.2], [0.05, 0.08]]], dtype=jnp.float64)
    cotangent = jnp.asarray([[[1.25, 0.5], [-0.3, 2.1]]], dtype=jnp.float64)
    assert bool(manifold.contains(points))
    assert float(manifold.constraint_residual(points)) == 0.0
    assert manifold.transport_is_parallel and manifold.transport_is_isometric
    np.testing.assert_array_equal(manifold.project_tangent(points, tangent), tangent)
    metric_den = 1 + 0.15 * jnp.sum(points**2, axis=-1, keepdims=True)
    np.testing.assert_allclose(
        manifold.egrad_to_rgrad(points, cotangent), cotangent * metric_den**2
    )
    np.testing.assert_allclose(
        manifold.inner(points, manifold.egrad_to_rgrad(points, cotangent), tangent),
        jnp.sum(cotangent * tangent),
        atol=2e-14,
    )
    destination = jax.jit(StereographicSpaceForm.retract)(manifold, points, tangent)
    individual = jax.vmap(manifold.exp)(points[0], tangent[0])
    np.testing.assert_allclose(destination, individual[None, ...], atol=2e-14)
    np.testing.assert_allclose(manifold.log(points, destination), tangent, atol=2e-14)
    np.testing.assert_allclose(
        manifold.squared_distance(points, destination),
        jnp.sum(jax.vmap(manifold.squared_distance)(points[0], individual)),
        atol=2e-14,
    )
    with pytest.raises(ValueError, match="trailing shape"):
        manifold.contains(jnp.zeros(3))


@pytest.mark.parametrize("curvature", [-0.5, 0.0, 0.5])
def test_coincident_squared_distance_has_correct_hessian_and_zero_gradient(
    curvature: float,
) -> None:
    manifold = StereographicSpaceForm(2, curvature=curvature)
    x = jnp.asarray([0.2, -0.45], dtype=jnp.float64)

    def loss(y: Array) -> Array:
        return manifold.squared_distance(x, y)

    assert float(loss(x)) == 0.0
    np.testing.assert_array_equal(jax.grad(loss)(x), jnp.zeros_like(x))
    den = 1 + 0.25 * curvature * jnp.vdot(x, x)
    np.testing.assert_allclose(
        jax.jit(jax.hessian(loss))(x), 2.0 * jnp.eye(2) / den**2, atol=2e-14
    )

    def exponential(v: Array) -> Array:
        return manifold.exp(x, v)

    np.testing.assert_allclose(
        jax.jacfwd(exponential)(jnp.zeros_like(x)), jnp.eye(2), atol=2e-14
    )
    np.testing.assert_allclose(
        jax.jacfwd(lambda y: manifold.log(x, y))(x), jnp.eye(2), atol=2e-14
    )


def test_boundary_cut_locus_and_missing_pole_are_explicit() -> None:
    ball = StereographicSpaceForm(2, curvature=-1.0)
    sphere = StereographicSpaceForm(2, curvature=1.0)
    zero = jnp.zeros(2, dtype=jnp.float64)
    edge = jnp.asarray([2.0, 0.0], dtype=jnp.float64)
    assert not bool(ball.contains(edge))
    assert float(ball.constraint_residual(edge)) > 0.0
    assert not bool(ball.contains(jnp.asarray([jnp.inf, 0.0])))
    with pytest.raises(eqx.EquinoxRuntimeError, match="ball boundary"):
        ball.squared_distance(zero, edge)
    assert bool(sphere.contains(edge)) and bool(sphere.contains(-edge))
    np.testing.assert_allclose(sphere.distance(edge, -edge), math.pi, atol=2e-14)
    with pytest.raises(eqx.EquinoxRuntimeError, match="cut locus"):
        sphere.log(edge, -edge)
    with pytest.raises(eqx.EquinoxRuntimeError, match="cut locus"):
        sphere.transport(edge, zero, -edge, jnp.ones_like(edge))
    with pytest.raises(eqx.EquinoxRuntimeError, match="missing pole"):
        sphere.exp(zero, jnp.asarray([1.1 * math.pi, 0.0]))
    with pytest.raises(eqx.EquinoxRuntimeError, match="missing pole"):
        sphere.log(1.5 * edge, -1.5 * edge)
    with pytest.raises(eqx.EquinoxRuntimeError, match="missing pole"):
        sphere.exp(0.5 * edge, jnp.asarray([3.0, 0.0]))
    with pytest.raises(eqx.EquinoxRuntimeError, match="not finite"):
        StereographicSpaceForm(2, curvature=jnp.inf)
    with pytest.raises(ValueError, match="scalar"):
        StereographicSpaceForm(2, curvature=jnp.ones(1))
    with pytest.raises(TypeError, match="real numeric"):
        StereographicSpaceForm(2, curvature=1j)


def test_spherical_nonradial_exponential_crosses_half_angle_pi_over_two() -> None:
    manifold = StereographicSpaceForm(2, curvature=1.0)
    x = jnp.asarray([0.5, 0.0], dtype=jnp.float64)
    step = jnp.asarray([0.0, (1.0 + 0.25 * 0.5**2) * math.pi], dtype=jnp.float64)
    np.testing.assert_allclose(
        manifold.exp(x, step), jnp.asarray([-8.0, 0.0]), atol=5e-14
    )


def test_chart_admission_respects_working_precision_without_clamping() -> None:
    slack = 2e-7
    x32 = jnp.asarray([2.0 * (1.0 - slack), 0.0], dtype=jnp.float32)
    x64 = jnp.asarray([2.0 * (1.0 - slack), 0.0], dtype=jnp.float64)
    ball32 = StereographicSpaceForm(2, curvature=jnp.asarray(-1.0, dtype=jnp.float32))
    ball64 = StereographicSpaceForm(2, curvature=jnp.asarray(-1.0, dtype=jnp.float64))
    assert not bool(ball32.contains(x32))
    assert bool(ball64.contains(x64))
    np.testing.assert_allclose(
        ball64.distance(jnp.zeros_like(x64), x64),
        2.0 * math.atanh(1.0 - slack),
        rtol=1e-10,
    )
