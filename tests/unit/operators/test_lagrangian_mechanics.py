#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax.numpy as jnp
import pytest

import phydrax as phx
import phydrax.ein as ein


def _oscillator_objects(*, dimension: Any = 1) -> Any:
    lower = [-2.0] * dimension
    upper = [2.0] * dimension
    q_space = phx.domain.HyperRectangle(lower, upper, label="q")
    v_space = phx.domain.HyperRectangle(lower, upper, label="v")
    tangent = phx.domain.ProductDomain(q_space, v_space)
    time = phx.domain.TimeInterval(0.0, 2.0)
    return q_space, v_space, tangent, time


def test_canonical_momentum_and_euler_lagrange_harmonic_oscillator() -> None:
    _q_space, _v_space, tangent, time = _oscillator_objects()
    mass = 2.0
    stiffness = 8.0
    omega = jnp.sqrt(stiffness / mass)

    @tangent.Function("q", "v")
    def lagrangian(q: Any, v: Any) -> Any:
        return 0.5 * mass * jnp.dot(v, v) - 0.5 * stiffness * jnp.dot(q, q)

    @time.Function("t")
    def trajectory(t: Any) -> Any:
        return jnp.asarray([jnp.cos(omega * t)])

    momentum = phx.operators.canonical_momentum(lagrangian)
    residual = phx.operators.euler_lagrange(trajectory, lagrangian)

    assert jnp.allclose(
        momentum.func(jnp.asarray([0.3]), jnp.asarray([-0.4])),
        jnp.asarray([-0.8]),
        atol=1e-12,
    )
    assert jnp.allclose(residual.func(0.37), jnp.zeros((1,)), atol=1e-10)


def test_euler_lagrange_matches_coupled_matrix_equation() -> None:
    _q_space, _v_space, tangent, time = _oscillator_objects(dimension=2)
    stiffness = jnp.asarray([[2.0, 0.0], [0.0, 3.0]])

    @tangent.Function("q", "v")
    def lagrangian(q: Any, v: Any) -> Any:
        return 0.5 * jnp.dot(v, v) - 0.5 * ein.contract("i,ij,j->", q, stiffness, q)

    @time.Function("t")
    def trajectory(t: Any) -> Any:
        return jnp.asarray([jnp.cos(jnp.sqrt(2.0) * t), jnp.sin(jnp.sqrt(3.0) * t)])

    residual = phx.operators.euler_lagrange(trajectory, lagrangian)
    assert jnp.allclose(residual.func(0.41), jnp.zeros((2,)), atol=1e-10)


def test_euler_lagrange_generalized_force_sign() -> None:
    _q_space, _v_space, tangent, time = _oscillator_objects()

    @tangent.Function("q", "v")
    def lagrangian(q: Any, v: Any) -> Any:
        return 0.5 * jnp.dot(v, v)

    @time.Function("t")
    def trajectory(t: Any) -> Any:
        return jnp.asarray([t])

    residual = phx.operators.euler_lagrange(
        trajectory,
        lagrangian,
        generalized_force=jnp.asarray([2.0]),
    )
    assert jnp.allclose(residual.func(0.5), jnp.asarray([-2.0]))


def test_euler_lagrange_rejects_mismatched_state_dimensions() -> None:
    # ty: ignore[invalid-argument-type]
    q_space = phx.domain.HyperRectangle([-1.0], [1.0], label="q")
    # ty: ignore[invalid-argument-type]
    v_space = phx.domain.HyperRectangle([-1.0, -1.0], [1.0, 1.0], label="v")
    tangent = phx.domain.ProductDomain(q_space, v_space)
    time = phx.domain.TimeInterval(0.0, 1.0)

    @tangent.Function("q", "v")
    def lagrangian(q: Any, v: Any) -> Any:
        return jnp.sum(q) + jnp.sum(v)

    @time.Function("t")
    def trajectory(t: Any) -> Any:
        return jnp.asarray([t])

    with pytest.raises(ValueError, match="canonical dimensions must match"):
        phx.operators.euler_lagrange(trajectory, lagrangian)


@pytest.mark.parametrize("include_configuration_factor", [False, True])
def test_euler_lagrange_accepts_velocity_only_density(
    include_configuration_factor: bool,
) -> None:
    _q_space, v_space, tangent, time = _oscillator_objects()
    density_domain = tangent if include_configuration_factor else v_space

    @density_domain.Function("v")
    def lagrangian(v: Any) -> Any:
        return 1.5 * jnp.dot(v, v)

    @time.Function("t")
    def trajectory(t: Any) -> Any:
        return jnp.asarray([t**2])

    residual = phx.operators.euler_lagrange(trajectory, lagrangian)
    assert residual.deps == ("t",)
    assert jnp.allclose(residual.func(0.5), jnp.asarray([6.0]))


def test_euler_lagrange_rejects_same_sized_incompatible_state_coordinates() -> None:
    v_space = phx.domain.HyperRectangle(
        jnp.asarray([-1.0]), jnp.asarray([1.0]), label="v"
    )
    q_space = phx.domain.ScalarInterval(-1.0, 1.0, label="q")
    tangent = phx.domain.ProductDomain(q_space, v_space)
    time = phx.domain.TimeInterval(0.0, 1.0)
    density = tangent.Function("q", "v")(lambda q, v: q + v[0] ** 2)
    trajectory = time.Function("t")(lambda t: jnp.asarray([t]))
    with pytest.raises(ValueError, match="Incompatible configuration and velocity"):
        phx.operators.euler_lagrange(trajectory, density)
