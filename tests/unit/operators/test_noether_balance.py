#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from typing import Literal, NoReturn

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from jax import Array

import phydrax as phx
from phydrax.domain import DomainFunction, HyperRectangle, ProductDomain, ScalarInterval
from phydrax.operators import noether_balance, NoetherBalance, NoetherBalanceTerms


def _vector_coordinate(label: str, size: int = 1) -> HyperRectangle:
    upper = jnp.full((size,), 4.0, dtype=jnp.float64)
    return HyperRectangle(-upper, upper, label=label)


def _quadratic_path(t: Array) -> Array:
    return jnp.asarray([t**2])


def _kinetic(v: Array) -> Array:
    return 0.5 * (v @ v)


def _boost(t: Array) -> Array:
    return jnp.asarray([t])


def _boost_sources(
    time: ScalarInterval,
) -> tuple[DomainFunction, DomainFunction, DomainFunction, DomainFunction]:
    trajectory = time.Function("t")(_quadratic_path)
    lagrangian = _vector_coordinate("v").Function("v")(lambda v: 3.0 * _kinetic(v))
    tau = time.Function()(0.0)
    eta = time.Function("t")(_boost)
    return trajectory, lagrangian, tau, eta


def _check_terms(terms: NoetherBalanceTerms, expected: tuple[float, ...]) -> None:
    actual = (
        terms.charge,
        terms.charge_rate,
        terms.symmetry_defect,
        terms.equation_contribution,
        terms.force_contribution,
    )
    assert all(value.shape == () for value in actual)
    assert jnp.allclose(jnp.stack(actual), jnp.asarray(expected), atol=1e-12)
    assert jnp.allclose(
        terms.charge_rate,
        terms.symmetry_defect + terms.equation_contribution + terms.force_contribution,
        atol=1e-12,
    )


@pytest.mark.parametrize("engine", ["auto", "jvp", "reverse", "forward"])
def test_galilean_boost_gauge_distinguishes_forced_and_off_shell_balance(
    engine: Literal["auto", "jvp", "reverse", "forward"],
) -> None:
    time = ScalarInterval(0.0, 1.0)
    trajectory, lagrangian, tau, eta = _boost_sources(time)
    gauge = _vector_coordinate("q").Function("q")(lambda q: 3.0 * q[0])
    force = time.Function()(jnp.asarray([6.0]))
    off_shell = noether_balance(
        trajectory,
        lagrangian,
        time_generator=tau,
        configuration_generator=eta,
        boundary_term=gauge,
        ad_engine=engine,
    )
    forced = noether_balance(
        trajectory,
        lagrangian,
        time_generator=tau,
        configuration_generator=eta,
        boundary_term=gauge,
        generalized_force=force,
        ad_engine=engine,
    )
    # q=t², p=6t, B=3q give J=3t² and Jdot=6t.
    assert off_shell.charge.deps == ("t",)
    assert jnp.allclose(off_shell.charge.func(0.5), 0.75)
    _check_terms(off_shell.evaluate(0.5), (0.75, 3.0, 0.0, 3.0, 0.0))
    _check_terms(forced.evaluate(0.5), (0.75, 3.0, 0.0, 0.0, 3.0))


def test_time_translation_is_negative_energy_and_detects_explicit_time() -> None:
    time = ScalarInterval(0.0, 1.0)
    tangent = ProductDomain(_vector_coordinate("v"), time)

    @tangent.Function("t", "v")
    def density(t: Array, v: Array) -> Array:
        return _kinetic(v) + 3.0 * t

    observation = noether_balance(
        time.Function("t")(_quadratic_path),
        density,
        time_generator=time.Function()(1.0),
        configuration_generator=time.Function()(jnp.asarray([0.0])),
    )
    # J=-2t²+3t, with explicit symmetry defect L_t=3 on this path.
    _check_terms(observation.evaluate(0.5), (1.0, 1.0, 3.0, -2.0, 0.0))


def test_planar_rotation_reports_anisotropy_separately() -> None:
    time = ScalarInterval(0.0, 1.0)
    q_space = _vector_coordinate("q", 2)
    tangent = ProductDomain(q_space, _vector_coordinate("v", 2))

    @time.Function("t")
    def trajectory(t: Array) -> Array:
        return jnp.asarray([1.0, t**2])

    @tangent.Function("q", "v")
    def density(q: Array, v: Array) -> Array:
        return _kinetic(v) - 0.5 * (2.0 * q[0] ** 2 + 5.0 * q[1] ** 2)

    @q_space.Function("q")
    def rotation(q: Array) -> Array:
        return jnp.asarray([-q[1], q[0]])

    observation = noether_balance(
        trajectory,
        density,
        time_generator=time.Function()(0.0),
        configuration_generator=rotation,
    )
    # J=2t while the anisotropic potential contributes S=-3t².
    _check_terms(observation.evaluate(0.5), (1.0, 2.0, -0.75, 2.75, 0.0))


def test_nonconstant_time_generator_and_gauge_use_total_derivatives() -> None:
    time = ScalarInterval(0.0, 1.0, label="clock")
    space = _vector_coordinate("position")
    velocity = _vector_coordinate("speed")
    point = ProductDomain(space, time)
    observation = noether_balance(
        time.Function("clock")(_quadratic_path),
        velocity.Function("speed")(_kinetic),
        time_generator=point.Function("clock", "position")(lambda t, q: t + q[0]),
        configuration_generator=point.Function("position", "clock")(lambda q, t: q * t),
        boundary_term=point.Function("clock", "position")(lambda t, q: t * q[0]),
        time_var="clock",
        configuration_var="position",
        velocity_var="speed",
    )
    # q=t², tau=t+t², eta=B=t³ give J=-3t³.
    _check_terms(observation.evaluate(0.5), (-0.375, -2.25, -1.0, -1.25, 0.0))


def test_scalar_configuration_and_velocity_do_not_create_a_vector_axis() -> None:
    time = ScalarInterval(0.0, 1.0)
    v_space = ScalarInterval(-2.0, 2.0, label="v")
    q_space = ScalarInterval(-2.0, 2.0, label="q")
    observation = noether_balance(
        time.Function("t")(lambda t: t**2),
        v_space.Function("v")(lambda v: 0.5 * v**2),
        time_generator=time.Function("t")(lambda _t: 0),
        configuration_generator=time.Function("t")(lambda t: t),
        boundary_term=q_space.Function("q")(lambda q: q),
    )
    _check_terms(observation.evaluate(0.5), (0.25, 1.0, 0.0, 1.0, 0.0))


def test_force_only_parameter_does_not_bind_the_charge() -> None:
    time = ScalarInterval(0.0, 1.0)
    strength = ScalarInterval(0.0, 3.0, label="strength")
    path_domain = ProductDomain(strength, time)
    v_space = _vector_coordinate("v")
    force_domain = ProductDomain(v_space, strength)
    observation = noether_balance(
        path_domain.Function("t")(_quadratic_path),
        v_space.Function("v")(_kinetic),
        time_generator=time.Function()(0.0),
        configuration_generator=time.Function("t")(_boost),
        generalized_force=force_domain.Function("strength", "v")(lambda a, v: a * v),
    )
    assert observation.charge.deps == ("t",)
    assert observation.deps == ("strength", "t")
    assert jnp.allclose(observation.charge.func(0.5), 0.5)
    _check_terms(observation.evaluate(2.0, 0.5), (0.5, 2.0, 1.0, 0.0, 1.0))


@pytest.mark.parametrize("label", ["t", "parameter"])
def test_rejects_same_sized_incompatible_pass_through_coordinate(label: str) -> None:
    time = ScalarInterval(0.0, 1.0)
    parameter = ScalarInterval(0.0, 1.0, label="parameter")
    trajectory = ProductDomain(time, parameter).Function("t")(_quadratic_path)
    v_space = _vector_coordinate("v")
    density = ProductDomain(_vector_coordinate(label), v_space).Function(label, "v")(
        lambda coordinate, v: coordinate[0] * _kinetic(v)
    )
    with pytest.raises(
        ValueError, match=f"Incompatible pass-through coordinate.*{label}"
    ):
        noether_balance(
            trajectory,
            density,
            time_generator=time.Function()(0.0),
            configuration_generator=time.Function("t")(_boost),
        )


def test_rejects_same_sized_incompatible_state_coordinate() -> None:
    time = ScalarInterval(0.0, 1.0)
    trajectory, lagrangian, tau, eta = _boost_sources(time)
    q_space = ScalarInterval(-2.0, 2.0, label="q")
    with pytest.raises(ValueError, match="Boundary term.*incompatible state coordinate"):
        noether_balance(
            trajectory,
            lagrangian,
            time_generator=tau,
            configuration_generator=eta,
            boundary_term=q_space.Function("q")(lambda q: q),
        )


@pytest.mark.parametrize(
    "role", ["Time generator", "Configuration generator", "Boundary term"]
)
def test_rejects_velocity_in_point_symmetry_declarations(role: str) -> None:
    time = ScalarInterval(0.0, 1.0)
    trajectory, lagrangian, tau, eta = _boost_sources(time)
    v_space = _vector_coordinate("v")
    with pytest.raises(ValueError, match=f"{role} cannot depend on velocity"):
        noether_balance(
            trajectory,
            lagrangian,
            time_generator=lagrangian if role == "Time generator" else tau,
            configuration_generator=(
                v_space.Function("v")(lambda v: v)
                if role == "Configuration generator"
                else eta
            ),
            boundary_term=lagrangian if role == "Boundary term" else None,
        )


def test_rejects_non_scalar_lagrangian_at_point_evaluation() -> None:
    time = ScalarInterval(0.0, 1.0)
    trajectory, _, tau, eta = _boost_sources(time)
    observation = noether_balance(
        trajectory,
        _vector_coordinate("v").Function("v")(lambda v: v**2),
        time_generator=tau,
        configuration_generator=eta,
    )
    for evaluate in (observation.charge.func, observation.evaluate):
        with pytest.raises(ValueError, match="Lagrangian must return a real scalar"):
            evaluate(0.5)


@jax.custom_jvp
def _first_derivative_only(t: Array) -> Array:
    return 2.0 * t


@_first_derivative_only.defjvp
def _unavailable_second_derivative(
    _primals: tuple[Array], _tangents: tuple[Array]
) -> NoReturn:
    raise ValueError("Second trajectory derivative unavailable")


@jax.custom_jvp
def _quadratic_once_differentiable(t: Array) -> Array:
    return _quadratic_path(t)


@_quadratic_once_differentiable.defjvp
def _quadratic_derivative(
    primals: tuple[Array], tangents: tuple[Array]
) -> tuple[Array, Array]:
    (t,), (rate,) = primals, tangents
    return _quadratic_path(t), jnp.asarray([_first_derivative_only(t) * rate])


def test_charge_does_not_require_second_derivatives_or_evaluate_force() -> None:
    time = ScalarInterval(0.0, 1.0)
    _, density, tau, eta = _boost_sources(time)

    @time.Function("t")
    def unavailable_force(_t: Array) -> NoReturn:
        raise ValueError("Force not available to the charge evaluator")

    observation = noether_balance(
        time.Function("t")(_quadratic_once_differentiable),
        density,
        time_generator=tau,
        configuration_generator=eta,
        generalized_force=unavailable_force,
    )
    assert jnp.allclose(observation.charge.func(0.5), 1.5)
    with pytest.raises(ValueError, match="Second trajectory derivative unavailable"):
        observation.evaluate(0.5)


class _KineticModel(phx.StrictModule, phx.ParameterOwner):
    mass: Array

    def __call__(self, v: Array, /) -> Array:
        return self.mass * _kinetic(v)


def _equation(observation: NoetherBalance, t: Array) -> Array:
    return observation.evaluate(t).equation_contribution


def test_composed_parameter_gradient_and_prepared_pytree_stay_live() -> None:
    time = ScalarInterval(0.0, 1.0)
    trajectory, _, tau, eta = _boost_sources(time)
    initial_mass = jnp.asarray(2.0)
    law = _vector_coordinate("v").Model(
        "v", binding=phx.domain.ModelBinding.pointwise(pass_key=False)
    )(_KineticModel(initial_mass))
    observation = noether_balance(
        trajectory,
        law,
        time_generator=tau,
        configuration_generator=eta,
    )
    parameters, state, fixed = phx.partition_parameters(observation)
    (mass,) = jax.tree_util.tree_leaves(parameters)
    assert mass is initial_mass

    def rebuild(mass_value: Array) -> NoetherBalance:
        updated = jax.tree_util.tree_map(lambda _old: mass_value, parameters)
        return phx.combine_parameters(updated, state, fixed)

    def composed_loss(mass_value: Array, t: Array) -> Array:
        return _equation(rebuild(mass_value), t)

    # r·xi=2mt; its parameter derivative goes through the coordinate derivative p_dot.
    t = jnp.asarray(0.375)
    value_and_gradient = jax.value_and_grad(composed_loss)
    for apply in (value_and_gradient, eqx.filter_jit(value_and_gradient)):
        value, gradient = apply(initial_mass, t)
        assert jnp.allclose(value, 1.5)
        assert jnp.allclose(gradient, 0.75)

    compiled_observation = eqx.filter_jit(_equation)
    assert jnp.allclose(compiled_observation(observation, t), 1.5)
    assert jnp.allclose(compiled_observation(rebuild(jnp.asarray(5.0)), t), 3.75)


def test_charge_is_a_sampled_residual_penalty_field() -> None:
    time = ScalarInterval(0.0, 1.0)
    v_space = _vector_coordinate("v")
    observation = noether_balance(
        time.Function("t")(lambda t: jnp.asarray([2.0 * t])),
        v_space.Function("v")(_kinetic),
        time_generator=time.Function()(0.0),
        configuration_generator=time.Function()(jnp.asarray([1.0])),
    )
    on = time.component()
    condition = phx.conditions.Residual("J", on, lambda charge: charge - 1.5)
    penalty = phx.terms.ResidualPenalty(
        condition,
        phx.integration.per_step(
            phx.integration.mean_over(on), phx.integration.MonteCarloPlan(4)
        ),
    )
    solver = phx.solver.FunctionalSolver(
        functions={"J": observation.charge}, terms=[penalty]
    )
    assert jnp.allclose(solver.loss(key=jr.key(0)), 0.25)
