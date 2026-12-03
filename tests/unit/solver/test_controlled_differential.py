#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import phydrax as phx


class _ScaledPathValue(eqx.Module):
    amplitude: jax.Array

    def __call__(self, time: Any, side: Any) -> Any:
        del side
        return jnp.asarray([self.amplitude * time])


class _ScaledPathDerivative(eqx.Module):
    amplitude: jax.Array

    def __call__(self, time: Any, side: Any) -> Any:
        del time, side
        return jnp.asarray([self.amplitude])


class _LinearField(eqx.Module):
    rate: jax.Array

    def __call__(self, time: Any, state: Any, args: Any) -> Any:
        del time, args
        return self.rate * state[..., None]


def _declared_path(
    value: Any, derivative: Any, *, dimension: Any, path_id: Any, breakpoints: Any = ()
) -> Any:
    points = jnp.asarray(breakpoints, dtype=jnp.float64)
    return phx.solver.CallableDrivingPath(
        value,
        derivative,
        support=jnp.asarray([0.0, 1.0]),
        value_shape=(dimension,),
        path_id=path_id,
        breakpoints=points,
        breakpoint_mask=jnp.ones(points.shape, dtype=jnp.bool_),
    )


def test_smooth_cde_matches_analytic_solution_and_preserves_provenance() -> None:
    rate = 0.7
    path = _declared_path(
        lambda time, side: jnp.asarray([time**2]),
        lambda time, side: jnp.asarray([2.0 * time]),
        dimension=1,
        path_id="quadratic-control",
    )
    problem = phx.solver.RoughDifferentialProblem(
        lambda time, state, args: rate * state[..., None],
        jnp.asarray([1.3]),
        driver_dimension=1,
        problem_id="analytic-smooth-cde",
    )
    times = jnp.asarray([0.0, 0.2, 0.7, 1.0])

    solution = phx.solver.solve_controlled_differential(
        problem,
        path,
        save_times=times,
        dense=True,
        rtol=1e-9,
        atol=1e-11,
    )

    expected = 1.3 * jnp.exp(rate * times**2)
    assert isinstance(solution.differential_solution, phx.solver.DifferentialSolution)
    assert jnp.allclose(solution.states[:, 0], expected, rtol=2e-7, atol=2e-9)
    assert jnp.all(solution.valid)
    assert bool(solution.successful)
    assert solution.path is path
    assert solution.path_id == "quadratic-control"
    assert solution.problem_id == "analytic-smooth-cde"
    assert solution.path_interpolation == "CallableDrivingPath"
    assert solution.control_dimension == 1
    assert solution.metadata["lowering"] == "differentiable-control-to-ode"
    assert solution.solver_id == solution.differential_solution.solver_id
    assert jnp.allclose(
        solution.evaluate(jnp.asarray([0.35]))[0, 0],
        1.3 * jnp.exp(rate * 0.35**2),
        rtol=2e-7,
    )


def test_smooth_cde_agrees_with_refined_geometric_rough_solve() -> None:
    rate = 0.45
    problem = phx.solver.RoughDifferentialProblem(
        lambda time, state, args: rate * state[..., None],
        jnp.asarray([1.2]),
        driver_dimension=1,
    )
    path = _declared_path(
        lambda time, side: jnp.asarray([time]),
        lambda time, side: jnp.asarray([1.0]),
        dimension=1,
        path_id="identity-smooth-control",
    )
    cde = phx.solver.solve_controlled_differential(
        problem,
        path,
        save_times=jnp.asarray([1.0]),
        rtol=1e-9,
        atol=1e-11,
    )
    partition = jnp.linspace(0.0, 1.0, 257)
    rough_path = phx.stochastic.GeometricRoughPath.from_values(
        partition, partition[:, None]
    )
    rde = phx.solver.solve_rough_differential(
        problem,
        rough_path,
        save_times=jnp.asarray([1.0]),
        solver=phx.solver.Davie(),
    )

    assert jnp.allclose(cde.states[0], rde.states[0], rtol=2e-6, atol=2e-6)


def test_drift_and_multidimensional_control_contract_along_driver_axis() -> None:
    matrix = jnp.asarray([[1.0, -2.0], [0.5, 3.0]])
    drift = jnp.asarray([0.3, -0.2])
    initial = jnp.asarray([0.4, -1.0])
    path = _declared_path(
        lambda time, side: jnp.asarray([time**2, -time]),
        lambda time, side: jnp.asarray([2.0 * time, -1.0]),
        dimension=2,
        path_id="two-channel-control",
    )
    problem = phx.solver.RoughDifferentialProblem(
        lambda time, state, args: matrix,
        initial,
        driver_dimension=2,
        drift=lambda time, state, args: drift,
    )

    solution = phx.solver.solve_controlled_differential(
        problem,
        path,
        save_times=jnp.asarray([1.0]),
        rtol=1e-9,
        atol=1e-11,
    )

    expected = initial + drift + matrix @ jnp.asarray([1.0, -1.0])
    assert jnp.allclose(solution.states[0], expected, rtol=2e-8, atol=2e-9)


def test_piecewise_linear_derivative_knot_is_declared_and_landed() -> None:
    path = phx.solver.PiecewiseLinearDrivingPath(
        jnp.asarray([0.0, 0.3, 1.0]),
        jnp.asarray([[0.0], [0.3], [3.1]]),
        time_mask=jnp.ones((3,), dtype=jnp.bool_),
        value_mask=jnp.ones((3, 1), dtype=jnp.bool_),
        path_id="one-knot-control",
    )
    problem = phx.solver.RoughDifferentialProblem(
        lambda time, state, args: jnp.ones(state.shape + (1,)),
        jnp.asarray([0.0]),
        driver_dimension=1,
    )

    solution = phx.solver.solve_controlled_differential(
        problem,
        path,
        save_times=jnp.asarray([0.3, 1.0]),
        dt0=1.0,
        rtol=0.5,
        atol=0.5,
    )

    assert jnp.array_equal(solution.derivative_discontinuities, jnp.asarray([0.3]))
    assert jnp.array_equal(solution.derivative_discontinuity_mask, jnp.asarray([True]))
    assert solution.metadata["derivative_discontinuity_policy"] == "native-jump-landing"
    assert int(solution.stats["num_accepted_steps"]) >= 2
    assert jnp.allclose(solution.states[:, 0], jnp.asarray([0.3, 3.1]), atol=2e-6)


def test_callable_value_jumps_and_nonfinite_breakpoint_limits_are_rejected() -> None:
    for right_offset in [1.0, jnp.nan]:

        def value(time: Any, side: Any, offset_val: Any = right_offset) -> Any:
            offset = jnp.where(time == 0.5, offset_val, 0.0) if side == "right" else 0.0
            return jnp.asarray([time + offset])

        path = _declared_path(
            value,
            lambda time, side: jnp.asarray([1.0]),
            dimension=1,
            path_id="invalid-callable-value-break",
            breakpoints=(0.5,),
        )
        problem = phx.solver.RoughDifferentialProblem(
            lambda time, state, args: jnp.ones(state.shape + (1,)),
            jnp.asarray([0.0]),
            driver_dimension=1,
        )

        with pytest.raises(Exception, match="finite matching left/right"):
            solution = phx.solver.solve_controlled_differential(
                problem,
                path,
                save_times=jnp.asarray([1.0]),
            )
            jax.block_until_ready(solution.states)


def test_callable_derivative_jump_lands_exactly_ignoring_inactive_capacity() -> None:
    def value(time: Any, side: Any) -> Any:
        del side
        return jnp.asarray([jnp.where(time <= 0.5, time, 2.0 * time - 0.5)])

    def derivative(time: Any, side: Any) -> Any:
        before_break = time <= 0.5 if side == "left" else time < 0.5
        return jnp.asarray([jnp.where(before_break, 1.0, 2.0)])

    path = phx.solver.CallableDrivingPath(
        value,
        derivative,
        support=jnp.asarray([0.0, 1.0]),
        value_shape=(1,),
        path_id="callable-derivative-break",
        breakpoints=jnp.asarray([0.5, jnp.nan]),
        breakpoint_mask=jnp.asarray([True, False]),
    )
    problem = phx.solver.RoughDifferentialProblem(
        lambda time, state, args: jnp.ones(state.shape + (1,)),
        jnp.asarray([0.0]),
        driver_dimension=1,
    )

    solution = phx.solver.solve_controlled_differential(
        problem,
        path,
        save_times=jnp.asarray([0.5, 1.0]),
        dt0=1.0,
        rtol=0.5,
        atol=0.5,
    )

    assert bool(solution.successful)
    assert int(solution.stats["num_accepted_steps"]) == 2
    assert jnp.allclose(solution.states[:, 0], jnp.asarray([0.5, 1.5]), atol=1e-12)


def test_gradients_flow_through_vector_field_and_path_coefficients() -> None:
    def terminal(rate: Any, amplitude: Any) -> Any:
        path = _declared_path(
            _ScaledPathValue(amplitude),
            _ScaledPathDerivative(amplitude),
            dimension=1,
            path_id="differentiable-linear-control",
        )
        problem = phx.solver.RoughDifferentialProblem(
            _LinearField(rate),
            jnp.asarray([1.0]),
            driver_dimension=1,
        )
        return phx.solver.solve_controlled_differential(
            problem,
            path,
            save_times=jnp.asarray([1.0]),
            rtol=1e-8,
            atol=1e-10,
        ).states[0, 0]

    rate = jnp.asarray(0.4)
    amplitude = jnp.asarray(1.7)
    rate_gradient, path_gradient = jax.grad(terminal, argnums=(0, 1))(rate, amplitude)
    expected = jnp.exp(rate * amplitude)

    assert jnp.allclose(rate_gradient, amplitude * expected, rtol=2e-5, atol=2e-6)
    assert jnp.allclose(path_gradient, rate * expected, rtol=2e-5, atol=2e-6)


def test_rough_second_level_control_is_rejected_with_rde_direction() -> None:
    rough_path = phx.stochastic.GeometricRoughPath.from_values(
        jnp.asarray([0.0, 1.0]),
        jnp.asarray([[0.0], [1.0]]),
    )
    problem = phx.solver.RoughDifferentialProblem(
        lambda time, state, args: state[..., None],
        jnp.asarray([1.0]),
        driver_dimension=1,
    )

    with pytest.raises(TypeError, match="solve_rough_differential"):
        phx.solver.solve_controlled_differential(
            problem,
            rough_path,
            save_times=jnp.asarray([1.0]),
        )


@pytest.mark.strict_jax
def test_complex_cde_supports_native_and_real_coordinate_policies() -> None:
    path = _declared_path(
        lambda time, side: jnp.asarray([time]),
        lambda time, side: jnp.asarray([1.0]),
        dimension=1,
        path_id="complex-identity-control",
    )
    problem = phx.solver.RoughDifferentialProblem(
        lambda time, state, args: jnp.asarray(1j, dtype=state.dtype) * state[..., None],
        jnp.asarray([1.0 + 0.0j]),
        driver_dimension=1,
    )
    times = jnp.asarray([0.5, 1.0])
    expected = jnp.exp(
        jnp.asarray(1j, dtype=jnp.complex128) * times.astype(jnp.complex128)
    )

    native_solution = phx.solver.solve_controlled_differential(
        problem,
        path,
        save_times=times,
        rtol=1e-9,
        atol=1e-11,
    )
    native_evidence = native_solution.differential_solution.temporal_evidence
    assert native_evidence is not None
    assert native_evidence.state_coordinates is None
    assert native_solution.states.dtype == jnp.complex128
    assert jnp.allclose(native_solution.states[:, 0], expected, rtol=2e-7, atol=2e-9)

    packed_solution = phx.solver.solve_controlled_differential(
        problem,
        path,
        save_times=times,
        rtol=1e-9,
        atol=1e-11,
        complex_state_policy=phx.solver.ComplexStatePolicy("real_coordinates"),
    )
    packed_evidence = packed_solution.differential_solution.temporal_evidence
    assert packed_evidence is not None
    assert packed_evidence.state_coordinates is not None
    assert packed_evidence.state_coordinates.domain_kind == "full"
    assert packed_solution.states.dtype == jnp.complex128
    assert jnp.allclose(packed_solution.states[:, 0], expected, rtol=2e-7, atol=2e-9)
