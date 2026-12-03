#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx
from phydrax.solver._temporal_solvers import TemporalStepContext


def _so_problem(
    *, rate: Any = 1.0, stochastic: Any = False, interpretation: Any = "ito"
) -> Any:
    geometry = phx.metrix.SpecialOrthogonalStateGeometry(2)
    generator = jnp.array([[0.0, -1.0], [1.0, 0.0]])
    terms = ()
    if stochastic:
        terms = (
            phx.solver.WienerTerm(
                "rotation",
                lambda time, state, args: (state @ generator)[..., None],
                (1,),
                structure="commutative",
                basis_id="basis:so2-rotation",
            ),
        )
    return phx.solver.DifferentialProblem(
        lambda time, state, value: value * (1.0 + time) * (state @ generator),
        jnp.eye(2),
        t0=0.0,
        t1=1.0,
        args=jnp.asarray(rate),
        wiener_terms=terms,
        interpretation=interpretation,
        state_geometry=geometry,
    )


def _assert_so(values: Any, *, atol: Any = 2e-8) -> None:
    products = jnp.swapaxes(values, -1, -2) @ values
    assert jnp.allclose(products, jnp.eye(values.shape[-1]), atol=atol)
    assert jnp.all(jnp.linalg.det(values) > 0.0)


def _spd_problem() -> Any:
    geometry = phx.metrix.SymmetricPositiveDefiniteStateGeometry(2)
    forcing = jnp.array([[0.1, 0.04], [0.04, -0.05]])
    return phx.solver.DifferentialProblem(
        lambda time, state, args: forcing,
        jnp.array([[2.0, 0.3], [0.3, 1.0]]),
        t0=0.0,
        t1=1.0,
        state_geometry=geometry,
    )


def test_problem_validates_membership_and_rejects_ordinary_solver() -> None:
    geometry = phx.metrix.SpecialOrthogonalStateGeometry(2)
    with pytest.raises(Exception, match="outside state_geometry"):
        phx.solver.DifferentialProblem(
            lambda time, state, args: state,
            jnp.ones((2, 2)),
            t0=0.0,
            t1=1.0,
            state_geometry=geometry,
        )

    problem = _so_problem()
    with pytest.raises(ValueError, match="nontrivial state_geometry"):
        phx.solver.solve_differential(
            problem,
            save_times=jnp.asarray([1.0]),
            solver=phx.solver.Euler(),
            dt0=0.01,
        )
    with pytest.raises(ValueError, match="fixed-step controller"):
        phx.solver.solve_differential(
            problem,
            save_times=jnp.asarray([1.0]),
            solver=phx.solver.RKMK(problem.state_geometry),
            stepsize_controller=phx.solver.PIDController(rtol=1e-4, atol=1e-6),
            dt0=0.01,
        )
    embedded = phx.metrix.EmbeddedStateGeometry(
        membership=lambda state: jnp.asarray(True),
        tangent_projection=lambda state, vector: vector,
        retraction=lambda state, tangent: state + tangent,
        geometry_id="state-geometry:test-embedded",
        retraction_method="test-addition",
    )
    with pytest.raises(ValueError, match="exact retraction differential"):
        phx.solver.RKMK(embedded)
    exact_embedded = phx.metrix.EmbeddedStateGeometry(
        membership=lambda state: jnp.asarray(True),
        tangent_projection=lambda state, vector: vector,
        retraction=lambda state, tangent: state + tangent,
        inverse_retraction=lambda state, point: point - state,
        retraction_jvp_action=lambda state, local, velocity: velocity,
        retraction_inverse_jvp_action=lambda state, point, tangent: tangent,
        retraction_vjp_action=lambda state, local, cotangent: cotangent,
        geometry_id="state-geometry:test-exact-embedded",
        retraction_method="test-addition",
    )
    assert exact_embedded.supports_exact_differential
    assert isinstance(phx.solver.RKMK(exact_embedded), phx.solver.RKMK)


def test_euclidean_geometric_euler_agrees_with_ordinary_euler() -> None:
    geometry = phx.metrix.EuclideanStateGeometry()
    problem = phx.solver.DifferentialProblem(
        lambda time, state, rate: rate * state,
        jnp.array([2.0, -1.0]),
        t0=0.0,
        t1=0.5,
        args=jnp.asarray(0.3),
        state_geometry=geometry,
    )
    times = jnp.linspace(0.0, 0.5, 6)
    geometric = phx.solver.solve_differential(
        problem,
        save_times=times,
        solver=phx.solver.GeometricEuler(geometry),
        dt0=0.01,
    )
    ordinary = phx.solver.solve_differential(
        problem,
        save_times=times,
        solver=phx.solver.Euler(),
        dt0=0.01,
        stepsize_controller=phx.solver.ConstantStepSize(),
    )

    assert jnp.allclose(geometric.states, ordinary.states, rtol=0.0, atol=1e-14)
    assert jnp.array_equal(geometric.terminal_state, ordinary.terminal_state)
    assert geometric.state_geometry_id == geometry.geometry_id
    assert ordinary.state_geometry_id == geometry.geometry_id
    assert geometric.solver_id == phx.solver.GeometricEuler(geometry).solver_id
    assert geometric.resolved_method == "euler:addition"
    assert ordinary.solver_id == "solver:native:Euler"
    assert ordinary.resolved_method == "Euler"
    assert (
        phx.solver.solver_state_geometry(phx.solver.GeometricEuler(geometry)) is geometry
    )
    invalid_solver: Any = phx.solver.Euler()
    with pytest.raises(TypeError, match="geometric-solver contract"):
        phx.solver.solver_state_geometry(invalid_solver)


def test_stormer_verlet_runs_through_the_differential_backend() -> None:
    geometry = phx.metrix.EuclideanStateGeometry(
        geometry_id="state-geometry:canonical-phase"
    )
    vector_field = phx.solver.SeparableHamiltonianVectorField(
        lambda time, configuration, args: configuration,
        lambda time, momentum, args: momentum,
        1,
    )
    problem = phx.solver.DifferentialProblem(
        vector_field,
        jnp.asarray([1.0, 0.0]),
        t0=0.0,
        t1=1.0,
        state_geometry=geometry,
    )

    solution = phx.solver.solve_differential(
        problem,
        save_times=jnp.asarray([1.0]),
        solver=phx.solver.StormerVerlet(1),
        dt0=0.01,
    )

    assert solution.backend_successful
    assert jnp.allclose(
        solution.states[-1],
        jnp.asarray([jnp.cos(1.0), -jnp.sin(1.0)]),
        rtol=3e-5,
        atol=3e-5,
    )


def test_rkmk_so_dense_output_jit_gradient_and_convergence() -> None:
    times = jnp.asarray([0.0, 0.5, 1.0])

    def terminal(rate: Any, dt: Any) -> Any:
        problem = _so_problem(rate=rate)
        solution = phx.solver.solve_differential(
            problem,
            save_times=times,
            solver=phx.solver.RKMK(problem.state_geometry),
            dt0=dt,
            dense=True,
        )
        return solution.states[-1], solution.evaluate(jnp.linspace(0.0, 1.0, 17))

    endpoint, dense = eqx.filter_jit(terminal)(jnp.asarray(0.7), 0.1)
    _assert_so(endpoint)
    _assert_so(dense)
    derivative = jax.grad(lambda rate: terminal(rate, 0.05)[0][1, 0])(jnp.asarray(0.7))
    assert jnp.allclose(
        derivative,
        1.5 * jnp.cos(1.5 * 0.7),
        rtol=2e-5,
        atol=2e-6,
    )

    geometry3 = phx.metrix.SpecialOrthogonalStateGeometry(3)
    first = jnp.array([[0.0, -0.7, 0.2], [0.7, 0.0, -0.3], [-0.2, 0.3, 0.0]])
    second = jnp.array([[0.0, 0.1, -0.4], [-0.1, 0.0, 0.6], [0.4, -0.6, 0.0]])
    field = lambda time, state, args: state @ (first + time * second)

    def noncommuting(dt: Any) -> Any:
        problem = phx.solver.DifferentialProblem(
            field,
            jnp.eye(3),
            t0=0.0,
            t1=1.0,
            state_geometry=geometry3,
        )
        return phx.solver.solve_differential(
            problem,
            save_times=jnp.asarray([1.0]),
            solver=phx.solver.RKMK(geometry3),
            dt0=dt,
        ).states[-1]

    reference_problem = phx.solver.DifferentialProblem(
        field,
        jnp.eye(3),
        t0=0.0,
        t1=1.0,
    )
    reference = phx.solver.solve_differential(
        reference_problem,
        save_times=jnp.asarray([1.0]),
        rtol=1e-11,
        atol=1e-13,
    ).states[-1]
    coarse_error = jnp.linalg.norm(noncommuting(0.2) - reference)
    fine_error = jnp.linalg.norm(noncommuting(0.1) - reference)
    assert coarse_error / fine_error > 8.0


def test_commutator_free_requires_shared_trivialization_and_spd_dense_rkmk() -> None:
    problem = _so_problem(rate=0.4)
    tableau = phx.solver.CommutatorFreeTableau(
        abscissae=(0.0, 1.0),
        stage_coefficients=((), (1.0,)),
        composition_coefficients=((0.5, 0.5),),
        order=2,
        tableau_id="tableau:test-cf2",
    )
    solver = phx.solver.CommutatorFreeSolver(
        problem.state_geometry,
        tableau=tableau,
    )
    solution = phx.solver.solve_differential(
        problem,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        solver=solver,
        dt0=0.05,
        dense=True,
    )
    _assert_so(solution.states)
    _assert_so(solution.evaluate(jnp.linspace(0.0, 1.0, 21)))
    assert solution.solver_id == solver.solver_id
    assert solution.resolved_method == solver.resolved_method
    assert (
        phx.solver.solver_state_geometry(solver).geometry_id == problem.state_geometry_id
    )

    spd_problem = _spd_problem()
    with pytest.raises(ValueError, match="shared-trivialization"):
        phx.solver.CommutatorFreeSolver(spd_problem.state_geometry)
    spd_solution = phx.solver.solve_differential(
        spd_problem,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        solver=phx.solver.RKMK(spd_problem.state_geometry),
        dt0=0.05,
        dense=True,
    )
    spd_dense = spd_solution.evaluate(jnp.linspace(0.0, 1.0, 21))
    assert jnp.all(jnp.linalg.eigvalsh(spd_solution.states) > 0.0)
    assert jnp.all(jnp.linalg.eigvalsh(spd_dense) > 0.0)


def test_geometric_event_uses_on_manifold_interpolation() -> None:
    problem = _so_problem()
    target = 0.4
    event_time = jnp.sqrt(1.0 + 2.0 * target) - 1.0
    event = phx.solver.DifferentialEvent(
        phx.solver.DifferentialEventCondition(
            lambda t, y, args: y[1, 0] - jnp.sin(target),
            direction=1,
            terminal=True,
        )
    )
    solution = phx.solver.solve_differential(
        problem,
        save_times=jnp.asarray([0.0, event_time]),
        solver=phx.solver.RKMK(problem.state_geometry),
        dt0=0.1,
        event=event,
        dense=True,
    )

    assert bool(solution.event_terminated)
    assert bool(solution.event_mask)
    _assert_so(solution.states[solution.valid])
    _assert_so(solution.evaluate(jnp.asarray([0.2, solution.terminal_time])))


def test_quaternion_solver_step_consumes_physical_tangent_space() -> None:
    for solver_factory in (
        lambda geometry: phx.solver.GeometricEuler(geometry),
        lambda geometry: phx.solver.RKMK(geometry, method="midpoint"),
        lambda geometry: phx.solver.CommutatorFreeSolver(geometry),
    ):
        geometry = phx.metrix.ScalarFirstQuaternionStateGeometry()
        base = jnp.asarray([1.0, 0.0, 0.0, 0.0])
        angular_velocity = jnp.asarray([0.2, -0.1, 0.3])
        ctx = TemporalStepContext(
            drift=lambda time, state, args: angular_velocity,
        )
        solver = solver_factory(geometry)

        actual = solver.step(
            ctx,
            jnp.asarray(0.0),
            jnp.asarray(0.25),
            base,
            None,
            None,
            jnp.asarray(False),
        ).y1
        expected = geometry.retract(base, 0.25 * angular_velocity)

        assert actual.shape == (4,)
        assert jnp.allclose(actual, expected, rtol=2e-6, atol=2e-7)
        assert bool(geometry.contains(actual))


def test_quaternion_solver_rejects_point_storage_as_physical_tangent() -> None:
    geometry = phx.metrix.ScalarFirstQuaternionStateGeometry()
    solver = phx.solver.GeometricEuler(geometry)
    invalid = TemporalStepContext(
        drift=lambda time, state, args: jnp.zeros_like(state),
    )

    with pytest.raises(ValueError, match="physical tangent shape"):
        solver.step(
            invalid,
            jnp.asarray(0.0),
            jnp.asarray(0.1),
            jnp.asarray([1.0, 0.0, 0.0, 0.0]),
            None,
            None,
            jnp.asarray(False),
        )


def test_quaternion_chart_jvp_vjp_duality_and_inverse_jvp_are_distinct_roles() -> None:
    geometry = phx.metrix.ScalarFirstQuaternionStateGeometry()
    base = jnp.asarray([1.0, 0.0, 0.0, 0.0])
    local = jnp.asarray([0.3, -0.2, 0.1])
    local_velocity = jnp.asarray([-0.4, 0.25, 0.15])
    physical_cotangent = jnp.asarray([0.7, -0.1, 0.5])

    point = geometry.retract(base, local)
    physical_tangent = geometry.retraction_jvp(
        base,
        local,
        local_velocity,
    )
    recovered_velocity = geometry.retraction_inverse_jvp(
        base,
        point,
        physical_tangent,
    )
    local_cotangent = geometry.retraction_vjp(
        base,
        local,
        physical_cotangent,
    )

    assert jnp.allclose(recovered_velocity, local_velocity, atol=2e-6)
    assert jnp.allclose(
        jnp.vdot(physical_cotangent, physical_tangent),
        jnp.vdot(local_cotangent, local_velocity),
        atol=2e-6,
    )


def test_commutator_free_midpoint_has_second_order_on_noncommuting_so3_flow() -> None:
    geometry = phx.metrix.SpecialOrthogonalStateGeometry(3)
    first = jnp.array([[0.0, -0.7, 0.2], [0.7, 0.0, -0.3], [-0.2, 0.3, 0.0]])
    second = jnp.array([[0.0, 0.1, -0.4], [-0.1, 0.0, 0.6], [0.4, -0.6, 0.0]])

    def vector_field(time: Any, state: Any, args: Any) -> Any:
        del args
        return state @ (first + time * second)

    def terminal(step_size: Any) -> Any:
        problem = phx.solver.DifferentialProblem(
            vector_field,
            jnp.eye(3),
            t0=0.0,
            t1=1.0,
            state_geometry=geometry,
        )
        return phx.solver.solve_differential(
            problem,
            save_times=jnp.asarray([1.0]),
            solver=phx.solver.CommutatorFreeSolver(geometry),
            dt0=step_size,
        ).states[-1]

    reference = phx.solver.solve_differential(
        phx.solver.DifferentialProblem(
            vector_field,
            jnp.eye(3),
            t0=0.0,
            t1=1.0,
        ),
        save_times=jnp.asarray([1.0]),
        rtol=1e-11,
        atol=1e-13,
    ).states[-1]
    coarse = terminal(0.2)
    fine = terminal(0.1)

    _assert_so(jnp.stack((coarse, fine)))
    coarse_error = jnp.linalg.norm(coarse - reference)
    fine_error = jnp.linalg.norm(fine - reference)
    assert coarse_error / fine_error > 3.5


def test_differential_backend_preserves_unequal_quaternion_roles() -> None:
    geometry = phx.metrix.ScalarFirstQuaternionStateGeometry()
    base = jnp.asarray([1.0, 0.0, 0.0, 0.0])
    angular_velocity = jnp.asarray([0.2, -0.1, 0.3])
    problem = phx.solver.DifferentialProblem(
        lambda time, state, args: angular_velocity,
        base,
        t0=0.0,
        t1=0.2,
        state_geometry=geometry,
    )

    solution = phx.solver.solve_differential(
        problem,
        save_times=jnp.asarray([0.0, 0.1, 0.2]),
        solver=phx.solver.RKMK(geometry, method="midpoint"),
        dt0=0.1,
    )

    expected = geometry.retract(base, 0.2 * angular_velocity)
    assert problem.tangent_shape == (3,)
    assert problem.local_shape == (3,)
    assert jnp.allclose(solution.states[-1], expected, atol=2e-7)
    assert jnp.all(jax.vmap(geometry.contains)(solution.states))


def test_srkmk_spd_corrector_uses_base_local_retraction() -> None:
    geometry = phx.metrix.SymmetricPositiveDefiniteStateGeometry(2)
    base = jnp.array([[2.0, 0.35], [0.35, 1.1]])
    constant_field = jnp.array([[0.2, -0.08], [-0.08, 0.12]])
    brownian = phx.stochastic.VirtualBrownianTree(
        0.0,
        1.0,
        1e-3,
        (1,),
        jr.key(7),
    )
    dw = brownian.evaluate(jnp.asarray(0.0), jnp.asarray(1.0)).W
    ctx = TemporalStepContext(
        drift=lambda time, state, args: jnp.zeros_like(state),
        diffusion_apply=lambda time, state, args, inc: constant_field * inc[0],
        brownian=brownian,
        path_sign=jnp.asarray(1.0),
    )
    solver = phx.solver.SRKMK(geometry)
    actual = solver.step(
        ctx,
        jnp.asarray(0.0),
        jnp.asarray(1.0),
        base,
        None,
        None,
        jnp.asarray(False),
    ).y1

    retraction = geometry.local_retraction(base)
    noise_increment = dw[0] * constant_field
    first = retraction.inverse_jvp(base, noise_increment)
    predictor = retraction.evaluate(first)
    corrected = retraction.inverse_jvp(
        predictor,
        geometry.project_tangent(predictor, noise_increment),
    )
    expected = retraction.evaluate(0.5 * (first + corrected))
    assert jnp.allclose(actual, expected)
    assert bool(geometry.contains(actual))


def test_srkmk_stratonovich_batch_preserves_so_and_rejects_ito() -> None:
    stratonovich = _so_problem(
        rate=0.0,
        stochastic=True,
        interpretation="stratonovich",
    )
    realization = phx.stochastic.WienerRealization(
        jr.key(9),
        (1,),
        support=(0.0, 1.0),
        sample_shape=(3,),
        tolerance=1e-3,
        noise_id=stratonovich.noise_id,
    )
    solution = phx.solver.solve_differential_ensemble(
        stratonovich,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        realization=realization,
        solver=phx.solver.SRKMK(stratonovich.state_geometry),
        dt0=0.02,
        dense=True,
    )
    _assert_so(solution.states)
    _assert_so(solution.evaluate(jnp.asarray([0.1, 0.7])))
    assert solution.sample_shape == (3,)

    ito = _so_problem(rate=0.0, stochastic=True, interpretation="ito")
    with pytest.raises(ValueError, match="Itô geometry"):
        phx.solver.solve_differential(
            ito,
            save_times=jnp.asarray([1.0]),
            realization=phx.stochastic.WienerRealization(
                jr.key(10),
                (1,),
                support=(0.0, 1.0),
                noise_id=ito.noise_id,
            ),
            solver=phx.solver.SRKMK(ito.state_geometry),
            dt0=0.02,
        )
