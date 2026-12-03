#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import jax.numpy as jnp

import phydrax as phx


def test_stormer_verlet_bounds_long_horizon_harmonic_energy_error() -> None:
    vector_field = phx.solver.SeparableHamiltonianVectorField(
        lambda time, configuration, args: configuration,
        lambda time, momentum, args: momentum,
        1,
    )
    problem = phx.solver.DifferentialProblem(
        vector_field,
        jnp.array([1.0, 0.0]),
        t0=0.0,
        t1=100.0,
    )
    times = jnp.linspace(0.0, 100.0, 1001)
    solution = phx.solver.solve_differential(
        problem,
        save_times=times,
        solver=phx.solver.StormerVerlet(1),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.1,
        max_steps=1001,
    )
    energies = 0.5 * jnp.sum(solution.states**2, axis=-1)

    assert bool(solution.backend_successful)
    assert jnp.max(jnp.abs(energies - energies[0])) < 1.3e-3
    assert phx.solver.StormerVerlet(1).capabilities.order == 2
