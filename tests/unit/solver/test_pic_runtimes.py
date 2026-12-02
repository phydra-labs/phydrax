#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax.numpy as jnp
import numpy as np

import phydrax as phx


def _species(bridge: Any, offset: Any, sign: Any, name: Any, count: Any = 4) -> Any:
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(offset, offset + count),
        jnp.ones((count,)),
        ambient_dimension=bridge.dimension,
    ).prepare()
    charged = phx.discretization.ChargedParticlePlan(
        sign * jnp.ones((count,)), name
    ).prepare(particles)
    transfer = phx.discretization.pic.PICParticleCochainTransferPlan(bridge).prepare(
        charged
    )
    return charged, transfer


def test_electrostatic_pic_step_is_atomic_and_constraint_aware() -> None:
    grid = phx.discretization.TensorGridPlan(
        (phx.discretization.UniformCellAxisSpec(16, periodic=True),),
        axis_names=("x",),
    ).prepare(jnp.asarray([[0.0], [1.0]]))
    bridge = phx.discretization.StructuredCochainBridge(grid)
    _, negative = _species(bridge, 0, -1.0, "negative")
    _, positive = _species(bridge, 100, 1.0, "positive")
    field = phx.solver.CochainElectrostaticPlan(
        bridge, phx.solver.CochainElectrostaticBoundaryPlan.periodic(bridge)
    )
    pic = phx.solver.ElectrostaticPICPlan(field, (negative, positive))
    position = jnp.asarray([[0.15], [0.35], [0.60], [0.85]])
    state = pic.initialize(
        (position + 0.002, position),
        (jnp.zeros((4, 1)), jnp.zeros((4, 1))),
    )
    result = pic.step_detailed(state, 1.0e-3)
    assert result.successful
    assert result.diagnostics.poisson_residual < 1.0e-8
    assert result.diagnostics.charge_balance_defect < 1.0e-12

    rejected = pic.step_detailed(state, 10.0)
    assert not rejected.successful
    np.testing.assert_array_equal(
        rejected.accepted_state.particles[0].position, state.particles[0].position
    )


def test_electromagnetic_pic_preserves_zero_current_constraints() -> None:
    pic, maxwell = _electromagnetic_pic()
    position = jnp.asarray([[0.25, 0.25, 0.25], [0.7, 0.6, 0.5]])
    velocity = jnp.zeros((2, 3))
    dt = 0.01 * maxwell.stable_dt
    state = pic.initialize((position, position), (velocity, velocity), dt)
    result = pic.step_detailed(state, dt)
    assert result.successful
    assert result.diagnostics.continuity_defect < 1.0e-10
    assert result.diagnostics.particle_field_charge_defect < 1.0e-10
    assert result.diagnostics.electric_constraint < 1.0e-10
    assert result.diagnostics.magnetic_constraint < 1.0e-10


def test_electromagnetic_pic_preserves_gauss_with_charge_separation_and_current() -> None:
    pic, maxwell = _electromagnetic_pic()
    position = jnp.asarray([[0.25, 0.25, 0.25], [0.7, 0.6, 0.5]])
    positive_velocity = jnp.asarray([[0.1, 0.0, 0.0], [0.1, 0.0, 0.0]])
    dt = 0.01 * maxwell.stable_dt
    state = pic.initialize(
        (position + jnp.asarray([0.002, 0.0, 0.0]), position),
        (jnp.zeros((2, 3)), positive_velocity),
        dt,
    )
    # A separated nonzero charge distribution has positive Coulomb energy.
    charge = state.field.primary.charge
    field = pic.solver.electrostatic.solve(charge)
    weights = pic.solver.electrostatic.bridge.cochain.hodge_diagonal(0)
    assert jnp.sum(weights * charge * field.potential) > 0.0
    np.testing.assert_allclose(maxwell.electric_constraint(state.field), 0.0, atol=1e-10)

    result = pic.step_detailed(state, dt)
    assert result.successful
    assert result.diagnostics.continuity_defect < 1e-10
    assert result.diagnostics.particle_field_charge_defect < 1e-10
    assert result.diagnostics.electric_constraint < 1e-10


def _electromagnetic_pic() -> Any:
    grid = phx.discretization.TensorGridPlan(
        tuple(phx.discretization.UniformCellAxisSpec(3, periodic=True) for _ in range(3)),
        axis_names=("x", "y", "z"),
    ).prepare(jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]))
    bridge = phx.discretization.StructuredCochainBridge(grid)
    _, negative = _species(bridge, 0, -1.0, "negative", count=2)
    _, positive = _species(bridge, 100, 1.0, "positive", count=2)
    transfers = (negative, positive)
    species = tuple(
        phx.discretization.pic.PICSpeciesPlan(
            phx.discretization.ParticlePopulationPlan(value.species.particles),
            phx.discretization.pic.PICChargeModelPlan(
                sign,
                value.species.plan.species_id,
                minimum_charge_number=1,
                maximum_charge_number=1,
                initial_charge_number=1,
            ),
        )
        for value, sign in zip(transfers, (-1.0, 1.0), strict=True)
    )
    currents = tuple(
        phx.discretization.pic.ChargeConservingCurrentPlan(value) for value in transfers
    )
    maxwell = phx.solver.CompatibleMaxwellPlan(
        bridge,
        sources=(phx.solver.PICMaxwellCurrentSourcePlan(),),
        plan_id="test-pic-maxwell",
    ).prepare()
    electrostatic = phx.solver.CochainElectrostaticPlan(
        bridge, phx.solver.CochainElectrostaticBoundaryPlan.periodic(bridge)
    )
    solver = phx.solver.CochainMaxwellPICFieldSolver(
        maxwell, electrostatic, transfers, currents
    )
    pic = phx.solver.ElectromagneticPICPlan(solver, species=species)
    return pic, maxwell
