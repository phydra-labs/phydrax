#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phydrax as phx
from phydrax.applications.cellular_mechanics._active_polymers import (
    ActinNetworkPlan,
    ChromatinDynamicsPlan,
    FocalAdhesionPlan,
    MotorCrosslinkerPlan,
)
from phydrax.applications.cellular_mechanics._chromatin_atomistic import (
    ChromatinAtomisticCheckpoint,
    ChromatinAtomisticCouplingPlan,
)
from tests._support.atomistic_bundles import (
    prepare_program,
    role_capacity,
    search_capacity,
)


def test_chromatin_contracts() -> None:
    positions = np.arange(8, dtype="float64")[:, None]
    runtime = ChromatinDynamicsPlan(
        8,
        2,
        ambient_dimension=1,
        roadblocks=np.asarray([False, False, False, False, False, False, False, True]),
        spring_rest_length=1.0,
    ).prepare()
    state = runtime.initialize(
        left=np.asarray([3, 6], dtype=np.int32),
        right=np.asarray([1, 4], dtype=np.int32),
    )
    observables = runtime.observables(state, positions)
    assert int(observables.loop_count) == 2
    np.testing.assert_array_equal(
        observables.occupied_sites,
        np.asarray([False, True, False, True, True, False, True, False]),
    )
    assert bool(observables.roadblock_occupancy[7])
    np.testing.assert_array_equal(state.relations.left, np.asarray([1, 4]))
    np.testing.assert_array_equal(state.relations.right, np.asarray([3, 6]))

    result = runtime.extrude(state, positions)
    assert bool(result.successful)
    assert int(result.evidence.collision_count) == 2
    assert int(result.evidence.extruded_count) == 0
    np.testing.assert_array_equal(
        result.accepted_state.relations.left, state.relations.left
    )
    np.testing.assert_array_equal(
        result.accepted_state.relations.right, state.relations.right
    )
    positions = np.arange(8, dtype="float64")[:, None]
    runtime = ChromatinDynamicsPlan(
        8,
        1,
        ambient_dimension=1,
        capture_distance=8.0,
    ).prepare()
    state = runtime.initialize()
    captured = runtime.bind(state, positions, 6, 2, event_id=8)
    assert bool(captured.successful)
    assert int(captured.accepted_state.left[0]) == 2
    assert int(captured.accepted_state.right[0]) == 6
    positions = np.arange(12, dtype="float64")[:, None]
    runtime = ChromatinDynamicsPlan(
        12,
        4,
        ambient_dimension=1,
        binding_rate=4.0,
        unbinding_rate=0.2,
        extrusion_rate=0.5,
        capture_distance=4.0,
    ).prepare()
    state = runtime.initialize()
    key = jr.key(91)
    left = runtime.step(state, positions, key, 0.25)
    with pytest.raises(ValueError, match="dt must be scalar"):
        runtime.step(state, positions, key, jnp.ones((1,)))
    right = runtime.step(state, positions, key, 0.25)
    np.testing.assert_array_equal(
        left.accepted_state.relations.left, right.accepted_state.relations.left
    )
    np.testing.assert_array_equal(
        left.accepted_state.relations.incarnations,
        right.accepted_state.relations.incarnations,
    )
    np.testing.assert_array_equal(
        left.evidence.relation.event_status, right.evidence.relation.event_status
    )
    units = phx.atomistic.AtomisticUnitSystem.reduced()
    system = phx.atomistic.AtomisticSystemPlan(
        # ty: ignore[invalid-argument-type]
        [10, 20],
        # ty: ignore[invalid-argument-type]
        [1, 1],
        # ty: ignore[invalid-argument-type]
        [1.0, 1.0],
        units,
        # ty: ignore[invalid-argument-type]
        atom_type_ids=[0, 0],
    ).prepare()
    # Finite pair: explicit nonperiodic frame and the one-pair storage of the
    # former dense neighborhood.
    potential = prepare_program(
        phx.atomistic.AtomisticPotentialProgram(
            # ty: ignore[invalid-argument-type]
            [phx.atomistic.LennardJonesPotential([1.0], [1.0], 2.5)]
        ),
        system,
        search=phx.atomistic.AtomisticCellListImageSearch(maximum_candidate_slots=4096),
        skin=0.5,
        search_capacities=(search_capacity(8, particles_per_cell=2, images=27),),
        role_capacities=(role_capacity(1, 1),),
        frame=phx.discretization.PeriodicCell(
            20.0 * jnp.eye(3), origin=jnp.full((3,), -10.0), periodic_axes=(False,) * 3
        ),
    )
    dynamics = phx.atomistic.AtomisticDynamicsPlan(
        system,
        potential,
        phx.atomistic.VelocityVerletPlan(1.0e-3),
    ).prepare()
    thermodynamic = phx.atomistic.AtomisticThermodynamicStatePlan(
        phx.atomistic.AtomisticPhaseSpaceMeasurePlan(system),
        ensemble="nve",
    ).prepare(dynamics)
    positions = jnp.asarray([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]])
    atomistic = dynamics.initialize_state(
        positions,
        thermodynamic,
        velocity=jnp.zeros_like(positions),
        key=jr.key(0),
    )
    chromatin = ChromatinDynamicsPlan(2, 1, ambient_dimension=3).prepare()
    prepared = ChromatinAtomisticCouplingPlan(
        # ty: ignore[invalid-argument-type]
        [10, 20],
        maximum_spring_energy=100.0,
    ).prepare(dynamics, chromatin)
    state = prepared.initialize(atomistic, chromatin.initialize())
    checkpoint = prepared.checkpoint(state)
    assert prepared.restore(checkpoint) is state

    forged = ChromatinAtomisticCheckpoint(
        state,
        "forged-content-id",
        prepared.prepared_id,
    )
    with pytest.raises(ValueError, match="content identity"):
        prepared.restore(forged)


def test_actin_growth_turnover_and_severing_conserve_mass_and_lineage() -> None:
    runtime = ActinNetworkPlan(
        6,
        6,
        ambient_dimension=2,
        initial_monomer_pool=10.0,
        monomer_mass=1.0,
        segment_length=1.0,
    ).prepare()
    initial = runtime.initialize(np.asarray([[0.0, 0.0]]))
    with pytest.raises(ValueError, match="dt must be scalar"):
        runtime.step(initial, jr.key(0), jnp.ones((1,)))
    total = runtime.total_mass(initial)

    grown = runtime.polymerize(initial, 0, jnp.asarray([1.0, 0.0]), event_id=1)
    assert bool(grown.successful)
    branched = runtime.branch(
        grown.accepted_state, 0, jnp.asarray([0.0, 1.0]), event_id=2
    )
    assert bool(branched.successful)
    np.testing.assert_allclose(runtime.total_mass(branched.accepted_state), total)
    assert int(jnp.sum(branched.accepted_state.node_active)) == 3
    assert int(branched.accepted_state.lineage_id[1]) == 0
    assert int(branched.accepted_state.lineage_id[2]) == 0

    relation = branched.accepted_state.relations
    severed = runtime.sever(
        branched.accepted_state,
        relation.relation_ids[0],
        relation.incarnations[0],
        event_id=3,
    )
    assert bool(severed.successful)
    assert int(severed.accepted_state.lineage_id[1]) != 0
    assert int(severed.accepted_state.lineage_id[2]) == 0
    np.testing.assert_allclose(runtime.total_mass(severed.accepted_state), total)
    assert bool(severed.evidence.lineage_valid)

    depolymerized = runtime.depolymerize(severed.accepted_state, 2, event_id=4)
    assert bool(depolymerized.successful)
    np.testing.assert_allclose(runtime.total_mass(depolymerized.accepted_state), total)
    assert int(jnp.sum(depolymerized.accepted_state.node_active)) == 2
    np.testing.assert_allclose(depolymerized.evidence.mass_residual, 0.0, atol=1.0e-6)


def test_motor_endpoint_step_preserves_left_foot_and_moves_right_foot() -> None:
    runtime = MotorCrosslinkerPlan(
        4,
        1,
        ambient_dimension=1,
        stepping_rate=100.0,
        stall_force=100.0,
    ).prepare()
    state = runtime.initialize(
        np.float32,
        left=np.asarray([0]),
        right=np.asarray([2]),
        motor=np.asarray([True]),
    )
    result = runtime.step(
        state,
        jr.key(4),
        1.0,
        jnp.arange(4, dtype=jnp.float32)[:, None],
        jnp.asarray([1, 2, 3, -1]),
    )
    assert bool(result.successful)
    assert int(result.evidence.stepped_count) == 1
    assert int(result.accepted_state.relations.left[0]) == 0
    assert int(result.accepted_state.relations.right[0]) == 3
    blocked = runtime.step(
        state,
        jr.key(4),
        1.0,
        jnp.arange(4, dtype=jnp.float32)[:, None],
        jnp.asarray([1, 2, 4, -1]),
    )
    assert bool(blocked.successful)
    assert int(blocked.evidence.stepped_count) == 0
    assert int(blocked.evidence.endpoint_blocked_count) == 1
    assert int(blocked.accepted_state.relations.right[0]) == 2
    with pytest.raises(ValueError, match="dt must be scalar"):
        runtime.step(
            state,
            jr.key(4),
            jnp.ones((1,)),
            jnp.arange(4, dtype=jnp.float32)[:, None],
            jnp.asarray([1, 2, 3, -1]),
        )


def test_focal_adhesion_traction_is_energy_derived_and_balanced() -> None:
    runtime = FocalAdhesionPlan(
        2,
        2,
        1,
        ambient_dimension=2,
        spring_stiffness=2.0,
        rest_length=1.0,
    ).prepare()
    state = runtime.initialize(
        np.float32,
        cell_endpoints=np.asarray([0]),
        substrate_endpoints=np.asarray([0]),
    )
    cell_positions = jnp.asarray([[0.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    substrate_positions = jnp.asarray([[2.0, 0.0], [2.0, 1.0]], dtype=jnp.float32)
    evidence = runtime.traction(state, cell_positions, substrate_positions)
    assert bool(evidence.successful)
    np.testing.assert_allclose(evidence.springs.energy, 1.0, rtol=1.0e-6)
    np.testing.assert_allclose(
        evidence.cell_traction,
        jnp.asarray([[2.0, 0.0], [0.0, 0.0]]),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(evidence.total_traction, jnp.asarray([2.0, 0.0]))
    np.testing.assert_allclose(jnp.sum(evidence.springs.forces, axis=0), 0.0, atol=1.0e-6)
    with pytest.raises(ValueError, match="dt must be scalar"):
        runtime.step(
            state,
            jr.key(0),
            jnp.ones((1,)),
            cell_positions,
            substrate_positions,
        )
