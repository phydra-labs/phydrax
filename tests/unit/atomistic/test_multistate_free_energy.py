from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.atomistic._thermal import NoseHooverChainParameters, NoseHooverChainPlan
from tests._support.atomistic_bundles import (
    prepare_program,
    role_capacity,
    search_capacity,
)


sampling = phx.atomistic.sampling


def _prepared_runtime(
    temperatures: Any, replica_count: Any, *, exchange: Any = False, sams: Any = False
) -> Any:
    units = phx.atomistic.AtomisticUnitSystem.reduced()
    topology = phx.atomistic.MolecularTopologyPlan(bonds=[[10, 20]])
    system = phx.atomistic.AtomisticSystemPlan(
        np.asarray([10, 20], dtype=np.int64),
        np.asarray([1, 1], dtype=np.int32),
        np.asarray([1.0, 1.0], dtype=np.float64),
        units,
        atom_type_ids=np.asarray([0, 0], dtype=np.int32),
        topology=topology,
    ).prepare()
    # Bonded-only Hamiltonian: no neighborhood requirement, an empty bundle.
    potential = prepare_program(
        phx.atomistic.AtomisticPotentialProgram(
            [
                phx.atomistic.HarmonicBondPotential(
                    np.asarray([100.0], dtype=np.float64),
                    np.asarray([1.0], dtype=np.float64),
                )
            ]
        ),
        system,
    )
    # Canonical temperature rows need a canonical NVT method; a deterministic
    # chain at this step size leaves the kinematics unchanged to rounding.
    dynamics = phx.atomistic.AtomisticDynamicsPlan(
        system,
        potential,
        NoseHooverChainPlan(1.0e-7, NoseHooverChainParameters(0.5)),
    ).prepare()
    measure = sampling.AtomisticPhaseSpaceMeasurePlan(system)
    states = tuple(
        sampling.AtomisticThermodynamicStatePlan(
            measure,
            ensemble="nvt",
            temperature=temperature,
            state_id=f"state-{index}",
        )
        for index, temperature in enumerate(temperatures)
    )
    table = sampling.PreparedThermodynamicStateTable(dynamics, states)
    exchange_plan = sampling.AtomisticReplicaExchangePlan(1) if exchange else None
    sams_plan = (
        sampling.AtomisticSAMSPlan(
            np.full(len(states), 1.0 / len(states)), adaptation_steps=8
        )
        if sams
        else None
    )
    plan = sampling.AtomisticMultistatePlan(
        table,
        np.arange(replica_count) + 100,
        qualification=sampling.AtomisticCanonicalSamplingQualification(
            dynamics,
            table,
            "focused-synthetic-kernel-qualification",
            sampling_exact=False,
            sampling_bias_bound=1.0,
        ),
        exchange=exchange_plan,
        sams=sams_plan,
        run_id="focused-multistate-runtime",
    )
    return dynamics, table, plan.prepare(dynamics)


def _initial_states(dynamics: Any, table: Any, positions: Any) -> Any:
    return tuple(
        dynamics.initialize_state(
            position,
            table,
            state_index=min(index, table.state_count - 1),
            velocity=jnp.zeros_like(position),
            key=jax.random.key(index + 11),
        )
        for index, position in enumerate(positions)
    )


def test_multistate_jittable_thermodynamic_table_rejects_foreign_target() -> None:
    dynamics, table, runtime = _prepared_runtime([1.0, 2.0, 4.0], 2, sams=True)
    rows = eqx.filter_jit(table.state_at_replica)(jnp.asarray([2, 0]))

    assert table.state_count == 3
    assert table.control_count == 0
    assert table.system_id == dynamics.system.prepared_id
    np.testing.assert_allclose(rows.temperature, [4.0, 1.0])
    np.testing.assert_allclose(rows.beta, [0.25, 1.0])
    np.testing.assert_array_equal(rows.valid, [True, True])
    assert rows.controls.shape == (2, 0)

    assert runtime.qualification.dynamics_id == dynamics.prepared_id
    assert runtime.qualification.thermodynamic_table_id == table.table_id
    alternate = sampling.AtomisticThermodynamicStatePlan(
        sampling.AtomisticPhaseSpaceMeasurePlan(dynamics.system),
        ensemble="nvt",
        temperature=1.0,
        state_id="alternate-qualification-target",
    ).prepare(dynamics)
    wrong_qualification = sampling.AtomisticCanonicalSamplingQualification(
        dynamics,
        alternate,
        "wrong-target-qualification",
        sampling_exact=False,
        sampling_bias_bound=1.0,
    )
    with pytest.raises(ValueError, match="another dynamics/table target"):
        sampling.AtomisticMultistatePlan(
            table,
            np.asarray([100, 200], dtype=np.int64),
            qualification=wrong_qualification,
            exchange=sampling.AtomisticReplicaExchangePlan(1),
            run_id="wrong-qualified-target",
        )


def test_multistate_sample_plan_records_dependence_groups_and_independent_keys() -> None:
    dynamics, table, runtime = _prepared_runtime([1.0, 2.0], 2, exchange=True)
    np.testing.assert_array_equal(runtime.plan.dependence_group_indices, [0, 0])
    with pytest.raises(ValueError, match="dependence group"):
        sampling.AtomisticMultistatePlan(
            table,
            np.asarray([100, 200], dtype=np.int64),
            qualification=runtime.plan.qualification,
            exchange=sampling.AtomisticReplicaExchangePlan(1),
            dependence_group_indices=np.asarray([0, 1], dtype=np.int32),
            run_id="split-exchange-ladder",
        )
    position = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    lanes = _initial_states(dynamics, table, (position, position))
    first = runtime.initialize(
        lanes, np.asarray([0, 1], dtype=np.int32), jax.random.key(15)
    )
    other = sampling.AtomisticMultistatePlan(
        table,
        np.asarray([100, 200], dtype=np.int64),
        qualification=runtime.plan.qualification,
        exchange=sampling.AtomisticReplicaExchangePlan(1),
        repeat_index=1,
        run_id="other-run-identity",
    ).prepare(dynamics)
    second = other.initialize(
        lanes, np.asarray([0, 1], dtype=np.int32), jax.random.key(15)
    )
    assert not bool(jnp.array_equal(first.root_key, second.root_key))
    assert not bool(
        jnp.array_equal(first.dynamics.random_key, second.dynamics.random_key)
    )


def test_multistate_execution_rejects_untracked_stateful_terms() -> None:
    dynamics, _, _ = _prepared_runtime([1.0, 2.0], 2, exchange=True)
    measure = sampling.AtomisticPhaseSpaceMeasurePlan(dynamics.system)
    # A bias row must name stateful bias terms of the bound Hamiltonian.
    with pytest.raises(ValueError, match="stateful terms"):
        sampling.AtomisticThermodynamicStatePlan(
            measure,
            ensemble="nvt",
            temperature=1.0,
            bias=sampling.AtomisticBiasRowBinding(
                {"unbound-bias": np.asarray([0.0], dtype=np.float64)}
            ),
        ).prepare(dynamics)


def test_multistate_execution_requires_matching_prepared_executor() -> None:
    units = phx.atomistic.AtomisticUnitSystem.reduced()
    topology = phx.atomistic.MolecularTopologyPlan(
        constraints=[[10, 20]], constraint_distances=[1.0]
    )
    system = phx.atomistic.AtomisticSystemPlan(
        np.asarray([10, 20], dtype=np.int64),
        np.asarray([1, 1], dtype=np.int32),
        np.asarray([1.0, 1.0], dtype=np.float64),
        units,
        atom_type_ids=np.asarray([0, 0], dtype=np.int32),
        topology=topology,
    ).prepare()
    # Finite pair: explicit nonperiodic frame and the one-pair storage of the
    # former dense neighborhood.
    potential = prepare_program(
        phx.atomistic.AtomisticPotentialProgram(
            [
                phx.atomistic.LennardJonesPotential(
                    np.asarray([0.1], dtype=np.float64),
                    np.asarray([0.8], dtype=np.float64),
                    2.0,
                )
            ]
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
    unconstrained = phx.atomistic.AtomisticDynamicsPlan(
        system,
        potential,
        phx.atomistic.VelocityVerletPlan(1.0e-3),
    ).prepare()
    with pytest.raises(ValueError, match="prepared executor"):
        sampling.AtomisticThermodynamicStatePlan(
            sampling.AtomisticPhaseSpaceMeasurePlan(system), ensemble="nve"
        ).prepare(unconstrained)


def test_sams_adaptation_draws_are_not_equilibrium_samples() -> None:
    dynamics, table, runtime = _prepared_runtime([1.0, 2.0, 3.0], 2, sams=True)
    position = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    initial = runtime.initialize(
        _initial_states(dynamics, table, (position, position)),
        [0, 1],
        jax.random.key(18),
    )
    result = sampling.AtomisticMultistateSegmentPlan(
        runtime, 9, 0, 0, runtime.initial_continuation_id
    ).run(initial)
    assert int(result.count) == 9
    assert bool(jnp.all(result.iteration_valid))
    assert not bool(jnp.any(result.sample_active[:8]))
    assert bool(jnp.all(result.sample_active[8]))
    assert not bool(jnp.any(result.coverage[:8]))
    assert bool(jnp.all(result.coverage[8]))
    assert bool(jnp.all(result.sams_adapting[:8]))
    assert not bool(jnp.any(result.sams_adapting[8]))
    np.testing.assert_array_equal(
        result.reduced_potentials[:8],
        jnp.zeros_like(result.reduced_potentials[:8]),
    )
    np.testing.assert_array_equal(result.inverse_temperatures, table.beta)
    assert result.qualification_id == runtime.plan.qualification.qualification_id
    assert not result.sampling_exact
    assert result.sampling_bias_bound == 1.0


def test_valid_rejected_exchange_consumes_counter_and_rebases_ledgers() -> None:
    dynamics, table, runtime = _prepared_runtime([1.0, 2.0], 2, exchange=True)
    positions = (
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        jnp.asarray([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
    )
    initial = runtime.initialize(
        _initial_states(dynamics, table, positions),
        [0, 1],
        jax.random.key(23),
    )
    iteration = runtime.iterate(initial)

    assert bool(iteration.successful)
    assert bool(iteration.exchange_attempted[0])
    assert not bool(iteration.exchange_accepted[0])
    assert int(iteration.state.exchange_action_counter) == 1
    np.testing.assert_array_equal(iteration.state.state_at_replica, [0, 1])
    np.testing.assert_array_equal(
        iteration.state.dynamics.force.configuration_revision,
        iteration.state.dynamics.configuration_revision,
    )
    assert bool(jnp.all(iteration.state.dynamics.force.successful))
    np.testing.assert_allclose(
        iteration.state.dynamics.force.potential_energy,
        iteration.state.dynamics.energy.potential_energy,
    )
    np.testing.assert_allclose(
        iteration.state.dynamics.energy.total_energy,
        iteration.state.dynamics.energy.kinetic_energy
        + iteration.state.dynamics.energy.potential_energy,
    )


def test_accepted_temperature_swap_rescales_momenta_and_keeps_force_current() -> None:
    dynamics, table, runtime = _prepared_runtime([1.0, 2.0], 2, exchange=True)
    position = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    velocity = jnp.asarray([[0.2, 0.0, 0.0], [0.2, 0.0, 0.0]])
    lanes = tuple(
        dynamics.initialize_state(
            position,
            table,
            state_index=index,
            velocity=velocity,
            key=jax.random.key(index + 40),
        )
        for index in range(2)
    )
    initial = runtime.initialize(lanes, [0, 1], jax.random.key(43))
    before = initial.dynamics.kinematics.momenta
    iteration = runtime.iterate(initial)

    assert bool(iteration.successful)
    assert bool(iteration.exchange_accepted[0])
    np.testing.assert_array_equal(iteration.state.state_at_replica, [1, 0])
    np.testing.assert_allclose(
        iteration.state.dynamics.kinematics.momenta[0],
        jnp.sqrt(2.0) * before[0],
    )
    np.testing.assert_allclose(
        iteration.state.dynamics.kinematics.momenta[1],
        before[1] / jnp.sqrt(2.0),
    )
    np.testing.assert_array_equal(
        iteration.state.dynamics.thermodynamic_state_index,
        iteration.state.state_at_replica,
    )
    np.testing.assert_array_equal(
        iteration.state.dynamics.force.configuration_revision,
        iteration.state.dynamics.configuration_revision,
    )
    assert bool(jnp.all(iteration.state.dynamics.force.successful))
    np.testing.assert_allclose(
        iteration.state.dynamics.force.potential_energy,
        iteration.state.dynamics.energy.potential_energy,
    )


def test_invalid_iteration_rolls_back_every_action_counter() -> None:
    dynamics, table, runtime = _prepared_runtime([1.0, 2.0], 2, exchange=True)
    position = jnp.asarray([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]])
    initial = runtime.initialize(
        _initial_states(dynamics, table, (position, position)),
        [0, 1],
        jax.random.key(29),
    )
    # A force cache bound to another configuration revision is stale.
    invalid = eqx.tree_at(
        lambda value: value.dynamics.force.configuration_revision,
        initial,
        -jnp.ones_like(initial.dynamics.force.configuration_revision),
    )
    iteration = runtime.iterate(invalid)

    assert not bool(iteration.successful)
    assert int(iteration.state.iteration_index) == int(invalid.iteration_index)
    assert int(iteration.state.exchange_action_counter) == int(
        invalid.exchange_action_counter
    )
    np.testing.assert_array_equal(
        iteration.state.dynamics.controllers.move_counter,
        invalid.dynamics.controllers.move_counter,
    )
    np.testing.assert_array_equal(
        iteration.state.sams_action_counter, invalid.sams_action_counter
    )
    np.testing.assert_array_equal(
        iteration.state.dynamics.kinematics.positions,
        invalid.dynamics.kinematics.positions,
    )


def test_multistate_segment_is_jittable_and_matches_eager() -> None:
    dynamics, table, runtime = _prepared_runtime([1.0, 2.0], 2, exchange=True)
    position = jnp.asarray([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]])
    initial = runtime.initialize(
        _initial_states(dynamics, table, (position, position)),
        [0, 1],
        jax.random.key(71),
    )
    plan = sampling.AtomisticMultistateSegmentPlan(
        runtime,
        2,
        0,
        0,
        runtime.initial_continuation_id,
    )

    eager = plan.run(initial)
    compiled = eqx.filter_jit(plan.run)(initial)

    np.testing.assert_array_equal(compiled.sample_active, eager.sample_active)
    np.testing.assert_array_equal(
        compiled.reduced_potentials,
        eager.reduced_potentials,
    )
    np.testing.assert_array_equal(
        compiled.successor_state.state_at_replica,
        eager.successor_state.state_at_replica,
    )
    np.testing.assert_array_equal(
        compiled.successor_state.continuation_token,
        eager.successor_state.continuation_token,
    )


def test_r_and_k_are_distinct_and_failed_segment_padding_is_canonical(
    tmp_path: Path,
) -> None:
    dynamics, table, runtime = _prepared_runtime([1.0, 2.0, 3.0], 2, sams=True)
    position = jnp.asarray([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]])
    initial = runtime.initialize(
        _initial_states(dynamics, table, (position, position)),
        [0, 1],
        jax.random.key(31),
    )
    invalid = eqx.tree_at(
        lambda value: value.dynamics.force.configuration_revision,
        initial,
        -jnp.ones_like(initial.dynamics.force.configuration_revision),
    )
    segment_plan = sampling.AtomisticMultistateSegmentPlan(
        runtime,
        3,
        0,
        0,
        runtime.initial_continuation_id,
    )
    result = segment_plan.run(invalid)

    assert result.reduced_potentials.shape == (3, 3, 2)
    assert result.sample_active.shape == (3, 2)
    assert int(result.count) == 0
    assert not bool(jnp.any(result.iteration_valid))
    assert not bool(jnp.any(result.coverage))
    np.testing.assert_array_equal(
        result.reduced_potentials, jnp.zeros_like(result.reduced_potentials)
    )
    np.testing.assert_array_equal(
        result.origin_state, -jnp.ones_like(result.origin_state)
    )
    np.testing.assert_array_equal(
        result.state_at_replica, -jnp.ones_like(result.state_at_replica)
    )
    assert int(result.successor_state.iteration_index) == 0
    assert int(result.successor_state.segment_index) == 1

    checkpoint_plan = sampling.AtomisticMultistateCheckpointPlan(runtime, 3)
    path = tmp_path / "multistate-segment.phx"
    written = sampling.write_atomistic_multistate_checkpoint(
        path, checkpoint_plan, result
    )
    restored = sampling.read_atomistic_multistate_checkpoint(
        path, checkpoint_plan, invalid
    )
    assert written.payload_id == restored.payload_id
    assert written.manifest_id == result.segment_id == restored.manifest_id
    np.testing.assert_array_equal(
        restored.state.continuation_token,
        result.successor_state.continuation_token,
    )
    np.testing.assert_array_equal(restored.segment.sample_active, result.sample_active)

    with pytest.raises(eqx.EquinoxRuntimeError, match="predecessor identity"):
        segment_plan.run(restored.state)
