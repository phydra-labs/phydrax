#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import jax
import jax.numpy as jnp
import pytest

import phydrax as phx


def test_segment_budget_does_not_timestamp_unreached_state() -> None:
    problem = phx.solver.amplitude_damping_trajectory_problem(
        1.0, jnp.asarray([1.0 + 0j, 0j])
    )
    result = phx.solver.solve_event_driven_quantum_jump(
        problem,
        jax.random.key(7),
        step_size=0.1,
        steps=2,
        trajectory_plan=phx.solver.QuantumTrajectoryPlan(maximum_segments=1),
    )
    assert result.status == phx.solver.QuantumTrajectoryStatus.TRUNCATION_BUDGET_EXCEEDED
    assert not result.successful and not result.valid
    assert jnp.array_equal(result.times, jnp.array([0.0, 0.1]))
    assert jnp.array_equal(result.states[-1], problem.initial_state)


def test_midstep_refusal_preserves_collapsed_state_and_time() -> None:
    problem = phx.solver.amplitude_damping_trajectory_problem(
        20.0, jnp.asarray([0j, 1.0 + 0j])
    )
    result = phx.solver.solve_event_driven_quantum_jump(
        problem,
        jax.random.key(1),
        step_size=0.1,
        steps=2,
        trajectory_plan=phx.solver.QuantumTrajectoryPlan(maximum_segments=1),
    )
    assert result.status == phx.solver.QuantumTrajectoryStatus.TRUNCATION_BUDGET_EXCEEDED
    assert jnp.sum(result.events.active) == 1
    assert 0 < result.times[-1] == result.events.times[0] < 0.1
    assert jnp.allclose(result.states[-1], jnp.asarray([1.0 + 0j, 0j]))


@pytest.mark.parametrize("steps", [0, 1], ids=["no-propagation", "nonfinite-proposal"])
def test_failed_quantum_segment_never_publishes_its_proposal(steps: int) -> None:
    h = phx.solver.StateVectorOperator.from_matrix(
        jnp.full((1, 1), jnp.nan), operator_id="nonfinite-input"
    )
    problem = phx.solver.QuantumJumpProblem(h, (), jnp.asarray([1.0 + 0j]))
    result = phx.solver.solve_event_driven_quantum_jump(
        problem, jax.random.key(12), step_size=0.1, steps=steps
    )
    assert result.status == (
        phx.solver.QuantumTrajectoryStatus.INVALID_SURVIVAL
        if steps
        else phx.solver.QuantumTrajectoryStatus.SUCCESS
    )
    assert jnp.array_equal(result.times, jnp.zeros(1))
    assert jnp.array_equal(result.states[0], problem.initial_state)
    assert not jnp.any(result.events.active)


def test_event_driven_jump_replays_addressed_draws() -> None:
    problem = phx.solver.amplitude_damping_trajectory_problem(
        2.0, jnp.asarray([0.0j, 1.0 + 0.0j])
    )
    plan = phx.solver.QuantumTrajectoryPlan(maximum_events=8, root_method="toms748")
    first = phx.solver.solve_event_driven_quantum_jump(
        problem,
        jax.random.key(1),
        step_size=0.1,
        steps=10,
        trajectory_plan=plan,
    )
    second = phx.solver.solve_event_driven_quantum_jump(
        problem,
        jax.random.key(1),
        step_size=0.1,
        steps=10,
        trajectory_plan=plan,
    )
    assert bool(first.valid)
    assert jnp.array_equal(first.events.times, second.events.times)


def test_closed_ensemble_has_no_collapse_channel() -> None:
    hamiltonian = phx.solver.StateVectorOperator.from_matrix(
        jnp.zeros((2, 2), dtype=jnp.complex128),
        operator_id="closed-zero",
    )
    problem = phx.solver.QuantumJumpProblem(
        hamiltonian,
        (),
        jnp.asarray([1.0 + 0.0j, 0.0j]),
        problem_id="closed-zero-jump",
    )
    result = phx.solver.solve_quantum_jump_ensemble(
        problem,
        jax.random.key(3),
        step_size=0.05,
        steps=3,
        trajectory_count=2,
    )
    assert bool(result.valid)
    assert jnp.all(result.jump_channels == -1)
    assert not jnp.any(result.jump_mask)


def test_root_work_refusal_does_not_consume_root_evaluations() -> None:
    problem = phx.solver.amplitude_damping_trajectory_problem(
        20.0, jnp.asarray([0.0j, 1.0 + 0.0j])
    )
    plan = phx.solver.QuantumTrajectoryPlan(
        maximum_events=8,
        root_method="bisection",
        work_budget=phx.nonlinear.NonlinearWorkBudget(residual_evaluations=0),
    )
    result = phx.solver.solve_event_driven_quantum_jump(
        problem,
        jax.random.key(1),
        step_size=0.1,
        steps=2,
        trajectory_plan=plan,
    )
    assert not bool(result.successful)
    assert result.status == phx.solver.QuantumTrajectoryStatus.TRUNCATION_BUDGET_EXCEEDED
    assert result.work.residual_evaluations == 0


def test_environment_mps_and_nonnormalizing_tebd() -> None:
    state = phx.tensor_network.product_mps(
        jnp.asarray([[2.0, 0.0], [0.0, 1.0]], dtype="complex128")
    )
    assert jnp.allclose(state.norm(), jnp.linalg.norm(state.to_dense()))
    hamiltonian = phx.tensor_network.NearestNeighborHamiltonian(
        (jnp.zeros((4, 4), dtype="complex128"),),
        (2, 2),
        hamiltonian_id="zero",
    )
    evolved, _ = phx.tensor_network.tebd_step(
        state,
        hamiltonian,
        0.1,
        maximum_bond_dimension=2,
        normalize=False,
    )
    assert jnp.allclose(evolved.norm(), state.norm())


def test_lpdo_raw_trace_canonicalization_and_xxz_strang() -> None:
    problem = phx.solver.boundary_driven_xxz_problem(
        2, half_step=0.005, boundary_rate=0.2
    )
    initial_trace = problem.initial_state.raw_trace()
    assert jnp.allclose(initial_trace, 1.0)
    canonical, evidence = phx.tensor_network.canonicalize_lpdo(
        problem.initial_state, center=1
    )
    assert bool(evidence.valid)
    result = phx.solver.solve_purified_strang(
        phx.solver.PurifiedStrangProblem(
            canonical,
            problem.hamiltonian,
            problem.half_step_channels,
        ),
        step_size=0.01,
        steps=1,
        maximum_bond_dimension=4,
        maximum_purification_dimension=8,
    )
    assert bool(result.valid)
    assert jnp.all(jnp.isfinite(result.raw_trace_history))


def test_xxz_qualification_retains_every_step_diagnostic() -> None:
    result = phx.solver.qualify_boundary_driven_xxz(
        phx.solver.boundary_driven_xxz_problem(2, half_step=0.005, boundary_rate=0.2),
        step_size=0.01,
        steps=3,
        maximum_bond_dimension=4,
        maximum_purification_dimension=8,
        steady_window=2,
    )
    # ty: ignore[unresolved-attribute]
    assert result.final_result.raw_trace_history.shape == (6,)
    # ty: ignore[unresolved-attribute]
    assert result.final_result.canonical_residual_history.shape == (3,)


def test_bath_decomposition_scaled_and_implicit_heom() -> None:
    with pytest.raises(ValueError):
        phx.operators.quantum.drude_lorentz_matsubara(0.1, 2.0 * jnp.pi, 1.0, 2)
    expansion = phx.operators.quantum.underdamped_brownian_two_pole(1.0, 0.2, 0.1)
    hierarchy = phx.solver.HEOMHierarchy(expansion.rank, 1)
    scaled = phx.solver.ScaledHEOMTopology(hierarchy, expansion)
    assert bool(scaled.valid)
    density = jnp.asarray([[0.6 + 0j, 0j], [0j, 0.4 + 0j]])
    problem = phx.solver.HEOMProblem(
        jnp.zeros((2, 2), dtype="complex128"),
        jnp.asarray([[1, 0], [0, -1]], dtype="complex128"),
        expansion,
        hierarchy,
        density,
    )
    result = phx.solver.solve_heom_backward_euler(problem, step_size=0.001, steps=1)
    assert bool(result.valid)


def test_heom_continuation_uses_common_initial_state() -> None:
    density = jnp.asarray([[0.6 + 0j, 0j], [0j, 0.4 + 0j]])
    expansion = phx.operators.quantum.drude_lorentz_matsubara(0.02, 1.0, 2.0, 1)
    problem = phx.solver.HEOMProblem(
        jnp.zeros((2, 2), dtype="complex128"),
        jnp.asarray([[1, 0], [0, -1]], dtype="complex128"),
        expansion,
        phx.solver.HEOMHierarchy(1, 1),
        density,
    )
    continuation = phx.solver.solve_heom_continuation(
        problem, (1, 2), step_size=0.001, steps=1, tolerance=1.0
    )
    assert jnp.allclose(
        continuation.solutions[0].root_states[0],
        continuation.solutions[1].root_states[0],
    )


def test_conditioned_map_and_matched_spin_boson() -> None:
    identity = jnp.eye(4, dtype="complex128")
    report = phx.operators.quantum.analyze_dynamical_map_series(
        jnp.stack((identity, identity)), 2
    )
    assert bool(report.valid)
    assert jnp.allclose(report.intermediate_solve_residuals, 0.0)
    density = jnp.asarray([[0.6 + 0j, 0j], [0j, 0.4 + 0j]])
    comparison = phx.solver.spin_boson_dephasing_comparison(
        density, heom_depth=1, step_size=0.001, steps=1
    )
    assert bool(comparison.valid)


def test_causal_process_tomography_and_compression_status() -> None:
    spec = phx.tensor_network.CombLegSpec(2, 1, 1)
    density = jnp.asarray([[0.7 + 0j, 0j], [0j, 0.3 + 0j]])
    process = phx.tensor_network.CausalProcessTensor(
        spec,
        density,
        (jnp.eye(2, dtype="complex128")[None, ...],),
        process_id="identity-process",
    )
    kraus = jnp.eye(2, dtype="complex128")[None, None, ...]
    instrument = phx.tensor_network.QuantumInstrument(
        kraus,
        jnp.asarray([True]),
        jnp.asarray([[True]]),
        instrument_id="identity-instrument",
    )
    experiment = phx.solver.ProcessTomographyExperiment(
        (instrument,), (0,), 10.0, experiment_id="identity-count"
    )
    problem = phx.solver.CausalProcessTomographyProblem(process, (experiment,))
    result = phx.solver.fit_causal_process_initial_state(
        problem, jnp.eye(2, dtype="complex128"), iterations=1
    )
    assert bool(result.underidentified)
    assert not bool(result.valid)
    compressed = phx.tensor_network.project_process_memory_subspace(process, 1)
    assert bool(compressed.valid)


def test_neural_no_jump_tdvp_lifecycle() -> None:
    problem = phx.solver.NeuralNoJumpTDVPProblem(
        jnp.asarray([0.2]),
        lambda parameters, vector: vector,
        lambda parameters: -parameters,
        lambda parameters: jnp.asarray([0.0]),
        lambda channel, parameters: (parameters, jnp.asarray(0.0)),
    )
    result = phx.solver.solve_neural_no_jump_tdvp(
        problem,
        jax.random.PRNGKey(0),
        step_size=0.1,
        steps=2,
    )
    assert bool(result.valid)
    assert result.parameter_history.shape == (3, 1)
