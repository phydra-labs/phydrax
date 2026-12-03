from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx


def _counting_process(*, rate: Any = 2.0, process_id: Any = "counting") -> Any:
    return phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([rate]),
        lambda state, channel, mark, args: state + jnp.asarray([1.0]),
        state_shape=(1,),
        num_channels=1,
        process_id=process_id,
    )


def test_hybrid_grazing_event_preserves_invalid_saltation_evidence() -> None:
    def drift(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return jnp.ones_like(state)

    def cubic_grazing_guard(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return (state[0] - 0.5) ** 3

    def reset(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return state + jnp.asarray([0.5], dtype=state.dtype)

    jump_process = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([0.0]),
        lambda state, channel, mark, args: state,
        state_shape=(1,),
        num_channels=1,
        process_id="grazing-zero-jump",
    )
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(0),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=2,
        sample_shape=(),
        process_id=jump_process.process_id,
    )
    guard_plan = phx.solver.HybridGuardPlan(
        cubic_grazing_guard,
        direction=1,
        priority=0,
        terminal=False,
        guard_id="grazing-cubic",
    )
    event_plan = phx.solver.HybridEventPlan(
        guard_plan,
        reset,
        drift,
        drift,
        grazing_tolerance=1e-4,
        event_tolerance=1e-6,
        dense_diagnostics=True,
        plan_id="grazing-reset",
    )
    schedule = phx.solver.HybridSchedulePlan(
        (phx.solver.ScheduledHybridGuard(guard_plan, event=event_plan),),
        maximum_events=2,
    )
    problem = phx.solver.JumpDifferentialProblem(
        phx.solver.DifferentialProblem(drift, jnp.asarray([0.0]), t0=0.0, t1=1.0),
        jump_process,
    )
    solution = phx.solver.solve_jump_differential(
        problem,
        realization,
        save_times=jnp.asarray([0.0, 1.0]),
        hybrid_schedule=schedule,
        solver=phx.solver.Tsit5(),
        stepsize_controller=phx.solver.PIDController(rtol=1e-8, atol=1e-10),
    )

    assert solution.deterministic_events is not None
    tape = solution.deterministic_events.tape
    assert bool(solution.successful)
    assert int(solution.temporal_status) == int(phx.solver.TemporalStatus.SUCCESS)
    assert bool(tape.active[0])
    assert int(tape.event_count) == 1
    assert not bool(tape.saltation_valid[0])
    assert not bool(tape.log_jacobian_valid[0])
    assert jnp.allclose(solution.states[-1, 0], 1.5, atol=1e-4)


def test_poisson_clock_growth_preserves_every_existing_path_event_prefix() -> None:
    small = phx.stochastic.PoissonClockRealization(
        jr.key(0),
        2,
        support=(0.0, 2.0),
        max_events_per_channel=4,
        sample_shape=(2,),
        process_id="prefix-process",
    )
    extended = small.extend(7)
    wider = phx.stochastic.PoissonClockRealization(
        jr.key(0),
        2,
        support=(0.0, 2.0),
        max_events_per_channel=7,
        sample_shape=(3,),
        process_id="prefix-process",
    )

    assert small.coupling_id == extended.coupling_id == wider.coupling_id
    assert small.realization_id != extended.realization_id
    assert jnp.array_equal(small.thresholds, extended.thresholds[..., :4])
    assert jnp.array_equal(small.mark_keys, extended.mark_keys[..., :4])
    assert jnp.array_equal(extended.thresholds, wider.thresholds[:2])
    assert jnp.array_equal(extended.mark_keys, wider.mark_keys[:2])


def test_jump_event_batch_has_explicit_status_and_left_right_state_semantics() -> None:
    events = phx.stochastic.JumpEventBatch(
        jnp.asarray([[0.5, 0.0]]),
        jnp.asarray([[0, 0]]),
        jnp.zeros((1, 2)),
        jnp.asarray([[True, False]]),
        jnp.asarray([phx.stochastic.JUMP_SUCCESS]),
        state_shape=(1,),
        pre_states=jnp.asarray([[[0.0], [0.0]]]),
        post_states=jnp.asarray([[[1.0], [0.0]]]),
    )

    left = events.states_at(jnp.asarray([0.5]), jnp.asarray([0.0]), side="left")
    right = events.states_at(jnp.asarray([0.5]), jnp.asarray([0.0]), side="right")

    assert events.counts.tolist() == [1]
    assert events.successful.tolist() == [True]
    assert left.shape == right.shape == (1, 1, 1)
    assert left[0, 0, 0] == 0.0
    assert right[0, 0, 0] == 1.0
    assert phx.stochastic.jump_status_name(phx.stochastic.JUMP_MAX_EVENTS) == "max_events"


def test_chemical_jump_propensities_and_conservation_are_combinatorial() -> None:
    schema = phx.equations.ChemicalSpeciesSchema.from_unique_species(
        ("A", "B"),
        (
            phx.equations.ChemicalPhaseKind.GAS,
            phx.equations.ChemicalPhaseKind.GAS,
        ),
        jnp.asarray((1.0, 1.0)),
        ("X",),
        jnp.asarray(((1, 1),), dtype=jnp.int32),
        jnp.asarray((0, 0), dtype=jnp.int32),
        gas_standard_pressure=101325.0,
    )
    thermodynamics = phx.equations.PolynomialSpeciesThermodynamicsPlan(
        schema,
        jnp.asarray((10.0, 10.0)),
        jnp.asarray((0.0, 0.0)),
        reference_temperature=300.0,
        minimum_temperature=200.0,
        maximum_temperature=1000.0,
    )
    mechanism = phx.equations.ChemicalMechanismIR(
        "jump-conversion",
        schema,
        thermodynamics,
        (
            phx.equations.ChemicalReactionSpec(
                "2A->A+B",
                {"A": 2.0},
                {"A": 1.0, "B": 1.0},
                phx.equations.ArrheniusRatePlan(0.5),
            ),
            phx.equations.ChemicalReactionSpec(
                "B->A",
                {"B": 1.0},
                {"A": 1.0},
                phx.equations.ArrheniusRatePlan(2.0),
            ),
        ),
    ).prepare()
    process = phx.stochastic.ChemicalJumpProcess(mechanism, jnp.asarray(1.0))
    runtime = phx.stochastic.ChemicalJumpRuntime(500.0, 101325.0)

    assert jnp.allclose(
        process.intensities(0.0, jnp.asarray([3.0, 4.0]), runtime),
        jnp.asarray([1.5, 8.0]),
    )
    assert jnp.array_equal(
        process.jump(jnp.asarray([3, 4]), 0, jnp.asarray(0), runtime),
        jnp.asarray([2, 5]),
    )
    reference = jnp.asarray((7.0, 0.0))
    assert jnp.array_equal(
        process.conservation_residual(jnp.asarray([3.0, 4.0]), reference),
        jnp.zeros((2,)),
    )


def test_exact_jump_solvers_replay_and_recover_poisson_moments() -> None:
    process = _counting_process()
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(1),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=16,
        sample_shape=(4096,),
        process_id=process.process_id,
    )
    times = jnp.asarray([0.0, 0.25, 0.5, 1.0])

    next_reaction = phx.solver.solve_next_reaction(
        process,
        realization,
        jnp.asarray([0.0]),
        t0=0.0,
        t1=1.0,
        save_times=times,
    )
    next_replay = phx.solver.solve_next_reaction(
        process,
        realization,
        jnp.asarray([0.0]),
        t0=0.0,
        t1=1.0,
        save_times=jnp.asarray([0.0, 1.0]),
    )
    direct = phx.solver.solve_direct_ssa(
        process,
        realization,
        jnp.asarray([0.0]),
        t0=0.0,
        t1=1.0,
        save_times=times,
    )

    assert jnp.all(next_reaction.successful)
    assert jnp.all(direct.successful)
    assert jnp.array_equal(
        next_reaction.events.times,
        next_replay.events.times,
        equal_nan=True,
    )
    assert jnp.array_equal(next_reaction.events.valid, next_replay.events.valid)
    assert jnp.abs(jnp.mean(next_reaction.events.counts) - 2.0) < 0.08
    assert jnp.abs(jnp.var(next_reaction.events.counts) - 2.0) < 0.12
    assert jnp.abs(jnp.mean(direct.events.counts) - 2.0) < 0.08
    assert jnp.abs(jnp.var(direct.events.counts) - 2.0) < 0.12
    assert jnp.array_equal(next_reaction.states[..., -1, 0], next_reaction.events.counts)
    assert jnp.array_equal(direct.states[..., -1, 0], direct.events.counts)
    trajectory = next_reaction.to_stochastic_trajectory(
        realization_axes=("path",),
        state_axes=("count",),
    )
    assert jnp.array_equal(trajectory.states, next_reaction.states)
    assert trajectory.realizations == (realization,)
    assert trajectory.metadata["process_id"] == process.process_id
    assert trajectory.metadata["jump_algorithm"] == "next_reaction"


def test_marked_compound_poisson_records_marks_and_post_states() -> None:
    process = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([3.0]),
        lambda state, channel, mark, args: state + mark[None],
        state_shape=(1,),
        num_channels=1,
        process_id="compound-poisson",
        mark_fn=lambda key, time, state, channel, args: jr.exponential(key),
    )
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(2),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=20,
        sample_shape=(1024,),
        process_id=process.process_id,
    )
    solution = phx.solver.solve_next_reaction(
        process,
        realization,
        jnp.asarray([0.0]),
        t0=0.0,
        t1=1.0,
        save_times=jnp.asarray([0.0, 1.0]),
    )
    assert solution.events.post_states is not None
    assert solution.events.pre_states is not None

    mark_sums = jnp.sum(
        jnp.where(solution.events.valid, solution.events.marks, 0.0), axis=-1
    )
    assert jnp.all(solution.successful)
    assert jnp.all(solution.events.marks[solution.events.valid] > 0.0)
    assert jnp.allclose(solution.states[:, -1, 0], mark_sums)
    assert jnp.allclose(
        solution.events.post_states[..., 0] - solution.events.pre_states[..., 0],
        jnp.where(solution.events.valid, solution.events.marks, 0.0),
    )


def test_finite_state_generator_matches_two_state_chain_and_boundary_policies() -> None:
    forward, backward = 2.0, 3.0
    process = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray(
            [jnp.where(state[0] == 0, forward, backward)]
        ),
        lambda state, channel, mark, args: 1 - state,
        state_shape=(1,),
        num_channels=1,
        process_id="two-state",
    )
    generator = phx.solver.finite_state_generator(
        process,
        jnp.asarray([[0], [1]]),
    )

    expected = jnp.asarray([[-forward, forward], [backward, -backward]])
    assert jnp.allclose(generator.matrix, expected)
    assert jnp.allclose(generator.transition_matrix(0.7).sum(axis=-1), 1.0)
    assert jnp.allclose(
        generator.stationary_distribution(),
        jnp.asarray([backward, forward]) / (forward + backward),
    )

    birth = _counting_process(rate=1.0, process_id="finite-birth")
    states = jnp.asarray([[0.0], [1.0]])
    with pytest.raises(ValueError, match="omits reachable states"):
        phx.solver.finite_state_generator(birth, states)
    suppressed = phx.solver.finite_state_generator(
        birth, states, boundary_policy="suppress"
    )
    leaked = phx.solver.finite_state_generator(birth, states, boundary_policy="leak")
    assert jnp.allclose(suppressed.matrix.sum(axis=-1), 0.0)
    assert jnp.allclose(leaked.matrix.sum(axis=-1), -leaked.escaped_rates)


def test_event_capacity_exhaustion_is_explicit_not_an_infinite_sentinel() -> None:
    process = _counting_process(rate=100.0, process_id="overflow")
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(3),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=4,
        sample_shape=(64,),
        process_id=process.process_id,
    )
    solution = phx.solver.solve_next_reaction(
        process,
        realization,
        jnp.asarray([0.0]),
        t0=0.0,
        t1=1.0,
        save_times=jnp.asarray([0.0, 1.0]),
        max_events=1,
    )

    assert jnp.all(solution.events.status == phx.stochastic.JUMP_MAX_EVENTS)
    assert jnp.all(solution.events.counts == 1)
    assert not jnp.any(solution.valid)


def test_direct_ssa_lane_pool_preserves_semantic_path_results() -> None:
    process = _counting_process(process_id="pooled-direct-ssa")
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(11),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=8,
        sample_shape=(5,),
        process_id=process.process_id,
    )
    times = jnp.asarray([0.0, 0.5, 1.0])
    full = phx.solver.solve_direct_ssa(
        process,
        realization,
        jnp.asarray([0.0]),
        t0=0.0,
        t1=1.0,
        save_times=times,
    )
    pooled = phx.solver.solve_direct_ssa(
        process,
        realization,
        jnp.asarray([0.0]),
        t0=0.0,
        t1=1.0,
        save_times=times,
        lane_count=2,
    )
    assert jnp.array_equal(pooled.events.valid, full.events.valid)
    assert jnp.array_equal(pooled.events.channels, full.events.channels)
    assert jnp.allclose(pooled.events.times, full.events.times, equal_nan=True)
    assert jnp.allclose(pooled.states, full.states)


def test_single_pass_hybrid_ode_hazard_clock_accuracy_and_save_invariance() -> None:
    growth_rate = 0.6
    jumps = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([1.5 * state[0]]),
        lambda state, channel, mark, args: 0.5 * state,
        state_shape=(1,),
        num_channels=1,
        process_id="pdmp-growth",
    )
    differential = phx.solver.DifferentialProblem(
        lambda time, state, args: growth_rate * state,
        jnp.asarray([1.0], dtype=jnp.float64),
        t0=0.0,
        t1=2.0,
    )
    problem = phx.solver.JumpDifferentialProblem(differential, jumps)
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(21),
        1,
        support=(0.0, 2.0),
        max_events_per_channel=16,
        sample_shape=(4,),
        process_id=jumps.process_id,
    )
    coarse = phx.solver.solve_jump_differential(
        problem,
        realization,
        save_times=jnp.asarray([0.0, 2.0]),
        solver=phx.solver.Tsit5(),
        stepsize_controller=phx.solver.PIDController(rtol=1e-9, atol=1e-11),
    )
    dense = phx.solver.solve_jump_differential(
        problem,
        realization,
        save_times=jnp.linspace(0.0, 2.0, 17),
        solver=phx.solver.Tsit5(),
        stepsize_controller=phx.solver.PIDController(rtol=1e-9, atol=1e-11),
    )

    assert jnp.all(coarse.successful)
    assert jnp.all(coarse.temporal_status == int(phx.solver.TemporalStatus.SUCCESS))
    assert jnp.any(coarse.events.counts > 0)
    # Save-partition invariance: changing save_times leaves step grid and events identical.
    assert jnp.array_equal(coarse.events.valid, dense.events.valid)
    assert jnp.array_equal(coarse.events.times, dense.events.times, equal_nan=True)
    assert jnp.array_equal(coarse.states[:, -1], dense.states[:, -1])
    # Exact analytical PDMP solution: y(t1) = y(0) * exp(a * t1) * (0.5 ** N(t1)).
    expected_final = jnp.exp(growth_rate * 2.0) * (0.5**coarse.events.counts)
    assert jnp.allclose(coarse.states[:, -1, 0], expected_final, atol=1e-7)


def test_single_pass_hybrid_sde_solvers_additivity_and_ensemble_reproducibility() -> None:
    sigma = 0.35
    jumps = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([2.0]),
        lambda state, channel, mark, args: state + jnp.asarray([0.5], dtype=state.dtype),
        state_shape=(1,),
        num_channels=1,
        process_id="sde-additive-jumps",
    )
    sample_shape = (3, 2)
    poisson = phx.stochastic.PoissonClockRealization(
        jr.key(31),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=12,
        sample_shape=sample_shape,
        process_id=jumps.process_id,
    )
    wiener = phx.stochastic.WienerRealization(
        jr.key(32),
        (1,),
        support=(0.0, 1.0),
        sample_shape=sample_shape,
        tolerance=1e-4,
    )
    times = jnp.asarray([0.0, 0.5, 1.0])
    const_noise = phx.solver.WienerTerm(
        "noise",
        lambda time, state, args: jnp.asarray([sigma], dtype=state.dtype),
        (1,),
        structure="additive",
        representation="diagonal",
    )
    ito_diff = phx.solver.DifferentialProblem(
        lambda time, state, args: jnp.zeros_like(state),
        jnp.asarray([1.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        wiener_terms=(const_noise,),
        interpretation="ito",
    )
    ito_prob = phx.solver.JumpDifferentialProblem(ito_diff, jumps)
    euler_sol = phx.solver.solve_jump_differential(
        ito_prob,
        poisson,
        wiener_realization=wiener,
        save_times=times,
        solver=phx.solver.Euler(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.1,
    )
    replay_sol = phx.solver.solve_jump_differential(
        ito_prob,
        poisson,
        wiener_realization=wiener,
        save_times=times,
        solver=phx.solver.Euler(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.1,
    )
    step_to_sol = phx.solver.solve_jump_differential(
        ito_prob,
        poisson,
        wiener_realization=wiener,
        save_times=times,
        solver=phx.solver.Euler(),
        stepsize_controller=phx.solver.StepTo(jnp.linspace(0.0, 1.0, 11)),
    )

    assert jnp.all(euler_sol.successful)
    assert jnp.all(euler_sol.temporal_status == int(phx.solver.TemporalStatus.SUCCESS))
    assert jnp.any(euler_sol.events.counts > 0)
    # Exact deterministic ensemble reproducibility.
    assert jnp.array_equal(euler_sol.states, replay_sol.states)
    assert jnp.array_equal(
        euler_sol.events.times, replay_sol.events.times, equal_nan=True
    )
    # Exact global VirtualBrownianTree Chen additivity across jump restarts.
    w_total = wiener.increments(jnp.asarray([0.0]), jnp.asarray([1.0]))[..., 0, 0]
    expected_final = 1.0 + sigma * w_total + 0.5 * euler_sol.events.counts
    assert jnp.allclose(euler_sol.states[..., -1, 0], expected_final, atol=1e-10)
    assert jnp.allclose(step_to_sol.states[..., -1, 0], expected_final, atol=1e-10)

    # Also verify EulerHeun (Stratonovich) and ItoMilstein (commutative multiplicative).
    strat_diff = phx.solver.DifferentialProblem(
        lambda time, state, args: jnp.zeros_like(state),
        jnp.asarray([1.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        wiener_terms=(const_noise,),
        interpretation="stratonovich",
    )
    heun_sol = phx.solver.solve_jump_differential(
        phx.solver.JumpDifferentialProblem(strat_diff, jumps),
        poisson,
        wiener_realization=wiener,
        save_times=times,
        solver=phx.solver.EulerHeun(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.1,
    )
    assert jnp.all(heun_sol.successful)
    assert jnp.allclose(heun_sol.states[..., -1, 0], expected_final, atol=1e-10)

    mult_noise = phx.solver.WienerTerm(
        "mult",
        lambda time, state, args: 0.2 * state,
        (1,),
        structure="commutative",
        representation="diagonal",
    )
    mult_diff = phx.solver.DifferentialProblem(
        lambda time, state, args: 0.1 * state,
        jnp.asarray([1.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        wiener_terms=(mult_noise,),
        interpretation="ito",
    )
    milstein_sol = phx.solver.solve_jump_differential(
        phx.solver.JumpDifferentialProblem(mult_diff, jumps),
        poisson,
        wiener_realization=wiener,
        save_times=times,
        solver=phx.solver.ItoMilstein(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.05,
    )
    assert jnp.all(milstein_sol.successful)
    assert jnp.all(jnp.isfinite(milstein_sol.states))


def test_single_pass_scheduled_hybrid_resets_priority_terminal_and_saltation() -> None:
    def drift(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return jnp.asarray([state[1], 0.0], dtype=state.dtype)

    def wall_guard(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return state[0] - 1.0

    def low_prio_reset(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return jnp.asarray([state[0], -0.25 * state[1]], dtype=state.dtype)

    def high_prio_reset(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return jnp.asarray([state[0], -0.5 * state[1]], dtype=state.dtype)

    def stop_guard(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return state[0] - 0.5

    def stop_reset(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return state

    jumps = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([0.0]),
        lambda state, channel, mark, args: state,
        state_shape=(2,),
        num_channels=1,
        process_id="hybrid-sched-unit",
    )
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(41),
        1,
        support=(0.0, 3.0),
        max_events_per_channel=2,
        sample_shape=(),
        process_id=jumps.process_id,
    )
    g_low = phx.solver.HybridGuardPlan(
        wall_guard, direction=1, priority=1, terminal=False, guard_id="wall-low"
    )
    g_high = phx.solver.HybridGuardPlan(
        wall_guard, direction=1, priority=5, terminal=False, guard_id="wall-high"
    )
    g_stop = phx.solver.HybridGuardPlan(
        stop_guard, direction=-1, priority=2, terminal=True, guard_id="stop-floor"
    )
    e_low = phx.solver.HybridEventPlan(
        g_low, low_prio_reset, drift, drift, dense_diagnostics=True, plan_id="e-low"
    )
    e_high = phx.solver.HybridEventPlan(
        g_high, high_prio_reset, drift, drift, dense_diagnostics=True, plan_id="e-high"
    )
    e_stop = phx.solver.HybridEventPlan(
        g_stop, stop_reset, drift, drift, dense_diagnostics=True, plan_id="e-stop"
    )
    schedule = phx.solver.HybridSchedulePlan(
        (
            phx.solver.ScheduledHybridGuard(g_low, event=e_low),
            phx.solver.ScheduledHybridGuard(g_high, event=e_high),
            phx.solver.ScheduledHybridGuard(g_stop, event=e_stop),
        ),
        maximum_events=4,
    )
    problem = phx.solver.JumpDifferentialProblem(
        phx.solver.DifferentialProblem(
            drift, jnp.asarray([0.2, 1.0], dtype=jnp.float64), t0=0.0, t1=3.0
        ),
        jumps,
    )
    # Wall hit at t1 = 0.8 (v: 1 -> -0.5 via high_prio index 1), floor hit at t2 = 1.8.
    save_times = jnp.asarray([0.0, 0.5, 1.0, 1.8, 2.5, 3.0])
    sol = phx.solver.solve_jump_differential(
        problem,
        realization,
        save_times=save_times,
        hybrid_schedule=schedule,
        solver=phx.solver.Tsit5(),
        stepsize_controller=phx.solver.PIDController(rtol=1e-9, atol=1e-11),
    )

    assert sol.deterministic_events is not None
    det = sol.deterministic_events
    assert bool(sol.successful)
    assert bool(sol.terminal)
    assert not bool(sol.completed)
    assert int(sol.temporal_status) == int(phx.solver.TemporalStatus.EVENT_OCCURRED)
    assert int(det.event_count) == 2
    assert int(det.event_indices[0]) == 1
    assert int(det.event_indices[1]) == 2
    assert jnp.allclose(det.event_times[:2], jnp.asarray([0.8, 1.8]), atol=1e-9)
    # Saltation matrix at bounce: S = diag(-0.5, -0.5), log|det S| = log(0.25), sign = +1.
    assert bool(det.tape.saltation_valid[0])
    assert bool(det.tape.log_jacobian_valid[0])
    assert jnp.allclose(det.tape.log_abs_determinants[0], jnp.log(0.25), atol=1e-9)
    assert jnp.allclose(det.tape.determinant_signs[0], 1.0)
    # Post-terminal states are frozen and marked invalid beyond t_terminal = 1.8.
    assert jnp.array_equal(sol.valid, jnp.asarray([True, True, True, True, False, False]))
    assert jnp.allclose(sol.states[4:], jnp.asarray([0.5, -0.5]), atol=1e-8)

    # Exhausting schedule event capacity reports EVENT_CAPACITY_EXCEEDED explicitly.
    tight_schedule = phx.solver.HybridSchedulePlan(
        (
            phx.solver.ScheduledHybridGuard(g_high, event=e_high),
            phx.solver.ScheduledHybridGuard(g_stop, event=e_stop),
        ),
        maximum_events=1,
    )
    overflow = phx.solver.solve_jump_differential(
        problem,
        realization,
        save_times=jnp.asarray([0.0, 3.0]),
        hybrid_schedule=tight_schedule,
    )
    assert overflow.deterministic_events is not None
    assert not bool(overflow.successful)
    assert bool(overflow.deterministic_events.capacity_exceeded)
    assert int(overflow.temporal_status) == int(
        phx.solver.TemporalStatus.EVENT_CAPACITY_EXCEEDED
    )


def test_single_pass_hybrid_saltation_and_jump_time_differentiability() -> None:
    def drift(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return jnp.asarray([state[1], 0.0], dtype=state.dtype)

    def wall_guard(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return state[0] - 1.0

    def bounce_reset(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return jnp.asarray([state[0], -0.5 * state[1]], dtype=state.dtype)

    zero_jumps = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([0.0]),
        lambda state, channel, mark, args: state,
        state_shape=(2,),
        num_channels=1,
        process_id="saltation-ad-zero-jump",
    )
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(51),
        1,
        support=(0.0, 2.0),
        max_events_per_channel=2,
        sample_shape=(),
        process_id=zero_jumps.process_id,
    )
    guard_plan = phx.solver.HybridGuardPlan(
        wall_guard, direction=1, priority=0, terminal=False, guard_id="ad-wall"
    )
    event_plan = phx.solver.HybridEventPlan(
        guard_plan,
        bounce_reset,
        drift,
        drift,
        dense_diagnostics=True,
        plan_id="ad-bounce",
    )
    schedule = phx.solver.HybridSchedulePlan(
        (phx.solver.ScheduledHybridGuard(guard_plan, event=event_plan),),
        maximum_events=4,
    )

    def final_position(
        s0: jax.Array, adjoint: phx.solver.AbstractTemporalAdjoint
    ) -> jax.Array:
        problem = phx.solver.JumpDifferentialProblem(
            phx.solver.DifferentialProblem(drift, s0, t0=0.0, t1=2.0),
            zero_jumps,
        )
        sol = phx.solver.solve_jump_differential(
            problem,
            realization,
            save_times=jnp.asarray([0.0, 2.0]),
            hybrid_schedule=schedule,
            adjoint=adjoint,
        )
        return sol.states[-1, 0]

    # Exact closed form: x(T) = 1 - 0.5*v0*T + 0.5*(1 - x0) -> grad = [-0.5, -T/2] = [-0.5, -1.0].
    s0 = jnp.asarray([0.2, 1.0], dtype=jnp.float64)
    expected_grad = jnp.asarray([-0.5, -1.0], dtype=jnp.float64)
    rev_grad = jax.grad(lambda x: final_position(x, phx.solver.OnlineBinomialAdjoint()))(
        s0
    )
    _, jvp_x = jax.jvp(
        lambda x: final_position(x, phx.solver.ForwardModeAdjoint()),
        (s0,),
        (jnp.asarray([1.0, 0.0], dtype=jnp.float64),),
    )
    _, jvp_v = jax.jvp(
        lambda x: final_position(x, phx.solver.ForwardModeAdjoint()),
        (s0,),
        (jnp.asarray([0.0, 1.0], dtype=jnp.float64),),
    )
    assert jnp.allclose(rev_grad, expected_grad, atol=1e-8)
    assert jnp.allclose(jnp.asarray([jvp_x, jvp_v]), expected_grad, atol=1e-8)

    # Exact IFT derivative of stochastic jump clock time: t_jump = E0 / rate -> dt/drate = -E0 / rate^2.
    rate_realization = phx.stochastic.PoissonClockRealization(
        jr.key(52),
        1,
        support=(0.0, 2.0),
        max_events_per_channel=4,
        sample_shape=(),
        process_id="jump-ift-ad",
    )

    def first_jump_time(rate_val: jax.Array) -> jax.Array:
        jp = phx.stochastic.JumpProcess(
            lambda time, state, args: jnp.asarray([rate_val]),
            lambda state, channel, mark, args: (
                state + jnp.asarray([1.0], dtype=state.dtype)
            ),
            state_shape=(1,),
            num_channels=1,
            process_id="jump-ift-ad",
        )
        diff = phx.solver.DifferentialProblem(
            lambda time, state, args: jnp.zeros_like(state),
            jnp.asarray([0.0], dtype=jnp.float64),
            t0=0.0,
            t1=2.0,
        )
        sol = phx.solver.solve_jump_differential(
            phx.solver.JumpDifferentialProblem(diff, jp),
            rate_realization,
            save_times=jnp.asarray([0.0, 2.0]),
            adjoint=phx.solver.OnlineBinomialAdjoint(),
        )
        return sol.events.times[0]

    r0 = jnp.asarray(2.0, dtype=jnp.float64)
    thr0 = rate_realization.thresholds[0, 0]
    assert jnp.allclose(first_jump_time(r0), thr0 / r0, atol=1e-10)
    assert jnp.allclose(jax.grad(first_jump_time)(r0), -thr0 / (r0**2), atol=1e-10)


def test_single_pass_hybrid_jit_vmap_and_failure_statuses() -> None:
    jumps = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([args[0]]),
        lambda state, channel, mark, args: state + jnp.asarray([1.0], dtype=state.dtype),
        state_shape=(1,),
        num_channels=1,
        process_id="jit-vmap-hybrid",
    )
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(61),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=8,
        sample_shape=(),
        process_id=jumps.process_id,
    )

    def run_one(rate_and_y0: jax.Array) -> tuple[jax.Array, jax.Array]:
        rate = rate_and_y0[0]
        y0 = rate_and_y0[1:2]
        diff = phx.solver.DifferentialProblem(
            lambda time, state, args: 0.25 * state,
            y0,
            t0=0.0,
            t1=1.0,
            args=(rate,),
        )
        sol = phx.solver.solve_jump_differential(
            phx.solver.JumpDifferentialProblem(diff, jumps),
            realization,
            save_times=jnp.asarray([0.0, 1.0]),
            dt0=jnp.asarray(0.1, dtype=jnp.float64),
        )
        return sol.states[-1, 0], sol.events.counts

    batch_params = jnp.asarray([[0.0, 1.0], [1.5, 2.0], [4.0, 0.5]], dtype=jnp.float64)
    batched_y, batched_n = jax.jit(jax.vmap(run_one))(batch_params)
    for idx in range(batch_params.shape[0]):
        ref_y, ref_n = run_one(batch_params[idx])
        assert jnp.allclose(batched_y[idx], ref_y, atol=1e-12)
        assert int(batched_n[idx]) == int(ref_n)

    # Explicit failure status: invalid negative intensity.
    bad_rate_diff = phx.solver.DifferentialProblem(
        lambda time, state, args: jnp.zeros_like(state),
        jnp.asarray([0.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        args=(jnp.asarray(-1.0, dtype=jnp.float64),),
    )
    bad_rate_sol = phx.solver.solve_jump_differential(
        phx.solver.JumpDifferentialProblem(bad_rate_diff, jumps),
        realization,
        save_times=jnp.asarray([0.0, 1.0]),
    )
    assert not bool(bad_rate_sol.successful)
    assert int(bad_rate_sol.events.status) == int(phx.stochastic.JUMP_INVALID_INTENSITY)
    assert int(bad_rate_sol.temporal_status) == int(
        phx.solver.TemporalStatus.NONFINITE_STATE
    )

    # Explicit failure status: jump capacity exhaustion.
    high_rate_diff = phx.solver.DifferentialProblem(
        lambda time, state, args: jnp.zeros_like(state),
        jnp.asarray([0.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        args=(jnp.asarray(50.0, dtype=jnp.float64),),
    )
    cap_sol = phx.solver.solve_jump_differential(
        phx.solver.JumpDifferentialProblem(high_rate_diff, jumps),
        realization,
        save_times=jnp.asarray([0.0, 1.0]),
        max_events=1,
    )
    assert not bool(cap_sol.successful)
    assert int(cap_sol.events.status) == int(phx.stochastic.JUMP_MAX_EVENTS)
    assert int(cap_sol.temporal_status) == int(
        phx.solver.TemporalStatus.EVENT_CAPACITY_EXCEEDED
    )

    # Explicit failure status: max_steps exceeded.
    step_sol = phx.solver.solve_jump_differential(
        phx.solver.JumpDifferentialProblem(
            phx.solver.DifferentialProblem(
                lambda time, state, args: jnp.zeros_like(state),
                jnp.asarray([0.0], dtype=jnp.float64),
                t0=0.0,
                t1=1.0,
                args=(jnp.asarray(0.0, dtype=jnp.float64),),
            ),
            jumps,
        ),
        realization,
        save_times=jnp.asarray([0.0, 1.0]),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.1,
        max_steps=2,
    )
    assert not bool(step_sol.successful)
    assert int(step_sol.events.status) == int(phx.stochastic.JUMP_SOLVER_FAILURE)
    assert int(step_sol.temporal_status) == int(
        phx.solver.TemporalStatus.MAX_STEPS_REACHED
    )

    # Front-door contract errors.
    valid_prob = phx.solver.JumpDifferentialProblem(
        phx.solver.DifferentialProblem(
            lambda time, state, args: jnp.zeros_like(state),
            jnp.asarray([0.0], dtype=jnp.float64),
            t0=0.0,
            t1=1.0,
            args=(jnp.asarray(0.0, dtype=jnp.float64),),
        ),
        jumps,
    )
    with pytest.raises(ValueError, match="OnlineBinomialAdjoint"):
        phx.solver.solve_jump_differential(
            valid_prob,
            realization,
            save_times=jnp.asarray([0.0, 1.0]),
            adjoint=phx.solver.BacksolveAdjoint(),
        )
    stoch_diff = phx.solver.DifferentialProblem(
        lambda time, state, args: jnp.zeros_like(state),
        jnp.asarray([0.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        wiener_terms=(
            phx.solver.WienerTerm(
                "noise",
                lambda time, state, args: jnp.asarray([0.1], dtype=state.dtype),
                (1,),
                structure="additive",
                representation="diagonal",
            ),
        ),
        interpretation="ito",
        args=(jnp.asarray(0.0, dtype=jnp.float64),),
    )
    wiener = phx.stochastic.WienerRealization(
        jr.key(62),
        (1,),
        support=(0.0, 1.0),
        sample_shape=(),
        tolerance=1e-4,
    )
    with pytest.raises(ValueError, match="requires dt0"):
        phx.solver.solve_jump_differential(
            phx.solver.JumpDifferentialProblem(stoch_diff, jumps),
            realization,
            wiener_realization=wiener,
            save_times=jnp.asarray([0.0, 1.0]),
        )


def test_sde_deterministic_guard_uses_exact_truncated_brownian_increment() -> None:
    sigma = 0.4
    t_hit = 0.35
    reset_shift = 0.75
    zero_jumps = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([0.0]),
        lambda state, channel, mark, args: state,
        state_shape=(1,),
        num_channels=1,
        process_id="sde-det-guard-trunc",
    )
    poisson = phx.stochastic.PoissonClockRealization(
        jr.key(71),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=2,
        sample_shape=(4,),
        process_id=zero_jumps.process_id,
    )
    wiener = phx.stochastic.WienerRealization(
        jr.key(72),
        (1,),
        support=(0.0, 1.0),
        sample_shape=(4,),
        tolerance=1e-4,
    )
    const_noise = phx.solver.WienerTerm(
        "noise",
        lambda time, state, args: jnp.asarray([sigma], dtype=state.dtype),
        (1,),
        structure="additive",
        representation="diagonal",
    )
    drift = lambda time, state, args: jnp.zeros_like(state)
    guard_plan = phx.solver.HybridGuardPlan(
        lambda time, state, args: time - t_hit,
        direction=1,
        priority=0,
        terminal=False,
        guard_id="sde-time-guard",
    )
    event_plan = phx.solver.HybridEventPlan(
        guard_plan,
        lambda time, state, args: state + jnp.asarray([reset_shift], dtype=state.dtype),
        drift,
        drift,
        plan_id="sde-time-reset",
    )
    schedule = phx.solver.HybridSchedulePlan(
        (phx.solver.ScheduledHybridGuard(guard_plan, event=event_plan),),
        maximum_events=2,
    )
    w_total = wiener.increments(jnp.asarray([0.0]), jnp.asarray([1.0]))[..., 0, 0]
    w_hit = wiener.increments(jnp.asarray([0.0]), jnp.asarray([t_hit]))[..., 0, 0]
    expected_final = 1.0 + sigma * w_total + reset_shift
    expected_pre = 1.0 + sigma * w_hit

    for interpretation, solver in (
        ("ito", phx.solver.Euler()),
        ("stratonovich", phx.solver.EulerHeun()),
    ):
        diff = phx.solver.DifferentialProblem(
            drift,
            jnp.asarray([1.0], dtype=jnp.float64),
            t0=0.0,
            t1=1.0,
            wiener_terms=(const_noise,),
            interpretation=interpretation,
        )
        sol = phx.solver.solve_jump_differential(
            phx.solver.JumpDifferentialProblem(diff, zero_jumps),
            poisson,
            wiener_realization=wiener,
            hybrid_schedule=schedule,
            save_times=jnp.asarray([0.0, 0.5, 1.0]),
            solver=solver,
            stepsize_controller=phx.solver.ConstantStepSize(),
            dt0=0.1,
        )
        assert sol.deterministic_events is not None
        assert jnp.all(sol.successful)
        assert jnp.all(sol.deterministic_events.event_count == 1)
        assert jnp.allclose(
            sol.deterministic_events.tape.states_before[:, 0, 0],
            expected_pre,
            atol=1e-10,
        )
        assert jnp.allclose(sol.states[:, -1, 0], expected_final, atol=1e-10)


def test_sde_state_guard_localizes_on_the_truncated_wiener_path() -> None:
    jumps = _counting_process(rate=0.0, process_id="sde-state-guard")
    poisson = phx.stochastic.PoissonClockRealization(
        jr.key(71),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=1,
        sample_shape=(),
        process_id=jumps.process_id,
    )
    wiener = phx.stochastic.WienerRealization(
        jr.key(72), (1,), support=(0.0, 1.0), sample_shape=(), tolerance=1e-3
    )
    start = jnp.asarray([0.0], dtype=jnp.float64)
    total = wiener.increments(start, jnp.asarray([1.0]))[0, 0]
    level = 0.5 * total
    midpoint = wiener.increments(start, jnp.asarray([0.5]))[0, 0]
    assert jnp.abs(midpoint - level) > 1e-4

    def drift(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return jnp.zeros_like(state)

    guard = phx.solver.HybridGuardPlan(
        lambda time, state, args: state[0] - args,
        terminal=True,
        guard_id="wiener-state-threshold",
    )
    event = phx.solver.HybridEventPlan(
        guard,
        lambda time, state, args: 2.0 * state + 1.0,
        drift,
        drift,
        plan_id="wiener-state-reset",
    )
    schedule = phx.solver.HybridSchedulePlan(
        (phx.solver.ScheduledHybridGuard(guard, event=event),), maximum_events=1
    )
    diffusion = phx.solver.WienerTerm(
        "noise",
        lambda time, state, args: jnp.ones_like(state),
        (1,),
        structure="additive",
        representation="diagonal",
    )
    differential = phx.solver.DifferentialProblem(
        drift, start, t0=0.0, t1=1.0, args=level, wiener_terms=(diffusion,)
    )
    solution = phx.solver.solve_jump_differential(
        phx.solver.JumpDifferentialProblem(differential, jumps),
        poisson,
        wiener_realization=wiener,
        hybrid_schedule=schedule,
        save_times=jnp.asarray([0.0, 1.0]),
        solver=phx.solver.Euler(),
        dt0=1.0,
        max_steps=1,
    )

    det = solution.deterministic_events
    assert det is not None
    assert bool(solution.successful)
    assert int(solution.temporal_status) == int(phx.solver.TemporalStatus.EVENT_OCCURRED)
    assert int(det.event_count) == 1
    assert not bool(jnp.any(solution.events.valid))
    hit = det.event_times[0]
    assert 0.0 < hit < 1.0
    expected_before = wiener.increments(start, hit[None])[0, 0]
    assert jnp.allclose(
        det.event_states_before[0, 0], expected_before, atol=1e-10, rtol=0
    )
    assert jnp.allclose(expected_before, level, atol=1e-10, rtol=0)
    expected_after = 2.0 * expected_before + 1.0
    assert jnp.allclose(det.event_states_after[0, 0], expected_after, atol=1e-10, rtol=0)
    assert jnp.allclose(solution.states[-1, 0], expected_after, atol=1e-10, rtol=0)
    assert jnp.array_equal(solution.valid, jnp.asarray([True, False]))


def test_hybrid_guard_restart_preserves_wrapped_step_targets() -> None:
    jumps = _counting_process(rate=0.0, process_id="hybrid-wrapped-steps")
    poisson = phx.stochastic.PoissonClockRealization(
        jr.key(71),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=1,
        sample_shape=(),
        process_id=jumps.process_id,
    )

    def drift(time: jax.Array, state: jax.Array, args: Any) -> jax.Array:
        return jnp.full_like(state, time)

    guard = phx.solver.HybridGuardPlan(
        lambda time, state, args: time - 0.25,
        direction=1,
        guard_id="restart-before-wrapped-target",
    )
    event = phx.solver.HybridEventPlan(
        guard,
        lambda time, state, args: state + 1.0,
        drift,
        drift,
        plan_id="reset-before-wrapped-target",
    )
    schedule = phx.solver.HybridSchedulePlan(
        (phx.solver.ScheduledHybridGuard(guard, event=event),), maximum_events=1
    )
    differential = phx.solver.DifferentialProblem(
        drift, jnp.asarray([0.0]), t0=0.0, t1=1.0
    )
    controller = phx.solver.ClipStepSizeController(
        phx.solver.StepTo([0.0, 0.6, 1.0]), step_ts=[0.4]
    )
    solution = phx.solver.solve_jump_differential(
        phx.solver.JumpDifferentialProblem(differential, jumps),
        poisson,
        hybrid_schedule=schedule,
        save_times=jnp.asarray([0.0, 0.4, 1.0]),
        solver=phx.solver.Euler(),
        stepsize_controller=controller,
        max_steps=4,
    )
    assert bool(solution.completed)
    # Forward Euler on the committed grid [0, .25, .4, .6, 1], with a +1 reset.
    expected = jnp.asarray([0.0, 1.0375, 1.3575])
    assert jnp.allclose(solution.states[:, 0], expected, atol=1e-12, rtol=0)


def test_exact_jump_solvers_succeed_when_event_count_equals_max_events() -> None:
    process = _counting_process(rate=2.0, process_id="exact-cap-boundary")
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(81),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=12,
        sample_shape=(64,),
        process_id=process.process_id,
    )
    times = jnp.asarray([0.0, 0.5, 1.0])
    cap = 2

    for solver_fn in (phx.solver.solve_next_reaction, phx.solver.solve_direct_ssa):
        full = solver_fn(
            process,
            realization,
            jnp.asarray([0.0]),
            t0=0.0,
            t1=1.0,
            save_times=times,
        )
        capped = solver_fn(
            process,
            realization,
            jnp.asarray([0.0]),
            t0=0.0,
            t1=1.0,
            save_times=times,
            max_events=cap,
        )
        assert jnp.all(full.successful)
        exact_mask = full.events.counts == cap
        over_mask = full.events.counts > cap
        assert bool(jnp.any(exact_mask))
        assert bool(jnp.any(over_mask))
        assert jnp.all(capped.events.status[exact_mask] == phx.stochastic.JUMP_SUCCESS)
        assert jnp.all(capped.successful[exact_mask])
        assert jnp.all(capped.events.counts[exact_mask] == cap)
        assert jnp.allclose(capped.states[exact_mask], full.states[exact_mask])
        assert jnp.all(capped.events.status[over_mask] == phx.stochastic.JUMP_MAX_EVENTS)
        assert jnp.all(~capped.successful[over_mask])

    # Also verify exact capacity when max_events == max_events_per_channel.
    tight_realization = phx.stochastic.PoissonClockRealization(
        jr.key(81),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=cap,
        sample_shape=(64,),
        process_id=process.process_id,
    )
    for solver_fn in (phx.solver.solve_next_reaction, phx.solver.solve_direct_ssa):
        full = solver_fn(
            process,
            realization,
            jnp.asarray([0.0]),
            t0=0.0,
            t1=1.0,
            save_times=times,
        )
        tight = solver_fn(
            process,
            tight_realization,
            jnp.asarray([0.0]),
            t0=0.0,
            t1=1.0,
            save_times=times,
        )
        exact_mask = full.events.counts == cap
        over_mask = full.events.counts > cap
        assert jnp.all(tight.events.status[exact_mask] == phx.stochastic.JUMP_SUCCESS)
        assert jnp.all(tight.events.status[over_mask] == phx.stochastic.JUMP_MAX_EVENTS)


def test_losing_guard_root_failure_does_not_abort_earlier_clean_event() -> None:
    drift = lambda time, state, args: jnp.ones_like(state)
    zero_jumps = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([0.0]),
        lambda state, channel, mark, args: state,
        state_shape=(1,),
        num_channels=1,
        process_id="losing-root-failure",
    )
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(91),
        1,
        support=(0.0, 1.0),
        max_events_per_channel=2,
        sample_shape=(),
        process_id=zero_jumps.process_id,
    )
    early_guard = phx.solver.HybridGuardPlan(
        lambda time, state, args: state[0] - 0.25,
        direction=1,
        priority=0,
        terminal=True,
        guard_id="clean-early-guard",
    )
    late_failing_guard = phx.solver.HybridGuardPlan(
        lambda time, state, args: jnp.where(
            state[0] < 0.65,
            -1.0,
            jnp.where(state[0] < 0.85, jnp.nan, 1.0),
        ),
        direction=1,
        priority=5,
        terminal=False,
        guard_id="late-nan-guard",
    )
    early_event = phx.solver.HybridEventPlan(
        early_guard,
        lambda time, state, args: state,
        drift,
        drift,
        plan_id="clean-early-event",
    )
    late_event = phx.solver.HybridEventPlan(
        late_failing_guard,
        lambda time, state, args: state,
        drift,
        drift,
        plan_id="late-nan-event",
    )
    problem = phx.solver.JumpDifferentialProblem(
        phx.solver.DifferentialProblem(
            drift, jnp.asarray([0.0], dtype=jnp.float64), t0=0.0, t1=1.0
        ),
        zero_jumps,
    )
    schedule = phx.solver.HybridSchedulePlan(
        (
            phx.solver.ScheduledHybridGuard(early_guard, event=early_event),
            phx.solver.ScheduledHybridGuard(late_failing_guard, event=late_event),
        ),
        maximum_events=2,
    )
    sol = phx.solver.solve_jump_differential(
        problem,
        realization,
        save_times=jnp.asarray([0.0, 0.25, 1.0]),
        hybrid_schedule=schedule,
        solver=phx.solver.Tsit5(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=1.0,
    )
    assert sol.deterministic_events is not None
    assert bool(sol.successful)
    assert bool(sol.terminal)
    assert int(sol.temporal_status) == int(phx.solver.TemporalStatus.EVENT_OCCURRED)
    assert int(sol.deterministic_events.event_count) == 1
    assert int(sol.deterministic_events.event_indices[0]) == 0
    assert jnp.allclose(sol.deterministic_events.event_times[0], 0.25, atol=1e-10)

    # An unlocalized failure strictly BEFORE the clean guard must still report EVENT_ROOT_FAILED.
    earlier_failing_guard = phx.solver.HybridGuardPlan(
        lambda time, state, args: jnp.where(
            state[0] < 0.05,
            -1.0,
            jnp.where(state[0] < 0.15, jnp.nan, 1.0),
        ),
        direction=1,
        priority=0,
        terminal=False,
        guard_id="earlier-nan-guard",
    )
    earlier_failing_event = phx.solver.HybridEventPlan(
        earlier_failing_guard,
        lambda time, state, args: state,
        drift,
        drift,
        plan_id="earlier-nan-event",
    )
    failing_schedule = phx.solver.HybridSchedulePlan(
        (
            phx.solver.ScheduledHybridGuard(early_guard, event=early_event),
            phx.solver.ScheduledHybridGuard(
                earlier_failing_guard, event=earlier_failing_event
            ),
        ),
        maximum_events=2,
    )
    failed_sol = phx.solver.solve_jump_differential(
        problem,
        realization,
        save_times=jnp.asarray([0.0, 1.0]),
        hybrid_schedule=failing_schedule,
        solver=phx.solver.Tsit5(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=1.0,
    )
    assert not bool(failed_sol.successful)
    assert int(failed_sol.temporal_status) == int(
        phx.solver.TemporalStatus.EVENT_ROOT_FAILED
    )


def test_hybrid_many_saves_o1_amortized_reverse_and_forward_ad() -> None:
    jumps = phx.stochastic.JumpProcess(
        lambda time, state, args: jnp.asarray([1.5]),
        lambda state, channel, mark, args: 0.9 * state,
        state_shape=(1,),
        num_channels=1,
        process_id="many-saves-o1-ad",
    )
    realization = phx.stochastic.PoissonClockRealization(
        jr.key(95),
        1,
        support=(0.0, 2.0),
        max_events_per_channel=16,
        sample_shape=(),
        process_id=jumps.process_id,
    )
    save_times = jnp.linspace(0.0, 2.0, 500)

    def objective(
        y0: jax.Array, adjoint: phx.solver.AbstractTemporalAdjoint
    ) -> jax.Array:
        diff = phx.solver.DifferentialProblem(
            lambda time, state, args: -0.3 * state,
            y0,
            t0=0.0,
            t1=2.0,
        )
        sol = phx.solver.solve_jump_differential(
            phx.solver.JumpDifferentialProblem(diff, jumps),
            realization,
            save_times=save_times,
            solver=phx.solver.Tsit5(),
            stepsize_controller=phx.solver.ConstantStepSize(),
            dt0=0.02,
            adjoint=adjoint,
        )
        return jnp.sum(sol.states)

    y0 = jnp.asarray([1.25], dtype=jnp.float64)
    val = objective(y0, phx.solver.OnlineBinomialAdjoint())
    rev_grad = jax.jit(
        jax.grad(lambda x: objective(x, phx.solver.OnlineBinomialAdjoint()))
    )(y0)
    primal_fwd, jvp_val = jax.jvp(
        lambda x: objective(x, phx.solver.ForwardModeAdjoint()),
        (y0,),
        (jnp.asarray([1.0], dtype=jnp.float64),),
    )
    # Linear dynamics + linear jump multiplier => objective(y0) is linear in y0.
    expected_grad = val / y0[0]
    assert jnp.allclose(primal_fwd, val, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(rev_grad[0], expected_grad, rtol=1e-10, atol=1e-10)
    assert jnp.allclose(jvp_val, expected_grad, rtol=1e-10, atol=1e-10)

    # Also verify grad(vmap(...)) across a batch of initial states.
    batch_y0 = jnp.asarray([[0.8], [1.25], [2.1]], dtype=jnp.float64)
    batched_grad = jax.jit(
        jax.grad(
            lambda ys: jnp.sum(
                jax.vmap(lambda x: objective(x, phx.solver.OnlineBinomialAdjoint()))(ys)
            )
        )
    )(batch_y0)
    assert jnp.allclose(batched_grad[:, 0], expected_grad, rtol=1e-10, atol=1e-10)
