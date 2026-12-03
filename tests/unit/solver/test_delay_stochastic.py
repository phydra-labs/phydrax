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


def _problem(
    *,
    drift: Any = None,
    diffusion: Any = None,
    t1: Any = 0.2,
    delay: Any = 0.5,
    interpretation: Any = "ito",
    structure: Any = "general",
    basis_id: Any = "delay-basis",
) -> Any:
    if drift is None:
        drift = lambda time, state, memory, args: 2.0 * memory[0]
    if diffusion is None:
        diffusion = lambda time, state, memory, args: 3.0 * jnp.ones(state.shape + (1,))
    return phx.solver.DelayDifferentialProblem(
        drift,
        lambda time, args: jnp.ones((1,)),
        (phx.solver.ConstantDelay("past", delay),),
        t0=0.0,
        t1=t1,
        wiener_terms=(
            phx.solver.DelayWienerTerm(
                "driver",
                diffusion,
                (1,),
                structure=structure,
                basis_id=basis_id,
            ),
        ),
        interpretation=interpretation,
        problem_id="stochastic-delay-test",
    )


def _realization(
    problem: Any,
    seed: Any = 0,
    *,
    support: Any = (0.0, 1.0),
    sample_shape: Any = (),
    tolerance: Any = 1e-4,
    levy_area: Any = "brownian",
    noise_shape: Any = None,
    noise_id: Any = "use-problem",
) -> Any:
    resolved_noise_id = problem.noise_id if noise_id == "use-problem" else noise_id
    return phx.stochastic.WienerRealization(
        jr.key(seed),
        problem.noise_shape if noise_shape is None else noise_shape,
        support=support,
        sample_shape=sample_shape,
        tolerance=tolerance,
        levy_area=levy_area,
        noise_id=resolved_noise_id,
    )


def test_ito_euler_maruyama_matches_manufactured_one_step_and_provenance() -> None:
    problem = _problem(structure="additive")
    realization = _realization(problem, 3)
    increment = realization.increments(jnp.asarray(0.0), jnp.asarray(0.2))[0]

    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=realization,
        solver=phx.solver.Euler(),
        dt0=0.2,
        dense=True,
    )

    assert jnp.allclose(solution.states[0, 0], 1.0 + 0.4 + 3.0 * increment)
    assert solution.realization is realization
    assert solution.metadata["backend"] == "backend:native"
    assert solution.solver_id == "solver:native:Euler"
    assert solution.metadata["noise_id"] == problem.noise_id
    assert solution.metadata["basis_ids"] == ("delay-basis",)
    assert solution.metadata["wiener_term_slices"]["driver"] == (0, 1)
    assert solution.metadata["levy_area"] == "brownian"
    assert solution.metadata["noise_structures"] == ("additive",)
    assert solution.stats["controller_mode"] == "fixed"
    assert solution.stats["continuous_extension"] == "euler-maruyama-wiener-path"
    assert solution.has_dense_interpolation


def test_stochastic_delay_preserves_selected_levy_area_path() -> None:
    problem = _problem(structure="additive")
    realization = _realization(
        problem,
        4,
        levy_area="space_time_time",
    )
    first = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=realization,
        dt0=0.2,
    )
    replay = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=realization,
        dt0=0.2,
    )

    assert first.realization is realization
    assert first.metadata["levy_area"] == "space_time_time"
    assert jnp.array_equal(first.states, replay.states)


def test_stratonovich_euler_heun_matches_manufactured_one_step() -> None:
    sigma = 0.7
    problem = _problem(
        drift=lambda time, state, memory, args: 0.4 * memory["past"],
        diffusion=lambda time, state, memory, args: sigma * state[..., None],
        interpretation="stratonovich",
    )
    realization = _realization(problem, 5)
    increment = realization.increments(jnp.asarray(0.0), jnp.asarray(0.2))[0]
    predictor = 1.0 + sigma * increment
    expected = 1.0 + 0.4 * 0.2 + 0.5 * (sigma + sigma * predictor) * increment

    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=realization,
        solver=phx.solver.EulerHeun(),
        dt0=0.2,
    )

    assert jnp.allclose(solution.states[0, 0], expected)
    assert solution.metadata["interpretation"] == "stratonovich"
    assert solution.stats["continuous_extension"] == "euler-heun-wiener-path"


def test_dense_history_uses_the_same_wiener_path_inside_an_accepted_step() -> None:
    problem = _problem(t1=0.4, structure="additive")
    realization = _realization(problem, 7, support=(0.0, 0.4))
    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.4]),
        realization=realization,
        dt0=0.2,
        dense=True,
    )
    assert solution.interpolation is not None
    query = jnp.asarray([0.03, 0.13, 0.19])
    increments = realization.increments(jnp.zeros_like(query), query)[..., 0]
    expected = 1.0 + 2.0 * query + 3.0 * increments

    assert jnp.allclose(solution.evaluate(query)[..., 0], expected)
    history = solution.interpolation.history.computed_history
    assert int(history.size) == int(solution.stats["num_accepted_steps"])


def test_batched_stochastic_rolling_history_replays_full_path_solution() -> None:
    problem = _problem(t1=0.8, delay=0.2, structure="additive")
    realization = _realization(
        problem,
        8,
        support=(0.0, 0.8),
        sample_shape=(2,),
    )
    common: dict[str, Any] = {
        "save_times": jnp.linspace(0.0, 0.8, 9),
        "realization": realization,
        "solver": phx.solver.Euler(),
        "dt0": 0.05,
        "dense": True,
    }
    full = phx.solver.solve_delay(problem, max_steps=32, **common)
    rolling = phx.solver.solve_delay(
        problem,
        history_mode="rolling",
        max_steps=None,
        **common,
    )
    query = jnp.asarray([0.65, 0.8])

    assert jnp.array_equal(rolling.states, full.states)
    assert jnp.array_equal(rolling.evaluate(query), full.evaluate(query))
    assert rolling.stats["retained_history_interval"].shape == (2, 2)
    assert jnp.all(rolling.stats["num_history_evictions"] > 0)
    assert int(rolling.stats["active_history_bytes"]) > 0
    with pytest.raises(eqx.EquinoxRuntimeError, match="every solution interval"):
        rolling.evaluate(jnp.asarray([0.1]))


def test_delayed_diffusion_reads_the_path_consistent_accepted_history() -> None:
    delay = 0.08
    problem = _problem(
        drift=lambda time, state, memory, args: jnp.zeros_like(state),
        diffusion=lambda time, state, memory, args: memory["past"][..., None],
        t1=0.15,
        delay=delay,
    )
    realization = _realization(problem, 9, tolerance=1e-5)
    grid = jnp.asarray([0.0, 0.05, 0.1, 0.15])
    increments = realization.increments(grid[:-1], grid[1:])[..., 0]
    delayed_time = grid[2] - delay
    delayed_increment = realization.increments(
        jnp.asarray(0.0),
        delayed_time,
    )[0]
    expected = (
        1.0 + increments[0] + increments[1] + (1.0 + delayed_increment) * increments[2]
    )

    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.15]),
        realization=realization,
        dt0=0.05,
        initial_discontinuities=jnp.asarray([]),
    )

    assert jnp.allclose(solution.states[0, 0], expected)


def test_realization_replay_antithetic_sign_and_prefixes_are_preserved() -> None:
    problem = _problem(structure="additive")
    realization = _realization(problem, 11)
    first = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=realization,
        dt0=0.2,
    )
    replay = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=realization,
        dt0=0.2,
    )
    changed = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=_realization(problem, 12),
        dt0=0.2,
    )
    assert jnp.array_equal(first.states, replay.states)
    assert not jnp.array_equal(first.states, changed.states)

    antithetic = phx.stochastic.WienerRealization.antithetic(
        jr.key(13),
        problem.noise_shape,
        support=(0.0, 1.0),
        num_pairs=1,
        tolerance=1e-4,
        noise_id=problem.noise_id,
    )
    paired = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=antithetic,
        dt0=0.2,
    )
    assert jnp.allclose(jnp.sum(paired.states[:, 0, 0]), 2.0 * (1.0 + 0.4))

    small_realization = _realization(problem, 17, sample_shape=(2,))
    large_realization = _realization(problem, 17, sample_shape=(4,))
    small = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=small_realization,
        dt0=0.2,
    )
    large = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=large_realization,
        dt0=0.2,
    )
    assert jnp.array_equal(small.states, large.states[:2])


def test_stochastic_delay_preserves_realization_sample_and_state_shapes() -> None:
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: jnp.zeros_like(state),
        lambda time, args: jnp.ones((2, 2)),
        (phx.solver.ConstantDelay("past", 0.5),),
        t0=0.0,
        t1=0.2,
        wiener_terms=(
            phx.solver.DelayWienerTerm(
                "driver",
                lambda time, state, memory, args: jnp.ones(state.shape + (1,)),
                (1,),
                structure="additive",
                basis_id="matrix-basis",
            ),
        ),
    )
    realization = _realization(problem, 19, sample_shape=(2, 3))
    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.1, 0.2]),
        realization=realization,
        dt0=0.1,
        dense=True,
    )

    assert solution.sample_shape == (2, 3)
    assert solution.state_shape == (2, 2)
    assert solution.states.shape == (2, 3, 2, 2, 2)
    assert solution.valid.shape == (2, 3, 2)
    query = jnp.asarray([[0.05, 0.15]])
    dense = solution.evaluate(query)
    assert dense.shape == (2, 3, 1, 2, 2, 2)
    assert jnp.allclose(dense[..., 0, 0], dense[..., 1, 1])


def test_stochastic_delay_is_jittable_vectorizable_and_differentiable() -> None:
    template = _problem(structure="additive")
    realization = _realization(template, 23)
    increment = realization.increments(jnp.asarray(0.0), jnp.asarray(0.2))[0]

    def terminal(rate: Any) -> Any:
        problem = _problem(
            drift=lambda time, state, memory, args: rate * memory[0],
            diffusion=lambda time, state, memory, args: jnp.ones(state.shape + (1,)),
            structure="additive",
        )
        return phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.2]),
            realization=realization,
            dt0=0.2,
            max_steps=8,
        ).states[0, 0]

    rate = jnp.asarray(0.6)
    expected = 1.0 + 0.2 * rate + increment
    assert jnp.allclose(jax.jit(terminal)(rate), expected)
    assert jnp.allclose(jax.grad(terminal)(rate), 0.2)
    rates = jnp.asarray([0.2, 0.6, 0.9])
    expected_batch = 1.0 + 0.2 * rates + increment
    assert jnp.allclose(jax.vmap(terminal)(rates), expected_batch)


def test_adaptive_stochastic_delay_policy_integrates_single_and_batched_paths() -> None:
    problem = _problem(
        drift=lambda time, state, memory, args: 0.25 * memory["past"],
        diffusion=lambda time, state, memory, args: 0.3 * state[..., None],
        t1=0.6,
        delay=0.2,
    )
    policy = phx.solver.AdaptiveStochasticDelayPolicy(1e-2, 1e-3, 1e-3, 0.1, 256, 128)
    realization = _realization(problem, 51, support=(0.0, 0.6), tolerance=1e-4)
    times = jnp.linspace(0.0, 0.6, 7)

    solution = phx.solver.solve_delay(
        problem,
        save_times=times,
        realization=realization,
        solver=phx.solver.Euler(),
        stepsize_controller=policy,
        dt0=0.1,
        dense=True,
    )
    assert bool(solution.successful)
    assert solution.backend_result == phx.solver.TemporalStatus.SUCCESS
    assert solution.stats["controller_mode"] == "adaptive-stochastic-step-doubling"
    evidence = solution.stats["stochastic_controller_evidence"]
    assert isinstance(evidence, phx.solver.StochasticDelayControllerEvidence)
    assert int(evidence.accepted_count) > 0
    assert not bool(evidence.capacity_exceeded)
    assert solution.has_dense_interpolation
    assert jnp.all(jnp.isfinite(solution.evaluate(jnp.asarray([0.13, 0.37, 0.55]))))

    # Batched adaptive SDDE paths
    batched_real = _realization(
        problem, 52, support=(0.0, 0.6), sample_shape=(3,), tolerance=1e-4
    )
    batched_sol = phx.solver.solve_delay(
        problem,
        save_times=times,
        realization=batched_real,
        solver=phx.solver.Euler(),
        stepsize_controller=policy,
        dt0=0.1,
        dense=True,
    )
    assert batched_sol.states.shape == (3, 7, 1)
    assert jnp.all(batched_sol.valid)
    assert jnp.all(batched_sol.backend_result == phx.solver.TemporalStatus.SUCCESS)


def test_adaptive_stochastic_delay_rejects_event() -> None:
    problem = _problem(t1=0.5, structure="additive")
    event = phx.solver.DifferentialEventCondition(
        lambda t, y, args: t - 0.25, terminal=True
    )
    policy = phx.solver.AdaptiveStochasticDelayPolicy(1e-2, 1e-3, 1e-3, 0.125, 8, 8)

    with pytest.raises(ValueError, match="AdaptiveStochasticDelayPolicy.*events"):
        phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.25, 0.5]),
            realization=_realization(problem),
            stepsize_controller=policy,
            dt0=0.125,
            event=event,
            max_steps=8,
            max_discontinuities=8,
        )


def test_stochastic_delay_rejects_wrong_interpretation_solver_and_controller() -> None:
    ito = _problem()
    ito_realization = _realization(ito)
    with pytest.raises(ValueError, match="Itô"):
        phx.solver.solve_delay(
            ito,
            save_times=jnp.asarray([0.2]),
            realization=ito_realization,
            solver=phx.solver.EulerHeun(),
            dt0=0.2,
        )
    with pytest.raises(ValueError, match="stochastic delay"):
        phx.solver.solve_delay(
            ito,
            save_times=jnp.asarray([0.2]),
            realization=ito_realization,
            solver=phx.solver.Tsit5(),
            dt0=0.2,
        )

    stratonovich = _problem(interpretation="stratonovich")
    with pytest.raises(ValueError, match="Stratonovich"):
        phx.solver.solve_delay(
            stratonovich,
            save_times=jnp.asarray([0.2]),
            realization=_realization(stratonovich),
            solver=phx.solver.Euler(),
            dt0=0.2,
        )
    with pytest.raises(ValueError, match="AdaptiveStochasticDelayPolicy"):
        phx.solver.solve_delay(
            ito,
            save_times=jnp.asarray([0.2]),
            realization=ito_realization,
            stepsize_controller=phx.solver.PIDController(rtol=1e-3, atol=1e-5),
            dt0=0.2,
        )


@pytest.mark.parametrize("route", ["whole", "segmented", "jump"])
def test_stochastic_delay_rejects_solver_without_certified_history(route: str) -> None:
    problem = _problem(
        diffusion=lambda time, state, memory, args: state[..., None],
        structure="commutative",
        t1=0.25,
        delay=0.125,
    )
    options: dict[str, Any] = {
        "save_times": jnp.asarray([0.25]),
        "realization": _realization(problem),
        "solver": phx.solver.ItoMilstein(),
        "dt0": 0.125,
        "max_discontinuities": 8,
    }

    with pytest.raises(ValueError, match="ItoMilstein.*certified stochastic delay"):
        if route == "whole":
            phx.solver.solve_delay(problem, max_steps=4, **options)
        elif route == "segmented":
            phx.solver.solve_delay_segmented(
                problem, max_steps_per_segment=2, max_segments=2, **options
            )
        else:
            jump_problem = phx.solver.JumpDelayProblem(
                problem,
                lambda time, state, memory, channel, mark, args: state + mark,
                mark_shape=(1,),
            )
            schedule = phx.stochastic.JumpEventBatch(
                jnp.asarray([0.125]),
                jnp.asarray([0], dtype=jnp.int32),
                jnp.asarray([[1.0]]),
                jnp.asarray([True], dtype=jnp.bool_),
                jnp.asarray(0, dtype=jnp.int32),
                mark_shape=(1,),
            )
            phx.solver.solve_jump_delay(jump_problem, schedule, max_steps=4, **options)


def test_stochastic_delay_requires_realization_and_step_and_accepts_advanced_delays() -> (
    None
):
    problem = _problem()
    with pytest.raises(ValueError, match="WienerRealization"):
        phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.2]),
            dt0=0.2,
        )
    with pytest.raises(ValueError, match="require dt0"):
        phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.2]),
            realization=_realization(problem),
        )

    advanced_terms = (
        phx.solver.StateDependentDelay(
            "state",
            lambda time, state, args: jnp.asarray(0.15),
            minimum_delay=0.1,
            maximum_delay=0.2,
        ),
        phx.solver.DistributedDelay(
            "distributed",
            lambda time, lag, state, args: jnp.asarray(1.0),
            (0.1, 0.2),
        ),
    )
    for term in advanced_terms:
        advanced = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args, name=term.name: memory[name],
            lambda time, args: jnp.ones((1,)),
            (term,),
            t0=0.0,
            t1=0.2,
            wiener_terms=(
                phx.solver.DelayWienerTerm(
                    "driver",
                    lambda time, state, memory, args: jnp.ones((1, 1)),
                    (1,),
                    structure="additive",
                    basis_id="delay-basis",
                ),
            ),
        )
        solution = phx.solver.solve_delay(
            advanced,
            save_times=jnp.asarray([0.2]),
            realization=_realization(advanced),
            dt0=0.05,
        )
        assert bool(solution.successful)
        assert jnp.all(jnp.isfinite(solution.states))


def test_stochastic_state_dependent_and_distributed_delays_replay_all_history_modes() -> (
    None
):
    state_delay = phx.solver.StateDependentDelay(
        "past",
        lambda time, state, args: jnp.asarray(0.2),
        minimum_delay=0.2,
        maximum_delay=0.2,
    )
    distributed_delay = phx.solver.DistributedDelay(
        "spread",
        lambda time, lag, state, args: jnp.asarray(1.0),
        (0.15, 0.25),
    )
    noise = phx.solver.DelayWienerTerm(
        "driver",
        lambda time, state, memory, args: (0.2 * memory["past"] + 0.1 * memory["spread"])[
            ..., None
        ],
        (1,),
        structure="general",
        basis_id="advanced-delay-basis",
    )
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: 0.1 * memory["spread"],
        lambda time, args: jnp.ones((1,)),
        (state_delay, distributed_delay),
        t0=0.0,
        t1=0.6,
        wiener_terms=(noise,),
    )
    realization = _realization(
        problem,
        4,
        support=(0.0, 0.6),
        tolerance=1e-5,
    )
    common: dict[str, Any] = {
        "save_times": jnp.linspace(0.0, 0.6, 7),
        "realization": realization,
        "dt0": 0.025,
        "dense": True,
    }
    full = phx.solver.solve_delay(problem, max_steps=128, **common)
    rolling = phx.solver.solve_delay(
        problem,
        history_mode="rolling",
        max_steps=None,
        **common,
    )
    segmented = phx.solver.solve_delay_segmented(
        problem,
        max_steps_per_segment=7,
        **common,
    )
    query = jnp.asarray([0.41, 0.53, 0.6])

    assert jnp.array_equal(rolling.states, full.states)
    assert jnp.array_equal(segmented.states, full.states)
    assert jnp.array_equal(rolling.evaluate(query), full.evaluate(query))
    assert jnp.array_equal(segmented.evaluate(query), full.evaluate(query))
    assert full.stats["state_dependent_tracking"] == "first-order-pathwise-untracked"
    assert segmented.stats["state_dependent_tracking"] == "first-order-pathwise-untracked"
    quadrature = full.metadata["distributed_delay_quadrature"]
    assert quadrature[0]["name"] == "spread"
    assert int(rolling.stats["history_capacity"]) > int(
        rolling.stats["history_max_occupancy"]
    )


def test_stochastic_delay_rejects_wrong_noise_basis_support_and_capability() -> None:
    problem = _problem()
    solve = lambda realization, **kwargs: phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.2]),
        realization=realization,
        dt0=0.2,
        **kwargs,
    )
    with pytest.raises(ValueError, match="noise_shape"):
        solve(_realization(problem, noise_shape=(2,)))
    with pytest.raises(ValueError, match="noise_id"):
        solve(_realization(problem, noise_id="wrong-basis"))
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="support"):
        solve(_realization(problem, support=(0.0, 0.1)))
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="tolerance"):
        phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.2]),
            realization=_realization(problem, tolerance=0.2),
            dt0=0.2,
        )
    with pytest.raises(
        (ValueError, eqx.EquinoxRuntimeError),
        match="causal delay step bound",
    ):
        phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.2]),
            realization=_realization(problem),
            dt0=0.6,
        )


def test_coupled_fine_step_reduces_strong_error_on_the_same_global_paths() -> None:
    problem = _problem(
        drift=lambda time, state, memory, args: 0.3 * memory[0],
        diffusion=lambda time, state, memory, args: 0.5 * state[..., None],
        t1=0.8,
        delay=0.2,
    )
    realization = _realization(
        problem,
        31,
        sample_shape=(32,),
        support=(0.0, 0.8),
        tolerance=1e-4,
    )

    def terminal(step: Any) -> Any:
        return phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.8]),
            realization=realization,
            dt0=step,
            max_steps=256,
        ).states[:, 0, 0]

    coarse = terminal(0.1)
    fine = terminal(0.05)
    reference = terminal(0.0125)
    coarse_error = jnp.sqrt(jnp.mean((coarse - reference) ** 2))
    fine_error = jnp.sqrt(jnp.mean((fine - reference) ** 2))

    assert fine_error < coarse_error


def test_complex_stochastic_delay_integrates_natively_pathwise() -> None:
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: jnp.conj(memory[0]),
        lambda time, args: jnp.asarray([1.0 + 0.25j]),
        (phx.solver.ConstantDelay("past", 0.5),),
        t0=0.0,
        t1=0.1,
        wiener_terms=(
            phx.solver.DelayWienerTerm(
                "driver",
                lambda time, state, memory, args: jnp.asarray([[0.2 + 0.1j]]),
                (1,),
                structure="additive",
                basis_id="complex-delay-basis",
            ),
        ),
    )
    realization = _realization(problem, seed=27, support=(0.0, 0.1))
    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.0, 0.1]),
        realization=realization,
        solver=phx.solver.Euler(),
        dt0=0.05,
        dense=True,
    )

    assert solution.states.dtype == jnp.complex128
    assert jnp.all(jnp.isfinite(solution.states))
    assert jnp.all(jnp.isfinite(solution.evaluate(jnp.asarray([0.05]))))


def test_stratonovich_quaternion_delay_diffusion_uses_physical_tangent_shape() -> None:
    geometry = phx.metrix.ScalarFirstQuaternionStateGeometry()
    base = jnp.asarray([1.0, 0.0, 0.0, 0.0])
    angular_diffusion = jnp.asarray([0.2, -0.1, 0.3])
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: jnp.zeros((3,)),
        lambda time, args: base,
        (phx.solver.ConstantDelay("past", 0.1),),
        t0=0.0,
        t1=0.2,
        wiener_terms=(
            phx.solver.DelayWienerTerm(
                "rotation",
                lambda time, state, memory, args: angular_diffusion[:, None],
                (1,),
                structure="commutative",
                basis_id="quaternion-delay-basis",
            ),
        ),
        interpretation="stratonovich",
        state_geometry=geometry,
    )
    realization = _realization(
        problem,
        seed=38,
        support=(0.0, 0.2),
        tolerance=1e-4,
    )

    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.0, 0.1, 0.2]),
        realization=realization,
        solver=phx.solver.SRKMK(geometry),
        dt0=0.1,
        dense=True,
        max_steps=8,
    )

    assert problem.state_shape == (4,)
    assert problem.tangent_shape == (3,)
    assert problem.local_shape == (3,)
    assert jnp.all(jax.vmap(geometry.contains)(solution.states))
    assert jnp.all(
        jax.vmap(geometry.contains)(solution.evaluate(jnp.asarray([0.05, 0.15])))
    )


@pytest.mark.parametrize("multiplicative", [False, True])
def test_adaptive_stochastic_delay_policy_grad_matches_jvp_and_finite_differences(
    multiplicative: bool,
) -> None:
    # multiplicative=False tests the exact err == 0.0 branch (formerly NaN under grad);
    # multiplicative=True tests nonzero adaptive step-doubling error sensitivity.
    template = _problem(t1=0.4, delay=0.2)
    realization = _realization(template, 67, support=(0.0, 0.4), tolerance=1e-4)
    policy = phx.solver.AdaptiveStochasticDelayPolicy(1e-2, 1e-3, 1e-3, 0.1, 128, 64)

    def objective(params: jax.Array) -> jax.Array:
        drift_rate, diff_scale = params
        if multiplicative:
            diffusion = lambda time, state, memory, args: diff_scale * state[..., None]
        else:
            diffusion = lambda time, state, memory, args: (
                diff_scale * jnp.ones(state.shape + (1,), dtype=state.dtype)
            )
        problem = phx.solver.DelayDifferentialProblem(
            lambda time, state, memory, args: drift_rate * memory["past"],
            lambda time, args: jnp.ones((1,), dtype=jnp.float64),
            (phx.solver.ConstantDelay("past", 0.2),),
            t0=0.0,
            t1=0.4,
            wiener_terms=(
                phx.solver.DelayWienerTerm(
                    "driver",
                    diffusion,
                    (1,),
                    structure="general" if multiplicative else "additive",
                    basis_id="delay-basis",
                ),
            ),
            problem_id="stochastic-delay-test",
        )
        sol = phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.2, 0.4], dtype=jnp.float64),
            realization=realization,
            solver=phx.solver.Euler(),
            stepsize_controller=policy,
            dt0=0.1,
        )
        return jnp.dot(sol.states[:, 0], jnp.asarray([0.3, 1.0], dtype=jnp.float64))

    params = jnp.asarray([0.35, 0.25], dtype=jnp.float64)
    grad_val = jax.grad(objective)(params)
    jvp_cols = jnp.asarray(
        [
            jax.jvp(objective, (params,), (jnp.eye(2, dtype=jnp.float64)[i],))[1]
            for i in range(2)
        ],
        dtype=jnp.float64,
    )
    eps = 1e-6
    fd_grad = jnp.asarray(
        [
            (objective(params.at[i].add(eps)) - objective(params.at[i].add(-eps)))
            / (2.0 * eps)
            for i in range(2)
        ],
        dtype=jnp.float64,
    )

    assert jnp.all(jnp.isfinite(grad_val))
    assert jnp.allclose(grad_val, jvp_cols, rtol=1e-10, atol=1e-10)
    assert jnp.allclose(grad_val, fd_grad, rtol=1e-4, atol=1e-5)
