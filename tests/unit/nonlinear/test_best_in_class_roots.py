#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import phydrax as phx


nl = phx.nonlinear


def _root_termination() -> Any:
    return nl.NonlinearTermination(
        absolute_residual=1e-8,
        relative_residual=0.0,
        maximum_steps=100,
        maximum_evaluations=2000,
        maximum_linear_iterations=10000,
    )


def test_dynamic_budget_and_fail_fast_nested_evidence_are_jittable() -> None:
    problem = nl.NonlinearSystemProblem(lambda state, target: state - target)
    failing = nl.FunctionNonlinearUpdate(
        lambda state, args: jnp.full_like(state, jnp.nan),
        update_id="failing",
    )
    skipped = nl.FunctionNonlinearUpdate(
        lambda state, args: args,
        update_id="skipped",
    )
    update = nl.CompositeNonlinearUpdate(
        (failing, skipped),
        kind="multiplicative",
    )
    prepared = nl.prepare_nonlinear_update(
        problem,
        jnp.asarray([0.0]),
        update,
        args=jnp.asarray([1.0]),
    )

    @eqx.filter_jit
    def apply(current: Any, budget: Any) -> Any:
        return nl.apply_prepared_nonlinear_update(
            current,
            jnp.asarray([0.0]),
            args=jnp.asarray([1.0]),
            control=nl.NonlinearUpdateControl(maximum_residual_evaluations=budget),
        )[0]

    result = apply(prepared, jnp.asarray(10, dtype=jnp.int32))
    exhausted = apply(prepared, jnp.asarray(1, dtype=jnp.int32))

    assert result.status == int(nl.NonlinearUpdateStatus.INNER_FAILURE)
    assert int(result.components[0].diagnostics.work.residual_evaluations) == 2
    assert int(result.components[1].diagnostics.work.residual_evaluations) == 0
    assert bool(result.components[1].evidence.skipped)
    assert exhausted.status == int(nl.NonlinearUpdateStatus.BUDGET_EXHAUSTED)
    assert int(exhausted.diagnostics.work.residual_evaluations) == 0
    assert jnp.array_equal(exhausted.state, jnp.asarray([0.0]))


def test_canonical_prepared_newton_step_retains_iteration_state() -> None:
    problem = nl.NonlinearSystemProblem(lambda state, target: state * state - target)
    update = nl.NewtonStepUpdate(termination=_root_termination())
    prepared = nl.prepare_nonlinear_update(
        problem,
        jnp.asarray([1.0]),
        update,
        args=jnp.asarray([2.0]),
    )
    first, next_prepared = nl.apply_prepared_nonlinear_update(
        prepared,
        jnp.asarray([1.0]),
        args=jnp.asarray([2.0]),
    )

    assert bool(first.applied)
    assert jnp.allclose(first.state, jnp.asarray([1.5]))
    assert int(next_prepared.internal_state.run.iteration) == 1
    assert int(first.diagnostics.linear_solves) == 1


@pytest.mark.parametrize(
    "method",
    [
        nl.Bisection(),
        nl.Brent(),
        nl.Ridder(),
        nl.TOMS748(),
        nl.SafeguardedNewton(),
        nl.SafeguardedHalley(),
    ],
)
def test_scalar_root_family_preserves_bracket_and_certifies_residual(method: Any) -> None:
    problem = nl.ScalarRootProblem(
        lambda state, target: state * state - target,
        bracket=(0.0, 2.0),
        problem_id="sqrt-two",
    )
    result = nl.scalar_root(
        problem,
        method=method,
        termination=_root_termination(),
        args=2.0,
    )

    assert bool(result.successful)
    assert bool(result.bracket_valid)
    assert float(result.lower) <= jnp.sqrt(2.0) <= float(result.upper)
    assert abs(float(result.value)) <= 1e-8


def test_newton_iteration_trace_and_control_stop_at_an_accepted_state() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, target: state * state - target,
        problem_id="observed-sqrt-two",
    )
    iteration = phx.execution.IterationPlan(
        granularity="attempt",
        observers=(phx.execution.IterationTraceObserver(16),),
        stop_rule=phx.execution.CallableIterationStopRule(
            lambda initial: jnp.asarray(0, dtype=jnp.int32),
            lambda state, record: (
                state + 1,
                record.coordinates.ordinal >= 1,
            ),
            "one-newton-step",
        ),
    )
    result = nl.root(
        problem,
        jnp.asarray(1.0),
        args=2.0,
        termination=_root_termination(),
        iteration=iteration,
    )

    assert int(result.status) == int(nl.NonlinearStatus.USER_STOPPED)
    assert jnp.allclose(result.state, 1.5)
    assert result.iteration_evidence is not None
    trace = result.iteration_evidence.observer_outputs[0]
    assert int(trace.stored_count) == 1
    assert float(trace.terminal.metrics.final_residual_norm) == pytest.approx(0.25)


def test_scalar_root_exposes_terminal_iteration_evidence() -> None:
    result = nl.scalar_root(
        nl.ScalarRootProblem(
            lambda state, target: state * state - target,
            bracket=(0.0, 2.0),
            problem_id="terminal-sqrt-two",
        ),
        args=2.0,
        iteration=phx.execution.IterationPlan(
            granularity="terminal",
            observers=(phx.execution.IterationTraceObserver(0),),
        ),
    )

    assert result.nonlinear_result.iteration_evidence is not None
    trace = result.nonlinear_result.iteration_evidence.observer_outputs[0]
    assert int(trace.stored_count) == 0
    assert int(trace.terminal.status) == int(nl.NonlinearStatus.SUCCESS)


@pytest.mark.parametrize(
    "method",
    [
        nl.Broyden("good"),
        nl.Broyden("bad"),
        nl.DFSANE(),
        nl.PseudoTransient(initial_step=0.1),
        nl.VectorHalley(),
        nl.RobustRoot(),
    ],
)
def test_vector_root_family_certifies_physical_root(method: Any) -> None:
    problem = nl.NonlinearSystemProblem(lambda state, target: state * state - target)
    result = method.solve(
        problem,
        jnp.ones((2,)),
        args=jnp.asarray([4.0, 9.0]),
        termination=_root_termination(),
    )

    assert bool(result.successful)
    assert jnp.allclose(result.state, jnp.asarray([2.0, 3.0]), atol=1e-6)
    assert float(result.diagnostics.final_residual_norm) <= 1e-7


def test_fast_root_defers_initial_residual_to_selected_method() -> None:
    calls = 0

    def residual(state: Any, args: Any) -> Any:
        nonlocal calls
        calls += 1
        return state - 1.0

    result = nl.FastRoot().solve(
        nl.NonlinearSystemProblem(residual),
        jnp.ones(2),
        termination=_root_termination(),
    )

    assert bool(result.successful)
    assert calls == 1
    assert int(result.diagnostics.residual_evaluations) == 1


def test_root_polyalgorithm_hands_newton_model_to_next_attempt() -> None:
    result = nl.RootPolyalgorithm((nl.NewtonKrylov(), nl.NewtonTrustRegion())).solve(
        nl.NonlinearSystemProblem(lambda state, args: jnp.ones_like(state)),
        jnp.zeros(2),
        termination=nl.NonlinearTermination(
            absolute_residual=1e-8,
            relative_residual=0.0,
            maximum_steps=6,
            maximum_evaluations=30,
            maximum_linear_iterations=100,
        ),
    )

    assert len(result.attempts) == 2
    assert int(result.attempts[0].work.residual_evaluations) == 1
    assert int(result.attempts[1].work.residual_evaluations) == 0
    assert "residual-reuses=1" in result.provenance.notes
    assert "prepared-handoffs=1" in result.provenance.notes


def test_chord_converges_in_declared_local_basin() -> None:
    problem = nl.NonlinearSystemProblem(lambda state, target: state * state - target)
    result = nl.Chord().solve(
        problem,
        jnp.ones((2,)),
        args=jnp.asarray([1.21, 1.44]),
        termination=_root_termination(),
    )
    assert bool(result.successful)
    assert jnp.allclose(result.state, jnp.asarray([1.1, 1.2]), atol=1e-6)


@pytest.mark.parametrize("kind", ["type-i", "type-ii"])
def test_anderson_variants_and_steffensen_converge(kind: Any) -> None:
    problem = nl.FixedPointProblem(lambda state, args: jnp.cos(state))
    anderson = nl.FixedPointIteration(
        acceleration=nl.AndersonAcceleration(kind=kind)
    ).solve(problem, jnp.asarray([1.0]), termination=_root_termination())
    steffensen = nl.SteffensenIteration().solve(
        problem,
        jnp.asarray([1.0]),
        termination=_root_termination(),
    )

    assert bool(anderson.successful)
    assert bool(steffensen.successful)
    assert jnp.allclose(anderson.state, steffensen.state, atol=1e-7)


def test_fixed_point_initial_solution_has_exact_success_work() -> None:
    result = nl.FixedPointIteration(
        acceleration=nl.AndersonAcceleration(history=4)
    ).solve(
        nl.FixedPointProblem(lambda state, args: state),
        jnp.asarray([1.0, -2.0]),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            maximum_steps=1,
            maximum_evaluations=1,
        ),
    )

    assert bool(result.successful)
    assert int(result.diagnostics.iterations) == 0
    assert int(result.diagnostics.residual_evaluations) == 1
    assert int(result.diagnostics.linear_solves) == 0
    assert int(result.diagnostics.accepted_steps) == 0
    assert float(result.diagnostics.final_step_norm) == 0.0
    assert jnp.array_equal(result.residual, jnp.zeros(2))


@pytest.mark.parametrize(
    "acceleration",
    [None, nl.AndersonAcceleration(history=2)],
    ids=["plain", "anderson"],
)
def test_fixed_point_accumulates_the_work_of_every_executed_evaluation(
    acceleration: Any,
) -> None:
    executed: list[int] = []

    def mapping(state: jax.Array, args: None) -> tuple[jax.Array, dict[str, Any]]:
        # Host-side oracle: fires once per evaluation the method actually executes.
        jax.debug.callback(lambda: executed.append(1))
        work = {
            "calls": jnp.asarray(1, dtype=jnp.int32),
            "cost": jnp.asarray(3, dtype=jnp.int32),
        }
        return 0.5 * jnp.cos(state), work

    result = nl.FixedPointIteration(acceleration=acceleration).solve(
        nl.FixedPointProblem(mapping, evaluation_work=True),
        jnp.asarray([1.0, -0.5]),
        termination=_root_termination(),
    )

    evaluations = int(result.diagnostics.residual_evaluations)
    assert bool(result.successful)
    assert evaluations == len(executed)
    work = result.evaluation_work
    assert isinstance(work, dict)
    assert int(work["calls"]) == evaluations
    assert int(work["cost"]) == 3 * evaluations
    # Anderson re-evaluates the raw map after every accelerated proposal.
    raw_reevaluations = evaluations - int(result.diagnostics.iterations) - 1
    if acceleration is None:
        assert raw_reevaluations == 0
    else:
        assert raw_reevaluations > 0


def test_fixed_point_evaluation_work_is_declared_by_the_problem() -> None:
    method = nl.FixedPointIteration()
    plain = method.solve(
        nl.FixedPointProblem(lambda state, args: 0.5 * state),
        jnp.asarray([1.0]),
        termination=_root_termination(),
    )

    assert bool(plain.successful)
    assert plain.evaluation_work is None
    with pytest.raises(TypeError, match=r"\(mapped_state, work\)"):
        method.solve(
            nl.FixedPointProblem(lambda state, args: 0.5 * state, evaluation_work=True),
            jnp.asarray([1.0]),
        )


def test_fixed_point_refuses_negative_evaluation_work() -> None:
    # A negative count would cancel executed work in the accumulated evidence:
    # (+2) + (-2) evaluations would otherwise report zero work.
    def mapping(state: jax.Array, args: None) -> tuple[jax.Array, jax.Array]:
        refund = jnp.where(state[0] < 0.4, -2, 2).astype(jnp.int32)
        return 0.5 * jnp.cos(state), refund

    @eqx.filter_jit
    def work(initial: jax.Array) -> Any:
        return (
            nl.FixedPointIteration()
            .solve(
                nl.FixedPointProblem(mapping, evaluation_work=True),
                initial,
                termination=_root_termination(),
            )
            .evaluation_work
        )

    with pytest.raises(eqx.EquinoxRuntimeError, match="must be non-negative"):
        jax.block_until_ready(work(jnp.asarray([1.0, -0.5])))


@pytest.mark.parametrize(
    "method",
    [
        nl.FixedPointIteration(),
        nl.FixedPointIteration(acceleration=nl.AitkenRelaxation()),
        nl.SteffensenIteration(),
    ],
)
@pytest.mark.parametrize("initially_converged", [False, True])
@pytest.mark.parametrize("maximum_evaluations", [1, 4])
def test_fixed_point_auxiliary_is_cached_at_the_returned_map_point(
    method: Any, initially_converged: bool, maximum_evaluations: int
) -> None:
    executed: list[int] = []

    def mapping(
        state: jax.Array, args: None
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        jax.debug.callback(lambda: executed.append(1))
        auxiliary = {
            "point": state,
            "positive": state > 0.0,
            "count": jnp.asarray(7, dtype=jnp.int32),
        }
        return (
            state if initially_converged else state + 1.0,
            auxiliary,
            jnp.asarray(3, dtype=jnp.int32),
        )

    result = method.solve(
        nl.FixedPointProblem(mapping, has_aux=True, evaluation_work=True),
        jnp.asarray([1.0]),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=10,
            maximum_evaluations=maximum_evaluations,
        ),
    )
    jax.effects_barrier()

    auxiliary = result.auxiliary
    assert jnp.array_equal(auxiliary["point"], result.state)
    assert jnp.array_equal(auxiliary["positive"], result.state > 0.0)
    assert auxiliary["positive"].dtype == jnp.bool_
    assert auxiliary["count"].dtype == jnp.int32
    assert int(auxiliary["count"]) == 7
    evaluations = int(result.diagnostics.residual_evaluations)
    assert len(executed) == evaluations
    assert int(result.evaluation_work) == 3 * evaluations
    assert bool(result.successful) == initially_converged
    if initially_converged:
        assert evaluations == 1
    else:
        assert int(result.status) == int(nl.NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED)


def test_fixed_point_auxiliary_survives_nonfinite_trial_refusal() -> None:
    executed: list[int] = []

    def mapping(
        state: jax.Array, args: None
    ) -> tuple[jax.Array, dict[str, jax.Array], jax.Array]:
        jax.debug.callback(lambda: executed.append(1))
        mapped = jnp.where(state < 0.5, state + 1.0, jnp.nan)
        return mapped, {"point": state}, jnp.asarray(2, dtype=jnp.int32)

    result = nl.FixedPointIteration().solve(
        nl.FixedPointProblem(mapping, has_aux=True, evaluation_work=True),
        jnp.zeros(1),
        termination=nl.NonlinearTermination(maximum_steps=3),
    )
    jax.effects_barrier()

    assert int(result.status) == int(nl.NonlinearStatus.NONFINITE_EVALUATION)
    assert jnp.array_equal(result.state, jnp.zeros(1))
    assert jnp.array_equal(result.auxiliary["point"], result.state)
    assert len(executed) == 2
    assert int(result.diagnostics.residual_evaluations) == 2
    work = result.evaluation_work
    assert isinstance(work, jax.Array)
    assert int(work) == 4


@pytest.mark.parametrize("has_aux", [False, True])
@pytest.mark.parametrize("evaluation_work", [False, True])
def test_fixed_point_evaluate_contract_and_nonlinear_auxiliary_conversion(
    has_aux: bool, evaluation_work: bool
) -> None:
    def mapping(state: jax.Array, args: None) -> Any:
        mapped = 0.5 * state
        auxiliary = {"point": state, "flag": state > 0.0}
        work = jnp.asarray(1, dtype=jnp.int32)
        if has_aux:
            return (mapped, auxiliary, work) if evaluation_work else (mapped, auxiliary)
        return (mapped, work) if evaluation_work else mapped

    problem = nl.FixedPointProblem(
        mapping, has_aux=has_aux, evaluation_work=evaluation_work
    )
    state = jnp.ones(1)
    mapped, auxiliary, work = problem.evaluate(state)
    assert jnp.array_equal(mapped, 0.5 * state)
    assert (auxiliary is not None) == has_aux
    assert (work is not None) == evaluation_work
    converted = problem.as_nonlinear_problem()
    residual, converted_auxiliary = converted.evaluate(state)
    assert converted.problem_id == problem.problem_id
    assert converted.has_aux == has_aux
    assert jnp.array_equal(residual, -0.5 * state)
    if has_aux:
        assert jnp.array_equal(converted_auxiliary["point"], state)
    else:
        assert converted_auxiliary is None


@pytest.mark.parametrize("method", [nl.FixedPointIteration(), nl.SteffensenIteration()])
def test_auxiliary_fixed_point_refuses_output_precision_change(method: Any) -> None:
    method = eqx.tree_at(
        lambda value: value.precision,
        method,
        nl.NonlinearPrecisionPolicy(output_dtype=jnp.float32),
    )
    problem = nl.FixedPointProblem(
        lambda state, args: (state, {"point": state}), has_aux=True
    )
    with pytest.raises(ValueError, match="preserve the evaluated state dtype"):
        method.solve(problem, jnp.ones(1, dtype=jnp.float16))


@pytest.mark.parametrize("has_aux", [False, True])
@pytest.mark.parametrize("kind", ["type-i", "type-ii"])
def test_anderson_damped_complex_two_step_recurrence(kind: Any, has_aux: bool) -> None:
    matrix = jnp.asarray(
        [
            [0.20 + 0.10j, 0.05 - 0.02j],
            [-0.10 + 0.03j, 0.30 - 0.05j],
        ],
        dtype=jnp.complex64,
    )
    offset = jnp.asarray([1.0 + 0.5j, -0.4 + 0.2j], dtype=jnp.complex64)
    initial = jnp.asarray([0.2 - 0.1j, -0.3 + 0.4j], dtype=jnp.complex64)
    damping = 0.4

    def mapping(state: Any, args: Any) -> Any:
        return matrix @ state + offset

    result = nl.FixedPointIteration(
        damping=damping,
        acceleration=nl.AndersonAcceleration(
            kind=kind,
            history=1,
            regularization=0.0,
            safeguard_factor=1e20,
            restart_condition=1e20,
        ),
    ).solve(
        nl.FixedPointProblem(
            lambda state, args: (
                (mapping(state, args), {"point": state})
                if has_aux
                else mapping(state, args)
            ),
            has_aux=has_aux,
        ),
        initial,
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=2,
            divergence_factor=1e20,
        ),
    )

    residual_0 = mapping(initial, None) - initial
    state_1 = initial + damping * residual_0
    residual_1 = mapping(state_1, None) - state_1
    state_secant = state_1 - initial
    residual_secant = residual_1 - residual_0
    if kind == "type-i":
        coefficient = jnp.vdot(state_secant, residual_1) / jnp.vdot(
            state_secant, residual_secant
        )
    else:
        coefficient = jnp.vdot(residual_secant, residual_1) / jnp.vdot(
            residual_secant, residual_secant
        )
    expected = (
        state_1
        + damping * residual_1
        - (state_secant + damping * residual_secant) * coefficient
    )

    assert jnp.allclose(result.state, expected, rtol=2e-5, atol=2e-5)
    assert int(result.diagnostics.residual_evaluations) == 4
    assert int(result.diagnostics.linear_solves) == 1
    assert bool(result.diagnostics.final_linear_converged)
    assert f"anderson-kind={kind}" in result.provenance.notes
    if has_aux:
        assert jnp.array_equal(result.auxiliary["point"], result.state)


def test_type_ii_regularization_is_direct_and_reports_direct_condition() -> None:
    matrix = jnp.diag(jnp.asarray([11.0, 0.0]))
    offset = jnp.asarray([1.0, 0.0])
    result = nl.FixedPointIteration(
        acceleration=nl.AndersonAcceleration(
            kind="type-ii",
            history=2,
            regularization=1.0,
            safeguard_factor=1e6,
            restart_condition=1e6,
        )
    ).solve(
        nl.FixedPointProblem(lambda state, args: matrix @ state + offset),
        jnp.zeros(2),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=2,
        ),
    )

    coefficient = 110.0 / 101.0
    expected = jnp.asarray([12.0 - 11.0 * coefficient, 0.0])
    assert jnp.allclose(result.state, expected, rtol=1e-6, atol=1e-6)
    assert int(result.diagnostics.final_linear_rank) == 2
    assert float(result.diagnostics.final_linear_condition_estimate) == pytest.approx(
        101.0**0.5, rel=1e-6
    )


@pytest.mark.parametrize("has_aux", [False, True])
def test_unusable_anderson_solve_reuses_raw_mapping_and_records_restart(
    has_aux: bool,
) -> None:
    matrix = jnp.diag(jnp.asarray([11.0, 0.0]))
    offset = jnp.asarray([1.0, 0.0])

    def mapping(state: jax.Array, args: None) -> Any:
        mapped = matrix @ state + offset
        return (mapped, {"point": state}) if has_aux else mapped

    result = nl.FixedPointIteration(
        acceleration=nl.AndersonAcceleration(
            kind="type-ii",
            history=2,
            regularization=1.0,
            safeguard_factor=1e6,
            restart_condition=50.0,
        )
    ).solve(
        nl.FixedPointProblem(mapping, has_aux=has_aux),
        jnp.zeros(2),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=2,
            maximum_evaluations=4,
        ),
    )

    assert jnp.array_equal(result.state, jnp.asarray([12.0, 0.0]))
    assert int(result.diagnostics.residual_evaluations) == 3
    assert int(result.diagnostics.linear_solves) == 1
    assert int(result.diagnostics.acceleration_restarts) == 1
    assert float(result.diagnostics.final_linear_condition_estimate) == pytest.approx(
        101.0**0.5, rel=1e-6
    )
    if has_aux:
        assert jnp.array_equal(result.auxiliary["point"], result.state)


def test_anderson_budget_reserves_active_history_mapping_work() -> None:
    result = nl.FixedPointIteration(
        acceleration=nl.AndersonAcceleration(history=2)
    ).solve(
        nl.FixedPointProblem(lambda state, args: state + 1.0),
        jnp.zeros(2),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=10,
            maximum_evaluations=3,
        ),
    )

    assert int(result.status) == int(nl.NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED)
    assert int(result.diagnostics.iterations) == 1
    assert int(result.diagnostics.residual_evaluations) == 2


def test_anderson_honors_aggregate_iterative_coefficient_budget() -> None:
    matrix = jnp.asarray([[0.7, 0.2], [-0.1, 0.8]])
    offset = jnp.asarray([0.3, -0.4])
    method = nl.FixedPointIteration(
        acceleration=nl.AndersonAcceleration(
            kind="type-i",
            history=2,
            regularization=0.0,
            safeguard_factor=1e6,
            restart_condition=1e20,
            linear=phx.linalg.LinearSolvePolicy(
                phx.linalg.GeneralizedLSMR(),
                tolerance=phx.linalg.TolerancePolicy(
                    relative=0.0,
                    absolute=0.0,
                    max_steps=16,
                ),
            ),
        )
    )
    problem = nl.FixedPointProblem(lambda state, args: jnp.tanh(matrix @ state + offset))
    result = method.solve(
        problem,
        jnp.zeros(2),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=6,
            maximum_linear_iterations=2,
            divergence_factor=1e20,
        ),
    )

    assert int(result.status) == int(nl.NonlinearStatus.MAXIMUM_LINEAR_ITERATIONS_REACHED)
    assert int(result.diagnostics.linear_iterations) == 2
    assert int(result.diagnostics.linear_solves) == 2
    wide_budget = method.solve(
        problem,
        jnp.zeros(2),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=2,
            maximum_linear_iterations=10_000,
            divergence_factor=1e20,
        ),
    )
    assert jnp.all(jnp.isfinite(wide_budget.state))
    assert int(wide_budget.diagnostics.linear_solves) == 1
    assert int(wide_budget.diagnostics.linear_iterations) <= 16


@pytest.mark.parametrize("has_aux", [False, True])
def test_anderson_safeguard_counts_rejected_accelerated_proposals(has_aux: bool) -> None:
    def mapping(state: jax.Array, args: None) -> Any:
        mapped = 0.2 + 1.4 * state - 0.6 * state**2
        return (mapped, {"point": state}) if has_aux else mapped

    result = nl.FixedPointIteration(
        acceleration=nl.AndersonAcceleration(
            history=3,
            safeguard_factor=1.000001,
        )
    ).solve(
        nl.FixedPointProblem(mapping, has_aux=has_aux),
        jnp.asarray([0.0]),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=5,
            divergence_factor=1e20,
        ),
    )

    assert int(result.diagnostics.acceleration_restarts) > 0
    assert int(result.diagnostics.rejected_steps) == int(
        result.diagnostics.acceleration_restarts
    )
    if has_aux:
        assert jnp.array_equal(result.auxiliary["point"], result.state)


def test_zero_coordinate_anderson_is_jittable_and_skips_coefficients() -> None:
    method = nl.FixedPointIteration(
        damping=0.5,
        acceleration=nl.AndersonAcceleration(kind="type-i", history=5),
    )
    problem = nl.FixedPointProblem(lambda state, args: state)
    solve = eqx.filter_jit(
        lambda state: method.solve(
            problem,
            state,
            termination=nl.NonlinearTermination(maximum_evaluations=1),
        )
    )

    result = solve(jnp.empty((0,)))

    assert bool(result.successful)
    assert int(result.diagnostics.residual_evaluations) == 1
    assert int(result.diagnostics.linear_solves) == 0
    assert int(result.diagnostics.final_linear_status) == -1
    assert "history-requested=5" in result.provenance.notes
    assert "history-effective=0" in result.provenance.notes


def test_fixed_point_conversion_preserves_identity_sign_and_implicit_derivative() -> None:
    fixed_point = nl.FixedPointProblem(
        lambda state, target: target,
        problem_id="converted-fixed-point",
    )
    problem = fixed_point.as_nonlinear_problem()

    def solution(target: Any) -> Any:
        return nl.implicit_root_result(
            problem,
            jnp.zeros_like(target),
            termination=_root_termination(),
            args=target,
        ).state

    target = jnp.asarray([2.0, -1.0])
    value, tangent = jax.jvp(solution, (target,), (jnp.ones_like(target),))

    assert problem.problem_id == fixed_point.problem_id
    assert jnp.array_equal(problem.residual(jnp.zeros(2), target), target)
    assert jnp.allclose(value, target)
    assert jnp.allclose(tangent, jnp.ones_like(target))


def test_first_second_and_truncated_solution_map_derivatives() -> None:
    problem = nl.NonlinearSystemProblem(lambda state, argument: state * state - argument)
    first = nl.root_solution_jvp(
        problem,
        jnp.asarray([2.0]),
        jnp.asarray([4.0]),
        jnp.asarray([1.0]),
    )
    second = nl.root_solution_second_jvp(
        problem,
        jnp.asarray([2.0]),
        jnp.asarray([4.0]),
        jnp.asarray([1.0]),
    )
    truncated = nl.differentiate_iterations_jvp(
        lambda state, argument: 0.5 * (state + argument / state),
        jnp.asarray([1.0]),
        jnp.asarray([4.0]),
        jnp.asarray([1.0]),
        policy=nl.SensitivityPolicy(
            "truncated",
            iterations=8,
            truncation=3,
        ),
    )

    assert bool(first.evidence.successful)
    assert bool(second.evidence.successful)
    assert jnp.allclose(first.value, jnp.asarray([0.25]))
    assert jnp.allclose(second.value, jnp.asarray([-0.03125]))
    assert jnp.allclose(truncated.value, jnp.asarray([0.25]), atol=1e-7)


def test_explicit_solution_map_sensitivities_reject_a_nonroot_state() -> None:
    problem = nl.NonlinearSystemProblem(lambda state, argument: state * state - argument)
    state = jnp.asarray([1.5])
    argument = jnp.asarray([4.0])
    policy = nl.SensitivityPolicy(
        "implicit-forward",
        primal_residual_tolerance=1.0e-10,
    )

    forward = nl.root_solution_jvp(
        problem,
        state,
        argument,
        jnp.ones_like(argument),
        policy=policy,
    )
    reverse = nl.root_solution_vjp(
        problem,
        state,
        argument,
        jnp.ones_like(state),
        policy=nl.SensitivityPolicy(
            "implicit-reverse",
            primal_residual_tolerance=1.0e-10,
        ),
    )

    assert forward.evidence.status == int(nl.SensitivityStatus.PRIMAL_FAILED)
    assert reverse.evidence.status == int(nl.SensitivityStatus.PRIMAL_FAILED)
    assert not bool(forward.evidence.primal_valid)
    assert not bool(reverse.evidence.primal_valid)
    assert forward.evidence.primal_residual_norm > 1.0
    assert jnp.all(jnp.isnan(forward.value))
    assert jnp.all(jnp.isnan(reverse.value))


def test_minimizer_solution_sensitivity_rejects_a_nonstationary_point() -> None:
    derivative = nl.minimizer_solution_jvp(
        lambda state, target: 0.5 * jnp.sum((state - target) ** 2),
        jnp.asarray([0.0]),
        jnp.asarray([2.0]),
        jnp.asarray([1.0]),
        policy=nl.SensitivityPolicy(
            "implicit-forward",
            primal_residual_tolerance=1.0e-10,
        ),
    )

    assert derivative.evidence.status == int(nl.SensitivityStatus.PRIMAL_FAILED)
    assert not bool(derivative.evidence.primal_valid)
    assert jnp.all(jnp.isnan(derivative.value))


def test_small_batch_mixed_precision_and_sharding_contracts() -> None:
    starts = jnp.ones((4, 2))
    arguments = jnp.asarray([[4.0, 9.0], [1.0, 16.0], [0.25, 0.36], [25.0, 36.0]])
    batched = nl.batched_small_root(
        lambda state, target: state * state - target,
        starts,
        arguments,
        maximum_steps=12,
        absolute_tolerance=1e-8,
        relative_tolerance=0.0,
    )
    assert bool(jnp.all(batched.successful))

    problem = nl.NonlinearSystemProblem(lambda state, target: state * state - target)
    mixed = nl.MixedPrecisionRootExecution(
        nl.NonlinearPrecisionPolicy(
            model_dtype="float32",
            direction_dtype="float32",
            certificate_dtype="float64",
        )
    ).solve(
        problem,
        jnp.asarray([1.0], dtype=jnp.float64),
        nl.NewtonKrylov(),
        nl.NonlinearTermination(
            absolute_residual=1e-6,
            relative_residual=0.0,
            maximum_steps=20,
        ),
        args=jnp.asarray([2.0], dtype=jnp.float32),
    )
    assert bool(mixed.successful)
    assert mixed.state.dtype == jnp.float64

    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])
    policy = nl.ShardedNonlinearPolicy(
        state_sharding=sharding,
        residual_sharding=sharding,
        axis_name=None,
    )
    placed = policy.place_state(jnp.asarray([3.0, 4.0]))
    assert float(policy.residual_norm(placed)) == pytest.approx(5.0)


def _component(authority: Any, precision: Any) -> Any:
    return phx.ComponentContract(
        authority=authority,
        model_contract=phx.ModelExecutionContract(
            derivative=phx.DerivativeContract.smooth((phx.DerivativeSurface.INPUT,)),
            execution=phx.ExecutionCapabilities("native-jax"),
            precision=precision,
        ),
    )


def test_model_precision_below_state_precision_requires_declared_cast_boundary() -> None:
    def float32_model(*casts: Any) -> Any:
        return phx.ComponentPrecisionContract(
            input_dtype="float64",
            parameter_dtype="float32",
            compute_dtype="float32",
            accumulation_dtype="float32",
            output_dtype="float64",
            absolute_error_floor=1e-5,
            cast_boundary_evidence=casts,
        )

    model = phx.ComponentAuthority.MODEL
    for components in ((), (_component(model, float32_model()),)):
        with pytest.raises(ValueError, match="cast_boundary_evidence"):
            nl.NonlinearPrecisionPolicy(
                state_dtype="float64",
                model_dtype="float32",
                components=components,
            )
    with pytest.raises(ValueError, match="declares no ComponentPrecisionContract"):
        nl.NonlinearPrecisionPolicy(components=(_component(model, None),))

    policy = nl.NonlinearPrecisionPolicy(
        state_dtype="float64",
        residual_dtype="float64",
        model_dtype="float32",
        components=(_component(model, float32_model("input-downcast")),),
    )
    assert (policy.state_dtype, policy.model_dtype) == ("float64", "float32")
    assert policy.residual_floor() == pytest.approx(1e-5)


def test_relative_component_floor_requires_a_declared_residual_scale() -> None:
    relative = phx.ComponentPrecisionContract(
        input_dtype="float64",
        parameter_dtype="float32",
        compute_dtype="float32",
        accumulation_dtype="float64",
        output_dtype="float64",
        relative_error_floor=1e-3,
        cast_boundary_evidence=("input-downcast",),
    )
    components = (_component(phx.ComponentAuthority.MODEL, relative),)
    problem = nl.NonlinearSystemProblem(lambda state, target: state**3 - target)
    target = jnp.asarray([2.0, 3.0])

    def termination(tolerance: Any) -> Any:
        return nl.NonlinearTermination(
            absolute_residual=tolerance, relative_residual=0.0, maximum_steps=50
        )

    unscaled = nl.NonlinearPrecisionPolicy(
        residual_dtype="float64", components=components
    )
    assert unscaled.residual_floor(2.0) == pytest.approx(2e-3)
    with pytest.raises(ValueError, match="residual_scale"):
        unscaled.validate_tolerance(1e-12)
    with pytest.raises(ValueError, match="residual_scale"):
        nl.NewtonKrylov().solve(
            problem,
            jnp.ones(2),
            termination=termination(1e-12),
            args=target,
            precision=unscaled,
        )
    with pytest.raises(ValueError, match="residual_scale"):
        nl.prepare_nonlinear(
            problem,
            jnp.ones(2),
            termination=termination(1e-12),
            args=target,
            precision=unscaled,
        )

    scaled = nl.NonlinearPrecisionPolicy(
        residual_dtype="float64", components=components, residual_scale=4.0
    )
    assert scaled.residual_floor() == pytest.approx(4e-3)
    assert scaled.policy_id != unscaled.policy_id
    with pytest.raises(ValueError, match="below the declared component"):
        scaled.validate_tolerance(1e-12)
    result = nl.NewtonKrylov().solve(
        problem,
        jnp.ones(2),
        termination=termination(4e-3),
        args=target,
        precision=scaled,
    )
    assert bool(result.successful)
    with pytest.raises(ValueError, match="finite and positive"):
        nl.NonlinearPrecisionPolicy(components=components, residual_scale=0.0)
    with pytest.raises(TypeError, match="real number"):
        nl.NonlinearPrecisionPolicy(components=components, residual_scale=True)


def test_solver_graduation_and_regression_gates() -> None:
    evidence = nl.SolverGraduationEvidence(
        # ty: ignore[invalid-argument-type]
        0,
        # ty: ignore[invalid-argument-type]
        100,
        # ty: ignore[invalid-argument-type]
        100,
        # ty: ignore[invalid-argument-type]
        100,
        # ty: ignore[invalid-argument-type]
        0.9,
        # ty: ignore[invalid-argument-type]
        1e-8,
        # ty: ignore[invalid-argument-type]
        True,
        # ty: ignore[invalid-argument-type]
        True,
        # ty: ignore[invalid-argument-type]
        True,
        # ty: ignore[invalid-argument-type]
        True,
        # ty: ignore[invalid-argument-type]
        True,
    )
    graduation = nl.evaluate_solver_graduation(evidence)
    regression = nl.evaluate_solver_regression(
        nl.SolverRegressionEvidence(
            # ty: ignore[invalid-argument-type]
            0,
            # ty: ignore[invalid-argument-type]
            0.0,
            # ty: ignore[invalid-argument-type]
            0.0,
            # ty: ignore[invalid-argument-type]
            1.0,
            # ty: ignore[invalid-argument-type]
            False,
            # ty: ignore[invalid-argument-type]
            False,
            # ty: ignore[invalid-argument-type]
            False,
        )
    )
    assert bool(graduation.production_ready)
    assert bool(regression.passed)


def test_root_polyalgorithm_replans_when_newton_policies_change() -> None:
    result = nl.RootPolyalgorithm(
        (
            nl.NewtonKrylov(),
            nl.NewtonTrustRegion(
                linear_policy=phx.linalg.LinearSolvePolicy(phx.linalg.DenseLU())
            ),
        )
    ).solve(
        nl.NonlinearSystemProblem(lambda state, args: jnp.ones_like(state)),
        jnp.zeros(2),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            maximum_steps=4,
            maximum_evaluations=20,
            maximum_linear_iterations=20,
        ),
    )

    assert len(result.attempts) == 2
    assert "prepared-handoffs=0" in result.provenance.notes
    assert int(result.attempts[1].work.jacobian_preparations) >= 1


def test_picard_and_sensitivity_require_physical_problem_validity() -> None:
    problem = nl.NonlinearSystemProblem(
        lambda state, target: state - target,
        validity=lambda state, residual, auxiliary, target: jnp.all(state < target),
        problem_id="validity-rejected-root",
    )
    termination = nl.NonlinearTermination(
        absolute_residual=1e-10,
        relative_residual=0.0,
        maximum_steps=4,
        maximum_evaluations=8,
    )

    picard = nl.PicardIteration(lambda residual: residual).solve(
        problem,
        jnp.asarray([0.0]),
        args=jnp.asarray([1.0]),
        termination=termination,
    )
    sensitivity = nl.root_solution_jvp(
        problem,
        jnp.asarray([1.0]),
        jnp.asarray([1.0]),
        jnp.ones(1),
    )

    assert not bool(picard.successful)
    assert sensitivity.evidence.status == int(nl.SensitivityStatus.PRIMAL_FAILED)
    assert not bool(sensitivity.evidence.primal_valid)
    assert jnp.all(jnp.isnan(sensitivity.value))


def test_picard_certification_uses_declared_residual_geometry() -> None:
    residual_space = phx.linalg.ArraySpace(
        (1,),
        dtype=jnp.float64,
        pairing=phx.linalg.DiagonalPairing(jnp.asarray([10_000.0])),
    )
    problem = nl.NonlinearSystemProblem(
        lambda state, target: state - target,
        residual_space=residual_space,
        problem_id="weighted-picard-residual",
    )
    result = nl.PicardIteration(lambda residual: 0.01 * residual).solve(
        problem,
        jnp.asarray([0.0], dtype=jnp.float64),
        args=jnp.asarray([1.0], dtype=jnp.float64),
        termination=nl.NonlinearTermination(
            absolute_residual=1.0,
            relative_residual=0.0,
            maximum_steps=1,
        ),
    )

    assert not bool(result.successful)
    assert float(result.diagnostics.initial_residual_norm) == pytest.approx(100.0)
    assert float(result.diagnostics.final_residual_norm) == pytest.approx(100.0)


def test_steffensen_exit_reuses_cached_mapping_under_evaluation_limit() -> None:
    calls = 0

    def count() -> None:
        nonlocal calls
        calls += 1

    def mapping(state: Any, args: Any) -> Any:
        jax.debug.callback(count)
        return state + 1.0

    result = nl.SteffensenIteration().solve(
        nl.FixedPointProblem(mapping),
        jnp.zeros(1),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            maximum_steps=5,
            maximum_evaluations=1,
        ),
    )
    jax.effects_barrier()

    assert calls == 1
    assert int(result.status) == int(nl.NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED)
    assert int(result.diagnostics.residual_evaluations) == 1


@pytest.mark.parametrize("method", (nl.Broyden(), nl.Chord()))
def test_quasi_newton_reserves_final_certification_evaluation(method: Any) -> None:
    result = method.solve(
        nl.NonlinearSystemProblem(lambda state, target: state - target),
        jnp.asarray([0.0]),
        args=jnp.asarray([2.0]),
        termination=nl.NonlinearTermination(
            absolute_residual=0.0,
            relative_residual=0.0,
            maximum_steps=5,
            maximum_evaluations=2,
        ),
    )

    assert int(result.status) == int(nl.NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED)
    assert int(result.diagnostics.residual_evaluations) == 2
    assert jnp.array_equal(result.state, jnp.asarray([0.0]))


def test_safeguarded_derivative_root_reserves_certification_budget() -> None:
    calls = 0

    def count() -> None:
        nonlocal calls
        calls += 1

    def residual(value: Any, target: Any) -> Any:
        jax.debug.callback(count)
        return value * value - target

    problem = nl.ScalarRootProblem(residual, bracket=(0.0, 2.0))
    result = nl.scalar_root(
        problem,
        method=nl.SafeguardedNewton(),
        termination=nl.NonlinearTermination(
            maximum_steps=10,
            maximum_evaluations=3,
        ),
        args=2.0,
    )
    jax.effects_barrier()

    assert calls == 3
    assert int(result.status) == int(nl.NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED)
    assert int(result.nonlinear_result.diagnostics.residual_evaluations) == 3

    calls = 0
    with pytest.raises(ValueError, match="at least three"):
        nl.scalar_root(
            problem,
            method=nl.SafeguardedNewton(),
            termination=nl.NonlinearTermination(maximum_evaluations=2),
            args=2.0,
        )
    assert calls == 0


def test_vector_halley_enforces_residual_and_linear_work_limits() -> None:
    problem = nl.NonlinearSystemProblem(lambda state, target: state * state - target)
    evaluation_limited = nl.VectorHalley().solve(
        problem,
        jnp.ones(2),
        args=jnp.asarray([4.0, 9.0]),
        termination=nl.NonlinearTermination(
            maximum_steps=10,
            maximum_evaluations=1,
        ),
    )
    linear_limited = nl.VectorHalley().solve(
        problem,
        jnp.ones(2),
        args=jnp.asarray([4.0, 9.0]),
        termination=nl.NonlinearTermination(
            maximum_steps=10,
            maximum_evaluations=10,
            maximum_linear_iterations=1,
        ),
    )

    assert evaluation_limited.status == int(
        nl.NonlinearStatus.MAXIMUM_EVALUATIONS_REACHED
    )
    assert int(evaluation_limited.diagnostics.residual_evaluations) == 1
    assert linear_limited.status == int(
        nl.NonlinearStatus.MAXIMUM_LINEAR_ITERATIONS_REACHED
    )
    assert int(linear_limited.diagnostics.linear_iterations) == 0


def test_small_root_damping_floor_controls_trials_and_integer_guesses_fail_early() -> (
    None
):
    kernel = nl.SmallRootKernel(
        lambda state, target: state * state - target,
        minimum_damping=1.0,
        maximum_steps=1,
    )
    result = kernel.solve(jnp.asarray([[0.1]]), jnp.asarray([[2.0]]))

    assert int(result.residual_evaluations[0]) == 2
    assert int(result.accepted_steps[0]) == 0
    assert jnp.array_equal(result.state, jnp.asarray([[0.1]]))

    with pytest.raises(TypeError, match="inexact dtype"):
        nl.LocalRootPlan(plan_id="integer-scalar").solve(
            lambda value: value - 1,
            jnp.asarray(0, dtype=jnp.int32),
        )
    with pytest.raises(TypeError, match="inexact dtype"):
        nl.VectorLocalRootPlan(1, plan_id="integer-vector").solve(
            lambda value: value - 1,
            jnp.asarray([0], dtype=jnp.int32),
        )


def test_newton_direction_refuses_zero_budget_before_linear_solve() -> None:
    problem = nl.NonlinearSystemProblem(lambda state, args: state - 1.0)
    model = nl.RootLinearModelPolicy().prepare(problem, jnp.zeros(2), None)
    result = nl.NewtonDirectionPolicy().compute(
        model,
        nl.NonlinearWorkBudget(
            linear_solves=0,
            linear_iterations=0,
        ),
    )

    assert result.status == int(nl.DirectionStatus.BUDGET_EXHAUSTED)
    assert int(result.work.linear_solves) == 0
    assert int(result.work.linear_iterations) == 0
    assert jnp.array_equal(result.direction, jnp.zeros(2))


def test_mixed_precision_reserves_physical_certification_evaluations() -> None:
    calls = 0

    def residual(state: Any, target: Any) -> Any:
        nonlocal calls
        calls += 1
        return state - target

    execution = nl.MixedPrecisionRootExecution()
    problem = nl.NonlinearSystemProblem(residual)
    result = execution.solve(
        problem,
        jnp.asarray([0.0]),
        nl.NewtonKrylov(),
        nl.NonlinearTermination(
            maximum_steps=4,
            maximum_evaluations=4,
        ),
        args=jnp.asarray([2.0]),
    )

    assert bool(result.successful)
    assert int(result.diagnostics.residual_evaluations) == 4

    calls = 0
    with pytest.raises(ValueError, match="at least three"):
        execution.solve(
            problem,
            jnp.asarray([0.0]),
            nl.NewtonKrylov(),
            nl.NonlinearTermination(maximum_evaluations=2),
            args=jnp.asarray([2.0]),
        )
    assert calls == 0


def test_mixed_precision_defect_correction_recovers_fp64_residual_from_fp32_solve() -> (
    None
):
    problem = nl.NonlinearSystemProblem(
        lambda state, target: state * state - target,
        problem_id="fp32-to-fp64-defect-correction",
    )
    policy = nl.NonlinearPrecisionPolicy(
        model_dtype="float32",
        direction_dtype="float32",
        certificate_dtype="float64",
    )
    termination = nl.NonlinearTermination(
        absolute_residual=1e-12,
        relative_residual=0.0,
        maximum_steps=20,
    )
    initial = jnp.asarray([1.0, 1.0], dtype=jnp.float64)
    target = jnp.asarray([2.0, 3.0], dtype=jnp.float64)

    without_dc = nl.MixedPrecisionRootExecution(policy).solve(
        problem,
        initial,
        nl.NewtonKrylov(),
        termination,
        args=target,
    )
    assert not bool(without_dc.successful)
    assert "defect-correction-enabled" not in without_dc.component_evidence

    execution = nl.MixedPrecisionRootExecution(policy, defect_correction_steps=3)
    solve_jitted = eqx.filter_jit(
        lambda start, rhs: execution.solve(
            problem,
            start,
            nl.NewtonKrylov(),
            termination,
            args=rhs,
        )
    )
    result = solve_jitted(initial, target)

    assert bool(result.successful)
    assert int(result.status) == int(nl.NonlinearStatus.SUCCESS)
    assert result.state.dtype == jnp.float64
    assert result.residual.dtype == jnp.float64
    assert float(result.diagnostics.final_residual_norm) <= 1e-12
    assert jnp.allclose(
        result.state,
        jnp.sqrt(target),
        rtol=1e-12,
        atol=1e-12,
    )
    assert "defect-correction-enabled" in result.component_evidence
    assert result.precision_evidence is not None
    assert "defect_correction_steps=3" in result.provenance.notes


def test_mixed_precision_defect_correction_fails_closed_when_budget_insufficient() -> (
    None
):
    # Rotated ill-conditioned nonlinear system (kappa ~ 1e5): each float32
    # linearized defect solve recovers ~2-3 digits, so 1 sweep leaves residual
    # above 1e-12 while 3 sweeps converge to float64 precision.
    c = jnp.asarray(0.6, dtype=jnp.float64)
    s = jnp.asarray(0.8, dtype=jnp.float64)
    rotation = jnp.asarray([[c, -s], [s, c]], dtype=jnp.float64)
    diag = jnp.diag(jnp.asarray([1.0, 1.0e-5], dtype=jnp.float64))
    matrix = rotation @ diag @ rotation.T
    solution = jnp.asarray([1.3, -0.7], dtype=jnp.float64)
    rhs = matrix @ solution + 1.0e-6 * (solution**3)

    def residual(state: jax.Array, target: jax.Array) -> jax.Array:
        mat = matrix.astype(state.dtype)
        cubic = jnp.asarray(1.0e-6, dtype=state.dtype) * (state**3)
        return mat @ state + cubic - target.astype(state.dtype)

    problem = nl.NonlinearSystemProblem(residual, problem_id="ill-conditioned-defect")
    policy = nl.NonlinearPrecisionPolicy(
        model_dtype="float32",
        direction_dtype="float32",
        certificate_dtype="float64",
    )
    termination = nl.NonlinearTermination(
        absolute_residual=1e-12,
        relative_residual=0.0,
        maximum_steps=25,
    )
    initial = jnp.asarray([1.0, -0.5], dtype=jnp.float64)

    insufficient = nl.MixedPrecisionRootExecution(
        policy, defect_correction_steps=1
    ).solve(
        problem,
        initial,
        nl.NewtonKrylov(),
        termination,
        args=rhs,
    )
    assert not bool(insufficient.successful)
    assert int(insufficient.status) == int(
        nl.NonlinearStatus.TRANSFORMATION_CERTIFICATION_FAILED
    )
    assert float(insufficient.diagnostics.final_residual_norm) > 1e-12
    assert "defect-correction-enabled" in insufficient.component_evidence

    sufficient = nl.MixedPrecisionRootExecution(policy, defect_correction_steps=3).solve(
        problem,
        initial,
        nl.NewtonKrylov(),
        termination,
        args=rhs,
    )
    assert bool(sufficient.successful)
    assert int(sufficient.status) == int(nl.NonlinearStatus.SUCCESS)
    assert float(sufficient.diagnostics.final_residual_norm) <= 1e-12
    assert jnp.allclose(sufficient.state, solution, rtol=1e-8, atol=1e-8)
    assert "defect-correction-enabled" in sufficient.component_evidence

    with pytest.raises(ValueError, match="non-negative"):
        nl.MixedPrecisionRootExecution(policy, defect_correction_steps=-1)
    with pytest.raises(TypeError, match="int"):
        nl.MixedPrecisionRootExecution(policy, defect_correction_steps=True)
    with pytest.raises(TypeError, match="int"):
        nl.MixedPrecisionRootExecution(policy, defect_correction_steps=1.5)  # ty: ignore[invalid-argument-type]


def test_mixed_precision_defect_correction_enforces_maximum_evaluations() -> None:
    policy = nl.NonlinearPrecisionPolicy(
        model_dtype="float32",
        direction_dtype="float32",
        certificate_dtype="float64",
    )
    problem = nl.NonlinearSystemProblem(
        lambda state, target: state * state - target,
        problem_id="defect-eval-budget",
    )
    # Exact float32 representable start strictly below `boundary` in both fp32 and fp64,
    # and already within 8 * eps_f32 (~9.5e-7) of sqrt(2), so the fp32 model solve
    # takes 1 evaluation (0 iterations) and physical certification takes 2 evaluations.
    initial_f32 = float(jnp.asarray(1.4142134, dtype=jnp.float32))
    boundary = float(jnp.asarray(1.4142135, dtype=jnp.float32))
    initial = jnp.asarray([initial_f32], dtype=jnp.float64)
    target = jnp.asarray([2.0], dtype=jnp.float64)
    execution = nl.MixedPrecisionRootExecution(policy, defect_correction_steps=3)

    zero_remaining = execution.solve(
        problem,
        initial,
        nl.NewtonKrylov(),
        nl.NonlinearTermination(
            absolute_residual=1e-12,
            relative_residual=0.0,
            maximum_steps=10,
            maximum_evaluations=3,
        ),
        args=target,
    )
    assert not bool(zero_remaining.successful)
    assert int(zero_remaining.diagnostics.residual_evaluations) == 3
    assert int(zero_remaining.diagnostics.linear_solves) == 0

    # Backtracking problem where alpha=1.0 fails validity and needs halving,
    # while maximum_evaluations=4 leaves only 1 defect-correction evaluation.
    constrained_problem = nl.NonlinearSystemProblem(
        lambda state, target: state * state - target,
        validity=lambda state, residual, aux, target: jnp.all(state < boundary),
        problem_id="defect-backtrack-budget",
    )
    tight_backtrack = eqx.filter_jit(
        lambda start, rhs: execution.solve(
            constrained_problem,
            start,
            nl.NewtonKrylov(),
            nl.NonlinearTermination(
                absolute_residual=1e-12,
                relative_residual=0.0,
                maximum_steps=10,
                maximum_evaluations=4,
            ),
            args=rhs,
        )
    )(initial, target)
    assert not bool(tight_backtrack.successful)
    assert int(tight_backtrack.diagnostics.residual_evaluations) == 4
    assert int(tight_backtrack.diagnostics.domain_failures) == 1
    assert int(tight_backtrack.diagnostics.accepted_steps) == 0

    # Multi-sweep rotated ill-conditioned system capped below full 3-sweep cost.
    c = jnp.asarray(0.6, dtype=jnp.float64)
    s = jnp.asarray(0.8, dtype=jnp.float64)
    rotation = jnp.asarray([[c, -s], [s, c]], dtype=jnp.float64)
    matrix = (
        rotation @ jnp.diag(jnp.asarray([1.0, 1.0e-5], dtype=jnp.float64)) @ rotation.T
    )
    solution = jnp.asarray([1.3, -0.7], dtype=jnp.float64)
    rhs = matrix @ solution + 1.0e-6 * (solution**3)

    def ill_residual(state: jax.Array, target_val: jax.Array) -> jax.Array:
        mat = matrix.astype(state.dtype)
        cubic = jnp.asarray(1.0e-6, dtype=state.dtype) * (state**3)
        return mat @ state + cubic - target_val.astype(state.dtype)

    ill_problem = nl.NonlinearSystemProblem(ill_residual, problem_id="ill-budget")
    ill_init = jnp.asarray([1.0, -0.5], dtype=jnp.float64)
    one_sweep = nl.MixedPrecisionRootExecution(policy, defect_correction_steps=1).solve(
        ill_problem,
        ill_init,
        nl.NewtonKrylov(),
        nl.NonlinearTermination(
            absolute_residual=1e-12,
            relative_residual=0.0,
            maximum_steps=25,
        ),
        args=rhs,
    )
    assert not bool(one_sweep.successful)
    budget_cap = int(one_sweep.diagnostics.residual_evaluations)
    capped = eqx.filter_jit(
        lambda start, target_val: execution.solve(
            ill_problem,
            start,
            nl.NewtonKrylov(),
            nl.NonlinearTermination(
                absolute_residual=1e-12,
                relative_residual=0.0,
                maximum_steps=25,
                maximum_evaluations=budget_cap,
            ),
            args=target_val,
        )
    )(ill_init, rhs)
    assert not bool(capped.successful)
    assert int(capped.diagnostics.residual_evaluations) <= budget_cap


def test_mixed_precision_defect_correction_honors_step_limit() -> None:
    # Keep state_dtype="float64" (required to preserve certified linear-path step_limit)
    # and matching residual_dtype="float64" with a declared float32 model cast boundary.
    model_contract = phx.ComponentPrecisionContract(
        input_dtype="float64",
        parameter_dtype="float32",
        compute_dtype="float32",
        accumulation_dtype="float32",
        output_dtype="float64",
        absolute_error_floor=1e-13,
        cast_boundary_evidence=("input-downcast",),
    )
    policy = nl.NonlinearPrecisionPolicy(
        state_dtype="float64",
        residual_dtype="float64",
        model_dtype="float32",
        direction_dtype="float32",
        certificate_dtype="float64",
        components=(_component(phx.ComponentAuthority.MODEL, model_contract),),
    )
    initial_f32 = float(jnp.asarray(1.4142134, dtype=jnp.float32))
    initial = jnp.asarray([initial_f32], dtype=jnp.float64)
    target = jnp.asarray([2.0], dtype=jnp.float64)
    full_delta = float(jnp.sqrt(2.0) - initial[0])
    safe_ceiling = initial_f32 + 0.3 * full_delta

    def guarded_residual(state: jax.Array, limit: jax.Array) -> jax.Array:
        del limit
        checked_state = eqx.error_if(
            state,
            jnp.any(state > safe_ceiling),
            "defect correction exceeded certified step_limit",
        )
        return checked_state * checked_state - target.astype(checked_state.dtype)

    def bound_from_args(
        state: jax.Array, direction: jax.Array, limit: jax.Array
    ) -> jax.Array:
        del state, direction
        return limit

    problem = nl.NonlinearSystemProblem(
        guarded_residual,
        step_limit=bound_from_args,
        step_limit_id="quarter-step-bound",
        problem_id="defect-step-limit",
    )
    execution = nl.MixedPrecisionRootExecution(policy, defect_correction_steps=1)
    termination = nl.NonlinearTermination(
        absolute_residual=1e-12,
        relative_residual=0.0,
        maximum_steps=10,
    )
    solve_jitted = eqx.filter_jit(
        lambda limit: execution.solve(
            problem,
            initial,
            nl.NewtonKrylov(),
            termination,
            args=limit,
        )
    )

    capped = solve_jitted(jnp.asarray(0.25, dtype=jnp.float64))
    assert not bool(capped.successful)
    assert int(capped.diagnostics.accepted_steps) == 1
    assert int(capped.diagnostics.domain_failures) == 0
    assert int(capped.diagnostics.nonfinite_trials) == 0
    assert jnp.allclose(
        capped.state,
        initial + 0.25 * full_delta,
        rtol=1e-5,
        atol=1e-12,
    )

    # Zero, negative, or above-one step limits refuse the defect step without trials.
    for bad_bound in (0.0, -0.2, 1.5):
        refused = solve_jitted(jnp.asarray(bad_bound, dtype=jnp.float64))
        assert not bool(refused.successful)
        assert jnp.array_equal(refused.state, initial)
        assert int(refused.diagnostics.accepted_steps) == 0
        assert int(refused.diagnostics.domain_failures) == 1
        assert int(refused.diagnostics.nonfinite_trials) == 0

    # Non-finite step limit refuses the defect step and records a non-finite trial.
    nan_refused = solve_jitted(jnp.asarray(jnp.nan, dtype=jnp.float64))
    assert not bool(nan_refused.successful)
    assert jnp.array_equal(nan_refused.state, initial)
    assert int(nan_refused.diagnostics.accepted_steps) == 0
    assert int(nan_refused.diagnostics.domain_failures) == 0
    assert int(nan_refused.diagnostics.nonfinite_trials) == 1


def test_mixed_precision_defect_correction_accumulates_domain_and_nonfinite_failures() -> (
    None
):
    policy = nl.NonlinearPrecisionPolicy(
        model_dtype="float32",
        direction_dtype="float32",
        certificate_dtype="float64",
    )
    initial_f32 = float(jnp.asarray(1.4142134, dtype=jnp.float32))
    boundary = float(jnp.asarray(1.4142135, dtype=jnp.float32))
    initial = jnp.asarray([initial_f32], dtype=jnp.float64)
    target = jnp.asarray([2.0], dtype=jnp.float64)
    execution = nl.MixedPrecisionRootExecution(policy, defect_correction_steps=1)
    termination = nl.NonlinearTermination(
        absolute_residual=1e-12,
        relative_residual=0.0,
        maximum_steps=10,
    )

    # Full defect step (alpha=1.0 -> ~1.41421356) violates domain validity;
    # halved step (alpha=0.5 -> ~1.41421349) is valid and accepted.
    domain_problem = nl.NonlinearSystemProblem(
        lambda state, rhs: state * state - rhs,
        validity=lambda state, residual, aux, rhs: jnp.all(state < boundary),
        problem_id="defect-domain-failure",
    )
    domain_result = eqx.filter_jit(
        lambda start, rhs: execution.solve(
            domain_problem,
            start,
            nl.NewtonKrylov(),
            termination,
            args=rhs,
        )
    )(initial, target)
    assert int(domain_result.diagnostics.domain_failures) == 1
    assert int(domain_result.diagnostics.nonfinite_trials) == 0
    assert int(domain_result.diagnostics.accepted_steps) == 1
    assert float(domain_result.state[0]) < boundary
    assert float(domain_result.state[0]) > initial_f32

    # Full defect step returns NaN; halved step returns finite residual and accepts.
    def nan_past_threshold(state: jax.Array, rhs: jax.Array) -> jax.Array:
        res = state * state - rhs
        return jnp.where(state >= boundary, jnp.nan, res)

    nonfinite_problem = nl.NonlinearSystemProblem(
        nan_past_threshold,
        problem_id="defect-nonfinite-trial",
    )
    nonfinite_result = eqx.filter_jit(
        lambda start, rhs: execution.solve(
            nonfinite_problem,
            start,
            nl.NewtonKrylov(),
            termination,
            args=rhs,
        )
    )(initial, target)
    assert int(nonfinite_result.diagnostics.nonfinite_trials) == 1
    assert int(nonfinite_result.diagnostics.domain_failures) == 0
    assert int(nonfinite_result.diagnostics.accepted_steps) == 1
    assert float(nonfinite_result.state[0]) < boundary
    assert float(nonfinite_result.state[0]) > initial_f32
