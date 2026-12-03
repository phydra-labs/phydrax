#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState
from phydrax.applications.battery import _qualification
from phydrax.applications.battery._experiment import (
    BatteryDAESolvePlan,
    BatteryExperimentPlan,
    BatteryODESolvePlan,
    BatteryOutputPlan,
    prepare_battery_experiment,
    run_battery_experiment,
)
from phydrax.applications.battery._protocol import (
    BatteryProtocolPlan,
    BatteryProtocolValues,
    CurrentStepPlan,
    CurrentStopGuard,
    RestStepPlan,
    VoltageStopGuard,
)
from phydrax.applications.battery._results import BatteryModelOutput, BatteryRunStatus
from phydrax.dynamics import DAEStructure, DifferentialAlgebraicSystem
from phydrax.qualification import CapabilityProfile, SupportTuple
from phydrax.solver import (
    ClipStepSizeController,
    ConstantStepSize,
    DAEAdaptivePolicy,
    DAESolvePolicy,
    DAETerminationStatus,
    DifferentialAlgebraicProblem,
    DifferentialProblem,
    DiffraxMethod,
    Euler,
    ForwardModeAdjoint,
    FrozenScheduleReplayAdjoint,
    HybridGuardPlan,
    Kvaerno5,
    PIDController,
    solve_differential,
    StepTo,
    Tsit5,
)


class _ScalarLedger(StrictModule):
    successful: jax.Array


class RampAdapter(StrictModule, NonTrainableState):
    model_id: str = eqx.field(static=True)
    equation_form: str = eqx.field(static=True)
    observable_names: tuple[str, ...] = eqx.field(static=True)
    observable_units: tuple[str, ...] = eqx.field(static=True)
    domain_upper: float = eqx.field(static=True)
    time_gain: float = eqx.field(static=True)
    voltage_current_gain: float = eqx.field(static=True)
    ledger_valid: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        equation_form: Any = "ode",
        domain_upper: Any = jnp.inf,
        voltage_current_gain: Any = 0.0,
        ledger_valid: Any = True,
        time_gain: float = 0.0,
    ) -> None:
        self.model_id = f"test:ramp:{equation_form}"
        self.equation_form = equation_form
        self.observable_names = (
            "voltage_v",
            "temperature_k",
            "stoichiometry:positive",
        )
        self.observable_units = ("V", "K", "1")
        self.domain_upper = float(domain_upper)
        self.voltage_current_gain = float(voltage_current_gain)
        self.ledger_valid = bool(ledger_valid)
        self.time_gain = time_gain

    def prepare(self, /) -> Any:
        return self.model_id

    def initial_state(
        self, prepared_model: Any, parameters: Any, initial_condition: Any, /
    ) -> Any:
        assert prepared_model == self.model_id
        del parameters
        return {"charge": jnp.asarray(initial_condition)}

    def problem(
        self, prepared_model: Any, initial_state: Any, runtime_inputs: Any, /
    ) -> Any:
        assert prepared_model == self.model_id

        def drift(time: Any, state: Any, runtime: Any) -> Any:
            return {
                "charge": jnp.asarray(
                    (runtime.current(time, state["charge"]) + self.time_gain * time,),
                    dtype=state["charge"].dtype,
                )
            }

        return DifferentialProblem(
            drift,
            initial_state,
            t0=runtime_inputs.input_policy.times[0],
            t1=runtime_inputs.input_policy.times[-1],
            args=runtime_inputs,
            problem_id=f"{self.model_id}:problem",
        )

    def observe(
        self, prepared_model: Any, times_s: Any, states: Any, runtime_inputs: Any, /
    ) -> Any:
        assert prepared_model == self.model_id
        charge = jnp.asarray(states["charge"])[..., 0]
        current = (
            runtime_inputs.observed_current(times_s)
            if jnp.asarray(times_s).shape == ()
            else jax.vmap(runtime_inputs.observed_current)(times_s)
        )
        voltage = charge + self.voltage_current_gain * current
        values = jnp.stack(
            (voltage, 300.0 + jnp.zeros_like(charge), charge / 10.0), axis=-1
        )
        return BatteryModelOutput(
            values, jnp.isfinite(charge) & (charge <= self.domain_upper)
        )

    def ledger(
        self, prepared_model: Any, native_solution: Any, runtime_inputs: Any, /
    ) -> Any:
        assert prepared_model == self.model_id
        del runtime_inputs
        return _ScalarLedger(jnp.asarray(self.ledger_valid))


def _candidate(*, dae: Any = False) -> Any:
    model_id = "test:battery:algebraic-voltage" if dae else "test:ramp:ode"
    support = SupportTuple(
        "battery.simulation",
        {"model_id": model_id, "equation_form": "dae" if dae else "ode"},
    )
    return CapabilityProfile(
        f"battery.test-{'dae' if dae else 'ramp'}.candidate",
        "phydrax-tests",
        "candidate",
        (support,),
        released=False,
    ), support


@pytest.fixture(autouse=True)
def _register_synthetic_candidates(monkeypatch: Any) -> None:
    monkeypatch.setattr(
        _qualification,
        "BATTERY_CANDIDATE_PROFILES",
        _qualification.BATTERY_CANDIDATE_PROFILES
        + (_candidate()[0], _candidate(dae=True)[0]),
    )


class AlgebraicVoltageAdapter(StrictModule, NonTrainableState):
    model_id: str = eqx.field(static=True, default="test:battery:algebraic-voltage")
    equation_form: str = eqx.field(static=True, default="dae")
    observable_names: tuple[str, ...] = eqx.field(
        static=True, default=("voltage_v", "charge_c")
    )
    observable_units: tuple[str, ...] = eqx.field(static=True, default=("V", "C"))
    native_guard: bool = eqx.field(static=True, default=False)

    def prepare(self, /) -> Any:
        def residual(time: Any, state: Any, rate: Any, runtime: Any) -> Any:
            current = runtime.current(time, state)
            return jnp.stack((rate[0] - current, state[1] - state[0] - 2.0 * current))

        return DifferentialAlgebraicSystem(
            residual,
            state_shape=(2,),
            structure=DAEStructure(("differential", "algebraic")),
            system_id="test:battery:algebraic-voltage",
        )

    def native_guards(self, prepared_model: Any, /) -> Any:
        del prepared_model
        if not self.native_guard:
            return ()
        return (
            HybridGuardPlan(
                lambda time, state, runtime: 5.5 - state[0],
                direction=-1,
                terminal=True,
                guard_id="test:battery:charge-upper",
            ),
        )

    def initial_state(
        self, prepared_model: Any, parameters: Any, initial_condition: Any, /
    ) -> Any:
        del prepared_model, parameters
        charge = jnp.asarray(initial_condition)
        return jnp.stack((charge, charge))

    def problem(
        self, prepared_model: Any, initial_state: Any, runtime_inputs: Any, /
    ) -> Any:
        return DifferentialAlgebraicProblem(
            prepared_model,
            initial_state,
            args=runtime_inputs,
            problem_id="test:battery:algebraic-voltage:problem",
        )

    def observe(
        self, prepared_model: Any, times_s: Any, states: Any, runtime_inputs: Any, /
    ) -> Any:
        del prepared_model, times_s, runtime_inputs
        return BatteryModelOutput(
            jnp.stack((states[..., 1], states[..., 0]), axis=-1),
            jnp.all(jnp.isfinite(states), axis=-1),
        )

    def ledger(
        self, prepared_model: Any, native_solution: Any, runtime_inputs: Any, /
    ) -> Any:
        del prepared_model, runtime_inputs
        defect = (
            native_solution.states[:, 1]
            - native_solution.states[:, 0]
            - 2.0 * native_solution.forcing_currents_a
        )
        return _ScalarLedger(
            jnp.all((~native_solution.valid) | (jnp.abs(defect) < 1.0e-6))
        )


def _dae_experiment(
    protocol: Any, save_times: Any, *, native_guard: Any = False, adaptive: Any = False
) -> Any:
    adapter = AlgebraicVoltageAdapter(native_guard=native_guard)
    guard_ids = tuple(
        guard.guard_id for guard in adapter.native_guards(adapter.prepare())
    )
    profile, support = _candidate(dae=True)
    return BatteryExperimentPlan(
        # ty: ignore[invalid-argument-type]
        adapter,
        protocol,
        BatteryOutputPlan(("charge_c", "voltage_v", "current_a")),
        BatteryDAESolvePlan(
            DAESolvePolicy(
                adaptive=DAEAdaptivePolicy() if adaptive else None,
            ),
            guard_ids=guard_ids,
        ),
        jnp.asarray(save_times),
        profile,
        support,
    ).prepare()


def _event_protocol(*, node_side: Any = "left") -> Any:
    return BatteryProtocolPlan(
        (
            CurrentStepPlan(1.0),
            CurrentStepPlan(
                2.0,
                stop_guards=(VoltageStopGuard("below"),),
            ),
        ),
        node_side=node_side,
    )


def _experiment(
    protocol: Any, solve_plan: Any, *, model: Any = None, save_times: Any = None
) -> Any:
    profile, support = _candidate()
    return BatteryExperimentPlan(
        # ty: ignore[invalid-argument-type]
        RampAdapter() if model is None else model,
        protocol,
        BatteryOutputPlan(("voltage_v", "current_a", "temperature_k")),
        solve_plan,
        jnp.asarray(
            (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0)
            if save_times is None
            else save_times
        ),
        profile,
        support,
    )


def _explicit_segmented_reference() -> Any:
    def first(time: Any, state: Any, args: Any) -> Any:
        del time, args
        return jnp.ones_like(state)

    first_problem = DifferentialProblem(
        first,
        jnp.asarray((4.0,)),
        t0=0.0,
        t1=1.0,
        problem_id="test:ramp:segment-one",
    )
    first_solution = solve_differential(
        first_problem,
        save_times=jnp.asarray((0.0, 0.5, 1.0)),
        solver=Tsit5(),
        dt0=0.8,
    )

    def second(time: Any, state: Any, args: Any) -> Any:
        del time, args
        return -2.0 * jnp.ones_like(state)

    second_problem = DifferentialProblem(
        second,
        first_solution.states[-1],
        t0=1.0,
        t1=1.5,
        problem_id="test:ramp:segment-two",
    )
    second_solution = solve_differential(
        second_problem,
        save_times=jnp.asarray((1.0, 1.25, 1.5)),
        solver=Tsit5(),
        dt0=0.4,
    )
    return jnp.concatenate((first_solution.states[:, 0], second_solution.states[1:, 0]))


def test_adaptive_battery_experiment_matches_segmented_event_reference() -> None:
    protocol = _event_protocol(node_side="left")
    solve_plan = BatteryODESolvePlan(
        solver=Tsit5(),
        stepsize_controller=PIDController(rtol=1.0e-8, atol=1.0e-10),
        dt0=2.5,
        event_relative_tolerance=1.0e-9,
        event_absolute_tolerance=1.0e-10,
    )
    prepared = prepare_battery_experiment(_experiment(protocol, solve_plan))
    values = BatteryProtocolValues(
        protocol, jnp.asarray((1.0, -2.0)), jnp.asarray((4.0,))
    )
    result = run_battery_experiment(prepared, (), jnp.asarray((4.0,)), values)

    assert isinstance(prepared.stepsize_controller, ClipStepSizeController)
    np.testing.assert_allclose(prepared.transition_times_s, np.asarray((0.0, 1.0, 3.0)))
    expected_prefix = _explicit_segmented_reference()
    np.testing.assert_allclose(result.outputs.values[:5, 0], expected_prefix, rtol=2.0e-6)
    np.testing.assert_allclose(result.outputs.values[2, 1], 1.0)
    np.testing.assert_allclose(result.termination.time_s, 1.5, atol=2.0e-6)
    assert result.termination.reason == "voltage-below"
    assert bool(result.native_solution.backend_successful)
    assert int(result.application_status) == int(BatteryRunStatus.SUCCESS)
    np.testing.assert_array_equal(
        result.outputs.valid,
        np.asarray((True, True, True, True, True, False, False, False)),
    )
    np.testing.assert_allclose(result.outputs.values[5:], 0.0)
    assert np.all(np.isinf(np.asarray(result.outputs.times_s[5:])))


def test_fixed_battery_experiment_captures_voltage_stop() -> None:
    protocol = _event_protocol()
    fixed = BatteryODESolvePlan(
        solver=Tsit5(),
        stepsize_controller=StepTo(ts=jnp.asarray((0.0, 1.0, 2.0, 3.0))),
    )
    prepared = prepare_battery_experiment(_experiment(protocol, fixed))
    values = BatteryProtocolValues(
        protocol, jnp.asarray((1.0, -2.0)), jnp.asarray((4.0,))
    )
    result = prepared.run((), jnp.asarray((4.0,)), values)
    np.testing.assert_allclose(result.termination.time_s, 1.5, atol=2.0e-6)
    assert result.termination.reason == "voltage-below"

    unaligned = BatteryODESolvePlan(
        solver=Tsit5(),
        stepsize_controller=StepTo(ts=jnp.asarray((0.0, 0.75, 1.5, 3.0))),
    )
    with pytest.raises(ValueError, match="every protocol transition"):
        prepare_battery_experiment(_experiment(protocol, unaligned))


def test_battery_protocol_discontinuous_current_preserves_guard_direction() -> None:
    protocol = BatteryProtocolPlan(
        (
            CurrentStepPlan(
                1.0,
                stop_guards=(
                    CurrentStopGuard("below"),
                    VoltageStopGuard("below"),
                ),
            ),
            CurrentStepPlan(1.0),
        ),
        node_side="left",
    )
    fixed = BatteryODESolvePlan(
        solver=Tsit5(),
        stepsize_controller=StepTo(ts=jnp.asarray((0.0, 1.0, 2.0))),
    )
    prepared = _experiment(
        protocol,
        fixed,
        model=RampAdapter(voltage_current_gain=1.0),
        save_times=(0.0, 1.0, 2.0),
    ).prepare()
    values = BatteryProtocolValues(
        protocol,
        jnp.asarray((1.0, -2.0)),
        jnp.asarray((0.0, 4.5)),
    )
    result = prepared.run((), jnp.asarray((4.0,)), values)
    assert not bool(result.termination.terminated)
    assert result.termination.reason == "completed"
    np.testing.assert_allclose(result.outputs.values[1, :2], np.asarray((6.0, 1.0)))
    np.testing.assert_allclose(result.native_solution.times, np.asarray((0.0, 1.0, 2.0)))
    for threshold in (3.0, 3.5):
        protocol = BatteryProtocolPlan(
            (
                CurrentStepPlan(1.0),
                CurrentStepPlan(1.0, stop_guards=(VoltageStopGuard("below"),)),
            ),
            node_side="left",
        )
        solve_plan = BatteryODESolvePlan(
            solver=Euler(),
            stepsize_controller=StepTo(ts=jnp.asarray((0.0, 0.5, 1.0, 1.5, 2.0))),
        )
        result = (
            _experiment(
                protocol,
                solve_plan,
                model=RampAdapter(voltage_current_gain=2.0),
                save_times=(0.0, 0.5, 1.0, 1.5, 2.0),
            )
            .prepare()
            .run(
                (),
                jnp.asarray((4.0,)),
                # ty: ignore[invalid-argument-type]
                BatteryProtocolValues(protocol, (1.0, -1.0), (threshold,)),
            )
        )
        assert bool(result.successful)
        assert result.termination.reason == "voltage-below"
        np.testing.assert_array_equal(result.termination.time_s, 1.0)
        np.testing.assert_array_equal(result.termination.protocol_step_index, 1)
        np.testing.assert_array_equal(
            result.outputs.valid, (True, True, True, False, False)
        )
        np.testing.assert_allclose(result.outputs.values[2], (7.0, 1.0, 300.0))
        assert not bool(result.termination.derivative_valid)
        assert int(result.native_solution.stats["num_accepted_steps"]) == 2
    for fixed in (False, True):
        for threshold in (4.0, 4.5):
            protocol = BatteryProtocolPlan(
                (CurrentStepPlan(1.0, stop_guards=(VoltageStopGuard("below"),)),)
            )
            solve_plan = (
                BatteryODESolvePlan(
                    solver=Euler(),
                    stepsize_controller=StepTo(ts=jnp.asarray((0.0, 0.5, 1.0))),
                )
                if fixed
                else BatteryODESolvePlan(dt0=0.2)
            )
            result = (
                _experiment(
                    protocol,
                    solve_plan,
                    save_times=(0.0, 0.5, 1.0),
                )
                .prepare()
                .run(
                    (),
                    jnp.asarray((4.0,)),
                    # ty: ignore[invalid-argument-type]
                    BatteryProtocolValues(protocol, (1.0,), (threshold,)),
                )
            )
            assert bool(result.successful)
            assert result.termination.reason == "voltage-below"
            np.testing.assert_array_equal(result.termination.time_s, 0.0)
            np.testing.assert_array_equal(result.outputs.valid, (True, False, False))
            np.testing.assert_allclose(result.outputs.values[0], (4.0, 1.0, 300.0))
            assert not bool(result.termination.derivative_valid)
            assert int(result.native_solution.stats["num_accepted_steps"]) == 0


def test_dae_contracts() -> None:
    for adaptive in (False, True):
        for node_side, boundary_voltage, boundary_current in (
            ("left", 7.0, 1.0),
            ("right", 5.0, 0.0),
        ):
            protocol = BatteryProtocolPlan(
                (CurrentStepPlan(1.0), RestStepPlan(1.0)),
                node_side=node_side,
            )
            prepared = _dae_experiment(
                protocol, (0.0, 0.5, 1.0, 1.5, 2.0), adaptive=adaptive
            )
            # ty: ignore[invalid-argument-type]
            result = prepared.run(
                (), jnp.asarray(4.0), BatteryProtocolValues(protocol, (1.0,))
            )
            assert bool(result.successful)
            np.testing.assert_allclose(
                result.outputs.values,
                (
                    (4.0, 6.0, 1.0),
                    (4.5, 6.5, 1.0),
                    (5.0, boundary_voltage, boundary_current),
                    (5.0, 5.0, 0.0),
                    (5.0, 5.0, 0.0),
                ),
                atol=1.0e-6,
            )
            restart = result.native_solution.replay.restarts[0]
            np.testing.assert_array_equal(
                restart.initialization.state[0], restart.state_before[0]
            )
            np.testing.assert_allclose(
                restart.initialization.state, (5.0, 5.0), atol=1.0e-6
            )
            np.testing.assert_allclose(
                restart.initialization.state_rate[0], 0.0, atol=1.0e-6
            )
            np.testing.assert_allclose(restart.state_rate_before[0], 1.0, atol=1.0e-6)
            np.testing.assert_array_equal(restart.initialization.state_correction[0], 0.0)
    for node_side in ("left", "right"):
        protocol = BatteryProtocolPlan(
            (CurrentStepPlan(0.1), RestStepPlan(0.1)),
            node_side=node_side,
        )
        save_times = jnp.linspace(0.0, 0.2, 21)
        prepared = _dae_experiment(protocol, save_times)
        # ty: ignore[invalid-argument-type]
        result = prepared.run(
            (), jnp.asarray(4.0), BatteryProtocolValues(protocol, (1.0,))
        )
        assert bool(result.successful)
        np.testing.assert_array_equal(result.outputs.times_s, save_times)
        expected_charge = 4.0 + np.minimum(np.asarray(save_times), 0.1)
        expected_current = (np.arange(21) < (11 if node_side == "left" else 10)).astype(
            "float64"
        )
        np.testing.assert_allclose(
            result.outputs.values,
            np.stack(
                (
                    expected_charge,
                    expected_charge + 2.0 * expected_current,
                    expected_current,
                ),
                axis=-1,
            ),
            atol=1.0e-6,
        )
        np.testing.assert_array_equal(
            result.native_solution.replay.restarts[0].time_s,
            protocol.boundary_times_s[1],
        )
    protocol = BatteryProtocolPlan(
        (
            CurrentStepPlan(1.0),
            CurrentStepPlan(2.0, stop_guards=(VoltageStopGuard("below"),)),
        )
    )
    result = _dae_experiment(protocol, np.arange(0.0, 3.25, 0.25)).run(
        (),
        jnp.asarray(4.0),
        # ty: ignore[invalid-argument-type]
        BatteryProtocolValues(protocol, (1.0, -1.0), (2.5,)),
    )
    assert bool(result.successful)
    assert bool(result.native_solution.successful)
    assert not bool(jnp.all(result.native_solution.valid))
    assert int(result.native_solution.termination_status) == int(
        DAETerminationStatus.EVENT_TERMINATED
    )
    assert result.termination.reason == "voltage-below"
    np.testing.assert_allclose(result.termination.time_s, 1.5, atol=1.0e-6)
    np.testing.assert_allclose(result.outputs.values[6], (4.5, 2.5, -1.0), atol=1.0e-6)
    assert not bool(jnp.any(result.outputs.valid[7:]))
    for adaptive in (False, True):
        protocol = BatteryProtocolPlan(
            (
                CurrentStepPlan(1.0, stop_guards=(VoltageStopGuard("below"),)),
                RestStepPlan(1.0),
            )
        )
        result = _dae_experiment(
            protocol, (0.0, 0.5, 1.0, 1.5, 2.0), adaptive=adaptive
        ).run(
            (),
            jnp.asarray(4.0),
            # ty: ignore[invalid-argument-type]
            BatteryProtocolValues(protocol, (1.0,), (6.0,)),
        )
        assert bool(result.successful)
        assert bool(result.termination.terminated)
        np.testing.assert_array_equal(result.termination.time_s, 0.0)
        np.testing.assert_array_equal(
            result.outputs.valid, (True, False, False, False, False)
        )
        np.testing.assert_allclose(result.outputs.values[0], (4.0, 6.0, 1.0), atol=1.0e-6)
        assert not bool(result.native_solution.replay.derivative_valid)
        assert int(result.native_solution.segments[0].step_history.count) == 0
        np.testing.assert_array_equal(
            result.native_solution.replay.segment_active, (True, False)
        )
    protocol = BatteryProtocolPlan((CurrentStepPlan(2.0),))
    prepared = _dae_experiment(protocol, np.arange(0.0, 2.25, 0.25), native_guard=True)
    # ty: ignore[invalid-argument-type]
    result = prepared.run((), jnp.asarray(4.0), BatteryProtocolValues(protocol, (1.0,)))
    assert bool(result.successful)
    assert result.termination.reason == prepared.native_guards[0].guard_id
    np.testing.assert_allclose(result.termination.time_s, 1.5, atol=1.0e-6)
    np.testing.assert_allclose(result.outputs.values[6], (5.5, 7.5, 1.0), atol=1.0e-6)
    protocol = BatteryProtocolPlan(
        (
            CurrentStepPlan(1.0),
            CurrentStepPlan(1.0, stop_guards=(VoltageStopGuard("below"),)),
        ),
        node_side="left",
    )
    result = _dae_experiment(protocol, (0.0, 0.5, 1.0, 1.5, 2.0)).run(
        (),
        jnp.asarray(4.0),
        # ty: ignore[invalid-argument-type]
        BatteryProtocolValues(protocol, (1.0, -1.0), (3.0,)),
    )
    assert bool(result.successful)
    np.testing.assert_array_equal(result.termination.time_s, 1.0)
    np.testing.assert_allclose(result.outputs.values[2], (5.0, 7.0, 1.0), atol=1.0e-6)
    event = result.native_solution.segments[1].events
    np.testing.assert_allclose(event.states_before[0], (5.0, 3.0), atol=1.0e-6)
    assert not bool(result.native_solution.replay.derivative_valid)
    assert not bool(jnp.any(result.outputs.valid[3:]))


def test_transition_normalization_retains_distinct_nearby_save_nodes() -> None:
    protocol = BatteryProtocolPlan((CurrentStepPlan(0.1), RestStepPlan(0.1)))
    boundary = protocol.boundary_times_s[1]
    offset = 64.0 * np.finfo(boundary.dtype).eps * boundary
    save_times = jnp.asarray((0.0, boundary - offset, boundary + offset, 0.2))
    prepared = _dae_experiment(protocol, save_times)
    np.testing.assert_array_equal(
        prepared.integration_time_grid.times[prepared.save_indices],
        save_times,
    )
    np.testing.assert_array_equal(
        prepared.integration_time_grid.times,
        jnp.asarray((0.0, boundary - offset, boundary, boundary + offset, 0.2)),
    )


def test_finite_native_trajectory_fails_when_model_ledger_fails() -> None:
    protocol = BatteryProtocolPlan((CurrentStepPlan(1.0),))
    result = (
        _experiment(
            protocol,
            BatteryODESolvePlan(dt0=0.2),
            model=RampAdapter(ledger_valid=False),
            save_times=(0.0, 0.5, 1.0),
        )
        .prepare()
        # ty: ignore[invalid-argument-type]
        .run((), jnp.asarray((4.0,)), BatteryProtocolValues(protocol, (1.0,)))
    )
    assert bool(result.native_solution.backend_successful)
    assert bool(jnp.all(result.outputs.valid))
    assert int(result.application_status) == int(BatteryRunStatus.MODEL_LEDGER_FAILED)
    assert not bool(result.successful)


def test_domain_and_native_failures_are_distinct_fail_closed_statuses() -> None:
    protocol = BatteryProtocolPlan((CurrentStepPlan(1.0), RestStepPlan(2.0)))
    values = BatteryProtocolValues(protocol, jnp.asarray((1.0,)))
    domain_plan = BatteryODESolvePlan(dt0=0.2)
    domain_experiment = _experiment(
        protocol,
        domain_plan,
        model=RampAdapter(domain_upper=4.25),
        save_times=(0.0, 0.5, 1.0, 2.0, 3.0),
    ).prepare()
    domain_result = domain_experiment.run((), jnp.asarray((4.0,)), values)
    assert int(domain_result.application_status) == int(BatteryRunStatus.DOMAIN_ERROR)

    failure_plan = BatteryODESolvePlan(dt0=0.1, maximum_steps=1)
    failure_experiment = _experiment(
        protocol,
        failure_plan,
        save_times=(0.0, 0.5, 1.0, 2.0, 3.0),
    ).prepare()
    failure_result = failure_experiment.run((), jnp.asarray((4.0,)), values)
    assert int(failure_result.application_status) == int(
        BatteryRunStatus.NATIVE_SOLVE_FAILED
    )


def test_result_provenance_is_exactly_bound_to_preparation_and_candidate() -> None:
    protocol = BatteryProtocolPlan((CurrentStepPlan(1.0), RestStepPlan(2.0)))
    prepared = _experiment(
        protocol,
        BatteryODESolvePlan(dt0=0.2),
        save_times=(0.0, 3.0),
    ).prepare()
    parameters = jnp.asarray((1.0,))
    result = prepared.run(
        parameters,
        jnp.asarray((4.0,)),
        BatteryProtocolValues(protocol, jnp.asarray((0.5,))),
    )
    changed_current = prepared.run(
        parameters,
        jnp.asarray((4.0,)),
        BatteryProtocolValues(protocol, jnp.asarray((0.75,))),
    )
    changed_initial = prepared.run(
        parameters,
        jnp.asarray((4.5,)),
        BatteryProtocolValues(protocol, jnp.asarray((0.5,))),
    )
    changed_parameters = prepared.run(
        jnp.asarray((2.0,)),
        jnp.asarray((4.0,)),
        BatteryProtocolValues(protocol, jnp.asarray((0.5,))),
    )
    assert result.experiment_plan_id == prepared.plan.experiment_plan_id
    assert result.preparation_id == prepared.preparation_id
    assert result.protocol_id == protocol.protocol_id
    assert result.model_id == prepared.plan.model.model_id
    assert result.profile_id == prepared.plan.capability_profile.profile_id
    assert result.support_tuple_id == prepared.plan.support_tuple.support_tuple_id
    assert result.problem_id == result.native_solution.problem_id
    assert result.require_evidence_identity() == result.run_id
    assert result.protocol_values_digest != changed_current.protocol_values_digest
    assert result.initial_state_digest != changed_initial.initial_state_digest
    assert result.parameters_digest != changed_parameters.parameters_digest
    assert (
        len(
            {
                result.run_id,
                changed_current.run_id,
                changed_initial.run_id,
                changed_parameters.run_id,
            }
        )
        == 4
    )
    np.testing.assert_allclose(result.native_solution.times, np.asarray((0.0, 1.0, 3.0)))
    np.testing.assert_allclose(result.outputs.times_s, np.asarray((0.0, 3.0)))


def test_unsupported_controller_and_outputs_are_refused_before_execution() -> None:
    with pytest.raises(ValueError, match="adaptive controllers or explicit"):
        BatteryODESolvePlan(
            solver=Tsit5(),
            stepsize_controller=ConstantStepSize(),
            dt0=0.1,
        )
    protocol = BatteryProtocolPlan((CurrentStepPlan(1.0),))
    profile, support = _candidate()
    plan = BatteryExperimentPlan(
        # ty: ignore[invalid-argument-type]
        RampAdapter(),
        protocol,
        BatteryOutputPlan(("power_w",)),
        BatteryODESolvePlan(dt0=0.1),
        jnp.asarray((0.0, 1.0)),
        profile,
        support,
    )
    with pytest.raises(ValueError, match="power_w"):
        plan.prepare()


def test_failed_active_dae_segment_invalidates_replay_derivatives() -> None:
    protocol = BatteryProtocolPlan((CurrentStepPlan(1.0),))
    profile, support = _candidate(dae=True)
    prepared = BatteryExperimentPlan(
        # ty: ignore[invalid-argument-type]
        AlgebraicVoltageAdapter(),
        protocol,
        BatteryOutputPlan(("charge_c", "voltage_v", "current_a")),
        BatteryDAESolvePlan(
            DAESolvePolicy(
                adaptive=DAEAdaptivePolicy(
                    initial_step=0.1,
                    maximum_step=0.1,
                    maximum_accepted_steps=1,
                    maximum_attempts=1,
                )
            ),
        ),
        jnp.asarray((0.0, 1.0)),
        profile,
        support,
    ).prepare()
    # ty: ignore[invalid-argument-type]
    result = prepared.run((), jnp.asarray(4.0), BatteryProtocolValues(protocol, (1.0,)))
    assert bool(result.native_solution.initialization.valid)
    assert not bool(result.successful)
    assert not bool(result.native_solution.replay.successful)
    assert not bool(result.native_solution.replay.derivative_valid)


def test_ode_stepto_multi_segment_is_device_jittable_and_differentiable() -> None:
    protocol = BatteryProtocolPlan(
        (CurrentStepPlan(1.0), RestStepPlan(0.5), CurrentStepPlan(1.5)),
        node_side="left",
    )
    solve_plan = BatteryODESolvePlan(
        solver=Tsit5(),
        stepsize_controller=StepTo(ts=jnp.asarray((0.0, 0.5, 1.0, 1.5, 2.25, 3.0))),
        adjoint=FrozenScheduleReplayAdjoint(),
    )
    prepared = _experiment(
        protocol,
        solve_plan,
        save_times=(0.0, 1.0, 1.5, 3.0),
    ).prepare()

    def terminal_voltage(currents: jax.Array) -> jax.Array:
        result = prepared.run(
            (),
            jnp.asarray((4.0,)),
            BatteryProtocolValues(protocol, currents),
        )
        return result.outputs.values[-1, 0]

    point = jnp.asarray((1.2, -0.8))
    compiled_val = jax.jit(terminal_voltage)(point)
    # charge(3.0) = 4.0 + 1.0 * 1.2 + 0.5 * 0.0 + 1.5 * (-0.8) = 4.0
    np.testing.assert_allclose(compiled_val, 4.0, atol=1.0e-10)
    val, grad = jax.jit(jax.value_and_grad(terminal_voltage))(point)
    np.testing.assert_allclose(val, 4.0, atol=1.0e-10)
    np.testing.assert_allclose(grad, np.asarray((1.0, 1.5)), atol=1.0e-10)
    jac = jax.jit(jax.jacfwd(terminal_voltage))(point)
    np.testing.assert_allclose(jac, np.asarray((1.0, 1.5)), atol=1.0e-10)


def test_ode_node_side_right_guard_before_transition_and_event_ift_gradient() -> None:
    # Guard owned by step 0 must still detect a crossing on [0.5, 1.0] even under
    # node_side="right", and event termination time must expose exact IFT sensitivity.
    protocol = BatteryProtocolPlan(
        (
            CurrentStepPlan(1.0, stop_guards=(VoltageStopGuard("below"),)),
            CurrentStepPlan(1.0),
        ),
        node_side="right",
    )
    solve_plan = BatteryODESolvePlan(
        solver=Tsit5(),
        stepsize_controller=PIDController(rtol=1.0e-9, atol=1.0e-11),
        adjoint=ForwardModeAdjoint(),
        dt0=0.5,
        event_relative_tolerance=1.0e-11,
        event_absolute_tolerance=1.0e-11,
    )
    prepared = _experiment(
        protocol,
        solve_plan,
        save_times=(0.0, 0.5, 1.0, 2.0),
    ).prepare()

    def stop_time(discharge_current: jax.Array) -> jax.Array:
        result = prepared.run(
            (),
            jnp.asarray((4.0,)),
            BatteryProtocolValues(
                protocol,
                jnp.stack((discharge_current, jnp.asarray(1.0))),
                jnp.asarray((3.2,)),
            ),
        )
        return result.termination.time_s

    # y(t) = 4.0 + I*t = 3.2 => t*(I) = -0.8 / I; dt*/dI = 0.8 / I^2.
    current = jnp.asarray(-1.0)
    t_star = jax.jit(stop_time)(current)
    dt_di = jax.jit(jax.jacfwd(stop_time))(current)
    np.testing.assert_allclose(t_star, 0.8, atol=1.0e-8)
    np.testing.assert_allclose(dt_di, 0.8, rtol=1.0e-6, atol=1.0e-6)


def test_ode_solve_plan_validation_and_implicit_solver_execution() -> None:
    with pytest.raises(TypeError, match="AbstractTemporalSolver"):
        BatteryODESolvePlan(solver="not-a-solver")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="AbstractTemporalAdjoint"):
        BatteryODESolvePlan(adjoint="not-an-adjoint")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="transition clipping"):
        BatteryODESolvePlan(
            stepsize_controller=ClipStepSizeController(
                PIDController(rtol=1.0e-6, atol=1.0e-8),
                step_ts=jnp.asarray((0.5,)),
            )
        )
    with pytest.raises(ValueError, match="StepTo requires dt0=None"):
        BatteryODESolvePlan(
            stepsize_controller=StepTo(ts=jnp.asarray((0.0, 1.0))),
            dt0=0.1,
        )
    with pytest.raises(ValueError, match="embedded error estimate"):
        BatteryODESolvePlan(solver=Euler())
    with pytest.raises(ValueError, match="finite and positive"):
        BatteryODESolvePlan(relative_tolerance=0.0)
    with pytest.raises(ValueError, match="maximum_steps must be positive"):
        BatteryODESolvePlan(maximum_steps=0)

    protocol = BatteryProtocolPlan((CurrentStepPlan(1.0), RestStepPlan(1.0)))
    stiff_plan = BatteryODESolvePlan(
        solver=Kvaerno5(),
        stepsize_controller=PIDController(rtol=1.0e-8, atol=1.0e-10),
        dt0=0.2,
    )
    prepared = _experiment(
        protocol,
        stiff_plan,
        save_times=(0.0, 0.5, 1.0, 1.5, 2.0),
    ).prepare()
    result = prepared.run(
        (),
        jnp.asarray((4.0,)),
        BatteryProtocolValues(protocol, jnp.asarray((1.0,))),
    )
    assert bool(result.successful)
    np.testing.assert_allclose(
        result.outputs.values[:, 0],
        np.asarray((4.0, 4.5, 5.0, 5.0, 5.0)),
        atol=1.0e-6,
    )


@pytest.mark.parametrize("currents", [(1.0,), (1.0, -2.0)], ids=["single", "scanned"])
def test_kvaerno_keeps_physical_stage_time_with_segment_held_current(
    currents: tuple[float, ...],
) -> None:
    protocol = BatteryProtocolPlan(tuple(CurrentStepPlan(1.0) for _ in currents))
    grid = tuple(float(i) for i in range(len(currents) + 1))
    solve_plan = BatteryODESolvePlan(solver=Kvaerno5(), stepsize_controller=StepTo(grid))
    prepared = _experiment(
        protocol, solve_plan, model=RampAdapter(time_gain=1.0), save_times=grid
    ).prepare()
    result = prepared.run(
        (), jnp.asarray((4.0,)), BatteryProtocolValues(protocol, jnp.asarray(currents))
    )

    assert bool(result.successful)
    # q' = I + t: the first interval adds 1.5 C; the second subtracts 0.5 C.
    expected = (4.0, 5.5, 5.0)[: len(grid)]
    np.testing.assert_allclose(result.outputs.values[:, 0], expected, atol=1e-10)


def test_diffrax_adaptive_battery_preserves_protocol_transitions() -> None:
    diffrax = pytest.importorskip("diffrax")
    protocol = BatteryProtocolPlan((CurrentStepPlan(1.0), CurrentStepPlan(1.0)))
    solve_plan = BatteryODESolvePlan(solver=DiffraxMethod(diffrax.Tsit5()), dt0=0.75)
    prepared = _experiment(protocol, solve_plan, save_times=(0.0, 1.0, 2.0)).prepare()
    result = prepared.run(
        (), jnp.asarray((4.0,)), BatteryProtocolValues(protocol, jnp.asarray((1.0, -2.0)))
    )

    assert bool(result.successful)
    np.testing.assert_allclose(result.outputs.values[:, 0], (4.0, 5.0, 3.0), atol=1e-8)


class _ParameterizedRampAdapter(StrictModule, NonTrainableState):
    """Smooth parameterized ODE adapter for multi-segment calibration gradient parity."""

    model_id: str = eqx.field(static=True, default="test:ramp:ode")
    equation_form: str = eqx.field(static=True, default="ode")
    observable_names: tuple[str, ...] = eqx.field(
        static=True, default=("voltage_v", "temperature_k", "stoichiometry:positive")
    )
    observable_units: tuple[str, ...] = eqx.field(static=True, default=("V", "K", "1"))
    voltage_current_gain: float = eqx.field(static=True, default=0.0)

    def prepare(self, /) -> Any:
        return self.model_id

    def initial_state(
        self, prepared_model: Any, parameters: Any, initial_condition: Any, /
    ) -> Any:
        assert prepared_model == self.model_id
        del parameters
        return {"charge": jnp.asarray(initial_condition)}

    def problem(
        self, prepared_model: Any, initial_state: Any, runtime_inputs: Any, /
    ) -> Any:
        assert prepared_model == self.model_id

        def drift(time: Any, state: Any, runtime: Any) -> Any:
            gain = runtime.parameters
            rate = gain * runtime.current(time, state["charge"]) - 0.1 * (
                state["charge"] - 4.0
            )
            return {"charge": rate}

        return DifferentialProblem(
            drift,
            initial_state,
            t0=runtime_inputs.input_policy.times[0],
            t1=runtime_inputs.input_policy.times[-1],
            args=runtime_inputs,
            problem_id=f"{self.model_id}:parameterized-problem",
        )

    def observe(
        self, prepared_model: Any, times_s: Any, states: Any, runtime_inputs: Any, /
    ) -> Any:
        assert prepared_model == self.model_id
        charge = jnp.asarray(states["charge"])[..., 0]
        current = (
            runtime_inputs.observed_current(times_s)
            if jnp.asarray(times_s).shape == ()
            else jax.vmap(runtime_inputs.observed_current)(times_s)
        )
        voltage = charge + self.voltage_current_gain * current
        values = jnp.stack(
            (voltage, 300.0 + jnp.zeros_like(charge), charge / 10.0), axis=-1
        )
        return BatteryModelOutput(values, jnp.isfinite(charge))

    def ledger(
        self, prepared_model: Any, native_solution: Any, runtime_inputs: Any, /
    ) -> Any:
        assert prepared_model == self.model_id
        del native_solution, runtime_inputs
        return _ScalarLedger(jnp.asarray(True))


def test_multi_segment_kvaerno5_matches_tsit5_with_gradients_and_stop_guards() -> None:
    # 1) 4-segment non-uniform protocol: primal trajectory & calibration gradients.
    protocol = BatteryProtocolPlan(
        (
            CurrentStepPlan(1.0),
            RestStepPlan(0.5),
            CurrentStepPlan(1.0),
            CurrentStepPlan(1.5),
        ),
        node_side="left",
    )
    save_times = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.25, 4.0)
    adapter = _ParameterizedRampAdapter()

    def build(solver: Any, *, adjoint: Any = None) -> Any:
        plan = BatteryODESolvePlan(
            solver=solver,
            stepsize_controller=PIDController(rtol=1.0e-8, atol=1.0e-10),
            adjoint=adjoint,
            dt0=0.2,
            event_relative_tolerance=1.0e-10,
            event_absolute_tolerance=1.0e-10,
        )
        return _experiment(protocol, plan, model=adapter, save_times=save_times).prepare()

    prepared_tsit = build(Tsit5())
    prepared_kvaerno = build(Kvaerno5())
    currents = jnp.asarray((1.2, -0.8, 0.6))
    gain = jnp.asarray(1.25)

    def loss(prepared: Any, g: jax.Array, c: jax.Array) -> jax.Array:
        result = prepared.run(
            g,
            jnp.asarray((4.0,)),
            BatteryProtocolValues(protocol, c),
        )
        return jnp.sum(result.outputs.values[:, 0] ** 2)

    tsit_res = prepared_tsit.run(
        gain, jnp.asarray((4.0,)), BatteryProtocolValues(protocol, currents)
    )
    kvaerno_res = prepared_kvaerno.run(
        gain, jnp.asarray((4.0,)), BatteryProtocolValues(protocol, currents)
    )
    assert bool(kvaerno_res.successful)
    np.testing.assert_allclose(
        kvaerno_res.outputs.values, tsit_res.outputs.values, rtol=1.0e-6, atol=1.0e-6
    )
    np.testing.assert_array_equal(kvaerno_res.outputs.valid, tsit_res.outputs.valid)

    tsit_val, tsit_grad = jax.jit(
        jax.value_and_grad(lambda g, c: loss(prepared_tsit, g, c), argnums=(0, 1))
    )(gain, currents)
    kv_val, kv_grad = jax.jit(
        jax.value_and_grad(lambda g, c: loss(prepared_kvaerno, g, c), argnums=(0, 1))
    )(gain, currents)
    np.testing.assert_allclose(kv_val, tsit_val, rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(kv_grad[0], tsit_grad[0], rtol=1.0e-5, atol=1.0e-5)
    np.testing.assert_allclose(kv_grad[1], tsit_grad[1], rtol=1.0e-5, atol=1.0e-5)

    # 2) 4-segment crossing stop guard in segment 2 (segment 3 must stay inactive) + IFT grad.
    guarded_protocol = BatteryProtocolPlan(
        (
            CurrentStepPlan(1.0),
            RestStepPlan(0.5),
            CurrentStepPlan(1.5, stop_guards=(VoltageStopGuard("below"),)),
            CurrentStepPlan(1.0),
        ),
        node_side="left",
    )
    guarded_saves = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)

    def build_guarded(solver: Any) -> Any:
        plan = BatteryODESolvePlan(
            solver=solver,
            stepsize_controller=PIDController(rtol=1.0e-9, atol=1.0e-11),
            adjoint=ForwardModeAdjoint(),
            dt0=0.25,
            event_relative_tolerance=1.0e-11,
            event_absolute_tolerance=1.0e-11,
        )
        return _experiment(
            guarded_protocol,
            plan,
            model=RampAdapter(),
            save_times=guarded_saves,
        ).prepare()

    g_tsit = build_guarded(Tsit5())
    g_kvaerno = build_guarded(Kvaerno5())
    g_currents = jnp.asarray((1.0, -2.0, 0.5))
    threshold = jnp.asarray((4.0,))
    res_t = g_tsit.run(
        (),
        jnp.asarray((4.0,)),
        BatteryProtocolValues(guarded_protocol, g_currents, threshold),
    )
    res_k = g_kvaerno.run(
        (),
        jnp.asarray((4.0,)),
        BatteryProtocolValues(guarded_protocol, g_currents, threshold),
    )
    assert bool(res_k.successful)
    assert bool(res_k.termination.terminated)
    assert res_k.termination.reason == "voltage-below"
    assert bool(res_k.termination.derivative_valid)
    np.testing.assert_array_equal(res_k.termination.protocol_step_index, 2)
    np.testing.assert_allclose(res_k.termination.time_s, 2.0, atol=1.0e-6)
    np.testing.assert_allclose(
        res_k.termination.time_s, res_t.termination.time_s, atol=1.0e-6
    )
    np.testing.assert_array_equal(res_k.outputs.valid, res_t.outputs.valid)
    np.testing.assert_allclose(
        res_k.outputs.values, res_t.outputs.values, rtol=1.0e-6, atol=1.0e-6
    )

    def stop_time(prepared: Any, discharge: jax.Array) -> jax.Array:
        result = prepared.run(
            (),
            jnp.asarray((4.0,)),
            BatteryProtocolValues(
                guarded_protocol,
                jnp.stack((jnp.asarray(1.0), discharge, jnp.asarray(0.5))),
                threshold,
            ),
        )
        return result.termination.time_s

    dt_di_tsit = jax.jit(jax.jacfwd(lambda d: stop_time(g_tsit, d)))(jnp.asarray(-2.0))
    dt_di_kv = jax.jit(jax.jacfwd(lambda d: stop_time(g_kvaerno, d)))(jnp.asarray(-2.0))
    # charge(1.5) = 5.0; charge(t) = 5.0 + I*(t - 1.5) = 4.0 => t* = 1.5 - 1/I; dt*/dI = 1/I^2 = 0.25
    np.testing.assert_allclose(dt_di_kv, 0.25, rtol=1.0e-5, atol=1.0e-5)
    np.testing.assert_allclose(dt_di_kv, dt_di_tsit, rtol=1.0e-5, atol=1.0e-5)

    # 3) Immediate startup guard at internal segment boundary (step 1 of 4).
    startup_protocol = BatteryProtocolPlan(
        (
            CurrentStepPlan(1.0),
            CurrentStepPlan(1.0, stop_guards=(VoltageStopGuard("below"),)),
            RestStepPlan(0.5),
            CurrentStepPlan(1.0),
        ),
        node_side="left",
    )
    startup_saves = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.5)
    startup_plan = BatteryODESolvePlan(
        solver=Kvaerno5(),
        stepsize_controller=PIDController(rtol=1.0e-8, atol=1.0e-10),
        dt0=0.25,
    )
    startup_res = (
        _experiment(
            startup_protocol,
            startup_plan,
            model=RampAdapter(voltage_current_gain=2.0),
            save_times=startup_saves,
        )
        .prepare()
        .run(
            (),
            jnp.asarray((4.0,)),
            BatteryProtocolValues(
                startup_protocol, jnp.asarray((1.0, -1.0, 0.5)), jnp.asarray((3.5,))
            ),
        )
    )
    assert bool(startup_res.successful)
    assert startup_res.termination.reason == "voltage-below"
    assert not bool(startup_res.termination.derivative_valid)
    np.testing.assert_array_equal(startup_res.termination.time_s, 1.0)
    np.testing.assert_array_equal(startup_res.termination.protocol_step_index, 1)
    np.testing.assert_array_equal(
        startup_res.outputs.valid,
        (True, True, True, False, False, False, False),
    )
    np.testing.assert_allclose(startup_res.outputs.values[2], (7.0, 1.0, 300.0))
