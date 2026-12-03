#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from typing import Any, cast, final, Literal, Protocol, runtime_checkable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...dynamics import HeldInputPolicy, TimeGrid
from ...nonlinear import NonlinearTermination, TOMS748
from ...qualification import CapabilityProfile, SupportTuple
from ...series import SampledSeriesReconstruction
from ...solver import (
    AbstractAdaptiveDifferentialStepController,
    AbstractAdaptiveTemporalSolver,
    AbstractDifferentialStepController,
    AbstractGeometricSolver,
    AbstractTemporalAdjoint,
    AbstractTemporalSolver,
    ClipStepSizeController,
    DAEConsistencyPolicy,
    DAEEventPlan,
    DAEEventStatus,
    DAEInitializationResult,
    DAEInitializationSpec,
    DAEInitializationStatus,
    DAEResetMap,
    DAESolvePolicy,
    DAEStatus,
    DAETerminationStatus,
    DifferentialAlgebraicProblem,
    DifferentialAlgebraicSolution,
    DifferentialEvent,
    DifferentialEventCondition,
    DifferentialProblem,
    DifferentialSolution,
    DiffraxMethod,
    HybridEventTape,
    HybridGuardPlan,
    HybridReplayPolicy,
    HybridSchedulePlan,
    initialize_dae,
    Kvaerno4,
    Kvaerno5,
    OnlineBinomialAdjoint,
    PIDController,
    prepare_dae,
    PreparedDAESolve,
    ScheduledHybridGuard,
    solve_dae,
    solve_differential,
    SSPRK33,
    SSPRK54,
    StepTo,
    temporal_differentiation_evidence,
    temporal_method_capabilities,
    TemporalPrecisionPolicy,
    TemporalSolveEvidence,
    TemporalStatus,
    Tsit5,
)
from ...solver._dae_events import empty_dae_event_result
from ...typing import checked
from ._admission import validate_battery_execution_admission
from ._protocol import (
    BATTERY_CURRENT_INPUT_LAYOUT,
    BatteryProtocolPlan,
    BatteryProtocolValues,
    PASSIVE_TERMINAL_CONVENTION,
)
from ._qualification import validate_battery_candidate_profile
from ._results import (
    BatteryDAEReplayEvidence,
    BatteryDAERestartEvidence,
    BatteryDAESolution,
    BatteryExperimentResult,
    BatteryModelOutput,
    BatteryRunStatus,
    BatterySelectedOutputs,
    BatteryTermination,
)


@runtime_checkable
class AbstractBatteryModelAdapter(Protocol):
    """Minimal structural interface between battery orchestration and one real model."""

    model_id: str
    equation_form: Literal["ode", "dae"]
    observable_names: tuple[str, ...]
    observable_units: tuple[str, ...]

    def prepare(self, /) -> Any: ...

    def initial_state(
        self, prepared_model: Any, parameters: PyTree, initial_condition: PyTree, /
    ) -> PyTree: ...

    def problem(
        self,
        prepared_model: Any,
        initial_state: PyTree,
        runtime_inputs: "BatteryRuntimeInputs",
        /,
    ) -> DifferentialProblem | DifferentialAlgebraicProblem: ...

    def observe(
        self,
        prepared_model: Any,
        times_s: Array,
        states: PyTree,
        runtime_inputs: "BatteryRuntimeInputs",
        /,
    ) -> BatteryModelOutput: ...

    def ledger(
        self,
        prepared_model: Any,
        native_solution: Any,
        runtime_inputs: "BatteryRuntimeInputs",
        /,
    ) -> Any: ...


@runtime_checkable
class _SupportsObservedCurrent(Protocol):
    """Structural interface for adapters overriding protocol-owned current observation."""

    def current(
        self,
        prepared_model: Any,
        times_s: ArrayLike,
        states: PyTree,
        runtime_inputs: "BatteryRuntimeInputs",
        /,
    ) -> ArrayLike: ...


@runtime_checkable
class _SupportsNativeBatteryGuards(Protocol):
    """Structural interface for DAE adapters supplying native terminal guards."""

    def native_guards(self, prepared_model: Any, /) -> Sequence[HybridGuardPlan]: ...


@runtime_checkable
class _SupportsBatteryLedger(Protocol):
    """Structural interface for battery model ledgers exposing scalar ``successful``."""

    successful: ArrayLike


def _identifier(value: str, name: str, /) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"{name} must be a non-empty canonical identifier.")
    return value


class BatteryOutputPlan(StrictModule, NonTrainableState):
    """Static ordered selection of model observables and passive terminal current."""

    names: tuple[str, ...] = eqx.field(static=True)
    output_plan_id: str = eqx.field(static=True)

    def __init__(self, names: Sequence[str], /) -> None:
        resolved = tuple(_identifier(name, "Battery output name") for name in names)
        if not resolved:
            raise ValueError("BatteryOutputPlan requires at least one selected output.")
        if len(set(resolved)) != len(resolved):
            raise ValueError("Battery output names must be unique.")
        self.names = resolved
        self.output_plan_id = canonical_fingerprint(
            {"kind": "battery-output-selection", "names": list(resolved)}
        )


def _validate_ode_tolerances(
    relative_tolerance: float,
    absolute_tolerance: float,
    event_relative_tolerance: float,
    event_absolute_tolerance: float,
    /,
) -> tuple[float, float, float, float]:
    tolerances = (
        float(relative_tolerance),
        float(absolute_tolerance),
        float(event_relative_tolerance),
        float(event_absolute_tolerance),
    )
    if any(not isfinite(value) or value <= 0.0 for value in tolerances):
        raise ValueError(
            "Battery solve and event tolerances must be finite and positive."
        )
    return tolerances


def _validate_ode_controller(
    solver: AbstractTemporalSolver,
    stepsize_controller: AbstractDifferentialStepController | None,
    relative_tolerance: float,
    absolute_tolerance: float,
    /,
) -> AbstractDifferentialStepController:
    controller: AbstractDifferentialStepController = (
        PIDController(rtol=relative_tolerance, atol=absolute_tolerance)
        if stepsize_controller is None
        else stepsize_controller
    )
    if isinstance(controller, ClipStepSizeController):
        raise ValueError(
            "Battery preparation owns transition clipping; provide the underlying controller."
        )
    if not isinstance(controller, (AbstractAdaptiveDifferentialStepController, StepTo)):
        raise ValueError(
            "Battery ODE execution supports adaptive controllers or explicit StepTo."
        )
    adaptive_solver = (
        solver.capabilities.adaptive
        if isinstance(solver, DiffraxMethod)
        else isinstance(solver, AbstractAdaptiveTemporalSolver)
    )
    if controller.is_adaptive and not adaptive_solver:
        raise ValueError(
            f"{type(solver).__name__} does not provide an embedded error estimate "
            "required by an adaptive step-size controller."
        )
    return controller


@final
class BatteryODESolvePlan(StrictModule, NonTrainableState):
    """Immutable native temporal configuration for an ODE battery experiment."""

    solver: AbstractTemporalSolver
    stepsize_controller: AbstractDifferentialStepController
    adjoint: AbstractTemporalAdjoint | None
    dt0: float | None = eqx.field(static=True)
    relative_tolerance: float = eqx.field(static=True)
    absolute_tolerance: float = eqx.field(static=True)
    event_relative_tolerance: float = eqx.field(static=True)
    event_absolute_tolerance: float = eqx.field(static=True)
    maximum_steps: int = eqx.field(static=True)
    solve_plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        /,
        *,
        solver: AbstractTemporalSolver | None = None,
        stepsize_controller: AbstractDifferentialStepController | None = None,
        adjoint: AbstractTemporalAdjoint | None = None,
        dt0: float | None = None,
        relative_tolerance: float = 1.0e-6,
        absolute_tolerance: float = 1.0e-8,
        event_relative_tolerance: float = 1.0e-7,
        event_absolute_tolerance: float = 1.0e-9,
        maximum_steps: int = 4096,
    ) -> None:
        tolerances = _validate_ode_tolerances(
            relative_tolerance,
            absolute_tolerance,
            event_relative_tolerance,
            event_absolute_tolerance,
        )
        solver_: AbstractTemporalSolver = Tsit5() if solver is None else solver
        if not isinstance(solver_, AbstractTemporalSolver):
            raise TypeError("Battery ODE solver must be an AbstractTemporalSolver.")
        controller = _validate_ode_controller(
            solver_, stepsize_controller, tolerances[0], tolerances[1]
        )
        if adjoint is not None and not isinstance(adjoint, AbstractTemporalAdjoint):
            raise TypeError(
                "Battery ODE adjoint must be an AbstractTemporalAdjoint or None."
            )
        if dt0 is None:
            dt0_ = None
        else:
            dt0_ = float(dt0)
            if not isfinite(dt0_) or dt0_ <= 0.0:
                raise ValueError("Battery ODE dt0 must be finite and positive or None.")
        if isinstance(controller, StepTo) and dt0_ is not None:
            raise ValueError("StepTo requires dt0=None.")
        if isinstance(maximum_steps, bool) or not isinstance(maximum_steps, int):
            raise TypeError("maximum_steps must be an integer.")
        if maximum_steps < 1:
            raise ValueError("maximum_steps must be positive.")
        self.solver = solver_
        self.stepsize_controller = controller
        self.adjoint = adjoint
        self.dt0 = dt0_
        (
            self.relative_tolerance,
            self.absolute_tolerance,
            self.event_relative_tolerance,
            self.event_absolute_tolerance,
        ) = tolerances
        self.maximum_steps = maximum_steps
        self.solve_plan_id = canonical_fingerprint(
            {
                "kind": "battery-ode-solve-plan",
                "solver_id": solver_.solver_id,
                "controller_id": controller.controller_id,
                "adjoint_id": None if adjoint is None else adjoint.adjoint_id,
                "dt0": dt0_,
                "rtol": tolerances[0],
                "atol": tolerances[1],
                "event_rtol": tolerances[2],
                "event_atol": tolerances[3],
                "initial_guard_policy": "terminate-nondifferentiable",
                "maximum_steps": maximum_steps,
            }
        )

    @property
    def adaptive(self) -> bool:
        return self.stepsize_controller.is_adaptive


class BatteryDAESolvePlan(StrictModule, NonTrainableState):
    """Native DAE policy with terminal guards and mandatory physical-state restarts."""

    policy: DAESolvePolicy
    event_consistency: DAEConsistencyPolicy
    guard_ids: tuple[str, ...] = eqx.field(static=True)
    maximum_events: int = eqx.field(static=True)
    event_tolerance: float = eqx.field(static=True)
    grazing_tolerance: float = eqx.field(static=True)
    localization_iterations: int = eqx.field(static=True)
    restart_policy: str = eqx.field(static=True)
    initial_guard_policy: str = eqx.field(static=True)
    solve_plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        policy: DAESolvePolicy | None = None,
        /,
        *,
        guard_ids: Sequence[str] = (),
        maximum_events: int = 1,
        event_tolerance: float = 1.0e-9,
        grazing_tolerance: float = 1.0e-8,
        localization_iterations: int = 32,
        restart_policy: Literal[
            "fixed-differential-state-reset-bdf"
        ] = "fixed-differential-state-reset-bdf",
        initial_guard_policy: Literal[
            "terminate-nondifferentiable"
        ] = "terminate-nondifferentiable",
    ) -> None:
        resolved = DAESolvePolicy() if policy is None else policy
        if not isinstance(resolved, DAESolvePolicy):
            raise TypeError("Battery DAE policy must be DAESolvePolicy.")
        identifiers = tuple(
            _identifier(value, "Battery native guard ID") for value in guard_ids
        )
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Battery native guard IDs must be unique.")
        for value, name in (
            (maximum_events, "maximum_events"),
            (localization_iterations, "localization_iterations"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"Battery DAE {name} must be a positive integer.")
        if any(
            not isfinite(float(value)) or value <= 0.0
            for value in (event_tolerance, grazing_tolerance)
        ):
            raise ValueError("Battery DAE event tolerances must be finite and positive.")
        if resolved.failure != "status":
            raise ValueError("Battery DAE execution requires native failure='status'.")
        if restart_policy != "fixed-differential-state-reset-bdf":
            raise ValueError(
                "Battery DAE transitions require fixed differential states and fresh BDF history."
            )
        if initial_guard_policy != "terminate-nondifferentiable":
            raise ValueError(
                "Battery DAE initial guards must terminate without a crossing derivative."
            )
        self.policy = resolved
        self.event_consistency = DAEConsistencyPolicy(0.0, 0.0, 0.0)
        self.guard_ids = identifiers
        self.maximum_events = maximum_events
        self.event_tolerance = float(event_tolerance)
        self.grazing_tolerance = float(grazing_tolerance)
        self.localization_iterations = localization_iterations
        self.restart_policy = restart_policy
        self.initial_guard_policy = initial_guard_policy
        self.solve_plan_id = canonical_fingerprint(
            {
                "kind": "battery-dae-solve-plan",
                "policy": repr(resolved),
                "guard_ids": identifiers,
                "maximum_events": maximum_events,
                "event_tolerance": self.event_tolerance,
                "grazing_tolerance": self.grazing_tolerance,
                "localization_iterations": localization_iterations,
                "restart_policy": restart_policy,
                "initial_guard_policy": initial_guard_policy,
            }
        )


class BatteryExperimentPlan(StrictModule, NonTrainableState):
    """Model/protocol/output/native-solve topology for one private candidate."""

    model: AbstractBatteryModelAdapter
    protocol: BatteryProtocolPlan
    outputs: BatteryOutputPlan
    native_solve_plan: BatteryODESolvePlan | BatteryDAESolvePlan
    save_times_s: Array
    capability_profile: CapabilityProfile
    support_tuple: SupportTuple
    experiment_plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        model: AbstractBatteryModelAdapter,
        protocol: BatteryProtocolPlan,
        outputs: BatteryOutputPlan,
        native_solve_plan: BatteryODESolvePlan | BatteryDAESolvePlan,
        save_times_s: ArrayLike,
        capability_profile: CapabilityProfile,
        support_tuple: SupportTuple,
        /,
    ) -> None:
        if not isinstance(model, AbstractBatteryModelAdapter):
            raise TypeError("model must implement AbstractBatteryModelAdapter.")
        model_id = _identifier(model.model_id, "Battery model ID")
        if model.equation_form not in ("ode", "dae"):
            raise ValueError("Battery model equation_form must be 'ode' or 'dae'.")
        if model.equation_form == "ode" and not isinstance(
            native_solve_plan, BatteryODESolvePlan
        ):
            raise TypeError("ODE battery models require BatteryODESolvePlan.")
        if model.equation_form == "dae" and not isinstance(
            native_solve_plan, BatteryDAESolvePlan
        ):
            raise TypeError("DAE battery models require BatteryDAESolvePlan.")
        observable_names = tuple(model.observable_names)
        observable_units = tuple(model.observable_units)
        if len(observable_names) != len(observable_units):
            raise ValueError("Battery adapter observable names and units must align.")
        if any(
            not name or not unit
            for name, unit in zip(observable_names, observable_units, strict=True)
        ):
            raise ValueError(
                "Battery adapter observable names and units must be non-empty."
            )
        if (
            len(set(observable_names)) != len(observable_names)
            or "current_a" in observable_names
        ):
            raise ValueError(
                "Battery adapter observable names must be unique; current_a is protocol-owned."
            )
        times = jnp.asarray(save_times_s)
        if times.ndim != 1 or times.size < 2:
            raise ValueError("Battery save_times_s must contain at least two nodes.")
        if jnp.issubdtype(times.dtype, jnp.complexfloating):
            raise TypeError("Battery save times must be real-valued.")
        host_times = np.asarray(times, dtype=np.float64)
        if not np.all(np.isfinite(host_times)) or np.any(np.diff(host_times) <= 0.0):
            raise ValueError("Battery save times must be finite and strictly increasing.")
        if host_times[0] != protocol.t0_s or host_times[-1] != protocol.t1_s:
            raise ValueError(
                "Battery save times must span the complete protocol support."
            )
        validate_battery_candidate_profile(capability_profile, support_tuple)
        coordinates = dict(support_tuple.attributes)
        if (
            coordinates.get("model_id") != model_id
            or coordinates.get("equation_form") != model.equation_form
        ):
            raise ValueError(
                "Battery execution must match the admitted exact model ID and equation form."
            )
        solve_id = native_solve_plan.solve_plan_id
        self.model = model
        self.protocol = protocol
        self.outputs = outputs
        self.native_solve_plan = native_solve_plan
        self.save_times_s = jax.lax.stop_gradient(
            times.astype(jnp.result_type(times, protocol.boundary_times_s))
        )
        self.capability_profile = capability_profile
        self.support_tuple = support_tuple
        self.experiment_plan_id = canonical_fingerprint(
            {
                "kind": "battery-experiment-plan",
                "model_id": model_id,
                "protocol_id": protocol.protocol_id,
                "output_plan_id": outputs.output_plan_id,
                "native_solve_plan_id": solve_id,
                "save_times_s": host_times.tolist(),
                "profile_id": capability_profile.profile_id,
                "support_tuple_id": support_tuple.support_tuple_id,
                "terminal_convention": PASSIVE_TERMINAL_CONVENTION.convention_id,
            }
        )

    def prepare(
        self, /, *, admission: Any = None, distribution_id: str | None = None
    ) -> "PreparedBatteryExperiment":
        return prepare_battery_experiment(
            self, admission=admission, distribution_id=distribution_id
        )


class BatteryRuntimeInputs(StrictModule):
    """Dynamic parameters with distinct forcing and observed held-current policies."""

    parameters: PyTree
    input_policy: HeldInputPolicy
    observation_input_policy: HeldInputPolicy
    stop_thresholds: Array
    protocol_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        parameters: PyTree,
        input_policy: HeldInputPolicy,
        stop_thresholds: ArrayLike,
        /,
        *,
        protocol_id: str,
        observation_input_policy: HeldInputPolicy,
    ) -> None:
        if input_policy.node_side != "right":
            raise ValueError(
                "Battery execution input policy must use the forward right limit."
            )
        if (
            observation_input_policy.input_layout.layout_id
            != input_policy.input_layout.layout_id
        ):
            raise ValueError("Battery forcing and observation input layouts must match.")
        thresholds = jnp.asarray(stop_thresholds)
        if thresholds.ndim != 1:
            raise ValueError("Battery runtime stop thresholds must be rank one.")
        self.parameters = parameters
        self.input_policy = input_policy
        self.observation_input_policy = observation_input_policy
        self.stop_thresholds = thresholds
        self.protocol_id = _identifier(protocol_id, "Battery runtime protocol ID")

    def current(self, time_s: ArrayLike, state: PyTree, /) -> Array:
        del state
        return _held_policy_value(self.input_policy, time_s)

    def observed_current(self, time_s: ArrayLike, /) -> Array:
        return _held_policy_value(self.observation_input_policy, time_s)


def _held_policy_value(policy: HeldInputPolicy, time_s: ArrayLike, /) -> Array:
    """Evaluate one scalar interval-held current without host error callbacks."""
    times = policy.times
    time = jnp.asarray(time_s, dtype=times.dtype)
    if time.shape != ():
        raise ValueError("HeldInputPolicy coordinate must be scalar.")
    values = policy.values[:, 0]
    if values.shape[0] == 1:
        selected = values[0]
    else:
        search_side: Literal["left", "right"] = (
            "left" if policy.node_side == "left" else "right"
        )
        index = jnp.clip(
            jnp.searchsorted(times, time, side=search_side) - 1,
            0,
            values.shape[0] - 1,
        )
        selected = values[index]
    out_of_bounds = ~jnp.isfinite(time)
    if policy.reconstruction.bounds != "clip":
        out_of_bounds = out_of_bounds | (time < times[0]) | (time > times[-1])
    return jnp.where(
        out_of_bounds,
        jnp.asarray(jnp.nan, dtype=values.dtype),
        selected,
    )


def _stop_gradient_policy(policy: HeldInputPolicy, /) -> HeldInputPolicy:
    return jax.tree.map(
        lambda leaf: jax.lax.stop_gradient(leaf) if eqx.is_inexact_array(leaf) else leaf,
        policy,
    )


def _clip_segment_current(policy: HeldInputPolicy, /) -> HeldInputPolicy:
    # Extrapolating ESDIRK stages use the segment's constant input at their actual time.
    return eqx.tree_at(
        lambda value: value.reconstruction,
        policy,
        SampledSeriesReconstruction(
            policy.reconstruction.series,
            interpolation="interval_hold",
            bounds="clip",
            node_side="right",
        ),
    )


def _protocol_policy_templates(
    protocol: BatteryProtocolPlan,
    transition_times: np.ndarray,
    time_dtype: jnp.dtype,
    /,
) -> tuple[HeldInputPolicy, HeldInputPolicy, HeldInputPolicy]:
    """Build validated host-side HeldInputPolicy shells once during preparation."""
    times = jnp.asarray(transition_times, dtype=time_dtype)
    zeros = jnp.zeros(
        (len(protocol.steps),) + BATTERY_CURRENT_INPUT_LAYOUT.shape,
        dtype=time_dtype,
    )
    forcing_template = _stop_gradient_policy(
        HeldInputPolicy(
            times,
            zeros,
            input_layout=BATTERY_CURRENT_INPUT_LAYOUT,
            node_side="right",
            policy_id=f"battery-protocol:{protocol.protocol_id}:terminal-current:right",
        )
    )
    left_template = _stop_gradient_policy(
        HeldInputPolicy(
            times,
            zeros,
            input_layout=BATTERY_CURRENT_INPUT_LAYOUT,
            node_side="left",
            policy_id=f"battery-protocol:{protocol.protocol_id}:terminal-current:left",
        )
    )
    seg_times = jnp.asarray((transition_times[0], transition_times[1]), dtype=time_dtype)
    seg_zeros = jnp.zeros(
        (1,) + BATTERY_CURRENT_INPUT_LAYOUT.shape,
        dtype=time_dtype,
    )
    segment_template = _stop_gradient_policy(
        HeldInputPolicy(
            seg_times,
            seg_zeros,
            input_layout=BATTERY_CURRENT_INPUT_LAYOUT,
            node_side="right",
            policy_id=(
                f"battery-protocol:{protocol.protocol_id}:terminal-current:right:protocol-segment"
            ),
        )
    )
    return forcing_template, left_template, _clip_segment_current(segment_template)


def _bind_policy_values(policy: HeldInputPolicy, values: Array, /) -> HeldInputPolicy:
    return eqx.tree_at(
        lambda target: target.reconstruction.series.values,
        policy,
        values,
    )


class PreparedBatteryExperiment(StrictModule, NonTrainableState):
    """Prepared model topology, forced time topology, and static output/guard bindings."""

    plan: BatteryExperimentPlan
    prepared_model: Any
    transition_times_s: Array
    integration_time_grid: TimeGrid
    save_indices: Array
    output_indices: Array
    guard_output_indices: Array
    guard_step_indices: Array
    guard_polarities: Array
    output_units: tuple[str, ...] = eqx.field(static=True)
    guard_reason_names: tuple[str, ...] = eqx.field(static=True)
    stepsize_controller: AbstractDifferentialStepController | None
    native_guards: tuple[HybridGuardPlan, ...]
    admission: Any = eqx.field(static=True)
    distribution_id: str | None = eqx.field(static=True)
    preparation_id: str = eqx.field(static=True)
    integration_times_s_host: tuple[float, ...] = eqx.field(static=True)
    forcing_policy_template: HeldInputPolicy | None
    left_policy_template: HeldInputPolicy | None
    segment_policy_template: HeldInputPolicy | None

    def __init__(
        self,
        plan: BatteryExperimentPlan,
        prepared_model: Any,
        transition_times_s: Array,
        integration_time_grid: TimeGrid,
        save_indices: Array,
        output_indices: Array,
        guard_output_indices: Array,
        guard_step_indices: Array,
        guard_polarities: Array,
        output_units: tuple[str, ...],
        guard_reason_names: tuple[str, ...],
        stepsize_controller: AbstractDifferentialStepController | None,
        preparation_id: str,
        /,
        *,
        native_guards: tuple[HybridGuardPlan, ...],
        admission: Any,
        distribution_id: str | None,
        integration_times_s_host: tuple[float, ...] = (),
        forcing_policy_template: HeldInputPolicy | None = None,
        left_policy_template: HeldInputPolicy | None = None,
        segment_policy_template: HeldInputPolicy | None = None,
    ) -> None:
        self.plan = plan
        self.prepared_model = prepared_model
        self.transition_times_s = transition_times_s
        self.integration_time_grid = integration_time_grid
        self.save_indices = save_indices
        self.output_indices = output_indices
        self.guard_output_indices = guard_output_indices
        self.guard_step_indices = guard_step_indices
        self.guard_polarities = guard_polarities
        self.output_units = output_units
        self.guard_reason_names = guard_reason_names
        self.stepsize_controller = stepsize_controller
        self.preparation_id = preparation_id
        self.native_guards = native_guards
        self.admission = admission
        self.distribution_id = distribution_id
        self.integration_times_s_host = integration_times_s_host
        self.forcing_policy_template = forcing_policy_template
        self.left_policy_template = left_policy_template
        self.segment_policy_template = segment_policy_template

    @property
    def time_grid(self) -> TimeGrid:
        return self.integration_time_grid

    def run(
        self,
        parameters: PyTree,
        initial_condition: PyTree,
        protocol_values: BatteryProtocolValues,
        /,
    ) -> BatteryExperimentResult:
        return run_battery_experiment(
            self, parameters, initial_condition, protocol_values
        )


def _model_current(
    adapter: AbstractBatteryModelAdapter,
    prepared_model: Any,
    times: ArrayLike,
    states: PyTree,
    runtime: BatteryRuntimeInputs,
    /,
) -> Array:
    if isinstance(adapter, _SupportsObservedCurrent):
        values = jnp.asarray(adapter.current(prepared_model, times, states, runtime))
        if values.shape != jnp.asarray(times).shape:
            raise ValueError(
                "Battery adapter current must match the observation time shape."
            )
        return values
    return (
        runtime.observed_current(times)
        if jnp.asarray(times).ndim == 0
        else jax.vmap(runtime.observed_current)(times)
    )


def _step_runtime(
    runtime: BatteryRuntimeInputs, step_index: int | Array, /
) -> BatteryRuntimeInputs:
    """Bind one protocol step's constant current without re-running policy validation."""
    values = runtime.input_policy.values
    step_values = jnp.broadcast_to(values[step_index], values.shape)
    step_policy = eqx.tree_at(
        lambda policy: policy.reconstruction.series.values,
        runtime.input_policy,
        step_values,
    )
    return eqx.tree_at(
        lambda value: (value.input_policy, value.observation_input_policy),
        runtime,
        (step_policy, step_policy),
    )


def _static_protocol_boundaries(protocol: BatteryProtocolPlan, /) -> tuple[float, ...]:
    """Return static Python protocol boundary times without touching JAX arrays."""
    boundaries = [protocol.t0_s]
    for step in protocol.steps:
        boundaries.append(boundaries[-1] + step.duration_s)
    return tuple(boundaries)


def _static_guard_bindings(
    prepared: PreparedBatteryExperiment, /
) -> tuple[tuple[int, int, int, float, float], ...]:
    """Return static ``(output_index, step_index, polarity, start_s, end_s)`` per stop guard."""
    model_names = tuple(prepared.plan.model.observable_names)
    boundaries = _static_protocol_boundaries(prepared.plan.protocol)
    bindings: list[tuple[int, int, int, float, float]] = []
    for step_index, step in enumerate(prepared.plan.protocol.steps):
        start_s = boundaries[step_index]
        end_s = boundaries[step_index + 1]
        for guard in step.stop_guards:
            bindings.append(
                (
                    _observable_index(guard.quantity, model_names),
                    step_index,
                    1 if guard.direction == "below" else -1,
                    start_s,
                    end_s,
                )
            )
    return tuple(bindings)


@final
class _BatterySideAwareDrift(StrictModule, NonTrainableState):
    """Wrap adapter ODE drift to honor exact one-sided limits at protocol transitions."""

    drift: Callable[[Array, PyTree[Any], Any], PyTree[Any]]
    left_policy_template: HeldInputPolicy | None = None

    def __call__(
        self, t: Array, y: PyTree[Any], args: BatteryRuntimeInputs
    ) -> PyTree[Any]:
        times = args.input_policy.times
        t_clamped = jnp.clip(t, times[0], times[-1])
        return self.drift(t_clamped, y, args)

    def evaluate_sided(
        self,
        t: Array,
        y: PyTree[Any],
        args: BatteryRuntimeInputs,
        /,
        *,
        right: Array,
    ) -> PyTree[Any]:
        times = args.input_policy.times
        t_clamped = jnp.clip(t, times[0], times[-1])
        template = self.left_policy_template
        if template is None or args.input_policy.values.shape[0] == 1:
            return self.drift(t_clamped, y, args)

        def eval_left() -> PyTree[Any]:
            left_policy = eqx.tree_at(
                lambda policy: (
                    policy.reconstruction.series.support.coordinates,
                    policy.reconstruction.series.values,
                ),
                template,
                (args.input_policy.times, args.input_policy.values),
            )
            left_runtime = eqx.tree_at(
                lambda value: value.input_policy,
                args,
                left_policy,
            )
            return self.drift(t_clamped, y, left_runtime)

        return jax.lax.cond(
            jnp.asarray(right, dtype=jnp.bool_),
            lambda: self.drift(t_clamped, y, args),
            eval_left,
        )


@final
class _BatteryProtocolGuard(StrictModule, NonTrainableState):
    """Decreasing physical stop-guard margin shared by ODE and DAE execution."""

    adapter: AbstractBatteryModelAdapter
    prepared_model: Any
    output_index: int = eqx.field(static=True)
    threshold_index: int = eqx.field(static=True)
    polarity: int = eqx.field(static=True)

    def __call__(
        self, time: Array, state: PyTree[Any], runtime: BatteryRuntimeInputs, /
    ) -> Array:
        if self.output_index < 0:
            value = _model_current(
                self.adapter, self.prepared_model, time, state, runtime
            )
        else:
            output = self.adapter.observe(self.prepared_model, time, state, runtime)
            if not isinstance(output, BatteryModelOutput):
                raise TypeError("Battery adapter observe must return BatteryModelOutput.")
            if output.values.shape != (len(self.adapter.observable_names),):
                raise ValueError("Scalar battery guard observation has an invalid shape.")
            value = output.values[self.output_index]
        return self.polarity * (value - runtime.stop_thresholds[self.threshold_index])


@final
class _BatteryWindowedProtocolGuard(StrictModule, NonTrainableState):
    """Protocol stop guard restricted to its active step window on whole-horizon ODE solves."""

    guard: _BatteryProtocolGuard
    step_index: int = eqx.field(static=True)
    start_time_s: float = eqx.field(static=True)
    end_time_s: float = eqx.field(static=True)

    def __call__(
        self, time: Array, state: PyTree[Any], runtime: BatteryRuntimeInputs, /
    ) -> Array:
        start = jnp.asarray(self.start_time_s, dtype=time.dtype)
        end = jnp.asarray(self.end_time_s, dtype=time.dtype)
        active = (
            (time <= end) if self.step_index == 0 else ((time > start) & (time <= end))
        )
        margin = self.guard(time, state, _step_runtime(runtime, self.step_index))
        return jnp.where(active, margin, jnp.ones_like(margin))


@final
class _BatteryStartupGuard(StrictModule, NonTrainableState):
    """Boolean startup stop at an internal protocol transition without a fabricated crossing."""

    guard: _BatteryProtocolGuard
    step_index: int = eqx.field(static=True)
    start_time_s: float = eqx.field(static=True)

    def __call__(
        self, time: Array, state: PyTree[Any], runtime: BatteryRuntimeInputs, /
    ) -> Array:
        if self.step_index == 0:
            return jnp.asarray(False, dtype=jnp.bool_)
        at_start = time == jnp.asarray(self.start_time_s, dtype=time.dtype)

        def check() -> Array:
            margin = self.guard(time, state, _step_runtime(runtime, self.step_index))
            return jnp.isfinite(margin) & (margin <= jnp.asarray(0.0, dtype=margin.dtype))

        return jax.lax.cond(at_start, check, lambda: jnp.asarray(False, dtype=jnp.bool_))


def _protocol_guard(
    prepared: PreparedBatteryExperiment,
    index: int,
    output_index: int,
    polarity: int,
    /,
) -> _BatteryProtocolGuard:
    return _BatteryProtocolGuard(
        prepared.plan.model,
        prepared.prepared_model,
        output_index,
        index,
        polarity,
    )


def _protocol_hybrid_guard(
    prepared: PreparedBatteryExperiment,
    index: int,
    binding: tuple[int, int, int, float, float],
    /,
    *,
    windowed: bool = False,
    priority: int = 0,
    base_guard: _BatteryProtocolGuard | None = None,
) -> HybridGuardPlan:
    output_index, step_index, polarity, start_s, end_s = binding
    guard = (
        _protocol_guard(prepared, index, output_index, polarity)
        if base_guard is None
        else base_guard
    )
    guard_fn: Callable[[Array, PyTree[Any], BatteryRuntimeInputs], Array] = (
        _BatteryWindowedProtocolGuard(guard, step_index, start_s, end_s)
        if windowed
        else guard
    )
    return HybridGuardPlan(
        guard_fn,
        direction=-1,
        terminal=True,
        priority=priority,
        guard_id=f"battery:{prepared.plan.protocol.protocol_id}:stop:{index}",
    )


def _observable_index(name: str, model_names: tuple[str, ...], /) -> int:
    if name == "current_a":
        return -1
    if name not in model_names:
        raise ValueError(f"Battery model does not provide required observable {name!r}.")
    return model_names.index(name)


def _fixed_grid_covers(step_times: np.ndarray, required_times: np.ndarray, /) -> bool:
    locations = np.searchsorted(step_times, required_times)
    inside = locations < step_times.size
    safe = np.minimum(locations, step_times.size - 1)
    return bool(np.all(inside & (step_times[safe] == required_times)))


def _prepare_ode_controller(
    solve_plan: BatteryODESolvePlan,
    transition_times: np.ndarray,
    integration_times: np.ndarray,
    time_dtype: jnp.dtype,
    /,
) -> AbstractDifferentialStepController:
    base = solve_plan.stepsize_controller
    internal = transition_times[1:-1]
    if isinstance(base, AbstractAdaptiveDifferentialStepController):
        if internal.size == 0:
            return base
        knots = jnp.asarray(internal, dtype=time_dtype)
        return ClipStepSizeController(base, step_ts=knots, jump_ts=knots)
    if not isinstance(base, StepTo):
        raise ValueError(
            "Battery ODE execution supports adaptive controllers or explicit StepTo."
        )
    step_times = np.asarray(base.ts, dtype=np.float64)
    if (
        step_times.ndim != 1
        or step_times[0] != integration_times[0]
        or step_times[-1] != integration_times[-1]
        or not _fixed_grid_covers(step_times, transition_times)
    ):
        raise ValueError(
            "StepTo grid must span and exactly contain every protocol transition."
        )
    if internal.size == 0:
        return base
    existing_jumps = (
        () if base.jump_ts is None else (np.asarray(base.jump_ts, dtype=np.float64),)
    )
    merged_jumps = np.unique(np.concatenate((*existing_jumps, internal)))
    return StepTo(base.ts, jump_ts=jnp.asarray(merged_jumps, dtype=jnp.float64))


def _prepare_native_dae_guards(
    plan: BatteryExperimentPlan, prepared_model: Any, /
) -> tuple[HybridGuardPlan, ...]:
    if not isinstance(plan.native_solve_plan, BatteryDAESolvePlan):
        return ()
    if not isinstance(plan.model, _SupportsNativeBatteryGuards):
        raise TypeError("DAE battery adapters require native_guards(prepared_model).")
    native_guards = tuple(plan.model.native_guards(prepared_model))
    if any(
        not isinstance(guard, HybridGuardPlan)
        or not guard.terminal
        or guard.direction != -1
        for guard in native_guards
    ):
        raise ValueError("Battery native DAE guards must be terminal decreasing margins.")
    if (
        tuple(guard.guard_id for guard in native_guards)
        != plan.native_solve_plan.guard_ids
    ):
        raise ValueError(
            "Battery native DAE guard IDs must match the solve plan exactly."
        )
    return native_guards


def _normalize_integration_topology(
    plan: BatteryExperimentPlan, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    protocol_times = np.asarray(plan.protocol.transition_times_s, dtype=np.float64)
    transition_times = np.unique(protocol_times)
    if transition_times.size != protocol_times.size:
        raise ValueError("Battery protocol transition times must be unique.")
    save_times = np.asarray(plan.save_times_s, dtype=np.float64)
    if transition_times[0] != save_times[0] or transition_times[-1] != save_times[-1]:
        raise ValueError("Battery transitions and save grid must have identical support.")
    # Protocol boundaries are authoritative. Snap only save nodes within local
    # floating-point roundoff (four machine epsilons), not a solver tolerance.
    # There is no absolute floor: short protocols retain their sampling scale,
    # and distinct protocol boundaries are never merged.
    positions = np.searchsorted(transition_times, save_times)
    lower = transition_times[np.maximum(positions - 1, 0)]
    upper = transition_times[np.minimum(positions, transition_times.size - 1)]
    nearest = np.where(save_times - lower <= upper - save_times, lower, upper)
    tolerance = (
        4.0
        * np.finfo(plan.save_times_s.dtype).eps
        * np.maximum(np.abs(save_times), np.abs(nearest))
    )
    normalized_save_times = np.where(
        np.abs(save_times - nearest) <= tolerance, nearest, save_times
    )
    integration_times = np.unique(
        np.concatenate((normalized_save_times, transition_times))
    )
    save_indices_host = np.searchsorted(integration_times, normalized_save_times)
    if not np.all(integration_times[save_indices_host] == normalized_save_times):
        raise ValueError(
            "Battery save times do not map exactly into integration topology."
        )
    return transition_times, integration_times, save_indices_host


def prepare_battery_experiment(
    plan: BatteryExperimentPlan,
    /,
    *,
    admission: Any = None,
    distribution_id: str | None = None,
) -> PreparedBatteryExperiment:
    """Prepare static bindings and force every protocol transition into native time topology."""
    if not isinstance(plan, BatteryExperimentPlan):
        raise TypeError("plan must be BatteryExperimentPlan.")
    admission = validate_battery_execution_admission(
        plan.capability_profile,
        plan.support_tuple,
        admission,
        distribution_id=distribution_id,
    )
    if admission is not None:
        admission.validate_adapter(plan.model)
    prepared_model = plan.model.prepare()
    native_guards = _prepare_native_dae_guards(plan, prepared_model)
    transition_times, integration_times, save_indices_host = (
        _normalize_integration_topology(plan)
    )
    time_grid = TimeGrid(
        jnp.asarray(integration_times, dtype=plan.save_times_s.dtype),
        time_id=f"battery:{plan.experiment_plan_id}:integration-time",
    )
    model_names = tuple(plan.model.observable_names)
    model_units = tuple(plan.model.observable_units)
    output_indices_host = np.asarray(
        [_observable_index(name, model_names) + 1 for name in plan.outputs.names],
        dtype=np.int32,
    )
    output_units = tuple(
        "A" if name == "current_a" else model_units[model_names.index(name)]
        for name in plan.outputs.names
    )
    guards = plan.protocol.stop_guards
    guard_indices_host = np.asarray(
        [_observable_index(guard.quantity, model_names) for guard in guards],
        dtype=np.int32,
    )
    guard_polarities_host = np.asarray(
        [1 if guard.direction == "below" else -1 for guard in guards],
        dtype=np.int32,
    )
    controller: AbstractDifferentialStepController | None = (
        _prepare_ode_controller(
            plan.native_solve_plan,
            transition_times,
            integration_times,
            plan.save_times_s.dtype,
        )
        if isinstance(plan.native_solve_plan, BatteryODESolvePlan)
        else None
    )
    preparation_id = canonical_fingerprint(
        {
            "kind": "prepared-battery-experiment",
            "experiment_plan_id": plan.experiment_plan_id,
            "integration_times_s": integration_times.tolist(),
            "save_indices": save_indices_host.tolist(),
            "output_indices": output_indices_host.tolist(),
            "guard_indices": guard_indices_host.tolist(),
            "model_id": plan.model.model_id,
            "native_guard_ids": [guard.guard_id for guard in native_guards],
            "admission_id": None
            if admission is None
            else admission.numerical_admission_id,
            "distribution_id": distribution_id,
        }
    )
    forcing_template, left_template, segment_template = _protocol_policy_templates(
        plan.protocol, transition_times, plan.protocol.boundary_times_s.dtype
    )
    return PreparedBatteryExperiment(
        plan,
        prepared_model,
        jax.lax.stop_gradient(
            jnp.asarray(transition_times, dtype=plan.save_times_s.dtype)
        ),
        time_grid,
        jax.lax.stop_gradient(jnp.asarray(save_indices_host, dtype=jnp.int32)),
        jax.lax.stop_gradient(jnp.asarray(output_indices_host, dtype=jnp.int32)),
        jax.lax.stop_gradient(jnp.asarray(guard_indices_host, dtype=jnp.int32)),
        plan.protocol.guard_step_indices,
        jax.lax.stop_gradient(jnp.asarray(guard_polarities_host, dtype=jnp.int32)),
        output_units,
        tuple(guard.reason for guard in guards)
        + tuple(guard.guard_id for guard in native_guards),
        controller,
        preparation_id,
        native_guards=native_guards,
        admission=admission,
        distribution_id=distribution_id,
        integration_times_s_host=tuple(float(value) for value in integration_times),
        forcing_policy_template=forcing_template,
        left_policy_template=left_template,
        segment_policy_template=segment_template,
    )


def _ode_event(
    prepared: PreparedBatteryExperiment,
    solve_plan: BatteryODESolvePlan,
    /,
    *,
    segment_index: int | None = None,
) -> DifferentialEvent | None:
    bindings = _static_guard_bindings(prepared)
    if not bindings:
        return None
    step_count = len(prepared.plan.protocol.steps)
    protocol_id = prepared.plan.protocol.protocol_id
    startup_conditions: list[DifferentialEventCondition] = []
    crossing_conditions: list[DifferentialEventCondition] = []
    for index, binding in enumerate(bindings):
        output_index, step_index, polarity, start_s, _ = binding
        if segment_index is not None and step_index != segment_index:
            continue
        crossing_priority = 2 * (step_count - step_index) + 1
        startup_priority = 2 * (step_count - step_index)
        base_guard = _protocol_guard(prepared, index, output_index, polarity)
        hybrid_guard = _protocol_hybrid_guard(
            prepared,
            index,
            binding,
            windowed=segment_index is None,
            priority=crossing_priority,
            base_guard=base_guard,
        )
        crossing_conditions.append(
            DifferentialEventCondition.from_guard_plan(hybrid_guard)
        )
        if segment_index is None:
            startup_conditions.append(
                DifferentialEventCondition(
                    _BatteryStartupGuard(base_guard, step_index, start_s),
                    direction=1,
                    priority=startup_priority,
                    terminal=True,
                    condition_id=f"battery:{protocol_id}:startup:{index}",
                )
            )
    if not crossing_conditions:
        return None
    root_termination = NonlinearTermination(
        absolute_residual=solve_plan.event_absolute_tolerance,
        relative_residual=solve_plan.event_relative_tolerance,
        absolute_step=solve_plan.event_absolute_tolerance,
        relative_step=solve_plan.event_relative_tolerance,
        maximum_steps=100,
    )
    conditions: PyTree[Any] = (
        tuple(crossing_conditions)
        if segment_index is not None
        else (tuple(startup_conditions), tuple(crossing_conditions))
    )
    return DifferentialEvent(
        conditions,
        root_method=TOMS748(),
        root_termination=root_termination,
        simultaneous_tolerance=solve_plan.event_absolute_tolerance,
        minimum_event_separation=0.0,
        maximum_events=1,
    )


def _contains_tracer(tree: PyTree, /) -> bool:
    return any(isinstance(leaf, jax_core.Tracer) for leaf in jax.tree.leaves(tree))


def _checked_ode_bounds(
    problem: DifferentialProblem, start: float, end: float, /
) -> DifferentialProblem:
    if not _contains_tracer((problem.t0, problem.t1)):
        if float(problem.t0) != start or float(problem.t1) != end:
            raise ValueError(
                "Battery model problem must span the complete protocol interval."
            )
        return problem
    actual = jnp.stack((problem.t0, problem.t1))
    expected = jnp.asarray((start, end), dtype=actual.dtype)
    checked = eqx.error_if(
        actual,
        jnp.any(actual != expected),
        "Battery model problem must span the complete protocol interval.",
    )
    return eqx.tree_at(
        lambda value: (value.t0, value.t1),
        problem,
        (checked[0], checked[1]),
    )


def _validated_problem(
    prepared: PreparedBatteryExperiment,
    initial_state: PyTree,
    runtime: BatteryRuntimeInputs,
    /,
) -> DifferentialProblem | DifferentialAlgebraicProblem:
    problem = prepared.plan.model.problem(prepared.prepared_model, initial_state, runtime)
    if problem.args is not runtime:
        raise ValueError(
            "Battery model problem must retain the supplied BatteryRuntimeInputs."
        )
    if prepared.plan.model.equation_form == "ode":
        if not isinstance(problem, DifferentialProblem):
            raise TypeError("ODE battery adapter must return DifferentialProblem.")
        problem = _checked_ode_bounds(
            problem,
            prepared.plan.protocol.t0_s,
            prepared.plan.protocol.t1_s,
        )
    elif not isinstance(problem, DifferentialAlgebraicProblem):
        raise TypeError("DAE battery adapter must return DifferentialAlgebraicProblem.")
    return problem


def _safe_states(states: PyTree, initial_state: PyTree, valid: Array, /) -> PyTree:
    def sanitize(values: ArrayLike, initial: ArrayLike) -> Array:
        values_ = jnp.asarray(values)
        initial_ = jnp.asarray(initial)
        mask = valid.reshape(valid.shape + (1,) * (values_.ndim - valid.ndim))
        return jnp.where(mask, values_, jnp.broadcast_to(initial_, values_.shape))

    return jax.tree.map(sanitize, states, initial_state)


def _localized_event_time(
    prepared: PreparedBatteryExperiment,
    native_solution: DifferentialSolution,
    terminated: Array,
    /,
) -> Array:
    terminal_time = jnp.asarray(
        native_solution.terminal_time,
        dtype=prepared.plan.save_times_s.dtype,
    )
    terminal_valid = jnp.asarray(native_solution.terminal_valid, dtype=jnp.bool_)
    return jnp.where(
        terminated & terminal_valid,
        terminal_time,
        jnp.asarray(jnp.nan, dtype=prepared.plan.save_times_s.dtype),
    )


def _termination(
    prepared: PreparedBatteryExperiment,
    native_solution: Any,
    runtime: BatteryRuntimeInputs,
    /,
) -> BatteryTermination:
    if isinstance(native_solution, BatteryDAESolution):
        terminated = jnp.asarray(False)
        event_time = jnp.asarray(jnp.nan, dtype=prepared.plan.save_times_s.dtype)
        winner = jnp.asarray(-1, dtype=jnp.int32)
        step = jnp.asarray(-1, dtype=jnp.int32)
        derivative_valid = jnp.asarray(True)
        for index, (active, segment) in enumerate(
            zip(
                native_solution.replay.segment_active,
                native_solution.segments,
                strict=True,
            )
        ):
            if segment.events is None:
                continue
            _, indices = _dae_event_plan(prepared, index)
            event = segment.events
            slot = jnp.maximum(event.event_count - 1, 0)
            hit = active & event.terminal & event.valid[slot]
            local_winner = jnp.maximum(event.event_indices[slot], 0)
            winner = jnp.where(hit, jnp.asarray(indices)[local_winner], winner)
            event_time = jnp.where(hit, event.event_times[slot], event_time)
            step = jnp.where(hit, index, step)
            terminated = terminated | hit
            derivative_valid = jnp.where(
                hit, event.derivative_valid[slot], derivative_valid
            )
        return BatteryTermination(
            terminated,
            event_time,
            winner,
            step,
            reason_names=prepared.guard_reason_names,
            derivative_valid=derivative_valid,
        )
    if not prepared.guard_reason_names:
        return BatteryTermination(
            jnp.asarray(False),
            jnp.asarray(jnp.nan, dtype=prepared.plan.save_times_s.dtype),
            jnp.asarray(-1, dtype=jnp.int32),
            jnp.asarray(-1, dtype=jnp.int32),
            reason_names=(),
        )
    initial_leaves, crossing_leaves = native_solution.event_mask
    initial_mask = jnp.stack(
        tuple(jnp.asarray(value, dtype=jnp.bool_) for value in initial_leaves)
    )
    crossing_mask = jnp.stack(
        tuple(jnp.asarray(value, dtype=jnp.bool_) for value in crossing_leaves)
    )
    mask = initial_mask | crossing_mask
    terminated = jnp.asarray(native_solution.event_terminated, dtype=jnp.bool_)
    winner = jnp.argmax(mask).astype(jnp.int32)
    event_time = _localized_event_time(prepared, native_solution, terminated)
    winner = jnp.where(terminated, winner, jnp.asarray(-1, dtype=jnp.int32))
    safe_winner = jnp.maximum(winner, 0)
    step = jnp.where(
        terminated,
        prepared.guard_step_indices[safe_winner],
        jnp.asarray(-1, dtype=jnp.int32),
    )
    return BatteryTermination(
        terminated,
        event_time,
        winner,
        step,
        reason_names=prepared.guard_reason_names,
        derivative_valid=~jnp.any(initial_mask),
    )


def _repair_ode_coincident_saves(
    prepared: PreparedBatteryExperiment,
    times: Array,
    states: PyTree,
    native_valid: Array,
    native_solution: Any,
    termination: BatteryTermination,
    /,
) -> tuple[Array, PyTree, Array]:
    solve_plan = prepared.plan.native_solve_plan
    if not isinstance(solve_plan, BatteryODESolvePlan):
        raise TypeError("ODE event repair requires BatteryODESolvePlan.")
    requested = prepared.plan.save_times_s
    tolerance = (
        solve_plan.event_absolute_tolerance
        + solve_plan.event_relative_tolerance * jnp.abs(termination.time_s)
    )
    coincident = (
        termination.terminated
        & (~native_valid)
        & (jnp.abs(requested - termination.time_s) <= tolerance)
    )
    root_state = native_solution.terminal_state

    def repair(values: ArrayLike, root: ArrayLike) -> Array:
        values_ = jnp.asarray(values)
        mask = coincident.reshape(
            coincident.shape + (1,) * (values_.ndim - coincident.ndim)
        )
        return jnp.where(mask, jnp.broadcast_to(root, values_.shape), values_)

    repaired_states = jax.tree.map(repair, states, root_state)
    repaired_valid = native_valid | coincident
    repaired_times = jnp.where(repaired_valid, requested, jnp.inf)
    return repaired_times, repaired_states, repaired_valid


def _repair_dae_coincident_saves(
    prepared: PreparedBatteryExperiment,
    times: Array,
    states: Any,
    native_valid: Array,
    native_solution: BatteryDAESolution,
    /,
) -> tuple[Array, Any, Array]:
    dae_solve_plan = prepared.plan.native_solve_plan
    if not isinstance(dae_solve_plan, BatteryDAESolvePlan):
        raise TypeError("DAE event repair requires BatteryDAESolvePlan.")
    for active, segment in zip(
        native_solution.replay.segment_active, native_solution.segments, strict=True
    ):
        events = segment.events
        if events is None:
            continue
        slot = jnp.maximum(events.event_count - 1, 0)
        coincident = (
            active
            & events.terminal
            & events.valid[slot]
            & (~native_valid)
            & (
                jnp.abs(prepared.plan.save_times_s - events.event_times[slot])
                <= dae_solve_plan.event_tolerance
            )
        )
        mask = coincident.reshape(coincident.shape + (1,) * (states.ndim - 1))
        states = jnp.where(mask, events.states_before[slot], states)
        native_valid = native_valid | coincident
        times = jnp.where(coincident, prepared.plan.save_times_s, times)
    return times, states, native_valid


def _observe_selected_outputs(
    prepared: PreparedBatteryExperiment,
    safe_times: Array,
    safe_states: PyTree,
    runtime: BatteryRuntimeInputs,
    native_solution: Any,
    /,
) -> tuple[BatteryModelOutput, Array]:
    if not isinstance(native_solution, BatteryDAESolution):
        observed = prepared.plan.model.observe(
            prepared.prepared_model, safe_times, safe_states, runtime
        )
        current = _model_current(
            prepared.plan.model, prepared.prepared_model, safe_times, safe_states, runtime
        )
        return observed, current
    forcing_currents = native_solution.forcing_currents_a[prepared.save_indices]
    step_shape = runtime.input_policy.values.shape

    def observe_one(
        time: Array, state: Array, forcing: Array
    ) -> tuple[BatteryModelOutput, Array]:
        step_values = jnp.broadcast_to(forcing, step_shape)
        policy = eqx.tree_at(
            lambda value: value.reconstruction.series.values,
            runtime.input_policy,
            step_values,
        )
        observation_runtime = eqx.tree_at(
            lambda value: (value.input_policy, value.observation_input_policy),
            runtime,
            (policy, policy),
        )
        observed_one = prepared.plan.model.observe(
            prepared.prepared_model, time, state, observation_runtime
        )
        current_value = _model_current(
            prepared.plan.model,
            prepared.prepared_model,
            time,
            state,
            observation_runtime,
        )
        return observed_one, current_value

    return jax.vmap(observe_one)(safe_times, safe_states, forcing_currents)


def _selected_outputs(
    prepared: PreparedBatteryExperiment,
    initial_state: PyTree,
    runtime: BatteryRuntimeInputs,
    native_solution: Any,
    termination: BatteryTermination,
    /,
) -> tuple[BatterySelectedOutputs, Array, Array]:
    times = native_solution.times[prepared.save_indices]
    states = jax.tree.map(
        lambda values: values[prepared.save_indices], native_solution.states
    )
    native_valid = native_solution.valid[prepared.save_indices]
    if prepared.plan.model.equation_form == "ode" and prepared.guard_reason_names:
        times, states, native_valid = _repair_ode_coincident_saves(
            prepared, times, states, native_valid, native_solution, termination
        )
    if isinstance(native_solution, BatteryDAESolution):
        times, states, native_valid = _repair_dae_coincident_saves(
            prepared, times, states, native_valid, native_solution
        )
    safe_times = jnp.where(native_valid, times, prepared.plan.save_times_s[0])
    safe_states = _safe_states(states, initial_state, native_valid)
    observed, current = _observe_selected_outputs(
        prepared, safe_times, safe_states, runtime, native_solution
    )
    if not isinstance(observed, BatteryModelOutput):
        raise TypeError("Battery adapter observe must return BatteryModelOutput.")
    expected = safe_times.shape + (len(prepared.plan.model.observable_names),)
    if observed.values.shape != expected:
        raise ValueError(f"Battery adapter observation shape must be {expected}.")
    available = jnp.concatenate((current[:, None], observed.values), axis=-1)
    selected = jnp.take(available, prepared.output_indices, axis=-1)
    selected_finite = jnp.all(jnp.isfinite(selected), axis=-1)
    valid = native_valid & observed.domain_valid & selected_finite
    filled_times = jnp.where(native_valid, prepared.plan.save_times_s, jnp.inf)
    filled_values = jnp.where(valid[:, None], selected, jnp.zeros_like(selected))
    outputs = BatterySelectedOutputs(
        filled_times,
        filled_values,
        valid,
        names=prepared.plan.outputs.names,
        units=prepared.output_units,
    )
    all_observables_finite = jnp.all(jnp.isfinite(observed.values), axis=-1)
    domain_ok = jnp.all((~native_valid) | observed.domain_valid)
    finite_ok = jnp.all((~native_valid) | all_observables_finite)
    return outputs, domain_ok, finite_ok


def _materialize_neutral(shape_tree: Any, /) -> Any:
    """Materialize zero-filled arrays from an abstract ``eqx.filter_eval_shape`` template."""
    return jax.tree.map(
        lambda value: (
            jnp.zeros(value.shape, value.dtype)
            if isinstance(value, jax.ShapeDtypeStruct)
            else value
        ),
        shape_tree,
    )


def _resolve_ode_precision(solver: AbstractTemporalSolver, /) -> TemporalPrecisionPolicy:
    if isinstance(solver, (SSPRK33, SSPRK54)):
        return solver.precision
    return TemporalPrecisionPolicy()


def _ode_solver_provenance(solver: AbstractTemporalSolver, /) -> tuple[str, str]:
    if isinstance(solver, AbstractGeometricSolver):
        return solver.solver_id, solver.resolved_method
    return solver.solver_id, type(solver).__name__


def _build_ode_solve_evidence(
    problem: DifferentialProblem,
    solve_plan: BatteryODESolvePlan,
    controller: AbstractDifferentialStepController,
    event: DifferentialEvent | None,
    precision: TemporalPrecisionPolicy,
    solver_configuration_id: str,
    /,
) -> TemporalSolveEvidence:
    selected_adjoint: AbstractTemporalAdjoint = (
        OnlineBinomialAdjoint() if solve_plan.adjoint is None else solve_plan.adjoint
    )
    diff_evidence = temporal_differentiation_evidence(
        selected_adjoint,
        adaptive=controller.is_adaptive,
        has_event=event is not None,
        event_aware=event is not None,
        stochastic=problem.stochastic,
        maximum_steps=solve_plan.maximum_steps,
    )
    return TemporalSolveEvidence(
        temporal_method_capabilities(solve_plan.solver),
        diff_evidence,
        equation_form="explicit-ode",
        backend_id="backend:native",
        configuration_id=solver_configuration_id,
        controller_id=controller.controller_id,
        event_id=None if event is None else event.event_id,
        adaptive=controller.is_adaptive,
        dense=False,
        maximum_steps=solve_plan.maximum_steps,
        precision_evidence=precision.evidence_for(problem.initial_state, problem.t0),
        state_coordinates=None,
    )


def _build_ode_event_tape(
    event: DifferentialEvent | None,
    initial_state: PyTree,
    precision: TemporalPrecisionPolicy,
    backend_result: Array,
    event_terminated: Array,
    /,
) -> HybridEventTape | None:
    if event is None or not eqx.is_array_like(initial_state):
        return None
    y0_arr = jnp.asarray(initial_state)
    cap_ev = event.maximum_events
    r_dtype = y0_arr.real.dtype
    zeros_t = jnp.zeros((cap_ev,), dtype=r_dtype)
    ones_t = jnp.ones((cap_ev,), dtype=r_dtype)
    zeros_s = jnp.asarray(
        precision.output(jnp.zeros((cap_ev,) + y0_arr.shape, dtype=y0_arr.dtype))
    )
    false_ev = jnp.zeros((cap_ev,), dtype=jnp.bool_)
    policy = HybridReplayPolicy(
        cap_ev,
        grazing_tolerance=event.grazing_tolerance,
        simultaneous_tolerance=event.simultaneous_tolerance,
    )
    return HybridEventTape(
        event_indices=jnp.full((cap_ev,), -1, dtype=jnp.int32),
        event_times=zeros_t,
        states_before=zeros_s,
        states_after=zeros_s,
        guard_residuals=zeros_t,
        transversality=zeros_t,
        saltation_valid=false_ev,
        determinant_signs=ones_t,
        log_abs_determinants=zeros_t,
        log_jacobian_valid=false_ev,
        active=false_ev,
        event_count=jnp.int32(0),
        terminal=event_terminated,
        capacity_exceeded=jnp.asarray(False, dtype=jnp.bool_),
        status=backend_result,
        policy_id=policy.policy_id,
        schedule_id=event.event_id,
    )


def _build_native_ode_solution(
    problem: DifferentialProblem,
    initial_state: PyTree,
    solve_plan: BatteryODESolvePlan,
    controller: AbstractDifferentialStepController,
    event: DifferentialEvent | None,
    solver_configuration_id: str,
    /,
    *,
    times: Array,
    states: PyTree,
    valid: Array,
    terminal_time: Array,
    terminal_state: PyTree,
    backend_result: Array,
    backend_successful: Array,
    event_terminated: Array,
    event_mask: Any,
    stat_values: dict[str, Array] | None = None,
) -> DifferentialSolution:
    precision = _resolve_ode_precision(solve_plan.solver)
    solver_id, resolved_method = _ode_solver_provenance(solve_plan.solver)
    evidence = _build_ode_solve_evidence(
        problem, solve_plan, controller, event, precision, solver_configuration_id
    )
    stats: dict[str, Any] = {
        key: jnp.int32(0) if stat_values is None else stat_values[key]
        for key in _ODE_STAT_KEYS
    }
    stats["max_steps"] = solve_plan.maximum_steps
    tape = _build_ode_event_tape(
        event, initial_state, precision, backend_result, event_terminated
    )
    if tape is not None:
        stats["event_tape"] = tape
    return DifferentialSolution(
        times=times,
        states=states,
        valid=valid,
        terminal_time=terminal_time,
        terminal_state=terminal_state,
        sample_shape=(),
        interpolation=None,
        backend_result=backend_result,
        stats=stats,
        event_mask=event_mask,
        realization=None,
        wiener_term_slices=problem.wiener_term_slices,
        solver_name=type(solve_plan.solver).__name__,
        interpretation=problem.interpretation,
        state_geometry_id=problem.state_geometry_id,
        solver_id=solver_id,
        resolved_method=resolved_method,
        discretization_bundle=problem.discretization_bundle,
        backend_successful=backend_successful,
        event_terminated=event_terminated,
        temporal_evidence=evidence,
        problem_id=problem.problem_id,
    )


def _ode_clock_dtype(
    solver: AbstractTemporalSolver, problem: DifferentialProblem, /
) -> jnp.dtype:
    precision = _resolve_ode_precision(solver)
    evidence = precision.evidence_for(problem.initial_state, problem.t0)
    observed = dict(evidence.observed)
    coeff = observed.get("coefficient")
    if not isinstance(coeff, str):
        raise ValueError(
            "TemporalPrecisionPolicy must report a string coefficient dtype."
        )
    return jnp.dtype(coeff)


def _neutral_ode_solution(
    problem: DifferentialProblem,
    initial_state: PyTree,
    save_count: int,
    solve_plan: BatteryODESolvePlan,
    controller: AbstractDifferentialStepController,
    event: DifferentialEvent | None,
    solver_configuration_id: str,
    /,
) -> DifferentialSolution:
    """Allocate an inactive native ODE solution directly from static shapes."""
    precision = _resolve_ode_precision(solve_plan.solver)
    clock_dtype = _ode_clock_dtype(solve_plan.solver, problem)
    times = jnp.zeros((save_count,), dtype=clock_dtype)
    valid = jnp.zeros((save_count,), dtype=jnp.bool_)
    out_initial = precision.output(jax.tree.map(jnp.asarray, initial_state))
    states = jax.tree.map(
        lambda leaf: jnp.zeros((save_count,) + leaf.shape, dtype=leaf.dtype),
        out_initial,
    )
    terminal_state = jax.tree.map(jnp.zeros_like, out_initial)
    event_mask: Any = (
        None
        if event is None
        else jax.tree.unflatten(
            event.condition_treedef,
            [jnp.asarray(False, dtype=jnp.bool_) for _ in event.flat_conditions],
        )
    )
    false_flag = jnp.asarray(False, dtype=jnp.bool_)
    return _build_native_ode_solution(
        problem,
        initial_state,
        solve_plan,
        controller,
        event,
        solver_configuration_id,
        times=times,
        states=states,
        valid=valid,
        terminal_time=jnp.asarray(0.0, dtype=clock_dtype),
        terminal_state=terminal_state,
        backend_result=jnp.int32(0),
        backend_successful=false_flag,
        event_terminated=false_flag,
        event_mask=event_mask,
    )


def _initial_ode_solution_from_template(
    template: DifferentialSolution,
    initial_state: PyTree,
    t0: Array,
    winner_index: Array,
    guard_count: int,
    /,
    *,
    flat_event_mask: bool = False,
) -> DifferentialSolution:
    solution = _materialize_neutral(template)
    t0_clock = jnp.asarray(t0, dtype=solution.times.dtype)
    times = jnp.full_like(solution.times, jnp.nan).at[0].set(t0_clock)
    valid = jnp.zeros_like(solution.valid).at[0].set(True)
    states = jax.tree.map(
        lambda buffer, leaf: (
            jnp.full_like(buffer, jnp.nan)
            .at[0]
            .set(jnp.asarray(leaf, dtype=buffer.dtype))
        ),
        solution.states,
        initial_state,
    )
    terminal_state = jax.tree.map(
        lambda buffer, leaf: jnp.asarray(leaf, dtype=buffer.dtype),
        solution.terminal_state,
        initial_state,
    )
    initial_mask = tuple(winner_index == jnp.int32(index) for index in range(guard_count))
    event_mask: Any = (
        initial_mask
        if flat_event_mask
        else (
            initial_mask,
            tuple(jnp.asarray(False, dtype=jnp.bool_) for _ in range(guard_count)),
        )
    )
    return eqx.tree_at(
        lambda value: (
            value.times,
            value.states,
            value.valid,
            value.terminal_time,
            value.terminal_state,
            value.terminal_valid,
            value.backend_result,
            value.backend_successful,
            value.event_terminated,
            value.event_mask,
        ),
        solution,
        (
            times,
            states,
            valid,
            t0_clock,
            terminal_state,
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(int(TemporalStatus.EVENT_OCCURRED), dtype=jnp.int32),
            jnp.asarray(True, dtype=jnp.bool_),
            jnp.asarray(True, dtype=jnp.bool_),
            event_mask,
        ),
    )


def _initial_ode_solution(
    problem: DifferentialProblem,
    initial_state: PyTree,
    save_count: int,
    solve_plan: BatteryODESolvePlan,
    controller: AbstractDifferentialStepController,
    event: DifferentialEvent | None,
    solver_configuration_id: str,
    t0: Array,
    winner_index: Array,
    guard_count: int,
    /,
    *,
    flat_event_mask: bool = False,
) -> DifferentialSolution:
    """Represent an immediate startup guard termination without tracing the solver twice."""
    precision = _resolve_ode_precision(solve_plan.solver)
    clock_dtype = _ode_clock_dtype(solve_plan.solver, problem)
    t0_clock = jnp.asarray(t0, dtype=clock_dtype)
    times = jnp.full((save_count,), jnp.nan, dtype=clock_dtype).at[0].set(t0_clock)
    valid = jnp.zeros((save_count,), dtype=jnp.bool_).at[0].set(True)
    out_initial = precision.output(jax.tree.map(jnp.asarray, initial_state))
    states = jax.tree.map(
        lambda leaf: (
            jnp.full((save_count,) + leaf.shape, jnp.nan, dtype=leaf.dtype)
            .at[0]
            .set(leaf)
        ),
        out_initial,
    )
    initial_mask = tuple(winner_index == jnp.int32(index) for index in range(guard_count))
    event_mask: Any = (
        initial_mask
        if flat_event_mask
        else (
            initial_mask,
            tuple(jnp.asarray(False, dtype=jnp.bool_) for _ in range(guard_count)),
        )
    )
    true_flag = jnp.asarray(True, dtype=jnp.bool_)
    return _build_native_ode_solution(
        problem,
        initial_state,
        solve_plan,
        controller,
        event,
        solver_configuration_id,
        times=times,
        states=states,
        valid=valid,
        terminal_time=t0_clock,
        terminal_state=out_initial,
        backend_result=jnp.asarray(int(TemporalStatus.EVENT_OCCURRED), dtype=jnp.int32),
        backend_successful=true_flag,
        event_terminated=true_flag,
        event_mask=event_mask,
    )


def _segment_startup_hits(
    prepared: PreparedBatteryExperiment,
    bindings: tuple[tuple[int, int, int, float, float], ...],
    segment_index: int,
    t_start: Array,
    state: PyTree,
    segment_runtime: BatteryRuntimeInputs,
    /,
) -> tuple[tuple[int, ...], Array]:
    local_entries = tuple(
        (index, binding)
        for index, binding in enumerate(bindings)
        if binding[1] == segment_index
    )
    if not local_entries:
        return (), jnp.empty((0,), dtype=jnp.bool_)
    margins = jnp.stack(
        tuple(
            _protocol_guard(prepared, index, binding[0], binding[2])(
                t_start, state, segment_runtime
            )
            for index, binding in local_entries
        )
    )
    hits = jnp.isfinite(margins) & (margins <= jnp.asarray(0.0, dtype=margins.dtype))
    return tuple(index for index, _ in local_entries), hits


_ODE_STAT_KEYS = (
    "num_steps",
    "num_accepted_steps",
    "num_rejected_steps",
    "num_nonlinear_iterations",
    "num_linear_iterations",
    "num_events",
)


def _pad_strictly_increasing_times(
    local_times: np.ndarray, target_len: int, dtype: np.dtype, /
) -> np.ndarray:
    """Pad strictly increasing segment save times inside ``(start, end)`` to ``target_len``."""
    base = np.asarray(local_times, dtype=np.float64)
    if base.size == target_len:
        return base.astype(dtype)
    need = target_len - base.size
    gaps = np.diff(base)
    widest = int(np.argmax(gaps))
    extras = np.linspace(base[widest], base[widest + 1], need + 2, dtype=np.float64)[1:-1]
    candidate = np.sort(np.concatenate((base, extras))).astype(dtype)
    if candidate.size == target_len and np.all(np.diff(candidate) > 0.0):
        return candidate
    points = base.astype(dtype)
    while points.size < target_len:
        inserted = False
        order = np.argsort(-np.diff(points))
        for gap_idx in order:
            lo = points[gap_idx]
            hi = points[gap_idx + 1]
            mid = np.asarray(0.5 * (float(lo) + float(hi)), dtype=dtype)
            if not (lo < mid < hi):
                mid = np.nextafter(lo, hi)
            if lo < mid < hi:
                points = np.insert(points, gap_idx + 1, mid)
                inserted = True
                break
        if not inserted:
            raise ValueError(
                "Battery segment interval cannot represent padded save-time nodes."
            )
    return points


@final
class _ExtrapolatingSegmentTable(StrictModule, NonTrainableState):
    """Uniform padded segment schedule and guard table for O(1)-compiled scanned ESDIRK."""

    starts: Array
    ends: Array
    local_save_times: Array
    owner_segment: Array
    owner_local_index: Array
    guard_active: Array
    guard_global_index: Array
    guard_output_index: Array
    guard_polarity: Array
    slot_has_current: tuple[bool, ...] = eqx.field(static=True)
    slot_has_observable: tuple[bool, ...] = eqx.field(static=True)
    segment_count: int = eqx.field(static=True)
    padded_save_count: int = eqx.field(static=True)
    max_guards_per_segment: int = eqx.field(static=True)
    total_guard_count: int = eqx.field(static=True)


def _build_segment_guard_tables(
    bindings: tuple[tuple[int, int, int, float, float], ...],
    segment_count: int,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[bool, ...],
    tuple[bool, ...],
    int,
]:
    per_segment: list[list[tuple[int, int, int]]] = [[] for _ in range(segment_count)]
    for global_idx, (output_idx, step_idx, polarity, _, _) in enumerate(bindings):
        per_segment[step_idx].append((global_idx, output_idx, polarity))
    max_guards = max((len(entries) for entries in per_segment), default=0)
    guard_active = np.zeros((segment_count, max_guards), dtype=np.bool_)
    guard_global_idx = np.zeros((segment_count, max_guards), dtype=np.int32)
    guard_output_idx = np.zeros((segment_count, max_guards), dtype=np.int32)
    guard_polarity = np.ones((segment_count, max_guards), dtype=np.int32)
    for seg_idx, entries in enumerate(per_segment):
        for slot, (global_idx, output_idx, polarity) in enumerate(entries):
            guard_active[seg_idx, slot] = True
            guard_global_idx[seg_idx, slot] = global_idx
            guard_output_idx[seg_idx, slot] = output_idx
            guard_polarity[seg_idx, slot] = polarity
    slot_has_current = tuple(
        bool(np.any(guard_active[:, slot] & (guard_output_idx[:, slot] < 0)))
        for slot in range(max_guards)
    )
    slot_has_observable = tuple(
        bool(np.any(guard_active[:, slot] & (guard_output_idx[:, slot] >= 0)))
        for slot in range(max_guards)
    )
    return (
        guard_active,
        guard_global_idx,
        guard_output_idx,
        guard_polarity,
        slot_has_current,
        slot_has_observable,
        max_guards,
    )


def _prepare_extrapolating_segment_table(
    prepared: PreparedBatteryExperiment, /
) -> _ExtrapolatingSegmentTable:
    boundaries = _static_protocol_boundaries(prepared.plan.protocol)
    bindings = _static_guard_bindings(prepared)
    requested = np.asarray(prepared.integration_times_s_host, dtype=np.float64)
    segment_count = len(boundaries) - 1
    time_dtype = np.dtype(prepared.plan.save_times_s.dtype)
    raw_locals: list[tuple[np.ndarray, np.ndarray]] = []
    for seg_idx, (start, end) in enumerate(
        zip(boundaries[:-1], boundaries[1:], strict=True)
    ):
        owns = ((requested >= start) if seg_idx == 0 else (requested > start)) & (
            requested <= end
        )
        global_host = np.nonzero(owns)[0]
        local_actual = np.unique(np.concatenate(([start], requested[global_host], [end])))
        raw_locals.append((global_host, local_actual))
    padded_len = max(local_actual.size for _, local_actual in raw_locals)
    padded_saves = np.empty((segment_count, padded_len), dtype=time_dtype)
    owner_segment = np.zeros((requested.size,), dtype=np.int32)
    owner_local_index = np.zeros((requested.size,), dtype=np.int32)
    for seg_idx, (global_host, local_actual) in enumerate(raw_locals):
        padded = _pad_strictly_increasing_times(local_actual, padded_len, time_dtype)
        padded_saves[seg_idx] = padded
        owner_segment[global_host] = seg_idx
        owner_local_index[global_host] = np.searchsorted(
            padded, requested[global_host].astype(time_dtype)
        )
    (
        guard_active,
        guard_global_idx,
        guard_output_idx,
        guard_polarity,
        slot_has_current,
        slot_has_observable,
        max_guards,
    ) = _build_segment_guard_tables(bindings, segment_count)
    return _ExtrapolatingSegmentTable(
        starts=jnp.asarray(boundaries[:-1], dtype=time_dtype),
        ends=jnp.asarray(boundaries[1:], dtype=time_dtype),
        local_save_times=jnp.asarray(padded_saves, dtype=time_dtype),
        owner_segment=jnp.asarray(owner_segment, dtype=jnp.int32),
        owner_local_index=jnp.asarray(owner_local_index, dtype=jnp.int32),
        guard_active=jnp.asarray(guard_active, dtype=jnp.bool_),
        guard_global_index=jnp.asarray(guard_global_idx, dtype=jnp.int32),
        guard_output_index=jnp.asarray(guard_output_idx, dtype=jnp.int32),
        guard_polarity=jnp.asarray(guard_polarity, dtype=jnp.int32),
        slot_has_current=slot_has_current,
        slot_has_observable=slot_has_observable,
        segment_count=segment_count,
        padded_save_count=padded_len,
        max_guards_per_segment=max_guards,
        total_guard_count=len(bindings),
    )


@final
class _BatteryScannedProtocolGuard(StrictModule, NonTrainableState):
    """Segment-indexed protocol stop guard with zero dynamic closure captures."""

    adapter: AbstractBatteryModelAdapter
    prepared_model: Any
    segment_starts: Array
    guard_active: Array
    guard_global_index: Array
    guard_output_index: Array
    guard_polarity: Array
    slot: int = eqx.field(static=True)
    has_current: bool = eqx.field(static=True)
    has_observable: bool = eqx.field(static=True)
    margin_dtype: jnp.dtype = eqx.field(static=True)

    def _observe_scalar(
        self,
        time: Array,
        state: PyTree[Any],
        runtime: BatteryRuntimeInputs,
        output_index: Array,
        /,
    ) -> Array:
        output = self.adapter.observe(self.prepared_model, time, state, runtime)
        if not isinstance(output, BatteryModelOutput):
            raise TypeError("Battery adapter observe must return BatteryModelOutput.")
        if output.values.shape != (len(self.adapter.observable_names),):
            raise ValueError("Scalar battery guard observation has an invalid shape.")
        return output.values[output_index]

    def _evaluate_value(
        self,
        time: Array,
        state: PyTree[Any],
        runtime: BatteryRuntimeInputs,
        output_index: Array,
        /,
    ) -> Array:
        if self.has_current and not self.has_observable:
            return _model_current(
                self.adapter, self.prepared_model, time, state, runtime
            ).astype(self.margin_dtype)
        if self.has_observable and not self.has_current:
            return self._observe_scalar(time, state, runtime, output_index).astype(
                self.margin_dtype
            )
        return jax.lax.cond(
            output_index < jnp.int32(0),
            lambda: _model_current(
                self.adapter, self.prepared_model, time, state, runtime
            ).astype(self.margin_dtype),
            lambda: self._observe_scalar(
                time, state, runtime, jnp.maximum(output_index, 0)
            ).astype(self.margin_dtype),
        )

    def __call__(
        self, time: Array, state: PyTree[Any], runtime: BatteryRuntimeInputs, /
    ) -> Array:
        seg_start = runtime.input_policy.times[0]
        seg_idx = jnp.clip(
            jnp.searchsorted(self.segment_starts, seg_start, side="right") - 1,
            0,
            self.segment_starts.shape[0] - 1,
        )
        active = self.guard_active[seg_idx, self.slot]
        output_index = self.guard_output_index[seg_idx, self.slot]
        threshold_index = self.guard_global_index[seg_idx, self.slot]
        polarity = self.guard_polarity[seg_idx, self.slot]
        threshold = runtime.stop_thresholds[threshold_index].astype(self.margin_dtype)

        def eval_margin() -> Array:
            value = self._evaluate_value(time, state, runtime, output_index)
            return polarity.astype(self.margin_dtype) * (value - threshold)

        return jax.lax.cond(
            active,
            eval_margin,
            lambda: jnp.ones((), dtype=self.margin_dtype),
        )


def _scanned_ode_event(
    prepared: PreparedBatteryExperiment,
    solve_plan: BatteryODESolvePlan,
    table: _ExtrapolatingSegmentTable,
    margin_dtype: jnp.dtype,
    /,
) -> DifferentialEvent | None:
    if table.max_guards_per_segment == 0:
        return None
    protocol_id = prepared.plan.protocol.protocol_id
    conditions = tuple(
        DifferentialEventCondition(
            _BatteryScannedProtocolGuard(
                prepared.plan.model,
                prepared.prepared_model,
                table.starts,
                table.guard_active,
                table.guard_global_index,
                table.guard_output_index,
                table.guard_polarity,
                slot=slot,
                has_current=table.slot_has_current[slot],
                has_observable=table.slot_has_observable[slot],
                margin_dtype=margin_dtype,
            ),
            direction=-1,
            priority=0,
            terminal=True,
            condition_id=f"battery:{protocol_id}:scanned-stop:{slot}",
        )
        for slot in range(table.max_guards_per_segment)
    )
    root_termination = NonlinearTermination(
        absolute_residual=solve_plan.event_absolute_tolerance,
        relative_residual=solve_plan.event_relative_tolerance,
        absolute_step=solve_plan.event_absolute_tolerance,
        relative_step=solve_plan.event_relative_tolerance,
        maximum_steps=100,
    )
    return DifferentialEvent(
        conditions,
        root_method=TOMS748(),
        root_termination=root_termination,
        simultaneous_tolerance=solve_plan.event_absolute_tolerance,
        minimum_event_separation=0.0,
        maximum_events=1,
    )


def _scanned_startup_hits(
    event: DifferentialEvent,
    seg_start: Array,
    state: PyTree,
    local_runtime: BatteryRuntimeInputs,
    seg_guard_active: Array,
    /,
) -> Array:
    margins = jnp.stack(
        tuple(
            cond.guard(seg_start, state, local_runtime)
            for cond in event.flat_conditions
            if isinstance(cond, DifferentialEventCondition)
        )
    )
    return (
        seg_guard_active
        & jnp.isfinite(margins)
        & (margins <= jnp.asarray(0.0, dtype=margins.dtype))
    )


def _merge_scanned_guard_masks(
    init_mask: Array,
    cross_mask: Array,
    local_event_mask: Any,
    seg_guard_active: Array,
    seg_guard_global_idx: Array,
    active: Array,
    startup_fired: Array,
    guard_count: int,
    /,
) -> tuple[Array, Array]:
    if guard_count == 0 or local_event_mask is None:
        return init_mask, cross_mask
    local_mask = jnp.stack(
        tuple(jnp.asarray(value, dtype=jnp.bool_) for value in local_event_mask)
    )
    effective = active & seg_guard_active & local_mask
    global_ids = jnp.arange(guard_count, dtype=jnp.int32)[:, None]
    slot_match = global_ids == seg_guard_global_idx[None, :]
    next_init = init_mask | jnp.any(
        slot_match & (effective & startup_fired)[None, :], axis=1
    )
    next_cross = cross_mask | jnp.any(
        slot_match & (effective & (~startup_fired))[None, :], axis=1
    )
    return next_init, next_cross


def _assemble_segmented_ode_solution(
    problem: DifferentialProblem,
    initial_state: PyTree,
    solve_plan: BatteryODESolvePlan,
    controller: AbstractDifferentialStepController,
    event: DifferentialEvent | None,
    solver_configuration_id: str,
    table: _ExtrapolatingSegmentTable,
    final_carry: tuple[Any, ...],
    seg_outputs: tuple[Array, Array, PyTree],
    /,
) -> DifferentialSolution:
    (
        _,
        _,
        backend_ok,
        event_terminated,
        terminal_time,
        terminal_state,
        final_status,
        init_mask,
        cross_mask,
        stat_totals,
    ) = final_carry
    seg_times, seg_valid, seg_states = seg_outputs
    stitched_times = seg_times[table.owner_segment, table.owner_local_index]
    stitched_valid = seg_valid[table.owner_segment, table.owner_local_index]
    stitched_states = jax.tree.map(
        lambda arr: arr[table.owner_segment, table.owner_local_index],
        seg_states,
    )
    guard_count = table.total_guard_count
    event_mask: Any = (
        None
        if guard_count == 0
        else (
            tuple(init_mask[index] for index in range(guard_count)),
            tuple(cross_mask[index] for index in range(guard_count)),
        )
    )
    stat_values = {key: stat_totals[index] for index, key in enumerate(_ODE_STAT_KEYS)}
    return _build_native_ode_solution(
        problem,
        initial_state,
        solve_plan,
        controller,
        event,
        solver_configuration_id,
        times=stitched_times,
        states=stitched_states,
        valid=stitched_valid,
        terminal_time=terminal_time,
        terminal_state=terminal_state,
        backend_result=final_status,
        backend_successful=backend_ok,
        event_terminated=event_terminated,
        event_mask=event_mask,
        stat_values=stat_values,
    )


def _solve_scanned_segment(
    *,
    seg_policy_template: HeldInputPolicy,
    segment_problem_template: DifferentialProblem,
    runtime: BatteryRuntimeInputs,
    solve_plan: BatteryODESolvePlan,
    controller: AbstractDifferentialStepController,
    event: DifferentialEvent | None,
    seg_config_id: str,
    table: _ExtrapolatingSegmentTable,
    current_state: PyTree,
    active: Array,
    seg_start: Array,
    seg_end: Array,
    seg_current: Array,
    seg_save_times: Array,
    seg_guard_active: Array,
) -> tuple[DifferentialSolution, Array]:
    seg_times = jnp.stack((seg_start, seg_end))
    local_policy = eqx.tree_at(
        lambda policy: (
            policy.reconstruction.series.support.coordinates,
            policy.reconstruction.series.values,
        ),
        seg_policy_template,
        (seg_times, seg_current),
    )
    local_runtime = eqx.tree_at(
        lambda value: (value.input_policy, value.observation_input_policy),
        runtime,
        (local_policy, local_policy),
    )
    local_problem = eqx.tree_at(
        lambda value: (value.initial_state, value.t0, value.t1, value.args),
        segment_problem_template,
        (
            current_state,
            seg_start.astype(segment_problem_template.t0.dtype),
            seg_end.astype(segment_problem_template.t1.dtype),
            local_runtime,
        ),
    )

    def run_native() -> DifferentialSolution:
        return solve_differential(
            local_problem,
            save_times=seg_save_times,
            solver=solve_plan.solver,
            stepsize_controller=controller,
            adjoint=solve_plan.adjoint,
            dt0=solve_plan.dt0,
            event=event,
            rtol=solve_plan.relative_tolerance,
            atol=solve_plan.absolute_tolerance,
            dense=False,
            max_steps=solve_plan.maximum_steps,
            throw=False,
            solver_configuration_id=seg_config_id,
        )

    def run_active() -> tuple[DifferentialSolution, Array]:
        if event is None:
            return run_native(), jnp.asarray(False, dtype=jnp.bool_)
        startup_hits = _scanned_startup_hits(
            event, seg_start, current_state, local_runtime, seg_guard_active
        )
        hit_any = jnp.any(startup_hits)
        local_winner = jnp.argmax(startup_hits).astype(jnp.int32)
        sol = jax.lax.cond(
            hit_any,
            lambda: _initial_ode_solution(
                local_problem,
                current_state,
                table.padded_save_count,
                solve_plan,
                controller,
                event,
                seg_config_id,
                seg_start,
                local_winner,
                table.max_guards_per_segment,
                flat_event_mask=True,
            ),
            run_native,
        )
        return sol, hit_any

    neutral = _neutral_ode_solution(
        local_problem,
        current_state,
        table.padded_save_count,
        solve_plan,
        controller,
        event,
        seg_config_id,
    )
    return jax.lax.cond(
        active,
        run_active,
        lambda: (neutral, jnp.asarray(False, dtype=jnp.bool_)),
    )


def _advance_scanned_carry(
    carry: tuple[Any, ...],
    local_sol: DifferentialSolution,
    startup_fired: Array,
    seg_guard_active: Array,
    seg_guard_global_idx: Array,
    total_guard_count: int,
    /,
) -> tuple[tuple[Any, ...], tuple[Array, Array, PyTree]]:
    (
        current_state,
        active,
        backend_ok,
        event_terminated,
        terminal_time,
        terminal_state,
        final_status,
        init_mask,
        cross_mask,
        stat_totals,
    ) = carry
    local_ok = jnp.asarray(local_sol.backend_successful, dtype=jnp.bool_)
    local_ev = jnp.asarray(local_sol.event_terminated, dtype=jnp.bool_)
    next_init, next_cross = _merge_scanned_guard_masks(
        init_mask,
        cross_mask,
        local_sol.event_mask,
        seg_guard_active,
        seg_guard_global_idx,
        active,
        startup_fired,
        total_guard_count,
    )
    local_stats = jnp.stack(
        tuple(
            jnp.asarray(local_sol.stats[key], dtype=jnp.int32) for key in _ODE_STAT_KEYS
        )
    )
    continuing = active & local_ok & (~local_ev)
    next_state = jax.tree.map(
        lambda prev, nxt: jnp.where(continuing, nxt[-1], prev),
        current_state,
        local_sol.states,
    )
    next_carry = (
        next_state,
        continuing,
        backend_ok & ((~active) | local_ok),
        event_terminated | (active & local_ev),
        jnp.where(active, local_sol.terminal_time, terminal_time),
        jax.tree.map(
            lambda prev, nxt: jnp.where(active, nxt, prev),
            terminal_state,
            local_sol.terminal_state,
        ),
        jnp.where(
            active,
            jnp.asarray(local_sol.backend_result, dtype=jnp.int32),
            final_status,
        ),
        next_init,
        next_cross,
        stat_totals + jnp.where(active, local_stats, 0),
    )
    out_times = jnp.where(
        active, local_sol.times, jnp.asarray(jnp.nan, dtype=local_sol.times.dtype)
    )
    out_valid = active & local_sol.valid
    out_states = jax.tree.map(
        lambda arr: jnp.where(active, arr, jnp.asarray(jnp.nan, dtype=arr.dtype)),
        local_sol.states,
    )
    return next_carry, (out_times, out_valid, out_states)


def _solve_ode_extrapolating_segments(
    prepared: PreparedBatteryExperiment,
    problem: DifferentialProblem,
    initial_state: PyTree,
    solve_plan: BatteryODESolvePlan,
    runtime: BatteryRuntimeInputs,
    /,
) -> DifferentialSolution:
    """Single-traced ``jax.lax.scan`` solve for ESDIRK solvers with ``c_i > 1``."""
    table = _prepare_extrapolating_segment_table(prepared)
    boundaries = _static_protocol_boundaries(prepared.plan.protocol)
    time_dtype = prepared.plan.save_times_s.dtype
    clock_dtype = _ode_clock_dtype(solve_plan.solver, problem)
    margin_dtype = jnp.result_type(
        runtime.stop_thresholds.dtype,
        *(jnp.asarray(leaf).dtype for leaf in jax.tree.leaves(initial_state)),
    )
    seg_policy_template = (
        prepared.segment_policy_template
        if prepared.segment_policy_template is not None
        else _clip_segment_current(
            HeldInputPolicy(
                jnp.asarray((boundaries[0], boundaries[1]), dtype=time_dtype),
                runtime.input_policy.values[:1],
                input_layout=runtime.input_policy.input_layout,
                node_side="right",
                policy_id=f"{runtime.input_policy.policy_id}:protocol-segment",
            )
        )
    )
    event = _scanned_ode_event(prepared, solve_plan, table, margin_dtype)
    controller = solve_plan.stepsize_controller
    seg_config_id = f"{solve_plan.solve_plan_id}:segmented"
    precision = _resolve_ode_precision(solve_plan.solver)
    out_initial = precision.output(jax.tree.map(jnp.asarray, initial_state))

    def scan_body(
        carry: tuple[Any, ...],
        seg_row: tuple[Array, Array, Array, Array, Array, Array],
    ) -> tuple[tuple[Any, ...], tuple[Array, Array, PyTree]]:
        (
            seg_start,
            seg_end,
            seg_current,
            seg_save_times,
            seg_guard_active,
            seg_guard_global_idx,
        ) = seg_row
        local_sol, startup_fired = _solve_scanned_segment(
            seg_policy_template=seg_policy_template,
            segment_problem_template=problem,
            runtime=runtime,
            solve_plan=solve_plan,
            controller=controller,
            event=event,
            seg_config_id=seg_config_id,
            table=table,
            current_state=carry[0],
            active=carry[1],
            seg_start=seg_start,
            seg_end=seg_end,
            seg_current=seg_current,
            seg_save_times=seg_save_times,
            seg_guard_active=seg_guard_active,
        )
        return _advance_scanned_carry(
            carry,
            local_sol,
            startup_fired,
            seg_guard_active,
            seg_guard_global_idx,
            table.total_guard_count,
        )

    init_carry: tuple[Any, ...] = (
        initial_state,
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.asarray(True, dtype=jnp.bool_),
        jnp.asarray(False, dtype=jnp.bool_),
        jnp.asarray(boundaries[0], dtype=clock_dtype),
        out_initial,
        jnp.asarray(int(TemporalStatus.SUCCESS), dtype=jnp.int32),
        jnp.zeros((table.total_guard_count,), dtype=jnp.bool_),
        jnp.zeros((table.total_guard_count,), dtype=jnp.bool_),
        jnp.zeros((len(_ODE_STAT_KEYS),), dtype=jnp.int32),
    )
    scan_xs = (
        table.starts,
        table.ends,
        runtime.input_policy.values[:, None, :],
        table.local_save_times,
        table.guard_active,
        table.guard_global_index,
    )
    final_carry, seg_outputs = jax.lax.scan(scan_body, init_carry, scan_xs)
    return _assemble_segmented_ode_solution(
        problem,
        initial_state,
        solve_plan,
        controller,
        event,
        seg_config_id,
        table,
        final_carry,
        seg_outputs,
    )


def _solve_ode(
    prepared: PreparedBatteryExperiment,
    problem: DifferentialProblem,
    initial_state: PyTree,
    solve_plan: BatteryODESolvePlan,
    runtime: BatteryRuntimeInputs,
    /,
) -> DifferentialSolution:
    if isinstance(solve_plan.solver, (Kvaerno4, Kvaerno5)):
        if len(prepared.plan.protocol.steps) > 1:
            return _solve_ode_extrapolating_segments(
                prepared, problem, initial_state, solve_plan, runtime
            )
        template = prepared.segment_policy_template
        forcing = (
            _clip_segment_current(runtime.input_policy)
            if template is None
            else _bind_policy_values(template, runtime.input_policy.values)
        )
        local_runtime = eqx.tree_at(
            lambda value: (value.input_policy, value.observation_input_policy),
            runtime,
            (forcing, forcing),
        )
        ode_problem = eqx.tree_at(lambda value: value.args, problem, local_runtime)
    else:
        left_policy_template = (
            None
            if len(prepared.plan.protocol.steps) == 1
            else prepared.left_policy_template
        )
        ode_problem = eqx.tree_at(
            lambda value: value.drift,
            problem,
            _BatterySideAwareDrift(problem.drift, left_policy_template),
        )
    event = _ode_event(prepared, solve_plan)
    controller = (
        solve_plan.stepsize_controller
        if prepared.stepsize_controller is None
        else prepared.stepsize_controller
    )
    save_times = prepared.integration_time_grid.times

    def run_solve() -> DifferentialSolution:
        return solve_differential(
            ode_problem,
            save_times=save_times,
            solver=solve_plan.solver,
            stepsize_controller=controller,
            adjoint=solve_plan.adjoint,
            dt0=solve_plan.dt0,
            event=event,
            rtol=solve_plan.relative_tolerance,
            atol=solve_plan.absolute_tolerance,
            dense=False,
            max_steps=solve_plan.maximum_steps,
            throw=False,
            solver_configuration_id=solve_plan.solve_plan_id,
        )

    bindings = _static_guard_bindings(prepared)
    t0 = save_times[0]
    step0_indices, hits = _segment_startup_hits(
        prepared, bindings, 0, t0, initial_state, _step_runtime(runtime, 0)
    )
    if not step0_indices:
        return run_solve()
    winner = jnp.asarray(step0_indices, dtype=jnp.int32)[jnp.argmax(hits)]
    if isinstance(solve_plan.solver, DiffraxMethod):
        template = eqx.filter_eval_shape(run_solve)
        return jax.lax.cond(
            jnp.any(hits),
            lambda: _initial_ode_solution_from_template(
                template,
                initial_state,
                t0,
                winner,
                prepared.plan.protocol.guard_count,
            ),
            run_solve,
        )
    return jax.lax.cond(
        jnp.any(hits),
        lambda: _initial_ode_solution(
            ode_problem,
            initial_state,
            save_times.size,
            solve_plan,
            controller,
            event,
            solve_plan.solve_plan_id,
            t0,
            winner,
            prepared.plan.protocol.guard_count,
        ),
        run_solve,
    )


def _identity_dae_reset(
    time: Array, state: Array, rate: Array, args: Any, /
) -> tuple[Array, Array]:
    del time, args
    return state, rate


def _dae_event_plan(
    prepared: PreparedBatteryExperiment, segment_index: int, /
) -> tuple[DAEEventPlan | None, tuple[int, ...]]:
    # DAE event plans are only built for DAE experiments, which own a DAE solve plan.
    solve_plan = cast(BatteryDAESolvePlan, prepared.plan.native_solve_plan)
    guards = []
    indices = []
    for index, binding in enumerate(_static_guard_bindings(prepared)):
        if binding[1] != segment_index:
            continue
        guards.append(_protocol_hybrid_guard(prepared, index, binding))
        indices.append(index)
    guards.extend(prepared.native_guards)
    indices.extend(
        range(
            prepared.plan.protocol.guard_count,
            prepared.plan.protocol.guard_count + len(prepared.native_guards),
        )
    )
    if not guards:
        return None, ()
    return DAEEventPlan(
        HybridSchedulePlan(
            tuple(ScheduledHybridGuard(guard) for guard in guards),
            maximum_events=solve_plan.maximum_events,
            simultaneous_tolerance=solve_plan.event_tolerance,
        ),
        tuple(
            DAEResetMap(
                _identity_dae_reset,
                DAEInitializationSpec.check_only(),
                reset_id=f"battery-stop:{guard.guard_id}",
            )
            for guard in guards
        ),
        solve_plan.event_consistency,
        event_tolerance=solve_plan.event_tolerance,
        grazing_tolerance=solve_plan.grazing_tolerance,
        localization_iterations=solve_plan.localization_iterations,
    ), tuple(indices)


def _neutral_dae_solution(
    native_prepared: PreparedDAESolve, runtime: BatteryRuntimeInputs, /
) -> DifferentialAlgebraicSolution:
    """Allocate inactive native slots without evaluating a physical trajectory."""
    return _materialize_neutral(
        eqx.filter_eval_shape(lambda: solve_dae(native_prepared, args=runtime))
    )


def _initial_guard_margins(
    event_plan: DAEEventPlan,
    time: Array,
    initialization: DAEInitializationResult,
    runtime: BatteryRuntimeInputs,
    /,
) -> Array:
    return jax.lax.cond(
        initialization.valid,
        lambda: jnp.stack(
            tuple(
                scheduled.guard.guard(time, initialization.state, runtime)
                for scheduled in event_plan.schedule.events
            )
        ),
        lambda: jnp.ones(
            (len(event_plan.schedule.events),), dtype=initialization.state.real.dtype
        ),
    )


def _initial_dae_solution(
    native_prepared: PreparedDAESolve,
    runtime: BatteryRuntimeInputs,
    initialization: DAEInitializationResult,
    event_plan: DAEEventPlan | None,
    /,
) -> DifferentialAlgebraicSolution:
    """Represent a genuine initial consistency failure or immediate terminal guard."""
    solution = _neutral_dae_solution(native_prepared, runtime)
    time = native_prepared.time_grid.times[0]
    count = native_prepared.time_grid.times.size
    state, rate = initialization.state, initialization.state_rate
    valid = jnp.zeros((count,), dtype=jnp.bool_).at[0].set(initialization.valid)
    states = jnp.zeros((count,) + state.shape, state.dtype).at[0].set(state)
    rates = jnp.zeros_like(states).at[0].set(rate)
    status = (
        jnp.full((count,), int(DAEStatus.NOT_RUN), dtype=jnp.int32)
        .at[0]
        .set(
            jnp.where(
                initialization.valid,
                int(DAEStatus.SUCCESS),
                int(DAEStatus.INITIALIZATION_FAILED),
            )
        )
    )
    events = None
    if event_plan is not None:
        events = empty_dae_event_result(event_plan, state)
        margins = _initial_guard_margins(event_plan, time, initialization, runtime)
        hits = jnp.isfinite(margins) & (margins <= 0.0)
        priorities = jnp.asarray(
            tuple(guard.guard.priority for guard in event_plan.schedule.events),
            dtype=jnp.int32,
        )
        winner = jnp.argmin(jnp.where(hits, priorities, jnp.iinfo(jnp.int32).max)).astype(
            jnp.int32
        )
        occurred = initialization.valid & jnp.any(hits)
        active = events.replay.active.at[0].set(occurred)
        recorded_states = events.states_before.at[0].set(state)
        recorded_rates = events.state_rates_before.at[0].set(rate)
        event_times = events.event_times.at[0].set(time)
        replay = eqx.tree_at(
            lambda value: (
                value.bracket_left_times,
                value.bracket_right_times,
                value.recorded_event_times,
                value.recorded_states_before,
                value.recorded_states_after,
                value.active,
            ),
            events.replay,
            (
                event_times,
                event_times,
                event_times,
                recorded_states,
                recorded_states,
                active,
            ),
        )
        events = eqx.tree_at(
            lambda value: (
                value.event_times,
                value.event_indices,
                value.states_before,
                value.states_after,
                value.state_rates_before,
                value.state_rates_after,
                value.guard_residuals,
                value.pre_residual_norms,
                value.post_residual_norms,
                value.valid,
                value.status,
                value.event_count,
                value.terminal,
                value.simultaneous,
                value.replay,
            ),
            events,
            (
                event_times,
                events.event_indices.at[0].set(winner),
                recorded_states,
                recorded_states,
                recorded_rates,
                recorded_rates,
                events.guard_residuals.at[0].set(margins[winner]),
                events.pre_residual_norms.at[0].set(initialization.residual_norm),
                events.post_residual_norms.at[0].set(initialization.residual_norm),
                active,
                events.status.at[0].set(
                    jnp.where(
                        occurred, int(DAEEventStatus.SUCCESS), int(DAEEventStatus.NOT_RUN)
                    )
                ),
                occurred.astype(jnp.int32),
                occurred,
                events.simultaneous.at[0].set(jnp.sum(hits) > 1),
                replay,
            ),
        )
    termination = jnp.where(
        initialization.valid,
        int(DAETerminationStatus.EVENT_TERMINATED),
        int(DAETerminationStatus.INITIALIZATION_FAILED),
    ).astype(jnp.int32)
    step_size = native_prepared.time_grid.durations[0]
    continuation = eqx.tree_at(
        lambda value: (
            value.time,
            value.states,
            value.state_rates,
            value.times,
            value.step_sizes,
            value.history_depth,
            value.accepted_order,
            value.previous_error_ratio,
            value.proposed_step_size,
            value.last_alpha,
        ),
        solution.continuation,
        (
            time,
            jnp.broadcast_to(state, solution.continuation.states.shape),
            jnp.broadcast_to(rate, solution.continuation.state_rates.shape),
            jnp.full_like(solution.continuation.times, time),
            jnp.full_like(solution.continuation.step_sizes, step_size),
            jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(1.0, dtype=state.real.dtype),
            step_size,
            1.0 / step_size,
        ),
    )
    if continuation.nonlinear_solve is not None:
        dynamic_stage, _ = eqx.partition(native_prepared.stage_solve, eqx.is_array)
        continuation = eqx.tree_at(
            lambda value: value.nonlinear_solve, continuation, dynamic_stage
        )
    solution = eqx.tree_at(
        lambda value: (value.continuation, value.temporal_mesh.initial_time),
        solution,
        (continuation, time),
    )
    return eqx.tree_at(
        lambda value: (
            value.times,
            value.states,
            value.state_rates,
            value.valid,
            value.rate_valid,
            value.status,
            value.initialization,
            value.events,
            value.termination_status,
            value.residual_norm,
            value.residual_threshold,
            value.differential_residual_norm,
            value.constraint_norm,
        ),
        solution,
        (
            jnp.full_like(native_prepared.time_grid.times, jnp.inf).at[0].set(time),
            states,
            rates,
            valid,
            jnp.zeros_like(states, dtype=jnp.bool_).at[0].set(initialization.rate_valid),
            status,
            initialization,
            events,
            termination,
            jnp.zeros((count,), state.real.dtype).at[0].set(initialization.residual_norm),
            jnp.zeros((count,), state.real.dtype)
            .at[0]
            .set(initialization.residual_threshold),
            jnp.zeros((count,), state.real.dtype)
            .at[0]
            .set(initialization.differential_residual_norm),
            jnp.zeros((count,), state.real.dtype)
            .at[0]
            .set(initialization.constraint_norm),
        ),
        is_leaf=lambda value: value is None,
    )


def _solve_dae_segments(
    prepared: PreparedBatteryExperiment,
    problem: DifferentialAlgebraicProblem,
    initial_state: ArrayLike,
    runtime: BatteryRuntimeInputs,
    /,
) -> BatteryDAESolution:
    # The caller has already verified that DAE experiments own a DAE solve plan.
    solve_plan = cast(BatteryDAESolvePlan, prepared.plan.native_solve_plan)
    boundaries = np.asarray(prepared.transition_times_s)
    requested = np.asarray(prepared.integration_time_grid.times)
    sample_count = requested.size
    state = jnp.asarray(initial_state)
    rate = problem.initial_state_rate
    differential = problem.system.structure.differential_variable_mask(state.shape)
    sample_fields = {
        "times": jnp.full_like(prepared.integration_time_grid.times, jnp.inf),
        "states": jnp.zeros((sample_count,) + state.shape, state.dtype),
        "state_rates": jnp.zeros((sample_count,) + state.shape, state.dtype),
        "valid": jnp.zeros((sample_count,), dtype=jnp.bool_),
        "rate_valid": jnp.zeros((sample_count,) + state.shape, dtype=jnp.bool_),
        "status": jnp.full((sample_count,), int(DAEStatus.NOT_RUN), dtype=jnp.int32),
    }
    forcing_currents = jnp.zeros((sample_count,), state.real.dtype)
    for name in (
        "residual_norm",
        "residual_threshold",
        "differential_residual_norm",
        "constraint_norm",
    ):
        sample_fields[name] = jnp.zeros((sample_count,), state.real.dtype)
    segments, restarts, active_segments = [], [], []
    active = jnp.asarray(True)
    successful = jnp.asarray(True)
    termination_status = jnp.asarray(int(DAETerminationStatus.SUCCESS), dtype=jnp.int32)
    for index, (start, end) in enumerate(
        zip(boundaries[:-1], boundaries[1:], strict=True)
    ):
        local_times = requested[(requested >= start) & (requested <= end)]
        current = runtime.current(jnp.asarray(0.5 * (start + end)), state)
        local_policy = HeldInputPolicy(
            jnp.asarray((start, end), dtype=prepared.plan.save_times_s.dtype),
            jnp.reshape(current, (1, 1)),
            input_layout=runtime.input_policy.input_layout,
            node_side="right",
            policy_id=f"{runtime.input_policy.policy_id}:protocol-segment:{index}",
        )
        local_runtime = BatteryRuntimeInputs(
            runtime.parameters,
            local_policy,
            runtime.stop_thresholds,
            protocol_id=runtime.protocol_id,
            observation_input_policy=local_policy,
        )
        local_problem = prepared.plan.model.problem(
            prepared.prepared_model, state, local_runtime
        )
        if (
            not isinstance(local_problem, DifferentialAlgebraicProblem)
            or local_problem.args is not local_runtime
        ):
            raise TypeError("DAE adapter must retain the segment BatteryRuntimeInputs.")
        if local_problem.system.system_id != problem.system.system_id:
            raise ValueError("Battery DAE segments must use the identical model system.")
        spec = local_problem.initialization
        if spec.mode != "index-one":
            if spec.mode != "custom":
                raise ValueError(
                    "Battery DAE initialization must fix differential states and solve rates."
                )
            fixed_state = jnp.asarray(spec.fixed_state).reshape(state.shape)
            fixed_rate = jnp.asarray(spec.fixed_rate).reshape(state.shape)
            state = eqx.error_if(
                state,
                jnp.any(differential & ((~fixed_state) | fixed_rate)),
                "Battery DAE custom initialization must fix every differential state and free its rate.",
            )
        local_problem = eqx.tree_at(
            lambda value: (value.initial_state, value.initial_state_rate),
            local_problem,
            (state, rate),
        )
        event_plan, _ = _dae_event_plan(prepared, index)
        native_prepared = prepare_dae(
            local_problem,
            TimeGrid(
                jnp.asarray(local_times),
                time_id=f"{prepared.time_grid.time_id}:segment:{index}",
            ),
            policy=solve_plan.policy,
            event_plan=event_plan,
        )

        def run_segment() -> tuple[
            DifferentialAlgebraicSolution, DAEInitializationResult, Array
        ]:
            initialization = initialize_dae(
                local_problem,
                jnp.asarray(start),
                policy=solve_plan.policy,
                args=local_runtime,
            )
            unchanged = jnp.all(
                jnp.where(differential, initialization.state == state, True)
            )
            initialization = eqx.tree_at(
                lambda value: value.valid,
                initialization,
                initialization.valid & unchanged,
            )
            immediate = jnp.asarray(False)
            if event_plan is not None:
                margins = _initial_guard_margins(
                    event_plan, jnp.asarray(start), initialization, local_runtime
                )
                immediate = jnp.any(jnp.isfinite(margins) & (margins <= 0.0))
            solution = jax.lax.cond(
                initialization.valid & (~immediate),
                lambda: solve_dae(
                    native_prepared,
                    args=local_runtime,
                    initial_state=initialization.state,
                    initial_state_rate=initialization.state_rate,
                ),
                lambda: _initial_dae_solution(
                    native_prepared,
                    local_runtime,
                    initialization,
                    event_plan,
                ),
            )
            return solution, initialization, unchanged

        neutral = _materialize_neutral(eqx.filter_eval_shape(run_segment))
        local_solution, initialization, unchanged = jax.lax.cond(
            active, lambda: run_segment(), lambda: neutral
        )
        active_segments.append(active)
        segments.append(local_solution)
        if index == 0:
            initial_initialization = initialization
        if index:
            restarts.append(
                BatteryDAERestartEvidence(
                    jnp.asarray(start),
                    state,
                    rate,
                    initialization,
                    unchanged,
                    active,
                    index,
                    local_policy.policy_id,
                )
            )
        owns = ((requested >= start) if index == 0 else (requested > start)) & (
            requested <= end
        )
        if prepared.plan.protocol.node_side == "right" and index:
            owns = (requested >= start) & (requested <= end)
        global_indices_host = np.nonzero(owns)[0]
        global_indices = jnp.asarray(global_indices_host, dtype=jnp.int32)
        local_indices = jnp.asarray(
            np.searchsorted(local_times, requested[global_indices_host]), dtype=jnp.int32
        )
        forcing_currents = forcing_currents.at[global_indices].set(
            jnp.where(active, current, forcing_currents[global_indices])
        )
        for name, target in sample_fields.items():
            source = getattr(local_solution, name)[local_indices]
            existing = target[global_indices]
            sample_fields[name] = target.at[global_indices].set(
                jnp.where(active, source, existing)
            )
        successful = successful & ((~active) | local_solution.successful)
        termination_status = jnp.where(
            active, local_solution.termination_status, termination_status
        )
        continuing = (
            active
            & local_solution.successful
            & (local_solution.termination_status == int(DAETerminationStatus.SUCCESS))
        )
        state = jnp.where(continuing, local_solution.states[-1], state)
        rate = jnp.where(continuing, local_solution.state_rates[-1], rate)
        active = continuing
    segment_active = jnp.stack(active_segments)
    replay = BatteryDAEReplayEvidence(
        initial_initialization,
        tuple(segment.replay for segment in segments),
        tuple(segment.events for segment in segments),
        tuple(restarts),
        segment_active,
        successful,
        canonical_fingerprint(
            {
                "kind": "battery-segmented-dae-replay",
                "preparation_id": prepared.preparation_id,
                "solve_plan_id": solve_plan.solve_plan_id,
                "segment_prepared_ids": [segment.prepared_id for segment in segments],
                "restart_input_ids": [restart.input_policy_id for restart in restarts],
            }
        ),
        solve_plan.restart_policy,
    )
    return BatteryDAESolution(
        **sample_fields,
        forcing_currents_a=forcing_currents,
        segments=tuple(segments),
        replay=replay,
        termination_status=termination_status,
        problem_id=problem.problem_id,
    )


def _concrete_value_digest(tree: PyTree, /) -> str:
    return str(array_tree_fingerprint(tree)["sha256"])


def _resolve_battery_run_status(
    native_solution: Any,
    native_success: Array,
    domain_ok: Array,
    finite_ok: Array,
    ledger: Any,
    /,
) -> Array:
    if not isinstance(ledger, _SupportsBatteryLedger):
        raise TypeError("Every battery model ledger must expose scalar successful.")
    ledger_success = jnp.asarray(ledger.successful)
    if ledger_success.shape != () or ledger_success.dtype != jnp.dtype(jnp.bool_):
        raise ValueError("Battery ledger successful must be one scalar Boolean.")
    native_failure_status = jnp.asarray(int(BatteryRunStatus.NATIVE_SOLVE_FAILED))
    if isinstance(native_solution, DifferentialSolution):
        status_code = jnp.asarray(native_solution.backend_result, dtype=jnp.int32)
        capacity = status_code == jnp.int32(TemporalStatus.EVENT_CAPACITY_EXCEEDED)
        native_failure_status = jnp.where(
            capacity, int(BatteryRunStatus.CAPACITY_EXCEEDED), native_failure_status
        )
    elif isinstance(native_solution, BatteryDAESolution):
        domain_failure = jnp.any(
            jnp.stack(
                tuple(
                    active
                    & (
                        segment.initialization.status
                        == int(DAEInitializationStatus.DOMAIN_FAILURE)
                    )
                    for active, segment in zip(
                        native_solution.replay.segment_active,
                        native_solution.segments,
                        strict=True,
                    )
                )
            )
        )
        native_failure_status = jnp.where(
            domain_failure, int(BatteryRunStatus.DOMAIN_ERROR), native_failure_status
        )
        capacity = native_solution.termination_status == int(
            DAETerminationStatus.EVENT_CAPACITY_EXCEEDED
        )
        native_failure_status = jnp.where(
            capacity, int(BatteryRunStatus.CAPACITY_EXCEEDED), native_failure_status
        )
    return jnp.where(
        ~native_success,
        native_failure_status,
        jnp.where(
            ~domain_ok,
            int(BatteryRunStatus.DOMAIN_ERROR),
            jnp.where(
                ~finite_ok,
                int(BatteryRunStatus.NONFINITE_OUTPUT),
                jnp.where(
                    ledger_success,
                    int(BatteryRunStatus.SUCCESS),
                    int(BatteryRunStatus.MODEL_LEDGER_FAILED),
                ),
            ),
        ),
    ).astype(jnp.int32)


def _battery_run_provenance(
    prepared: PreparedBatteryExperiment,
    problem: DifferentialProblem | DifferentialAlgebraicProblem,
    admission: Any,
    parameters: PyTree,
    initial_condition: PyTree,
    initial_state: PyTree,
    protocol_values: BatteryProtocolValues,
    native_solution: Any,
    /,
) -> tuple[str | None, str | None, str | None, str | None]:
    protocol_value_tree = {
        "current_amplitudes_a": protocol_values.current_amplitudes_a,
        "stop_thresholds": protocol_values.stop_thresholds,
    }
    traced_run = any(
        _contains_tracer(tree)
        for tree in (parameters, initial_condition, protocol_value_tree, initial_state)
    )
    if traced_run:
        return None, None, None, None
    protocol_values_digest = _concrete_value_digest(protocol_value_tree)
    initial_state_digest = _concrete_value_digest(initial_state)
    parameters_digest = _concrete_value_digest(parameters)
    run_id = canonical_fingerprint(
        {
            "kind": "battery-experiment-run",
            "preparation_id": prepared.preparation_id,
            "problem_id": problem.problem_id,
            "protocol_id": prepared.plan.protocol.protocol_id,
            "profile_id": prepared.plan.capability_profile.profile_id,
            "support_tuple_id": prepared.plan.support_tuple.support_tuple_id,
            "protocol_values_digest": protocol_values_digest,
            "initial_state_digest": initial_state_digest,
            "parameters_digest": parameters_digest,
            "numerical_admission_id": (
                None if admission is None else admission.numerical_admission_id
            ),
            "predictive_admission_id": (
                None if admission is None else admission.predictive_admission_id
            ),
            "replay_evidence_digest": (
                _concrete_value_digest(native_solution.replay)
                if isinstance(native_solution, BatteryDAESolution)
                else None
            ),
        }
    )
    return run_id, protocol_values_digest, initial_state_digest, parameters_digest


def run_battery_experiment(
    prepared: PreparedBatteryExperiment,
    parameters: PyTree,
    initial_condition: PyTree,
    protocol_values: BatteryProtocolValues,
    /,
) -> BatteryExperimentResult:
    """Execute one dynamic candidate run through native ODE or DAE solvers."""
    if not isinstance(prepared, PreparedBatteryExperiment):
        raise TypeError("prepared must be PreparedBatteryExperiment.")
    admission = validate_battery_execution_admission(
        prepared.plan.capability_profile,
        prepared.plan.support_tuple,
        prepared.admission,
        distribution_id=prepared.distribution_id,
    )
    prepared.plan.protocol._validate_values(protocol_values)
    if admission is not None:
        admission.validate_adapter(prepared.plan.model)
        admission.validate_run(
            prepared.prepared_model,
            parameters,
            initial_condition,
            prepared.plan.protocol,
            protocol_values,
        )
    protocol = prepared.plan.protocol
    currents = protocol.interval_currents(protocol_values)
    forcing_policy = (
        _bind_policy_values(prepared.forcing_policy_template, currents[:, None])
        if prepared.forcing_policy_template is not None
        else protocol.input_policy(protocol_values, node_side="right")
    )
    if protocol.node_side == "right":
        observation_policy = forcing_policy
    elif prepared.left_policy_template is not None:
        observation_policy = _bind_policy_values(
            prepared.left_policy_template, currents[:, None]
        )
    else:
        observation_policy = protocol.input_policy(protocol_values)
    runtime = BatteryRuntimeInputs(
        parameters,
        forcing_policy,
        protocol_values.stop_thresholds,
        protocol_id=protocol.protocol_id,
        observation_input_policy=observation_policy,
    )
    initial_state = prepared.plan.model.initial_state(
        prepared.prepared_model, parameters, initial_condition
    )
    problem = _validated_problem(prepared, initial_state, runtime)
    if isinstance(problem, DifferentialProblem):
        solve_plan = prepared.plan.native_solve_plan
        if not isinstance(solve_plan, BatteryODESolvePlan):
            raise TypeError(
                "Prepared ODE battery experiment lost its BatteryODESolvePlan."
            )
        native_solution = _solve_ode(
            prepared, problem, initial_state, solve_plan, runtime
        )
        native_success = jnp.asarray(native_solution.backend_successful, dtype=jnp.bool_)
    else:
        if not isinstance(prepared.plan.native_solve_plan, BatteryDAESolvePlan):
            raise TypeError("Prepared DAE battery experiment lost BatteryDAESolvePlan.")
        native_solution = _solve_dae_segments(prepared, problem, initial_state, runtime)
        native_success = jnp.asarray(native_solution.successful, dtype=jnp.bool_)
    termination = _termination(prepared, native_solution, runtime)
    outputs, domain_ok, finite_ok = _selected_outputs(
        prepared, initial_state, runtime, native_solution, termination
    )
    ledger = prepared.plan.model.ledger(prepared.prepared_model, native_solution, runtime)
    status = _resolve_battery_run_status(
        native_solution, native_success, domain_ok, finite_ok, ledger
    )
    run_id, protocol_values_digest, initial_state_digest, parameters_digest = (
        _battery_run_provenance(
            prepared,
            problem,
            admission,
            parameters,
            initial_condition,
            initial_state,
            protocol_values,
            native_solution,
        )
    )
    return BatteryExperimentResult(
        native_solution,
        outputs,
        ledger,
        status,
        termination,
        run_id=run_id,
        protocol_values_digest=protocol_values_digest,
        initial_state_digest=initial_state_digest,
        parameters_digest=parameters_digest,
        experiment_plan_id=prepared.plan.experiment_plan_id,
        preparation_id=prepared.preparation_id,
        protocol_id=protocol.protocol_id,
        model_id=prepared.plan.model.model_id,
        profile_id=prepared.plan.capability_profile.profile_id,
        support_tuple_id=prepared.plan.support_tuple.support_tuple_id,
        problem_id=problem.problem_id,
        numerical_admission_id=None
        if admission is None
        else admission.numerical_admission_id,
        predictive_admission_id=None
        if admission is None
        else admission.predictive_admission_id,
        distribution_id=prepared.distribution_id,
        validity_envelope_id=None if admission is None else admission.envelope_id,
    )


__all__ = [
    "AbstractBatteryModelAdapter",
    "BatteryDAESolvePlan",
    "BatteryExperimentPlan",
    "BatteryODESolvePlan",
    "BatteryOutputPlan",
    "BatteryRuntimeInputs",
    "PreparedBatteryExperiment",
    "prepare_battery_experiment",
    "run_battery_experiment",
]
